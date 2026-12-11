"""Assemble and validate the chart IR.

The IR is the contract, not an internal struct: it is written to a file, returned to the agent,
and validated against the pinned schema before either happens. A chart that does not validate
is a bug here, not a rendering surprise two services later.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import jsonschema

from ..errors import ChartExtractionError
from .axes import AxisCalibration, PlotRect
from .marks import FittedLine, SeriesCandidate

CONTRACT = "chart-ir/1"

_SCHEMA_NAME = "chart-ir.schema.json"


def schema_path() -> Path:
    """Where the pinned schema lives: the image's env var, else the source checkout."""
    override = os.environ.get("PDF_FIGURES_CONTRACT_DIR")
    if override:
        return Path(override) / _SCHEMA_NAME
    return Path(__file__).resolve().parents[3] / "contract" / _SCHEMA_NAME


def load_schema() -> dict[str, Any]:
    path = schema_path()
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ChartExtractionError(
            f"the chart IR schema is not installed at {path}; set PDF_FIGURES_CONTRACT_DIR"
        ) from error


def validate(ir: dict[str, Any]) -> None:
    try:
        jsonschema.validate(ir, load_schema())
    except jsonschema.ValidationError as error:
        where = "/".join(str(part) for part in error.absolute_path) or "<root>"
        raise ChartExtractionError(f"chart IR is invalid at {where}: {error.message}") from error


def _number(value: float) -> float:
    """Ten significant figures — enough for a log axis, short enough to keep the JSON readable."""
    return float(f"{value:.10g}")


@dataclass(slots=True)
class IROptions:
    x_label: str = ""
    y_label: str = ""
    title: str = ""
    x_factor: float | None = None
    y_factor: float | None = None
    x_decimals: int | None = None
    y_decimals: int | None = None
    series_names: list[str] | None = None
    labels: list[list[str] | None] | None = None
    legend: list[str] | None = None
    width: float = 720.0
    height: float = 375.0
    fit: dict[str, Any] | None = None

    @classmethod
    def from_hints(cls, hints: dict[str, Any] | None) -> IROptions:
        hints = hints or {}
        options = cls()
        for axis in ("x", "y"):
            spec = hints.get(axis) or {}
            if "label" in spec:
                setattr(options, f"{axis}_label", str(spec["label"]))
            if spec.get("factor") is not None:
                setattr(options, f"{axis}_factor", float(spec["factor"]))
            if spec.get("decimals") is not None:
                setattr(options, f"{axis}_decimals", int(spec["decimals"]))
        if hints.get("title") is not None:
            options.title = str(hints["title"])
        if isinstance(hints.get("series"), list):
            options.series_names = [str(item) for item in hints["series"]]
        if isinstance(hints.get("labels"), list):
            options.labels = [
                [str(label) for label in row] if row is not None else None
                for row in hints["labels"]
            ]
        if isinstance(hints.get("legend"), list):
            options.legend = [str(item) for item in hints["legend"]]
        if hints.get("width") is not None:
            options.width = float(hints["width"])
        if hints.get("height") is not None:
            options.height = float(hints["height"])
        if isinstance(hints.get("fit"), dict):
            options.fit = hints["fit"]
        return options


def build_ir(
    *,
    source: dict[str, Any],
    rect: PlotRect,
    x_axis: AxisCalibration,
    y_axis: AxisCalibration,
    series: list[SeriesCandidate],
    fits: list[FittedLine],
    options: IROptions,
) -> dict[str, Any]:
    """The renderable chart, from calibrations and pixel marks. Pure apart from the schema."""
    rendered_series: list[dict[str, Any]] = []
    kinds = {item.mode for item in series}
    for index, candidate in enumerate(series):
        name = (
            options.series_names[index]
            if options.series_names and index < len(options.series_names)
            else f"Series {index + 1}"
        )
        labels = (
            options.labels[index]
            if options.labels and index < len(options.labels) and options.labels[index] is not None
            else None
        )
        points = [
            [_number(x_axis.value_at(px)), _number(y_axis.value_at(py))]
            for px, py in sorted(candidate.points, key=lambda point: point[0])
        ]
        entry: dict[str, Any] = {
            "name": name,
            "points": points,
            "source_colour": candidate.colour,
        }
        if labels is not None:
            entry["labels"] = labels
        rendered_series.append(entry)

    x_axis_spec: dict[str, Any] = {
        "label": options.x_label,
        "scale": x_axis.scale,
        "ticks": sorted({_number(tick.value) for tick in x_axis.ticks if tick.value is not None}),
    }
    if options.x_factor is not None:
        x_axis_spec["factor"] = options.x_factor
    if options.x_decimals is not None:
        x_axis_spec["decimals"] = options.x_decimals
    y_axis_spec: dict[str, Any] = {
        "label": options.y_label,
        "scale": y_axis.scale,
        "ticks": sorted({_number(tick.value) for tick in y_axis.ticks if tick.value is not None}),
    }
    if options.y_factor is not None:
        y_axis_spec["factor"] = options.y_factor
    if options.y_decimals is not None:
        y_axis_spec["decimals"] = options.y_decimals

    chart: dict[str, Any] = {
        "kind": "line" if kinds == {"trace"} else "scatter",
        "marker": "none" if kinds == {"trace"} else "circle",
    }
    if options.title:
        chart["title"] = options.title
    if any(entry.get("labels") for entry in rendered_series):
        chart["point_labels"] = True

    ir: dict[str, Any] = {
        "contract": CONTRACT,
        "chart": chart,
        "x": x_axis_spec,
        "y": y_axis_spec,
        "series": rendered_series,
        "width": options.width,
        "height": options.height,
    }
    ir["source"] = {**source, "plot_rect": list(source.get("plot_rect", rect.as_list()))}
    if options.fit is not None:
        fit = options.fit
        ir["fit"] = {
            "from": [float(value) for value in fit["from"]],
            "to": [float(value) for value in fit["to"]],
            "label": str(fit.get("label", "")),
        }
    elif fits:
        longest = max(fits, key=lambda fit: fit.length)
        ir["fit"] = {
            "from": [
                _number(x_axis.value_at(longest.start[0])),
                _number(y_axis.value_at(longest.start[1])),
            ],
            "to": [
                _number(x_axis.value_at(longest.end[0])),
                _number(y_axis.value_at(longest.end[1])),
            ],
            "label": "Best fit line",
        }
    if options.legend:
        entries: list[dict[str, Any]] = []
        for index, label in enumerate(options.legend):
            if index < len(rendered_series):
                entries.append({"label": label, "swatch": f"series-{index + 1}", "form": "rect"})
            else:
                # Entries past the data series belong to the furniture: a fit line is the one
                # extra a digitised scatter has, and the house theme names its class.
                entries.append({"label": label, "swatch": "house-fit", "form": "line"})
        ir["legend"] = entries
    validate(ir)
    return ir


def write_ir(ir: dict[str, Any], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(ir, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


def tool_version() -> str:
    try:
        return version("pdf-figures-mcp")
    except PackageNotFoundError:  # pragma: no cover - source checkout without install
        return "0.1.0"
