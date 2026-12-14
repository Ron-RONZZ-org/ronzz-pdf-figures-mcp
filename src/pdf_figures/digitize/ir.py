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
from .marks import BarCandidate, FittedLine, SeriesCandidate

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
    _validate_shape(ir)


def _validate_shape(ir: dict[str, Any]) -> None:
    """Cross-field constraints JSON Schema cannot express (lengths and ordering)."""
    chart = ir["chart"]
    kind = chart["kind"]
    series = ir["series"]
    if kind == "bar":
        categories = chart["categories"]
        for index, entry in enumerate(series):
            values = entry["values"]
            if len(values) != len(categories):
                raise ChartExtractionError(
                    f"chart IR is invalid at series/{index}/values: expected "
                    f"{len(categories)} values (one per category), got {len(values)}"
                )
            errors = entry.get("errors")
            if errors is not None and len(errors) != len(values):
                raise ChartExtractionError(
                    f"chart IR is invalid at series/{index}/errors: expected "
                    f"{len(values)} error bars, got {len(errors)}"
                )
    elif kind == "histogram":
        edges = chart["bin_edges"]
        if any(right <= left for left, right in zip(edges, edges[1:], strict=False)):
            raise ChartExtractionError(
                "chart IR is invalid at chart/bin_edges: bin edges must be strictly ascending"
            )
        expected = len(edges) - 1
        for index, entry in enumerate(series):
            counts = entry["counts"]
            if len(counts) != expected:
                raise ChartExtractionError(
                    f"chart IR is invalid at series/{index}/counts: expected {expected} "
                    f"counts (one per bin), got {len(counts)}"
                )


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
    chart_kind: str | None = None
    categories: list[str] | None = None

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
            if axis == "x" and isinstance(spec.get("categories"), list):
                options.categories = [str(item) for item in spec["categories"]]
        if isinstance(hints.get("categories"), list) and options.categories is None:
            options.categories = [str(item) for item in hints["categories"]]
        chart_hint = hints.get("chart")
        if isinstance(chart_hint, dict) and chart_hint.get("kind") in (
            "bar",
            "histogram",
            "scatter",
            "line",
        ):
            options.chart_kind = str(chart_hint["kind"])
        if hints.get("chart_kind") in ("bar", "histogram", "scatter", "line"):
            options.chart_kind = str(hints["chart_kind"])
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


def _bar_value(
    rect_box: tuple[float, float, float, float],
    y_axis: AxisCalibration,
    zero_pixel: float,
) -> float:
    """Map one bar's far (non-baseline) edge through the value calibration."""
    _left, top, _right, bottom = rect_box
    tip = bottom if abs(bottom - zero_pixel) > abs(top - zero_pixel) else top
    return y_axis.value_at(tip)


def _zero_pixel(rect: PlotRect, y_axis: AxisCalibration) -> float:
    if y_axis.scale == "linear" and abs(y_axis.slope) > 1e-12:
        return (0.0 - y_axis.intercept) / y_axis.slope
    return rect.y1


def _legend_entries(options: IROptions, series_count: int) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if not options.legend:
        return entries
    for index, label in enumerate(options.legend):
        if index < series_count:
            entries.append({"label": label, "swatch": f"series-{index + 1}", "form": "rect"})
        else:
            entries.append({"label": label, "swatch": "house-fit", "form": "line"})
    return entries


def _series_name(options: IROptions, index: int) -> str:
    if options.series_names and index < len(options.series_names):
        return options.series_names[index]
    return f"Series {index + 1}"


def _y_axis_spec(y_axis: AxisCalibration, options: IROptions) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "label": options.y_label,
        "scale": y_axis.scale,
        "ticks": sorted({_number(tick.value) for tick in y_axis.ticks if tick.value is not None}),
    }
    if options.y_factor is not None:
        spec["factor"] = options.y_factor
    if options.y_decimals is not None:
        spec["decimals"] = options.y_decimals
    return spec


def _x_axis_spec(x_axis: AxisCalibration, options: IROptions) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "label": options.x_label,
        "scale": x_axis.scale,
        "ticks": sorted({_number(tick.value) for tick in x_axis.ticks if tick.value is not None}),
    }
    if options.x_factor is not None:
        spec["factor"] = options.x_factor
    if options.x_decimals is not None:
        spec["decimals"] = options.x_decimals
    return spec


def _build_bar_ir(
    *,
    source: dict[str, Any],
    rect: PlotRect,
    x_axis: AxisCalibration | None,
    y_axis: AxisCalibration,
    bars: list[BarCandidate],
    options: IROptions,
) -> dict[str, Any]:
    """Build the IR for a bar or histogram chart from pixel rectangles."""
    candidates = [candidate for candidate in bars if candidate.rects]
    if not candidates:
        raise ChartExtractionError("no bars were recovered")
    kind = options.chart_kind
    if kind not in ("bar", "histogram"):
        kind = "bar"
    zero_pixel = _zero_pixel(rect, y_axis)
    y_spec = _y_axis_spec(y_axis, options)
    source_spec = {**source, "plot_rect": list(source.get("plot_rect", rect.as_list()))}
    if kind == "histogram":
        if x_axis is None:
            raise ChartExtractionError(
                "a histogram needs a numeric x axis calibration (supply hints.x.ticks)"
            )
        candidate = max(candidates, key=lambda item: item.count)
        rects = sorted(candidate.rects, key=lambda item: item[0])
        edges = [_number(x_axis.value_at(rects[0][0]))]
        edges.extend(_number(x_axis.value_at(rect_box[2])) for rect_box in rects)
        if any(right <= left for left, right in zip(edges, edges[1:], strict=False)):
            raise ChartExtractionError(
                "histogram bins did not come out in ascending x order; check the x-axis calibration"
            )
        counts = [_number(max(0.0, _bar_value(rect_box, y_axis, zero_pixel))) for rect_box in rects]
        entry: dict[str, Any] = {
            "name": _series_name(options, 0),
            "counts": counts,
            "source_colour": candidate.colour,
        }
        chart: dict[str, Any] = {"kind": "histogram", "bin_edges": edges}
        if options.title:
            chart["title"] = options.title
        rendered_series = [entry]
        ir: dict[str, Any] = {
            "contract": CONTRACT,
            "source": source_spec,
            "chart": chart,
            "x": _x_axis_spec(x_axis, options),
            "y": y_spec,
            "series": rendered_series,
            "width": options.width,
            "height": options.height,
        }
    else:
        if not options.categories:
            raise ChartExtractionError(
                "bar chart category labels were not supplied; pass hints.x.categories in draw "
                "order (left to right)"
            )
        categories = options.categories
        # Grouped bars: one candidate per series, each with one bar per category sorted by x.
        ordered = sorted(candidates, key=lambda item: min(box[0] for box in item.rects))
        rendered_series = []
        for index, candidate in enumerate(ordered):
            rects = sorted(candidate.rects, key=lambda item: item[0])
            if len(rects) != len(categories):
                raise ChartExtractionError(
                    f"bar series {_series_name(options, index)!r} has {len(rects)} bars but "
                    f"{len(categories)} category labels were supplied"
                )
            values = [_number(_bar_value(rect_box, y_axis, zero_pixel)) for rect_box in rects]
            rendered_series.append(
                {
                    "name": _series_name(options, index),
                    "values": values,
                    "source_colour": candidate.colour,
                }
            )
        chart = {"kind": "bar", "categories": list(categories)}
        if options.title:
            chart["title"] = options.title
        ir = {
            "contract": CONTRACT,
            "source": source_spec,
            "chart": chart,
            "x": {"label": options.x_label},
            "y": y_spec,
            "series": rendered_series,
            "width": options.width,
            "height": options.height,
        }
    if options.legend:
        ir["legend"] = _legend_entries(options, len(rendered_series))
    validate(ir)
    return ir


def build_ir(
    *,
    source: dict[str, Any],
    rect: PlotRect,
    x_axis: AxisCalibration | None,
    y_axis: AxisCalibration,
    series: list[SeriesCandidate],
    fits: list[FittedLine],
    options: IROptions,
    bars: list[BarCandidate] | None = None,
) -> dict[str, Any]:
    """The renderable chart, from calibrations and pixel marks. Pure apart from the schema."""
    if bars:
        return _build_bar_ir(
            source=source,
            rect=rect,
            x_axis=x_axis,
            y_axis=y_axis,
            bars=bars,
            options=options,
        )
    if x_axis is None:
        raise ChartExtractionError("a point/line chart needs a numeric x axis calibration")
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
