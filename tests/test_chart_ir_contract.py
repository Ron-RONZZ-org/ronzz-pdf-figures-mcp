"""The chart-IR contract: the schema is the boundary, so it is tested like one."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from pdf_figures.digitize.ir import IROptions, build_ir, load_schema, validate
from pdf_figures.errors import ChartExtractionError

CONTRACT = Path(__file__).resolve().parent.parent / "contract"
EXAMPLE = json.loads((CONTRACT / "chart-ir.example.json").read_text(encoding="utf-8"))


def test_the_example_is_valid() -> None:
    schema = load_schema()
    assert schema["$id"].endswith("chart-ir/1")
    validate(EXAMPLE)


def test_an_unknown_major_is_refused_by_the_const() -> None:
    broken = copy.deepcopy(EXAMPLE)
    broken["contract"] = "chart-ir/2"
    with pytest.raises(ChartExtractionError, match="contract"):
        validate(broken)


def test_a_missing_axis_is_named() -> None:
    broken = copy.deepcopy(EXAMPLE)
    del broken["y"]
    with pytest.raises(ChartExtractionError, match="'y' is a required property"):
        validate(broken)


def test_a_series_without_points_is_refused() -> None:
    broken = copy.deepcopy(EXAMPLE)
    broken["series"][0]["points"] = []
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(broken, load_schema())


def test_build_ir_round_trips_through_the_schema() -> None:
    from pdf_figures.digitize.axes import AxisCalibration, PlotRect, Tick
    from pdf_figures.digitize.marks import SeriesCandidate

    rect = PlotRect(0, 0, 100, 100)
    x_axis = AxisCalibration(
        name="x",
        scale="linear",
        ticks=[Tick(0, "0", 0.0), Tick(50, "5", 5.0), Tick(100, "10", 10.0)],
        slope=0.1,
        intercept=0.0,
        rms=0.0,
    )
    y_axis = AxisCalibration(
        name="y",
        scale="linear",
        ticks=[Tick(100, "0", 0.0), Tick(50, "5", 5.0), Tick(0, "10", 10.0)],
        slope=-0.1,
        intercept=10.0,
        rms=0.0,
    )
    series = [SeriesCandidate(colour="#1f4e79", points=[(10.0, 90.0), (90.0, 10.0)])]
    ir = build_ir(
        source={"path": "x.png", "sha256": "0" * 64, "kind": "raster", "mode": "points"},
        rect=rect,
        x_axis=x_axis,
        y_axis=y_axis,
        series=series,
        fits=[],
        options=IROptions(series_names=["Elements"]),
    )
    assert ir["series"][0]["points"] == [[1.0, 1.0], [9.0, 9.0]]
    validate(ir)


BAR_EXAMPLE = {
    "contract": "chart-ir/1",
    "chart": {"kind": "bar", "categories": ["low", "high"]},
    "x": {"label": "Condition"},
    "y": {"label": "Detection rate", "scale": "linear", "ticks": [0, 0.5, 1]},
    "series": [{"name": "detection", "values": [0.41, 0.63], "source_colour": "#1f4e79"}],
}

HISTOGRAM_EXAMPLE = {
    "contract": "chart-ir/1",
    "chart": {"kind": "histogram", "bin_edges": [0, 1, 2, 3]},
    "x": {"label": "Value", "scale": "linear", "ticks": [0, 1, 2, 3]},
    "y": {"label": "Count", "scale": "linear", "ticks": [0, 2, 4, 6]},
    "series": [{"name": "sample", "counts": [2, 6, 4], "source_colour": "#1f4e79"}],
}


def test_bar_and_histogram_examples_validate() -> None:
    validate(BAR_EXAMPLE)
    validate(HISTOGRAM_EXAMPLE)


def test_a_bar_series_needs_one_value_per_category() -> None:
    broken = copy.deepcopy(BAR_EXAMPLE)
    broken["series"][0]["values"] = [0.41]
    with pytest.raises(ChartExtractionError, match="series/0/values"):
        validate(broken)


def test_histogram_edges_must_ascend() -> None:
    broken = copy.deepcopy(HISTOGRAM_EXAMPLE)
    broken["chart"]["bin_edges"] = [0, 2, 1, 3]
    with pytest.raises(ChartExtractionError, match="bin_edges"):
        validate(broken)


def test_a_bar_chart_may_not_carry_points() -> None:
    broken = copy.deepcopy(BAR_EXAMPLE)
    broken["series"][0]["points"] = [[0, 0.41]]
    with pytest.raises(ChartExtractionError, match="series/0"):
        validate(broken)
