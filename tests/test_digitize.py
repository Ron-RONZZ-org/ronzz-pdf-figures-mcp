"""The chart digitiser on a synthetic chart with known geometry.

The fixture is drawn here pixel by pixel, so the expected answer is arithmetic rather than an
opinion: the frame, the log calibration and the mark positions are all known.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from pdf_figures.digitize.axes import find_plot_rect
from pdf_figures.digitize.image import load_raster
from pdf_figures.digitize.pipeline import digitize
from pdf_figures.errors import ChartExtractionError

RECT = (100, 60, 700, 520)
DATA = ((2.0, 2.0), (10.0, 10.0), (50.0, 50.0))
TICKS = (1.0, 10.0, 100.0)
NAVY = (31, 78, 121)


def _px(value: float, low_px: float, high_px: float, span: float) -> float:
    return low_px + (np.log10(value) / span) * (high_px - low_px)


def _fixture(target) -> None:
    image = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = RECT
    draw.line([(left, bottom), (right, bottom)], fill=(0, 0, 0), width=2)
    draw.line([(left, top), (left, bottom)], fill=(0, 0, 0), width=2)
    for value in TICKS:
        x = _px(value, left, right, 2.0)
        y = _px(value, bottom, top, 2.0)
        draw.line([(x, bottom - 1), (x, bottom + 6)], fill=(0, 0, 0), width=1)
        draw.line([(left - 6, y), (left + 1, y)], fill=(0, 0, 0), width=1)
    for x_value, y_value in DATA:
        x = _px(x_value, left, right, 2.0)
        y = _px(y_value, bottom, top, 2.0)
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=NAVY)
    # A straight fit through the same points, in a neutral grey.
    draw.line(
        [
            (_px(1.0, left, right, 2.0), _px(1.0, bottom, top, 2.0)),
            (_px(100.0, left, right, 2.0), _px(100.0, bottom, top, 2.0)),
        ],
        fill=(128, 128, 128),
        width=2,
    )
    image.save(target)


def test_frame_is_found_where_it_was_drawn(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _fixture(path)
    rect = find_plot_rect(load_raster(path).ink)
    assert abs(rect.x0 - RECT[0]) <= 2
    assert abs(rect.y0 - RECT[1]) <= 4
    assert abs(rect.x1 - RECT[2]) <= 3
    assert abs(rect.y1 - RECT[3]) <= 2


def test_log_calibration_and_marks(tmp_path) -> None:
    path = tmp_path / "chart.png"
    _fixture(path)
    hints = {
        "x": {"ticks": list(TICKS), "scale": "log", "label": "Atomic volume"},
        "y": {"ticks": list(TICKS), "scale": "log", "label": "Young's modulus"},
        "series": ["Elements"],
    }
    result = digitize(path, hints=hints, output_dir=tmp_path)
    ir = result.ir
    assert ir["contract"] == "chart-ir/1"
    assert ir["x"]["scale"] == "log"
    assert ir["y"]["scale"] == "log"
    assert [tick for tick in ir["x"]["ticks"]] == [1.0, 10.0, 100.0]
    series = ir["series"][0]
    assert series["name"] == "Elements"
    assert len(series["points"]) == 3
    for (expected_x, expected_y), (x, y) in zip(DATA, sorted(series["points"]), strict=True):
        assert x == pytest.approx(expected_x, rel=0.03)
        assert y == pytest.approx(expected_y, rel=0.03)
    assert "fit" in ir
    assert result.report["counts"]["points"] == 3
    assert (tmp_path / "chart-overlay.png").is_file()
    saved = json.loads((tmp_path / "chart-chart-ir.json").read_text(encoding="utf-8"))
    assert saved["series"][0]["source_colour"] == "#1f4e79"


def test_a_blank_image_is_refused_with_a_fix(tmp_path) -> None:
    path = tmp_path / "blank.png"
    Image.new("RGB", (400, 300), "white").save(path)
    with pytest.raises(ChartExtractionError, match="spine|frame"):
        digitize(path, output_dir=tmp_path)
