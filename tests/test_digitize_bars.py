"""Bar and histogram digitisation on synthetic charts with known geometry.

Both fixtures draw their marks at arithmetic positions, so the recovered values are the drawing's
own numbers rather than an opinion. The histogram is a contiguous same-colour skyline (the case
that merges into one connected component), and the bar chart has separate bars on one baseline.
"""

from __future__ import annotations

import json

import pytest
from PIL import Image, ImageDraw

from pdf_figures.digitize.pipeline import digitize

RECT = (100, 60, 700, 520)
NAVY = (31, 78, 121)


def _frame(image: Image.Image) -> tuple[int, int, int, int]:
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = RECT
    draw.line([(left, bottom), (right, bottom)], fill=(0, 0, 0), width=2)
    draw.line([(left, top), (left, bottom)], fill=(0, 0, 0), width=2)
    return RECT


def _bar_fixture(path, categories: list[str], values: list[float]) -> None:
    image = Image.new("RGB", (800, 600), "white")
    left, top, right, bottom = RECT
    _frame(image)
    draw = ImageDraw.Draw(image)
    # y ticks 0, 5, 10 from bottom to top; bars are placed on the same 0..10 scale.
    for y in (bottom, (top + bottom) // 2, top):
        draw.line([(left - 6, y), (left + 1, y)], fill=(0, 0, 0), width=1)
    step = (right - left) / (len(values) + 1)
    for index, value in enumerate(values):
        centre = left + step * (index + 1)
        height = (value / 10.0) * (bottom - top)
        draw.rectangle([centre - step / 4, bottom - height, centre + step / 4, bottom], fill=NAVY)
    image.save(path)


def _histogram_fixture(path, edges: list[float], counts: list[float]) -> None:
    image = Image.new("RGB", (800, 600), "white")
    left, top, right, bottom = RECT
    _frame(image)
    draw = ImageDraw.Draw(image)
    x_min, x_max = edges[0], edges[-1]
    for value in edges:
        x = left + (value - x_min) / (x_max - x_min) * (right - left)
        draw.line([(x, bottom - 1), (x, bottom + 6)], fill=(0, 0, 0), width=1)
    for y in (bottom, (top + bottom) // 2, top):
        draw.line([(left - 6, y), (left + 1, y)], fill=(0, 0, 0), width=1)
    for index, count in enumerate(counts):
        x0 = left + (edges[index] - x_min) / (x_max - x_min) * (right - left)
        x1 = left + (edges[index + 1] - x_min) / (x_max - x_min) * (right - left)
        height = (count / 10.0) * (bottom - top)
        draw.rectangle([x0, bottom - height, x1, bottom], fill=NAVY)
    image.save(path)


def test_a_bar_chart_recovers_categories_and_values(tmp_path) -> None:
    path = tmp_path / "bars.png"
    _bar_fixture(path, ["A", "B", "C"], [4.0, 8.0, 6.0])
    hints = {
        "y": {"ticks": [0, 5, 10], "scale": "linear", "label": "Value"},
        "x": {"categories": ["A", "B", "C"], "label": "Group"},
        "series": ["mean"],
    }
    result = digitize(path, hints=hints, output_dir=tmp_path)
    ir = result.ir
    assert ir["chart"]["kind"] == "bar"
    assert ir["chart"]["categories"] == ["A", "B", "C"]
    series = ir["series"][0]
    assert series["name"] == "mean"
    for expected, actual in zip([4.0, 8.0, 6.0], series["values"], strict=True):
        assert actual == pytest.approx(expected, abs=0.05)
    assert ir["source"]["mode"] == "bars"
    assert result.report["chart_kind"] == "bar"
    assert result.report["counts"]["bars"] == 3
    assert (tmp_path / "bars-overlay.png").is_file()
    saved = json.loads((tmp_path / "bars-chart-ir.json").read_text(encoding="utf-8"))
    assert saved["chart"]["kind"] == "bar"


def test_a_histogram_recovers_bin_edges_and_counts(tmp_path) -> None:
    path = tmp_path / "hist.png"
    edges = [0.0, 1.0, 2.0, 3.0]
    _histogram_fixture(path, edges, [2.0, 6.0, 4.0])
    hints = {
        "x": {"ticks": edges, "scale": "linear", "label": "Value"},
        "y": {"ticks": [0, 5, 10], "scale": "linear"},
        "series": ["sample"],
    }
    result = digitize(path, hints=hints, output_dir=tmp_path)
    ir = result.ir
    assert ir["chart"]["kind"] == "histogram"
    assert ir["series"][0]["counts"] == pytest.approx([2.0, 6.0, 4.0], abs=0.05)
    for expected, actual in zip(edges, ir["chart"]["bin_edges"], strict=True):
        assert actual == pytest.approx(expected, abs=0.03)
    assert result.report["chart_kind"] == "histogram"
    assert result.report["counts"]["bars"] == 3


def test_a_bar_with_missing_categories_is_refused_with_a_fix(tmp_path) -> None:
    from pdf_figures.errors import ChartExtractionError

    path = tmp_path / "bars.png"
    _bar_fixture(path, ["A", "B", "C"], [4.0, 8.0, 6.0])
    hints = {"y": {"ticks": [0, 5, 10]}, "x": {"categories": ["A", "B"]}}
    with pytest.raises(ChartExtractionError, match="categories"):
        digitize(path, hints=hints, output_dir=tmp_path)
