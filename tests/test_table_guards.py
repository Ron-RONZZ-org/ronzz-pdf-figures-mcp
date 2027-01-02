from __future__ import annotations

from types import SimpleNamespace

import pymupdf

from pdf_figures.detect import BBox
from pdf_figures.manifest import build_report, table_checks
from pdf_figures.table import _box_inside, _header_row_count, _select_finder_table


def _fake_table(bbox, *, rows=3, cols=2, names=("A", "B")):
    return SimpleNamespace(
        bbox=bbox,
        col_count=cols,
        row_count=rows,
        rows=[None] * rows,
        header=SimpleNamespace(names=list(names)),
    )


def test_select_finder_table_rejects_tables_outside_the_clip() -> None:
    clip = pymupdf.Rect(255.6, 164.19, 416.26, 219.47)
    inside = _fake_table((255.60, 164.19, 416.26, 219.47))
    outside = _fake_table((241.68, 559.95, 436.04, 614.81))
    assert _select_finder_table([inside, outside], clip) is inside
    assert _select_finder_table([outside], clip) is None


def test_select_finder_table_picks_the_largest_contained_table() -> None:
    clip = pymupdf.Rect(0, 0, 400, 300)
    small = _fake_table((10, 10, 100, 40), rows=2, cols=2)
    large = _fake_table((10, 100, 200, 200), rows=4, cols=3)
    assert _select_finder_table([small, large], clip) is large


def test_header_row_count_requires_a_non_blank_header_name() -> None:
    assert _header_row_count(_fake_table((0, 0, 10, 10), names=("", ""))) == 0
    assert _header_row_count(_fake_table((0, 0, 10, 10), names=("Verb", ""))) == 1
    assert _header_row_count(_fake_table((0, 0, 10, 10), rows=1, names=("Verb",))) == 0


def test_box_inside_tolerates_one_point() -> None:
    outer = BBox(10, 10, 100, 100)
    assert _box_inside(BBox(10.5, 10.5, 99.5, 99.5), outer)
    assert not _box_inside(BBox(8.5, 10, 100, 100), outer)


def _table_with(columns, observations):
    return {"columns": columns, "observations": observations}


def _column(key, label, datatype="text"):
    return {"column_key": key, "label": label, "datatype": datatype}


def test_table_checks_flags_fallback_headers_and_numeric_text_columns() -> None:
    table = _table_with(
        [
            _column("verb", "Verb"),
            _column("column-2", "column 2"),
            _column("mean-speed-estimate", "Mean speed estimate"),
        ],
        [
            {
                "column_key": "verb",
                "value_text": "Collided Bumped Hit",
            },
            {"column_key": "column-2", "value_text": "39.3 38.1 34.0"},
            {"column_key": "mean-speed-estimate", "value_text": "39.3 38.1 34.0"},
        ],
    )
    codes = [check["code"] for check in table_checks(table)]
    assert "header-not-identified" in codes
    assert "column-typed-text" in codes
    assert "cell-multiline" in codes
    assert build_report([table])["status"] == "warnings"


def test_table_checks_accepts_a_clean_table() -> None:
    table = _table_with(
        [_column("verb", "Verb"), _column("value", "Value", datatype="float")],
        [
            {"column_key": "verb", "value_text": "Smashed"},
            {"column_key": "value", "value_text": "40.8"},
        ],
    )
    assert table_checks(table) == []
    assert build_report([table])["status"] == "ok"
