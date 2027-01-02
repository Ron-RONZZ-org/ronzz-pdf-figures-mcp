from __future__ import annotations

from pdf_figures.detect import BBox
from pdf_figures.manifest import build_report, table_checks
from pdf_figures.table import _box_inside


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
