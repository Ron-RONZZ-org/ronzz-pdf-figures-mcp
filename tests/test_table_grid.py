from __future__ import annotations

import hashlib

import pymupdf

from pdf_figures.inventory import build_inventory
from pdf_figures.table import extract_table


def _candidate(doc, caption_prefix: str):
    inventory = build_inventory(doc)
    matches = [
        candidate
        for candidate in inventory.candidates
        if candidate.kind == "table"
        and candidate.caption
        and candidate.caption.startswith(caption_prefix)
    ]
    assert len(matches) == 1, f"expected one {caption_prefix!r} candidate, got {matches}"
    return matches[0]


def _extract(path, caption_prefix: str, dataset_id: str = "fixture-2026"):
    with pymupdf.open(path) as doc:
        candidate = _candidate(doc, caption_prefix)
        table, report = extract_table(
            doc[candidate.page - 1],
            candidate,
            dataset_id=dataset_id,
            pdf_file=path.name,
            pdf_sha1=hashlib.sha1(path.read_bytes()).hexdigest(),
        )
    return candidate, table, report


def _values(table, column_key: str) -> list[str]:
    return [
        observation["value_text"]
        for observation in table["observations"]
        if observation["column_key"] == column_key
    ]


def test_unruled_table_with_tight_rows(fixtures) -> None:
    candidate, table, report = _extract(fixtures["unruled_table"], "TABLE 1")
    assert table["table_bbox"][0] >= candidate.bbox.x0 - 1
    assert table["table_bbox"][1] >= candidate.bbox.y0 - 1
    assert table["table_bbox"][2] <= candidate.bbox.x1 + 1
    assert table["table_bbox"][3] <= candidate.bbox.y1 + 1
    assert [column["label"] for column in table["columns"]] == [
        "Verb",
        "Mean speed estimate",
    ]
    assert [column["datatype"] for column in table["columns"]] == ["text", "float"]
    assert len(table["observations"]) == 10
    assert _values(table, "verb") == [
        "Smashed",
        "Collided",
        "Bumped",
        "Hit",
        "Contacted",
    ]
    assert _values(table, "mean-speed-estimate") == [
        "40.8",
        "39.3",
        "38.1",
        "34.0",
        "31.8",
    ]
    assert [
        observation["value_float"]
        for observation in table["observations"]
        if observation["column_key"] == "mean-speed-estimate"
    ] == [40.8, 39.3, 38.1, 34.0, 31.8]
    assert report["status"] == "ok"


def test_unruled_two_header_rows(fixtures) -> None:
    _, table, report = _extract(fixtures["unruled_two_header_rows"], "Table 2")
    assert [column["label"] for column in table["columns"]] == [
        "Response",
        "Verb condition \u2014 Smashed",
        "Verb condition \u2014 Hit",
        "Verb condition \u2014 Control",
    ]
    assert len(table["observations"]) == 8
    assert _values(table, "response") == ["Yes", "No"]
    assert [
        observation["value_int"]
        for observation in table["observations"]
        if observation["column_key"] == "verb-condition-hit"
    ] == [7, 43]
    assert report["status"] == "ok"


def test_unruled_three_level_header(fixtures) -> None:
    _, table, report = _extract(fixtures["unruled_span_header"], "Table 3")
    assert [column["label"] for column in table["columns"]] == [
        "Verb condition",
        "Speed estimate (mph) \u2014 1-5",
        "Speed estimate (mph) \u2014 6-10",
        "Speed estimate (mph) \u2014 11-15",
        "Speed estimate (mph) \u2014 16-20",
    ]
    assert len(table["observations"]) == 10
    assert _values(table, "verb-condition") == ["Smashed", "Hit"]
    assert _values(table, "speed-estimate-mph-6-10") == [".27", ".09"]
    assert [
        observation["value_float"]
        for observation in table["observations"]
        if observation["column_key"] == "speed-estimate-mph-6-10"
    ] == [0.27, 0.09]
    assert report["status"] == "ok"


def test_bottom_half_caption_uses_the_table_below_it(fixtures) -> None:
    candidate, table, report = _extract(fixtures["table_bottom_caption"], "Table 3")
    assert candidate.caption_bbox is not None
    assert candidate.bbox.y0 >= candidate.caption_bbox.y1 - 1
    assert candidate.bbox.x0 >= 300
    assert candidate.bbox.height < 90
    assert _values(table, "group") == ["A", "B"]
    assert _values(table, "score") == ["1.5", "2.5"]
    assert report["status"] == "ok"


def test_wrapped_label_row_merges_and_warns(fixtures) -> None:
    _, table, report = _extract(fixtures["table_wrapped_cell"], "Table 4")
    assert len(table["observations"]) == 4
    assert _values(table, "method") == ["Self attention", "Recurrent"]
    assert _values(table, "score") == ["0.9", "0.8"]
    assert report["status"] == "warnings"
    assert any(check["code"] == "row-ambiguous" for check in report["checks"])
