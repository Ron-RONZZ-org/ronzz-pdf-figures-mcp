"""Real-PDF regression for the 1974 Loftus & Palmer paper.

The paper is not committed; point ``PDF_FIGURES_LOFTUS_PDF`` at a local copy
(1974 JVLVB 13, 585-589, 468x666 pt, 5 pages) or place it at the default path
to run it.  Skipped otherwise, e.g. in CI without the PDF.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pymupdf
import pytest

from pdf_figures.inventory import build_inventory
from pdf_figures.table import extract_table

DEFAULT_PATH = Path("/tmp/opencode/loftus-palmer-1974.pdf")


def _pdf_path() -> Path | None:
    raw = os.environ.get("PDF_FIGURES_LOFTUS_PDF")
    path = Path(raw) if raw else DEFAULT_PATH
    return path if path.exists() else None


PDF_PATH = _pdf_path()
pytestmark = pytest.mark.skipif(PDF_PATH is None, reason="Loftus PDF is not available locally")


def _extract_table(prefix: str):
    with pymupdf.open(PDF_PATH) as doc:
        inventory = build_inventory(doc)
        matches = [
            candidate
            for candidate in inventory.candidates
            if candidate.kind == "table"
            and candidate.caption
            and candidate.caption.upper().startswith(prefix)
        ]
        assert len(matches) == 1, f"expected one {prefix!r} candidate, got {matches}"
        candidate = matches[0]
        table, report = extract_table(
            doc[candidate.page - 1],
            candidate,
            dataset_id="loftus-1974",
            pdf_file=PDF_PATH.name,
            pdf_sha1=hashlib.sha1(PDF_PATH.read_bytes()).hexdigest(),
        )
    return candidate, table, report


def _values(table, column_key: str) -> list[str]:
    return [
        observation["value_text"]
        for observation in table["observations"]
        if observation["column_key"] == column_key
    ]


def test_loftus_table_1_five_rows() -> None:
    candidate, table, report = _extract_table("TABLE 1")
    assert table["table_bbox"][0] >= candidate.bbox.x0 - 1
    assert table["table_bbox"][1] >= candidate.bbox.y0 - 1
    assert table["table_bbox"][2] <= candidate.bbox.x1 + 1
    assert table["table_bbox"][3] <= candidate.bbox.y1 + 1
    assert [column["label"] for column in table["columns"]] == [
        "Verb",
        "Mean speed estimate",
    ]
    assert _values(table, "verb") == ["Smashed", "Collided", "Bumped", "Hit", "Contacted"]
    assert _values(table, "mean-speed-estimate") == [
        "40.8",
        "39.3",
        "38.1",
        "34.0",
        "31.8",
    ]
    assert table["columns"][1]["datatype"] == "float"
    assert report["status"] == "ok"


def test_loftus_table_2_keeps_its_own_bbox_and_numbers() -> None:
    candidate, table, report = _extract_table("TABLE 2")
    assert table["table_bbox"][0] >= candidate.bbox.x0 - 1
    assert table["table_bbox"][1] >= candidate.bbox.y0 - 1
    assert table["table_bbox"][2] <= candidate.bbox.x1 + 1
    assert table["table_bbox"][3] <= candidate.bbox.y1 + 1
    assert [column["label"] for column in table["columns"]] == [
        "Response",
        "Verb condition \u2014 Smashed",
        "Verb condition \u2014 Hit",
        "Verb condition \u2014 Control",
    ]
    assert _values(table, "response") == ["Yes", "No"]
    assert _values(table, "verb-condition-smashed") == ["16", "34"]
    assert _values(table, "verb-condition-hit") == ["7", "43"]
    assert _values(table, "verb-condition-control") == ["6", "44"]
    assert report["status"] == "ok"


def test_loftus_table_3_three_level_header_and_two_rows() -> None:
    candidate, table, report = _extract_table("TABLE 3")
    assert table["table_bbox"][0] >= candidate.bbox.x0 - 1
    assert table["table_bbox"][1] >= candidate.bbox.y0 - 1
    assert table["table_bbox"][2] <= candidate.bbox.x1 + 1
    assert table["table_bbox"][3] <= candidate.bbox.y1 + 1
    assert [column["label"] for column in table["columns"]] == [
        "Verb condition",
        "Speed estimate (mph) \u2014 1-5",
        "Speed estimate (mph) \u2014 6-10",
        "Speed estimate (mph) \u2014 11-15",
        "Speed estimate (mph) \u2014 16-20",
    ]
    assert _values(table, "verb-condition") == ["Smashed", "Hit"]
    assert _values(table, "speed-estimate-mph-1-5") == [".09", ".06"]
    assert _values(table, "speed-estimate-mph-6-10") == [".27", ".09"]
    assert _values(table, "speed-estimate-mph-11-15") == [".41", ".25"]
    assert _values(table, "speed-estimate-mph-16-20") == [".62", ".50"]
    assert report["status"] == "ok"
