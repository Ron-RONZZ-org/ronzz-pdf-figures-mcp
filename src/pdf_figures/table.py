"""Turn a detected table candidate into a curated-dataset manifest table.

Builds a geometry-only word grid (``grid.py``) from the text layer or from the
OCR text page, so rows, columns and multi-row header bands do not depend on
PyMuPDF's table finder or its layout model. Footnotes are marker-bearing cells
paired with note lines below the table; the shape is the shared contract in
``manifest.py``.

This is the extractor half of the contract: the output is handed to
``embeddable-dataset-upsert`` unchanged.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pymupdf

from .detect import BBox, FigureCandidate
from .grid import TableGrid, build_grid
from .manifest import (
    TOOL_VERSION,
    apply_typed_value,
    build_report,
    infer_datatype,
    role_for,
    slug,
    unique_keys,
)

MARKER_RE = re.compile(r"([\u2020\u2021\u00a7\u00b6*]+)\s*$")
NOTE_RE = re.compile(r"^\s*([\u2020\u2021\u00a7\u00b6*]+)\s*(.+)$")
TABLE_NUMBER_RE = re.compile(r"\bTable\s+([A-Za-z]?\d+[A-Za-z]?)", re.IGNORECASE)


class TableExtractionError(RuntimeError):
    """The candidate could not be parsed as a table."""


def extract_table(
    page: pymupdf.Page,
    candidate: FigureCandidate,
    *,
    dataset_id: str,
    pdf_file: str,
    pdf_sha1: str,
    ocr_langs: str = "eng",
    method: str = "auto",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns ``(table_manifest, validation_report)``."""
    clip = pymupdf.Rect(candidate.bbox.x0, candidate.bbox.y0, candidate.bbox.x1, candidate.bbox.y1)
    textpage = None
    grid = None if method == "ocr" else _text_layer_table(page, clip)
    method_used = "ocr" if candidate.scanned else "text-layer"
    confidence = 0.9
    if grid is None:
        if method == "text-layer":
            raise TableExtractionError(
                "no table was found in the PDF text layer; retry with method='auto' or 'ocr'"
            )
        if method == "vision":
            raise TableExtractionError(
                "vision extraction is not implemented; use OCR or fill the manifest manually"
            )
        try:
            textpage = page.get_textpage_ocr(language=ocr_langs, dpi=300)
        except Exception as error:  # noqa: BLE001 - surfaced as a TableExtractionError
            raise TableExtractionError(f"OCR is unavailable: {error}") from error
        grid = build_grid(page.get_text("words", clip=clip, textpage=textpage))
        if grid is None or not grid.data:
            raise TableExtractionError("OCR found no table rows")
        method_used = "ocr"
        confidence = 0.6
    header = grid.header_labels
    data = grid.data
    cell_rects = grid.cell_rects
    table_bbox = grid.bbox
    if not data:
        raise TableExtractionError("the table has no data rows")
    checks: list[dict[str, Any]] = []
    box = BBox.from_any(table_bbox)
    if not _box_inside(box, candidate.bbox):
        checks.append(
            {
                "code": "table-bbox-outside-candidate",
                "severity": "warning",
                "path": "tables[0].table_bbox",
                "message": (
                    f"table bbox {box.to_list()} lies outside the candidate bbox "
                    f"{candidate.bbox.to_list()}"
                ),
            }
        )
    for diagnostic in grid.diagnostics:
        checks.append(
            {
                "code": diagnostic.code,
                "severity": diagnostic.severity,
                "path": "tables[0]",
                "message": diagnostic.message,
            }
        )

    datatypes = [infer_datatype([row[i] for row in data]) for i in range(len(header))]
    column_keys = unique_keys([slug(value) or f"c{i + 1}" for i, value in enumerate(header)])
    table_number = _table_number(candidate.caption, candidate.index)
    table_id = f"{dataset_id}-t{slug(table_number)}"
    page_label = str(candidate.page)

    markers = _markers(data)
    notes = _notes(page, table_bbox, textpage)
    footnotes = _footnotes(markers, notes)
    columns = [
        {
            "panel_key": "p1",
            "column_key": column_keys[i],
            "label": header[i],
            "description": None,
            "unit": None,
            "datatype": datatypes[i],
            "role": role_for(i, datatypes[i]),
            "missing_token": "—",
            "sort_order": i + 1,
            "column_parent_key": None,
            "column_level": 1,
        }
        for i in range(len(header))
    ]
    observations = []
    for ri, row in enumerate(data, start=1):
        row_label = row[0].strip() if row else ""
        for ci in range(len(header)):
            text = row[ci].strip()
            marker = MARKER_RE.search(text)
            keys = [markers[marker.group(1)]] if marker and marker.group(1) in markers else []
            observation = {
                "panel_key": "p1",
                "row_index": ri,
                "row_key": slug(row_label) or f"row{ri}",
                "row_label": row_label or f"Row {ri}",
                "row_path": row_label or f"Row {ri}",
                "row_parent_key": None,
                "row_depth": 1,
                "column_key": column_keys[ci],
                "value_float": None,
                "value_int": None,
                "value_text": text,
                "value_date": None,
                "flag_significant": False,
                "flag_note": None,
                "footnote_keys": keys,
                "source_page": page_label,
                "cell_bbox": cell_rects[ri - 1][ci] if ri - 1 < len(cell_rects) else None,
            }
            apply_typed_value(observation, datatypes[ci], text)
            observations.append(observation)

    manifest_table = {
        "table_id": table_id,
        "table_number": table_number,
        "caption": candidate.caption or f"Table {table_number}",
        "page": page_label,
        "page_start": candidate.page,
        "page_end": candidate.page,
        "table_bbox": list(table_bbox),
        "caption_bbox": candidate.caption_bbox.to_list() if candidate.caption_bbox else None,
        "source_index": candidate.index,
        "pdf_file": pdf_file,
        "pdf_sha1": pdf_sha1,
        "pdf_revision": None,
        "source_file_access": None,
        "extractor": "pdf-figures-mcp",
        "extractor_version": TOOL_VERSION,
        "method": method_used,
        "confidence": confidence,
        "review_status": "unreviewed",
        "reviewer": None,
        "review_date": None,
        "notes": None,
        "panels": [
            {
                "panel_key": "p1",
                "panel_label": None,
                "panel_order": 1,
                "description": None,
            }
        ],
        "columns": columns,
        "observations": observations,
        "footnotes": footnotes,
        "extraction_runs": [
            {
                "run_id": f"{table_id}-run1",
                "tool": "pdf-figures-mcp",
                "tool_version": TOOL_VERSION,
                "model": None,
                "prompt_version": None,
                "started_at": _now(),
                "finished_at": _now(),
                "status": "ok",
                "confidence": confidence,
                "report_json": None,
                "diff_json": None,
            }
        ],
    }
    report = build_report([manifest_table], TOOL_VERSION, checks=checks)
    return manifest_table, report


_CLIP_TOLERANCE = 1.0


def _box_inside(inner: BBox, outer: BBox) -> bool:
    return (
        inner.x0 >= outer.x0 - _CLIP_TOLERANCE
        and inner.y0 >= outer.y0 - _CLIP_TOLERANCE
        and inner.x1 <= outer.x1 + _CLIP_TOLERANCE
        and inner.y1 <= outer.y1 + _CLIP_TOLERANCE
    )


def _text_layer_table(page: pymupdf.Page, clip: pymupdf.Rect) -> TableGrid | None:
    grid = build_grid(page.get_text("words", clip=clip))
    if grid is None or grid.column_count == 0:
        return None
    return grid


def _cluster_words(words):
    """OCR adapter over the shared word grid (kept for callers/tests)."""
    grid = build_grid(words)
    if grid is None:
        raise TableExtractionError("OCR found no text in the table region")
    if grid.row_count < 2 or not grid.data:
        raise TableExtractionError("OCR found no table rows")
    return grid.header_labels, grid.data, grid.cell_rects, grid.bbox


def _table_number(caption: str | None, index: int) -> str:
    if caption:
        match = TABLE_NUMBER_RE.search(caption)
        if match:
            return match.group(1)
    return str(index)


def _markers(data: list[list[str]]) -> dict[str, str]:
    markers: dict[str, str] = {}
    for row in data:
        for text in row:
            match = MARKER_RE.search(text)
            if match and match.group(1) not in markers:
                markers[match.group(1)] = f"fn{len(markers) + 1}"
    return markers


def _notes(page: pymupdf.Page, table_bbox: BBox | list[float], textpage=None) -> dict[str, str]:
    bottom = (table_bbox.y1 if hasattr(table_bbox, "y1") else float(table_bbox[3])) - 2
    notes: dict[str, str] = {}
    try:
        blocks = (
            page.get_text("blocks", textpage=textpage)
            if textpage is not None
            else page.get_text("blocks")
        )
    except TypeError:
        blocks = page.get_text("blocks")
    for block in blocks:
        if block[1] < bottom:
            continue
        for line in str(block[4]).splitlines():
            match = NOTE_RE.match(line)
            if match and match.group(1) not in notes:
                notes[match.group(1)] = match.group(2).strip()
    return notes


def _footnotes(markers: dict[str, str], notes: dict[str, str]) -> list[dict[str, Any]]:
    footnotes = []
    for marker, key in markers.items():
        text = notes.get(marker)
        footnotes.append(
            {
                "footnote_key": key,
                "marker_raw": marker,
                "text": text if text is not None else "(no note found)",
                "scope": "cell",
                "language": "en",
                "sort_order": len(footnotes) + 1,
                "status": "matched" if text is not None else "missing_note",
            }
        )
    for marker, text in notes.items():
        if marker in markers:
            continue
        footnotes.append(
            {
                "footnote_key": f"fn{len(footnotes) + 1}",
                "marker_raw": marker,
                "text": text,
                "scope": "table",
                "language": "en",
                "sort_order": len(footnotes) + 1,
                "status": "orphan_note",
            }
        )
    return footnotes


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
