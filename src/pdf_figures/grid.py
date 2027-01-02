"""Geometry-only table grid built from word boxes.

The grid is shared by the text-layer extractor (``page.get_text("words")``) and
the OCR fallback (words from a Tesseract text page), so both paths use the same
row, column and multi-row header-band rules and do not depend on PyMuPDF's
table finder or its layout model.

Design notes (not copied code): the column-region idea follows tabula-java's
BasicExtractionAlgorithm (MIT), but slots are derived from the data rows only so
a centred span header cannot collapse columns.  The header band is searched
above the detected body, as in camelot's network parser (MIT).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

NUMERIC_TOKEN_RE = re.compile(r"^[(\[]?[+\-\u2212]?\.?\d[\d.,]*[)\]]?$")
LABEL_SEPARATOR = " \u2014 "

ROW_GAP_RATIO = 0.6
MIN_ROW_GAP = 3.0
SLOT_GAP_RATIO = 0.5
RUN_GAP_RATIO = 0.75
MIN_GAP = 3.0

BAND_START_GAP = 160.0
BAND_HEADER_GAP = 20.0
BAND_MAX_HEADER_ROWS = 4
BAND_TOLERANCE = 2.0


@dataclass(frozen=True)
class Word:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    severity: str = "warning"


@dataclass(frozen=True)
class HeaderCell:
    text: str
    start: int
    end: int
    bbox: tuple[float, float, float, float]


@dataclass
class TableGrid:
    header_rows: list[list[HeaderCell]]
    header_labels: list[str]
    data: list[list[str]]
    cell_rects: list[list[list[float] | None]]
    bbox: list[float]
    diagnostics: list[Diagnostic] = field(default_factory=list)
    column_count: int = 0

    @property
    def row_count(self) -> int:
        return len(self.header_rows) + len(self.data)


def normalize_words(raw_words: Iterable[Sequence[Any] | Word]) -> list[Word]:
    words: list[Word] = []
    for raw in raw_words:
        if isinstance(raw, Word):
            words.append(raw)
            continue
        text = str(raw[4]).strip()
        if not text:
            continue
        words.append(
            Word(
                x0=float(raw[0]),
                y0=float(raw[1]),
                x1=float(raw[2]),
                y1=float(raw[3]),
                text=text,
            )
        )
    return words


def median_word_height(words: Sequence[Word]) -> float:
    heights = [word.height for word in words if word.height > 0]
    return float(median(heights)) if heights else 9.0


def cluster_rows(words: Sequence[Word]) -> list[list[Word]]:
    """Group words into text lines by the vertical gap between their tops."""
    items = sorted(words, key=lambda word: (word.y0, word.x0))
    rows: list[list[Word]] = []
    current: list[Word] = []
    row_top: float | None = None
    row_height = 0.0
    for word in items:
        threshold = max(MIN_ROW_GAP, row_height * ROW_GAP_RATIO)
        if current and row_top is not None and word.y0 > row_top + threshold:
            rows.append(sorted(current, key=lambda item: item.x0))
            current = []
            row_height = 0.0
        if not current:
            row_top = word.y0
            row_height = word.height
        else:
            row_height = max(row_height, word.height)
        current.append(word)
    if current:
        rows.append(sorted(current, key=lambda item: item.x0))
    return rows


def _is_numeric_token(text: str) -> bool:
    return NUMERIC_TOKEN_RE.match(text.strip()) is not None


def _row_has_numeric(row: Sequence[Word]) -> bool:
    return any(_is_numeric_token(word.text) for word in row)


def _word_runs(row: Sequence[Word], gap_tolerance: float) -> list[list[Word]]:
    items = sorted(row, key=lambda word: word.x0)
    if not items:
        return []
    runs: list[list[Word]] = [[items[0]]]
    for word in items[1:]:
        if word.x0 <= runs[-1][-1].x1 + gap_tolerance:
            runs[-1].append(word)
        else:
            runs.append([word])
    return runs


def _run_bbox(run: Sequence[Word]) -> tuple[float, float, float, float]:
    return (
        min(word.x0 for word in run),
        min(word.y0 for word in run),
        max(word.x1 for word in run),
        max(word.y1 for word in run),
    )


def _union_words_bbox(words: Sequence[Word]) -> list[float]:
    if not words:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        round(min(word.x0 for word in words), 2),
        round(min(word.y0 for word in words), 2),
        round(max(word.x1 for word in words), 2),
        round(max(word.y1 for word in words), 2),
    ]


def _slot_edges(
    data_rows: Sequence[Sequence[Word]],
    all_words: Sequence[Word],
    gap_tolerance: float,
) -> list[float]:
    intervals = sorted((word.x0, word.x1) for row in data_rows for word in row)
    if not intervals:
        intervals = sorted((word.x0, word.x1) for word in all_words)
    groups: list[list[float]] = []
    for x0, x1 in intervals:
        if groups and x0 <= groups[-1][1] + gap_tolerance:
            groups[-1][1] = max(groups[-1][1], x1)
        else:
            groups.append([x0, x1])
    if not groups:
        return []
    min_x = min(word.x0 for word in all_words)
    max_x = max(word.x1 for word in all_words)
    edges = [min(min_x, groups[0][0])]
    for left, right in zip(groups, groups[1:], strict=False):
        edges.append((left[1] + right[0]) / 2)
    edges.append(max(max_x, groups[-1][1]))
    return edges


def _slot_index(cx: float, edges: Sequence[float]) -> int:
    if len(edges) < 2:
        return 0
    index = bisect_right(edges, cx) - 1
    return max(0, min(len(edges) - 2, index))


def _split_header_count(rows: Sequence[Sequence[Word]], diagnostics: list[Diagnostic]) -> int:
    if len(rows) < 2:
        return 0
    leading = 0
    for row in rows:
        if _row_has_numeric(row):
            break
        leading += 1
    if leading == 0:
        diagnostics.append(
            Diagnostic(
                "header-not-identified",
                "no header row without numeric tokens; treating the first row as the header",
            )
        )
        return 1
    if leading >= len(rows):
        diagnostics.append(
            Diagnostic(
                "header-not-identified",
                "no numeric data row found; treating the first row as the header",
            )
        )
        return 1
    return leading


def _infer_span(
    run: Sequence[Word],
    center_slot: int,
    edges: Sequence[float],
    column_count: int,
    min_slot: int,
    max_slot: int,
) -> tuple[int, int]:
    """Contiguous slot range the run covers.

    A centred span label can be narrower than the columns it labels, so the
    run box is grown by three quarters of a median slot width and a slot is
    included when at least half of its band is overlapped.  This keeps a
    single-column label out of its neighbour while capturing a centred parent
    over several columns.
    """
    run_x0, _, run_x1, _ = _run_bbox(run)
    widths = [edges[index + 1] - edges[index] for index in range(column_count)]
    median_width = float(median(widths)) if widths else 0.0
    expand = median_width
    expanded_x0 = run_x0 - expand
    expanded_x1 = run_x1 + expand
    covered: list[int] = []
    for index in range(column_count):
        band_x0 = edges[index]
        band_x1 = edges[index + 1]
        band_width = band_x1 - band_x0
        overlap = min(expanded_x1, band_x1) - max(expanded_x0, band_x0)
        if band_width > 0 and overlap >= 0.55 * band_width:
            covered.append(index)
    if not covered:
        return center_slot, center_slot
    start = max(min(covered), min_slot)
    end = min(max(covered), max_slot)
    if start > end:
        return center_slot, center_slot
    return start, end


def _build_header_cells(
    header_rows: Sequence[Sequence[Word]],
    edges: Sequence[float],
    column_count: int,
    run_gap_tolerance: float,
) -> list[list[HeaderCell]]:
    result: list[list[HeaderCell]] = []
    leaf_index = len(header_rows) - 1
    for row_index, row in enumerate(header_rows):
        runs = _word_runs(row, run_gap_tolerance)
        centers: list[int] = []
        for run in runs:
            x0, _, x1, _ = _run_bbox(run)
            centers.append(_slot_index((x0 + x1) / 2, edges))
        cells: list[HeaderCell] = []
        for run_index, run in enumerate(runs):
            text = " ".join(word.text for word in run).strip()
            bbox = _run_bbox(run)
            if row_index == leaf_index:
                start = end = centers[run_index]
            else:
                min_slot = centers[run_index - 1] + 1 if run_index > 0 else 0
                max_slot = (
                    centers[run_index + 1] - 1 if run_index + 1 < len(runs) else column_count - 1
                )
                if min_slot > centers[run_index]:
                    min_slot = centers[run_index]
                if max_slot < centers[run_index]:
                    max_slot = centers[run_index]
                start, end = _infer_span(
                    run,
                    centers[run_index],
                    edges,
                    column_count,
                    min_slot,
                    max_slot,
                )
            cells.append(HeaderCell(text=text, start=start, end=end, bbox=bbox))
        result.append(cells)
    return result


def _flatten_header_labels(
    header_cells: Sequence[Sequence[HeaderCell]],
    column_count: int,
    diagnostics: list[Diagnostic],
) -> list[str]:
    parts: list[list[tuple[str, bool]]] = [[] for _ in range(column_count)]
    for row in header_cells:
        for cell in row:
            if not cell.text:
                continue
            is_span = cell.end > cell.start
            for slot in range(cell.start, cell.end + 1):
                if all(existing != cell.text for existing, _ in parts[slot]):
                    parts[slot].append((cell.text, is_span))
    labels: list[str] = []
    for slot in range(column_count):
        pieces: list[str] = []
        previous_was_span = False
        for text, is_span in parts[slot]:
            if not pieces:
                pieces.append(text)
            else:
                separator = LABEL_SEPARATOR if previous_was_span else " "
                pieces.append(separator + text)
            previous_was_span = is_span
        label = "".join(pieces).strip()
        if not label:
            label = f"column {slot + 1}"
            diagnostics.append(
                Diagnostic(
                    "header-not-identified",
                    f"column {slot + 1} has no header text; using a fallback label",
                )
            )
        labels.append(label)
    return labels


def _cell_from_words(words: Sequence[Word]) -> tuple[str, list[float] | None]:
    if not words:
        return "", None
    ordered = sorted(words, key=lambda word: (word.x0, word.y0))
    text = " ".join(" ".join(word.text.split()) for word in ordered).strip()
    bbox = _union_words_bbox(ordered)
    return text, bbox


def _merge_rect(first: list[float] | None, second: list[float] | None) -> list[float] | None:
    if first is None:
        return second
    if second is None:
        return first
    return [
        round(min(first[0], second[0]), 2),
        round(min(first[1], second[1]), 2),
        round(max(first[2], second[2]), 2),
        round(max(first[3], second[3]), 2),
    ]


def _provisional_rows(
    data_rows: Sequence[Sequence[Word]],
    edges: Sequence[float],
    column_count: int,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for row in data_rows:
        buckets: list[list[Word]] = [[] for _ in range(column_count)]
        for word in row:
            buckets[_slot_index(word.cx, edges)].append(word)
        cells = []
        for bucket in buckets:
            text, rect = _cell_from_words(bucket)
            cells.append({"text": text, "rect": rect})
        only_first = (
            bool(cells) and bool(cells[0]["text"]) and all(not cell["text"] for cell in cells[1:])
        )
        entries.append(
            {
                "cells": cells,
                "numeric": _row_has_numeric(row),
                "only_first": only_first,
            }
        )
    return entries


def _merge_row_continuations(
    entries: list[dict[str, Any]], diagnostics: list[Diagnostic]
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for entry in entries:
        cells = entry["cells"]
        if merged and entry["only_first"] and not entry["numeric"] and merged[-1]["numeric"]:
            previous = merged[-1]["cells"][0]
            previous["text"] = f"{previous['text']} {cells[0]['text']}".strip()
            previous["rect"] = _merge_rect(previous["rect"], cells[0]["rect"])
            diagnostics.append(
                Diagnostic(
                    "row-ambiguous",
                    f"single-cell row {cells[0]['text']!r} had no numeric tokens; "
                    "merged into the row above as a wrapped label",
                )
            )
            continue
        if merged and merged[-1]["only_first"] and not merged[-1]["numeric"] and entry["numeric"]:
            previous_entry = merged.pop()
            current_first = cells[0]
            previous_text = previous_entry["cells"][0]["text"]
            current_first["text"] = f"{previous_text} {current_first['text']}".strip()
            current_first["rect"] = _merge_rect(
                previous_entry["cells"][0]["rect"], current_first["rect"]
            )
            diagnostics.append(
                Diagnostic(
                    "row-ambiguous",
                    f"single-cell row {previous_text!r} had no numeric tokens; "
                    "merged into the row below as a wrapped label",
                )
            )
        merged.append(entry)
    return merged


def build_grid(raw_words: Iterable[Sequence[Any]]) -> TableGrid | None:
    """Build the header band and data rows from word boxes."""
    words = normalize_words(raw_words)
    if not words:
        return None
    median_h = median_word_height(words)
    rows = cluster_rows(words)
    diagnostics: list[Diagnostic] = []
    header_count = _split_header_count(rows, diagnostics)
    if len(rows) >= 2 and header_count == 0:
        diagnostics.append(
            Diagnostic(
                "header-not-identified",
                "no header row could be identified; column labels use row fallbacks",
            )
        )
    header_rows = rows[:header_count]
    data_rows = rows[header_count:]
    slot_gap_tolerance = max(MIN_GAP, SLOT_GAP_RATIO * median_h)
    edges = _slot_edges(data_rows, words, slot_gap_tolerance)
    column_count = max(0, len(edges) - 1)
    if column_count == 0:
        return TableGrid(
            header_rows=[],
            header_labels=[],
            data=[],
            cell_rects=[],
            bbox=_union_words_bbox(words),
            diagnostics=diagnostics,
            column_count=0,
        )
    run_gap_tolerance = max(MIN_GAP, RUN_GAP_RATIO * median_h)
    header_cells = _build_header_cells(header_rows, edges, column_count, run_gap_tolerance)
    labels = _flatten_header_labels(header_cells, column_count, diagnostics)
    provisional = _provisional_rows(data_rows, edges, column_count)
    merged = _merge_row_continuations(provisional, diagnostics)
    data = [[cell["text"] for cell in entry["cells"]] for entry in merged]
    rects = [[cell["rect"] for cell in entry["cells"]] for entry in merged]
    return TableGrid(
        header_rows=header_cells,
        header_labels=labels,
        data=data,
        cell_rects=rects,
        bbox=_union_words_bbox(words),
        diagnostics=diagnostics,
        column_count=column_count,
    )


def _row_prose_like(row: Sequence[Word], band_width: float, gap_tolerance: float) -> bool:
    if len(row) < 5:
        return False
    ordered = sorted(row, key=lambda word: word.x0)
    for first, second in zip(ordered, ordered[1:], strict=False):
        if second.x0 - first.x1 > gap_tolerance:
            return False
    span = ordered[-1].x1 - ordered[0].x0
    return band_width > 0 and span >= 0.6 * band_width


def _row_title_like(row: Sequence[Word]) -> bool:
    if _row_has_numeric(row):
        return False
    letters = [character for word in row for character in word.text if character.isalpha()]
    if not letters:
        return False
    uppercase = sum(1 for character in letters if character.isupper())
    return uppercase / len(letters) >= 0.8


def _rows_gap(first: Sequence[Word], second: Sequence[Word]) -> float:
    first_y0 = min(word.y0 for word in first)
    first_y1 = max(word.y1 for word in first)
    second_y0 = min(word.y0 for word in second)
    second_y1 = max(word.y1 for word in second)
    return max(first_y0, second_y0) - min(first_y1, second_y1)


def _bridgeable(row: Sequence[Word], band_width: float, gap_tolerance: float) -> bool:
    return (
        len(row) <= 3
        and not _row_has_numeric(row)
        and not _row_title_like(row)
        and not _row_prose_like(row, band_width, gap_tolerance)
    )


def find_table_band(
    raw_words: Iterable[Sequence[Any]],
    caption_bbox: tuple[float, float, float, float],
    column_band: tuple[float, float],
    *,
    side: str,
    page_height: float,
) -> tuple[float, float, float, float] | None:
    """Locate the aligned table band on ``side`` (below/above) of a caption.

    Returns the table bbox (excluding caption/title lines) or ``None``.
    """
    words = normalize_words(raw_words)
    if not words:
        return None
    cap_x0, cap_y0, cap_x1, cap_y1 = caption_bbox
    band_x0, band_x1 = column_band
    window = max(80.0, page_height * 0.55)
    if side == "below":
        side_words = [
            word
            for word in words
            if band_x0 - BAND_TOLERANCE <= word.cx <= band_x1 + BAND_TOLERANCE
            and cap_y1 - BAND_TOLERANCE <= word.y0 <= cap_y1 + window
        ]
    else:
        side_words = [
            word
            for word in words
            if band_x0 - BAND_TOLERANCE <= word.cx <= band_x1 + BAND_TOLERANCE
            and cap_y0 - window <= word.y1 <= cap_y0 + BAND_TOLERANCE
        ]
    if len(side_words) < 2:
        return None
    median_h = median_word_height(side_words)
    gap_tolerance = max(6.0, RUN_GAP_RATIO * median_h)
    rows = cluster_rows(side_words)
    if side == "above":
        rows = list(reversed(rows))
    band_width = max(0.0, band_x1 - band_x0)
    grid_like = [
        len(_word_runs(row, gap_tolerance)) >= 2 and not _row_title_like(row) for row in rows
    ]
    grid_indices = [index for index, flag in enumerate(grid_like) if flag]
    if not grid_indices:
        return None
    groups: list[list[int]] = [[grid_indices[0], grid_indices[0]]]
    for index in grid_indices[1:]:
        current_end = groups[-1][1]
        if index == current_end + 1 or (
            index == current_end + 2
            and _bridgeable(rows[current_end + 1], band_width, gap_tolerance)
        ):
            groups[-1][1] = index
        else:
            groups.append([index, index])
    best_group: list[int] | None = None
    best_distance: float | None = None
    for start, end in groups:
        if sum(1 for index in range(start, end + 1) if grid_like[index]) < 2:
            continue
        group_top = min(word.y0 for row in rows[start : end + 1] for word in row)
        group_bottom = max(word.y1 for row in rows[start : end + 1] for word in row)
        distance = group_top - cap_y1 if side == "below" else cap_y0 - group_bottom
        if distance < -BAND_TOLERANCE:
            continue
        if distance > BAND_START_GAP:
            continue
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_group = [start, end]
    if best_group is None:
        return None
    start, end = best_group
    step = -1 if side == "below" else 1
    boundary = start if side == "below" else end
    added = 0
    while added < BAND_MAX_HEADER_ROWS:
        candidate_index = boundary + step
        if not 0 <= candidate_index < len(rows):
            break
        neighbour_index = start if side == "below" else end
        candidate = rows[candidate_index]
        neighbour = rows[neighbour_index]
        if _rows_gap(candidate, neighbour) > BAND_HEADER_GAP:
            break
        if (
            _row_has_numeric(candidate)
            or _row_title_like(candidate)
            or _row_prose_like(candidate, band_width, gap_tolerance)
        ):
            break
        if side == "below":
            start = candidate_index
            boundary = start
        else:
            end = candidate_index
            boundary = end
        added += 1
    selected = [word for row in rows[start : end + 1] for word in row]
    grid_obj = build_grid(selected)
    if grid_obj is None or grid_obj.column_count < 2 or not grid_obj.data:
        return None
    return (
        round(min(word.x0 for word in selected), 2),
        round(min(word.y0 for word in selected), 2),
        round(max(word.x1 for word in selected), 2),
        round(max(word.y1 for word in selected), 2),
    )
