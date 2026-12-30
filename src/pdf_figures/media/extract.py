"""Batched rendering of a document's media candidates (/v1/extract).

Candidates are rendered page by page at the service ceiling (300 DPI, 2480 px
wide) and returned as base64 PNGs.  The batch stops on a page boundary and
reports ``next_page`` so a caller resuming from that page never repeats a
candidate; a page that alone exceeds the budget is cut at ``max_items`` and
the caller is pointed at /v1/detect + /v1/render for the remainder.
"""

from __future__ import annotations

import base64

import pymupdf

from ..inventory import build_inventory
from .items import media_item
from .parsing import work_slot
from .render import MAX_DPI, render_media_png


def extract_document(
    document: pymupdf.Document,
    pages: list[int],
    *,
    ocr: str,
    ocr_langs: str,
    max_items: int,
    ocr_dpi: int = 300,
    ocr_cache_dir: str = "",
    ocr_cache_key: str = "",
) -> tuple[list[dict], int | None, list[int], list[str]]:
    """Render candidates page by page up to ``max_items``.

    Returns ``(items, next_page, scanned_pages, notes)``; ``next_page`` is the
    first page that was not rendered (``None`` when the range is exhausted).
    """
    items: list[dict] = []
    scanned: list[int] = []
    notes: list[str] = []
    next_page: int | None = None

    for position, page_number in enumerate(pages):
        with work_slot():
            inventory = build_inventory(document, [page_number], ocr=ocr, ocr_langs=ocr_langs)
        scanned.extend(inventory.scanned_pages)
        notes.extend(inventory.notes)
        candidates = inventory.candidates

        truncated_page = False
        if len(items) + len(candidates) > max_items:
            if items:
                next_page = page_number
                break
            truncated_page = True
            notes.append(
                f"page {page_number} has {len(candidates)} candidates, more than "
                f"max_items={max_items}; {len(candidates) - max_items} were not rendered — "
                f"fetch them with /v1/detect?pages={page_number} and /v1/render."
            )
            candidates = candidates[:max_items]

        for candidate in candidates:
            with work_slot():
                rendered = render_media_png(
                    document[candidate.page - 1], candidate.bbox, dpi=MAX_DPI
                )
            item = media_item(candidate)
            item.update(
                {
                    "png": base64.b64encode(rendered.png).decode("ascii"),
                    "width": rendered.width,
                    "height": rendered.height,
                    "dpi": round(rendered.dpi, 1),
                    "bytes": rendered.size,
                }
            )
            items.append(item)

        if truncated_page:
            next_page = pages[position + 1] if position + 1 < len(pages) else None
            break

    return items, next_page, scanned, notes
