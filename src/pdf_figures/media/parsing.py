"""Request-level helpers for the media service: value parsing, PDF opening, work slot.

Everything here is independent of the HTTP plumbing, so the handlers stay a
thin translation between HTTP and these functions.
"""

from __future__ import annotations

import base64
import binascii
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import pymupdf

from ..detect import BBox
from .errors import BadRequest, InvalidDocument

log = logging.getLogger(__name__)

# One PyMuPDF job at a time: the detector and the renderer are what hold the
# memory (the MCP image runs with mem_limit 1g for the same reason).  Requests
# queue up behind the semaphore; the client's timeout covers the wait.
_WORK_SLOTS = threading.BoundedSemaphore(1)


@contextmanager
def work_slot() -> Iterator[None]:
    """Serialise PyMuPDF work so one process holds one document at a time."""
    _WORK_SLOTS.acquire()
    try:
        yield
    finally:
        _WORK_SLOTS.release()


def open_pdf(data: bytes) -> pymupdf.Document:
    """Open PDF bytes; a body that is not a readable PDF is a 422."""
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as error:
        raise InvalidDocument(f"the request body is not a readable PDF: {error}") from error
    if document.page_count == 0:
        document.close()
        raise InvalidDocument("the PDF has no pages.")
    return document


def parse_page_range(value: str | None) -> list[int] | None:
    """Parse ``1-5,7`` into 1-based page numbers; ``None`` means every page."""
    if value is None or not value.strip():
        return None
    pages: set[int] = set()
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        start_text, separator, end_text = token.partition("-")
        try:
            start = int(start_text)
            end = int(end_text) if separator else start
        except ValueError as error:
            raise BadRequest(
                f"pages: {token!r} is not a page or a page range (expected e.g. 1-5,7)."
            ) from error
        if start < 1 or end < start:
            raise BadRequest(f"pages: {token!r} needs 1 <= start <= end.")
        pages.update(range(start, end + 1))
    if not pages:
        raise BadRequest("pages: no page numbers parsed.")
    return sorted(pages)


def decode_pdf_field(payload: dict) -> bytes:
    """Decode the ``pdf`` field of a JSON body (base64-encoded PDF bytes)."""
    value = payload.get("pdf")
    if not isinstance(value, str) or not value.strip():
        raise BadRequest("'pdf' must be a base64-encoded PDF string.")
    compact = "".join(value.split())
    try:
        data = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as error:
        raise BadRequest(f"'pdf' is not valid base64: {error}") from error
    if not data:
        raise BadRequest("'pdf' decoded to zero bytes.")
    return data


def page_field(payload: dict) -> int:
    """The required 1-based ``page`` field of a JSON body."""
    value = payload.get("page")
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadRequest(f"'page' must be a 1-based integer (got {value!r}).")
    if value < 1:
        raise BadRequest(f"'page' must be >= 1 (got {value}).")
    return value


def bbox_field(value: object, page: pymupdf.Page) -> BBox:
    """The requested region clipped to the page, or the whole page when absent."""
    page_rect = page.rect
    whole = BBox.from_any((page_rect.x0, page_rect.y0, page_rect.x1, page_rect.y1))
    if value is None:
        return whole
    if not isinstance(value, list) or len(value) != 4:
        raise BadRequest("'bbox' must be [x0, y0, x1, y1] in PDF points.")
    numbers: list[float] = []
    for entry in value:
        if isinstance(entry, bool) or not isinstance(entry, int | float):
            raise BadRequest(f"'bbox' entries must be numbers (got {entry!r}).")
        numbers.append(float(entry))
    bbox = BBox.from_any(numbers)
    if bbox.width <= 0 or bbox.height <= 0:
        raise BadRequest("'bbox' must have a positive width and height.")
    clipped = BBox(
        max(bbox.x0, whole.x0),
        max(bbox.y0, whole.y0),
        min(bbox.x1, whole.x1),
        min(bbox.y1, whole.y1),
    )
    if clipped.width <= 0 or clipped.height <= 0:
        raise BadRequest("'bbox' does not intersect the page.")
    return clipped
