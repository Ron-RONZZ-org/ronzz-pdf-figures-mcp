"""Optional on-disk cache of OCR text blocks for scanned pages.

A scanned page costs a Tesseract run per request; the media service bounds
each request to a page window so a large scanned book can be scanned across
several requests.  Caching the OCR text blocks per (PDF digest, page, langs,
dpi) lets a re-run skip pages already OCR'd and continue the window instead
of stalling on the first uncached page again.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path

from .detect import BBox, TextBlock

log = logging.getLogger(__name__)


def cache_path(cache_dir: str, key: str, page: int, langs: str, dpi: int) -> Path:
    """The cache file path for one page; the key and langs are sanitized."""
    safe_key = re.sub(r"[^a-zA-Z0-9._-]", "_", key)[:64]
    safe_langs = re.sub(r"[^a-zA-Z0-9+_-]", "_", langs) or "eng"
    return Path(cache_dir) / f"{safe_key}-p{max(1, page)}-d{max(1, dpi)}-{safe_langs}.json"


def read_blocks(
    cache_dir: str, key: str, page: int, langs: str, dpi: int
) -> list[TextBlock] | None:
    """Return the cached OCR blocks for a page, or None on a miss/error."""
    path = cache_path(cache_dir, key, page, langs, dpi)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        log.warning("OCR cache read failed for %s: %s", path, error)
        return None
    if not isinstance(raw, list):
        return None
    blocks: list[TextBlock] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        bbox = entry.get("bbox")
        text = entry.get("text")
        size = entry.get("size")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not isinstance(text, str)
            or not isinstance(size, int | float)
        ):
            continue
        try:
            blocks.append(TextBlock(BBox.from_any(bbox), text, float(size)))
        except (TypeError, ValueError):
            continue
    return blocks


def write_blocks(
    cache_dir: str,
    key: str,
    page: int,
    langs: str,
    dpi: int,
    blocks: list[TextBlock],
) -> None:
    """Atomically write OCR blocks; failures are logged and ignored."""
    path = cache_path(cache_dir, key, page, langs, dpi)
    payload = [
        {"bbox": block.bbox.to_list(), "text": block.text, "size": block.size}
        for block in blocks
    ]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=".ocr-", suffix=".json", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            os.replace(temp_name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temp_name)
            raise
    except OSError as error:
        log.warning("OCR cache write failed for %s: %s", path, error)
