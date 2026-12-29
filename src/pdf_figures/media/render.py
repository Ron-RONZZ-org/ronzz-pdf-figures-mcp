"""Rendering for the media service: 300 DPI default and ceiling, 2480 px width cap.

The MCP server renders at up to 600 DPI with the 48 MP / 8000 px caps in
:mod:`pdf_figures.render`.  A shared HTTP media service is called once per
figure by many callers, so it renders lighter: 300 DPI (Tesseract's accuracy
plateau) and a 2480 px width cap (the A4 width at 300 DPI).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import pymupdf
from PIL import Image

from ..detect import BBox
from ..render import preview_png, render_png
from .errors import BadRequest

DEFAULT_DPI = 300
MIN_DPI = 36
MAX_DPI = 300
MAX_WIDTH = 2480


@dataclass(frozen=True)
class MediaPng:
    png: bytes
    width: int
    height: int
    dpi: float

    @property
    def size(self) -> int:
        return len(self.png)


def clamp_dpi(dpi: int | float | None) -> int:
    """Clamp a requested DPI into [36, 300]; 300 is both the default and the ceiling."""
    if dpi is None:
        return DEFAULT_DPI
    if isinstance(dpi, bool) or not isinstance(dpi, int | float):
        raise BadRequest(f"dpi must be a number (got {dpi!r}).")
    requested = float(dpi)
    if requested != requested or requested in (float("inf"), float("-inf")):
        raise BadRequest(f"dpi must be a finite number (got {dpi!r}).")
    return max(MIN_DPI, min(int(round(requested)), MAX_DPI))


def image_size(png: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png)) as image:
        return image.width, image.height


def render_media_png(
    page: pymupdf.Page, bbox: BBox, dpi: int | float | None = DEFAULT_DPI
) -> MediaPng:
    """Render a region at the clamped DPI, then cap the width at 2480 px."""
    rendered = render_png(page, bbox, dpi=clamp_dpi(dpi))
    if rendered.width <= MAX_WIDTH:
        return MediaPng(rendered.png, rendered.width, rendered.height, rendered.dpi)
    png = preview_png(rendered.png, max_width=MAX_WIDTH)
    width, height = image_size(png)
    return MediaPng(png, width, height, rendered.dpi * width / rendered.width)
