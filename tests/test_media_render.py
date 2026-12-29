"""DPI clamping and the 2480 px width cap of the media renderer."""

from __future__ import annotations

import io

import pymupdf
import pytest
from PIL import Image

from pdf_figures.detect import BBox
from pdf_figures.media.errors import BadRequest
from pdf_figures.media.render import (
    DEFAULT_DPI,
    MAX_DPI,
    MAX_WIDTH,
    MIN_DPI,
    clamp_dpi,
    render_media_png,
)


def test_dpi_default_and_ceiling() -> None:
    assert DEFAULT_DPI == 300
    assert MAX_DPI == 300
    assert clamp_dpi(None) == 300
    assert clamp_dpi(150) == 150
    assert clamp_dpi(600) == MAX_DPI
    assert clamp_dpi(1) == MIN_DPI


@pytest.mark.parametrize("value", ["300", True, float("nan"), float("inf")])
def test_dpi_rejects_non_numbers(value: object) -> None:
    with pytest.raises(BadRequest):
        clamp_dpi(value)  # type: ignore[arg-type]


def test_wide_region_is_capped_to_2480_px() -> None:
    with pymupdf.open() as document:
        page = document.new_page(width=1200, height=100)
        page.draw_rect(pymupdf.Rect(10, 10, 1190, 90), color=(0, 0, 0), width=2)
        rendered = render_media_png(page, BBox(0, 0, 1200, 100), dpi=300)
    assert rendered.width == MAX_WIDTH
    assert rendered.height == 207
    # 1200 pt at 300 DPI would be 5000 px; the cap scales the effective DPI down.
    assert rendered.dpi < 300
    with Image.open(io.BytesIO(rendered.png)) as image:
        assert (image.width, image.height) == (rendered.width, rendered.height)


def test_figure_render_stays_at_300_dpi(fixtures) -> None:
    with pymupdf.open(fixtures["raster"]) as document:
        page = document[0]
        xref = page.get_images(full=True)[0][0]
        image = BBox.from_any(page.get_image_rects(xref)[0])
        rendered = render_media_png(page, image, dpi=300)
    assert rendered.png.startswith(b"\x89PNG")
    assert 0 < rendered.width <= MAX_WIDTH
    assert rendered.dpi == pytest.approx(300.0, abs=0.5)
