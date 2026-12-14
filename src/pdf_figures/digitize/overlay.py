"""A single picture of what the extractor saw — the review artifact.

The agent should verify one overlay, not forty crops: the frame it found, the ticks it read, and
every mark it kept, drawn on the source. A mark that is in the wrong place is visible at a
glance; a calibration that slipped is visible as marks sitting off their dots.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .axes import AxisCalibration, PlotRect
from .image import Raster
from .marks import BarCandidate, SeriesCandidate

_LABEL = (34, 139, 34)
_TICK = (30, 90, 200)
_RING = (20, 20, 20)


def draw_overlay(
    raster: Raster,
    rect: PlotRect,
    x_axis: AxisCalibration | None,
    y_axis: AxisCalibration,
    series: list[SeriesCandidate],
    target: Path,
    *,
    bars: list[BarCandidate] | None = None,
) -> Path:
    image = Image.fromarray(raster.rgb.copy())
    draw = ImageDraw.Draw(image)
    draw.rectangle([rect.x0, rect.y0, rect.x1, rect.y1], outline=_LABEL, width=2)
    for tick in y_axis.ticks:
        draw.line([(rect.x0 - 5, tick.position), (rect.x0 + 2, tick.position)], fill=_TICK, width=1)
    if x_axis is not None:
        for tick in x_axis.ticks:
            draw.line(
                [(tick.position, rect.y1 - 2), (tick.position, rect.y1 + 5)], fill=_TICK, width=1
            )
    for candidate in series:
        for px, py in candidate.points:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], outline=candidate.colour, width=2)
            draw.ellipse([px - 1, py - 1, px + 1, py + 1], fill=_RING)
    for bar_candidate in bars or []:
        for left, top, right, bottom in bar_candidate.rects:
            draw.rectangle([left, top, right, bottom], outline=bar_candidate.colour, width=2)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", optimize=True)
    return target
