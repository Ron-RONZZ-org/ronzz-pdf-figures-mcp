"""Finding the frame, the ticks, and the scale of a chart drawn in an image.

The pipeline is the one the CHART-Infographics competition decomposes (axis analysis, then
raw data): locate the plot rectangle from the two long axis rules, find the tick positions from
the ink just outside it, read their labels with Tesseract, and fit pixels to values. The fit is
what turns the scatter of marks into numbers, so its residual is reported rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytesseract
from PIL import Image, ImageOps

from ..errors import ChartExtractionError
from .image import Raster

# A spine is a straight rule at least this fraction of the way across the image. Below it, a
# row of adjacent markers or a dense legend would read as an axis.
SPINE_FRACTION = 0.25

# The label band. Wide enough for a five-digit tick and a `10⁻⁹` note, narrow enough that the
# plot's own data never leaks into the projection.
Y_LABEL_BAND = 18
X_LABEL_BAND = 12

_OCR_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789.,eE-+− -c classify_bln_numeric_mode=1"

_NUMBER_ODDITIES = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "O": "0",
        "o": "0",
        "l": "1",
        "I": "1",
        "|": "1",
    }
)


@dataclass(frozen=True, slots=True)
class PlotRect:
    """The data area, in image pixels. ``x1``/``y1`` are exclusive."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    def contains(self, x: float, y: float, margin: float = 2.0) -> bool:
        return (
            self.x0 + margin <= x <= self.x1 - margin and self.y0 + margin <= y <= self.y1 - margin
        )

    def as_list(self) -> list[float]:
        return [round(self.x0, 1), round(self.y0, 1), round(self.x1, 1), round(self.y1, 1)]


@dataclass(slots=True)
class Tick:
    """One tick: where it is, what it reads, and what that number is worth."""

    position: float
    text: str = ""
    value: float | None = None
    ocr_filled: bool = False


@dataclass(slots=True)
class AxisCalibration:
    """Pixels to values, and how well the ticks agree with the line through them."""

    name: str
    scale: str
    ticks: list[Tick]
    slope: float
    intercept: float
    rms: float
    notes: list[str] = field(default_factory=list)
    partial: bool = False
    """True when a value had to be inferred (an unreadable label) or the fit is poor."""

    def value_at(self, position: float) -> float:
        """The value at a pixel position, on whichever scale was fitted."""
        raw = self.slope * position + self.intercept
        return float(10.0**raw) if self.scale == "log" else float(raw)

    @property
    def values(self) -> list[float]:
        return [tick.value for tick in self.ticks if tick.value is not None]


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Half-open index ranges where ``flags`` is True, merged across a one-sample hole."""
    if not flags.any():
        return []
    padded = np.concatenate(([False], flags.astype(bool), [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    spans = list(zip(edges[0::2], edges[1::2], strict=True))
    merged: list[tuple[int, int]] = []
    for start, stop in spans:
        if merged and start - merged[-1][1] <= 1:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return merged


def _longest_run(flags: np.ndarray) -> tuple[int, int, int]:
    runs = _runs(flags)
    if not runs:
        return (0, 0, 0)
    start, stop = max(runs, key=lambda span: span[1] - span[0])
    return (stop - start, start, stop)


def find_plot_rect(ink: np.ndarray) -> PlotRect:
    """The plot rectangle, from the longest vertical and horizontal rules in the image.

    A chart's frame is the two spines — the left rule running down the value axis and the
    bottom rule running along the other. Neither has to span the image (the axis only spans
    the plot), which is why this measures the LONGEST CONTINUOUS RUN in each column and row
    rather than a whole-column ink count: a column of plotted points is not a line, and a
    line of points is not a spine.
    """
    height, width = ink.shape
    columns = np.array([_longest_run(ink[:, x])[0] for x in range(width)])
    rows = np.array([_longest_run(ink[y, :])[0] for y in range(height)])
    min_column = max(24, int(SPINE_FRACTION * height))
    min_row = max(24, int(SPINE_FRACTION * width))

    vertical = np.flatnonzero(columns >= min_column)
    horizontal = np.flatnonzero(rows >= min_row)
    if vertical.size == 0 or horizontal.size == 0:
        raise ChartExtractionError(
            "no axis frame found: no column or row of the image is a straight rule long enough "
            f"to be a spine (need {min_column}px of continuous ink in a column, {min_row}px in a "
            "row). Crop the image to the plot, or pass hints.plot_rect."
        )

    # The bottom spine is the lowest long horizontal rule; a title underline or a legend rule
    # above it is not the frame. Among candidates, prefer the one that reaches furthest right.
    bottom = max(horizontal, key=lambda y: (rows[y], y))
    run, left, right = _longest_run(ink[bottom, :])
    del run

    # The left spine is the long vertical rule nearest the left end of the bottom one, below
    # the midpoint. A right-hand value axis (the uncommon style) still yields a frame.
    candidates = [x for x in vertical if x <= max(left + 6, width * 0.5)]
    left_spine = min(candidates, key=lambda x: abs(x - left)) if candidates else int(left)
    run, top, bottom_of_rule = _longest_run(ink[:, left_spine])
    del run
    top = min(top, int(bottom) - 1)
    bottom_of_rule = max(bottom_of_rule, int(bottom) + 1)

    rect = PlotRect(
        x0=float(left_spine),
        y0=float(top),
        x1=float(right),
        y1=float(bottom),
    )
    if rect.width < 40 or rect.height < 40:
        raise ChartExtractionError(
            f"the detected plot area is too small ({rect.width:.0f}×{rect.height:.0f}px); "
            "crop the figure to the chart or pass hints.plot_rect."
        )
    return rect


def _tick_positions(raster: Raster, rect: PlotRect, axis: str) -> list[float]:
    """Tick rows (y) or columns (x) from the ink in the label band outside the plot."""
    ink = raster.ink
    if axis == "y":
        lo = max(0, int(rect.x0) - Y_LABEL_BAND)
        # A tick sits ON the axis end as often as inside it, so the band reaches a couple of
        # rows past both ends; otherwise the first and last tick are silently lost.
        top = max(0, int(rect.y0) - 2)
        bottom = min(ink.shape[0], int(rect.y1) + 3)
        band = ink[top:bottom, lo : max(lo + 1, int(rect.x0) - 2)]
        profile = band.any(axis=1)
        offset = float(top)
    else:
        lo = int(rect.y1) + 2
        hi = min(ink.shape[0], lo + X_LABEL_BAND)
        left = max(0, int(rect.x0) - 2)
        right = min(ink.shape[1], int(rect.x1) + 3)
        band = ink[lo:hi, left:right]
        profile = band.any(axis=0)
        offset = float(left)
    found = []
    for start, stop in _runs(profile):
        if 1 <= stop - start <= 26:
            found.append(offset + (start + stop - 1) / 2.0)
    return found


def _read_crop(image: Image.Image) -> str:
    image = ImageOps.autocontrast(image)
    scale = max(2, int(round(64 / max(1, image.height))))
    image = image.resize((image.width * scale, image.height * scale), Image.Resampling.LANCZOS)
    text = pytesseract.image_to_string(image, config=_OCR_CONFIG)
    return " ".join(text.split()).strip()


def _ocr_tick(raster: Raster, rect: PlotRect, position: float, axis: str) -> str:
    """Read one tick's label. Small crops are upscaled; Tesseract needs the pixels it lacks.

    A value axis is often exported with its tick labels ROTATED (PowerPoint prints them
    bottom-to-top), which reads as noise upright. Each crop is therefore also tried rotated
    both ways, and the first orientation that parses as a number wins; the upright reading is
    preferred when several do.
    """
    rgb = raster.rgb
    if axis == "y":
        left = max(0, int(rect.x0) - Y_LABEL_BAND)
        # A rotated label is as TALL as its text is long (a four-digit decade is ~30 px), so
        # the crop reaches well past the tick while staying clear of the neighbour 80 px away.
        crop = rgb[
            max(0, int(position) - 18) : int(position) + 19,
            left : max(left + 1, int(rect.x0) - 3),
        ]
    else:
        top = int(rect.y1) + 2
        crop = rgb[
            top : int(rect.y1) + X_LABEL_BAND,
            max(0, int(position) - 28) : int(position) + 28,
        ]
    if crop.size == 0:
        return ""
    upright = Image.fromarray(crop).convert("L")
    readings = [_read_crop(upright)]
    for angle in (270, 90):
        readings.append(_read_crop(upright.rotate(angle, expand=True)))
    for text in readings:
        if _parse_number(text) is not None:
            return text
    return readings[0]


def _parse_number(text: str) -> float | None:
    cleaned = text.translate(_NUMBER_ODDITIES).replace(" ", "").strip(".·")
    if not cleaned:
        return None
    if cleaned.count(",") == 1 and "." not in cleaned:
        cleaned = cleaned.replace(",", ".")
    else:
        cleaned = cleaned.replace(",", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def _power_of_ten(value: float | None) -> int | None:
    """The exponent when ``value`` is within 5 % of a power of ten, else None."""
    if value is None or value <= 0:
        return None
    exponent = round(float(np.log10(value)))
    return exponent if abs(value / (10.0**exponent) - 1.0) <= 0.05 else None


def _decode_decades(
    positions: list[float], values: list[float | None], axis: str
) -> list[float] | None:
    """Decode uniformly spaced ticks as a decade ladder, anchored on what OCR did read.

    A scientific log axis is usually 1·10ⁿ, 10·10ⁿ, … at EQUAL spacing — and at six pixels of
    text OCR will misread two labels in three. The spacing is the evidence that survives: when
    the ticks are evenly spaced and one label is (nearly) a power of ten, the ladder follows
    arithmetically. A 1/2/5 ladder is not evenly spaced, so this cannot fire on one.
    """
    if len(positions) < 3:
        return None
    gaps = np.diff(np.asarray(positions))
    if gaps.std() / max(abs(gaps.mean()), 1e-9) > 0.08:
        return None
    anchors = [(index, _power_of_ten(value)) for index, value in enumerate(values)]
    anchors = [(index, exponent) for index, exponent in anchors if exponent is not None]
    if not anchors:
        return None
    index, exponent = max(anchors, key=lambda item: abs(item[1]))
    # A value axis is read upward: its rows run top-to-bottom, so the exponent FALLS with the
    # pixel position. A category/numeric x runs left-to-right and rises.
    step = -1 if axis == "y" else 1
    return [10.0 ** (exponent + step * (slot - index)) for slot in range(len(positions))]


def _fit(positions: list[float], values: list[float], scale: str) -> tuple[float, float, float]:
    targets = np.log10(np.asarray(values)) if scale == "log" else np.asarray(values)
    slope, intercept = np.polyfit(np.asarray(positions), targets, 1)
    residual = targets - (slope * np.asarray(positions) + intercept)
    return float(slope), float(intercept), float(np.sqrt(np.mean(residual**2)))


def _choose_scale(positions: list[float], values: list[float]) -> str:
    """Log when the ticks span decades and a log line through them is straight.

    Three ticks fit both hypotheses exactly, so the span is the deciding evidence: a value
    axis that crosses two orders of magnitude is a log axis in every real figure, and one
    that does not is linear. The caller can always override this with a hint.
    """
    positive = [value for value in values if value > 0]
    if len(positive) < 3 or len(positive) != len(values):
        return "linear"
    span = max(positive) / min(positive)
    if span < 50:
        return "linear"
    _, _, log_rms = _fit(positions, values, "log")
    _, _, linear_rms = _fit(positions, values, "linear")
    log_range = float(np.log10(max(values)) - np.log10(min(values))) or 1.0
    linear_range = float(max(values) - min(values)) or 1.0
    better = log_rms / log_range
    return "log" if better < 0.02 and better < linear_rms / linear_range else "linear"


def calibrate_axis(
    raster: Raster,
    rect: PlotRect,
    *,
    name: str,
    hints: dict[str, object] | None = None,
) -> AxisCalibration:
    """Read one axis: positions, labels, scale, and the line from pixels to values."""
    hints = hints or {}
    positions = _tick_positions(raster, rect, name)
    if len(positions) < 3:
        raise ChartExtractionError(
            f"the {name} axis has {len(positions)} readable tick positions; at least three are "
            "needed to calibrate it. Crop the tick labels into the image, or pass "
            f"hints.{name}.ticks."
        )

    explicit = hints.get("ticks")
    ticks: list[Tick] = []
    hinted = False
    if isinstance(explicit, list) and len(explicit) == len(positions):
        # Positions run top-to-bottom or left-to-right; the caller states values in increasing
        # order, which is the direction the axis READS. A value axis therefore pairs its
        # ascending values with its descending pixel rows.
        hinted = True
        ordered = list(explicit) if name == "x" else list(reversed(explicit))
        for position, value in zip(positions, ordered, strict=True):
            ticks.append(Tick(position=position, text=str(value), value=float(value)))
    else:
        for position in positions:
            text = _ocr_tick(raster, rect, position, name)
            ticks.append(Tick(position=position, text=text, value=_parse_number(text)))

    decoded = None if hinted else _decode_decades(positions, [tick.value for tick in ticks], name)
    if decoded is not None:
        for tick, value in zip(ticks, decoded, strict=True):
            tick.value = value
        notes = "tick values decoded as a decade ladder from the evenly spaced ticks"
    else:
        notes = ""

    known_positions = [tick.position for tick in ticks if tick.value is not None]
    known_values = [tick.value for tick in ticks if tick.value is not None]
    if len(known_positions) < 2:
        raise ChartExtractionError(
            f"the {name} axis labels could not be read ({len(known_positions)} of "
            f"{len(ticks)} parsed). Crop the labels larger, or pass hints.{name}.ticks with the "
            "values in order."
        )

    hint_scale = hints.get("scale")
    scale = (
        str(hint_scale)
        if hint_scale in ("linear", "log")
        else _choose_scale(known_positions, known_values)
    )
    if scale == "log" and any(value <= 0 for value in known_values):
        raise ChartExtractionError(
            f"the {name} axis was read as logarithmic but has a non-positive label "
            f"({min(known_values)}); pass hints.{name}.scale='linear' if it is not."
        )

    slope, intercept, rms = _fit(known_positions, known_values, scale)
    calibration = AxisCalibration(
        name=name, scale=scale, ticks=ticks, slope=slope, intercept=intercept, rms=rms
    )
    filled = 0
    for tick in ticks:
        if tick.value is None:
            tick.value = calibration.value_at(tick.position)
            tick.ocr_filled = True
            filled += 1
    if filled:
        calibration.notes.append(
            f"{filled} {name}-tick label(s) were unreadable and were filled from the fitted scale"
        )
    if notes:
        calibration.notes.append(f"{name}-axis {notes}")
    if filled:
        calibration.partial = True
    if rms > 0.02:
        calibration.notes.append(f"{name}-axis calibration residual is high ({rms:.3g})")
        calibration.partial = True
    return calibration
