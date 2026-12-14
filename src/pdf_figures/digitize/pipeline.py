"""Orchestrate a digitisation: image → frame → axes → marks → IR + overlay + report."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
import pytesseract
from PIL import Image, ImageOps

from ..errors import ChartExtractionError
from .axes import AxisCalibration, PlotRect, calibrate_axis, find_plot_rect
from .image import Raster, load_raster, raster_from_image
from .ir import IROptions, build_ir, tool_version, write_ir
from .marks import BarCandidate, analyse_marks, trace_series
from .overlay import draw_overlay

OUTPUT_DIR = Path(os.environ.get("PDF_FIGURES_OUTPUT_DIR", "/figures"))

_SLUG_RE = re.compile(r"[^a-z0-9]+")


@dataclass(slots=True)
class DigitizeResult:
    ir: dict[str, Any]
    ir_path: str
    overlay_path: str
    report: dict[str, Any]


def _slug(value: str) -> str:
    return _SLUG_RE.sub("-", value.strip().lower()).strip("-") or "chart"


def _rect_from_hint(hint: object) -> PlotRect | None:
    if not isinstance(hint, list) or len(hint) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in hint)
    except (TypeError, ValueError):
        return None
    return PlotRect(x0=x0, y0=y0, x1=x1, y1=y1)


def _contiguous(rects: list[tuple[float, float, float, float]]) -> bool:
    """True when adjacent bars touch (within antialiasing): a histogram, not a bar chart."""
    ordered = sorted(rects, key=lambda item: item[0])
    if len(ordered) < 2:
        return False
    widths = sorted(rect[2] - rect[0] for rect in ordered)
    median_width = widths[len(widths) // 2]
    tolerance = max(2.0, 0.08 * max(1.0, median_width))
    return all(
        next_rect[0] - prev_rect[2] <= tolerance
        for prev_rect, next_rect in zip(ordered, ordered[1:], strict=False)
    )


def _read_category_label(raster: Raster, rect: PlotRect, center_x: float) -> str:
    """OCR the category label under one bar/category centre."""
    top = min(raster.height - 1, int(rect.y1) + 3)
    bottom = min(raster.height, top + 36)
    half = 42
    left = max(0, int(center_x) - half)
    right = min(raster.width, int(center_x) + half)
    crop = raster.rgb[top:bottom, left:right]
    if crop.size == 0:
        return ""
    image = ImageOps.autocontrast(Image.fromarray(crop).convert("L"))
    scale = max(2, int(round(56 / max(1, image.height))))
    image = image.resize((image.width * scale, image.height * scale), Image.Resampling.LANCZOS)
    try:
        text = pytesseract.image_to_string(image, config="--psm 7")
    except pytesseract.TesseractNotFoundError as exc:
        raise ChartExtractionError(
            "category labels could not be read (Tesseract is not installed); "
            "pass hints.x.categories in draw order"
        ) from exc
    return " ".join(text.split()).strip()


def _category_centres(bars: list[BarCandidate]) -> list[float]:
    """One x centre per category; grouped bars of each category average to its centre."""
    ordered = sorted(bars, key=lambda item: min(box[0] for box in item.rects))
    count = max(len(item.rects) for item in ordered)
    if any(len(item.rects) != count for item in ordered):
        raise ChartExtractionError(
            "bar series have different bar counts; grouped bars need one bar per series "
            "per category"
        )
    sorted_rects = [sorted(item.rects, key=lambda box: box[0]) for item in ordered]
    return [
        sum((rects[index][0] + rects[index][2]) / 2.0 for rects in sorted_rects) / len(sorted_rects)
        for index in range(count)
    ]


def _bar_categories(
    raster: Raster,
    rect: PlotRect,
    bars: list[BarCandidate],
    supplied: list[str] | None,
) -> tuple[list[str], int]:
    centres = _category_centres(bars)
    if supplied is not None:
        if len(supplied) != len(centres):
            raise ChartExtractionError(
                f"hints.x.categories supplied {len(supplied)} labels but {len(centres)} "
                "bar categories were found"
            )
        return supplied, 0
    labels: list[str] = []
    missing = 0
    for index, centre in enumerate(centres):
        text = _read_category_label(raster, rect, centre)
        if not text:
            missing += 1
            text = str(index + 1)
        labels.append(text)
    return labels, missing


def _load(path: Path, hints: dict[str, Any]) -> tuple[Raster, str]:
    """A raster for a PNG/JPEG, or for a page rendered out of a PDF."""
    if path.suffix.lower() == ".pdf":
        page_number = int(hints.get("page", 1))
        with pymupdf.open(path) as document:
            if not 1 <= page_number <= document.page_count:
                raise ChartExtractionError(
                    f"page {page_number} is outside the PDF (1–{document.page_count})"
                )
            page = document[page_number - 1]
            pixmap = page.get_pixmap(dpi=200)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return raster_from_image(image), f"pdf-p{page_number}"
    with Image.open(path) as opened:
        opened.verify()
    return load_raster(path), "raster"


def digitize(
    path: Path,
    *,
    hints: dict[str, Any] | None = None,
    mode: str = "auto",
    output_dir: Path = OUTPUT_DIR,
    stem: str | None = None,
) -> DigitizeResult:
    """Recover a chart from an image (or a PDF page) and write its IR and overlay.

    ``hints`` is the caller's correction channel — tick values the OCR could not read, the
    plot rectangle, the axis scale, the labels and the series names. It never changes what is
    detected; it only replaces a stage's guess with a fact.
    """
    hints = hints or {}
    if mode not in ("auto", "points", "trace"):
        raise ChartExtractionError(f"unknown mode {mode!r}; use auto, points or trace")
    if not path.is_file():
        raise ChartExtractionError(f"{path} does not exist or is not a file")

    raster, kind = _load(path, hints)
    rect = _rect_from_hint(hints.get("plot_rect")) or find_plot_rect(raster.ink)
    options = IROptions.from_hints(hints)
    marks = analyse_marks(raster, rect)
    notes = list(marks.notes)
    x_axis: AxisCalibration | None = None

    if marks.bars:
        y_axis = calibrate_axis(raster, rect, name="y", hints=hints.get("y"))  # type: ignore[arg-type]
        chart_kind = options.chart_kind
        if chart_kind not in ("bar", "histogram"):
            largest = max(marks.bars, key=lambda candidate: candidate.count)
            chart_kind = "histogram" if _contiguous(largest.rects) else "bar"
        options.chart_kind = chart_kind
        if chart_kind == "histogram":
            x_axis = calibrate_axis(raster, rect, name="x", hints=hints.get("x"))  # type: ignore[arg-type]
            if len(marks.bars) > 1:
                notes.append(
                    "multiple colours found in a histogram; only the largest bar series was used"
                )
        else:
            options.categories, missing = _bar_categories(
                raster, rect, marks.bars, options.categories
            )
            if missing:
                notes.append(
                    f"{missing} bar category label(s) were not read; supply hints.x.categories"
                )
    else:
        x_axis = calibrate_axis(raster, rect, name="x", hints=hints.get("x"))  # type: ignore[arg-type]
        y_axis = calibrate_axis(raster, rect, name="y", hints=hints.get("y"))  # type: ignore[arg-type]
        if not marks.series:
            raise ChartExtractionError(
                "no data marks were found inside the plot area. The frame and axes were read, "
                "but every blob was rejected as text, a rule or noise; pass hints.plot_rect to "
                "correct the frame, or crop the figure to the plot."
            )
        if mode == "trace":
            for candidate in marks.series:
                if candidate.mask is None:
                    continue
                traced = trace_series(candidate.mask, rect)
                if len(traced) >= 20:
                    candidate.points = traced
                    candidate.mode = "trace"

    source = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "kind": "pdf" if kind.startswith("pdf") else "raster",
        "mode": (
            "bars"
            if marks.bars
            else ("trace" if all(item.mode == "trace" for item in marks.series) else "points")
        ),
        "width": raster.width,
        "height": raster.height,
        "plot_rect": rect.as_list(),
    }
    ir = build_ir(
        source=source,
        rect=rect,
        x_axis=x_axis,
        y_axis=y_axis,
        series=marks.series,
        fits=marks.fits,
        options=options,
        bars=marks.bars if marks.bars else None,
    )

    name = _slug(stem or path.stem)
    ir_path = write_ir(ir, output_dir / f"{name}-chart-ir.json")
    overlay_path = draw_overlay(
        raster,
        rect,
        x_axis,
        y_axis,
        marks.series,
        output_dir / f"{name}-overlay.png",
        bars=marks.bars if marks.bars else None,
    )

    unresolved: list[str] = []
    if not options.x_label:
        unresolved.append("x-axis title was not read; supply hints.x.label")
    if not options.y_label:
        unresolved.append("y-axis title was not read; supply hints.y.label")
    if not options.series_names:
        unresolved.append("series names were not read; supply hints.series in series order")
    if marks.fits and not options.legend:
        unresolved.append("a straight line was detected; its name was not read (fit label assumed)")
    if x_axis is not None:
        unresolved.extend(x_axis.notes)
    unresolved.extend(y_axis.notes)
    unresolved.extend(notes)

    bars_count = sum(item.count for item in marks.bars)
    report = {
        "contract": "chart-ir/1",
        "tool": "figures-mcp",
        "tool_version": tool_version(),
        "chart_kind": ir["chart"]["kind"],
        "stages": {
            "frame": "ok",
            "x_axis": "ok" if x_axis is None else ("partial" if x_axis.partial else "ok"),
            "y_axis": "partial" if y_axis.partial else "ok",
            "marks": "ok",
        },
        "counts": {
            "series": len(ir["series"]),
            "points": sum(item.count for item in marks.series) + bars_count,
            "bars": bars_count,
            "fits": len(marks.fits),
        },
        "calibration": {
            "x": (None if x_axis is None else {"scale": x_axis.scale, "rms": round(x_axis.rms, 6)}),
            "y": {"scale": y_axis.scale, "rms": round(y_axis.rms, 6)},
        },
        "rejected": marks.rejected,
        "unresolved": unresolved,
    }
    return DigitizeResult(
        ir=ir,
        ir_path=str(ir_path),
        overlay_path=str(overlay_path) if overlay_path else "",
        report=report,
    )
