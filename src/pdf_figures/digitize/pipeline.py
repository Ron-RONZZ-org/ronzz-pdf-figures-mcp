"""Orchestrate a digitisation: image → frame → axes → marks → IR + overlay + report."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from ..errors import ChartExtractionError
from .axes import PlotRect, calibrate_axis, find_plot_rect
from .image import Raster, load_raster, raster_from_image
from .ir import IROptions, build_ir, tool_version, write_ir
from .marks import analyse_marks, trace_series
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
    x_axis = calibrate_axis(raster, rect, name="x", hints=hints.get("x"))  # type: ignore[arg-type]
    y_axis = calibrate_axis(raster, rect, name="y", hints=hints.get("y"))  # type: ignore[arg-type]
    marks = analyse_marks(raster, rect)
    if not marks.series:
        raise ChartExtractionError(
            "no data marks were found inside the plot area. The frame and axes were read, but "
            "every blob was rejected as text, a rule or noise; pass hints.plot_rect to correct "
            "the frame, or crop the figure to the plot."
        )
    if mode == "trace":
        for candidate in marks.series:
            if candidate.mask is None:
                continue
            traced = trace_series(candidate.mask, rect)
            if len(traced) >= 20:
                candidate.points = traced
                candidate.mode = "trace"

    options = IROptions.from_hints(hints)
    source = {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "kind": "pdf" if kind.startswith("pdf") else "raster",
        "mode": "trace" if all(item.mode == "trace" for item in marks.series) else "points",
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
    )

    name = _slug(stem or path.stem)
    ir_path = write_ir(ir, output_dir / f"{name}-chart-ir.json")
    overlay_path = draw_overlay(
        raster, rect, x_axis, y_axis, marks.series, output_dir / f"{name}-overlay.png"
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
    unresolved.extend(x_axis.notes)
    unresolved.extend(y_axis.notes)
    unresolved.extend(marks.notes)

    report = {
        "contract": "chart-ir/1",
        "tool": "figures-mcp",
        "tool_version": tool_version(),
        "stages": {
            "frame": "ok",
            "x_axis": "ok" if not x_axis.notes else "partial",
            "y_axis": "ok" if not y_axis.notes else "partial",
            "marks": "ok",
        },
        "counts": {
            "series": len(marks.series),
            "points": sum(item.count for item in marks.series),
            "fits": len(marks.fits),
        },
        "calibration": {
            "x": {"scale": x_axis.scale, "rms": round(x_axis.rms, 6)},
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
