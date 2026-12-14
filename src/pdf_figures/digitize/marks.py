"""Turning coloured blobs into data series.

The shape filters are the whole argument: a mark is a small, compact, round blob; a glyph is
not round; a leader line is long; a gridline is long AND axis-aligned; a fitted line is long,
diagonal and straight. Each of those is measured, not guessed, so a rejection can be reported
with the number that rejected it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .axes import PlotRect
from .image import Raster, blob_properties, colour_clusters

# A mark's box is at most this many pixels on a side in a normal figure. Larger, and it is
# text, a legend swatch, a panel border or a scanned blemish.
MARKER_BOX = 18

# A blob is round enough to be a marker at this circularity (4πA/P²). A square is 0.785, a
# diamond 0.5, a digit typically below 0.3.
MIN_CIRCULARITY = 0.35

# Enough of the bounding box is filled that the blob is a solid mark, not a stroke outline.
MIN_FILL = 0.35

# A straight fit runs at least this share of the plot's diagonal.
FIT_DIAGONAL = 0.4

# Perpendicular scatter, in pixels, under which a long component is a straight line.
FIT_STRAIGHTNESS = 1.8

# Above this many blobs in one colour group, the group is a drawn curve, not a scatter.
TRACE_THRESHOLD = 250

# A bar is a solid, axis-aligned rectangle. It must be larger than a marker box (or a large
# filled blob), filled nearly to its bounding box, and sit on the chart's zero/baseline.
BAR_FILL = 0.8
BAR_MIN_AREA = 30.0
BAR_MIN_SIDE = 3.0
BAR_BASELINE_TOLERANCE = 6.0


@dataclass(slots=True)
class SeriesCandidate:
    """One colour's marks, in image pixels, plus how they were recovered."""

    colour: str
    points: list[tuple[float, float]] = field(default_factory=list)
    mode: str = "points"
    mask: np.ndarray | None = field(default=None, repr=False)

    @property
    def count(self) -> int:
        return len(self.points)


@dataclass(slots=True)
class BarCandidate:
    """One colour's solid bars, as ``(left, top, right, bottom)`` boxes in image pixels."""

    colour: str
    rects: list[tuple[float, float, float, float]] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.rects)


@dataclass(slots=True)
class FittedLine:
    """A straight component, with its two ends in IMAGE pixels."""

    start: tuple[float, float]
    end: tuple[float, float]
    length: float
    straightness: float


@dataclass(slots=True)
class MarkAnalysis:
    series: list[SeriesCandidate]
    fits: list[FittedLine]
    rejected: dict[str, int]
    notes: list[str]
    bars: list[BarCandidate] = field(default_factory=list)


def _inside(rect: PlotRect, props: dict[str, float]) -> bool:
    return rect.contains(props["x"], props["y"], 2.0)


def _is_marker(props: dict[str, float], max_area: float) -> bool:
    if not (4.0 <= props["area"] <= max_area):
        return False
    long_side = max(props["w"], props["h"])
    short_side = min(props["w"], props["h"])
    if long_side > MARKER_BOX or short_side <= 0:
        return False
    if long_side / short_side > 2.6:
        return False
    return props["fill"] >= MIN_FILL and props["circularity"] >= MIN_CIRCULARITY


def _is_axis_aligned(props: dict[str, float]) -> bool:
    long_side = max(props["w"], props["h"])
    short_side = max(1.0, min(props["w"], props["h"]))
    return long_side / short_side > 6.0


def _is_bar_shape(props: dict[str, float]) -> bool:
    """A solid axis-aligned rectangle larger than a marker box.

    The fill test rejects circles (≈0.785) and glyphs; the size test keeps a square marker
    (at most MARKER_BOX on a side) from being mistaken for a bar.
    """
    if props["area"] < BAR_MIN_AREA or props["fill"] < BAR_FILL:
        return False
    width, height = props["w"], props["h"]
    if min(width, height) < BAR_MIN_SIDE:
        return False
    return max(width, height) > MARKER_BOX or props["area"] > 400.0


def _mode_value(values: list[float]) -> tuple[float | None, int]:
    """The most common rounded coordinate (bars share a common baseline edge)."""
    if not values:
        return None, 0
    counts: dict[int, int] = {}
    for value in values:
        key = int(round(value))
        counts[key] = counts.get(key, 0) + 1
    key, count = max(counts.items(), key=lambda item: item[1])
    return float(key), count


def _bar_rects_from_component(
    labels: np.ndarray,
    item: dict[str, float],
) -> list[tuple[float, float, float, float]]:
    """Split one solid component into bar rectangles; empty when it is not a bar/skyline.

    A single separated bar is one full rectangular component. A histogram's adjacent bins often
    merge into one same-colour component, so the component's columns are segmented into runs of
    equal top edge (the skyline) sharing a flat bottom edge. Circles and glyphs fail the
    full-column / flat-bottom tests; axis-aligned rules fail the minimum side or baseline tests.
    """
    left = int(item["left"])
    top = int(item["top"])
    right = int(item["right"])
    bottom = int(item["bottom"])
    window = labels[top:bottom, left:right]
    values, counts = np.unique(window[window > 0], return_counts=True)
    if values.size == 0:
        return []
    component = int(values[int(np.argmax(counts))])
    piece = window == component
    columns = np.flatnonzero(piece.any(axis=0))
    if columns.size == 0:
        return []
    tops: list[int] = []
    bottoms: list[int] = []
    fullness: list[float] = []
    for col in columns:
        rows = np.flatnonzero(piece[:, col])
        col_top, col_bottom = int(rows[0]), int(rows[-1])
        tops.append(col_top)
        bottoms.append(col_bottom)
        fullness.append(len(rows) / float(col_bottom - col_top + 1))
    if float(np.median(fullness)) < 0.9:
        return []
    if max(bottoms) - min(bottoms) > 3:
        return []

    runs: list[tuple[int, int, int, int]] = []
    start_col = int(columns[0])
    previous_col = int(columns[0])
    run_tops = [tops[0]]
    run_bottoms = [bottoms[0]]

    def flush(end_col: int) -> None:
        run_top = int(round(float(np.median(run_tops))))
        run_bottom = int(round(float(np.median(run_bottoms))))
        run_left = left + start_col
        run_right = left + end_col + 1
        run_box = (
            float(run_left),
            float(top + run_top),
            float(run_right),
            float(top + run_bottom + 1),
        )
        run_width = run_right - run_left
        run_height = run_box[3] - run_box[1]
        if (
            min(run_width, run_height) >= BAR_MIN_SIDE
            and run_height * run_width >= BAR_MIN_AREA
            and (max(run_width, run_height) > MARKER_BOX or run_width * run_height > 400.0)
        ):
            runs.append((run_left, top + run_top, run_right, top + run_bottom + 1))

    for index in range(1, len(columns)):
        col = int(columns[index])
        col_top = tops[index]
        if col != previous_col + 1 or abs(col_top - run_tops[-1]) > 2:
            flush(previous_col)
            start_col = col
            run_tops = [col_top]
            run_bottoms = [bottoms[index]]
        else:
            run_tops.append(col_top)
            run_bottoms.append(bottoms[index])
        previous_col = col
    flush(previous_col)
    return [(float(a), float(b), float(c), float(d)) for a, b, c, d in runs]


def _principal(
    labels: np.ndarray, props: dict[str, float]
) -> tuple[float, float, tuple[float, float], tuple[float, float]]:
    """Length, perpendicular RMS and the two ends of one component, in absolute pixels."""
    top, bottom = int(props["top"]), int(props["bottom"])
    left, right = int(props["left"]), int(props["right"])
    window = (slice(top, bottom), slice(left, right))
    piece = labels[window]
    rows, cols = np.nonzero(piece)
    if rows.size == 0:
        return (0.0, float("inf"), (props["x"], props["y"]), (props["x"], props["y"]))
    values, counts = np.unique(piece[rows, cols], return_counts=True)
    centre_label = int(values[int(np.argmax(counts))])
    keep = piece[rows, cols] == centre_label
    points = np.column_stack((cols[keep] + left, rows[keep] + top)).astype(float)
    if points.shape[0] < 2:
        return (0.0, float("inf"), (props["x"], props["y"]), (props["x"], props["y"]))
    centred = points - points.mean(axis=0)
    covariance = np.cov(centred, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    normal = np.array([-direction[1], direction[0]])
    along = centred @ direction
    across = centred @ normal
    first = points[int(np.argmin(along))]
    second = points[int(np.argmax(along))]
    return (
        float(along.max() - along.min()),
        float(np.sqrt(np.mean(across**2))),
        (float(first[0]), float(first[1])),
        (float(second[0]), float(second[1])),
    )


def _dedupe(points: list[tuple[float, float]], distance: float = 2.0) -> list[tuple[float, float]]:
    """Merge fragments of one mark that anti-aliasing split into two blobs."""
    kept: list[tuple[float, float]] = []
    for point in sorted(points):
        for index, other in enumerate(kept):
            if abs(point[0] - other[0]) <= distance and abs(point[1] - other[1]) <= distance:
                kept[index] = ((point[0] + other[0]) / 2.0, (point[1] + other[1]) / 2.0)
                break
        else:
            kept.append(point)
    return kept


def _is_text_colour(raster: Raster, colour: tuple[int, int, int]) -> bool:
    """Text in a chart is the ink: dark, and neutral. A series is a colour, not a grey."""
    high, low = max(colour), min(colour)
    return high - low < 24 and (sum(colour) / 3.0) < 120.0


def _is_antialias_cluster(colour: tuple[int, int, int], props: list[dict[str, float]]) -> bool:
    """A neutral colour made of hundreds of 1-px specks is text, a grid, or their anti-aliasing.

    A real series — even a grey one — is drawn as solid marks of tens of pixels. Text and dotted
    grids shatter into single pixels when the cluster is keyed on an exact colour, which is what
    makes them look like hundreds of tiny points. Count and median area settle it: no datum is
    one pixel, and no chart has forty hundred-pixel data points.
    """
    if len(props) < 40:
        return False
    areas = sorted(item["area"] for item in props)
    median = areas[len(areas) // 2]
    neutral = max(colour) - min(colour) < 24
    return neutral and median <= 6.0


def _text_rows(props: list[dict[str, float]]) -> list[list[dict[str, float]]]:
    """Group small components into text lines: a glyph sits a few pixels from its neighbours."""
    small = sorted(
        (item for item in props if item["w"] <= 10 and item["h"] <= 12),
        key=lambda item: item["y"],
    )
    groups: list[list[dict[str, float]]] = []
    for item in small:
        for group in groups:
            if abs(item["y"] - group[-1]["y"]) <= 5.0:
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def _is_text_line(group: list[dict[str, float]], rect: PlotRect) -> bool:
    if len(group) < 3:
        return False
    ordered = sorted(group, key=lambda item: item["x"])
    span = ordered[-1]["right"] - ordered[0]["left"]
    gaps = [
        ordered[index + 1]["left"] - ordered[index]["right"] for index in range(len(ordered) - 1)
    ]
    return span <= 0.6 * rect.width and all(-1.0 <= gap <= 12.0 for gap in gaps)


def _text_mask(clusters: list, raster: Raster, rect: PlotRect) -> tuple[np.ndarray, int]:
    """A mask of the chart's own TEXT, built before the marks are read.

    Labels inside the plot (the element symbols on a periodic trend, a legend) are small,
    compact and solid — exactly like a marker, and their anti-aliased edges are grey rings that
    look like more markers. The discriminator is colour and typography: neutral ink, small
    glyphs, set in tight rows. Removing those pixels before clustering is what stops the text
    from becoming a series of two hundred points.
    """
    mask = np.zeros(raster.ink.shape, dtype=bool)
    count = 0
    for cluster in clusters:
        if not _is_text_colour(raster, cluster.colour):
            continue
        props = [
            item for item in blob_properties(cluster.mask, cluster.labels) if _inside(rect, item)
        ]
        for group in _text_rows(props):
            if not _is_text_line(group, rect):
                continue
            count += len(group)
            for item in group:
                # The box is grown by a pixel: a glyph's anti-aliased edge is a grey ring
                # that would otherwise survive as a marker of its own.
                mask[
                    max(0, int(item["top"]) - 1) : int(item["bottom"]) + 2,
                    max(0, int(item["left"]) - 1) : int(item["right"]) + 2,
                ] = True
    return ndimage.binary_dilation(mask, iterations=2), count


def trace_series(
    mask: np.ndarray, rect: PlotRect, *, limit: int = 400
) -> list[tuple[float, float]]:
    """A dense curve sampled down its columns — the classic averaging window."""
    x0, x1 = int(rect.x0) + 1, int(rect.x1) - 1
    y0, y1 = int(rect.y0) + 1, int(rect.y1) - 1
    points: list[tuple[float, float]] = []
    for x in range(x0, x1):
        rows = np.flatnonzero(mask[y0:y1, x])
        if rows.size:
            points.append((float(x), float(y0 + np.median(rows))))
    if len(points) > limit:
        stride = max(1, len(points) // limit)
        points = points[::stride] + [points[-1]]
    return points


def _rule_components(
    labels: np.ndarray, props: list[dict[str, float]], rect: PlotRect
) -> list[tuple[dict[str, float], int, float, float, tuple[float, float], tuple[float, float]]]:
    """Components that are drawn RULES rather than marks: a fit, a leader, a gridline.

    A rule is long and thin and straight. The test is on the component's own principal axis,
    so a diagonal leader is caught while a slanted axis-aligned gridline is not.
    """
    rules = []
    for item in props:
        if not _inside(rect, item):
            continue
        if _is_marker(item, max(30.0, 0.002 * rect.width * rect.height)):
            continue
        if _is_axis_aligned(item):
            continue
        left, top = int(item["left"]), int(item["top"])
        window = (slice(top, int(item["bottom"])), slice(left, int(item["right"])))
        piece = labels[window]
        values, counts = np.unique(piece[piece > 0], return_counts=True)
        if values.size == 0:
            continue
        component = int(values[int(np.argmax(counts))])
        length, straightness, start, end = _principal(labels, item)
        thickness = item["area"] / max(length, 1.0)
        if length >= 20.0 and straightness <= FIT_STRAIGHTNESS and thickness <= 4.0:
            rules.append((item, component, length, straightness, start, end))
    return rules


def analyse_marks(raster: Raster, rect: PlotRect, *, max_series: int = 10) -> MarkAnalysis:
    """Recover every series, bar group, straight fit and rejection count.

    Two passes. The first finds the drawn rules — a fit line, a leader line, a stray segment —
    because a rule that crosses a mark CUTS it in two: the rule's ink replaces the mark's. The
    second clusters the marks again with those cuts bridged, which is what stops a crossed dot
    from becoming two half-dots or none at all.

    Filled rectangles too large for a marker are kept as bar candidates when they share a
    baseline edge (the zero line of a bar chart or histogram); otherwise they remain rejected
    shapes. Point marks and bars are reported separately so the pipeline can pick the chart type.
    """
    rejected: dict[str, int] = {"outside": 0, "shape": 0, "text": 0}
    series: list[SeriesCandidate] = []
    bars: list[BarCandidate] = []
    fits: list[FittedLine] = []
    notes: list[str] = []
    diagonal = float(np.hypot(rect.width, rect.height))
    max_area = max(30.0, 0.002 * rect.width * rect.height)

    clusters = colour_clusters(raster)
    text_mask, text_count = _text_mask(clusters, raster, rect)
    rejected["text"] += text_count
    furniture = np.zeros(raster.ink.shape, dtype=bool)
    for cluster in clusters:
        props = blob_properties(cluster.mask, cluster.labels)
        for _item, component, length, straightness, start, end in _rule_components(
            cluster.labels, props, rect
        ):
            piece = ndimage.binary_dilation(cluster.labels == component, iterations=1)
            furniture |= piece
            if length >= FIT_DIAGONAL * diagonal and straightness <= FIT_STRAIGHTNESS:
                fits.append(
                    FittedLine(start=start, end=end, length=length, straightness=straightness)
                )

    bridge = ndimage.binary_dilation(furniture, iterations=2)
    pending: list[
        tuple[
            str,
            np.ndarray,
            list[tuple[float, float]],
            list[tuple[float, float, float, float]],
        ]
    ] = []

    for cluster in clusters:
        if len(pending) >= max_series:
            notes.append(f"stopped after {max_series} colour clusters; a chart with more is rare")
            break
        cluster_props = blob_properties(cluster.mask, cluster.labels)
        if _is_antialias_cluster(cluster.colour, cluster_props):
            rejected["text"] += len(cluster_props)
            continue
        mask = cluster.mask & ~text_mask
        if int(mask.sum()) < 8:
            continue
        if bridge.any():
            # Close only ACROSS the detected rules, never everywhere: a global closing would
            # merge two honest neighbours, which is a worse error than a lost half-dot.
            closed = ndimage.binary_closing(mask, structure=np.ones((5, 5), dtype=bool))
            mask = mask | (closed & bridge)
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        props = blob_properties(mask, labels)
        inside = [item for item in props if _inside(rect, item)]
        rejected["outside"] += len(props) - len(inside)

        markers: list[tuple[float, float]] = []
        rects: list[tuple[float, float, float, float]] = []
        for item in inside:
            bar_rects = _bar_rects_from_component(labels, item)
            inside_rects = [
                box
                for box in bar_rects
                if rect.contains((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, 2.0)
            ]
            if inside_rects:
                rects.extend(inside_rects)
            elif _is_marker(item, max_area):
                markers.append((item["x"], item["y"]))
            else:
                rejected["shape"] += 1
        pending.append((cluster.hex_colour, mask, markers, rects))

    # A bar chart's bars all grow from one baseline (the zero line): the edge closest to that
    # line is the base, the far edge is the reading. Choose the most common bottom or top edge
    # across every bar-shaped blob; rectangles that do not touch it are not bars.
    all_rects = [rect for _colour, _mask, _markers, rects in pending for rect in rects]
    bottom_base, bottom_count = _mode_value([rect[3] for rect in all_rects])
    top_base, top_count = _mode_value([rect[1] for rect in all_rects])
    baseline = bottom_base if bottom_count >= top_count else top_base
    tolerance = max(BAR_BASELINE_TOLERANCE, 0.012 * max(rect.width, rect.height))

    def on_baseline(rect: tuple[float, float, float, float]) -> bool:
        return baseline is not None and (
            abs(rect[3] - baseline) <= tolerance or abs(rect[1] - baseline) <= tolerance
        )

    for colour, mask, markers, rects in pending:
        kept = sorted(rect for rect in rects if on_baseline(rect))
        if kept:
            bars.append(BarCandidate(colour=colour, rects=kept))
            continue
        if not markers:
            continue
        candidate = SeriesCandidate(colour=colour, mask=mask)
        candidate.points = _dedupe(markers)
        if len(candidate.points) > TRACE_THRESHOLD:
            traced = trace_series(mask, rect)
            if len(traced) >= 20:
                candidate.points = traced
                candidate.mode = "trace"
                notes.append("a dense colour group was traced as a curve, not as points")
        series.append(candidate)

    series.sort(key=lambda item: item.count, reverse=True)
    bars.sort(key=lambda item: item.count, reverse=True)
    return MarkAnalysis(series=series, fits=fits, rejected=rejected, notes=notes, bars=bars)
