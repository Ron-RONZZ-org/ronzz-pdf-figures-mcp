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
    """Recover every series, the straight fits, and the counts of what was thrown away.

    Two passes. The first finds the drawn rules — a fit line, a leader line, a stray segment —
    because a rule that crosses a mark CUTS it in two: the rule's ink replaces the mark's. The
    second clusters the marks again with those cuts bridged, which is what stops a crossed dot
    from becoming two half-dots or none at all.
    """
    rejected: dict[str, int] = {"outside": 0, "shape": 0, "text": 0}
    series: list[SeriesCandidate] = []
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

    for cluster in clusters:
        if len(series) >= max_series:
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
        for item in inside:
            if _is_marker(item, max_area):
                markers.append((item["x"], item["y"]))
            else:
                rejected["shape"] += 1

        if not markers:
            continue
        candidate = SeriesCandidate(colour=cluster.hex_colour, mask=mask)
        candidate.points = _dedupe(markers)
        if len(candidate.points) > TRACE_THRESHOLD:
            traced = trace_series(mask, rect)
            if len(traced) >= 20:
                candidate.points = traced
                candidate.mode = "trace"
                notes.append("a dense colour group was traced as a curve, not as points")
        series.append(candidate)

    series.sort(key=lambda item: item.count, reverse=True)
    return MarkAnalysis(series=series, fits=fits, rejected=rejected, notes=notes)
