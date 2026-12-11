"""Raster primitives for chart digitisation: the ink mask, and the colour clusters marks fall in.

Nothing here knows what a chart is. It answers three questions the rest of the package asks:
which pixels are drawn on, which drawn pixels share a colour, and which of those form a blob.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

# A pixel this far from the ground colour is drawn on. Chosen above the house gridline
# (#dcdcdc on white is a distance of 35) so a grid stops being "ink", and below the
# lightest series colour a chart is likely to use.
INK_DISTANCE = 40

# The longest side kept. A slide export is small; a 600 dpi scan is not, and every stage
# below is linear in pixels.
MAX_SIDE = 2400

# Two colours whose channels differ by less than this in RMS are the same series.
COLOUR_TOLERANCE = 34.0

# A cluster smaller than this is anti-aliasing, not a mark.
MIN_CLUSTER_PIXELS = 8


@dataclass(frozen=True, slots=True)
class Raster:
    """One image, its ground colour, and the ink that is not the ground."""

    rgb: np.ndarray
    ink: np.ndarray
    background: tuple[int, int, int]

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


@dataclass(frozen=True, slots=True)
class ColourCluster:
    """Pixels that share a colour closely enough to be one series, and where each blob sits."""

    colour: tuple[int, int, int]
    hex_colour: str
    mask: np.ndarray
    labels: np.ndarray
    count: int


def raster_from_image(image: Image.Image) -> Raster:
    """A working raster from an already-opened image, downscaling only what is too large."""
    image = image.convert("RGB")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    rgb = np.asarray(image.copy())
    background = _background_colour(rgb)
    distance = np.abs(rgb.astype(np.int16) - np.asarray(background, dtype=np.int16)).max(axis=2)
    return Raster(rgb=rgb, ink=distance > INK_DISTANCE, background=background)


def load_raster(path: Path) -> Raster:
    """Read an image file into a working raster."""
    with Image.open(path) as opened:
        return raster_from_image(opened)


def _background_colour(rgb: np.ndarray) -> tuple[int, int, int]:
    """The modal colour of the border — a chart's ground is the page it is printed on."""
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    ).astype(np.uint16)
    quantised = (border // 8) * 8
    colours, counts = np.unique(quantised, axis=0, return_counts=True)
    return tuple(int(channel) for channel in colours[int(np.argmax(counts))])


def colour_clusters(raster: Raster, *, limit: int = 10) -> list[ColourCluster]:
    """Group the drawn pixels by colour, largest group first.

    A greedy pass, not k-means: the number of series is small and unknown, a mark's colour is
    exact in a PNG export, and a greedy merge cannot invent a centroid between two seasons.
    ``limit`` bounds the work on a photographic or gradient-filled figure, where the honest
    answer is "this is not a chart".
    """
    pixels = raster.rgb[raster.ink]
    if pixels.size == 0:
        return []
    colours = [(int(r), int(g), int(b)) for r, g, b in pixels]
    counts: dict[tuple[int, int, int], int] = {}
    for colour in colours:
        counts[colour] = counts.get(colour, 0) + 1
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)

    centres: list[tuple[int, int, int]] = []
    totals: list[int] = []
    members: list[list[tuple[int, int, int]]] = []
    for colour, count in ordered:
        for index, centre in enumerate(centres):
            if _rms(centre, colour) <= COLOUR_TOLERANCE:
                total = totals[index] + count
                centres[index] = tuple(  # type: ignore[assignment]
                    (centre[channel] * totals[index] + colour[channel] * count) // total
                    for channel in range(3)
                )
                totals[index] = total
                members[index].append(colour)
                break
        else:
            if len(centres) >= limit:
                break
            centres.append(colour)
            totals.append(count)
            members.append([colour])

    kept = [
        (centre, total)
        for centre, total in zip(centres, totals, strict=True)
        if total >= MIN_CLUSTER_PIXELS
    ]
    clusters: list[ColourCluster] = []
    for centre, _total in kept:
        distance = np.abs(raster.rgb.astype(np.int16) - np.asarray(centre, dtype=np.int16)).max(
            axis=2
        )
        mask = raster.ink & (distance <= COLOUR_TOLERANCE)
        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        if count == 0:
            continue
        clusters.append(
            ColourCluster(
                colour=centre,
                hex_colour="#{:02x}{:02x}{:02x}".format(*centre),
                mask=mask,
                labels=labels,
                count=int(mask.sum()),
            )
        )
    return clusters


def _rms(left: tuple[int, int, int], right: tuple[int, int, int]) -> float:
    return float(np.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)) / 3.0))


def blob_properties(mask: np.ndarray, labels: np.ndarray) -> list[dict[str, float]]:
    """One record per connected blob: area, box, centroid, fill and circularity.

    The shape numbers are what separates a round marker from a glyph, a leader line or a
    fragment of a grid: a circle fills its box and is round, a digit does not and is not.
    """
    found: list[dict[str, float]] = []
    objects = ndimage.find_objects(labels)
    for index, window in enumerate(objects, start=1):
        if window is None:
            continue
        rows, cols = window
        height = rows.stop - rows.start
        width = cols.stop - cols.start
        if height <= 0 or width <= 0:
            continue
        piece = labels[window] == index
        area = int(piece.sum())
        if area == 0:
            continue
        eroded = ndimage.binary_erosion(piece, structure=np.ones((3, 3), dtype=bool))
        perimeter = int(np.count_nonzero(piece & ~eroded)) or 1
        centroid = ndimage.center_of_mass(piece)
        found.append(
            {
                "area": float(area),
                "x": float(cols.start + centroid[1]),
                "y": float(rows.start + centroid[0]),
                "w": float(width),
                "h": float(height),
                "fill": area / float(width * height),
                "circularity": 4.0 * np.pi * area / float(perimeter * perimeter),
                "top": float(rows.start),
                "left": float(cols.start),
                "bottom": float(rows.stop),
                "right": float(cols.stop),
            }
        )
    return found
