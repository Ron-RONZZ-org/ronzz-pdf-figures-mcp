"""Wire shape of a detected media candidate (/v1/detect and /v1/extract items)."""

from __future__ import annotations

from ..detect import FigureCandidate
from .ids import caption_to_id


def media_item(candidate: FigureCandidate) -> dict:
    """One candidate as the service reports it; the id comes from the caption number."""
    return {
        "id": caption_to_id(candidate.caption, candidate.kind),
        "kind": candidate.kind,
        "page": candidate.page,
        "bbox": candidate.bbox.to_list(),
        "caption": candidate.caption,
        "caption_found": candidate.caption is not None,
        "embedded_raster": candidate.embedded_raster,
    }
