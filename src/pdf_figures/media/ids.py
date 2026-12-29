"""Media id derivation from a figure or table caption.

The wiki keys a figure by its caption number: ``Figure 3.2`` -> ``fig-3-2``,
``Table 2.1`` -> ``tab-2-1``.  Detected captions already match
:data:`pdf_figures.detect.CAPTION_RE`; this module only needs the number part,
including the compound numbers (``3.2``, ``S3.2``, ``2-1``) the detector's own
group stops short of.  An uncaptioned candidate has no number to key on and
gets ``None`` — the caller assigns ``fig-p<page>-<ordinal>``.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

# Superset of detect.CAPTION_RE: the number may carry further dotted or dashed
# parts ("3.2", "S3.2", "2-1"), which the detector's single-token group drops.
CAPTION_ID_RE = re.compile(
    r"^\s*(?P<kind>(?i:figure|fig\.?|table|scheme|chart|diagram|plate))\s*"
    r"(?P<number>[A-Za-z]?\d+(?:\s*[.\-\u2013\u2014]\s*\d+)*|[IVXLC]+)"
    # A boundary, not a required separator: "FIGURE 1.5 Caption" (space after
    # the number) must keep the decimal part; a required [.:)] let the number
    # backtrack to "1" and turned both FIGURE 1.5 and FIGURE 1.6 into "fig-1".
    # A space-separated caption must continue with a capital/digit/bracket, so
    # a sentence mention ("Table 2 summarizes our results.") is not a caption.
    # Case-sensitive (no re.IGNORECASE): the [A-Z] after the space must really
    # be upper-case, so "Table 2 summarizes" is not a caption.
    r"(?=[.:)\]\-\u2013\u2014]|$|\s+[A-Z0-9(\[\u201c\"\-\u2013\u2014])",
)

# Only tables get their own prefix; schemes, charts, diagrams and plates are
# figures to the wiki.
ID_PREFIXES = {"table": "tab"}
DEFAULT_PREFIX = "fig"


def normalize_number(number: str) -> str:
    """Lower-case the number and dash-join its parts ("3.2" -> "3-2")."""
    return re.sub(r"[^0-9a-z]+", "-", number.lower()).strip("-")


def caption_to_id(caption: str | None, kind: str) -> str | None:
    """The media id of a captioned candidate; ``None`` when there is no caption."""
    if not caption:
        return None
    match = CAPTION_ID_RE.match(caption)
    if match is None:
        log.warning("caption %r carries no number; no media id derived", caption)
        return None
    number = normalize_number(match.group("number"))
    if not number:
        log.warning("caption %r has an empty number token; no media id derived", caption)
        return None
    prefix = ID_PREFIXES.get(kind, DEFAULT_PREFIX)
    return f"{prefix}-{number}"
