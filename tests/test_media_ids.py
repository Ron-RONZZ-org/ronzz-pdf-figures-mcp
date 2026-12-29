"""The caption -> media id rule (Figure 3.2 -> fig-3-2, Table 2.1 -> tab-2-1)."""

from __future__ import annotations

import pytest

from pdf_figures.media.ids import caption_to_id, normalize_number


@pytest.mark.parametrize(
    ("caption", "kind", "expected"),
    [
        ("Figure 1: A raster bar chart.", "figure", "fig-1"),
        ("Figure 3.2: Dotted numbering.", "figure", "fig-3-2"),
        ("Fig. 4: Abbreviated kind.", "figure", "fig-4"),
        ("Figure S3.2 \u2014 supplementary figure.", "figure", "fig-s3-2"),
        ("Figure IV: Roman numbering.", "figure", "fig-iv"),
        ("Figure 2-1: Dashed numbering.", "figure", "fig-2-1"),
        ("FIGURE 1.5 John B. Watson is known as the father of behaviorism.", "figure", "fig-1-5"),
        ("FIGURE 1.6 (a) B. F. Skinner is famous.", "figure", "fig-1-6"),
        ("Figure 1.2 Space separated caption", "figure", "fig-1-2"),
        ("Table 2.1: Results of the experiment.", "table", "tab-2-1"),
        ("Table 1: Single number.", "table", "tab-1"),
        ("Scheme 1: A scheme is a figure to the wiki.", "figure", "fig-1"),
    ],
)
def test_caption_to_id(caption: str, kind: str, expected: str) -> None:
    assert caption_to_id(caption, kind) == expected


def test_uncaptioned_candidate_has_no_id() -> None:
    assert caption_to_id(None, "figure") is None
    assert caption_to_id("", "figure") is None


def test_sentence_mention_is_not_a_caption() -> None:
    assert caption_to_id("Table 2 summarizes our results.", "table") is None


def test_normalize_number() -> None:
    assert normalize_number("3.2") == "3-2"
    assert normalize_number("S3.2") == "s3-2"
    assert normalize_number("2-1") == "2-1"
