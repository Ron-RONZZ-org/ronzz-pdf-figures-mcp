"""Errors raised by the chart-digitiser subsystem.

One class, one place: the extractor fails loudly when it cannot calibrate a chart, because a
guessed axis is worse than no chart at all.
"""

from __future__ import annotations


class ChartExtractionError(RuntimeError):
    """The image cannot be turned into a trustworthy chart without the caller's help.

    The message always names the fix (crop the figure, pass ``hints.x.ticks``, …), because the
    caller is an agent that can act on it.
    """
