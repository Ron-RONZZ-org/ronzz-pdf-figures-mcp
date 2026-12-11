"""Chart digitisation: a plot image in, a chart IR out.

The extractor owns the pixels and the semantics; the renderer (svg-mcp) owns the drawing. The
boundary between them is the pinned ``chart-ir/1`` schema in ``contract/``.
"""

from .pipeline import DigitizeResult, digitize

__all__ = ["DigitizeResult", "digitize"]
