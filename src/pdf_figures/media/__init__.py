"""Standalone HTTP media service for PDF figure detection and rendering.

The service exposes the caption-anchored detector and the region renderer that
the MCP server uses (``pdf_figures.detect``, ``pdf_figures.inventory``,
``pdf_figures.render``) over HTTP, so any caller — the Libre Science wiki
conversion worker on the host included — can outline a PDF, detect its figures
and tables, and render them to PNG without embedding PyMuPDF itself.
"""

from __future__ import annotations

__all__ = ["config", "errors", "ids", "items", "render", "service"]
