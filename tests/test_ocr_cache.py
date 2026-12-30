"""Unit tests for the optional OCR page-block cache."""

from __future__ import annotations

from pathlib import Path

from pdf_figures.detect import BBox, TextBlock
from pdf_figures.ocr_cache import cache_path, read_blocks, write_blocks


def test_cache_roundtrip_and_key_isolation(tmp_path: Path) -> None:
    blocks = [
        TextBlock(BBox(1, 2, 30, 40), "Figure 1: A chart", 11.0),
        TextBlock(BBox(5, 50, 80, 60), "Body text", 9.5),
    ]
    cache_dir = str(tmp_path)
    write_blocks(cache_dir, "abc123", 7, "eng", 200, blocks)
    loaded = read_blocks(cache_dir, "abc123", 7, "eng", 200)
    assert loaded is not None
    assert [(b.bbox.to_list(), b.text, b.size) for b in loaded] == [
        (b.bbox.to_list(), b.text, b.size) for b in blocks
    ]
    # Different dpi/langs/page/key are separate entries.
    assert read_blocks(cache_dir, "abc123", 7, "eng", 300) is None
    assert read_blocks(cache_dir, "abc123", 8, "eng", 200) is None
    assert read_blocks(cache_dir, "other", 7, "eng", 200) is None
    assert read_blocks(cache_dir, "abc123", 7, "eng+fra", 200) is None


def test_missing_and_corrupt_cache_entries_return_none(tmp_path: Path) -> None:
    cache_dir = str(tmp_path)
    assert read_blocks(cache_dir, "missing", 1, "eng", 200) is None
    path = cache_path(cache_dir, "bad", 1, "eng", 200)
    path.write_text("not json", encoding="utf-8")
    assert read_blocks(cache_dir, "bad", 1, "eng", 200) is None
    path.write_text('"not a list"', encoding="utf-8")
    assert read_blocks(cache_dir, "bad", 1, "eng", 200) is None


def test_cache_path_sanitizes_key_and_langs(tmp_path: Path) -> None:
    path = cache_path(str(tmp_path), "a/b:c", 3, "eng+fra", 200)
    assert path.parent == tmp_path
    assert path.name == "a_b_c-p3-d200-eng+fra.json"
