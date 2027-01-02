"""pdf-figures MCP server.

Tools:
  list_pdf_figures   inventory (no images)
  extract_pdf_figure one figure/table as a full-resolution PNG + preview
  extract_pdf_table  one table as a curated-dataset manifest envelope
  build_dataset_manifest  assemble a manifest envelope from caller-supplied table data
  digitize_chart     a plot image (or PDF page) as a chart IR + review overlay
  render_pdf_region  escape hatch for an arbitrary page region
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from mcp.server.mcpserver import MCPServer
from mcp.types import ImageContent, TextContent

from .detect import BBox
from .digitize import digitize
from .errors import ChartExtractionError
from .inventory import Inventory, build_inventory
from .manifest import (
    TOOL_VERSION,
    assemble_manifest,
    build_envelope,
    build_manifest,
    slug,
    write_envelope,
)
from .paths import AllowedRoots, PathNotAllowed
from .render import DEFAULT_DPI, preview_png, render_png
from .table import TableExtractionError, extract_table

OUTPUT_DIR = Path(os.environ.get("PDF_FIGURES_OUTPUT_DIR", "/figures"))
ALLOWED_ROOTS = AllowedRoots(
    os.environ.get(
        "PDF_FIGURES_ALLOWED_ROOTS",
        "/app/backend/data/uploads:/figures",
    ).split(":")
)

_CACHE: OrderedDict[tuple, Inventory] = OrderedDict()
_CACHE_MAX = 8

mcp = MCPServer("pdf-figures")


def _resolve(filepath: str) -> Path:
    try:
        path = ALLOWED_ROOTS.resolve(filepath)
    except PathNotAllowed as error:
        raise ValueError(str(error)) from error
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"{path.name!r} is not a PDF (expected a .pdf file).")
    return path


_FIGURE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".pdf",
}


def _resolve_figure(filepath: str) -> Path:
    """A path inside the allowed roots that is a raster image or a PDF."""
    try:
        path = ALLOWED_ROOTS.resolve(filepath)
    except PathNotAllowed as error:
        raise ValueError(str(error)) from error
    if path.suffix.lower() not in _FIGURE_SUFFIXES:
        allowed = ", ".join(sorted(_FIGURE_SUFFIXES))
        raise ValueError(f"{path.name!r} is not a figure ({allowed}).")
    return path


def _inventory_key(path: Path, pages: list[int] | None, ocr: str, langs: str) -> tuple:
    stat = path.stat()
    return (str(path), stat.st_mtime_ns, stat.st_size, tuple(pages or ()), ocr, langs)


def _inventory(path: Path, pages: list[int] | None, ocr: str, langs: str) -> Inventory:
    key = _inventory_key(path, pages, ocr, langs)
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached
    with pymupdf.open(path) as doc:
        inventory = build_inventory(doc, pages, ocr=ocr, ocr_langs=langs)
    _CACHE[key] = inventory
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return inventory


def _write_png(name: str, png: bytes) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUTPUT_DIR / name
    target.write_bytes(png)
    return target


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _image_block(png: bytes) -> ImageContent:
    return ImageContent(
        type="image",
        data=base64.b64encode(preview_png(png)).decode("ascii"),
        mimeType="image/png",
    )


@mcp.tool(
    name="list_pdf_figures",
    description=(
        "Inventory the figures, tables and captions of a PDF inside an allowed upload directory. "
        "Returns JSON (no images): index, kind (figure|table), page, caption, bbox, caption_bbox, "
        "embedded_raster, panels, area_pct, scanned. Captions are matched by a 'Figure N:' / "
        "'Table N:' pattern or a heading caption such as 'TABLE 1' followed by an all-caps title; "
        "tables that the text-layer table finder locates without a matched caption are listed "
        "with kind='table' and caption=null, and large uncaptioned graphic regions as "
        "kind='figure'. Figures and tables are always included — there is no kind/include_tables "
        "argument; pass only filepath, pages, ocr, ocr_langs. Scanned pages are reported in "
        "scanned_pages; pass ocr='auto' (default) to OCR them with Tesseract (eng/fra/epo via "
        "ocr_langs). Show the table to the user and let them pick indices before calling "
        "extract_pdf_figure."
    ),
)
def list_pdf_figures(
    filepath: str,
    pages: list[int] | None = None,
    ocr: str = "auto",
    ocr_langs: str = "eng",
) -> str:
    path = _resolve(filepath)
    inventory = _inventory(path, pages, ocr, ocr_langs)
    with pymupdf.open(path) as doc:
        total_pages = doc.page_count
    return json.dumps(
        {
            "file": str(path),
            "pages": total_pages,
            "figures": [candidate.to_dict() for candidate in inventory.candidates],
            "scanned_pages": inventory.scanned_pages,
            "notes": inventory.notes,
        },
        ensure_ascii=False,
        indent=1,
    )


@mcp.tool(
    name="extract_pdf_figure",
    description=(
        "Render ONE figure/table from the inventory to a full-resolution PNG under the shared "
        "figures volume and return a text summary plus a downscaled preview. index is the value "
        "from list_pdf_figures; pass the same pages filter. include_caption includes the caption "
        "band in the crop. The summary's local_path is what a wiki upload tool consumes "
        "(sourceEntity should be the paper's Source item; license and rights_basis are set by "
        "the caller). The file is written at dpi (default 600, max 600) within the pixel caps."
    ),
)
def extract_pdf_figure(
    filepath: str,
    index: int,
    pages: list[int] | None = None,
    dpi: int = DEFAULT_DPI,
    include_caption: bool = False,
    ocr: str = "auto",
    ocr_langs: str = "eng",
) -> list[TextContent | ImageContent]:
    path = _resolve(filepath)
    inventory = _inventory(path, pages, ocr, ocr_langs)
    candidate = next(
        (item for item in inventory.candidates if item.index == index),
        None,
    )
    if candidate is None:
        available = ", ".join(str(item.index) for item in inventory.candidates) or "none"
        raise ValueError(
            f"index {index} is not in the inventory (available: {available}). "
            "Call list_pdf_figures first, or pass the same pages/ocr arguments."
        )

    bbox = candidate.bbox
    if include_caption and candidate.caption_bbox is not None:
        bbox = bbox.union(candidate.caption_bbox)

    with pymupdf.open(path) as doc:
        page = doc[candidate.page - 1]
        rendered = render_png(page, bbox, dpi=dpi)

    name = f"{path.stem}-p{candidate.page}-{candidate.kind}{index}-{_stamp()}.png"
    target = _write_png(name, rendered.png)
    meta = {
        "local_path": str(target),
        "bytes": rendered.size,
        "mime_type": "image/png",
        "width": rendered.width,
        "height": rendered.height,
        "dpi": round(rendered.dpi, 1),
        "kind": candidate.kind,
        "page": candidate.page,
        "caption": candidate.caption,
        "bbox": bbox.to_list(),
        "scanned": candidate.scanned,
    }
    return [
        TextContent(type="text", text=json.dumps(meta, ensure_ascii=False)),
        _image_block(rendered.png),
    ]


@mcp.tool(
    name="extract_pdf_table",
    description=(
        "Extract ONE table from the inventory into the curated-dataset manifest envelope "
        "({ manifest, validation_report, manifest_path }). The table is parsed with PyMuPDF's "
        "table finder from the text layer; cells are read individually, header names become "
        "columns, numeric/date columns get typed values, and marker notes below the table are "
        "paired as footnotes. Pass dataset_id/title/source fields via the optional dataset "
        "object (or JSON string); the tool fills dataset_id/title/access_tier defaults. "
        "The table is parsed from the text layer when possible, with an OCR word-clustering "
        "fallback (method='auto'; force 'text-layer' or 'ocr'; 'vision' is left to the caller). "
        "The returned envelope can be handed to embeddable-dataset-upsert unchanged; the JSON "
        "is also written under <output>/manifests/ and its path is returned. The wiki remains "
        "the authoritative validator."
    ),
)
def extract_pdf_table(
    filepath: str,
    index: int,
    dataset: dict | str | None = None,
    pdf_file: str | None = None,
    pages: list[int] | None = None,
    ocr: str = "auto",
    ocr_langs: str = "eng",
    method: str = "auto",
) -> list[TextContent | ImageContent]:
    path = _resolve(filepath)
    inventory = _inventory(path, pages, ocr, ocr_langs)
    candidate = next((item for item in inventory.candidates if item.index == index), None)
    if candidate is None:
        available = ", ".join(str(item.index) for item in inventory.candidates) or "none"
        raise ValueError(
            f"index {index} is not in the inventory (available: {available}). "
            "Call list_pdf_figures first, or pass the same pages/ocr arguments."
        )
    if candidate.kind != "table":
        raise ValueError(f"index {index} is a {candidate.kind}, not a table")
    if isinstance(dataset, str):
        try:
            dataset = json.loads(dataset)
        except json.JSONDecodeError as error:
            raise ValueError(f"dataset is not valid JSON: {error}") from error
    metadata = dict(dataset) if isinstance(dataset, dict) else {}
    dataset_id = str(metadata.get("dataset_id") or slug(path.stem) or "dataset")
    metadata.setdefault("dataset_id", dataset_id)
    metadata.setdefault("title", path.stem)
    metadata.setdefault("access_tier", "public")
    metadata.setdefault("status", "draft")
    sha1 = hashlib.sha1(path.read_bytes()).hexdigest()
    try:
        with pymupdf.open(path) as doc:
            table, report = extract_table(
                doc[candidate.page - 1],
                candidate,
                dataset_id=dataset_id,
                pdf_file=pdf_file or path.name,
                pdf_sha1=sha1,
                ocr_langs=ocr_langs,
                method=method,
            )
            preview = render_png(doc[candidate.page - 1], candidate.bbox, dpi=150).png
    except TableExtractionError as error:
        raise ValueError(str(error)) from error
    manifest = build_manifest(metadata, [table])
    envelope = build_envelope(manifest, report)
    manifest_path = write_envelope(envelope, OUTPUT_DIR)
    envelope["manifest_path"] = str(manifest_path)
    return [
        TextContent(type="text", text=json.dumps(envelope, ensure_ascii=False, indent=1)),
        _image_block(preview),
    ]


@mcp.tool(
    name="build_dataset_manifest",
    description=(
        "Assemble the curated-dataset manifest envelope from table values that the caller "
        "already has (no PDF parsing). Use this for an upload-only task, or when the table "
        "finder cannot isolate a table. Pass dataset (object or JSON string with dataset_id, "
        "title, source_page, source_item, access_tier, doi/year/licence/rights_basis defaults) "
        "and tables (a non-empty list of table specs, or JSON). Each table spec carries "
        "columns (objects with label and optional column_key/datatype/role/unit/description/"
        "panel_key) and rows (lists or objects of cell values, first cell is the row label), "
        "plus optional table_number, caption, page, pdf_file, pdf_sha1, pdf_revision, "
        "footnotes ([{footnote_key,text,scope,marker_raw}]), footnote_keys (one list per row) "
        "and provenance fields (extractor, method, confidence, review_status, notes). "
        "Datatypes are inferred per column when omitted. Returns the same envelope "
        "({ manifest, validation_report, manifest_path }) as extract_pdf_table, written under "
        "<output>/manifests/; hand it to dataset-upsert unchanged. method defaults to 'manual' "
        "and extractor to 'supplied-by-parent'. The wiki remains the authoritative validator."
    ),
)
def build_dataset_manifest(
    dataset: dict | str,
    tables: list[dict] | str,
) -> list[TextContent]:
    if isinstance(dataset, str):
        try:
            dataset = json.loads(dataset)
        except json.JSONDecodeError as error:
            raise ValueError(f"dataset is not valid JSON: {error}") from error
    if isinstance(tables, str):
        try:
            tables = json.loads(tables)
        except json.JSONDecodeError as error:
            raise ValueError(f"tables is not valid JSON: {error}") from error
    manifest, report = assemble_manifest(dataset, tables, tool_version=TOOL_VERSION)
    envelope = build_envelope(manifest, report)
    manifest_path = write_envelope(envelope, OUTPUT_DIR)
    envelope["manifest_path"] = str(manifest_path)
    return [TextContent(type="text", text=json.dumps(envelope, ensure_ascii=False, indent=1))]


@mcp.tool(
    name="digitize_chart",
    description=(
        "Recover a chart from an image (PNG/JPEG/…) or from a PDF page and return its chart IR "
        "(contract chart-ir/1) plus a review overlay. The extractor locates the two axis rules, "
        "reads the tick labels with Tesseract, fits linear-or-log calibration per axis, groups "
        "the marks by colour and maps them to data units; a dense curve is traced down the "
        "columns instead of being read as dots, and filled bars are read as a bar chart (separate "
        "bars + chart.categories) or a histogram (adjacent bins + chart.bin_edges/counts). The "
        "JSON result carries the renderable IR (series, ticks, fit, legend hints), the paths of "
        "the IR file and the overlay PNG under the shared output dir, and a report (per-stage "
        "status, calibration RMS, rejected blobs, unresolved items). Pass hints to correct a "
        "stage without re-detecting: {'plot_rect':[x0,y0,x1,y1], 'x':{'label','scale','ticks':[…],"
        "'factor','categories':[…]}, 'y':{…}, 'chart':{'kind':'bar'|'histogram'}, "
        "'series':['Elements'], 'labels':[[…]], 'legend':[…], 'title','width','height',"
        "'page'}. Inspect the overlay before trusting the data; render the IR with svg-mcp "
        "add_chart_from_ir, then edit labels and attribution there."
    ),
)
def digitize_chart(
    filepath: str,
    hints: dict | str | None = None,
    mode: str = "auto",
) -> list[TextContent | ImageContent]:
    path = _resolve_figure(filepath)
    if isinstance(hints, str):
        try:
            hints = json.loads(hints)
        except json.JSONDecodeError as error:
            raise ValueError(f"hints is not valid JSON: {error}") from error
    if hints is not None and not isinstance(hints, dict):
        raise ValueError("hints must be an object (or a JSON object string)")
    try:
        result = digitize(path, hints=hints, mode=mode)
    except ChartExtractionError as error:
        raise ValueError(str(error)) from error
    overlay = Path(result.overlay_path).read_bytes()
    payload = {
        "ir": result.ir,
        "ir_path": result.ir_path,
        "overlay_path": result.overlay_path,
        "report": result.report,
    }
    return [
        TextContent(type="text", text=json.dumps(payload, ensure_ascii=False, indent=1)),
        _image_block(overlay),
    ]


@mcp.tool(
    name="render_pdf_region",
    description=(
        "Render an arbitrary region of a PDF page (absolute PDF points, origin top-left) to "
        "a PNG under the shared figures volume. Use it for an uncaptioned or scanned region "
        "that list_pdf_figures could not bound. Returns the same summary shape as "
        "extract_pdf_figure."
    ),
)
def render_pdf_region(
    filepath: str,
    page: int,
    bbox: list[float],
    dpi: int = DEFAULT_DPI,
) -> list[TextContent | ImageContent]:
    path = _resolve(filepath)
    if len(bbox) != 4:
        raise ValueError("bbox must be [x0, y0, x1, y1] in PDF points.")
    region = BBox.from_any(bbox)
    if region.width <= 0 or region.height <= 0:
        raise ValueError("bbox must have positive width and height.")
    with pymupdf.open(path) as doc:
        if not 1 <= page <= doc.page_count:
            raise ValueError(f"page {page} is outside 1..{doc.page_count}.")
        rendered = render_png(doc[page - 1], region, dpi=dpi)
    target = _write_png(f"{path.stem}-p{page}-region-{_stamp()}.png", rendered.png)
    meta = {
        "local_path": str(target),
        "bytes": rendered.size,
        "mime_type": "image/png",
        "width": rendered.width,
        "height": rendered.height,
        "dpi": round(rendered.dpi, 1),
        "kind": "region",
        "page": page,
        "caption": None,
        "bbox": region.to_list(),
        "scanned": False,
    }
    return [
        TextContent(type="text", text=json.dumps(meta, ensure_ascii=False)),
        _image_block(rendered.png),
    ]


def main() -> None:
    mcp.run(transport="streamable-http", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
