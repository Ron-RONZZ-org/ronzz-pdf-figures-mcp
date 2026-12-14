# pdf-figures-mcp

An MCP tool server that inventories and extracts **figures, tables and captions**
from research-paper PDFs, and recovers **charts** from an image (or a PDF page)
as data for **Veramiko Bibliographer** and **Veramiko Plotter** on
`llm.ronzz.org`.

Pipeline:

```
OWUI upload store (ro)  ->  pdf-figures (MCP)  ->  /figures  ->  mediawiki-mcp-writer  ->  wiki File:
```

The wiki writer mounts `/figures` read-only and lists it in `uploadDirs`, so the
`local_path` returned by `extract_pdf_figure` is uploadable verbatim.

## Tools

| Tool | Returns |
|---|---|
| `list_pdf_figures(filepath, pages?, ocr="auto", ocr_langs="eng")` | JSON inventory: `index, kind, page, caption, bbox, caption_bbox, embedded_raster, panels, area_pct, scanned` plus `scanned_pages` / `notes`. No images. |
| `extract_pdf_figure(filepath, index, pages?, dpi=600, include_caption=false, ocr="auto", ocr_langs="eng")` | Text summary (`local_path`, bytes, dimensions, dpi, caption) + a 1024-px PNG preview. The full-resolution PNG is written under `/figures`. |
| `render_pdf_region(filepath, page, bbox, dpi=600)` | Same summary for an arbitrary page region (uncaptioned or scanned content). |
| `extract_pdf_table(filepath, index, dataset?, pdf_file?, pages?, ocr?, ocr_langs?)` | Parses the table at `index` into the shared curated-dataset manifest envelope (`{ manifest, validation_report, manifest_path }`) and returns a 1024-px preview. The envelope is handed to `embeddable-dataset-upsert` unchanged. |
| `digitize_chart(filepath, hints?, mode="auto")` | Recovers a scatter, line, bar or histogram chart from a PNG/JPEG (or a PDF page) and returns the `chart-ir/1` object plus a review overlay PNG, the IR file path and a report (per-stage status, calibration RMS, rejected blobs, unresolved items). `hints` corrects a stage without re-detecting. |

## Chart IR contract

`digitize_chart` emits `chart-ir/1`, the wire format the **svg-mcp** renderer
consumes with `add_chart_from_ir`. The schema and a golden example live in
`contract/chart-ir.schema.json` / `contract/chart-ir.example.json`; this repo
OWNS them, and svg-mcp pins a verbatim copy (`src/svg_mcp/contract/`).

```json
{
  "contract": "chart-ir/1",
  "chart": { "kind": "scatter", "marker": "circle", "point_labels": true },
  "x": { "label": "Atomic volume", "scale": "log", "ticks": [1, 10, 100] },
  "y": { "label": "Young's modulus (GPa)", "scale": "log", "ticks": [1, 10, 100, 1000] },
  "series": [{ "name": "Elements", "points": [[2.0, 4.9]], "labels": ["Li"] }],
  "fit": { "from": [1.8, 4.0], "to": [60.0, 600.0], "label": "Best fit line" }
}
```

The extractor decides the chart type, the scale and the ticks; the renderer
never infers them. `chart.kind` is `scatter`/`line` (points), `bar`
(`chart.categories` + `series[].values`) or `histogram` (ascending
`chart.bin_edges` + `series[].counts`). `hints` is the correction channel:

```json
{ "plot_rect": [x0, y0, x1, y1],
  "x": { "label": "…", "scale": "log", "ticks": [1, 10, 100], "factor": 1e-9,
        "categories": ["low", "high"] },
  "y": { "…": "…" },
  "chart": { "kind": "bar" },
  "series": ["Elements"], "labels": [["Li", "C"]],
  "legend": ["Elements", "Best fit line"] }
```

- Bars are detected as solid axis-aligned rectangles larger than a marker, sharing a baseline
  edge. Separate bars (with gaps) become a `bar` chart: pass `hints.x.categories` when Tesseract
  cannot read the category labels. Adjacent same-colour bars become a `histogram` (numeric x
  axis; `chart.bin_edges` from the bar edges, `series[].counts` from the bar heights). Override
  the automatic choice with `hints.chart.kind`.

## Dataset manifest contract

The curated-dataset pipeline shares one manifest shape across the PDF
extractor, the MediaWiki MCP `embeddable-dataset-upsert` tool and the wiki's
`action=datasetupsert`. The pinned JSON Schemas and the golden example live in
`contract/` (copied verbatim from `ronzz-wikibase`; see its README).

`src/pdf_figures/manifest.py` builds the transport envelope:

```json
{
  "manifest": { "manifest_version": "1.0", "dataset": {}, "tables": [] },
  "validation_report": { "status": "ok", "checks": [], "summary": {}, "tool": "pdf-figures-mcp", "tool_version": "0.2.0", "generated_at": "…" },
  "manifest_path": "/figures/manifests/example-2026-t1-20261122T170000Z.json"
}
```

`extract_pdf_table` uses `pdf_figures.table` (PyMuPDF `find_tables`, per-cell text,
footnote pairing) and this builder; it writes the envelope under
`PDF_FIGURES_OUTPUT_DIR/manifests/`. The Statistician passes the envelope (or
its path) to `embeddable-dataset-upsert` without reshaping.
`tests/test_table_contract.py` and `tests/test_manifest_contract.py` validate
the examples, the parser and the builder against the pinned schemas.

## Detection

- Captions are the anchors: `Figure|Fig.|Table|Scheme|Chart|Diagram|Plate <N>[:.]`
  (the punctuation requirement rejects sentences such as "Table 2 summarizes…").
- Vector paths (`Page.get_drawings()`) and raster images (`Page.get_image_rects()`)
  are clustered; the nearest cluster above or below the caption wins; side-by-side
  panels with one caption are merged.
- Tables are bounded from the caption to the next vertical gap (> 20 pt) or heading.
- Large uncaptioned clusters (≥ 8 % of the page) are listed with `caption: null`.
- **Scanned pages** (no text layer, one image covering ≥ 80 % of the page) are
  detected, reported in `scanned_pages`, and OCR'd **on request** only:
  PyMuPDF `get_textpage_ocr` → Tesseract (`eng`, `fra`, `epo`). The figure band is
  the ink-bounded area on the caption's side of the page.

## Rendering

- Default **600 DPI**, maximum 600.
- Caps: 48 MP, 8000 px on the long edge, one render at a time (`mem_limit 1g`).
- The model preview is downscaled to 1024 px; only the file on `/figures` is full resolution.
- OCR always runs at 300 DPI (Tesseract's accuracy plateau).

## Configuration

| Env | Default |
|---|---|
| `PDF_FIGURES_ALLOWED_ROOTS` | `/app/backend/data/uploads:/figures` (colon-separated) |
| `PDF_FIGURES_OUTPUT_DIR` | `/figures` |
| `PORT` | `8000` |
| `TESSDATA_PREFIX` | `/usr/share/tesseract-ocr/5/tessdata` (Dockerfile) |

Paths are absolute, `realpath`-resolved and checked against the allowlist;
symlinks that escape a root are rejected. Only `.pdf` files are accepted.

## Run

```bash
uv sync --extra dev
uv run pytest
uv run python -m pdf_figures.server          # streamable HTTP on :8000/mcp
```

Docker: `docker build -t pdf-figures .` (arm64 image via CI).

## Licence

AGPL-3.0-or-later (PyMuPDF is AGPL-3.0).
