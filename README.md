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
| `extract_pdf_table(filepath, index, dataset?, pdf_file?, pages?, ocr?, ocr_langs?)` | Parses the table at `index` into the shared curated-dataset manifest envelope (`{ manifest, validation_report, manifest_path }`) and returns a 1024-px preview. The envelope is handed to `dataset-upsert` unchanged. Captioned tables (including heading captions such as `TABLE 1` + all-caps title) are reconstructed from a geometry-only word grid (multi-row header bands included, text layer or OCR); uncaptioned tables are emitted only when the finder locates a rule-backed grid (`caption=null`). |
| `build_dataset_manifest(dataset, tables)` | Assembles the same envelope from table data the caller already has (columns + rows + optional footnotes/provenance; no PDF parsing), writing it under `<output>/manifests/`. `method` defaults to `manual`, `extractor` to `supplied-by-parent`. Use it for upload-only tasks or when the table finder cannot isolate a table. |
| `digitize_chart(filepath, hints?, mode="auto")` | Recovers a scatter, line, bar or histogram chart from a PNG/JPEG (or a PDF page) and returns the `chart-ir/1` object plus a review overlay PNG, the IR file path and a report (per-stage status, calibration RMS, rejected blobs, unresolved items). `hints` corrects a stage without re-detecting. |

## Media service

The detection and rendering core is also served over HTTP by a standalone
process (`python -m pdf_figures.media.service`, image `Dockerfile.media`), so
callers that are not MCP clients — the Libre Science wiki conversion worker on
the host — get the same caption-anchored detector without embedding PyMuPDF.
The MCP tools above are unchanged; both sides use the same core modules
(`pdf_figures.detect`, `inventory`, `render`, `media/*`).

| Endpoint | Request | Response |
|---|---|---|
| `GET /healthz` | — | `{"status":"ok","version":"…","ocr_available":true}` |
| `POST /v1/outline` | PDF bytes (`Content-Type: application/pdf`) | `[{"level":1,"title":"…","page":3}, …]` from `get_toc(simple=True)`; `page` is `null` for an entry without a destination |
| `POST /v1/detect?pages=1-5&ocr=auto` | PDF bytes | `{"pages":N,"items":[{"id","kind","page","bbox","caption","caption_found","embedded_raster"}],"scanned_pages":[…],"notes":[…]}` |
| `POST /v1/render` | JSON `{"pdf":"<base64>","page":1,"bbox":[x0,y0,x1,y1],"dpi":300}` (`bbox` optional = whole page, `dpi` optional) | PNG bytes; dimensions in `X-Pdf-Media-Width/Height/Dpi/Bytes` |
| `POST /v1/extract?pages=1-5&ocr=auto&max_items=50` | PDF bytes | `{"pages":N,"items":[{…detect item…,"png":"<base64>","width","height","dpi","bytes"}],"next_page":N\|null,"max_items":M,"scanned_pages":[…],"notes":[…]}` |

- **Ids** come from the caption number: `Figure 3.2:` → `fig-3-2`, `Table 2.1:` →
  `tab-2-1` (lower-case, dash-joined; `Scheme`/`Chart`/`Diagram`/`Plate` count as
  figures). An uncaptioned candidate has `"id": null` and `"caption_found": false`
  — the caller assigns `fig-p<page>-<ordinal>`. Ids are not deduplicated here:
  two captions with the same number yield the same id, so the caller decides
  (the wiki suffixes them).
- **DPI and size**: default **300 DPI**, maximum 300 (lower requests are honoured
  down to 36). Output width is capped at **2480 px** (A4 at 300 DPI); a wider
  render is downscaled and the effective DPI reported.
- **Pagination** (`/v1/extract`): the batch stops on a page boundary and returns
  `next_page` — the first page not rendered — so resuming with `?pages=<next_page>-`
  never repeats a candidate. `max_items` may be lowered per call, never raised
  above `PDF_MEDIA_MAX_ITEMS`. A single page holding more candidates than
  `max_items` is cut at the limit and a note points at `/v1/detect` +
  `/v1/render` for the remainder.
- **Errors** are JSON `{"error":"<code>","message":"…"}`: 400 bad request/field,
  401 missing or wrong bearer token, 403 `Host` not allowlisted, 404 no such
  endpoint, 405 wrong method, 408 body read timeout, 413 body too large, 415
  wrong `Content-Type`, 422 not a readable PDF, 500 internal (logged with a
  traceback; nothing internal is returned).
- **Body cap**: `PDF_MEDIA_MAX_BODY_BYTES` (64 MiB default) applies to the HTTP
  body; a base64 PDF on `/v1/render` is 4/3 the size of the file, so use the
  raw-bytes endpoints for large papers.
- **Concurrency**: PyMuPDF work is serialised inside the process (one job at a
  time, like the MCP image's 1 g memory limit); requests queue behind it, so
  give clients a generous timeout (120 s default on the server side for body
  reads).

### Configuration

| Env | Default | Meaning |
|---|---|---|
| `PDF_MEDIA_HOST` | `127.0.0.1` | bind address (`0.0.0.0` in the image) |
| `PDF_MEDIA_PORT` | `8091` | bind port |
| `PDF_MEDIA_TOKEN` | unset | when set, every endpoint except `/healthz` requires `Authorization: Bearer <token>`; never logged |
| `PDF_MEDIA_ALLOWED_HOSTS` | `localhost,127.0.0.1` | comma-separated `Host`-header names accepted (port stripped); other hosts get 403 |
| `PDF_MEDIA_MAX_BODY_BYTES` | `67108864` | request body cap (bytes) |
| `PDF_MEDIA_REQUEST_TIMEOUT` | `120` | socket timeout for reading a request body (seconds) |
| `PDF_MEDIA_MAX_ITEMS` | `50` | default and ceiling for `/v1/extract` `max_items` |
| `PDF_MEDIA_OCR_LANGS` | `eng` | Tesseract languages for `ocr=auto` on scanned pages (`eng+fra+epo`) |

### Run

```bash
uv run python -m pdf_figures.media.service         # loopback :8091
curl -s http://127.0.0.1:8091/healthz
curl -s --data-binary @paper.pdf -H 'Content-Type: application/pdf' \
  'http://127.0.0.1:8091/v1/detect?pages=1-5'
curl -s --data-binary @paper.pdf -H 'Content-Type: application/pdf' \
  'http://127.0.0.1:8091/v1/extract?max_items=10'
```

Container: `docker build -f Dockerfile.media -t pdf-media .` and run it on the
host loopback, reachable also from the internal docker network:

```yaml
pdf-media:
  image: ghcr.io/ron-ronzz-org/ronzz-pdf-figures-mcp:media-latest   # or :media-sha-<short>
  restart: unless-stopped
  ports:
    - "127.0.0.1:8091:8091"          # host-local callers (the wiki conversion worker)
  environment:
    PDF_MEDIA_HOST: 0.0.0.0
    PDF_MEDIA_ALLOWED_HOSTS: pdf-media,localhost,127.0.0.1   # add the service name callers use
    # PDF_MEDIA_TOKEN is supplied by the host compose env/.env from the secret
    # file (server: ~/.local/share/opencode/.secrets/pdf-media-token) — never
    # committed and never logged by the service.
  networks: [openwebui_default]
```

`PDF_MEDIA_ALLOWED_HOSTS` must list every name a caller uses to reach the
service (`127.0.0.1` from the host, the compose service name or container name
from other containers) — a request carrying any other `Host` is refused with
403. Health check: `GET /healthz` on the loopback port.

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

`extract_pdf_table` uses `pdf_figures.grid` and `pdf_figures.table` (word-box
rows, whitespace column slots, multi-row header bands, footnote pairing) and
this builder; it writes the envelope under `PDF_FIGURES_OUTPUT_DIR/manifests/`.
The Statistician passes the envelope (or its path) to
`embeddable-dataset-upsert` without reshaping. The advisory report flags
`header-not-identified`, `column-typed-text`, `cell-multiline`,
`table-bbox-outside-candidate` and `row-ambiguous` checks.
`tests/test_table_contract.py`, `tests/test_table_grid.py` and
`tests/test_manifest_contract.py` validate the examples, the parser and the
builder against the pinned schemas.

## Detection

- Captions are the anchors: `Figure|Fig.|Table|Scheme|Chart|Diagram|Plate <N>[:.]`
  (the punctuation requirement rejects sentences such as "Table 2 summarizes…").
- Vector paths (`Page.get_drawings()`) and raster images (`Page.get_image_rects()`)
  are clustered; the nearest cluster above or below the caption wins; side-by-side
  panels with one caption are merged.
- Captioned tables are located by finding the aligned word-grid band beside the
  caption (in the caption's page column, skipping caption title lines and body
  prose); their header band is the leading rows without numeric tokens and
  multi-row headers are flattened into column labels (e.g.
  `Verb condition — Smashed`). Implemented in `grid.py` and shared by the text
  layer and OCR.
- Uncaptioned tables come from PyMuPDF's table finder only when ruling lines
  back the box (and never overlap a captioned table); otherwise skipped.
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
