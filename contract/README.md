# Shared contracts

## chart-ir/1 (owned here)

`chart-ir.schema.json` and `chart-ir.example.json` describe the chart the
`digitize_chart` tool recovers and the **svg-mcp** renderer draws
(`add_chart_from_ir`). Contract 1 covers `scatter` and `line` (point series),
`bar` (categorical `chart.categories` + `series[].values`) and `histogram`
(ascending `chart.bin_edges` + `series[].counts`). This repository OWNS the
schema; svg-mcp pins a verbatim copy under `src/svg_mcp/contract/` and refreshes
it with `tools/sync-chart-ir.sh`. Changing a field here is a contract change:
update the example, the svg-mcp pin and its `tests/test_chart_ir_pin.py` in the
same change.

## Dataset manifest contract (snapshot)

These files are copied **verbatim** from the ronzz-wikibase LibreScienceTools
extension (`extensions/LibreScienceTools/contract/`), emitted by
`maintenance/emitDatasetContract.php` (the same document served live by
`action=libresciencetools-dataset-contract`):

- `dataset-manifest.schema.json` — the manifest (one dataset, N tables).
- `dataset-envelope.schema.json` — `{ manifest, validation_report, manifest_path }`.
- `validation-report.schema.json` — the report shared by the extractor and the wiki.
- `dataset-store-fields.json` — manifest path → SQL column, `requiredFor`,
  `itemScoped` and the wiki-generated fields.
- `dataset-manifest.example.json` / `dataset-envelope.example.json` — the golden fixtures.

The snapshot is the offline copy this server validates against (no live fetch
at runtime). Do not edit them here. Refresh after a wiki-side change:

```sh
cp <ronzz-wikibase>/extensions/LibreScienceTools/contract/dataset-*.json \
   contract/
cp <ronzz-wikibase>/extensions/LibreScienceTools/contract/validation-report.schema.json \
   contract/
```

`tests/test_manifest_contract.py` validates the examples against the snapshot
schemas and checks the `pdf_figures.manifest` builder output. The scheduled
`Live dataset contract` workflow runs `tools/check_live_contract.py` weekly to
compare this snapshot with the live endpoint and fail on drift.

## Handoff

`extract_pdf_table` returns the **envelope**:

```json
{
  "manifest": { "manifest_version": "1.0", "dataset": {}, "tables": [] },
  "validation_report": { "status": "ok", "checks": [], "summary": {}, "tool": "pdf-figures-mcp", "tool_version": "0.2.0", "generated_at": "…" },
  "manifest_path": "/figures/manifests/example-2026-t1-20261122T170000Z.json"
}
```

The MediaWiki MCP `embeddable-dataset-upsert` tool accepts the envelope, a bare manifest,
or a path to either, so the Statistician passes the extractor output unchanged.
The wiki (`action=datasetupsert`) is the authoritative validator; the
extractor's report is advisory.
