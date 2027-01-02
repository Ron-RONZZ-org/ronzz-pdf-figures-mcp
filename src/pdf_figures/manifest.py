"""Build the shared curated-dataset manifest (contract v1.0).

The output is the object the wiki's ``action=datasetupsert`` validates and the
MediaWiki MCP ``embeddable-dataset-upsert`` tool forwards unchanged. ``extract_pdf_table``
returns the transport envelope built here:

    { "manifest": {...}, "validation_report": {...}, "manifest_path": "..." }

The contract files live in ``contract/`` and are pinned verbatim from the
ronzz-wikibase EmbeddableContent extension (see ``contract/README.md``). This
module only assembles the shape; the wiki remains the authoritative validator.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

MANIFEST_VERSION = "1.0"

try:
    TOOL_VERSION = version("pdf-figures-mcp")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    TOOL_VERSION = "0.1.0"

_SLUG_RE = re.compile(r"[^a-z0-9]+")
INT_RE = re.compile(r"^[+-]?\d+$")
FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

DATASET_FIELDS = frozenset(
    {
        "dataset_id",
        "title",
        "description",
        "source_page",
        "source_item",
        "doi",
        "year",
        "licence",
        "licence_label",
        "rights_basis",
        "rights_basis_label",
        "access_tier",
        "curator",
        "status",
    }
)
TABLE_SPEC_FIELDS = frozenset(
    {
        "table_id",
        "table_number",
        "caption",
        "page",
        "page_start",
        "page_end",
        "table_bbox",
        "caption_bbox",
        "source_index",
        "pdf_file",
        "pdf_sha1",
        "pdf_revision",
        "source_file_access",
        "extractor",
        "extractor_version",
        "method",
        "confidence",
        "review_status",
        "reviewer",
        "review_date",
        "notes",
        "panels",
        "columns",
        "rows",
        "footnotes",
        "footnote_keys",
    }
)
COLUMN_SPEC_FIELDS = frozenset(
    {
        "panel_key",
        "column_key",
        "label",
        "description",
        "unit",
        "datatype",
        "role",
        "missing_token",
        "sort_order",
        "column_parent_key",
        "column_level",
    }
)
FOOTNOTE_SPEC_FIELDS = frozenset(
    {
        "footnote_key",
        "marker_raw",
        "text",
        "scope",
        "language",
        "sort_order",
        "status",
    }
)


def slug(value: str) -> str:
    """Lower-case, dash-separated stable key (table numbers such as ``2a``)."""
    return _SLUG_RE.sub("-", value.strip().lower()).strip("-")


def unique_keys(keys: list[str]) -> list[str]:
    """De-duplicate column keys by appending ``-2``, ``-3``, …"""
    seen: dict[str, int] = {}
    out: list[str] = []
    for key in keys:
        count = seen.get(key, 0)
        seen[key] = count + 1
        out.append(key if count == 0 else f"{key}-{count + 1}")
    return out


def infer_datatype(values: list[str]) -> str:
    """Infer the contract datatype from the cell strings of a column."""
    present = [value for value in values if value.strip() != ""]
    if not present:
        return "text"
    if all(INT_RE.match(value) for value in present):
        return "integer"
    if all(INT_RE.match(value) or FLOAT_RE.match(value) for value in present):
        return "float"
    if all(DATE_RE.match(value) for value in present):
        return "date"
    return "text"


def role_for(index: int, datatype: str) -> str:
    """House convention: the leading column is a dimension, numeric ones measures."""
    if index == 0:
        return "dimension"
    return "measure" if datatype in {"integer", "float"} else "note"


def apply_typed_value(observation: dict[str, Any], datatype: str, text: str) -> None:
    """Fill the typed value field for the column datatype (contract rule)."""
    if datatype == "integer" and INT_RE.match(text):
        observation["value_int"] = int(text)
    elif datatype == "float" and (INT_RE.match(text) or FLOAT_RE.match(text)):
        observation["value_float"] = float(text)
    elif datatype == "date" and DATE_RE.match(text):
        observation["value_date"] = text


def table_id(dataset_id: str, table_number: str) -> str:
    return f"{dataset_id}-t{slug(table_number)}"


def panel_id(table: str, panel_key: str) -> str:
    return f"{table}-{panel_key}"


def column_id(table: str, panel_key: str | None, column_key: str) -> str:
    return f"{table}-{panel_key or 'p0'}-{column_key}"


def obs_id(table: str, row_index: int, panel_key: str | None, column_key: str) -> str:
    return f"{table}-r{row_index}-{panel_key or 'p0'}-{column_key}"


def footnote_id(table: str, footnote_key: str) -> str:
    return f"{table}-{footnote_key}"


def build_manifest(dataset: dict[str, Any], tables: list[dict[str, Any]]) -> dict[str, Any]:
    """The manifest object; required fields are enforced by the wiki/schema."""
    return {"manifest_version": MANIFEST_VERSION, "dataset": dataset, "tables": tables}


def build_validation_report(
    *,
    status: str,
    checks: list[dict[str, Any]],
    summary: dict[str, int],
    tool: str = "pdf-figures-mcp",
    tool_version: str,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """The report shape shared by the extractor and the wiki."""
    return {
        "status": status,
        "checks": checks,
        "summary": summary,
        "tool": tool,
        "tool_version": tool_version,
        "generated_at": generated_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def build_envelope(
    manifest: dict[str, Any],
    validation_report: dict[str, Any],
    manifest_path: str | None = None,
) -> dict[str, Any]:
    envelope: dict[str, Any] = {
        "manifest": manifest,
        "validation_report": validation_report,
    }
    if manifest_path is not None:
        envelope["manifest_path"] = manifest_path
    return envelope


def write_envelope(envelope: dict[str, Any], output_dir: str | Path) -> Path:
    """Write the envelope under ``<output_dir>/manifests/`` and return its path."""
    manifest = envelope["manifest"]
    dataset_id = manifest["dataset"]["dataset_id"]
    table_number = manifest["tables"][0]["table_number"] if manifest["tables"] else "t0"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target_dir = Path(output_dir) / "manifests"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{dataset_id}-t{slug(str(table_number))}-{stamp}.json"
    envelope = {**envelope, "manifest_path": str(target)}
    target.write_text(json.dumps(envelope, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


def read_envelope(path: str | Path) -> dict[str, Any]:
    """Read an envelope or a bare manifest and normalise it to the envelope."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "manifest" in data:
        return data
    return {"manifest": data}


def summarise_tables(tables: list[dict[str, Any]]) -> dict[str, int]:
    """The validation-report summary counts across the manifest's tables."""
    return {
        "tables": len(tables),
        "panels": sum(len(table.get("panels") or []) for table in tables),
        "columns": sum(len(table.get("columns") or []) for table in tables),
        "observations": sum(len(table.get("observations") or []) for table in tables),
        "footnotes": sum(len(table.get("footnotes") or []) for table in tables),
    }


FALLBACK_COLUMN_RE = re.compile(r"^column \d+$", re.IGNORECASE)
MULTI_NUMERIC_RE = re.compile(r"\d\S*\s+\d")
NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:\s+[+-]?(?:\d+\.?\d*|\.\d+))*$")


def table_checks(table: dict[str, Any], index: int = 0) -> list[dict[str, Any]]:
    """Advisory checks for one manifest table (the wiki stays authoritative)."""
    checks: list[dict[str, Any]] = []
    if not table.get("columns"):
        checks.append(
            {
                "code": "manifest-invalid",
                "severity": "error",
                "path": f"tables[{index}].columns",
                "message": "no columns were detected",
            }
        )
    if not table.get("observations"):
        checks.append(
            {
                "code": "manifest-invalid",
                "severity": "error",
                "path": f"tables[{index}].observations",
                "message": "no data rows were detected",
            }
        )
    columns = table.get("columns") or []
    observations = table.get("observations") or []
    for column_index, column in enumerate(columns):
        label = str(column.get("label") or "")
        if FALLBACK_COLUMN_RE.match(label.strip()):
            checks.append(
                {
                    "code": "header-not-identified",
                    "severity": "warning",
                    "path": f"tables[{index}].columns[{column_index}].label",
                    "message": f"column {column_index + 1} has fallback label {label!r}",
                }
            )
        if column.get("datatype") != "text":
            continue
        column_key = column.get("column_key")
        values = [
            str(observation.get("value_text") or "").strip()
            for observation in observations
            if observation.get("column_key") == column_key
        ]
        present = [value for value in values if value]
        if present and all(NUMERIC_CELL_RE.match(value) for value in present):
            checks.append(
                {
                    "code": "column-typed-text",
                    "severity": "warning",
                    "path": f"tables[{index}].columns[{column_index}].datatype",
                    "message": f"column {label!r} holds numeric values but has datatype 'text'",
                }
            )
    for observation_index, observation in enumerate(observations):
        value_text = str(observation.get("value_text") or "")
        if MULTI_NUMERIC_RE.search(value_text):
            checks.append(
                {
                    "code": "cell-multiline",
                    "severity": "warning",
                    "path": f"tables[{index}].observations[{observation_index}].value_text",
                    "message": (
                        f"cell {value_text!r} contains several numeric tokens "
                        "(merged rows or columns?)"
                    ),
                }
            )
    for footnote in table.get("footnotes") or []:
        if footnote.get("status") == "missing_note":
            checks.append(
                {
                    "code": "referential-integrity",
                    "severity": "warning",
                    "path": f"tables[{index}].footnotes[{footnote.get('footnote_key')}]",
                    "message": f"marker {footnote.get('marker_raw')} has no note",
                }
            )
        if footnote.get("status") == "orphan_note":
            checks.append(
                {
                    "code": "referential-integrity",
                    "severity": "warning",
                    "path": f"tables[{index}].footnotes[{footnote.get('footnote_key')}]",
                    "message": f"note {footnote.get('marker_raw')} is not referenced",
                }
            )
    return checks


def build_report(
    tables: list[dict[str, Any]],
    tool_version: str | None = None,
    checks: list[dict[str, Any]] | None = None,
    tool: str = "pdf-figures-mcp",
) -> dict[str, Any]:
    """Build the validation report for a manifest's tables."""
    all_checks = list(checks or [])
    for index, table in enumerate(tables):
        all_checks.extend(table_checks(table, index))
    status = (
        "errors"
        if any(check["severity"] == "error" for check in all_checks)
        else ("warnings" if all_checks else "ok")
    )
    return build_validation_report(
        status=status,
        checks=all_checks,
        summary=summarise_tables(tables),
        tool=tool,
        tool_version=tool_version or TOOL_VERSION,
    )


def normalise_dataset(metadata: dict[str, Any]) -> dict[str, Any]:
    """Apply the extractor/builder dataset defaults and reject unknown fields."""
    if not isinstance(metadata, dict):
        raise ValueError("dataset must be an object (or a JSON object string)")
    unknown = sorted(set(metadata) - DATASET_FIELDS)
    if unknown:
        raise ValueError(f"dataset has unknown field(s): {', '.join(unknown)}")
    dataset = dict(metadata)
    dataset_id = str(dataset.get("dataset_id") or "").strip()
    if not dataset_id:
        raise ValueError("dataset.dataset_id is required")
    dataset["dataset_id"] = dataset_id
    if not dataset.get("title"):
        dataset["title"] = dataset_id
    if not dataset.get("access_tier"):
        dataset["access_tier"] = "public"
    if not dataset.get("status"):
        dataset["status"] = "draft"
    return dataset


def _cell_text(cell: Any) -> str:
    if cell is None:
        return ""
    if isinstance(cell, bool):
        return "true" if cell else "false"
    return str(cell)


def _check_unknown(prefix: str, data: dict[str, Any], allowed: frozenset[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"{prefix} has unknown field(s): {', '.join(unknown)}")


def assemble_table(
    dataset_id: str,
    spec: dict[str, Any],
    position: int,
    tool_version: str | None = None,
) -> dict[str, Any]:
    """Build one manifest table from a compact parent-supplied table spec.

    The spec carries ``columns`` (label, optional column_key/datatype/role/unit/…)
    and ``rows`` (lists or objects of cell values), plus optional provenance
    (caption, page, pdf_file, pdf_sha1, …), ``footnotes`` and parallel
    ``footnote_keys``.
    """
    version_text = tool_version or TOOL_VERSION
    if not isinstance(spec, dict):
        raise ValueError(f"table spec {position} must be an object")
    _check_unknown(f"table spec {position}", spec, TABLE_SPEC_FIELDS)
    raw_columns = spec.get("columns")
    if not isinstance(raw_columns, list) or not raw_columns:
        raise ValueError(f"table spec {position} needs a non-empty columns list")
    raw_rows = spec.get("rows")
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"table spec {position} needs a non-empty rows list")

    table_number = str(spec.get("table_number") or position)
    tid = str(spec.get("table_id") or table_id(dataset_id, table_number))

    labels: list[str] = []
    for ci, column in enumerate(raw_columns):
        if not isinstance(column, dict):
            raise ValueError(f"table spec {position} column {ci} must be an object")
        _check_unknown(f"table spec {position} column {ci}", column, COLUMN_SPEC_FIELDS)
        labels.append(str(column.get("label") or column.get("column_key") or f"Column {ci + 1}"))

    provided_keys = [column.get("column_key") for column in raw_columns]
    if all(provided_keys):
        keys = [str(key) for key in provided_keys]
        if len(set(keys)) != len(keys):
            raise ValueError(f"table spec {position} has duplicate column_key values")
    else:
        keys = unique_keys(
            [
                str(column.get("column_key") or slug(labels[ci]) or f"c{ci + 1}")
                for ci, column in enumerate(raw_columns)
            ]
        )

    normalised_rows: list[list[Any]] = []
    for ri, row in enumerate(raw_rows, start=1):
        if isinstance(row, dict):
            extra = [str(key) for key in row if key not in keys and key not in labels]
            if extra:
                raise ValueError(
                    f"table spec {position} row {ri} has unknown column(s): {', '.join(extra)}"
                )
            values = [row.get(key, row.get(labels[ci], "")) for ci, key in enumerate(keys)]
        elif isinstance(row, (list, tuple)):
            if len(row) > len(keys):
                raise ValueError(
                    f"table spec {position} row {ri} has {len(row)} cells for {len(keys)} columns"
                )
            values = list(row) + [""] * (len(keys) - len(row))
        else:
            raise ValueError(f"table spec {position} row {ri} must be a list or an object of cells")
        normalised_rows.append(values)

    column_texts = [[_cell_text(row[ci]) for row in normalised_rows] for ci in range(len(keys))]
    columns: list[dict[str, Any]] = []
    for ci, column in enumerate(raw_columns):
        datatype = str(column.get("datatype") or infer_datatype(column_texts[ci]))
        if datatype not in {"integer", "float", "text", "date", "boolean"}:
            raise ValueError(f"table spec {position} column {ci} has unknown datatype {datatype!r}")
        role = str(column.get("role") or role_for(ci, datatype))
        if role not in {"dimension", "measure", "flag", "note"}:
            raise ValueError(f"table spec {position} column {ci} has unknown role {role!r}")
        columns.append(
            {
                "panel_key": str(column.get("panel_key") or "p1"),
                "column_key": keys[ci],
                "label": labels[ci],
                "description": column.get("description"),
                "unit": column.get("unit"),
                "datatype": datatype,
                "role": role,
                "missing_token": column.get("missing_token", "\u2014"),
                "sort_order": int(column.get("sort_order", ci + 1)),
                "column_parent_key": column.get("column_parent_key"),
                "column_level": int(column.get("column_level", 1)),
            }
        )

    raw_footnotes = spec.get("footnotes") or []
    if not isinstance(raw_footnotes, list):
        raise ValueError(f"table spec {position} footnotes must be a list")
    footnotes: list[dict[str, Any]] = []
    for fi, footnote in enumerate(raw_footnotes):
        if not isinstance(footnote, dict):
            raise ValueError(f"table spec {position} footnote {fi} must be an object")
        _check_unknown(f"table spec {position} footnote {fi}", footnote, FOOTNOTE_SPEC_FIELDS)
        missing = [
            key for key in ("footnote_key", "text", "scope") if footnote.get(key) in (None, "")
        ]
        if missing:
            raise ValueError(f"table spec {position} footnote {fi} missing: {', '.join(missing)}")
        footnotes.append(
            {
                "footnote_key": str(footnote["footnote_key"]),
                "marker_raw": footnote.get("marker_raw"),
                "text": str(footnote["text"]),
                "scope": str(footnote["scope"]),
                "language": footnote.get("language", "en"),
                "sort_order": int(footnote.get("sort_order", fi + 1)),
                "status": footnote.get("status", "matched"),
            }
        )

    row_footnote_keys = spec.get("footnote_keys")
    if row_footnote_keys is not None:
        if not isinstance(row_footnote_keys, list) or len(row_footnote_keys) != len(
            normalised_rows
        ):
            raise ValueError(f"table spec {position} footnote_keys must have one list per row")
        for ri, keys_for_row in enumerate(row_footnote_keys, start=1):
            if not isinstance(keys_for_row, list) or not all(
                isinstance(key, str) for key in keys_for_row
            ):
                raise ValueError(
                    f"table spec {position} footnote_keys row {ri} must be a list of strings"
                )

    page = str(spec.get("page") or "")
    observations: list[dict[str, Any]] = []
    for ri, values in enumerate(normalised_rows, start=1):
        row_label_text = _cell_text(values[0]).strip()
        row_label = row_label_text or f"Row {ri}"
        row_key = slug(row_label) or f"row{ri}"
        linked = list(row_footnote_keys[ri - 1]) if row_footnote_keys else []
        texts = [_cell_text(value) for value in values]
        for ci, column in enumerate(columns):
            observation = {
                "panel_key": column["panel_key"],
                "row_index": ri,
                "row_key": row_key,
                "row_label": row_label,
                "row_path": row_label,
                "row_parent_key": None,
                "row_depth": 1,
                "column_key": column["column_key"],
                "value_float": None,
                "value_int": None,
                "value_text": texts[ci],
                "value_date": None,
                "flag_significant": False,
                "flag_note": None,
                "footnote_keys": linked,
                "source_page": page,
                "cell_bbox": None,
            }
            apply_typed_value(observation, column["datatype"], texts[ci].strip())
            observations.append(observation)

    panels = spec.get("panels")
    if panels is None:
        panels = [{"panel_key": "p1", "panel_label": None, "panel_order": 1, "description": None}]
    elif not isinstance(panels, list) or not all(
        isinstance(panel, dict) and panel.get("panel_key") for panel in panels
    ):
        raise ValueError(f"table spec {position} panels must be objects with panel_key")

    confidence = spec.get("confidence")
    table: dict[str, Any] = {
        "table_id": tid,
        "table_number": table_number,
        "caption": str(spec.get("caption") or f"Table {table_number}"),
        "page": page,
        "page_start": spec.get("page_start"),
        "page_end": spec.get("page_end"),
        "table_bbox": spec.get("table_bbox"),
        "caption_bbox": spec.get("caption_bbox"),
        "source_index": spec.get("source_index"),
        "pdf_revision": spec.get("pdf_revision"),
        "source_file_access": spec.get("source_file_access"),
        "extractor": str(spec.get("extractor") or "supplied-by-parent"),
        "extractor_version": str(spec.get("extractor_version") or version_text),
        "method": str(spec.get("method") or "manual"),
        "confidence": confidence,
        "review_status": spec.get("review_status", "unreviewed"),
        "reviewer": spec.get("reviewer"),
        "review_date": spec.get("review_date"),
        "notes": spec.get("notes"),
        "panels": panels,
        "columns": columns,
        "observations": observations,
        "footnotes": footnotes,
        "extraction_runs": [
            {
                "run_id": f"{tid}-run1",
                "tool": "pdf-figures-mcp",
                "tool_version": version_text,
                "model": None,
                "prompt_version": None,
                "started_at": _now(),
                "finished_at": None,
                "status": "ok",
                "confidence": confidence,
                "report_json": None,
                "diff_json": None,
            }
        ],
    }
    for key in ("pdf_file", "pdf_sha1"):
        value = spec.get(key)
        if value is not None:
            table[key] = str(value)
    return table


def assemble_manifest(
    metadata: dict[str, Any],
    table_specs: list[dict[str, Any]],
    tool_version: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ``(manifest, validation_report)`` from parent-supplied table data."""
    if not isinstance(table_specs, list) or not table_specs:
        raise ValueError("tables must be a non-empty list of table specs")
    version_text = tool_version or TOOL_VERSION
    dataset = normalise_dataset(metadata)
    tables = [
        assemble_table(dataset["dataset_id"], spec, position=index + 1, tool_version=version_text)
        for index, spec in enumerate(table_specs)
    ]
    manifest = build_manifest(dataset, tables)
    report = build_report(tables, version_text)
    return manifest, report


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
