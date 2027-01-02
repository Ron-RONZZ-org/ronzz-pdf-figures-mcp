from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from pdf_figures import manifest as manifest_builder
from pdf_figures import server

CONTRACT = Path(__file__).resolve().parent.parent / "contract"


def load(name: str) -> dict:
    return json.loads((CONTRACT / name).read_text(encoding="utf-8"))


def test_golden_manifest_validates() -> None:
    jsonschema.validate(load("dataset-manifest.example.json"), load("dataset-manifest.schema.json"))


def test_golden_envelope_and_report_validate() -> None:
    envelope = load("dataset-envelope.example.json")
    jsonschema.validate(envelope, load("dataset-envelope.schema.json"))
    jsonschema.validate(envelope["validation_report"], load("validation-report.schema.json"))


def test_builder_round_trips_the_golden_manifest() -> None:
    example = load("dataset-manifest.example.json")
    built = manifest_builder.build_manifest(example["dataset"], example["tables"])
    assert built == example
    jsonschema.validate(built, load("dataset-manifest.schema.json"))


def test_stable_ids_follow_the_contract_formula() -> None:
    table = manifest_builder.table_id("example-2026", "1")
    assert table == "example-2026-t1"
    assert manifest_builder.table_id("example-2026", "2a") == "example-2026-t2a"
    assert manifest_builder.panel_id(table, "p1") == "example-2026-t1-p1"
    assert manifest_builder.column_id(table, "p1", "d") == "example-2026-t1-p1-d"
    assert manifest_builder.column_id(table, None, "d") == "example-2026-t1-p0-d"
    assert manifest_builder.obs_id(table, 1, "p1", "d") == "example-2026-t1-r1-p1-d"
    assert manifest_builder.footnote_id(table, "fn1") == "example-2026-t1-fn1"


def test_build_dataset_manifest_from_supplied_values(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(server, "OUTPUT_DIR", tmp_path)
    dataset = {
        "dataset_id": "example-2026",
        "title": "Example table",
        "source_page": "Source:Example 2026",
        "source_item": "Q123",
    }
    tables = [
        {
            "table_number": "1",
            "caption": "Table 1. Supplied values.",
            "page": "12",
            "pdf_file": "Example-2026.pdf",
            "pdf_sha1": "0" * 40,
            "columns": [
                {"label": "Verb"},
                {"label": "Mean speed estimate", "unit": "mph"},
            ],
            "rows": [["Smashed", 40.8], ["Hit", 34.0]],
        }
    ]
    result = server.build_dataset_manifest(dataset, tables)
    envelope = json.loads(result[0].text)
    jsonschema.validate(envelope, load("dataset-envelope.schema.json"))
    jsonschema.validate(envelope["manifest"], load("dataset-manifest.schema.json"))
    table = envelope["manifest"]["tables"][0]
    assert table["table_id"] == "example-2026-t1"
    assert table["method"] == "manual"
    assert table["extractor"] == "supplied-by-parent"
    assert table["footnotes"] == []
    assert table["columns"][1]["datatype"] == "float"
    assert table["columns"][1]["role"] == "measure"
    assert table["observations"][1]["value_text"] == "40.8"
    assert table["observations"][1]["value_float"] == 40.8
    assert envelope["validation_report"]["status"] == "ok"
    assert Path(envelope["manifest_path"]).exists()


def test_build_dataset_manifest_accepts_json_strings_and_leading_dot_floats(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(server, "OUTPUT_DIR", tmp_path)
    dataset = json.dumps({"dataset_id": "example-2026"})
    tables = json.dumps(
        [
            {
                "caption": "Table 1",
                "columns": [{"label": "Bin"}, {"label": "P"}],
                "rows": [["1-5", ".09"], ["6-10", ".27"]],
                "footnotes": [{"footnote_key": "fn1", "text": "A note", "scope": "table"}],
            }
        ]
    )
    envelope = json.loads(server.build_dataset_manifest(dataset, tables)[0].text)
    jsonschema.validate(envelope["manifest"], load("dataset-manifest.schema.json"))
    observations = envelope["manifest"]["tables"][0]["observations"]
    assert observations[1]["value_text"] == ".09"
    assert observations[1]["value_float"] == 0.09


def test_build_dataset_manifest_rejects_unknown_and_malformed_input() -> None:
    with pytest.raises(ValueError, match="unknown field"):
        server.build_dataset_manifest(
            {"dataset_id": "example-2026", "unexpected": 1},
            [{"columns": [{"label": "A"}], "rows": [["1"]]}],
        )
    with pytest.raises(ValueError, match="cells for"):
        server.build_dataset_manifest(
            {"dataset_id": "example-2026"},
            [{"columns": [{"label": "A"}], "rows": [["1", "2"]]}],
        )
    with pytest.raises(ValueError, match="footnote_keys"):
        server.build_dataset_manifest(
            {"dataset_id": "example-2026"},
            [{"columns": [{"label": "A"}], "rows": [["1"]], "footnote_keys": [["fn1"], []]}],
        )


def test_build_report_and_write_envelope(tmp_path: Path) -> None:
    example = load("dataset-manifest.example.json")
    report = manifest_builder.build_validation_report(
        status="ok",
        checks=[],
        summary={"tables": 1, "panels": 1, "columns": 2, "observations": 4, "footnotes": 1},
        tool_version="0.2.0",
    )
    jsonschema.validate(report, load("validation-report.schema.json"))

    envelope = manifest_builder.build_envelope(example, report)
    jsonschema.validate(envelope, load("dataset-envelope.schema.json"))

    path = manifest_builder.write_envelope(envelope, tmp_path)
    assert path.exists()
    assert path.parent.name == "manifests"
    written = manifest_builder.read_envelope(path)
    assert written["manifest"] == example
    assert written["manifest_path"] == str(path)
