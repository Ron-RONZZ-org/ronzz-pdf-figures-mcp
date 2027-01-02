#!/usr/bin/env python3
"""Compare the local dataset-contract snapshot with the live wiki contract.

The snapshot in ``contract/`` is refreshed from the ronzz-wikibase emitter;
this check (scheduled weekly) fetches action=libresciencetools-dataset-contract
from the live wiki and fails when the served schemas/store fields differ from
the committed snapshot.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contract"
FILES = {
    "manifest_schema": "dataset-manifest.schema.json",
    "envelope_schema": "dataset-envelope.schema.json",
    "validation_report_schema": "validation-report.schema.json",
    "store_fields": "dataset-store-fields.json",
}


def fetch_contract(wiki_url: str) -> dict:
    # formatversion=2 is required: formatversion=1 applies MediaWiki's BC
    # transform, which drops boolean schema keywords (additionalProperties: false)
    query = urllib.parse.urlencode(
        {
            "action": "libresciencetools-dataset-contract",
            "format": "json",
            "formatversion": "2",
        }
    )
    url = f"{wiki_url.rstrip('/')}/api.php?{query}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "pdf-figures-mcp-live-contract/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main() -> int:
    wiki_url = os.environ.get("WIKI_URL", "https://librescience.org")
    try:
        payload = fetch_contract(wiki_url)
    except Exception as error:  # noqa: BLE001 - CLI surfaces the failure
        print(f"ERROR: could not fetch the dataset contract: {error}", file=sys.stderr)
        return 1
    body = payload.get("libresciencetoolsdatasetcontract")
    if not isinstance(body, dict):
        print(
            "ERROR: the wiki did not answer action=libresciencetools-dataset-contract "
            "(is the LibreScienceTools extension deployed?)",
            file=sys.stderr,
        )
        return 1
    if body.get("version") != "1.0":
        print(f"ERROR: unexpected contract version {body.get('version')!r}", file=sys.stderr)
        return 1
    served = body.get("contract")
    if not isinstance(served, dict):
        print("ERROR: the contract payload carries no contract document", file=sys.stderr)
        return 1
    drift = False
    for key, filename in FILES.items():
        local = json.loads((CONTRACT / filename).read_text(encoding="utf-8"))
        if local != served.get(key):
            drift = True
            print(f"DRIFT: served {key} differs from contract/{filename}")
    if drift:
        print(
            "Refresh the snapshot from ronzz-wikibase extensions/LibreScienceTools/contract/",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: contract snapshot matches {wiki_url} "
        f"(version {body['version']}, hash {str(body.get('hash', ''))[:12]}…)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
