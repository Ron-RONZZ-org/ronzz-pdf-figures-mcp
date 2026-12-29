"""End-to-end tests of the media HTTP service (a live server on a random port)."""

from __future__ import annotations

import base64
import http.client
import io
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from pdf_figures.media.config import Settings
from pdf_figures.media.render import MAX_WIDTH
from pdf_figures.media.service import MediaServer

TOKEN = "test-token-not-a-real-secret"


@contextmanager
def running_service(**overrides: object) -> Iterator[MediaServer]:
    settings = Settings(**{"host": "127.0.0.1", "port": 0, **overrides})
    server = MediaServer(settings)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(
    server: MediaServer,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        received = {name.lower(): value for name, value in response.getheaders()}
        return response.status, received, response.read()
    finally:
        connection.close()


def post_pdf(
    server: MediaServer,
    path: str,
    pdf_bytes: bytes,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    return request(
        server,
        "POST",
        path,
        body=pdf_bytes,
        headers={"Content-Type": "application/pdf", **(headers or {})},
    )


def post_json(server: MediaServer, path: str, payload: dict) -> tuple[int, dict[str, str], bytes]:
    return request(
        server,
        "POST",
        path,
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )


def outline_pdf(path: Path) -> bytes:
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for number, (chapter, section) in enumerate(
        [("Introduction", None), ("Methods", "Setup")], start=1
    ):
        pdf.bookmarkPage(f"p{number}")
        pdf.addOutlineEntry(chapter, f"p{number}", level=0)
        if section:
            pdf.bookmarkPage(f"p{number}-section")
            pdf.addOutlineEntry(section, f"p{number}-section", level=1)
        pdf.setFont("Helvetica", 10)
        pdf.drawString(60, 700, f"page {number}")
        pdf.showPage()
    pdf.save()
    return path.read_bytes()


def _diagram_page(pdf: canvas.Canvas, caption_y: float, caption: str) -> None:
    pdf.rect(150, caption_y + 20, 300, 200, stroke=1, fill=0)
    pdf.line(150, caption_y + 20, 450, caption_y + 220)
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(150, caption_y, caption)


def two_page_figure_pdf(path: Path) -> bytes:
    """Two pages, one captioned figure each."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for number in (1, 2):
        pdf.setFont("Helvetica", 10)
        pdf.drawString(60, 780, "Lorem ipsum dolor sit amet, consectetur adipiscing elit.")
        _diagram_page(pdf, 220, f"Figure {number}: A fixture diagram.")
        pdf.showPage()
    pdf.save()
    return path.read_bytes()


def one_page_two_figures_pdf(path: Path) -> bytes:
    """One page with two captioned figures stacked vertically."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica", 10)
    pdf.drawString(60, 800, "Lorem ipsum dolor sit amet, consectetur adipiscing elit.")
    _diagram_page(pdf, 520, "Figure 1: The upper fixture diagram.")
    _diagram_page(pdf, 200, "Figure 2: The lower fixture diagram.")
    pdf.showPage()
    pdf.save()
    return path.read_bytes()


# ---- /healthz and /v1/outline ----------------------------------------------


def test_healthz() -> None:
    with running_service() as server:
        status, headers, body = request(server, "GET", "/healthz")
    assert status == 200
    assert headers["content-type"].startswith("application/json")
    payload = json.loads(body)
    assert payload["status"] == "ok"
    assert isinstance(payload["version"], str) and payload["version"]
    assert isinstance(payload["ocr_available"], bool)


def test_outline(tmp_path: Path) -> None:
    data = outline_pdf(tmp_path / "outline.pdf")
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/outline", data)
    assert status == 200
    assert json.loads(body) == [
        {"level": 1, "title": "Introduction", "page": 1},
        {"level": 1, "title": "Methods", "page": 2},
        {"level": 2, "title": "Setup", "page": 2},
    ]


# ---- /v1/detect -------------------------------------------------------------


def test_detect_figure_fixture(fixtures) -> None:
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/detect", fixtures["raster"].read_bytes())
    assert status == 200
    payload = json.loads(body)
    assert payload["pages"] == 1
    item = payload["items"][0]
    assert item["id"] == "fig-1"
    assert item["kind"] == "figure"
    assert item["page"] == 1
    assert item["caption_found"] is True
    assert item["caption"].startswith("Figure 1")
    assert item["embedded_raster"] is True
    assert len(item["bbox"]) == 4


def test_detect_table_fixture(fixtures) -> None:
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/detect?pages=1", fixtures["table"].read_bytes())
    assert status == 200
    table = json.loads(body)["items"][0]
    assert table["id"] == "tab-1"
    assert table["kind"] == "table"


def test_detect_page_range_outside_the_document(fixtures) -> None:
    with running_service() as server:
        status, _, body = post_pdf(
            server, "/v1/detect?pages=2-3&ocr=off", fixtures["no_figures"].read_bytes()
        )
    assert status == 200
    assert json.loads(body)["items"] == []


def test_detect_rejects_unknown_query(fixtures) -> None:
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/detect?page=1", fixtures["raster"].read_bytes())
    assert status == 400
    assert json.loads(body)["error"] == "bad_request"


# ---- /v1/render -------------------------------------------------------------


def test_render_returns_a_capped_png(tmp_path: Path) -> None:
    data = outline_pdf(tmp_path / "render.pdf")
    payload = {
        "pdf": base64.b64encode(data).decode("ascii"),
        "page": 1,
        "bbox": [50, 50, 450, 400],
        "dpi": 900,
    }
    with running_service() as server:
        status, headers, png = post_json(server, "/v1/render", payload)
    assert status == 200
    assert headers["content-type"] == "image/png"
    assert png.startswith(b"\x89PNG")
    width = int(headers["x-pdf-media-width"])
    height = int(headers["x-pdf-media-height"])
    assert width <= MAX_WIDTH
    assert float(headers["x-pdf-media-dpi"]) <= 300.0
    assert int(headers["x-pdf-media-bytes"]) == len(png)
    with Image.open(io.BytesIO(png)) as image:
        assert (image.width, image.height) == (width, height)


def test_render_whole_page_without_bbox(tmp_path: Path) -> None:
    data = outline_pdf(tmp_path / "render-page.pdf")
    payload = {"pdf": base64.b64encode(data).decode("ascii"), "page": 2}
    with running_service() as server:
        status, headers, png = post_json(server, "/v1/render", payload)
    assert status == 200
    assert png.startswith(b"\x89PNG")
    assert int(headers["x-pdf-media-width"]) <= MAX_WIDTH


def test_render_rejects_bad_fields(fixtures) -> None:
    encoded = base64.b64encode(fixtures["raster"].read_bytes()).decode("ascii")
    cases = [
        {"pdf": encoded, "page": 1, "bbox": [0, 0, 10]},
        {"pdf": encoded, "page": 1, "bbox": [100, 100, 100, 200]},
        {"pdf": encoded, "page": 7},
        {"pdf": encoded, "page": 1, "dpi": "high"},
        {"pdf": encoded, "page": 1, "extra": 1},
        {"pdf": "not base64!", "page": 1},
        {"page": 1},
    ]
    with running_service() as server:
        for payload in cases:
            status, _, body = post_json(server, "/v1/render", payload)
            assert status == 400, payload
            assert json.loads(body)["error"] == "bad_request"


# ---- /v1/extract ------------------------------------------------------------


def test_extract_returns_png_per_candidate(fixtures) -> None:
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/extract", fixtures["table"].read_bytes())
    assert status == 200
    payload = json.loads(body)
    assert payload["next_page"] is None
    assert payload["max_items"] == 50
    item = payload["items"][0]
    assert item["id"] == "tab-1"
    png = base64.b64decode(item["png"])
    assert png.startswith(b"\x89PNG")
    assert item["width"] <= MAX_WIDTH
    assert item["bytes"] == len(png)
    assert item["dpi"] <= 300.0


def test_extract_batches_on_a_page_boundary(tmp_path: Path) -> None:
    data = two_page_figure_pdf(tmp_path / "two-pages.pdf")
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/extract?max_items=1", data)
        assert status == 200
        first = json.loads(body)
        assert [item["id"] for item in first["items"]] == ["fig-1"]
        assert first["next_page"] == 2

        status, _, body = post_pdf(server, "/v1/extract?pages=2&max_items=1", data)
        assert status == 200
        second = json.loads(body)
        assert [item["id"] for item in second["items"]] == ["fig-2"]
        assert second["next_page"] is None


def test_extract_notes_a_page_that_exceeds_max_items(tmp_path: Path) -> None:
    data = one_page_two_figures_pdf(tmp_path / "one-page.pdf")
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/extract?max_items=1", data)
    assert status == 200
    payload = json.loads(body)
    assert [item["id"] for item in payload["items"]] == ["fig-1"]
    assert payload["next_page"] is None
    assert any("max_items=1" in note for note in payload["notes"])


def test_extract_clamps_max_items_to_the_configured_limit(fixtures) -> None:
    with running_service(max_items=3) as server:
        status, _, body = post_pdf(
            server, "/v1/extract?max_items=99", fixtures["raster"].read_bytes()
        )
    assert status == 200
    assert json.loads(body)["max_items"] == 3


# ---- auth, host allowlist, size cap, bad input ------------------------------


def test_bearer_token_required_when_configured(fixtures) -> None:
    data = fixtures["raster"].read_bytes()
    with running_service(token=TOKEN) as server:
        status, headers, body = post_pdf(server, "/v1/detect", data)
        assert status == 401
        assert headers["www-authenticate"] == "Bearer"
        assert TOKEN not in body.decode("utf-8")

        denied, _, _ = post_pdf(
            server, "/v1/detect", data, headers={"Authorization": "Bearer wrong-token"}
        )
        assert denied == 401

        allowed, _, _ = post_pdf(
            server, "/v1/detect", data, headers={"Authorization": f"Bearer {TOKEN}"}
        )
        assert allowed == 200

        health, _, _ = request(server, "GET", "/healthz")
        assert health == 200


def test_host_allowlist(fixtures) -> None:
    data = fixtures["raster"].read_bytes()
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/detect", data, headers={"Host": "evil.example"})
        assert status == 403
        assert json.loads(body)["error"] == "forbidden"
    with running_service(allowed_hosts=("pdf-media", "127.0.0.1")) as server:
        status, _, _ = post_pdf(server, "/v1/detect", data, headers={"Host": "pdf-media:8091"})
        assert status == 200


def test_body_size_cap(fixtures) -> None:
    with running_service(max_body_bytes=1024) as server:
        status, _, body = post_pdf(server, "/v1/detect", fixtures["raster"].read_bytes())
    assert status == 413
    assert json.loads(body)["error"] == "payload_too_large"


def test_invalid_pdf_is_a_422() -> None:
    with running_service() as server:
        status, _, body = post_pdf(server, "/v1/detect", b"not a pdf at all")
    assert status == 422
    assert json.loads(body)["error"] == "invalid_document"
    assert "traceback" not in body.decode("utf-8").lower()


def test_wrong_content_type_is_a_415(fixtures) -> None:
    with running_service() as server:
        status, _, _ = request(
            server,
            "POST",
            "/v1/detect",
            body=fixtures["raster"].read_bytes(),
            headers={"Content-Type": "application/json"},
        )
    assert status == 415


def test_unknown_route_and_method() -> None:
    with running_service() as server:
        status, _, body = request(server, "GET", "/v1/nope")
        assert status == 404
        assert json.loads(body)["error"] == "not_found"

        method, _, _ = post_pdf(server, "/healthz", b"x")
        assert method == 405

        get_post, _, _ = request(server, "GET", "/v1/detect")
        assert get_post == 405
