"""Standalone HTTP media service: outline, detect, render and extract PDF media.

Endpoints (every response is JSON except ``/v1/render``, which returns PNG):

  GET  /healthz                {"status": "ok", "version": …, "ocr_available": …}
  POST /v1/outline             PDF bytes -> [{"level", "title", "page"}, …]
  POST /v1/detect?pages=&ocr=  PDF bytes -> {"pages", "items", "scanned_pages", "notes"}
  POST /v1/render              JSON {pdf, page, bbox?, dpi?} -> PNG bytes
  POST /v1/extract?pages=&ocr=&max_items=  PDF bytes -> {"items": [{…, "png"}], "next_page"}

The PDF bytes are sent raw (``Content-Type: application/pdf``) except on
``/v1/render``, whose body is JSON and carries the PDF as base64.  Host/port,
bearer token, allowed ``Host`` headers, body cap and limits come from the
environment (:class:`pdf_figures.media.config.Settings`).  Logs go to stderr.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from urllib.parse import parse_qs, urlsplit

from ..inventory import build_inventory
from ..ocr import ocr_available
from .config import Settings
from .errors import (
    BadRequest,
    ConfigurationError,
    Forbidden,
    MediaError,
    MethodNotAllowed,
    NotFound,
    PayloadTooLarge,
    RequestTimeout,
    Unauthorized,
    UnsupportedMediaType,
)
from .extract import extract_document
from .items import media_item
from .parsing import bbox_field, decode_pdf_field, open_pdf, page_field, parse_page_range, work_slot
from .render import DEFAULT_DPI, clamp_dpi, render_media_png

log = logging.getLogger("pdf_figures.media")

OCR_MODES = ("auto", "off")
POST_ROUTES = frozenset({"/v1/outline", "/v1/detect", "/v1/render", "/v1/extract"})
RENDER_KEYS = frozenset({"pdf", "page", "bbox", "dpi"})


def service_version() -> str:
    """The installed distribution version, or a source-tree marker."""
    try:
        return metadata.version("pdf-figures-mcp")
    except metadata.PackageNotFoundError:
        return "0.0.0+source"


class MediaRequestHandler(BaseHTTPRequestHandler):
    """One HTTP request; every route answers JSON or PNG with a full body."""

    server_version = "pdf-media"
    sys_version = ""
    server: MediaServer

    # ---- lifecycle -----------------------------------------------------

    @property
    def settings(self) -> Settings:
        return self.server.settings

    def setup(self) -> None:
        # Socket timeout: bounds the read of a slow or stalled request body.
        self.timeout = self.settings.request_timeout
        self._response_sent = False
        super().setup()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        log.debug("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        started = time.monotonic()
        try:
            status = self._route(method)
        except MediaError as error:
            status = self._send_error(error)
        except TimeoutError:
            status = self._send_error(
                RequestTimeout("the request timed out; raise the client timeout and retry.")
            )
        except Exception:  # noqa: BLE001 - one bad request must not kill the server thread
            log.exception("unhandled error for %s %s", method, self.path)
            status = self._send_error(MediaError("internal server error"))
        log.info(
            "%s %s -> %s in %.0f ms",
            method,
            self.path,
            status,
            1000 * (time.monotonic() - started),
        )

    def _route(self, method: str) -> int:
        self._check_allowed_host()
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path == "/healthz":
            if method != "GET":
                raise MethodNotAllowed("/healthz accepts GET.")
            return self._healthz()
        if path not in POST_ROUTES:
            raise NotFound(f"no such endpoint: {path}")
        if method != "POST":
            raise MethodNotAllowed(f"{path} accepts POST.")
        self._check_auth()
        handler = {
            "/v1/outline": self._post_outline,
            "/v1/detect": self._post_detect,
            "/v1/render": self._post_render,
            "/v1/extract": self._post_extract,
        }[path]
        return handler()

    # ---- guards --------------------------------------------------------

    def _check_allowed_host(self) -> None:
        header = self.headers.get("Host")
        if not header:
            raise Forbidden("the request has no Host header.")
        hostname = (urlsplit(f"//{header}").hostname or "").lower()
        allowed = self.settings.allowed_hosts
        if hostname not in allowed:
            raise Forbidden(
                f"host {hostname!r} is not allowed; add it to PDF_MEDIA_ALLOWED_HOSTS "
                f"(currently: {', '.join(allowed)})."
            )

    def _check_auth(self) -> None:
        token = self.settings.token
        if token is None:
            return
        header = self.headers.get("Authorization", "")
        scheme, _, credential = header.partition(" ")
        if scheme.lower() != "bearer" or not credential.strip():
            raise Unauthorized("send the bearer token in the Authorization header.")
        if not hmac.compare_digest(credential.strip(), token):
            raise Unauthorized("the bearer token was rejected.")

    def _content_length(self) -> int:
        raw = self.headers.get("Content-Length")
        if raw is None:
            raise BadRequest("Content-Length is required (chunked bodies are not supported).")
        try:
            length = int(raw)
        except ValueError as error:
            raise BadRequest(f"Content-Length {raw!r} is not an integer.") from error
        if length < 0:
            raise BadRequest(f"Content-Length {length} is negative.")
        return length

    def _read_body(self) -> bytes:
        length = self._content_length()
        if length > self.settings.max_body_bytes:
            raise PayloadTooLarge(
                f"request body is {length} bytes; the limit is "
                f"{self.settings.max_body_bytes} bytes (PDF_MEDIA_MAX_BODY_BYTES)."
            )
        if length == 0:
            raise BadRequest("the request body is empty.")
        data = self.rfile.read(length)
        if len(data) != length:
            raise BadRequest(f"expected {length} body bytes, received {len(data)}.")
        return data

    def _content_type(self) -> str:
        return (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()

    def _read_pdf_body(self) -> bytes:
        content_type = self._content_type()
        if content_type != "application/pdf":
            raise UnsupportedMediaType(
                f"send the PDF as the raw body with Content-Type application/pdf "
                f"(got {content_type or 'no Content-Type'!r})."
            )
        return self._read_body()

    def _read_json(self) -> dict:
        content_type = self._content_type()
        if content_type != "application/json":
            raise UnsupportedMediaType(
                f"send a JSON body with Content-Type application/json "
                f"(got {content_type or 'no Content-Type'!r})."
            )
        try:
            payload = json.loads(self._read_body())
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise BadRequest(f"the JSON body is not valid: {error}") from error
        if not isinstance(payload, dict):
            raise BadRequest("the JSON body must be an object.")
        return payload

    def _query(self, allowed: frozenset[str]) -> dict[str, str]:
        parsed = parse_qs(urlsplit(self.path).query, keep_blank_values=False)
        unknown = sorted(set(parsed) - allowed)
        if unknown:
            accepted = ", ".join(sorted(allowed)) or "none"
            raise BadRequest(
                f"unknown query parameter(s): {', '.join(unknown)} (accepted: {accepted})."
            )
        values: dict[str, str] = {}
        for key, entries in parsed.items():
            if len(entries) > 1:
                raise BadRequest(f"query parameter {key!r} was given more than once.")
            values[key] = entries[0]
        return values

    def _ocr_mode(self, value: str | None) -> str:
        mode = (value or "auto").strip().lower()
        if mode not in OCR_MODES:
            raise BadRequest(f"ocr must be one of {', '.join(OCR_MODES)} (got {mode!r}).")
        return mode

    def _max_items(self, value: str | None) -> int:
        ceiling = self.settings.max_items
        if value is None or not value.strip():
            return ceiling
        try:
            requested = int(value)
        except ValueError as error:
            raise BadRequest(f"max_items must be an integer (got {value!r}).") from error
        if requested < 1:
            raise BadRequest(f"max_items must be >= 1 (got {requested}).")
        if requested > ceiling:
            log.warning("max_items=%s exceeds the limit %s; clamping", requested, ceiling)
        return min(requested, ceiling)

    # ---- responses -----------------------------------------------------

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        *,
        status: int = 200,
        extra_headers: dict[str, str] | None = None,
    ) -> int:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if body:
            self.wfile.write(body)
        self._response_sent = True
        return status

    def _send_json(
        self,
        payload: object,
        *,
        status: int = 200,
        extra_headers: dict[str, str] | None = None,
    ) -> int:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self._send_bytes(
            body,
            "application/json; charset=utf-8",
            status=status,
            extra_headers=extra_headers,
        )

    def _send_error(self, error: MediaError) -> int:
        if self._response_sent:
            log.error("cannot report %s: the response was already sent", error.code)
            return error.status
        headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
        return self._send_json(
            {"error": error.code, "message": error.message},
            status=error.status,
            extra_headers=headers,
        )

    # ---- endpoints -----------------------------------------------------

    def _healthz(self) -> int:
        return self._send_json(
            {
                "status": "ok",
                "version": service_version(),
                "ocr_available": ocr_available(),
            }
        )

    def _post_outline(self) -> int:
        self._query(frozenset())
        data = self._read_pdf_body()
        with open_pdf(data) as document, work_slot():
            toc = document.get_toc(simple=True)
        entries = [
            {
                "level": int(level),
                "title": str(title),
                "page": int(page) if int(page) >= 1 else None,
            }
            for level, title, page in toc
        ]
        return self._send_json(entries)

    def _post_detect(self) -> int:
        query = self._query(frozenset({"pages", "ocr"}))
        pages = parse_page_range(query.get("pages"))
        ocr = self._ocr_mode(query.get("ocr"))
        data = self._read_pdf_body()
        cache_key = hashlib.sha256(data).hexdigest() if self.settings.ocr_cache_dir else ""
        with open_pdf(data) as document:
            total = document.page_count
            with work_slot():
                inventory = build_inventory(
                    document,
                    pages,
                    ocr=ocr,
                    ocr_langs=self.settings.ocr_langs,
                    ocr_dpi=self.settings.ocr_dpi,
                    ocr_cache_dir=self.settings.ocr_cache_dir,
                    ocr_cache_key=cache_key,
                )
        return self._send_json(
            {
                "pages": total,
                "items": [media_item(candidate) for candidate in inventory.candidates],
                "scanned_pages": inventory.scanned_pages,
                "notes": inventory.notes,
            }
        )

    def _post_render(self) -> int:
        self._query(frozenset())
        payload = self._read_json()
        unknown = sorted(set(payload) - RENDER_KEYS)
        if unknown:
            raise BadRequest(
                f"unknown field(s): {', '.join(unknown)} "
                f"(accepted: {', '.join(sorted(RENDER_KEYS))})."
            )
        data = decode_pdf_field(payload)
        page_number = page_field(payload)
        dpi = clamp_dpi(payload.get("dpi", DEFAULT_DPI))
        with open_pdf(data) as document:
            if not 1 <= page_number <= document.page_count:
                raise BadRequest(f"page {page_number} is outside 1..{document.page_count}.")
            page = document[page_number - 1]
            bbox = bbox_field(payload.get("bbox"), page)
            with work_slot():
                rendered = render_media_png(page, bbox, dpi=dpi)
        return self._send_bytes(
            rendered.png,
            "image/png",
            extra_headers={
                "X-Pdf-Media-Width": str(rendered.width),
                "X-Pdf-Media-Height": str(rendered.height),
                "X-Pdf-Media-Dpi": f"{rendered.dpi:.1f}",
                "X-Pdf-Media-Bytes": str(rendered.size),
            },
        )

    def _post_extract(self) -> int:
        query = self._query(frozenset({"pages", "ocr", "max_items"}))
        pages = parse_page_range(query.get("pages"))
        ocr = self._ocr_mode(query.get("ocr"))
        max_items = self._max_items(query.get("max_items"))
        data = self._read_pdf_body()
        cache_key = hashlib.sha256(data).hexdigest() if self.settings.ocr_cache_dir else ""
        with open_pdf(data) as document:
            total = document.page_count
            requested = pages if pages is not None else list(range(1, total + 1))
            requested = [page for page in requested if 1 <= page <= total]
            # extract_document takes the work slot per page and per render.
            items, next_page, scanned, notes = extract_document(
                document,
                requested,
                ocr=ocr,
                ocr_langs=self.settings.ocr_langs,
                max_items=max_items,
                ocr_dpi=self.settings.ocr_dpi,
                ocr_cache_dir=self.settings.ocr_cache_dir,
                ocr_cache_key=cache_key,
            )
        return self._send_json(
            {
                "pages": total,
                "items": items,
                "next_page": next_page,
                "max_items": max_items,
                "scanned_pages": scanned,
                "notes": notes,
            }
        )


class MediaServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the settings for its handlers."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        settings: Settings,
        handler: type[BaseHTTPRequestHandler] = MediaRequestHandler,
    ) -> None:
        self.settings = settings
        super().__init__((settings.host, settings.port), handler)


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def serve(settings: Settings) -> None:
    server = MediaServer(settings)
    log.info(
        "pdf media service listening on http://%s:%s (token %s; allowed hosts: %s)",
        settings.host,
        server.server_address[1],
        "required" if settings.token else "not required",
        ", ".join(settings.allowed_hosts),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        server.server_close()


def main() -> int:
    configure_logging()
    try:
        settings = Settings.from_env()
    except ConfigurationError as error:
        log.error("configuration error: %s", error)
        return 1
    serve(settings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
