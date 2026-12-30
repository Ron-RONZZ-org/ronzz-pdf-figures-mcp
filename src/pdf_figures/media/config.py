"""Environment-driven settings for the PDF media service.

The service binds loopback by default and only answers requests whose ``Host``
header is allowlisted; a bearer token is optional but required as soon as the
service is reachable by more than one trusted caller.  Every value is read once
at start-up, so a change needs a restart.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from .errors import ConfigurationError

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8091
DEFAULT_ALLOWED_HOSTS = "localhost,127.0.0.1"
DEFAULT_MAX_BODY_BYTES = 64 * 1024 * 1024
DEFAULT_REQUEST_TIMEOUT = 120.0
DEFAULT_MAX_ITEMS = 50
DEFAULT_OCR_LANGS = "eng"
DEFAULT_OCR_DPI = 200
DEFAULT_OCR_CACHE_DIR = ""


def _integer(env: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be an integer (got {raw!r}).") from error
    if not minimum <= value <= maximum:
        raise ConfigurationError(f"{name} must be in {minimum}..{maximum} (got {value}).")
    return value


def _seconds(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number of seconds (got {raw!r}).") from error
    if value <= 0:
        raise ConfigurationError(f"{name} must be positive (got {value}).")
    return value


@dataclass(frozen=True)
class Settings:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    token: str | None = None
    allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1")
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    max_items: int = DEFAULT_MAX_ITEMS
    ocr_langs: str = DEFAULT_OCR_LANGS
    ocr_dpi: int = DEFAULT_OCR_DPI
    ocr_cache_dir: str = DEFAULT_OCR_CACHE_DIR

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if env is None else env
        token = (source.get("PDF_MEDIA_TOKEN") or "").strip() or None
        hosts_raw = source.get("PDF_MEDIA_ALLOWED_HOSTS", DEFAULT_ALLOWED_HOSTS)
        allowed = tuple(host.strip().lower() for host in hosts_raw.split(",") if host.strip())
        if not allowed:
            raise ConfigurationError("PDF_MEDIA_ALLOWED_HOSTS must name at least one host.")
        ocr_langs = (source.get("PDF_MEDIA_OCR_LANGS") or DEFAULT_OCR_LANGS).strip()
        if not ocr_langs:
            raise ConfigurationError("PDF_MEDIA_OCR_LANGS must name at least one language.")
        return cls(
            host=(source.get("PDF_MEDIA_HOST") or DEFAULT_HOST).strip() or DEFAULT_HOST,
            port=_integer(source, "PDF_MEDIA_PORT", DEFAULT_PORT, minimum=1, maximum=65535),
            token=token,
            allowed_hosts=allowed,
            max_body_bytes=_integer(
                source,
                "PDF_MEDIA_MAX_BODY_BYTES",
                DEFAULT_MAX_BODY_BYTES,
                minimum=1024,
                maximum=2 * 1024 * 1024 * 1024,
            ),
            request_timeout=_seconds(source, "PDF_MEDIA_REQUEST_TIMEOUT", DEFAULT_REQUEST_TIMEOUT),
            max_items=_integer(
                source, "PDF_MEDIA_MAX_ITEMS", DEFAULT_MAX_ITEMS, minimum=1, maximum=500
            ),
            ocr_langs=ocr_langs,
            ocr_dpi=_integer(
                source, "PDF_MEDIA_OCR_DPI", DEFAULT_OCR_DPI, minimum=72, maximum=600
            ),
            ocr_cache_dir=(source.get("PDF_MEDIA_OCR_CACHE_DIR") or DEFAULT_OCR_CACHE_DIR).strip(),
        )
