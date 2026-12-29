"""Environment parsing for the media service settings."""

from __future__ import annotations

import pytest

from pdf_figures.media.config import Settings
from pdf_figures.media.errors import ConfigurationError


def test_defaults() -> None:
    settings = Settings.from_env({})
    assert settings.host == "127.0.0.1"
    assert settings.port == 8091
    assert settings.token is None
    assert settings.allowed_hosts == ("localhost", "127.0.0.1")
    assert settings.max_body_bytes == 64 * 1024 * 1024
    assert settings.max_items == 50
    assert settings.ocr_langs == "eng"


def test_env_overrides() -> None:
    settings = Settings.from_env(
        {
            "PDF_MEDIA_HOST": "0.0.0.0",
            "PDF_MEDIA_PORT": "9000",
            "PDF_MEDIA_TOKEN": "s3cret",
            "PDF_MEDIA_ALLOWED_HOSTS": "pdf-media, localhost",
            "PDF_MEDIA_MAX_ITEMS": "10",
            "PDF_MEDIA_REQUEST_TIMEOUT": "45",
            "PDF_MEDIA_OCR_LANGS": "eng+fra",
        }
    )
    assert settings.host == "0.0.0.0"
    assert settings.port == 9000
    assert settings.token == "s3cret"
    assert settings.allowed_hosts == ("pdf-media", "localhost")
    assert settings.max_items == 10
    assert settings.request_timeout == 45.0
    assert settings.ocr_langs == "eng+fra"


def test_blank_token_disables_auth() -> None:
    assert Settings.from_env({"PDF_MEDIA_TOKEN": "   "}).token is None


@pytest.mark.parametrize(
    "env",
    [
        {"PDF_MEDIA_PORT": "http"},
        {"PDF_MEDIA_PORT": "0"},
        {"PDF_MEDIA_PORT": "70000"},
        {"PDF_MEDIA_MAX_ITEMS": "0"},
        {"PDF_MEDIA_MAX_BODY_BYTES": "10"},
        {"PDF_MEDIA_REQUEST_TIMEOUT": "-1"},
        {"PDF_MEDIA_ALLOWED_HOSTS": " , "},
        {"PDF_MEDIA_OCR_LANGS": "  "},
    ],
)
def test_invalid_env_is_a_configuration_error(env: dict[str, str]) -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env(env)
