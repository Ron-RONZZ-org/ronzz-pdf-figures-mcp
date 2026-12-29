"""Errors raised by the PDF media HTTP service.

Every failure the service reports has exactly one class here, paired with the
HTTP status the caller sees.  A :class:`MediaError` message is written for the
caller; anything unexpected is logged with a traceback and answered with a
generic 500.
"""

from __future__ import annotations


class MediaError(Exception):
    """Base of the media-service failures; ``status`` is the HTTP status."""

    status = 500
    code = "internal_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code


class ConfigurationError(MediaError):
    """The service cannot start with the given environment."""

    status = 500
    code = "configuration_error"


class BadRequest(MediaError):
    status = 400
    code = "bad_request"


class Unauthorized(MediaError):
    status = 401
    code = "unauthorized"


class Forbidden(MediaError):
    status = 403
    code = "forbidden"


class NotFound(MediaError):
    status = 404
    code = "not_found"


class MethodNotAllowed(MediaError):
    status = 405
    code = "method_not_allowed"


class RequestTimeout(MediaError):
    status = 408
    code = "timeout"


class PayloadTooLarge(MediaError):
    status = 413
    code = "payload_too_large"


class UnsupportedMediaType(MediaError):
    status = 415
    code = "unsupported_media_type"


class InvalidDocument(MediaError):
    status = 422
    code = "invalid_document"
