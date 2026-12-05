"""
Mask credentials that travel in URL query strings before they reach a log.

Several elevation providers take their key as a query parameter
(Datafordeleren ``apikey``, Finland NLS ``api-key``, OpenTopography
``API_Key``). httpx logs every request at INFO as
``HTTP Request: GET <full URL> "HTTP/1.1 200 OK"``, and ``main.py`` runs the
root logger at INFO, so without a filter the key lands in
``docker compose logs`` — which users paste into GitHub issues.

httpcore is deliberately not filtered: its DEBUG traces log the request as
``<Request [b'GET']>`` (no URL) and the connection as host/port only.
"""

from __future__ import annotations

import logging
import re

_SENSITIVE_PARAMS = (
    "api-key", "API_Key", "api_key", "apikey", "token", "access_token", "key",
)

# The value stops at the next parameter, at whitespace or at a quote, so a
# URL embedded in a longer message (httpx's request line) keeps its tail.
_VALUE = r"""[^&\s"'#]+"""
_PATTERNS = [
    re.compile(rf"({re.escape(param)}{sep}){_VALUE}", re.IGNORECASE)
    for param in _SENSITIVE_PARAMS
    for sep in ("=", "%3D")
]


def sanitize_url(text: str) -> str:
    """Replace the value of every sensitive query parameter in *text* with ``***``.

    Works on a bare URL or on any message that contains one.
    """
    for pattern in _PATTERNS:
        text = pattern.sub(r"\1***", text)
    return text


class RedactUrlSecretsFilter(logging.Filter):
    """Rewrite a record's message with :func:`sanitize_url`. Never drops a record.

    httpx passes the URL as a ``%s`` argument, so the formatted message is
    sanitized and the args cleared; editing ``record.msg`` alone would miss it.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed record: leave it to the handler
            return True
        clean = sanitize_url(message)
        if clean != message:
            record.msg = clean
            record.args = None
        return True


# Loggers whose own records carry full request URLs. A logger-level filter
# only sees records created on that exact logger, not on its children.
_REDACTED_LOGGERS = ("httpx",)


def install_url_redaction() -> None:
    """Attach :class:`RedactUrlSecretsFilter` to the HTTP client loggers. Idempotent."""
    for name in _REDACTED_LOGGERS:
        lg = logging.getLogger(name)
        if not any(isinstance(f, RedactUrlSecretsFilter) for f in lg.filters):
            lg.addFilter(RedactUrlSecretsFilter())
