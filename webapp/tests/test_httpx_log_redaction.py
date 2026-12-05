"""httpx's own request log must not carry API keys sent as query parameters.

httpx logs ``HTTP Request: GET <full URL> "HTTP/1.1 200 OK"`` at INFO, and
main.py runs the root logger at INFO, so that line reaches
``docker compose logs``. These tests drive a real httpx request through
MockTransport and inspect what the ``httpx`` logger actually emitted.
"""

import logging

import httpx
import pytest

from services.utils.redact import (
    RedactUrlSecretsFilter,
    install_url_redaction,
    sanitize_url,
)

SECRET = "SECRET-d41d8cd98f00b204"


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=b"ok")


def _request_lines(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "httpx" and r.getMessage().startswith("HTTP Request:")
    ]


@pytest.fixture
def redacted_httpx():
    install_url_redaction()
    yield
    lg = logging.getLogger("httpx")
    for f in [f for f in lg.filters if isinstance(f, RedactUrlSecretsFilter)]:
        lg.removeFilter(f)


# The three real providers' parameter names, with the key both last (where a
# greedy pattern would swallow the status) and in the middle.
@pytest.mark.parametrize("param", ["apikey", "api-key", "API_Key"])
@pytest.mark.parametrize("position", ["last", "middle"])
def test_httpx_request_line_masks_key(caplog, redacted_httpx, param, position):
    if position == "last":
        url = f"https://example.test/dhm?service=WCS&{param}={SECRET}"
    else:
        url = f"https://example.test/dhm?{param}={SECRET}&service=WCS"
    caplog.set_level(logging.INFO, logger="httpx")

    with httpx.Client(transport=httpx.MockTransport(_ok)) as client:
        assert client.get(url).status_code == 200

    lines = _request_lines(caplog)
    # Presence first: an empty capture would make the absence check meaningless.
    assert len(lines) == 1, f"httpx request line not captured: {caplog.records}"
    line = lines[0]
    assert "example.test/dhm" in line
    assert SECRET not in line
    assert f"{param}=***" in line
    assert "service=WCS" in line
    # The line is kept whole, status included.
    assert line.endswith('"HTTP/1.1 200 OK"')


def test_async_client_is_masked_too(caplog, redacted_httpx):
    import asyncio

    async def _ok_async(request):
        return httpx.Response(200)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_async)) as c:
            await c.get(f"https://example.test/x?apikey={SECRET}")

    caplog.set_level(logging.INFO, logger="httpx")
    asyncio.run(run())

    lines = _request_lines(caplog)
    assert len(lines) == 1
    assert SECRET not in lines[0]
    assert "apikey=***" in lines[0]


def test_install_is_idempotent(redacted_httpx):
    install_url_redaction()
    install_url_redaction()
    filters = logging.getLogger("httpx").filters
    assert sum(isinstance(f, RedactUrlSecretsFilter) for f in filters) == 1


def test_main_installs_the_filter():
    import main  # noqa: F401  (module import runs the logging setup)

    filters = logging.getLogger("httpx").filters
    assert any(isinstance(f, RedactUrlSecretsFilter) for f in filters)


def test_sanitize_url_keeps_text_after_the_url():
    msg = f'HTTP Request: GET https://h/p?a=1&api-key={SECRET} "HTTP/1.1 200 OK"'
    assert sanitize_url(msg) == 'HTTP Request: GET https://h/p?a=1&api-key=*** "HTTP/1.1 200 OK"'


def test_sanitize_url_encoded_separator():
    assert sanitize_url(f"u?apikey%3D{SECRET}&x=1") == "u?apikey%3D***&x=1"


def test_unrelated_url_is_untouched():
    url = "https://example.test/wms?service=WMS&layers=ortho&width=4096"
    assert sanitize_url(url) == url
