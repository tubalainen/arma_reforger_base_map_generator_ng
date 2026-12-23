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
    # Put back what was there: main.py installs the filter when it is first
    # imported, which another test module may already have done in this run.
    lg = logging.getLogger("httpx")
    before = list(lg.filters)
    install_url_redaction()
    yield
    lg.filters[:] = before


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


def test_opentopography_error_log_masks_key(caplog, monkeypatch):
    """A rejected key raises HTTPStatusError, whose str() embeds the full URL.

    That record is on a services.* logger, so it reaches both docker logs and
    the job Activity Log.
    """
    import asyncio

    from services import elevation_service

    async def _unauthorized(request):
        return httpx.Response(401, content=b"Invalid API key")

    real_client = httpx.AsyncClient

    def _client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_unauthorized)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _client)
    caplog.set_level(logging.ERROR, logger="services.elevation_service")

    bbox = {"west": 10.0, "south": 55.0, "east": 10.1, "north": 55.1}
    result = asyncio.run(
        elevation_service.fetch_elevation_opentopography(bbox, api_key=SECRET)
    )
    assert result is None

    failures = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("OpenTopography request failed:")
    ]
    # Presence first, and the message must actually contain the URL.
    assert len(failures) == 1, f"failure not logged: {caplog.records}"
    assert "401" in failures[0]
    assert "API_Key=***" in failures[0]
    assert SECRET not in failures[0]


def test_opentopography_non_tiff_body_masks_key(caplog, monkeypatch):
    """A 200 with an error body that echoes the request URL is logged masked."""
    import asyncio

    from services import elevation_service

    async def _echo(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=f"Error: bad request for {request.url}".encode(),
        )

    real_client = httpx.AsyncClient

    def _client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(_echo)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _client)
    caplog.set_level(logging.ERROR, logger="services.elevation_service")

    bbox = {"west": 10.0, "south": 55.0, "east": 10.1, "north": 55.1}
    result = asyncio.run(
        elevation_service.fetch_elevation_opentopography(bbox, api_key=SECRET)
    )
    assert result is None

    lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("OpenTopography returned non-TIFF response:")
    ]
    assert len(lines) == 1, f"non-TIFF body not logged: {caplog.records}"
    assert "API_Key=***" in lines[0]
    assert SECRET not in lines[0]


def test_sanitize_url_keeps_text_after_the_url():
    msg = f'HTTP Request: GET https://h/p?a=1&api-key={SECRET} "HTTP/1.1 200 OK"'
    assert sanitize_url(msg) == 'HTTP Request: GET https://h/p?a=1&api-key=*** "HTTP/1.1 200 OK"'


def test_sanitize_url_encoded_separator():
    assert sanitize_url(f"u?apikey%3D{SECRET}&x=1") == "u?apikey%3D***&x=1"


def test_unrelated_url_is_untouched():
    url = "https://example.test/wms?service=WMS&layers=ortho&width=4096"
    assert sanitize_url(url) == url
