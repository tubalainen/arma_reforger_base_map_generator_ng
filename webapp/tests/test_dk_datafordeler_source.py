"""
Denmark's DHM elevation comes from Datafordeleren, with an API key (#279).

Dataforsyningen closed ``dhm_wcs_DAF`` in its 2026-11-30 platform move: the
old ``DATAFORSYNINGEN_TOKEN`` got 403 on every request and every Danish map
fell back to Copernicus 30 m with only a log line to show for it.

The replacement is ``wcs.datafordeler.dk/DHMNedboer/dhm_wcs/1.0.0/WCS``,
coverage ``dhm_terraen``, with the key sent as ``?apikey=``. These tests pin
the config, check that the key really leaves as ``apikey`` (the fetcher used
to hard-code ``token`` / ``api-key``), and check that it is masked in the
error lines that reach the job log.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest

import services.elevation_service as es
from config import ELEVATION_CONFIGS

SECRET = "dk-test-key-0123456789abcdef-not-a-real-key"
# DK_small from the #279 verification: ~1.6 x 1.7 km, under the 2 km chunk cap.
DK_SMALL = (9.500, 55.700, 9.525, 55.715)
# DK_chunk: ~4 x 3.9 km, over the cap on both axes.
DK_CHUNK = (9.500, 56.150, 9.565, 56.185)


def test_dk_config_points_at_datafordeleren():
    cfg = ELEVATION_CONFIGS["DK"]
    assert cfg.endpoint == "https://wcs.datafordeler.dk/DHMNedboer/dhm_wcs/1.0.0/WCS"
    assert "dataforsyningen" not in cfg.endpoint
    assert cfg.version == "1.0.0"
    assert cfg.coverage_id == "dhm_terraen"
    assert cfg.native_crs == "EPSG:25832"
    assert cfg.resolution_m == 0.4
    assert cfg.format == "GTiff"
    assert cfg.auth_type == "api_key"
    assert cfg.auth_env_var == "DATAFORDELER_API_KEY"
    assert cfg.auth_param == "apikey"
    # 0.4 m tiles come back uncompressed (3.2 km = 256 MB, 73 s): keep chunking.
    assert 0 < cfg.max_area_m <= 2000


@pytest.fixture
def captured(monkeypatch):
    calls: list[dict] = []

    async def fake_single(endpoint, coverage_id, bbox, crs, width, height,
                          auth_params=None, format="image/tiff", **kw):
        calls.append({"kind": "single", "endpoint": endpoint,
                      "coverage": coverage_id, "auth": auth_params})
        return b"II*\x00fake"

    async def fake_chunked(endpoint, coverage_id, bbox, crs, width, height,
                           auth_params=None, **kw):
        calls.append({"kind": "chunked", "endpoint": endpoint,
                      "coverage": coverage_id, "auth": auth_params})
        return b"II*\x00fake"

    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", fake_single)
    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0_chunked", fake_chunked)
    return calls


@pytest.mark.parametrize("bbox, kind", [(DK_SMALL, "single"), (DK_CHUNK, "chunked")])
def test_dk_sends_key_as_apikey(monkeypatch, captured, bbox, kind):
    monkeypatch.setenv("DATAFORDELER_API_KEY", SECRET)

    data = asyncio.run(es.fetch_elevation_for_country("DK", bbox, 512, 512))

    assert data is not None
    assert len(captured) == 1
    call = captured[0]
    assert call["kind"] == kind
    assert call["endpoint"].startswith("https://wcs.datafordeler.dk/")
    assert call["coverage"] == "dhm_terraen"
    assert call["auth"] == {"apikey": SECRET}


def test_old_token_alone_is_not_used(monkeypatch, captured):
    """The dead DATAFORSYNINGEN_TOKEN must not be sent anywhere as a key."""
    monkeypatch.delenv("DATAFORDELER_API_KEY", raising=False)
    monkeypatch.setenv("DATAFORSYNINGEN_TOKEN", SECRET)

    assert asyncio.run(es.fetch_elevation_for_country("DK", DK_SMALL, 512, 512)) is None
    assert captured == []


def test_finland_keeps_default_api_key_param(monkeypatch):
    """auth_param is opt-in: Finland still sends ``api-key``."""
    seen: list = []

    async def fake_2_0(*args, auth_params=None, **kw):
        seen.append(auth_params)
        return b"II*\x00fake"

    async def as_is(data, *args):
        return data  # the fake bytes are no raster to look for -9999 in

    monkeypatch.setattr(es, "fill_past_the_border", as_is)
    monkeypatch.setattr(es, "fetch_elevation_wcs_2_0", fake_2_0)
    monkeypatch.setattr(es, "fetch_elevation_wcs_2_0_chunked", fake_2_0)
    monkeypatch.setenv("NLS_FINLAND_API_KEY", SECRET)

    assert asyncio.run(es.fetch_elevation_for_country(
        "FI", (24.90, 60.17, 24.92, 60.18), 256, 256)) is not None
    assert seen == [{"api-key": SECRET}]


def test_sanitize_url_masks_apikey():
    url = (
        "https://wcs.datafordeler.dk/DHMNedboer/dhm_wcs/1.0.0/WCS?SERVICE=WCS"
        f"&apikey={SECRET}&COVERAGE=dhm_terraen"
    )
    out = es._sanitize_url(url)
    assert "apikey=***" in out
    assert "COVERAGE=dhm_terraen" in out
    assert SECRET not in out


def test_rejected_key_is_masked_in_error_logs(monkeypatch, caplog):
    """A 401 from Datafordeleren logs the URL; the key must not be in it."""
    monkeypatch.setenv("DATAFORDELER_API_KEY", SECRET)

    async def reject(client, endpoint, params, *a, **kw):
        request = httpx.Request("GET", endpoint, params=params)
        response = httpx.Response(
            401, request=request,
            json={"title": "Unauthorized", "errorCode": "DAF-AUTH-0005"},
        )
        response.raise_for_status()  # the real HTTPStatusError, URL in str(e)

    monkeypatch.setattr(es, "_wcs_request_with_retry", reject)

    with caplog.at_level(logging.DEBUG, logger=es.logger.name):
        assert asyncio.run(es.fetch_elevation_for_country("DK", DK_SMALL, 512, 512)) is None

    text = "\n".join(r.getMessage() for r in caplog.records)
    # Presence first: the URL line was logged and carries the masked key.
    assert "wcs.datafordeler.dk" in text
    assert "apikey=***" in text
    assert SECRET not in text


def test_unexpected_error_text_is_masked(monkeypatch, caplog):
    """The catch-all error line runs the exception text through the sanitiser."""
    monkeypatch.setenv("DATAFORDELER_API_KEY", SECRET)

    async def boom(*a, **kw):
        raise RuntimeError(f"bad url https://wcs.datafordeler.dk/x?apikey={SECRET}")

    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", boom)

    with caplog.at_level(logging.ERROR, logger=es.logger.name):
        assert asyncio.run(es.fetch_elevation_for_country("DK", DK_SMALL, 512, 512)) is None

    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "apikey=***" in text
    assert SECRET not in text
