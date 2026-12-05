"""
The chunked elevation fetchers must merge their tiles off the event loop (#283).

``fetch_elevation_wcs_1_0_chunked`` and ``fetch_elevation_wcs_2_0_chunked`` are
``async def``, but they used to open, merge and resample the downloaded tiles
inline: ``rasterio.MemoryFile``, ``rasterio.merge.merge`` and
``rasterio.warp.reproject`` are GDAL calls. While they ran, the whole server
stopped answering: ``/status`` polling, ``/api/health`` and every other job.
When GDAL itself blocked, the server never came back (an Estonian 5 km map,
2026-12-05, 20+ minutes until restart).

The fix runs that work in ``_merge_chunk_tiles`` through
``asyncio.to_thread``. These tests slow the merge down on purpose and run a
second coroutine beside the fetch: if the merge is on the loop, that coroutine
cannot tick until the merge returns.

What this does NOT show, because it is not true: that a stuck GDAL call now
returns. The job that awaits it still waits, and a thread cannot be cancelled.
Only the rest of the server is spared.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
import rasterio
import rasterio.merge
from rasterio.transform import from_bounds

import services.elevation_service as es

CRS = "EPSG:25833"
# 4000 x 4000 m against a 2000 m limit -> 2x2 tiles, like a Norwegian map.
BBOX = (0.0, 0.0, 4000.0, 4000.0)
# Odd, so the mosaic (2 x 511) differs and the resample also runs in the thread.
WANT_W, WANT_H = 1023, 1023

# Long enough that a blocked loop is unmistakable, short enough for CI.
MERGE_BLOCK_S = 0.6
TICK_S = 0.01
# A loop that keeps running never goes this long without a tick; a loop blocked
# by the merge goes at least MERGE_BLOCK_S.
MAX_ALLOWED_GAP_S = 0.3


def _tile(bbox, w, h, value=123.0) -> bytes:
    x_min, y_min, x_max, y_max = bbox
    data = np.full((1, h, w), value, dtype=np.float32)
    profile = {
        "driver": "GTiff", "width": w, "height": h, "count": 1,
        "dtype": "float32", "crs": CRS,
        "transform": from_bounds(x_min, y_min, x_max, y_max, w, h),
    }
    memfile = rasterio.MemoryFile()
    with memfile.open(**profile) as ds:
        ds.write(data)
    return memfile.read()


async def _fake_wcs_1_0(endpoint, coverage_id, bbox, crs, width, height,
                        auth_params=None, format="image/tiff", **kw):
    return _tile(bbox, width, height)


async def _fake_wcs_2_0(endpoint, coverage_id, bbox, crs,
                        axis_labels=("E", "N"), width=None, height=None,
                        auth_params=None, supports_scalesize=True, **kw):
    return _tile(bbox, width, height)


def _call_1_0():
    return es.fetch_elevation_wcs_1_0_chunked(
        endpoint="https://example.invalid/wcs", coverage_id="dtm",
        bbox=BBOX, crs=CRS, width=WANT_W, height=WANT_H,
        max_area_m=2000, resolution_m=1.0,
    )


def _call_2_0():
    return es.fetch_elevation_wcs_2_0_chunked(
        endpoint="https://example.invalid/wcs", coverage_id="dtm",
        bbox=BBOX, crs=CRS, width=WANT_W, height=WANT_H,
        max_area_m=2000, resolution_m=1.0,
    )


FETCHERS = [
    pytest.param(_call_1_0, id="wcs_1_0_chunked"),
    pytest.param(_call_2_0, id="wcs_2_0_chunked"),
]


@pytest.fixture
def stubbed_tiles(monkeypatch):
    """No HTTP: every per-tile fetch returns a synthetic national tile."""
    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", _fake_wcs_1_0)
    monkeypatch.setattr(es, "fetch_elevation_wcs_2_0", _fake_wcs_2_0)


@pytest.fixture
def slow_merge(monkeypatch):
    """Wrap the real rasterio merge in a blocking sleep and record when it ran.

    ``_merge_chunk_tiles`` imports ``merge`` from ``rasterio.merge`` at call
    time, so patching the module attribute reaches it.
    """
    real_merge = rasterio.merge.merge
    windows: list[tuple[float, float]] = []

    def merge(*args, **kwargs):
        start = time.monotonic()
        time.sleep(MERGE_BLOCK_S)          # a slow GDAL call, holding the thread
        result = real_merge(*args, **kwargs)
        windows.append((start, time.monotonic()))
        return result

    monkeypatch.setattr(rasterio.merge, "merge", merge)
    return windows


async def _run_beside_a_ticker(make_coro):
    """Run the fetch while another coroutine ticks; return (result, tick times)."""
    ticks: list[float] = []
    stop = asyncio.Event()

    async def ticker():
        while not stop.is_set():
            ticks.append(time.monotonic())
            await asyncio.sleep(TICK_S)

    task = asyncio.create_task(ticker())
    try:
        result = await make_coro()
    finally:
        stop.set()
        await task
    ticks.append(time.monotonic())
    return result, ticks


@pytest.mark.parametrize("make_coro", FETCHERS)
def test_event_loop_keeps_ticking_while_tiles_merge(make_coro, stubbed_tiles, slow_merge):
    result, ticks = asyncio.run(_run_beside_a_ticker(make_coro))

    # Presence first: the slowed merge really ran, exactly once, so the timing
    # below is about the merge and not about some other path.
    assert len(slow_merge) == 1, (
        f"expected the chunked fetch to merge once, it merged {len(slow_merge)} times"
    )
    merge_start, merge_end = slow_merge[0]
    assert merge_end - merge_start >= MERGE_BLOCK_S

    # The loop ran other work during the merge...
    during = [t for t in ticks if merge_start < t < merge_end]
    assert len(during) >= 5, (
        f"the other coroutine ticked {len(during)} times during a "
        f"{MERGE_BLOCK_S:.1f} s merge — the merge is running on the event loop"
    )
    # ...and was never stalled for anything like the merge's length.
    worst_gap = max(b - a for a, b in zip(ticks, ticks[1:]))
    assert worst_gap < MAX_ALLOWED_GAP_S, (
        f"the event loop stalled for {worst_gap:.2f} s while the tiles merged "
        f"(merge blocks for {MERGE_BLOCK_S:.1f} s) — /status and /api/health "
        f"would stop answering (#283)"
    )

    # And moving the work changed nothing about the result.
    with rasterio.MemoryFile(result) as mem, mem.open() as ds:
        assert (ds.width, ds.height) == (WANT_W, WANT_H)
        assert abs(float(ds.read(1).mean()) - 123.0) < 0.5


@pytest.mark.parametrize("make_coro", FETCHERS)
def test_a_tile_gdal_cannot_read_still_fails_the_fetch(make_coro, monkeypatch):
    """An error inside the worker thread must reach the caller, so
    fetch_elevation_for_country can fall back, rather than vanish."""
    async def garbage_1_0(*args, **kwargs):
        return b"<ServiceExceptionReport>not a tiff</ServiceExceptionReport>"

    async def garbage_2_0(*args, **kwargs):
        return b"<ServiceExceptionReport>not a tiff</ServiceExceptionReport>"

    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", garbage_1_0)
    monkeypatch.setattr(es, "fetch_elevation_wcs_2_0", garbage_2_0)

    with pytest.raises(Exception):
        asyncio.run(make_coro())


class TestNoGdalWorkLeftInTheAsyncFetchers:
    """Cheap source guard against the merge drifting back onto the loop."""

    @pytest.mark.parametrize("name", [
        "fetch_elevation_wcs_1_0_chunked",
        "fetch_elevation_wcs_2_0_chunked",
    ])
    def test_chunked_fetcher_hands_the_merge_to_a_thread(self, name):
        import inspect
        src = inspect.getsource(getattr(es, name))
        # presence first: this really is the chunked fetcher
        assert "_compute_chunks_1d" in src
        assert "asyncio.to_thread(" in src and "_merge_chunk_tiles" in src
        for gdal_call in ("MemoryFile(", "rasterio_merge(", "reproject(", "rasterio.open("):
            assert gdal_call not in src, (
                f"{name} calls {gdal_call} directly — on the event loop (#283)"
            )
