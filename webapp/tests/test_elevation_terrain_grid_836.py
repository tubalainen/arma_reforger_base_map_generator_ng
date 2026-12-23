"""A large map gets its heights at the terrain grid's own 2 m (#836).

``max_request_size`` is what a service takes in one request, but the raster
merged from many requests was held to it as well: 5.8 m per pixel from Norway's
1 m model on a 22 km map. The heights here are a known surface, so a tile laid
beside its place shows as well as a coarse one does.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

pytest.importorskip("pyproj")
rasterio = pytest.importorskip("rasterio")

from rasterio.transform import from_bounds  # noqa: E402

from config.elevation import ELEVATION_CONFIGS  # noqa: E402
from services import elevation_service as es  # noqa: E402
from services.heightmap_generator import geotiff_to_array, warp_dem_to_terrain  # noqa: E402
from tests.test_elevation_fetch_box_829 import (  # noqa: E402,F401
    PLACES, _fetch, _map, _two_corners, asked,
)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    for name in ("NLS_FINLAND_API_KEY", "DATAFORDELER_API_KEY"):
        monkeypatch.setenv(name, "test")


@pytest.mark.parametrize("km", [18, 32])
@pytest.mark.parametrize("place", [*PLACES, ("DK", 9.3, 56.0), ("EE", 25.5, 58.8)],
                         ids=str)
def test_a_large_map_is_asked_for_on_the_terrains_own_vertices(asked, place, km):
    country, crs, t, env = _map(place, km)
    terrain = t.terrain_bounds_projected
    box, width, height = _fetch(asked, country, env, (terrain, crs), max_pixels=40_000)
    assert (box[2] - box[0]) / width == pytest.approx(2.0)
    assert (box[3] - box[1]) / height == pytest.approx(2.0)
    first = (box[0] + 1.0 - terrain[0]) / 2.0
    assert first == pytest.approx(round(first), abs=1e-6)


@pytest.mark.parametrize("place,km", [("bergen", 2), ("voss", 2), ("haparanda", 2),
                                      (("PL", 14.6, 53.4), 2), (("DK", 10.2, 56.1), 2),
                                      (("FI", 29.8, 62.6), 2), (("NO", 10.75, 59.9), 5)], ids=str)
def test_a_small_map_keeps_its_finer_raster(asked, place, km):
    country, crs, t, env = _map(place, km)
    box, width, height = _fetch(asked, country, env, (t.terrain_bounds_projected, crs))
    assert box == _two_corners(env, crs)
    config = ELEVATION_CONFIGS[country]
    w_m, h_m = es.estimate_bbox_dimensions_m(dict(zip(("west", "south", "east", "north"), env)))
    assert (width, height) == tuple(
        min(config.max_request_size, int(m / config.resolution_m)) for m in (w_m, h_m))


def test_poland_keeps_the_smaller_tiles(asked):
    """Its service lost 2 of 3 large maps at 2 m to a tile that timed out."""
    country, crs, t, env = _map(("PL", 19.8, 50.0), 18)
    _, width, height = _fetch(asked, country, env, (t.terrain_bounds_projected, crs))
    assert max(width, height) == ELEVATION_CONFIGS["PL"].max_request_size


def test_the_callers_own_cap_comes_first(asked):
    country, crs, t, env = _map("bergen", 18)
    _, width, height = _fetch(
        asked, country, env, (t.terrain_bounds_projected, crs), max_pixels=3000)
    assert (width, height) == (3000, 3000)


@pytest.mark.parametrize("span,limit", [(22_222, 2000), (32_970, 2000), (20_142, 10_000),
                                        (10_002, 5000), (4002, 4000)])
def test_chunks_end_on_whole_pixels(span, limit):
    low = 123_456.789
    chunks = es._compute_chunks_1d(low, low + span, limit, span // 2)
    assert chunks[0][0] == low and chunks[-1][1] == low + span
    for (a, b), after in zip(chunks, [*chunks[1:], None]):
        assert b - a <= limit + 1e-6
        assert (b - low) / 2 == pytest.approx(round((b - low) / 2), abs=1e-6)
        assert after is None or after[0] == b
    # No more requests than before.
    assert len(chunks) <= len(es._compute_chunks_1d(low, low + span, limit))


def test_chunks_of_a_raster_that_is_not_in_whole_metres_are_as_before():
    chunks = es._compute_chunks_1d(0.0, 5001.0, 2000, 4711)
    assert chunks == es._compute_chunks_1d(0.0, 5001.0, 2000)
    for low, high in chunks:
        assert es._chunk_pixels(4711, high - low, 5001.0) == int(4711 * (high - low) / 5001.0)


def test_a_tile_keeps_the_pixel_count_it_had():
    """Half of 2652 px came out as 1325 on a real map in Oslo. Rounding it to
    1326 would change every height of a small map by a fraction."""
    span = 2829.4386129
    low = 262_000.123
    a, b = es._compute_chunks_1d(low, low + span, 2000, 2652)
    for lo, hi in (a, b):
        assert es._chunk_pixels(2652, hi - lo, span) == int(2652 * (hi - lo) / span)


def _surface(x, y):
    """Metres; steep and curved enough that 1 m sideways shows."""
    return 300 + 200 * np.sin(x / 90.0) + 150 * np.cos(y / 70.0)


@pytest.fixture
def service(monkeypatch):
    """Norway's service over ``_surface``. Every request's pixel size is kept."""
    sizes = []

    async def reply(endpoint, coverage, bbox, crs, width, height, *_a, **_k):
        sizes.append((width, height))
        x = bbox[0] + (np.arange(width) + .5) * (bbox[2] - bbox[0]) / width
        y = bbox[3] - (np.arange(height) + .5) * (bbox[3] - bbox[1]) / height
        with rasterio.MemoryFile() as mem:
            with mem.open(driver="GTiff", width=width, height=height, count=1, dtype="float32",
                          crs=crs, transform=from_bounds(*bbox, width, height)) as dst:
                dst.write(_surface(x[None, :], y[:, None]).astype("float32"), 1)
            return mem.read()

    async def no_wait(_s):
        return None

    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", reply)
    monkeypatch.setattr(es.asyncio, "sleep", no_wait)
    return sizes


def test_the_height_map_of_a_large_map_is_the_models_own(service):
    country, crs, t, env = _map("bergen", 9)
    terrain = t.terrain_bounds_projected
    result = asyncio.run(es.fetch_elevation(
        dict(zip(("west", "south", "east", "north"), env)), country, terrain=(terrain, crs)))
    side = int((terrain[2] - terrain[0]) / 2) + 1
    dem, meta = geotiff_to_array(result["data"])
    z, _ = warp_dem_to_terrain(dem, meta, t, (side, side))
    x = terrain[0] + 2.0 * np.arange(side)
    y = terrain[3] - 2.0 * np.arange(side)
    error = np.abs(z - _surface(x[None, :], y[:, None]))
    assert error.max() < 0.01      # 2.8 m pixels with shifted tiles: metres
    limit = ELEVATION_CONFIGS[country].max_request_size
    assert max(max(s) for s in service) <= limit


def test_the_merge_lets_go_of_its_tiles():
    tiles = [_tile(0), _tile(100)]
    data = es._merge_chunk_tiles(tiles, (0, 0, 200, 100), "EPSG:25833", 100, 50, "test")
    assert tiles == []
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        assert (ds.width, ds.height) == (100, 50)
        assert ds.read(1)[0, [0, 49, 50, 99]].tolist() == [0.0, 0.0, 100.0, 100.0]


def _tile(x):
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=50, height=50, count=1, dtype="float32",
                      crs="EPSG:25833", transform=from_bounds(x, 0, x + 100, 100, 50, 50)) as dst:
            dst.write(np.full((50, 50), float(x), "float32"), 1)
        return mem.read()


@pytest.fixture
def replies(monkeypatch):
    """What the service answers, in turn. ``asked`` counts the requests."""
    import httpx

    class Service:
        turns: list = []
        asked = 0

    s = Service()

    async def get(self, url, params=None):
        s.asked += 1
        answer = s.turns.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, content=b"II*\x00", request=httpx.Request("GET", url))

    async def no_wait(_s):
        return None

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    monkeypatch.setattr(es.asyncio, "sleep", no_wait)
    return s


def _ask():
    return asyncio.run(es.fetch_elevation_wcs_2_0("https://x/", "c", (0, 0, 1, 1), "EPSG:2180"))


def test_a_tile_that_hung_once_is_asked_for_again(replies):
    import httpx
    replies.turns = [httpx.ReadTimeout(""), 200]
    assert _ask() == b"II*\x00" and replies.asked == 2


def test_a_dead_service_is_given_up_after_one_more_try(replies):
    import httpx
    replies.turns = [httpx.ReadTimeout(""), httpx.ConnectError(""), 200]
    with pytest.raises(httpx.ConnectError):
        _ask()
    assert replies.asked == 2
