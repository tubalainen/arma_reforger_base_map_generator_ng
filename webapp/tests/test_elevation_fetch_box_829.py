"""The elevation is fetched over the whole terrain rectangle (#829).

A WGS84 box lies at an angle to the grid far from the projection's central
meridian. Carried over by two corners it was too short on two sides, and the
height map repeated its last row there: 315 m on an 18 km map in Bergen.

The boxes checked are the ones the code asks the service for.
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest

pytest.importorskip("pyproj")
pytest.importorskip("rasterio")

from pyproj import Transformer  # noqa: E402

from config.elevation import ELEVATION_CONFIGS, ELEVATION_FETCH_PAD_M, ELEVATION_MIN_PAD_M  # noqa: E402
from services import elevation_service as es  # noqa: E402
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.map_generator import derive_terrain_grid_projected  # noqa: E402

PLACES = {
    "bergen": ("NO", 5.33, 60.39),
    "voss": ("NO", 6.42, 60.63),
    "kirkenes": ("NO", 30.05, 69.73),
    "haparanda": ("SE", 24.0, 65.9),
    "kilpisjarvi": ("FI", 20.85, 69.03),
}


def _map(place, km):
    country, lon, lat = PLACES[place] if isinstance(place, str) else place
    crs = ELEVATION_CONFIGS[country].native_crs
    dy = km * 500 / 111_320
    dx = dy / math.cos(math.radians(lat))
    t = CoordinateTransformer(
        bbox={"west": lon - dx, "south": lat - dy, "east": lon + dx, "north": lat + dy},
        crs=crs)
    fx, fz = derive_terrain_grid_projected(t, 2.0)
    t.set_terrain_size((fx * 2.0, fz * 2.0))
    return country, crs, t, t.wgs84_envelope_of_terrain(pad_m=ELEVATION_FETCH_PAD_M)


def _two_corners(env, crs):
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    return (*to_crs.transform(env[0], env[1]), *to_crs.transform(env[2], env[3]))


def _short(box, terrain):
    """Metres the terrain reaches past the box, on its worst side."""
    return max(box[0] - terrain[0], box[1] - terrain[1],
               terrain[2] - box[2], terrain[3] - box[3])


@pytest.fixture
def asked(monkeypatch):
    """Every (box, width, height) sent on to a national service."""
    boxes = []
    for name in ("NLS_FINLAND_API_KEY", "LANTMATERIET_USERNAME", "LANTMATERIET_PASSWORD"):
        monkeypatch.setenv(name, "test")
    monkeypatch.setattr(es, "foreign_polygons", lambda *_: [])

    async def wcs(country, config, bbox, width, height, *_a, **_k):
        boxes.append((bbox, width, height))
        return b"tiff"

    async def stac(bbox, crs=None, target_width=None, target_height=None, job=None):
        boxes.append((bbox, target_width, target_height))
        return b"tiff"

    async def passed_on(data, *_a, **_k):
        return data

    from services.lantmateriet import stac_elevation
    monkeypatch.setattr(es, "_fetch_wcs", wcs)
    monkeypatch.setattr(es, "fill_past_the_border", passed_on)
    monkeypatch.setattr(stac_elevation, "fetch_stac_elevation", stac)
    return boxes


def _fetch(asked, country, env, terrain, max_pixels=None):
    asked.clear()
    result = asyncio.run(es.fetch_elevation(
        dict(zip(("west", "south", "east", "north"), env)), country,
        max_pixels=max_pixels, terrain=terrain))
    assert result["national"] and len(asked) == 1
    return asked[0]


@pytest.mark.parametrize("km", [2, 9, 18, 32])
@pytest.mark.parametrize("place", PLACES)
def test_the_box_asked_for_holds_the_terrain(asked, place, km):
    country, crs, t, env = _map(place, km)
    terrain = t.terrain_bounds_projected
    box, width, height = _fetch(asked, country, env, (terrain, crs))

    # Four pixels past the terrain, for the cubic warp.
    pixel = max((box[2] - box[0]) / width, (box[3] - box[1]) / height)
    assert _short(box, terrain) <= -min(4 * pixel, ELEVATION_FETCH_PAD_M)
    assert _short(box, terrain) <= -ELEVATION_MIN_PAD_M


def test_a_box_that_only_just_holds_the_terrain_is_not_enough(asked):
    """Oslo at 18 km: 13 m to spare, but the raster's pixels are over 5 m."""
    country, crs, t, env = _map(("NO", 10.75, 59.9), 18)
    terrain = t.terrain_bounds_projected
    assert -20 < _short(_two_corners(env, crs), terrain) < -ELEVATION_MIN_PAD_M
    box, _, _ = _fetch(asked, country, env, (terrain, crs))
    assert _short(box, terrain) == pytest.approx(-ELEVATION_FETCH_PAD_M, abs=1.01)


@pytest.mark.parametrize("place", PLACES)
def test_control_two_corners_do_not_hold_it(place):
    _, crs, t, env = _map(place, 18)
    assert _short(_two_corners(env, crs), t.terrain_bounds_projected) > 100


@pytest.mark.parametrize("place", PLACES)
def test_a_32_km_map_is_no_heavier_to_fetch(asked, place):
    """The box around the whole envelope is up to twice the terrain's area."""
    country, crs, t, env = _map(place, 32)
    terrain = t.terrain_bounds_projected
    box, width, height = _fetch(asked, country, env, (terrain, crs))
    # 100 m of margin, and half a 2 m cell (#836).
    assert box == pytest.approx((terrain[0] - 101, terrain[1] - 101,
                                 terrain[2] + 101, terrain[3] + 101))
    assert max(width, height) <= (max(terrain[2] - terrain[0], terrain[3] - terrain[1]) + 202) / 2 + 1


@pytest.mark.parametrize("place", [("SE", 15.2, 59.27), ("DK", 10.2, 56.1), ("NO", 10.75, 59.9)],
                         ids=["orebro", "aarhus", "oslo"])
def test_a_small_map_mid_zone_is_asked_for_as_before(asked, monkeypatch, place):
    monkeypatch.setenv("DATAFORDELER_API_KEY", "test")
    country, crs, t, env = _map(place, 2)
    box, width, height = _fetch(asked, country, env, (t.terrain_bounds_projected, crs))
    assert box == _two_corners(env, crs)
    res = ELEVATION_CONFIGS[country].resolution_m
    limit = ELEVATION_CONFIGS[country].max_request_size
    w_m, h_m = es.estimate_bbox_dimensions_m(dict(zip(("west", "south", "east", "north"), env)))
    assert (width, height) == (min(limit, int(w_m / res)), min(limit, int(h_m / res)))


def test_the_pixel_cap_still_holds(asked):
    country, crs, t, env = _map("bergen", 9)
    _, width, height = _fetch(
        asked, country, env, (t.terrain_bounds_projected, crs), max_pixels=500)
    assert (width, height) == (500, 500)


def test_a_terrain_in_another_projection(asked):
    country, _, _, env = _map("bergen", 9)
    to_32 = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    x, y = to_32.transform(5.33, 60.39)
    terrain = (x - 4000, y - 4000, x + 4000, y + 4000)
    box, _, _ = _fetch(asked, country, env, (terrain, "EPSG:25832"))
    to_33 = Transformer.from_crs("EPSG:25832", "EPSG:25833", always_xy=True)
    xs, ys = to_33.transform([terrain[0], terrain[2]] * 2, [terrain[1]] * 2 + [terrain[3]] * 2)
    assert box[0] < min(xs) and box[1] < min(ys) and box[2] > max(xs) and box[3] > max(ys)


@pytest.mark.parametrize("place", PLACES)
def test_without_a_terrain_the_whole_wgs84_box_is_taken(place):
    _, crs, _, env = _map(place, 18)
    box = es.transform_bbox_to_country_crs(env, crs)
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    w, s, e, n = env
    for i in range(11):
        f = i / 10
        for lon, lat in ((w + f * (e - w), s), (w + f * (e - w), n),
                         (w, s + f * (n - s)), (e, s + f * (n - s))):
            x, y = to_crs.transform(lon, lat)
            assert box[0] - 1 <= x <= box[2] + 1 and box[1] - 1 <= y <= box[3] + 1


def test_the_map_generator_hands_over_the_terrain():
    """The run's own step, not a call that this file makes up."""
    import inspect

    from services import map_generator as mg

    seen = {}

    async def fake(bbox, country, job, **kwargs):
        seen.update(kwargs)
        return {"data": b"x"}

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(es, "fetch_elevation", fake)
        asyncio.run(mg.step_fetch_elevation({}, "NO", None, terrain=("box", "crs")))
    assert seen["terrain"] == ("box", "crs")
    assert 'terrain=(terrain_bounds, country_info["crs"])' in inspect.getsource(mg._run_pipeline)


def test_the_swedish_tile_search_covers_the_whole_box(monkeypatch):
    """Between two corners the search box missed the tiles at the other two."""
    from services.lantmateriet import stac_elevation as st

    _, crs, t, _ = _map("haparanda", 18)
    box = t.terrain_bounds_projected
    sent = {}

    class Client:
        def __init__(self, **_k): ...
        async def __aenter__(self): return self
        async def __aexit__(self, *_a): ...

        async def post(self, url, json=None, headers=None):
            sent.update(json)
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"features": []})

    monkeypatch.setattr(st.httpx, "AsyncClient", Client)
    monkeypatch.setattr(st, "lm_config", SimpleNamespace(LANTMATERIET_CONFIG=SimpleNamespace(
        has_credentials=lambda: True, stac_hojd_endpoint="https://x/", stac_hojd_collection="c")))
    monkeypatch.setattr(st, "_get_download_headers", lambda: {"Authorization": "x"})
    asyncio.run(st.fetch_stac_elevation(box, crs))
    west, south, east, north = sent["bbox"]
    to_wgs = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    for x in (box[0], box[2]):
        for y in (box[1], box[3]):
            lon, lat = to_wgs.transform(x, y)
            assert west <= lon <= east and south <= lat <= north
