"""
Land past the border gets real heights, not 0 m (#775) or -9999 (#776).

Measured live on 2026-12-23: Denmark, Poland and Estonia answer a neighbour's
land with exactly 0 m, their own sea too, untagged. The step in the Tatras was
1787 m between two 4 m cells. Finland answers -9999, untagged, and every border
map was rejected as corrupt. The fakes below answer the same way.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from shapely.geometry import box

import services.elevation_border as eb
import services.elevation_service as es
import services.global_dem.cop30_aws as cop30
from config import ELEVATION_CONFIGS
from services.heightmap_generator import geotiff_to_array

CRS = "EPSG:25832"
X0, Y0, SIZE = 520000.0, 6070000.0, 4000.0
BOX = (X0, Y0, X0 + SIZE, Y0 + SIZE)
BORDER = Y0 + 2000.0        # abroad is south of this
DOM_BIAS = 6.0              # Copernicus sees the tree tops
W = H = 401


def _tiff(z, bbox, crs=CRS, nodata=None) -> bytes:
    h, w = z.shape
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=w, height=h, count=1, dtype="float32",
                      crs=crs, transform=from_bounds(*bbox, w, h), nodata=nodata) as ds:
            ds.write(z.astype(np.float32), 1)
        return mem.read()


def _read(data):
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        return ds.read(1)


def _xy(bbox, w, h):
    x = bbox[0] + (np.arange(w) + 0.5) * (bbox[2] - bbox[0]) / w
    y = bbox[3] - (np.arange(h) + 0.5) * (bbox[3] - bbox[1]) / h
    return np.meshgrid(x, y)


def _ground(x, y):
    """Hills of 40-60 m, and open sea in the easternmost 800 m."""
    hill = 50.0 + 10.0 * np.sin(x / 400.0) * np.cos(y / 500.0)
    return np.where(x > X0 + 3200.0, 0.0, hill)


def _copernicus(x, y):
    g = _ground(x, y)
    return np.where(g == 0.0, 0.0, g + DOM_BIAS)


@pytest.fixture
def world(monkeypatch):
    """The two models and the border; ``nil`` is what the service writes abroad."""
    state = {"nil": 0.0, "border": BORDER, "copernicus": True, "global_fetches": 0}

    async def wcs(endpoint, coverage_id, bbox, crs, *args, width=None, height=None, **kw):
        w, h = (width, height) if width else args[:2]
        x, y = _xy(bbox, w, h)
        return _tiff(np.where(y < state["border"], state["nil"], _ground(x, y)), bbox)

    async def global_dem(bbox, job=None, complete=False):
        state["global_fetches"] += 1
        if not state["copernicus"]:
            assert complete, "the fill must ask for an answer for every tile"
            raise cop30.Cop30NoAnswer("timed out")
        b = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])
        lon, lat = _xy(b, 700, 700)
        x, y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lon, lat)
        return _tiff(_copernicus(x, y), b, "EPSG:4326")

    async def no_sleep(*_):
        return None

    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", wcs)
    monkeypatch.setattr(es, "fetch_elevation_wcs_2_0", wcs)
    monkeypatch.setattr(es.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(cop30, "fetch_elevation_cop30_aws", global_dem)
    monkeypatch.setattr(es, "transform_bbox_to_country_crs", lambda *_: BOX)
    # The bundled border is off: here 600 m too far south.
    monkeypatch.setattr(es, "foreign_polygons",
                        lambda *_: [box(X0 - 9e3, Y0 - 9e3, X0 + 9e3, BORDER - 600.0)])
    monkeypatch.setenv("DATAFORDELER_API_KEY", "test-key-not-real")
    monkeypatch.setenv("NLS_FINLAND_API_KEY", "test-key-not-real")
    for cc in ("DK", "FI"):
        monkeypatch.setattr(ELEVATION_CONFIGS[cc], "coverage_extent", None)
        monkeypatch.setattr(ELEVATION_CONFIGS[cc], "native_crs", CRS)
    return state


def _fetch(country):
    return asyncio.run(es.fetch_elevation_for_country(country, (0, 0, 1, 1), W, H))


def _largest_step(z):
    return max(np.abs(np.diff(z, axis=0)).max(), np.abs(np.diff(z, axis=1)).max())


@pytest.mark.parametrize("max_area_m", [2000, 0], ids=["chunked", "one_request"])
@pytest.mark.parametrize("country, nil", [("DK", 0.0), ("FI", -9999.0)])
def test_the_terrain_goes_on_over_the_border(world, monkeypatch, country, nil, max_area_m):
    world["nil"] = nil
    monkeypatch.setattr(ELEVATION_CONFIGS[country], "max_area_m", max_area_m)
    elevation, _ = geotiff_to_array(_fetch(country))
    x, y = _xy(BOX, W, H)
    truth = _ground(x, y)
    inland = x < X0 + 3100.0
    abroad = (y < BORDER) & inland

    assert elevation.shape == (H, W)
    # No cliff: no step on the land is bigger than the ground's own.
    assert _largest_step(elevation[:, :300]) < 3 * _largest_step(truth[:, :300])
    # Heights, not a level: right at the seam, and Copernicus' own far from it.
    seam = abroad & (y > BORDER - 60)
    assert np.abs(elevation - truth)[seam].max() < 1.5
    far = abroad & (y < BORDER - 700)
    assert np.abs(elevation - (truth + DOM_BIAS))[far].max() < 1.0


@pytest.mark.parametrize("country, nil", [("DK", 0.0), ("FI", -9999.0)])
def test_the_country_and_the_sea_keep_their_heights(world, country, nil):
    world["nil"] = nil
    z = _read(_fetch(country))
    x, y = _xy(BOX, W, H)
    truth = _ground(x, y)
    away = np.abs(x - (X0 + 3200.0)) > 30
    own = (y > BORDER + 40) & away
    assert np.abs(z - truth)[own].max() < 0.1
    sea = x > X0 + 3300.0
    assert (z[sea & (y > BORDER + 40)] == 0.0).all()
    assert np.abs(z[sea]).max() < 0.01


def test_a_map_inside_the_country_is_left_alone(world, monkeypatch):
    """The sea is 0 m too: without a border nearby nothing is asked or changed."""
    world["border"] = Y0 - 1.0
    monkeypatch.setattr(es, "foreign_polygons", lambda *_: [])
    z = _read(_fetch("DK"))
    assert (z == 0.0).any()
    assert world["global_fetches"] == 0


def test_finland_inside_the_country_asks_nothing(world):
    world.update(nil=-9999.0, border=Y0 - 1.0)
    assert _fetch("FI") is not None
    assert world["global_fetches"] == 0


@pytest.mark.parametrize("country, nil", [("DK", 0.0), ("FI", -9999.0)])
def test_a_map_wholly_abroad_goes_to_the_global_model(world, country, nil):
    world.update(nil=nil, border=Y0 + SIZE + 1.0)
    assert _fetch(country) is None


@pytest.mark.parametrize("country, nil", [("DK", 0.0), ("FI", -9999.0)])
def test_without_copernicus_the_caller_falls_back(world, country, nil):
    world.update(nil=nil, copernicus=False)
    assert _fetch(country) is None


# --- which zeros are land -------------------------------------------------

T = from_bounds(*BOX, 400, 400)     # 10 m cells
FAR = [box(X0 - 9e3, Y0 - 9e3, X0 + 9e3, Y0 - 1000.0)]


def _land(z, cop, foreign=FAR):
    return eb.zeros_abroad(z.astype(np.float32), cop.astype(np.float32), foreign, T)


def test_the_countrys_own_shore_stays_sea():
    """Copernicus' 30 m cells put land up to two cells out on the water."""
    z, cop = np.zeros((400, 400)), np.zeros((400, 400))
    z[:, :200] = 4.0
    cop[:, :206] = 7.0
    assert not _land(z, cop).any()


def test_real_ground_at_sea_level_stays():
    """A ditch at exactly 0 m between fields at 1-2 m is no hole."""
    z = np.full((400, 400), 1.5)
    z[100, 50:90] = 0.0
    cop = np.full((400, 400), 3.0)
    assert not _land(z, cop).any()


def test_a_slit_in_the_national_data_is_a_hole():
    """Poland's model has 75 m slits of 0 m at 1500 m, 3 km from the border."""
    z = np.full((400, 400), 1500.0)
    z[100:102, 50:58] = 0.0
    found = _land(z, np.full((400, 400), 1510.0))
    assert found.sum() == 16 and found[100:102, 50:58].all()


def test_low_marsh_past_the_border_is_land_and_the_sea_is_not():
    """Tønder: German marsh lies within a metre of the sea."""
    z, cop = np.zeros((400, 400)), np.zeros((400, 400))
    z[:200] = 2.0
    cop[:200], cop[200:, :300] = 2.0, 0.4
    abroad = [box(X0, Y0, X0 + SIZE, Y0 + 2000.0)]
    found = _land(z, cop, abroad)
    assert found[200:, :300].all() and not found[200:, 300:].any() and not found[:200].any()


def test_low_marsh_is_not_moved_by_a_dyke_at_the_seam():
    """Tønder: marsh within half a metre of the sea, a 6 m dyke on the border."""
    z = np.full((100, 100), 6.0, dtype=np.float32)
    cop = np.full((100, 100), 2.0, dtype=np.float32)
    cop[50:] = np.linspace(-0.5, 0.5, 100, dtype=np.float32)
    missing = np.zeros((100, 100), dtype=bool)
    missing[50:] = True
    eb.blend_in(z, missing, cop, 10.0)
    assert np.abs(z[50:] - cop[50:]).max() <= 1.0 + 1e-5
    assert (z[:50] == 6.0).all()


def test_the_bundled_border_finds_the_neighbour():
    to = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    x, y = to.transform(9.41, 54.80)    # Flensburg
    assert eb.foreign_polygons("DK", (x, y, x + 3000, y + 3000), CRS)
    x, y = to.transform(9.50, 56.15)    # Viborg, mid-Jutland
    assert not eb.foreign_polygons("DK", (x, y, x + 3000, y + 3000), CRS)
