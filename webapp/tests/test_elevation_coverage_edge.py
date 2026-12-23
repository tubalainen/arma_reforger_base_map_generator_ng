"""
A map past the edge of a national DEM keeps the national DEM (#741).

At Skagen the terrain reached past northing 6403000, where Denmark's coverage
ends. The WCS answers a tile wholly outside its coverage with an error, and
that one tile threw away 56 good ones: the job fell back to 30 m. The request
is now cut to the coverage and the rest is nodata over the full map.

The fake service below behaves as the live ones did on 2026-12-23: an error
outside the envelope, exact 0 m on the sea inside it, no nodata tag.
"""

from __future__ import annotations

import asyncio

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

import services.elevation_service as es
import services.global_dem.cop30_aws as cop30
from config import ELEVATION_CONFIGS
from services.elevation_coverage import clip_to_coverage, gap_land_share, pad_to_bbox
from services.heightmap_generator import geotiff_to_array

# Grenen, the tip of Skagen: 4.6 x 7.3 km, its north 3 km past the coverage.
SKAGEN = (10.58, 57.72, 10.66, 57.785)
DK_NORTH = 6403000.0
SHORE = 6401000.0  # the fake land ends here
W, H = 301, 401


def _tiff(z, bbox, crs) -> bytes:
    h, w = z.shape
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=w, height=h, count=1, dtype="float32",
                      crs=crs, transform=from_bounds(*bbox, w, h)) as ds:
            ds.write(z.astype(np.float32), 1)
        return mem.read()


def _ground(y):
    """Land rising southwards from the shore, 0 m sea north of it."""
    return np.where(y < SHORE, 2.0 + (SHORE - y) / 200.0, 0.0)


@pytest.fixture
def service(monkeypatch):
    """Denmark's WCS, per tile. ``service.fail`` makes a tile fail."""
    class Service:
        requests: list = []
        fail = None

    svc = Service()
    svc.requests = []

    async def fake(endpoint, coverage_id, bbox, crs, width, height,
                   auth_params=None, format="image/tiff"):
        svc.requests.append(bbox)
        if svc.fail:
            svc.fail(bbox)
        x0, y0, x1, y1 = ELEVATION_CONFIGS["DK"].coverage_extent
        if bbox[0] >= x1 or bbox[2] <= x0 or bbox[1] >= y1 or bbox[3] <= y0:
            raise ValueError("Requested BBOX is outside requested coverage BBOX")
        y = bbox[3] - (np.arange(height) + 0.5) * (bbox[3] - bbox[1]) / height
        return _tiff(np.repeat(_ground(y)[:, None], width, axis=1), bbox, crs)

    async def no_sleep(*_):
        return None

    monkeypatch.setattr(es, "fetch_elevation_wcs_1_0", fake)
    monkeypatch.setattr(es.asyncio, "sleep", no_sleep)
    monkeypatch.setenv("DATAFORDELER_API_KEY", "test-key-not-real")
    return svc


@pytest.fixture
def copernicus(monkeypatch):
    """The global model used to tell sea from land past the edge."""
    state = {"height": 0.0, "calls": 0}

    async def fake(bbox, job=None):
        state["calls"] += 1
        if state["height"] is None:
            return None
        b = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])
        return _tiff(np.full((60, 60), state["height"]), b, "EPSG:4326")

    monkeypatch.setattr(cop30, "fetch_elevation_cop30_aws", fake)
    return state


def _fetch(bbox=SKAGEN):
    return asyncio.run(es.fetch_elevation_for_country("DK", bbox, W, H))


@pytest.mark.parametrize("cop30_height", [0.0, None], ids=["sea", "no_tile_there"])
def test_map_past_the_edge_keeps_the_national_model(service, copernicus, cop30_height):
    copernicus["height"] = cop30_height
    data = _fetch()

    assert data is not None, "the national model was thrown away"
    assert len(service.requests) > 1, "expected the chunked path"
    assert max(b[3] for b in service.requests) <= DK_NORTH
    want = es.transform_bbox_to_country_crs(SKAGEN, "EPSG:25832")
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        assert (ds.width, ds.height) == (W, H)
        assert tuple(ds.bounds) == pytest.approx(want, abs=0.01)
        assert np.isnan(ds.nodata)
        z = ds.read(1)
        y = np.array([ds.xy(r, 0)[1] for r in range(H)])
    cell = (want[3] - want[1]) / H
    # Nodata past the edge and nowhere else, over the whole width.
    assert np.isnan(z[y > DK_NORTH]).all() and (y > DK_NORTH).sum() > 100
    inside = y < DK_NORTH - cell
    assert not np.isnan(z[inside]).any()
    # The part inside is the service's ground, not moved and not blended.
    away = inside & (np.abs(y - SHORE) > 3 * cell)
    assert np.abs(z[away] - _ground(y[away])[:, None]).max() < 0.1


def test_the_heightmap_step_reads_the_gap_as_the_sea_beside_it(service, copernicus):
    data = _fetch()
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        gap = np.isnan(ds.read(1))
    assert gap.any()
    elevation, _ = geotiff_to_array(data)
    assert not np.isnan(elevation).any()
    assert (elevation[gap] == 0.0).all()
    assert elevation.max() > 10.0


def test_a_small_unchunked_map_is_cut_too(service, copernicus):
    data = _fetch((10.60, 57.750, 10.62, 57.763))
    assert len(service.requests) == 1
    assert service.requests[0][3] <= DK_NORTH
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        assert (ds.width, ds.height) == (W, H)
        assert np.isnan(ds.read(1)[0]).all()


def test_a_map_inside_the_coverage_is_asked_for_whole(service, copernicus):
    bbox = (10.50, 57.60, 10.54, 57.63)
    data = _fetch(bbox)
    want = es.transform_bbox_to_country_crs(bbox, "EPSG:25832")
    assert (min(b[0] for b in service.requests), min(b[1] for b in service.requests),
            max(b[2] for b in service.requests), max(b[3] for b in service.requests)) == want
    assert copernicus["calls"] == 0
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        assert not np.isnan(ds.read(1)).any()


def _timeout(_bbox):
    raise httpx.ReadTimeout("timed out")


def _status(code):
    def fail(_bbox):
        request = httpx.Request("GET", "https://example.invalid/wcs")
        httpx.Response(code, request=request).raise_for_status()
    return fail


@pytest.mark.parametrize("fail", [_timeout, _status(500), _status(401)],
                         ids=["timeout", "500", "401"])
def test_a_failure_inside_the_coverage_is_still_a_failure(service, copernicus, fail):
    """Only the last tile fails, the one along the edge: it must not pass as sea."""
    def only_the_edge(bbox):
        if bbox[3] > DK_NORTH - 50:
            fail(bbox)
    service.fail = only_the_edge
    assert _fetch() is None
    assert len(service.requests) > 1


def test_land_past_the_edge_is_not_filled_as_sea(service, copernicus):
    copernicus["height"] = 300.0
    assert _fetch() is None  # the service's own error, then the 30 m fallback


def test_a_map_wholly_outside_asks_for_nothing(service, copernicus):
    assert _fetch((10.60, 57.80, 10.64, 57.82)) is None
    assert service.requests == []


def test_the_wcs_2_countries_are_cut_too(monkeypatch, copernicus):
    """Estonia's west edge runs through the sea off Saaremaa."""
    asked = []

    async def fake(endpoint, coverage_id, bbox, crs, axis_labels=("E", "N"),
                   width=None, height=None, auth_params=None, supports_scalesize=True):
        asked.append(bbox)
        return _tiff(np.full((height, width), 3.0), bbox, crs)

    monkeypatch.setattr(es, "fetch_elevation_wcs_2_0", fake)
    x0 = ELEVATION_CONFIGS["EE"].coverage_extent[0]
    from pyproj import Transformer
    to_deg = Transformer.from_crs("EPSG:3301", "EPSG:4326", always_xy=True)
    west, south = to_deg.transform(x0 - 1500, 6480000)
    east, north = to_deg.transform(x0 + 1500, 6483000)
    data = asyncio.run(es.fetch_elevation_for_country("EE", (west, south, east, north), W, H))
    assert asked and min(b[0] for b in asked) >= x0
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        z = ds.read(1)
    assert np.isnan(z[:, 0]).all() and (z[:, -1] == 3.0).all()


def test_every_wcs_country_has_an_extent_around_its_land():
    """Easting first: Estonia and Poland publish theirs northing first."""
    inland = {"DK": (9.5, 56.2), "NO": (10.0, 61.0), "EE": (25.5, 58.7),
              "FI": (26.0, 63.0), "PL": (19.5, 52.0)}
    wcs = {cc for cc, c in ELEVATION_CONFIGS.items() if c.api_type == "wcs"}
    assert wcs == set(inland)
    for cc, (lon, lat) in inland.items():
        cfg = ELEVATION_CONFIGS[cc]
        x, y, _, _ = es.transform_bbox_to_country_crs(
            (lon, lat, lon + 0.01, lat + 0.01), cfg.native_crs)
        x0, y0, x1, y1 = cfg.coverage_extent
        assert x0 < x < x1 and y0 < y < y1, cc


def test_clip_is_on_whole_pixels_and_on_every_side():
    win = clip_to_coverage((0, 0, 100, 100), 100, 100, (10.5, 20.5, 89.5, 79.5))
    assert (win.bbox, win.width, win.height) == ((11, 21, 89, 79), 78, 58)
    same = clip_to_coverage((0.1, 0.1, 99.7, 99.7), 77, 77, (0.1, 0.1, 99.7, 99.7))
    assert (same.bbox, same.width, same.height) == ((0.1, 0.1, 99.7, 99.7), 77, 77)
    assert clip_to_coverage((0, 0, 100, 100), 100, 100, (99, 0, 200, 100)) is None


def test_padding_moves_no_cell():
    rng = np.random.default_rng(1).uniform(0, 50, (58, 78)).astype(np.float32)
    out = pad_to_bbox(_tiff(rng, (11, 21, 89, 79), "EPSG:25832"),
                      (0, 0, 100, 100), "EPSG:25832", 100, 100)
    with rasterio.MemoryFile(out) as mem, mem.open() as ds:
        z = ds.read(1)
    assert np.allclose(z[21:79, 11:89], rng, atol=1e-3)
    assert np.isnan(z).sum() == 100 * 100 - rng.size


def test_land_share_counts_only_the_gap():
    # Land everywhere inside the coverage, none past it.
    z = np.zeros((100, 100))
    z[50:, :] = 40.0
    dem = _tiff(z, (600000, 6400000, 603000, 6403000), "EPSG:25832")
    box = (600000, 6400000, 603000, 6403000)
    assert gap_land_share(dem, box, "EPSG:25832", (600000, 6400000, 603000, 6401500)) == 0.0
    assert gap_land_share(dem, box, "EPSG:25832", (600000, 6401500, 603000, 6403000)) == 1.0
