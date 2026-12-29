"""
Land the AWS Copernicus bucket has no tile for (#884).

The bucket lacks 25 one-degree cells over Armenia and Azerbaijan. A missing
tile reads as open ocean, so a map on the border of Turkey and Armenia came out
with its eastern half at exactly 0 m below a wall close to 1900 m high, and
nothing was logged as wrong. These cells are read from OpenTopography's open
copy of the same model instead.

The two fake buckets below answer as the live ones did on 2026-12-29: the AWS
tile is N x N cells, the OpenTopography tile is the original one of N+1 x N+1,
on the same grid, with one more row to the south and one more column to the
east. Heights are one plane over all tiles, so a tile that is laid half a cell
wrong, or left out, shows.

AWS tiles are downloaded whole, so its bucket is faked at the HTTP client.
OpenTopography's are read in part by GDAL, so its bucket is a folder of files
that the real reader opens.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.transform import from_bounds

import services.elevation_service as es
import services.global_dem.cop30_aws as cop30
from config.elevation import COP30_OPENTOPOGRAPHY_BASE, COP30_TILES_NOT_ON_AWS
from services.heightmap_generator import geotiff_to_array

N = 360                 # cells per degree (the real tiles have 3600 here)
CELL = 1.0 / N
AWS = "copernicus-dem-30m.s3.amazonaws.com"
OT = "opentopography.s3.sdsc.edu"

# 5 km across 43 degrees east: Turkey's tile is on AWS, Armenia's is not.
BORDER = {"west": 42.97, "south": 40.47, "east": 43.03, "north": 40.53}
# Inside one cell that AWS does not have.
YEREVAN = {"west": 44.48, "south": 40.15, "east": 44.54, "north": 40.21}
# A coast across 42 degrees east: a cell of open sea west of it, with no tile
# in either bucket, and ordinary land on AWS east of it.
SEA = (41, 41)
COAST = {"west": 41.97, "south": 41.47, "east": 42.03, "north": 41.53}


def _plane(lon, lat):
    """Ground that rises 1 m per cell eastwards and northwards, far from 0 m."""
    return 1500.0 + (lon - 43.0) * N + (lat - 40.0) * N


def _tile(lat: int, lon: int, original: bool) -> bytes:
    """A tile as its bucket has it. Cell centres lie on whole cells (pixel is point)."""
    n = N + 1 if original else N
    west, north = lon - CELL / 2, lat + 1 + CELL / 2
    east, south = west + n * CELL, north - n * CELL
    lons = west + (np.arange(n) + 0.5) * CELL
    lats = north - (np.arange(n) + 0.5) * CELL
    z = _plane(lons[None, :], lats[:, None]).astype(np.float32)
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=n, height=n, count=1, dtype="float32",
                      crs="EPSG:4326", transform=from_bounds(west, south, east, north, n, n)) as ds:
            ds.write(z, 1)
        return mem.read()


def _cell(url: str) -> tuple[int, int]:
    lat, lon = url.rsplit("/", 1)[1].split("_")[-5], url.rsplit("/", 1)[1].split("_")[-3]
    return (int(lat[1:]) * (1 if lat[0] == "N" else -1),
            int(lon[1:]) * (1 if lon[0] == "E" else -1))


HANGS = "hangs"


@pytest.fixture
def buckets(monkeypatch, tmp_path):
    """Both buckets. ``buckets.reply[(host, cell)]`` overrides what one says:
    a status, an exception, bytes that are no tile, HANGS, or a list of these
    for one ask after the other (None in it: the tile)."""
    class Buckets:
        reply: dict = {}
        asked: list = []

    b = Buckets()
    b.reply, b.asked = {}, []

    def said(host, cell):
        b.asked.append((host, cell))
        answer = b.reply.get((host, cell))
        return answer.pop(0) if isinstance(answer, list) else answer

    async def get(self, url, timeout=None):
        host, cell = url.split("/")[2], _cell(url)
        assert host == AWS, "only AWS tiles are downloaded whole"
        answer = said(host, cell)
        if isinstance(answer, Exception):
            raise answer
        if answer is None:
            # As the live bucket: every land tile but the 25, none of open sea.
            answer = 404 if cell == SEA or cell in COP30_TILES_NOT_ON_AWS else 200
        if answer != 200:
            return httpx.Response(answer, content=b"")
        return httpx.Response(200, content=_tile(*cell, original=False))

    def open_path(lat, lon):
        """Runs in the reader's thread, where a live read would fail."""
        assert cop30._tile_url(lat, lon).split("/")[2] == OT
        answer = said(OT, (lat, lon))
        path = tmp_path / f"{lat}_{lon}_{len(b.asked)}.tif"
        if answer == HANGS:
            # The tile does come, after the reader's patience has run out.
            time.sleep(0.6)
            path.write_bytes(_tile(lat, lon, original=True))
        elif isinstance(answer, Exception):
            raise answer
        elif isinstance(answer, int) and answer != 404:
            raise RasterioIOError(f"HTTP response code: {answer}")
        elif isinstance(answer, bytes):
            path.write_bytes(answer)
        elif answer is None:
            path.write_bytes(_tile(lat, lon, original=True))
        return str(path)        # a 404: GDAL finds no file there

    monkeypatch.setattr(cop30.httpx.AsyncClient, "get", get)
    monkeypatch.setattr(cop30, "_open_path", open_path)
    return b


def _fetch(bbox, **kw):
    return asyncio.run(cop30.fetch_elevation_cop30_aws(bbox, **kw))


def _error(data, bbox) -> float:
    """The largest distance, in metres, between the raster and the plane."""
    z, _ = geotiff_to_array(data)
    with rasterio.MemoryFile(data) as mem, mem.open() as ds:
        t = ds.transform
    lons = t.c + (np.arange(z.shape[1]) + 0.5) * t.a
    lats = t.f + (np.arange(z.shape[0]) + 0.5) * t.e
    return float(np.abs(z - _plane(lons[None, :], lats[:, None])).max())


# --- the list -------------------------------------------------------------

def test_the_list_is_the_25_cells_measured():
    assert len(COP30_TILES_NOT_ON_AWS) == 25
    by_lat = {lat: sorted(lon for la, lon in COP30_TILES_NOT_ON_AWS if la == lat)
              for lat in (38, 39, 40, 41)}
    assert by_lat == {
        38: [45, 46, 48, 49],
        39: [44, 45, 46, 47, 48, 49],
        40: [43, 44, 45, 46, 47, 48, 49, 50],
        41: [43, 44, 45, 46, 47, 48, 49],
    }


def test_a_listed_cell_is_asked_for_at_opentopography():
    assert cop30._tile_url(40, 44) == (
        "https://opentopography.s3.sdsc.edu/raster/COP30/COP30_hh/"
        "Copernicus_DSM_10_N40_00_E044_00_DEM.tif")
    assert cop30._tile_url(40, 44).startswith(COP30_OPENTOPOGRAPHY_BASE + "/")
    assert cop30._open_path(40, 44) == "/vsicurl/" + cop30._tile_url(40, 44)
    # Its neighbour to the west is on AWS, as before.
    assert cop30._tile_url(40, 42) == (
        "https://copernicus-dem-30m.s3.amazonaws.com/"
        "Copernicus_DSM_COG_10_N40_00_E042_00_DEM/Copernicus_DSM_COG_10_N40_00_E042_00_DEM.tif")


# --- the map that came out half at sea level --------------------------------

def test_the_border_map_has_ground_on_both_sides(buckets):
    data = _fetch(BORDER)
    z, _ = geotiff_to_array(data)
    assert z.min() > 1000.0, "part of the map lies at sea level"
    assert sorted(buckets.asked) == [(AWS, (40, 42)), (OT, (40, 43))]


def test_the_two_buckets_meet_without_a_step(buckets):
    """One plane on both sides: off by less than the 1 m of one cell."""
    assert _error(_fetch(BORDER), BORDER) < 1.0


def test_a_map_wholly_inside_a_listed_cell(buckets):
    data = _fetch(YEREVAN)
    z, _ = geotiff_to_array(data)
    assert z.min() > 1000.0 and _error(data, YEREVAN) < 1.0
    assert buckets.asked == [(OT, (40, 44))]


def test_only_the_maps_part_of_the_tile_is_read(buckets):
    """Whole cells of the tile's own grid, a few more than the map is wide."""
    with rasterio.MemoryFile(cop30._read_window(40, 44, YEREVAN)) as mem, mem.open() as ds:
        t, shape = ds.transform, (ds.height, ds.width)
    pad = 2 * cop30.WINDOW_PAD_CELLS
    assert 0.06 * N < shape[0] <= 0.06 * N + pad + 2 and 0.06 * N < shape[1] <= 0.06 * N + pad + 2
    # Cell centres on whole cells, as in the tile: no resampling was done.
    assert abs((t.c + t.a / 2) * N - round((t.c + t.a / 2) * N)) < 1e-6
    assert abs((t.f + t.e / 2) * N - round((t.f + t.e / 2) * N)) < 1e-6
    assert t.c < YEREVAN["west"] and t.c + shape[1] * t.a > YEREVAN["east"]
    assert t.f > YEREVAN["north"] and t.f + shape[0] * t.e < YEREVAN["south"]


def test_a_map_on_the_tiles_edge_reads_no_cell_outside_it(buckets):
    """Padding stops at the tile: the corner of N40 E044 is 44.0 E, 41.0 N."""
    corner = {"west": 44.0, "south": 40.98, "east": 44.02, "north": 41.0}
    with rasterio.MemoryFile(cop30._read_window(40, 44, corner)) as mem, mem.open() as ds:
        assert abs(ds.bounds.left - (44.0 - CELL / 2)) < 1e-9
        assert abs(ds.bounds.top - (41.0 + CELL / 2)) < 1e-9
        assert ds.read(1).min() > 1000.0


# --- a listed cell is land: only a tile is an answer -------------------------

SILENT = [OSError("timed out"), 503, 404, b"<Error>NoSuchKey</Error>", HANGS]
IDS = ["error", "503", "404", "not_a_tiff", "hangs"]


@pytest.fixture
def short_patience(monkeypatch):
    """Only where every reply is a failure: a slow machine then changes nothing."""
    monkeypatch.setattr(cop30, "WINDOW_READ_TIMEOUT", 0.3)


@pytest.mark.parametrize("reply", SILENT, ids=IDS)
def test_no_raster_when_the_land_tile_cannot_be_read(buckets, short_patience, reply):
    """Not a raster with the cell left out: that is the map of #884."""
    buckets.reply[(OT, (40, 43))] = [reply, reply]
    assert _fetch(BORDER) is None
    assert buckets.asked.count((OT, (40, 43))) == 2     # tried once more


@pytest.mark.parametrize("reply", SILENT, ids=IDS)
def test_the_caller_that_reads_none_as_sea_is_told(buckets, short_patience, reply):
    buckets.reply[(OT, (40, 43))] = [reply, reply]
    with pytest.raises(cop30.Cop30NoAnswer):
        _fetch(BORDER, complete=True)


def test_one_silent_moment_does_not_cost_the_map(buckets):
    buckets.reply[(OT, (40, 43))] = [OSError("timed out"), None]
    assert _error(_fetch(BORDER), BORDER) < 1.0
    assert buckets.asked.count((OT, (40, 43))) == 2
    assert buckets.asked.count((AWS, (40, 42))) == 1


def test_the_job_log_says_the_land_tile_was_not_read(buckets):
    class Job:
        log: list = []

        def add_log(self, message, level="info"):
            self.log.append((level, message))

    job = Job()
    buckets.reply[(OT, (40, 43))] = [503, 503]
    assert _fetch(BORDER, job=job) is None
    assert any(level == "warning" and "OpenTopography" in msg for level, msg in job.log)


# --- everywhere else is as before ---------------------------------------------

def test_open_sea_never_asks_the_second_bucket(buckets):
    z, _ = geotiff_to_array(_fetch(COAST))
    assert (z[:, :8] == 0.0).all() and z[:, -8:].min() > 1000.0
    assert sorted(buckets.asked) == [(AWS, SEA), (AWS, (41, 42))]


def test_a_failed_ordinary_tile_is_still_left_out(buckets):
    """Unchanged: only a listed cell is known to be land."""
    buckets.reply[(AWS, (40, 42))] = 503
    assert _fetch(BORDER) is not None
    assert buckets.asked.count((AWS, (40, 42))) == 1


# --- the source label names who served the tiles ---------------------------------

@pytest.mark.parametrize("bbox, hosts", [
    (COAST, "AWS Open Data"),
    (BORDER, "AWS Open Data and OpenTopography"),
    (YEREVAN, "OpenTopography"),
], ids=["aws", "both", "opentopography"])
def test_the_source_label_names_the_hosts(buckets, bbox, hosts):
    """OpenTopography's terms ask to be named beside the data."""
    assert cop30.cop30_hosts(bbox) == hosts
    result = asyncio.run(es.fetch_elevation(bbox, "XX"))
    assert result["data"] is not None
    assert result["source"] == f"Copernicus DEM GLO-30 ({hosts})"


def test_the_chain_goes_on_when_the_land_tile_cannot_be_read(buckets, monkeypatch):
    """The keyed service is asked next; before, it never was (#884)."""
    asked = []

    async def keyed(bbox, dem_type="COP30"):
        asked.append(dem_type)
        return b"from the keyed service"

    monkeypatch.setattr(es, "fetch_elevation_opentopography", keyed)
    buckets.reply[(OT, (40, 43))] = [503, 503]
    result = asyncio.run(es.fetch_elevation(BORDER, "XX"))
    assert asked == ["COP30"]
    assert result["data"] == b"from the keyed service"
    assert result["source"] == "Copernicus DEM GLO-30 (OpenTopography)"
