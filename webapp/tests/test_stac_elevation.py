"""
fetch_stac_elevation against a fake Lantmäteriet, built from the catalog as it
really answers (2026-12): an unfiltered bbox search returns dsm-cog surface
tiles first, then dsm-skoglig-copc point clouds, and the dtm-cog terrain tiles
last. An account with only "Markhöjdmodell Nedladdning" gets 403 on every
dsm-cog read and 206/200 on dtm-cog.

The search is answered through httpx.MockTransport. The tiles are served by a
real Range-capable HTTP server on localhost (tests/_range_server.py, in its
own process), because they are read the way production reads them: GDAL
/vsicurl/ range requests, which no httpx mock can see. The tiles are tiled
GeoTIFFs with internal overviews, like the real dtm-cog COGs, so overview
selection and windowing run for real.

Before v1.20.5 the search carried no collection filter, so the first dsm-cog
tile 403'd and aborted the whole fetch: Sweden silently fell back to 30 m.
Before v1.20.6 every tile was downloaded whole (3.2 GB for a 32.8 km map).
"""

from __future__ import annotations

import asyncio
import base64
import io
import itertools
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from config import lantmateriet as lm_config
from services.lantmateriet import stac_elevation

# Two dtm-cog tiles side by side, in the tiles' real CRS (SWEREF 99 TM +
# RH 2000): 1024 x 1024 px at 1 m, tiled, DEFLATE, overviews x2..x16 — a
# scaled-down dtm-cog. A little noise keeps them from compressing to nothing,
# so "bytes served" means something.
TILE_CRS = "EPSG:5845"
TILE_PX = 1024
WEST_X0, EAST_X0, TOP_Y = 540_000.0, 541_024.0, 6_721_024.0
NORTH_Y0 = TOP_Y + TILE_PX  # a third tile, north of the bbox
WEST_H, EAST_H = 100.0, 200.0
NODATA = -9999.0
BBOX = (540_200.0, 6_720_200.0, 541_800.0, 6_720_800.0)  # spans both tiles
TARGET = (161, 61)  # ~9.9 m px: x8 (8 m) is the overview, x16 is too coarse

# A 64 m marker block in the west tile, on the 8 m overview grid.
MARK_X0, MARK_Y0, MARK_SIZE, MARK_H = 540_400.0, 6_720_400.0, 64.0, 999.0

DTM_WEST = "/hojd/data/grid/mhm/67_5/m672_54.tif"
DTM_EAST = "/hojd/data/grid/mhm/67_5/m672_55.tif"
DTM_NORTH = "/hojd/data/grid/mhm/67_5/m673_54.tif"
DTM_EAST_SEA = "/hojd/data/grid/mhm/67_5/m672_55_sea.tif"
DSM_PATHS = [
    f"/hojd/data/grid/yhm/2026_q2/y2026_q2-672_54_{i}_dsm.tif" for i in range(3)
]
COPC_PATH = "/hojd/data/pointcloud/sls/19d021/y19d021-67225_5375_25.copc.laz"

USER, PASSWORD = "u", "p"
GOOD_AUTH = "Basic " + base64.b64encode(f"{USER}:{PASSWORD}".encode()).decode()


def _tile_bytes(x0: float, top: float, height: float, *, marker=False,
                sea_east_half=False) -> bytes:
    rng = np.random.default_rng(int(x0 + top))
    arr = height + rng.uniform(-0.01, 0.01, (TILE_PX, TILE_PX)).astype("float32")
    if marker:
        c0 = int(MARK_X0 - x0)
        r0 = int(top - (MARK_Y0 + MARK_SIZE))
        arr[r0:r0 + int(MARK_SIZE), c0:c0 + int(MARK_SIZE)] = MARK_H
    if sea_east_half:
        arr[:, TILE_PX // 2:] = NODATA
    profile = dict(
        driver="GTiff", width=TILE_PX, height=TILE_PX, count=1,
        dtype="float32", crs=TILE_CRS, nodata=NODATA,
        transform=from_origin(x0, top, 1.0, 1.0),
        tiled=True, blockxsize=128, blockysize=128,
        compress="deflate", predictor=3,
    )
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile) as ds:
            ds.write(arr[None])
            ds.build_overviews([2, 4, 8, 16], Resampling.average)
        return mem.read()


# A planar ramp h = RAMP_A*(x - WEST_X0) + RAMP_B*(y - (TOP_Y - TILE_PX))
# + RAMP_H0, continuous across the two tiles. Bilinear interpolation of a plane
# is exact, so the output must equal the plane at every output pixel centre;
# a horizontal shift of d metres shows up as RAMP_A*dx + RAMP_B*dy. Overviews
# are block averages, which are exact for a plane too.
RAMP_A, RAMP_B, RAMP_H0 = 0.2, 0.1, 50.0
DTM_RAMP_WEST = "/hojd/data/grid/mhm/67_5/m672_54_ramp.tif"
DTM_RAMP_EAST = "/hojd/data/grid/mhm/67_5/m672_55_ramp.tif"


def _ramp(x, y):
    return RAMP_A * (x - WEST_X0) + RAMP_B * (y - (TOP_Y - TILE_PX)) + RAMP_H0


def _ramp_tile_bytes(x0: float) -> bytes:
    xs = x0 + np.arange(TILE_PX) + 0.5
    ys = TOP_Y - np.arange(TILE_PX) - 0.5
    arr = _ramp(xs[None, :], ys[:, None]).astype("float32")
    profile = dict(
        driver="GTiff", width=TILE_PX, height=TILE_PX, count=1,
        dtype="float32", crs=TILE_CRS, nodata=NODATA,
        transform=from_origin(x0, TOP_Y, 1.0, 1.0),
        tiled=True, blockxsize=128, blockysize=128,
        compress="deflate", predictor=3,
    )
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile) as ds:
            ds.write(arr[None])
            ds.build_overviews([2, 4, 8, 16], Resampling.average)
        return mem.read()


TILES = {
    DTM_RAMP_WEST: lambda: _ramp_tile_bytes(WEST_X0),
    DTM_RAMP_EAST: lambda: _ramp_tile_bytes(EAST_X0),
    DTM_WEST: lambda: _tile_bytes(WEST_X0, TOP_Y, WEST_H, marker=True),
    DTM_EAST: lambda: _tile_bytes(EAST_X0, TOP_Y, EAST_H),
    DTM_EAST_SEA: lambda: _tile_bytes(EAST_X0, TOP_Y, EAST_H, sea_east_half=True),
    DTM_NORTH: lambda: _tile_bytes(WEST_X0, NORTH_Y0, WEST_H),
}


@pytest.fixture(scope="module")
def range_server(tmp_path_factory):
    """One server process for the module, serving the tile files."""
    root = tmp_path_factory.mktemp("dl1")
    sizes = {}
    for path, make in TILES.items():
        f = root / path.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(make())
        sizes[path] = f.stat().st_size
    script = Path(__file__).with_name("_range_server.py")
    proc = subprocess.Popen(
        [sys.executable, "-I", str(script), str(root)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        port = int(proc.stdout.readline())
        yield SimpleNamespace(base=f"http://127.0.0.1:{port}", sizes=sizes)
    finally:
        proc.kill()
        proc.wait(timeout=10)


_PREFIX = itertools.count()


class TileServer:
    """Client for the range server, configured to answer like
    dl1.lantmateriet.se for an account with DTM access only."""

    def __init__(self, base: str, *, tile_status=None, tile_failures=None,
                 forbidden=()):
        self.base = base
        # A fresh URL prefix per test: GDAL never sees another test's cache.
        self.prefix = f"/t{next(_PREFIX)}"
        httpx.post(f"{base}/__config", json={
            "auth": GOOD_AUTH,
            "status": tile_status,
            "failures": dict(tile_failures or {}),
            "forbidden": DSM_PATHS + [COPC_PATH] + list(forbidden),
        }).raise_for_status()

    def url(self, path: str) -> str:
        return self.base + self.prefix + path

    def stats(self) -> dict:
        return httpx.get(f"{self.base}/__stats").json()

    @property
    def requests(self) -> list:
        return self.stats()["requests"]

    @property
    def bytes_served(self) -> dict:
        return self.stats()["bytes"]

    def tile_paths_requested(self) -> set[str]:
        return {r[1] for r in self.requests}


def _item(collection: str, item_id: str, href: str) -> dict:
    tif = href.endswith(".tif")
    return {
        "type": "Feature",
        "collection": collection,
        "id": item_id,
        "assets": {"data": {
            "href": href,
            "type": ("image/tiff; application=geotiff; profile=cloud-optimized"
                     if tif else "application/vnd.laszip+copc"),
        }},
    }


class FakeLantmateriet:
    """The STAC search (httpx) plus the tile server (GDAL)."""

    def __init__(self, server: TileServer, *, honour_filter: bool = True,
                 with_north: bool = False, sea: bool = False,
                 ramp: bool = False):
        self.server = server
        self.honour_filter = honour_filter
        self.search_bodies: list[dict] = []
        east = DTM_EAST_SEA if sea else DTM_EAST
        west = DTM_RAMP_WEST if ramp else DTM_WEST
        if ramp:
            east = DTM_RAMP_EAST
        dtm = [_item("dtm-cog", "672_54", server.url(west)),
               _item("dtm-cog", "672_55", server.url(east))]
        if with_north:
            dtm.append(_item("dtm-cog", "673_54", server.url(DTM_NORTH)))
        # The real order: surface model first, terrain last.
        self.mix = (
            [_item("dsm-cog", f"dsm-{i}", server.url(p))
             for i, p in enumerate(DSM_PATHS)]
            + [_item("dsm-skoglig-copc", "copc-0", server.url(COPC_PATH))]
            + dtm
        )

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/search"):
            body = json.loads(request.content)
            self.search_bodies.append(body)
            wanted = body.get("collections")
            feats = self.mix
            if self.honour_filter and wanted:
                feats = [f for f in self.mix if f["collection"] in wanted]
            return httpx.Response(200, json={"type": "FeatureCollection",
                                             "features": feats})
        return httpx.Response(404)


@pytest.fixture
def fake_lm(monkeypatch, range_server):
    monkeypatch.setattr(
        lm_config, "LANTMATERIET_CONFIG",
        lm_config.LantmaterietConfig(username=USER, password=PASSWORD),
    )
    monkeypatch.setattr(stac_elevation, "RETRY_BACKOFF_S", (0.0, 0.0))
    # Count attempts exactly: no GDAL-level retry inside an attempt.
    monkeypatch.setattr(stac_elevation, "GDAL_HTTP_MAX_RETRY", 0)

    def install(*, tile_status=None, tile_failures=None, forbidden=(),
                **kwargs) -> FakeLantmateriet:
        server = TileServer(range_server.base, tile_status=tile_status,
                            tile_failures=tile_failures, forbidden=forbidden)
        fake = FakeLantmateriet(server, **kwargs)
        real_client = httpx.AsyncClient

        def client_factory(*args, **kw):
            kw["transport"] = httpx.MockTransport(fake)
            return real_client(*args, **kw)

        monkeypatch.setattr(stac_elevation.httpx, "AsyncClient", client_factory)
        return fake

    return install


def _path_of(href: str) -> str:
    """Tile path without the per-test prefix."""
    return "/" + httpx.URL(href).path.split("/", 2)[2]


@pytest.fixture
def attempts(monkeypatch):
    """Count _read_tile_window calls per tile (one call = one attempt)."""
    counts: dict[str, int] = {}
    real = stac_elevation._read_tile_window

    def counting(href, *args, **kwargs):
        path = _path_of(href)
        counts[path] = counts.get(path, 0) + 1
        return real(href, *args, **kwargs)

    monkeypatch.setattr(stac_elevation, "_read_tile_window", counting)
    return counts


def _fetch(target=TARGET, bbox=BBOX):
    kw = {}
    if target:
        kw = {"target_width": target[0], "target_height": target[1]}
    return asyncio.run(stac_elevation.fetch_stac_elevation(bbox, "EPSG:3006", **kw))


def _read(data: bytes):
    with rasterio.open(io.BytesIO(data)) as ds:
        return ds.read(1), ds.nodata, ds.width, ds.height


class TestCollectionFilter:
    def test_search_asks_for_dtm_cog_only(self, fake_lm):
        fake = fake_lm()
        assert _fetch() is not None
        assert fake.search_bodies, "search was never sent"
        assert fake.search_bodies[0]["collections"] == ["dtm-cog"]

    def test_dtm_only_account_gets_terrain(self, fake_lm):
        """The reported bug: DTM access only, real catalog order."""
        fake = fake_lm()
        data = _fetch()
        assert data is not None
        assert fake.server.tile_paths_requested() == {DTM_WEST, DTM_EAST}

    def test_surface_tiles_never_read_if_filter_ignored(self, fake_lm):
        """Server returns the whole mix anyway: DSM must still stay out."""
        fake = fake_lm(honour_filter=False)
        data = _fetch()
        # Presence first: the terrain tiles were read and merged ...
        assert data is not None
        paths = fake.server.tile_paths_requested()
        assert DTM_WEST in paths and DTM_EAST in paths
        # ... and nothing else was.
        assert not paths & set(DSM_PATHS + [COPC_PATH])


class TestWindowedRead:
    def test_reads_a_small_fraction_of_each_tile(self, fake_lm, range_server):
        """The point of the change: no whole-tile downloads."""
        fake = fake_lm()
        assert _fetch() is not None
        served = fake.server.bytes_served
        # Presence first: both tiles were actually read over HTTP ...
        assert served.get(DTM_WEST, 0) > 0 and served.get(DTM_EAST, 0) > 0
        # ... and each read is a small part of the file. Full resolution over
        # the bbox would be ~45% of each tile; the whole tile 100%.
        for path in (DTM_WEST, DTM_EAST):
            size = range_server.sizes[path]
            assert served[path] < 0.10 * size, (path, served[path], size)

    def test_full_resolution_read_is_windowed_too(self, fake_lm, range_server):
        """No target size: full resolution, but still only the bbox's blocks.
        A 200 m bbox inside the west tile touches 4 of its 64 blocks."""
        fake = fake_lm()
        small = (540_300.0, 6_720_300.0, 540_500.0, 6_720_500.0)
        data = _fetch(target=None, bbox=small)
        assert data is not None
        assert _read(data)[2:] == (200, 200)
        served = fake.server.bytes_served
        assert served.get(DTM_WEST, 0) > 0
        assert served[DTM_WEST] < 0.25 * range_server.sizes[DTM_WEST]

    def test_requests_are_range_requests_with_basic_auth(self, fake_lm):
        fake = fake_lm()
        assert _fetch() is not None
        gets = [r for r in fake.server.requests
                if r[0] == "GET" and r[1] in (DTM_WEST, DTM_EAST)]
        assert gets
        assert all(rng and rng.startswith("bytes=") for _, _, rng, _ in gets)
        assert all(auth == GOOD_AUTH for _, _, _, auth in gets)

    def test_overview_choice(self):
        ds = SimpleNamespace(res=(1.0, 1.0), overviews=lambda band: [2, 4, 8, 16])
        pick = stac_elevation._overview_level
        assert pick(ds, None) == (-1, 1)
        assert pick(ds, 0.9) == (-1, 1)      # finer than native: full res
        assert pick(ds, 4.0) == (1, 4)
        assert pick(ds, 3.9) == (1, 4)       # a hair finer: still x4
        assert pick(ds, 4.0002) == (1, 4)    # what a 32.8 km map asks for
        assert pick(ds, 3.5) == (0, 2)       # x4 would be 14% too coarse
        assert pick(ds, 9.84) == (2, 8)      # TARGET here: x16 is too coarse
        assert pick(ds, 100.0) == (3, 16)

    def test_marker_lands_where_it_is(self, fake_lm):
        """Registration through the overview read and the merge."""
        fake_lm()
        arr, _, w, h = _read(_fetch())
        res_x = (BBOX[2] - BBOX[0]) / w
        res_y = (BBOX[3] - BBOX[1]) / h
        cx = MARK_X0 + MARK_SIZE / 2
        cy = MARK_Y0 + MARK_SIZE / 2
        col = int((cx - BBOX[0]) / res_x)
        row = int((BBOX[3] - cy) / res_y)
        assert arr[row, col] == pytest.approx(MARK_H, abs=0.1)
        # Two output pixels outside the 64 m block on each side: background.
        off = int(MARK_SIZE / 2 / res_x) + 2
        assert arr[row, col - off] == pytest.approx(WEST_H, abs=0.1)
        assert arr[row, col + off] == pytest.approx(WEST_H, abs=0.1)
        offy = int(MARK_SIZE / 2 / res_y) + 2
        assert arr[row - offy, col] == pytest.approx(WEST_H, abs=0.1)
        assert arr[row + offy, col] == pytest.approx(WEST_H, abs=0.1)

    def test_tile_outside_the_bbox_is_a_skip_not_a_failure(self, fake_lm, attempts):
        """The WGS84 search box is wider than the projected one, so the
        search returns neighbours that miss the bbox."""
        fake_lm(with_north=True)
        data = _fetch()
        assert data is not None
        # It was looked at once, not retried as a failure.
        assert attempts.get(DTM_NORTH) == 1

    def test_neighbour_that_fails_then_skips_is_not_missing(self, fake_lm, attempts):
        """A neighbour outside the bbox fails its first open, and the retry
        finds it has nothing in the bbox: that is still a skip."""
        fake_lm(with_north=True, tile_failures={DTM_NORTH: 2})
        assert _fetch() is not None
        assert attempts[DTM_NORTH] == 2

    def test_sea_nodata_is_not_smeared_into_land(self, fake_lm):
        fake_lm(sea=True)
        arr, nodata, _, _ = _read(_fetch())
        assert nodata == NODATA
        sea = arr == NODATA
        # Presence first: there is sea and there is land.
        assert sea.any() and (~sea).any()
        land = arr[~sea]
        # No value between the nodata sentinel and the real heights.
        assert land.min() > WEST_H - 1.0


class TestMergeResult:
    def test_output_is_target_grid_fully_valid(self, fake_lm):
        fake_lm()
        data = _fetch()
        arr, nodata, w, h = _read(data)
        assert (w, h) == TARGET
        assert not np.any(arr == nodata)
        # Compressed like the tiles. The pieces are uncompressed scratch
        # files, and copying their profile doubled the output at 8192 px.
        with rasterio.open(io.BytesIO(data)) as ds:
            assert ds.compression is not None
            assert ds.compression.value.lower() == "deflate"

    def test_each_tile_lands_on_its_own_side(self, fake_lm):
        fake_lm()
        arr, _, _, _ = _read(_fetch())
        # bbox x 540200..541800; the tile seam is at 541024 = column 82.9
        assert np.allclose(arr[:, 50:78], WEST_H, atol=0.1)
        assert np.allclose(arr[:, 88:], EAST_H, atol=0.1)

    @staticmethod
    def _spy_mosaic(monkeypatch) -> dict:
        import xml.etree.ElementTree as ET

        seen: dict = {}
        real = stac_elevation._mosaic_vrt

        def spy(pieces, work_dir):
            doc = real(pieces, work_dir)
            root = ET.fromstring(doc)
            gt = [float(v) for v in root.find("GeoTransform").text.split(",")]
            w, h = int(root.get("rasterXSize")), int(root.get("rasterYSize"))
            seen["bounds"] = (gt[0], gt[3] + h * gt[5], gt[0] + w * gt[1], gt[3])
            seen["res"] = (gt[1], -gt[5])
            seen["sources"] = len(list(root.iter("ComplexSource")))
            return doc

        monkeypatch.setattr(stac_elevation, "_mosaic_vrt", spy)
        return seen

    def test_mosaic_is_bounded_to_the_bbox(self, fake_lm, monkeypatch):
        """The union of 10 km tiles is what blew the 6 GB container limit:
        the mosaic is the bbox plus the windows' few-pixel pad, at the
        overview's pixel size."""
        seen = self._spy_mosaic(monkeypatch)
        fake_lm()
        assert _fetch() is not None
        assert seen["sources"] == 2
        assert seen["res"] == (8.0, 8.0)  # the x8 overview, as TARGET picks
        rx, ry = (BBOX[2] - BBOX[0]) / TARGET[0], (BBOX[3] - BBOX[1]) / TARGET[1]
        left, bottom, right, top = seen["bounds"]
        # The pad is 3 px at the coarser of the two sizes, plus one overview
        # pixel of outward rounding.
        pad_x, pad_y = 3 * rx + 8, 3 * ry + 8
        assert BBOX[0] - pad_x <= left and right <= BBOX[2] + pad_x
        assert BBOX[1] - pad_y <= bottom and top <= BBOX[3] + pad_y

    def test_tile_windows_cover_the_bilinear_margin(self, fake_lm, monkeypatch):
        """Bilinear at an edge output pixel needs source pixels half an
        output pixel and more past the bbox. If the windows stopped short,
        GDAL would renormalise around the missing cells and nothing else
        would show it."""
        seen = self._spy_mosaic(monkeypatch)
        fake_lm()
        assert _fetch() is not None
        rx, ry = (BBOX[2] - BBOX[0]) / TARGET[0], (BBOX[3] - BBOX[1]) / TARGET[1]
        left, bottom, right, top = seen["bounds"]
        assert left <= BBOX[0] - 2 * rx and right >= BBOX[2] + 2 * rx
        assert bottom <= BBOX[1] - 2 * ry and top >= BBOX[3] + 2 * ry

    def test_native_resolution_path(self, fake_lm):
        fake_lm()
        arr, nodata, w, h = _read(_fetch(target=None))
        assert (w, h) == (1600, 600)  # 1600 m x 600 m at the tiles' 1 m
        assert not np.any(arr == nodata)


class TestPlanarRampRegistration:
    """The output must equal the ramp at every output pixel centre.

    Up to v1.20.8 the tiles went through rasterio.merge, which misplaces them
    two ways:
    - it snaps each tile's destination window to whole output pixels, so the
      tile east of a seam that falls mid-pixel lands up to 0.9 px off (all
      platforms; whole-tile v1.20.6/v1.20.8 and windowed v1.20.7 alike);
    - when the source window and the output share a pixel size, GDAL in the
      Linux image truncates the window's fractional offset (v1.20.7's edge
      tiles). The Windows wheels interpolate the same read, so a one-tile
      test passed on the host while the image was wrong. These have to run
      in the image (CI does).

    Each case spans the tile seam at x = 541024:
    - output pixel equal to the x8 overview's 8 m, bbox origin 0.75 of a
      cell (6 m) off the overview grid: v1.20.7's shift;
    - output pixel equal to the native 1 m, bbox origin 0.37 m off: the same
      truncation on full-resolution reads;
    - a fractional bbox at a non-integer pixel size, as real jobs ask (the
      UI's WGS84 box projected to SWEREF 99 TM).
    """

    CASES = {
        # name: (bbox, target)
        "overview_res_0.75_cell_off": (
            (540_070.0, 6_720_154.0, 541_670.0, 6_720_954.0), (200, 100)),
        "native_res_0.37_m_off": (
            (540_900.37, 6_720_300.37, 541_300.37, 6_720_600.37), (400, 300)),
        "fractional_bbox_non_integer_res": (
            (540_123.7049705549, 6_720_211.007507694,
             541_877.3949769642, 6_720_871.2918830905), (454, 163)),
    }

    @pytest.mark.parametrize("case", list(CASES))
    def test_output_equals_the_ramp_at_every_pixel_centre(self, fake_lm, case):
        bbox, target = self.CASES[case]
        fake_lm(ramp=True)
        data = _fetch(target=target, bbox=bbox)
        assert data is not None
        with rasterio.open(io.BytesIO(data)) as ds:
            arr = ds.read(1).astype("float64")
            t = ds.transform
            assert (ds.width, ds.height) == target
        # The output grid is the bbox itself.
        assert (t.c, t.f) == pytest.approx((bbox[0], bbox[3]), abs=1e-6)
        xs = t.c + (np.arange(target[0]) + 0.5) * t.a
        ys = t.f + (np.arange(target[1]) + 0.5) * t.e
        err = arr - _ramp(xs[None, :], ys[:, None])
        # Presence first: the bbox spans the seam, and the data is the ramp
        # (not nodata, which would make the error huge).
        assert bbox[0] < EAST_X0 < bbox[2]
        assert np.all(arr != NODATA)
        # A shift of d metres is 0.2*dx + 0.1*dy here: the 0.37 m truncation
        # alone is 0.11 m, a whole 8 m overview pixel 2.4 m.
        assert np.abs(err).max() < 0.01, (
            f"max |error| {np.abs(err).max():.4f} m, mean {err.mean():+.4f} m"
        )

    @staticmethod
    def _ramp_piece(path, x0, top, w, h, res):
        xs = x0 + (np.arange(w) + 0.5) * res
        ys = top - (np.arange(h) + 0.5) * res
        with rasterio.open(
            path, "w", driver="GTiff", width=w, height=h, count=1,
            dtype="float32", crs=TILE_CRS, nodata=NODATA,
            transform=from_origin(x0, top, res, res),
        ) as ds:
            ds.write(_ramp(xs[None, :], ys[:, None]).astype("float32"), 1)
        return path

    def test_grid_offset_that_divides_inexactly_is_rounded(self, tmp_path, caplog):
        """A piece's offset on the grid is (x - x0) / res, which floating
        point can land a hair under the integer: 1024 / (1024 / 93) is
        92.99999999999999. The real x32 overview is 10000 / 313 m. Truncating
        that would drop the piece a whole pixel west."""
        res = 1024 / 93
        assert int(1024.0 / res) == 92  # the trap is real on this platform
        west = self._ramp_piece(tmp_path / "w.tif", WEST_X0, TOP_Y, 96, 60, res)
        east = self._ramp_piece(tmp_path / "e.tif", EAST_X0, TOP_Y, 60, 60, res)
        bbox = (540_700.37, 6_720_600.37, 541_400.37, 6_720_900.37)
        with caplog.at_level(logging.WARNING):
            data, w, h = stac_elevation._merge_tiles_to_geotiff(
                [west, east], bbox, "EPSG:3006", 70, 30)
        assert "off the mosaic grid" not in caplog.text
        with rasterio.open(io.BytesIO(data)) as ds:
            arr = ds.read(1).astype("float64")
            t = ds.transform
        xs = t.c + (np.arange(w) + 0.5) * t.a
        ys = t.f + (np.arange(h) + 0.5) * t.e
        assert np.all(arr != NODATA)
        err = arr - _ramp(xs[None, :], ys[:, None])
        assert np.abs(err).max() < 0.01, np.abs(err).max()

    def test_piece_off_the_mosaic_grid_is_warped_not_rounded(self, tmp_path, caplog):
        """Pieces of one fetch share the overview grid, so this never
        happens with dtm-cog. If a tile ever came with another size, its
        piece must be resampled onto the grid, not snapped to it."""
        # The west piece sets the 4 m grid and reaches 3 px past the seam;
        # the east piece starts at the seam, 0.37 px off that grid.
        west = self._ramp_piece(tmp_path / "w.tif", 540_800.0, 6_720_800.0, 59, 100, 4.0)
        east = self._ramp_piece(tmp_path / "e.tif", 541_025.48, 6_720_800.0, 100, 100, 4.0)
        bbox = (540_830.37, 6_720_430.37, 541_330.37, 6_720_730.37)
        target = (125, 75)
        with caplog.at_level(logging.WARNING):
            data, w, h = stac_elevation._merge_tiles_to_geotiff(
                [west, east], bbox, "EPSG:3006", *target)
        # Presence first: the east piece went through the off-grid branch.
        assert "e.tif was off the mosaic grid" in caplog.text
        with rasterio.open(io.BytesIO(data)) as ds:
            arr = ds.read(1).astype("float64")
            t = ds.transform
        xs = t.c + (np.arange(w) + 0.5) * t.a
        ys = t.f + (np.arange(h) + 0.5) * t.e
        assert np.all(arr != NODATA)
        err = arr - _ramp(xs[None, :], ys[:, None])
        # Snapping the east piece by 0.37 px (1.48 m) would be 0.3 m here.
        assert np.abs(err).max() < 0.01, np.abs(err).max()


class TestPartialTileSet:
    def test_permanently_missing_tile_rejects_the_mosaic(self, fake_lm, attempts):
        fake_lm(tile_failures={DTM_EAST: 10_000})
        assert _fetch() is None
        # Tried in the parallel phase and once more in the retry sweep.
        assert attempts[DTM_EAST] == 2
        assert attempts[DTM_WEST] == 1

    def test_transient_failure_recovered_by_retry(self, fake_lm, attempts):
        """The retry must really go back to the server, not to GDAL's cache
        of the failed attempt."""
        # A failing open makes two requests inside one attempt (GDAL tries the
        # HEAD twice), so two 500s fail exactly the first attempt. If GDAL
        # ever absorbs them inside one attempt, attempts == 1 below says so.
        fake_lm(tile_failures={DTM_EAST: 2})
        data = _fetch()
        assert data is not None
        assert attempts[DTM_EAST] == 2
        arr, nodata, _, _ = _read(data)
        assert not np.any(arr == nodata)
        assert np.allclose(arr[:, 88:], EAST_H, atol=0.1)

    def test_exception_during_read_counts_as_missing(self, fake_lm, monkeypatch):
        """ENOSPC and friends arrive as exceptions, not status codes."""
        fake_lm()
        calls = {"n": 0}
        real = stac_elevation._read_tile_window

        def flaky(href, *a, **kw):
            if _path_of(href) == DTM_EAST:
                calls["n"] += 1
                raise OSError(28, "No space left on device")
            return real(href, *a, **kw)

        monkeypatch.setattr(stac_elevation, "_read_tile_window", flaky)
        assert _fetch() is None
        assert calls["n"] == 2  # parallel attempt + one retry

    def test_stalled_read_times_out_and_counts_as_missing(self, fake_lm, monkeypatch):
        """GDAL's per-request timeout does not bound a whole read."""
        fake_lm()
        monkeypatch.setattr(stac_elevation, "TILE_READ_TIMEOUT_S", 0.5)
        calls = {"n": 0}
        real = stac_elevation._read_tile_window

        def stalls(href, *a, **kw):
            if _path_of(href) == DTM_EAST:
                calls["n"] += 1
                time.sleep(1.5)
            return real(href, *a, **kw)

        monkeypatch.setattr(stac_elevation, "_read_tile_window", stalls)
        t0 = time.monotonic()
        assert _fetch() is None
        assert calls["n"] == 2
        # Bounded by the two timeouts, not by the stalls themselves finishing
        # (asyncio.run waits for the worker threads at shutdown, so allow
        # for the last 1.5 s stall).
        assert time.monotonic() - t0 < 6.0


    def test_late_write_of_abandoned_attempt_is_never_read(self, fake_lm, monkeypatch):
        """A timed-out attempt's thread runs on and writes its file after the
        retry has succeeded. That late write must not reach the merge.

        The first attempt waits until the retry's read has finished, then
        writes junk (a truncated file) to the path it was given. The merge
        waits for that junk write before it starts, so if both attempts shared
        a file name the merge would read the junk."""
        fake_lm()
        monkeypatch.setattr(stac_elevation, "TILE_READ_TIMEOUT_S", 0.5)
        retry_done = threading.Event()
        late_written = threading.Event()
        calls = {"n": 0}
        real_read = stac_elevation._read_tile_window
        real_merge = stac_elevation._merge_tiles_to_geotiff

        def read(href, bbox, crs, res, out_path):
            if _path_of(href) != DTM_EAST:
                return real_read(href, bbox, crs, res, out_path)
            calls["n"] += 1
            if calls["n"] == 1:
                retry_done.wait(timeout=10)
                Path(out_path).write_bytes(b"II*\x00 truncated")
                late_written.set()
                return out_path
            try:
                return real_read(href, bbox, crs, res, out_path)
            finally:
                retry_done.set()

        def merge(*args, **kwargs):
            assert late_written.wait(timeout=10), "late write never happened"
            return real_merge(*args, **kwargs)

        monkeypatch.setattr(stac_elevation, "_read_tile_window", read)
        monkeypatch.setattr(stac_elevation, "_merge_tiles_to_geotiff", merge)
        data = _fetch()
        assert calls["n"] == 2
        assert data is not None
        arr, nodata, _, _ = _read(data)
        assert not np.any(arr == nodata)
        assert np.allclose(arr[:, 88:], EAST_H, atol=0.1)


class TestAuthFailures:
    def test_403_on_terrain_aborts_without_retry(self, fake_lm, attempts):
        fake_lm(tile_status=403)
        assert _fetch() is None
        # No retry sweep after an entitlement failure: at most one attempt
        # per tile, never a second one.
        assert attempts and all(n == 1 for n in attempts.values())

    def test_403_on_one_tile_rejects_without_retry(self, fake_lm, attempts):
        """The other tile reads fine; the mosaic must still be refused, and
        the refused tile not retried."""
        fake_lm(forbidden=[DTM_EAST])
        assert _fetch() is None
        assert attempts == {DTM_WEST: 1, DTM_EAST: 1}

    def test_403_in_retry_sweep_logs_the_entitlement_message(
        self, fake_lm, monkeypatch, caplog
    ):
        """First attempt drops, the retry gets 403: the user still needs to be
        told which Geotorget permission is missing."""
        fake_lm(forbidden=[DTM_EAST])
        calls = {"n": 0}
        real = stac_elevation._read_tile_window

        def drops_then_real(href, *a, **kw):
            if _path_of(href) == DTM_EAST:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise OSError("connection reset")
            return real(href, *a, **kw)

        monkeypatch.setattr(stac_elevation, "_read_tile_window", drops_then_real)
        with caplog.at_level(logging.ERROR, logger=stac_elevation.logger.name):
            assert _fetch() is None
        assert calls["n"] == 2
        assert "Markhöjdmodell Nedladdning" in caplog.text

    def test_403_stops_starting_new_reads(self, fake_lm, attempts, monkeypatch):
        monkeypatch.setattr(stac_elevation, "PARALLEL_TILE_READS", 1)
        fake_lm(tile_status=403)
        assert _fetch() is None
        assert sum(attempts.values()) == 1

    def test_401_aborts_without_retry(self, fake_lm, attempts):
        fake_lm(tile_status=401)
        assert _fetch() is None
        assert attempts and all(n == 1 for n in attempts.values())

    def test_auth_error_is_classified_from_gdal(self, fake_lm, tmp_path):
        """GDAL reports the status as text; it must become _TileAuthError."""
        fake = fake_lm(tile_status=403)
        with pytest.raises(stac_elevation._TileAuthError) as exc:
            stac_elevation._read_tile_window(
                fake.server.url(DTM_WEST), BBOX, "EPSG:3006", 9.8,
                tmp_path / "piece.tif",
            )
        assert exc.value.status == 403

    def test_500_is_not_an_auth_error(self, fake_lm, tmp_path):
        fake = fake_lm(tile_failures={DTM_WEST: 10_000})
        with pytest.raises(Exception) as exc:
            stac_elevation._read_tile_window(
                fake.server.url(DTM_WEST), BBOX, "EPSG:3006", 9.8,
                tmp_path / "piece.tif",
            )
        assert not isinstance(exc.value, stac_elevation._TileAuthError)
