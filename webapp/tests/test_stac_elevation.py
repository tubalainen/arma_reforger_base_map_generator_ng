"""
fetch_stac_elevation against a mocked Lantmäteriet, built from the catalog as
it really answers (2026-12): an unfiltered bbox search returns dsm-cog surface
tiles first, then dsm-skoglig-copc point clouds, and the dtm-cog terrain tiles
last. An account with only "Markhöjdmodell Nedladdning" gets 403 on every
dsm-cog download and 206/200 on dtm-cog.

Before v1.20.5 the search carried no collection filter, so the first dsm-cog
tile 403'd and aborted the whole fetch: Sweden silently fell back to 30 m.
"""

from __future__ import annotations

import asyncio
import io
import json

import httpx
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from config import lantmateriet as lm_config
from services.lantmateriet import stac_elevation

# Two dtm-cog tiles side by side, in the tiles' real CRS (SWEREF 99 TM +
# RH 2000). 100 x 100 px at 10 m = 1 km each. Constant heights so the merge
# result is checkable pixel by pixel.
TILE_CRS = "EPSG:5845"
WEST_X0, EAST_X0, TOP_Y = 540_000.0, 541_000.0, 6_721_000.0
WEST_H, EAST_H = 100.0, 200.0
BBOX = (540_200.0, 6_720_200.0, 541_800.0, 6_720_800.0)  # spans both tiles

DTM_WEST = "https://dl1.lantmateriet.se/hojd/data/grid/mhm/67_5/m672_54.tif"
DTM_EAST = "https://dl1.lantmateriet.se/hojd/data/grid/mhm/67_5/m672_55.tif"
DSM_HREFS = [
    f"https://dl1.lantmateriet.se/hojd/data/grid/yhm/2026_q2/y2026_q2-672_54_{i}_dsm.tif"
    for i in range(3)
]
COPC_HREF = "https://dl1.lantmateriet.se/hojd/data/pointcloud/sls/19d021/y19d021-67225_5375_25.copc.laz"


def _tile_bytes(x0: float, height: float) -> bytes:
    buf = io.BytesIO()
    with rasterio.open(
        buf, "w", driver="GTiff", width=100, height=100, count=1,
        dtype="float32", crs=TILE_CRS, nodata=-9999.0,
        transform=from_origin(x0, TOP_Y, 10.0, 10.0),
    ) as ds:
        ds.write(np.full((1, 100, 100), height, dtype="float32"))
    return buf.getvalue()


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


# The real order: surface model first, terrain last.
REAL_MIX = (
    [_item("dsm-cog", f"dsm-{i}", h) for i, h in enumerate(DSM_HREFS)]
    + [_item("dsm-skoglig-copc", "copc-0", COPC_HREF)]
    + [_item("dtm-cog", "672_54", DTM_WEST), _item("dtm-cog", "672_55", DTM_EAST)]
)


class FakeLantmateriet:
    """Records every request; answers like an account with DTM access only."""

    def __init__(self, *, honour_filter: bool = True, tile_failures=None,
                 dtm_status: int = 200):
        self.honour_filter = honour_filter
        # href -> number of leading attempts that fail with HTTP 500
        self.tile_failures = dict(tile_failures or {})
        self.dtm_status = dtm_status
        self.search_bodies: list[dict] = []
        self.gets: list[str] = []
        self.tiles = {DTM_WEST: _tile_bytes(WEST_X0, WEST_H),
                      DTM_EAST: _tile_bytes(EAST_X0, EAST_H)}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "POST" and url.endswith("/search"):
            body = json.loads(request.content)
            self.search_bodies.append(body)
            wanted = body.get("collections")
            feats = REAL_MIX
            if self.honour_filter and wanted:
                feats = [f for f in REAL_MIX if f["collection"] in wanted]
            return httpx.Response(200, json={"type": "FeatureCollection",
                                             "features": feats})
        self.gets.append(url)
        if url in DSM_HREFS or url == COPC_HREF:
            return httpx.Response(403, text="<html>403 Forbidden</html>")
        if url in self.tiles:
            if self.tile_failures.get(url, 0) > 0:
                self.tile_failures[url] -= 1
                return httpx.Response(500, text="boom")
            if self.dtm_status != 200:
                return httpx.Response(self.dtm_status, text="no")
            return httpx.Response(200, content=self.tiles[url])
        return httpx.Response(404)


@pytest.fixture
def fake_lm(monkeypatch):
    monkeypatch.setattr(
        lm_config, "LANTMATERIET_CONFIG",
        lm_config.LantmaterietConfig(username="u", password="p"),
    )
    monkeypatch.setattr(stac_elevation, "RETRY_BACKOFF_S", (0.0, 0.0))

    def install(**kwargs) -> FakeLantmateriet:
        fake = FakeLantmateriet(**kwargs)
        real_client = httpx.AsyncClient

        def client_factory(*args, **kw):
            kw["transport"] = httpx.MockTransport(fake)
            return real_client(*args, **kw)

        monkeypatch.setattr(stac_elevation.httpx, "AsyncClient", client_factory)
        return fake

    return install


def _fetch(target=(161, 61)):
    return asyncio.run(stac_elevation.fetch_stac_elevation(
        BBOX, "EPSG:3006", target_width=target[0], target_height=target[1],
    ))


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
        assert set(fake.gets) == {DTM_WEST, DTM_EAST}

    def test_surface_tiles_never_downloaded_if_filter_ignored(self, fake_lm):
        """Server returns the whole mix anyway: DSM must still stay out."""
        fake = fake_lm(honour_filter=False)
        data = _fetch()
        # Presence first: the terrain tiles were fetched and merged ...
        assert data is not None
        assert DTM_WEST in fake.gets and DTM_EAST in fake.gets
        # ... and nothing else was.
        assert not any(u in fake.gets for u in DSM_HREFS + [COPC_HREF])


class TestMergeResult:
    def test_output_is_target_grid_fully_valid(self, fake_lm):
        fake_lm()
        arr, nodata, w, h = _read(_fetch(target=(161, 61)))
        assert (w, h) == (161, 61)
        assert not np.any(arr == nodata)

    def test_each_tile_lands_on_its_own_side(self, fake_lm):
        fake_lm()
        arr, _, w, _ = _read(_fetch(target=(161, 61)))
        # bbox x 540200..541800; the tile seam is at 541000 = column 80.5
        assert np.allclose(arr[:, :75], WEST_H)
        assert np.allclose(arr[:, 86:], EAST_H)

    def test_merge_is_bounded_to_the_bbox(self, fake_lm, monkeypatch):
        """The union of 10 km tiles is what blew the 6 GB container limit."""
        import rasterio.merge

        seen: dict = {}
        real_merge = rasterio.merge.merge

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return real_merge(*args, **kwargs)

        monkeypatch.setattr(rasterio.merge, "merge", spy)
        fake_lm()
        assert _fetch(target=(161, 61)) is not None
        assert "bounds" in seen and "res" in seen
        rx, ry = seen["res"]
        assert rx == pytest.approx(1600 / 161) and ry == pytest.approx(600 / 61)
        left, bottom, right, top = seen["bounds"]
        # The bbox plus a pad of at most a few pixels, not the tiles' union
        # (540000..542000 x 6720000..6721000).
        assert BBOX[0] - 3 * rx <= left <= BBOX[0]
        assert BBOX[2] <= right <= BBOX[2] + 3 * rx
        assert BBOX[1] - 3 * ry <= bottom <= BBOX[1]
        assert BBOX[3] <= top <= BBOX[3] + 3 * ry

    def test_native_resolution_path(self, fake_lm):
        fake_lm()
        data = asyncio.run(stac_elevation.fetch_stac_elevation(BBOX, "EPSG:3006"))
        arr, nodata, w, h = _read(data)
        assert (w, h) == (160, 60)  # 1600 m x 600 m at the tiles' 10 m
        assert not np.any(arr == nodata)


class TestPartialTileSet:
    def test_permanently_missing_tile_rejects_the_mosaic(self, fake_lm):
        fake = fake_lm(tile_failures={DTM_EAST: 99})
        assert _fetch() is None
        # It was tried in the parallel phase and once more in the retry sweep.
        assert fake.gets.count(DTM_EAST) == 2
        assert fake.gets.count(DTM_WEST) == 1

    def test_transient_failure_recovered_by_retry(self, fake_lm):
        fake = fake_lm(tile_failures={DTM_EAST: 1})
        data = _fetch()
        assert data is not None
        assert fake.gets.count(DTM_EAST) == 2
        arr, nodata, _, _ = _read(data)
        assert not np.any(arr == nodata)

    def test_exception_during_download_counts_as_missing(self, fake_lm, monkeypatch):
        """ENOSPC and friends arrive as exceptions, not status codes."""
        fake_lm()
        real_open = open
        calls = {"n": 0}

        def flaky_open(path, mode="r", *a, **kw):
            if "wb" in mode and str(path).endswith("672_55.tif"):
                calls["n"] += 1
                raise OSError(28, "No space left on device")
            return real_open(path, mode, *a, **kw)

        monkeypatch.setattr("builtins.open", flaky_open)
        assert _fetch() is None
        assert calls["n"] == 2  # parallel attempt + one retry


class TestAuthFailures:
    def test_403_on_terrain_aborts(self, fake_lm):
        fake = fake_lm(dtm_status=403)
        assert _fetch() is None
        # No retry sweep after an entitlement failure.
        assert len(fake.gets) <= 2

    def test_401_aborts(self, fake_lm):
        fake_lm(dtm_status=401)
        assert _fetch() is None
