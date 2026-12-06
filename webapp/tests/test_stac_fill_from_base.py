"""
A partially covered STAC Bild mosaic is filled from a base, not thrown away.

Jönköping, [14.0910,57.7928,14.2262,57.8655]: true-colour STAC Bild covers
75.1% of the box and the rest is Vättern. Up to v1.21.3 any mosaic over 0.5%
nodata was dropped, so the whole map shipped at Sentinel-2's 10 m because of a
lake. Now the gap is filled from the base (WMS 2005 where it covers, else
Sentinel-2) warped onto the mosaic grid, and the 0.16 m imagery stays on land.

These run the real ``_cog_merge_rgb`` over GeoTIFFs in EPSG:3006, so the merge
gate, the fill and the final Lanczos warp are all the shipped code. Only the
STAC search and the base download are faked.

The base is a four-colour marker (one colour per quadrant), not a flat
colour, so a base pasted flipped or shifted fails. The STAC imagery is lake
water, (0, 16, 12): a zero red band that is imagery, not a hole.
"""

from __future__ import annotations

import io
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import config.lantmateriet as lm_config  # noqa: E402
from services.lantmateriet import orthophoto_service  # noqa: E402
from services.lantmateriet import stac_orthophoto_service as stac  # noqa: E402

# A ~1.2 x 1.1 km box on the Jönköping map.
BBOX = (14.10, 57.80, 14.12, 57.81)
OUT = 128

WATER = (0, 16, 12)
NW, NE, SW, SE = (200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40)

REAL_MERGE = stac._cog_merge_rgb


def _envelope():
    return stac._wgs84_bbox_to_epsg3006_envelope(BBOX)


def _write_stac_tile(path, west_fraction, east_from=None):
    """True-colour imagery over the west ``west_fraction`` of the mosaic
    envelope; nothing east of it (the catalogue gap). With ``east_from``,
    the tile instead spans from that fraction to the east edge."""
    import rasterio
    from rasterio.transform import from_origin

    x_min, y_min, x_max, y_max = _envelope()
    pad = 50.0
    if east_from is None:
        x0 = x_min - pad
        x1 = x_min + west_fraction * (x_max - x_min)
    else:
        x0 = x_min + east_from * (x_max - x_min)
        x1 = x_max + pad
    res = 5.0
    w = int(round((x1 - x0) / res))
    h = int(round((y_max - y_min + 2 * pad) / res))
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=4,
        dtype="uint8", crs="EPSG:3006", tiled=True, blockxsize=64,
        blockysize=64, transform=from_origin(x0, y_max + pad, res, res),
    ) as ds:
        data = np.zeros((4, h, w), dtype=np.uint8)
        for band, value in enumerate(WATER):
            data[band] = value
        data[3] = 99  # NIR, dropped by the merge
        ds.write(data)
    return str(path)


def _quadrant_png(width, height):
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    hh, hw = height // 2, width // 2
    arr[:hh, :hw] = NW
    arr[:hh, hw:] = NE
    arr[hh:, :hw] = SW
    arr[hh:, hw:] = SE
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


class _FakeSearchResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _fake_search_client(wms_reply=None):
    """The STAC search (POST) and, for the dispatcher, the WMS 2005 GetMap
    (GET). One class: both services use the same ``httpx`` module."""
    feature = {
        "id": "tile",
        "bbox": [10.0, 55.0, 20.0, 70.0],
        "properties": {"datetime": "2023-06-01T00:00:00Z", "spektraltyp": "rgbi"},
        "assets": {"data": {"href": "https://dl.invalid/tile.tif"}},
    }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None, headers=None):
            return _FakeSearchResponse({"features": [feature], "links": []})

        async def get(self, url, params=None, headers=None):
            return _FakeWmsResponse(wms_reply)

    return FakeClient


class _FakeWmsResponse:
    status_code = 200
    headers = {"content-type": "image/png"}

    def __init__(self, content):
        self.content = content


@pytest.fixture
def lm_credentials(monkeypatch):
    monkeypatch.setattr(
        lm_config,
        "LANTMATERIET_CONFIG",
        replace(lm_config.LANTMATERIET_CONFIG, username="u", password="p"),
    )


@pytest.fixture
def stac_tiles(monkeypatch, lm_credentials):
    """Point the real merge at local GeoTIFFs instead of the catalogue."""
    paths: list[str] = []

    def merge_local(hrefs, **kwargs):
        return REAL_MERGE(list(paths), **kwargs)

    monkeypatch.setattr(stac.httpx, "AsyncClient", _fake_search_client())
    monkeypatch.setattr(stac, "_cog_merge_rgb", merge_local)
    return paths


class _Base:
    """Fake fill source: records calls, returns the quadrant marker."""

    def __init__(self, data="marker"):
        self.calls = []
        self.data = data

    async def __call__(self, bbox, width, height):
        self.calls.append((bbox, width, height))
        if self.data == "marker":
            return _quadrant_png(width, height)
        return self.data


def _decode(png):
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def _px(img, fx, fy):
    h, w, _ = img.shape
    return tuple(int(v) for v in img[int(fy * (h - 1)), int(fx * (w - 1))])


def _black(img):
    return int((img == 0).all(axis=-1).sum())


def _close(px, want, tol=3):
    return all(abs(a - b) <= tol for a, b in zip(px, want))


# --------------------------------------------------------------------------
# Presence first: the fixture really has the hole, and without a base it is
# still rejected exactly as before.
# --------------------------------------------------------------------------


class TestTheHoleIsReal:
    def test_the_merged_mosaic_has_a_quarter_missing(self, tmp_path):
        tile = _write_stac_tile(tmp_path / "t.tif", 0.75)
        merged, _ = REAL_MERGE(
            [tile], epsg3006_bounds=_envelope(), target_width=OUT,
            target_height=OUT, allow_fillable_holes=True,
        )
        assert merged is not None
        assert stac.nodata_fraction(merged) == pytest.approx(0.25, abs=0.03)

    def test_without_opt_in_the_merge_still_rejects_it(self, tmp_path):
        tile = _write_stac_tile(tmp_path / "t.tif", 0.75)
        merged, _ = REAL_MERGE(
            [tile], epsg3006_bounds=_envelope(), target_width=OUT,
            target_height=OUT,
        )
        assert merged is None

    @pytest.mark.asyncio
    async def test_without_a_fill_source_the_map_falls_back(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.75))
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT) is None


# --------------------------------------------------------------------------
# The fill
# --------------------------------------------------------------------------


class TestFillFromBase:
    @pytest.mark.asyncio
    async def test_the_gap_is_filled_and_the_imagery_kept(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.75))
        base = _Base()
        png = await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, fill_source=base)

        assert png is not None, "a 75%-covered mosaic must be kept"
        assert len(base.calls) == 1
        img = _decode(png)
        assert img.shape == (OUT, OUT, 3)
        assert _black(img) == 0, "pure-black pixels shipped"

        # West: the STAC imagery, untouched — including its zero red band.
        assert _close(_px(img, 0.2, 0.1), WATER)
        assert _close(_px(img, 0.2, 0.9), WATER)
        # East: the base, the right way up — north-east green, south-east
        # yellow. A flipped or mirrored base gives other colours here.
        assert _close(_px(img, 0.97, 0.1), NE, tol=20)
        assert _close(_px(img, 0.97, 0.9), SE, tol=20)

    @pytest.mark.asyncio
    async def test_the_base_is_asked_for_the_whole_mosaic_at_a_capped_size(
        self, stac_tiles, tmp_path
    ):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.75))
        base = _Base()
        await stac.fetch_stac_orthophoto(BBOX, 8000, 8000, fill_source=base)
        (w, s, e, n), bw, bh = base.calls[0]
        assert w <= BBOX[0] and s <= BBOX[1] and e >= BBOX[2] and n >= BBOX[3]
        assert max(bw, bh) == stac.FILL_BASE_MAX_DIM

    def test_fetch_dims_keep_the_aspect_and_never_upscale(self):
        assert stac._base_fetch_dims(8192, 4096) == (2048, 1024)
        assert stac._base_fetch_dims(300, 200) == (300, 200)


# --------------------------------------------------------------------------
# Controls: when the fill must not happen
# --------------------------------------------------------------------------


class TestWhenNotToFill:
    @pytest.mark.asyncio
    async def test_a_full_mosaic_never_calls_the_base(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 1.2))
        base = _Base()
        png = await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, fill_source=base)
        assert png is not None
        assert base.calls == []
        img = _decode(png)
        assert _black(img) == 0
        assert _close(_px(img, 0.97, 0.5), WATER)

    @pytest.mark.asyncio
    async def test_below_the_coverage_floor_it_falls_back(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.3))
        base = _Base()
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, fill_source=base) is None
        assert base.calls == []

    @pytest.mark.asyncio
    async def test_a_failed_tile_is_not_papered_over(self, stac_tiles, tmp_path):
        """A tile that failed leaves a hole on land: that must still reject
        the mosaic, not become a 10 m patch."""
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.75))
        stac_tiles.append(str(tmp_path / "missing.tif"))
        base = _Base()
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, fill_source=base) is None
        assert base.calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("truncated", [False, True], ids=["control", "read-fails"])
    async def test_a_tile_that_fails_to_read_is_not_papered_over(
        self, stac_tiles, tmp_path, monkeypatch, truncated
    ):
        """Same, for a tile that opens but whose pixels fail to download
        (a GeoTIFF cut off after its header). The control is the same tile
        intact: it covers the east, so the map ships without a fill."""
        import os

        monkeypatch.setattr(stac, "_serial_retry_attempts", lambda: 1)
        stac_tiles.append(_write_stac_tile(tmp_path / "w.tif", 0.75))
        east = _write_stac_tile(tmp_path / "e.tif", None, east_from=0.7)
        if truncated:
            size = os.path.getsize(east)
            with open(east, "r+b") as f:
                f.truncate(size // 4)
        stac_tiles.append(east)
        base = _Base()
        png = await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, fill_source=base)
        assert (png is None) is truncated
        assert base.calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply", [None, b"not an image"], ids=["none", "garbage"])
    async def test_no_usable_base_falls_back(self, stac_tiles, tmp_path, reply):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.75))
        base = _Base(data=reply)
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, fill_source=base) is None
        assert len(base.calls) == 1


# --------------------------------------------------------------------------
# Through the dispatcher
# --------------------------------------------------------------------------


def _transparent_png():
    buf = io.BytesIO()
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class TestDispatcher:
    async def _run(self, monkeypatch, stac_tiles, tmp_path, wms_reply):
        from services import satellite_service

        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.75))
        sentinel_calls = []

        async def sentinel(bbox, w, h):
            sentinel_calls.append((bbox, w, h))
            return _quadrant_png(w, h)

        monkeypatch.setattr(satellite_service, "fetch_sentinel2_cloudless", sentinel)
        monkeypatch.setattr(
            orthophoto_service.httpx, "AsyncClient", _fake_search_client(wms_reply)
        )
        data, source = await satellite_service.fetch_satellite_imagery(
            BBOX, OUT, OUT, country_codes=["SE"]
        )
        return data, source, sentinel_calls

    @pytest.mark.asyncio
    async def test_jonkoping_ships_stac_with_the_lake_from_sentinel(
        self, monkeypatch, stac_tiles, tmp_path
    ):
        """WMS 2005 does not cover Jönköping (a transparent reply), so the
        lake is filled from Sentinel-2 and the map stays STAC Bild."""
        data, source, sentinel_calls = await self._run(
            monkeypatch, stac_tiles, tmp_path, _transparent_png()
        )
        assert source == (
            "Lantmäteriet STAC Bild (most recent orthophoto), "
            "gaps filled from Sentinel-2 Cloudless (EOX)"
        )
        assert len(sentinel_calls) == 1
        assert max(sentinel_calls[0][1:]) <= stac.FILL_BASE_MAX_DIM
        img = _decode(data)
        assert _black(img) == 0
        assert _close(_px(img, 0.2, 0.5), WATER)
        assert _close(_px(img, 0.97, 0.1), NE, tol=20)

    @pytest.mark.asyncio
    async def test_where_wms_2005_covers_it_is_the_base(
        self, monkeypatch, stac_tiles, tmp_path
    ):
        """Control: the WMS 2005 leg is live in this setup."""
        data, source, sentinel_calls = await self._run(
            monkeypatch, stac_tiles, tmp_path, _quadrant_png(64, 64)
        )
        assert source.endswith("gaps filled from Lantmäteriet Historical Orthophotos (2005)")
        assert sentinel_calls == []
        assert _black(_decode(data)) == 0


# --------------------------------------------------------------------------
# Only holes inside the box count
# --------------------------------------------------------------------------

# Tall and far west of SWEREF 99 TM's 15°E meridian, so the box is a visibly
# slanted trapezoid in EPSG:3006 and its envelope has corners ~300 m wide.
TALL_BOX = (11.30, 58.90, 11.32, 58.95)
TALL_OUT = 256  # ~22 m mosaic pixels, so the 4 px pad (~88 m) < the 150 m margin


def _write_tile_outside_box_empty(path, box, margin_m=150.0, inner_hole=False):
    """Imagery over the box's whole envelope, except pixels more than
    ``margin_m`` outside the box, which are nodata — the envelope corners a
    real catalogue may not reach. ``inner_hole`` also blanks a block inside
    the box."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    x_min, y_min, x_max, y_max = stac._wgs84_bbox_to_epsg3006_envelope(box)
    res, pad = 5.0, 50.0
    w = int(round((x_max - x_min + 2 * pad) / res))
    h = int(round((y_max - y_min + 2 * pad) / res))
    tf = from_origin(x_min - pad, y_max + pad, res, res)

    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xs = tf.c + cols * res
    ys = tf.f - rows * res
    lon, lat = transform("EPSG:3006", "EPSG:4326", xs.ravel(), ys.ravel())
    lon = np.asarray(lon).reshape(h, w)
    lat = np.asarray(lat).reshape(h, w)
    dlon = margin_m / (111_320 * np.cos(np.radians(lat)))
    dlat = margin_m / 110_540
    west, south, east, north = box
    outside = (
        (lon < west - dlon) | (lon > east + dlon)
        | (lat < south - dlat) | (lat > north + dlat)
    )

    data = np.zeros((4, h, w), dtype=np.uint8)
    for band, value in enumerate(WATER):
        data[band] = value
    data[3] = 99
    data[:, outside] = 0
    if inner_hole:
        data[:, h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20] = 0
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=4,
        dtype="uint8", crs="EPSG:3006", transform=tf,
    ) as ds:
        ds.write(data)
    return str(path), int(outside.sum())


class TestOnlyTheBoxCounts:
    def test_the_envelope_corners_really_are_empty(self, tmp_path):
        """Presence first: the mosaic has nodata, all of it outside the box."""
        tile, blanked = _write_tile_outside_box_empty(tmp_path / "t.tif", TALL_BOX)
        assert blanked > 0
        merged, tf = REAL_MERGE(
            [tile], epsg3006_bounds=stac._wgs84_bbox_to_epsg3006_envelope(TALL_BOX),
            target_width=TALL_OUT, target_height=TALL_OUT,
            allow_fillable_holes=True,
        )
        assert merged is not None
        assert stac.nodata_fraction(merged) > 0
        inside = stac.bbox_footprint(merged.shape[1:], tf, TALL_BOX)
        assert 0.5 < inside.mean() < 1.0
        # Without the box, this map would count as holed: over the old 0.5%
        # limit on its corners alone.
        assert stac.nodata_fraction(merged) > stac.MAX_NODATA_FRACTION
        assert stac.nodata_fraction(merged, inside) == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("inner_hole", [False, True], ids=["corners-only", "control-hole-in-box"])
    async def test_holes_outside_the_box_do_not_fetch_a_base(
        self, stac_tiles, tmp_path, inner_hole
    ):
        tile, _ = _write_tile_outside_box_empty(
            tmp_path / "t.tif", TALL_BOX, inner_hole=inner_hole
        )
        stac_tiles.append(tile)
        base = _Base()
        png = await stac.fetch_stac_orthophoto(
            TALL_BOX, TALL_OUT, TALL_OUT, fill_source=base
        )
        assert png is not None
        assert len(base.calls) == (1 if inner_hole else 0)
        img = _decode(png)
        assert _black(img) == 0
        assert _close(_px(img, 0.2, 0.2), WATER)

    @pytest.mark.asyncio
    async def test_holes_just_outside_the_box_still_count(self, stac_tiles, tmp_path):
        """Within the Lanczos reach of the edge (30 m, ~1.4 px here) a hole
        darkens the map's edge pixels, so it is filled."""
        tile, _ = _write_tile_outside_box_empty(
            tmp_path / "t.tif", TALL_BOX, margin_m=30.0
        )
        stac_tiles.append(tile)
        base = _Base()
        png = await stac.fetch_stac_orthophoto(
            TALL_BOX, TALL_OUT, TALL_OUT, fill_source=base
        )
        assert len(base.calls) == 1
        assert _black(_decode(png)) == 0


# --------------------------------------------------------------------------
# #298: a None says whether STAC Bild failed or has no imagery here
# --------------------------------------------------------------------------


def _empty_search_client():
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None, headers=None):
            return _FakeSearchResponse({"features": [], "links": []})

    return FakeClient


class TestOutcomeTellsFailureFromNoCoverage:
    """The dispatcher flags a fallback only when ``not_covered`` is absent."""

    @pytest.mark.asyncio
    async def test_too_little_catalogue_coverage_is_not_covered(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.3))
        outcome: dict = {}
        assert await stac.fetch_stac_orthophoto(
            BBOX, OUT, OUT, fill_source=_Base(), outcome=outcome
        ) is None
        assert outcome == {"not_covered": "partial catalogue coverage"}

    @pytest.mark.asyncio
    async def test_a_tile_that_failed_is_a_failure(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 0.3))
        stac_tiles.append(str(tmp_path / "missing.tif"))
        outcome: dict = {}
        assert await stac.fetch_stac_orthophoto(
            BBOX, OUT, OUT, fill_source=_Base(), outcome=outcome
        ) is None
        assert outcome == {}

    @pytest.mark.asyncio
    async def test_a_tile_that_fails_to_read_is_a_failure(
        self, stac_tiles, tmp_path, monkeypatch
    ):
        import os

        monkeypatch.setattr(stac, "_serial_retry_attempts", lambda: 1)
        stac_tiles.append(_write_stac_tile(tmp_path / "w.tif", 0.75))
        east = _write_stac_tile(tmp_path / "e.tif", None, east_from=0.7)
        with open(east, "r+b") as f:
            f.truncate(os.path.getsize(east) // 4)
        stac_tiles.append(east)
        outcome: dict = {}
        assert await stac.fetch_stac_orthophoto(
            BBOX, OUT, OUT, fill_source=_Base(), outcome=outcome
        ) is None
        assert outcome == {}

    @pytest.mark.asyncio
    async def test_no_tiles_in_the_catalogue_is_not_covered(
        self, lm_credentials, monkeypatch
    ):
        monkeypatch.setattr(stac.httpx, "AsyncClient", _empty_search_client())
        outcome: dict = {}
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, outcome=outcome) is None
        assert outcome == {"not_covered": "no tiles"}

    @pytest.mark.asyncio
    async def test_a_failed_search_is_a_failure(self, lm_credentials, monkeypatch):
        class Down:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                raise RuntimeError("connection refused")

            async def __aexit__(self, *exc):
                return False

        monkeypatch.setattr(stac.httpx, "AsyncClient", Down)
        outcome: dict = {}
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, outcome=outcome) is None
        assert outcome == {}

    @pytest.mark.asyncio
    async def test_a_served_mosaic_records_nothing(self, stac_tiles, tmp_path):
        stac_tiles.append(_write_stac_tile(tmp_path / "t.tif", 1.2))
        outcome: dict = {}
        assert await stac.fetch_stac_orthophoto(BBOX, OUT, OUT, outcome=outcome)
        assert outcome == {}
