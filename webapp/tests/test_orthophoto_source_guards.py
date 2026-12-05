"""
Guards on the Swedish orthophoto chain: STAC Bild → WMS 2005 → Sentinel-2.

Both defects reproduce on one map — the south tip of Vättern, Jönköping,
polygon [[14.0910,57.7928],[14.2262,57.7928],[14.2262,57.8655],
[14.0910,57.8655]] — run on v1.21.1 on 2026-12-05. The job "completed" with
``errors: []`` and shipped a satellite_map.png that was 100% pure black.

1. STAC Bild counted unusable tiles as coverage. The search returned 201
   items; ``properties.spektraltyp`` is one of rgbi / rgb / cir / pan. The
   coverage pass picked 16 "to cover 100%", but 4 were ``pan`` (1-band
   panchromatic, se1g/07e/sv) which the merge skips, so the mosaic came out
   25.1% nodata, and 2 were ``cir`` (colour-infrared: three bands tagged
   R/G/B in the header, but NIR/R/G — red vegetation), which the band check
   lets through. The log then blamed "the catalogue has no imagery".
2. The WMS 2005 colour layer does not cover that area, but still answered
   200 image/png: 4096x4096 RGBA, alpha 0 everywhere, 65 KB. The service
   returned it, the dispatcher shipped it, and only the end-of-run raster
   contract noticed.
"""

from __future__ import annotations

import io
import logging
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

BBOX = (0.0, 0.0, 2.0, 1.0)


def _item(x0, y0, x1, y1, when, kind, name):
    props = {"datetime": when}
    if kind is not None:
        props["spektraltyp"] = kind
    return {
        "id": name,
        "bbox": [x0, y0, x1, y1],
        "properties": props,
        "assets": {"data": {"href": f"https://dl.invalid/{name}.tif"}},
    }


def _catalogue():
    """The Jönköping shape, newest first. The newest epoch covers the north
    half; the south half is covered first by 2003 panchromatic tiles and a
    2013 colour-infrared tile, and only then by a 2013 true-colour twin."""
    return [
        _item(0, 0.5, 2, 1, "2025-06-13T07:17:10Z", "rgbi", "north_rgbi_2025"),
        _item(0, 0, 1, 0.5, "2013-05-01T08:21:02Z", "cir", "sw_cir_2013"),
        _item(0, 0, 1, 0.5, "2013-05-01T08:21:02Z", "rgb", "sw_rgb_2013"),
        _item(1, 0, 2, 0.5, "2003-01-01T00:00:00Z", "pan", "se_pan_2003"),
        _item(1, 0, 2, 0.5, "1997-01-01T00:00:00Z", "pan", "se_pan_1997"),
        _item(1, 0, 2, 0.5, "1975-05-06T11:00:00Z", "rgb", "se_rgb_1975"),
    ]


def _names(items):
    return [i["id"] for i in items]


# --------------------------------------------------------------------------
# 1. Tile selection
# --------------------------------------------------------------------------


class TestTrueColourFilter:
    def test_the_fixture_reproduces_the_defect_without_the_filter(self):
        """Presence first: unfiltered, selection does pick the unusable
        tiles and claims full coverage — or the tests below prove nothing."""
        kept, covered = stac.select_covering_items(_catalogue(), BBOX)
        assert "se_pan_2003" in _names(kept)
        assert "sw_cir_2013" in _names(kept)
        assert covered == pytest.approx(1.0)

    def test_only_true_colour_items_survive_the_filter(self):
        kept, excluded = stac.filter_true_colour_items(_catalogue())
        assert _names(kept) == [
            "north_rgbi_2025", "sw_rgb_2013", "se_rgb_1975",
        ]
        assert excluded == {"cir": 1, "pan": 2}

    def test_older_true_colour_tiles_fill_the_gap(self):
        usable, _ = stac.filter_true_colour_items(_catalogue())
        kept, covered = stac.select_covering_items(usable, BBOX)
        assert _names(kept) == [
            "north_rgbi_2025", "sw_rgb_2013", "se_rgb_1975",
        ]
        assert covered == pytest.approx(1.0)

    def test_an_item_without_spektraltyp_is_kept(self):
        """Unknown is not unusable: the band check at open time is the
        backstop for those."""
        item = _item(0, 0, 1, 1, "2020", None, "unknown")
        kept, excluded = stac.filter_true_colour_items([item])
        assert kept == [item]
        assert excluded == {}

    def test_spektraltyp_is_matched_case_insensitively(self):
        items = [
            _item(0, 0, 1, 1, "2020", "RGBI", "a"),
            _item(0, 0, 1, 1, "2020", "PAN", "b"),
        ]
        kept, excluded = stac.filter_true_colour_items(items)
        assert _names(kept) == ["a"]
        assert excluded == {"pan": 1}

    def test_exclusions_are_described_by_kind(self):
        text = stac.describe_excluded({"pan": 4, "cir": 2})
        assert text == "2 colour-infrared, 4 panchromatic (1-band)"


class _FakeSearchResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _fake_search_client(features):
    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None, headers=None):
            return _FakeSearchResponse({"features": features, "links": []})

    return FakeClient


@pytest.fixture
def lm_credentials(monkeypatch):
    monkeypatch.setattr(
        lm_config,
        "LANTMATERIET_CONFIG",
        replace(lm_config.LANTMATERIET_CONFIG, username="u", password="p"),
    )


class TestFetchStacOrthophotoWiring:
    """Through the real entry point, so dropping the filter call fails."""

    async def _run(self, monkeypatch, features):
        captured = {}

        def fake_merge(hrefs, **kwargs):
            captured["hrefs"] = list(hrefs)
            captured["catalogue_gap"] = kwargs.get("catalogue_gap")
            return None, None

        monkeypatch.setattr(stac.httpx, "AsyncClient", _fake_search_client(features))
        monkeypatch.setattr(stac, "_cog_merge_rgb", fake_merge)
        result = await stac.fetch_stac_orthophoto(BBOX, 64, 32)
        assert result is None  # the fake merge returns nothing
        assert "hrefs" in captured, "the merge was never reached"
        return captured

    @pytest.mark.asyncio
    async def test_only_true_colour_tiles_reach_the_merge(
        self, monkeypatch, lm_credentials
    ):
        captured = await self._run(monkeypatch, _catalogue())
        hrefs = " ".join(captured["hrefs"])
        assert "north_rgbi_2025" in hrefs
        assert "sw_rgb_2013" in hrefs
        assert "se_rgb_1975" in hrefs
        assert "pan" not in hrefs
        assert "cir" not in hrefs
        assert captured["catalogue_gap"] is None

    @pytest.mark.asyncio
    async def test_a_gap_only_unusable_tiles_cover_is_named(
        self, monkeypatch, lm_credentials, caplog
    ):
        """The real Jönköping outcome: no true-colour tile covers the south
        east, only panchromatic ones. The reason must say so."""
        features = [
            f for f in _catalogue() if f["id"] != "se_rgb_1975"
        ]
        with caplog.at_level(logging.INFO, logger=stac.logger.name):
            captured = await self._run(monkeypatch, features)
        gap = captured["catalogue_gap"]
        assert gap is not None
        assert "true-colour imagery for only 75.0%" in gap
        assert "2 panchromatic (1-band)" in gap
        assert "1 colour-infrared" in gap
        assert "panchromatic" in caplog.text


class TestNodataGateNamesSkippedTiles:
    """The merge's own error must say when tiles were skipped as 1-band."""

    def _write(self, path, x_min, count, fill):
        import rasterio
        from rasterio.transform import from_origin

        with rasterio.open(
            path, "w", driver="GTiff", height=64, width=64, count=count,
            dtype="uint8", crs="EPSG:3006",
            transform=from_origin(x_min, 6_400_128, 2.0, 2.0),
        ) as ds:
            ds.write(np.full((count, 64, 64), fill, dtype=np.uint8))

    def test_a_hole_left_by_a_skipped_1_band_tile_is_attributed(
        self, tmp_path, caplog
    ):
        rgb = tmp_path / "rgb.tif"
        pan = tmp_path / "pan.tif"
        self._write(rgb, 500_000, 4, 120)
        self._write(pan, 500_128, 1, 120)

        with caplog.at_level(logging.INFO, logger=stac.logger.name):
            merged, _ = stac._cog_merge_rgb(
                [str(rgb), str(pan)],
                epsg3006_bounds=(500_000, 6_400_000, 500_256, 6_400_128),
                target_width=128,
                target_height=64,
                catalogue_gap="the catalogue has true-colour imagery for only 50.0%",
            )
        assert merged is None, "a half-empty mosaic must be rejected"
        errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
        assert errors, "the nodata gate logged nothing"
        msg = errors[-1]
        assert "1 tile(s) skipped as <3-band" in msg
        assert "true-colour imagery for only 50.0%" in msg
        assert "the catalogue has no imagery" not in msg


# --------------------------------------------------------------------------
# 2. WMS 2005 fallback
# --------------------------------------------------------------------------


def _png(mode, size, fill):
    buf = io.BytesIO()
    Image.new(mode, size, fill).save(buf, format="PNG")
    return buf.getvalue()


def _textured_png(size=(64, 64)):
    rng = np.random.default_rng(0)
    arr = rng.integers(20, 230, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


TRANSPARENT = _png("RGBA", (64, 64), (0, 0, 0, 0))   # the real 2005 reply
BLACK = _png("RGB", (64, 64), (0, 0, 0))
GOOD = _textured_png()


class TestBlankFraction:
    def test_a_real_image_is_not_blank(self):
        """Control: the guard must not reject actual imagery."""
        assert _blank(GOOD) == 0.0

    def test_a_fully_transparent_image_is_blank(self):
        assert _blank(TRANSPARENT) == 1.0

    def test_a_transparent_image_with_colour_values_is_still_blank(self):
        """Alpha decides: RGB data under alpha 0 never reaches the user."""
        assert _blank(_png("RGBA", (8, 8), (90, 120, 60, 0))) == 1.0

    def test_an_opaque_black_image_is_blank(self):
        assert _blank(BLACK) == 1.0

    def test_a_partial_hole_is_measured(self):
        arr = np.full((100, 100, 4), 128, dtype=np.uint8)
        arr[:, :10, 3] = 0  # 10% transparent strip
        buf = io.BytesIO()
        Image.fromarray(arr, "RGBA").save(buf, format="PNG")
        assert _blank(buf.getvalue()) == pytest.approx(0.10)

    def test_undecodable_bytes_count_as_blank(self):
        assert _blank(b"PNG") == 1.0


def _blank(data):
    return orthophoto_service.blank_fraction(data)


def _fake_wms_client(content, calls=None):
    class FakeResponse:
        status_code = 200
        headers = {"content-type": "image/png"}

    FakeResponse.content = content

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, params=None, headers=None):
            if calls is not None:
                calls.append(url)
            return FakeResponse()

    return FakeClient


class TestWmsRejectsBlankImages:
    @pytest.mark.asyncio
    async def test_a_real_image_is_returned(self, monkeypatch, lm_credentials):
        """Control first."""
        monkeypatch.setattr(orthophoto_service.httpx, "AsyncClient", _fake_wms_client(GOOD))
        result = await orthophoto_service.fetch_historical_orthophoto(BBOX, 64, 64)
        assert result == GOOD

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blank", [TRANSPARENT, BLACK], ids=["transparent", "black"])
    async def test_a_blank_image_is_not_returned(
        self, monkeypatch, lm_credentials, blank
    ):
        monkeypatch.setattr(orthophoto_service.httpx, "AsyncClient", _fake_wms_client(blank))
        result = await orthophoto_service.fetch_historical_orthophoto(BBOX, 64, 64)
        assert result is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "hole_px, accepted",
        [(40, True), (300, False)],  # 0.4% vs 3% of a 100x100 image
        ids=["0.4%-hole-kept", "3%-hole-rejected"],
    )
    async def test_the_limit_is_the_raster_contracts(
        self, monkeypatch, lm_credentials, hole_px, accepted
    ):
        """A partial hole is a hole: the limit is 0.5%, not "mostly empty"."""
        arr = np.full((100, 100, 4), 128, dtype=np.uint8)
        arr.reshape(-1, 4)[:hole_px, 3] = 0
        buf = io.BytesIO()
        Image.fromarray(arr, "RGBA").save(buf, format="PNG")
        png = buf.getvalue()
        monkeypatch.setattr(orthophoto_service.httpx, "AsyncClient", _fake_wms_client(png))
        result = await orthophoto_service.fetch_historical_orthophoto(BBOX, 64, 64)
        assert (result == png) if accepted else (result is None)


class TestDispatcherFallsThrough:
    """A blank WMS image must hand over to Sentinel-2, not ship."""

    async def _dispatch(self, monkeypatch, wms_content):
        from services import satellite_service

        async def no_stac(*args, **kwargs):
            return None

        async def sentinel(*args, **kwargs):
            return b"S2"

        monkeypatch.setattr(stac, "fetch_stac_orthophoto", no_stac)
        monkeypatch.setattr(
            orthophoto_service.httpx, "AsyncClient", _fake_wms_client(wms_content)
        )
        monkeypatch.setattr(satellite_service, "fetch_sentinel2_cloudless", sentinel)
        return await satellite_service.fetch_satellite_imagery(
            BBOX, 64, 64, country_codes=["SE"]
        )

    @pytest.mark.asyncio
    async def test_a_real_wms_image_is_used(self, monkeypatch, lm_credentials):
        """Control: the WMS path is live in this setup."""
        data, source = await self._dispatch(monkeypatch, GOOD)
        assert data == GOOD
        assert source == "Lantmäteriet Historical Orthophotos (2005)"

    @pytest.mark.asyncio
    async def test_a_blank_wms_image_falls_through_to_sentinel(
        self, monkeypatch, lm_credentials
    ):
        data, source = await self._dispatch(monkeypatch, TRANSPARENT)
        assert data == b"S2"
        assert source == "Sentinel-2 Cloudless (EOX)"
