"""
#298: the two fallbacks the degraded-run warning (#295) could not see.

1. Lantmäteriet Hydrografi / Marktäcke -> OSM. Both services returned ``None``
   for "this area has no water" *and* for "every request failed", so a flag
   would have fired on clean runs. The OGC client already told the two apart
   per collection (``[]`` vs ``None``); the aggregates threw that away. They
   now raise ``LantmaterietUnavailable`` (fixed text) on failure, return
   ``None`` only for a genuinely empty area, and flag the job themselves.
2. The orthophoto: STAC Bild -> WMS 2005 -> Sentinel-2 fell back with only an
   Activity Log line. A STAC Bild *failure* now flags the job; STAC Bild
   having no imagery for the area, and every non-Swedish map (Sentinel-2 is
   the normal source there), stay clean.

The real aggregates and the real dispatcher run with only the network
replaced. Each flagged case first asserts that its fixture really failed, and
sits next to the clean case that differs from it in nothing but the failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import services.lantmateriet.hydrografi_service as hydro  # noqa: E402
import services.lantmateriet.marktacke_service as markt  # noqa: E402
import services.lantmateriet.stac_orthophoto_service as stac  # noqa: E402
from services import osm_service, satellite_service  # noqa: E402
from services.degraded_run import entry  # noqa: E402
from services.lantmateriet.ogc_features_client import (  # noqa: E402
    LantmaterietUnavailable,
    PartialFetch,
)
from services.map_generator import MapGenerationJob  # noqa: E402

BBOX = (15.0, 58.0, 15.01, 58.01)
BBOX_DICT = {"west": 15.0, "south": 58.0, "east": 15.01, "north": 58.01}

LAKE = {
    "type": "Feature",
    "geometry": {
        "type": "Polygon",
        "coordinates": [[[15.002, 58.002], [15.004, 58.002], [15.004, 58.004], [15.002, 58.002]]],
    },
    "properties": {"localType": "lake"},
}
FOREST = {
    "type": "Feature",
    "geometry": LAKE["geometry"],
    "properties": {"objekttypnr": 2645},
}

WATER_COLLECTIONS = ("StandingWater", "WatercourseLine", "WatercoursePolygon", "Wetland")
LAND_COLLECTIONS = ("markytor", "sankmarksytor")


def _job(features=None) -> MapGenerationJob:
    options = {"features": features} if features is not None else {}
    return MapGenerationJob("lm-ortho-test", [], options, "session")


def _keys(job) -> set:
    return {d["key"] for d in job.degradations}


@pytest.fixture
def ogc(monkeypatch):
    """Replace the OGC client: ``answers[collection]`` is what it returns.

    ``[]`` = the collection has nothing here, ``None`` = it failed, a
    ``PartialFetch`` = a later page failed, an exception is raised.
    """
    answers: dict = {}

    async def fake_fetch(base_url, collection, bbox_wgs84, job=None, **kwargs):
        answer = answers[collection]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(hydro, "fetch_ogc_collection", fake_fetch)
    monkeypatch.setattr(markt, "fetch_ogc_collection", fake_fetch)
    return answers


def _water(answers, **override):
    answers.update({c: [] for c in WATER_COLLECTIONS})
    answers.update(override)


def _land(answers, **override):
    answers.update({c: [] for c in LAND_COLLECTIONS})
    answers.update(override)


# ---------------------------------------------------------------------------
# Hydrografi
# ---------------------------------------------------------------------------


class TestHydrografi:
    @pytest.mark.asyncio
    async def test_an_area_with_no_water_is_clean(self, ogc):
        _water(ogc)
        job = _job()

        assert await hydro.fetch_lantmateriet_water(BBOX, job) is None
        assert job.degradations == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure", [None, RuntimeError("https://api.example/?key=secret")],
        ids=["returned-none", "raised"],
    )
    async def test_every_request_failing_raises_and_is_flagged(self, ogc, failure):
        _water(ogc, **{c: failure for c in WATER_COLLECTIONS})
        job = _job()

        with pytest.raises(LantmaterietUnavailable) as caught:
            await hydro.fetch_lantmateriet_water(BBOX, job)

        assert _keys(job) == {"water_lm_unavailable"}
        # The caller logs str(exc): never the request error, which can carry keys.
        assert "secret" not in str(caught.value)
        assert "secret" not in str(job.degradations)

    @pytest.mark.asyncio
    async def test_one_failure_and_the_rest_empty_is_a_failure_not_an_empty_area(self, ogc):
        _water(ogc, StandingWater=None)
        job = _job()

        with pytest.raises(LantmaterietUnavailable):
            await hydro.fetch_lantmateriet_water(BBOX, job)
        assert _keys(job) == {"water_lm_unavailable"}

    @pytest.mark.asyncio
    async def test_a_partial_answer_keeps_the_data_and_is_flagged(self, ogc):
        _water(ogc, StandingWater=[LAKE], Wetland=None)
        job = _job()

        result = await hydro.fetch_lantmateriet_water(BBOX, job)

        assert len(result["features"]) == 1, "the lake that arrived is kept"
        assert _keys(job) == {"water_lm_partial"}

    @pytest.mark.asyncio
    async def test_a_page_that_failed_mid_collection_is_flagged(self, ogc):
        _water(ogc, StandingWater=PartialFetch([LAKE]))
        job = _job()

        result = await hydro.fetch_lantmateriet_water(BBOX, job)

        assert len(result["features"]) == 1
        assert _keys(job) == {"water_lm_partial"}

    @pytest.mark.asyncio
    async def test_a_whole_answer_is_clean(self, ogc):
        _water(ogc, StandingWater=[LAKE])
        job = _job()

        result = await hydro.fetch_lantmateriet_water(BBOX, job)

        assert len(result["features"]) == 1
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_unticked_water_is_not_flagged(self, ogc):
        _water(ogc, **{c: None for c in WATER_COLLECTIONS})
        job = _job({"water": False})

        with pytest.raises(LantmaterietUnavailable):
            await hydro.fetch_lantmateriet_water(BBOX, job)
        assert job.degradations == []


# ---------------------------------------------------------------------------
# Marktäcke
# ---------------------------------------------------------------------------


class TestMarktacke:
    @pytest.mark.asyncio
    async def test_an_area_with_no_land_cover_is_clean(self, ogc):
        _land(ogc)
        job = _job()

        assert await markt.fetch_lantmateriet_land_cover(BBOX, job) is None
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_every_request_failing_raises_and_is_flagged(self, ogc):
        _land(ogc, markytor=None, sankmarksytor=RuntimeError("boom"))
        job = _job()

        with pytest.raises(LantmaterietUnavailable):
            await markt.fetch_lantmateriet_land_cover(BBOX, job)
        assert _keys(job) == {"land_cover_lm_unavailable"}

    @pytest.mark.asyncio
    async def test_a_partial_answer_keeps_the_data_and_is_flagged(self, ogc):
        _land(ogc, markytor=PartialFetch([FOREST]))
        job = _job()

        result = await markt.fetch_lantmateriet_land_cover(BBOX, job)

        assert len(result["forests"]["features"]) == 1
        assert _keys(job) == {"land_cover_lm_partial"}

    @pytest.mark.asyncio
    async def test_a_whole_answer_is_clean(self, ogc):
        _land(ogc, markytor=[FOREST])
        job = _job()

        result = await markt.fetch_lantmateriet_land_cover(BBOX, job)

        assert len(result["forests"]["features"]) == 1
        assert job.degradations == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "toggles, flagged",
        [
            ({"forests": False, "surface_masks": False}, False),
            ({"forests": True, "surface_masks": False}, True),
            ({"forests": False, "surface_masks": True}, True),
        ],
        ids=["neither-ticked", "forests-ticked", "masks-ticked"],
    )
    async def test_flagged_only_if_forests_or_land_use_is_used(self, ogc, toggles, flagged):
        _land(ogc, markytor=None, sankmarksytor=None)
        job = _job(toggles)

        with pytest.raises(LantmaterietUnavailable):
            await markt.fetch_lantmateriet_land_cover(BBOX, job)
        assert (_keys(job) == {"land_cover_lm_unavailable"}) is flagged


# ---------------------------------------------------------------------------
# Through the Swedish feature path: the flag reaches the job, OSM still serves
# ---------------------------------------------------------------------------


@pytest.fixture
def overpass(monkeypatch):
    async def fake_probe(job=None, country=None):
        return []

    async def fake_query(query, max_retries=2, job=None, endpoints=None,
                         http_timeout=0, query_type="features"):
        return {"elements": []}  # Overpass answers: nothing here

    monkeypatch.setattr(osm_service, "probe_overpass_mirrors", fake_probe)
    monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)

    # Lantmäteriet Byggnader (#397): an empty area, so it raises no flag here.
    import services.lantmateriet.byggnader_service as byggnader

    async def no_buildings(bbox, job=None):
        return {"type": "FeatureCollection", "features": [], "lm_unknown_purposes": {}}

    monkeypatch.setattr(byggnader, "fetch_lm_buildings", no_buildings)


class TestSwedishPath:
    @pytest.mark.asyncio
    async def test_failed_lantmateriet_is_flagged_and_falls_back_to_osm(
        self, ogc, overpass, tmp_path
    ):
        from services.map_generator import _fetch_features_sweden

        _water(ogc, **{c: None for c in WATER_COLLECTIONS})
        _land(ogc, markytor=None, sankmarksytor=None)
        job = _job()

        await _fetch_features_sweden(BBOX_DICT, tmp_path, job)

        assert _keys(job) == {"water_lm_unavailable", "land_cover_lm_unavailable"}
        assert "Lantmäteriet Hydrografi unavailable" in job.feature_sources["water"]
        assert "Lantmäteriet Marktäcke unavailable" in job.feature_sources["forests"]
        logs = " ".join(entry["message"] for entry in job.logs)
        assert "every Hydrografi request failed" in logs

    @pytest.mark.asyncio
    async def test_an_empty_swedish_area_is_clean(self, ogc, overpass, tmp_path):
        from services.map_generator import _fetch_features_sweden

        _water(ogc)
        _land(ogc)
        job = _job()

        await _fetch_features_sweden(BBOX_DICT, tmp_path, job)

        assert job.degradations == []


# ---------------------------------------------------------------------------
# The orthophoto
# ---------------------------------------------------------------------------


@pytest.fixture
def imagery(monkeypatch):
    """STAC Bild, WMS 2005 and Sentinel-2 replaced; ``state`` decides each."""
    from dataclasses import replace

    from config import lantmateriet as lm_config
    from services.lantmateriet import orthophoto_service

    monkeypatch.setattr(
        lm_config, "LANTMATERIET_CONFIG",
        replace(lm_config.LANTMATERIET_CONFIG, username="u", password="p"),
    )
    state = {"stac": "failed", "wms": None, "s2": b"S2"}

    async def fake_stac(bbox, width, height, job=None, fill_source=None, outcome=None):
        mode = state["stac"]
        if mode == "ok":
            return b"STAC"
        if mode == "raises":
            raise RuntimeError("https://api.example/?key=secret")
        if mode == "not_covered":
            outcome["not_covered"] = "no tiles"
        return None  # "failed": a None with no reason recorded

    async def fake_wms(bbox, width, height):
        return state["wms"]

    async def fake_s2(bbox, width, height):
        return state["s2"]

    monkeypatch.setattr(stac, "fetch_stac_orthophoto", fake_stac)
    monkeypatch.setattr(orthophoto_service, "fetch_historical_orthophoto", fake_wms)
    monkeypatch.setattr(satellite_service, "fetch_sentinel2_cloudless", fake_s2)
    return state


async def _dispatch(job, countries=("SE",)):
    return await satellite_service.fetch_satellite_imagery(
        BBOX, 64, 64, country_codes=list(countries), job=job
    )


class TestOrthophotoFallback:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["failed", "raises"])
    async def test_stac_failure_then_sentinel_is_flagged(self, imagery, mode):
        imagery["stac"] = mode
        job = _job()

        data, source = await _dispatch(job)

        assert data == b"S2" and source == "Sentinel-2 Cloudless (EOX)"
        assert job.degradations == [
            entry("satellite_fallback", source="Sentinel-2 Cloudless (EOX)")
        ]
        assert "secret" not in str(job.degradations)

    @pytest.mark.asyncio
    async def test_stac_failure_then_wms_2005_is_flagged(self, imagery):
        imagery["wms"] = b"WMS"
        job = _job()

        data, source = await _dispatch(job)

        assert data == b"WMS"
        assert job.degradations == [
            entry("satellite_fallback", source="Lantmäteriet Historical Orthophotos (2005)")
        ]

    @pytest.mark.asyncio
    async def test_stac_with_no_imagery_here_is_clean(self, imagery):
        imagery["stac"] = "not_covered"
        job = _job()

        data, _ = await _dispatch(job)

        assert data == b"S2", "it fell back the same way as the failed case"
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_stac_success_is_clean(self, imagery):
        imagery["stac"] = "ok"
        job = _job()

        data, _ = await _dispatch(job)

        assert data == b"STAC"
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_sentinel_is_the_normal_source_outside_sweden(self, imagery):
        """The STAC fake would fail if asked; outside Sweden it never is."""
        job = _job()

        data, source = await _dispatch(job, countries=("DE",))

        assert data == b"S2" and source == "Sentinel-2 Cloudless (EOX)"
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_no_image_at_all_is_not_this_flag(self, imagery):
        imagery["s2"] = None
        job = _job()

        data, _ = await _dispatch(job)

        assert data is None
        assert job.degradations == []


# ---------------------------------------------------------------------------
# The OGC client: a page that fails after others arrived is visible
# ---------------------------------------------------------------------------


class TestOgcClient:
    def _pages(self, monkeypatch, replies):
        from services.lantmateriet import ogc_features_client as ogc_client

        class Page:
            def __init__(self, features):
                self._features = features

            def json(self):
                return {"features": self._features, "numberReturned": len(self._features)}

        queue = list(replies)

        async def fake_request(client, url, headers, params, collection):
            reply = queue.pop(0)
            return None if reply is None else Page(reply)

        monkeypatch.setattr(ogc_client, "_request_with_retry", fake_request)
        monkeypatch.setattr(
            ogc_client, "get_authenticated_headers", lambda: {"Authorization": "Basic x"}
        )
        monkeypatch.setattr(ogc_client, "PAGE_DELAY", 0)
        return ogc_client

    @pytest.mark.asyncio
    async def test_a_later_page_failing_returns_a_partial_fetch(self, monkeypatch):
        client = self._pages(monkeypatch, [[LAKE], None])
        result = await client.fetch_ogc_collection("https://x", "StandingWater", BBOX, page_size=1)
        assert result == [LAKE]
        assert isinstance(result, PartialFetch)

    @pytest.mark.asyncio
    async def test_a_whole_collection_is_a_plain_list(self, monkeypatch):
        client = self._pages(monkeypatch, [[LAKE], []])
        result = await client.fetch_ogc_collection("https://x", "StandingWater", BBOX, page_size=1)
        assert result == [LAKE]
        assert not isinstance(result, PartialFetch)

    @pytest.mark.asyncio
    async def test_empty_and_failed_stay_distinct(self, monkeypatch):
        client = self._pages(monkeypatch, [[]])
        assert await client.fetch_ogc_collection("https://x", "Wetland", BBOX) == []
        client = self._pages(monkeypatch, [None])
        assert await client.fetch_ogc_collection("https://x", "Wetland", BBOX) is None
