"""
A degraded run must be visible (planned from #279 and #281).

A job whose configured source failed and fell back used to look exactly like a
clean success: "Generation Complete", a green log line, and a SETUP_GUIDE that
said "No roads were found in the selected area" after every Overpass mirror had
failed. These tests drive the real fetch code with the network replaced, and
check the flag reaches the job, metadata.json and SETUP_GUIDE.md.

The guard rule (#198): each "flag raised" test first asserts that its fixture
really is in the failing state (0 roads, a national model that returned
nothing), and the clean cases sit next to them, because a flag inferred from
counts would also fire on an area that simply has no roads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import osm_service  # noqa: E402
from services.map_generator import MapGenerationJob  # noqa: E402

BBOX = {"west": 15.0, "south": 58.0, "east": 15.01, "north": 58.01}

ROAD_WAY = {
    "type": "way",
    "id": 101,
    "tags": {"highway": "residential", "name": "Almas väg"},
    "geometry": [{"lat": 58.001, "lon": 15.001}, {"lat": 58.002, "lon": 15.002}],
}
BUILDING_WAY = {
    "type": "way",
    "id": 202,
    "tags": {"building": "house"},
    "geometry": [
        {"lat": 58.003, "lon": 15.003}, {"lat": 58.003, "lon": 15.004},
        {"lat": 58.004, "lon": 15.004}, {"lat": 58.003, "lon": 15.003},
    ],
}


def _job() -> MapGenerationJob:
    return MapGenerationJob("degraded-test", [], {}, "session")


def _keys(job) -> set:
    return {d["key"] for d in job.degradations}


@pytest.fixture
def overpass(monkeypatch):
    """Replace the network: `answer(query_type)` decides each query's payload."""
    state = {"answer": lambda query_type: None, "queries": []}

    async def fake_probe(job=None, country=None):
        return []

    async def fake_query(query, max_retries=2, job=None, endpoints=None,
                         http_timeout=0, query_type="features"):
        state["queries"].append(query_type)
        return state["answer"](query_type)

    monkeypatch.setattr(osm_service, "probe_overpass_mirrors", fake_probe)
    monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
    return state


async def _fetch(job):
    return await osm_service.fetch_all_features(BBOX, job, "SE")


# ---------------------------------------------------------------------------
# Overpass: the failure is recorded where it is known
# ---------------------------------------------------------------------------

class TestOverpassFailure:
    @pytest.mark.asyncio
    async def test_zero_roads_after_overpass_failure_is_flagged(self, overpass):
        overpass["answer"] = lambda qt: None  # every mirror failed, every query
        job = _job()

        result = await _fetch(job)

        assert result["roads"]["features"] == [], "fixture must end with 0 roads"
        assert len(overpass["queries"]) > 1, "merged query and per-category retries"
        assert "roads_unavailable" in _keys(job)
        roads = next(d for d in job.degradations if d["key"] == "roads_unavailable")
        assert roads["title"] == "Roads could not be downloaded — regenerate"

    @pytest.mark.asyncio
    async def test_overpass_answering_zero_roads_is_a_clean_run(self, overpass):
        """An area with no roads is not a failure — no count-based inference."""
        overpass["answer"] = lambda qt: {"elements": []}
        job = _job()

        result = await _fetch(job)

        assert result["roads"]["features"] == []
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_a_clean_job_with_roads_has_no_flag(self, overpass):
        overpass["answer"] = lambda qt: {"elements": [ROAD_WAY, BUILDING_WAY]}
        job = _job()

        result = await _fetch(job)

        assert len(result["roads"]["features"]) == 1
        assert len(result["buildings"]["features"]) == 1
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_only_the_category_that_failed_is_flagged(self, overpass):
        """Merged query fails; on the per-category retry only roads fail."""
        def answer(query_type):
            if query_type == "all features":  # the merged query
                return None
            if "road" in query_type:
                return None
            return {"elements": [BUILDING_WAY]}

        overpass["answer"] = answer
        job = _job()

        result = await _fetch(job)

        assert result["roads"]["features"] == []
        assert len(result["buildings"]["features"]) == 1
        assert _keys(job) == {"roads_unavailable"}

    @pytest.mark.asyncio
    async def test_a_recovered_merged_query_is_clean(self, overpass):
        """Merged query fails, every per-category retry succeeds: not degraded."""
        def answer(query_type):
            if query_type == "all features":
                return None
            # Per-category queries only return their own category's elements.
            return {"elements": [ROAD_WAY if "road" in query_type else BUILDING_WAY]}

        overpass["answer"] = answer
        job = _job()

        result = await _fetch(job)

        assert len(result["roads"]["features"]) == 1
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_flag_is_recorded_once_and_logged_as_a_warning(self, overpass):
        overpass["answer"] = lambda qt: None
        job = _job()

        await _fetch(job)
        await _fetch(job)

        assert [d["key"] for d in job.degradations].count("roads_unavailable") == 1
        assert any(
            entry["level"] == "warning" and "Roads could not be downloaded" in entry["message"]
            for entry in job.logs
        )


def _lm_buildings(monkeypatch, ok: bool):
    """Stub Lantmäteriet Byggnader (#397): an empty area, or a failure."""
    import services.lantmateriet.byggnader_service as byggnader
    from services.lantmateriet.ogc_features_client import LantmaterietUnavailable

    async def fetch(bbox, job=None):
        if not ok:
            raise LantmaterietUnavailable("Lantmäteriet Byggnader download failed")
        return {"type": "FeatureCollection", "features": [], "lm_unknown_purposes": {}}

    monkeypatch.setattr(byggnader, "fetch_lm_buildings", fetch)


class TestSwedishPath:
    """Swedish jobs fetch roads from OSM, buildings from Lantmäteriet Byggnader
    (#397, OSM as fallback) and the rest from Lantmäteriet."""

    @pytest.fixture
    def lantmateriet_ok(self, monkeypatch):
        import services.lantmateriet.hydrografi_service as hydro
        import services.lantmateriet.marktacke_service as markt

        lake = {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [15.005, 58.005]},
            "properties": {"natural": "water"},
        }

        async def water(bbox, job=None):
            return {"type": "FeatureCollection", "features": [lake]}

        async def land_cover(bbox, job=None):
            fc = {"type": "FeatureCollection", "features": [lake]}
            return {"forests": fc, "land_use": fc, "water": {"type": "FeatureCollection", "features": []}}

        monkeypatch.setattr(hydro, "fetch_lantmateriet_water", water)
        monkeypatch.setattr(markt, "fetch_lantmateriet_land_cover", land_cover)
        _lm_buildings(monkeypatch, ok=True)

    @pytest.mark.asyncio
    async def test_dead_overpass_flags_only_the_osm_categories(
        self, overpass, lantmateriet_ok, tmp_path
    ):
        from services.map_generator import _fetch_features_sweden

        overpass["answer"] = lambda qt: None
        job = _job()

        result = await _fetch_features_sweden(BBOX, tmp_path, job)

        assert result["roads"]["features"] == [] and result["buildings"]["features"] == []
        assert result["water"]["features"], "Lantmäteriet water must have been served"
        # Buildings come from Lantmäteriet (#397): a dead Overpass costs the
        # OSM-only categories, roads plus trees, railways and power (#395, L8).
        assert _keys(job) == {"roads_unavailable", "trees_unavailable", "railways_unavailable", "power_unavailable",
                              "barriers_unavailable", "aeroways_unavailable",
                              "landmarks_unavailable", "places_unavailable",
                              # #565: golf, parking and pitches are OSM in Sweden too.
                              "sites_unavailable", "military_unavailable",
                              "shops_unavailable",
                              # #605: dams are OSM in Sweden too.
                              "dams_unavailable"}
        assert job.feature_sources["buildings"] == "Lantmäteriet Byggnader"

    @pytest.mark.asyncio
    async def test_dead_overpass_and_dead_byggnader_flag_both(
        self, overpass, lantmateriet_ok, tmp_path, monkeypatch
    ):
        from services.map_generator import _fetch_features_sweden

        _lm_buildings(monkeypatch, ok=False)
        overpass["answer"] = lambda qt: None
        job = _job()

        result = await _fetch_features_sweden(BBOX, tmp_path, job)

        assert result["buildings"]["features"] == []
        assert _keys(job) == {"roads_unavailable", "buildings_unavailable",
                              "buildings_lm_unavailable", "trees_unavailable", "railways_unavailable", "power_unavailable",
                              "barriers_unavailable", "aeroways_unavailable",
                              "landmarks_unavailable", "places_unavailable",
                              "sites_unavailable", "military_unavailable",
                              "shops_unavailable", "dams_unavailable"}

    @pytest.mark.asyncio
    async def test_dead_byggnader_falls_back_to_osm_buildings(
        self, overpass, lantmateriet_ok, tmp_path, monkeypatch
    ):
        from services.map_generator import _fetch_features_sweden

        _lm_buildings(monkeypatch, ok=False)
        overpass["answer"] = lambda qt: {"elements": [ROAD_WAY, BUILDING_WAY]}
        job = _job()

        result = await _fetch_features_sweden(BBOX, tmp_path, job)

        assert len(result["buildings"]["features"]) == 1
        assert _keys(job) == {"buildings_lm_unavailable"}
        assert "Byggnader unavailable" in job.feature_sources["buildings"]

    @pytest.mark.asyncio
    async def test_osm_fetch_raising_is_flagged(self, overpass, lantmateriet_ok, tmp_path, monkeypatch):
        from services.map_generator import _fetch_features_sweden

        async def boom(*a, **k):
            raise RuntimeError("probe exploded")

        monkeypatch.setattr(osm_service, "fetch_categories", boom)
        job = _job()

        result = await _fetch_features_sweden(BBOX, tmp_path, job)

        assert result["roads"]["features"] == []
        # Buildings: Lantmäteriet (#397); the rest of the OSM query (#395, L8).
        assert _keys(job) == {"roads_unavailable", "trees_unavailable", "railways_unavailable", "power_unavailable",
                              "barriers_unavailable", "aeroways_unavailable",
                              "landmarks_unavailable", "places_unavailable",
                              "sites_unavailable", "military_unavailable",
                              "shops_unavailable", "dams_unavailable"}

    @pytest.mark.asyncio
    async def test_clean_swedish_job_has_no_flag(self, overpass, lantmateriet_ok, tmp_path):
        from services.map_generator import _fetch_features_sweden

        overpass["answer"] = lambda qt: {"elements": [ROAD_WAY, BUILDING_WAY]}
        job = _job()

        result = await _fetch_features_sweden(BBOX, tmp_path, job)

        assert len(result["roads"]["features"]) == 1
        assert job.degradations == []


class TestOrchestratorWiring:
    """Source-level guards on `_run_pipeline`, like test_pipeline_off_loop.

    Driving the whole pipeline needs network and minutes; these pin the three
    calls that connect the fetch-level flags to the deliverables, so deleting
    one goes red instead of silently making every run look clean again.
    """

    @pytest.fixture(scope="class")
    def pipeline(self):
        import ast

        src = (WEBAPP_DIR / "services" / "map_generator.py").read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_pipeline":
                return node
        pytest.fail("_run_pipeline not found")

    @staticmethod
    def _calls(node):
        import ast

        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                yield name, n

    def test_elevation_fallback_is_noted(self, pipeline):
        assert any(name == "note_elevation_fallback" for name, _ in self._calls(pipeline))

    def test_truncated_national_model_is_marked(self, pipeline):
        import ast

        marked = [
            c for name, c in self._calls(pipeline)
            if name in ("mark", "_mark_degraded")
            and any(isinstance(a, ast.Constant) and a.value == "elevation_truncated" for a in c.args)
        ]
        assert marked, "the ElevationTruncatedError branch must flag the job"

    def test_degradations_reach_build_metadata(self, pipeline):
        import ast

        calls = [c for name, c in self._calls(pipeline) if name == "build_metadata"]
        assert calls
        kw = {k.arg: k.value for k in calls[0].keywords}
        assert "degradations" in kw
        assert ast.unparse(kw["degradations"]) == "job.degradations"


class TestFeatureToggles:
    """Only categories the user asked for may raise a flag."""

    @pytest.mark.asyncio
    async def test_unticked_category_failure_is_not_flagged_ticked_one_is(self, overpass):
        overpass["answer"] = lambda qt: None  # every category fails
        job = _job()
        job.options = {"features": {
            "roads": False, "water": True, "forests": True,
            "buildings": True, "surface_masks": True,
        }}

        result = await _fetch(job)

        assert result["roads"]["features"] == [], "roads failed too"
        assert "roads_unavailable" not in _keys(job)
        assert "buildings_unavailable" in _keys(job)

    @pytest.mark.asyncio
    async def test_land_use_follows_the_surface_masks_toggle(self, overpass):
        overpass["answer"] = lambda qt: None
        job = _job()
        job.options = {"features": {"surface_masks": False}}

        await _fetch(job)

        assert "land_use_unavailable" not in _keys(job)
        assert "roads_unavailable" in _keys(job), "missing toggles count as on"

    def test_no_feature_options_means_everything_is_requested(self):
        from services.degraded_run import category_requested

        job = _job()
        assert job.options == {}
        assert all(
            category_requested(job, c)
            for c in ("roads", "water", "forests", "buildings", "land_use")
        )

def test_status_payload_carries_the_flag():
    job = _job()
    assert job.to_dict()["degraded"] == []
    from services.degraded_run import mark

    mark(job, "roads_unavailable")
    assert [d["key"] for d in job.to_dict()["degraded"]] == ["roads_unavailable"]


def test_a_job_without_a_degradations_list_is_ignored():
    """osm_service is handed duck-typed jobs; bookkeeping must never raise."""
    from services.degraded_run import mark

    class Stub:
        def add_log(self, *a, **k):
            raise AssertionError("must not log for an untracked job")

    assert mark(Stub(), "roads_unavailable") is None
    assert mark(None, "roads_unavailable") is None


# ---------------------------------------------------------------------------
# Elevation: a national model that did not serve the job
# ---------------------------------------------------------------------------

class TestElevationFallback:
    @pytest.fixture
    def cop30(self, monkeypatch):
        import services.global_dem.cop30_aws as cop30_aws

        async def fake_cop30(bbox, job=None):
            return b"cop30-bytes"

        monkeypatch.setattr(cop30_aws, "fetch_elevation_cop30_aws", fake_cop30)

    async def _run(self, country, job):
        from services.elevation_service import fetch_elevation
        from services.map_generator import note_elevation_fallback

        result = await fetch_elevation(BBOX, country, job)
        note_elevation_fallback(job, result)
        return result

    @pytest.mark.asyncio
    async def test_failed_national_model_is_flagged(self, cop30, monkeypatch):
        import services.elevation_service as es

        monkeypatch.setenv("NLS_FINLAND_API_KEY", "x" * 16)

        async def national_fails(*a, **k):
            return None

        monkeypatch.setattr(es, "fetch_elevation_for_country", national_fails)
        job = _job()

        result = await self._run("FI", job)

        assert result["resolution_m"] == 30, "fixture must end on the 30 m fallback"
        assert result["national"] is False
        assert _keys(job) == {"elevation_fallback"}
        flag = job.degradations[0]
        assert flag["title"] == "Heightmap is 30 m data, not the national model"
        assert flag["detail"].startswith("Finland did not return data")

    @pytest.mark.asyncio
    async def test_missing_credential_says_add_the_key_not_regenerate(self, cop30, monkeypatch):
        monkeypatch.delenv("NLS_FINLAND_API_KEY", raising=False)
        job = _job()

        result = await self._run("FI", job)  # real dispatcher: no key -> None

        assert result["resolution_m"] == 30
        assert _keys(job) == {"elevation_no_credential"}
        assert "NLS_FINLAND_API_KEY" in job.degradations[0]["detail"]

    @pytest.mark.asyncio
    async def test_national_model_that_served_the_job_is_clean(self, cop30, monkeypatch):
        import services.elevation_service as es

        monkeypatch.setenv("NLS_FINLAND_API_KEY", "x" * 16)

        async def national_ok(*a, **k):
            return b"national-bytes"

        monkeypatch.setattr(es, "fetch_elevation_for_country", national_ok)
        job = _job()

        result = await self._run("FI", job)

        assert result["national"] is True
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_country_without_a_national_model_is_clean_on_30m(self, cop30):
        from config.elevation import ELEVATION_CONFIGS

        assert "XX" not in ELEVATION_CONFIGS
        job = _job()

        result = await self._run("XX", job)

        assert result["resolution_m"] == 30
        assert job.degradations == []


# ---------------------------------------------------------------------------
# The flag reaches metadata.json and SETUP_GUIDE.md
# ---------------------------------------------------------------------------

def _metadata(job, road_total: int) -> dict:
    from services.map_generator import build_metadata

    return build_metadata(
        polygon_coords=[],
        options={},
        country_info={"bbox": BBOX, "countries": ["SE"], "primary_country": "SE", "crs": "EPSG:3006"},
        elevation_result={"source": "Sweden (1.0 m)", "resolution_m": 1.0},
        heightmap_result={
            "min_elevation": 0.0, "max_elevation": 10.0, "height_scale": 0.0002,
            "height_offset": 0.0, "dialog_height_scale": 0.03125,
            "dimensions": "897x897", "terrain_size_m": "1792x1792",
            "grid_cell_size_m": 2.0, "terrain_grid_size": "896x896",
        },
        surface_result={
            "mask_count": 1, "surfaces": ["grass"], "surfaces_present": ["grass"],
            "coverage": {"recommended_default": "grass", "per_surface": {"grass": {"percentage": 100.0}}},
        },
        road_result={"stats": {"total": road_total, "by_surface": {}}},
        features={"summary": {}},
        map_name="T",
        degradations=job.degradations,
    )


def _guide(metadata, tmp_path) -> str:
    from services.setup_guide_generator import SetupGuideGenerator

    return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")


class TestReachesTheDeliverables:
    @pytest.mark.asyncio
    async def test_failed_roads_job_shows_in_metadata_and_guide(self, overpass, tmp_path):
        overpass["answer"] = lambda qt: None
        job = _job()
        result = await _fetch(job)
        assert result["roads"]["features"] == []

        metadata = _metadata(job, road_total=0)
        keys = [d["key"] for d in metadata["degraded_run"]]
        assert "roads_unavailable" in keys

        guide = _guide(metadata, tmp_path)
        banner_at = guide.index("This map was generated with missing or substitute data")
        assert banner_at < guide.index("## For Experts"), "banner must come first"
        assert "Roads could not be downloaded — regenerate" in guide
        assert "Phase 6: Roads (Skipped — download failed)" in guide
        assert "No roads were found in the selected area" not in guide

    @pytest.mark.asyncio
    async def test_clean_roadless_job_has_no_banner(self, overpass, tmp_path):
        overpass["answer"] = lambda qt: {"elements": []}
        job = _job()
        await _fetch(job)

        metadata = _metadata(job, road_total=0)
        assert metadata["degraded_run"] == []

        guide = _guide(metadata, tmp_path)
        assert "missing or substitute data" not in guide
        assert "No roads were found in the selected area" in guide

    def test_elevation_fallback_shows_in_the_guide(self, tmp_path):
        from services.degraded_run import mark

        job = _job()
        mark(job, "elevation_fallback", source="NLS Finland")
        guide = _guide(_metadata(job, road_total=3), tmp_path)

        assert "Heightmap is 30 m data, not the national model" in guide
        assert "NLS Finland did not return data" in guide
