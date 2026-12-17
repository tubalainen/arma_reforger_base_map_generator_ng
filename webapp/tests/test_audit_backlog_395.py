"""
The 2026-05 audit backlog re-checked (#395): the cheap correctness items.

- L3  terrain blocks still over the 5-surface limit -> a degraded-run entry
- L4  a failed satellite warp -> a degraded-run entry
- L8  an OSM category whose query failed on every mirror is recorded as
      never fetched (and flagged), not only for the five original categories
- L9  the written ZIP is read back: CRC of every member and the member count
- L13 a DEM whose footprint does not lie under the terrain is refused
- L6  near-flat terrain round-trips through the 16-bit encoding (obsolete
      item, pinned so it stays that way)

Guard rule (#198): every "flagged" test asserts its fixture is in the failing
state first, and its clean twin sits next to it.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import osm_service  # noqa: E402
from services.map_generator import (  # noqa: E402
    MapGenerationJob,
    _write_zip_archive,
    note_block_saturation,
    note_satellite_not_reprojected,
    powerlines_block,
    verify_zip_archive,
)

BBOX = {"west": 15.0, "south": 58.0, "east": 15.01, "north": 58.01}


def _job(options=None) -> MapGenerationJob:
    return MapGenerationJob("audit-395", [], options or {}, "session")


def _metadata_kwargs() -> dict:
    return dict(
        polygon_coords=[],
        options={},
        country_info={"bbox": BBOX, "countries": ["SE"], "primary_country": "SE",
                      "crs": "EPSG:3006"},
        elevation_result={"source": "Sweden (1.0 m)", "resolution_m": 1.0},
        heightmap_result={
            "min_elevation": 0.0, "max_elevation": 10.0, "height_scale": 0.0002,
            "height_offset": 0.0, "dialog_height_scale": 0.03125,
            "dimensions": "897x897", "terrain_size_m": "1792x1792",
            "grid_cell_size_m": 2.0, "terrain_grid_size": "896x896",
        },
        surface_result={
            "mask_count": 1, "surfaces": ["grass"], "surfaces_present": ["grass"],
            "coverage": {"recommended_default": "grass",
                         "per_surface": {"grass": {"percentage": 100.0}}},
        },
        road_result={"stats": {"total": 0, "by_surface": {}}},
        features={"summary": {}},
        map_name="T",
    )


def _keys(job) -> set:
    return {d["key"] for d in job.degradations}


# ---------------------------------------------------------------------------
# L3: block saturation
# ---------------------------------------------------------------------------

class TestBlockSaturation:
    def test_remaining_violations_are_flagged_with_their_count(self):
        job = _job()
        result = {"block_saturation": {"violations": 7, "total_blocks": 1024}}
        assert result["block_saturation"]["violations"] > 0, "fixture must violate"

        note_block_saturation(job, result)

        assert _keys(job) == {"surface_blocks_saturated"}
        detail = job.degradations[0]["detail"]
        assert "7 of 1024" in detail
        assert "regenerate" not in job.degradations[0]["title"].lower()

    def test_merge_fields_are_named_in_the_detail(self):
        """#394 C2 (PR #409) reports what the auto-merge did: both fields
        reach the entry, the most-merged surface first."""
        job = _job()
        sat = {"violations": 3, "total_blocks": 4096, "violations_before_merge": 41,
               "merged_by_surface": {"Dirt_02": 5, "Grass_03": 38}}
        note_block_saturation(job, {"block_saturation": sat})

        detail = job.degradations[0]["detail"]
        assert "3 of 4096" in detail
        assert "Before the merge 41 blocks were over the limit" in detail
        assert "it took out Grass_03 from 38, Dirt_02 from 5 block(s)." in detail
        assert "{" not in detail, "every placeholder must be filled"

    def test_merge_fields_absent_leave_no_placeholder(self):
        job = _job()
        note_block_saturation(job, {"block_saturation": {"violations": 7, "total_blocks": 1024}})
        detail = job.degradations[0]["detail"]
        assert "Before the merge" not in detail and "{" not in detail

    def test_no_violations_is_clean(self):
        job = _job()
        note_block_saturation(job, {"block_saturation": {"violations": 0, "total_blocks": 1024}})
        note_block_saturation(job, {})
        assert job.degradations == []


# ---------------------------------------------------------------------------
# L4: satellite reprojection
# ---------------------------------------------------------------------------

class TestSatelliteReprojection:
    def test_failed_warp_is_flagged(self):
        job = _job()
        note_satellite_not_reprojected(job)
        assert _keys(job) == {"satellite_not_reprojected"}
        assert any(e["level"] == "warning" and "reprojection failed" in e["message"]
                   for e in job.logs)


# ---------------------------------------------------------------------------
# L8: per-category failures
# ---------------------------------------------------------------------------

@pytest.fixture
def overpass(monkeypatch):
    state = {"answer": lambda query_type: None}

    async def fake_probe(job=None, country=None):
        return []

    async def fake_query(query, max_retries=2, job=None, endpoints=None,
                         http_timeout=0, query_type="features"):
        return state["answer"](query_type)

    monkeypatch.setattr(osm_service, "probe_overpass_mirrors", fake_probe)
    monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
    return state


class TestOsmCategoryFailure:
    @pytest.mark.asyncio
    async def test_failed_power_query_says_not_fetched(self, overpass):
        """Merged query fails, then only the power query fails: power is
        recorded as never fetched and flagged; nothing else is."""
        def answer(query_type):
            if query_type == "all features" or "power" in query_type:
                return None
            return {"elements": []}

        overpass["answer"] = answer
        job = _job()

        result = await osm_service.fetch_all_features(BBOX, job, "SE")

        assert result["power"]["features"] == [], "fixture must end with no power"
        assert job.osm_unfetched == {"power"}
        assert _keys(job) == {"power_unavailable"}
        assert powerlines_block(result, job)["fetched"] is False

    @pytest.mark.asyncio
    async def test_every_query_failing_flags_every_category(self, overpass):
        overpass["answer"] = lambda qt: None
        job = _job()

        await osm_service.fetch_all_features(BBOX, job, "SE")

        flagged = {"roads", "buildings", "water", "forests", "land_use",
                   "trees", "railways", "power", "barriers", "aeroways", "landmarks",
                   "places", "sites", "military", "shops", "dams"}
        assert job.osm_unfetched == flagged
        assert _keys(job) == {f"{c}_unavailable" for c in flagged}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("category,title", [
        ("barriers", "Fences and walls could not be downloaded"),
        ("aeroways", "Runways and taxiways could not be downloaded"),
        ("landmarks", "Masts, towers, bus stops and other landmarks could not be downloaded"),
        ("places", "Place names could not be downloaded"),
        ("sites", "Golf courses, car parks and sports grounds could not be downloaded"),
        ("military", "Military areas could not be downloaded"),
    ])
    async def test_failed_untoggled_category_reaches_the_results_box(
        self, overpass, category, title
    ):
        """Barriers (#389), aeroways and landmarks (#390) are fetched with the
        rest and have no toggle; a dead query for one alone must be named in
        what the results panel renders (job.degraded) and in the metadata the
        panel falls back to, not only in osm_unfetched."""
        def answer(query_type):
            if query_type == "all features" or query_type == category:
                return None
            return {"elements": []}

        overpass["answer"] = answer
        job = _job()

        await osm_service.fetch_all_features(BBOX, job, "SE")

        assert job.osm_unfetched == {category}
        shown = {d["key"]: d for d in job.to_dict()["degraded"]}
        assert set(shown) == {f"{category}_unavailable"}
        assert shown[f"{category}_unavailable"]["title"].startswith(title)

        from services.map_generator import build_metadata
        metadata = build_metadata(**_metadata_kwargs(), degradations=job.degradations,
                                  osm_unfetched=job.osm_unfetched)
        assert [d["key"] for d in metadata["degraded_run"]] == [f"{category}_unavailable"]
        assert metadata["osm_unfetched"] == [category]

    @pytest.mark.asyncio
    async def test_power_switched_off_is_not_flagged_but_still_unfetched(self, overpass):
        def answer(query_type):
            if query_type == "all features" or "power" in query_type:
                return None
            return {"elements": []}

        overpass["answer"] = answer
        job = _job({"features": {"power_lines": False}})

        await osm_service.fetch_all_features(BBOX, job, "SE")

        assert job.osm_unfetched == {"power"}
        assert job.degradations == []

    @pytest.mark.asyncio
    async def test_a_clean_fetch_has_nothing_unfetched(self, overpass):
        overpass["answer"] = lambda qt: {"elements": []}
        job = _job()

        result = await osm_service.fetch_all_features(BBOX, job, "SE")

        assert job.osm_unfetched == set()
        assert job.degradations == []
        assert powerlines_block(result, job)["fetched"] is True

    def test_metadata_carries_the_unfetched_list(self):
        from services.map_generator import build_metadata

        kwargs = _metadata_kwargs()
        assert build_metadata(**kwargs)["osm_unfetched"] == []
        got = build_metadata(**kwargs, osm_unfetched={"power", "railways"})
        assert got["osm_unfetched"] == ["power", "railways"]


class TestOrchestratorWiring:
    """Source-level guards on ``_run_pipeline`` (as in test_degraded_run): the
    helpers above only matter if the pipeline calls them."""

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
                yield (f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)), n

    def test_block_saturation_is_noted(self, pipeline):
        assert any(name == "note_block_saturation" for name, _ in self._calls(pipeline))

    def test_failed_satellite_warp_is_noted(self, pipeline):
        assert any(name == "note_satellite_not_reprojected" for name, _ in self._calls(pipeline))

    def test_unfetched_categories_reach_build_metadata(self, pipeline):
        calls = [c for name, c in self._calls(pipeline) if name == "build_metadata"]
        assert calls
        assert "osm_unfetched" in {k.arg for k in calls[0].keywords}


# ---------------------------------------------------------------------------
# L9: ZIP integrity
# ---------------------------------------------------------------------------

def _tree(root: Path) -> Path:
    src = root / "out"
    (src / "Sourcefiles").mkdir(parents=True)
    (src / "SETUP_GUIDE.md").write_text("# guide\n" * 200, encoding="utf-8")
    # Stored, not deflated (.png): its bytes sit in the archive verbatim, so a
    # flipped byte reaches the CRC check rather than the inflater.
    (src / "Sourcefiles" / "heightmap.png").write_bytes(bytes(range(256)) * 64)
    return src


class TestZipIntegrity:
    def test_a_good_archive_passes(self, tmp_path):
        src = _tree(tmp_path)
        zip_file = tmp_path / "map.zip"
        _write_zip_archive(src, zip_file, "MyMap", "job")
        with zipfile.ZipFile(zip_file) as zf:
            assert len(zf.infolist()) == 2
        verify_zip_archive(zip_file, 2)

    def test_a_corrupt_member_is_caught(self, tmp_path):
        src = _tree(tmp_path)
        zip_file = tmp_path / "map.zip"
        _write_zip_archive(src, zip_file, "MyMap", "job")
        raw = bytearray(zip_file.read_bytes())
        marker = bytes(range(256))
        at = raw.find(marker)
        assert at > 0, "fixture: the stored member's bytes must be findable"
        raw[at + 10] ^= 0xFF
        zip_file.write_bytes(bytes(raw))

        with pytest.raises(RuntimeError, match="CRC"):
            verify_zip_archive(zip_file, 2)

    def test_a_short_archive_is_caught(self, tmp_path):
        src = _tree(tmp_path)
        zip_file = tmp_path / "map.zip"
        _write_zip_archive(src, zip_file, "MyMap", "job")
        with pytest.raises(RuntimeError, match="expected 3"):
            verify_zip_archive(zip_file, 3)

    def test_a_truncated_file_is_caught(self, tmp_path):
        src = _tree(tmp_path)
        zip_file = tmp_path / "map.zip"
        _write_zip_archive(src, zip_file, "MyMap", "job")
        zip_file.write_bytes(zip_file.read_bytes()[:-40])
        with pytest.raises(RuntimeError, match="unreadable"):
            verify_zip_archive(zip_file, 2)

    def test_a_bad_archive_is_not_left_for_download(self, tmp_path, monkeypatch):
        import services.map_generator as mg

        def fail(z, n):
            raise RuntimeError("ZIP archive is corrupt: member 'x' fails its CRC check")

        monkeypatch.setattr(mg, "verify_zip_archive", fail)
        src = _tree(tmp_path)
        zip_file = tmp_path / "map.zip"
        with pytest.raises(RuntimeError):
            mg._write_zip_archive(src, zip_file, "MyMap", "job")
        assert not zip_file.exists()

    def test_the_writer_verifies(self, tmp_path, monkeypatch):
        """_write_zip_archive itself runs the check (inside the worker thread)."""
        import services.map_generator as mg

        calls = []
        monkeypatch.setattr(mg, "verify_zip_archive", lambda z, n: calls.append(n))
        src = _tree(tmp_path)
        mg._write_zip_archive(src, tmp_path / "map.zip", "MyMap", "job")
        assert calls == [2]


# ---------------------------------------------------------------------------
# L13: the DEM must lie under the terrain
# ---------------------------------------------------------------------------

pyproj = pytest.importorskip("pyproj")
rasterio = pytest.importorskip("rasterio")

HAMMARO = {
    "west": 13.490100958192622, "south": 59.250892869538426,
    "east": 13.589137933408944, "north": 59.30838478473785,
}


def _sized_transformer():
    from config.terrain import DEFAULT_GRID_CELL_SIZE
    from services.coordinate_transformer import CoordinateTransformer
    from services.map_generator import derive_terrain_grid_projected

    t = CoordinateTransformer(bbox=HAMMARO, crs="EPSG:3006")
    fx, fz = derive_terrain_grid_projected(t, DEFAULT_GRID_CELL_SIZE)
    t.set_terrain_size((fx * DEFAULT_GRID_CELL_SIZE, fz * DEFAULT_GRID_CELL_SIZE))
    return t, fx, fz


def _dem(bounds, crs="EPSG:4326", n=200):
    from rasterio.transform import from_bounds

    w, s, e, nn = bounds
    dem = (50.0 + np.arange(n * n, dtype="float32").reshape(n, n) / 100.0)
    meta = {"crs": crs, "bounds": (w, s, e, nn), "transform": from_bounds(w, s, e, nn, n, n)}
    return dem, meta


class TestDemFootprint:
    def test_overlap_of_the_terrain_envelope_is_full(self):
        from services.heightmap_generator import dem_terrain_overlap

        t, _, _ = _sized_transformer()
        env = t.wgs84_envelope_of_terrain()
        share = dem_terrain_overlap(env, "EPSG:4326", t.terrain_bounds_projected, t.crs)
        assert share > 0.99

    def test_a_dem_for_another_place_covers_nothing(self):
        from services.heightmap_generator import dem_terrain_overlap

        t, _, _ = _sized_transformer()
        w, s, e, n = t.wgs84_envelope_of_terrain()
        elsewhere = (w + 2.0, s - 1.0, e + 2.0, n - 1.0)
        assert dem_terrain_overlap(elsewhere, "EPSG:4326", t.terrain_bounds_projected, t.crs) == 0.0

    def test_warp_refuses_a_dem_that_misses_the_terrain(self):
        from services.heightmap_generator import ElevationTruncatedError, warp_dem_to_terrain

        t, fx, fz = _sized_transformer()
        w, s, e, n = t.wgs84_envelope_of_terrain()
        dem, meta = _dem((w + 2.0, s - 1.0, e + 2.0, n - 1.0))
        with pytest.raises(ElevationTruncatedError, match="covers 0%"):
            warp_dem_to_terrain(dem, meta, t, (fx + 1, fz + 1))

    def test_warp_accepts_a_dem_over_the_terrain(self):
        from services.heightmap_generator import warp_dem_to_terrain

        t, fx, fz = _sized_transformer()
        dem, meta = _dem(t.wgs84_envelope_of_terrain())
        out, _ = warp_dem_to_terrain(dem, meta, t, (fx + 1, fz + 1))
        assert out.shape == (fz + 1, fx + 1)
        assert float(out.min()) >= 49.0

    def test_a_geotiff_without_crs_is_read_as_wgs84(self):
        """``str(dataset.crs)`` of a CRS-less GeoTIFF is "None"; it used to
        reach ``CRS.from_string("None")`` and crash the heightmap step."""
        from services.heightmap_generator import warp_dem_to_terrain

        t, fx, fz = _sized_transformer()
        dem, meta = _dem(t.wgs84_envelope_of_terrain(), crs="None")
        out, _ = warp_dem_to_terrain(dem, meta, t, (fx + 1, fz + 1))
        assert out.shape == (fz + 1, fx + 1)


# ---------------------------------------------------------------------------
# L6: flat terrain (obsolete; pinned)
# ---------------------------------------------------------------------------

class TestFlatTerrain:
    @pytest.mark.parametrize("span", [0.0, 0.3, 4.9])
    def test_near_flat_terrain_round_trips(self, span):
        from services.heightmap_generator import generate_heightmap_from_array

        elev = (12.0 + np.linspace(0.0, span, 64 * 64, dtype="float32")).reshape(64, 64)
        hm, info = generate_heightmap_from_array(elev)

        assert info["height_scale"] > 0
        back = hm.astype(np.float64) * info["height_scale"] + info["height_offset"]
        assert np.max(np.abs(back - elev)) < 1e-3
        assert info["dialog_height_scale"] == 0.03125
