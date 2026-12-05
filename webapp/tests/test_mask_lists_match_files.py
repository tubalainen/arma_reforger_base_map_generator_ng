"""
#267: every list of surface masks must name exactly the PNGs that were written.

Found on SE_59N_16E (v1.20.4): 8 mask PNGs shipped, and the three lists that
name them all disagreed. The manifest dropped `water_edge` (30 dominant px,
`percentage: 0.0`, but written under the #218 linear rule), and
`metadata.json`'s `coverage.import_order` was the raw catalogue, listing `rock`
and `asphalt` that were never written. `surface_assignments.json`, which the
guide calls "the exact import order", was the raw catalogue too, and the results
panel printed all ten surface names next to a count of eight.

The fixture runs the **real** mask writer on a map in the regime that broke:
a short road whose asphalt mask is written (strong linear paint) while its
dominant coverage rounds to 0.0%. Every list is then built by the real code
from that writer's output and compared with the files on disk.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

# Same regime as test_surface_mask_generator.TestLinearSurfacesSurviveTheSaveThreshold:
# 2048 faces and a short tertiary road.
BBOX = (15.0, 58.0, 15.005, 58.003)
VERTEX = 2049
FACE = VERTEX - 1
LINEAR = "asphalt"


def _fc(features=()):
    return {"type": "FeatureCollection", "features": list(features)}


def _road(lng_start, lat, lng_end, highway):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [[lng_start, lat], [lng_end, lat]]},
        "properties": {"highway": highway},
    }


def _metadata_for(surface_result: dict, degradations=None) -> dict:
    """Run the real build_metadata on the real writer's output."""
    from services.map_generator import build_metadata

    return build_metadata(
        polygon_coords=[[15.0, 58.0], [15.005, 58.0], [15.005, 58.003], [15.0, 58.003]],
        options={},
        country_info={
            "bbox": {"west": 15.0, "south": 58.0, "east": 15.005, "north": 58.003},
            "countries": ["SE"],
            "primary_country": "SE",
            "crs": "EPSG:3006",
        },
        elevation_result={"source": "Test DEM", "resolution_m": 1.0},
        heightmap_result={
            "min_elevation": 0.0,
            "max_elevation": 10.0,
            "height_scale": 0.0002,
            "height_offset": 0.0,
            "dialog_height_scale": 0.03125,
            "dimensions": f"{VERTEX}x{VERTEX}",
            "terrain_size_m": f"{FACE * 2}x{FACE * 2}",
            "grid_cell_size_m": 2.0,
            "terrain_grid_size": f"{FACE}x{FACE}",
        },
        surface_result=surface_result,
        road_result={"stats": {"total": 1, "by_surface": {"asphalt": 1}}},
        features={"summary": {}},
        map_name="T",
        degradations=degradations,
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    from services.surface_mask_generator import generate_surface_masks

    out = tmp_path_factory.mktemp("masks")
    osm = {
        "roads": _fc([_road(15.0005, 58.0015, 15.0013, "tertiary")]),
        "water": _fc(),
        "forests": _fc(),
        "buildings": _fc(),
        "land_use": _fc(),
    }
    result = generate_surface_masks(
        elevation=np.full((VERTEX, VERTEX), 100.0, dtype=np.float32),
        osm_data=osm,
        bounds=BBOX,
        cell_size_m=2.0,
        output_dir=out,
        country_code="SE",
        heightmap_dimensions=(FACE, FACE),
    )
    files = {
        p.stem[len("surface_"):]
        for p in out.glob("surface_*.png")
        if p.stem != "surface_preview"
    }
    return {"result": result, "files": files, "dir": out}


@pytest.fixture(scope="module")
def lists(written, tmp_path_factory):
    """Every list the package carries, built by the real code."""
    from services.import_manifest import build_import_manifest
    from services.map_generator import build_surface_assignments
    from services.setup_guide_generator import SetupGuideGenerator

    metadata = _metadata_for(written["result"])
    manifest = build_import_manifest("T", metadata, [])

    class _Gen:
        surface_assignments = {}
        ambient_prefab = ""
        country_codes = ["SE"]

    assignments = build_surface_assignments(_Gen(), metadata)

    guide_dir = tmp_path_factory.mktemp("guide")
    guide = SetupGuideGenerator("T", metadata).generate(guide_dir).read_text(encoding="utf-8")
    step_34 = guide[guide.index("### Step 3.4"):guide.index("### Step 3.5")]

    return {
        "metadata": metadata,
        "manifest": manifest,
        "assignments": assignments,
        "guide_table": re.findall(r"\| `surface_([a-z_]+)\.png` \|", step_34),
        "guide_steps": re.findall(r"Navigate to: `T/Sourcefiles/surface_([a-z_]+)\.png`", step_34),
    }


class TestFixtureReproducesTheBug:
    """Presence first: the case #267 is about must actually be in the fixture."""

    def test_the_linear_mask_was_written(self, written):
        assert LINEAR in written["files"], (
            f"surface_{LINEAR}.png was not written; fixture no longer "
            f"exercises a linear mask. Written: {sorted(written['files'])}"
        )

    def test_its_coverage_rounds_to_zero(self, written):
        per = written["result"]["coverage"]["per_surface"]
        assert per[LINEAR]["percentage"] == 0.0, (
            f"{LINEAR} is at {per[LINEAR]['percentage']}% — the fixture must keep "
            f"a written mask whose dominant coverage rounds to 0.0 (#267)"
        )

    def test_some_surfaces_were_not_written(self, written):
        """Otherwise 'the catalogue' and 'the files' are the same list."""
        from config.enfusion import SURFACE_IMPORT_ORDER

        assert set(SURFACE_IMPORT_ORDER) - written["files"], "every surface was written"

    def test_the_writers_record_is_the_files(self, written):
        assert set(written["result"]["surfaces_present"]) == written["files"]


class TestEveryListIsTheFiles:
    def test_manifest_default_plus_masks(self, written, lists):
        surfaces = lists["manifest"]["surfaces"]
        listed = [surfaces["default_layer"]["surface"]] + [m["surface"] for m in surfaces["masks"]]
        assert len(listed) == len(set(listed)), f"a surface is listed twice: {listed}"
        assert set(listed) == written["files"]

    def test_manifest_expected_mask_count_is_the_files_minus_the_default(self, written, lists):
        verification = lists["manifest"]["verification"]
        assert verification["expected_mask_count"] == len(written["files"]) - 1

    def test_metadata_import_order(self, written, lists):
        coverage = lists["metadata"]["surface_masks"]["coverage"]
        order = coverage["import_order"]
        assert LINEAR in order
        assert set(order) | {coverage["recommended_default"]} == written["files"]
        assert coverage["recommended_default"] not in order

    def test_metadata_count_and_present(self, written, lists):
        sm = lists["metadata"]["surface_masks"]
        assert sm["count"] == len(written["files"])
        assert set(sm["surfaces_present"]) == written["files"]
        assert {
            f[len("surface_"):-len(".png")] for f in lists["metadata"]["enfusion_import"]["surface_masks"]
        } == written["files"]

    def test_surface_assignments_import_order(self, lists):
        coverage = lists["metadata"]["surface_masks"]["coverage"]
        assert lists["assignments"]["surface_import_order"] == coverage["import_order"]

    def test_guide_step_3_4(self, lists):
        manifest_order = [m["surface"] for m in lists["manifest"]["surfaces"]["masks"]]
        assert LINEAR in lists["guide_table"]
        assert lists["guide_table"] == manifest_order
        assert lists["guide_steps"] == manifest_order

    def test_all_orders_agree(self, lists):
        manifest_order = [m["surface"] for m in lists["manifest"]["surfaces"]["masks"]]
        assert manifest_order == lists["metadata"]["surface_masks"]["coverage"]["import_order"]


class TestNonGrassDefault:
    """The default layer is the most-covered surface, not always grass."""

    def test_default_is_never_also_a_mask_and_grass_is_not_lost(self, written):
        from services.import_manifest import build_import_manifest

        result = dict(written["result"])
        coverage = dict(result["coverage"])
        coverage["recommended_default"] = LINEAR
        result["coverage"] = coverage
        assert "grass" in written["files"]

        metadata = _metadata_for(result)
        surfaces = build_import_manifest("T", metadata, [])["surfaces"]
        masks = [m["surface"] for m in surfaces["masks"]]

        assert surfaces["default_layer"]["surface"] == LINEAR
        assert LINEAR not in masks
        assert "grass" in masks
        assert set(masks) | {LINEAR} == written["files"]
        assert metadata["surface_masks"]["coverage"]["import_order"] == masks
