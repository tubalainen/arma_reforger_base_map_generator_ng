"""
One road classifier for the masks and the splines (#265).

Before #265 the surface masks and the road splines each called
``infer_road_surface()`` themselves, with an opposite ``is_in_urban``: the
splines used a tag heuristic (always urban for residential / service /
living_street), the masks a land-use polygon test. On SE_59N_16E seven
untagged, unnamed ``highway=service`` farm roads shipped as asphalt splines
painted gravel, and the asphalt mask was empty.

Every test here runs both consumers on the same input and compares what they
produced — the surface each spline declares against the mask that actually
paints its vertices — rather than checking one function in isolation. Each
asserts first that its fixture contains the case, so an empty fixture cannot
pass.
"""

from __future__ import annotations

import ast
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.roads import ROAD_SURFACE_PROP, URBAN_LAND_USE_TYPES  # noqa: E402
from services.map_generator import (  # noqa: E402
    step_classify_roads,
    step_generate_surface_masks,
    step_process_roads,
)
from services.road_processor import classify_road_features, process_roads  # noqa: E402

BBOX = {"west": 15.0, "south": 58.0, "east": 15.005, "north": 58.003}
W, H = 512, 384
ROAD_SURFACES = ("asphalt", "gravel", "dirt")


def _fc(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


def _line(coords: list, **props) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": props,
    }


def _horizontal(lat: float, **props) -> dict:
    # Three vertices, so the classifier's "middle vertex" is a real midpoint.
    return _line([[15.0005, lat], [15.0025, lat], [15.0045, lat]], **props)


def _polygon(lng_min, lat_min, lng_max, lat_max, landuse_type: str) -> dict:
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [lng_min, lat_min], [lng_max, lat_min], [lng_max, lat_max],
                [lng_min, lat_max], [lng_min, lat_min],
            ]],
        },
        "properties": {"type": landuse_type},
    }


def _osm(roads: list[dict], land_use: list[dict]) -> dict:
    return {
        "roads": _fc(roads),
        "water": _fc([]),
        "forests": _fc([]),
        "buildings": _fc([]),
        "land_use": _fc(land_use),
    }


def _run_pipeline_steps(osm_data: dict, tmp_path: Path) -> tuple[dict, dict]:
    """Run classify → masks → roads exactly as the pipeline does."""
    road_osm = step_classify_roads(osm_data, "SE")
    masks_dir = tmp_path / "masks"
    masks_dir.mkdir()
    step_generate_surface_masks(
        elevation_array=np.full((H, W), 100.0, dtype=np.float32),
        osm_data=road_osm,
        bbox=BBOX,
        target_resolution=1.0,
        output_dir=masks_dir,
        primary_country="SE",
        heightmap_dimensions=(W, H),
    )
    roads_dir = tmp_path / "roads"
    roads_dir.mkdir()
    road_result = step_process_roads(road_osm, "SE", roads_dir)
    masks = {}
    for s in ROAD_SURFACES:
        p = masks_dir / f"surface_{s}.png"
        masks[s] = (
            np.asarray(Image.open(p), dtype=np.int32) if p.exists()
            else np.zeros((H, W), dtype=np.int32)
        )
    return road_result, masks


def _painted_surface(road: dict, masks: dict) -> str | None:
    """The road surface whose mask paints most of this road's vertices."""
    votes: Counter = Counter()
    for pt in road["spline_points"]:
        col = int((pt["x"] - BBOX["west"]) / (BBOX["east"] - BBOX["west"]) * W)
        row = int((BBOX["north"] - pt["y"]) / (BBOX["north"] - BBOX["south"]) * H)
        if not (0 <= col < W and 0 <= row < H):
            continue
        r0, c0 = max(0, row - 1), max(0, col - 1)
        here = {s: int(masks[s][r0:row + 2, c0:col + 2].max()) for s in ROAD_SURFACES}
        best = max(here, key=here.get)
        if here[best] > 0:
            votes[best] += 1
    return votes.most_common(1)[0][0] if votes else None


class TestSplinesAndMasksAgree:
    """The reported case: untagged service roads, no urban polygon."""

    def _fixture(self) -> dict:
        return _osm(
            roads=[
                _horizontal(58.0005, highway="service", osm_id=1),
                _horizontal(58.0010, highway="service", osm_id=2),
                _horizontal(58.0015, highway="tertiary", osm_id=3),
                _horizontal(58.0020, highway="track", osm_id=4),
                _horizontal(58.0025, highway="path", osm_id=5),
            ],
            land_use=[_polygon(15.0, 58.0, 15.005, 58.0003, "farmland")],
        )

    def test_fixture_has_the_reported_case(self):
        osm = self._fixture()
        service = [
            f for f in osm["roads"]["features"]
            if f["properties"]["highway"] == "service"
        ]
        assert len(service) == 2
        for f in service:
            assert "surface" not in f["properties"] and "name" not in f["properties"]
        assert not any(
            f["properties"]["type"] in URBAN_LAND_USE_TYPES
            for f in osm["land_use"]["features"]
        )

    def test_every_spline_is_painted_with_its_own_surface(self, tmp_path: Path):
        road_result, masks = _run_pipeline_steps(self._fixture(), tmp_path)
        roads = road_result["roads"]
        # Presence: every road came out, and more than one surface is in play.
        assert sorted(r["osm_id"] for r in roads) == [1, 2, 3, 4, 5]
        assert {r["surface"] for r in roads} == {"asphalt", "gravel", "dirt"}

        mismatched = {
            r["osm_id"]: (r["surface"], _painted_surface(r, masks)) for r in roads
            if _painted_surface(r, masks) != r["surface"]
        }
        assert not mismatched, (
            f"spline surface vs painted surface disagree: {mismatched}"
        )

    def test_rural_service_roads_are_gravel_in_both(self, tmp_path: Path):
        """The decision on #265: the splines follow the masks' polygon test."""
        road_result, masks = _run_pipeline_steps(self._fixture(), tmp_path)
        service = [r for r in road_result["roads"] if r["highway_type"] == "service"]
        assert len(service) == 2
        for r in service:
            assert r["surface"] == "gravel"
            assert _painted_surface(r, masks) == "gravel"

    def test_spline_surface_counts_match_the_painted_surfaces(self, tmp_path: Path):
        """The issue's own invariant, at the level of per-surface counts."""
        road_result, masks = _run_pipeline_steps(self._fixture(), tmp_path)
        declared = Counter(r["surface"] for r in road_result["roads"])
        painted = Counter(_painted_surface(r, masks) for r in road_result["roads"])
        assert sum(declared.values()) == 5
        assert declared == painted


class TestUrbanContextIsOnePolygonTest:
    def test_service_road_inside_residential_is_asphalt_in_both(self, tmp_path: Path):
        osm = _osm(
            roads=[_horizontal(58.0015, highway="service", osm_id=7)],
            land_use=[_polygon(15.0, 58.0005, 15.005, 58.0025, "residential")],
        )
        road_result, masks = _run_pipeline_steps(osm, tmp_path)
        (road,) = road_result["roads"]
        assert road["surface"] == "asphalt"
        assert _painted_surface(road, masks) == "asphalt"
        assert masks["gravel"].sum() == 0

    def test_fragments_either_side_of_an_urban_edge_are_not_welded(self):
        """
        Two untagged service ways share an end and every tag, so the topology
        pass would stitch them into one spline. One's midpoint is inside a
        residential polygon, the other's is not: welded, a single spline would
        declare one surface over paint of two.
        """
        roads = _fc([
            _line([[15.0005, 58.0015], [15.0015, 58.0015], [15.0025, 58.0015]],
                  highway="service", osm_id=11),
            _line([[15.0025, 58.0015], [15.0035, 58.0015], [15.0045, 58.0015]],
                  highway="service", osm_id=12),
        ])
        urban = _fc([_polygon(15.0, 58.0005, 15.002, 58.0025, "residential")])

        # Presence: with no urban context the two really are stitched.
        welded = process_roads(roads, "SE")["roads"]
        assert len(welded) == 1

        split = process_roads(roads, "SE", land_use=urban)["roads"]
        assert sorted(r["surface"] for r in split) == ["asphalt", "gravel"]

    def test_fragments_differing_only_in_width_still_stitch(self):
        """
        Only the inferred *surface* splits a road. Two fragments that differ in
        a width tag were one continuous road before #265 (#161) and still are.
        """
        roads = _fc([
            _line([[15.0005, 58.0015], [15.0015, 58.0015], [15.0025, 58.0015]],
                  highway="track", width="3", osm_id=13),
            _line([[15.0025, 58.0015], [15.0035, 58.0015], [15.0045, 58.0015]],
                  highway="track", width="5", osm_id=14),
        ])
        stamped = classify_road_features(roads, None, "SE")["features"]
        # Presence: the two fragments really are classified with different widths.
        assert {f["properties"]["inferred_width_m"] for f in stamped} == {3.0, 5.0}
        (road,) = process_roads(roads, "SE")["roads"]
        assert road["surface"] == "gravel"


class TestInputShapesAreTreatedAlike:
    def test_multilinestring_and_missing_highway_reach_both(self, tmp_path: Path):
        multi = {
            "type": "Feature",
            "geometry": {
                "type": "MultiLineString",
                "coordinates": [
                    [[15.0005, 58.0005], [15.0025, 58.0005], [15.0045, 58.0005]],
                    [[15.0005, 58.0015], [15.0025, 58.0015], [15.0045, 58.0015]],
                ],
            },
            "properties": {"highway": "track", "osm_id": 21},
        }
        no_highway = _horizontal(58.0025, osm_id=22)
        assert "highway" not in no_highway["properties"]

        road_result, masks = _run_pipeline_steps(_osm([multi, no_highway], []), tmp_path)
        roads = road_result["roads"]
        # Both parts of the MultiLineString became splines (they used to be
        # skipped), and the highway-less road did too.
        assert sorted(r["osm_id"] for r in roads) == [21, 21, 22]
        assert {r["highway_type"] for r in roads if r["osm_id"] == 22} == {"unclassified"}
        for r in roads:
            # ...and every one of them is painted, with its own surface (the
            # masks used to paint only part [0], and drop the highway-less one).
            assert _painted_surface(r, masks) == r["surface"]

    def test_classification_is_idempotent(self):
        once = classify_road_features(
            _fc([_horizontal(58.001, highway="service")]), None, "SE",
        )
        assert once["features"][0]["properties"][ROAD_SURFACE_PROP] == "gravel"
        assert classify_road_features(once, None, "SE") is once

    def test_input_is_not_mutated(self):
        roads = _fc([_horizontal(58.001, highway="service")])
        classify_road_features(roads, None, "SE")
        assert ROAD_SURFACE_PROP not in roads["features"][0]["properties"]


class TestPipelineClassifiesOnceForBoth:
    """
    The masks and the splines could each classify for themselves, but they see
    the roads differently — projected for the masks, stitched for the splines —
    so the pipeline classifies once and hands both the same stamped roads.
    """

    @pytest.fixture(scope="class")
    def pipeline(self) -> ast.AsyncFunctionDef:
        source = (WEBAPP_DIR / "services" / "map_generator.py").read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "_run_pipeline":
                return node
        pytest.fail("_run_pipeline not found")

    def _classified_name(self, pipeline) -> str:
        for node in ast.walk(pipeline):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Await):
                call = node.value.value
                if (
                    isinstance(call, ast.Call) and call.args
                    and isinstance(call.args[0], ast.Name)
                    and call.args[0].id == "step_classify_roads"
                ):
                    return node.targets[0].id
        pytest.fail("step_classify_roads is never called in _run_pipeline")

    def test_masks_get_the_classified_roads(self, pipeline):
        name = self._classified_name(pipeline)
        for call in (n for n in ast.walk(pipeline) if isinstance(n, ast.Call)):
            if call.args and isinstance(call.args[0], ast.Name) \
                    and call.args[0].id == "step_generate_surface_masks":
                kw = {k.arg: k.value for k in call.keywords}
                assert isinstance(kw["osm_data"], ast.Name)
                assert kw["osm_data"].id == name
                return
        pytest.fail("step_generate_surface_masks call not found")

    def test_splines_get_the_classified_roads(self, pipeline):
        name = self._classified_name(pipeline)
        for call in (n for n in ast.walk(pipeline) if isinstance(n, ast.Call)):
            # Called through asyncio.to_thread (#418): the step is its first
            # argument and the classified roads its second.
            if call.args and isinstance(call.args[0], ast.Name) \
                    and call.args[0].id == "step_process_roads":
                assert isinstance(call.args[1], ast.Name)
                assert call.args[1].id == name
                return
        pytest.fail("step_process_roads call not found")
