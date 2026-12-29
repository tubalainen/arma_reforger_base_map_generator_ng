"""import_manifest.json follows its schema with the blocks the pipeline writes (#792).

Seven keys were written that the schema does not allow. The schema tests did not
see them because they checked blocks they had made themselves. Here every block
with ``additionalProperties: false`` comes from the function that writes it in
``run_generation``, on a map with something in each.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import json

import numpy as np
import pytest

from services import map_generator as mg
from services.import_manifest import build_import_manifest
from services.user_geodata import BlockigResult, PointResult
from tests import test_river_water as river
from tests.test_import_manifest import SCHEMA_PATH, _validate
from tests.test_rail_track import BBOX, CELL, N, _fc, _straight, transformer  # noqa: F401

SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
CLOSED = {name for name, block in SCHEMA["properties"].items()
          if block.get("additionalProperties") is False}
# Closed blocks that no pipeline summary feeds: import_manifest.py writes the
# first itself, the setup guide's generator the second (test_navmesh_prewire.py).
# bar_gates (#765) is checked by its own tests.
NOT_FROM_A_SUMMARY = {"in_game_map", "navmesh", "bar_gates"}


@pytest.fixture(scope="module")
def built(transformer, tmp_path_factory):  # noqa: F811
    """``(metadata, manifest)`` put together as ``run_generation`` does it."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    def feature(geometry, points, **props):
        coords = [list(transformer.local_to_wgs84(float(x), float(z))) for x, z in points]
        coords = {"Point": coords[0], "LineString": coords, "Polygon": [coords]}[geometry]
        return {"type": "Feature", "properties": props,
                "geometry": {"type": geometry, "coordinates": coords}}

    def square(x, z, side, **props):
        return feature("Polygon", [(x, z), (x + side, z), (x + side, z + side), (x, z + side), (x, z)], **props)

    osm = {
        "railways": _fc(_straight(transformer, z=1000.0)),
        "power": _fc(feature("LineString", [(x, 1500) for x in range(200, 1000, 100)],
                             power="line", voltage="66000", osm_id=1)),
        "barriers": _fc(feature("LineString", [(300, 300), (400, 300)], type="fence", osm_id=2,
                                barrier="fence")),
        "landmarks": _fc(feature("Point", [(200, 700)], man_made="mast", osm_id=3),
                         feature("Point", [(260, 700)], natural="stone", osm_id=4)),
        "military": _fc(square(1500, 1500, 200, kind="base", landuse="military", osm_id=5)),
        "places": _fc(feature("Point", [(500, 500)], name="Byn", tags={"place": "village"}, osm_id=6)),
    }
    land_use = _fc(square(1200, 200, 400, type="bare_rock", natural="bare_rock", osm_id=7))

    def house(x, z, prefab, osm_id):
        """A building as the pipeline hands it over, 10 m square at (x, z)."""
        ring = square(x - 5, z - 5, 10)["geometry"]
        return {"osm_id": osm_id, "name": "", "building_type": "house", "height_m": 6,
                "center": list(transformer.local_to_wgs84(float(x), float(z))),
                "rotation_deg": 0.0, "footprint_area_m2": 100, "geometry": ring,
                "prefab_category": "Building_House", "enfusion_prefab": prefab}

    # #883: a house with a ruin of its own, one that borrows a ruin and one
    # that is left standing, so every key of ``building_ruins`` is written.
    buildings = {"buildings": [
        house(700, 420, "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et", 20),
        house(760, 420, "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et", 21),
        house(820, 420, "Prefabs/Structures/Military/Bunkers/Bunker_01/Bunker_01_1fp.et", 22),
    ]}
    forests = _fc(square(100, 1650, 300, leaf_type="needleleaved", osm_id=8))
    ground = np.full((N, N), 40.0, dtype=np.float32)
    ground[0, 0] = 0.0
    metadata = {
        "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL,
                      "terrain_grid_size": f"{N - 1}x{N - 1}"},
        "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        "generated_at": "2026-12-23T10:00:00",
    }
    job = mg.MapGenerationJob("blocks-792", [], {"features": {"power_lines": True}}, "session")
    # A plan with a barrier in the ground, from the river tests' own carve.
    _, (_, river_stats) = river.TestWaterDoesNotClimbABarrier._plan()
    assert river_stats["barriers"], "the river plan must have met a barrier"
    names, place_block = asyncio.run(mg.step_place_names(osm, "NO-SOURCE", transformer, job))
    prep = {"buildings_dropped": 0}
    metadata["railways"] = mg._railways_block(osm, transformer, prep, {})

    # #893: a road that leaves the map through the east edge.
    east = [(1700.0, 900.0), (1900.0, 900.0), (2047.0, 900.0)]
    leaving = {
        "osm_id": 9, "name": "", "highway_type": "tertiary", "surface": "asphalt", "width_m": 6.0,
        "built_width_m": 6.0, "road_kind": "", "is_bridge": False, "is_tunnel": False,
        "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow", "paint_only": False,
        "spline_points": [dict(zip("xy", transformer.local_to_wgs84(x, z)), z=0) for x, z in east],
        "point_count": len(east),
        "edge_exits": [{"x": 2048.0, "z": 900.0, "edge": "E", "heading": 90.0}],
    }

    gen = EnfusionProjectGenerator(
        map_name="T", metadata=metadata, transformer=transformer, elevation_array=ground,
        road_data={"roads": [leaving], "stats": {}},
        forest_features=forests, land_use_features=land_use, rail_features=osm["railways"],
        rail_track=True, power_features=osm["power"], power_lines=True,
        barrier_features=osm["barriers"], landmark_features=osm["landmarks"],
        military_features=osm["military"], place_names=names,
        river_stretches=[], river_plan_stats=river_stats,
        building_data=buildings, ruins_only=True,
    )
    gen.generate_all(tmp_path_factory.mktemp("blocks"))

    mg.note_forest_trees(job, metadata, gen.tree_summary())
    blockig = mg.note_blockig(job, BlockigResult("ok", source="mark.gpkg", total_in_source=9))
    mg.note_stones(job, metadata, gen.stone_summary(), blockig)
    metadata["forest_decor"] = gen.forest_decor_summary()
    metadata["forest_furniture"] = gen.forest_furniture_summary()
    metadata["building_ruins"] = gen.building_ruins_summary()
    mg.note_bridges(job, metadata, gen.bridge_summary())
    metadata["road_spline_check"] = gen.spline_check_summary()
    metadata["railways"]["disused_ruins"] = 0
    metadata["railways"]["track"] = gen.rail_track_block()
    metadata["landmarks"] = mg.landmarks_block(job, gen)
    read = PointResult("mast", "ok", product="Topografi 50", files=["a.gpkg"], points=[(1.0, 2.0)],
                       values=[None], total_in_source=7, tried=[("Topografi 50", "ok")])
    metadata["landmarks"]["lantmateriet_masts"] = {**mg.note_lm_points(job, read, "masts"), "added": 1}
    metadata["landmarks"]["lantmateriet_springs"] = mg.note_lm_points(job, PointResult("spring", "off"))
    metadata["place_names"] = {**place_block, "placed": dict(gen.place_counts), "left_out": dict(gen.place_stats)}
    metadata["powerlines"] = mg.powerlines_block(osm, job, gen)
    metadata["rivers"] = gen.rivers_block()
    metadata["lakes"] = gen.lakes_block()
    metadata["barriers"] = mg.barriers_block(osm, gen)
    metadata["military"] = gen.military_block()
    metadata["street_lights"] = gen.lights_block()
    metadata["road_delineators"] = gen.delineators_block()
    metadata["edge_barriers"] = gen.edge_barriers_block()
    manifest = build_import_manifest("T", metadata, gen.road_splines, gen.forest_splines)
    return metadata, json.loads(json.dumps(manifest))


def test_the_map_has_something_in_the_blocks(built):
    """Presence first: a block of an empty map says little about its keys."""
    _, manifest = built
    for name in ("railways", "powerlines", "landmarks", "stones", "place_names", "military", "barriers",
                 "edge_barriers"):
        assert manifest[name]["detected"] is True, name
    assert manifest["railways"]["track"]["pieces"] > 0
    ruins = manifest["building_ruins"]
    assert ruins["detected"] is True and ruins["enabled"] is True
    assert (ruins["ruins"], ruins["stand_ins"], ruins["kept"]) == (2, 1, 1) and len(ruins["by_prefab"]) == 2
    assert manifest["rivers"]["barriers"]
    assert manifest["stones"]["rock_groups"]["enabled"] is True and manifest["stones"]["ditch_banks"]


def test_every_closed_block_comes_from_its_summary(built):
    """A new block with ``additionalProperties: false`` belongs in ``built``."""
    metadata, _ = built
    assert {"rivers", "landmarks", "stones"} <= CLOSED
    assert CLOSED - NOT_FROM_A_SUMMARY - set(metadata) == set()


def test_the_manifest_follows_the_schema(built):
    _, manifest = built
    assert _validate(manifest, SCHEMA) == []


@pytest.mark.parametrize("result", [
    BlockigResult("off"), BlockigResult("missing", looked_at="x"), BlockigResult("invalid", looked_at="x"),
    BlockigResult("unreadable", looked_at="x"),
], ids=lambda r: r.status)
def test_the_blockig_mark_follows_the_schema(result):
    assert _validate(result.summary(), SCHEMA["properties"]["stones"]["properties"]["blockig_mark"], SCHEMA) == []


@pytest.mark.parametrize("status", ["off", "no_source", "missing", "unreadable"])
def test_the_point_sources_follow_the_schema(status):
    block = PointResult("mast", status, tried=[("Topografi 50", status)]).summary()
    for key in ("lantmateriet_springs", "lantmateriet_masts"):
        assert _validate(block, SCHEMA["properties"]["landmarks"]["properties"][key], SCHEMA) == []


def test_keys_added_in_run_generation_are_in_the_schema():
    """``metadata["landmarks"]["lantmateriet_masts"] = ...``: a key put into a
    closed block outside its summary function."""
    found = set()
    for node in ast.walk(ast.parse(inspect.getsource(mg))):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            outer = getattr(target, "value", None)
            if (isinstance(target, ast.Subscript) and isinstance(outer, ast.Subscript)
                    and getattr(outer.value, "id", "") == "metadata"
                    and isinstance(outer.slice, ast.Constant) and isinstance(target.slice, ast.Constant)):
                found.add((outer.slice.value, target.slice.value))
    assert ("landmarks", "lantmateriet_masts") in found          # presence first
    missing = {(block, key) for block, key in found
               if block in CLOSED and key not in SCHEMA["properties"][block]["properties"]}
    assert missing == set()
