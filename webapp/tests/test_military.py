"""Military areas (plan FEATURE_MAPPING_PLAN.md 5 C): the fetch, the
buildings inside, the fence, gate and guard post, bunkers and firing ranges,
and the layers they end up in."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from config import military as cfg
from services import military as mil
from services.coordinate_transformer import CoordinateTransformer

SIZE = (2048.0, 2048.0)
CELL = 2.0
N = 1025
BBOX = {"west": 10.40, "south": 61.09, "east": 10.44, "north": 61.11}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:25833", terrain_size_m=SIZE)


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _ring(transformer, pts):
    ring = [list(transformer.local_to_wgs84(x, z)) for x, z in pts]
    return ring + [ring[0]]


def _square(x0, z0, x1, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def _base(transformer, pts, osm_id=100, military=""):
    return {"type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [_ring(transformer, pts)]},
            "properties": {"osm_id": osm_id, "osm_type": "way", "category": "military",
                           "kind": "base", "landuse": "military", "military": military,
                           "building": "", "bunker_type": "", "name": ""}}


def _object(transformer, kind, coords, osm_id=200, building="", geom="Point"):
    if geom == "Point":
        geometry = {"type": "Point", "coordinates": list(transformer.local_to_wgs84(*coords))}
    elif geom == "LineString":
        geometry = {"type": "LineString",
                    "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in coords]}
    else:
        geometry = {"type": "Polygon", "coordinates": [_ring(transformer, coords)]}
    return {"type": "Feature", "geometry": geometry,
            "properties": {"osm_id": osm_id, "osm_type": "node" if geom == "Point" else "way",
                           "category": "military", "kind": kind, "landuse": "",
                           "military": kind, "building": building, "bunker_type": "",
                           "name": ""}}


def _road(x0, z0, x1, z1, highway="secondary", half=3.0, osm_id=5):
    return mil.Road(LineString([(x0, z0), (x1, z1)]), half, highway, osm_id)


# ---------------------------------------------------------------------------
# The fetch: the merged query and the splitter mirror each other
# ---------------------------------------------------------------------------

class TestFetch:
    def test_selectors_and_matcher_agree(self):
        from services.osm_service import CATEGORY_SELECTORS, _matches_category

        sel = CATEGORY_SELECTORS["military"]
        assert 'way["landuse"="military"];' in sel
        assert 'relation["landuse"="military"];' in sel
        for t in ("node", "way", "relation"):
            assert f'{t}["military"~"^(bunker|range)$"];' in sel
        assert len(sel) == 5
        # What the selectors fetch, the matcher keeps ...
        assert _matches_category("military", "way", {"landuse": "military"})
        assert _matches_category("military", "relation", {"landuse": "military", "type": "multipolygon"})
        for t in ("node", "way", "relation"):
            assert _matches_category("military", t, {"military": "bunker"})
            assert _matches_category("military", t, {"military": "range"})
        # ... and nothing else.
        assert not _matches_category("military", "node", {"landuse": "military"})
        assert not _matches_category("military", "way", {"military": "training_area"})
        assert not _matches_category("military", "node", {"military": "checkpoint"})
        assert not _matches_category("military", "way", {"landuse": "industrial"})

    def test_processed_with_kind_and_geometry(self):
        from services.osm_service import _process_military_elements

        sq = [{"lon": 10.40, "lat": 61.10}, {"lon": 10.41, "lat": 61.10},
              {"lon": 10.41, "lat": 61.101}, {"lon": 10.40, "lat": 61.10}]
        elements = [
            {"type": "way", "id": 1, "tags": {"landuse": "military", "name": "F 16"}, "geometry": sq},
            {"type": "way", "id": 2, "tags": {"landuse": "military", "military": "training_area"},
             "geometry": sq},
            {"type": "way", "id": 3, "tags": {"landuse": "military", "military": "range"}, "geometry": sq},
            {"type": "node", "id": 4, "lon": 10.405, "lat": 61.1005, "tags": {"military": "bunker"}},
            {"type": "way", "id": 5, "tags": {"military": "range"}, "geometry": sq[:2]},
        ]
        feats = {f["properties"]["osm_id"]: f for f in _process_military_elements(elements)}
        assert feats[1]["properties"]["kind"] == "base" and feats[1]["geometry"]["type"] == "Polygon"
        assert feats[1]["properties"]["name"] == "F 16"
        assert feats[2]["properties"]["kind"] == "base"
        assert not mil.is_base(feats[2]["properties"])          # a training area is open ground
        assert mil.is_base(feats[1]["properties"])
        assert feats[3]["properties"]["kind"] == "range"
        assert feats[4]["geometry"]["type"] == "Point" and feats[4]["properties"]["kind"] == "bunker"
        assert feats[5]["geometry"]["type"] == "LineString"

    def test_military_tag_names_the_building(self):
        from services.osm_service import _building_properties

        assert _building_properties({"building": "yes", "military": "barracks"}, 1, "way"
                                    )["building_type"] == "barracks"
        assert _building_properties({"building": "yes", "military": "bunker"}, 1, "way"
                                    )["building_type"] == "bunker"
        # Its own building tag wins.
        assert _building_properties({"building": "church", "military": "barracks"}, 1, "way"
                                    )["building_type"] == "church"

    def test_failed_query_is_reported(self):
        from services.degraded_run import CATEGORY_TOGGLE, FEATURE_CATEGORIES

        assert "military" in FEATURE_CATEGORIES and CATEGORY_TOGGLE["military"] == "military"


# ---------------------------------------------------------------------------
# 2. The buildings inside a base
# ---------------------------------------------------------------------------

def _building(lon, lat, btype, **props):
    d = 0.0002
    ring = [[lon, lat], [lon + d, lat], [lon + d, lat + d], [lon, lat + d], [lon, lat]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"building_type": btype, **props}}


class TestBuildings:
    def _data(self):
        base = {"type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [[[10.40, 61.10], [10.41, 61.10],
                                                                 [10.41, 61.105], [10.40, 61.105],
                                                                 [10.40, 61.10]]]},
                "properties": {"kind": "base", "military": "", "osm_id": 1}}
        return {
            "military": _fc(base),
            "buildings": _fc(
                _building(10.401, 61.101, "yes"),                    # inside: becomes military
                _building(10.402, 61.101, "dormitory"),              # inside: becomes military
                _building(10.403, 61.101, "church"),                 # inside: keeps its own
                _building(10.404, 61.101, "hangar", in_aerodrome=True),  # the airfield's
                _building(10.420, 61.101, "yes"),                    # outside: untouched
                _building(10.421, 61.101, "barracks"),               # tagged: the catalogue's
            ),
        }

    def test_inside_become_military_and_the_rest_keep_their_own(self):
        data = self._data()
        stats = mil.mark_military_buildings(data)
        types = [f["properties"]["building_type"] for f in data["buildings"]["features"]]
        assert types == ["military", "military", "church", "hangar", "yes", "barracks"]
        assert data["buildings"]["features"][1]["properties"]["building_type_osm"] == "dormitory"
        assert stats == {"bases": 1, "tagged": 1, "inside": 4, "retagged": 2,
                         "kept_civilian": 1, "kept_airfield": 1}

    def test_a_training_area_turns_nothing(self):
        data = self._data()
        data["military"]["features"][0]["properties"]["military"] = "training_area"
        before = [dict(f["properties"]) for f in data["buildings"]["features"]]
        stats = mil.mark_military_buildings(data)
        assert stats["bases"] == 0 and stats["retagged"] == 0
        assert [f["properties"] for f in data["buildings"]["features"]] == before

    def test_no_military_area_leaves_the_buildings_alone(self):
        data = self._data()
        del data["military"]
        before = [dict(f["properties"]) for f in data["buildings"]["features"]]
        mil.mark_military_buildings(data)
        assert [f["properties"] for f in data["buildings"]["features"]] == before


# ---------------------------------------------------------------------------
# 1. Perimeter, gate and guard post
# ---------------------------------------------------------------------------

class TestPerimeter:
    def test_a_base_is_fenced_with_a_gate_on_its_road(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600)))
        road = _road(500, 200, 500, 500)
        plan = mil.plan_military(coll, transformer, [road])
        # Presence first.
        assert len(plan.bases) == 1 and plan.bases[0].fenced
        assert plan.bases[0].family in cfg.MILITARY_FENCE_FAMILIES
        kinds = sorted(p.kind for p in plan.placements)
        assert kinds == ["gate", "guard_post"]
        total = sum(f.line.length for f in plan.fences)
        assert 770 < total < 800
        # The opening: no fence within the road's half width + the opening.
        for fence in plan.fences:
            assert fence.line.distance(road.line) >= road.half + cfg.MILITARY_ROAD_OPENING_M - 1e-6
        # The gate stands inside, across the road, facing in (north).
        gate = next(p for p in plan.placements if p.kind == "gate")
        assert gate.z == pytest.approx(400 + cfg.MILITARY_GATE_INSET_M)
        assert gate.yaw == pytest.approx(0.0)
        # The bar's post stands off the carriageway, on the left (west).
        post_x = gate.x + cfg.BAR_GATE_POST_INNER_X
        assert post_x <= 500 - road.half - cfg.MILITARY_GATE_EDGE_M + 1e-6
        # The guard post is off the carriageway, inside the base.
        guard = next(p for p in plan.placements if p.kind == "guard_post")
        shape = guard.footprint()
        assert shape.distance(road.line) >= road.half + cfg.MILITARY_GATE_EDGE_M - 1e-6
        assert box(400, 400, 600, 600).buffer(cfg.MILITARY_GATE_EDGE_M).contains(shape)
        assert plan.counts()["placed"] == {"gate": 1, "guard_post": 1}

    def test_the_gate_turns_with_the_road(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600)))
        # In from the east, heading west.
        plan = mil.plan_military(coll, transformer, [_road(800, 500, 450, 500)])
        gate = next(p for p in plan.placements if p.kind == "gate")
        assert gate.yaw == pytest.approx(270.0)
        assert gate.x == pytest.approx(600 - cfg.MILITARY_GATE_INSET_M)

    def test_the_best_road_gets_the_gate(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600)))
        roads = [_road(450, 200, 450, 500, "service", 2.0, osm_id=1),
                 _road(550, 200, 550, 500, "tertiary", 3.0, osm_id=2),
                 _road(500, 800, 500, 500, "track", 2.0, osm_id=3)]
        plan = mil.plan_military(coll, transformer, roads)
        gates = [p for p in plan.placements if p.kind == "gate"]
        assert len(gates) == 1 and abs(gates[0].x - 550) < 2
        # Every road still opens the fence, the track too.
        for road in roads:
            assert min(f.line.distance(road.line) for f in plan.fences) >= road.half + 1.9

    def test_no_gate_road_no_gate(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600)))
        plan = mil.plan_military(coll, transformer, [_road(500, 200, 500, 500, "footway", 1.0)])
        assert plan.placements == [] and plan.bases[0].fenced
        assert plan.stats["no_gate"] == 1

    def test_mapped_fence_leaves_its_edge_out(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600)))
        mapped = LineString([(400, 400), (400, 600)])
        plan = mil.plan_military(coll, transformer, [], mapped=mapped)
        base = plan.bases[0]
        assert base.fenced and base.mapped_m == pytest.approx(200 + 2 * cfg.MILITARY_MAPPED_BARRIER_M, abs=0.5)
        for fence in plan.fences:
            assert fence.line.distance(mapped) >= cfg.MILITARY_MAPPED_BARRIER_M - 1e-6
        assert sum(f.line.length for f in plan.fences) == pytest.approx(800 - base.mapped_m, abs=0.5)

    def test_too_large_gets_only_its_gate(self, transformer):
        coll = _fc(_base(transformer, _square(200, 200, 1800, 1700)))   # 2.4 km²
        plan = mil.plan_military(coll, transformer, [_road(1000, 50, 1000, 600)])
        assert plan.bases[0].family is None and not plan.bases[0].fenced
        assert plan.fences == []
        assert sorted(p.kind for p in plan.placements) == ["gate", "guard_post"]
        assert plan.counts()["too_large"] == 1

    def test_small_and_training_areas_are_no_base(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 430, 430), osm_id=1),
                   _base(transformer, _square(800, 800, 1000, 1000), osm_id=2, military="training_area"),
                   _base(transformer, _square(1200, 800, 1400, 1000), osm_id=3, military="danger_area"))
        plan = mil.plan_military(coll, transformer, [])
        assert plan.bases == [] and plan.fences == [] and plan.placements == []
        assert plan.stats["small"] == 1

    def test_touching_areas_are_one_base(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 500, 600), osm_id=7),
                   _base(transformer, _square(502, 400, 600, 600), osm_id=3))
        plan = mil.plan_military(coll, transformer, [])
        assert len(plan.bases) == 1
        assert plan.bases[0].key == "3" and set(plan.bases[0].osm_ids) == {"3", "7"}
        assert sum(f.line.length for f in plan.fences) == pytest.approx(800, abs=2)

    def test_the_same_every_run(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600), osm_id=42))
        one = mil.plan_military(coll, transformer, [_road(500, 200, 500, 500)])
        two = mil.plan_military(coll, transformer, [_road(500, 200, 500, 500)])
        assert [b.family for b in one.bases] == [b.family for b in two.bases]
        assert [(p.x, p.z, p.yaw) for p in one.placements] == [(p.x, p.z, p.yaw) for p in two.placements]

    def test_families_follow_their_weights(self, transformer):
        picks = [mil._weighted(cfg.MILITARY_FENCE_FAMILIES, mil._unit(str(i), "family"))
                 for i in range(2000)]
        share = picks.count("net_fence_03") / len(picks)
        assert 0.70 < share < 0.80

    def test_guard_post_not_on_a_building(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600)))
        taken = box(500, 400, 530, 450)        # a building right of the gate
        plan = mil.plan_military(coll, transformer, [_road(500, 200, 500, 500)], taken=taken)
        assert [p.kind for p in plan.placements] == ["gate"]
        assert plan.stats["no_guard_post"] == 1


class TestFootprint:
    def test_turned_box(self):
        p = mil.Placement(cfg.BAR_GATE, 100.0, 200.0, 90.0, "gate", "t")
        minx, minz, maxx, maxz = p.footprint().bounds
        # yaw 90: local +Z points east, local +X points south.
        assert maxx - minx == pytest.approx(cfg.BAR_GATE.size_z, abs=1e-6)
        assert maxz - minz == pytest.approx(cfg.BAR_GATE.size_x, abs=1e-6)
        cx, cz = (minx + maxx) / 2, (minz + maxz) / 2
        assert cx == pytest.approx(100.0 + cfg.BAR_GATE.centre_z, abs=1e-6)
        assert cz == pytest.approx(200.0 - cfg.BAR_GATE.centre_x, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Bunkers and firing ranges
# ---------------------------------------------------------------------------

class TestPoints:
    def test_bunker_point_and_way(self, transformer):
        coll = _fc(_object(transformer, "bunker", (300, 300), osm_id=1),
                   _object(transformer, "bunker", _square(500, 500, 512, 506), osm_id=2, geom="Polygon"))
        out, stats = mil.plan_points(coll, transformer, SIZE)
        assert len(out) == 2 and {p.kind for p in out} == {"bunker"}
        assert stats["bunker_points"] == 1 and stats["bunker_ways"] == 1
        assert {p.prefab for p in out} <= set(cfg.BUNKER_POINT_PREFABS) | set(cfg.BUNKER_LADDER)
        way = next(p for p in out if p.source == "way 2")
        assert way.footprint().centroid.distance(Point(506, 503)) < 1.5

    def test_bunker_skips(self, transformer):
        coll = _fc(
            _object(transformer, "bunker", (300, 300), osm_id=1),                        # on a building
            _object(transformer, "bunker", _square(600, 600, 640, 640), osm_id=2, geom="Polygon"),  # too large
            _object(transformer, "bunker", _square(700, 700, 710, 706), osm_id=3, geom="Polygon",
                    building="bunker"),                                                   # the buildings'
            _object(transformer, "bunker", (2047, 1000), osm_id=4),                       # off the terrain
        )
        out, stats = mil.plan_points(coll, transformer, SIZE, taken=box(290, 290, 310, 310))
        assert out == []
        assert stats["bunker_on_building"] == 1 and stats["bunker_too_large"] == 1
        assert stats["outside"] == 1

    def test_range_with_a_firing_end(self, transformer):
        coll = _fc(_object(transformer, "range", [(1000, 1000), (1000, 1300)], osm_id=9, geom="LineString"))
        road = _road(900, 980, 1100, 980, "track")
        out, stats = mil.plan_points(coll, transformer, SIZE, [road])
        kinds = {p.kind: p for p in out}
        assert set(kinds) == {"range_control_post", "range_tower"}
        cp = kinds["range_control_post"]
        assert cp.z == pytest.approx(1000 + cfg.RANGE_INSET_M) and cp.x == pytest.approx(1000)
        assert cp.yaw == pytest.approx((0.0 - cfg.RANGE_CONTROL_POST_FRONT_YAW) % 360)
        assert kinds["range_tower"].x == pytest.approx(1000 + cfg.RANGE_TOWER_SIDE_M)

    def test_range_polygon_reads_its_long_axis(self, transformer):
        coll = _fc(_object(transformer, "range", _square(1000, 1000, 1300, 1060), osm_id=9, geom="Polygon"))
        road = _road(1310, 900, 1310, 1100, "track")          # at the east end
        out, _ = mil.plan_points(coll, transformer, SIZE, [road])
        cp = next(p for p in out if p.kind == "range_control_post")
        assert cp.x == pytest.approx(1300 - cfg.RANGE_INSET_M, abs=0.5)
        assert cp.yaw == pytest.approx((270.0 - cfg.RANGE_CONTROL_POST_FRONT_YAW) % 360, abs=0.5)

    def test_range_without_a_firing_end_gets_nothing(self, transformer):
        line = [(1000, 1000), (1000, 1300)]
        coll = _fc(_object(transformer, "range", line, osm_id=9, geom="LineString"))
        # No road at all; a road at both ends; too short.
        for roads in ([], [_road(900, 980, 1100, 980), _road(900, 1320, 1100, 1320)]):
            out, stats = mil.plan_points(coll, transformer, SIZE, roads)
            assert out == [] and stats["range_no_firing_end"] == 1
        short = _fc(_object(transformer, "range", [(1000, 1000), (1000, 1030)], geom="LineString"))
        out, stats = mil.plan_points(short, transformer, SIZE, [_road(900, 980, 1100, 980)])
        assert out == [] and stats["range_no_firing_end"] == 1


# ---------------------------------------------------------------------------
# The layers
# ---------------------------------------------------------------------------

def _generator(transformer, military, barriers=None, roads=()):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    g = np.full((N, N), 40.0, dtype=np.float32)
    g[0, 0] = 0.0
    gen = EnfusionProjectGenerator(
        map_name="T",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        },
        transformer=transformer, elevation_array=g,
        barrier_features=barriers, military_features=military,
    )
    gen._reset_naming_state()
    gen._road_lines_written = list(roads)
    return gen


ROAD = ({"width_m": 6.0, "highway_type": "secondary", "osm_id": 5}, [(500.0, 200.0), (500.0, 500.0)])


class TestLayers:
    def test_fence_in_barriers_and_gate_in_military_layer(self, transformer):
        coll = _fc(_base(transformer, _square(400, 400, 600, 600), osm_id=100),
                   _object(transformer, "bunker", (1000, 1000), osm_id=7))
        gen = _generator(transformer, coll, roads=[ROAD])
        barriers = gen._generate_barriers_layer()
        assert barriers and "// military 100 | military_fence" in barriers
        runs = [r for r in gen.barrier_result["runs"] if r.kind == "military_fence"]
        assert runs and sum(len(r.pieces) for r in runs) > 20
        layer = gen._generate_military_layer()
        assert layer is not None
        g = cfg.BAR_GATE
        assert f'{g.cls} : "{{{g.guid}}}{g.path}"' in layer
        assert "gate | BarGate_01 | base 100" in layer
        assert "guard_post | " in layer and "bunker | " in layer
        assert sum(gen.military_counts.values()) == 3
        block = gen.military_block()
        assert block["bases"] == 1 and block["fenced"] == 1 and block["fence_runs"] >= 1
        assert block["placed"]["BarGate_01"] == 1 and not block["failed"]

    def test_trees_keep_off_what_was_placed(self, transformer):
        coll = _fc(_object(transformer, "bunker", (1000, 1000), osm_id=7))
        gen = _generator(transformer, coll)
        before = len(gen._clear_ground)
        gen._generate_military_layer()
        assert len(gen._clear_ground) == before + 1

    def test_nothing_without_military(self, transformer):
        for coll in (None, _fc(), _fc(_base(transformer, _square(400, 400, 600, 600),
                                             military="training_area"))):
            gen = _generator(transformer, coll, roads=[ROAD])
            assert gen._generate_barriers_layer() is None
            assert gen._generate_military_layer() is None
            assert gen.military_counts == {}
        assert _generator(transformer, None).military_block() is None

    def test_mapped_fence_is_not_doubled(self, transformer):
        fence = {"type": "Feature",
                 "geometry": {"type": "LineString", "coordinates": [
                     list(transformer.local_to_wgs84(400, 380)), list(transformer.local_to_wgs84(400, 620))]},
                 "properties": {"osm_id": 9, "type": "fence", "fence_type": "chain_link"}}
        coll = _fc(_base(transformer, _square(400, 400, 600, 600), osm_id=100))
        gen = _generator(transformer, coll, barriers=_fc(fence))
        gen._generate_barriers_layer()
        mine = [r for r in gen.barrier_result["runs"] if r.kind == "military_fence"]
        assert mine
        for run in mine:
            assert min(abs(p[0] - 400.0) for p in run.points) >= cfg.MILITARY_MAPPED_BARRIER_M - 0.5
        assert gen._military_plan.bases[0].mapped_m > 200


class TestMilitaryLog:
    def test_log_line(self):
        from services.map_generator import military_log

        assert military_log({"bases": 0, "placed": {}}) is None
        msg, level = military_log({"bases": 2, "fenced": 1, "fence_runs": 3, "too_large_to_fence": 1,
                                   "placed": {"BarGate_01": 2}})
        assert level == "success" and "2 base(s), 1 fenced" in msg and "BarGate_01: 2" in msg
        assert military_log({"failed": True})[1] == "warning"


class TestReported:
    BLOCK = {"failed": False, "bases": 1, "fenced": 1, "too_large_to_fence": 0, "fence_runs": 2,
             "fence_families": {"net_fence_03": 2}, "placed": {"BarGate_01": 1, "GuardBox_01_beige": 1},
             "skipped": {"range_no_firing_end": 1}, "layer": "Worlds/T_Layers/military.layer"}

    def test_guide_section(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator("T", {"military": self.BLOCK})._military_section()
        assert "Step 5.1k: Military areas" in guide
        assert "1 `BarGate_01`" in guide and "`net_fence_03`" in guide
        assert "range no firing end" in guide
        assert SetupGuideGenerator("T", {})._military_section() == ""
        failed = SetupGuideGenerator("T", {"military": {"failed": True}})._military_section()
        assert "not placed" in failed

    def test_manifest_only_with_a_base_and_valid(self):
        import json
        from pathlib import Path

        from services.import_manifest import build_import_manifest
        from tests.test_import_manifest import _validate

        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        manifest = build_import_manifest("T", {"military": self.BLOCK}, [], [])
        assert manifest["military"]["detected"] is True
        assert manifest["military"]["placed"]["BarGate_01"] == 1
        assert _validate(json.loads(json.dumps(manifest)), schema) == []
        assert "military" not in build_import_manifest("T", {}, [], [])


class TestByteIdentical:
    def test_project_without_a_base_is_unchanged(self, transformer, tmp_path):
        """A map whose military features hold nothing placeable (a training
        area, a range with no firing end) writes the same files, byte for
        byte, as a map without the category."""
        fence = {"type": "Feature",
                 "geometry": {"type": "LineString", "coordinates": [
                     list(transformer.local_to_wgs84(300, 300)), list(transformer.local_to_wgs84(360, 300))]},
                 "properties": {"osm_id": 9, "type": "fence", "fence_type": ""}}
        nothing = _fc(_base(transformer, _square(800, 800, 1000, 1000), military="training_area"),
                      _object(transformer, "range", [(1200, 1200), (1200, 1500)], osm_id=4,
                              geom="LineString"))
        outs = []
        for i, coll in enumerate((None, nothing)):
            gen = _generator(transformer, coll, barriers=_fc(fence), roads=[ROAD])
            out = tmp_path / str(i)
            files = gen.generate_all(out)
            assert "military.layer" not in files and "barriers.layer" in files
            assert gen.military_block() is None or coll is not None
            outs.append(out)
        a = sorted(p.relative_to(outs[0]) for p in outs[0].rglob("*") if p.is_file())
        b = sorted(p.relative_to(outs[1]) for p in outs[1].rglob("*") if p.is_file())
        assert a == b and a
        for rel in a:
            assert (outs[0] / rel).read_bytes() == (outs[1] / rel).read_bytes(), rel
