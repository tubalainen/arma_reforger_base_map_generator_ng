"""#566: cemeteries, allotments and playgrounds get walls, graves, plots and
play equipment (services.land_use_sites, services.cemeteries,
services.allotments, services.playgrounds)."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

import config.land_use_sites as cfg
import tests.test_forest_planter as T
from services.allotments import plan_allotments
from services.cemeteries import plan_cemetery
from services.land_use_sites import (
    fence_lines, plan_sites, site_areas, site_entities, sites_summary,
)
from services.playgrounds import plan_playground

FIXTURE = Path(__file__).parent / "fixtures" / "land_use_sites_566_measured.jsonl"
ROWS = {}
for _line in FIXTURE.read_text(encoding="utf-8").splitlines():
    if _line.strip():
        _row = json.loads(_line)
        ROWS[_row["ref"]] = _row


# ---------------------------------------------------------------------------
# The prefabs are the measurement
# ---------------------------------------------------------------------------

def _measured():
    return [*cfg.GRAVE_FRAMES.values(), *cfg.GRAVE_STONES.values(), *cfg.PLAY_PIECES.values()]


def test_the_fixture_is_populated():
    assert len(ROWS) >= len(_measured()) == 19


@pytest.mark.parametrize("prefab", _measured(), ids=lambda p: p.name)
def test_every_prefab_is_its_measured_row(prefab):
    row = ROWS[prefab.reference]
    assert row["created"] and row["class"] == prefab.cls
    assert bool(row["relative_y"]) is prefab.relative_y
    assert np.allclose(row["mins"], prefab.mins, atol=1e-3)
    assert np.allclose(row["maxs"], prefab.maxs, atol=1e-3)


def test_the_shed_is_the_one_the_buildings_measured():
    from config.buildings import BUILDING_PREFAB_FOOTPRINT_M, BUILDING_PREFAB_GUIDS

    assert cfg.SHED.guid == BUILDING_PREFAB_GUIDS[cfg.SHED.path]
    w, d = BUILDING_PREFAB_FOOTPRINT_M[cfg.SHED.path]
    assert cfg.SHED.maxs[0] - cfg.SHED.mins[0] == pytest.approx(w)
    assert cfg.SHED.maxs[2] - cfg.SHED.mins[2] == pytest.approx(d)
    assert cfg.SHED.relative_y


def test_the_tables_name_only_known_prefabs():
    assert set(cfg.GRAVE_FRAME_WEIGHTS) == set(cfg.GRAVE_FRAMES)
    assert set(cfg.GRAVE_STONE_SHARE) == set(cfg.GRAVE_FRAMES) == set(cfg.GRAVE_STONE_Z_M)
    for name, stones in cfg.GRAVE_STONE_WEIGHTS.items():
        assert name in cfg.GRAVE_FRAMES and set(stones) <= set(cfg.GRAVE_STONES)
    assert set(cfg.PLAY_PIECE_WEIGHTS) == set(cfg.PLAY_PIECES)


# ---------------------------------------------------------------------------
# One populated scene, planned directly
# ---------------------------------------------------------------------------

ROAD = LineString([(-60.0, -20.0), (420.0, -20.0)])
ROADS = [(ROAD, 3.0)]
CEMETERY = Polygon([(0, 0), (120, 10), (115, 80), (-5, 70)])
CHURCH = box(50, 30, 70, 45)
POND = Point(20, 55).buffer(6)
ALLOTMENTS = box(200, 0, 280, 50)
COTTAGE = box(233, 20, 239, 25)
PLAYGROUND = box(300, 100, 330, 120)
FOOTWAY = LineString([(315, 95), (315, 125)])


@pytest.fixture(scope="module")
def cemetery():
    return plan_cemetery("cemetery 1", CEMETERY, ROADS, [CHURCH], POND)


@pytest.fixture(scope="module")
def allotments():
    return plan_allotments("allotments 2", ALLOTMENTS, ROADS, [COTTAGE])


@pytest.fixture(scope="module")
def playground():
    return plan_playground("playground 3", PLAYGROUND, ROADS + [(FOOTWAY, 1.0)], [])


def _off_road(objects, clearance):
    return all(o.footprint().distance(ROAD) >= 3.0 + clearance - 1e-6 for o in objects)


class TestCemetery:
    def test_it_has_graves_headstones_trees_and_a_wall(self, cemetery):
        assert len(cemetery.of_kind("grave")) > 100
        assert len(cemetery.of_kind("headstone")) > 50
        assert sum(len(p) for p in cemetery.plantings) > 5
        assert cemetery.fence and cemetery.family == "stone_wall_01"

    def test_nothing_on_the_church_the_road_or_the_pond(self, cemetery):
        assert cemetery.objects
        for o in cemetery.objects:
            fp = o.footprint()
            assert fp.distance(CHURCH) >= cfg.GRAVE_BUILDING_CLEARANCE_M - 1e-6
            assert not fp.intersects(POND)
        assert _off_road(cemetery.objects, cfg.GRAVE_ROAD_CLEARANCE_M)
        for planting in cemetery.plantings:
            for x, z in zip(planting.x, planting.z):
                assert not CHURCH.buffer(1.0).contains(Point(x, z))
                assert not POND.contains(Point(x, z))

    def test_the_graves_keep_off_the_wall(self, cemetery):
        wall = shapely.union_all(cemetery.fence)
        assert min(o.footprint().distance(wall) for o in cemetery.objects) \
            >= cfg.GRAVE_WALL_CLEARANCE_M - 1e-6

    def test_the_wall_opens_towards_the_road(self, cemetery):
        gate = cemetery.gate
        assert gate is not None
        wall = shapely.union_all(cemetery.fence)
        assert wall.distance(gate) >= cfg.CEMETERY_GATE_WIDTH_M / 2.0 - 0.01   # a buffered circle
        # On the side facing the road, not round the back.
        assert gate.distance(ROAD) < CEMETERY.centroid.distance(ROAD)
        # The wall runs round the rest.
        ring = CEMETERY.buffer(-cfg.CEMETERY_WALL_INSET_M, join_style="mitre").exterior
        assert wall.length == pytest.approx(ring.length - cfg.CEMETERY_GATE_WIDTH_M, rel=0.01)

    def test_a_road_through_the_wall_is_its_way_in(self):
        through = LineString([(60, -30), (60, 100)])
        plan = plan_cemetery("cemetery 9", CEMETERY, [(through, 3.0)], [], None)
        assert plan.gate is None
        assert all(o.footprint().distance(through) >= 3.0 + cfg.GRAVE_ROAD_CLEARANCE_M - 1e-6
                   for o in plan.objects)

    def test_a_mapped_wall_is_not_doubled(self):
        mapped = LineString(list(CEMETERY.exterior.coords)[:2])
        plain = plan_cemetery("cemetery 1", CEMETERY, ROADS, [], None)
        walled = plan_cemetery("cemetery 1", CEMETERY, ROADS, [], None, existing=mapped)
        assert sum(l.length for l in walled.fence) < sum(l.length for l in plain.fence) - 100
        assert all(l.distance(mapped) >= 2.9 for l in walled.fence)

    def test_far_from_any_road_there_is_no_gate(self):
        far = LineString([(0, -500), (100, -500)])
        assert plan_cemetery("cemetery 1", CEMETERY, [(far, 3.0)]).gate is None

    def test_rows_run_along_the_long_side_and_alternate(self):
        long = box(0, 0, 100, 40)
        plan = plan_cemetery("cemetery 5", long)
        graves = plan.of_kind("grave")
        yaws = {round(((g.yaw + 180) % 360) - 180) for g in graves}
        # Bearing 90 (east): the heads face north in one row, south in the next.
        assert any(abs(y) <= 2 for y in yaws) and any(abs(abs(y) - 180) <= 2 for y in yaws)
        assert all(min(abs(y), abs(abs(y) - 180)) <= cfg.GRAVE_YAW_JITTER_DEG + 0.5 for y in yaws)

    def test_a_headstone_stands_at_the_head_facing_the_grave(self, cemetery):
        graves = cemetery.of_kind("grave")
        for s in cemetery.of_kind("headstone"):
            g = min(graves, key=lambda g: math.hypot(g.x - s.x, g.z - s.z))
            want = cfg.GRAVE_STONE_Z_M[g.prefab.name]
            a = math.radians(g.yaw)
            assert s.x == pytest.approx(g.x + want * math.sin(a), abs=1e-6)
            assert s.z == pytest.approx(g.z + want * math.cos(a), abs=1e-6)
            assert (s.yaw - g.yaw) % 360 == pytest.approx(180.0)

    def test_no_two_graves_overlap(self, cemetery):
        frames = [o.footprint() for o in cemetery.of_kind("grave")]
        tree = shapely.STRtree(frames)
        for i, f in enumerate(frames):
            hits = [j for j in tree.query(f) if j != i and frames[j].intersection(f).area > 1e-6]
            assert not hits

    def test_the_density_is_vanilla(self):
        plan = plan_cemetery("cemetery 6", box(0, 0, 80, 50))
        frames = [o.footprint() for o in plan.of_kind("grave")]
        ground = shapely.union_all(frames).convex_hull.buffer(4.0)
        lo, hi = cfg.GRAVE_DENSITY_PER_100M2
        assert lo <= 100.0 * len(frames) / ground.area <= hi

    def test_trees_keep_off_the_graves(self, cemetery):
        frames = shapely.union_all([o.footprint() for o in cemetery.objects])
        for planting in cemetery.plantings:
            for x, z in zip(planting.x, planting.z):
                assert frames.distance(Point(x, z)) >= cfg.CEMETERY_TREE_GRAVE_CLEARANCE_M - 1e-6

    def test_a_big_cemetery_keeps_whole_middle_rows(self):
        big = box(0, 0, 300, 200)
        plan = plan_cemetery("cemetery 7", big)
        n = len(plan.of_kind("grave"))
        assert 0 < n <= cfg.GRAVE_MAX_PER_SITE and plan.stats["capped"] > 0
        zs = [g.z for g in plan.of_kind("grave")]
        assert abs(np.mean(zs) - 100.0) < 15.0
        small = plan_cemetery("cemetery 7", big, max_graves=50)
        assert len(small.of_kind("grave")) <= 50

    def test_the_same_every_time(self, cemetery):
        again = plan_cemetery("cemetery 1", CEMETERY, ROADS, [CHURCH], POND)
        assert [(o.prefab.name, o.x, o.z, o.yaw) for o in again.objects] == \
            [(o.prefab.name, o.x, o.z, o.yaw) for o in cemetery.objects]


class TestAllotments:
    def test_plots_with_sheds_beds_and_a_fence(self, allotments):
        assert allotments.stats["plots"] >= 15
        assert len(allotments.of_kind("shed")) >= 10
        assert allotments.stats["vegetables"] > 100
        assert allotments.fence and allotments.family == "wooden_fence_01"

    def test_no_shed_on_a_plot_with_a_building(self, allotments):
        assert allotments.stats["sheds_skipped"] >= 1
        assert len(allotments.of_kind("shed")) == allotments.stats["plots"] - allotments.stats["sheds_skipped"]
        for s in allotments.of_kind("shed"):
            assert not s.footprint().intersects(COTTAGE)

    def test_nothing_on_the_cottage_or_the_road(self, allotments):
        assert _off_road(allotments.objects, cfg.ALLOTMENT_ROAD_CLEARANCE_M)
        for planting in allotments.plantings:
            for x, z in zip(planting.x, planting.z):
                assert COTTAGE.distance(Point(x, z)) >= cfg.ALLOTMENT_BED_BUILDING_M - 1e-6
                assert ROAD.distance(Point(x, z)) >= 3.0 + cfg.ALLOTMENT_ROAD_CLEARANCE_M

    def test_beds_and_sheds_stay_inside_the_fence(self, allotments):
        inner = ALLOTMENTS.buffer(-(cfg.ALLOTMENT_FENCE_INSET_M + cfg.ALLOTMENT_FENCE_CLEARANCE_M) + 1e-6)
        for s in allotments.of_kind("shed"):
            assert inner.contains(s.footprint())
        for planting in allotments.plantings:
            for x, z in zip(planting.x, planting.z):
                assert inner.contains(Point(x, z))

    def test_beds_keep_off_the_sheds(self, allotments):
        sheds = shapely.union_all([s.footprint() for s in allotments.of_kind("shed")])
        for planting in allotments.plantings:
            for x, z in zip(planting.x, planting.z):
                assert not sheds.contains(Point(x, z))

    def test_the_fence_opens_towards_the_road(self, allotments):
        gate = allotments.gate
        assert gate is not None
        fence = shapely.union_all(allotments.fence)
        assert fence.distance(gate) >= cfg.ALLOTMENT_GATE_WIDTH_M / 2.0 - 0.01
        assert gate.distance(ROAD) < ALLOTMENTS.centroid.distance(ROAD)

    def test_the_beds_hold_the_garden_vegetables(self, allotments):
        from config.gardens import GARDEN_VEGETABLES

        known = {v.kind.guid for v in GARDEN_VEGETABLES}
        assert {p.species[0].guid for p in allotments.plantings} <= known

    def test_the_plot_cap_keeps_the_middle(self):
        plan = plan_allotments("allotments 8", ALLOTMENTS, max_plots=4)
        assert plan.stats["plots"] == 4 and plan.stats["capped"] > 0

    def test_the_vegetable_cap_holds_and_the_sheds_stay(self, allotments):
        full = allotments.stats["vegetables"]
        assert full > 100, "the scene must plant enough to cap"
        cap = full // 3
        plan = plan_allotments("allotments 2", ALLOTMENTS, ROADS, [COTTAGE], max_vegetables=cap)
        planted = sum(len(p) for p in plan.plantings)
        assert 0 < planted <= cap
        assert plan.stats["vegetables"] == planted
        assert plan.stats["unplanted_plots"] > 0 and plan.stats["capped_vegetables"] > 0
        # The plots still get their sheds: the cap takes the plants only.
        assert len(plan.of_kind("shed")) == len(allotments.of_kind("shed"))

    def test_the_owners_cap(self):
        from config.land_use_sites import ALLOTMENT_MAX_VEGETABLES

        assert ALLOTMENT_MAX_VEGETABLES == 20_000


class TestPlayground:
    def test_three_to_five_pieces(self, playground):
        n = len(playground.of_kind("play"))
        assert 3 <= n <= 5
        assert len({o.prefab.name for o in playground.objects}) == n

    def test_they_keep_apart_and_off_the_path(self, playground):
        fps = [o.footprint() for o in playground.objects]
        for i, a in enumerate(fps):
            for b in fps[i + 1:]:
                assert a.distance(b) >= cfg.PLAY_CLEARANCE_M - 1e-6
            assert a.distance(FOOTWAY) >= 1.0 + cfg.PLAY_ROAD_CLEARANCE_M - 1e-6
            assert PLAYGROUND.buffer(-cfg.PLAY_EDGE_M + 1e-6).contains(a)

    def test_the_pieces_stand_a_few_metres_apart(self, playground):
        pts = [(o.x, o.z) for o in playground.objects]
        for i, (x, z) in enumerate(pts):
            nearest = min(math.hypot(x - a, z - b) for j, (a, b) in enumerate(pts) if j != i)
            assert nearest <= cfg.PLAY_STEP_M[1] + 1e-6

    def test_off_a_building(self):
        hut = box(305, 105, 325, 115)
        plan = plan_playground("playground 3", PLAYGROUND, [], [hut])
        for o in plan.objects:
            assert o.footprint().distance(hut) >= cfg.PLAY_BUILDING_CLEARANCE_M - 1e-6

    def test_a_tiny_area_gets_what_fits(self):
        plan = plan_playground("playground 4", box(0, 0, 4, 4))
        assert len(plan.objects) <= 1


# ---------------------------------------------------------------------------
# The map's areas, caps and entities
# ---------------------------------------------------------------------------

class _Heights:
    """A plane: 50 m + 0.1 m per metre east."""

    def at(self, x, z):
        return 50.0 + 0.1 * np.asarray(x, dtype=float) + 0.0 * np.asarray(z, dtype=float)


class TestTheMap:
    def test_types_and_overlaps(self):
        def poly(ring, **props):
            return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": props}

        features = {"features": [
            poly(T._ring(0, 0, 50, 50), type="cemetery", osm_id=7),
            poly(T._ring(10, 10, 40, 40), type="grave_yard", osm_id=3),
            poly(T._ring(100, 0, 150, 50), type="allotments", osm_id=5),
            poly(T._ring(200, 0, 220, 20), type="playground", osm_id=6),
            poly(T._ring(300, 0, 350, 50), type="farmland", osm_id=8),
        ]}
        areas = site_areas(features, lambda g: g, (1000.0, 1000.0))
        assert [(k, key) for k, key, _ in areas] == [
            ("allotments", "allotments 5"), ("cemetery", "cemetery 3"), ("playground", "playground 6")]

    def test_the_map_cap_leaves_later_cemeteries_walls_only(self, monkeypatch):
        import services.land_use_sites as lus

        monkeypatch.setattr(lus, "GRAVE_MAX_PER_MAP", 60)
        areas = [("cemetery", "cemetery 1", box(0, 0, 60, 40)),
                 ("cemetery", "cemetery 2", box(200, 0, 260, 40))]
        plans, stats = plan_sites(areas, ROADS)
        assert sum(len(p.of_kind("grave")) for p in plans) <= 60
        assert plans[1].fence and not plans[1].of_kind("grave")
        assert stats["capped_graves"] > 0

    def test_the_vegetable_cap_holds_over_the_map(self, monkeypatch):
        import services.land_use_sites as lus

        monkeypatch.setattr(lus, "ALLOTMENT_MAX_VEGETABLES", 300)
        areas = [("allotments", "allotments 1", box(0, 0, 80, 60)),
                 ("allotments", "allotments 2", box(200, 0, 280, 60))]
        plans, stats = plan_sites(areas, ROADS)
        planted = sum(len(p) for plan in plans for p in plan.plantings)
        assert 0 < planted <= 300
        assert stats["capped_vegetables"] > 0
        assert all(plan.of_kind("shed") for plan in plans), "capped plots keep their sheds"

    def test_a_failing_site_costs_only_itself(self, monkeypatch):
        import services.playgrounds as pg

        def boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(pg, "plan_playground", boom)
        plans, stats = plan_sites([("playground", "playground 1", PLAYGROUND),
                                   ("cemetery", "cemetery 2", CEMETERY)], ROADS)
        assert stats["failed"] == 1 and [p.key for p in plans] == ["cemetery 2"]

    def test_heights(self, cemetery, playground):
        ents = site_entities([cemetery, playground], _Heights())
        graves = [e for e in ents if e["object"].kind == "grave"]
        play = [e for e in ents if e["object"].kind == "play"]
        assert graves and play
        assert all(e["coords"][1] == 0.0 for e in graves)       # RELATIVE_Y
        for e in play:                                         # the ground at the origin
            assert e["coords"][1] == pytest.approx(50.0 + 0.1 * e["coords"][0])

    def test_a_piece_on_a_steep_slope_is_left_out(self, playground):
        class Steep:
            def at(self, x, z):
                return 50.0 + 1.0 * np.asarray(x, dtype=float)

        assert not site_entities([playground], Steep())

    def test_fence_lines_go_to_the_barrier_chain(self, cemetery, allotments, playground):
        from config.barriers import FAMILIES

        lines = fence_lines([cemetery, allotments, playground])
        kinds = {k for _, k, _, _ in lines}
        assert kinds == {"cemetery_wall", "allotment_fence"}
        assert {f for _, _, f, _ in lines} == {FAMILIES["stone_wall_01"], FAMILIES["wooden_fence_01"]}
        assert all(key.startswith(("cemetery ", "allotments ")) for _, _, _, key in lines)

    def test_the_summary(self):
        assert sites_summary({}) == ""
        text = sites_summary({"cemetery": 1, "grave": 10, "headstone": 8, "cemetery_trees": 3,
                              "playground": 2, "play": 7})
        assert "1 cemetery with 10 graves" in text and "2 playgrounds with 7 pieces" in text


# ---------------------------------------------------------------------------
# A whole project
# ---------------------------------------------------------------------------

LAND = T._collection(
    # Round the five houses of test_forest_planter (1100-1160, 1150-1180).
    T._poly(T._ring(1.06, 1.11, 1.20, 1.22), type="cemetery", osm_id=11),
    T._poly(T._ring(0.70, 1.02, 0.80, 1.08), type="allotments", osm_id=12),
    T._poly(T._ring(1.25, 1.02, 1.29, 1.05), type="playground", osm_id=13),
)
_BLOCK = re.compile(r'^(\w+) : "\{(\w+)\}([^"]+)" \{ // (\w+) \| (\w+) \| (.+)$')


def _entities(text):
    out, cur = [], None
    for line in text.splitlines():
        m = _BLOCK.match(line)
        if m:
            cur = {"cls": m[1], "guid": m[2], "path": m[3], "label": m[4], "name": m[5],
                   "site": m[6], "yaw": 0.0}
            out.append(cur)
        elif cur is not None and line.startswith(" coords "):
            cur["xyz"] = tuple(float(v) for v in line.split()[1:4])
        elif cur is not None and line.startswith(" angles "):
            cur["yaw"] = float(line.split()[2])
        elif line.startswith("}"):
            cur = None
    return out


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sites566")
    return T._generate(tmp, forest=[], land_use=LAND)


class TestAProject:
    def test_the_props_layer_holds_them(self, project):
        gen, layers = project
        ents = _entities(layers["props"])
        labels = {e["label"] for e in ents}
        assert {"Grave", "Headstone", "Shed", "Playground"} <= labels
        assert "graves with headstones" in layers["props"]
        assert gen.land_use_site_counts["grave"] > 50

    def test_nothing_stands_on_a_building_or_the_road(self, project):
        gen, layers = project
        boxes = shapely.union_all([Polygon(r) for r in gen._building_boxes])
        road = LineString([(700.0, T.ROAD_Z), (1300.0, T.ROAD_Z)])
        ents = _entities(layers["props"])
        assert len(ents) > 100
        for e in ents:
            p = Point(e["xyz"][0], e["xyz"][2])
            assert boxes.distance(p) > 1.0, e
            assert road.distance(p) > T.ROAD_WIDTH / 2.0 + 1.0, e

    def test_heights_as_written(self, project):
        gen, layers = project
        heights = gen._built_ground()[0]
        for e in _entities(layers["props"]):
            if e["label"] == "Playground":
                assert e["cls"] == "GenericEntity"
                assert e["xyz"][1] == pytest.approx(float(heights.at(e["xyz"][0], e["xyz"][2])), abs=0.01)
            else:
                assert e["xyz"][1] == 0.0

    def test_the_wall_and_the_fence_are_in_the_barriers_layer(self, project):
        _, layers = project
        heads = [l for l in layers["barriers"].splitlines() if l.startswith("PolylineShapeEntity")]
        assert any("// cemetery 11 | cemetery_wall" in h for h in heads)
        assert any("// allotments 12 | allotment_fence" in h for h in heads)
        assert "WG_StoneWall_01" in layers["barriers"] and "WG_WoodenFence_01" in layers["barriers"]
        assert "issue #566" in layers["barriers"]

    def test_the_trees_and_vegetables_stand_on_the_ground(self, project):
        gen, layers = project
        assert gen.land_use_site_counts["cemetery_trees"] > 0
        assert gen.land_use_site_counts["vegetables"] > 0
        assert "t_tilia_cordata" in layers["props"] or "t_betula_pendula" in layers["props"]

    def test_the_guide_says_so(self, project):
        from services.setup_guide_generator import SetupGuideGenerator

        gen, _ = project
        guide = SetupGuideGenerator("TestMap", {"land_use_sites": {"placed": gen.land_use_site_counts}})
        text = guide._land_use_site_sentence()
        assert "1 cemetery with" in text and "props.layer" in text and "barriers.layer" in text
        assert SetupGuideGenerator("TestMap", {})._land_use_site_sentence() == ""


def test_a_map_without_them_is_unchanged(tmp_path):
    """No cemetery, allotment or playground: every layer is byte for byte
    what it was with the feature switched off."""
    farmland = T._collection(T._poly(T._ring(0.70, 1.02, 0.80, 1.08), type="farmland", osm_id=21))

    def run(name, on):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        real = EnfusionProjectGenerator.__init__

        def init(self, *a, **k):
            real(self, *a, **k)
            self.plant_land_use_sites = on

        EnfusionProjectGenerator.__init__ = init
        try:
            return T._generate(tmp_path, forest=[], land_use=farmland, name=name)
        finally:
            EnfusionProjectGenerator.__init__ = real

    gen_on, on = run("on", True)
    _, off = run("off", False)
    assert on.keys() == off.keys()
    for k in on:
        assert on[k] == off[k], k
    assert gen_on.land_use_site_counts == {}


def test_switched_off_there_is_nothing(tmp_path, monkeypatch):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    real = EnfusionProjectGenerator.__init__

    def init(self, *a, **k):
        real(self, *a, **k)
        self.plant_land_use_sites = False

    monkeypatch.setattr(EnfusionProjectGenerator, "__init__", init)
    gen, layers = T._generate(tmp_path, forest=[], land_use=LAND)
    assert not _entities(layers["props"])
    assert "cemetery_wall" not in layers.get("barriers", "")


# ---------------------------------------------------------------------------
# Where the areas come from: #565's OSM ``sites`` category (services.sites
# .merge_sites), also on a Swedish (Marktäcke) map. Contract tests: the
# types it gives are the ones site_kind reads.
# ---------------------------------------------------------------------------

def _way(osm_id, tags, x0=15.002, z0=58.002, d=0.002):
    ring = [(x0, z0), (x0 + d, z0), (x0 + d, z0 + d), (x0, z0 + d), (x0, z0)]
    return {"type": "way", "id": osm_id, "tags": tags,
            "geometry": [{"lon": x, "lat": z} for x, z in ring]}


class TestTheOsmSites:
    @pytest.mark.parametrize("tags, kind", [
        ({"landuse": "cemetery"}, "cemetery"),
        ({"amenity": "grave_yard", "religion": "christian"}, "cemetery"),
        ({"landuse": "allotments"}, "allotments"),
        ({"leisure": "playground", "surface": "sand"}, "playground"),
    ])
    def test_each_kind_becomes_its_site_type(self, tags, kind):
        from services.osm_service import _matches_category, _process_site_elements

        assert _matches_category("sites", "way", tags)
        feats = _process_site_elements([_way(7, tags)])
        assert [f["properties"]["type"] for f in feats] == [kind]

    @pytest.mark.parametrize("tags", [{"landuse": "residential"}, {"leisure": "park"}, {"amenity": "school"}])
    def test_nothing_else(self, tags):
        from services.osm_service import _matches_category

        assert not _matches_category("sites", "way", tags)

    def test_the_selectors_ask_for_them(self):
        from services.osm_service import CATEGORY_SELECTORS

        body = " ".join(CATEGORY_SELECTORS["sites"])
        for want in ("cemetery", "allotments", "grave_yard", "playground"):
            assert want in body


class TestTheSwedishPath:
    @pytest.fixture
    def marktacke(self, monkeypatch):
        import services.lantmateriet.hydrografi_service as hydro
        import services.lantmateriet.marktacke_service as markt
        import tests.test_degraded_run as D

        housing = {"type": "Feature", "properties": {"type": "residential"},
                   "geometry": {"type": "Polygon", "coordinates": [[[15.0, 58.0], [15.01, 58.0],
                                                                    [15.01, 58.01], [15.0, 58.0]]]}}

        async def water(bbox, job=None):
            return {"type": "FeatureCollection", "features": []}

        async def land_cover(bbox, job=None):
            return {"forests": {"type": "FeatureCollection", "features": []},
                    "land_use": {"type": "FeatureCollection", "features": [housing]},
                    "water": {"type": "FeatureCollection", "features": []}}

        monkeypatch.setattr(hydro, "fetch_lantmateriet_water", water)
        monkeypatch.setattr(markt, "fetch_lantmateriet_land_cover", land_cover)
        D._lm_buildings(monkeypatch, ok=True)
        return D

    @pytest.mark.asyncio
    async def test_the_osm_sites_join_the_marktacke_land_use(self, marktacke, monkeypatch, tmp_path):
        import services.osm_service as osm_service
        from services.map_generator import _fetch_features_sweden

        D = marktacke
        elements = [D.ROAD_WAY, _way(11, {"landuse": "cemetery"}), _way(12, {"amenity": "grave_yard"}),
                    _way(13, {"leisure": "playground"})]

        async def fake_probe(job=None, country=None):
            return []

        async def fake_query(query, max_retries=2, job=None, endpoints=None, http_timeout=0,
                             query_type="features"):
            return {"elements": elements}

        monkeypatch.setattr(osm_service, "probe_overpass_mirrors", fake_probe)
        monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
        job = D._job()
        result = await _fetch_features_sweden(D.BBOX, tmp_path, job)
        types = sorted(f["properties"]["type"] for f in result["land_use"]["features"])
        assert types == ["cemetery", "cemetery", "playground", "residential"]

    @pytest.mark.asyncio
    async def test_none_mapped_leaves_marktacke_alone(self, marktacke, monkeypatch, tmp_path):
        import services.osm_service as osm_service
        from services.map_generator import _fetch_features_sweden

        D = marktacke

        async def fake_probe(job=None, country=None):
            return []

        async def fake_query(query, max_retries=2, job=None, endpoints=None, http_timeout=0,
                             query_type="features"):
            return {"elements": [D.ROAD_WAY]}

        monkeypatch.setattr(osm_service, "probe_overpass_mirrors", fake_probe)
        monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
        job = D._job()
        result = await _fetch_features_sweden(D.BBOX, tmp_path, job)
        assert [f["properties"]["type"] for f in result["land_use"]["features"]] == ["residential"]
