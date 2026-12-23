"""#736: football pitches get a goal in the middle of each short side
(services.football_pitches)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

import config.land_use_sites as cfg
import tests.test_forest_planter as T
from services.football_pitches import football_pitches, is_football, plan_football_pitch
from services.land_use_sites import FOOTBALL, local_to_world, plan_sites, site_entities, sites_summary
from tests.test_land_use_sites_566 import _entities

PITCH = box(0, 0, 105, 65)
TURNED = affinity.rotate(box(200, 200, 305, 265), 33)


def _feature(poly, osm_id=1, **props):
    return {"type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [list(poly.exterior.coords)]},
            "properties": {"type": "pitch", "sport": "soccer", "osm_id": osm_id, **props}}


def _find(*features, bounds=(1000.0, 1000.0)):
    return football_pitches({"features": list(features)}, lambda g: g, bounds)


def _goals(poly, **kw):
    return plan_football_pitch("football_pitch 1", poly, **kw).objects


def test_the_goal_is_its_measured_row():
    path = Path(__file__).parent / "fixtures" / "football_736_measured.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    row = {r["ref"]: r for r in rows}[cfg.GOAL_POST.reference]
    assert row["created"] and row["class"] == cfg.GOAL_POST.cls
    assert bool(row["relative_y"]) is cfg.GOAL_POST.relative_y is False
    assert np.allclose(row["mins"], cfg.GOAL_POST.mins, atol=1e-3)
    assert np.allclose(row["maxs"], cfg.GOAL_POST.maxs, atol=1e-3)


class TestWhichPitches:
    @pytest.mark.parametrize("sport,yes", [
        ("soccer", True), ("soccer;ice_skating", True), ("american_football; Soccer", True),
        ("american_football", False), ("beach_soccer", False), ("tennis", False), ("", False),
    ])
    def test_the_sport(self, sport, yes):
        assert is_football({"type": "pitch", "sport": sport}) is yes

    def test_only_a_pitch(self):
        assert not is_football({"type": "track", "sport": "soccer"})

    def test_the_size(self):
        found, stats = _find(
            _feature(box(0, 0, 50, 39), 1), _feature(box(100, 0, 150, 41), 2),
            _feature(box(200, 0, 330, 91), 3), _feature(box(400, 0, 530, 93), 4))
        assert [key for _, key, _ in found] == ["football_pitch 2", "football_pitch 3"]
        assert stats["size"] == 2 and stats["considered"] == 4

    def test_the_shape(self):
        oval = affinity.scale(Point(50, 40).buffer(1.0), 50, 32)              # fills pi/4
        square = box(200, 0, 270, 68)
        found, stats = _find(_feature(oval, 1), _feature(square, 2), _feature(TURNED, 3))
        assert [key for _, key, _ in found] == ["football_pitch 3"]
        assert stats["shape"] == 2

    def test_one_the_terrain_cuts_is_left_out(self):
        found, stats = _find(_feature(box(-10, 10, 95, 75)), _feature(box(-500, 0, -395, 65), 2))
        assert not found and stats["edge"] == 1 and stats["considered"] == 1

    def test_touching_pitches_stay_two_and_a_small_one_across_a_big_one_goes(self):
        found, stats = _find(
            _feature(PITCH, 1), _feature(box(105, 0, 210, 65), 2), _feature(box(10, 5, 50, 60), 3))
        assert [key for _, key, _ in found] == ["football_pitch 1", "football_pitch 2"]
        assert stats["overlap"] == 1

    def test_one_pitch_mapped_twice_is_one(self):
        found, _ = _find(_feature(PITCH, 8), _feature(PITCH, 7))
        assert [key for _, key, _ in found] == ["football_pitch 7"]


class TestTheGoals:
    @pytest.mark.parametrize("pitch", [PITCH, TURNED, box(0, 0, 65, 105)])
    def test_in_the_middle_of_the_short_sides_facing_in(self, pitch):
        goals = _goals(pitch)
        assert len(goals) == 2
        rect = list(pitch.minimum_rotated_rectangle.exterior.coords)
        sides = sorted(zip(rect, rect[1:]), key=lambda e: math.dist(*e))[:2]
        middles = [Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in sides]
        for goal in goals:
            assert min(m.distance(Point(goal.x, goal.z)) for m in middles) == pytest.approx(cfg.GOAL_INSET_M)
            assert pitch.contains(goal.footprint())
            # The net (the deep side of the measured box, local -Z) is behind:
            # further from the pitch's middle than the mouth.
            net = Point(local_to_world(goal.x, goal.z, goal.yaw, 0.0, cfg.GOAL_POST.mins[2]))
            mouth = Point(local_to_world(goal.x, goal.z, goal.yaw, 0.0, cfg.GOAL_POST.maxs[2]))
            assert net.distance(pitch.centroid) > mouth.distance(pitch.centroid) + 1.4

    def test_everons_own_pair(self):
        """The facing as the base game places it: two goals of Everon
        (census 2026-12-15), position and the direction of local +Z."""
        (ax, az, af), (bx, bz, bf) = ((5015.65, 5454.69, (0.911, 0.412)), (5088.60, 5487.65, (-0.911, -0.412)))
        along = math.degrees(math.atan2(bx - ax, bz - az))
        pitch = affinity.rotate(box(-40, -30, 40, 30), 90.0 - along, origin=(0, 0))
        pitch = affinity.translate(pitch, (ax + bx) / 2, (az + bz) / 2)
        for goal in _goals(pitch):
            want = min(((ax, az, af), (bx, bz, bf)), key=lambda g: math.dist(g[:2], (goal.x, goal.z)))[2]
            a = math.radians(goal.yaw)
            assert (math.sin(a), math.cos(a)) == pytest.approx(want, abs=0.02)

    def test_a_path_or_a_fence_along_the_side_moves_the_goal_in(self):
        path = LineString([(1, -10), (1, 80)])
        near = min(_goals(PITCH, roads=[(path, 1.0)]), key=lambda g: g.x)
        assert near.footprint().distance(path) >= 1.0 + cfg.GOAL_ROAD_CLEARANCE_M - 1e-6
        fence = LineString([(0, 0), (0, 65)])
        near = min(_goals(PITCH, existing=fence), key=lambda g: g.x)
        assert near.footprint().distance(fence) >= cfg.GOAL_FENCE_CLEARANCE_M - 1e-6

    @pytest.mark.parametrize("what", ["roads", "boxes", "blocked"])
    def test_no_room_at_one_end_no_goal_at_either(self, what):
        thing = box(-5, 20, 10, 45)
        value = {"roads": [(LineString([(4, -10), (4, 80)]), 4.0)], "boxes": [thing], "blocked": thing}[what]
        assert len(_goals(PITCH)) == 2 and _goals(PITCH, **{what: value}) == []

    def test_uneven_ground_at_one_end_no_goal_at_either(self):
        assert _goals(PITCH, level=lambda o: o.x < 50) == []

    def test_back_to_back_pitches_keep_their_goals_apart(self):
        areas, _ = _find(_feature(PITCH, 1), _feature(box(104, 0, 209, 65), 2))
        plans, stats = plan_sites(areas)
        goals = [g for p in plans for g in p.objects]
        assert len(goals) == 4 and stats["football_pitches"] == 2
        for i, a in enumerate(goals):
            assert all(not a.footprint().intersects(b.footprint()) for b in goals[i + 1:])

    def test_a_pitch_gets_nothing_but_goals(self):
        plans, _ = plan_sites([(FOOTBALL, "football_pitch 1", PITCH)])
        assert [o.kind for p in plans for o in p.objects] == ["goal", "goal"]
        assert not plans[0].fence and not plans[0].plantings


def test_the_summary():
    assert sites_summary({FOOTBALL: 1, "goal": 2}) == "1 football pitch with 2 goals"
    assert "2 football pitches with 4 goals" in sites_summary({"playground": 1, "play": 3, FOOTBALL: 2, "goal": 4})


# ---------------------------------------------------------------------------
# A whole project
# ---------------------------------------------------------------------------

LAND = T._collection(
    T._poly(T._ring(0.70, 1.02, 0.80, 1.08), type="pitch", sport="soccer", osm_id=12),
    T._poly(T._ring(1.25, 1.02, 1.29, 1.05), type="playground", osm_id=13),
)
WOOD = [T._poly(T._ring(0.6, 0.98, 0.9, 1.15), leaf_type="needleleaved")]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    return T._generate(tmp_path_factory.mktemp("football736"), forest=WOOD, land_use=LAND)


class TestAProject:
    def test_two_goals_on_the_ground_beside_the_other_sites(self, project):
        gen, layers = project
        ents = _entities(layers["props"])
        goals = [e for e in ents if e["label"] == "Goal"]
        assert len(goals) == 2 and any(e["label"] == "Playground" for e in ents)
        heights = gen._built_ground()[0]
        for e in goals:
            assert e["guid"] == cfg.GOAL_POST.guid and e["cls"] == "GenericEntity"
            assert e["xyz"][1] == pytest.approx(float(heights.at(e["xyz"][0], e["xyz"][2])), abs=0.01)
        assert abs((goals[0]["yaw"] - goals[1]["yaw"]) % 360.0) == pytest.approx(180.0, abs=0.02)
        assert "issue #736" in layers["props"]
        assert gen.land_use_site_counts[FOOTBALL] == 1 and gen.land_use_site_counts["goal"] == 2

    def test_the_wood_round_it_keeps_off_the_pitch(self, project):
        gen, layers = project
        (plan,) = [p for p in gen._site_plans if p.kind == FOOTBALL]
        trees = [Point(x, z) for x, _, z in T._all_trees(layers["vegetation"])]
        near = [t for t in trees if plan.area.distance(t) < 40.0]
        assert len(near) > 50, "the wood must stand round the pitch"
        assert not any(plan.area.intersects(t) for t in near)

    def test_the_guide_says_so(self, project):
        from services.setup_guide_generator import SetupGuideGenerator

        gen, _ = project
        guide = SetupGuideGenerator("TestMap", {"land_use_sites": {"placed": gen.land_use_site_counts}})
        text = guide._land_use_site_sentence()
        assert "1 football pitch with 2 goals" in text and "props.layer" in text


def test_a_football_pitch_too_small_leaves_the_map_unchanged(tmp_path, monkeypatch):
    """No pitch gets goals: every layer is byte for byte what it was with
    the finder switched off."""
    import services.football_pitches as fp

    small = T._collection(T._poly(T._ring(0.70, 1.02, 0.74, 1.05), type="pitch", sport="soccer", osm_id=12))
    gen, on = T._generate(tmp_path, forest=[], land_use=small, name="on")
    assert gen.land_use_site_stats["football"] == {"considered": 1, "size": 1, "shape": 0, "edge": 0, "overlap": 0}
    monkeypatch.setattr(fp, "football_pitches", lambda *a, **k: ([], {"considered": 0}))
    _, off = T._generate(tmp_path, forest=[], land_use=small, name="off")
    assert on.keys() == off.keys()
    for k in on:
        assert on[k].replace("on", "off") == off[k].replace("on", "off"), k


def test_the_land_use_query_carries_what_the_goals_need():
    """Outside Sweden a pitch comes with the land-use query, not ``sites``."""
    from services.osm_service import _process_area_elements

    ring = [{"lat": 57.0, "lon": 9.0}, {"lat": 57.0, "lon": 9.0017}, {"lat": 57.0006, "lon": 9.0017},
            {"lat": 57.0006, "lon": 9.0}, {"lat": 57.0, "lon": 9.0}]
    way = {"type": "way", "id": 5, "tags": {"leisure": "pitch", "sport": "soccer"}, "geometry": ring}
    (feature,) = _process_area_elements([way], "land_use")
    assert is_football(feature["properties"]) and feature["properties"]["osm_id"] == 5
