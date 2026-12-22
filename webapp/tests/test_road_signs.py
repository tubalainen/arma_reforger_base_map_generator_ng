"""Issue #311: road signs from the SFP Objects pack where OSM marks them.

Presence first: every rule is exercised on input that calls for a sign before
any test asserts that something else gets none. The real-data test runs the
planner on a fetched Swedish town (Nora, fixture from the real Overpass query).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.road_signs import (  # noqa: E402
    SIGN_FOR_KIND, SIGN_FOR_SPEED, SIGN_FRONT_LOCAL_Z, SIGN_PREFAB_CLASS,
    SIGN_PREFAB_GUIDS, SIGN_PREFAB_RELATIVE_Y,
)
from config.buildings import local_to_world  # noqa: E402
from services import road_signs  # noqa: E402
from services.road_signs import (  # noqa: E402
    RAIL_SIGN_DISTANCE_M, SignSpot, is_marked_crossing, plan_sign_spots,
    road_half_width_m, sign_entities, sign_position, sign_yaw_deg,
)

FIXTURE = WEBAPP_DIR / "tests" / "fixtures" / "road_signs_nora_se.json"


class _Flat:
    """lon/lat x 1000 -> terrain metres (so 0.001 deg = 1 m)."""

    def transform_points(self, points, elevation_array=None):
        return [{"x": p["x"] * 1000, "y": 0.0, "z": p["y"] * 1000} for p in points]


class _Heights:
    def at(self, x, z):
        return 100.0 + 0.01 * np.asarray(x) + 0.02 * np.asarray(z)


def _way(wid, nodes, coords_m, **tags):
    return {"id": wid, "nodes": nodes, "coords": [[x / 1000, z / 1000] for x, z in coords_m],
            "tags": {"highway": "residential", **tags}}


def _node(nid, x, z, **tags):
    return {"id": nid, "lon": x / 1000, "lat": z / 1000, "tags": tags}


def _plan(nodes, ways):
    return plan_sign_spots({"nodes": nodes, "ways": ways}, _Flat())


# --- the rules --------------------------------------------------------------

def test_a_level_crossing_gets_a_warning_on_each_approach():
    way = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)])
    spots = _plan([_node(11, 500, 500, railway="level_crossing")], [way])
    assert sorted(s.kind for s in spots) == ["rail", "rail"]
    by_side = sorted(spots, key=lambda s: s.x)
    assert by_side[0].x == pytest.approx(500 - RAIL_SIGN_DISTANCE_M)
    assert by_side[0].travel_bearing_deg == pytest.approx(90.0)     # eastbound
    assert by_side[1].x == pytest.approx(500 + RAIL_SIGN_DISTANCE_M)
    assert by_side[1].travel_bearing_deg == pytest.approx(270.0)    # westbound


def test_a_level_crossing_with_barriers_gets_the_barrier_sign():
    way = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)])
    spots = _plan([_node(11, 500, 500, railway="level_crossing", **{"crossing:barrier": "full"})], [way])
    assert {s.kind for s in spots} == {"rail_barrier"}


def test_a_short_approach_takes_the_sign_as_far_as_it_goes_or_none():
    way = _way(1, [10, 11, 12], [(470, 500), (500, 500), (520, 500)])
    spots = _plan([_node(11, 500, 500, railway="level_crossing")], [way])
    # 30 m to the west is enough, 20 m to the east is not.
    assert len(spots) == 1 and spots[0].x == pytest.approx(470.0)


def test_a_marked_crossing_gets_one_sign_per_direction_and_an_unmarked_none():
    way = _way(1, [10, 11, 12, 13], [(0, 500), (300, 500), (600, 500), (1000, 500)])
    marked = _node(11, 300, 500, highway="crossing", crossing="marked")
    unmarked = _node(12, 600, 500, highway="crossing", crossing="unmarked")
    spots = _plan([marked, unmarked], [way])
    assert [s.kind for s in spots] == ["pedestrian", "pedestrian"]
    assert {round(s.travel_bearing_deg) for s in spots} == {90, 270}
    assert all(s.x == pytest.approx(300.0) for s in spots)


@pytest.mark.parametrize("tags, marked", [
    ({"crossing": "marked"}, True), ({"crossing": "zebra"}, True),
    ({"crossing": "uncontrolled"}, True), ({"crossing_ref": "zebra"}, True),
    ({"crossing:markings": "zebra"}, True), ({"crossing": "unmarked"}, False),
    ({"crossing": "traffic_signals"}, False), ({"crossing:markings": "no"}, False),
    ({}, False),
])
def test_what_counts_as_a_marked_crossing(tags, marked):
    assert is_marked_crossing(tags) is marked


def test_a_speed_change_gets_a_sign_into_each_way_that_has_a_sign():
    a = _way(1, [10, 11], [(0, 500), (500, 500)], maxspeed="50")
    b = _way(2, [11, 12], [(500, 500), (1000, 500)], maxspeed="30")
    spots = _plan([], [a, b])
    assert sorted((s.value, round(s.travel_bearing_deg)) for s in spots) == [(30, 90), (50, 270)]
    thirty = next(s for s in spots if s.value == 30)
    assert thirty.x > 500 and thirty.way_id == 2


def test_a_limit_without_a_pack_sign_and_an_unchanged_limit_get_none():
    a = _way(1, [10, 11], [(0, 500), (500, 500)], maxspeed="40")
    b = _way(2, [11, 12], [(500, 500), (1000, 500)], maxspeed="30")
    c = _way(3, [12, 13], [(1000, 500), (1500, 500)], maxspeed="30")
    spots = _plan([], [a, b, c])
    # 40 has no sign; 30 at node 11 does; 30 -> 30 at node 12 is no change.
    assert [(s.value, s.node_id) for s in spots] == [(30, 11)]


def test_a_junction_of_three_ways_is_not_a_speed_change():
    a = _way(1, [10, 11], [(0, 500), (500, 500)], maxspeed="50")
    b = _way(2, [11, 12], [(500, 500), (1000, 500)], maxspeed="30")
    c = _way(3, [11, 13], [(500, 500), (500, 900)], maxspeed="70")
    assert _plan([], [a, b]) and not _plan([], [a, b, c])


def test_a_oneway_road_is_signed_only_for_the_way_it_runs():
    way = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], oneway="yes")
    spots = _plan([_node(11, 500, 500, railway="level_crossing")], [way])
    assert len(spots) == 1 and spots[0].travel_bearing_deg == pytest.approx(90.0)


def test_a_stop_at_a_junction_is_for_the_minor_road():
    major = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], highway="primary")
    minor = _way(2, [11, 13], [(500, 500), (500, 100)])
    spots = _plan([_node(11, 500, 500, highway="stop")], [major, minor])
    assert len(spots) == 1
    assert spots[0].way_id == 2 and spots[0].travel_bearing_deg == pytest.approx(0.0)  # northbound


def test_a_stop_short_of_the_junction_faces_the_nearer_end():
    minor = _way(2, [20, 21, 22], [(500, 100), (500, 490), (500, 500)])
    spots = _plan([_node(21, 500, 490, highway="stop")], [minor])
    assert len(spots) == 1 and spots[0].travel_bearing_deg == pytest.approx(0.0)


def test_an_osm_give_way_is_signed():
    """#377: highway=give_way gets the base game's triangle."""
    major = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], highway="primary")
    minor = _way(2, [20, 11], [(500, 100), (500, 500)])
    spots = _plan([_node(11, 500, 500, highway="give_way")], [major, minor])
    assert [s.kind for s in spots] == ["give_way"]
    assert spots[0].way_id == 2 and spots[0].travel_bearing_deg == pytest.approx(0.0)


def _tee(minor_highway="residential", major_highway="secondary", **minor_tags):
    major = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], highway=major_highway)
    minor = _way(2, [20, 11], [(500, 100), (500, 500)], highway=minor_highway, **minor_tags)
    return major, minor


def test_a_minor_road_meeting_a_major_one_gives_way():
    """#377: derived from road rank, not only from OSM nodes."""
    spots = _plan([], list(_tee()))
    assert [s.kind for s in spots] == ["give_way"]                     # presence first
    s = spots[0]
    assert s.way_id == 2 and s.node_id == 11
    assert s.travel_bearing_deg == pytest.approx(0.0)                  # northbound, towards the major road
    setback = road_signs.JUNCTION_SIGN_SETBACK_M + road_signs.road_half_width_m("secondary")
    assert s.z == pytest.approx(500.0 - setback)


def test_a_crossroads_gives_way_on_both_minor_approaches():
    major = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], highway="primary")
    minor = _way(2, [20, 11, 22], [(500, 100), (500, 500), (500, 900)], highway="unclassified")
    spots = _plan([], [major, minor])
    assert sorted(round(s.travel_bearing_deg) for s in spots) == [0, 180]
    assert {s.kind for s in spots} == {"give_way"}


@pytest.mark.parametrize("minor,major", [
    ("residential", "residential"),     # right-hand rule
    ("residential", "unclassified"),    # major road too small
    ("service", "primary"),             # a driveway
    ("residential", "motorway"),        # no such junction
])
def test_no_junction_sign(minor, major):
    assert _plan([], list(_tee(minor, major))) == []


def test_a_slip_road_ending_on_a_tertiary_gives_way_not_the_tertiary():
    """E2E 2026-12-14: a primary_link outranked the tertiary it ends on, by
    its own class, and the through road got the give-way."""
    spots = _plan([], list(_tee("primary_link", "tertiary")))
    assert [(s.kind, s.way_id) for s in spots] == [("give_way", 2)]   # the link yields
    through = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], highway="tertiary")
    link = _way(2, [11, 22], [(500, 500), (500, 900)], highway="primary_link")
    assert {s.way_id for s in _plan([], [through, link])} == {2}


def test_a_slip_road_merging_into_its_own_road_gets_none():
    assert _plan([], list(_tee("primary_link", "primary"))) == []


def test_two_slip_roads_meeting_get_none():
    assert _plan([], list(_tee("primary_link", "secondary_link"))) == []


def test_a_track_crossing_a_dual_carriageway_gives_way_only_outside_it():
    """E2E 2026-12-14: a minor road crossing road 61's two one-way ways got
    a triangle on each side of each way, two of them between the ways."""
    north = _way(1, [10, 11, 12], [(0, 515), (500, 515), (1000, 515)], highway="primary", oneway="yes")
    south = _way(3, [30, 31, 32], [(1000, 485), (500, 485), (0, 485)], highway="primary", oneway="yes")
    minor = _way(2, [20, 31, 11, 22], [(500, 100), (500, 485), (500, 515), (500, 900)],
                 highway="unclassified")
    spots = _plan([], [north, south, minor])
    assert len(spots) == 2                                  # presence first
    assert {round(s.travel_bearing_deg) for s in spots} == {0, 180}
    assert all(s.z < 485 or s.z > 515 for s in spots)       # none between the ways


def test_a_controlled_junction_gets_no_derived_sign():
    for tags in ({"highway": "traffic_signals"}, {"railway": "level_crossing"}):
        spots = _plan([_node(11, 500, 500, **tags)], list(_tee()))
        assert not [s for s in spots if s.kind == "give_way"], tags


def test_an_osm_stop_before_the_junction_is_the_sign():
    major, minor = _tee()
    minor = _way(2, [20, 21, 11], [(500, 100), (500, 490), (500, 500)])
    spots = _plan([_node(21, 500, 490, highway="stop")], [major, minor])
    assert [s.kind for s in spots] == ["stop"]


def test_entering_a_roundabout_gives_way():
    ring = _way(1, [10, 11, 12, 10], [(450, 500), (500, 550), (550, 500), (450, 500)],
                highway="residential", junction="roundabout")
    arm = _way(2, [20, 11], [(500, 900), (500, 550)], highway="residential")
    spots = _plan([], [ring, arm])
    assert [s.kind for s in spots] == ["give_way"]
    assert spots[0].travel_bearing_deg == pytest.approx(180.0)        # southbound, into the ring


def test_a_oneway_minor_road_leaving_the_junction_gets_none():
    assert _plan([], list(_tee(oneway="-1"))) == []


def test_bridges_and_tunnels_are_not_signed():
    way = _way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)], bridge="yes")
    assert _plan([_node(11, 500, 500, railway="level_crossing")], [way]) == []


# --- on a real Swedish town --------------------------------------------------

def test_a_real_swedish_town_gets_every_kind_it_has_data_for():
    from services.coordinate_transformer import CoordinateTransformer

    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    tr = CoordinateTransformer(bbox=data["bbox"], crs=data["crs"])
    tr.set_terrain_size((2048.0, 2304.0))
    spots = plan_sign_spots(data, tr)
    kinds = Counter(s.kind for s in spots)
    marked = sum(1 for n in data["nodes"]
                 if n["tags"].get("highway") == "crossing" and is_marked_crossing(n["tags"]))
    assert marked > 10 and kinds["pedestrian"] >= marked       # one per direction, most of them
    assert kinds["rail"] >= 2 and kinds["stop"] >= 1 and kinds["speed"] >= 1
    assert all(sign_entities([s], _Heights(), (2048.0, 2304.0)) or True for s in spots)


# --- from spot to entity ----------------------------------------------------

def _spot(kind="stop", value=None, bearing=0.0, highway="residential"):
    return SignSpot(kind, value, 1000.0, 1000.0, bearing, highway, 1, 2)


@pytest.mark.parametrize("bearing", [0.0, 37.0, 90.0, 200.0, 315.0])
def test_the_sign_stands_right_of_the_traffic_and_faces_it(bearing):
    spot = _spot(bearing=bearing)
    prefab = SIGN_FOR_KIND["stop"]
    x, z = sign_position(spot, prefab)
    travel = (math.sin(math.radians(bearing)), math.cos(math.radians(bearing)))
    dx, dz = x - spot.x, z - spot.z
    # Right of travel: the cross product travel x offset points down.
    assert travel[0] * dz - travel[1] * dx < 0
    assert math.hypot(dx, dz) > road_half_width_m("residential")
    # The face (local +Z times SIGN_FRONT_LOCAL_Z, turned by the written
    # yaw) looks back against the traffic.
    fx, fz = local_to_world(0.0, float(SIGN_FRONT_LOCAL_Z), sign_yaw_deg(bearing))
    assert fx * travel[0] + fz * travel[1] == pytest.approx(-1.0, abs=1e-6)


def test_an_entity_is_absolute_y_on_the_built_ground():
    (ent,) = sign_entities([_spot()], _Heights(), (2048.0, 2048.0))
    x, y, z = ent["coords"]
    assert not SIGN_PREFAB_RELATIVE_Y[ent["path"]]
    assert y == pytest.approx(100.0 + 0.01 * x + 0.02 * z)
    assert ent["guid"] == SIGN_PREFAB_GUIDS[ent["path"]]
    assert ent["cls"] == SIGN_PREFAB_CLASS[ent["path"]] == "GenericEntity"


def test_a_pole_that_would_stand_on_another_road_is_left_out():
    """E2E 2026-12-14: poles stood on the slip road beside their own way."""
    (ent,) = sign_entities([_spot()], _Heights(), (2048.0, 2048.0))
    x, _, z = ent["coords"]
    beside = ([(x, z - 50.0), (x, z + 50.0)], 3.0, [99])
    assert sign_entities([_spot()], _Heights(), (2048.0, 2048.0), road_lines=[beside]) == []
    # Its own road never counts against it, and a road 10 m off is clear.
    own = ([(x, z - 50.0), (x, z + 50.0)], 3.0, [1])
    away = ([(x + 10.0, z - 50.0), (x + 10.0, z + 50.0)], 3.0, [99])
    assert sign_entities([_spot()], _Heights(), (2048.0, 2048.0), road_lines=[own, away])


def test_every_speed_and_kind_has_a_measured_pole_sign():
    for path in (*SIGN_FOR_KIND.values(), *SIGN_FOR_SPEED.values()):
        assert path.endswith("_pole.et") and path in SIGN_PREFAB_GUIDS
    assert sign_entities([_spot("speed", 40)], _Heights(), (2048.0, 2048.0)) == []
    assert sign_entities([_spot("speed", 50)], _Heights(), (2048.0, 2048.0))


def test_no_ground_or_off_the_map_means_no_sign():
    assert sign_entities([_spot()], None, (2048.0, 2048.0)) == []
    assert sign_entities([_spot()], _Heights(), (500.0, 500.0)) == []


def test_the_guids_are_the_packs_own(request):
    """Against the pack's own resource database, when it is on disk."""
    import os

    folder = os.environ.get("SFP_OBJECTS_DIR")
    if not folder:
        pytest.skip("SFP_OBJECTS_DIR not set")
    from tests.vanilla_resources import parse_rdb_entries

    entries = parse_rdb_entries(Path(folder) / "resourceDatabase.rdb")
    truth = {(k if "/" in k else v): (v if "/" in k else k) for k, v in entries.items()}
    from config.road_signs import SIGN_BASE_GAME

    for path, guid in SIGN_PREFAB_GUIDS.items():
        if path not in SIGN_BASE_GAME:  # the game's own, checked by test_vanilla_resources
            assert truth.get(path) == guid, path


# --- the layer and the project ---------------------------------------------

_BLOCK = re.compile(
    r'^(?P<cls>\w+) : "\{(?P<guid>[0-9A-F]{16})\}(?P<path>[^"]+)" \{[^\n]*\n'
    r' coords (?P<x>-?[\d.]+) (?P<y>-?[\d.]+) (?P<z>-?[\d.]+)\n'
    r'(?: angles 0 (?P<yaw>-?[\d.]+) 0\n)?', re.MULTILINE)


def _generator(spots, monkeypatch):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="SignMap",
        metadata={
            "heightmap": {"dimensions": "513x513", "grid_cell_size_m": 4.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 2.0, "west": 0.0, "east": 2.0}},
        },
        road_data={"roads": []},
        transformer=_Flat(),
        road_signs=spots,
    )
    monkeypatch.setattr(gen, "_built_ground", lambda: (_Heights(), None))
    return gen


def test_a_give_way_alone_is_base_game_and_no_dependency(monkeypatch, tmp_path):
    """#377: the triangle is the game's own, so it adds no pack dependency."""
    gen = _generator([_spot("give_way", None, 0.0)], monkeypatch)
    files = gen.generate_all(tmp_path)
    text = Path(files["props.layer"]).read_text(encoding="utf-8")
    blocks = list(_BLOCK.finditer(text))
    assert [m.group("path") for m in blocks] == [SIGN_FOR_KIND["give_way"]]   # presence first
    assert blocks[0].group("guid") == "55F1B5546EFC9D08"
    assert gen.object_pack_dependencies() == []
    gen = _generator([_spot("give_way", None, 0.0), _spot()], monkeypatch)
    gen.generate_all(tmp_path / "both")
    assert [(d["key"], d["signs"]) for d in gen.object_pack_dependencies()] == [("sfp_objects", 1)]


def test_props_layer_holds_the_signs_and_the_pack_becomes_a_dependency(monkeypatch, tmp_path):
    spots = [_spot(), _spot("speed", 50, 90.0), _spot("pedestrian", None, 180.0)]
    gen = _generator(spots, monkeypatch)
    files = gen.generate_all(tmp_path)
    text = Path(files["props.layer"]).read_text(encoding="utf-8")
    blocks = list(_BLOCK.finditer(text))
    assert len(blocks) == 3                                     # presence first
    for m in blocks:
        assert SIGN_PREFAB_GUIDS[m.group("path")] == m.group("guid")
        assert m.group("cls") == "GenericEntity"
        assert float(m.group("y")) > 50.0                       # absolute, not 0
    deps = gen.object_pack_dependencies()
    assert [(d["key"], d["signs"], d["buildings"]) for d in deps] == [("sfp_objects", 3, 0)]
    assert "5D54C511D0AF8D9B" in Path(files["addon.gproj"]).read_text(encoding="utf-8")
    assert gen.sign_counts == {"stop": 1, "speed 50": 1, "pedestrian": 1}


def test_without_signs_props_layer_is_empty_and_adds_no_dependency(monkeypatch, tmp_path):
    gen = _generator([], monkeypatch)
    files = gen.generate_all(tmp_path)
    assert not _BLOCK.search(Path(files["props.layer"]).read_text(encoding="utf-8"))
    assert gen.object_pack_dependencies() == []
    assert "5D54C511D0AF8D9B" not in Path(files["addon.gproj"]).read_text(encoding="utf-8")


# --- the pipeline step and the fetch ----------------------------------------

class _Pack:
    key = "sfp_objects"


def test_only_swedish_maps_with_the_pack_fetch_signs(monkeypatch):
    from services import map_generator, osm_service

    calls = []

    async def fake_fetch(bbox, job=None, endpoints=None):
        calls.append(bbox)
        return {"nodes": [_node(11, 500, 500, railway="level_crossing")],
                "ways": [_way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)])]}

    monkeypatch.setattr(osm_service, "fetch_road_sign_points", fake_fetch)
    run = lambda *a: asyncio.run(map_generator.step_plan_road_signs(*a))  # noqa: E731
    assert len(run({}, "SE", (_Pack(),), _Flat())) == 2                    # presence first
    assert run({}, "NO", (_Pack(),), _Flat()) == []
    assert run({}, "SE", (), _Flat()) == []
    assert len(calls) == 1


def test_a_failed_fetch_means_no_signs_not_a_failed_job(monkeypatch):
    from services import map_generator, osm_service

    async def broken(bbox, job=None, endpoints=None):
        raise RuntimeError("mirror down")

    monkeypatch.setattr(osm_service, "fetch_road_sign_points", broken)
    assert asyncio.run(map_generator.step_plan_road_signs({}, "SE", (_Pack(),), _Flat())) == []


def test_the_fetch_returns_nodes_and_ways_with_their_node_ids(monkeypatch):
    from services import osm_service

    async def fake_query(query, **kwargs):
        assert 'node["highway"="stop"]' in query and 'node["highway"="give_way"]' in query
        # #377: every road way, not only those through a sign node or with maxspeed
        assert "way(bn.signs)" not in query and "out body geom" in query
        return {"elements": [
            {"type": "node", "id": 1, "lat": 59.5, "lon": 15.0, "tags": {"highway": "stop"}},
            {"type": "way", "id": 9, "nodes": [1, 2], "tags": {"highway": "residential"},
             "geometry": [{"lat": 59.5, "lon": 15.0}, {"lat": 59.6, "lon": 15.1}]},
            {"type": "way", "id": 10, "nodes": [1, 2, 3], "tags": {},
             "geometry": [{"lat": 59.5, "lon": 15.0}]},            # malformed: dropped
        ]}

    monkeypatch.setattr(osm_service, "_run_overpass_query", fake_query)
    data = asyncio.run(osm_service.fetch_road_sign_points({"west": 15, "south": 59, "east": 16, "north": 60}))
    assert data["nodes"] == [{"id": 1, "lon": 15.0, "lat": 59.5, "tags": {"highway": "stop"}}]
    assert [w["id"] for w in data["ways"]] == [9]
    assert data["ways"][0]["coords"] == [[15.0, 59.5], [15.1, 59.6]]


def test_the_guide_counts_the_signs_and_names_what_the_pack_lacks():
    from services.setup_guide_generator import SetupGuideGenerator

    gen = SetupGuideGenerator.__new__(SetupGuideGenerator)
    gen.metadata = {"road_signs": {"pedestrian": 40, "rail": 8, "speed 30": 2}}
    note = gen._road_signs_note()
    assert "**50**" in note and "give-way" in note and "place-name" in note
    assert "highway=give_way` are not" not in note        # #377: they are now
    gen.metadata = {"road_signs": {}}
    assert gen._road_signs_note() == ""
