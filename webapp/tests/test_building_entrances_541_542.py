"""Issues #541 and #542: an SFP house's door can be reached, and it faces
the road.

#541: the villa ``sfp_house_01_*`` has its only outside door 1.5 m up a bare
concrete plinth, with no steps. It is set into the ground until the sill is
one step up, and the ground under it is levelled on its high side too, so
that the floor stays above the grass.

#542: of the two yaws that lay a prefab along its OSM outline, a house with
a measured entrance takes the one that turns that entrance to its road.

The entrance table in config.buildings is held to the raw Workbench walk in
``fixtures/sfp_entrances_541.json`` (door frames, windows, sills).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import buildings as B  # noqa: E402
from config.buildings import (  # noqa: E402
    BUILDING_DOOR_STEP_M,
    BUILDING_PREFAB_CENTRE_M,
    BUILDING_PREFAB_ENTRANCE,
    BUILDING_PREFAB_FOUNDATION_M,
    BUILDING_FLOOR_CLEARANCE_M,
    BUILDING_PREFAB_FLOOR_M,
    BUILDING_PREFAB_SINK_M,
    building_floor_above_origin_m,
    building_front_yaw,
    building_layer_y,
    local_to_world,
    prefab_placement_offset,
)
from services import building_pads  # noqa: E402
from services.building_fronts import face_buildings_to_roads  # noqa: E402
from services.building_pads import level_building_pads, place_building, seat_buildings  # noqa: E402

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "sfp_entrances_541.json").read_text(encoding="utf-8")
)
VILLA = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"
VILLA_YELLOW = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Yellow.et"
HOUSE04 = "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et"
COTTAGE = "Prefabs/Structures/Houses/BIS_Retex/SFP_Retex_House_Wooden_E_1I01.et"
VILLAGE_HOUSE = (
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
)

CELL = 2.0
SIZE = 257


# ---------------------------------------------------------------------------
# The entrance table against the measurement
# ---------------------------------------------------------------------------

def _wall_planes(prefab: dict) -> dict[str, float]:
    """The outside wall planes of a measured prefab, from its windows:
    windows turned to face +-X stand in an X wall, the others in a Z wall."""
    xs = [w["origin"][0] for w in prefab["windows"] if abs(abs(w["yaw"]) - 90.0) < 1.0]
    zs = [w["origin"][2] for w in prefab["windows"] if abs(abs(w["yaw"]) - 90.0) >= 1.0]
    return {"-X": min(xs), "+X": max(xs), "-Z": min(zs), "+Z": max(zs)}


def _outside_doors(prefab: dict, tolerance: float = 0.2) -> list[tuple[str, dict]]:
    """``(side, door)`` for every door in the plane of an outside wall."""
    planes = _wall_planes(prefab)
    out = []
    for door in prefab["doors"]:
        x, _, z = door["origin"]
        for side, plane in planes.items():
            coord = x if side.endswith("X") else z
            if abs(coord - plane) <= tolerance:
                out.append((side, door))
    return out


def test_the_villa_has_one_outside_door_on_its_plus_x_side_1_5_m_up():
    villa = FIXTURE["prefabs"][VILLA_YELLOW]
    assert len(villa["doors"]) >= 5                          # presence first
    outside = _outside_doors(villa)
    assert {side for side, _ in outside} == {"+X"}
    sills = [door["sill"] for _, door in outside]
    assert BUILDING_PREFAB_ENTRANCE[VILLA_YELLOW][0] == 90.0  # +X
    # The door leaf's foot (the floor); the frame reaches 0.1 m lower.
    assert max(sills) == pytest.approx(BUILDING_PREFAB_ENTRANCE[VILLA_YELLOW][1], abs=0.02)
    # The colours and the _Alt trims are the same model.
    alt = FIXTURE["prefabs"]["Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red_Alt_01.et"]
    assert alt["doors"] == villa["doors"]


def test_house04_enters_through_its_porch_on_the_minus_z_side():
    house = FIXTURE["prefabs"][HOUSE04]
    porch_doors = [d for d in house["doors"] if d["depth"] == 2]
    assert porch_doors                                       # presence first
    porch = min(porch_doors, key=lambda d: d["origin"][2])
    # The porch door is the furthest -Z door, beyond the house's own wall.
    assert porch["origin"][2] < _wall_planes(house)["-Z"] - 1.0
    assert BUILDING_PREFAB_ENTRANCE[HOUSE04][0] == 180.0
    assert porch["sill"] == pytest.approx(BUILDING_PREFAB_ENTRANCE[HOUSE04][1], abs=0.02)


def test_the_cottage_sill_is_the_measured_one():
    cottage = FIXTURE["prefabs"][COTTAGE]
    assert min(d["sill"] for d in cottage["doors"]) == pytest.approx(
        BUILDING_PREFAB_ENTRANCE[COTTAGE][1], abs=0.02)


def test_every_catalogued_pack_house_has_an_entrance_and_only_the_villa_sinks():
    # SFP Objects; the other pack's are in test_object_pack_scandi.py (#766).
    sfp = {p for p, key in B.BUILDING_PREFAB_ADDON.items() if key == "sfp_objects"}
    houses = [p for p in sfp if "/Houses/" in p]
    assert len(houses) == 9                                  # 6 villas, 2 House04, cottage
    # #578 added the base game's shops, pubs and kiosks (test_shops_578).
    assert set(houses) == {p for p in BUILDING_PREFAB_ENTRANCE if p in sfp}
    assert set(houses) <= set(BUILDING_PREFAB_ENTRANCE)
    assert set(BUILDING_PREFAB_SINK_M) == {p for p in houses if "House01" in p}
    for path, sink in BUILDING_PREFAB_SINK_M.items():
        assert BUILDING_PREFAB_ENTRANCE[path][1] - sink == pytest.approx(BUILDING_DOOR_STEP_M)


# ---------------------------------------------------------------------------
# #541: the layer sets the villa down
# ---------------------------------------------------------------------------

def test_the_villa_is_written_one_step_below_its_sill():
    assert building_layer_y(VILLA, 123.0) == pytest.approx(-1.25)
    assert building_layer_y(HOUSE04, 123.0) == 0.0
    assert building_layer_y(COTTAGE, 123.0) == 0.0
    assert building_layer_y(VILLAGE_HOUSE, 123.0) == 0.0


def test_the_sunk_villas_floor_is_0_15_m_up_in_the_floor_rule():
    """The #540 rule keeps the ground under a floor; for the villa that floor
    is its measured 1.40 m less the 1.25 m it is set down, and its foundation
    reaches the sink further down."""
    assert building_floor_above_origin_m(VILLA) == pytest.approx(0.15)
    foundation, floor = building_pads._seat(VILLA)
    assert floor == pytest.approx(0.15)
    # Its pads are still judged on its own foundation, not the sink's depth:
    # see the door-side test below.
    assert foundation == pytest.approx(BUILDING_PREFAB_FOUNDATION_M[VILLA])
    for path, sink in BUILDING_PREFAB_SINK_M.items():   # never under the ground
        assert BUILDING_PREFAB_FLOOR_M[path] - sink >= BUILDING_FLOOR_CLEARANCE_M
    # Prefabs with steps are not touched by the sink.
    assert building_pads._seat(HOUSE04)[1] == building_floor_above_origin_m(HOUSE04)


def test_setting_the_villa_down_never_opens_ground_under_it():
    """#309's promise, in the layer's own terms: the bottom of the model
    (origin less foundation) only goes down."""
    for path, sink in BUILDING_PREFAB_SINK_M.items():
        assert sink > 0
        bottom = building_layer_y(path, 0.0) - BUILDING_PREFAB_FOUNDATION_M[path]
        assert bottom < -BUILDING_PREFAB_FOUNDATION_M[path]


# ---------------------------------------------------------------------------
# #542: the yaw that turns the entrance to the road
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("road, expected", [
    (90.0, 0.0),        # road east: the villa's +X already faces it
    (270.0, 180.0),     # road west: half a turn
    (100.0, 0.0),
    (250.0, 180.0),
    (0.0, 0.0),         # road off the gable: either long side as good, keep
    (180.0, 0.0),
])
def test_the_villa_turns_its_plus_x_door_to_the_road(road, expected):
    assert building_front_yaw(VILLA, 0.0, road) == expected


@pytest.mark.parametrize("road, expected", [
    (180.0, 0.0),       # House04's porch is on -Z: at yaw 0 it faces south
    (0.0, 180.0),
    (90.0, 0.0),        # off the gable: keep
])
def test_house04_turns_its_porch_to_the_road(road, expected):
    assert building_front_yaw(HOUSE04, 0.0, road) == expected


def test_a_half_turn_is_the_only_change_and_unmeasured_prefabs_keep_their_yaw():
    for yaw in (0.0, 37.5, 123.0, 179.9):
        for road in range(0, 360, 15):
            out = building_front_yaw(VILLA, yaw, float(road))
            assert min(abs(out - yaw), abs(abs(out - yaw) - 180.0)) < 0.01
    assert building_front_yaw(VILLAGE_HOUSE, 30.0, 210.0) == 30.0
    assert building_front_yaw(VILLA, 30.0, None) == 30.0


def test_the_half_turn_keeps_the_box_where_the_outline_is():
    """The box centre is the footprint centroid either way round; only the
    origin moves (the villa's is 2.8 m off its box centre)."""
    for yaw in (12.0, 192.0):
        east, north = prefab_placement_offset(VILLA, yaw)
        cx, cz = BUILDING_PREFAB_CENTRE_M[VILLA]
        assert (east, north) == pytest.approx(local_to_world(cx, cz, yaw))
    a = prefab_placement_offset(VILLA, 12.0)
    b = prefab_placement_offset(VILLA, 192.0)
    assert a == pytest.approx((-b[0], -b[1]))


# ---------------------------------------------------------------------------
# #542: houses turned to the nearest access road
# ---------------------------------------------------------------------------

LAT = 58.0
M_LON = 111320.0 * math.cos(math.radians(LAT))
M_LAT = 110540.0


def _lonlat(east_m: float, north_m: float) -> list[float]:
    return [15.0 + east_m / M_LON, LAT + north_m / M_LAT]


def _road(points_m, highway="residential") -> dict:
    return {"type": "Feature", "properties": {"highway": highway},
            "geometry": {"type": "LineString", "coordinates": [_lonlat(*p) for p in points_m]}}


def _house(prefab, east_m=0.0, north_m=0.0, rotation=0.0, osm_id=1) -> dict:
    return {"osm_id": osm_id, "center": _lonlat(east_m, north_m),
            "enfusion_prefab": prefab, "rotation_deg": rotation}


def test_houses_turn_their_door_to_the_road_beside_them():
    # A north-south village street 20 m west of a row of villas laid north
    # (yaw 0: the long side along the street, the door on the +X = east side).
    street = _road([(-20.0, -200.0), (-20.0, 200.0)])
    houses = [_house(VILLA, 0.0, n, osm_id=i) for i, n in enumerate((-60, -30, 0, 30, 60))]
    houses.append(_house(HOUSE04, 0.0, 100.0, rotation=90.0, osm_id=99))
    stats = face_buildings_to_roads(houses, {"features": [street]})
    assert stats == {"houses": 6, "with_road": 6, "turned": 5}
    for house in houses[:5]:
        assert house["rotation_deg"] == 180.0          # +X now points west
        assert house["road_bearing_deg"] == pytest.approx(270.0, abs=0.5)
        front = (house["rotation_deg"] + 90.0) % 360.0
        assert front == pytest.approx(270.0)
    # House04 at yaw 90 has its porch (-Z) to bearing 270 already: kept.
    assert houses[5]["rotation_deg"] == 90.0


def test_a_house_already_facing_its_road_is_left_alone():
    street = _road([(25.0, -100.0), (25.0, 100.0)])
    house = _house(VILLA)
    stats = face_buildings_to_roads([house], {"features": [street]})
    assert stats["with_road"] == 1 and stats["turned"] == 0
    assert house["rotation_deg"] == 0.0


def test_footpaths_and_far_roads_do_not_count_and_other_buildings_are_untouched():
    path = _road([(-5.0, -100.0), (-5.0, 100.0)], highway="footway")
    far = _road([(-400.0, -100.0), (-400.0, 100.0)])
    villa = _house(VILLA)
    church = _house(VILLAGE_HOUSE, 0.0, 30.0, rotation=40.0, osm_id=2)
    stats = face_buildings_to_roads([villa, church], {"features": [path, far]})
    assert stats == {"houses": 1, "with_road": 0, "turned": 0}
    assert villa["rotation_deg"] == 0.0 and church["rotation_deg"] == 40.0
    # The driveway counts: service roads are how a house is reached.
    drive = _road([(-12.0, 0.0), (-40.0, 0.0)], highway="service")
    stats = face_buildings_to_roads([villa], {"features": [path, far, drive]})
    assert stats["turned"] == 1 and villa["rotation_deg"] == 180.0


def test_no_roads_or_no_houses_change_nothing():
    villa = _house(VILLA)
    assert face_buildings_to_roads([villa], None)["turned"] == 0
    assert face_buildings_to_roads([], {"features": []})["houses"] == 0
    assert villa["rotation_deg"] == 0.0


def test_the_pipeline_step_turns_the_extracted_houses():
    """Through step_extract_buildings, on a Swedish pack map: a villa-sized
    outline east of a street gets its door towards it."""
    from services.map_generator import step_extract_buildings

    w, d = 10.0, 15.6               # a box the villa fits, long north-south
    ring = [_lonlat(x, z) for x, z in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2),
                                         (-w / 2, d / 2), (-w / 2, -d / 2))]
    osm_data = {
        "buildings": {"type": "FeatureCollection", "features": [{
            "type": "Feature",
            "properties": {"osm_id": 7, "building_type": "house"},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        }]},
        "roads": {"type": "FeatureCollection", "features": [
            _road([(-25.0, -100.0), (-25.0, 100.0)]),
        ]},
    }
    out = step_extract_buildings(osm_data, "SE", None, "sfp_objects")
    (house,) = out["buildings"]
    assert house["enfusion_prefab"] in BUILDING_PREFAB_ENTRANCE       # presence first
    front = (house["rotation_deg"] + BUILDING_PREFAB_ENTRANCE[house["enfusion_prefab"]][0]) % 360
    miss = min(abs(front - 270.0), 360.0 - abs(front - 270.0))
    assert miss < 10.0
    assert out["stats"]["entrances"]["with_road"] == 1


# ---------------------------------------------------------------------------
# #541 + #540: a sunk villa keeps the ground under its floor
# ---------------------------------------------------------------------------

class _Transformer:
    def transform_points(self, points, elevation_array=None):
        out = []
        for p in points:
            x, z = round(p["x"] * 1000, 3), round(p["y"] * 1000, 3)
            out.append({"x": x, "y": 0.0, "z": z})
        return out


def _slope(per_m_east: float, per_m_north: float = 0.0, base: float = 50.0) -> np.ndarray:
    cols = np.arange(SIZE) * CELL
    north = ((SIZE - 1) - np.arange(SIZE)) * CELL
    return (base + per_m_east * cols[None, :] + per_m_north * north[:, None]).astype(np.float64)


def _building(prefab, x, z, rotation=0.0, osm_id=1) -> dict:
    return {"center": [x / 1000.0, z / 1000.0], "enfusion_prefab": prefab,
            "rotation_deg": rotation, "building_type": "house", "name": "",
            "osm_id": osm_id, "prefab_category": "Building_House",
            "footprint_box_m": [15.9, 10.8], "footprint_bbox_m2": 172.0,
            "footprint_bearing_deg": 0.0}


def _height_at(elevation, x, z) -> float:
    return building_pads._bilinear(elevation, x / CELL, (SIZE - 1) - z / CELL)


def _ground_over_floor(elevation, building) -> float:
    """Metres the highest ground inside the villa's box stands above its
    floor, from the origin and yaw the layer writes (sampled on its own
    0.25 m grid, not through building_pads): > -0.05 m is ground the #540
    rule would call in the floor, > 0 ground through it."""
    placed = place_building(building, _Transformer())
    ox, oz = placed.origin
    floor = _height_at(elevation, ox, oz) + building_layer_y(placed.prefab, 0.0) \
        + BUILDING_PREFAB_FLOOR_M[placed.prefab]
    hw, hd = placed.half_size
    highest = -math.inf
    for lx in np.arange(-hw, hw + 1e-9, 0.25):
        for lz in np.arange(-hd, hd + 1e-9, 0.25):
            east, north = local_to_world(float(lx), float(lz), placed.yaw_deg)
            highest = max(highest, _height_at(elevation, placed.centre_x + east,
                                              placed.centre_z + north))
    return highest - floor


def test_the_rise_rule_is_live_ground_that_rises_alone_triggers_a_pad():
    """Flat ground to the west of the villa's origin and a bank rising to the
    east under its far wall: nothing falls below its 0.15 m foundation, so
    #309 alone cuts no pad, but once it is set down the bank stands in its
    floor (#540's rule, the villa's floor 0.15 m up)."""
    villa = _building(VILLA, 200.0, 250.0)
    origin_x = place_building(villa, _Transformer()).origin[0]
    cols = np.arange(SIZE) * CELL
    ground = 50.0 + np.maximum(cols - (origin_x + 1.0), 0.0)[None, :] * 0.08 + np.zeros((SIZE, 1))
    assert _ground_over_floor(ground, villa) > 0.2          # the case is real
    out, stats = level_building_pads(ground, [villa], _Transformer(), CELL)
    assert stats["levelled"] == 1 and stats["made_worse"] == 0 and stats["floor_buried"] == 0
    assert _ground_over_floor(out, villa) <= -BUILDING_FLOOR_CLEARANCE_M + 0.02


def test_a_neighbours_pad_may_not_bury_a_sunk_villas_floor():
    """A villa on flat ground needs no pad. Uphill of it, 2 m from its box, a
    house on a slope gets one whose apron reaches under the villa's eaves and
    wall: the higher claim would win there and put ground over its sill."""
    villa = _building(VILLA, 200.0, 250.0)
    house = _building(HOUSE04, 200.0 + 10.8 / 2 + 2.0 + 12.5 / 2 + 2.77, 250.0, osm_id=2)
    cols = np.arange(SIZE) * CELL
    edge = 200.0 + 2.77 + 10.8 / 2           # the villa box's east edge (x)
    ground = 50.0 + np.maximum(cols - edge, 0.0)[None, :] * 0.25 + np.zeros((SIZE, 1))
    assert _ground_over_floor(ground, villa) <= -BUILDING_FLOOR_CLEARANCE_M         # seated alone
    out, stats = seat_buildings(ground, [villa, house], _Transformer(), CELL)
    assert stats["made_worse"] == 0
    assert villa["enfusion_prefab"] == VILLA                # it keeps its place
    assert _ground_over_floor(out, villa) <= -BUILDING_FLOOR_CLEARANCE_M + 0.02


def test_a_sunk_villa_with_ground_through_its_floor_falls_back_to_the_base_game():
    """Too steep to level (more than the 3 m cap of cut or fill): the villa
    is not left with the hill inside it; the base game's house stands there."""
    ground = _slope(0.45)
    villa = _building(VILLA, 200.0, 250.0)
    out, stats = seat_buildings(ground, [villa], _Transformer(), CELL)
    assert stats["fell_back"] == 1
    assert villa["enfusion_prefab"] not in BUILDING_PREFAB_SINK_M
    assert villa["object_pack_fallback"] == VILLA


def test_no_sunk_villa_in_a_rough_town_ends_with_ground_over_its_sill():
    rng = np.random.default_rng(541)
    ground = _slope(0.03, -0.02) + rng.normal(0.0, 0.25, (SIZE, SIZE)).cumsum(axis=1) * 0.02
    villas = [
        _building(VILLA_YELLOW if i % 2 else VILLA, 60.0 + (i % 6) * 22.0,
                  60.0 + (i // 6) * 28.0, rotation=float(rng.integers(0, 360)), osm_id=i)
        for i in range(30)
    ]
    out, stats = seat_buildings(ground, villas, _Transformer(), CELL)
    left = [v for v in villas if v["enfusion_prefab"] in BUILDING_PREFAB_SINK_M]
    assert len(left) > 15                                   # the test has something to check
    assert stats["made_worse"] == 0
    for villa in left:
        assert _ground_over_floor(out, villa) <= -BUILDING_FLOOR_CLEARANCE_M + 0.02


def test_ground_in_a_sunk_villas_floor_alone_sends_it_back_to_the_base_game():
    """Flat to the west, a bank too steep to level rising to the east under
    its far wall: no ground falls away from it (its foundation is not
    reached), so only the floor rule can call it unseated (#541 + #540)."""
    villa = _building(VILLA, 200.0, 250.0)
    origin_x = place_building(villa, _Transformer()).origin[0]
    cols = np.arange(SIZE) * CELL
    ground = 50.0 + np.maximum(cols - (origin_x - 6.0), 0.0)[None, :] * 0.9 + np.zeros((SIZE, 1))
    assert _ground_over_floor(ground, villa) > 1.0          # the case is real
    _, alone = level_building_pads(ground, [dict(villa)], _Transformer(), CELL)
    assert alone["floor_buried"] == 1 and alone["made_worse"] == 0
    out, stats = seat_buildings(ground, [villa], _Transformer(), CELL)
    assert stats["fell_back"] == 1
    assert villa["object_pack_fallback"] == VILLA


def test_ground_falling_away_at_the_door_still_gets_a_pad():
    """The other side of the kink bank: ground falls 12 % east from a metre
    past the villa's origin, under its +X door. The sunk villa reaches 1.40 m
    down, but a pad must still be cut or the door is a metre up again."""
    villa = _building(VILLA, 200.0, 250.0)
    placed = place_building(villa, _Transformer())
    ox, oz = placed.origin
    cols = np.arange(SIZE) * CELL
    ground = 50.0 - np.maximum(cols - (ox + 1.0), 0.0)[None, :] * 0.12 + np.zeros((SIZE, 1))
    cx, cz = BUILDING_PREFAB_CENTRE_M[VILLA]
    door = [d for d in FIXTURE["prefabs"][VILLA_YELLOW]["doors"]
            if d["origin"][0] > 6.5 and d["sill"] > 1.0][0]["origin"]
    east, north = local_to_world(door[0] - cx + 0.5, door[2] - cz, placed.yaw_deg)

    def sill_over_door_ground(elevation):
        sill = _height_at(elevation, ox, oz) + building_layer_y(VILLA, 0.0) \
            + BUILDING_PREFAB_ENTRANCE[VILLA][1]
        return sill - _height_at(elevation, placed.centre_x + east, placed.centre_z + north)

    assert sill_over_door_ground(ground) > 0.8              # the case is real
    out, stats = level_building_pads(ground, [villa], _Transformer(), CELL)
    assert stats["levelled"] == 1 and stats["made_worse"] == 0
    assert sill_over_door_ground(out) == pytest.approx(BUILDING_DOOR_STEP_M, abs=0.05)
