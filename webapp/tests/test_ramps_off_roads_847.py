"""#847: a villa's garage ramp and front steps keep off the roads where the
ground falls away from the floor and they come out of it."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import shapely

from config import houses_off_roads as rules
from config.buildings import BUILDING_PREFAB_FOOTPRINT_M, building_yaw_deg
from config.scandi_objects import VILLA_BRICK, VILLA_YELLOW
from services.building_pads import base_fallback, place_building
from services.houses_off_roads import built_roads, clear_roads_of_houses, clear_roads_of_houses_step
from services.ramps_off_roads import DemGround, showing_parts
from tests.test_houses_off_roads_843 import STREET_Y, _at, _houses, _roads, _street, _way, tr  # noqa: F401

PACK = ("scandi_objects",)


def level(x, z):
    return np.full(np.shape(x), 20.0)


def falls_south(x, z):
    """Falls 15 % towards the street."""
    return 20.0 + 0.15 * (np.asarray(z) - STREET_Y)


def _villa(y, x=300.0, prefab=VILLA_BRICK):
    house, = _houses(("detached", x, y, 20, 11))
    house["enfusion_prefab"] = prefab
    house["rotation_deg"] = building_yaw_deg(prefab, float(house.get("footprint_bearing_deg") or 0.0))
    return house


def _over(house, roads, tr, ground, car_only=False):
    """Area of the villa's showing parts on the roads' own reach."""
    if house["enfusion_prefab"] not in rules.ENTRY_PARTS:
        return 0.0
    parts = [p for p in showing_parts(
        house["enfusion_prefab"], house["rotation_deg"], _at(house, tr), ground)[0] if p is not None]
    return sum(p.intersection(r.line.buffer(r.reach, cap_style="flat")).area
               for p in parts for r in built_roads(roads, tr) if r.car or not car_only)


def _without_847(houses, roads, tr):
    houses = copy.deepcopy(houses)
    clear_roads_of_houses(houses, roads, tr, packs=PACK)
    return houses


# The villa's wall 0.2 m from the street's edge: its box is clear.
Y = STREET_Y + 2.5 + 0.2 + BUILDING_PREFAB_FOOTPRINT_M[VILLA_BRICK][1] / 2


def test_the_parts_lie_where_the_game_has_them():
    """The addon's list has the villa with its child parts at z -12.486 to
    12.147; the ramp is on the +X end, the steps on the -X end, on both
    sides. A cliff on each side brings them out whole."""
    from config.buildings import BUILDING_PREFAB_CENTRE_M

    cx, cz = BUILDING_PREFAB_CENTRE_M[VILLA_BRICK]
    parts = showing_parts(VILLA_BRICK, 0.0, (cx, cz),
                          lambda x, z: np.where(np.abs(np.asarray(z)) > 4.0, -9.0, 0.0))[0]
    bounds = [p.bounds for p in parts]
    assert min(b[1] for b in bounds) == pytest.approx(-12.486, abs=0.2)
    assert max(b[3] for b in bounds) == pytest.approx(12.147, abs=0.2)
    assert [round((b[0] + b[2]) / 2, 1) for b in bounds] == [6.5, 6.5, -4.0, -4.0]
    # Turned as the engine turns it: at yaw 90 its +X end points south.
    east, north = shapely.centroid(showing_parts(
        VILLA_BRICK, 90.0, (0.0, 0.0), lambda x, z: np.where(np.abs(np.asarray(x)) > 4.0, -9.0, 0.0))[0][0]).coords[0]
    assert north < -6 and east > 5


def test_nothing_shows_and_nothing_changes_on_a_level_plot(tr):
    houses, roads = [_villa(Y)], _roads(_street())
    was = _without_847(houses, roads, tr)
    assert all(p is None for p in showing_parts(VILLA_BRICK, 0.0, _at(houses[0], tr), level)[0])
    clear_roads_of_houses(houses, roads, tr, packs=PACK, ground=level)
    assert houses == was


def test_without_heights_nothing_changes(tr):
    def broken(x, z):
        raise ValueError("no such file")

    for ground in (broken, lambda x, z: np.full(np.shape(x), np.nan)):
        houses, roads = [_villa(Y)], _roads(_street())
        was = _without_847(houses, roads, tr)
        clear_roads_of_houses(houses, roads, tr, packs=PACK, ground=ground)
        assert houses == was


def test_the_ramp_over_the_street_moves_the_villa_back(tr):
    houses, roads = [_villa(Y)], _roads(_street())
    before = _at(houses[0], tr)
    assert _over(houses[0], roads, tr, falls_south) > 1.0
    stats = clear_roads_of_houses(houses, roads, tr, packs=PACK, ground=falls_south)
    assert (stats["ramps_on_roads"], stats["ramps_moved"], stats["ramps_kept"]) == (1, 1, 0)
    assert (stats["on_roads"], stats["dropped"]) == (0, 0)
    assert _over(houses[0], roads, tr, falls_south) < 0.05
    assert houses[0]["enfusion_prefab"] == VILLA_BRICK
    assert 0 < np.hypot(*(_at(houses[0], tr) - before)) <= rules.MAX_SHIFT_M
    assert houses[0]["off_roads"] == "moved"


def test_a_half_turn_comes_first_where_it_is_enough(tr):
    """A lane ends beside the ramp's end of the villa; the steps' end is free,
    and the steps reach less far."""
    villa = _villa(Y)
    x, y = _at(villa, tr)
    lane = _way([(306.5, Y - 30), (306.5, Y - 6.5)])        # below the ramp, at the +X end
    houses, roads = [villa], _roads(lane)
    yaw = float(villa["rotation_deg"])
    assert _over(villa, roads, tr, falls_south) > 0.5
    stats = clear_roads_of_houses(houses, roads, tr, packs=PACK, ground=falls_south)
    assert stats["ramps_turned"] == 1
    assert (float(houses[0]["rotation_deg"]) - yaw) % 360 == pytest.approx(180)
    assert np.allclose(_at(houses[0], tr), (x, y), atol=0.01)
    assert _over(houses[0], roads, tr, falls_south) < 0.05
    assert place_building(houses[0], tr).yaw_deg == pytest.approx((yaw + 180) % 360, abs=0.06)


def _hemmed_in():
    """Streets all round, too near for a move; the villa's box is clear."""
    return _roads(_street(), _way([(100, Y + 8.4), (500, Y + 8.4)], osm_id=2))


def test_another_model_where_there_is_no_room(tr):
    houses, roads = [_villa(Y)], _hemmed_in()
    stats = clear_roads_of_houses(houses, roads, tr, packs=(*PACK, "sfp_objects"), ground=falls_south)
    assert (stats["ramps_swapped"], stats["dropped"]) == (1, 0)
    assert houses[0]["enfusion_prefab"] not in rules.ENTRY_PARTS.keys() | rules.OTHER_MODELS_WITH_PARTS
    assert houses[0]["off_roads"] == "swapped"


def test_no_house_is_left_out_for_its_ramp(tr):
    villa = _villa(Y)
    villa["row_count"] = 2          # a house in a row is never swapped or moved
    houses, roads = [villa], _hemmed_in()
    was = _without_847(houses, roads, tr)
    stats = clear_roads_of_houses(houses, roads, tr, packs=PACK, ground=falls_south)
    assert (stats["ramps_on_roads"], stats["ramps_kept"], stats["dropped"]) == (1, 1, 0)
    assert houses == was


def test_the_ground_is_read_from_the_download(tr):
    """A plane in another CRS than the terrain's, read where it is asked."""
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds


    west, south, east, north = 17.20, 59.245, 17.24, 59.27
    lon = west + (np.arange(400) + 0.5) * (east - west) / 400
    lat = north - (np.arange(500) + 0.5) * (north - south) / 500
    data = (1000 * (lon[None, :] - west) + 2000 * (lat[:, None] - south)).astype("float32")
    with MemoryFile() as f:
        with f.open(driver="GTiff", width=400, height=500, count=1, dtype="float32", crs="EPSG:4326",
                    transform=from_bounds(west, south, east, north, 400, 500), nodata=-9999) as d:
            d.write(data, 1)
        raw = f.read()
    x, z = np.array([[10.0, 300.0]]), np.array([[20.0, 900.0]])
    got = DemGround(raw, tr)(x, z)
    want = [1000 * (lo - west) + 2000 * (la - south)
            for lo, la in (tr.local_to_wgs84(10.0, 20.0), tr.local_to_wgs84(300.0, 900.0))]
    assert got.shape == (1, 2) and np.allclose(got[0], want, atol=0.01)
    assert np.isnan(DemGround(raw, tr)(np.array([90000.0]), np.array([0.0])))[0]


def test_no_villa_gets_a_model_with_other_parts():
    """The list holds every pack building with a part outside its box, by the
    packs' own bounds."""
    import json
    from pathlib import Path

    from config.buildings import BUILDING_PREFAB_FOOTPRINT_M as CATALOGUE

    found = set()
    for name in ("scandi", "sfp"):
        path = Path(__file__).parent / "fixtures" / f"object_pack_{name}_objects.json"
        for prefab, b in json.loads(path.read_text(encoding="utf8"))["prefabs"].items():
            if prefab in CATALOGUE and any(
                    b["mins"][k] - b["tree_mins"][k] > 1 or b["tree_maxs"][k] - b["maxs"][k] > 1
                    for k in (0, 2)):
                found.add(prefab)
    assert found == set(rules.VILLAS) | rules.OTHER_MODELS_WITH_PARTS


def test_the_step_counts_and_logs_it(tr):
    class Falls:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __call__(self, x, z):
            return falls_south(x, z)

    class Job:
        lines: list = []

        def add_log(self, text, *_):
            self.lines.append(text)

    features = {"buildings": [_villa(Y, prefab=VILLA_YELLOW)], "stats": {}}
    clear_roads_of_houses_step(features, _roads(_street()), tr, Job(), packs=PACK, ground=Falls())
    assert features["stats"]["off_roads"]["ramps_on_roads"] == 1
    assert "changes" not in features["stats"]["off_roads"]
    assert any("garage ramp" in line for line in Job.lines)


# ---------------------------------------------------------------------------
# The base game's house a pack house becomes on a steep plot
# ---------------------------------------------------------------------------

SFP_HOUSE = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_White.et"


def _pack_house(y):
    """Its stand-in has its steps to the north and south."""
    house, = _houses(("detached", 300, y, 10, 13))
    house["enfusion_prefab"], house["rotation_deg"] = SFP_HOUSE, 0.0
    house["road_fallback"] = [rules.STAND_IN, 90.0]
    return house


def _stand_in_on(house, roads, tr, ground):
    prefab, yaw = base_fallback(house)
    assert prefab == rules.STAND_IN
    parts = [p for p in showing_parts(prefab, yaw, _at(house, tr), ground)[0] if p is not None]
    return sum(p.intersection(r.line.buffer(r.reach, cap_style="flat")).area
               for p in parts for r in built_roads(roads, tr))


# The pack house's gable 0.4 m onto the street, which is let be.
YS = STREET_Y + 2.5 - 0.4 + BUILDING_PREFAB_FOOTPRINT_M[SFP_HOUSE][1] / 2


def steep(x, z):
    return 20.0 + 0.3 * (np.asarray(z) - STREET_Y)


def test_the_stand_ins_steps_lie_where_the_game_has_them():
    """On both sides along X, at z 4.24: the sockets and the stairs' own
    length of 5.38 m, brought out by a cliff on each side."""
    from config.buildings import BUILDING_PREFAB_CENTRE_M

    parts = showing_parts(rules.STAND_IN, 0.0, BUILDING_PREFAB_CENTRE_M[rules.STAND_IN],
                          lambda x, z: np.where(np.abs(np.asarray(x)) > 4.0, -9.0, 0.0))[0]
    west, east = (p.bounds for p in parts)
    assert west[0] == pytest.approx(-4.58 - 5.38, abs=0.2)
    assert east[2] == pytest.approx(4.32 + 5.38, abs=0.2)
    assert all((b[1] + b[3]) / 2 == pytest.approx(4.24) for b in (west, east))


def test_a_stand_in_is_turned_so_its_steps_keep_off_the_street(tr):
    houses, roads = [_pack_house(YS)], _roads(_street())
    at, was = _at(houses[0], tr), dict(houses[0])
    assert _stand_in_on(houses[0], roads, tr, steep) > 0.5
    stats = clear_roads_of_houses(houses, roads, tr, packs=("sfp_objects",), ground=steep)
    assert (stats["stand_ins_on_roads"], stats["stand_ins_turned"]) == (1, 1)
    assert _stand_in_on(houses[0], roads, tr, steep) < 0.05
    # The house itself is as it was: the stand-in may never be needed.
    assert np.allclose(_at(houses[0], tr), at)
    assert {k for k in houses[0] if houses[0][k] != was.get(k)} == {"road_fallback"}


def _lanes_at_the_sides():
    """Lanes along both long sides, where turned steps would come out."""
    return [_way([(300 + d, STREET_Y - 40), (300 + d, STREET_Y + 60)], osm_id=5 + d) for d in (-9, 9)]


def _slopes_both_ways(factor):
    return lambda x, z: 20.0 + factor * (np.asarray(z) - STREET_Y) - 2 * factor * np.abs(np.asarray(x) - 278.0)


@pytest.mark.parametrize("factor, moved", [(0.35, 1), (0.05, 0)])
def test_the_house_is_moved_only_on_a_steep_plot(tr, factor, moved):
    ground = _slopes_both_ways(factor)
    houses, roads = [_pack_house(YS)], _roads(_street(), *_lanes_at_the_sides())
    at = _at(houses[0], tr)
    stats = clear_roads_of_houses(houses, roads, tr, packs=("sfp_objects",), ground=ground)
    shift = float(np.hypot(*(_at(houses[0], tr) - at)))
    assert ((stats or {}).get("stand_ins_moved", 0), shift > 0.1) == (moved, bool(moved))
    if moved:
        assert _stand_in_on(houses[0], roads, tr, ground) < 0.05


def test_a_level_plot_leaves_the_stand_in(tr):
    houses, roads = [_pack_house(YS)], _roads(_street())
    was = copy.deepcopy(houses)
    clear_roads_of_houses(houses, roads, tr, packs=("sfp_objects",), ground=level)
    assert houses == was


def test_a_villa_on_the_base_game_alone_is_not_looked_at(tr):
    """Only the villas are moved for their own parts; a mapped house that is
    the base game's village house from the start stays as it was."""
    house, = _houses(("detached", 300, YS, 10, 13))
    house["enfusion_prefab"], house["rotation_deg"] = rules.STAND_IN, 90.0
    houses, was = [house], copy.deepcopy(house)
    clear_roads_of_houses(houses, _roads(_street()), tr, ground=steep)
    assert houses == [was]
