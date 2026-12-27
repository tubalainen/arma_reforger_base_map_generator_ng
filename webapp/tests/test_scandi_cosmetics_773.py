"""#773: the faults left after the second Workbench check of Arma Scandinavian
Objects. No fence before a home where two terraces meet, the 1960s villas'
fence open before the doors where they were measured, and level ground under
the shop of a petrol station in parts."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

import services.building_pads as pads
from config import scandi_objects as SO
from config.barriers import BARRIER_END_TOLERANCE_M
from config.buildings import KNOWN_BUILDING_PREFABS, local_to_world
from services.building_pads import PlacedBuilding, building_ground_masks
from services.forest_planter import TerrainHeights
from services.gardens import garden_plots, plot_edges
from services.prepared_ground import prepare_ground_step
from tests.test_prepared_ground_766 import CELL, PACKS, _Local, _object, _road, _terrain, _under

BASE_HOUSE = KNOWN_BUILDING_PREFABS["Building_House"]
# Local X of the middles of the terrace's four homes, 6.60 m each.
HOMES = (-9.9, -3.3, 3.3, 9.9)


@pytest.fixture(autouse=True)
def _placed(monkeypatch):
    monkeypatch.setattr(pads, "place_building", lambda building, transformer: building["at"])


def _house(osm_id, x, z, yaw=0.0, prefab=SO.TERRACE):
    return {"osm_id": osm_id, "building_type": "terrace", "enfusion_prefab": prefab,
            "at": PlacedBuilding(prefab, x, z, 0.0, yaw)}


def _fences(houses, road_z=60.0):
    """The plots' edges, cut as the project generator cuts them. The road is
    by default before the front of a terrace at yaw 0."""
    road = LineString([(-300.0, road_z), (300.0, road_z)])
    plots = garden_plots(houses, _Local(), [(road, 3.0)])
    return [e.line for e in plot_edges(plots, [road.buffer(4.0)] + [p.box.buffer(1.5) for p in plots])]


def _way(house, x, out):
    """Straight out from the wall at local ``x``, ``out`` metres past it
    (negative: from the back wall)."""
    placed = house["at"]
    half = placed.half_size[1]
    x0, z0 = placed.origin
    sign = -1.0 if SO.FRONTS[placed.prefab][0] == 180.0 else 1.0
    side = sign if out > 0 else -sign
    ends = [local_to_world(x, z, placed.yaw_deg) for z in (0.0, side * (half + abs(out)))]
    return LineString([(x0 + e, z0 + n) for e, n in ends])


def _shut(house, fences, xs=HOMES, out=13.0):
    return [x for x in xs if any(_way(house, x, out).intersects(f) for f in fences)]


# --- a: where two terraces meet ----------------------------------------------------------

@pytest.mark.parametrize("yaw", [0.0, 37.0])
@pytest.mark.parametrize("ids", [(1, 1), (1, 2), (3, 4), (4, 3)])      # reaches alike, and not
@pytest.mark.parametrize("along, across", [(27.4, 0.0), (27.4, 3.0), (27.4, -3.0), (33.0, 0.0)])
def test_no_fence_before_a_home_where_two_terraces_meet(ids, along, across, yaw):
    east, north = local_to_world(along, across, yaw)
    houses = [_house(ids[0], 0.0, 0.0, yaw), _house(ids[1], east, north, yaw)]
    fences = _fences(houses)
    assert [_shut(h, fences) for h in houses] == [[], []]
    # Nor before the gap between them, and the back stays closed.
    assert not _shut(houses[0], fences, [along / 2.0])
    assert [_shut(h, fences, out=-13.0) for h in houses] == [list(HOMES)] * 2


def test_the_middle_of_three_is_open_too():
    houses = [_house(7, x, 0.0) for x in (0.0, 27.4, 54.8)]
    fences = _fences(houses)
    assert [_shut(h, fences) for h in houses] == [[]] * 3


def test_two_terraces_round_a_corner():
    houses = [_house(1, 0.0, 0.0), _house(2, 26.0, -8.0, -90.0)]
    fences = _fences(houses)
    front = np.linspace(-13.0, 13.0, 27)
    assert [_shut(h, fences, front) for h in houses] == [[], []]


def test_the_fence_of_a_house_next_door_is_open_before_the_end_home():
    houses = [_house(1, -23.0, 0.0, prefab=BASE_HOUSE), _house(2, 0.0, 0.0)]
    assert _shut(houses[1], _fences(houses)) == []


@pytest.mark.parametrize("ids", [(1, 2), (2, 1)])
def test_the_back_fence_of_the_row_across_stays_closed(ids):
    houses = [_house(ids[0], 0.0, 0.0), _house(ids[1], 0.0, 34.0)]
    back = _way(houses[1], 0.0, -13.0)
    assert any(back.intersects(f) for f in _fences(houses))


def test_base_game_houses_have_no_openings():
    houses = [_house(i, 22.0 * i, 0.0, prefab=BASE_HOUSE) for i in range(4)]
    assert [p.openings for p in garden_plots(houses, _Local())] == [None] * 4


# --- b: the 1960s villas --------------------------------------------------------------------

VILLAS = (SO.VILLA_BRICK, SO.VILLA_BROWN, SO.VILLA_YELLOW)
GARAGE_FRAME, DOOR_FRAME = (4.43, 8.51), (-4.8, -3.2)          # measured, #773


@pytest.mark.parametrize("prefab", VILLAS)
@pytest.mark.parametrize("road_z", [-60.0, 60.0])                # the gate before the front, and behind
def test_a_villas_fence_is_open_before_its_measured_doors(prefab, road_z):
    house = _house(1, 0.0, 0.0, prefab=prefab)
    fences = _fences([house], road_z)
    # A fence's last piece may stand this far past its line.
    past = BARRIER_END_TOLERANCE_M
    for a, b in (GARAGE_FRAME, DOOR_FRAME):
        assert _shut(house, fences, np.linspace(a - past, b + past, 25)) == []
    assert _shut(house, fences, (9.4, 10.0)) == [9.4, 10.0]        # no wider than the garage needs
    if road_z < 0:                                                 # no stub between door and gate
        assert _shut(house, fences, np.linspace(-5.0, 1.0, 25)) == []


# --- c: the shop of a petrol station in parts --------------------------------------------------

def _station(monkeypatch, slope=0.0, others=(), road=None):
    import services.heightmap_generator as hg

    monkeypatch.setattr(hg, "terrain_raster_bounds", lambda metadata, transformer: None)
    ground, _ = _terrain()
    ground = ground + slope * np.arange(ground.shape[0])[:, None] * CELL
    shop = {**_house(5, 200.0, 262.0, prefab=SO.FUEL_SHOP), "shop_group": "fuel", "center": [200.0, 262.0]}
    natural = ground.copy()
    out, prepared = prepare_ground_step(
        ground, {"landmarks": {"features": [_object("fuel_canopy", 200.0, 238.0, axis_deg=90.0)]},
                 "object_packs": PACKS, "country": "SE"},
        [shop, *others], _Local(), {"warped_to_terrain": True}, CELL, None,
        {"features": [_road()]}, None, road)
    return natural, out, prepared, Polygon(shop["at"].corners()), shop


def test_the_ground_under_the_shop_is_level_with_the_yard(monkeypatch):
    natural, out, prepared, box, shop = _station(monkeypatch)
    assert np.ptp(_under(natural, box)) > 0.1
    assert np.ptp(_under(out, box)) < 0.01
    # It stands as high as it did.
    stood, stands = (_under(g, box.centroid.buffer(0.5)).mean() for g in (natural, out))
    assert stands == pytest.approx(stood, abs=0.02)
    assert prepared.stats["levelled"] == 1


def test_another_buildings_ground_beside_the_shop_is_not_moved(monkeypatch):
    house = _house(6, 218.0, 262.0, prefab=SO.COTTAGE)
    natural, out, _, _, _ = _station(monkeypatch, others=[house])
    theirs = building_ground_masks([house], _Local(), natural.shape, CELL)[1]
    assert (out != natural).any() and (out[theirs] == natural[theirs]).all()


def test_a_shop_on_ground_too_steep_keeps_its_own(monkeypatch):
    natural, out, prepared, _, shop = _station(monkeypatch, slope=0.13)
    own = building_ground_masks([shop], _Local(), natural.shape, CELL)[0]
    assert (out[own] == natural[own]).all() and prepared.stats["levelled"] == 1


@pytest.mark.parametrize("east", [False, True])
def test_a_road_under_part_of_the_shop_stays_and_it_is_seated_no_worse(monkeypatch, east):
    """East is the low side, west the high."""
    col = np.arange(201) * CELL
    road = np.broadcast_to(col > 203.0 if east else col < 197.0, (201, 201))
    natural, out, _, box, shop = _station(monkeypatch, road=road)
    assert (out[road] == natural[road]).all() and (out != natural).any()
    x, z = shop["at"].origin
    seats = [_under(g, box) - TerrainHeights(g, CELL).at(np.array([x]), np.array([z]))[0]
             for g in (natural, out)]
    assert seats[1].min() >= seats[0].min() - 0.01 and seats[1].max() <= seats[0].max() + 0.01
