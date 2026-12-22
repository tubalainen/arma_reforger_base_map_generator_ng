"""Issue #309: the ground is levelled under a building whose foundation is
shallower than the slope it stands on.

The engine stands a building's origin on the terrain. A prefab reaches a
measured distance below its origin; where the ground inside the building's
box falls further than that, the downhill wall hangs in the air. Nothing that
compares the origin with the terrain can see it (that difference is 0), so
these tests measure what a player sees: the lowest ground inside the placed
box against the bottom of the foundation.

The pad must be cut where the layer puts the building. That is tested through
the real layer emitter: the box is rebuilt from the ``coords`` and ``angles``
the layer text carries, not from the leveller's own arithmetic.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.buildings import (  # noqa: E402
    BUILDING_PAD_CLEARANCE_M,
    BUILDING_PAD_GROW_M,
    BUILDING_PAD_MAX_CHANGE_M,
    BUILDING_PREFAB_ADDON,
    BUILDING_PREFAB_CENTRE_M,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_FOUNDATION_M,
    BUILDING_PREFAB_GUIDS,
    BUILDING_PREFAB_RELATIVE_Y,
    local_to_world,
    world_to_local,
    written_yaw_deg,
)
import config.buildings as config_buildings  # noqa: E402
from config.buildings import (  # noqa: E402
    BUILDING_FLOOR_CLEARANCE_M,
    BUILDING_PREFAB_FLOOR_M,
    building_layer_y,
)
from services import building_pads  # noqa: E402
from services.building_pads import (  # noqa: E402
    level_building_pads, place_building, seat_buildings,
)

CELL = 2.0
SIZE = 385                       # vertices per side: a 768 m terrain
SHED = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
VILLAGE_HOUSE = (
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
)
LONG_COWSHED = (
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et"
)
HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"


class _Transformer:
    """lon/lat x 1000 -> terrain x/z metres, sampling the DEM the way the
    real transformer does (row 0 = north)."""

    def transform_points(self, points, elevation_array=None):
        out = []
        for p in points:
            x, z = round(p["x"] * 1000, 3), round(p["y"] * 1000, 3)
            y = 0.0
            if elevation_array is not None:
                h, w = elevation_array.shape
                col = max(0, min(w - 1, int(x / CELL)))
                row = max(0, min(h - 1, (h - 1) - int(z / CELL)))
                y = float(elevation_array[row, col])
            out.append({"x": x, "y": y, "z": z})
        return out


def _slope(per_m_east: float, per_m_north: float = 0.0, base: float = 50.0) -> np.ndarray:
    """A tilted plane, in the raster's convention."""
    cols = np.arange(SIZE) * CELL
    north = ((SIZE - 1) - np.arange(SIZE)) * CELL
    return (base + per_m_east * cols[None, :] + per_m_north * north[:, None]).astype(np.float64)


def _building(prefab: str, x: float, z: float, rotation: float = 0.0, osm_id: int = 1) -> dict:
    return {"center": [x / 1000.0, z / 1000.0], "enfusion_prefab": prefab,
            "rotation_deg": rotation, "building_type": "yes", "name": "",
            "osm_id": osm_id}


def _height_at(elevation: np.ndarray, x: float, z: float) -> float:
    return building_pads._bilinear(elevation, x / CELL, (SIZE - 1) - z / CELL)


def _box_samples(prefab: str, origin_x: float, origin_z: float, yaw: float,
                 step: float = 0.5) -> list[tuple[float, float]]:
    """Terrain (x, z) points covering the prefab's measured box, built from
    the ORIGIN and yaw a layer carries (not from the leveller)."""
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[prefab]
    cx, cz = BUILDING_PREFAB_CENTRE_M[prefab]
    points = []
    for lx in np.arange(cx - width / 2, cx + width / 2 + 1e-9, step):
        for lz in np.arange(cz - depth / 2, cz + depth / 2 + 1e-9, step):
            east, north = local_to_world(float(lx), float(lz), yaw)
            points.append((origin_x + east, origin_z + north))
    return points


def _gap_under(elevation, prefab, origin_x, origin_z, yaw) -> float:
    """Metres of daylight under the building: how far the lowest ground in
    its box lies below the bottom of the foundation. <= 0 is seated."""
    if BUILDING_PREFAB_RELATIVE_Y[prefab]:
        stands_at = _height_at(elevation, origin_x, origin_z)
    else:
        cx, cz = local_to_world(*BUILDING_PREFAB_CENTRE_M[prefab], yaw)
        stands_at = _height_at(elevation, origin_x + cx, origin_z + cz)
    lowest = min(_height_at(elevation, x, z)
                 for x, z in _box_samples(prefab, origin_x, origin_z, yaw))
    return (stands_at - BUILDING_PREFAB_FOUNDATION_M[prefab]) - lowest


# --- the table --------------------------------------------------------------

def test_every_prefab_with_a_guid_has_a_measured_foundation():
    assert set(BUILDING_PREFAB_FOUNDATION_M) == set(BUILDING_PREFAB_GUIDS)
    assert all(0.0 < depth <= 10.0 for depth in BUILDING_PREFAB_FOUNDATION_M.values())


def test_the_origin_of_every_prefab_lies_inside_its_own_box():
    """The pad is a flat box; the origin has to stand on it."""
    for path, (width, depth) in BUILDING_PREFAB_FOOTPRINT_M.items():
        cx, cz = BUILDING_PREFAB_CENTRE_M[path]
        assert abs(cx) < width / 2 and abs(cz) < depth / 2, path


def test_written_yaw_matches_what_the_layer_writes():
    assert written_yaw_deg(0.0) == 0.0
    assert written_yaw_deg(0.05) == 0.0      # the layer leaves the line out
    assert written_yaw_deg(0.06) == 0.06
    assert written_yaw_deg(33.337) == 33.34
    assert written_yaw_deg(None) == 0.0


def test_world_to_local_inverts_local_to_world():
    for yaw in (0.0, 30.0, 90.0, 133.7):
        east, north = local_to_world(3.0, -7.5, yaw)
        assert world_to_local(east, north, yaw) == pytest.approx((3.0, -7.5))


# --- the trigger -------------------------------------------------------------

def test_flat_ground_is_not_touched():
    ground = _slope(0.0)
    out, stats = level_building_pads(
        ground, [_building(SHED, 200, 200)], _Transformer(), CELL,
    )
    assert stats["considered"] == 1 and stats["levelled"] == 0
    assert np.array_equal(out, ground)


def test_a_deep_foundation_on_a_gentle_slope_keeps_its_natural_ground():
    """2 % under the village house: ~0.1 m of fall inside the box, 4.37 m of
    foundation, and the uphill ground stays well under its 0.34 m floor
    (#540).
    No pad, and the raster comes back identical."""
    ground = _slope(0.02)
    assert _gap_under(ground, VILLAGE_HOUSE, 200.14, 199.84, 0.0) < 0
    out, stats = level_building_pads(
        ground, [_building(VILLAGE_HOUSE, 200, 200)], _Transformer(), CELL,
    )
    assert stats["considered"] == 1 and stats["levelled"] == 0
    assert stats["floor_breached"] == 0
    assert np.array_equal(out, ground)


def test_a_shallow_foundation_on_the_same_slope_is_levelled(monkeypatch):
    """The same house and slope with a 0.15 m foundation (what a house
    modelled for flat ground has): daylight before, seated after."""
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.05)
    building = _building(VILLAGE_HOUSE, 200, 200)
    placed = place_building(building, _Transformer())
    ox, oz = placed.origin

    before = _gap_under(ground, VILLAGE_HOUSE, ox, oz, placed.yaw_deg)
    assert before > 0.05          # the defect is present in the fixture

    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1
    assert _gap_under(out, VILLAGE_HOUSE, ox, oz, placed.yaw_deg) <= 0.0
    assert not np.array_equal(out, ground)
    # The input is left alone.
    assert np.array_equal(ground, _slope(0.05))


def test_the_trigger_is_the_measured_foundation_minus_the_clearance(monkeypatch):
    """Just inside the limit: no pad. Just past it: a pad. The floor is put
    out of the ground's reach, so the daylight trigger is tested alone."""
    monkeypatch.setitem(BUILDING_PREFAB_FLOOR_M, VILLAGE_HOUSE, 3.0)
    monkeypatch.setattr(config_buildings, "BUILDING_FLOOR_SLACK_CAP_M", 3.0)
    ground = _slope(0.05)
    building = _building(VILLAGE_HOUSE, 200, 200)
    placed = place_building(building, _Transformer())
    rows, cols, _, under = building_pads._box_fields(
        placed, placed.half_size,
        building_pads._window(placed, 20.0, CELL, SIZE, SIZE), CELL, SIZE,
    )
    drop = _height_at(ground, *placed.origin) - ground[rows, cols][under].min()
    assert drop > 0.2

    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE,
                        drop + BUILDING_PAD_CLEARANCE_M + 0.01)
    _, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 0

    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE,
                        drop + BUILDING_PAD_CLEARANCE_M - 0.01)
    _, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1


def test_an_absolute_prefab_is_measured_from_its_centroid(monkeypatch):
    """The factory hall's Y is the altitude of the footprint centroid, not
    of its origin 5 m away, so that is the height its foundation hangs from."""
    assert BUILDING_PREFAB_RELATIVE_Y[HALL] is False
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, HALL, 0.3)
    ground = _slope(0.0, 0.08)
    building = _building(HALL, 256, 256)
    placed = place_building(building, _Transformer())
    assert _gap_under(ground, HALL, *placed.origin, placed.yaw_deg) > 0.5
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1
    assert _gap_under(out, HALL, *placed.origin, placed.yaw_deg) <= 0.0


def test_an_unmeasured_prefab_is_counted_not_assumed_deep():
    ground = _slope(0.3)
    out, stats = level_building_pads(
        ground, [_building("Prefabs/Structures/Houses/New/New_01.et", 200, 200)],
        _Transformer(), CELL,
    )
    assert stats["unmeasured"] == 1 and stats["levelled"] == 0
    assert np.array_equal(out, ground)


# --- the pad ----------------------------------------------------------------

def test_the_pad_is_flat_under_the_box_and_the_ground_returns_outside(monkeypatch):
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.06, 0.03)
    building = _building(VILLAGE_HOUSE, 240, 260, rotation=37.0)
    placed = place_building(building, _Transformer())
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1

    heights = [_height_at(out, x, z)
               for x, z in _box_samples(VILLAGE_HOUSE, *placed.origin, placed.yaw_deg)]
    assert len(heights) > 400
    assert max(heights) - min(heights) < 1e-6          # flat
    pad = heights[0]
    # Cut and fill balance: the pad sits at the height of the plot's middle.
    assert pad == pytest.approx(_height_at(ground, 240, 260), abs=0.15)
    assert stats["max_cut_m"] > 0.2 and stats["max_fill_m"] > 0.2

    # 40 m away nothing has moved; the change is local.
    changed = np.abs(out - ground) > 1e-9
    rows, cols = np.nonzero(changed)
    xs, zs = cols * CELL, ((SIZE - 1) - rows) * CELL
    assert changed.sum() == stats["changed_vertices"] > 0
    assert np.hypot(xs - 240, zs - 260).max() < 25.0


def _steepest(elevation: np.ndarray) -> float:
    """Steepest step between neighbouring vertices, as a slope."""
    return float(max(np.abs(np.diff(elevation, axis=0)).max(),
                     np.abs(np.diff(elevation, axis=1)).max()) / CELL)


def test_a_deep_cut_gets_a_wider_ring_not_a_wall(monkeypatch):
    """A 70 m cowshed on a 7.5 % slope needs almost 3 m of cut and of fill.
    The ring widens with the cut, so the ground comes back as a bank."""
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, LONG_COWSHED, 0.5)
    ground = _slope(0.0, 0.075)
    building = _building(LONG_COWSHED, 256, 256)
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1 and 2.5 < stats["max_cut_m"] <= 3.0
    assert _steepest(out) < 0.45

    # Control: with the fixed 6 m ring the same cut is clearly steeper.
    monkeypatch.setattr(building_pads, "BUILDING_PAD_RING_PER_M", 0.0)
    walled, _ = level_building_pads(ground, [building], _Transformer(), CELL)
    assert _steepest(walled) > 0.55


def test_a_neighbours_ring_never_tilts_a_pad(monkeypatch):
    """Two houses 14 m apart on a slope, at different heights. Each pad is
    flat at its own height whichever order they come in."""
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.10)
    a = _building(VILLAGE_HOUSE, 200, 200, osm_id=1)
    b = _building(VILLAGE_HOUSE, 214, 200, osm_id=2)
    results = []
    for order in ([a, b], [b, a]):
        out, stats = level_building_pads(ground, order, _Transformer(), CELL)
        assert stats["levelled"] == 2
        pads = []
        for building in (a, b):
            placed = place_building(building, _Transformer())
            heights = [_height_at(out, x, z) for x, z in
                       _box_samples(VILLAGE_HOUSE, *placed.origin, placed.yaw_deg)]
            assert max(heights) - min(heights) < 1e-6
            pads.append(heights[0])
        assert pads[1] - pads[0] == pytest.approx(1.4, abs=0.3)
        results.append(pads)
    assert results[0] == pytest.approx(results[1])


def test_roads_and_water_keep_their_shape(monkeypatch):
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.08)
    protect = np.zeros(ground.shape, dtype=np.uint8)
    protect[:, 98:101] = 1            # a road 4 m west of the house centre
    out, stats = level_building_pads(
        ground, [_building(VILLAGE_HOUSE, 200, 200)], _Transformer(), CELL,
        protect_mask=protect,
    )
    assert stats["levelled"] == 1
    assert np.array_equal(out[:, 98:101], ground[:, 98:101])
    assert not np.array_equal(out[:, 102:106], ground[:, 102:106])


def test_a_carved_sea_bed_under_one_end_does_not_decide_the_pad(monkeypatch):
    """A house on a quay: flat land, and a sea bed carved 20 m down under its
    east end. The water is protected. The land is flat, so nothing is
    levelled; reading the sea bed would have called for a 20 m fill."""
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.0)
    protect = np.zeros(ground.shape, dtype=bool)
    protect[:, 102:] = True
    ground[:, 102:] -= 20.0
    building = _building(VILLAGE_HOUSE, 200, 200)
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                     protect_mask=protect)
    assert stats["considered"] == 1 and stats["levelled"] == 0
    assert np.array_equal(out, ground)

    assert stats["too_steep"] == 0

    # Control: without the protection the same raster reads as a cliff.
    _, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["too_steep"] == 1


def test_a_cliff_inside_the_footprint_is_not_terraced(monkeypatch):
    """A 9 m step through the middle of the plot: a pad would be a 4.5 m
    cut and a 4.5 m fill. Left alone, counted."""
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.0)
    ground[:, 102:] -= 9.0        # the origin stays on the upper level
    out, stats = level_building_pads(
        ground, [_building(VILLAGE_HOUSE, 200, 200)], _Transformer(), CELL,
    )
    assert stats["too_steep"] == 1 and stats["levelled"] == 0
    assert np.array_equal(out, ground)


def test_a_building_wholly_over_water_is_counted_and_left():
    ground = _slope(0.2)
    protect = np.ones(ground.shape, dtype=bool)
    out, stats = level_building_pads(
        ground, [_building(SHED, 200, 200)], _Transformer(), CELL, protect_mask=protect,
    )
    assert stats["over_water"] == 1 and stats["levelled"] == 0
    assert np.array_equal(out, ground)


def test_buildings_off_the_terrain_and_without_a_prefab_are_skipped():
    ground = _slope(0.3)
    buildings = [
        _building(SHED, -50, 200),
        _building(SHED, 200, 5000),
        {"center": [0.2, 0.2], "enfusion_prefab": None, "rotation_deg": 0.0},
        {"center": None, "enfusion_prefab": SHED},
    ]
    out, stats = level_building_pads(ground, buildings, _Transformer(), CELL)
    assert stats["considered"] == 0 and stats["levelled"] == 0
    assert np.array_equal(out, ground)


def test_no_buildings_returns_the_same_array():
    ground = _slope(0.1)
    for buildings in (None, []):
        out, stats = level_building_pads(ground, buildings, _Transformer(), CELL)
        assert out is ground and stats["levelled"] == 0


# --- the promise: no building ends with more daylight than it had -----------

VILLA = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"
HOUSE04 = "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et"
COTTAGE = "Prefabs/Structures/Houses/BIS_Retex/SFP_Retex_House_Wooden_E_1I01.et"


def _gaps(elevation, buildings):
    """The independent measure, per building: daylight under the box the
    layer would write, sampled every 0.5 m (water and streets included)."""
    out = []
    for building in buildings:
        placed = place_building(building, _Transformer())
        out.append(_gap_under(elevation, building["enfusion_prefab"],
                              *placed.origin, placed.yaw_deg))
    return np.array(out)


def test_ground_a_road_bed_opened_is_counted_from_the_terrain_before_it():
    """#317: the road bed is cut into the heightmap before the plots are
    levelled. Where it reaches under a house it can open ground there, and
    the pad cannot give a street's ground back. Counted from the terrain the
    pads start on, that house was never made worse; counted from the terrain
    before the bed (``baseline``), it was, and is reported."""
    natural = _slope(0.0)
    building = _building(VILLA, 300, 300)
    bedded = natural.copy()
    street = np.zeros(natural.shape, dtype=bool)
    street[:, 152:155] = True                   # x = 304..308, through the box
    bedded[street] -= 1.5
    assert _gaps(natural, [building])[0] <= 0.0
    assert _gaps(bedded, [building])[0] > 0.2

    _, stats = level_building_pads(bedded, [building], _Transformer(), CELL,
                                   road_mask=street)
    assert stats["still_open"] == 1 and stats["made_worse"] == 0

    open_list: list = []
    out, stats = level_building_pads(bedded, [building], _Transformer(), CELL,
                                     road_mask=street, baseline=natural,
                                     still_open=open_list)
    assert stats["still_open"] == 1 and stats["made_worse"] == 1
    assert open_list == [building]
    assert np.array_equal(out[street], bedded[street])

    # A baseline of another shape is ignored, not an error.
    _, stats = level_building_pads(bedded, [building], _Transformer(), CELL,
                                   road_mask=street, baseline=natural[:-1])
    assert stats["made_worse"] == 0


def test_a_street_through_the_box_is_kept_and_the_house_is_not_raised_over_it():
    """A villa on a slope with a street along its downhill side. The street
    cannot move. A pad at the median would lift the house and open the gap
    over the street further; the pad is held at the height the house had."""
    ground = _slope(-0.06)                      # falls to the east
    building = _building(VILLA, 300, 300)       # box reaches x = 305.4 + 2.8
    street = np.zeros(ground.shape, dtype=bool)
    street[:, 152:155] = True                   # x = 304..308
    before = _gaps(ground, [building])[0]
    assert before > 0.2
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                     road_mask=street)
    assert np.array_equal(out[street], ground[street])
    assert stats["levelled"] == 1 and stats["made_worse"] == 0
    after = _gaps(out, [building])[0]
    assert after <= before + 1e-6
    placed = place_building(building, _Transformer())
    assert _height_at(out, *placed.origin) <= _height_at(ground, *placed.origin) + 1e-9

    # Control: the same house with no street is simply seated.
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1 and _gaps(out, [building])[0] <= 1e-6


def test_a_house_is_not_lifted_above_a_street_on_its_low_side():
    """The other way round: the ground rises away from the origin, and the
    street runs under the low end. The median of the plot is higher than the
    house stood; a pad there would hang it over the street. The pad is cut
    at the height the house had, so the rest of the plot is still levelled."""
    ground = _slope(0.08)                       # rises to the east
    building = _building(VILLA, 300, 300)       # origin 2.8 m west of the box centre
    placed = place_building(building, _Transformer())
    street = np.zeros(ground.shape, dtype=bool)
    street[:, 146:149] = True                   # x = 292..296, under the west end
    stood = _height_at(ground, *placed.origin)
    before = _gaps(ground, [building])[0]
    assert before > 0.0
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                     road_mask=street)
    assert stats["levelled"] == 1 and stats["made_worse"] == 0
    assert _height_at(out, *placed.origin) <= stood + 1e-9
    assert _gaps(out, [building])[0] <= before + 1e-6
    # The plot east of the street is flat at that height.
    row = (SIZE - 1) - 150                      # z = 300
    assert np.ptp(out[row, 151:154]) < 1e-9
    assert out[row, 152] == pytest.approx(stood, abs=1e-6)


def test_water_under_the_box_is_counted_as_open_even_though_it_is_not_read():
    """The pad is decided on dry ground only, but the verdict is not: a
    house with a carved channel under one end is still open."""
    ground = _slope(0.0)
    water = np.zeros(ground.shape, dtype=bool)
    water[:, 152:] = True
    ground[:, 152:] -= 6.0
    building = _building(VILLA, 300, 300)
    unseated = []
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                     protect_mask=water, still_open=unseated)
    assert np.array_equal(out, ground)
    assert stats["still_open"] == 1 and stats["made_worse"] == 0
    assert unseated == [building]


def test_a_house_with_no_dry_ground_gets_no_pad_but_is_still_judged():
    """A boathouse on a sloping shore, all of it inside the water's banks.
    Nothing may be levelled there, and that is exactly why it has to be
    reported: it is the building a deeper foundation is for."""
    ground = _slope(-0.08)
    water = np.ones(ground.shape, dtype=bool)
    building = _building(VILLA, 300, 300)
    unseated = []
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                     protect_mask=water, still_open=unseated)
    assert np.array_equal(out, ground)
    assert stats["over_water"] == 1 and stats["levelled"] == 0
    assert stats["still_open"] == 1 and unseated == [building]


def test_touching_buildings_at_different_heights_share_the_higher_ground():
    """Two villas whose boxes are a metre apart on a slope: the cells
    between them belong to both. Lower ground there would leave the upper
    house in the air; the higher claim wins, in either order."""
    ground = _slope(-0.07)                          # falls to the east
    a = _building(VILLA, 300, 300, osm_id=1)
    b = _building(VILLA, 311.8, 300, osm_id=2)      # 10.8 m wide boxes
    before = _gaps(ground, [a, b])
    assert (before > 0.2).all()
    outs = []
    for order in ([a, b], [b, a]):
        out, stats = level_building_pads(ground, order, _Transformer(), CELL)
        assert stats["levelled"] == 2 and stats["made_worse"] == 0
        assert (_gaps(out, [a, b]) <= 1e-6).all()
        outs.append(out)
    assert np.array_equal(outs[0], outs[1])


def test_a_neighbour_that_needed_no_pad_is_not_undermined():
    """A cottage seated on the natural slope, inside the ring of a villa's
    pad. The ring would tilt the ground under it and open its downhill side;
    it keeps its natural ground."""
    ground = _slope(0.0, 0.09)
    villa = _building(VILLA, 300, 300, osm_id=1)
    cottage = _building(COTTAGE, 300, 316, rotation=90.0, osm_id=2)
    before = _gaps(ground, [villa, cottage])
    assert before[0] > 0.2 and before[1] <= 0.0
    out, stats = level_building_pads(ground, [villa, cottage], _Transformer(), CELL)
    assert stats["levelled"] >= 1 and stats["made_worse"] == 0
    after = _gaps(out, [villa, cottage])
    assert after[0] <= 1e-6 and after[1] <= 1e-6


def test_no_vertex_moves_further_than_the_cap_and_the_stats_say_what_moved():
    """Steep ground under and beyond the box: the ring tapers the pad's own
    change and nothing more, and cut and fill are read off the raster."""
    ground = _slope(0.20, 0.10)
    ground[:, 158:] += 30.0                 # a cliff face 5 m past the apron, in the ring
    building = _building(VILLA, 300, 300)
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1
    moved = out - ground
    assert np.abs(moved).max() <= BUILDING_PAD_MAX_CHANGE_M + 1e-9
    assert stats["max_fill_m"] == pytest.approx(moved.max(), abs=0.006)
    assert stats["max_cut_m"] == pytest.approx(-moved.min(), abs=0.006)
    assert stats["changed_vertices"] == int((np.abs(moved) > 1e-4).sum())
    assert moved[:, 158:].any()             # the ring does reach the cliff


def test_a_town_on_rough_ground_leaves_no_building_worse_off():
    """Sixty buildings of every kind, some touching, on hills with a street
    and a pond. Whatever the pads do, the independent measure never grows
    for any building, kept ground does not move, and nothing moves more than
    the cap."""
    rng = np.random.default_rng(309)
    cols = np.arange(SIZE) * CELL
    north = ((SIZE - 1) - np.arange(SIZE)) * CELL
    ground = (
        60.0 + 9.0 * np.sin(cols[None, :] / 70.0) * np.cos(north[:, None] / 55.0)
        + 4.0 * np.sin((cols[None, :] + north[:, None]) / 23.0)
    )
    street = np.zeros(ground.shape, dtype=bool)
    street[188:191, :] = True
    water = np.zeros(ground.shape, dtype=bool)
    water[120:140, 230:260] = True
    ground[125:135, 235:255] -= 4.0

    prefabs = [VILLA, VILLA, HOUSE04, COTTAGE, VILLAGE_HOUSE, SHED, HALL]
    buildings = []
    for i in range(60):
        x, z = rng.uniform(150, 620, size=2)
        buildings.append(_building(
            prefabs[i % len(prefabs)], float(x), float(z),
            rotation=float(rng.uniform(0, 360)), osm_id=1000 + i))
    for i in range(8):                       # rows of near-touching villas
        buildings.append(_building(VILLA, 200 + 12.5 * i, 380, rotation=3.0 * i, osm_id=2000 + i))

    before = _gaps(ground, buildings)
    out, stats = level_building_pads(
        ground, buildings, _Transformer(), CELL, protect_mask=water, road_mask=street,
    )
    after = _gaps(out, buildings)

    assert stats["levelled"] > 20                      # the test has something to check
    assert (before > 0).sum() > 30
    assert stats["made_worse"] == 0
    worse = after - np.maximum(before, 0.0)
    assert worse.max() <= 1e-6, f"building {int(worse.argmax())} is {worse.max():.3f} m worse"
    # 13 of 37 fixed since #712 (v2.0.0): a pad whose bank would reach the
    # street is withdrawn (15 before).
    assert (after > 0).sum() <= (before > 0).sum() - 12
    assert np.array_equal(out[street | water], ground[street | water])
    assert np.abs(out - ground).max() <= BUILDING_PAD_MAX_CHANGE_M + 1e-9


# --- what levelling cannot seat falls back to a building that can stand there --

def _pack_building(x, z, m2=200.0, sides=(16.0, 12.5), bearing=20.0):
    from config.buildings import building_yaw_deg, select_building_prefab

    prefab = select_building_prefab("Building_Residential", m2, sides, pack="sfp_objects")
    assert prefab in BUILDING_PREFAB_ADDON
    building = _building(prefab, x, z, rotation=building_yaw_deg(prefab, bearing))
    building.update(prefab_category="Building_Residential", footprint_bbox_m2=m2,
                    footprint_box_m=list(sides), footprint_bearing_deg=bearing)
    return building


def test_a_pack_house_on_a_cliff_becomes_the_base_games_house():
    from config.buildings import building_yaw_deg, select_building_prefab

    ground = _slope(0.0)
    ground[:, 152:] -= 4.0                   # 4 m step under the house
    building = _pack_building(300, 300)
    was = building["enfusion_prefab"]
    out, stats = seat_buildings(ground, [building], _Transformer(), CELL)

    base = select_building_prefab("Building_Residential", 200.0, (16.0, 12.5))
    assert base not in BUILDING_PREFAB_ADDON
    assert building["enfusion_prefab"] == base
    assert building["object_pack_fallback"] == was
    assert building["rotation_deg"] == building_yaw_deg(base, 20.0)
    assert stats["fell_back"] == 1 and stats["considered"] == 1
    # The stats are the second pass's: about the building that is written.
    assert BUILDING_PREFAB_FOUNDATION_M[base] > 4.0 and stats["still_open"] == 0


def test_a_pack_house_the_pad_seats_stays_and_a_base_house_is_never_swapped():
    ground = _slope(0.05)
    seated = _pack_building(300, 300)
    was = seated["enfusion_prefab"]
    out, stats = seat_buildings(ground, [seated], _Transformer(), CELL)
    assert seated["enfusion_prefab"] == was and "object_pack_fallback" not in seated
    assert stats["fell_back"] == 0 and stats["levelled"] == 1

    cliff = _slope(0.0)
    cliff[:, 152:] -= 9.0
    base = _building(VILLAGE_HOUSE, 300, 300)
    base.update(prefab_category="Building_House", footprint_bbox_m2=90.0,
                footprint_box_m=[11.0, 8.0], footprint_bearing_deg=0.0)
    _, stats = seat_buildings(cliff, [base], _Transformer(), CELL)
    assert base["enfusion_prefab"] == VILLAGE_HOUSE and stats["fell_back"] == 0
    assert stats["still_open"] == 1


def test_streets_are_the_roads_a_pad_keeps():
    from config.roads import AEROWAY_ROAD_CLASSES, OSM_ROAD_TAGS, ROAD_STREET_CLASSES

    assert {"residential", "unclassified", "tertiary", "primary", "trunk",
            "living_street"} <= set(ROAD_STREET_CLASSES)
    # The plot's own ways are levelled with it.
    assert not {"service", "track", "footway", "path", "cycleway",
                "bridleway"} & set(ROAD_STREET_CLASSES)
    # A runway or taxiway (#390) keeps its bed like a street does.
    assert set(AEROWAY_ROAD_CLASSES) <= set(ROAD_STREET_CLASSES)
    assert set(ROAD_STREET_CLASSES) <= set(OSM_ROAD_TAGS) | set(AEROWAY_ROAD_CLASSES)


# --- registration: the pad is where the LAYER puts the building ---------------

_BLOCK_RE = re.compile(
    r'^\w+ : "\{[0-9A-F]{16}\}(?P<path>[^"]+)" \{[^\n]*\n'
    r' coords (?P<x>-?[\d.]+) (?P<y>-?[\d.]+) (?P<z>-?[\d.]+)\n'
    r'(?: angles 0 (?P<yaw>-?[\d.]+) 0\n)?',
    re.MULTILINE,
)


@pytest.mark.parametrize("scandi", [False, True])
def test_the_pad_lies_under_the_box_the_layer_text_describes(monkeypatch, scandi):
    """One building of each measured prefab (the base game and SFP Objects, then
    Arma Scandinavian Objects: together they outgrow the terrain, #766), each at its own yaw, each
    given a foundation too shallow for the slope. The heightmap is levelled,
    the real emitter writes buildings.layer, and each box is rebuilt from the
    layer's own ``coords`` and ``angles``. The ground under every one of them
    must be flat and must carry the building."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    from config.buildings import BUILDING_PREFAB_ADDON

    paths = sorted(p for p in BUILDING_PREFAB_GUIDS
                   if (BUILDING_PREFAB_ADDON.get(p) == "scandi_objects") is scandi)
    assert len(paths) == (30 if scandi else 82)
    for path in paths:
        # Shallow enough that even the 3.6 m shed shows daylight here.
        monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, path, 0.02)
    ground = _slope(0.05, -0.03)
    buildings = []
    for i, path in enumerate(paths):
        # Nine to a row (#564, plan 5 C and #578 brought the measured set past
        # 80): every box, turned any way, stays on the 768 m terrain, and no
        # two neighbours' boxes (the long cowshed's reaches 37 m from its
        # centre, GarageMilitary_E_01 is 56 m across) meet.
        x = 40.0 + (i % 9) * 84.0 + 0.2 * i
        z = 40.0 + (i // 9) * 76.0 + 0.1 * i
        buildings.append(_building(path, x, z, rotation=(17.0 * i + 5.0) % 180.0,
                                   osm_id=309000 + i))

    levelled, stats = level_building_pads(ground, buildings, _Transformer(), CELL)
    assert stats["considered"] == len(paths) == stats["levelled"]

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": f"{SIZE}x{SIZE}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 0.6, "west": 0.0, "east": 0.6}},
        },
        road_data={"roads": []},
        transformer=_Transformer(),
        elevation_array=levelled,
        building_data={"buildings": buildings},
    )
    gen._reset_naming_state()
    blocks = {m.group("path"): m for m in _BLOCK_RE.finditer(gen._generate_buildings_layer())}
    assert set(blocks) == set(paths)          # presence first

    for path in paths:
        m = blocks[path]
        ox, oz = float(m.group("x")), float(m.group("z"))
        yaw = float(m.group("yaw") or 0.0)
        assert yaw != 0.0
        # Before: daylight. After: seated, and flat under the whole box.
        assert _gap_under(ground, path, ox, oz, yaw) > 0.0, path
        assert _gap_under(levelled, path, ox, oz, yaw) <= 1e-6, path
        heights = [_height_at(levelled, x, z) for x, z in _box_samples(path, ox, oz, yaw)]
        assert max(heights) - min(heights) < 1e-6, path
        # An absolute prefab's Y is that pad's height.
        if not BUILDING_PREFAB_RELATIVE_Y[path]:
            assert float(m.group("y")) == pytest.approx(heights[0], abs=1e-3)


def test_a_pad_cut_at_the_wrong_place_fails_the_registration_check(monkeypatch):
    """The control for the test above: shift the leveller's idea of the
    building by 12 m and the layer's box is no longer seated. Without this
    the registration test could pass on a check that cannot fail."""
    monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, VILLAGE_HOUSE, 0.15)
    ground = _slope(0.07)
    real = _building(VILLAGE_HOUSE, 200, 200, rotation=25.0)
    shifted = _building(VILLAGE_HOUSE, 212, 200, rotation=25.0)
    placed = place_building(real, _Transformer())
    wrong, _ = level_building_pads(ground, [shifted], _Transformer(), CELL)
    assert _gap_under(wrong, VILLAGE_HOUSE, *placed.origin, placed.yaw_deg) > 0.05


# --- the pipeline reuses one extraction ---------------------------------------

def test_extract_all_features_reuses_buildings_it_is_given(monkeypatch):
    from services import feature_extractor

    def _boom(*args, **kwargs):
        raise AssertionError("buildings were extracted a second time")

    given = {"buildings": [{"osm_id": 1}], "stats": {"total": 1, "by_type": {"yes": 1}}}
    monkeypatch.setattr(feature_extractor, "extract_building_features", _boom)
    result = feature_extractor.extract_all_features(
        {"water": {}, "forests": {}, "buildings": {"features": [{}]}}, "SE",
        buildings=given,
    )
    assert result["buildings"] is given
    assert result["summary"]["buildings"] == 1


def test_extract_all_features_still_extracts_when_given_nothing():
    from services import feature_extractor

    result = feature_extractor.extract_all_features(
        {"water": {}, "forests": {}, "buildings": {}}, "SE",
    )
    assert result["buildings"] == {"buildings": [], "stats": {"total": 0, "by_type": {}}}


# --- size and shape of the raster ---------------------------------------------

def test_cutting_in_bands_gives_the_same_terrain(monkeypatch):
    """The pads are cut a band of rows at a time. A pad, a ring or a shielded
    building that straddles a band edge must come out exactly as in one
    piece."""
    rng = np.random.default_rng(7)
    ground = _slope(0.04, 0.02) + rng.normal(0.0, 0.4, (SIZE, SIZE))
    street = np.zeros(ground.shape, dtype=bool)
    street[188:191, :] = True
    prefabs = [VILLA, HOUSE04, COTTAGE, VILLAGE_HOUSE, SHED]
    buildings = [
        _building(prefabs[i % len(prefabs)], *map(float, rng.uniform(150, 620, size=2)),
                  rotation=float(rng.uniform(0, 360)), osm_id=i)
        for i in range(80)
    ]
    whole, whole_stats = level_building_pads(
        ground, buildings, _Transformer(), CELL, road_mask=street)
    assert whole_stats["levelled"] > 20

    monkeypatch.setattr(building_pads, "_BAND_ROWS", 7)   # narrower than any pad
    banded, banded_stats = level_building_pads(
        ground, buildings, _Transformer(), CELL, road_mask=street)
    assert np.array_equal(banded, whole)
    assert banded_stats == whole_stats


def test_a_terrain_that_is_not_square(monkeypatch):
    """Rows are north to south and columns west to east, with a different
    count of each: a building near the east end of a wide terrain and one
    near the north end of a tall one both get their pad under their own
    box."""
    for height, width, x, z in ((129, 513, 900.0, 120.0), (513, 129, 120.0, 900.0)):
        cols = np.arange(width) * CELL
        ground = np.repeat((50.0 + 0.05 * cols)[None, :], height, axis=0)

        class _Rect(_Transformer):
            def transform_points(self, points, elevation_array=None):
                out = []
                for p in points:
                    px, pz = round(p["x"] * 1000, 3), round(p["y"] * 1000, 3)
                    y = 0.0
                    if elevation_array is not None:
                        col = max(0, min(width - 1, int(px / CELL)))
                        row = max(0, min(height - 1, (height - 1) - int(pz / CELL)))
                        y = float(elevation_array[row, col])
                    out.append({"x": px, "y": y, "z": pz})
                return out

        villa = _building(VILLA, x, z)
        out, stats = level_building_pads(ground, [villa], _Rect(), CELL)
        assert out.shape == (height, width)
        assert stats["levelled"] == 1 and stats["still_open"] == 0 and stats["made_worse"] == 0

        placed = place_building(villa, _Rect())
        moved = np.argwhere(np.abs(out - ground) > 1e-6)
        rows, cols_moved = moved[:, 0], moved[:, 1]
        # What moved lies around the building, on both axes.
        assert abs(cols_moved.mean() * CELL - placed.centre_x) < 4.0
        assert abs(((height - 1) - rows.mean()) * CELL - placed.centre_z) < 4.0
        row = (height - 1) - int(round(placed.centre_z / CELL))
        col = int(round(placed.centre_x / CELL))
        patch = out[row - 2:row + 3, col - 2:col + 3]
        assert np.ptp(patch) < 1e-6                      # flat under the box


# --- the heightmap step ---------------------------------------------------------

def _way(highway: str, x: float, width: float = 0.0) -> dict:
    """A north-south way across the terrain at ``x`` metres."""
    props = {"highway": highway}
    if width:
        props["built_width_m"] = width
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": [[x, 0.0], [x, 768.0]]}}


class _Job:
    def __init__(self):
        self.degradations, self.logs = [], []

    def add_log(self, text, level="info"):
        self.logs.append((level, text))


def _run_step(ground, buildings, ways, transformer=_Transformer(), warped=True, job=None):
    from services.heightmap_generator import _seat_buildings_step

    extent = (SIZE - 1) * CELL
    metadata = {"bounds": (0.0, 0.0, extent, extent), "warped_to_terrain": warped}
    corridor = np.ones(ground.shape, dtype=np.uint8)   # "some road was drawn"
    return _seat_buildings_step(
        ground, buildings, transformer, metadata, CELL,
        {"type": "FeatureCollection", "features": ways}, corridor, None, job,
    )


def test_the_step_keeps_every_built_road():
    """Through the heightmap step, with real road features: a residential
    street and a service way through the box both stay as they lie (#712,
    owner 2026-12-20: every built road is kept from pads, a driveway too);
    with no way the pad levels that ground (the control)."""
    ground = _slope(-0.05)
    villa = _building(VILLA, 300.0, 300.0)
    placed = place_building(villa, _Transformer())
    row = (SIZE - 1) - int(round(placed.centre_z / CELL))
    col = int(round(placed.centre_x / CELL))
    x = col * CELL

    out, stats = _run_step(ground, [dict(villa)], [])
    assert stats["levelled"] == 1
    assert np.ptp(out[row, col - 2:col + 3]) < 1e-6      # no way: all on the pad

    for highway in ("service", "residential"):
        out, stats = _run_step(ground, [dict(villa)], [_way(highway, x)])
        assert np.array_equal(out[:, col], ground[:, col]), highway  # did not move
        assert np.ptp(out[row, col - 2:col + 3]) > 0.1, highway


def test_without_the_terrain_raster_pack_houses_go_back_to_the_base_game():
    """The step needs the warped terrain raster. A run that has none must not
    ship villas that need a level plot: they become base-game houses, the
    ground is left alone, and the run says so."""
    ground = _slope(-0.05)
    from config.buildings import select_building_prefab

    for transformer, warped in ((None, True), (_Transformer(), False)):
        pack, base = _pack_building(300, 300), _building(VILLAGE_HOUSE, 400, 400)
        # The pack's barn stands deeper than the base game's: it can stay.
        barn = _building(select_building_prefab(
            "Building_Barn", 450.0, (30.0, 15.0), pack="sfp_objects"), 500, 500)
        barn.update(prefab_category="Building_Barn", footprint_bbox_m2=450.0,
                    footprint_box_m=[30.0, 15.0], footprint_bearing_deg=0.0)
        barn_was = barn["enfusion_prefab"]
        assert barn_was in BUILDING_PREFAB_ADDON
        was, job = pack["enfusion_prefab"], _Job()
        out, stats = _run_step(ground, [pack, base, barn], [], transformer, warped, job)
        assert out is ground and stats is None
        assert pack["enfusion_prefab"] not in BUILDING_PREFAB_ADDON
        assert pack["object_pack_fallback"] == was
        assert base["enfusion_prefab"] == VILLAGE_HOUSE
        assert barn["enfusion_prefab"] == barn_was and "object_pack_fallback" not in barn
        assert [d["key"] for d in job.degradations] == ["building_pads_unavailable"]


def test_a_run_without_pack_houses_is_not_flagged_when_the_step_cannot_run():
    job = _Job()
    base = _building(VILLAGE_HOUSE, 400, 400)
    out, stats = _run_step(_slope(-0.05), [base], [], None, True, job)
    assert stats is None and job.degradations == []


def test_a_failing_step_does_not_fail_the_job_or_leave_half_a_swap(monkeypatch):
    """`seat_buildings` swaps prefabs as it goes. If it dies after a swap,
    nothing of that run may be left in the buildings: all pack houses go
    back to the base game the same way, and the ground is untouched."""
    ground = _slope(-0.05)
    pack = _pack_building(300, 300)
    was, job = pack["enfusion_prefab"], _Job()

    def boom(elevation, buildings, *args, **kwargs):
        buildings[0]["enfusion_prefab"] = "half/a/swap.et"
        raise RuntimeError("no")

    monkeypatch.setattr(building_pads, "seat_buildings", boom)
    out, stats = _run_step(ground, [pack], [], job=job)
    assert out is ground and stats is None
    assert pack["object_pack_fallback"] == was
    assert pack["enfusion_prefab"] not in BUILDING_PREFAB_ADDON
    assert pack["enfusion_prefab"] != "half/a/swap.et"
    assert any(level == "warning" and "could not be levelled" in text
               for level, text in job.logs)
    assert [d["key"] for d in job.degradations] == ["building_pads_unavailable"]



# --- #540: no ground in the floor --------------------------------------------

HANGAR = "Prefabs/Structures/Airport/Hangar_01/Hangar_01.et"
HAYLOFT = "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Hayloft_E_01_wood_red.et"


def _ground_in_floor(elevation, prefab, origin_x, origin_z, yaw) -> float:
    """How far the highest ground in the building's box reaches above
    ``BUILDING_FLOOR_CLEARANCE_M`` under its floor, measured from the layer's
    own numbers (the Y it writes and the measured floor), at 0.5 m over the
    box: > 0 is terrain and grass coming up through the floor."""
    if BUILDING_PREFAB_RELATIVE_Y[prefab]:
        origin_y = _height_at(elevation, origin_x, origin_z) + building_layer_y(prefab, 0.0)
    else:
        cx, cz = local_to_world(*BUILDING_PREFAB_CENTRE_M[prefab], yaw)
        origin_y = building_layer_y(prefab, _height_at(elevation, origin_x + cx, origin_z + cz))
    # A floor above 0.3 m is counted as 0.3 m (BUILDING_FLOOR_SLACK_CAP_M).
    floor = origin_y + min(BUILDING_PREFAB_FLOOR_M[prefab], 0.3)
    highest = max(_height_at(elevation, x, z)
                  for x, z in _box_samples(prefab, origin_x, origin_z, yaw))
    return highest - (floor - BUILDING_FLOOR_CLEARANCE_M)


def test_every_prefab_with_a_guid_has_a_measured_floor():
    assert set(BUILDING_PREFAB_FLOOR_M) == set(BUILDING_PREFAB_GUIDS)
    assert all(-0.5 <= floor <= 2.0 for floor in BUILDING_PREFAB_FLOOR_M.values())


def test_a_floor_at_the_origin_is_lifted_and_a_raised_one_is_not():
    """The Workbench measurement: the hangar's floor lies 2 cm under its
    origin, the village house's 0.34 m over it."""
    assert config_buildings.building_floor_lift_m(HANGAR) == pytest.approx(0.07)
    assert config_buildings.building_floor_lift_m(VILLAGE_HOUSE) == 0.0
    assert building_layer_y(HANGAR, 0.0) == pytest.approx(0.07)
    assert building_layer_y(HALL, 40.0) == pytest.approx(40.0)   # its floor is 0.10


@pytest.mark.parametrize("prefab, per_m", [(HANGAR, 0.01), (HAYLOFT, 0.02), (HOUSE04, 0.04)])
def test_ground_rising_into_the_floor_gets_a_pad(prefab, per_m):
    """The owner's ESOK3 hangar: a gentle slope, metres of foundation, so no
    daylight anywhere, but the uphill half of the box lies above the floor.
    The pad levels it, and afterwards no ground reaches the floor."""
    ground = _slope(per_m, 0.4 * per_m)
    building = _building(prefab, 300, 300, rotation=25.0)
    placed = place_building(building, _Transformer())
    ox, oz = placed.origin
    assert _gap_under(ground, prefab, ox, oz, placed.yaw_deg) < 0          # no daylight
    before = _ground_in_floor(ground, prefab, ox, oz, placed.yaw_deg)
    assert before > 0.05                                   # the defect is in the fixture

    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["levelled"] == 1 and stats["floor_breached"] == 1
    assert stats["floor_still_breached"] == 0 and stats["made_worse"] == 0
    assert _ground_in_floor(out, prefab, ox, oz, placed.yaw_deg) <= 1e-6


def test_a_hangar_on_flat_ground_is_lifted_not_levelled():
    """Flat ground at the origin's height would touch a floor that lies at
    the origin: the lift clears it, so no pad and the raster is untouched."""
    ground = _slope(0.0)
    building = _building(HANGAR, 300, 300)
    placed = place_building(building, _Transformer())
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["considered"] == 1 and stats["levelled"] == 0 and stats["floor_breached"] == 0
    assert np.array_equal(out, ground)
    assert _ground_in_floor(out, HANGAR, *placed.origin, placed.yaw_deg) <= 1e-6


def test_without_the_lift_flat_ground_would_reach_the_hangar_floor(monkeypatch):
    """The lift is what clears it: with the floor taken at its measured
    height alone, the flat ground lies above the clearance."""
    ground = _slope(0.0)
    placed = place_building(_building(HANGAR, 300, 300), _Transformer())
    monkeypatch.setattr(config_buildings, "building_floor_lift_m", lambda path: 0.0)
    assert _ground_in_floor(ground, HANGAR, *placed.origin, placed.yaw_deg) > 0


def test_a_raised_floor_on_a_gentle_slope_keeps_its_natural_ground():
    """The retextured cottage's floor is 1.16 m up (counted as 0.3 m): 1 %
    of slope stays under it, and its foundation reaches 1.9 m. No pad."""
    ground = _slope(0.01)
    building = _building(COTTAGE, 300, 300)
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
    assert stats["considered"] == 1 and stats["levelled"] == 0
    assert stats["floor_breached"] == 0
    assert np.array_equal(out, ground)


def test_a_town_on_rough_ground_ends_with_less_ground_in_floors():
    """The rough town again, judged by #540's measure: levelling only ever
    takes ground out of floors overall, and fixes most of what it can."""
    rng = np.random.default_rng(540)
    cols = np.arange(SIZE) * CELL
    north = ((SIZE - 1) - np.arange(SIZE)) * CELL
    ground = (50.0 + 0.03 * cols[None, :] + 0.02 * north[:, None]
              + 1.5 * np.sin((cols[None, :] - north[:, None]) / 31.0))
    prefabs = [HANGAR, HAYLOFT, HOUSE04, VILLAGE_HOUSE, SHED, LONG_COWSHED]
    buildings = []
    for i in range(36):
        x, z = rng.uniform(150, 620, size=2)
        buildings.append(_building(prefabs[i % len(prefabs)], float(x), float(z),
                                   rotation=float(rng.uniform(0, 360)), osm_id=5400 + i))
    placed = [place_building(b, _Transformer()) for b in buildings]

    def breached(elevation):
        return np.array([
            _ground_in_floor(elevation, b["enfusion_prefab"], *p.origin, p.yaw_deg)
            for b, p in zip(buildings, placed)
        ])

    before = breached(ground)
    assert (before > 0.05).sum() >= 10                  # the town has the defect
    out, stats = level_building_pads(ground, buildings, _Transformer(), CELL)
    after = breached(out)
    # The stats read the vertices, the test 0.5 m samples between them: the
    # vertices can only see more.
    assert stats["floor_breached"] >= int((before > 1e-6).sum())
    assert stats["floor_still_breached"] >= int((after > 1e-6).sum())
    assert (after > 1e-6).sum() <= (before > 1e-6).sum() // 3
    assert stats["made_worse"] == 0


def test_a_pad_meets_a_street_on_a_bank_not_a_step(monkeypatch):
    """#712: a plot on a slope with a street 6.6 m past its east wall. The
    street is kept; the ground is met on a bank of at most 1 in
    BUILDING_PAD_RING_PER_M down to it (the pad's own ground with
    BUILDING_PAD_ROAD_STEP_M to spare). Before #712 the apron stood over the
    street's edge (on SE_59N_15E a track the pad lifted rose a metre in the
    two metres before the street it ends at). A metre closer, the bank
    would cut the pad's own ground: the pad is withdrawn."""
    from config.buildings import BUILDING_PAD_RING_PER_M, BUILDING_PAD_ROAD_STEP_M

    ground = _slope(-0.12)                      # falls to the east
    building = _building(VILLA, 300, 300)
    street = np.zeros(ground.shape, dtype=bool)
    street[:, 156:158] = True                   # x = 312..314
    out, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                     road_mask=street)
    assert stats["levelled"] == 1 and stats["made_worse"] == 0
    assert _gaps(out, [building])[0] <= 1e-6
    assert np.array_equal(out[street], ground[street])
    moved = np.abs(out - ground)[:, 145:156]
    metres = (156 - np.arange(145, 156)) * CELL  # to the street's first vertex
    allowed = metres[None, :] / BUILDING_PAD_RING_PER_M + BUILDING_PAD_ROAD_STEP_M
    assert (moved <= allowed + 1e-6).all()

    # Control: without the bank the apron stands higher at the street.
    monkeypatch.setattr(building_pads, "_street_bank", lambda *a, **k: None)
    walled, _ = level_building_pads(ground, [building], _Transformer(), CELL,
                                    road_mask=street)
    assert np.abs(walled - ground)[:, 155].max() > np.abs(out - ground)[:, 155].max() + 0.15

    closer = np.zeros(ground.shape, dtype=bool)
    closer[:, 155:157] = True                   # x = 310..312
    _, stats = level_building_pads(ground, [building], _Transformer(), CELL,
                                   road_mask=closer)
    assert stats["levelled"] == 0 and stats["near_road"] == 1 and stats["blocked"] == 1


def test_every_built_road_is_kept_from_pads_712():
    """#712 (owner 2026-12-20): pads leave every built road alone, not only
    streets, over its built width and half a metre more each side; a
    bridge is not kept."""
    from services.heightmap_generator import _built_roads_mask

    bbox = (15.0, 59.0, 15.01, 59.01)          # 101 x 101 vertices, 2 m
    shape = (101, 101)

    def way(highway, lon, width, **props):
        return {"type": "Feature",
                "properties": {"highway": highway, "built_width_m": width, **props},
                "geometry": {"type": "LineString",
                             "coordinates": [[lon, 59.001], [lon, 59.009]]}}

    # A 4.5 m service way: 2.25 + 0.5 m each side of its line, centred on
    # the vertex the line runs through, so its edge never meets a pad's wall.
    mask = _built_roads_mask({"features": [way("service", 15.005, 4.5)]}, shape, bbox, 2.0)
    cols = np.flatnonzero(mask[50])
    assert cols.tolist() == [49, 50, 51]                 # the line is at 50
    wide = _built_roads_mask({"features": [way("tertiary", 15.005, 8.0)]}, shape, bbox, 2.0)
    assert np.flatnonzero(wide[50]).size > cols.size

    path = way("path", 15.002, 1.5)
    bridge = way("service", 15.008, 4.5, bridge="yes")
    mask = _built_roads_mask({"features": [path, bridge]}, shape, bbox, 2.0)
    assert mask[50, 20] and not mask[50, 75:].any()


def test_a_road_is_kept_by_its_true_distance_722():
    """#722 (SW_016 on SE_59N_15E): the kept road was drawn with PIL, which
    puts a line on the pixel its coordinate truncates to, up to a vertex
    west and north of the way. Its east edge was left to a pad (0.87 m
    above the road). Now every vertex within built / 2 + the margin of the
    true line is kept, and none further, on both sides of a way that runs
    off the grid at an angle."""
    from shapely.geometry import LineString, Point

    from config.buildings import BUILDING_PAD_ROAD_MARGIN_M
    from services.heightmap_generator import _built_roads_mask

    shape, cell = (101, 101), 2.0
    bbox = (0.0, 0.0, 200.0, 200.0)               # metres, vertex i at 2 i
    line = [(100.9, 10.3), (120.3, 189.7)]
    way = {"type": "Feature", "properties": {"highway": "service", "built_width_m": 4.5},
           "geometry": {"type": "LineString", "coordinates": [[x, 200.0 - z] for x, z in line]}}
    mask = _built_roads_mask({"features": [way]}, shape, bbox, cell)
    true = LineString(line)
    radius = 2.25 + BUILDING_PAD_ROAD_MARGIN_M
    rows, cols = np.mgrid[20:80, 40:70]
    dist = np.vectorize(lambda r, c: true.distance(Point(c * cell, r * cell)))(rows, cols)
    kept = mask[rows, cols]
    assert kept[dist <= radius - 0.02].all()
    assert not kept[dist > radius + 0.02].any()


def _edge_change_722(slope: float, side: int, gap_m: float, phase_m: float):
    """#722: a VILLA on a slope and a 4.5 m service way beside it, at a slant
    (1 in 20) and ``phase_m`` off the vertex grid, ``gap_m`` from its box on
    ``side`` (-1 west, 1 east). Through the heightmap step: the largest
    change of the ground at either edge of the way beside the house
    (bilinear, as the road reads it), and the step's stats."""
    from services.utils.terrain_surface import sample_surface_local

    ground = _slope(slope)
    villa = _building(VILLA, 300.0, 300.0)
    placed = place_building(villa, _Transformer())
    x0 = placed.centre_x + side * (placed.half_size[0] + gap_m + 2.25) + phase_m
    k = 0.05
    way = {"type": "Feature", "properties": {"highway": "service", "built_width_m": 4.5},
           "geometry": {"type": "LineString",
                        "coordinates": [[x0 - k * 300.0, 0.0], [x0 + k * 468.0, 768.0]]}}
    out, stats = _run_step(ground, [dict(villa)], [way])
    extent = (SIZE - 1) * CELL
    zs = np.arange(placed.centre_z - 20.0, placed.centre_z + 20.0, 0.5)
    xs = x0 + k * (zs - 300.0)
    n = np.array([1.0, -k]) / np.hypot(1.0, k)
    worst = 0.0
    for edge in (-1.0, 1.0):
        ex, ez = xs + edge * 2.25 * n[0], zs + edge * 2.25 * n[1]
        moved = (sample_surface_local(out, ex, ez, (extent, extent))
                 - sample_surface_local(ground, ex, ez, (extent, extent)))
        worst = max(worst, float(np.abs(moved).max()))
    return worst, stats


@pytest.mark.parametrize("slope", [-0.1, -0.06, 0.06, 0.1])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("gap_m", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("phase_m", [0.0, 0.5, 1.0, 1.5])
def test_a_pad_beside_a_road_leaves_its_edges_722(slope, side, gap_m, phase_m):
    """#722 (Vretavägen and SW_016 on SE_59N_15E): a road's edge lies
    between vertices, and the road reads the next vertex out. The pads
    measured their bank from the nearest kept vertex, a whole cell from
    that one, and let it move 0.75 m. Now they measure it from the road:
    the ground at either edge moves at most 0.2 m, whatever the side, the
    gap and where the way lies on the grid."""
    worst, _ = _edge_change_722(slope, side, gap_m, phase_m)
    assert worst <= 0.2, worst


def test_the_pad_edge_control_722(monkeypatch):
    """The control: measured from the nearest kept vertex, as before #722,
    a pad beside the same road moves its edge by more than 0.3 m."""
    import services.heightmap_generator as hg

    reach = hg._built_roads_reach
    monkeypatch.setattr(hg, "_built_roads_reach", lambda *a, **k: (reach(*a, **k)[0], None))
    worst = max(_edge_change_722(0.1, 1, 1.0, phase)[0] for phase in (0.0, 0.5))
    assert worst > 0.3, worst


def test_pads_are_still_cut_beside_a_road_722():
    """Measured from the road, a pad beside it on a gentle slope is still
    cut where its bank allows it (not every one is withdrawn)."""
    levelled = sum(_edge_change_722(0.06, side, gap, 0.0)[1]["levelled"]
                   for side in (-1, 1) for gap in (1.0, 2.0, 3.0))
    assert levelled > 0


def _trench(gap_m: float):
    """A VILLA on a slope, a 4.5 m service way ``gap_m`` beside its box. The
    worst excess of the ground's change over a 1-in-4 bank from the road's
    edge (plus 0.3 m), within 8 m of the edge, and the road's own column."""
    ground = _slope(-0.2)
    villa = _building(VILLA, 300.0, 300.0)
    placed = place_building(villa, _Transformer())
    row = (SIZE - 1) - int(round(placed.centre_z / CELL))
    road_x = placed.centre_x + placed.half_size[0] + gap_m + 2.25
    out, stats = _run_step(ground, [dict(villa)], [_way("service", road_x, 4.5)])
    xs = np.arange(SIZE) * CELL
    from_edge = np.abs(xs - road_x) - 2.25
    near = (from_edge > 0) & (from_edge <= 8.0)
    excess = np.abs(out[row] - ground[row])[near] - (from_edge[near] / 4.0 + 0.3)
    col = int(round(road_x / CELL))
    return float(excess.max()), stats, np.array_equal(out[:, col], ground[:, col])


@pytest.mark.parametrize("gap_m", [1.0, 3.0, 6.0])
def test_a_service_way_beside_a_raised_pad_is_not_in_a_trench_712(gap_m):
    """#712, v2.0.0 W1: a 4.5 m service way beside a house on a slope. Its
    pad made a plinth and the way stayed on natural ground, 1-2.5 m below,
    the road's edge against the wall. Now the ground beside the road changes
    no more than a 1-in-4 bank from its edge allows, plus 0.3 m, and the
    road does not move."""
    excess, stats, road_kept = _trench(gap_m)
    assert excess <= 0.0, (gap_m, excess)
    assert road_kept


def test_the_trench_control_without_the_withdrawal_712(monkeypatch):
    """The control: without the withdrawal the same house raises a plinth
    the road meets well above a 1-in-4 bank."""
    import services.building_pads as bp

    monkeypatch.setattr(bp, "BUILDING_PAD_ROAD_STEP_M", 1e9)
    excess, stats, _ = _trench(3.0)
    assert stats["levelled"] == 1 and excess > 0.0


@pytest.mark.parametrize("street_col", [154, 155, 156, 157, 158, 160, 170, 240])
@pytest.mark.parametrize("fall", [-0.12, -0.05, 0.2])
def test_the_road_distance_in_tiles_withdraws_the_same_pads(monkeypatch, street_col, fall):
    """The distance to the nearest kept road is worked out only as far as a
    pad's largest change can reach, tile by tile. Every pad is levelled or
    withdrawn as with the distance over the whole map."""
    from scipy import ndimage

    from services.utils import tiles

    ground = _slope(fall)
    buildings = [_building(VILLA, 300, 300), _building(VILLA, 120, 420), _building(VILLA, 330, 110)]
    street = np.zeros(ground.shape, dtype=bool)
    street[:, street_col:street_col + 2] = True
    street[40:42, :100] = True

    monkeypatch.setattr(tiles, "EDT_TILE", 32)
    out, stats = level_building_pads(ground, buildings, _Transformer(), CELL, road_mask=street)

    def whole(mask, reach_px, scale=1.0, dtype=np.float32, invert=False):
        assert invert
        return (ndimage.distance_transform_edt(~mask) * scale).astype(dtype)

    monkeypatch.setattr(tiles, "edt_within", whole)
    want, want_stats = level_building_pads(ground, buildings, _Transformer(), CELL, road_mask=street)
    assert stats == want_stats
    np.testing.assert_array_equal(out, want)


def test_the_road_distance_cases_cover_both_outcomes():
    """The control for the test above: its streets withdraw a pad in some
    cases and let every pad through in others."""
    seen = set()
    for street_col in (155, 170):
        ground = _slope(-0.12)
        street = np.zeros(ground.shape, dtype=bool)
        street[:, street_col:street_col + 2] = True
        _, stats = level_building_pads(ground, [_building(VILLA, 300, 300)], _Transformer(), CELL,
                                       road_mask=street)
        seen.add((stats["near_road"], stats["levelled"]))
    assert seen == {(1, 0), (0, 1)}


# ---------------------------------------------------------------------------
# The street bank, a tile at a time where a pad moves the ground
# ---------------------------------------------------------------------------

def _bank_over_the_band(change, moved, streets, top, bottom, span, cell, road_distance, banks):
    """The street bank as ``_apply`` took it before: one distance transform
    over the whole band of rows, between the first pad and the last."""
    key = ("band", top, bottom, span.start, span.stop)
    if key in banks:
        cap = banks[key]
    else:
        cap = banks[key] = building_pads._street_bank(streets, top, bottom, span, cell, road_distance)
    if cap is not None:
        np.clip(change, -cap, cap, out=change)


def _town_by_streets(dtype, with_distance):
    """Villas and sheds on rolling ground between streets a few metres from
    their walls, some of them near no street at all."""
    from scipy import ndimage

    rng = np.random.default_rng(11)
    cols = np.arange(SIZE) * CELL
    north = ((SIZE - 1) - np.arange(SIZE)) * CELL
    ground = (50.0 + 0.07 * cols[None, :] - 0.05 * north[:, None]
              + ndimage.gaussian_filter(rng.normal(0.0, 6.0, (SIZE, SIZE)), 8)).astype(dtype)
    streets = np.zeros(ground.shape, dtype=bool)
    for col in (60, 150, 151, 262):
        streets[:, col] = True
    for row in (70, 200, 201, 330):
        streets[row, :300] = True
    buildings = []
    for k in range(70):
        x, z = rng.uniform(40.0, 720.0, 2)
        buildings.append(_building(VILLA if k % 3 else SHED, float(x), float(z),
                                   rotation=float(rng.uniform(0.0, 360.0)), osm_id=k + 1))
    # Rows along the streets, a wall 2 to 9 m from each, on either side.
    for street_x, side in ((120.0, 1), (300.0, -1), (302.0, 1), (524.0, -1), (524.0, 1)):
        for k, z in enumerate(np.arange(50.0, 720.0, 34.0)):
            gap = 2.0 + (k * 1.7) % 7.0
            buildings.append(_building(SHED if k % 4 == 0 else VILLA, street_x + side * (gap + 6.0), float(z),
                                       rotation=float(k % 3) * 7.0, osm_id=len(buildings) + 1))
    distance = None
    if with_distance:
        # As the heightmap step gives it: half precision, inf where far.
        metres = ndimage.distance_transform_edt(~streets) * CELL - 0.7
        distance = np.where(metres < 8.0, np.maximum(metres, 0.0), np.inf).astype(np.float16)
    return ground, streets, buildings, distance


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("with_distance", [False, True])
@pytest.mark.parametrize("withdraw", [True, False])
def test_the_street_bank_in_tiles_gives_the_bands_terrain(monkeypatch, dtype, with_distance, withdraw):
    """``withdraw`` off: no pad is withdrawn for standing too near a street,
    so every pad by one leans on the bank."""
    ground, streets, buildings, distance = _town_by_streets(dtype, with_distance)
    if not withdraw:
        monkeypatch.setattr(building_pads, "BUILDING_PAD_ROAD_STEP_M", 1e9)

    def level():
        return level_building_pads(ground, [dict(b) for b in buildings], _Transformer(), CELL,
                                   road_mask=streets, road_distance=distance)

    monkeypatch.setattr(building_pads, "_BAND_ROWS", 96)
    with monkeypatch.context() as patch:
        patch.setattr(building_pads, "_cap_to_street_bank", _bank_over_the_band)
        want, want_stats = level()
        # The controls: pads are cut, some are withdrawn at a street, and
        # the bank holds some of the others back.
        patch.setattr(building_pads, "_street_bank", lambda *a, **k: None)
        free, _ = level()
    assert want_stats["levelled"] > 25 and (want_stats["near_road"] > 3) == withdraw
    held = np.abs(free - ground) > np.abs(want - ground) + 0.05
    assert held.sum() > 120 and (free != want).sum() > 200, (int(held.sum()), int((free != want).sum()))
    assert (np.abs(want - ground) > 0.05).sum() > 3000

    asked = []
    bank = building_pads._street_bank

    def counted(streets, top, bottom, span, cell, road_distance=None):
        asked.append((bottom - top) * (span.stop - span.start))
        return bank(streets, top, bottom, span, cell, road_distance)

    for tile in (16, 50, 256):
        monkeypatch.setattr(building_pads, "_BANK_TILE", tile)
        monkeypatch.setattr(building_pads, "_street_bank", counted)
        del asked[:]
        got, stats = level()
        assert stats == want_stats
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), tile
        assert asked
        if tile == 16:
            # Only the tiles round the pads, each once however many rounds.
            assert len(asked) == len(set(asked)) or sum(asked) < SIZE * SIZE
            assert sum(asked) < 0.6 * SIZE * SIZE


def test_seat_buildings_is_the_same_with_the_bank_in_tiles(monkeypatch):
    """Through ``seat_buildings`` and its rounds, with the object pack's
    houses falling back where their plot cannot be levelled."""
    ground, streets, buildings, distance = _town_by_streets(np.float32, True)

    def seat():
        trial = [dict(b) for b in buildings]
        out, stats = seat_buildings(ground, trial, _Transformer(), CELL,
                                    road_mask=streets, road_distance=distance)
        return out, stats, [(b["enfusion_prefab"], b["rotation_deg"]) for b in trial]

    with monkeypatch.context() as patch:
        patch.setattr(building_pads, "_cap_to_street_bank", _bank_over_the_band)
        want, want_stats, want_prefabs = seat()
    assert want_stats["fell_back"] > 0 and want_stats["levelled"] > 10              # presence
    monkeypatch.setattr(building_pads, "_BANK_TILE", 32)
    got, stats, prefabs = seat()
    assert stats == want_stats and prefabs == want_prefabs
    assert got.tobytes() == want.tobytes()
