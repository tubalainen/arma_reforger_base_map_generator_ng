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
    BUILDING_PREFAB_CENTRE_M,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_FOUNDATION_M,
    BUILDING_PREFAB_GUIDS,
    BUILDING_PREFAB_RELATIVE_Y,
    local_to_world,
    world_to_local,
    written_yaw_deg,
)
from services import building_pads  # noqa: E402
from services.building_pads import level_building_pads, place_building  # noqa: E402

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
    """5 % under the village house: ~0.3 m of fall inside the box, 4.37 m of
    foundation. No pad, and the raster comes back identical."""
    ground = _slope(0.05)
    assert _gap_under(ground, VILLAGE_HOUSE, 200.14, 199.84, 0.0) < 0
    out, stats = level_building_pads(
        ground, [_building(VILLAGE_HOUSE, 200, 200)], _Transformer(), CELL,
    )
    assert stats["considered"] == 1 and stats["levelled"] == 0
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
    """Just inside the limit: no pad. Just past it: a pad."""
    ground = _slope(0.05)
    building = _building(VILLAGE_HOUSE, 200, 200)
    placed = place_building(building, _Transformer())
    rows, cols, dist = building_pads._distance_to_box(
        placed, placed.half_size,
        building_pads._window(placed, 20.0, CELL, SIZE, SIZE), CELL, SIZE,
    )
    core_low = ground[rows, cols][dist <= BUILDING_PAD_GROW_M].min()
    drop = _height_at(ground, *placed.origin) - core_low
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


# --- registration: the pad is where the LAYER puts the building ---------------

_BLOCK_RE = re.compile(
    r'^\w+ : "\{[0-9A-F]{16}\}(?P<path>[^"]+)" \{[^\n]*\n'
    r' coords (?P<x>-?[\d.]+) (?P<y>-?[\d.]+) (?P<z>-?[\d.]+)\n'
    r'(?: angles 0 (?P<yaw>-?[\d.]+) 0\n)?',
    re.MULTILINE,
)


def test_the_pad_lies_under_the_box_the_layer_text_describes(monkeypatch):
    """One building of each measured prefab (base game and object pack), each at its own yaw, each
    given a foundation too shallow for the slope. The heightmap is levelled,
    the real emitter writes buildings.layer, and each box is rebuilt from the
    layer's own ``coords`` and ``angles``. The ground under every one of them
    must be flat and must carry the building."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    paths = sorted(BUILDING_PREFAB_GUIDS)
    for path in paths:
        # Shallow enough that even the 3.6 m shed shows daylight here.
        monkeypatch.setitem(BUILDING_PREFAB_FOUNDATION_M, path, 0.02)
    ground = _slope(0.05, -0.03)
    buildings = []
    for i, path in enumerate(paths):
        x = 70.0 + (i % 5) * 130.0 + 2.1 * i
        z = 80.0 + (i // 5) * 140.0 + 1.3 * i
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
