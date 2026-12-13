"""#452: a hangar's doors face the nearest runway, taxiway or apron.

Hangar_01 opens on its local +Z side (config.buildings
HANGAR_DOOR_BEARING_OFFSET_DEG, measured on the base game's Eden hangar).
services.aeroways.mark_hangar_doors gives each would-be hangar the bearing to
the nearest built pavement; feature_extractor picks, of the two yaws that lay
the prefab on its footprint, the one that opens the doors towards it. A #424
row keeps its hangars where they were: only the half turn changes.
"""

from __future__ import annotations

import copy
import math

import pytest

import config.buildings as B
from config.landmarks import AEROWAY_AREA_VALUES
from services.aeroways import apron_features, mark_hangar_doors, merge_aeroways_into_roads
from services.osm_service import CATEGORY_SELECTORS

_LAT, _LON = 59.44, 13.34
_M_LON = 111320.0 * math.cos(math.radians(_LAT))
_M_LAT = 110540.0
HANGAR = B.KNOWN_BUILDING_PREFABS["Building_Hangar"]


def _ll(east, north):
    return [_LON + east / _M_LON, _LAT + north / _M_LAT]


def _unit(bearing):
    t = math.radians(bearing)
    return math.sin(t), math.cos(t)


def _box(idx, long_m, short_m, bearing=20.0, btype="hangar"):
    (ex, ny), (px, py) = _unit(bearing), _unit(bearing + 90.0)
    corners = [_ll(sl * long_m / 2 * ex + ss * short_m / 2 * px,
                   sl * long_m / 2 * ny + ss * short_m / 2 * py)
               for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [corners]},
            "properties": {"osm_id": 452000 + idx, "building_type": btype, "height": 0, "name": ""}}


def _taxiway(side_bearing, distance, along=20.0, half_length=300.0):
    """A concrete taxiway running along ``along``, ``distance`` m from the
    origin towards ``side_bearing``."""
    sx, sy = _unit(side_bearing)
    ax, ay = _unit(along)
    cx, cy = sx * distance, sy * distance
    return {"type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [
                _ll(cx - ax * half_length, cy - ay * half_length),
                _ll(cx + ax * half_length, cy + ay * half_length)]},
            "properties": {"osm_id": 9001, "aeroway": "taxiway", "surface": "concrete"}}


def _apron(side_bearing, distance, size=120.0, surface=""):
    sx, sy = _unit(side_bearing)
    cx, cy = sx * distance, sy * distance
    h = size / 2
    ring = [_ll(cx + a, cy + b) for a, b in ((-h, -h), (h, -h), (h, h), (-h, h), (-h, -h))]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"osm_id": 9002, "aeroway": "apron", "surface": surface}}


def _run(buildings, pavement):
    osm = {"buildings": {"type": "FeatureCollection", "features": copy.deepcopy(buildings)},
           "aeroways": {"type": "FeatureCollection", "features": list(pavement)}}
    stats = merge_aeroways_into_roads(osm)
    from services.feature_extractor import extract_building_features
    got = extract_building_features(osm["buildings"], "SE")["buildings"]
    return got, stats


def _door(b):
    """(east, north) unit vector the placed hangar's doors open towards."""
    return B.local_to_world(0.0, 1.0, b["rotation_deg"] + B.HANGAR_DOOR_BEARING_OFFSET_DEG)


def _towards(b, side_bearing):
    dx, dy = _door(b)
    sx, sy = _unit(side_bearing)
    return dx * sx + dy * sy


# --- the rule -----------------------------------------------------------------

def test_door_offset_is_the_measured_local_plus_z():
    # Hangar_01 opens on +Z: placed at yaw t its doors face bearing t.
    assert B.HANGAR_DOOR_BEARING_OFFSET_DEG == 0.0
    assert B.local_to_world(0.0, 1.0, 270.0) == pytest.approx((-1.0, 0.0), abs=1e-9)


@pytest.mark.parametrize("yaw, bearing, want", [
    (110.0, 110.0, 110.0), (110.0, 290.0, 290.0), (110.0, 200.0, 110.0),
    (110.0, 201.0, 290.0), (0.0, 175.0, 180.0), (110.0, None, 110.0),
])
def test_hangar_door_yaw_picks_the_half_turn(yaw, bearing, want):
    assert B.hangar_door_yaw(yaw, bearing) == pytest.approx(want)


# --- a hangar beside a taxiway (the issue's case) -------------------------------

@pytest.mark.parametrize("side", [110.0, 290.0])
def test_a_hangar_beside_a_taxiway_opens_onto_it(side):
    got, stats = _run([_box(1, 45.0, 38.0)], [_taxiway(side, 80.0)])
    assert stats["hangar_doors"] == 1
    assert len(got) == 1 and got[0]["enfusion_prefab"] == HANGAR
    assert got[0]["door_bearing_deg"] == pytest.approx(side, abs=0.5)
    assert _towards(got[0], side) > 0.99


def test_both_sides_are_the_same_footprint_turned_half_a_turn():
    east, _ = _run([_box(1, 45.0, 38.0)], [_taxiway(110.0, 80.0)])
    west, _ = _run([_box(1, 45.0, 38.0)], [_taxiway(290.0, 80.0)])
    assert (east[0]["rotation_deg"] - west[0]["rotation_deg"]) % 360.0 == pytest.approx(180.0)
    assert east[0]["center"] == west[0]["center"]


def test_without_pavement_the_424_yaw_stands():
    got, stats = _run([_box(1, 45.0, 38.0)], [])
    assert "hangar_doors" not in stats and "door_bearing_deg" not in got[0]
    assert got[0]["rotation_deg"] == pytest.approx((20.0 - 90.0) % 180.0)


def test_the_nearest_pavement_wins():
    got, _ = _run([_box(1, 45.0, 38.0)], [_taxiway(110.0, 200.0), _apron(290.0, 120.0)])
    assert _towards(got[0], 290.0) > 0.99


# --- rows (#424) keep their spacing ---------------------------------------------

def test_a_row_opens_onto_its_apron_and_keeps_its_spacing():
    box = _box(2, 135.0, 40.0)          # 3 x 44.4 along, X along the row
    plain, _ = _run([box], [])
    got, _ = _run([box], [_apron(290.0, 110.0, size=200.0)])
    assert len(got) == len(plain) == 3
    assert [b["center"] for b in got] == [b["center"] for b in plain]
    assert all(_towards(b, 290.0) > 0.99 for b in got)
    assert len({b["rotation_deg"] for b in got}) == 1


# --- what is fetched ------------------------------------------------------------

def test_aprons_are_fetched_as_areas():
    assert AEROWAY_AREA_VALUES == ("aerodrome", "apron")
    body = " ".join(CATEGORY_SELECTORS["aeroways"])
    assert 'way["aeroway"~"^(aerodrome|apron)$"]' in body
    assert 'relation["aeroway"~"^(aerodrome|apron)$"]' in body


def test_an_unpaved_apron_is_not_pavement():
    paved, grass = _apron(110.0, 80.0, surface="concrete"), _apron(110.0, 80.0, surface="grass")
    got = apron_features({"features": [paved, grass]})
    assert got == [paved]


def test_only_would_be_hangars_get_a_bearing():
    house = _box(3, 12.0, 9.0, btype="house")
    osm = {"buildings": {"type": "FeatureCollection", "features": [house]}}
    assert mark_hangar_doors(osm, [_taxiway(110.0, 80.0)], []) == 0
    assert "door_bearing_deg" not in house["properties"]


# --- a hangar that fits either way round may take the quarter turn ----------------

def test_a_square_hangar_turns_a_quarter_to_its_taxiway():
    # 36.3 x 35.8 m (the owner's ESOK, osm f4672532): both layouts fit equally.
    fits = B.hangar_row_fits(36.3, 35.8)
    assert abs(fits[0][0] - fits[1][0]) < B.HANGAR_FIT_TIE
    for side in (20.0, 110.0, 200.0, 290.0):
        got, _ = _run([_box(5, 36.3, 35.8)], [_taxiway(side, 80.0, along=side + 90.0)])
        assert len(got) == 1
        assert _towards(got[0], side) > 0.99, side


def test_a_long_hangar_never_turns_across_its_footprint():
    # 45 x 38 m: X along the long side. Pavement off its short end: the doors
    # may only take one of the two long-side yaws.
    got, _ = _run([_box(6, 45.0, 38.0)], [_taxiway(20.0, 80.0, along=110.0)])
    assert got[0]["rotation_deg"] % 180.0 == pytest.approx((20.0 - 90.0) % 180.0)


def test_quarter_turns_only_when_asked():
    assert B.hangar_door_yaw(0.0, 90.0) == pytest.approx(0.0)
    assert B.hangar_door_yaw(0.0, 90.0, quarter_turns=True) == pytest.approx(90.0)


def test_a_small_long_hangar_is_a_tie_and_turns_a_quarter_too():
    # 35 x 25 m, smaller than Hangar_01 both ways: both fits are the same number.
    fits = B.hangar_row_fits(35.0, 25.0)
    assert fits[0][0] == pytest.approx(fits[1][0])
    for side in (20.0, 110.0, 200.0, 290.0):
        got, _ = _run([_box(7, 35.0, 25.0)], [_taxiway(side, 80.0, along=side + 90.0)])
        assert _towards(got[0], side) > 0.99, side
