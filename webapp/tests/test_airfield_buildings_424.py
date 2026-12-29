"""#424: an airfield's hangars, terminal and control tower.

Karlstad Airport (SE_59N_13E, v1.37.0): five OSM hangars became four barns
and a factory hall, the terminal a municipal office, and no tower was
placed. Lantmäteriet registers the hangars as outbuildings and the terminal
as a public building; only OSM says what they are.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from shapely.geometry import box, mapping

from config import lm_buildings as cfg
from services.aeroways import aerodrome_polygons, mark_airfield_buildings
from services.lantmateriet import byggnader_service as bs
from services.osm_service import _building_properties, _process_landmark_elements


def _f(poly, **props):
    return {"type": "Feature", "geometry": mapping(poly), "properties": props}


def _fc(*feats):
    return {"type": "FeatureCollection", "features": list(feats)}


# --- What OSM says a building is ------------------------------------------

class TestOsmTags:
    def test_hangar_by_building_or_aeroway(self):
        assert _building_properties({"building": "hangar"}, 1, "way")["building_type"] == "hangar"
        assert _building_properties(
            {"building": "yes", "aeroway": "hangar"}, 1, "way")["building_type"] == "hangar"

    def test_terminal_by_aeroway_over_building_transportation(self):
        props = _building_properties(
            {"building": "transportation", "aeroway": "terminal"}, 1, "way")
        assert props["building_type"] == "terminal"

    def test_tower_on_a_building_outline(self):
        assert _building_properties(
            {"building": "yes", "aeroway": "tower"}, 1, "way")["building_type"] == "control_tower"
        assert _building_properties(
            {"building": "yes", "man_made": "tower", "service": "aircraft_control"},
            1, "way")["building_type"] == "control_tower"

    def test_other_buildings_unchanged(self):
        # The guard is tested against a populated case above; here the
        # untouched path keeps its old values.
        assert _building_properties({"building": "transportation"}, 1, "way")["building_type"] == "train_station"  # #880
        assert _building_properties({"building": "yes", "amenity": "school"}, 1, "way")["building_type"] == "school"
        assert _building_properties({"building": "yes", "man_made": "tower"}, 1, "way")["building_type"] == "tower"  # #880

    def test_tower_point_keeps_its_deciding_tags(self):
        feats = _process_landmark_elements([
            {"type": "node", "id": 5, "lat": 59.0, "lon": 13.0,
             "tags": {"aeroway": "tower", "name": "TWR"}},
        ])
        assert feats[0]["properties"]["aeroway"] == "tower"
        assert feats[0]["properties"]["kind"] == "tower"


# --- Lantmäteriet merge ----------------------------------------------------

def test_lm_outbuilding_under_an_osm_hangar_becomes_a_hangar():
    lm = {"type": "FeatureCollection", "lm_unknown_purposes": {}, "features": [
        _f(box(0, 0, 4, 2), osm_id="h", building_type="outbuilding", name="", height=0,
           lm_purpose="Komplementbyggnad;"),
        _f(box(10, 0, 14, 2), osm_id="t", building_type="public", name="", height=0,
           lm_purpose="Samhällsfunktion;Ospecificerad"),
        _f(box(20, 0, 24, 2), osm_id="o", building_type="outbuilding", name="", height=0,
           lm_purpose="Komplementbyggnad;"),
    ]}
    osm = {"features": [
        _f(box(0, 0, 4, 2), osm_id=1, building_type="hangar"),
        _f(box(10, 0, 14, 2), osm_id=2, building_type="terminal"),
        _f(box(20, 0, 24, 2), osm_id=3, building_type="yes"),
    ]}
    fc, stats = bs.merge_with_osm(lm, osm, None)
    types = {f["properties"]["osm_id"]: f["properties"]["building_type"] for f in fc["features"]}
    assert types == {"h": "hangar", "t": "terminal", "o": "outbuilding"}
    assert stats["airfield_from_osm"] == 2
    assert cfg.OSM_AIRFIELD_TYPES == {"hangar", "terminal", "control_tower"}


# --- One tower per aerodrome -----------------------------------------------

AERODROME = _f(box(0, 0, 100, 100), aeroway="aerodrome")


def _osm(buildings, landmarks=()):
    return {"buildings": _fc(*buildings), "landmarks": _fc(*landmarks)}


class TestAerodrome:
    def test_outline_read_from_the_aeroways(self):
        polys = aerodrome_polygons(_fc(AERODROME, _f(box(0, 0, 1, 1), aeroway="apron")))
        assert len(polys) == 1 and polys[0].area == 10000

    def test_largest_terminal_is_the_tower_the_rest_public(self):
        osm = _osm([
            _f(box(10, 10, 40, 20), osm_id=1, building_type="terminal"),
            _f(box(50, 10, 60, 20), osm_id=2, building_type="terminal"),
            _f(box(70, 70, 80, 80), osm_id=3, building_type="yes"),
            _f(box(200, 200, 210, 210), osm_id=4, building_type="yes"),
        ])
        stats = mark_airfield_buildings(osm, aerodrome_polygons(_fc(AERODROME)))
        props = {f["properties"]["osm_id"]: f["properties"] for f in osm["buildings"]["features"]}
        assert props[1]["building_type"] == "terminal"
        assert props[2]["building_type"] == "public"
        assert props[3].get("in_aerodrome") is True
        assert "in_aerodrome" not in props[4]
        assert stats["terminal_as_tower"] == 1 and stats["in_aerodrome"] == 3

    def test_a_mapped_tower_point_takes_the_place_of_the_terminal(self):
        osm = _osm(
            [_f(box(10, 10, 40, 20), osm_id=1, building_type="terminal")],
            [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [50, 50]},
              "properties": {"aeroway": "tower", "building": ""}}],
        )
        stats = mark_airfield_buildings(osm, aerodrome_polygons(_fc(AERODROME)))
        assert osm["buildings"]["features"][0]["properties"]["building_type"] == "public"
        assert stats["tower_mapped"] == 1

    def test_a_tower_building_takes_the_place_of_the_terminal(self):
        osm = _osm([
            _f(box(10, 10, 40, 20), osm_id=1, building_type="terminal"),
            _f(box(50, 50, 55, 55), osm_id=2, building_type="control_tower"),
        ])
        mark_airfield_buildings(osm, aerodrome_polygons(_fc(AERODROME)))
        types = [f["properties"]["building_type"] for f in osm["buildings"]["features"]]
        assert types == ["public", "control_tower"]

    def test_no_aerodrome_changes_nothing(self):
        osm = _osm([_f(box(10, 10, 40, 20), osm_id=1, building_type="terminal")])
        mark_airfield_buildings(osm, [])
        props = osm["buildings"]["features"][0]["properties"]
        assert props == {"osm_id": 1, "building_type": "terminal"}


# ---------------------------------------------------------------------------
# Measured rows and prefabs (#424)
# ---------------------------------------------------------------------------

import json as _json  # noqa: E402

import config.buildings as _B  # noqa: E402

_FIXTURE = Path(__file__).parent / "fixtures" / "airfield_buildings_424_measured.jsonl"
_ROWS = {}
for _line in _FIXTURE.read_text(encoding="utf-8").splitlines():
    _r = _json.loads(_line)
    _ROWS[_r["ref"][18:]] = (_r["ref"][1:17], _r)
_CONTROL = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
HANGAR = "Prefabs/Structures/Airport/Hangar_01/Hangar_01.et"
TOWER = "Prefabs/Structures/Airport/ControlTower_01/ControlTower_01.et"


def test_fixture_has_the_control_and_it_reproduces():
    assert set(_ROWS) == {_CONTROL, HANGAR, TOWER}
    guid, row = _ROWS[_CONTROL]
    mn, mx = row["mins"], row["maxs"]
    assert _B.BUILDING_PREFAB_GUIDS[_CONTROL] == guid
    assert _B.BUILDING_PREFAB_FOOTPRINT_M[_CONTROL] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))


@pytest.mark.parametrize("path", [HANGAR, TOWER])
def test_every_airfield_row_is_the_measurement(path):
    guid, row = _ROWS[path]
    assert row["created"] is True
    assert _B.BUILDING_PREFAB_GUIDS[path] == guid
    assert _B.BUILDING_PREFAB_CLASS[path] == row["class"]
    assert _B.BUILDING_PREFAB_RELATIVE_Y[path] is bool(row["relative_y"])
    assert row["origin_y"] - row["terrain_y"] == pytest.approx(10.0, abs=0.01)
    mn, mx = row["mins"], row["maxs"]
    assert _B.BUILDING_PREFAB_FOOTPRINT_M[path] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
    assert _B.BUILDING_PREFAB_CENTRE_M[path] == pytest.approx(
        ((mn[0] + mx[0]) / 2, (mn[2] + mx[2]) / 2), abs=0.01)
    assert _B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)


def test_hangar_box_agrees_with_the_vanilla_census():
    # Everon's and Arland's placed Hangar_01: <-22.2,..,-15.41> .. <22.22,..,22.9>.
    assert _B.BUILDING_PREFAB_FOOTPRINT_M[HANGAR] == (44.4, 38.3)


def test_the_landmark_tower_is_the_same_measurement():
    from config.landmarks import LANDMARK_PREFABS
    guid, row = _ROWS[TOWER]
    p = LANDMARK_PREFABS["ControlTower_01"]
    mn, mx = row["mins"], row["maxs"]
    assert (p.path, p.guid, p.cls) == (TOWER, guid, row["class"])
    assert p.relative_y is True
    assert p.size_x == pytest.approx(mx[0] - mn[0], abs=0.01)
    assert p.size_z == pytest.approx(mx[2] - mn[2], abs=0.01)
    assert p.height == pytest.approx(mx[1], abs=0.01)


@pytest.mark.parametrize("btype,prefab", [
    ("hangar", HANGAR), ("terminal", TOWER), ("control_tower", TOWER),
])
def test_airfield_types_get_their_prefab(btype, prefab):
    category = _B.BUILDING_TYPE_CATEGORY[btype]
    assert _B.select_building_prefab(category, 0) == prefab


# ---------------------------------------------------------------------------
# The extractor: rows of hangars, large aerodrome buildings
# ---------------------------------------------------------------------------

_LAT, _LON = 59.44, 13.34


def _box(idx, long_m, short_m, btype, bearing=20.0, **props):
    t = math.radians(bearing)
    ex, ny = math.sin(t), math.cos(t)
    px, py = ny, -ex
    m_lon = 111320.0 * math.cos(math.radians(_LAT))
    corners = []
    for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = sl * long_m / 2 * ex + ss * short_m / 2 * px
        n = sl * long_m / 2 * ny + ss * short_m / 2 * py
        corners.append([_LON + e / m_lon, _LAT + n / 110540.0])
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [corners]},
            "properties": {"osm_id": 424000 + idx, "building_type": btype, "height": 0,
                           "name": "", **props}}


def _extract(*features, pack=None):
    from services.feature_extractor import extract_building_features
    return extract_building_features(
        {"type": "FeatureCollection", "features": list(features)}, "SE", object_pack=pack,
    )["buildings"]


def test_a_hangar_sized_hangar_is_one_hangar():
    got = _extract(_box(1, 45.0, 38.0, "hangar"))
    assert len(got) == 1 and got[0]["enfusion_prefab"] == HANGAR


def test_a_big_hangar_is_a_row_that_fills_its_box():
    got = _extract(_box(2, 132.0, 40.0, "hangar"))
    assert len(got) == 3
    assert all(b["enfusion_prefab"] == HANGAR and b["row_count"] == 3 for b in got)
    assert {b["osm_id"] for b in got} == {424002}
    # Evenly spaced along the long side, 44 m apart, centred on the box.
    m_lon = 111320.0 * math.cos(math.radians(_LAT))
    xs = sorted(((b["center"][0] - _LON) * m_lon, (b["center"][1] - _LAT) * 110540.0)
                for b in got)
    gaps = [math.dist(a, b) for a, b in zip(xs, xs[1:])]
    assert gaps == pytest.approx([44.0, 44.0], abs=0.2)
    mid = xs[1]
    assert math.hypot(*mid) == pytest.approx(0.0, abs=0.5)
    # X (44.4 m) along the row: yaw = bearing - 90, folded to [0, 180).
    assert {round(b["rotation_deg"], 2) for b in got} == {round((20.0 - 90.0) % 180.0, 2)}


def test_row_turns_hangars_the_way_that_fits():
    n, x_along = _B.hangar_row(120.0, 45.0)
    assert (n, x_along) == (3, False)        # 3 x 38.3 along, 44.4 across
    got = _extract(_box(3, 120.0, 45.0, "hangar"))
    assert len(got) == 3
    assert {round(b["rotation_deg"], 2) for b in got} == {20.0}


def test_a_small_private_hangar_is_not_a_44m_hall():
    got = _extract(_box(4, 15.0, 12.0, "hangar"))
    assert len(got) == 1
    assert got[0]["prefab_category"] == "Building_Generic"
    assert got[0]["enfusion_prefab"] != HANGAR


def test_a_large_building_on_an_aerodrome_is_a_hangar_elsewhere_a_barn():
    inside = _extract(_box(5, 60.0, 18.0, "yes", in_aerodrome=True))
    outside = _extract(_box(6, 60.0, 18.0, "yes"))
    assert inside and outside
    assert {b["enfusion_prefab"] for b in inside} == {HANGAR}
    assert outside[0]["enfusion_prefab"] != HANGAR


def test_a_small_building_on_an_aerodrome_stays_what_it_is():
    got = _extract(_box(7, 10.0, 8.0, "yes", in_aerodrome=True))
    assert got[0]["prefab_category"] == "Building_Generic"


def test_terminal_and_tower_are_the_control_tower():
    got = _extract(_box(8, 60.0, 25.0, "terminal"), _box(9, 12.0, 10.0, "control_tower"))
    assert {b["enfusion_prefab"] for b in got} == {TOWER}


def test_a_tower_point_is_placed_as_a_landmark():
    from services.landmarks import landmark_kind
    assert landmark_kind({"aeroway": "tower"}) == ("control_tower", "")
    assert landmark_kind({"man_made": "tower", "service": "aircraft_control"}) == (
        "control_tower", "")
    assert landmark_kind({"aeroway": "tower", "building": "yes"})[0] is None
