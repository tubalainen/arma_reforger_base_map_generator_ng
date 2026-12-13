"""Issue #413: sports halls and baths get a hall, not a cowshed.

On Knivsta the sports hall and the swimming bath (Lantmäteriet
``Samhällsfunktion;Sporthall`` / ``Badhus``) were ``building=yes`` and the
generic large stock made both a CowShed_long. Presence first: every footprint
below must come out of the extractor before its prefab is judged.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import config.buildings as B  # noqa: E402
from config.lm_buildings import LM_ANDAMAL_BUILDING_TYPE  # noqa: E402

COWSHEDS = {
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_short.et",
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et",
}
LAT, LON, BEARING = 59.63, 17.86, 31.0


def _footprint(idx, long_m, short_m, building_type, source="osm"):
    t = math.radians(BEARING)
    ex, ny = math.sin(t), math.cos(t)
    px, py = ny, -ex
    m_lon = 111320.0 * math.cos(math.radians(LAT))
    corners = []
    for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = sl * long_m / 2 * ex + ss * short_m / 2 * px
        n = sl * long_m / 2 * ny + ss * short_m / 2 * py
        corners.append([LON + e / m_lon, LAT + n / 110540.0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [corners]},
        "properties": {"osm_id": 413000 + idx, "building_type": building_type,
                       "height": 0, "name": "", "source": source},
    }


def _extract(*features, pack=None):
    from services.feature_extractor import extract_building_features
    result = extract_building_features(
        {"type": "FeatureCollection", "features": list(features)}, "SE",
        object_pack=pack,
    )
    return {b["osm_id"]: b for b in result["buildings"]}


@pytest.mark.parametrize("purpose", [
    "Samhällsfunktion;Sporthall", "Samhällsfunktion;Ishall",
    "Samhällsfunktion;Badhus", "Samhällsfunktion;Multiarena",
    "Samhällsfunktion;Ridhus",
])
def test_lm_sport_and_bath_purposes_are_halls(purpose):
    btype = LM_ANDAMAL_BUILDING_TYPE[purpose]
    assert B.BUILDING_TYPE_CATEGORY[btype] == "Building_Hall"


@pytest.mark.parametrize("tags", [
    {"building": "sports_hall"},
    {"building": "yes", "leisure": "sports_hall"},
    {"building": "yes", "leisure": "sports_centre"},
    {"building": "yes", "leisure": "ice_rink"},
    {"building": "yes", "leisure": "swimming_pool"},
    {"building": "sports_centre"},
])
def test_osm_tags_are_halls(tags):
    from services.osm_service import _building_properties
    btype = _building_properties(tags, 1, "way")["building_type"]
    assert B.BUILDING_TYPE_CATEGORY.get(btype) == "Building_Hall"


def test_osm_leisure_does_not_override_a_specific_building_value():
    from services.osm_service import _building_properties
    props = _building_properties({"building": "school", "leisure": "sports_hall"}, 1, "way")
    assert props["building_type"] == "school"


def test_hall_stock_is_catalogued_and_closed():
    assert B.BUILDING_HALL_STOCK
    for path in B.BUILDING_HALL_STOCK:
        assert path not in COWSHEDS
        assert B.building_prefab_reference(path) is not None
        assert path in B.BUILDING_PREFAB_FOOTPRINT_M
    assert B.KNOWN_BUILDING_PREFABS["Building_Hall"] in B.BUILDING_HALL_STOCK


# Hall-sized boxes (long, short): synthetic, in the range of Swedish sports
# halls, baths and rinks (40-75 m long).
HALLS = [
    (1, 61.0, 38.0, "sports_hall"),     # sports hall
    (2, 54.0, 31.0, "sports_hall"),     # swimming bath
    (3, 72.0, 44.0, "sports_hall"),     # ice rink
    (4, 41.0, 26.0, "sports_centre"),
]


@pytest.mark.parametrize("pack", [None, "sfp_objects"])
@pytest.mark.parametrize("source", ["osm", "lantmateriet"])
def test_a_real_hall_is_a_hall_never_a_cowshed(pack, source):
    got = _extract(*(_footprint(i, a, b, t, source) for i, a, b, t in HALLS), pack=pack)
    assert set(got) == {413000 + i for i, *_ in HALLS}
    for building in got.values():
        assert building["prefab_category"] == "Building_Hall"
        assert building["enfusion_prefab"] in B.BUILDING_HALL_STOCK


def test_a_small_hall_takes_the_generic_ladder():
    path = B.KNOWN_BUILDING_PREFABS["Building_Hall"]
    w, d = B.BUILDING_PREFAB_FOOTPRINT_M[path]
    side = math.sqrt(0.3 * w * d)
    got = _extract(_footprint(9, side * 1.2, side / 1.2, "sports_hall"))
    assert 413009 in got
    assert got[413009]["prefab_category"] == "Building_Generic"
    assert got[413009]["enfusion_prefab"] not in B.BUILDING_HALL_STOCK


def test_a_plain_big_building_still_gets_the_generic_large_stock():
    got = _extract(_footprint(10, 60.3, 18.5, "yes"))
    assert got[413010]["enfusion_prefab"] in COWSHEDS


FIXTURE = Path(__file__).parent / "fixtures" / "buildings_413_measured.jsonl"
ROWS = {}
for _line in FIXTURE.read_text(encoding="utf-8").splitlines():
    _row = json.loads(_line)
    ROWS[_row["ref"][18:]] = (_row["ref"][1:17], _row)
CONTROL = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
NEW = [p for p in ROWS if p != CONTROL]


def test_fixture_is_populated_and_the_control_reproduces():
    assert len(NEW) == 2
    guid, row = ROWS[CONTROL]
    mn, mx = row["mins"], row["maxs"]
    assert B.BUILDING_PREFAB_GUIDS[CONTROL] == guid
    assert B.BUILDING_PREFAB_FOOTPRINT_M[CONTROL] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
    assert B.BUILDING_PREFAB_FOUNDATION_M[CONTROL] == pytest.approx(-mn[1], abs=0.01)


@pytest.mark.parametrize("path", NEW)
def test_every_hall_row_is_the_measurement(path):
    guid, row = ROWS[path]
    assert row["created"] is True
    assert B.BUILDING_PREFAB_GUIDS[path] == guid
    assert B.BUILDING_PREFAB_CLASS[path] == row["class"]
    assert B.BUILDING_PREFAB_RELATIVE_Y[path] is bool(row["relative_y"])
    assert row["origin_y"] - row["terrain_y"] == pytest.approx(10.0, abs=0.01)
    mn, mx = row["mins"], row["maxs"]
    assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
    assert B.BUILDING_PREFAB_CENTRE_M[path] == pytest.approx(
        ((mn[0] + mx[0]) / 2, (mn[2] + mx[2]) / 2), abs=0.01)
    assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)
    assert path in B.BUILDING_HALL_STOCK


def test_a_square_hall_gets_the_factory_hall_a_long_one_does_not():
    hall = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"
    assert B.select_building_prefab("Building_Hall", 50 * 34, (50.0, 34.0)) == hall
    long_one = B.select_building_prefab("Building_Hall", 44 * 20, (44.0, 20.0))
    assert long_one in B.BUILDING_HALL_STOCK and long_one != hall
