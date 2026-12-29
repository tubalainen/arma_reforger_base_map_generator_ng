"""#880: every common OSM building value has a decision, and building=yes is
read from the outline's other tags.

fixtures/osm_building_values.json is taginfo's worldwide count of every
``building=*`` value used at least 1 000 times (2026-12-29).
"""

from __future__ import annotations

import json
import math
import pathlib

import pytest

import config.building_types as T
import config.buildings as B
from services.osm_service import (
    _building_properties,
    _matches_category,
    _process_building_elements,
    _process_landmark_elements,
)

COUNTS = json.loads((pathlib.Path(__file__).parent / "fixtures" / "osm_building_values.json")
                    .read_text(encoding="utf-8"))["counts"]
ROWS = set(B.BUILDING_TYPE_CATEGORY)
SKIPPED = set(T.BUILDING_SKIP_REASONS) | B.BUILDING_SKIP_TYPES
GENERIC = set(T.BUILDING_GENERIC_ON_PURPOSE)
SCANDI = "scandi_objects"


def _type(**tags):
    tags = {k.replace("__", ":"): v for k, v in tags.items()}
    return _building_properties({"building": "yes", **tags}, 1, "way")["building_type"]


def _element(tags, w, h, osm_id=1, lat=48.0, lon=12.0):
    dx, dy = w / (111320.0 * math.cos(math.radians(lat))), h / 110540.0
    ring = [(0, 0), (dx, 0), (dx, dy), (0, dy), (0, 0)]
    return {"type": "way", "id": osm_id, "tags": tags,
            "geometry": [{"lon": lon + x, "lat": lat + y} for x, y in ring]}


def _extract(tags, w, h, pack=None):
    from services.feature_extractor import extract_building_features

    feats = _process_building_elements([_element(tags, w, h)])
    assert len(feats) == 1
    return extract_building_features({"features": feats}, object_pack=pack)


def _prefab(tags, w, h, pack=None):
    out = _extract(tags, w, h, pack)["buildings"]
    return out[0]["enfusion_prefab"].rsplit("/", 1)[-1] if out else None


# --- the decisions ---------------------------------------------------------------

def test_the_snapshot_is_the_worlds():
    assert len(COUNTS) >= 150 and COUNTS["yes"] > 500_000_000 and COUNTS["mosque"] > 100_000


def test_every_common_value_has_a_decision():
    undecided = {v: n for v, n in COUNTS.items()
                 if T.canonical_type(v) not in ROWS | SKIPPED | GENERIC}
    assert not undecided


def test_the_tables_do_not_contradict_each_other():
    assert set(T.BUILDING_TYPE_ALIASES.values()) <= ROWS | SKIPPED | GENERIC
    assert not set(T.BUILDING_TYPE_ALIASES) & (ROWS | SKIPPED | GENERIC)
    assert not SKIPPED & (ROWS | GENERIC)
    assert GENERIC & ROWS == {"yes"}
    for alias in T.BUILDING_TYPE_ALIASES:
        assert T.normalise_value(alias) == alias


def test_every_type_a_tag_gives_is_decided():
    given = {t for _, values in T._FIRST + T._THEN for t in values.values()}
    given |= set(T._SHOP_STORES.values())
    assert len(given) > 30
    assert given <= ROWS | SKIPPED | GENERIC


@pytest.mark.parametrize("value, expected", [
    ("semi", "semidetached_house"), ("Terraced House", "terrace"), ("chicken shed", "cowshed"),
    ("semi-detached", "semidetached_house"), ("commercial;residential", "commercial"),
    ("yes;house", "house"), ("yes", "yes"), ("", "yes"), (";", "yes"), ("cathedral", "cathedral"),
    ("no_such_word", "no_such_word"),
])
def test_a_value_is_normalised(value, expected):
    assert T.canonical_type(value) == expected


# --- building=yes and its other tags ----------------------------------------------

@pytest.mark.parametrize("tags, expected", [
    ({"amenity": "place_of_worship"}, "church"),
    ({"amenity": "place_of_worship", "religion": "christian"}, "church"),
    ({"amenity": "place_of_worship", "religion": "muslim"}, "religious"),
    ({"amenity": "place_of_worship", "religion": "shinto"}, "religious"),
    ({"amenity": "social_facility"}, "civic"),
    ({"amenity": "bank"}, "commercial"),
    ({"amenity": "toilets"}, "toilets"),
    ({"amenity": "shelter"}, "shed"),
    ({"amenity": "shelter", "shelter_type": "public_transport"}, "roof"),
    ({"amenity": "parking"}, "parking"),
    ({"healthcare": "doctor"}, "clinic"),
    ({"office": "government"}, "government"),
    ({"office": "company"}, "office"),
    ({"office": "no"}, "yes"),
    ({"shop": "storage_rental"}, "warehouse"),
    ({"shop": "car_repair"}, "commercial"),
    ({"tourism": "museum"}, "public"),
    ({"tourism": "attraction"}, "yes"),
    ({"man_made": "works"}, "industrial"),
    ({"man_made": "storage_tank"}, "storage_tank"),
    ({"man_made": "tower", "tower__type": "bell_tower"}, "chapel"),
    ({"man_made": "tower", "tower__type": "bell_tower", "religion": "buddhist"}, "tomb"),
    ({"historic": "wayside_shrine"}, "chapel"),
    ({"historic": "wayside_shrine", "religion": "shinto"}, "tomb"),
    ({"building": "wayside_shrine", "religion": "hindu"}, "tomb"),
    ({"building": "chapel", "religion": "muslim"}, "chapel"),
    ({"man_made": "tower", "tower__type": "pagoda", "religion": "buddhist"}, "religious"),
    ({"man_made": "reservoir_covered"}, "slurry_tank"),
    ({"power": "substation"}, "service"),
    ({"power": "generator", "generator__source": "solar"}, "yes"),
    ({"power": "generator", "generator__source": "hydro"}, "service"),
    ({"historic": "castle"}, "public"),
    ({"historic": "castle", "ruins": "yes"}, "ruins"),
    ({"railway": "station"}, "train_station"),
    ({"building__use": "residential"}, "residential"),
    ({"building__use": "agricultural"}, "farm_auxiliary"),
    # As before.
    ({"military": "bunker"}, "bunker"),
    ({"amenity": "fire_station", "historic": "castle"}, "fire_station"),
    ({"leisure": "ice_rink"}, "sports_hall"),
    ({"amenity": "pub"}, "commercial"),
    ({"tourism": "hotel"}, "hotel"),
    ({}, "yes"),
])
def test_what_building_yes_is(tags, expected):
    assert _type(**tags) == expected


def test_the_mappers_own_building_value_wins_over_the_other_tags():
    assert _type(building="house", amenity="restaurant") == "house"
    assert _type(building="church", religion="muslim") == "church"
    # A public building that says no more takes its amenity.
    assert _type(building="public", amenity="fire_station") == "fire_station"
    assert _type(building="civic", amenity="bench") == "civic"


def test_a_building_site_is_what_it_becomes_when_told():
    assert _type(building="construction", construction="apartments") == "apartments"
    assert _type(building="construction", construction="residential") == "residential"
    assert _type(building="construction", construction="yes") == "construction"
    assert _type(building="construction", construction="minor") == "construction"
    assert _type(building="construction") == "construction"


def test_the_mappers_word_is_kept_beside_the_type():
    props = _building_properties({"building": "mosque"}, 1, "way")
    assert (props["building_type"], props["osm_building_value"]) == ("religious", "mosque")
    assert "osm_building_value" not in _building_properties({"building": "house"}, 1, "way")


# --- what is placed ----------------------------------------------------------------

@pytest.mark.parametrize("tags, w, h, expected", [
    ({"building": "mosque"}, 25, 16, "MunicipalOffice_E_01_beige.et"),
    ({"building": "dormitory"}, 40, 15, "Villa_E_2I01.et"),
    ({"building": "farm_auxiliary"}, 45, 20, "CowShed_E_01_short.et"),
    ({"building": "farm_auxiliary"}, 12, 10, "Barn_E_03_closed.et"),
    ({"building": "farm_auxiliary"}, 4, 3, "Shed_01.et"),
    ({"building": "barn"}, 45, 20, "CowShed_E_01_short.et"),
    ({"building": "warehouse"}, 60, 40, "FactoryHall_E_01.et"),
    ({"building": "industrial"}, 17, 15, "Office_E_01.et"),
    ({"building": "industrial"}, 3, 3, "Shed_01.et"),
    ({"building": "industrial"}, 12, 9, "HouseAddon_Garage_E_01.et"),   # never a barn
    ({"building": "manufacture"}, 17, 15, "Office_E_01.et"),
    ({"building": "toilets"}, 8, 5, "HouseAddon_Garage_E_01.et"),
    ({"building": "livestock"}, 90, 15, "CowShed_E_01_long.et"),
    # Nara, 2026-12-29: toilet blocks were barns, car parks town houses.
    ({"building": "toilets"}, 14, 8, "HouseAddon_Garage_E_01.et"),
    ({"building": "toilets"}, 24, 16, "Office_E_01.et"),
    ({"building": "toilets"}, 4, 3, "Shed_01.et"),
    ({"building": "parking"}, 10, 9, "HouseAddon_Garage_E_01.et"),
    ({"building": "parking"}, 20, 17, "Office_E_01.et"),
    ({"building": "parking"}, 41, 19, "Warehouse_01.et"),
    ({"building": "storage_tank"}, 13, 13, "Office_E_01.et"),
    ({"building": "tower"}, 4, 4, "TransformerSubstation_01.et"),
])
def test_prefabs_on_a_base_game_map(tags, w, h, expected):
    assert _prefab(tags, w, h) == expected


@pytest.mark.parametrize("value", sorted(T.BUILDING_SKIP_REASONS))
@pytest.mark.parametrize("pack", [None, SCANDI])
def test_what_has_no_prefab_is_left_out_and_counted(value, pack):
    out = _extract({"building": value}, 40, 30, pack)
    assert out["buildings"] == [] and out["stats"]["skipped_types"] == {value: 1}
    assert "skipped_open_roofs" not in out["stats"]


def test_a_map_without_them_has_its_old_stats():
    assert "skipped_types" not in _extract({"building": "house"}, 12, 10)["stats"]


def test_swedish_industry_keeps_the_owners_rule():
    # works_size_fallback is for OSM; Lantmäteriet's rule is #397's.
    from services.feature_extractor import extract_building_features

    feats = _process_building_elements([_element({"building": "industrial"}, 9, 8)])
    feats[0]["properties"]["source"] = "lantmateriet"
    got = extract_building_features({"features": feats}, object_pack=None)["buildings"]
    assert got[0]["prefab_category"] == "Building_Generic"


def test_a_pack_with_its_own_works_keeps_them():
    assert B.works_size_fallback("Building_Industrial", 1200, SCANDI) == "Building_Industrial"
    assert B.works_size_fallback("Building_Industrial", 1200) == "Building_Hall"
    assert B.works_size_fallback("Building_Industrial", 0) == "Building_Industrial"
    assert B.works_size_fallback("Building_Commercial", 1200) == "Building_Commercial"


# --- silos and tanks mapped as a building alone ------------------------------------

@pytest.mark.parametrize("value, kind", [
    ("silo", "silo"), ("digester", "storage_tank"), ("water_tower", "water_tower")])
def test_a_silo_building_is_a_silo(value, kind):
    from services.landmarks import landmark_kind

    tags = {"building": value}
    assert _matches_category("landmarks", "way", tags)
    (feature,) = _process_landmark_elements([_element(tags, 8, 8)])
    assert feature["properties"]["man_made"] == kind
    assert landmark_kind(feature["properties"])[0] == kind


def test_a_house_is_no_landmark():
    assert not _matches_category("landmarks", "way", {"building": "house"})


def test_a_swedish_bus_station_is_a_station():
    from services.lantmateriet.byggnader_service import lm_building_type

    assert lm_building_type(2063, "Samhällsfunktion;Busstation") == ("train_station", True)


@pytest.mark.parametrize("value", sorted(T.BUILDING_NEVER_A_BARN | {"tomb", "industrial", "warehouse"}))
@pytest.mark.parametrize("pack", [None, SCANDI])
def test_no_farm_building_stands_for_these(value, pack):
    placed = [_extract({"building": value}, w, w * 0.8, pack)["buildings"][0]["enfusion_prefab"]
              for w in range(3, 60, 3)]
    assert len(set(placed)) >= 3
    assert not [p for p in placed if "/Agriculture/" in p]
