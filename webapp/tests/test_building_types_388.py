"""Farmhouses and public buildings get their own measured prefabs (#388), and
relation buildings reach the extractor.

The numbers in config.buildings are held to the probe's raw rows
(fixtures/buildings_388_measured.jsonl, Tools and game 1.9.0.42). The first row
is the control: House_Village_E_1I01, whose catalogued row predates #388.
"""

from __future__ import annotations

import json
import math
import pathlib

import pytest

import config.buildings as B

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "buildings_388_measured.jsonl"
PACK = "sfp_objects"


def _rows():
    rows = {}
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        guid, path = row["ref"][1:17], row["ref"][18:]
        rows[path] = (guid, row)
    return rows


ROWS = _rows()
NEW = [p for p in ROWS if "House_Village_E_1I01" not in p]


def test_fixture_is_populated_and_has_the_control():
    assert len(NEW) == 9
    control = next(p for p in ROWS if "House_Village_E_1I01" in p)
    guid, row = ROWS[control]
    # The control came back with exactly its pre-#388 row: the probe measures
    # what the #214/#306/#309 probes measured.
    assert B.BUILDING_PREFAB_GUIDS[control] == guid
    mn, mx = row["mins"], row["maxs"]
    assert B.BUILDING_PREFAB_FOOTPRINT_M[control] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
    assert B.BUILDING_PREFAB_FOUNDATION_M[control] == pytest.approx(-mn[1], abs=0.01)


@pytest.mark.parametrize("path", NEW)
def test_every_new_row_is_the_measurement(path):
    guid, row = ROWS[path]
    assert row["created"] is True
    assert B.BUILDING_PREFAB_GUIDS[path] == guid
    assert B.BUILDING_PREFAB_CLASS[path] == row["class"]
    assert B.BUILDING_PREFAB_RELATIVE_Y[path] is bool(row["relative_y"])
    # RELATIVE_Y really measured: created at layer Y 10, stood at terrain + 10.
    assert row["origin_y"] - row["terrain_y"] == pytest.approx(10.0, abs=0.01)
    mn, mx = row["mins"], row["maxs"]
    assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
    assert B.BUILDING_PREFAB_CENTRE_M[path] == pytest.approx(
        ((mn[0] + mx[0]) / 2, (mn[2] + mx[2]) / 2), abs=0.01)
    assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)
    assert path not in B.BUILDING_PREFAB_ADDON              # base game


# --- the extractor ---------------------------------------------------------------

LAT0, LON0 = 59.3, 18.0
M_LAT = 1 / 110540.0
M_LON = 1 / (111320.0 * math.cos(math.radians(LAT0)))


def _ring(x0, y0, w, h):
    pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h), (x0, y0)]
    return [[LON0 + x * M_LON, LAT0 + y * M_LAT] for x, y in pts]


def _feature(btype, *rings, osm_id=1, multi=None):
    geom = ({"type": "MultiPolygon", "coordinates": multi} if multi
            else {"type": "Polygon", "coordinates": list(rings)})
    return {"type": "Feature", "geometry": geom,
            "properties": {"osm_id": osm_id, "building_type": btype}}


def _extract(*features, pack=None):
    from services.feature_extractor import extract_building_features
    fc = {"type": "FeatureCollection", "features": list(features)}
    return extract_building_features(fc, "SE", object_pack=pack)["buildings"]


def _model(path):
    return path.rsplit("/", 2)[-2] if path else None


@pytest.mark.parametrize("btype, category, model", [
    ("farm", "Building_Farmhouse", "FarmHouse_E_1L01"),
    ("school", "Building_School", "MunicipalOffice_E_01"),
    ("kindergarten", "Building_School", "MunicipalOffice_E_01"),
    ("college", "Building_School", "MunicipalOffice_E_01"),
    ("university", "Building_School", "MunicipalOffice_E_01"),
    ("hospital", "Building_Civic", "MunicipalOffice_E_01"),
    ("civic", "Building_Civic", "MunicipalOffice_E_01"),
    ("public", "Building_Civic", "MunicipalOffice_E_01"),
    ("government", "Building_Civic", "MunicipalOffice_E_01"),
    ("townhall", "Building_Civic", "MunicipalOffice_E_01"),
    ("fire_station", "Building_FireStation", "FireStation_E_01"),
])
def test_type_gets_its_own_prefab(btype, category, model):
    for osm_id in range(1, 9):                 # whatever variant the id picks
        [b] = _extract(_feature(btype, _ring(0, 0, 20, 16), osm_id=osm_id))
        assert b["prefab_category"] == category
        assert _model(b["enfusion_prefab"]) == model


def test_school_is_the_school_not_the_town_hall():
    picks = {_extract(_feature("school", _ring(0, 0, 20, 16), osm_id=i))[0]["enfusion_prefab"]
             for i in range(40)}
    assert picks and all("_school" in p for p in picks)
    civic = {_extract(_feature("hospital", _ring(0, 0, 20, 16), osm_id=i))[0]["enfusion_prefab"]
             for i in range(40)}
    assert civic and not any("_school" in p or "_Military" in p for p in civic)


def test_farm_is_not_a_barn_any_more():
    [b] = _extract(_feature("farm", _ring(0, 0, 12, 10)))
    assert "Barn" not in b["enfusion_prefab"]
    [barn] = _extract(_feature("barn", _ring(0, 0, 12, 10)))
    assert "Barn" in barn["enfusion_prefab"]                 # control


def test_with_the_pack_a_farmhouse_is_a_pack_house():
    [b] = _extract(_feature("farm", _ring(0, 0, 12, 10)), pack=PACK)
    assert B.BUILDING_PREFAB_ADDON.get(b["enfusion_prefab"]) == PACK
    # ...and at every size the same footprint tagged house gets the same
    # model: the farmhouse climbs the pack's house ladder, cottage to villa.
    models = set()
    for w, h in ((8, 5), (12, 10), (16, 13), (20, 16)):
        [f] = _extract(_feature("farm", _ring(0, 0, w, h)), pack=PACK)
        [hs] = _extract(_feature("house", _ring(0, 0, w, h)), pack=PACK)
        assert f["enfusion_prefab"] == hs["enfusion_prefab"], (w, h)
        models.add(_model(f["enfusion_prefab"]))
    assert len(models) == 3
    # Public buildings stay base game on a pack map.
    [s] = _extract(_feature("school", _ring(0, 0, 20, 16)), pack=PACK)
    assert s["enfusion_prefab"] not in B.BUILDING_PREFAB_ADDON


def test_pack_farmhouse_falls_back_to_the_base_farmhouse():
    from services.building_pads import base_fallback
    [b] = _extract(_feature("farm", _ring(0, 0, 12, 10)), pack=PACK)
    fallback = base_fallback(b)
    assert fallback is not None and _model(fallback[0]) == "FarmHouse_E_1L01"


def test_relation_with_two_wings_places_two_buildings():
    multi = [[_ring(0, 0, 20, 16)], [[[x + 60 * M_LON, y] for x, y in _ring(0, 0, 20, 16)]]]
    placed = _extract(_feature("school", multi=multi, osm_id=901))
    assert len(placed) == 2
    assert {b["osm_id"] for b in placed} == {901}
    assert placed[0]["center"] != placed[1]["center"]


def test_courtyard_block_is_one_building_sized_by_its_outline():
    yard = _ring(10, 10, 20, 20)
    [b] = _extract(_feature("apartments", _ring(0, 0, 40, 40), yard))
    assert b["footprint_box_m"][0] == pytest.approx(40, abs=0.5)
    # The yard is not built on: the footprint area excludes it.
    assert b["footprint_area_m2"] == pytest.approx(1600 - 400, rel=0.02)


def test_other_geometry_is_not_a_building():
    point = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [LON0, LAT0]},
             "properties": {"osm_id": 5, "building_type": "yes"}}
    assert _extract(point) == []
    assert len(_extract(point, _feature("yes", _ring(0, 0, 10, 10)))) == 1


@pytest.mark.parametrize("btype", ["school", "hospital", "public", "fire_station"])
def test_a_small_public_building_gets_the_generic_ladder(btype):
    # Presence first: at its prefab's size the tag's prefab is chosen.
    [big] = _extract(_feature(btype, _ring(0, 0, 24, 18)))
    assert big["prefab_category"] != "Building_Generic"
    # A 5 x 5 m "public" building is a toilet or a kiosk, not a town hall.
    [small] = _extract(_feature(btype, _ring(0, 0, 5, 5)))
    assert small["prefab_category"] == "Building_Generic"
    assert _model(small["enfusion_prefab"]) == "Shed_01"
    assert small["building_type"] == btype                 # the tag is kept


def test_the_small_rule_cuts_at_half_the_prefab_box():
    width, depth = B.BUILDING_PREFAB_FOOTPRINT_M[B.KNOWN_BUILDING_PREFABS["Building_Civic"]]
    half = 0.5 * width * depth
    assert B.small_public_fallback("Building_Civic", half * 0.99) == "Building_Generic"
    assert B.small_public_fallback("Building_Civic", half * 1.01) == "Building_Civic"
    assert B.small_public_fallback("Building_Civic", 0) == "Building_Civic"   # unknown size
    # Not for the farmhouse, a house or a barn.
    for category in ("Building_Farmhouse", "Building_House", "Building_Barn"):
        assert B.small_public_fallback(category, 1.0) == category


def test_one_type_table_and_every_category_in_it_has_a_prefab():
    from services import feature_extractor
    assert B.BUILDING_TYPE_CATEGORY["farm"] == "Building_Farmhouse"
    assert set(B.BUILDING_TYPE_CATEGORY.values()) <= set(B.KNOWN_BUILDING_PREFABS)
    # The extractor reads this table, not a copy of its own.
    assert "prefab_categories = {" not in pathlib.Path(feature_extractor.__file__).read_text(
        encoding="utf-8")


# --- the shop (owner's decision 2026-12-12) ----------------------------------
# The church was in this rule too until #564 gave it its own ladder (chapel,
# small church, large church): test_building_types_564.py.

@pytest.mark.parametrize("btype, prefab", [
    ("commercial", "ShopModern_E_01"),
    ("retail", "ShopModern_E_01"),
    ("office", "ShopModern_E_01"),
])
def test_small_shop_gets_the_ladder_normal_ones_keep_their_prefab(btype, prefab):
    category = B.BUILDING_TYPE_CATEGORY[btype]
    width, depth = B.BUILDING_PREFAB_FOOTPRINT_M[B.KNOWN_BUILDING_PREFABS[category]]
    # Presence first: at its own prefab's size the tag's prefab is kept.
    [normal] = _extract(_feature(btype, _ring(0, 0, width, depth)))
    assert normal["prefab_category"] == category
    assert _model(normal["enfusion_prefab"]) == prefab
    # A 6 x 7 m kiosk is sized like building=yes.
    [small] = _extract(_feature(btype, _ring(0, 0, 6, 7)))
    assert small["prefab_category"] == "Building_Generic"
    assert _model(small["enfusion_prefab"]) == "House_Village_E_1I01"
    assert small["building_type"] == btype
    # ...and with the pack, the pack's ladder.
    [packed] = _extract(_feature(btype, _ring(0, 0, 6, 7)), pack=PACK)
    assert B.BUILDING_PREFAB_ADDON.get(packed["enfusion_prefab"]) == PACK


class TestRealChurchesAndShopsUppsala:
    """The churches and shops of the Uppsala fixture (#388 relations): the
    big ones keep their prefab, so the rule does not empty a town of them."""

    @pytest.fixture(scope="class")
    def placed(self):
        from services.osm_service import _process_building_elements
        from services.feature_extractor import extract_building_features
        path = pathlib.Path(__file__).parent / "fixtures" / "buildings_uppsala_relations.json"
        elements = json.loads(path.read_text(encoding="utf-8"))["elements"]
        fc = {"type": "FeatureCollection", "features": _process_building_elements(elements)}
        return extract_building_features(fc, "SE")["buildings"]

    def test_fixture_has_churches_and_shops(self, placed):
        kinds = {b["building_type"] for b in placed}
        assert {"church", "commercial", "retail"} <= kinds

    def test_each_keeps_its_prefab_exactly_when_it_is_big_enough(self, placed):
        checked = 0
        for b in placed:
            category = B.BUILDING_TYPE_CATEGORY.get(b["building_type"])
            if category == "Building_Church":
                # #564: a church of any size stays a church (its own ladder).
                assert b["prefab_category"] == category, b
                checked += 1
                continue
            if category != "Building_Commercial":
                continue
            w, d = B.BUILDING_PREFAB_FOOTPRINT_M[B.KNOWN_BUILDING_PREFABS[category]]
            small = 0 < b["footprint_bbox_m2"] < 0.5 * w * d
            # #564 (owner 2026-12-16): a shop over twice the box is a hall.
            large = (b["building_type"] in B.LARGE_SHOP_TYPES
                     and b["footprint_bbox_m2"] > 2.0 * w * d)
            expected = "Building_Generic" if small else "Building_Hall" if large else category
            assert b["prefab_category"] == expected, b
            checked += 1
        assert checked >= 3
