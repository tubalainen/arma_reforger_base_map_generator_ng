"""Issue #578: shops, pubs, restaurants, hotels and kiosks.

A shop was one ShopModern_E_01 whatever it sold, and in Sweden every OSM
shop tag was lost. Now a building's shop group (its own tags, the tags its
OSM outline lends a Lantmäteriet building, or a shop node inside it) picks a
base-game model at that model's size, and a free-standing kiosk node gets a
booth. The new prefabs' numbers are held to the Workbench probe's raw rows
(fixtures/shops_578_measured.jsonl). Presence is asserted before absence:
every footprint must come out of the extractor before its prefab is judged.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

import config.buildings as B

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "shops_578_measured.jsonl"
PACK = "sfp_objects"

LAT0, LON0 = 57.64, 18.30            # Visby
M_LAT = 1 / 110540.0
M_LON = 1 / (111320.0 * math.cos(math.radians(LAT0)))

FOOD = "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/ShopHouse_E_2I01t_foodstore.et"
CLOTHES = "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/ShopHouse_E_2I01t_clothesstore.et"
DRUG = "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/ShopHouse_E_2I01t_drugstore.et"
HOUSEHOLD = "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/ShopHouse_E_2I01t_householdwares.et"
SHOES = "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/ShopHouse_E_2I01t_shoestore.et"
SHOP_HOUSES = (FOOD, CLOTHES, DRUG, HOUSEHOLD, SHOES)
MODERN = "Prefabs/Structures/Commercial/Shops/ShopModern_E_01/ShopModern_E_01.et"
PUB_1L = "Prefabs/Structures/Commercial/Pubs/PubVillage_E_1L01/PubVillage_E_1L01.et"
PUB_2L = "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/PubVillage_E_2L01_{}.et"
PUB_2L_NAMES = ("V1", "V2", "V4_UGrocha", "V5_Mortonka", "V6_Upirata", "V8_ProgresBar")
RESTAURANT = PUB_2L.format("V3_UCeperu")
HOTELS = ("Prefabs/Structures/Services/Hotels/MountainHotel_01/MountainHotel_01_green.et",
          "Prefabs/Structures/Services/Hotels/MountainHotel_01/MountainHotel_01_red.et")
BOOTH = "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/NewspaperBooth_E_01_{}.et"
KIOSK_BOOTHS = (BOOTH.format("grey"), BOOTH.format("redwhite"))
SNACK_BOOTH = BOOTH.format("redyellow")
NEW_PATHS = (*SHOP_HOUSES, PUB_1L, *(PUB_2L.format(v) for v in PUB_2L_NAMES), RESTAURANT,
             *HOTELS, *KIOSK_BOOTHS, SNACK_BOOTH)


def _box(long_m, short_m, bearing=31.0, x0=0.0, y0=0.0):
    """A long_m x short_m rectangle whose long side has compass bearing
    ``bearing``, centred at (x0, y0) metres from the origin."""
    t = math.radians(bearing)
    ex, ny = math.sin(t), math.cos(t)
    px, py = ny, -ex
    ring = []
    for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = x0 + sl * long_m / 2 * ex + ss * short_m / 2 * px
        n = y0 + sl * long_m / 2 * ny + ss * short_m / 2 * py
        ring.append([LON0 + e * M_LON, LAT0 + n * M_LAT])
    return ring


def _ll(x, y):
    return [LON0 + x * M_LON, LAT0 + y * M_LAT]


def _feature(btype, ring, osm_id=1, source="osm", **tags):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"osm_id": osm_id, "building_type": btype, "source": source, **tags}}


def _node(osm_id, x, y, **tags):
    from config.buildings import shop_group_of
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": _ll(x, y)},
            "properties": {"osm_id": osm_id, "osm_type": "node", "shop": tags.get("shop", ""),
                           "amenity": tags.get("amenity", ""), "name": "",
                           "group": shop_group_of(tags) or ""}}


def _road(x0, y0, x1, y1, highway="residential", osm_id=900):
    return {"type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [_ll(x0, y0), _ll(x1, y1)]},
            "properties": {"osm_id": osm_id, "highway": highway}}


def _long_side_bearing(feature):
    """The compass bearing of ``feature``'s box long side, as the extractor
    measures it."""
    from shapely import affinity
    from shapely.geometry import shape

    from services.feature_extractor import _footprint_box
    poly = shape(feature["geometry"])
    c = poly.centroid
    poly_m = affinity.scale(poly, xfact=111320.0 * math.cos(math.radians(c.y)),
                            yfact=110540.0, origin=(c.x, c.y))
    return _footprint_box(poly_m)[3]


def _extract(*features, pack=None, gable_road=True):
    """The extractor's entries for ``features``. ``gable_road``: an outline
    that has no road bearing (#588) gets one off its gable, so a shop house
    here is judged on its group and size alone; test_shop_house_gable_588
    tests the road."""
    from services.building_fronts import SHOP_ROAD_BEARING_KEY
    from services.feature_extractor import extract_building_features
    if gable_road:
        for feature in features:
            props = feature["properties"]
            if SHOP_ROAD_BEARING_KEY not in props:
                props[SHOP_ROAD_BEARING_KEY] = _long_side_bearing(feature)
    fc = {"type": "FeatureCollection", "features": list(features)}
    return extract_building_features(fc, "SE", object_pack=pack)["buildings"]


def _one(*features, pack=None):
    out = _extract(*features, pack=pack)
    assert len(out) == 1                                   # presence first
    return out[0]


# ---------------------------------------------------------------------------
# The measured rows
# ---------------------------------------------------------------------------

def _rows(kind):
    out = {}
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("kind") == kind:
            out.setdefault(row["ref"][18:], []).append(row)
    return out


def _box_of(path):
    (root,) = _rows("root")[path]
    return root["mins"], root["maxs"]


def _children(path, cls=None):
    return [c for c in _rows("child").get(path, []) if cls is None or c["class"] == cls]


def _doors(path, anywhere=False):
    out = []
    for c in _children(path):
        a, b = c["wmin"], c["wmax"]
        h, dx, dz = b[1] - a[1], b[0] - a[0], b[2] - a[2]
        if 1.7 <= h <= 2.8 and min(dx, dz) <= 0.35 and 0.6 <= max(dx, dz) <= 2.0 and c["depth"] <= 2:
            if anywhere or _wall_gap(path, c)[1] <= 1.6:
                out.append(c)
    return out


def _wall_gap(path, c):
    mn, mx = _box_of(path)
    cx = (c["wmin"][0] + c["wmax"][0]) / 2
    cz = (c["wmin"][2] + c["wmax"][2]) / 2
    gaps = {"+Z": mx[2] - cz, "-Z": cz - mn[2], "+X": mx[0] - cx, "-X": cx - mn[0]}
    return min(gaps.items(), key=lambda kv: kv[1])


def _side(path, c):
    return _wall_gap(path, c)[0]


def _child_boxes(path):
    return [(c["class"], tuple(round(v, 2) for v in c["wmin"] + c["wmax"])) for c in _children(path)]


CONTROLS = (
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et",
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et",
    MODERN,
)


def _floor(row):
    """The #540 rule on one probe row: the lowest first hit under 1.5 m
    above the origin at each grid point, the median over the points."""
    cols = []
    for key, top in (("h06", 0.6), ("h14", 1.4), ("h22", 2.2)):
        a = np.array([np.nan if v in ("n", "") else float(v) for v in row[key].split(",")])
        a[(np.abs(a - top) < 0.015) | (a < row["mins"][1] + 0.05)] = np.nan
        cols.append(a)
    stack = np.vstack(cols)
    stack[stack > 1.5] = np.nan
    low = np.where(np.isnan(stack), np.inf, stack).min(axis=0)
    hits = low[np.isfinite(low)]
    assert len(hits) > 0.3 * len(low)
    return float(np.median(hits))


class TestMeasured:
    @pytest.mark.parametrize("path", CONTROLS, ids=lambda p: p.rsplit("/", 1)[-1])
    def test_the_controls_reproduce(self, path):
        (root,) = _rows("root")[path]
        mn, mx = root["mins"], root["maxs"]
        assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == (round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
        assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)
        (floor,) = _rows("floor")[path]
        assert B.BUILDING_PREFAB_FLOOR_M[path] == pytest.approx(_floor(floor), abs=0.005)

    @pytest.mark.parametrize("path", NEW_PATHS, ids=lambda p: p.rsplit("/", 1)[-1])
    def test_catalogue_rows_are_the_measurement(self, path):
        (root,) = _rows("root")[path]
        assert root["created"] is True
        assert B.BUILDING_PREFAB_GUIDS[path] == root["ref"][1:17]
        assert B.BUILDING_PREFAB_CLASS[path] == root["class"] == "SCR_DestructibleBuildingEntity"
        assert B.BUILDING_PREFAB_RELATIVE_Y[path] is bool(root["relative_y"]) is True
        assert root["origin_y"] - root["terrain_y"] == pytest.approx(10.0, abs=0.01)
        mn, mx = root["mins"], root["maxs"]
        assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == (round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
        assert B.BUILDING_PREFAB_CENTRE_M[path] == pytest.approx(
            ((mn[0] + mx[0]) / 2, (mn[2] + mx[2]) / 2), abs=0.01)
        assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)
        (floor,) = _rows("floor")[path]
        assert B.BUILDING_PREFAB_FLOOR_M[path] == pytest.approx(_floor(floor), abs=0.005)

    @pytest.mark.parametrize("path", sorted(set(NEW_PATHS) | {MODERN}), ids=lambda p: p.rsplit("/", 1)[-1])
    def test_the_entrance_is_a_measured_door(self, path):
        """The entrance side holds door leaves (2.3-2.8 m tall, thin, up to
        2 m wide) in its outside wall, at the row's sill, and steps that
        reach out past that wall (the probe's child rows)."""
        if path in HOTELS:
            # Three outside doors, each with its steps, out three ways (an L).
            ways = set()
            for d in _doors(path, anywhere=True):
                for st in _children(path, "StaticModelEntity"):
                    if all(st["wmin"][i] - 0.3 <= d["wmax"][i] and d["wmin"][i] <= st["wmax"][i] + 0.3
                           for i in (0, 2)):
                        dx = (st["wmin"][0] + st["wmax"][0] - d["wmin"][0] - d["wmax"][0]) / 2
                        dz = (st["wmin"][2] + st["wmax"][2] - d["wmin"][2] - d["wmax"][2]) / 2
                        ways.add(("+X" if dx > 0 else "-X") if abs(dx) > abs(dz) else ("+Z" if dz > 0 else "-Z"))
            assert ways == {"+Z", "+X", "-Z"}
            assert path not in B.BUILDING_PREFAB_ENTRANCE
            return
        front, sill, steps = B.BUILDING_PREFAB_ENTRANCE[path]
        side = {0.0: "+Z", 90.0: "+X", 180.0: "-Z", 270.0: "-X"}[front]
        if path in (*KIOSK_BOOTHS, SNACK_BOOTH):
            # The counter: panes 1.23-2.23 m up along the whole -X side.
            panes = [c for c in _children(path, "GenericEntity")
                     if c["wmax"][0] - c["wmin"][0] < 0.02 and c["wmin"][1] > 1.0
                     and abs(c["wmax"][0]) > 0.5]
            assert {"-X" if c["wmax"][0] < 0 else "+X" for c in panes} == {side}
            assert sum(c["wmax"][2] - c["wmin"][2] for c in panes) > 0.5 * B.BUILDING_PREFAB_FOOTPRINT_M[path][1]
            (door,) = _doors(path)
            assert _side(path, door) == "+Z" and door["wmin"][1] == pytest.approx(sill, abs=0.005)
            assert steps is False and sill <= B.BUILDING_DOOR_STEP_M
            return
        doors = [c for c in _doors(path) if _side(path, c) == side and c["wmin"][1] < 0.4]
        assert doors
        assert sill == pytest.approx(min(c["wmin"][1] for c in doors), abs=0.015)
        (mn, mx) = _box_of(path)
        edge = {"+Z": lambda c: c["wmax"][2] > mx[2] + 1.0, "-Z": lambda c: c["wmin"][2] < mn[2] - 1.0,
                "+X": lambda c: c["wmax"][0] > mx[0] + 1.0, "-X": lambda c: c["wmin"][0] < mn[0] - 1.0}[side]
        assert steps is True and any(edge(c) for c in _children(path, "StaticModelEntity"))
        assert path not in B.BUILDING_PREFAB_SINK_M

    def test_variants_of_a_model_measured_the_same(self):
        """Every colour and sign of one model: the same box and the same
        doors, windows and steps at the same places (so the four shop houses
        never seen from +Z have the foodstore's front)."""
        for group in (SHOP_HOUSES, [PUB_2L.format(v) for v in PUB_2L_NAMES] + [RESTAURANT],
                      HOTELS, (*KIOSK_BOOTHS, SNACK_BOOTH)):
            assert len({json.dumps(_box_of(p)) for p in group}) == 1
            assert len({json.dumps(sorted(_child_boxes(p))) for p in group}) == 1
            assert len(_child_boxes(group[0])) >= 5

    def test_no_cyrillic_or_military_model_is_used(self):
        """Every model a shop group can get, at any size and id, is one of
        the measured eighteen: never a Cyrillic sign (ShopModern_USSR_01_*,
        NewspaperBooth_USSR_01_grey), the military Cafeteria_* or the pub
        whose sign was never read (V7)."""
        groups = set(B.SHOP_GROUP_FROM_SHOP.values()) | set(B.SHOP_GROUP_FROM_AMENITY.values()) \
            | set(B.SHOP_GROUP_FROM_BUILDING.values())
        got = set()
        for group in groups:
            for category in ("Building_Commercial", "Building_Outbuilding"):
                for size in range(5, 1300, 13):
                    for sides in ((16.5, 13.8), (17.9, 17.0), None):
                        for key in range(40):
                            choice = B.shop_choice(group, category, float(size), sides, variant_key=key)
                            if choice:
                                got.add(choice[1])
        assert got == set(NEW_PATHS)
        for path in got:
            assert "USSR" not in path and "Cafeteria" not in path and "_V7_" not in path


# ---------------------------------------------------------------------------
# The fetch: shop and amenity nodes
# ---------------------------------------------------------------------------

class TestFetch:
    def test_selectors_and_matcher_agree(self):
        from services.osm_service import CATEGORY_SELECTORS, _matches_category

        sel = CATEGORY_SELECTORS["shops"]
        assert sel == ['node["shop"];',
                       'node["amenity"~"^(bar|cafe|fast_food|ice_cream|pharmacy|pub|restaurant)$"];']
        for amenity in ("bar", "cafe", "fast_food", "ice_cream", "pharmacy", "pub", "restaurant"):
            assert _matches_category("shops", "node", {"amenity": amenity})
        assert _matches_category("shops", "node", {"shop": "hairdresser"})
        assert not _matches_category("shops", "way", {"shop": "clothes"})
        assert not _matches_category("shops", "node", {"amenity": "bank"})
        assert not _matches_category("shops", "node", {"amenity": "school"})

    def test_nodes_carry_their_group(self):
        from services.osm_service import _process_shop_elements

        els = [
            {"type": "node", "id": 1, "lon": 18.3, "lat": 57.6, "tags": {"shop": "bakery"}},
            {"type": "node", "id": 2, "lon": 18.3, "lat": 57.6, "tags": {"amenity": "pub", "name": "Kroken"}},
            {"type": "node", "id": 3, "lon": 18.3, "lat": 57.6, "tags": {"shop": "hairdresser"}},
            {"type": "node", "id": 4, "lon": 18.3, "lat": 57.6, "tags": {"shop": "vacant"}},
            {"type": "node", "id": 5, "lon": 18.3, "lat": 57.6, "tags": {"amenity": "ice_cream"}},
        ]
        feats = {f["properties"]["osm_id"]: f["properties"] for f in _process_shop_elements(els)}
        assert set(feats) == {1, 2, 3, 5}                     # a vacant shop is none
        assert feats[1]["group"] == "food"
        assert feats[2]["group"] == "pub" and feats[2]["name"] == "Kroken"
        assert feats[3]["group"] == "" and feats[3]["kind"] == "other"  # no model of its own
        assert feats[5]["group"] == "snack"

    def test_a_shop_outline_keeps_its_tags(self):
        from services.osm_service import _building_properties

        p = _building_properties({"building": "yes", "amenity": "restaurant"}, 1, "way")
        assert p["building_type"] == "commercial" and p["amenity"] == "restaurant"
        assert _building_properties({"building": "yes", "tourism": "hotel"}, 1, "way"
                                    )["building_type"] == "hotel"
        p = _building_properties({"building": "retail", "shop": "shoes"}, 1, "way")
        assert p["building_type"] == "retail" and p["shop"] == "shoes"
        # Untagged outlines are as they were: no new keys.
        assert set(_building_properties({"building": "house"}, 1, "way")) == {
            "osm_id", "osm_type", "building_type", "height", "levels", "name", "material",
            "roof_shape"}
        # A school's amenity still makes a school.
        assert _building_properties({"building": "yes", "amenity": "school"}, 1, "way"
                                    )["building_type"] == "school"

    def test_failed_query_is_reported(self):
        from services.degraded_run import CATEGORY_TOGGLE, FEATURE_CATEGORIES, entry

        assert "shops" in FEATURE_CATEGORIES and CATEGORY_TOGGLE["shops"] == "buildings"
        assert "kiosk" in entry("shops_unavailable")["detail"]

    def test_an_empty_category_is_dropped(self):
        from services.map_generator import _drop_empty_landmarks

        data = {"shops": {"type": "FeatureCollection", "features": []}}
        assert "shops" not in _drop_empty_landmarks(data)


# ---------------------------------------------------------------------------
# Groups and the size bands
# ---------------------------------------------------------------------------

class TestChoice:
    @pytest.mark.parametrize("tags,group", [
        ({"shop": "convenience"}, "food"), ({"shop": "bakery"}, "food"),
        ({"shop": "supermarket"}, "supermarket"), ({"building": "supermarket"}, "supermarket"),
        ({"shop": "clothes"}, "clothes"), ({"shop": "shoes"}, "shoes"),
        ({"amenity": "pharmacy"}, "drugstore"), ({"shop": "chemist"}, "drugstore"),
        ({"shop": "hardware"}, "household"), ({"shop": "furniture"}, "household"),
        ({"shop": "kiosk"}, "kiosk"), ({"building": "kiosk"}, "kiosk"),
        ({"amenity": "fast_food"}, "snack"), ({"amenity": "ice_cream"}, "snack"),
        ({"amenity": "pub"}, "pub"), ({"amenity": "bar"}, "pub"),
        ({"amenity": "restaurant"}, "restaurant"), ({"amenity": "cafe"}, "restaurant"),
        ({"tourism": "hotel"}, "hotel"), ({"building": "hotel"}, "hotel"),
        ({"shop": "hairdresser"}, None), ({"amenity": "bank"}, None), ({"building": "retail"}, None),
        # The building's own kind first, then the amenity, then the shop.
        ({"building": "hotel", "amenity": "restaurant"}, "hotel"),
        ({"amenity": "cafe", "shop": "bakery"}, "restaurant"),
    ])
    def test_groups(self, tags, group):
        assert B.shop_group_of(tags) == group

    def test_the_bands_are_derived_from_the_boxes(self):
        def area(p):
            return B.BUILDING_PREFAB_FOOTPRINT_M[p][0] * B.BUILDING_PREFAB_FOOTPRINT_M[p][1]
        assert B.SHOP_HOUSE_BAND_M2 == (round(area(FOOD) / 2, 1),
                                        round(math.sqrt(area(FOOD) * area(MODERN)), 1))
        assert B.SHOP_HOUSE_BAND_M2 == (104.2, 317.2)
        assert B.SHOP_PUB_BAND_M2 == (113.9, 608.6)
        assert B.SHOP_HOTEL_BAND_M2 == (312.8, 1251.2)
        assert B.SHOP_BOOTH_BAND_M2 == (10.2, 41.0)
        # The shop house's top is where ShopModern_E_01 takes over (#397 and
        # the #564 hall above twice its box).
        assert B.SHOP_HOUSE_BAND_M2[1] < area(MODERN) < B.LM_SIZE_FALLBACK_LARGE_SHARE * area(MODERN)

    @pytest.mark.parametrize("group,path", [
        ("food", FOOD), ("supermarket", FOOD), ("clothes", CLOTHES), ("drugstore", DRUG),
        ("household", HOUSEHOLD), ("shoes", SHOES),
    ])
    def test_a_shop_house_at_its_size_only(self, group, path):
        assert B.shop_choice(group, "Building_Commercial", 104.3) == ("Building_Shop", path)
        assert B.shop_choice(group, "Building_Commercial", 317.1) == ("Building_Shop", path)
        assert B.shop_choice(group, "Building_Commercial", 104.0) is None
        assert B.shop_choice(group, "Building_Commercial", 317.3) is None

    @pytest.mark.parametrize("category", ["Building_Generic", "Building_House",
                                          "Building_Residential", "Building_Commercial"])
    def test_a_shop_in_a_house_or_a_shop(self, category):
        assert B.shop_choice("food", category, 200)[1] == FOOD

    @pytest.mark.parametrize("category", ["Building_Apartments", "Building_Civic", "Building_Church",
                                          "Building_School", "Building_Hall", "Building_Military",
                                          "Building_Industrial", "Building_Outbuilding", "Building_Police"])
    def test_never_in_a_block_of_flats_or_a_public_building(self, category):
        for group in ("food", "pub", "restaurant", "hotel"):
            assert B.shop_choice(group, category, 250) is None

    def test_a_node_swaps_only_a_shop_house_or_a_pub(self):
        assert B.shop_choice("food", "Building_House", 200, from_node=True)[1] == FOOD
        assert B.shop_choice("pub", "Building_House", 250, (17, 15), from_node=True)[0] == "Building_Pub"
        assert B.shop_choice("hotel", "Building_Commercial", 600, from_node=True) is None
        assert B.shop_choice("kiosk", "Building_Commercial", 20, from_node=True) is None
        assert B.shop_choice("hotel", "Building_Commercial", 600)[0] == "Building_Hotel"

    def test_pubs_by_shape_and_name(self):
        one = B.shop_choice("pub", "Building_Generic", 228, (16.5, 13.8), variant_key=7)
        two = B.shop_choice("pub", "Building_Generic", 304, (17.9, 17.0), variant_key=7)
        assert one == ("Building_Pub", PUB_1L)
        assert two[0] == "Building_Pub" and two[1] in {PUB_2L.format(v) for v in PUB_2L_NAMES}
        names = {B.shop_choice("pub", "Building_Generic", 304, (17.9, 17.0), variant_key=k)[1]
                 for k in range(60)}
        assert names == {PUB_2L.format(v) for v in PUB_2L_NAMES}
        assert B.shop_choice("pub", "Building_Generic", 113.8, (12, 9.5)) is None
        assert B.shop_choice("pub", "Building_Generic", 609, (30, 20.3)) is None

    def test_restaurants_are_the_restaurace(self):
        for k in range(20):
            assert B.shop_choice("restaurant", "Building_Commercial", 300, (18, 16.7),
                                 variant_key=k) == ("Building_Restaurant", RESTAURANT)

    def test_hotels_both_colours(self):
        got = {B.shop_choice("hotel", "Building_Commercial", 700, variant_key=k)[1] for k in range(20)}
        assert got == set(HOTELS)
        assert B.shop_choice("hotel", "Building_Commercial", 312) is None
        assert B.shop_choice("hotel", "Building_Commercial", 1252) is None

    def test_booths(self):
        got = {B.shop_choice("kiosk", "Building_Commercial", 20, variant_key=k)[1] for k in range(20)}
        assert got == set(KIOSK_BOOTHS)
        assert B.shop_choice("snack", "Building_Outbuilding", 30) == ("Building_Kiosk", SNACK_BOOTH)
        assert B.shop_choice("kiosk", "Building_Commercial", 42) is None
        assert B.shop_choice("kiosk", "Building_Apartments", 20) is None

    def test_unknown_size_keeps_the_rule(self):
        for size in (0, -5, float("nan"), None, "x"):
            assert B.shop_choice("food", "Building_Commercial", size) is None


# ---------------------------------------------------------------------------
# The extractor
# ---------------------------------------------------------------------------

class TestExtract:
    def test_each_kind_comes_out(self):
        got = _extract(
            _feature("retail", _box(16.8, 12.4), 1, shop="bakery"),
            _feature("commercial", _box(17.9, 17.0, x0=100), 2, amenity="pub"),
            _feature("commercial", _box(18, 16, x0=200), 3, amenity="restaurant"),
            _feature("hotel", _box(33, 19, x0=300), 4),
            _feature("kiosk", _box(5, 4, x0=400), 5),
            _feature("commercial", _box(5, 4, x0=500), 6, amenity="fast_food"),
            _feature("retail", _box(16.8, 12.4, x0=600), 7),           # no group
            _feature("retail", _box(24, 20, x0=700), 8, shop="clothes"),  # too big for a shop house
        )
        by = {b["osm_id"]: b for b in got}
        assert set(by) == set(range(1, 9))
        assert (by[1]["prefab_category"], by[1]["enfusion_prefab"]) == ("Building_Shop", FOOD)
        assert by[2]["prefab_category"] == "Building_Pub"
        assert by[3]["enfusion_prefab"] == RESTAURANT
        assert by[4]["enfusion_prefab"] in HOTELS
        assert by[5]["enfusion_prefab"] in KIOSK_BOOTHS
        assert by[6]["enfusion_prefab"] == SNACK_BOOTH
        assert by[7]["enfusion_prefab"] != FOOD and "shop_group" not in by[7]
        assert by[8]["enfusion_prefab"] == MODERN
        assert by[1]["shop_group"] == "food"

    def test_a_small_shop_is_no_longer_a_house(self):
        """Before #578 a 150 m² retail outline took the house ladder (#388);
        a bakery now is the shop house, a plain retail one still a house."""
        bakery = _one(_feature("retail", _box(14, 11), 1, shop="bakery"))
        plain = _one(_feature("retail", _box(14, 11), 2))
        assert bakery["enfusion_prefab"] == FOOD
        assert plain["enfusion_prefab"] == B.select_building_prefab("Building_Generic", 154, (14, 11))

    def test_lantmateriet_business_takes_its_lent_shop(self):
        lm = _one(_feature("commercial", _box(16, 12), 1, source="lantmateriet", shop="shoes"))
        assert lm["enfusion_prefab"] == SHOES
        # Without the lent tag the #397 rule: the generic ladder.
        lm = _one(_feature("commercial", _box(16, 12), 1, source="lantmateriet"))
        assert lm["prefab_category"] == "Building_Generic"

    def test_a_large_shop_is_still_a_hall(self):
        big = _one(_feature("retail", _box(50, 30), 1, shop="supermarket"))
        assert big["prefab_category"] == "Building_Hall"

    def test_apartments_terraces_and_airfields_keep_theirs(self):
        flats = _one(_feature("apartments", _box(16.8, 12.4), 1, shop="bakery"))
        assert flats["prefab_category"] == "Building_Apartments"
        row = _extract(_feature("terrace", _box(40, 10), 2, shop="bakery"))
        assert len(row) == 3 and all(b["enfusion_prefab"] != FOOD for b in row)
        field = _one(_feature("yes", _box(16.8, 12.4), 3, shop="bakery", in_aerodrome=True))
        assert field["enfusion_prefab"] != FOOD

    def test_sfp_maps_get_a_shop_house_only_for_a_shop(self):
        """Owner's decision C: on a map with SFP Objects a building becomes a
        shop house only when it is tagged as a shop or holds a shop node."""
        tagged = _one(_feature("yes", _box(16.8, 12.4), 1, shop="bakery"), pack=PACK)
        node = _one(_feature("yes", _box(16.8, 12.4), 2, shop_group="clothes", shop_from_node=True),
                    pack=PACK)
        plain = [_one(_feature(t, _box(16.8, 12.4), 3, source=s), pack=PACK)
                 for t, s in (("yes", "osm"), ("commercial", "lantmateriet"), ("retail", "osm"),
                              ("house", "osm"))]
        assert tagged["enfusion_prefab"] == FOOD and node["enfusion_prefab"] == CLOTHES
        assert node["shop_from_node"] is True
        for b in plain:
            assert b["enfusion_prefab"] not in SHOP_HOUSES and b["prefab_category"] != "Building_Shop"

    @pytest.mark.parametrize("pack", [None, PACK])
    def test_no_untagged_building_becomes_a_shop(self, pack):
        sizes = (15, 25, 60, 120, 200, 260, 300, 400, 600, 900, 1200)
        for t in B.BUILDING_TYPE_CATEGORY:
            if t in ("kiosk", "hotel", "supermarket", "booth", "pub", "restaurant"):
                continue
            for s in sizes:
                side = math.sqrt(s)
                b = _extract(_feature(t, _box(side * 1.2, side / 1.2), 1), pack=pack)
                for one in b:
                    assert one["prefab_category"] not in (
                        "Building_Shop", "Building_Pub", "Building_Restaurant",
                        "Building_Hotel", "Building_Kiosk"), (t, s)


    def test_the_placed_count_is_taken_after_the_overlap_pass(self):
        """stats["shops"]["placed"] counts what stands after #310, and the
        extractor's choice stays beside it as "extracted"."""
        from services.map_generator import step_resolve_building_overlaps
        from services.shops import shop_placed_counts

        class _T:
            def transform_points(self, points, elevation_array=None):
                return [{"x": (p["x"] - LON0) / M_LON + 5000.0, "y": 0.0,
                         "z": (p["y"] - LAT0) / M_LAT + 5000.0} for p in points]

        got = _extract(_feature("retail", _box(16.8, 12.4, bearing=0.0), 1, shop="bakery"),
                       _feature("retail", _box(16.8, 12.4, bearing=0.0, x0=3), 2, shop="shoes"),
                       _feature("retail", _box(16.8, 12.4, bearing=0.0, x0=80), 3, shop="shoes"))
        assert len(got) == 3
        features = {"buildings": got, "stats": {"shops": {"placed": shop_placed_counts(got)}}}
        assert features["stats"]["shops"]["placed"]["Building_Shop"]["total"] == 3
        step_resolve_building_overlaps(features, _T())
        assert len(features["buildings"]) == 2                    # one of the pair skipped
        assert features["stats"]["shops"]["extracted"]["Building_Shop"]["total"] == 3
        assert features["stats"]["shops"]["placed"]["Building_Shop"]["total"] == 2


# ---------------------------------------------------------------------------
# Shop nodes and free-standing kiosks
# ---------------------------------------------------------------------------

def _mark(buildings, nodes, roads=()):
    from services.shops import mark_shop_buildings
    data = {"buildings": {"type": "FeatureCollection", "features": list(buildings)},
            "shops": {"type": "FeatureCollection", "features": list(nodes)},
            "roads": {"type": "FeatureCollection", "features": list(roads)}}
    stats = mark_shop_buildings(data)
    return data, stats


class TestNodes:
    def test_a_node_names_the_building_it_stands_in(self):
        data, stats = _mark(
            [_feature("house", _box(16.8, 12.4), 1),
             _feature("house", _box(16.8, 12.4, x0=60), 2),
             _feature("yes", _box(16.8, 12.4, x0=120), 3, amenity="pharmacy"),
             _feature("apartments", _box(16.8, 12.4, x0=180), 4)],
            [_node(10, 0, 0, shop="hairdresser"), _node(11, 1, 1, shop="clothes"),
             _node(12, 2, 0, shop="bakery"),                       # food beats clothes
             _node(13, 60, 0, amenity="pub"),
             _node(14, 120, 0, shop="shoes"),                      # own tag wins
             _node(15, 180, 0, shop="bakery"),                     # flats: named, never swapped
             _node(16, 500, 500, shop="clothes")],                 # in no building
        )
        props = {f["properties"]["osm_id"]: f["properties"] for f in data["buildings"]["features"]}
        assert props[1]["shop_group"] == "food" and props[1]["shop_from_node"] is True
        assert props[2]["shop_group"] == "pub"
        assert props[3]["shop_group"] == "drugstore" and "shop_from_node" not in props[3]
        assert stats["nodes"] == 7 and stats["nodes_in_building"] == 6
        assert stats["named_by_node"] == 3 and stats["own_group"] == 1
        out = {b["osm_id"]: b for b in _extract(*data["buildings"]["features"])}
        assert out[1]["enfusion_prefab"] == FOOD
        assert out[2]["prefab_category"] == "Building_Pub"
        assert out[3]["enfusion_prefab"] == DRUG
        assert out[4]["prefab_category"] == "Building_Apartments"
        # The use is still a house's: the lawn round it (#428), not a shop's asphalt.
        from services.building_yards import yard_of
        assert yard_of(out[1])[0] == "lawn"

    def test_the_smallest_outline_holding_the_node_takes_it(self):
        """A shop in a wing drawn inside the block's outline names the wing."""
        data, _ = _mark([_feature("yes", _box(60, 40, bearing=0.0), 1),
                         _feature("yes", _box(16.8, 12.4, bearing=0.0, x0=10, y0=5), 2)],
                        [_node(10, 10, 5, shop="clothes")])
        props = {f["properties"]["osm_id"]: f["properties"] for f in data["buildings"]["features"]}
        assert props[2]["shop_group"] == "clothes"
        assert "shop_group" not in props[1]

    def test_a_node_in_a_big_building_changes_nothing(self):
        data, _ = _mark([_feature("yes", _box(40, 30), 1)], [_node(10, 0, 0, shop="bakery")])
        (b,) = _extract(*data["buildings"]["features"])
        assert data["buildings"]["features"][0]["properties"]["shop_group"] == "food"
        assert b["prefab_category"] not in ("Building_Shop",)
        assert b["enfusion_prefab"] == B.select_building_prefab("Building_Generic", 1200, (40, 30))

    def test_a_kiosk_inside_a_building_is_a_counter(self):
        data, stats = _mark([_feature("yes", _box(16.8, 12.4), 1)], [_node(10, 0, 0, shop="kiosk")])
        assert "shop_group" not in data["buildings"]["features"][0]["properties"]
        assert stats["booths"] == 0 and len(data["buildings"]["features"]) == 1

    def test_a_free_kiosk_gets_a_booth_with_its_hatch_to_the_road(self):
        from services.building_fronts import face_buildings_to_roads

        road = _road(-100, 0, 100, 0)                           # east-west at y 0
        data, stats = _mark([_feature("yes", _box(16.8, 12.4, x0=50, y0=30), 1)],
                            [_node(10, 0, 9, shop="kiosk"), _node(11, 0, -9, amenity="ice_cream")],
                            [road])
        assert stats["booths"] == 2
        booths = [f for f in data["buildings"]["features"] if f["properties"].get("shop_booth")]
        assert {f["properties"]["osm_id"] for f in booths} == {10, 11}
        out = {b["osm_id"]: b for b in _extract(*data["buildings"]["features"])}
        assert out[10]["enfusion_prefab"] in KIOSK_BOOTHS and out[11]["enfusion_prefab"] == SNACK_BOOTH
        assert out[10]["footprint_bbox_m2"] == pytest.approx(20.5, abs=0.05)
        assert out[10]["footprint_bearing_deg"] == pytest.approx(90.0, abs=0.5)  # along the road
        face_buildings_to_roads(list(out.values()), {"features": [road]})
        for k, road_side in ((10, 180.0), (11, 0.0)):
            hatch = (out[k]["rotation_deg"] + 270.0) % 360.0
            assert min(abs(hatch - road_side), 360 - abs(hatch - road_side)) < 1.0
        # A booth is no shop: no yard of asphalt round it.
        from services.building_yards import yard_of
        assert yard_of(out[10]) is None

    def test_a_kiosk_on_the_kerb_is_moved_off_the_road(self):
        from shapely.geometry import LineString, Polygon

        data, stats = _mark([], [_node(10, 0, 5.0, shop="kiosk")], [_road(-100, 0, 100, 0)])
        assert stats["booths"] == 1
        ring = data["buildings"]["features"][0]["geometry"]["coordinates"][0]
        poly = Polygon([((x - LON0) / M_LON, (y - LAT0) / M_LAT) for x, y in ring])
        from services.road_signs import road_half_width_m
        gap = LineString([(-100, 0), (100, 0)]).distance(poly)
        assert gap == pytest.approx(road_half_width_m("residential") + B.SHOP_BOOTH_CLEAR_M, abs=0.05)

    def test_a_kiosk_with_no_room_is_left_out(self):
        _, stats = _mark([], [_node(10, 0, 0, shop="kiosk")], [_road(-100, 0, 100, 0)])
        assert stats["booths"] == 0 and stats["booths_no_room"] == 1      # on the road
        _, stats = _mark([], [_node(10, 0, 1.5, shop="kiosk")], [_road(-100, 0, 100, 0)])
        assert stats["nodes_free"] == 1 and stats["booths_no_room"] == 1  # 3.55 m to move
        _, stats = _mark([], [_node(10, 0, 3.0, shop="kiosk")], [_road(-100, 0, 100, 0)])
        assert stats["booths"] == 1                                       # 2.05 m: moved
        _, stats = _mark([_feature("yes", _box(10, 10, bearing=0.0, x0=5, y0=30), 1)],
                         [_node(10, -2.5, 30, shop="kiosk")], [_road(-100, 0, 100, 0)])
        assert stats["nodes_free"] == 1 and stats["booths"] == 0          # against a wall
        _, stats = _mark([], [_node(10, 0, 30, shop="kiosk"), _node(11, 1, 31, shop="kiosk")],
                         [_road(-100, 0, 100, 0)])
        assert stats["booths"] == 1                                       # one per spot

    def test_only_a_kiosk_or_snack_bar_stands_alone(self):
        """A shop node outside every outline (a shop whose building OSM
        lacks) gets nothing: only a kiosk is a building of its own size."""
        data, stats = _mark([], [_node(10, 0, 30, shop="clothes"), _node(11, 0, 60, amenity="pub"),
                                 _node(12, 0, 90, shop="newsagent")], [_road(-100, 0, 100, 0)])
        assert stats["nodes"] == 3 and stats["nodes_free"] == 1 and stats["booths"] == 1
        assert [f["properties"]["osm_id"] for f in data["buildings"]["features"]] == [12]

    def test_a_map_without_shops_is_left_as_it_was(self):
        feats = [_feature("house", _box(16.8, 12.4), 1)]
        before = json.dumps(feats, sort_keys=True)
        data, stats = _mark(feats, [])
        assert json.dumps(data["buildings"]["features"], sort_keys=True) == before
        assert stats["nodes"] == 0


# ---------------------------------------------------------------------------
# Sweden: the OSM outline lends its shop to Lantmäteriet's building
# ---------------------------------------------------------------------------

class TestLantmateriet:
    def test_merge_lends_shop_tags(self):
        from services.lantmateriet.byggnader_service import merge_with_osm

        lm = {"features": [
            _feature("commercial", _box(16, 12), 1, source="lantmateriet"),
            _feature("commercial", _box(16, 12, x0=60), 2, source="lantmateriet"),
            _feature("outbuilding", _box(5, 4, x0=120), 3, source="lantmateriet"),
            _feature("commercial", _box(30, 20, x0=180), 4, source="lantmateriet"),
            _feature("commercial", _box(16, 12, x0=240), 5, source="lantmateriet"),
        ]}
        osm = {"features": [
            _feature("retail", _box(15, 11), 101, shop="clothes"),
            _feature("commercial", _box(15, 11, x0=60), 102, amenity="restaurant"),
            _feature("kiosk", _box(5, 4, x0=120), 103),
            _feature("hotel", _box(29, 19, x0=180), 104, tourism="hotel"),
            _feature("house", _box(15, 11, x0=240), 105),
        ]}
        merged, stats = merge_with_osm(lm, osm, None)
        props = {f["properties"]["osm_id"]: f["properties"] for f in merged["features"]}
        assert set(props) == {1, 2, 3, 4, 5}                    # all LM: the map is Sweden
        assert props[1]["shop"] == "clothes" and props[1]["building_type"] == "retail"
        assert props[2]["amenity"] == "restaurant" and props[2]["building_type"] == "commercial"
        assert props[3]["osm_building_type"] == "kiosk" and props[3]["building_type"] == "outbuilding"
        assert props[4]["tourism"] == "hotel" and props[4]["osm_building_type"] == "hotel"
        assert "shop" not in props[5] and "osm_building_type" not in props[5]
        assert stats["shops_from_osm"] == 4
        data, _ = _mark(merged["features"], [])
        out = {b["osm_id"]: b for b in _extract(*data["buildings"]["features"])}
        assert out[1]["enfusion_prefab"] == CLOTHES
        assert out[2]["enfusion_prefab"] == RESTAURANT
        assert out[3]["prefab_category"] == "Building_Kiosk"
        assert out[4]["enfusion_prefab"] in HOTELS
        assert out[5]["prefab_category"] not in ("Building_Shop", "Building_Restaurant")

    def test_lm_keeps_its_own_tags(self):
        from services.lantmateriet.byggnader_service import merge_with_osm

        lm = {"features": [_feature("commercial", _box(16, 12), 1, source="lantmateriet", shop="books")]}
        osm = {"features": [_feature("retail", _box(15, 11), 101, shop="clothes")]}
        merged, _ = merge_with_osm(lm, osm, None)
        assert merged["features"][0]["properties"]["shop"] == "books"


# ---------------------------------------------------------------------------
# Fronts (#542)
# ---------------------------------------------------------------------------

class TestFronts:
    @pytest.mark.parametrize("path,front", [(MODERN, 0.0), (FOOD, 0.0), (PUB_1L, 0.0),
                                            (RESTAURANT, 180.0), (SNACK_BOOTH, 270.0)])
    def test_the_front_turns_to_the_road(self, path, front):
        from services.building_fronts import face_buildings_to_roads

        for yaw, side in ((0.0, front), (0.0, front + 180.0), (180.0, front)):
            house = {"enfusion_prefab": path, "center": _ll(0, 0), "rotation_deg": yaw}
            # A road 40 m away at compass bearing ``side``, running across it.
            t = math.radians(side)
            cx, cy = 40 * math.sin(t), 40 * math.cos(t)
            ux, uy = math.cos(t), -math.sin(t)
            road = _road(cx - 200 * ux, cy - 200 * uy, cx + 200 * ux, cy + 200 * uy)
            face_buildings_to_roads([house], {"features": [road]})
            facing = (house["rotation_deg"] + front) % 360.0
            want = side % 360.0
            assert min(abs(facing - want), 360 - abs(facing - want)) < 1e-6
