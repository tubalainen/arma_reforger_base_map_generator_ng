"""Issue #588: a shop house only where its gable front can face the road.

``ShopHouse_E_2I01t_*`` has its shop window and door on the 12.4 m gable,
the short end, and the #542 pass can only give it a half turn within its
outline. In Visby (PR #587) 5 of 6 shop houses landed on outlines with a
long side to the street, so their fronts faced a neighbour or the yard.
Now each shop-house candidate gets its road before the prefab is chosen
(``services.building_fronts.mark_shop_house_roads``), and an outline whose
gable cannot face that road within ``SHOP_HOUSE_FRONT_MAX_MISS_DEG`` keeps
the rule it had before #578. Presence first: every outline must come out of
the extractor before its prefab is judged.
"""

from __future__ import annotations

import copy
import math

import pytest

import config.buildings as B
from tests.test_shops_578 import (
    CLOTHES,
    FOOD,
    LAT0,
    LON0,
    M_LAT,
    M_LON,
    SHOP_HOUSES,
    SNACK_BOOTH,
    _box,
    _extract,
    _feature,
    _ll,
    _road,
)
from services.building_fronts import (
    SHOP_ROAD_BEARING_KEY,
    face_buildings_to_roads,
    mark_shop_house_roads,
    road_bearings,
)

# A shop house's own box: 12.4 m gable, 16.8 m long sides.
SHOP_BOX = (16.8, 12.4)


def _road_at(bearing_deg, dist=30.0, highway="residential", osm_id=900):
    """A straight road ``dist`` m from the origin at compass bearing
    ``bearing_deg``, running across that bearing."""
    t = math.radians(bearing_deg)
    cx, cy = dist * math.sin(t), dist * math.cos(t)
    ux, uy = math.cos(t), -math.sin(t)
    return _road(cx - 200 * ux, cy - 200 * uy, cx + 200 * ux, cy + 200 * uy,
                 highway=highway, osm_id=osm_id)


def _run(features, roads):
    """mark_shop_house_roads then the extractor, as step_extract_buildings."""
    data = {"buildings": {"type": "FeatureCollection", "features": features},
            "roads": {"type": "FeatureCollection", "features": roads}}
    stats = mark_shop_house_roads(data)
    return _extract(*data["buildings"]["features"], gable_road=False), stats


def _one(feature, roads):
    out, _ = _run([feature], roads)
    assert len(out) == 1                                   # presence first
    return out[0]


def _front_miss(entry):
    front = (float(entry["rotation_deg"]) + B.BUILDING_PREFAB_ENTRANCE[entry["enfusion_prefab"]][0]) % 360.0
    d = abs(front - entry["road_bearing_deg"]) % 360.0
    return min(d, 360.0 - d)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

class TestRule:
    def test_every_shop_house_has_its_front_on_the_gable(self):
        """The rule rests on the catalogue: the front (+Z) is on the short
        side. If a shop house were ever measured with its front on a long
        side, this gate would be wrong for it."""
        for path in SHOP_HOUSES:
            w, d = B.BUILDING_PREFAB_FOOTPRINT_M[path]
            assert (w, d) == (12.4, 16.8)
            assert B.prefab_long_axis(path) == "Z"
            assert B.BUILDING_PREFAB_ENTRANCE[path][0] == 0.0      # front on +Z: the gable

    @pytest.mark.parametrize("box,road,miss", [
        (0.0, 0.0, 0.0), (0.0, 180.0, 0.0), (0.0, 90.0, 90.0), (0.0, 270.0, 90.0),
        (31.0, 31.0 + 44.0, 44.0), (31.0, 211.0 - 46.0, 46.0), (170.0, 350.0, 0.0),
    ])
    def test_the_miss_is_the_better_half_turn(self, box, road, miss):
        assert B.front_miss_deg(FOOD, box, road) == pytest.approx(miss, abs=0.01)

    def test_the_limit(self):
        assert B.SHOP_HOUSE_FRONT_MAX_MISS_DEG == 45.0
        assert B.shop_house_faces_road(FOOD, 0.0, 44.9)
        assert not B.shop_house_faces_road(FOOD, 0.0, 45.0)
        assert not B.shop_house_faces_road(FOOD, 0.0, 90.0)
        assert not B.shop_house_faces_road(FOOD, 0.0, None)      # no road, no front

    def test_no_entrance_no_miss(self):
        assert B.front_miss_deg("Prefabs/Nothing.et", 0.0, 0.0) is None
        assert B.front_miss_deg(FOOD, 0.0, None) is None

    def test_the_miss_agrees_with_the_542_turn(self):
        """front_miss_deg predicts what face_buildings_to_roads will do."""
        for box in (0.0, 17.0, 63.0, 101.0, 158.0):
            for road in range(0, 360, 15):
                yaw = B.building_yaw_deg(FOOD, box)
                faced = B.building_front_yaw(FOOD, yaw, float(road))
                d = abs((faced + 0.0 - road) % 360.0)
                got = min(d, 360.0 - d)
                want = B.front_miss_deg(FOOD, box, float(road))
                if want < B.BUILDING_FRONT_MAX_MISS_DEG:
                    assert got == pytest.approx(want, abs=0.01)


# ---------------------------------------------------------------------------
# The road bearing before the choice
# ---------------------------------------------------------------------------

class TestRoads:
    def test_only_shop_house_candidates_get_a_road(self):
        feats = [_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="clothes"),
                 _feature("retail", _box(*SHOP_BOX, bearing=0.0, x0=60), 2, amenity="pub"),
                 _feature("house", _box(*SHOP_BOX, bearing=0.0, x0=120), 3),
                 _feature("house", _box(*SHOP_BOX, bearing=0.0, x0=180), 4,
                          shop_group="food", shop_from_node=True)]
        data = {"buildings": {"features": feats}, "roads": {"features": [_road_at(0.0)]}}
        stats = mark_shop_house_roads(data)
        props = {f["properties"]["osm_id"]: f["properties"] for f in feats}
        assert stats == {"candidates": 2, "with_road": 2}
        assert props[1][SHOP_ROAD_BEARING_KEY] is not None
        assert props[4][SHOP_ROAD_BEARING_KEY] is not None
        assert SHOP_ROAD_BEARING_KEY not in props[2] and SHOP_ROAD_BEARING_KEY not in props[3]

    def test_the_road_is_the_542_road(self):
        """A footway is no access road, and the reach is the #542 reach."""
        feats = [_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="clothes")]
        data = {"buildings": {"features": feats},
                "roads": {"features": [_road_at(90.0, 10.0, highway="footway"),
                                       _road_at(0.0, B.BUILDING_FRONT_ROAD_REACH_M + 5.0)]}}
        assert mark_shop_house_roads(data) == {"candidates": 1, "with_road": 0}
        assert feats[0]["properties"][SHOP_ROAD_BEARING_KEY] is None
        data["roads"]["features"].append(_road_at(180.0, 40.0, osm_id=901))
        mark_shop_house_roads(data)
        assert feats[0]["properties"][SHOP_ROAD_BEARING_KEY] == pytest.approx(180.0, abs=0.5)

    def test_road_bearings_is_what_the_542_pass_uses(self):
        roads = {"features": [_road_at(0.0), _road_at(250.0, 25.0, osm_id=901)]}
        house = {"enfusion_prefab": FOOD, "center": _ll(0, 0), "rotation_deg": 0.0}
        face_buildings_to_roads([house], roads)
        assert road_bearings([tuple(_ll(0, 0))], roads) == [house["road_bearing_deg"]]
        assert road_bearings([], roads) == []
        assert road_bearings([tuple(_ll(0, 0))], None) == [None]


# ---------------------------------------------------------------------------
# The choice
# ---------------------------------------------------------------------------

class TestChoice:
    @pytest.mark.parametrize("box_bearing", [0.0, 31.0, 122.0])
    def test_gable_to_the_road_is_a_shop_house_facing_it(self, box_bearing):
        b = _one(_feature("retail", _box(*SHOP_BOX, bearing=box_bearing), 1, shop="clothes"),
                 [_road_at(box_bearing + 180.0)])
        assert b["enfusion_prefab"] == CLOTHES and b["prefab_category"] == "Building_Shop"
        face_buildings_to_roads([b], {"features": [_road_at(box_bearing + 180.0)]})
        assert _front_miss(b) < B.SHOP_HOUSE_FRONT_MAX_MISS_DEG

    @pytest.mark.parametrize("box_bearing", [0.0, 31.0, 122.0])
    def test_long_side_to_the_road_keeps_the_old_rule(self, box_bearing):
        road = [_road_at(box_bearing + 90.0)]
        b = _one(_feature("retail", _box(*SHOP_BOX, bearing=box_bearing), 1, shop="clothes"), road)
        plain = _one(_feature("retail", _box(*SHOP_BOX, bearing=box_bearing), 1), road)
        assert b["enfusion_prefab"] not in SHOP_HOUSES
        assert b["enfusion_prefab"] == plain["enfusion_prefab"]
        assert b["prefab_category"] == plain["prefab_category"]
        assert "shop_group" not in b

    def test_the_limit_in_the_extractor(self):
        """44 degrees off the gable: a shop house; 50: the old rule."""
        out, _ = _run([_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="bakery")],
                      [_road_at(44.0)])
        assert [b["enfusion_prefab"] for b in out] == [FOOD]
        out, _ = _run([_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="bakery")],
                      [_road_at(50.0)])
        assert len(out) == 1 and out[0]["enfusion_prefab"] not in SHOP_HOUSES

    def test_no_road_keeps_the_old_rule(self):
        b = _one(_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="clothes"), [])
        plain = _one(_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1), [])
        assert b["enfusion_prefab"] == plain["enfusion_prefab"] not in SHOP_HOUSES

    def test_without_the_road_pass_there_is_no_shop_house(self):
        """No road bearing on the outline (the pass did not run) is no road:
        never the shop house by default."""
        (b,) = _extract(_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="clothes"),
                        gable_road=False)
        assert b["enfusion_prefab"] not in SHOP_HOUSES

    def test_a_node_named_house_stays_a_house(self):
        road = [_road_at(90.0)]
        named = _one(_feature("house", _box(*SHOP_BOX, bearing=0.0), 1,
                              shop_group="food", shop_from_node=True), road)
        plain = _one(_feature("house", _box(*SHOP_BOX, bearing=0.0), 1), road)
        assert named["enfusion_prefab"] == plain["enfusion_prefab"]
        assert named["prefab_category"] == plain["prefab_category"] == "Building_House"
        gable = _one(_feature("house", _box(*SHOP_BOX, bearing=0.0), 1,
                              shop_group="food", shop_from_node=True), [_road_at(0.0)])
        assert gable["enfusion_prefab"] == FOOD

    @pytest.mark.parametrize("tags,box", [
        ({"amenity": "pub"}, (16.5, 13.8)),
        ({"amenity": "pub"}, (17.9, 17.0)),
        ({"amenity": "restaurant"}, (17.9, 17.0)),
        ({"tourism": "hotel"}, (33.1, 18.9)),
        ({"shop": "kiosk"}, (5.0, 4.1)),
        ({"amenity": "fast_food"}, (5.0, 4.1)),
    ])
    def test_the_other_fronts_do_not_care_where_the_road_is(self, tags, box):
        got = set()
        for road in (0.0, 90.0, None):
            b = _one(_feature("retail", _box(*box, bearing=0.0), 1, **tags),
                     [] if road is None else [_road_at(road)])
            got.add((b["prefab_category"], b["enfusion_prefab"]))
        assert len(got) == 1
        assert got.pop()[0] in ("Building_Pub", "Building_Restaurant", "Building_Hotel",
                                "Building_Kiosk")

    def test_the_fallbacks_are_counted(self):
        from services.feature_extractor import extract_building_features
        feats = [_feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="clothes"),
                 _feature("retail", _box(*SHOP_BOX, bearing=0.0, x0=40), 2, shop="shoes"),
                 _feature("retail", _box(*SHOP_BOX, bearing=0.0, x0=500), 3, shop="bakery")]
        data = {"buildings": {"features": feats},
                "roads": {"features": [_road(-20, -60, -20, 60)]}}  # off the long side of 1 and 2
        mark_shop_house_roads(data)
        stats = extract_building_features(data["buildings"], "SE")["stats"]
        assert stats["shop_house_fallbacks"] == {"no_road": 1, "long_side_to_road": 2}
        plain = extract_building_features(
            {"features": [_feature("house", _box(*SHOP_BOX), 1)]}, "SE")["stats"]
        assert "shop_house_fallbacks" not in plain


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------

class TestStep:
    def _osm(self, road):
        return {
            "buildings": {"type": "FeatureCollection", "features": [
                _feature("retail", _box(*SHOP_BOX, bearing=0.0), 1, shop="clothes"),
                _feature("retail", _box(*SHOP_BOX, bearing=0.0, x0=60), 2, shop="shoes"),
            ]},
            "roads": {"type": "FeatureCollection", "features": [road]},
            "shops": {"type": "FeatureCollection", "features": []},
        }

    def test_the_step_feeds_the_road_to_the_choice(self):
        from services.map_generator import step_extract_buildings

        # East-west road north of both: off their gables.
        result = step_extract_buildings(copy.deepcopy(self._osm(_road(-100, 30, 200, 30))), "SE")
        got = {b["osm_id"]: b for b in result["buildings"]}
        assert set(got) == {1, 2}
        assert got[1]["enfusion_prefab"] == CLOTHES
        for b in got.values():
            assert _front_miss(b) < B.SHOP_HOUSE_FRONT_MAX_MISS_DEG    # turned by #542
        shops = result["stats"]["shops"]
        assert shops["shop_house_roads"] == {"candidates": 2, "with_road": 2}
        assert "shop_house_fallbacks" not in shops

    def test_the_step_gives_up_a_shop_house_off_its_long_side(self):
        from services.map_generator import step_extract_buildings

        # North-south road east of both: off their long sides.
        result = step_extract_buildings(copy.deepcopy(self._osm(_road(100, -100, 100, 100))), "SE")
        got = {b["osm_id"]: b for b in result["buildings"]}
        assert set(got) == {1, 2}
        assert not any(b["enfusion_prefab"] in SHOP_HOUSES for b in got.values())
        assert result["stats"]["shops"]["shop_house_fallbacks"] == {
            "no_road": 0, "long_side_to_road": 2}


def test_snack_booth_constant_is_the_578_one():
    """Guards the import above: the booth is still the #578 snack booth."""
    assert SNACK_BOOTH == B.SHOP_BOOTH_FOR_GROUP["snack"]
    assert (LAT0, LON0) == (57.64, 18.30) and M_LAT > 0 and M_LON > 0
