"""#843: a prefab larger than the house it stands for keeps off the roads.

The case: a 24.4 x 19.8 m shop on a 12 x 10 m outline beside a 5 m street in
Mariefred closed the street, since only the centre point was tested."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import shapely

from config import houses_off_roads as rules
from config.buildings import BUILDING_PREFAB_FOOTPRINT_M, prefab_footprint_m2
from services.building_overlap import placed_box
from services.building_pads import base_fallback, building_ground_masks, place_building
from services.coordinate_transformer import CoordinateTransformer
from services.feature_extractor import extract_building_features
from services.houses_off_roads import built_roads, clear_roads_of_houses, clear_roads_of_houses_step
from services.road_processor import build_network

LAT0, LON0 = 59.25, 17.21
M_LAT, M_LON = 110540.0, 111320.0 * math.cos(math.radians(LAT0))
STREET_Y = 300.0


@pytest.fixture(scope="module")
def tr():
    t = CoordinateTransformer(
        bbox={"south": LAT0, "north": LAT0 + 0.0095, "west": LON0, "east": LON0 + 0.019},
        crs="EPSG:3006")
    t.set_terrain_size((1024.0, 1024.0))
    return t


def _ll(x, y):
    return [LON0 + x / M_LON, LAT0 + y / M_LAT]


def _outline(x, y, w, d):
    """An outline w along the street (east) and d across it, centred on x, y."""
    return [_ll(x + a * w / 2, y + b * d / 2) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]


def _houses(*specs, pack=None):
    features = [{
        "type": "Feature", "geometry": {"type": "Polygon", "coordinates": [_outline(x, y, w, d)]},
        "properties": {"osm_id": n + 1, "building_type": kind, "height": 0, "name": ""},
    } for n, (kind, x, y, w, d) in enumerate(specs)]
    return extract_building_features({"features": features}, "SE", object_pack=pack)["buildings"]


def _way(points, highway="residential", osm_id=1, **tags):
    return {"type": "Feature", "properties": {"highway": highway, "osm_id": osm_id, "width": "5", **tags},
            "geometry": {"type": "LineString", "coordinates": [_ll(*p) for p in points]}}


def _roads(*ways):
    return build_network({"features": list(ways)}, None, "SE")


def _street(highway="residential", **tags):
    return _way([(100, STREET_Y), (500, STREET_Y)], highway, **tags)


def _reach(building, roads, tr):
    """How far (m) the house's own box reaches past the edge of each road."""
    box = shapely.Polygon(place_building(building, tr).corners())
    return max(r.reach + rules.EDGE_TOLERANCE_M - box.distance(r.line) for r in built_roads(roads, tr))


def _at(building, tr):
    return np.asarray(tr.wgs84_to_local(*building["center"]))


# A shop 9 m from the street's middle: its box reaches 9.9 m or 12.2 m.
SHOP = ("retail", 300, STREET_Y + 9.0, 22, 12)


def test_the_case_a_shops_box_reaches_over_the_street(tr):
    shop, = _houses(SHOP)
    assert shop["enfusion_prefab"].endswith("ShopModern_E_01.et")
    assert _reach(shop, _roads(_street()), tr) == 2.5       # over the middle of the street


def test_it_is_moved_straight_off_the_street_and_no_further(tr):
    houses, roads = _houses(SHOP), _roads(_street())
    before = _at(houses[0], tr)
    was = copy.deepcopy(houses[0])
    stats = clear_roads_of_houses(houses, roads, tr)
    moved = _at(houses[0], tr) - before
    assert _reach(houses[0], roads, tr) == pytest.approx(rules.EDGE_TOLERANCE_M, abs=0.05)
    assert 2.8 < np.hypot(*moved) < 3.4                 # its half depth of 9.9 m, and 2 m of street
    assert abs(moved[0]) < 0.4 < moved[1]
    assert (stats["moved"], stats["swapped"], stats["dropped"]) == (1, 0, 0)
    assert set(houses[0]) - set(was) == {"off_roads"}
    # Only where it stands has changed.
    assert {k for k in was if was[k] != houses[0][k]} == {"center"}


def test_the_ground_and_the_yard_follow_it(tr):
    from services.building_yards import building_box_ring

    houses, roads = _houses(SHOP), _roads(_street())
    clear_roads_of_houses(houses, roads, tr)
    under, _ = building_ground_masks(houses, tr, (513, 513), 2.0)
    row, _col = np.nonzero(under)
    street = tr.wgs84_to_local(*_ll(300, STREET_Y))[1]
    assert ((512 - row) * 2.0).min() >= street + 2.5 - rules.EDGE_TOLERANCE_M - 2.0
    ring = building_box_ring(place_building(houses[0], tr), houses[0]["enfusion_prefab"])
    assert min(p[1] for p in ring) >= street + 1.9


def test_a_house_clear_of_every_road_is_not_touched(tr):
    houses = _houses(("retail", 300, STREET_Y + 30, 22, 12), ("house", 350, STREET_Y - 30, 10, 9))
    was = copy.deepcopy(houses)
    assert clear_roads_of_houses(houses, _roads(_street()), tr) is None
    assert houses == was


def test_half_a_metre_onto_the_edge_is_left(tr):
    roads = _roads(_street())
    houses = _houses(("retail", 300, STREET_Y + 9.0, 22, 12))
    clear_roads_of_houses(houses, roads, tr)            # now 0.5 m onto it
    was = copy.deepcopy(houses)
    assert clear_roads_of_houses(houses, roads, tr) is None
    assert houses == was


@pytest.mark.parametrize("way", [
    _street(bridge="yes"), _street(tunnel="yes"),
    _way([(290, STREET_Y), (320, STREET_Y)], "service"),       # painted only (#420)
])
def test_ways_that_are_not_built_on_the_ground_do_not_count(tr, way):
    houses = _houses(SHOP)
    assert clear_roads_of_houses(houses, _roads(way), tr) is None


def test_a_road_through_the_mapped_house_is_an_archway(tr):
    houses = _houses(("retail", 300, STREET_Y + 2.0, 22, 12))
    was = copy.deepcopy(houses)
    assert clear_roads_of_houses(houses, _roads(_street()), tr) is None
    assert houses == was


def test_a_house_mapped_at_the_roads_edge_may_stand_as_near_as_it_is_mapped(tr):
    """Its outline is 1 m from the middle of a street built 5 m wide."""
    houses, roads = _houses(("retail", 300, STREET_Y + 7.0, 22, 12)), _roads(_street())
    clear_roads_of_houses(houses, roads, tr)
    assert _reach(houses[0], roads, tr) == pytest.approx(2.5 - 1.0, abs=0.06)


def test_the_move_keeps_clear_of_the_house_behind(tr):
    houses = _houses(SHOP, ("house", 300, STREET_Y + 27.0, 14, 11))
    roads = _roads(_street())
    was = copy.deepcopy(houses[1])
    clear_roads_of_houses(houses, roads, tr)
    a, b = (placed_box(h, tr) for h in houses)
    assert _reach(houses[0], roads, tr) <= rules.EDGE_TOLERANCE_M + 0.05
    assert a.intersection(b).area <= 0.021 * min(a.area, b.area)
    assert houses[1] == was


def _hemmed_in():
    """Streets on both sides of the shop, 20 m apart, and houses at its ends."""
    return _roads(_street(), _way([(100, STREET_Y + 20), (500, STREET_Y + 20)], osm_id=2))


def test_with_no_room_it_gets_a_smaller_model_with_its_long_side_along_the_outline(tr):
    houses, roads = _houses(("retail", 300, STREET_Y + 10.0, 22, 12)), _hemmed_in()
    stats = clear_roads_of_houses(houses, roads, tr)
    house, = houses
    assert (stats["swapped"], stats["dropped"]) == (1, 0)
    assert prefab_footprint_m2(house["enfusion_prefab"]) < 24.4 * 19.8
    assert _reach(house, roads, tr) <= rules.EDGE_TOLERANCE_M + 0.05
    box = np.asarray(place_building(house, tr).corners())
    sides = [box[1] - box[0], box[2] - box[1]]
    long_side = max(sides, key=lambda s: np.hypot(*s))
    assert abs(long_side[1]) < 0.05 * abs(long_side[0])


def test_its_own_kind_is_tried_before_a_neighbouring_one(tr):
    from services.houses_off_roads import _smaller

    flats, = _houses(("apartments", 300, 400, 26, 14), pack="scandi_objects")
    options = _smaller(flats, ("scandi_objects",), None, 1e9)
    kinds = [category for category, *_ in options]
    assert kinds == sorted(kinds, key=lambda k: k != flats["prefab_category"])
    least = rules.MIN_SWAP_SHARE * flats["footprint_bbox_m2"]
    assert options and all(prefab_footprint_m2(p) >= least for _, p, _ in options)


def test_on_a_car_road_with_nothing_that_fits_it_is_left_out(tr):
    lanes = [_way([(100, STREET_Y + d), (500, STREET_Y + d)], osm_id=9 + d) for d in (0, 11)]
    houses = _houses(("retail", 300, STREET_Y + 5.5, 22, 5), ("house", 300, STREET_Y + 60, 10, 9))
    stats = clear_roads_of_houses(houses, _roads(*lanes), tr)
    assert stats["dropped"] == 1 and [h["osm_id"] for h in houses] == [2]


def test_on_footways_it_is_kept_and_counted(tr):
    lanes = [_way([(100, STREET_Y + d), (500, STREET_Y + d)], "pedestrian", osm_id=9 + d) for d in (0, 11)]
    houses = _houses(("retail", 300, STREET_Y + 5.5, 22, 5))
    was = copy.deepcopy(houses)
    stats = clear_roads_of_houses(houses, _roads(*lanes), tr)
    assert (stats["kept_on_paths"], stats["dropped"]) == (1, 0)
    assert houses == was


def test_a_house_left_on_a_footway_is_the_older_rules_to_drop_as_before(tr):
    """A lane that is open without this step is not closed by it."""
    from services.building_roads import skip_buildings_on_roads

    lanes = _roads(_way([(100, STREET_Y), (500, STREET_Y)], "footway"))
    barn = dict(_houses(("farm_auxiliary", 300, STREET_Y + 6.5, 26, 10))[0], enfusion_prefab=(
        "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_short.et"),
        prefab_category="Building_Barn")
    assert skip_buildings_on_roads([dict(barn)], lanes, tr)["dropped"] == 1
    assert skip_buildings_on_roads([dict(barn, off_roads="moved")], lanes, tr)["dropped"] == 0


def test_a_row_of_houses_moves_as_one(tr):
    houses = _houses(("terrace", 300, STREET_Y + 9.0, 50, 9))
    assert len(houses) == 4 and {h["row_count"] for h in houses} == {4}
    roads = _roads(_way([(270, STREET_Y), (290, STREET_Y)], osm_id=5))    # by the first two only
    before = np.array([_at(h, tr) for h in houses])
    prefabs = [h["enfusion_prefab"] for h in houses]
    stats = clear_roads_of_houses(houses, roads, tr)
    moves = np.array([_at(h, tr) for h in houses]) - before
    assert stats["moved"] == 4 and np.hypot(*moves[0]) > 0.5
    assert np.abs(moves - moves[0]).max() < 0.01
    assert [h["enfusion_prefab"] for h in houses] == prefabs


def _spot(tr, x0, y0, x1, y1, **props):
    ring = [_ll(x0, y0), _ll(x1, y0), _ll(x1, y1), _ll(x0, y1), _ll(x0, y0)]
    return {"features": [{"type": "Feature", "properties": props,
                          "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


def test_it_is_not_moved_into_water_or_onto_a_rail_bed(tr):
    roads = _roads(_street())
    free = clear_roads_of_houses(_houses(SHOP), roads, tr)["changes"][0]
    assert free["how"] == "moved"
    pond = _spot(tr, 200, STREET_Y + 20, 400, STREET_Y + 60, water_type="pond")
    rail = {"features": [{"type": "Feature", "properties": {"railway": "rail", "rail_kind": "line"},
                          "geometry": {"type": "LineString", "coordinates": [
                              _ll(100, STREET_Y + 24), _ll(500, STREET_Y + 24)]}}]}
    for around in ({"water": pond}, {"railways": rail}):
        houses = _houses(SHOP)
        clear_roads_of_houses(houses, roads, tr, **around)
        house, = houses
        box = shapely.Polygon(place_building(house, tr).corners())
        assert _reach(house, roads, tr) <= rules.EDGE_TOLERANCE_M + 0.05
        north = tr.wgs84_to_local(*_ll(300, STREET_Y + (20 if "water" in around else 22)))[1]
        assert box.bounds[3] <= north + 0.35


PACK = "scandi_objects"


def test_the_base_games_stand_in_for_a_pack_house_keeps_off_the_road_too(tr):
    """A pack villa clear of the street whose stand-in on a steep plot is
    not: the stand-in is a smaller one, or the villa stays."""
    from services.houses_off_roads import _corners, _smaller  # noqa: F401

    found = 0
    for d in np.arange(6.0, 12.0, 0.25):
        for kind, w, dep in (("house", 16, 10), ("residential", 18, 11), ("apartments", 24, 13)):
            houses, roads = _houses((kind, 300, STREET_Y + d, w, dep), pack=PACK), _roads(_street())
            clear_roads_of_houses(houses, roads, tr)
            if not houses or "road_fallback" not in houses[0]:
                continue
            found += 1
            fallback = base_fallback(houses[0])
            assert fallback == (tuple(houses[0]["road_fallback"]) if houses[0]["road_fallback"] else None)
            if fallback:
                stand_in = dict(houses[0], enfusion_prefab=fallback[0], rotation_deg=fallback[1])
                limit = min(2.0, max(d - dep / 2, 0.0))
                line = built_roads(roads, tr)[0].line
                box = shapely.Polygon(place_building(stand_in, tr).corners())
                assert box.distance(line) >= limit - 0.05
    assert found


def test_a_house_waiting_to_come_back_may_not_come_back_onto_a_street(tr):
    on_street, clear = _houses(SHOP, ("retail", 300, STREET_Y + 60, 22, 12))
    evicted = [(on_street, {}), (clear, {})]
    clear_roads_of_houses(_houses(("house", 400, STREET_Y + 60, 10, 9)), _roads(_street()), tr,
                          evicted=evicted)
    assert [pair[0]["osm_id"] for pair in evicted] == [2]


def test_a_failure_leaves_the_houses_as_they_were(tr, monkeypatch):
    import services.houses_off_roads as module

    houses = _houses(SHOP)
    was = copy.deepcopy(houses)
    monkeypatch.setattr(module, "_safe_fallbacks", lambda town: 1 / 0)
    assert clear_roads_of_houses_step({"buildings": houses}, _roads(_street()), tr) is None
    assert houses == was


def test_every_neighbouring_kind_has_a_model():
    from config.buildings import KNOWN_BUILDING_PREFABS

    for kind, others in rules.NEIGHBOUR_KINDS.items():
        for name in (kind, *others):
            assert name in KNOWN_BUILDING_PREFABS or name in ("Building_Shop", "Building_Shed"), name
    assert BUILDING_PREFAB_FOOTPRINT_M


def test_a_moved_houses_stand_in_keeps_off_its_neighbour_too(tr):
    """A wooden house, 13.5 x 7.1 m, moved away from a street at its gable;
    its stand-in is 9.9 x 12.5 m and would then reach a shed beside it."""
    gable_street = _roads(_way([(293, 200), (293, 400)]))
    houses = _houses(("house", 300, 300, 8.8, 7.6), ("shed", 309.5, 304, 4, 3.2), pack=PACK)
    assert placed_box(houses[0], tr).intersection(placed_box(houses[1], tr)).area == 0
    assert clear_roads_of_houses(houses, gable_street, tr)["moved"] == 1
    a, b = (placed_box(h, tr) for h in houses)
    assert a.intersection(b).area <= 0.021 * min(a.area, b.area)


def test_the_layers_own_road_test_leaves_a_settled_house_be():
    """L12 drops a house by its centre, wider than the road is built."""
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from tests.test_enfusion_buildings_layer import (
        _asphalt_road, _building, _IdentityTransformer, _metadata_for_4km_terrain,
    )

    def written(**mark):
        generator = EnfusionProjectGenerator(
            map_name="T", metadata=_metadata_for_4km_terrain(),
            road_data={"roads": [_asphalt_road(0, 0.5, 1.0, 1.5, 1.0)]},
            transformer=_IdentityTransformer(), elevation_array=None,
            building_data={"buildings": [dict(_building(0, lon=1.0, lat=1.0), **mark)]})
        generator._reset_naming_state()
        return "| house" in generator._generate_buildings_layer()

    assert not written()
    assert all(written(off_roads=how) for how in ("moved", "swapped"))


def test_the_pipeline_runs_it_on_the_final_roads_and_before_the_ground():
    import inspect

    from services import map_generator

    source = inspect.getsource(map_generator)
    step = source.index("clear_roads_of_houses_step, building_features")
    assert source.index("paths_beside_streams_step") < step
    assert step < source.index("from services.heightmap_generator import ElevationTruncatedError", step - 1)
