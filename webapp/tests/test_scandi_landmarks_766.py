"""#766: the landmarks and street objects of Arma Scandinavian Objects, its
petrol stations, playground and boathouses. A map without the pack is as it
was."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, box

from config import scandi_landmarks as SL, scandi_objects as SO
from config.landmarks import BUS_SHEDS, BUS_SIGN
from config.scandi_objects import SCANDI_PACK_KEY as SCANDI
from services import osm_service
from services.fuel_stations import resolve_fuel_stations
from services.landmarks import (
    LandmarkSpot, StopRoad, footprint, landmark_entities, place_by_roads,
)
from services.playgrounds import plan_playground
from services.street_objects import town_test, use_pack
from tests.test_object_pack_scandi import (
    BOTH, LAT0, LON0, M_LAT, M_LON, SFP, _feature, _one, _road,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "object_pack_scandi_objects.json")
                     .read_text(encoding="utf-8"))["objects"]
ROAD = StopRoad(LineString([(0.0, 500.0), (1000.0, 500.0)]), 3.0, "secondary")
SHED = next(iter(BUS_SHEDS))


class _Slope:
    """Ground that rises ``per_m`` metres a metre to the north."""

    def __init__(self, per_m):
        self.per_m = per_m

    def at(self, xs, zs):
        import numpy as np

        return np.asarray(zs, dtype=float) * self.per_m


def _spot(kind, x, z, osm_id=1, prefab="", **more):
    return LandmarkSpot(kind=kind, prefab=prefab or SL.STREET_OBJECTS[kind][0], osm_id=osm_id,
                        osm_type="node", x=x, z=z, yaw=0.0, **more)


def _place(*spots, roads=(ROAD,), ground=(), heights=None, town=True, country="SE"):
    stats: dict = {}
    spots = use_pack(list(spots), lambda x, z: town, country)
    return place_by_roads(spots, list(roads), list(ground), heights, stats), stats


# --- the measured rows ----------------------------------------------------------

def test_the_catalogue_is_the_fixtures():
    assert {p.path for p in SL.SCANDI_LANDMARKS.values()} == set(FIXTURE)
    named = {n for group in SL.STREET_OBJECTS.values() for n in group}
    named |= {SL.SHELTER_TOWN, SL.SHELTER_COUNTRY, SL.STOP_SIGN, SL.WATER_TOWER_WIDE,
              SL.WATER_TOWER_BRICK, SL.NOTICE_BOARD_COUNTRY, SL.FLAGPOLE_BARE, SL.FUEL_PUMP}
    assert named == set(SL.SCANDI_LANDMARKS)


@pytest.mark.parametrize("name", sorted(SL.SCANDI_LANDMARKS))
def test_a_row_matches_its_measurement(name):
    p = SL.SCANDI_LANDMARKS[name]
    m = FIXTURE[p.path]
    assert (p.guid, p.cls, p.relative_y) == (m["guid"], m["class"], m["relative_y"])
    assert p.path.endswith(f"/{name}.et")
    for axis, size, centre in ((0, p.size_x, p.centre_x), (2, p.size_z, p.centre_z)):
        assert size == pytest.approx(m["maxs"][axis] - m["mins"][axis], abs=0.002)
        assert centre == pytest.approx((m["maxs"][axis] + m["mins"][axis]) / 2, abs=0.002)
    assert p.height == pytest.approx(m["maxs"][1], abs=0.002)


# --- what is fetched ------------------------------------------------------------

@pytest.mark.parametrize("elem_type, tags, kind", [
    ("node", {"amenity": "fuel"}, "fuel"), ("way", {"amenity": "fuel"}, "fuel"),
    ("node", {"amenity": "recycling", "recycling_type": "container"}, "recycling"),
    ("node", {"amenity": "recycling", "recycling_type": "centre"}, None),
    ("node", {"amenity": "recycling"}, None),
    ("node", {"amenity": "post_box"}, "post_box"), ("way", {"amenity": "post_box"}, None),
    ("node", {"tourism": "information", "information": "board"}, "notice_board"),
    ("node", {"tourism": "information", "information": "map"}, None),
    ("node", {"leisure": "playground"}, "playground_point"),
    ("way", {"leisure": "playground"}, None),
    ("node", {"man_made": "flagpole"}, "flagpole"), ("node", {}, None),
])
def test_what_an_element_is(elem_type, tags, kind):
    assert osm_service.street_object_kind(elem_type, tags) == kind


def _overpass(monkeypatch, result):
    asked = []

    async def run(query, job=None, endpoints=None, query_type=""):
        asked.append(query)
        return result

    monkeypatch.setattr(osm_service, "_run_overpass_query", run)
    return asked


BBOX = {"west": 17.6, "south": 59.8, "east": 17.7, "north": 59.9}


def test_the_objects_join_the_landmarks_with_the_pack_only(monkeypatch):
    from config.object_packs import SCANDI_OBJECTS, SFP_OBJECTS
    from services.map_generator import step_street_objects

    square = [{"lon": LON0 + dx, "lat": LAT0 + dy}
              for dx, dy in ((0, 0), (0.0004, 0), (0.0004, 0.0002), (0, 0.0002), (0, 0))]
    asked = _overpass(monkeypatch, {"elements": [
        {"type": "node", "id": 1, "lon": LON0, "lat": LAT0, "tags": {"amenity": "telephone"}},
        {"type": "way", "id": 2, "geometry": square, "tags": {"amenity": "fuel", "name": "Mack"}},
    ]})
    tower = {"type": "Feature", "properties": {"kind": "tower"}, "geometry": None}
    data = {"landmarks": {"type": "FeatureCollection", "features": [tower]}}
    for packs in ((), (SFP_OBJECTS,)):
        assert asyncio.run(step_street_objects(data, BBOX, packs)) is None
    assert asked == [] and data["landmarks"]["features"] == [tower]

    counts = asyncio.run(step_street_objects(data, BBOX, (SCANDI_OBJECTS, SFP_OBJECTS)))
    assert counts["found"] == {"telephone": 1, "fuel": 1}
    first, phone, fuel = data["landmarks"]["features"]
    assert first is tower and phone["properties"]["street_object"] == "telephone"
    assert fuel["properties"]["name"] == "Mack"
    assert fuel["geometry"]["coordinates"] == pytest.approx([LON0 + 0.0002, LAT0 + 0.0001])


def test_a_failed_fetch_costs_only_the_objects(monkeypatch):
    from config.object_packs import SCANDI_OBJECTS
    from services.map_generator import step_street_objects

    _overpass(monkeypatch, None)
    data = {"landmarks": None}
    assert asyncio.run(step_street_objects(data, BBOX, (SCANDI_OBJECTS,))) is None

    async def broken(*a, **k):
        raise RuntimeError("no mirror")

    monkeypatch.setattr(osm_service, "_run_overpass_query", broken)
    assert asyncio.run(step_street_objects(data, BBOX, (SCANDI_OBJECTS,))) is None
    assert data == {"landmarks": None}


# --- in place of the base game's ---------------------------------------------------

def test_a_stop_gets_the_packs_shelter_and_sign():
    stop = _spot("bus_stop", 300.0, 506.0, prefab=SHED, shelter=True)
    for town, shelter in ((True, SL.SHELTER_TOWN), (False, SL.SHELTER_COUNTRY)):
        placed, _ = _place(stop, town=town)
        assert [s.prefab for s in placed] == [shelter, SL.STOP_SIGN]
        for s in placed:                                  # both fronts to the road, south
            assert s.yaw % 360 == pytest.approx(180.0)
            assert footprint(s).distance(ROAD.line) >= ROAD.half


def test_the_swedish_stop_sign_is_for_sweden():
    stop = _spot("bus_stop", 300.0, 506.0, prefab=BUS_SIGN)
    assert [s.prefab for s in _place(stop)[0]] == [SL.STOP_SIGN]
    assert [s.prefab for s in _place(stop, country="NO")[0]] == [BUS_SIGN]
    shelter = replace(stop, prefab=SHED, shelter=True)
    assert [s.prefab for s in _place(shelter, country="NO")[0]] == [SL.SHELTER_TOWN, BUS_SIGN]


@pytest.mark.parametrize("diameter, osm_id, expected", [
    (22.0, 1, SL.WATER_TOWER_WIDE), (9.0, 2, SL.WATER_TOWER_BRICK),
    (None, 2, SL.WATER_TOWER_WIDE), (None, 3, SL.WATER_TOWER_BRICK)])
def test_which_water_tower(diameter, osm_id, expected):
    base = "WaterTower_USSR_02_tall"
    spot = _spot("water_tower", 500.0, 700.0, osm_id, prefab=base, diameter_m=diameter)
    assert [s.prefab for s in _place(spot)[0]] == [expected]


def test_a_water_tower_gives_way_to_a_smaller_one_and_to_the_base_games():
    base = "WaterTower_USSR_02_tall"
    spot = _spot("water_tower", 500.0, 700.0, prefab=base, diameter_m=22.0)
    wall = box(508.0, 680.0, 520.0, 720.0)           # in the bowl's reach only
    assert [s.prefab for s in _place(spot, ground=[wall])[0]] == [SL.WATER_TOWER_BRICK]
    assert [s.prefab for s in _place(spot, heights=_Slope(0.1))[0]] == [base]
    short = replace(spot, prefab="WaterTower_USSR_02_short")
    assert [s.prefab for s in _place(short)[0]] == ["WaterTower_USSR_02_short"]


# --- street objects -----------------------------------------------------------------

@pytest.mark.parametrize("kind", [
    "recycling", "playground_point", "post_box", "telephone", "notice_board", "flagpole"])
def test_an_object_faces_its_road_and_stays_off_it(kind):
    for z, towards in ((520.0, 180.0), (480.0, 0.0)):
        (placed,), left = _place(_spot(kind, 300.0, z))
        assert left == {} or not any(left.values())
        front = placed.yaw + SL.STREET_FRONT_DEG.get(kind, 0.0)
        assert math.cos(math.radians(front - towards)) == pytest.approx(1.0, abs=1e-6)
        assert footprint(placed).centroid.distance(Point(300.0, z)) < 0.01


def test_a_point_on_the_road_moves_to_its_side_and_never_across():
    for z in (500.0, 501.0, 499.0):
        (placed,), _ = _place(_spot("post_box", 300.0, z))
        assert footprint(placed).distance(ROAD.line) >= ROAD.half
        if z != 500.0:
            assert (placed.z > 500.0) == (z > 500.0)


def test_an_object_in_a_wall_steps_out_or_is_left_out():
    wall = box(290.0, 508.0, 310.0, 512.0)
    (placed,), _ = _place(_spot("post_box", 300.0, 508.5), ground=[wall])
    assert not footprint(placed).intersects(wall)
    placed, stats = _place(_spot("post_box", 300.0, 520.0), ground=[box(200, 505, 400, 600)])
    assert placed == [] and any(k.startswith("post_box_") for k in str(stats).replace("'", " ").split())


def test_a_recycling_station_wants_level_ground_a_post_box_does_not():
    placed, _ = _place(_spot("recycling", 300.0, 520.0), _spot("post_box", 500.0, 520.0),
                       heights=_Slope(0.2))
    assert [s.kind for s in placed] == ["post_box"]


def test_two_objects_of_one_point_do_not_stand_in_each_other():
    placed, _ = _place(*(_spot(k, 300.0, 520.0) for k in ("post_box", "telephone", "recycling")))
    assert len(placed) >= 2 and placed[0].kind == "recycling"
    for i, a in enumerate(placed):
        for b in placed[i + 1:]:
            assert not footprint(a).intersects(footprint(b))


def test_town_country_and_nation_choose_the_prefab():
    def one(kind, osm_id=2, **where):
        return [s.prefab for s in _place(_spot(kind, 300.0, 520.0, osm_id), **where)[0]]

    assert one("notice_board") == ["SO_Anslagstavla_Tatort_01"]
    assert one("notice_board", town=False) == [SL.NOTICE_BOARD_COUNTRY]
    assert one("flagpole") == ["SO_Flaggstang_Flagga"]
    assert one("flagpole", 3) == ["SO_Flaggstang_Vimpel"]
    assert one("flagpole", country="DK") == [SL.FLAGPOLE_BARE]
    assert one("post_box") == ["SO_Postlada_Gul"] and one("post_box", country="NO") == []


def test_what_is_built_up():
    town = town_test([(10.0 * i, 0.0) for i in range(SL.TOWN_MIN_BUILDINGS)])
    assert town(50.0, 0.0) and not town(1000.0, 0.0)
    assert not town_test([])(0.0, 0.0)


def test_an_altitude_is_within_the_foundation_of_all_the_ground_under_it():
    (board,), _ = _place(_spot("notice_board", 300.0, 520.0), town=False)
    row = SL.landmark_row(board.prefab)
    for slope in (0.0, 0.05, 0.2, 1.0):
        (entity,) = landmark_entities([board], _Slope(slope))
        y = entity["coords"][1]
        zs = [z for _, z in footprint(board).exterior.coords]
        low, high = min(zs) * slope, max(zs) * slope
        assert low - 1e-3 <= y <= min(high, low + SL.STAND_IN_M) + 1e-3
        assert y + FIXTURE[row.path]["mins"][1] < low


# --- petrol stations ------------------------------------------------------------------

def _fuel(outline=None, osm_id=7):
    props = {"osm_id": osm_id, "osm_type": "way" if outline else "node", "name": "Mack",
             "street_object": "fuel", "kind": "fuel"}
    if outline:
        e, n = outline[0] / 2, outline[1] / 2
        props["outline"] = [[LON0 + x * M_LON, LAT0 + y * M_LAT]
                            for x, y in ((-e, -n), (e, -n), (e, n), (-e, n), (-e, -n))]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Point", "coordinates": [LON0, LAT0]}}


def _kinds(points):
    return sorted(p["properties"]["street_object"] for p in points)


@pytest.mark.parametrize("outline", [None, (60.0, 50.0)])
def test_a_mapped_station_is_canopy_shop_and_sign(outline):
    roof = _feature("roof", 16, 9, bearing=90, osm_id=2)
    shop = _feature("retail", 18, 10, bearing=90, north=20, osm_id=3)
    points, stats = resolve_fuel_stations([_fuel(outline)], [roof, shop], BOTH)
    assert _kinds(points) == ["fuel_canopy", "fuel_sign"]
    assert (stats["canopies"], stats["shops"], stats["whole"]) == (1, 1, 0)
    canopy = next(p for p in points if p["properties"]["street_object"] == "fuel_canopy")
    assert canopy["properties"]["axis_deg"] == pytest.approx(90.0, abs=0.1)
    assert shop["properties"]["fuel_shop"] is True and "fuel_shop" not in roof["properties"]


def test_the_shop_is_the_packs_and_a_plain_shop_is_not():
    size = SO.ROWS[SO.FUEL_SHOP][1]
    along, across = max(size), min(size)
    assert _one("retail", along, across, shop_group="fuel") == SO.FUEL_SHOP
    assert _one("retail", along, across, shop_group="fuel", pack=SFP) != SO.FUEL_SHOP
    assert _one("retail", along, across) != SO.FUEL_SHOP

    from services.shops import building_shop_group
    assert building_shop_group({"fuel_shop": True, "building_type": "retail"}) == "fuel"


def test_a_station_without_buildings_is_whole_and_mapped_once():
    points, stats = resolve_fuel_stations(
        [_fuel(osm_id=8), _fuel((60.0, 50.0))], [_feature("house", 13, 7, east=200)], BOTH)
    assert _kinds(points) == ["fuel"] and stats["stations"] == 1
    assert points[0]["properties"]["osm_id"] == 7


def test_a_neighbours_house_and_roof_are_no_part_of_a_point_station():
    house = _feature("house", 13, 7, north=30, osm_id=2)
    roof = _feature("roof", 5, 3, north=10, osm_id=3)             # too small for a canopy
    points, _ = resolve_fuel_stations([_fuel()], [house, roof], BOTH)
    assert _kinds(points) == ["fuel"] and "fuel_shop" not in house["properties"]


def test_the_whole_station_has_its_forecourt_to_the_street():
    (placed,), _ = _place(_spot("fuel", 300.0, 530.0))
    assert (placed.yaw + SL.STREET_FRONT_DEG["fuel"]) % 360 == pytest.approx(180.0)
    assert footprint(placed).distance(ROAD.line) >= ROAD.half
    placed, _ = _place(_spot("fuel", 300.0, 530.0), ground=[box(290, 520, 310, 540)])
    assert placed == []


def test_a_canopy_stands_over_its_forecourt_road_with_pumps_beside_it():
    service = StopRoad(LineString([(260.0, 540.0), (340.0, 540.0)]), 2.5, "service")
    across = replace(service, line=LineString([(300.0, 500.0), (300.0, 580.0)]))
    canopy = _spot("fuel_canopy", 300.0, 540.0, axis_deg=90.0)
    placed, _ = _place(canopy, roads=(ROAD, across))
    assert [s.prefab for s in placed] == ["SO_Bensinstation_Skarmtak"] + [SL.FUEL_PUMP] * 2
    assert sorted(round(s.x) for s in placed) == [296, 300, 304]
    # The road runs where the pumps would stand: the canopy alone.
    placed, _ = _place(canopy, roads=(ROAD, service))
    assert [s.prefab for s in placed] == ["SO_Bensinstation_Skarmtak"]
    # A street is no forecourt.
    assert _place(canopy, roads=(ROAD, replace(service, highway="residential")))[0] == []


def test_the_price_sign_is_at_the_street_and_reads_along_it():
    (sign,), _ = _place(_spot("fuel_sign", 300.0, 530.0))
    assert footprint(sign).distance(ROAD.line) == pytest.approx(
        ROAD.half + SL.FUEL_SIGN_EDGE_GAP_M, abs=0.05)
    assert sign.yaw % 180 == pytest.approx(90.0)
    placed, _ = _place(_spot("fuel_sign", 300.0, 700.0))
    assert placed == []


# --- playgrounds ----------------------------------------------------------------------

def test_a_playground_with_room_is_the_packs_whole_one():
    whole = SL.PACK_PLAYGROUND[SCANDI]
    area = box(0, 0, 30, 18)
    plan = plan_playground("playground 1", area, whole=whole)
    assert [o.prefab for o in plan.objects] == [whole]
    assert area.contains(plan.objects[0].footprint())
    for kwargs, where in (({"level": lambda obj: False}, area), ({}, box(0, 0, 12, 9))):
        pieces = plan_playground("playground 1", where, whole=whole, **kwargs).objects
        assert whole not in [o.prefab for o in pieces]
        without = plan_playground("playground 1", where).objects
        assert [(o.prefab, o.x, o.z, o.yaw) for o in pieces] == [
            (o.prefab, o.x, o.z, o.yaw) for o in without]


# --- boathouses, the station ------------------------------------------------------------

def _area(east):
    ring = [[LON0 + e * M_LON, LAT0 + n * M_LAT]
            for e, n in ((east, -100), (east + 80, -100), (east + 80, 100), (east, 100), (east, -100))]
    return {"features": [{"type": "Feature", "properties": {},
                          "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


def _front(*args, roads=None, water=None, railways=None, **kwargs):
    from config.buildings import BUILDING_PREFAB_ENTRANCE
    from services.building_fronts import face_buildings_to_roads
    from tests.test_object_pack_scandi import _extract

    placed = _extract(_feature(*args, **kwargs))["buildings"]
    face_buildings_to_roads(placed, roads, water, railways)
    (building,) = placed
    return (building["rotation_deg"]
            + BUILDING_PREFAB_ENTRANCE[building["enfusion_prefab"]][0]) % 360


def test_a_boathouse_is_the_packs_in_its_four_colours_without_the_pack_a_shed():
    colours = {SO.BOATHOUSE_RED, SO.BOATHOUSE_YELLOW, SO.BOATHOUSE_GREY, SO.BOATHOUSE_WHITE}
    assert {_one("boathouse", 10.2, 5.7, osm_id=i) for i in range(1, 40)} == colours
    assert _one("boathouse", 10.2, 5.7, pack=SFP) not in colours


def test_a_boathouse_turns_its_front_to_the_water_not_the_road():
    for water, expected in ((20, 90.0), (-100, 270.0)):
        assert _front("boathouse", 10.2, 5.7, bearing=90, roads=_road(-30 if water > 0 else 30),
                      water=_area(water)) == pytest.approx(expected, abs=1.0)
    # No water near: the road, as any other building.
    assert _front("boathouse", 10.2, 5.7, bearing=90, roads=_road(-30),
                  water=_area(500)) == pytest.approx(270.0, abs=1.0)


def test_a_station_turns_its_street_front_from_the_track():
    track = _road(30)
    track["features"][0]["properties"] = {"railway": "rail"}
    assert _front("train_station", 40, 16, roads=_road(60), railways=track
                  ) == pytest.approx(270.0, abs=1.0)
    assert _front("train_station", 40, 16, roads=_road(60)) == pytest.approx(90.0, abs=1.0)


# --- the project ------------------------------------------------------------------------

def test_a_map_that_uses_only_objects_depends_on_the_pack():
    from tests.test_object_pack_sfp import _generator

    gen = _generator([])
    assert gen.object_pack_dependencies() == []
    gen._pack_object_usage = {"landmarks": 3, "sites": 1}
    (dep,) = gen.object_pack_dependencies()
    assert dep["key"] == SCANDI and dep["objects"] == 4 and dep["buildings"] == 0
