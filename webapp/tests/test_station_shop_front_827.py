"""#827: a petrol station's shop turns its entrance to its canopy, else to the
road its price sign stands at, and not to a track that happens to be nearer.
Every other house keeps the #542 rule."""

from __future__ import annotations

import pytest

from config import scandi_objects as SO
from config.buildings import BUILDING_PREFAB_ENTRANCE
from services.building_fronts import face_buildings_to_roads
from services.fuel_stations import resolve_fuel_stations
from tests.test_scandi_landmarks_766 import BOTH, LAT0, LON0, M_LAT, M_LON, _feature, _fuel


def _at(east, north):
    return [LON0 + east * M_LON, LAT0 + north * M_LAT]


def _road(north, highway, **props):
    return {"type": "Feature", "properties": {"highway": highway, **props},
            "geometry": {"type": "LineString", "coordinates": [_at(-80, north), _at(80, north)]}}


# The shop stands at 0, 0 with its long side along east; a track 13 m north of
# it, the street 21 m south.
TRACK, STREET = _road(13.0, "track"), _road(-21.0, "secondary")


def _faces(yaw, prefab=SO.FUEL_SHOP):
    bearing = (yaw + BUILDING_PREFAB_ENTRANCE[prefab][0]) % 360.0
    return "north" if min(bearing, 360.0 - bearing) < 90.0 else "south"


def _turned(roads, roofs=(), prefab=SO.FUEL_SHOP, yaw=0.0, shop_id="lm1", station=True):
    shop = _feature("commercial", 16, 14, bearing=90, osm_id=shop_id)
    points = resolve_fuel_stations([_fuel((60.0, 60.0))], [shop, *roofs], BOTH)[0] if station else []
    house = {"enfusion_prefab": prefab, "center": _at(0, 0), "rotation_deg": yaw, "osm_id": shop_id}
    face_buildings_to_roads([house], {"features": list(roads)}, None, None, {"features": points})
    return house


@pytest.mark.parametrize("yaw", [0.0, 180.0])
def test_the_shop_faces_the_street_of_its_sign_not_the_nearer_track(yaw):
    house = _turned([TRACK, STREET], yaw=yaw)
    assert _faces(house["rotation_deg"]) == "south"
    assert house["rotation_deg"] in (0.0, 180.0)            # half a turn at most: the same outline
    assert _faces(_turned([TRACK, STREET], yaw=yaw, station=False)["rotation_deg"]) == "north"


@pytest.mark.parametrize("north, faces", [(16.0, "north"), (-16.0, "south")])
def test_it_faces_its_canopy_before_any_road(north, faces):
    roof = _feature("roof", 16, 9, bearing=90, north=north, osm_id=2)
    near = _road(-10.0 if north > 0 else 10.0, "secondary")
    assert _faces(_turned([near], [roof])["rotation_deg"]) == faces


def test_a_canopy_straight_beside_it_leaves_it_to_the_signs_street():
    roof = _feature("roof", 9, 16, bearing=0, east=20, osm_id=2)
    assert _faces(_turned([TRACK, STREET], [roof])["rotation_deg"]) == "south"


@pytest.mark.parametrize("street", [
    _road(-21.0, "service"), _road(-21.0, "secondary", bridge="yes"), _road(-70.0, "secondary")])
def test_without_a_street_at_the_sign_the_nearest_road_decides(street):
    assert _faces(_turned([TRACK, street])["rotation_deg"]) == "north"


def test_other_houses_and_other_stations_shops_keep_the_nearest_road():
    house = _turned([TRACK, STREET], prefab=SO.VILLA_BRICK)
    assert _faces(house["rotation_deg"], SO.VILLA_BRICK) == "north"
    points = resolve_fuel_stations(
        [_fuel((60.0, 60.0))], [_feature("commercial", 16, 14, bearing=90, osm_id="lm1")], BOTH)[0]
    other = {"enfusion_prefab": SO.FUEL_SHOP, "center": _at(0, 0), "rotation_deg": 0.0, "osm_id": "lm2"}
    face_buildings_to_roads([other], {"features": [TRACK, STREET]}, None, None, {"features": points})
    assert _faces(other["rotation_deg"]) == "north"
