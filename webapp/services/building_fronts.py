"""
Houses face their road (issue #542).

The extractor lays a prefab's long axis along its OSM outline
(``config.buildings.building_yaw_deg``), which leaves two yaws half a turn
apart that fit the outline equally well, and it took whichever came out of
the arithmetic. For a house with a measured entrance
(``config.buildings.BUILDING_PREFAB_ENTRANCE``) that put the door and its
steps towards the back garden about half the time.

Here each such house gets the bearing to its access road, the nearest point
of the nearest road a car can use, and of its two yaws the one that turns
the entrance that way (``building_front_yaw``). The road is looked for from
the box centre, the way the garden gate is (#466), so the gate and the door
end up on the same side. The box does not move: a half turn about the box
centre keeps it where it was, so the overlap pass, the pads and the clear
ground are unchanged.

A petrol station's shop faces its canopy, else the road its price sign
stands at, and only then the nearest one (``_station_bearings``, #827).

A shop house has its front on a gable, which no half turn moves to a long
side, so its road is found earlier, on the outline, before the prefab is
chosen (``mark_shop_house_roads``, issue #588), by the same rule
(``road_bearings``).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)

# Ways a house is not reached from by car: a door on a footpath is a back
# door. Everything else in the roads category counts, driveways (service)
# and tracks included, which are what most farmhouses face.
NOT_ACCESS_ROADS = frozenset({
    "footway", "path", "cycleway", "bridleway", "steps", "pedestrian",
    "corridor", "platform", "proposed", "construction", "raceway",
    # A motorway has no house doors; a trunk road through a village has.
    "motorway", "motorway_link",
    # #424: runways and taxiways merged into the roads (services.aeroways).
    "runway", "taxiway",
})


def _access_lines(road_features: Optional[dict]):
    """The access roads of ``road_features`` (an OSM roads collection) as
    shapely lines in WGS84."""
    from shapely.geometry import shape

    lines = []
    for feature in (road_features or {}).get("features") or []:
        props = feature.get("properties") or {}
        highway = str(props.get("highway") or props.get("aeroway") or "")
        if highway in NOT_ACCESS_ROADS or props.get("aeroway"):
            continue
        geom = feature.get("geometry") or {}
        if geom.get("type") not in ("LineString", "MultiLineString"):
            continue
        try:
            line = shape(geom)
        except Exception:  # noqa: BLE001 - one bad way costs only itself
            continue
        if not line.is_empty:
            lines.append(line)
    return lines


def road_bearings(points, road_features: Optional[dict]) -> list[Optional[float]]:
    """``bearings_to`` the access roads in ``road_features`` within
    ``BUILDING_FRONT_ROAD_REACH_M``. One definition of a building's road, for
    the #542 turn and the #588 shop-house choice."""
    from config.buildings import BUILDING_FRONT_ROAD_REACH_M

    return bearings_to(points, _access_lines(road_features), BUILDING_FRONT_ROAD_REACH_M)


def bearings_to(points, lines: list, reach_m: float) -> list[Optional[float]]:
    """For each ``(lon, lat)`` in ``points``, the compass bearing in degrees
    (clockwise from north) to the nearest point of the nearest of ``lines``
    (WGS84) within ``reach_m``, or None when there is none or the point is
    on it."""
    import numpy as np
    import shapely
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    points = [(float(lon), float(lat)) for lon, lat in points]
    out: list[Optional[float]] = [None] * len(points)
    if not points or not lines:
        return out

    # Local metres about the points' mean latitude: a bearing over 150 m.
    lat0 = float(np.mean([lat for _, lat in points]))
    scale = np.array([111320.0 * math.cos(math.radians(lat0)), 110540.0])

    def to_m(geom):
        return shapely.transform(geom, lambda xy: xy * scale)

    lines_m = [to_m(line) for line in lines]
    tree = shapely.STRtree(lines_m)
    for i, (lon, lat) in enumerate(points):
        centre = Point(lon * scale[0], lat * scale[1])
        hits = tree.query_nearest(centre, max_distance=reach_m)
        if not len(hits):
            continue
        near = nearest_points(centre, lines_m[int(hits[0])])[1]
        dx, dy = near.x - centre.x, near.y - centre.y
        if math.hypot(dx, dy) < 1e-6:
            continue  # on it: no side to face
        out[i] = round(math.degrees(math.atan2(dx, dy)) % 360.0, 2)
    return out


def _shapes(collection: Optional[dict], kinds: Optional[frozenset] = None) -> list:
    """The geometries of a collection, those of ``railway`` type ``kinds``
    only when given."""
    from shapely.geometry import shape

    out = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        if kinds is not None and str(props.get("railway") or props.get("type") or "") not in kinds:
            continue
        try:
            geom = shape(feature["geometry"])
        except Exception:  # noqa: BLE001 - one bad outline costs only itself
            continue
        if not geom.is_empty:
            out.append(geom)
    return out


def _other_bearings(houses: list[dict], bearings: list, water: Optional[dict],
                    railways: Optional[dict]) -> list:
    """``bearings`` with a pack's boathouse given the way to the water, and
    its station the way from the track (#766). One with neither in reach
    keeps its road's."""
    from config.scandi_objects import (
        FRONT_FROM_TRACK, FRONT_TO_WATER, FRONT_TRACK_REACH_M, FRONT_WATER_REACH_M,
    )

    out = list(bearings)
    for prefabs, collection, kinds, reach, turn in (
            (FRONT_TO_WATER, water, None, FRONT_WATER_REACH_M, 0.0),
            (FRONT_FROM_TRACK, railways, frozenset({"rail"}), FRONT_TRACK_REACH_M, 180.0)):
        mine = [i for i, h in enumerate(houses) if h["enfusion_prefab"] in prefabs]
        lines = _shapes(collection, kinds) if mine else []
        found = bearings_to([houses[i]["center"][:2] for i in mine], lines, reach)
        for i, bearing in zip(mine, found):
            if bearing is not None:
                out[i] = (bearing + turn) % 360.0
    return out


def _can_face(house: dict, bearing: float) -> bool:
    """Does one of the house's two yaws turn its entrance to ``bearing``?"""
    from config.buildings import BUILDING_FRONT_MAX_MISS_DEG, BUILDING_PREFAB_ENTRANCE

    entrance = BUILDING_PREFAB_ENTRANCE[house["enfusion_prefab"]][0]
    miss = (float(house.get("rotation_deg") or 0.0) + entrance - bearing) % 180.0
    return min(miss, 180.0 - miss) < BUILDING_FRONT_MAX_MISS_DEG


def _sign_street(point, road_features: Optional[dict]):
    """The street (WGS84) a price sign mapped at ``point`` is placed at:
    ``services.street_objects.RoadIndex``'s choice, or None."""
    import shapely
    from shapely.geometry import Point

    from config.scandi_landmarks import STREET_ROAD_REACH_M
    from services.prepared_ground import _yes
    from services.street_objects import NOT_A_STREET

    streets = [f for f in (road_features or {}).get("features") or []
               if (f.get("properties") or {}).get("highway") not in NOT_A_STREET
               and not _yes(f["properties"].get("bridge")) and not _yes(f["properties"].get("tunnel"))]
    scale = (111320.0 * math.cos(math.radians(point[1])), 110540.0)
    here = Point(point[0] * scale[0], point[1] * scale[1])
    lines = _access_lines({"features": streets})
    far = [here.distance(shapely.transform(line, lambda xy: xy * scale)) for line in lines]
    if not far or min(far) > STREET_ROAD_REACH_M["fuel_sign"]:
        return None
    return lines[far.index(min(far))]


def _station_bearings(houses: list[dict], bearings: list, landmarks: Optional[dict],
                      road_features: Optional[dict]) -> list:
    """``bearings`` with a petrol station's shop given the way to its nearest
    canopy, else to the road its price sign stands at (#827): the first of
    them that it can turn to. Any other keeps its own."""
    from shapely.geometry import Point

    from config.buildings import BUILDING_FRONT_ROAD_REACH_M
    from config.scandi_objects import FUEL_SHOP

    points: dict[tuple, list] = {}
    for feature in (landmarks or {}).get("features") or []:
        props = feature.get("properties") or {}
        if props.get("station_shop") is not None:
            points.setdefault((str(props["station_shop"]), props["kind"]), []).append(
                feature["geometry"]["coordinates"][:2])
    out = list(bearings)
    for i, house in enumerate(houses) if points else ():
        if house["enfusion_prefab"] != FUEL_SHOP:
            continue
        key = str(house.get("osm_id"))
        canopies = [Point(p) for p in points.get((key, "fuel_canopy"), [])]
        streets = [s for s in (_sign_street(p, road_features) for p in points.get((key, "fuel_sign"), []))
                   if s is not None]
        for targets in (canopies, streets):
            (bearing,) = bearings_to([house["center"][:2]], targets, BUILDING_FRONT_ROAD_REACH_M)
            if bearing is not None and _can_face(house, bearing):
                out[i] = bearing
                break
    return out


def face_buildings_to_roads(buildings: Optional[list[dict]],
                            road_features: Optional[dict],
                            water: Optional[dict] = None,
                            railways: Optional[dict] = None,
                            landmarks: Optional[dict] = None) -> dict:
    """Turn every house with a measured entrance in ``buildings``
    (``extract_building_features`` entries) towards its access road in
    ``road_features``. Sets ``road_bearing_deg`` on each house that has a
    road within ``BUILDING_FRONT_ROAD_REACH_M``, and ``rotation_deg`` when
    the other yaw faces it better. ``water`` and ``railways`` are what a
    pack's boathouses and stations turn by instead, and ``landmarks`` what a
    petrol station's shop does. Returns the counts."""
    from config.buildings import (
        BUILDING_FRONT_ROAD_REACH_M,
        BUILDING_PREFAB_ENTRANCE,
        building_front_yaw,
    )

    stats = {"houses": 0, "with_road": 0, "turned": 0}
    houses = [
        b for b in buildings or []
        if b.get("enfusion_prefab") in BUILDING_PREFAB_ENTRANCE and b.get("center")
    ]
    stats["houses"] = len(houses)
    if not houses:
        return stats
    bearings = road_bearings(
        [(b["center"][0], b["center"][1]) for b in houses], road_features,
    )
    bearings = _one_bearing_per_row(houses, bearings)
    bearings = _other_bearings(houses, bearings, water, railways)
    bearings = _station_bearings(houses, bearings, landmarks, road_features)
    for house, bearing in zip(houses, bearings):
        if bearing is None:
            continue
        house["road_bearing_deg"] = bearing
        stats["with_road"] += 1
        yaw = float(house.get("rotation_deg") or 0.0)
        faced = building_front_yaw(house["enfusion_prefab"], yaw, bearing)
        if faced != yaw:
            house["rotation_deg"] = faced
            stats["turned"] += 1
    logger.info(
        f"House entrances (#542): {stats['with_road']} of {stats['houses']} "
        f"houses with a measured entrance have a road within "
        f"{BUILDING_FRONT_ROAD_REACH_M:.0f} m; {stats['turned']} turned half "
        "round to face it"
    )
    return stats


def _one_bearing_per_row(houses: list[dict], bearings: list) -> list:
    """``bearings`` with every house of a terrace row (``row_count`` > 1,
    #766) given its row's: the one of the house nearest the middle that has
    a road. Each on its own could turn its back to its neighbour's front."""
    rows: dict[tuple, list[int]] = {}
    for i, house in enumerate(houses):
        if (house.get("row_count") or 1) > 1:
            key = (house.get("source"), house.get("osm_type"), house.get("osm_id"))
            rows.setdefault(key, []).append(i)
    out = list(bearings)
    for members in rows.values():
        middle = (houses[members[0]]["row_count"] - 1) / 2.0
        with_road = [i for i in members if bearings[i] is not None]
        if with_road:
            lead = min(with_road, key=lambda i: abs(houses[i]["row_index"] - middle))
            for i in members:
                out[i] = bearings[lead]
    return out


# The key a shop-house candidate's outline carries its road bearing under
# (#588): set by ``mark_shop_house_roads``, None when no road is in reach.
SHOP_ROAD_BEARING_KEY = "shop_road_bearing_deg"


def mark_shop_house_roads(osm_data: dict) -> dict:
    """#588: give every building outline in ``osm_data["buildings"]`` whose
    shop group would make it a shop house (``config.buildings
    .SHOP_HOUSE_FOR_GROUP``) the bearing from its centroid to its access
    road, under ``SHOP_ROAD_BEARING_KEY`` (None: no road in reach). Run
    after ``services.shops.mark_shop_buildings`` and before the extractor,
    which gives a shop house only to an outline whose gable can face that
    road. The centroid is the one the extractor places the building on, so
    the #542 turn later looks for the same road from the same point.
    Returns counts."""
    from shapely.geometry import shape

    from config.buildings import SHOP_HOUSE_FOR_GROUP
    from services.shops import building_shop_group

    def group(props: dict):
        # The extractor's own reading (feature_extractor._shop_choice): the
        # group services.shops gave, else the building's own tags.
        return props["shop_group"] if "shop_group" in props else building_shop_group(props)

    stats = {"candidates": 0, "with_road": 0}
    features = [
        f for f in (osm_data.get("buildings") or {}).get("features") or []
        if group(f.get("properties") or {}) in SHOP_HOUSE_FOR_GROUP
    ]
    points, owners = [], []
    for feature in features:
        props = feature["properties"]
        props[SHOP_ROAD_BEARING_KEY] = None
        stats["candidates"] += 1
        try:
            centre = shape(feature["geometry"]).centroid
        except Exception:  # noqa: BLE001 - a bad outline has no road
            continue
        if centre.is_empty:
            continue
        points.append((centre.x, centre.y))
        owners.append(props)
    for props, bearing in zip(owners, road_bearings(points, osm_data.get("roads"))):
        props[SHOP_ROAD_BEARING_KEY] = bearing
        if bearing is not None:
            stats["with_road"] += 1
    return stats
