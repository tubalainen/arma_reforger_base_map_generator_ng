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


def face_buildings_to_roads(buildings: Optional[list[dict]],
                            road_features: Optional[dict]) -> dict:
    """Turn every house with a measured entrance in ``buildings``
    (``extract_building_features`` entries) towards its access road in
    ``road_features``. Sets ``road_bearing_deg`` on each house that has a
    road within ``BUILDING_FRONT_ROAD_REACH_M``, and ``rotation_deg`` when
    the other yaw faces it better. Returns the counts."""
    import numpy as np
    import shapely
    from shapely.geometry import Point
    from shapely.ops import nearest_points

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
    lines = _access_lines(road_features)
    if not lines:
        return stats

    # Local metres about the houses' mean latitude: a bearing over 150 m.
    lat0 = float(np.mean([float(b["center"][1]) for b in houses]))
    scale = np.array([111320.0 * math.cos(math.radians(lat0)), 110540.0])

    def to_m(geom):
        return shapely.transform(geom, lambda xy: xy * scale)

    lines_m = [to_m(line) for line in lines]
    tree = shapely.STRtree(lines_m)
    for house in houses:
        lon, lat = float(house["center"][0]), float(house["center"][1])
        centre = Point(lon * scale[0], lat * scale[1])
        hits = tree.query_nearest(centre, max_distance=BUILDING_FRONT_ROAD_REACH_M)
        if not len(hits):
            continue
        near = nearest_points(centre, lines_m[int(hits[0])])[1]
        dx, dy = near.x - centre.x, near.y - centre.y
        if math.hypot(dx, dy) < 1e-6:
            continue  # on the road itself: no side to face
        bearing = round(math.degrees(math.atan2(dx, dy)) % 360.0, 2)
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
