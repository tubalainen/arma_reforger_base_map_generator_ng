"""Shops, pubs, restaurants, hotels and kiosks (issue #578).

Run on the buildings before they are extracted (``step_extract_buildings``),
on OpenStreetMap and Lantmäteriet outlines alike:

1. Every building gets its own **shop group** from its tags
   (``config.buildings.shop_group_of``): what a shop sells, a pub, a
   restaurant, a hotel, a kiosk. A Lantmäteriet building has the tags its
   OSM outline lent it (``merge_with_osm``).
2. A **shop node** (``osm_service`` category ``shops``) inside a building
   with no group of its own names it: point in polygon, one group per
   building, the first in ``SHOP_NODE_PRIORITY``. Kiosk and snack-bar nodes
   inside a building are counters in it and change nothing.
3. A **free-standing** kiosk, newsagent, tobacco, fast-food or ice-cream
   node gets a booth of its own: a new building outline the size of
   ``NewspaperBooth_E_01``, its long side along the nearest road, so the
   entrance rule (#542) turns its hatch to the road. It keeps clear of the
   other buildings and of the road as built; too close to a road it is
   moved straight away from it, up to ``SHOP_BOOTH_MAX_SHIFT_M``.

Which prefab a group gets, and at which size, is ``config.buildings
.shop_choice``'s business, called by the extractor.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)

# The building categories counted as placed shops.
SHOP_PLACED_CATEGORIES = (
    "Building_Shop", "Building_Pub", "Building_Restaurant", "Building_Hotel", "Building_Kiosk",
)


def building_shop_group(props: dict) -> Optional[str]:
    """A building's own shop group: from its type and tags, or from the
    building type of the OSM outline it replaced (``osm_building_type``,
    a kiosk or hotel that Lantmäteriet registers as a business). The shop of
    a petrol station is that first (``services.fuel_stations``, #766)."""
    from config.buildings import SHOP_GROUP_FROM_BUILDING, shop_group_of

    if props.get("fuel_shop"):
        return "fuel"
    return shop_group_of(props) or SHOP_GROUP_FROM_BUILDING.get(
        str(props.get("osm_building_type") or ""))


def _metric(lat0: float):
    import numpy as np

    return np.array([111320.0 * math.cos(math.radians(lat0)), 110540.0])


def _road_lines_m(road_features: Optional[dict], scale) -> list:
    """``(line in metres, half its built width)`` for every road a booth
    keeps off: the access roads of #542, whose class says how wide it is
    built (``services.road_signs.road_half_width_m``)."""
    import shapely
    from shapely.geometry import shape

    from services.building_fronts import NOT_ACCESS_ROADS
    from services.road_signs import road_half_width_m

    out = []
    for feature in (road_features or {}).get("features") or []:
        props = feature.get("properties") or {}
        highway = str(props.get("highway") or "")
        if not highway or highway in NOT_ACCESS_ROADS or props.get("aeroway"):
            continue
        geom = feature.get("geometry") or {}
        if geom.get("type") not in ("LineString", "MultiLineString"):
            continue
        try:
            line = shapely.transform(shape(geom), lambda xy: xy * scale)
        except Exception:  # noqa: BLE001 - one bad way costs only itself
            continue
        if not line.is_empty:
            out.append((line, road_half_width_m(highway)))
    return out


def _booth_polygon(centre, along_bearing_deg: float, size: tuple[float, float]):
    """The booth's box (``size``: across, along; ``_booth_size``) at ``centre`` (metres), its long side at compass bearing
    ``along_bearing_deg``."""
    from shapely.geometry import Polygon

    across, along = size
    t = math.radians(along_bearing_deg)
    ux, uy = math.sin(t), math.cos(t)          # along the road
    vx, vy = uy, -ux                            # across it
    a, c = along / 2.0, across / 2.0
    cx, cy = centre
    return Polygon([
        (cx + sa * a * ux + sc * c * vx, cy + sa * a * uy + sc * c * vy)
        for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ])


def _place_booth(point_m, roads, building_tree, buildings_m, booths_m, size):
    """The booth's polygon (metres) for a free-standing node, or None when
    it has no room."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    from config.buildings import SHOP_BOOTH_CLEAR_M, SHOP_BOOTH_MAX_SHIFT_M

    centre = Point(point_m)
    bearing = 0.0
    shift = (0.0, 0.0)
    if roads:
        line, half = min(roads, key=lambda r: r[0].distance(centre))
        near = nearest_points(centre, line)[1]
        # The road's direction where it passes the node.
        d = line.project(near)
        a = line.interpolate(max(0.0, d - 2.0))
        b = line.interpolate(min(line.length, d + 2.0))
        if a.distance(b) > 1e-6:
            bearing = math.degrees(math.atan2(b.x - a.x, b.y - a.y)) % 180.0
        away = (centre.x - near.x, centre.y - near.y)
        dist = math.hypot(*away)
        need = half + SHOP_BOOTH_CLEAR_M + size[0] / 2.0
        if dist < need:
            if dist < 1e-6 or need - dist > SHOP_BOOTH_MAX_SHIFT_M:
                return None                     # on the road, or too far in
            k = (need - dist) / dist
            shift = (away[0] * k, away[1] * k)
    booth = _booth_polygon((centre.x + shift[0], centre.y + shift[1]), bearing, size)
    grown = booth.buffer(SHOP_BOOTH_CLEAR_M)
    for line, half in roads:
        if line.distance(booth) < half + SHOP_BOOTH_CLEAR_M - 1e-6:
            return None                         # another road
    if building_tree is not None and len(building_tree.query(grown, predicate="intersects")):
        return None
    if any(grown.intersects(other) for other in booths_m):
        return None
    return booth


def _booth_size(object_pack=None) -> tuple[float, float]:
    """``(across, along)`` in metres of the booth a free-standing node gets:
    ``NewspaperBooth_E_01`` (4.1 x 5.0), or the pack's kiosk (#766). Both
    have their counter on a long side."""
    from config.buildings import BUILDING_PREFAB_FOOTPRINT_M, booth_prefab

    sides = BUILDING_PREFAB_FOOTPRINT_M[booth_prefab(object_pack)]
    return min(sides), max(sides)


def mark_shop_buildings(osm_data: dict, object_pack=None) -> dict:
    """Give ``osm_data["buildings"]`` their shop groups and the free-standing
    kiosks their booths (``_mark``), and log what was found. ``object_pack``:
    the map's ``config.object_packs`` keys, whose kiosk sets a booth's size."""
    stats = _mark(osm_data, _booth_size(object_pack))
    if stats["own_group"] or stats["nodes"]:
        message = (
            f"Shops (#578): {stats['own_group']} building(s) tagged as a shop, pub, hotel or "
            f"kiosk; {stats['named_by_node']} more named by a shop point inside; "
            f"{stats['booths']} free-standing kiosk(s) get a booth"
            + (f", {stats['booths_no_room']} have no room" if stats["booths_no_room"] else "")
        )
        # The job's activity log gets it from the logger (job_log_handler).
        logger.info(message)
    return stats


def _mark(osm_data: dict, booth_size: tuple[float, float]) -> dict:
    """Give ``osm_data["buildings"]`` their shop groups, in place, and add
    a booth for every free-standing kiosk node that has room (see the module
    docstring). Returns counts. A map without a shop tag or node is left
    exactly as it was."""
    import shapely
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree

    from config.buildings import SHOP_BOOTH_FOR_GROUP, SHOP_NODE_PRIORITY

    stats = {"own_group": 0, "nodes": 0, "nodes_in_building": 0, "named_by_node": 0,
             "nodes_free": 0, "booths": 0, "booths_no_room": 0}
    collection = osm_data.get("buildings") or {}
    buildings = collection.get("features") or []
    for feature in buildings:
        props = feature.setdefault("properties", {})
        group = building_shop_group(props)
        if group:
            props["shop_group"] = group
            stats["own_group"] += 1

    nodes = [
        f for f in (osm_data.get("shops") or {}).get("features") or []
        if (f.get("geometry") or {}).get("type") == "Point"
    ]
    stats["nodes"] = len(nodes)
    if not nodes:
        return stats

    shapes, index = [], []
    for i, feature in enumerate(buildings):
        try:
            geom = shape(feature["geometry"])
        except Exception:  # noqa: BLE001 - a bad outline holds no shop
            continue
        if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        shapes.append(geom)
        index.append(i)
    tree = STRtree(shapes) if shapes else None

    found: dict[int, set] = {}
    free = []
    for node in nodes:
        props = node.get("properties") or {}
        group = props.get("group") or ""
        lon, lat = node["geometry"]["coordinates"][:2]
        hits = list(tree.query(Point(lon, lat), predicate="within")) if tree is not None else []
        if hits:
            stats["nodes_in_building"] += 1
            # The smallest outline holding it: a shop in a wing, not the block.
            k = min(hits, key=lambda h: shapes[int(h)].area)
            if group:
                found.setdefault(index[int(k)], set()).add(group)
        elif group in SHOP_BOOTH_FOR_GROUP:
            free.append(node)

    for i, groups in found.items():
        props = buildings[i]["properties"]
        if props.get("shop_group"):
            continue                       # the outline's own tag wins
        for group in SHOP_NODE_PRIORITY:
            if group in groups:
                props["shop_group"] = group
                props["shop_from_node"] = True
                stats["named_by_node"] += 1
                break

    stats["nodes_free"] = len(free)
    if not free:
        return stats
    lat0 = sum(float(n["geometry"]["coordinates"][1]) for n in free) / len(free)
    scale = _metric(lat0)
    roads = _road_lines_m(osm_data.get("roads"), scale)
    shapes_m = [shapely.transform(g, lambda xy: xy * scale) for g in shapes]
    tree_m = STRtree(shapes_m) if shapes_m else None
    booths_m: list = []
    new_features = []
    for node in free:
        props = node.get("properties") or {}
        lon, lat = node["geometry"]["coordinates"][:2]
        booth = _place_booth((lon * scale[0], lat * scale[1]), roads, tree_m, shapes_m, booths_m,
                             booth_size)
        if booth is None:
            stats["booths_no_room"] += 1
            continue
        booths_m.append(booth)
        ring = [[x / scale[0], y / scale[1]] for x, y in booth.exterior.coords]
        new_features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "osm_id": props.get("osm_id"),
                "osm_type": "node",
                # Its own type (config.buildings: Building_Kiosk): no yard of
                # asphalt round a booth in a park.
                "building_type": "booth",
                "height": 0,
                "levels": "",
                "name": props.get("name", ""),
                "material": "",
                "roof_shape": "",
                "shop_group": props.get("group"),
                "shop_booth": True,
            },
        })
    stats["booths"] = len(new_features)
    if new_features:
        collection["features"] = buildings + new_features
    return stats


def shop_placed_counts(buildings: Optional[list]) -> dict:
    """Buildings placed as a shop house, pub, restaurant, hotel or kiosk,
    per category and per source (``osm`` / ``lantmateriet``), and how many
    of them a shop node named."""
    out: dict = {}
    for b in buildings or []:
        category = b.get("prefab_category")
        # #766: a pack's grocery is a Building_Commercial chosen by its group.
        grocery = category == "Building_Commercial" and b.get("shop_group")
        if category not in SHOP_PLACED_CATEGORIES and not grocery:
            continue
        row = out.setdefault(category, {"total": 0, "by_source": {}, "from_node": 0})
        row["total"] += 1
        source = b.get("source") or "osm"
        row["by_source"][source] = row["by_source"].get(source, 0) + 1
        if b.get("shop_from_node"):
            row["from_node"] += 1
    return out


def log_shops_placed(placed: dict) -> None:
    """One log line: the shops placed per category after the overlap pass."""
    if not placed:
        return
    parts = ", ".join(
        f"{row['total']} {category.removeprefix('Building_').lower()}"
        + (f" ({row['from_node']} named by a point)" if row["from_node"] else "")
        for category, row in sorted(placed.items())
    )
    logger.info(f"Shops (#578) placed: {parts}")
