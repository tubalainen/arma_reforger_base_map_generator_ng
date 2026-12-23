"""Petrol stations of a map with Arma Scandinavian Objects (issue #766).

OpenStreetMap maps ``amenity=fuel`` as a point, as the forecourt or on the
shop itself, with the canopy (``building=roof``) and the shop as buildings of
their own. What is mapped decides what is built:

* a canopy gets the pack's canopy, with pumps, on its outline, and the shop
  the pack's shop as any other building, so the forecourt's roads run where
  they are mapped; a price sign stands at the road;
* a station with no building mapped gets the pack's whole station where it
  has room (``services.street_objects``).

Works on WGS84 features before the buildings are extracted.
"""

from __future__ import annotations

import logging
import math

from config.scandi_landmarks import (
    FUEL_CANOPY_AREA_M2,
    FUEL_CANOPY_REACH_M,
    FUEL_SHOP_REACH_M,
)

logger = logging.getLogger(__name__)


def _is_roof(props: dict) -> bool:
    return "roof" in (props.get("building_type"), props.get("osm_building_type"))


def _is_shop(props: dict) -> bool:
    return bool(props.get("shop") or props.get("amenity") == "fuel"
                or props.get("building_type") in ("retail", "commercial", "kiosk", "supermarket"))


def _whole_id(props: dict, fallback: dict) -> tuple[str, int]:
    """``(osm_type, osm_id)`` of an outline; a Lantmäteriet one has no number
    of its own, and goes by the station's."""
    try:
        return str(props.get("osm_type") or "way"), int(props["osm_id"])
    except (KeyError, TypeError, ValueError):
        return "canopy", int(fallback.get("osm_id") or 0)


def _point(lon: float, lat: float, kind: str, osm: tuple[str, int], name: str = "", **more) -> dict:
    return {
        "type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": {"osm_type": osm[0], "osm_id": osm[1], "name": name,
                       "street_object": kind, "kind": kind, **more},
    }


def resolve_fuel_stations(points: list[dict], buildings: list[dict], object_pack) -> tuple[list[dict], dict]:
    """``points`` (street objects) with every petrol station replaced by what
    it is built as: ``fuel`` (the whole station), or a ``fuel_canopy`` per
    canopy and one ``fuel_sign``. The shop's outline in ``buildings`` gets
    ``fuel_shop`` in place, its shop group, and the station's points the
    shop's id as ``station_shop``: what its entrance faces (#827). Returns ``(points, counts)``."""
    import shapely
    from shapely.geometry import Point, Polygon, shape

    from config.buildings import PACK_SHOP_PREFABS, pack_keys

    stats = {"stations": 0, "whole": 0, "canopies": 0, "shops": 0}
    stations = [p for p in points if p["properties"]["street_object"] == "fuel"]
    out = [p for p in points if p["properties"]["street_object"] != "fuel"]
    if not stations:
        return out, stats
    band = next((PACK_SHOP_PREFABS[k]["fuel"][2] for k in pack_keys(object_pack)
                 if "fuel" in PACK_SHOP_PREFABS.get(k, {})), None)
    lat0 = math.radians(stations[0]["geometry"]["coordinates"][1])
    scale = (111320.0 * math.cos(lat0), 110540.0)

    def metres(geom):
        return shapely.transform(geom, lambda xy: xy * scale)

    shapes, owners = [], []
    for feature in buildings:
        try:
            geom = metres(shape(feature["geometry"]))
        except Exception:  # noqa: BLE001 - a bad outline is no part of a station
            continue
        if geom.geom_type in ("Polygon", "MultiPolygon") and not geom.is_empty:
            shapes.append(geom)
            owners.append(feature)
    tree = shapely.STRtree(shapes) if shapes else None
    taken: set[int] = set()              # an outline belongs to one station

    # The forecourts first: a pump or a price board inside one is mapped as
    # a point of the same station.
    stations.sort(key=lambda s: 0 if s["properties"].get("outline") else 1)
    areas: list = []
    for station in stations:
        props = station["properties"]
        lon, lat = station["geometry"]["coordinates"][:2]
        centre = Point(lon * scale[0], lat * scale[1])
        ring = props.get("outline")
        area = metres(Polygon(ring)).buffer(0) if ring and len(ring) >= 4 else None
        if area is None and any(a.distance(centre) <= FUEL_CANOPY_REACH_M for a in areas):
            continue
        areas.append(area if area is not None else centre)
        stats["stations"] += 1
        canopies, shops, others = [], [], 0
        zone = area if area is not None else centre.buffer(FUEL_SHOP_REACH_M)
        for i in (int(k) for k in tree.query(zone, predicate="intersects")) if tree is not None else ():
            if i in taken:
                continue
            geom, bprops = shapes[i], owners[i]["properties"]
            holds = area is None and geom.contains(centre)
            if area is not None and geom.intersection(area).area < 0.5 * geom.area:
                continue
            if _is_roof(bprops):
                low, high = FUEL_CANOPY_AREA_M2
                if low <= geom.area <= high and (
                        area is not None or geom.distance(centre) <= FUEL_CANOPY_REACH_M):
                    canopies.append(i)
            elif area is not None or holds or _is_shop(bprops):
                others += 1
                if band is not None and band[0] <= geom.minimum_rotated_rectangle.area <= band[1]:
                    shops.append(i)
        osm = (str(props.get("osm_type") or "node"), int(props.get("osm_id") or 0))
        if not canopies and not others:
            stats["whole"] += 1
            out.append(_point(lon, lat, "fuel", osm, props.get("name") or ""))
            continue
        of_shop = {}
        if shops:
            # The one tagged as a shop, else the largest.
            best = max(shops, key=lambda i: (_is_shop(owners[i]["properties"]), shapes[i].area))
            taken.add(best)
            bprops = owners[best]["properties"]
            bprops["fuel_shop"] = True          # services.shops.building_shop_group
            stats["shops"] += 1
            of_shop = {"station_shop": bprops.get("osm_id")}
        for i in canopies:
            taken.add(i)
            geom = shapes[i]
            box = geom.minimum_rotated_rectangle
            corners = list(box.exterior.coords)
            a, b = max(((corners[k], corners[k + 1]) for k in range(2)),
                       key=lambda e: math.dist(e[0], e[1]))
            outline = max(getattr(geom, "geoms", [geom]), key=lambda g: g.area)
            out.append(_point(
                box.centroid.x / scale[0], box.centroid.y / scale[1], "fuel_canopy",
                _whole_id(owners[i]["properties"], props), props.get("name") or "",
                axis_deg=round(math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 180.0, 2),
                claimed_outline=[[x / scale[0], y / scale[1]] for x, y in outline.exterior.coords],
                **of_shop))
            stats["canopies"] += 1
        if canopies or shops:
            out.append(_point(lon, lat, "fuel_sign", osm, props.get("name") or "", **of_shop))
    logger.info(f"Petrol stations (#766): {stats}")
    return out, stats
