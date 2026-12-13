"""Runways and taxiways into the road network (#390).

A paved ``aeroway=runway|taxiway`` way becomes a road of its own class: its
``highway`` is the aeroway value, so the one road classifier
(``road_processor.classify_road_features``) gives it concrete and a runway
generator, the road bed levels it (with a runway's long grade), the masks
paint it, and roads.layer writes it. Nothing downstream needs to know it
was a runway, except where it says so (junction snapping, the bed's grade).

Aprons (#425, ``aeroway=apron``) are areas, not lines: they are kept apart in
``osm_data["aprons"]``, painted as paved ground by the surface masks, and kept
clear of trees. Unpaved aprons are left out like unpaved strips.

Left out, and counted: unpaved strips (the base game has concrete runways
only) and runways mapped as an outline (``area=yes``), which have no centre
line.
"""

from __future__ import annotations

import logging
from typing import Optional

from config.roads import AEROWAY_PAVED_SURFACES, AEROWAY_ROAD_CLASSES

logger = logging.getLogger(__name__)


def aeroway_road_features(collection: Optional[dict]) -> tuple[list[dict], dict]:
    """The runways and taxiways of ``collection`` (osm_service
    ``aeroways``) that are built, as road features, and counts of what was
    kept and left out."""
    stats = {"runway": 0, "taxiway": 0, "unpaved": 0, "area": 0}
    out: list[dict] = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        kind = props.get("aeroway")
        geom = feature.get("geometry") or {}
        if kind not in AEROWAY_ROAD_CLASSES or geom.get("type") != "LineString":
            continue
        if (props.get("area") or "").lower() == "yes":
            stats["area"] += 1
            continue
        if (props.get("surface") or "").lower() not in AEROWAY_PAVED_SURFACES:
            stats["unpaved"] += 1
            continue
        road_props = {
            "osm_id": props.get("osm_id"),
            "highway": kind,
            "aeroway": kind,
            "surface": "concrete",
            "width": props.get("width") or "",
            "lanes": "",
            "name": props.get("name") or "",
            "ref": props.get("ref") or "",
            "bridge": props.get("bridge") or "",
            "tunnel": props.get("tunnel") or "",
            "layer": props.get("layer") or "",
        }
        out.append({"type": "Feature", "geometry": geom, "properties": road_props})
        stats[kind] += 1
    return out, stats


def apron_features(collection: Optional[dict]) -> list[dict]:
    """The paved aprons (#425 paints them, #452 aims hangar doors at them) of ``collection`` (osm_service ``aeroways``):
    polygon features tagged ``aeroway=apron`` whose surface, when tagged, is
    one a runway may have (untagged counts as paved)."""
    out: list[dict] = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if props.get("aeroway") != "apron" or geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        if (props.get("surface") or "").lower() not in AEROWAY_PAVED_SURFACES:
            continue
        out.append(feature)
    return out


def merge_aeroways_into_roads(osm_data: dict, job=None) -> dict:
    """Move the built runways and taxiways of ``osm_data["aeroways"]`` into
    ``osm_data["roads"]``, the paved aprons into ``osm_data["aprons"]`` (#425),
    and drop the category. Returns the counts (also kept on
    ``job.aeroway_stats``). A map without any is left as it was."""
    collection = osm_data.pop("aeroways", None)
    features, stats = aeroway_road_features(collection)
    # #424: hangars, terminals and the control tower, by the aerodrome.
    airfield = mark_airfield_buildings(osm_data, aerodrome_polygons(collection), job)
    if airfield["aerodromes"]:
        stats["airfield"] = airfield
    aprons = apron_features(collection)
    stats["apron"] = len(aprons)
    if aprons:
        osm_data["aprons"] = {"type": "FeatureCollection", "features": aprons}
    # #452: every hangar's doors face the nearest runway, taxiway or apron.
    doors = mark_hangar_doors(osm_data, features, aprons)
    if doors:
        stats["hangar_doors"] = doors
    if job is not None:
        job.aeroway_stats = stats
    if not features and not any(stats.values()):
        return stats
    roads = osm_data.get("roads") or {"type": "FeatureCollection", "features": []}
    osm_data["roads"] = {**roads, "features": list(roads.get("features") or []) + features}
    left = stats["unpaved"] + stats["area"]
    message = (
        f"Runways and taxiways: {stats['runway']} runway and {stats['taxiway']} "
        f"taxiway ways built as concrete runways"
        + (f", {stats['apron']} apron(s) painted" if stats["apron"] else "")
        + (f"; {stats['unpaved']} unpaved and {stats['area']} mapped as an "
           f"outline left out" if left else "")
    )
    logger.info(message)
    if job is not None:
        job.add_log(message, "info")
    return stats


# ---------------------------------------------------------------------------
# Hangar doors (#452)
# ---------------------------------------------------------------------------

def mark_hangar_doors(osm_data: dict, lines: list[dict], aprons: list[dict]) -> int:
    """Give every building that may become a hangar (a ``hangar`` building,
    or any building inside an aerodrome, #424) ``door_bearing_deg``: the
    compass bearing from its centre to the nearest point of the built
    runways and taxiways (``lines``, road features) and the paved
    ``aprons``. feature_extractor turns the hangar so its doors face it.
    Returns how many were given one; none without any pavement."""
    import math

    import shapely
    from shapely.geometry import shape
    from shapely.ops import nearest_points, unary_union

    buildings = (osm_data.get("buildings") or {}).get("features") or []
    wanted = [f for f in buildings
              if (f.get("properties") or {}).get("building_type") == "hangar"
              or (f.get("properties") or {}).get("in_aerodrome")]
    if not wanted:
        return 0
    parts = []
    for feature in [*lines, *aprons]:
        try:
            geom = shape(feature["geometry"])
        except Exception:  # noqa: BLE001 - one bad way costs only itself
            continue
        if not geom.is_empty:
            parts.append(geom if geom.is_valid else geom.buffer(0))
    if not parts:
        return 0
    pavement = unary_union(parts)
    lat0 = pavement.centroid.y
    m_lon, m_lat = 111320.0 * math.cos(math.radians(lat0)), 110540.0
    scale = [m_lon, m_lat]  # local metres: enough for a bearing

    def to_m(geom):
        return shapely.transform(geom, lambda xy: xy * scale)

    pavement_m = to_m(pavement)
    count = 0
    for feature in wanted:
        try:
            centre = to_m(shape(feature["geometry"]).centroid)
        except Exception:  # noqa: BLE001
            continue
        if centre.is_empty:
            continue
        _, near = nearest_points(centre, pavement_m)
        dx, dy = near.x - centre.x, near.y - centre.y
        if math.hypot(dx, dy) < 1e-6:
            continue  # on the pavement itself: no side to face
        feature["properties"]["door_bearing_deg"] = round(math.degrees(math.atan2(dx, dy)) % 360.0, 2)
        count += 1
    return count


# ---------------------------------------------------------------------------
# Airfield buildings (#424)
# ---------------------------------------------------------------------------

def aerodrome_polygons(collection: Optional[dict]) -> list:
    """The ``aeroway=aerodrome`` outlines of ``collection`` (osm_service
    ``aeroways``) as shapely geometries, WGS84."""
    from shapely.geometry import shape

    out = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if props.get("aeroway") != "aerodrome" or geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            poly = shape(geom)
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception:  # noqa: BLE001 - one bad outline costs only itself
            continue
        if not poly.is_empty:
            out.append(poly)
    return out


def _is_tower_point(props: dict) -> bool:
    return (props.get("aeroway") == "tower"
            or (props.get("man_made") == "tower" and props.get("service") == "aircraft_control"))


def mark_airfield_buildings(osm_data: dict, aerodromes: list, job=None) -> dict:
    """Decide the airfield buildings of ``osm_data["buildings"]`` (#424, the
    owner's choices 2026-12-13), in place, and return counts:

    * Every building inside an aerodrome outline gets ``in_aerodrome``: a
      large generic one there is a hangar (feature_extractor).
    * One control tower per aerodrome. A tower mapped on its own (a building
      or a point) is that tower; without one, the largest terminal stands as
      the tower (``ControlTower_01`` on its footprint). Every other terminal
      of that aerodrome is a public building.
    A terminal outside every outline (the outline off the map) keeps its type.
    """
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    stats = {"aerodromes": len(aerodromes), "in_aerodrome": 0,
             "terminal_as_tower": 0, "terminal_public": 0, "tower_mapped": 0}
    buildings = (osm_data.get("buildings") or {}).get("features") or []
    if not aerodromes or not buildings:
        return stats
    index = STRtree(aerodromes)
    per_aerodrome: dict[int, dict] = {}
    for feature in buildings:
        props = feature.setdefault("properties", {})
        try:
            geom = shape(feature["geometry"])
            point = geom.representative_point()
        except Exception:  # noqa: BLE001
            continue
        hits = [int(i) for i in index.query(point, predicate="within")]
        if not hits:
            continue
        props["in_aerodrome"] = True
        stats["in_aerodrome"] += 1
        slot = per_aerodrome.setdefault(hits[0], {"terminals": [], "tower": False})
        btype = props.get("building_type")
        if btype == "terminal":
            slot["terminals"].append((geom.area, feature))
        elif btype == "control_tower":
            slot["tower"] = True
    for feature in (osm_data.get("landmarks") or {}).get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if geom.get("type") != "Point" or not _is_tower_point(props) or props.get("building"):
            continue
        for i in index.query(shape(geom), predicate="within"):
            per_aerodrome.setdefault(int(i), {"terminals": [], "tower": False})["tower"] = True
    for slot in per_aerodrome.values():
        terminals = sorted(slot["terminals"], key=lambda t: -t[0])
        if slot["tower"]:
            stats["tower_mapped"] += 1
        keep = None if slot["tower"] or not terminals else terminals[0][1]
        for _area, feature in terminals:
            if feature is keep:
                stats["terminal_as_tower"] += 1
                continue
            feature["properties"]["building_type"] = "public"
            stats["terminal_public"] += 1
    message = (
        f"Airfields: {stats['aerodromes']} aerodrome(s), {stats['in_aerodrome']} "
        f"building(s) inside; {stats['terminal_as_tower']} terminal(s) stand as "
        f"the control tower, {stats['tower_mapped']} tower(s) mapped on their own"
    )
    logger.info(message)
    if job is not None:
        job.add_log(message, "info")
    return stats
