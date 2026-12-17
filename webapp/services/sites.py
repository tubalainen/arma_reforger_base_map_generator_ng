"""Golf courses, car parks and sports grounds (#565).

The ``sites`` Overpass category (``services.osm_service``) is fetched in every
country. ``merge_sites`` folds it into the map's data as soon as it arrives,
so nothing downstream knows the category: the areas join the land use, golf
water hazards the water and untagged cart paths the roads. A map with none of
them is left exactly as it was.

``site_surface`` says what a site area paints (``config.sites``);
``site_features_by_surface`` groups a land-use collection by it, for the
surface masks.
"""

from __future__ import annotations

import logging
from typing import Optional

from config.sites import (
    GOLF_SURFACES,
    PARKING_DEFAULT_SURFACE,
    PEDESTRIAN_AREA_DEFAULT_SURFACE,
    PEDESTRIAN_AREA_TYPE,
    PITCH_DEFAULT_SURFACE,
    PITCH_SPORT_SURFACES,
    SITE_PAINT_PRIORITY,
    SITE_SURFACE_TAGS,
    SITE_TYPES,
    TRACK_DEFAULT_SURFACE,
    TRACK_SPORT_SURFACES,
)

logger = logging.getLogger(__name__)

SITES_CATEGORY = "sites"


def _empty_fc() -> dict:
    return {"type": "FeatureCollection", "features": []}


def _osm_key(feature: dict) -> Optional[tuple[str, object]]:
    """(osm_type, osm_id) of an OSM area, or None for one from another
    source (Lantmäteriet's ids are a different series)."""
    props = feature.get("properties") or {}
    if props.get("osm_type") and props.get("osm_id") is not None:
        return props["osm_type"], props["osm_id"]
    return None


def _water_overlaps(hazards: list, water: list) -> list[bool]:
    """For each hazard polygon, whether a water polygon of the map already
    covers some of it (the same pond from the water query or Hydrografi)."""
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    polygons = []
    for feature in water:
        geometry = feature.get("geometry") or {}
        if geometry.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            polygons.append(shape(geometry))
        except Exception:  # noqa: BLE001 - a broken outline is no pond
            continue
    tree = STRtree(polygons) if polygons else None
    out = []
    for hazard in hazards:
        try:
            geom = shape(hazard["geometry"])
        except Exception:  # noqa: BLE001
            out.append(True)        # unreadable: not added
            continue
        if tree is None:
            out.append(False)
            continue
        hits = tree.query(geom, predicate="intersects")
        out.append(len(hits) > 0)
    return out


def merge_sites(osm_data: dict) -> dict:
    """Fold ``osm_data["sites"]`` into the land use, water and roads, and
    drop the category. Returns ``osm_data`` (changed in place).

    * Areas join ``land_use``, unless the same OSM element is there already
      (outside Sweden the land-use query fetches golf courses, pitches and
      cemeteries too).
    * A water hazard joins ``water`` as a pond, unless a water polygon there
      overlaps it (the pond is mapped as ``natural=water`` as well, or comes
      from Lantmäteriet Hydrografi).
    * A cart path joins ``roads``; the selector took only those with no
      ``highway`` tag, which no other query returns.

    Stats go to ``osm_data`` nowhere: they are logged.
    """
    sites = osm_data.pop(SITES_CATEGORY, None)
    features = (sites or {}).get("features") or []
    if not features:
        return osm_data

    areas = [f for f in features if (f.get("properties") or {}).get("site") == "area"]
    hazards = [f for f in features if (f.get("properties") or {}).get("site") == "water"]
    paths = [f for f in features if (f.get("properties") or {}).get("site") == "road"]

    added_areas = 0
    if areas:
        land_use = osm_data.get("land_use") or _empty_fc()
        have = {_osm_key(f) for f in land_use.get("features") or []} - {None}
        new = []
        for area in areas:
            key = _osm_key(area)
            if key is not None and key in have:
                continue
            have.add(key)
            new.append(area)
        if new:
            osm_data["land_use"] = {
                "type": "FeatureCollection",
                "features": list(land_use.get("features") or []) + new,
            }
            added_areas = len(new)

    added_water = 0
    if hazards:
        water = osm_data.get("water") or _empty_fc()
        try:
            covered = _water_overlaps(hazards, water.get("features") or [])
        except Exception:  # noqa: BLE001 - the ponds are optional
            logger.warning("Could not compare golf water hazards with the water", exc_info=True)
            covered = [True] * len(hazards)
        new = [h for h, c in zip(hazards, covered) if not c]
        if new:
            osm_data["water"] = {
                "type": "FeatureCollection",
                "features": list(water.get("features") or []) + new,
            }
            added_water = len(new)

    if paths:
        roads = osm_data.get("roads") or _empty_fc()
        osm_data["roads"] = {
            "type": "FeatureCollection",
            "features": list(roads.get("features") or []) + paths,
        }

    logger.info(
        f"Golf, parking and sports grounds: {added_areas} area(s) added to the land use "
        f"({len(areas) - added_areas} there already), {added_water} water hazard(s) "
        f"added as ponds, {len(paths)} cart path(s) added as gravel paths"
    )
    return osm_data


def site_surface(props: dict) -> Optional[str]:
    """The surface a land-use area of ``config.sites.SITE_TYPES`` paints, or
    None for any other area."""
    kind = props.get("type")
    if kind not in SITE_TYPES:
        return None
    if kind in GOLF_SURFACES:
        return GOLF_SURFACES[kind]
    surface = SITE_SURFACE_TAGS.get((props.get("surface") or "").strip().lower())
    if surface:
        return surface
    sports = [s.strip().lower() for s in (props.get("sport") or "").split(";") if s.strip()]
    if kind == "parking":
        return PARKING_DEFAULT_SURFACE
    if kind == PEDESTRIAN_AREA_TYPE:
        return PEDESTRIAN_AREA_DEFAULT_SURFACE
    if kind == "track":
        for sport in sports:
            if sport in TRACK_SPORT_SURFACES:
                return TRACK_SPORT_SURFACES[sport]
        return TRACK_DEFAULT_SURFACE
    for sport in sports:
        if sport in PITCH_SPORT_SURFACES:
            return PITCH_SPORT_SURFACES[sport]
    return PITCH_DEFAULT_SURFACE


def site_features_by_surface(collection: Optional[dict]) -> dict[str, dict]:
    """The site areas of ``collection`` grouped by the surface they paint,
    in ``SITE_PAINT_PRIORITY`` order; empty when there are none."""
    groups: dict[str, list] = {}
    for feature in (collection or {}).get("features") or []:
        geometry = feature.get("geometry") or {}
        if geometry.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        surface = site_surface(feature.get("properties") or {})
        if surface is not None:
            groups.setdefault(surface, []).append(feature)
    return {
        surface: {"type": "FeatureCollection", "features": groups[surface]}
        for surface in SITE_PAINT_PRIORITY if surface in groups
    }
