"""Runways and taxiways into the road network (#390).

A paved ``aeroway=runway|taxiway`` way becomes a road of its own class: its
``highway`` is the aeroway value, so the one road classifier
(``road_processor.classify_road_features``) gives it concrete and a runway
generator, the road bed levels it (with a runway's long grade), the masks
paint it, and roads.layer writes it. Nothing downstream needs to know it
was a runway, except where it says so (junction snapping, the bed's grade).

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


def merge_aeroways_into_roads(osm_data: dict, job=None) -> dict:
    """Move the built runways and taxiways of ``osm_data["aeroways"]`` into
    ``osm_data["roads"]`` and drop the category. Returns the counts (also
    kept on ``job.aeroway_stats``). A map without any is left as it was."""
    collection = osm_data.pop("aeroways", None)
    features, stats = aeroway_road_features(collection)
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
        + (f"; {stats['unpaved']} unpaved and {stats['area']} mapped as an "
           f"outline left out" if left else "")
    )
    logger.info(message)
    if job is not None:
        job.add_log(message, "info")
    return stats
