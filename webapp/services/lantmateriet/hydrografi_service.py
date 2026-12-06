"""
Lantmäteriet Hydrografi (water features) service.

Fetches official Swedish water data from the OGC API Features Hydrografi API
and translates it into the existing osm_service water GeoJSON schema so it
can slot directly into the pipeline without changing downstream consumers.

Collections used:
- StandingWater (391K) — lakes, ponds, reservoirs (Polygon)
- WatercourseLine (924K) — rivers, streams, canals (LineString)
- WatercoursePolygon (27K) — wide rivers/canals (Polygon)
- Wetland (1.4M) — wetlands, bogs (Polygon)

All collections use INSPIRE-compliant property names (inspireId, localType,
persistence, geographicalName, etc.).

Authentication: Basic Auth (same credentials as STAC Höjd).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

# Imported as a module, with the attribute read at call time. A
# `from ... import LANTMATERIET_CONFIG` binds the object that existed when this
# module was first imported, so a reassignment of
# `config.lantmateriet.LANTMATERIET_CONFIG` - the only way the config is ever
# reloaded - would never be seen here. See config/lantmateriet.py.
from config import lantmateriet as lm_config
from services.degraded_run import mark_if_requested
from services.lantmateriet.ogc_features_client import (
    LantmaterietUnavailable,
    collection_failures,
    fetch_ogc_collection,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# localType → water_type mapping
# ---------------------------------------------------------------------------
# These are the localType values documented in the Lantmäteriet Hydrografi
# product description (e_pb_hydrografi_nedladdning v1.1, 2023-03-03).
# The API emits Swedish terms in lowercase; lookups are normalised via
# .lower() so any future casing drift still matches.
#
# Canal detection is NOT done via localType — Lantmäteriet exposes a separate
# `origin: "natural" | "manMade"` field on watercourses for that. See
# _watercourse_water_type() below.

_STANDING_WATER_TYPE_MAP: dict[str, str] = {
    "sjö": "lake",
}

_WATERCOURSE_TYPE_MAP: dict[str, str] = {
    "vattendrag": "stream",
    # Synthetic centre lines drawn through lake/watercourse polygons. Mapped
    # so they don't trigger the "unknown" log; downstream filtering is a
    # separate concern (they duplicate the polygon geometry).
    "stomlinje": "stream",
    "stomlinje, otydlig": "stream",
}


def _watercourse_water_type(props: dict) -> str:
    """Pick a water_type for a WatercourseLine, honouring origin=manMade."""
    if (props.get("origin") or "").strip().lower() == "manmade":
        return "canal"
    local_type = (props.get("localType") or "").strip().lower()
    return _WATERCOURSE_TYPE_MAP.get(local_type, "stream")


def _extract_name(feature: dict) -> str:
    """
    Extract feature name from INSPIRE geographicalName structure.

    The geographicalName field can be:
    - An array of objects: [{"text": "Lake Name", "language": "swe", ...}]
    - An array of strings (simplified): ["Lake Name"]
    - Missing/null
    """
    props = feature.get("properties", {})

    # Try geographicalName array
    geo_names = props.get("geographicalName", None)
    if geo_names and isinstance(geo_names, list):
        first = geo_names[0]
        if isinstance(first, dict):
            return first.get("text", "")
        if isinstance(first, str):
            return first

    # Try nested geographicalName.text array
    name_texts = props.get("geographicalName.text", None)
    if name_texts and isinstance(name_texts, list) and name_texts[0]:
        return name_texts[0]

    # Try simple name field
    return props.get("name", "")


def _extract_persistence(feature: dict) -> str:
    """Map INSPIRE persistence to OSM intermittent yes/no."""
    persistence = (feature.get("properties", {})
                   .get("persistence", "")
                   .lower())
    if persistence in ("intermittent", "ephemeral"):
        return "yes"
    return "no"


def _feature_id(feature: dict) -> int:
    """Extract a numeric ID for compatibility with osm_id field."""
    # Try top-level id first (most common in OGC Features)
    fid = feature.get("id")
    if fid is not None:
        try:
            return int(fid)
        except (ValueError, TypeError):
            pass

    # Try inspireId from properties
    inspire_id = feature.get("properties", {}).get("inspireId", "")
    if inspire_id:
        # Hash it to get a stable numeric ID
        return abs(hash(inspire_id)) % (10 ** 10)

    # Fallback: Id property
    prop_id = feature.get("properties", {}).get("Id")
    if prop_id is not None:
        try:
            return int(prop_id)
        except (ValueError, TypeError):
            pass

    return 0


# ---------------------------------------------------------------------------
# Translation functions (raw INSPIRE → OSM-compatible schema)
# ---------------------------------------------------------------------------

def _translate_standing_water(features: list[dict]) -> list[dict]:
    """Translate StandingWater features to OSM water schema."""
    translated = []
    unknown_types: dict[str, int] = {}

    for f in features:
        props = f.get("properties", {})
        local_type = (props.get("localType") or "").strip().lower()

        water_type = _STANDING_WATER_TYPE_MAP.get(local_type)
        if water_type is None:
            water_type = "lake"  # Default for standing water
            if local_type:
                unknown_types[local_type] = unknown_types.get(local_type, 0) + 1

        translated.append({
            "type": "Feature",
            "geometry": f.get("geometry", {}),
            "properties": {
                "osm_id": _feature_id(f),
                "water_type": water_type,
                "name": _extract_name(f),
                "natural": "water",
                "waterway": "",
                "intermittent": _extract_persistence(f),
            },
        })

    if unknown_types:
        logger.info(
            f"StandingWater: unknown localType values (defaulted to 'lake'): "
            f"{unknown_types}"
        )

    return translated


def _translate_watercourse_line(features: list[dict]) -> list[dict]:
    """Translate WatercourseLine features to OSM water schema."""
    translated = []
    unknown_types: dict[str, int] = {}

    for f in features:
        props = f.get("properties", {})
        local_type = (props.get("localType") or "").strip().lower()
        water_type = _watercourse_water_type(props)

        if water_type == "stream" and local_type and local_type not in _WATERCOURSE_TYPE_MAP:
            unknown_types[local_type] = unknown_types.get(local_type, 0) + 1

        translated.append({
            "type": "Feature",
            "geometry": f.get("geometry", {}),
            "properties": {
                "osm_id": _feature_id(f),
                "water_type": water_type,
                "name": _extract_name(f),
                "natural": "",
                "waterway": water_type,  # river/stream/canal/ditch
                "intermittent": _extract_persistence(f),
            },
        })

    if unknown_types:
        logger.info(
            f"WatercourseLine: unknown localType values (defaulted to 'stream'): "
            f"{unknown_types}"
        )

    return translated


def _translate_watercourse_polygon(features: list[dict]) -> list[dict]:
    """Translate WatercoursePolygon features to OSM water schema."""
    return [
        {
            "type": "Feature",
            "geometry": f.get("geometry", {}),
            "properties": {
                "osm_id": _feature_id(f),
                "water_type": "river",
                "name": _extract_name(f),
                "natural": "water",
                "waterway": "",
                "intermittent": _extract_persistence(f),
            },
        }
        for f in features
    ]


def _translate_wetland(features: list[dict]) -> list[dict]:
    """Translate Wetland features to OSM water schema."""
    return [
        {
            "type": "Feature",
            "geometry": f.get("geometry", {}),
            "properties": {
                "osm_id": _feature_id(f),
                "water_type": "wetland",
                "name": _extract_name(f),
                "natural": "wetland",
                "waterway": "",
                "intermittent": "no",
            },
        }
        for f in features
    ]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def fetch_lantmateriet_water(
    bbox_wgs84: tuple[float, float, float, float],
    job=None,
) -> Optional[dict]:
    """
    Fetch water features from Lantmäteriet Hydrografi API.

    Queries StandingWater, WatercourseLine, WatercoursePolygon, and Wetland
    collections concurrently and translates them to the OSM-compatible
    water GeoJSON schema used by the rest of the pipeline.

    Args:
        bbox_wgs84: Bounding box as (west, south, east, north) in WGS84
        job: Optional MapGenerationJob for progress logging

    Returns:
        GeoJSON FeatureCollection matching osm_service water schema, or
        None when every collection answered and the area has no water
        (the caller then tries OSM; not a failure).

    Raises:
        LantmaterietUnavailable: no features, and at least one collection
            failed — the area may well have water (#298). Flagged on the job.

    A collection that failed while others returned features keeps those
    features and flags the job as partial.
    """
    base_url = lm_config.LANTMATERIET_CONFIG.hydrografi_endpoint

    if job:
        job.add_log("Fetching water features from Lantmäteriet Hydrografi...")

    # Fetch all collections concurrently
    standing_task = fetch_ogc_collection(
        base_url, "StandingWater", bbox_wgs84, job=job
    )
    line_task = fetch_ogc_collection(
        base_url, "WatercourseLine", bbox_wgs84, job=job
    )
    polygon_task = fetch_ogc_collection(
        base_url, "WatercoursePolygon", bbox_wgs84, job=job
    )
    wetland_task = fetch_ogc_collection(
        base_url, "Wetland", bbox_wgs84, job=job
    )

    results = await asyncio.gather(
        standing_task, line_task, polygon_task, wetland_task,
        return_exceptions=True,
    )

    standing_raw, line_raw, polygon_raw, wetland_raw = results

    # Translate each collection (skip on failure/None)
    all_features: list[dict] = []

    if isinstance(standing_raw, list) and standing_raw:
        translated = _translate_standing_water(standing_raw)
        all_features.extend(translated)
        logger.info(f"Hydrografi StandingWater: {len(translated)} features")

    if isinstance(line_raw, list) and line_raw:
        translated = _translate_watercourse_line(line_raw)
        all_features.extend(translated)
        logger.info(f"Hydrografi WatercourseLine: {len(translated)} features")

    if isinstance(polygon_raw, list) and polygon_raw:
        translated = _translate_watercourse_polygon(polygon_raw)
        all_features.extend(translated)
        logger.info(f"Hydrografi WatercoursePolygon: {len(translated)} features")

    if isinstance(wetland_raw, list) and wetland_raw:
        translated = _translate_wetland(wetland_raw)
        all_features.extend(translated)
        logger.info(f"Hydrografi Wetland: {len(translated)} features")

    failed, partial = collection_failures(results)

    if not all_features:
        if failed:
            # Not "no water here": we could not ask. Flag before the caller's
            # OSM fallback, which would otherwise look like a clean source.
            logger.warning(
                f"Lantmäteriet Hydrografi: {failed} of {len(results)} "
                f"collections failed and none returned features"
            )
            mark_if_requested(job, "water_lm_unavailable", "water")
            raise LantmaterietUnavailable("every Hydrografi request failed")
        logger.info("Lantmäteriet Hydrografi: no water features in this area")
        return None

    if failed or partial:
        logger.warning(
            f"Lantmäteriet Hydrografi: {failed} collection(s) failed, "
            f"{partial} partly failed — keeping the {len(all_features)} "
            f"features that arrived"
        )
        mark_if_requested(job, "water_lm_partial", "water")

    if job:
        job.add_log(
            f"✓ Lantmäteriet water: {len(all_features)} features "
            f"(lakes, rivers, wetlands)",
            "success",
        )

    return {"type": "FeatureCollection", "features": all_features}
