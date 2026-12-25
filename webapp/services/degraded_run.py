"""
Degraded runs: a job that finished, but not with the data it was configured for.

A generation is non-fatal by design: when Overpass fails the map still ships,
with no roads; when the national elevation model fails it falls back to 30 m
Copernicus. Before this module both outcomes looked exactly like a clean
success: "Generation Complete", a green log line, and a SETUP_GUIDE that said
"No roads were found in the selected area" (issues #279, #281). The user had no
way to tell a roadless forest from a failed download.

Each entry is raised **where the failure is known** (the Overpass query that
returned nothing, the national fetch that returned no data), never inferred from
counts afterwards: an area with genuinely no roads is a clean run.

Messages are fixed strings from ``_CATALOGUE``. Exception text is deliberately
never interpolated: it can carry request URLs with API keys in them.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# key -> (title, detail). `title` is the one line shown first in the results
# panel and the SETUP_GUIDE banner; `detail` says what it means for this map.
# Detail strings may use {source} / {env_var}, filled only from config values.
_CATALOGUE: dict[str, tuple[str, str]] = {
    "overpass_local_only": (
        "OpenStreetMap data is missing: the local Overpass could not be used",
        "This server asks only its own Overpass (OVERPASS_LOCAL_ONLY), and "
        "that one did not answer or does not cover this area. No public "
        "mirror was asked, so features that come from OpenStreetMap are "
        "missing, road signs and street objects included. Check the local "
        "Overpass, then regenerate.",
    ),
    "roads_unavailable": (
        "Roads could not be downloaded — regenerate",
        "Every OpenStreetMap (Overpass) mirror failed for the road query, so "
        "this map has no road splines and no roads in the surface masks. "
        "The area itself may well have roads. Regenerate to try again.",
    ),
    "buildings_unavailable": (
        "Buildings could not be downloaded — regenerate",
        "Every OpenStreetMap (Overpass) mirror failed for the building query, "
        "so no buildings were placed. Regenerate to try again.",
    ),
    "water_unavailable": (
        "Water could not be downloaded — regenerate",
        "The water query failed, so lakes and rivers are neither carved into "
        "the heightmap nor placed as splines. Regenerate to try again.",
    ),
    "forests_unavailable": (
        "Forests could not be downloaded — regenerate",
        "The forest query failed, so there are no forest splines and no "
        "forest floor masks. Regenerate to try again.",
    ),
    "land_use_unavailable": (
        "Land use could not be downloaded — regenerate",
        "The land use query failed, so farmland and other land use surfaces "
        "are missing from the surface masks. Regenerate to try again.",
    ),
    "water_lm_unavailable": (
        "Water is from OpenStreetMap, not Lantmäteriet — regenerate",
        "Every Lantmäteriet Hydrografi request failed, so lakes, rivers and "
        "wetlands came from OpenStreetMap instead, which is less complete in "
        "Sweden. Regenerate to try Lantmäteriet again.",
    ),
    "water_lm_partial": (
        "Some Lantmäteriet water data is missing — regenerate",
        "Part of the Lantmäteriet Hydrografi download failed, so some lakes, "
        "rivers or wetlands may be missing from this map. Regenerate to try "
        "again.",
    ),
    "land_cover_lm_unavailable": (
        "Forests and land use are from OpenStreetMap, not Lantmäteriet — regenerate",
        "Every Lantmäteriet Marktäcke request failed, so forests and land use "
        "came from OpenStreetMap instead, which is less complete in Sweden. "
        "Regenerate to try Lantmäteriet again.",
    ),
    "land_cover_lm_partial": (
        "Some Lantmäteriet land cover is missing — regenerate",
        "Part of the Lantmäteriet Marktäcke download failed, so some forests, "
        "land use or wetlands may be missing from this map. Regenerate to try "
        "again.",
    ),
    "buildings_lm_unavailable": (
        "Buildings are from OpenStreetMap, not Lantmäteriet — regenerate",
        "The Lantmäteriet Byggnader download failed, so building footprints "
        "came from OpenStreetMap instead, which misses many Swedish buildings "
        "and rarely says what a building is for. Regenerate to try "
        "Lantmäteriet again.",
    ),
    "buildings_lm_refused": (
        "Buildings are from OpenStreetMap: Lantmäteriet Byggnader is not ordered",
        "Lantmäteriet refused the building download for this account, so "
        "building footprints came from OpenStreetMap instead. Order the free "
        "product \"Byggnad Nedladdning, vektor\" for your API user on Geotorget, "
        "then regenerate.",
    ),
    "trees_unavailable": (
        "Single trees and hedges could not be downloaded — regenerate",
        "The OpenStreetMap query for single trees, tree rows and hedges "
        "failed, so none were planted outside the forests. Regenerate to try "
        "again.",
    ),
    "railways_unavailable": (
        "Railways could not be downloaded — regenerate",
        "The OpenStreetMap railway query failed, so this map has no track "
        "bed and no track. The area itself may well have railways. "
        "Regenerate to try again.",
    ),
    "power_unavailable": (
        "Power lines could not be downloaded — regenerate",
        "The OpenStreetMap power-line query failed, so no power lines from "
        "OpenStreetMap were placed. Regenerate to try again.",
    ),
    "barriers_unavailable": (
        "Fences and walls could not be downloaded — regenerate",
        "The OpenStreetMap query for fences, walls, retaining walls and guard "
        "rails failed, so none were laid. The area itself may well have them. "
        "Regenerate to try again.",
    ),
    "aeroways_unavailable": (
        "Runways and taxiways could not be downloaded — regenerate",
        "The OpenStreetMap query for runways and taxiways failed, so none "
        "were built. The area itself may well have an airfield. Regenerate "
        "to try again.",
    ),
    "landmarks_unavailable": (
        "Masts, towers, bus stops and other landmarks could not be downloaded — regenerate",
        "The OpenStreetMap query for masts, towers, boulders, bus stops, water "
        "towers, lighthouses, chimneys, silos, crosses and wells failed, so "
        "none were placed. Regenerate to try again.",
    ),
    "sites_unavailable": (
        "Golf courses, car parks and sports grounds could not be downloaded — regenerate",
        "The OpenStreetMap query for golf course parts, car parks and sports "
        "pitches failed, so they are painted as the land around them. "
        "Regenerate to try again.",
    ),
    "places_unavailable": (
        "Place names could not be downloaded — regenerate",
        "The OpenStreetMap query for named places failed, so the map shows "
        "only the names a national gazetteer gave, if any. Regenerate to try again.",
    ),
    "military_unavailable": (
        "Military areas could not be downloaded — regenerate",
        "The OpenStreetMap query for military areas, bunkers and firing ranges "
        "failed, so no base has its fence, gate or military buildings. "
        "Regenerate to try again.",
    ),
    "dams_unavailable": (
        "Dams could not be downloaded — regenerate",
        "The OpenStreetMap query for dams failed, so no dam embankment was "
        "raised across the water. Regenerate to try again.",
    ),
    "shops_unavailable": (
        "Shops, pubs and kiosks could not be downloaded — regenerate",
        "The OpenStreetMap query for shop, pub, restaurant and kiosk points "
        "failed, so the buildings they stand in kept their plain prefab and no "
        "free-standing kiosk was placed. Regenerate to try again.",
    ),
    "satellite_not_reprojected": (
        "Satellite image may be offset from the terrain — regenerate",
        "The satellite image could not be warped onto the terrain grid, so it "
        "was kept in latitude and longitude and can sit tens of metres off "
        "the roads and the heightmap. Regenerate to try again.",
    ),
    "surface_blocks_saturated": (
        "Some terrain blocks have more than 5 surfaces",
        "{count} of {total} terrain blocks still hold more than the 5 "
        "surfaces Enfusion allows in one block after the automatic merge.{merge} "
        "Workbench warns about them when the surface masks are imported; "
        "merge surfaces there as SETUP_GUIDE.md describes. Regenerating "
        "gives the same result.",
    ),
    "satellite_fallback": (
        "Satellite image is not the Lantmäteriet orthophoto — regenerate",
        "The Lantmäteriet STAC Bild orthophoto (0.16 m) failed, so the "
        "satellite image came from {source} instead, which is much coarser. "
        "Regenerate to try the orthophoto again.",
    ),
    "satellite_fallback_mml": (
        "Satellite image is not the Maanmittauslaitos orthophoto — regenerate",
        "The Finnish orthophoto (Maanmittauslaitos, 0.5–1 m) failed, so the "
        "satellite image came from {source} instead, which is much coarser. "
        "Regenerate to try the orthophoto again.",
    ),
    "building_pads_unavailable": (
        "Plots were not levelled: base-game houses used — regenerate",
        "The step that levels the ground under buildings did not run, so the "
        "regional houses, which need a level plot, were replaced by the base "
        "game's buildings. Regenerate to try again.",
    ),
    "trees_not_planted": (
        "Forests have no trees: planting did not run — regenerate",
        "The step that plants the forests did not run, so the vegetation "
        "layer holds the forest outlines and their empty generators and "
        "no trees. Regenerate to try again.",
    ),
    "trees_partly_planted": (
        "Some forests have no trees: {count} could not be planted",
        "Planting raised an error for {count} forest(s), most likely an "
        "outline the generator could not repair; those forests keep their "
        "outline and an empty generator, the others are planted. The log "
        "names each one.",
    ),
    "trees_thinned": (
        "Forests are thinned: the map is over its tree budget",
        "The forests of this map would hold more than {limit} trees and "
        "bushes, the most a generated project is given, so every forest "
        "was planted at {share} of its usual density. Regenerating gives "
        "the same result; a smaller area is planted at full density.",
    ),
    "trees_budget_spent": (
        "Forests have no trees: the map is over its tree budget",
        "The hedges, tree rows, single trees, gardens, farm yards, forest "
        "edges and shrub lines of this map, which are never thinned, take "
        "all of the {limit} trees and bushes a generated project is given, "
        "so the forests keep their outlines and generators but no trees. "
        "Regenerating gives the same result; a smaller area plants its "
        "forests.",
    ),
    "stones_not_placed": (
        "No stones were scattered: the step failed — regenerate",
        "The step that scatters stones over forest, fell, bare rock, grass "
        "and shores raised an error, so the map has no stones.layer. The "
        "server log has the error. Regenerate to try again.",
    ),
    "stones_thinned": (
        "Stones are thinned: the map is over its stone budget",
        "The land of this map would hold more than {limit} stones, the most "
        "a generated project is given, so the densest zones were thinned "
        "first (Lantmäteriet's Blockig mark), then every class. Regenerating "
        "gives the same result.",
    ),
    "blockig_unreadable": (
        "Lantmäteriet's Blockig mark file could not be read",
        "The file in the user geodata folder (USER_GEODATA_DIR) is there but "
        "could not be read, so this map has no dense block fields; the "
        "stones follow the land classes alone. Download mark_sverige.zip "
        "again from Geotorget and replace it (TROUBLESHOOTING.md).",
    ),
    "lm_trails_unreadable": (
        "Lantmäteriet's paths and tractor roads could not be read",
        "The kommunikation_sverige file in the user geodata folder "
        "(USER_GEODATA_DIR) is there but could not be read, so this map has "
        "the paths and tracks of OpenStreetMap only. Download "
        "kommunikation_sverige.zip again from Geotorget and replace it "
        "(docs/setup.md, user geodata).",
    ),
    "lm_masts_unreadable": (
        "Lantmäteriet's mast file could not be read",
        "The byggnadsverk_sverige file in the user geodata folder "
        "(USER_GEODATA_DIR) is there but could not be read, so this map has "
        "only the masts OpenStreetMap maps. Download byggnadsverk_sverige.zip "
        "again from Geotorget and replace it.",
    ),
    "lm_bar_gates_unreadable": (
        "Lantmäteriet's road barriers could not be read",
        "The kommunikation_sverige file in the user geodata folder "
        "(USER_GEODATA_DIR) is there but could not be read, so this map has "
        "bar gates only where OpenStreetMap maps one. Download "
        "kommunikation_sverige.zip again from Geotorget and replace it.",
    ),
    "stream_beds_unavailable": (
        "Rivers and streams have no bed — regenerate",
        "The step that carves river and stream beds along the ground failed, "
        "so streams lie on the ground as it is, with no channel. Regenerate "
        "to try again.",
    ),
    "path_fords_unavailable": (
        "Paths cross streams on unshaped ground — regenerate",
        "The step that finds where paths go through small streams failed, so "
        "no ford was shaped: a path may hang over a stream's bed or lie under "
        "its banks there, and a path bridge keeps its road generator's "
        "terrain flattening. Regenerate to try again.",
    ),
    "river_water_unavailable": (
        "Streams and rivers have no water — regenerate",
        "The step that finds where streams, rivers and canals hold water "
        "failed, so they are written as bare splines with no water (lakes "
        "are not affected). Regenerate to try again.",
    ),
    "road_bed_unavailable": (
        "The ground under roads was not levelled — regenerate",
        "The step that levels the ground under roads failed, so roads may lie "
        "below the ground beside them, with grass growing through. Regenerate "
        "to try again.",
    ),
    "road_ditches_unavailable": (
        "Roads have no ditches — regenerate",
        "The step that cuts ditches beside rural roads failed, so the ground "
        "under roads was levelled without them. Regenerate to try again.",
    ),
    "field_ditches_unavailable": (
        "Crop fields have no ditches between them — regenerate",
        "The step that cuts ditches between neighbouring crop fields failed, "
        "so the fields meet without one. Regenerate to try again.",
    ),
    "stream_culverts_unavailable": (
        "Roads dip into the streams they cross — regenerate",
        "The step that finds where roads cross ditches and streams failed, so "
        "the road dips into each stream instead of running on over a pipe, "
        "and no culvert was laid. Regenerate to try again.",
    ),
    "culvert_mouths_not_narrowed": (
        "Streams are not narrowed at the large culverts — regenerate",
        "The step that narrows a stream's bed to the mouth of a 2 m pipe "
        "failed, so the stream meets the pipe at its full width. Regenerate "
        "to try again.",
    ),
    "road_bridges_unavailable": (
        "Roads on bridges have no deck — regenerate",
        "The step that lays concrete bridge decks over the ways OpenStreetMap "
        "tags as a bridge failed, so those roads dip into the valley, the "
        "water or the cutting under them. Regenerate to try again.",
    ),
    "culverts_unavailable": (
        "Ditch entrances and stream crossings have no pipes — regenerate",
        "The step that lays a concrete pipe under each field and forest "
        "entrance across the ditches, and under each road over a stream, "
        "failed, so they have none. Regenerate to try again.",
    ),
    "power_nve_unavailable": (
        "Power lines are from OpenStreetMap only — regenerate",
        "The NVE power-line download failed, so lines OpenStreetMap does not "
        "map are missing from this map. Regenerate to try again.",
    ),
    "power_topografi_unavailable": (
        "Power lines are from OpenStreetMap only — update the image",
        "The bundled Lantmäteriet Topografi 50 power-line file could not be "
        "read, so lines OpenStreetMap does not map are missing from this map. "
        "The image is incomplete: pull it again.",
    ),
    "fields_sjv_unavailable": (
        "Field crops are not from Jordbruksverket — regenerate",
        "Every Jordbruksverket field download failed, so fields have no crop "
        "types and pastures are not told apart from fields. Regenerate to try "
        "again.",
    ),
    "land_cover_worldcover_unavailable": (
        "Land cover gaps are not filled from ESA WorldCover — regenerate",
        "ESA WorldCover could not be read, so land cover comes from OpenStreetMap "
        "alone: where OSM maps no forest, field or wetland, the ground stays grass "
        "and no trees are planted. Regenerate to try again.",
    ),
    "forest_stages_unavailable": (
        "Clear-cuts and young forest are made up, not real — regenerate",
        "Naturvårdsverket's land cover or Skogsstyrelsen's fellings could not "
        "be read, so the young and clear-felled stands in the forests are "
        "spread by rule instead of standing where they do in reality. "
        "Regenerate to try again.",
    ),
    "forest_types_unavailable": (
        "Pine, spruce and birch forest are not told apart — regenerate",
        "Naturvårdsverket's land cover could not be read, so every forest is "
        "planted as Marktäcke outlines it: one mix for all conifer and mixed "
        "forest. Regenerate to try again.",
    ),
    "fields_sjv_partial": (
        "Some Jordbruksverket field data is missing — regenerate",
        "Part of the Jordbruksverket download (field blocks, crop parcels or "
        "the meadow inventory) failed, so some fields may have the wrong look. "
        "Regenerate to try again.",
    ),
    "elevation_fallback": (
        "Heightmap is 30 m data, not the national model",
        "{source} did not return data, so the heightmap was built from 30 m "
        "Copernicus data instead. Terrain detail smaller than 30 m is missing. "
        "Regenerate to try the national model again.",
    ),
    "elevation_abroad_missing": (
        "The land across the border has no real heights — regenerate",
        "The national elevation model stops near the border, and Copernicus, "
        "which covers the neighbour's side, did not answer. The heights at the "
        "border are drawn out over that side instead. Regenerate to try again.",
    ),
    "elevation_truncated": (
        "Heightmap is 30 m data, not the national model",
        "{source} returned incomplete data, so the heightmap was built from "
        "30 m Copernicus data instead. Terrain detail smaller than 30 m is "
        "missing. Regenerate to try the national model again.",
    ),
    "elevation_no_credential": (
        "Heightmap is 30 m data, not the national model",
        "{source} needs a credential and {env_var} is not set, so the "
        "heightmap was built from 30 m Copernicus data instead. Add "
        "{env_var} to your .env, restart the container and regenerate.",
    ),
}

# Feature categories osm_service fetches; each has a `<category>_unavailable`.
# Trees, railways and power joined the merged query later (#316, #355, #361)
# and went without one until #395 (audit L8).
FEATURE_CATEGORIES = (
    "roads", "buildings", "water", "forests", "land_use",
    "trees", "railways", "power", "barriers", "aeroways", "landmarks",
    "places", "sites", "military", "shops", "dams",
)


def entry(key: str, **fields: str) -> dict:
    """Build one degradation record. Unknown keys raise: they are code bugs."""
    title, detail = _CATALOGUE[key]
    return {"key": key, "title": title, "detail": detail.format(**fields)}


def mark(job, key: str, **fields: str) -> Optional[dict]:
    """
    Record a degradation on ``job`` (once per key) and log it as a warning.

    Duck-typed on purpose: osm_service and elevation_service are handed many
    kinds of job object in tests, and a job without a ``degradations`` list is
    simply not tracked. Never raises — a degraded run must not become a
    failed one because the bookkeeping broke.
    """
    if job is None:
        return None
    entries = getattr(job, "degradations", None)
    if not isinstance(entries, list):
        return None
    try:
        record = entry(key, **fields)
    except Exception:  # noqa: BLE001 - bookkeeping must never abort a run
        logger.exception(f"Degraded-run entry {key!r} could not be built")
        return None
    if any(e.get("key") == key for e in entries):
        return None
    entries.append(record)
    logger.warning(f"Degraded run: {record['title']}")
    add_log = getattr(job, "add_log", None)
    if callable(add_log):
        add_log(f"⚠ {record['title']}", "warning")
    return record


# Which "Features to Generate" toggle (job.options["features"]) asks for each
# category. Land use only feeds the surface masks (farmland, meadow, sand).
CATEGORY_TOGGLE = {
    "roads": "roads",
    "water": "water",
    "forests": "forests",
    "buildings": "buildings",
    "land_use": "surface_masks",
    # Single trees and hedges are planted with the vegetation (#316).
    "trees": "forests",
    # Railways have no toggle: the bed is always laid (#355).
    "railways": "railways",
    "power": "power_lines",
    # Barriers, aeroways and landmarks have no toggle (#389, #390): always requested.
    "barriers": "barriers",
    "aeroways": "aeroways",
    "landmarks": "landmarks",
    # #490: place names have no toggle; always requested.
    "places": "places",
    # #565: golf course parts, car parks and pitches feed the surface masks.
    "sites": "surface_masks",
    # Military areas have no toggle; always requested.
    "military": "military",
    # #578: shop and amenity points only change buildings.
    "shops": "buildings",
    # #605: dams are built into the terrain; no toggle of their own.
    "dams": "dams",
}


def category_requested(job, category: str) -> bool:
    """Did the user ask for ``category``? Missing toggles count as yes.

    The pipeline fetches every category whatever the toggles say, so a failed
    query for one the user switched off must not turn a clean run into
    "Completed with warnings" over data they never asked for.
    """
    options = getattr(job, "options", None)
    features = options.get("features") if isinstance(options, dict) else None
    if not isinstance(features, dict):
        return True
    toggle = CATEGORY_TOGGLE.get(category, category)
    return features.get(toggle, True) is not False


def mark_if_requested(job, key: str, *categories: str) -> Optional[dict]:
    """Mark ``key`` if the job asked for at least one of ``categories``.

    For a source that feeds several features: Lantmäteriet Marktäcke feeds
    both forests and land use, so its failure matters if either is on.
    """
    if any(category_requested(job, c) for c in categories):
        return mark(job, key)
    return None


def unmark(job, key: str) -> bool:
    """Withdraw ``key`` from ``job`` when another source covered the loss
    (#397: Lantmäteriet's buildings after a failed OSM building query).
    Returns whether an entry was removed. Never raises."""
    entries = getattr(job, "degradations", None)
    if not isinstance(entries, list):
        return False
    kept = [e for e in entries if e.get("key") != key]
    removed = len(kept) != len(entries)
    entries[:] = kept
    return removed


def mark_category_unavailable(job, category: str) -> None:
    """The OSM fetch for ``category`` failed outright (not: returned zero)."""
    if category in FEATURE_CATEGORIES and category_requested(job, category):
        mark(job, f"{category}_unavailable")
