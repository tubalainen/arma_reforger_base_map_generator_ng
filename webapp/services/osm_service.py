"""
OpenStreetMap data extraction service via Overpass API.

Extracts roads, water bodies, forests, buildings, and land use
features from OpenStreetMap using the Overpass API.

Uses a pool of public Overpass mirrors for resilience. Planet mirrors all
serve identical OSM data; regional mirrors hold only one country's extract
and are therefore gated on the detected country (asking a Swiss-only mirror
about Sweden returns 200 OK with zero elements, which is indistinguishable
from "this area has no roads").

Before each batch of feature queries a cheap pre-flight probe ranks the
mirrors by live latency and reads their advertised slot budget, so the
fastest healthy one is tried first and we stay inside its concurrency limit
instead of 504-ing ourselves (issue #168).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from datetime import datetime
from typing import Optional

import httpx

from config import (
    OVERPASS_ENDPOINTS, OVERPASS_TIMEOUT, OVERPASS_HTTP_TIMEOUT,
    OVERPASS_PROBE_TIMEOUT, OVERPASS_RETRY_HTTP_TIMEOUT,
    OVERPASS_MERGED_TIMEOUT, OVERPASS_MERGED_HTTP_TIMEOUT,
    OVERPASS_REGIONAL_ENDPOINTS,
    overpass_planet_endpoints, overpass_status_url,
)
from config.roads import (
    ROAD_CLASS_RANK, ROAD_LINE_ONLY_CLASSES, ROAD_RANK_DEFAULT,
    ROAD_UNKNOWN_CLASS, ROAD_UNKNOWN_CLASS_FALLBACK,
    ROAD_UNLISTED_BRIDGE_EXPECTED, ROAD_UNLISTED_BRIDGE_MAX_IDS,
)
from config.power_lines import LINE_VALUES as POWER_LINE_VALUES
from config.power_lines import SUPPORT_VALUES as POWER_SUPPORT_VALUES
from config.power_lines import SUBSTATION_VALUE as POWER_SUBSTATION
from config.power_lines import TRANSFORMER_VALUE as POWER_TRANSFORMER
from config.barriers import BARRIER_OPENING_VALUES, BARRIER_WAY_VALUES
from config.railways import RAILWAY_VALUES
from config.sites import (
    AMENITY_AREA_TYPES as _SITE_AMENITY_TYPES,
    GOLF_AREA_TYPES as _GOLF_AREA_TYPES,
    GOLF_CARTPATH, GOLF_CARTPATH_HIGHWAY, GOLF_CARTPATH_SURFACE,
    GOLF_WATER_VALUES, PARKING_NOT_ON_GROUND, SITE_LANDUSE_VALUES, SITE_LEISURE_VALUES,
    PEDESTRIAN_AREA_HIGHWAY, PEDESTRIAN_AREA_TYPE,
)
from config.military import MILITARY_LANDUSE, MILITARY_POINT_VALUES
from config.buildings import SHOP_GROUP_FROM_AMENITY, shop_group_of
from config.landmarks import (
    AEROWAY_AREA_VALUES, AEROWAY_WAY_VALUES, LANDMARK_AEROWAY_VALUES, LANDMARK_MAN_MADE_VALUES, LANDMARK_NATURAL_VALUES,
    LANDMARK_BUS_PLATFORM_VALUE, LANDMARK_HIGHWAY_NODE_VALUES, LANDMARK_HISTORIC_VALUES,
)
from config.place_names import (
    OSM_LANDUSE_KINDS as _PLACE_LANDUSE_KINDS,
    OSM_NATURAL_KINDS as _PLACE_NATURAL_KINDS,
    OSM_PLACE_KINDS as _PLACE_KINDS,
)
from config.overpass_local import (
    LocalOverpassConfigError, local_countries, local_enabled, local_only,
    local_region,
)
from services import overpass_cache
from services.degraded_run import mark, mark_category_unavailable
from services.overpass_local import local_endpoint_if_ready, overpass_error, probe_query
from services.utils.geo import bbox_to_overpass_str
from services.utils.geojson import (
    extract_coords_from_geometry,
    close_ring,
    make_polygon_or_multi,
    polygons_from_relation,
)

logger = logging.getLogger(__name__)

USER_AGENT = "ArmaReforgerMapGenerator/1.0"


def _polygon_to_overpass_poly(coords: list[list[float]]) -> str:
    """
    Convert polygon coordinates to Overpass poly filter string.
    Coords are [lng, lat] pairs. Overpass wants 'lat lon lat lon ...'
    """
    parts = []
    for lng, lat in coords:
        parts.append(f"{lat} {lng}")
    return " ".join(parts)


def _bbox_to_overpass(bbox: dict) -> str:
    """Convert bbox dict to Overpass bbox string (south,west,north,east)."""
    return bbox_to_overpass_str(bbox)


def _endpoint_label(endpoint) -> str:
    """Short human-readable label for an endpoint dict or bare URL."""
    if isinstance(endpoint, dict):
        return endpoint.get("label") or _endpoint_label(endpoint["url"])
    try:
        from urllib.parse import urlparse
        return urlparse(endpoint).hostname or endpoint
    except Exception:
        return endpoint


def _as_endpoint(endpoint) -> dict:
    """Normalise a bare URL into the endpoint dict shape used internally."""
    if isinstance(endpoint, dict):
        return endpoint
    return {"url": endpoint, "label": _endpoint_label(endpoint), "slots": 2}


# ---------------------------------------------------------------------------
# Feature selectors
# ---------------------------------------------------------------------------
# Defined once and shared by the merged query, the per-category fallback
# queries, and the client-side classifier. Keeping a single source of truth is
# what makes "one merged query split client-side" provably equivalent to five
# separate queries — the classifier below mirrors these selectors exactly.

_ROAD_VALUES = (
    "motorway|motorway_link|trunk|trunk_link|primary|primary_link|"
    "secondary|secondary_link|tertiary|tertiary_link|residential|"
    "unclassified|service|track|path|footway|cycleway|bridleway|living_street"
    # A road of a class the mapper did not know. Fetched, then given the
    # class of the road it is part of (resolve_unknown_road_classes).
    f"|{ROAD_UNKNOWN_CLASS}"
)
_WATERWAY_VALUES = "river|stream|canal|ditch|drain"
_LANDUSE_VALUES = (
    "farmland|meadow|orchard|vineyard|residential|industrial|commercial|"
    "retail|quarry|cemetery|allotments|recreation_ground|military|farmyard"
)
_LEISURE_VALUES = "park|garden|pitch|playground|golf_course"
_NATURAL_LANDUSE_VALUES = "beach|sand|bare_rock|scree|grassland|fell"
# #878: of those, the ones fetched as multipolygon relations too: a rock with
# woods or water in it is drawn as one.
_NATURAL_ROCK_VALUES = "bare_rock|scree"
# #355: the railways that get a bed. Razed, proposed and construction lines
# are left out by the selector itself.
_RAILWAY_VALUES = "|".join(RAILWAY_VALUES)
# #361: overhead power lines, and the towers and poles that carry them.
_POWER_LINE_VALUES = "|".join(POWER_LINE_VALUES)
_POWER_SUPPORT_VALUES = "|".join(POWER_SUPPORT_VALUES)
# #389: fences, walls, retaining walls and guard rails, and the openings in them.
_BARRIER_WAY_VALUES = "|".join(BARRIER_WAY_VALUES)
_BARRIER_OPENING_VALUES = "|".join(BARRIER_OPENING_VALUES)
_AEROWAY_VALUES = "|".join(AEROWAY_WAY_VALUES)
_AEROWAY_AREA_VALUES = "|".join(AEROWAY_AREA_VALUES)
_LANDMARK_AEROWAY_VALUES = "|".join(LANDMARK_AEROWAY_VALUES)
_LANDMARK_MAN_MADE_VALUES = "|".join(LANDMARK_MAN_MADE_VALUES)
_LANDMARK_NATURAL_VALUES = "|".join(LANDMARK_NATURAL_VALUES)
_LANDMARK_HISTORIC_VALUES = "|".join(LANDMARK_HISTORIC_VALUES)
_LANDMARK_HIGHWAY_NODE_VALUES = "|".join(LANDMARK_HIGHWAY_NODE_VALUES)
# #490: named places. Points for places and peaks; areas (label at the pole
# of inaccessibility) for islands, lakes, bays, woods and named fields.
_PLACE_NODE_VALUES = "|".join(_PLACE_KINDS)
_PLACE_AREA_VALUES = "island|islet|archipelago|locality"
_PLACE_NATURAL_VALUES = "|".join(_PLACE_NATURAL_KINDS)
_PLACE_NATURAL_RELATION_VALUES = "water|bay|strait|wood|wetland|peninsula"
_PLACE_LANDUSE_VALUES = "|".join(_PLACE_LANDUSE_KINDS)
# #565: golf course parts, car parks, sports pitches and tracks, cemeteries.
_GOLF_AREA_VALUES = "|".join([*_GOLF_AREA_TYPES, *GOLF_WATER_VALUES])
_SITE_LEISURE_VALUES = "|".join(SITE_LEISURE_VALUES)
_SITE_LANDUSE_VALUES = "|".join(SITE_LANDUSE_VALUES)
_PARKING_NOT_ON_GROUND = "|".join(PARKING_NOT_ON_GROUND)
# Military areas: the bases (landuse) and the objects placed in them.
_MILITARY_POINT_VALUES = "|".join(MILITARY_POINT_VALUES)
# #578: the amenities that are a shop, a pub, a restaurant or a snack bar.
_SHOP_AMENITY_VALUES = "|".join(sorted(SHOP_GROUP_FROM_AMENITY))

# #584: road classes built only as a line (a pedestrian street); the same
# value with `area=yes` is a square. Mirrored by is_road_way.
_ROAD_LINE_ONLY_SELECTORS = [
    f'way["highway"="{value}"]["area"!="yes"];' for value in ROAD_LINE_ONLY_CLASSES
]

# #570: bridges on ways whose highway value is not in the list above. Asked
# for only to be reported (note_unlisted_bridges), never built: the roads
# classifier does not claim them. `["highway"]` first, or `!~` would match a
# way with no highway tag (a railway bridge). Mirrored by is_unlisted_bridge.
# It also fetches the bridges of ROAD_LINE_ONLY_CLASSES, lines and areas: a
# line is a road (is_road_way), a square on a bridge is still reported.
_UNLISTED_BRIDGE_SELECTOR = (
    f'way["highway"]["highway"!~"^({_ROAD_VALUES})$"]["bridge"]["bridge"!="no"];'
)

CATEGORY_SELECTORS: dict[str, list[str]] = {
    "roads": [
        f'way["highway"~"^({_ROAD_VALUES})$"];',
        *_ROAD_LINE_ONLY_SELECTORS,
        _UNLISTED_BRIDGE_SELECTOR,
    ],
    "water": [
        'way["natural"="water"];',
        'relation["natural"="water"];',
        f'way["waterway"~"^({_WATERWAY_VALUES})$"];',
        'way["natural"="coastline"];',
        'way["natural"="wetland"];',
        'relation["natural"="wetland"];',
    ],
    "forests": [
        'way["natural"="wood"];',
        'relation["natural"="wood"];',
        'way["landuse"="forest"];',
        'relation["landuse"="forest"];',
        'way["natural"="scrub"];',
        'way["natural"="heath"];',
        'relation["natural"="scrub"];',
        'relation["natural"="heath"];',
    ],
    # Trees that are not a forest (#316): single trees, tree rows and hedges.
    # Points and lines, kept apart from the forest polygons that the surface
    # masks and the forest splines read.
    "trees": [
        'node["natural"="tree"];',
        'way["natural"="tree_row"];',
        'way["barrier"="hedge"];',
    ],
    "buildings": [
        'way["building"];',
        'relation["building"];',
    ],
    "land_use": [
        f'way["landuse"~"^({_LANDUSE_VALUES})$"];',
        f'relation["landuse"~"^({_LANDUSE_VALUES})$"];',
        f'way["leisure"~"^({_LEISURE_VALUES})$"];',
        f'way["natural"~"^({_NATURAL_LANDUSE_VALUES})$"];',
        f'relation["natural"~"^({_NATURAL_ROCK_VALUES})$"];',
    ],
    # #355: railway lines. A map without one is left exactly as it was: the
    # pipeline drops the category when it comes back empty.
    "railways": [
        f'way["railway"~"^({_RAILWAY_VALUES})$"];',
    ],
    # #361: power lines with their supports. The nodes say which vertex of a
    # line is a real tower or pole. Dropped like the railways when empty.
    "power": [
        f'way["power"~"^({_POWER_LINE_VALUES})$"];',
        f'node["power"~"^({_POWER_SUPPORT_VALUES})$"];',
        # #369: substations (fence ways and nodes) and transformers, where
        # lines end or step down.
        f'way["power"="{POWER_SUBSTATION}"];',
        f'node["power"~"^({POWER_SUBSTATION}|{POWER_TRANSFORMER})$"];',
    ],
    # #389: barrier lines and the gates in them. Dropped like the railways
    # when empty. Hedges stay in "trees" (#316).
    "barriers": [
        f'way["barrier"~"^({_BARRIER_WAY_VALUES})$"];',
        f'node["barrier"~"^({_BARRIER_OPENING_VALUES})$"];',
    ],
    # #390: runways and taxiways. They join the road network
    # (services.aeroways); dropped like the railways when empty.
    "aeroways": [
        f'way["aeroway"~"^({_AEROWAY_VALUES})$"];',
        # #424: the aerodrome outline; #452/#425: aprons. Both as areas.
        f'way["aeroway"~"^({_AEROWAY_AREA_VALUES})$"];',
        f'relation["aeroway"~"^({_AEROWAY_AREA_VALUES})$"];',
    ],
    # #390: masts and towers, and single boulders: points placed as base-game
    # prefabs (services.landmarks). A way is placed at its middle.
    "landmarks": [
        f'node["man_made"~"^({_LANDMARK_MAN_MADE_VALUES})$"];',
        f'way["man_made"~"^({_LANDMARK_MAN_MADE_VALUES})$"];',
        f'node["natural"~"^({_LANDMARK_NATURAL_VALUES})$"];',
        f'way["natural"~"^({_LANDMARK_NATURAL_VALUES})$"];',
        # #424: control towers.
        f'node["aeroway"~"^({_LANDMARK_AEROWAY_VALUES})$"];',
        f'way["aeroway"~"^({_LANDMARK_AEROWAY_VALUES})$"];',
        # Forest decoration phase 2: hunting stands, placed as deer stands
        # by services.forest_furniture (extra input to its rule).
        'node["amenity"="hunting_stand"];',
        'way["amenity"="hunting_stand"];',
        # #567: wayside crosses and shrines, and bus stops (nodes only).
        f'node["historic"~"^({_LANDMARK_HISTORIC_VALUES})$"];',
        f'way["historic"~"^({_LANDMARK_HISTORIC_VALUES})$"];',
        f'node["highway"~"^({_LANDMARK_HIGHWAY_NODE_VALUES})$"];',
        f'node["public_transport"="{LANDMARK_BUS_PLATFORM_VALUE}"]["bus"="yes"];',
    ],
    # #490: named places for the map's labels (services.place_names). Only
    # named elements; the water and wood areas are in the water and forest
    # queries already, so the merged query costs little more.
    "places": [
        f'node["place"~"^({_PLACE_NODE_VALUES})$"]["name"];',
        f'way["place"~"^({_PLACE_AREA_VALUES})$"]["name"];',
        f'relation["place"~"^({_PLACE_AREA_VALUES})$"]["name"];',
        f'node["natural"~"^({_PLACE_NATURAL_VALUES})$"]["name"];',
        f'way["natural"~"^({_PLACE_NATURAL_VALUES})$"]["name"];',
        f'relation["natural"~"^({_PLACE_NATURAL_RELATION_VALUES})$"]["name"];',
        f'way["landuse"~"^({_PLACE_LANDUSE_VALUES})$"]["name"];',
    ],
    # #565: areas with a surface of their own, fetched in every country
    # (Lantmäteriet's land cover has none of them) and merged into the land
    # use by services.sites.merge_sites. Golf water hazards become water and
    # untagged cart paths gravel paths there.
    "sites": [
        f'way["golf"~"^({_GOLF_AREA_VALUES})$"];',
        f'relation["golf"~"^({_GOLF_AREA_VALUES})$"];',
        f'way["golf"="{GOLF_CARTPATH}"][!"highway"];',
        f'way["leisure"~"^({_SITE_LEISURE_VALUES})$"];',
        f'relation["leisure"~"^({_SITE_LEISURE_VALUES})$"];',
        f'way["landuse"~"^({_SITE_LANDUSE_VALUES})$"];',
        f'relation["landuse"~"^({_SITE_LANDUSE_VALUES})$"];',
        'way["amenity"="grave_yard"];',
        'relation["amenity"="grave_yard"];',
        f'way["amenity"="parking"]["parking"!~"^({_PARKING_NOT_ON_GROUND})$"];',
        f'relation["amenity"="parking"]["parking"!~"^({_PARKING_NOT_ON_GROUND})$"];',
        # #584: pedestrian squares, paved; their streets are roads.
        f'way["highway"="{PEDESTRIAN_AREA_HIGHWAY}"]["area"="yes"];',
        f'relation["highway"="{PEDESTRIAN_AREA_HIGHWAY}"]["type"="multipolygon"];',
    ],
    # Military areas (plan 5 C): the bases (services.military fences them,
    # gates them and turns their buildings military), and bunkers and
    # firing ranges. A map without any is left as it was: the category is
    # dropped when it comes back empty. Fetched apart from land_use, which
    # Sweden takes from Marktäcke.
    "military": [
        f'way["landuse"="{MILITARY_LANDUSE}"];',
        f'relation["landuse"="{MILITARY_LANDUSE}"];',
        f'node["military"~"^({_MILITARY_POINT_VALUES})$"];',
        f'way["military"~"^({_MILITARY_POINT_VALUES})$"];',
        f'relation["military"~"^({_MILITARY_POINT_VALUES})$"];',
    ],
    # #578: shop and amenity nodes. One inside a building tells which shop
    # it is (services.shops); a kiosk or snack bar standing free gets a
    # booth. Outlines with these tags are in "buildings" already. Dropped
    # like the military areas when empty.
    "shops": [
        'node["shop"];',
        f'node["amenity"~"^({_SHOP_AMENITY_VALUES})$"];',
    ],
    # #605: dams, as a line across the water or as an area. Raised as an
    # embankment in the heightmap (services.dams). Ways only: a dam node has
    # no line to build along. Dropped like the shops when empty.
    "dams": [
        'way["waterway"="dam"];',
    ],
}

ALL_CATEGORIES = tuple(CATEGORY_SELECTORS)

_ROAD_SET = set(_ROAD_VALUES.split("|"))
_ROAD_LINE_ONLY_SET = set(ROAD_LINE_ONLY_CLASSES)


def is_road_way(tags: dict) -> bool:
    """Is a way with ``tags`` built as a road: a highway value of the road
    query, or a pedestrian street that is a line, not a square (#584,
    ``ROAD_LINE_ONLY_CLASSES``)? Mirrors the road selectors."""
    highway = tags.get("highway", "")
    if highway in _ROAD_SET:
        return True
    return highway in _ROAD_LINE_ONLY_SET and tags.get("area", "") != "yes"
_WATERWAY_SET = set(_WATERWAY_VALUES.split("|"))
_LANDUSE_SET = set(_LANDUSE_VALUES.split("|"))
_LEISURE_SET = set(_LEISURE_VALUES.split("|"))
_NATURAL_LANDUSE_SET = set(_NATURAL_LANDUSE_VALUES.split("|"))
_NATURAL_ROCK_SET = set(_NATURAL_ROCK_VALUES.split("|"))
_RAILWAY_SET = set(RAILWAY_VALUES)
_POWER_LINE_SET = set(POWER_LINE_VALUES)
_POWER_SUPPORT_SET = set(POWER_SUPPORT_VALUES)
_POWER_STATION_NODE_SET = {POWER_SUBSTATION, POWER_TRANSFORMER}
_BARRIER_WAY_SET = set(BARRIER_WAY_VALUES)
_BARRIER_OPENING_SET = set(BARRIER_OPENING_VALUES)
_AEROWAY_SET = set(AEROWAY_WAY_VALUES)
_AEROWAY_AREA_SET = set(AEROWAY_AREA_VALUES)
_LANDMARK_AEROWAY_SET = set(LANDMARK_AEROWAY_VALUES)
_LANDMARK_MAN_MADE_SET = set(LANDMARK_MAN_MADE_VALUES)
_LANDMARK_NATURAL_SET = set(LANDMARK_NATURAL_VALUES)
_LANDMARK_HISTORIC_SET = set(LANDMARK_HISTORIC_VALUES)
_LANDMARK_HIGHWAY_NODE_SET = set(LANDMARK_HIGHWAY_NODE_VALUES)
_PLACE_NODE_SET = set(_PLACE_KINDS)
_PLACE_AREA_SET = set(_PLACE_AREA_VALUES.split("|"))
_PLACE_NATURAL_SET = set(_PLACE_NATURAL_KINDS)
_PLACE_NATURAL_RELATION_SET = set(_PLACE_NATURAL_RELATION_VALUES.split("|"))
_PLACE_LANDUSE_SET = set(_PLACE_LANDUSE_KINDS)
_GOLF_AREA_SET = set(_GOLF_AREA_VALUES.split("|"))
_SITE_LEISURE_SET = set(SITE_LEISURE_VALUES)
_SITE_LANDUSE_SET = set(SITE_LANDUSE_VALUES)
_PARKING_NOT_ON_GROUND_SET = set(PARKING_NOT_ON_GROUND)


def _is_pedestrian_area(elem_type: str, tags: dict) -> bool:
    """A pedestrian square (#584): ``highway=pedestrian`` as a way with
    ``area=yes`` or a multipolygon relation. What the ``sites`` selectors
    for it fetch; never a road (``is_road_way``)."""
    if tags.get("highway", "") != PEDESTRIAN_AREA_HIGHWAY:
        return False
    if elem_type == "way":
        return tags.get("area", "") == "yes"
    return elem_type == "relation" and tags.get("type", "") == "multipolygon"


def _is_ground_parking(tags: dict) -> bool:
    """``amenity=parking`` on the ground (not under it, in a building or on
    a roof): what the ``sites`` selector's ``parking!~`` filter keeps."""
    return (
        tags.get("amenity", "") == "parking"
        and tags.get("parking", "") not in _PARKING_NOT_ON_GROUND_SET
    )
_MILITARY_POINT_SET = set(MILITARY_POINT_VALUES)
_SHOP_AMENITY_SET = set(SHOP_GROUP_FROM_AMENITY)


def _matches_category(category: str, elem_type: str, tags: dict) -> bool:
    """Does this element match `category`'s Overpass selectors?

    One element can match several categories (a `building=yes` way that is also
    `landuse=retail`, say). The five separate queries returned it in both
    result sets, so the classifier must too — anything else would silently
    change the feature counts and the downstream surface masks.
    """
    natural = tags.get("natural", "")
    landuse = tags.get("landuse", "")

    if category == "roads":
        return elem_type == "way" and is_road_way(tags)

    if category == "water":
        if elem_type == "way":
            return (
                natural in ("water", "coastline", "wetland")
                or tags.get("waterway", "") in _WATERWAY_SET
            )
        if elem_type == "relation":
            return natural in ("water", "wetland")
        return False

    if category == "forests":
        return elem_type in ("way", "relation") and (
            natural in ("wood", "scrub", "heath") or landuse == "forest"
        )

    if category == "trees":
        if elem_type == "node":
            return natural == "tree"
        return elem_type == "way" and (
            natural == "tree_row" or tags.get("barrier", "") == "hedge"
        )

    if category == "buildings":
        return elem_type in ("way", "relation") and "building" in tags

    if category == "land_use":
        if elem_type == "relation":
            return landuse in _LANDUSE_SET or natural in _NATURAL_ROCK_SET
        if elem_type == "way":
            return (
                landuse in _LANDUSE_SET
                or tags.get("leisure", "") in _LEISURE_SET
                or natural in _NATURAL_LANDUSE_SET
            )
        return False

    if category == "railways":
        # A way that is a road as well (a cycleway on an old line) stays a
        # road: it is built, levelled and painted as one.
        return (
            elem_type == "way"
            and tags.get("railway", "") in _RAILWAY_SET
            and not is_road_way(tags)
        )

    if category == "power":
        if elem_type == "way":
            return tags.get("power", "") in _POWER_LINE_SET or tags.get("power", "") == POWER_SUBSTATION
        if elem_type == "node":
            return tags.get("power", "") in _POWER_SUPPORT_SET | _POWER_STATION_NODE_SET
        return False

    if category == "barriers":
        if elem_type == "way":
            return tags.get("barrier", "") in _BARRIER_WAY_SET
        if elem_type == "node":
            return tags.get("barrier", "") in _BARRIER_OPENING_SET
        return False
    if category == "aeroways":
        if tags.get("aeroway", "") in _AEROWAY_AREA_SET:
            return elem_type in ("way", "relation")
        return elem_type == "way" and tags.get("aeroway", "") in _AEROWAY_SET

    if category == "landmarks":
        if elem_type == "node" and tags.get("highway", "") in _LANDMARK_HIGHWAY_NODE_SET:
            return True
        if (elem_type == "node" and tags.get("public_transport", "") == LANDMARK_BUS_PLATFORM_VALUE
                and tags.get("bus", "") == "yes"):
            return True
        return elem_type in ("node", "way") and (
            tags.get("man_made", "") in _LANDMARK_MAN_MADE_SET
            or natural in _LANDMARK_NATURAL_SET
            or tags.get("aeroway", "") in _LANDMARK_AEROWAY_SET
            or tags.get("amenity", "") == "hunting_stand"
            or tags.get("historic", "") in _LANDMARK_HISTORIC_SET
        )

    if category == "places":
        if not tags.get("name"):
            return False
        place = tags.get("place", "")
        if elem_type == "node":
            return place in _PLACE_NODE_SET or natural in _PLACE_NATURAL_SET
        if elem_type == "way":
            return (place in _PLACE_AREA_SET or natural in _PLACE_NATURAL_SET
                    or landuse in _PLACE_LANDUSE_SET)
        if elem_type == "relation":
            return place in _PLACE_AREA_SET or natural in _PLACE_NATURAL_RELATION_SET
        return False

    if category == "sites":
        if elem_type not in ("way", "relation"):
            return False
        golf = tags.get("golf", "")
        if golf in _GOLF_AREA_SET:
            return True
        if elem_type == "way" and golf == GOLF_CARTPATH and "highway" not in tags:
            return True
        if _is_pedestrian_area(elem_type, tags):
            return True
        return (
            tags.get("leisure", "") in _SITE_LEISURE_SET
            or landuse in _SITE_LANDUSE_SET
            or tags.get("amenity", "") == "grave_yard"
            or _is_ground_parking(tags)
        )
    if category == "military":
        if tags.get("military", "") in _MILITARY_POINT_SET:
            return elem_type in ("node", "way", "relation")
        return elem_type in ("way", "relation") and landuse == MILITARY_LANDUSE
    if category == "shops":
        return elem_type == "node" and (
            "shop" in tags or tags.get("amenity", "") in _SHOP_AMENITY_SET
        )
    if category == "dams":
        return elem_type == "way" and tags.get("waterway", "") == "dam"

    return False


def is_unlisted_bridge(elem: dict) -> bool:
    """Does ``elem`` match ``_UNLISTED_BRIDGE_SELECTOR`` (#570): a way with a
    ``highway`` value outside the road list, and a ``bridge`` tag other than
    ``no``? A pedestrian street is in the list (#584), a pedestrian square
    (``area=yes``) is not: it is fetched and reported, never built."""
    if elem.get("type") != "way":
        return False
    tags = elem.get("tags") or {}
    return (
        "highway" in tags
        and not is_road_way(tags)
        and "bridge" in tags
        and tags["bridge"] != "no"
    )


def unlisted_bridge_summary(elements: list) -> dict:
    """The ``roads.unlisted_bridges`` block of metadata.json (#570): the
    bridges on ways the road query does not build, counted by highway value.
    ``by_value`` and ``osm_ids`` hold the values worth a warning;
    ``left_out_on_purpose`` counts the values of
    ``ROAD_UNLISTED_BRIDGE_EXPECTED``."""
    by_value: dict[str, int] = {}
    osm_ids: dict[str, list] = {}
    expected: dict[str, int] = {}
    seen: set = set()
    for elem in elements:
        if not is_unlisted_bridge(elem) or elem.get("id") in seen:
            continue
        seen.add(elem.get("id"))
        value = elem["tags"]["highway"]
        if value in ROAD_UNLISTED_BRIDGE_EXPECTED:
            expected[value] = expected.get(value, 0) + 1
            continue
        by_value[value] = by_value.get(value, 0) + 1
        ids = osm_ids.setdefault(value, [])
        if len(ids) < ROAD_UNLISTED_BRIDGE_MAX_IDS:
            ids.append(elem.get("id"))
    return {
        "fetched": True,
        "ways": sum(by_value.values()),
        "by_value": dict(sorted(by_value.items(), key=lambda kv: (-kv[1], kv[0]))),
        "osm_ids": osm_ids,
        "left_out_on_purpose": dict(sorted(expected.items())),
    }


def unlisted_bridge_text(summary: dict) -> str:
    """``steps 2 (ways 1, 2), pedestrian 1 (way 3)``: the warned values of
    ``summary`` with their OSM ids, as the log and SETUP_GUIDE.md print them."""
    parts = []
    for value, count in (summary.get("by_value") or {}).items():
        ids = list((summary.get("osm_ids") or {}).get(value) or [])
        listed = ", ".join(str(i) for i in ids)
        more = f" and {count - len(ids)} more" if count > len(ids) else ""
        noun = "way" if len(ids) == 1 and not more else "ways"
        parts.append(f"{value} {count} ({noun} {listed}{more})")
    return ", ".join(parts)


def note_unlisted_bridges(job, elements: list) -> dict:
    """Count the bridges the road query fetched but does not build (#570),
    keep the count on ``job.unlisted_bridges`` for metadata.json, and warn
    about those worth a look. Called once per road query that landed."""
    summary = unlisted_bridge_summary(elements)
    expected = summary["left_out_on_purpose"]
    if expected:
        logger.info(
            "Bridges on OSM ways not built as roads, left out on purpose: %s",
            ", ".join(f"{k} {v}" for k, v in expected.items()),
        )
    if summary["ways"]:
        text = unlisted_bridge_text(summary)
        logger.warning(
            f"{summary['ways']} bridge way(s) in OpenStreetMap have a highway "
            f"value the road query does not build: {text}"
        )
        if job:
            job.add_log(
                f"Roads: {summary['ways']} bridge(s) in OpenStreetMap are on a way "
                f"whose highway value is not built as a road, so the road or path "
                f"may stop at each bank: {text}",
                "warning",
            )
    if job is not None:
        job.unlisted_bridges = summary
    return summary


def split_elements_by_category(
    elements: list, categories=ALL_CATEGORIES
) -> dict[str, list]:
    """Split a merged Overpass response back into per-category element lists."""
    buckets: dict[str, list] = {c: [] for c in categories}
    for elem in elements:
        elem_type = elem.get("type", "")
        tags = elem.get("tags", {}) or {}
        for category in categories:
            if _matches_category(category, elem_type, tags):
                buckets[category].append(elem)
    return buckets


def build_overpass_query(bbox: dict, categories=ALL_CATEGORIES, timeout: int = None) -> str:
    """Build a single Overpass query covering every requested category."""
    selectors = []
    for category in categories:
        selectors.extend(CATEGORY_SELECTORS[category])
    body = "\n      ".join(selectors)
    budget = timeout if timeout is not None else OVERPASS_TIMEOUT
    return f"""
    [out:json][timeout:{budget}][bbox:{_bbox_to_overpass(bbox)}];
    (
      {body}
    );
    out body geom;
    """


def _is_valid_iso_timestamp(value: str) -> bool:
    """Check that an Overpass `timestamp_osm_base` string parses as an ISO date.

    Most mirrors return values like "2026-05-06T03:25:00Z". Older builds
    (Overpass 0.7.59.1, as run by overpass.osm.ch) instead report a bare
    replication sequence number like "116600". That is a metadata quirk, not
    corruption — see `_accept_overpass_payload` for how the two are told apart.
    """
    if not isinstance(value, str) or not value:
        return False
    try:
        # fromisoformat doesn't accept the trailing "Z" before Python 3.11,
        # so strip it. Anything that parses is good enough.
        datetime.fromisoformat(value.rstrip("Z"))
        return True
    except ValueError:
        return False


def _accept_overpass_payload(result: dict, endpoint: dict) -> tuple[bool, str]:
    """Decide whether a 200 OK Overpass payload is actually usable.

    Returns (accepted, reason). A 200 with valid JSON is not proof of a usable
    response, so three failure modes are screened out:

    * A `remark` with zero elements — Overpass reports runtime errors (query
      timeout, memory limit) this way, at HTTP 200.
    * A non-ISO `timestamp_osm_base` with zero elements — the mirror is either
      broken or, more often, holds a regional extract that doesn't cover this
      bbox. Either way the empty result is not trustworthy as "no features".
    * A non-ISO timestamp *with* elements is accepted: data beats metadata.
      overpass.osm.ch answers Swiss bboxes correctly while always reporting
      "116600", and rejecting that would throw away a good Swiss map.
    """
    elements = result.get("elements", [])
    remark = result.get("remark", "")
    timestamp = result.get("osm3s", {}).get("timestamp_osm_base", "")

    if remark and not elements:
        return False, f"soft error: {remark!r}"

    if not _is_valid_iso_timestamp(timestamp):
        if elements:
            if not endpoint.get("non_iso_timestamp"):
                logger.info(
                    f"Overpass [{_endpoint_label(endpoint)}] reports a non-ISO "
                    f"timestamp_osm_base ({timestamp!r}) but returned "
                    f"{len(elements)} elements — accepting the data"
                )
            return True, ""
        return False, (
            f"non-ISO timestamp_osm_base ({timestamp!r}) with zero elements — "
            f"mirror is broken or does not cover this area"
        )

    return True, ""


def _rank_mirrors(probe_results: list[tuple]) -> list:
    """Order mirrors best-first from probe results.

    Healthy mirrors (probe returned a usable response) come first, sorted by
    ascending probe latency. Unhealthy mirrors keep their original pool order
    and go last — demoted, never dropped, so the caller can still fall back to
    the full list when nothing passed the probe.

    Args:
        probe_results: (endpoint, healthy, latency_seconds) tuples in pool order.
    """
    healthy = sorted(
        ((ep, latency) for ep, ok, latency in probe_results if ok),
        key=lambda item: item[1],
    )
    unhealthy = [ep for ep, ok, _ in probe_results if not ok]
    return [ep for ep, _ in healthy] + unhealthy


def _probe_verdict(result: dict, endpoint: dict) -> tuple[bool, str]:
    """Judge a probe response.

    Planet mirrors are held to the full payload check. Regional mirrors are
    only checked for liveness: the probe asks for a random node, which their
    extract seldom holds, so an empty answer proves nothing either way. Whether such a mirror can actually serve the requested area is
    settled by `_accept_overpass_payload` on the real query, which falls
    through to the planet pool if it can't.
    """
    if endpoint.get("regional"):
        if "osm3s" in result:
            return True, ""
        return False, "response has no osm3s block"
    return _accept_overpass_payload(result, endpoint)

_SLOT_RE = re.compile(r"^Rate limit:\s*(\d+)", re.MULTILINE)


def parse_slot_budget(status_text: str, default: int) -> int:
    """Read the advertised concurrent-query budget from an /api/status body.

    Overpass reports `Rate limit: N`, where 0 means "no limit". We still cap
    unlimited instances at `default` so one job can't monopolise a
    volunteer-run server.
    """
    match = _SLOT_RE.search(status_text or "")
    if not match:
        return default
    advertised = int(match.group(1))
    if advertised == 0:
        return default
    return max(1, min(advertised, default))


async def _read_slot_budget(client: httpx.AsyncClient, endpoint: dict) -> int:
    """Fetch and parse an instance's slot budget, falling back to its config."""
    default = endpoint.get("slots", 2)
    try:
        resp = await client.get(
            overpass_status_url(endpoint["url"]),
            headers={"User-Agent": USER_AGENT},
        )
        if resp.status_code != 200:
            return default
        return parse_slot_budget(resp.text, default)
    except Exception:
        return default


async def _probe_one_mirror(
    client: httpx.AsyncClient, endpoint: dict
) -> tuple[dict, bool, float]:
    """Probe a single mirror. Returns (endpoint, healthy, latency_seconds).

    Two signals are needed. `/api/status` gives the slot budget but is served
    by the front-end proxy and stays 200 OK while the Overpass backend behind
    it returns 500s — so liveness has to come from a real interpreter query.

    That query asks for a random node (`overpass_local.probe_query`): Overpass
    refuses one it has just had from the same client (`duplicate_query`), and
    with a fixed query a healthy sidecar failed the probe whenever two maps
    started close together (#778).
    """
    label = _endpoint_label(endpoint)
    start = time.monotonic()
    # Capacity and liveness are fetched together; the status read is always
    # awaited, even on failure, so it can never be left pending.
    status_task = asyncio.create_task(_read_slot_budget(client, endpoint))
    try:
        resp = await client.post(
            endpoint["url"],
            data={"data": probe_query()},
            headers={"User-Agent": USER_AGENT},
            timeout=OVERPASS_PROBE_TIMEOUT,
        )
    except Exception as e:
        latency = time.monotonic() - start
        endpoint["slots"] = await status_task
        logger.info(
            f"Overpass probe [{label}]: {type(e).__name__} after {latency:.1f}s — skipping"
        )
        return endpoint, False, latency

    latency = time.monotonic() - start
    endpoint["slots"] = await status_task

    if resp.status_code != 200:
        logger.info(
            f"Overpass probe [{label}]: HTTP {resp.status_code} in {latency:.1f}s — skipping"
        )
        return endpoint, False, latency

    try:
        payload = resp.json()
    except Exception:
        reason = overpass_error(resp.text) or "unparseable JSON"
        logger.info(f"Overpass probe [{label}]: {reason} in {latency:.1f}s — skipping")
        return endpoint, False, latency

    accepted, reason = _probe_verdict(payload, endpoint)
    if accepted:
        logger.info(
            f"Overpass probe [{label}]: healthy in {latency:.1f}s "
            f"({endpoint['slots']} slot(s))"
        )
        return endpoint, True, latency

    logger.info(f"Overpass probe [{label}]: {reason} in {latency:.1f}s — skipping")
    return endpoint, False, latency


def _pool_for_country(country: Optional[str]) -> list[dict]:
    """Planet mirrors, plus any regional mirror that covers `country`.

    Regional mirrors are only ever offered for their own country. They hold a
    single-country extract, so outside it they answer every query with zero
    elements — a silent wrong answer rather than a visible failure.
    """
    pool = [dict(ep) for ep in overpass_planet_endpoints()]
    for ep in OVERPASS_REGIONAL_ENDPOINTS.get((country or "").upper(), []):
        pool.append(dict(ep))
    return pool


async def _pool_with_local(country: Optional[str]) -> list[dict]:
    """The pool for `country`, with the local sidecar in front when usable.

    The sidecar is just another regional mirror: it holds a country extract,
    so it is only offered for the countries it covers. No ranking special-case
    is needed — it answers in single-digit milliseconds against hundreds for a
    public mirror, so the latency probe puts it first on its own.

    `OVERPASS_LOCAL_ONLY` drops the public mirrors entirely, for deployments
    that must not talk to third-party services: the pool is then the sidecar
    or nothing, whatever the reason it cannot be used (#779).
    """
    pool = [] if local_only() else _pool_for_country(country)
    fallback = "no mirrors available" if local_only() else "using public mirrors"

    if not local_enabled():
        return pool

    try:
        # Resolving the region is what validates the configuration;
        # local_countries() alone just parses the variable and never fails.
        local_region()
        covers = (country or "").upper() in local_countries()
    except LocalOverpassConfigError as e:
        logger.warning(f"Local Overpass config is unusable ({e}) — {fallback}")
        return pool

    if not covers:
        logger.info(
            f"Local Overpass covers {local_countries()}, not {country!r} — "
            f"{fallback} for this area"
        )
        return pool

    endpoint = await local_endpoint_if_ready()
    if endpoint is None:
        if local_only():
            logger.error(
                "OVERPASS_LOCAL_ONLY is set but the local sidecar is not ready — "
                "no mirrors available"
            )
            return []
        return pool

    if local_only():
        logger.info("OVERPASS_LOCAL_ONLY set — querying only the local sidecar")
        return [endpoint]

    return [endpoint] + pool


async def probe_overpass_mirrors(job=None, country: Optional[str] = None) -> list[dict]:
    """Probe every candidate mirror in parallel; return them healthy-first, fastest first.

    The fastest healthy Overpass mirror changes hour to hour, so rather than
    relying on a fixed priority list this measures it: one trivial query to
    every mirror at once, ranked by latency.

    Mirrors that fail the probe are kept out of the query loop, not merely
    demoted. Issue #168 showed the cost of walking them: the probe correctly
    flagged three dead mirrors, then the query loop spent 2m35s on them before
    succeeding on the one the probe had already picked. They come back at the
    end of the list flagged `probe_failed`, and `_run_overpass_query` only
    tries them in one final serial sweep once every healthy mirror has failed
    the real query. The probe is a snapshot: issue #281 saw the single healthy
    mirror 504 on the real query while mirrors that failed the probe served
    other maps moments later.

    Only when *every* mirror fails the probe does the full pool come back
    unflagged, on the theory that a probe-wide failure says more about our
    network than about the mirrors.
    """
    pool = await _pool_with_local(country)
    if not pool:
        logger.error("Overpass: no mirrors available for this area")
        if job:
            job.add_log(
                "OVERPASS_LOCAL_ONLY is set and the local Overpass cannot be used "
                "for this area: public mirrors are not asked, so OpenStreetMap "
                "data will be missing from this map",
                "error",
            )
        return []
    async with httpx.AsyncClient(timeout=OVERPASS_PROBE_TIMEOUT) as client:
        results = await asyncio.gather(
            *(_probe_one_mirror(client, ep) for ep in pool)
        )

    healthy = [ep for ep, ok, _ in results if ok]

    if not healthy:
        logger.warning(
            "Overpass probe: every mirror failed — falling back to the full pool"
        )
        if job:
            job.add_log(
                "All Overpass mirrors failed the health probe — trying them all anyway",
                "warning",
            )
        return _rank_mirrors(list(results))

    ranked = _rank_mirrors(list(results))
    ordered = [ep for ep in ranked if ep in healthy]
    reserve = [ep for ep in ranked if ep not in healthy]
    for ep in reserve:
        ep["probe_failed"] = True
    logger.info(
        f"Overpass probe: {len(healthy)}/{len(pool)} mirrors healthy — "
        f"query order: {[_endpoint_label(ep) for ep in ordered]}"
        + (f", last resort: {[_endpoint_label(ep) for ep in reserve]}" if reserve else "")
    )
    if job:
        job.add_log(
            f"Overpass: {len(healthy)} of {len(pool)} mirror(s) healthy — "
            f"using [{_endpoint_label(ordered[0])}] first"
        )
    return ordered + reserve


async def probe_for_job(job=None, country: Optional[str] = None) -> list[dict]:
    """Probe the mirrors once for a job and keep the order on it
    (``job.overpass_endpoints``), so that its later queries, street objects and
    road signs, use the same mirrors as the main one (#774)."""
    endpoints = await probe_overpass_mirrors(job, country)
    if job is not None:
        job.overpass_endpoints = endpoints
    return endpoints


# Per-endpoint concurrency gates, keyed by interpreter URL. Overpass instances
# publish a per-IP slot budget (overpass-api.de advertises 2); exceeding it
# earns a 504, which is exactly what issue #168 reported. One semaphore per
# host keeps every query in a job — and across concurrent jobs — inside it.
_endpoint_gates: dict[str, tuple[asyncio.Semaphore, int]] = {}


def _gate_for(endpoint: dict) -> asyncio.Semaphore:
    slots = max(1, int(endpoint.get("slots", 2)))
    gate, known_slots = _endpoint_gates.get(endpoint["url"], (None, None))
    if gate is None or known_slots != slots:
        gate = asyncio.Semaphore(slots)
        _endpoint_gates[endpoint["url"]] = (gate, slots)
    return gate


def describe_categories(categories) -> str:
    """Human-readable label for a set of categories, used in log lines."""
    names = [c.replace("_", " ") for c in categories]
    if len(names) >= len(ALL_CATEGORIES):
        return "all features"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" and {names[-1]}"


async def _try_endpoint(
    client: httpx.AsyncClient,
    endpoint: dict,
    query: str,
    query_type: str,
    http_timeout: float,
    job=None,
) -> tuple[Optional[dict], bool]:
    """Run `query` against one mirror.

    Returns (payload, retryable). `retryable` is False when the mirror failed
    in a way that won't change on a second pass within this job (a hard 5xx,
    a timeout, a broken payload), so the caller can strike it off instead of
    paying its timeout again — the 2m35s of waste in issue #168.
    """
    label = _endpoint_label(endpoint)
    try:
        async with _gate_for(endpoint):
            resp = await client.post(
                endpoint["url"],
                data={"data": query},
                headers={"User-Agent": USER_AGENT},
                timeout=http_timeout,
            )
    except Exception as e:
        # httpx timeout exceptions stringify to "", so log the class name —
        # issue #168's log had a bare "request failed:" with no cause.
        logger.warning(f"Overpass [{label}] request failed: {type(e).__name__}")
        return None, False

    if resp.status_code == 200:
        content_type = resp.headers.get("content-type", "").lower()
        if "application/json" not in content_type:
            logger.warning(
                f"Overpass [{label}] returned non-JSON response "
                f"(Content-Type: {content_type}), trying next..."
            )
            logger.debug(f"Response preview: {resp.text[:500]}")
            return None, False

        try:
            # A large area's answer is tens of MB: parse it off the event
            # loop, or /status stalls meanwhile (#418).
            result = await asyncio.to_thread(resp.json)
        except json.JSONDecodeError as json_err:
            logger.error(f"Overpass [{label}] returned invalid JSON: {json_err}")
            logger.debug(f"Response preview: {resp.text[:500]}")
            return None, False

        accepted, reason = _accept_overpass_payload(result, endpoint)
        if not accepted:
            logger.warning(f"Overpass [{label}] rejected: {reason} — trying next...")
            if job:
                job.add_log(f"Overpass mirror [{label}] returned unusable data, trying next...", "warning")
            # A regional mirror that doesn't cover this bbox will never cover
            # it; a soft error might clear, but not soon enough to be worth
            # another full timeout inside this job.
            return None, False

        logger.info(
            f"Successfully fetched {query_type} from Overpass [{label}]: "
            f"{len(result.get('elements', []))} elements, {len(resp.content) / 1024:.1f} KB"
        )
        if job is not None:
            job.overpass_source = label
        return result, False

    if resp.status_code == 429:
        logger.warning(f"Overpass [{label}] rate limited (429), trying next...")
        if job:
            job.add_log(f"Overpass mirror [{label}] rate limited, trying next...", "warning")
        return None, True  # a slot may free up

    if resp.status_code == 504:
        logger.warning(f"Overpass [{label}] timeout (504), trying next...")
        if job:
            job.add_log(f"Overpass mirror [{label}] timed out, trying next...", "warning")
        return None, True  # load-shedding; often succeeds on a later pass

    if resp.status_code in (502, 503):
        logger.warning(f"Overpass [{label}] unavailable ({resp.status_code}), trying next...")
        if job:
            job.add_log(f"Overpass mirror [{label}] unavailable ({resp.status_code}), trying next...", "warning")
        return None, False

    logger.error(f"Overpass [{label}] error {resp.status_code}: {resp.text[:300]}")
    return None, False


async def _run_overpass_query(
    query: str,
    max_retries: int = 2,
    job=None,
    endpoints: Optional[list] = None,
    http_timeout: float = OVERPASS_HTTP_TIMEOUT,
    query_type: str = "features",
) -> Optional[dict]:
    """
    Execute an Overpass API query against a pool of mirrors.

    Answers from the on-disk cache when the identical query was run recently.
    Otherwise walks the (probe-ordered) mirror list, moving on when a mirror
    rate-limits, times out, or returns an unusable payload. Mirrors that fail
    in a way a retry can't fix are struck off for the rest of this call, so a
    dead host costs one timeout rather than one per pass.

    Mirrors flagged `probe_failed` are left out of those passes (issue #168)
    and get one serial attempt each only after every other mirror has failed
    (issue #281) — the last step before giving up on the query.

    Args:
        query: Overpass QL query string
        max_retries: Number of full passes through the endpoint pool
        endpoints: Ordered endpoint list (e.g. from probe_overpass_mirrors);
            defaults to the configured pool order when omitted. An empty list
            means no mirror may be used: the query fails without being sent.
            With `OVERPASS_LOCAL_ONLY` only the sidecar is ever asked, whatever
            the list says (#779).
        http_timeout: httpx client timeout for each attempt.
        query_type: what the query is fetching, for log lines.
    """
    # Gzip + JSON of tens of MB: off the event loop (#418).
    cached = await asyncio.to_thread(overpass_cache.load, query)
    if cached is not None:
        if job:
            job.add_log("Reusing cached OpenStreetMap data for this area")
        return cached

    if endpoints is None:
        endpoints = OVERPASS_ENDPOINTS
    everything = [_as_endpoint(ep) for ep in endpoints]
    if local_only():
        everything = [ep for ep in everything if ep.get("local")]
    if not everything:
        logger.error(f"Overpass: no mirror may be asked for {query_type} — continuing without it")
        _note_local_only_failure(job)
        return None
    pool = [ep for ep in everything if not ep.get("probe_failed")]
    reserve = [ep for ep in everything if ep.get("probe_failed")]
    dead: set[str] = set()

    async with httpx.AsyncClient() as client:
        for attempt in range(max_retries):
            # Later passes use a tighter budget: a mirror that needed more than
            # 30s on the first pass is not the one that will rescue this query.
            timeout = http_timeout if attempt == 0 else min(http_timeout, OVERPASS_RETRY_HTTP_TIMEOUT)
            candidates = [ep for ep in pool if ep["url"] not in dead]

            if not candidates:
                logger.warning(
                    f"Overpass: every mirror is struck off for {query_type} — nothing left to try"
                )
                break

            for endpoint in candidates:
                result, retryable = await _try_endpoint(
                    client, endpoint, query, query_type, timeout, job
                )
                if result is not None:
                    await asyncio.to_thread(overpass_cache.store, query, result)
                    return result
                if not retryable:
                    dead.add(endpoint["url"])

            if attempt < max_retries - 1:
                if len(dead) >= len(pool):
                    # Striking mirrors off is only worth it while better ones
                    # remain. Once the whole pool is struck off there is nothing
                    # cheaper to try, so give it one more pass after the backoff
                    # rather than failing a query a retry might have rescued.
                    logger.info(
                        "Overpass: whole pool struck off — clearing strikes for one more pass"
                    )
                    dead.clear()
                remaining = [ep for ep in pool if ep["url"] not in dead]
                wait = 10 * (2 ** attempt)  # exponential: 10s, 20s, ...
                logger.warning(
                    f"All {len(candidates)} Overpass endpoint(s) failed for {query_type}, "
                    f"retrying {len(remaining)} in {wait}s (attempt {attempt + 1}/{max_retries})"
                )
                await asyncio.sleep(wait)

        if reserve:
            # The probe is a snapshot: a mirror that failed it may well answer
            # now, and giving up here is what left issue #281's map roadless.
            # One serial attempt each, at the full budget — it is their first
            # real chance at this query.
            labels = [_endpoint_label(ep) for ep in reserve]
            logger.warning(
                f"Overpass: probe-healthy mirrors failed for {query_type} — "
                f"trying the {len(reserve)} that failed the probe: {labels}"
            )
            if job:
                job.add_log(
                    f"Healthy Overpass mirrors failed for {query_type} — trying "
                    f"{len(reserve)} mirror(s) that failed the health check...",
                    "warning",
                )
            for endpoint in reserve:
                result, _ = await _try_endpoint(
                    client, endpoint, query, query_type, http_timeout, job
                )
                if result is not None:
                    await asyncio.to_thread(overpass_cache.store, query, result)
                    return result

    logger.error("All Overpass endpoints failed after all retries - continuing with partial data")
    return None


def _note_local_only_failure(job) -> None:
    """Tell the user that OSM data is missing because only the local Overpass
    may be asked (#779). For the failures no category of ``degraded_run`` names:
    no usable sidecar at all, and the street-object and road-sign queries."""
    if local_only():
        mark(job, "overpass_local_only")


def resolve_unknown_road_classes(ways: list) -> list:
    """The class each way is built as: its own, unless OSM does not know it.

    ``ways`` holds one ``(highway, vertex keys)`` per way, the keys in the
    way's order. A key is anything that is equal for two ways exactly when
    they share that vertex: a node id, or the node's coordinates.

    A way tagged ``highway=road`` (config ``ROAD_UNKNOWN_CLASS``) is a piece
    of some road, and the rest of that road ends where the piece starts and
    stops, because a change of tags splits a way. So the piece takes the
    class that a way ending at its first vertex and a way ending at its last
    vertex have in common, the most important one if there are several. With
    no class in common (a dead end, a chain of such pieces, a closed loop) it
    takes ``ROAD_UNKNOWN_CLASS_FALLBACK``.
    """
    ending_at: dict = {}
    for highway, keys in ways:
        if highway == ROAD_UNKNOWN_CLASS or not keys:
            continue
        for key in (keys[0], keys[-1]):
            ending_at.setdefault(key, set()).add(highway)

    classes = []
    for highway, keys in ways:
        if highway != ROAD_UNKNOWN_CLASS:
            classes.append(highway)
            continue
        common = set()
        if len(keys) >= 2 and keys[0] != keys[-1]:
            common = ending_at.get(keys[0], set()) & ending_at.get(keys[-1], set())
        classes.append(
            min(common, key=lambda c: (ROAD_CLASS_RANK.get(c, ROAD_RANK_DEFAULT), c))
            if common else ROAD_UNKNOWN_CLASS_FALLBACK
        )
    return classes


def _log_unknown_road_classes(before: list, after: list, what: str) -> None:
    """Say how many ``highway=road`` ways there were and what they became."""
    built: dict = {}
    for old, new in zip(before, after):
        if old == ROAD_UNKNOWN_CLASS:
            built[new] = built.get(new, 0) + 1
    if built:
        logger.info(
            "%d %s tagged highway=%s (class not known in OSM) built as: %s",
            sum(built.values()), what, ROAD_UNKNOWN_CLASS,
            ", ".join(f"{n} {c}" for c, n in sorted(built.items())),
        )


def _process_road_elements(elements: list) -> list:
    """Convert Overpass road elements to GeoJSON features.

    No feature leaves with ``highway=road``: see
    ``resolve_unknown_road_classes``.
    """
    features = []
    for elem in elements:
        if elem.get("type") != "way" or "geometry" not in elem:
            continue

        tags = elem.get("tags", {})
        highway_type = tags.get("highway", "unclassified")
        surface = tags.get("surface", "")
        width = tags.get("width", "")
        name = tags.get("name", "")
        bridge = tags.get("bridge", "no")
        tunnel = tags.get("tunnel", "no")
        lanes = tags.get("lanes", "")

        coords = extract_coords_from_geometry(elem["geometry"])

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
            "properties": {
                "osm_id": elem["id"],
                "highway": highway_type,
                "surface": surface,
                "width": width,
                "name": name,
                "bridge": bridge,
                "tunnel": tunnel,
                "lanes": lanes,
                # #323: `footway=sidewalk` marks a sidewalk mapped as its
                # own way; road_processor keeps it only in built-up areas.
                "footway": tags.get("footway", ""),
                # #465: a rough track (grade4/5) and a driveway or parking
                # aisle stay trails; other tracks and unpaved service ways
                # are built as roads (road_processor.unpaved_road_kind).
                "tracktype": tags.get("tracktype", ""),
                "service": tags.get("service", ""),
                # #467: a dual carriageway's ways are one-way; a lit street
                # says so. Read by the street lights and the guard rails.
                "oneway": tags.get("oneway", ""),
                "lit": tags.get("lit", ""),
                # #590: a motortrafikled is trunk + motorroad=yes; the road
                # number rides along for the edge posts' log.
                "motorroad": tags.get("motorroad", ""),
                "ref": tags.get("ref", ""),
            },
        }
        features.append(feature)

    tagged = [f["properties"]["highway"] for f in features]
    built = resolve_unknown_road_classes([
        (f["properties"]["highway"], [tuple(c) for c in f["geometry"]["coordinates"]])
        for f in features
    ])
    for feature, highway in zip(features, built):
        feature["properties"]["highway"] = highway
    _log_unknown_road_classes(tagged, built, "road ways")

    return features


def _process_water_elements(elements: list, dropped: Optional[list] = None) -> list:
    """Convert Overpass water elements to GeoJSON features."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {})

        if elem.get("type") == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])

            is_area = (
                tags.get("natural") in ("water", "wetland")
                and len(coords) > 3
                and coords[0] == coords[-1]
            )

            water_type = "unknown"
            if tags.get("natural") == "water":
                water_type = tags.get("water", "lake")
            elif tags.get("waterway"):
                water_type = tags["waterway"]
            elif tags.get("natural") == "coastline":
                water_type = "coastline"
            elif tags.get("natural") == "wetland":
                water_type = "wetland"

            geom_type = "Polygon" if is_area else "LineString"
            geom_coords = [coords] if is_area else coords

            feature = {
                "type": "Feature",
                "geometry": {
                    "type": geom_type,
                    "coordinates": geom_coords,
                },
                "properties": {
                    "osm_id": elem["id"],
                    "water_type": water_type,
                    "name": tags.get("name", ""),
                    "natural": tags.get("natural", ""),
                    "waterway": tags.get("waterway", ""),
                    "intermittent": tags.get("intermittent", "no"),
                    # #316: bog, marsh, swamp ... (empty when not mapped)
                    "wetland": tags.get("wetland", ""),
                    # #336: a stretch under ground (tunnel=culvert under a
                    # road, or piped under a town) and its level.
                    "tunnel": tags.get("tunnel", ""),
                    "layer": tags.get("layer", ""),
                },
            }
            features.append(feature)

        elif elem.get("type") == "relation" and "members" in elem:
            polygons, open_chains = polygons_from_relation(elem)
            if open_chains and dropped is not None:
                dropped.append((elem["id"], tags.get("name", ""), open_chains))

            if polygons:
                water_type = tags.get("water", tags.get("natural", "water"))
                feature = {
                    "type": "Feature",
                    "geometry": make_polygon_or_multi(polygons),
                    "properties": {
                        "osm_id": elem["id"],
                        "water_type": water_type,
                        "name": tags.get("name", ""),
                        "natural": tags.get("natural", ""),
                        "wetland": tags.get("wetland", ""),
                    },
                }
                features.append(feature)

    return features


# ``building=yes`` refined by the amenity drawn on the same outline: the
# building that IS the church, the school, the fire station. Each value has
# its own prefab choice in services.feature_extractor (#388).
_BUILDING_FROM_AMENITY = {
    "place_of_worship": "church",
    "school": "school",
    "kindergarten": "kindergarten",
    "college": "college",
    "university": "university",
    "hospital": "hospital",
    "townhall": "townhall",
    "fire_station": "fire_station",
    # #564 (owner, 2026-12-16): police stations and the public services
    # that had no row; each type has its row in config.buildings.
    "police": "police",
    "prison": "prison",
    "courthouse": "courthouse",
    "library": "library",
    "community_centre": "community_centre",
    "post_office": "post_office",
    "clinic": "clinic",
    "doctors": "doctors",
}

# #413: ``building=yes`` drawn as a sports hall or a swimming bath. A
# sports_centre outline is usually the hall itself; on a whole complex it
# is not a building outline and never gets here.
_BUILDING_FROM_LEISURE = {
    "sports_hall": "sports_hall",
    "sports_centre": "sports_hall",
    "ice_rink": "sports_hall",
    "swimming_pool": "sports_hall",
    "water_park": "sports_hall",
}


# #424: the building of an airfield, by what OSM says it is. The aeroway tag
# wins over the building tag (the Karlstad terminal is
# building=transportation + aeroway=terminal). A control tower is an
# aeroway=tower, or a man_made=tower serving air traffic control.
_AIRFIELD_BUILDING_FROM_AEROWAY = {
    "hangar": "hangar",
    "terminal": "terminal",
    "tower": "control_tower",
}


def _airfield_building_type(tags: dict) -> Optional[str]:
    """``hangar`` / ``terminal`` / ``control_tower`` for an airfield
    building, else None."""
    from_aeroway = _AIRFIELD_BUILDING_FROM_AEROWAY.get(tags.get("aeroway", ""))
    if from_aeroway:
        return from_aeroway
    if tags.get("man_made") == "tower" and tags.get("service") == "aircraft_control":
        return "control_tower"
    if tags.get("building") in ("hangar", "control_tower"):
        return tags["building"]
    return None


def _building_properties(tags: dict, osm_id, osm_type: str) -> dict:
    height = 0
    if "height" in tags:
        try:
            height = float(tags["height"].replace("m", "").strip())
        except ValueError:
            pass
    elif "building:levels" in tags:
        try:
            height = int(tags["building:levels"]) * 3
        except ValueError:
            pass

    building_type = tags.get("building", "yes")
    airfield = _airfield_building_type(tags)
    if airfield:
        building_type = airfield
    elif building_type == "yes":
        if tags.get("military") in ("barracks", "bunker"):
            # Military areas: a building mapped as barracks or a bunker
            # (config.buildings military rows, services.military).
            building_type = tags["military"]
        elif tags.get("amenity") in _BUILDING_FROM_AMENITY:
            building_type = _BUILDING_FROM_AMENITY[tags["amenity"]]
        elif tags.get("leisure") in _BUILDING_FROM_LEISURE:
            building_type = _BUILDING_FROM_LEISURE[tags["leisure"]]
        elif tags.get("amenity") in SHOP_GROUP_FROM_AMENITY:
            # #578: a pharmacy, pub, restaurant, cafe or snack bar is a shop.
            building_type = "commercial"
        elif tags.get("tourism") == "hotel":
            building_type = "hotel"                  # #578
        elif tags.get("shop"):
            building_type = "commercial"
        elif tags.get("office"):
            building_type = "office"

    props = {
        "osm_id": osm_id,
        # Way and relation ids are separate number series in OSM: a
        # relation's id can equal some way's (#388).
        "osm_type": osm_type,
        "building_type": building_type,
        "height": height,
        "levels": tags.get("building:levels", ""),
        "name": tags.get("name", ""),
        "material": tags.get("building:material", ""),
        "roof_shape": tags.get("roof:shape", ""),
    }
    # #578: what the shop sells; kept so that a Lantmäteriet building that
    # replaces this one can borrow it (merge_with_osm). Only when tagged.
    for key in ("shop", "amenity", "tourism"):
        if tags.get(key):
            props[key] = tags[key]
    # #624: a power station (``power=generator`` / ``plant`` on the building
    # itself); the one at a dam goes with the dam (services.dams).
    if tags.get("power"):
        props["power"] = tags["power"]
    return props


def _process_building_elements(elements: list, dropped: Optional[list] = None) -> list:
    """Convert Overpass building elements to GeoJSON features.

    Ways become Polygons. Multipolygon relations (#388) are assembled whole,
    holes included, by the same code as water and land use (#318), and become
    a Polygon or a MultiPolygon. Not taken from relations:
      - ``type=building`` relations, which group ``building:part`` ways and an
        ``outline`` member rather than outer and inner rings;
      - a relation whose outer ways are all building ways themselves (old
        style tagging, the tags on both): those are on the map already.
    """
    features = []
    building_way_ids = {
        elem.get("id") for elem in elements
        if elem.get("type") == "way" and "building" in (elem.get("tags") or {})
    }
    for elem in elements:
        tags = elem.get("tags", {}) or {}

        if elem.get("type") == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])
            if len(coords) < 4:
                continue
            close_ring(coords)
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coords]},
                "properties": _building_properties(tags, elem["id"], "way"),
            })

        elif elem.get("type") == "relation" and "members" in elem:
            if tags.get("type", "multipolygon") != "multipolygon":
                continue
            outer_refs = [
                m.get("ref") for m in elem["members"]
                if m.get("type", "way") == "way" and m.get("role", "") in ("outer", "")
            ]
            if outer_refs and all(ref in building_way_ids for ref in outer_refs):
                continue
            polygons, open_chains = polygons_from_relation(elem)
            if open_chains and dropped is not None:
                dropped.append((elem["id"], tags.get("name", ""), open_chains))
            if not polygons:
                continue
            features.append({
                "type": "Feature",
                "geometry": make_polygon_or_multi(polygons),
                "properties": _building_properties(tags, elem["id"], "relation"),
            })

    return features


def _area_type(tags: dict, category: str) -> str:
    """The ``type`` of an area feature.

    #565: outside the forests, a golf course part (``golf=*``) and a car park
    or grave yard (``amenity=*``) say what the ground is more precisely than
    the landuse, natural or leisure tag beside them: a bunker is usually
    drawn ``natural=sand`` + ``golf=bunker``, and is typed ``golf_bunker``.
    A wood that is also a rough stays a forest.
    """
    if category != "forest":
        golf = tags.get("golf", "")
        if golf in _GOLF_AREA_TYPES:
            return _GOLF_AREA_TYPES[golf]
        amenity = tags.get("amenity", "")
        if amenity == "grave_yard" or (amenity == "parking" and _is_ground_parking(tags)):
            return _SITE_AMENITY_TYPES[amenity]
        if tags.get("highway", "") == PEDESTRIAN_AREA_HIGHWAY:
            return PEDESTRIAN_AREA_TYPE
    return (
        tags.get("landuse", "")
        or tags.get("natural", "")
        or tags.get("leisure", "")
        or "unknown"
    )


def _area_tags(tags: dict) -> dict:
    """#565: the tags later work reads off an area (goal posts by sport,
    the surface of a court or a car park), carried as they are."""
    return {
        "golf": tags.get("golf", ""),
        "sport": tags.get("sport", ""),
        "surface": tags.get("surface", ""),
    }


def _process_area_elements(
    elements: list, category: str, dropped: Optional[list] = None
) -> list:
    """Generic processor for area elements (forests, land use, etc.)."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {})

        if elem.get("type") == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])
            if len(coords) < 4:
                continue

            close_ring(coords)

            area_type = _area_type(tags, category)

            leaf_type = tags.get("leaf_type", "")
            wood_type = tags.get("wood", "")

            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [coords],
                },
                "properties": {
                    "osm_id": elem["id"],
                    # Way and relation ids are separate number series:
                    # the site merge tells two areas apart by both.
                    "osm_type": "way",
                    "category": category,
                    "type": area_type,
                    "leaf_type": leaf_type,
                    "wood_type": wood_type,
                    "name": tags.get("name", ""),
                    **_area_tags(tags),
                },
            }
            features.append(feature)

        elif elem.get("type") == "relation" and "members" in elem:
            polygons, open_chains = polygons_from_relation(elem)
            if open_chains and dropped is not None:
                dropped.append((elem["id"], tags.get("name", ""), open_chains))

            if polygons:
                area_type = _area_type(tags, category)

                feature = {
                    "type": "Feature",
                    "geometry": make_polygon_or_multi(polygons),
                    "properties": {
                        "osm_id": elem["id"],
                        "osm_type": "relation",
                        "category": category,
                        "type": area_type,
                        "leaf_type": tags.get("leaf_type", ""),
                        "name": tags.get("name", ""),
                        **_area_tags(tags),
                    },
                }
                features.append(feature)

    return features


def _is_closed_way(elem: dict) -> bool:
    geometry = elem.get("geometry") or []
    return (
        len(geometry) >= 4
        and (geometry[0].get("lon"), geometry[0].get("lat"))
        == (geometry[-1].get("lon"), geometry[-1].get("lat"))
    )


def _process_site_elements(elements: list, dropped: Optional[list] = None) -> list:
    """#565: the ``sites`` category. Every feature carries ``site``, what it
    is to ``services.sites.merge_sites``:

    * ``area``: a land-use area (``_process_area_elements``, category
      ``land_use``): golf course parts, car parks, pitches, tracks,
      cemeteries and golf course outlines. A way must be closed; a
      ``leisure=track`` way only with ``area=yes`` (otherwise it is the line
      round a field, which OSM draws as a closed way too).
    * ``water``: a golf water hazard, as a pond.
    * ``road``: a cart path with no ``highway`` tag, as a gravel path.
    """
    features: list = []
    areas: list = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        golf = tags.get("golf", "")
        kind = elem.get("type")
        if golf == GOLF_CARTPATH and kind == "way":
            if "geometry" not in elem or "highway" in tags:
                continue
            road_tags = {
                **tags, "highway": GOLF_CARTPATH_HIGHWAY,
                "surface": tags.get("surface") or GOLF_CARTPATH_SURFACE,
            }
            for road in _process_road_elements([{**elem, "tags": road_tags}]):
                road["properties"]["golf"] = golf
                road["properties"]["site"] = "road"
                road["properties"]["site_kind"] = "golf_cartpath"
                features.append(road)
            continue
        if golf in GOLF_WATER_VALUES:
            for water in _process_water_elements(
                [{**elem, "tags": {**tags, "natural": "water", "water": "pond"}}], dropped,
            ):
                if (water.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
                    continue
                water["properties"]["water_type"] = "pond"
                water["properties"]["golf"] = golf
                water["properties"]["site"] = "water"
                water["properties"]["site_kind"] = "golf_water_hazard"
                features.append(water)
            continue
        if kind == "way":
            if not _is_closed_way(elem):
                continue
            if (
                tags.get("leisure") == "track" and golf not in _GOLF_AREA_TYPES
                and not tags.get("amenity") and tags.get("area") != "yes"
            ):
                continue
        areas.append(elem)
    for area in _process_area_elements(areas, "land_use", dropped):
        area["properties"]["site"] = "area"
        area["properties"]["site_kind"] = area["properties"]["type"]
        features.append(area)
    return features


def _process_tree_elements(elements: list) -> list:
    """Single trees, tree rows and hedges (#316) as GeoJSON.

    A ``natural=tree`` node is a Point. A tree row or a hedge is a line, and
    stays one even when the way is closed (a hedge around a garden): it is
    planted along its length, never filled like an area.
    """
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        if elem.get("type") == "node":
            if tags.get("natural") != "tree" or "lat" not in elem or "lon" not in elem:
                continue
            geometry = {"type": "Point", "coordinates": [elem["lon"], elem["lat"]]}
            kind = "tree"
        elif elem.get("type") == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])
            if len(coords) < 2:
                continue
            geometry = {"type": "LineString", "coordinates": coords}
            kind = "tree_row" if tags.get("natural") == "tree_row" else "hedge"
        else:
            continue
        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "osm_id": elem["id"],
                "category": "trees",
                "type": kind,
                "leaf_type": tags.get("leaf_type", ""),
                "genus": tags.get("genus", ""),
                "species": tags.get("species", ""),
                "name": tags.get("name", ""),
            },
        })
    return features


def _process_barrier_elements(elements: list) -> list:
    """Barrier lines and the openings in them (#389) as GeoJSON.

    A fence, wall, retaining wall or guard rail is a LineString, and stays
    one when the way is closed (a fence round a garden). A gate or stile
    node is a Point with ``type`` ``opening``.
    """
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        barrier = tags.get("barrier", "")
        if elem.get("type") == "node":
            if barrier not in _BARRIER_OPENING_SET or "lat" not in elem or "lon" not in elem:
                continue
            geometry = {"type": "Point", "coordinates": [elem["lon"], elem["lat"]]}
            kind = "opening"
        elif elem.get("type") == "way" and "geometry" in elem:
            if barrier not in _BARRIER_WAY_SET:
                continue
            coords = extract_coords_from_geometry(elem["geometry"])
            if len(coords) < 2:
                continue
            geometry = {"type": "LineString", "coordinates": coords}
            kind = barrier
        else:
            continue
        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "osm_id": elem["id"],
                "category": "barriers",
                "type": kind,
                "barrier": barrier,
                "fence_type": tags.get("fence_type", ""),
                "wall": tags.get("wall", ""),
                "material": tags.get("material", ""),
                "height": tags.get("height", ""),
                "name": tags.get("name", ""),
            },
        })
    return features


def _process_dam_elements(elements: list) -> list:
    """Dams (#605) as GeoJSON: a closed way of four or more points is the
    dam's outline (Polygon, ``kind`` ``area``), any other way its crest line
    (LineString, ``kind`` ``line``)."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        if elem.get("type") != "way" or "geometry" not in elem:
            continue
        if tags.get("waterway", "") != "dam":
            continue
        coords = extract_coords_from_geometry(elem["geometry"])
        if len(coords) < 2:
            continue
        if len(coords) > 3 and coords[0] == coords[-1]:
            geometry = {"type": "Polygon", "coordinates": [coords]}
            kind = "area"
        else:
            geometry = {"type": "LineString", "coordinates": coords}
            kind = "line"
        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "osm_id": elem["id"],
                "category": "dams",
                "kind": kind,
                "name": tags.get("name", ""),
                "width": tags.get("width", ""),
                "height": tags.get("height", ""),
                "ele": tags.get("ele", ""),
            },
        })
    return features


def _process_military_elements(elements: list, dropped: Optional[list] = None) -> list:
    """Military areas, bunkers and firing ranges as GeoJSON (plan 5 C).

    A closed way or a multipolygon is a Polygon / MultiPolygon, an open way
    a LineString, a node a Point. ``kind`` is ``base`` for a landuse=military
    area and the ``military=*`` value otherwise (an area tagged both keeps
    its ``military`` value in ``military``). Which are placed, and as what,
    is ``services.military``'s business."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        etype = elem.get("type")
        if etype == "node":
            if "lat" not in elem or "lon" not in elem:
                continue
            geometry = {"type": "Point", "coordinates": [elem["lon"], elem["lat"]]}
        elif etype == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])
            if len(coords) < 2:
                continue
            if len(coords) >= 4 and coords[0] == coords[-1]:
                geometry = {"type": "Polygon", "coordinates": [coords]}
            else:
                geometry = {"type": "LineString", "coordinates": coords}
        elif etype == "relation" and "members" in elem:
            polygons, open_chains = polygons_from_relation(elem)
            if open_chains and dropped is not None:
                dropped.append((elem["id"], tags.get("name", ""), open_chains))
            if not polygons:
                continue
            geometry = make_polygon_or_multi(polygons)
        else:
            continue
        military = tags.get("military", "")
        landuse = tags.get("landuse", "")
        features.append({
            "type": "Feature",
            "geometry": geometry,
            "properties": {
                "osm_id": elem["id"],
                "osm_type": etype,
                "category": "military",
                "kind": "base" if landuse == MILITARY_LANDUSE and military not in _MILITARY_POINT_SET
                        else military,
                "landuse": landuse,
                "military": military,
                "building": tags.get("building", ""),
                "bunker_type": tags.get("bunker_type", ""),
                "name": tags.get("name", ""),
            },
        })
    return features


def _process_rail_elements(elements: list) -> list:
    """Railway ways (#355) as GeoJSON lines, each with its kind
    (``railways.rail_kind``): a running line, yard track or an old bed."""
    from services.railways import rail_kind

    features = []
    for elem in elements:
        if elem.get("type") != "way" or "geometry" not in elem:
            continue
        tags = elem.get("tags", {}) or {}
        kind = rail_kind(tags)
        if kind is None:
            continue
        coords = extract_coords_from_geometry(elem["geometry"])
        if len(coords) < 2:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "osm_id": elem["id"],
                "railway": tags.get("railway", ""),
                "rail_kind": kind,
                "service": tags.get("service", ""),
                "usage": tags.get("usage", ""),
                "gauge": tags.get("gauge", ""),
                "electrified": tags.get("electrified", ""),
                "bridge": tags.get("bridge", "no"),
                "tunnel": tags.get("tunnel", "no"),
                "name": tags.get("name", ""),
            },
        })
    return features


def _process_aeroway_elements(elements: list) -> list:
    """Runways and taxiways (#390) as lines, with the tags that decide
    whether and how they are built (``services.aeroways``); aprons (#425) as
    polygons, a closed way or a multipolygon relation."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        if tags.get("aeroway", "") in _AEROWAY_AREA_SET:
            area = _aeroway_area_feature(elem, tags)
            if area is not None:
                features.append(area)
            continue
        if elem.get("type") != "way" or "geometry" not in elem:
            continue
        coords = extract_coords_from_geometry(elem["geometry"])
        if len(coords) < 2:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "osm_id": elem["id"],
                "aeroway": tags.get("aeroway", ""),
                "surface": tags.get("surface", ""),
                "width": tags.get("width", ""),
                "area": tags.get("area", ""),
                "ref": tags.get("ref", ""),
                "name": tags.get("name", ""),
                "bridge": tags.get("bridge", ""),
                "tunnel": tags.get("tunnel", ""),
                "layer": tags.get("layer", ""),
            },
        })
    return features


def _aeroway_area_feature(elem: dict, tags: dict) -> Optional[dict]:
    """An ``aeroway`` area (#424: the aerodrome; #452/#425: an apron) as a
    Polygon or MultiPolygon feature, or None when it does not close."""
    if elem.get("type") == "way" and "geometry" in elem:
        coords = extract_coords_from_geometry(elem["geometry"])
        if len(coords) < 4 or coords[0] != coords[-1]:
            return None
        geometry = {"type": "Polygon", "coordinates": [coords]}
    elif elem.get("type") == "relation" and "members" in elem:
        polygons, _open = polygons_from_relation(elem)
        if not polygons:
            return None
        geometry = make_polygon_or_multi(polygons)
    else:
        return None
    return {
        "type": "Feature",
        "geometry": geometry,
        "properties": {
            "osm_id": elem["id"],
            "osm_type": elem.get("type"),
            "aeroway": tags.get("aeroway", ""),
            "surface": tags.get("surface", ""),
            "name": tags.get("name", ""),
        },
    }


def _outline_diameter_m(ring: list) -> float:
    """The largest extent of a way's outline in metres (#567: a silo's or a
    tank's size), on a local equirectangular plane."""
    lat0 = math.radians(sum(c[1] for c in ring) / len(ring))
    pts = [(c[0] * 111320.0 * math.cos(lat0), c[1] * 110540.0) for c in ring]
    return max((math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in pts), default=0.0)


def _process_shop_elements(elements: list) -> list:
    """#578: shop and amenity nodes as points, with their shop group
    (``config.buildings.shop_group_of``; empty for a shop with no model of
    its own, a hairdresser, say). ``shop=vacant`` is no shop."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        if elem.get("type") != "node" or "lat" not in elem or "lon" not in elem:
            continue
        if tags.get("shop") == "vacant" and not tags.get("amenity"):
            continue
        group = shop_group_of({"shop": tags.get("shop"), "amenity": tags.get("amenity")}) or ""
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [elem["lon"], elem["lat"]]},
            "properties": {
                "osm_id": elem["id"],
                "osm_type": "node",
                "shop": tags.get("shop", ""),
                "amenity": tags.get("amenity", ""),
                "name": tags.get("name", ""),
                "group": group,
                # For the log's count: the group, or "other" (a hairdresser).
                "kind": group or "other",
            },
        })
    return features


def _process_landmark_elements(elements: list) -> list:
    """Masts, towers, boulders (#390) and the point objects of #567 as
    points; a way is put at the middle of its outline, and its largest
    extent kept as ``diameter_m``. Which ones are placed, and as what, is
    ``services.landmarks``'s business: every tag it reads is kept."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        diameter = ""
        if elem.get("type") == "node":
            if "lat" not in elem or "lon" not in elem:
                continue
            lon, lat = elem["lon"], elem["lat"]
        elif elem.get("type") == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])
            if not coords:
                continue
            ring = coords[:-1] if len(coords) > 2 and coords[0] == coords[-1] else coords
            lon = sum(c[0] for c in ring) / len(ring)
            lat = sum(c[1] for c in ring) / len(ring)
            if len(ring) >= 3:
                diameter = round(_outline_diameter_m(ring), 2)
        else:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "osm_id": elem["id"],
                "osm_type": elem.get("type"),
                "man_made": tags.get("man_made", ""),
                "natural": tags.get("natural", ""),
                "tower_type": tags.get("tower:type", ""),
                "aeroway": tags.get("aeroway", ""),
                "service": tags.get("service", ""),
                "height": tags.get("height", ""),
                "building": tags.get("building", ""),
                "name": tags.get("name", ""),
                "amenity": tags.get("amenity", ""),
                # #567
                "highway": tags.get("highway", ""),
                "historic": tags.get("historic", ""),
                "shelter": tags.get("shelter", ""),
                "public_transport": tags.get("public_transport", ""),
                "bus": tags.get("bus", ""),
                "diameter_m": diameter,
                "kind": (tags.get("man_made") or tags.get("natural") or tags.get("aeroway")
                         or tags.get("historic") or tags.get("highway")
                         or tags.get("amenity") or tags.get("public_transport", "")),
            },
        })
    return features


def _label_point(polygons: list) -> Optional[tuple[float, float, float]]:
    """``(lon, lat, area m²)`` of the largest polygon: its pole of
    inaccessibility, the point deepest inside it (a bay's name sits in the
    water, not on a headland across it). ``polygons`` are GeoJSON rings in
    WGS84; the area is measured in a local metric frame."""
    import math as _math

    from shapely.geometry import Polygon
    from shapely.ops import polylabel

    best = None
    for rings in polygons:
        if not rings or len(rings[0]) < 4:
            continue
        lat0 = rings[0][0][1]
        kx = 111_320.0 * _math.cos(_math.radians(lat0))
        ky = 110_540.0
        try:
            metric = Polygon([(x * kx, y * ky) for x, y in rings[0]],
                             [[(x * kx, y * ky) for x, y in r] for r in rings[1:]])
            if not metric.is_valid:
                metric = metric.buffer(0)
            area = metric.area
            if area <= 0:
                continue
            if metric.geom_type == "MultiPolygon":
                metric = max(metric.geoms, key=lambda g: g.area)
            point = polylabel(metric, tolerance=max(1.0, _math.sqrt(area) / 100.0))
        except Exception:  # noqa: BLE001 - a broken outline names nothing
            continue
        if best is None or area > best[2]:
            best = (point.x / kx, point.y / ky, area)
    return best


def _process_place_elements(elements: list) -> list:
    """Named places (#490) as points: a node where it is; an area at its
    pole of inaccessibility, with its area; a line (a ridge, a valley) at
    its middle vertex. Which are shown, and as what, is
    ``services.place_names``'s business."""
    features = []
    for elem in elements:
        tags = elem.get("tags", {}) or {}
        name = tags.get("name", "")
        if not name:
            continue
        area = None
        etype = elem.get("type")
        if etype == "node":
            if "lat" not in elem or "lon" not in elem:
                continue
            lon, lat = elem["lon"], elem["lat"]
        elif etype == "way" and "geometry" in elem:
            coords = extract_coords_from_geometry(elem["geometry"])
            if not coords:
                continue
            if len(coords) > 3 and coords[0] == coords[-1]:
                spot = _label_point([[coords]])
                if spot is None:
                    continue
                lon, lat, area = spot
            else:
                lon, lat = coords[len(coords) // 2][:2]
        elif etype == "relation" and "members" in elem:
            polygons, _open = polygons_from_relation(elem)
            spot = _label_point(polygons)
            if spot is None:
                continue
            lon, lat, area = spot
        else:
            continue
        kind = tags.get("place") or tags.get("natural") or tags.get("landuse", "")
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {
                "osm_id": elem.get("id"),
                "osm_type": etype,
                "name": name,
                "kind": kind,
                "area_m2": area,
                "tags": {k: tags[k] for k in (
                    "place", "natural", "landuse", "water", "population",
                    "wikidata", "wikipedia",
                ) if k in tags},
            },
        })
    return features


def _power_station_feature(elem: dict) -> Optional[dict]:
    """A substation (#369) as a Polygon (its closed fence way) or a Point, or
    a transformer node as a Point; ``None`` for anything else."""
    tags = elem.get("tags", {}) or {}
    power = tags.get("power", "")
    props = {"osm_id": elem.get("id"), "power": power, "voltage": tags.get("voltage", ""),
             "name": tags.get("name", "")}
    if elem.get("type") == "node" and power in _POWER_STATION_NODE_SET:
        if "lon" not in elem or "lat" not in elem:
            return None
        return {"type": "Feature", "properties": props,
                "geometry": {"type": "Point", "coordinates": [elem["lon"], elem["lat"]]}}
    if elem.get("type") == "way" and power == POWER_SUBSTATION:
        ring = [[p["lon"], p["lat"]] for p in elem.get("geometry") or [] if p and "lon" in p and "lat" in p]
        if len(ring) < 4 or ring[0] != ring[-1]:
            return None
        return {"type": "Feature", "properties": props,
                "geometry": {"type": "Polygon", "coordinates": [ring]}}
    return None


def _process_power_elements(elements: list) -> list:
    """Overhead power lines (#361) as GeoJSON lines. ``supports`` holds, for
    each vertex, whether OSM maps a tower, pole, portal or terminal there
    (a node of the same response). Substation internals (``line=bay`` or
    ``busbar``) and buried or submarine lines are left out here."""
    from config.power_lines import EXCLUDED_LINE_TAGS, EXCLUDED_LOCATIONS

    support_ids = {
        elem["id"] for elem in elements
        if elem.get("type") == "node"
        and (elem.get("tags") or {}).get("power", "") in _POWER_SUPPORT_SET
    }
    features = []
    for elem in elements:
        station = _power_station_feature(elem)
        if station is not None:
            features.append(station)
            continue
        if elem.get("type") != "way" or "geometry" not in elem:
            continue
        tags = elem.get("tags", {}) or {}
        if tags.get("power", "") not in _POWER_LINE_SET:
            continue
        if tags.get("line", "") in EXCLUDED_LINE_TAGS:
            continue
        if tags.get("location", "") in EXCLUDED_LOCATIONS:
            continue
        geometry = elem["geometry"]
        node_ids = elem.get("nodes") or []
        coords = []
        supports = []
        for k, point in enumerate(geometry):
            if not point or "lon" not in point or "lat" not in point:
                continue
            coords.append([point["lon"], point["lat"]])
            supports.append(k < len(node_ids) and node_ids[k] in support_ids)
        if len(coords) < 2:
            continue
        features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "osm_id": elem["id"],
                "power": tags.get("power", ""),
                "voltage": tags.get("voltage", ""),
                "cables": tags.get("cables", ""),
                "circuits": tags.get("circuits", ""),
                "name": tags.get("name", ""),
                "operator": tags.get("operator", ""),
                "supports": supports,
            },
        })
    return features


# ---------------------------------------------------------------------------
# Category plumbing
# ---------------------------------------------------------------------------
# Each category pairs its Overpass selectors (CATEGORY_SELECTORS, above) with
# an element processor and the wording of its log lines. Going through one
# table is what lets the merged query and the per-category fallback produce
# byte-identical output.

def _processor(category: str, dropped: Optional[list] = None):
    """`dropped` collects (relation id, name, open chains) for every
    multipolygon relation whose member ways did not all close into rings."""
    return {
        "roads": lambda els: _process_road_elements(els),
        "water": lambda els: _process_water_elements(els, dropped),
        "forests": lambda els: _process_area_elements(els, "forest", dropped),
        "buildings": lambda els: _process_building_elements(els, dropped),
        "land_use": lambda els: _process_area_elements(els, "land_use", dropped),
        "trees": lambda els: _process_tree_elements(els),
        "railways": lambda els: _process_rail_elements(els),
        "power": lambda els: _process_power_elements(els),
        "barriers": lambda els: _process_barrier_elements(els),
        "aeroways": lambda els: _process_aeroway_elements(els),
        "landmarks": lambda els: _process_landmark_elements(els),
        "places": lambda els: _process_place_elements(els),
        "sites": lambda els: _process_site_elements(els, dropped),
        "military": lambda els: _process_military_elements(els, dropped),
        "shops": lambda els: _process_shop_elements(els),
        "dams": lambda els: _process_dam_elements(els),
    }[category]


# category -> (property counted, singular log noun, job-log label, job-log noun)
_CATEGORY_LOG = {
    "roads": ("highway", "road segments", "Roads", "segments"),
    "water": ("water_type", "water features", "Water", "features"),
    "forests": ("type", "forest/woodland features", "Forests", "areas"),
    "buildings": ("building_type", "building footprints", "Buildings", "structures"),
    "land_use": ("type", "land use features", "Land use", "areas"),
    "trees": ("type", "single trees, tree rows and hedges", "Trees", "features"),
    "railways": ("railway", "railway ways", "Railways", "ways"),
    "power": ("power", "power line ways", "Power lines", "ways"),
    "barriers": ("type", "fences, walls and guard rails", "Barriers", "features"),
    "aeroways": ("aeroway", "runway and taxiway ways", "Runways and taxiways", "ways"),
    "landmarks": ("kind", "masts, towers, boulders and other landmarks",
                  "Masts, towers, bus stops and other landmarks", "objects"),
    "places": ("kind", "named places", "Place names", "names"),
    "sites": ("site_kind", "golf, parking and sports areas", "Golf, parking, sports grounds", "features"),
    "military": ("kind", "military areas, bunkers and ranges", "Military", "features"),
    "shops": ("kind", "shop and amenity nodes", "Shops, pubs and kiosks", "nodes"),
    "dams": ("kind", "dams", "Dams", "dams"),
}


def _build_feature_collection(category: str, elements: list, job=None) -> dict:
    """Process raw Overpass elements into a GeoJSON FeatureCollection and log it."""
    dropped: list = []
    features = _processor(category, dropped)(elements)
    prop, noun, job_label, job_noun = _CATEGORY_LOG[category]

    if dropped:
        # A relation's outline that does not close is left out rather than
        # closed with a chord (#318); say so, the area is missing from the map.
        names = ", ".join(
            (name or f"relation {rid}") for rid, name, _ in dropped[:5]
        )
        more = f" and {len(dropped) - 5} more" if len(dropped) > 5 else ""
        logger.warning(
            f"{job_label}: {len(dropped)} OSM multipolygon relation(s) have "
            f"outlines that do not close; those parts are left out: {names}{more}"
        )
        if job:
            job.add_log(
                f"{job_label}: {len(dropped)} OpenStreetMap area(s) have an outline "
                f"that does not close and were partly left out ({names}{more})",
                "warning",
            )

    counts: dict[str, int] = {}
    for feat in features:
        value = feat["properties"].get(prop, "unknown")
        counts[value] = counts.get(value, 0) + 1

    top_types = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5])
    if category == "roads":
        logger.info(
            f"Fetched {len(features)} {noun} across {len(counts)} types: {top_types}"
        )
    elif category in ("water", "forests", "trees"):
        logger.info(f"Fetched {len(features)} {noun}: {counts}")
    else:
        logger.info(f"Fetched {len(features)} {noun}. Top types: {top_types}")

    if job:
        source = counts if category in ("water", "forests", "trees") else top_types
        details = ", ".join(f"{k}: {v}" for k, v in list(source.items())[:5])
        job.add_log(f"✓ {job_label}: {len(features)} {job_noun} ({details})", "success")

    return {"type": "FeatureCollection", "features": features}


async def _fetch_category(
    bbox: dict, category: str, job=None, endpoints=None
) -> Optional[dict]:
    """Fetch a single feature category with its own Overpass query."""
    query = build_overpass_query(bbox, [category])
    logger.info(
        f"Fetching {category.replace('_', ' ')} from Overpass API "
        f"(bbox: {_bbox_to_overpass(bbox)})..."
    )
    result = await _run_overpass_query(
        query, job=job, endpoints=endpoints, query_type=describe_categories([category])
    )

    if result and "elements" in result:
        elements = result["elements"]
        if category == "roads":
            # #570: the bridges on unlisted values come back with the roads;
            # they are reported, and must not be built.
            note_unlisted_bridges(job, elements)
            elements = [e for e in elements if _matches_category(
                "roads", e.get("type", ""), e.get("tags", {}) or {})]
        # Building the geometries is seconds of CPU on a large area: off the
        # event loop (#418).
        return await asyncio.to_thread(
            _build_feature_collection, category, elements, job
        )

    logger.warning(f"No {category.replace('_', ' ')} data returned from Overpass API")
    # Every mirror failed (or answered with no usable payload) for the last
    # query this category gets. The callers turn None into an empty
    # collection, which is indistinguishable from "no roads here" — so record
    # it now, while it is still known (#281). The per-category fallback of
    # fetch_categories turns this None into an empty collection too, so the
    # "never fetched" note has to be made here as well (#395, audit L8):
    # without it the power-line block said `fetched: true` for a query that
    # failed on every mirror.
    mark_category_unavailable(job, category)
    note_unfetched(job, category)
    return None


async def fetch_roads(bbox: dict, job=None, endpoints=None) -> Optional[dict]:
    """Fetch the road network from OSM (classification, surface, width, ...)."""
    return await _fetch_category(bbox, "roads", job, endpoints)


async def fetch_water(bbox: dict, job=None, endpoints=None) -> Optional[dict]:
    """Fetch water features from OSM (lakes, rivers, coastline, wetlands)."""
    return await _fetch_category(bbox, "water", job, endpoints)


async def fetch_forests(bbox: dict, job=None, endpoints=None) -> Optional[dict]:
    """Fetch forest and woodland areas from OSM (forest, wood, scrub, tree rows)."""
    return await _fetch_category(bbox, "forests", job, endpoints)


async def fetch_buildings(bbox: dict, job=None, endpoints=None) -> Optional[dict]:
    """Fetch building footprints from OSM (type, height, levels)."""
    return await _fetch_category(bbox, "buildings", job, endpoints)


async def fetch_land_use(bbox: dict, job=None, endpoints=None) -> Optional[dict]:
    """Fetch land use areas from OSM (farmland, meadow, residential, ...)."""
    return await _fetch_category(bbox, "land_use", job, endpoints)


def _empty_fc() -> dict:
    return {"type": "FeatureCollection", "features": []}


async def fetch_categories(
    bbox: dict,
    categories=ALL_CATEGORIES,
    job=None,
    endpoints=None,
) -> dict[str, dict]:
    """Fetch several feature categories in ONE Overpass query, split client-side.

    Five separate queries need five query slots. overpass-api.de advertises two
    per IP and answers the overflow with a 504 — issue #168's roads failure was
    us competing with our own buildings query. A single unioned query needs one
    slot no matter how many categories it covers.

    Falls back to per-category queries if the merged query fails, since a large
    square asking for everything can legitimately exceed a mirror's memory or
    time budget where the individual queries would each fit.
    """
    categories = list(categories)
    if not categories:
        return {}

    query = build_overpass_query(bbox, categories, timeout=OVERPASS_MERGED_TIMEOUT)
    logger.info(
        f"Fetching {', '.join(categories)} from Overpass API in one query "
        f"(bbox: {_bbox_to_overpass(bbox)})..."
    )
    if job:
        job.add_log(
            f"Fetching {len(categories)} feature categories from OpenStreetMap "
            f"in a single query..."
        )

    result = await _run_overpass_query(
        query,
        job=job,
        endpoints=endpoints,
        http_timeout=OVERPASS_MERGED_HTTP_TIMEOUT,
        query_type=describe_categories(categories),
    )

    if result and "elements" in result:
        def build() -> dict:
            if "roads" in categories:
                note_unlisted_bridges(job, result["elements"])
            buckets = split_elements_by_category(result["elements"], categories)
            return {
                category: _build_feature_collection(category, elements, job)
                for category, elements in buckets.items()
            }

        # Seconds of shapely work on a large area: off the event loop (#418).
        return await asyncio.to_thread(build)

    logger.warning(
        "Merged Overpass query failed — falling back to one query per category"
    )
    if job:
        job.add_log(
            "Combined OpenStreetMap query failed, retrying one category at a time...",
            "warning",
        )

    # Serial, not concurrent: the merged query already failed, so the pool is
    # under strain and piling five parallel queries onto it makes things worse.
    results: dict[str, dict] = {}
    for category in categories:
        try:
            results[category] = await _fetch_category(bbox, category, job, endpoints) or _empty_fc()
        except Exception as e:
            logger.error(f"Failed to fetch {category}: {type(e).__name__}: {e}")
            if job:
                job.add_log(f"Warning: Failed to fetch {category}: {e}", "warning")
            mark_category_unavailable(job, category)
            note_unfetched(job, category)
            results[category] = _empty_fc()
    return results


def note_unfetched(job, category: str) -> None:
    """Record that ``category`` was never fetched (the query failed), as
    against fetched and empty. The power-line block of the manifest says
    ``fetched: false`` from this (#361)."""
    if job is None:
        return
    unfetched = getattr(job, "osm_unfetched", None)
    if not isinstance(unfetched, set):
        unfetched = set()
        setattr(job, "osm_unfetched", unfetched)
    unfetched.add(category)


async def fetch_all_features(bbox: dict, job=None, country: Optional[str] = None) -> dict:
    """
    Fetch all OSM features for a bounding box.
    Returns dict with roads, water, forests, buildings, land_use collections.

    Probes the mirror pool once, then runs a single merged query against the
    fastest healthy mirror and splits the response by category.
    """
    if job:
        job.add_log("Checking Overpass mirror health...")
        job.progress = 27
    endpoints = await probe_for_job(job, country)

    result = await fetch_categories(bbox, ALL_CATEGORIES, job, endpoints)
    for category in ALL_CATEGORIES:
        if result.get(category) is None:
            note_unfetched(job, category)
    result = {category: result.get(category) or _empty_fc() for category in ALL_CATEGORIES}

    if job:
        job.progress = 35
        counts = {k: len(v.get("features", [])) for k, v in result.items()}
        # Power also holds substations and transformers (#369): count lines.
        counts["power"] = sum(1 for f in result["power"].get("features", [])
                              if (f.get("geometry") or {}).get("type") == "LineString")
        job.add_log(
            f"Fetched {counts['roads']} roads, {counts['water']} water features, "
            f"{counts['forests']} forests, {counts['buildings']} buildings, "
            f"{counts['land_use']} land use areas, "
            f"{counts['trees']} single trees, tree rows and hedges"
            + (f", {counts['railways']} railway ways" if counts.get("railways") else "")
            + (f", {counts['power']} power line ways" if counts.get("power") else "")
            + (f", {counts['barriers']} fences, walls and gates" if counts.get("barriers") else ""),
            "success"
        )

    return result


# ---------------------------------------------------------------------------
# Road signs (issue #311): point data, fetched on its own
# ---------------------------------------------------------------------------
# Kept apart from the feature categories above: a sign needs the nodes the
# roads are made of (where a stop or a level crossing is, where one speed
# limit meets another), which the GeoJSON of those categories drops. One
# query, asked only for maps that place signs.

SIGN_ROAD_VALUES = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|"
    "living_street|motorway_link|trunk_link|primary_link|secondary_link|"
    "tertiary_link|service"
    # The same ways the road query takes, so the network a junction is read
    # from has no hole where a bridge is. fetch_road_sign_points gives each
    # the class of its road before a sign rule sees it.
    f"|{ROAD_UNKNOWN_CLASS}"
)


# What a map with Swedish Objects places beside its buildings and
# has no use for otherwise (#766), so it is its own query, asked with the pack
# only: tag -> the kind of config.scandi_landmarks.STREET_OBJECTS.
_STREET_OBJECT_KINDS: tuple[tuple[str, str, str], ...] = (
    ("amenity", "fuel", "fuel"),
    ("amenity", "recycling", "recycling"),
    ("amenity", "post_box", "post_box"),
    ("amenity", "telephone", "telephone"),
    ("information", "board", "notice_board"),
    ("man_made", "flagpole", "flagpole"),
    ("leisure", "playground", "playground_point"),
)


def street_object_kind(elem_type: str, tags: dict) -> Optional[str]:
    """The street object an element is, or None. A recycling centre is no
    row of containers, and a playground drawn as an area is the land use's
    (services.playgrounds)."""
    for key, value, kind in _STREET_OBJECT_KINDS:
        if tags.get(key) != value:
            continue
        if kind == "recycling" and tags.get("recycling_type") != "container":
            return None
        if elem_type != "node" and kind not in ("fuel", "recycling"):
            return None
        return kind
    return None


def build_street_object_query(bbox: dict, timeout: int = None) -> str:
    """The Overpass query for ``fetch_street_objects``."""
    budget = timeout if timeout is not None else OVERPASS_TIMEOUT
    nodes = "\n".join(f'      node["{key}"="{value}"];' for key, value, _ in _STREET_OBJECT_KINDS)
    return f"""
    [out:json][timeout:{budget}][bbox:{_bbox_to_overpass(bbox)}];
    (
{nodes}
      way["amenity"~"^(fuel|recycling)$"];
    );
    out body geom;
    """


async def fetch_street_objects(bbox: dict, job=None, endpoints=None) -> list[dict]:
    """The street objects of the area as point features, a way at the middle
    of its outline with a petrol station's outline kept (``outline``). Empty
    when every mirror failed: like the road signs, they are optional."""
    result = await _run_overpass_query(
        build_street_object_query(bbox), job=job, endpoints=endpoints, query_type="street objects",
    )
    if result is None:
        _note_local_only_failure(job)
    out = []
    for elem in (result or {}).get("elements") or []:
        tags = elem.get("tags") or {}
        kind = street_object_kind(elem.get("type"), tags)
        if kind is None:
            continue
        props = {"osm_id": elem["id"], "osm_type": elem["type"], "name": tags.get("name", ""),
                 "street_object": kind, "kind": kind}
        if elem["type"] == "node" and "lat" in elem and "lon" in elem:
            lon, lat = float(elem["lon"]), float(elem["lat"])
        else:
            coords = extract_coords_from_geometry(elem.get("geometry") or [])
            if len(coords) < 3:
                continue
            ring = coords[:-1] if coords[0] == coords[-1] else coords
            lon = sum(c[0] for c in ring) / len(ring)
            lat = sum(c[1] for c in ring) / len(ring)
            if kind == "fuel" and len(coords) >= 4:
                props["outline"] = coords
        out.append({"type": "Feature", "properties": props,
                    "geometry": {"type": "Point", "coordinates": [lon, lat]}})
    return out


def build_sign_query(bbox: dict, timeout: int = None) -> str:
    """The Overpass query for ``fetch_road_sign_points``."""
    budget = timeout if timeout is not None else OVERPASS_TIMEOUT
    roads = f'["highway"~"^({SIGN_ROAD_VALUES})$"]'
    return f"""
    [out:json][timeout:{budget}][bbox:{_bbox_to_overpass(bbox)}];
    (
      node["highway"="stop"];
      node["highway"="give_way"];
      node["highway"="traffic_signals"];
      node["railway"="level_crossing"];
      node["highway"="crossing"];
    )->.signs;
    .signs out body;
    way{roads};
    out body geom;
    """


async def fetch_road_sign_points(bbox: dict, job=None, endpoints=None) -> Optional[dict]:
    """Stops, give-ways, traffic signals, level crossings, pedestrian
    crossings, and every road way of the signed classes (the junction
    give-way of #377 needs the whole network, not only the ways through a
    sign node).

    Returns ``{"nodes": [...], "ways": [...]}``: a node is
    ``{"id", "lon", "lat", "tags"}``, a way ``{"id", "tags", "nodes",
    "coords"}`` with ``coords[i]`` the ``[lon, lat]`` of ``nodes[i]``.
    ``None`` when every mirror failed: like every service failure, the caller
    goes on without signs.
    """
    query = build_sign_query(bbox)
    logger.info(f"Fetching road sign points from Overpass API (bbox: {_bbox_to_overpass(bbox)})...")
    result = await _run_overpass_query(
        query, job=job, endpoints=endpoints, query_type="road sign points",
    )
    if not result or "elements" not in result:
        logger.warning("No road sign data returned from Overpass API; no signs are placed")
        _note_local_only_failure(job)
        return None
    nodes, ways = [], []
    for elem in result["elements"]:
        if elem.get("type") == "node" and "lat" in elem:
            nodes.append({"id": elem["id"], "lon": float(elem["lon"]),
                          "lat": float(elem["lat"]), "tags": elem.get("tags", {})})
        elif elem.get("type") == "way":
            ids, geometry = elem.get("nodes") or [], elem.get("geometry") or []
            if len(ids) < 2 or len(ids) != len(geometry):
                continue
            ways.append({
                "id": elem["id"], "tags": elem.get("tags", {}), "nodes": list(ids),
                "coords": [[float(p["lon"]), float(p["lat"])] for p in geometry],
            })
    tagged = [w["tags"].get("highway", "") for w in ways]
    built = resolve_unknown_road_classes(
        [(highway, w["nodes"]) for highway, w in zip(tagged, ways)]
    )
    for way, old, new in zip(ways, tagged, built):
        if new != old:
            way["tags"] = {**way["tags"], "highway": new}
    _log_unknown_road_classes(tagged, built, "sign network ways")
    return {"nodes": nodes, "ways": ways}
