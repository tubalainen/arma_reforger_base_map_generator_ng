"""
Road processing service.

Processes OSM road data into Arma Reforger spline data:
- Classifies roads by type (motorway, gravel, dirt, etc.)
- Infers surface type and width from OSM tags + country rules
- Generates spline control points
- Maps to Enfusion road generator prefabs
"""

import logging
import math
from typing import Optional

import numpy as np

from config import (
    ROAD_DEFAULT_SURFACE,
    ROAD_DEFAULT_WIDTH,
    ROAD_ENFUSION_PREFAB,
    validate_road_prefab,
)
from config.roads import (
    AEROWAY_DEFAULT_WIDTH_M,
    AEROWAY_ROAD_CLASSES,
    aeroway_prefab,
    ROAD_SIDEWALK_BUILT_UP_BUILDING_M,
    PREFAB_SURFACE,
    ROAD_BUILT_WIDTH_PROP,
    ROAD_ASPHALT_MAIN_MIN_WIDTH_M,
    ROAD_ASPHALT_MAIN_PREFAB,
    ROAD_ASPHALT_MINOR_PREFAB,
    ROAD_MINOR_PREFAB_ONLY_CLASSES,
    ROAD_CLIP_MARGIN_M,
    ROAD_EDGE_BOX_SLACK_M,
    ROAD_EDGE_HEADING_M,
    ROAD_EDGE_JOIN_M,
    ROAD_LANES_SHOULDER_M,
    ROAD_TAGGED_WIDTH_FLOOR_M,
    ROAD_PREFAB_BY_CLASS,
    ROAD_PREFAB_BY_WIDTH_HIGHWAYS,
    ROAD_TRAIL_SERVICE_KINDS,
    ROAD_TRAIL_TRACK_WIDTH_M,
    ROAD_TRAIL_TRACKTYPES,
    ROAD_UNPAVED_ROAD_MIN_WIDTH_M,
    ROAD_UNPAVED_ROAD_WIDTH_M,
    road_built_width_m,
    road_width_for,
    ROAD_DITCH_CLASSES,
    ROAD_DITCH_COUNTRIES,
    ROAD_FOOT_CYCLE_CLASSES,
    ROAD_FOOT_CYCLE_GRAVEL_SURFACES,
    ROAD_FOOT_CYCLE_GRAVEL_WIDTH_M,
    ROAD_FOOT_CYCLE_PAVED_SURFACES,
    ROAD_FOOT_CYCLE_WIDTH_M,
    ROAD_KIND_FOOT_CYCLE,
    ROAD_KIND_PROP,
    ROAD_KIND_STONE,
    ROAD_KIND_TRACTOR,
    ROAD_STONE_CLASSES,
    ROAD_STONE_PREFAB,
    ROAD_STONE_SURFACES,
    stone_streets_enabled,
    ROAD_NATURAL_PATH_SURFACES,
    ROAD_NATURAL_PATH_WIDTH_M,
    ROAD_PATH_LIT_PROP,
    ROAD_TRACTOR_PREFAB,
    ROAD_TRACTOR_SURFACE,
    ROAD_TRACTOR_WIDTH_M,
    ROAD_DITCH_PROP,
    ROAD_STUB_PAINT_ONLY_CLASSES,
    ROAD_STUB_PAINT_ONLY_MAX_M,
    ROAD_SURFACE_PROP,
    ROAD_FIT_BETWEEN_HOUSES_CLASSES,
    ROAD_FIT_NARROWER_SHARE,
    ROAD_FIT_STATION_M,
    ROAD_FIT_STEP_M,
    ROAD_WIDTH_OVERRIDE_MIN_M,
    ROAD_WIDTH_PROP,
    URBAN_LAND_USE_TYPES,
)
from config.lm_trails import LM_TRAILS_SOURCE, LM_TRAILS_TRACTOR_TYPE
from services.road_bridges import is_deck_bridge
from services.road_topology import build_road_network, metres_between

logger = logging.getLogger(__name__)


# Country-specific road surface inference rules (fallback from config)
DEFAULT_ROAD_RULES = {
    "track_surface_default": "gravel",
    "residential_rural_surface": "asphalt",
    "forest_road_surface": "gravel",
}

def infer_road_surface(
    highway_type: str,
    osm_surface: str,
    country_code: str,
    is_in_forest: bool = False,
    is_in_urban: bool = False,
) -> str:
    """
    Infer road surface material from OSM tags and context.

    Priority:
    1. Explicit OSM surface tag
    2. Country-specific rules based on highway type and context
    3. Default rules

    A runway or taxiway (#390) is concrete whatever its tag says: only
    paved ones reach the network (``services.aeroways``).

    A foot or cycle path (#637, ``ROAD_FOOT_CYCLE_CLASSES``) is asphalt with
    a paved tag, the gravel trail with a literal ``surface=gravel`` and the
    stone-dust strip (``"dirt"``, RG_TrailDirt_01) with any other tag;
    untagged it is asphalt in a town and the strip outside one. For these
    classes ``is_in_urban`` is "inside a town" as the classifier tests it.
    """
    if highway_type in AEROWAY_ROAD_CLASSES:
        return "concrete"
    if highway_type in ROAD_FOOT_CYCLE_CLASSES:
        tag = (osm_surface or "").strip().lower()
        if not tag:
            return "asphalt" if is_in_urban else "dirt"
        if tag in ROAD_FOOT_CYCLE_PAVED_SURFACES:
            return "asphalt"
        if tag in ROAD_FOOT_CYCLE_GRAVEL_SURFACES:
            return "gravel"
        return "dirt"
    # If OSM has explicit surface tag, use it
    if osm_surface:
        surface_map = {
            "asphalt": "asphalt",
            "paved": "asphalt",
            "concrete": "asphalt",
            "concrete:plates": "asphalt",
            "concrete:lanes": "asphalt",
            "sett": "asphalt",
            "cobblestone": "asphalt",
            "paving_stones": "asphalt",
            "unhewn_cobblestone": "asphalt",   # #617: a stone street
            "gravel": "gravel",
            "fine_gravel": "gravel",
            "compacted": "gravel",
            "dirt": "dirt",
            "earth": "dirt",
            "ground": "dirt",
            "mud": "dirt",
            "sand": "dirt",
            "grass": "dirt",
            "unpaved": "gravel",
        }
        return surface_map.get(osm_surface, "gravel")

    rules = ROAD_DEFAULT_SURFACE.get(country_code, DEFAULT_ROAD_RULES)

    # Infer from highway type and context
    if highway_type in ("motorway", "motorway_link", "trunk", "trunk_link",
                         "primary", "primary_link", "secondary", "secondary_link"):
        return "asphalt"

    if highway_type in ("tertiary", "tertiary_link"):
        return "asphalt"

    if highway_type == "residential":
        if is_in_urban:
            return "asphalt"
        return rules.get("residential_rural_surface", "asphalt")

    if highway_type == "unclassified":
        return "asphalt" if is_in_urban else "gravel"

    if highway_type == "service":
        return "asphalt" if is_in_urban else "gravel"

    if highway_type == "track":
        if is_in_forest:
            return rules.get("forest_road_surface", "gravel")
        return rules.get("track_surface_default", "gravel")

    if highway_type == "bridleway":
        return "dirt"

    # #584: a pedestrian street is a town's paved street, in town or not
    # (a street bridge lies over water, outside any land use).
    if highway_type == "pedestrian":
        return "asphalt"

    return "gravel"


def unpaved_road_kind(
    highway_type: str, surface: str, tracktype: str = "", service: str = "",
) -> Optional[str]:
    """Whether a track or an unpaved service way is built as a ``"road"`` or
    a ``"trail"`` (#465); ``None`` for any other way.

    A track is a road unless it is tagged a rough one (grade4/5). An unpaved
    service way is a road unless it is a driveway or a parking aisle. The
    owner's rules, 2026-12-13 (config.roads, ROAD_TRAIL_TRACKTYPES).
    """
    tracktype = (tracktype or "").strip().lower()
    service = (service or "").strip().lower()
    if highway_type == "track":
        return "trail" if tracktype in ROAD_TRAIL_TRACKTYPES else "road"
    if highway_type == "service" and surface in ("gravel", "dirt"):
        return "trail" if service in ROAD_TRAIL_SERVICE_KINDS else "road"
    return None


def road_kind(
    highway_type: str, surface: str, tracktype: str = "", lm_type: str = "",
    osm_surface: str = "",
) -> str:
    """What a way is beyond its class (#637, ``ROAD_KIND_PROP``): a foot or
    cycle path, a tractor road, a stone street (#617), or ``""`` for any
    other road.

    A stone street: a ``ROAD_STONE_CLASSES`` way whose own ``surface`` tag
    (``osm_surface``) is one of ``ROAD_STONE_SURFACES``, once the cobblestone
    road's narrow width is measured (``stone_streets_enabled``). It keeps the
    asphalt surface the classifier gives it (paint, bed, lights); only its
    prefab is the cobblestone road (``select_road_prefab``).

    A tractor road is an unpaved track tagged a rough one (grade4/5, the
    track #465 leaves a trail) or a Lantmäteriet Traktorväg (#635, which
    arrives as a ``highway=path``, so it keeps a path's rules: no ditch, a
    ford, no bridge deck). ``surface`` is the inferred one.
    """
    if (lm_type or "") == LM_TRAILS_TRACTOR_TYPE:
        return ROAD_KIND_TRACTOR
    if highway_type == "track" and surface in ("gravel", "dirt") and (
        unpaved_road_kind(highway_type, surface, tracktype) == "trail"
    ):
        return ROAD_KIND_TRACTOR
    if highway_type in ROAD_FOOT_CYCLE_CLASSES:
        return ROAD_KIND_FOOT_CYCLE
    if (highway_type in ROAD_STONE_CLASSES and surface == "asphalt"
            and (osm_surface or "").strip().lower() in ROAD_STONE_SURFACES
            and stone_streets_enabled()):
        return ROAD_KIND_STONE
    return ""


def foot_cycle_width(highway_type: str, osm_surface: str, surface: str) -> float:
    """Width of a foot or cycle path (#637): its class's, whatever a width
    tag says. The gravel trail keeps its prefab's own width, and a path
    with no made surface is ``ROAD_NATURAL_PATH_WIDTH_M`` wide."""
    if surface == "gravel":
        return ROAD_FOOT_CYCLE_GRAVEL_WIDTH_M
    tag = (osm_surface or "").strip().lower()
    if highway_type == "path" and surface == "dirt" and tag in ROAD_NATURAL_PATH_SURFACES:
        return ROAD_NATURAL_PATH_WIDTH_M
    return ROAD_FOOT_CYCLE_WIDTH_M[highway_type]


def infer_road_width(
    highway_type: str,
    osm_width: str,
    osm_lanes: str,
    surface: str,
    tracktype: str = "",
    service: str = "",
) -> float:
    """Infer road width in meters.

    A ``width`` tag wins, then ``lanes``, then the class default. A width from
    ``lanes`` gets the class's shoulder allowance, and a width from either tag
    is held at the class's floor (#426), so ``lanes=1`` on a main road builds
    a lane with shoulders, not a 3.5 m strip.

    A track or unpaved service way that is a road (#465,
    :func:`unpaved_road_kind`) is 4.5 m by default and never narrower than
    4 m, so it is built as a road; a trail one keeps the trail's width.
    """
    floor = ROAD_TAGGED_WIDTH_FLOOR_M.get(highway_type, 0.0)
    kind = unpaved_road_kind(highway_type, surface, tracktype, service)
    if kind == "road":
        floor = max(floor, ROAD_UNPAVED_ROAD_MIN_WIDTH_M)
        if not osm_width and not osm_lanes:
            return ROAD_UNPAVED_ROAD_WIDTH_M
    elif kind == "trail" and highway_type == "track" and not osm_width and not osm_lanes:
        return ROAD_TRAIL_TRACK_WIDTH_M
    # Use explicit width if available
    if osm_width:
        try:
            return max(floor, float(osm_width.replace("m", "").strip()))
        except ValueError:
            pass

    # Infer from lanes
    if osm_lanes:
        try:
            lanes = int(osm_lanes)
            lane_width = 3.5 if surface == "asphalt" else 2.5
            shoulder = ROAD_LANES_SHOULDER_M.get(highway_type, 0.0)
            return max(floor, lanes * lane_width + shoulder)
        except ValueError:
            pass

    # Default widths from config
    if highway_type in AEROWAY_ROAD_CLASSES:
        return AEROWAY_DEFAULT_WIDTH_M[highway_type]
    road_info = ROAD_DEFAULT_WIDTH.get(highway_type)
    if road_info:
        return road_info["width"]

    return 4.0


def get_width_class(width: float) -> str:
    """Classify road width for prefab selection."""
    if width >= 7:
        return "wide"
    elif width >= 4:
        return "medium"
    else:
        return "narrow"


def select_road_prefab(highway_type: str, surface: str, width: float, kind: str = "") -> str:
    """The generator prefab for a classified road. ``kind``: its
    ``ROAD_KIND_PROP``; a tractor road is the narrowed forest road (#637).

    The prefab follows the surface (#266). OSM_ROAD_TAGS picks the class of
    road within a surface (motorway vs tertiary asphalt), but it holds one
    static surface per highway type, so on its own it gave gravel roads an
    asphalt mesh with dashed centre lines. Its choice is kept only when that
    prefab paints the surface this road was classified as; otherwise the
    prefab comes from (surface, width class).

    And an asphalt prefab follows the width it builds (#317): a 12 m one only
    for a road at least ``ROAD_ASPHALT_MAIN_MIN_WIDTH_M`` wide, an 8 m one for
    anything narrower. That holds for a ``width`` or ``lanes`` tag too, not
    only for the highway type's default. A pedestrian street never gets the
    12 m one, whose mesh has a centre line (#584).

    A runway or taxiway (#390) gets the concrete runway nearest its width.
    """
    if highway_type in AEROWAY_ROAD_CLASSES:
        return aeroway_prefab(width)
    if kind == ROAD_KIND_TRACTOR:
        return ROAD_TRACTOR_PREFAB
    if kind == ROAD_KIND_STONE:
        return ROAD_STONE_PREFAB
    prefab = ROAD_ENFUSION_PREFAB.get(highway_type)
    if PREFAB_SURFACE.get(prefab) != surface or highway_type in ROAD_PREFAB_BY_WIDTH_HIGHWAYS:
        prefab = ROAD_PREFAB_BY_CLASS.get((surface, get_width_class(width)))
    # Snap to a known-good Atlas 2 prefab so we never write a fabricated
    # name that fails to resolve in Workbench.
    prefab = validate_road_prefab(prefab or "")
    if PREFAB_SURFACE.get(prefab) == "asphalt":
        is_main = road_built_width_m(prefab) >= ROAD_ASPHALT_MAIN_MIN_WIDTH_M
        if highway_type in ROAD_MINOR_PREFAB_ONLY_CLASSES:
            prefab = ROAD_ASPHALT_MINOR_PREFAB
        elif width >= ROAD_ASPHALT_MAIN_MIN_WIDTH_M and not is_main:
            prefab = ROAD_ASPHALT_MAIN_PREFAB
        elif width < ROAD_ASPHALT_MAIN_MIN_WIDTH_M and is_main:
            prefab = ROAD_ASPHALT_MINOR_PREFAB
    return prefab


def road_may_have_ditch(props: dict, country_code: str) -> bool:
    """Whether a road may run between ditches (#332): a rural road class, on
    the ground, on a map of a Nordic country.

    Only the road's own tags and the map's country decide, and both are keys
    the network merges roads by, so every road of the network agrees with
    the ways it was made from. Where the ditch is actually cut (not in town,
    not near a building, not beside water) is the road bed's business.
    """
    if (country_code or "").upper() not in ROAD_DITCH_COUNTRIES:
        return False
    if (props.get("highway") or "unclassified") not in ROAD_DITCH_CLASSES:
        return False
    for key in ("bridge", "tunnel"):
        if props.get(key) not in (None, "", "no", False):
            return False
    return True


def is_road_tunnel(props: dict) -> bool:
    """A road way in a tunnel (``tunnel=yes``), which the map cannot hold
    (#396): a heightfield has no tunnel, so its spline would be draped over
    the hill above and its paint would run across the hilltop. The road
    ends at the portals. One predicate for the splines and the masks.

    Only ``yes``: a ``building_passage`` runs through a building at ground
    level, and ``culvert`` is water under the road, not a road."""
    return str((props or {}).get("tunnel") or "").strip().lower() == "yes"


def feature_built_width_m(feature: dict) -> float:
    """Width of the road that will be built along a classified road feature.

    Read by the heightmap's road bed and by the road paint, so the ground is
    level and painted exactly as far as the road reaches. Needs the stamps of
    :func:`classify_road_features`.
    """
    props = feature.get("properties") or {}
    width = float(props[ROAD_WIDTH_PROP])
    kind = props.get(ROAD_KIND_PROP) or ""
    return road_width_for(select_road_prefab(
        props.get("highway") or "unclassified",
        props[ROAD_SURFACE_PROP],
        width,
        kind,
    ), width, kind)


def _tagged_width(props: dict) -> bool:
    """Whether :func:`infer_road_width` reads the width off the way's tags."""
    try:
        float((props.get("width") or "").replace("m", "").strip())
        return True
    except ValueError:
        pass
    try:
        int(props.get("lanes") or "")
        return True
    except ValueError:
        return False


def width_between_houses(coords: list, houses, widest_m: float) -> float:
    """How wide a road along ``coords`` (lon/lat) can be before it runs into
    ``houses`` (:func:`_polygon_index`), in metres (#793).

    Twice the distance to the nearest house, every ``ROAD_FIT_STATION_M``:
    the road is built evenly to both sides of its line. All but
    ``ROAD_FIT_NARROWER_SHARE`` of the way is at least that wide. Rounded
    down to ``ROAD_FIT_STEP_M``, ``ROAD_WIDTH_OVERRIDE_MIN_M`` at least and
    ``widest_m`` at most. A stretch inside a house is a passage through it
    and says nothing about the street.
    """
    import numpy as np
    import shapely

    if houses is None:
        return widest_m
    line = np.asarray([c[:2] for c in coords], dtype=np.float64)
    m_lat = 111_320.0
    lon, lat = line[:, 0].mean(), line[:, 1].mean()
    scale = np.array([m_lat * max(np.cos(np.radians(lat)), 1e-6), m_lat])
    local = (line - (lon, lat)) * scale
    reach = widest_m / 2.0
    low, high = local.min(axis=0) - reach, local.max(axis=0) + reach
    near = houses.query(shapely.box(*(low / scale + (lon, lat)), *(high / scale + (lon, lat))))
    if not len(near):
        return widest_m
    walls = shapely.union_all(shapely.transform(
        houses.geometries[near], lambda xy: (xy - (lon, lat)) * scale,
    ))
    path = shapely.LineString(local)
    count = max(2, int(np.ceil(path.length / ROAD_FIT_STATION_M)) + 1)
    points = shapely.line_interpolate_point(path, np.linspace(0.0, path.length, count))
    free = 2.0 * shapely.distance(points, walls)
    free = free[free > 0.0]
    if not free.size:
        return widest_m
    width = float(np.quantile(free, ROAD_FIT_NARROWER_SHARE))
    width = np.floor(width / ROAD_FIT_STEP_M + 1e-6) * ROAD_FIT_STEP_M
    return float(min(widest_m, max(ROAD_WIDTH_OVERRIDE_MIN_M, width)))


def _polygon_index(collection: Optional[dict], types: Optional[frozenset] = None):
    """STRtree over a collection's polygons, or None when there are none.

    With ``types``, only features whose ``type`` property is in it count.
    """
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    polygons = []
    for feature in (collection or {}).get("features") or []:
        if types is not None and (feature.get("properties") or {}).get("type") not in types:
            continue
        geom = feature.get("geometry") or {}
        if geom.get("type") not in ("Polygon", "MultiPolygon") or not geom.get("coordinates"):
            continue
        try:
            poly = shape(geom)
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception as exc:  # noqa: BLE001 - one bad polygon must not drop the rest
            logger.debug(f"Skipping unreadable polygon: {exc}")
            continue
        if not poly.is_empty:
            polygons.append(poly)
    return STRtree(polygons) if polygons else None


def classify_road_features(
    road_features: Optional[dict],
    land_use: Optional[dict],
    country_code: str,
    forests: Optional[dict] = None,
    buildings: Optional[dict] = None,
) -> dict:
    """
    Classify every road once and stamp the result on the feature (#265).

    This is the single road classifier. Both consumers — the surface masks
    (:func:`services.surface_mask_generator.generate_surface_masks`) and the
    splines (:func:`process_roads`) — call it and then read only the stamped
    ``inferred_surface`` / ``inferred_width_m`` properties, so a road's paint
    and its spline cannot disagree.

    Rules, which are the same for both consumers by construction:

    * **Urban context** is a polygon test: a road is urban when the middle
      vertex of its line lies inside a land-use polygon whose ``type`` is in
      ``URBAN_LAND_USE_TYPES``. That is what the masks always did; the splines
      used to treat every residential/service/living_street road as urban,
      which made untagged rural farm roads asphalt splines over gravel paint.
    * **Forest context** is the same test against ``forests``, the polygons the
      masks paint as forest and pine floor: a road is in forest when its middle
      vertex lies inside one. It only matters for an untagged ``track``, which
      takes the country's ``forest_road_surface`` there (dirt in EE and LV,
      #297). Before #297 the classifier passed ``is_in_forest=False`` always.
    * **Missing ``highway``** reads as ``unclassified``. A feature in the road
      collection is a road; the splines already did this, the masks dropped it.
    * **MultiLineString** is split into one LineString feature per part. The
      splines used to skip it entirely, the masks painted only its first part.
    * Anything that is not a line is dropped — neither consumer could use it.

    Idempotent: a collection whose features are all stamped is returned as is,
    so the pipeline can classify once up front (in WGS84, before the masks
    project the features) and the consumers' own calls become no-ops.

    Returns a new FeatureCollection; the input is not modified.
    """
    features = (road_features or {}).get("features") or []
    if features and all(
        ROAD_SURFACE_PROP in (f.get("properties") or {}) for f in features
    ):
        return road_features

    from shapely.geometry import Point

    urban_index = _polygon_index(land_use, URBAN_LAND_USE_TYPES)
    forest_index = _polygon_index(forests)
    building_index = _polygon_index(buildings)

    def _mid_inside(index, coords: list) -> bool:
        if index is None:
            return False
        mid = coords[len(coords) // 2]
        return len(index.query(Point(mid[0], mid[1]), predicate="intersects")) > 0

    def _mid_near(index, coords: list, metres: float) -> bool:
        """A polygon of ``index`` within ``metres`` of the line's middle
        vertex, measured in metres on a local plane (WGS84 in, so the
        degrees are scaled at the vertex's latitude)."""
        if index is None:
            return False
        import math

        from shapely import affinity
        from shapely.geometry import box

        lon, lat = coords[len(coords) // 2][:2]
        m_lat = 111_320.0
        m_lon = m_lat * max(math.cos(math.radians(lat)), 1e-6)
        dlon, dlat = metres / m_lon, metres / m_lat
        mid = Point(0.0, 0.0)
        for i in index.query(box(lon - dlon, lat - dlat, lon + dlon, lat + dlat)):
            local = affinity.affine_transform(
                index.geometries[i], [m_lon, 0, 0, m_lat, -lon * m_lon, -lat * m_lat],
            )
            if local.distance(mid) <= metres:
                return True
        return False

    classified = []
    sidewalks = {"kept_in_built_up": 0, "dropped_outside_built_up": 0}
    fitted_ways = 0
    for feature in features:
        geom = feature.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "LineString":
            parts = [coords]
        elif gtype == "MultiLineString":
            parts = list(coords)
        else:
            continue

        props = dict(feature.get("properties") or {})
        highway = props.get("highway") or "unclassified"
        props["highway"] = highway
        for part in parts:
            if not part or len(part) < 2:
                continue
            in_urban = _mid_inside(urban_index, part)
            # #323, the owner's rule: a sidewalk mapped as its own way is a
            # narrow path of its own in a built-up area, and nothing outside
            # one, where the street's shoulder stands in for it. Built-up:
            # urban land use, or a building within
            # ROAD_SIDEWALK_BUILT_UP_BUILDING_M (land use alone missed most
            # of a town's sidewalks, which run between its polygons).
            if is_sidewalk(props):
                built_up = in_urban or _mid_near(
                    building_index, part, ROAD_SIDEWALK_BUILT_UP_BUILDING_M,
                )
                if not built_up:
                    sidewalks["dropped_outside_built_up"] += 1
                    continue
                sidewalks["kept_in_built_up"] += 1
            # #637: a foot or cycle path with no surface tag is paved
            # inside a town: urban land use, or a building within
            # ROAD_SIDEWALK_BUILT_UP_BUILDING_M (the #323 built-up test).
            in_town = in_urban
            if (highway in ROAD_FOOT_CYCLE_CLASSES and not in_town
                    and not (props.get("surface") or "").strip()):
                in_town = _mid_near(
                    building_index, part, ROAD_SIDEWALK_BUILT_UP_BUILDING_M,
                )
            surface = infer_road_surface(
                highway, props.get("surface") or "", country_code,
                is_in_forest=_mid_inside(forest_index, part),
                is_in_urban=in_town,
            )
            kind = road_kind(
                highway, surface, props.get("tracktype") or "", props.get("lm_type") or "",
                props.get("surface") or "",
            )
            if kind == ROAD_KIND_TRACTOR:
                surface, width = ROAD_TRACTOR_SURFACE, ROAD_TRACTOR_WIDTH_M
            elif kind == ROAD_KIND_FOOT_CYCLE:
                # A Lantmäteriet line's surface is the file's own stamp,
                # not a tag: its footpath is a natural path.
                tagged = "" if props.get("source") == LM_TRAILS_SOURCE else (
                    props.get("surface") or "")
                width = foot_cycle_width(highway, tagged, surface)
            else:
                width = infer_road_width(
                    highway, props.get("width") or "", props.get("lanes") or "", surface,
                    tracktype=props.get("tracktype") or "",
                    service=props.get("service") or "",
                )
                if highway in ROAD_FIT_BETWEEN_HOUSES_CLASSES and not _tagged_width(props):
                    fitted = width_between_houses(part, building_index, width)
                    fitted_ways += fitted < width
                    width = fitted
            part_props = dict(props)
            part_props[ROAD_SURFACE_PROP] = surface
            part_props[ROAD_WIDTH_PROP] = width
            part_props[ROAD_KIND_PROP] = kind
            part_props[ROAD_BUILT_WIDTH_PROP] = road_width_for(
                select_road_prefab(highway, surface, width, kind), width, kind,
            )
            # #637: a path is lit by its own `lit=yes` only; stamped so that
            # a lit path is not stitched into a dark one.
            if kind == ROAD_KIND_FOOT_CYCLE and (
                str(props.get("lit") or "").strip().lower() == "yes"
            ):
                part_props[ROAD_PATH_LIT_PROP] = "yes"
            # A tractor road has no ditch, from either source (owner,
            # 2026-12-19): it is a pair of wheel tracks over the field or
            # through the forest, not a built road.
            part_props[ROAD_DITCH_PROP] = (
                kind != ROAD_KIND_TRACTOR and road_may_have_ditch(props, country_code)
            )
            classified.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": part},
                "properties": part_props,
            })

    if fitted_ways:
        logger.info(f"{fitted_ways} pedestrian street(s) built narrower, between the houses beside them (#793)")
    return {
        **(road_features or {"type": "FeatureCollection"}),
        "features": classified,
        ROAD_SIDEWALK_STATS: sidewalks,
    }


def is_sidewalk(props: dict) -> bool:
    """A sidewalk mapped as a way of its own: ``footway=sidewalk`` (on a
    ``highway=footway`` or ``path``), the OSM convention."""
    return (props.get("footway") or "") == "sidewalk"


# Set on the classified collection: what the sidewalk rule did (#323).
ROAD_SIDEWALK_STATS = "sidewalk_stats"

# Set on a FeatureCollection that `build_network` produced.
ROAD_NETWORK_FLAG = "road_network_built"


def build_network(
    road_features: Optional[dict],
    land_use: Optional[dict],
    country_code: str,
    forests: Optional[dict] = None,
    buildings: Optional[dict] = None,
) -> dict:
    """Classify the roads and stitch them into the network the splines use.

    Returns a FeatureCollection of junction-to-junction roads (WGS84), each
    stamped by :func:`classify_road_features`, flagged so :func:`process_roads`
    does not build it a second time. The heightmap's road bed and the surface
    masks rasterise this collection, and the splines are made from it, so all
    three follow one geometry (#317).
    """
    classified = classify_road_features(
        road_features, land_use, country_code, forests, buildings,
    )
    features, stats = build_road_network(list(classified.get("features") or []))
    return {
        "type": "FeatureCollection",
        "features": features,
        ROAD_NETWORK_FLAG: True,
        "topology_stats": stats,
        ROAD_SIDEWALK_STATS: classified.get(ROAD_SIDEWALK_STATS),
    }


def paint_only_stubs(features: list[dict]) -> set[int]:
    """Indices of the network roads that are painted but not built (#420):
    a road of ``ROAD_STUB_PAINT_ONLY_CLASSES`` with a free end (no other
    road has a vertex there), shorter than ``ROAD_STUB_PAINT_ONLY_MAX_M``,
    not on a bridge. Only whole roads are left out, so no other road's centre
    line, junction or split changes."""
    def key(c):
        return (round(float(c[0]), 7), round(float(c[1]), 7))

    candidates = []
    for i, f in enumerate(features):
        props = f.get("properties") or {}
        geom = f.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if (geom.get("type") != "LineString" or len(coords) < 2
                or props.get("highway") not in ROAD_STUB_PAINT_ONLY_CLASSES
                or props.get("bridge") not in (None, "", "no", False)):
            continue
        length = sum(metres_between(a, b) for a, b in zip(coords, coords[1:]))
        if length < ROAD_STUB_PAINT_ONLY_MAX_M:
            candidates.append(i)
    if not candidates:
        return set()
    ends = {}
    for i in candidates:
        coords = features[i]["geometry"]["coordinates"]
        ends[i] = (key(coords[0]), key(coords[-1]))
    wanted = {k for pair in ends.values() for k in pair}
    owners: dict[tuple, set] = {k: set() for k in wanted}
    for j, f in enumerate(features):
        geom = f.get("geometry") or {}
        if geom.get("type") != "LineString":
            continue
        for c in geom.get("coordinates") or []:
            k = key(c)
            if k in owners:
                owners[k].add(j)
    return {
        i for i, (a, b) in ends.items()
        if owners[a] <= {i} or owners[b] <= {i}
    }


def process_roads(
    road_features: dict,
    country_code: str,
    terrain_origin: tuple = (0, 0),
    terrain_bounds: Optional[dict] = None,
    job = None,
    land_use: Optional[dict] = None,
    forests: Optional[dict] = None,
) -> dict:
    """
    Process OSM road features into Enfusion-ready spline data.

    Args:
        road_features: GeoJSON FeatureCollection of roads
        country_code: ISO country code for country-specific rules
        terrain_origin: (x, y) origin offset for terrain coordinates
        terrain_bounds: Bounding box for coordinate transformation
        job: Optional MapGenerationJob for logging
        land_use: Land-use polygons, for the urban test in
            :func:`classify_road_features`. Unused when the roads arrive
            already classified, which is how the pipeline calls this.
        forests: Forest polygons, for the forest test there; same caveat.

    Returns:
        Dict with processed road data including spline points and prefab mapping
    """
    road_features = classify_road_features(road_features, land_use, country_code, forests)
    if not road_features or not road_features.get("features"):
        return {"roads": [], "stats": {"total": 0, "by_surface": {}, "by_type": {}}}

    if job:
        job.add_log(f"Processing {len(road_features['features'])} road segments...")

    # #161 — stitch OSM way fragments into junction-to-junction roads, snap
    # side-road ends onto the main road they join, and densify so the spline
    # has enough control points to follow the terrain. Runs before projection
    # so every point gets a real DEM elevation downstream.
    #
    # The pipeline does this once, before the heightmap (`build_network`), so
    # the road bed, the road paint and these splines are all cut along the
    # same lines (#317); a collection that already went through it is used as
    # it is. Snapping can move a side road's end by up to 12 m, which is more
    # than any bed is wide.
    if road_features.get(ROAD_NETWORK_FLAG):
        source_features = road_features["features"]
        topo_stats = road_features.get("topology_stats") or {}
    else:
        source_features, topo_stats = build_road_network(road_features["features"])
    if job and topo_stats.get("merged_roads"):
        job.add_log(
            f"Road topology: {topo_stats['input_ways']} OSM ways → "
            f"{topo_stats['merged_roads']} continuous roads, "
            f"{topo_stats['snapped_ends']} junction end(s) snapped, "
            f"{topo_stats['points_before']} → {topo_stats['points_after']} points"
        )

    processed = []
    tunnels_left_out = 0
    stubs = paint_only_stubs(source_features)

    for index, feature in enumerate(source_features):
        props = feature.get("properties", {})
        geom = feature.get("geometry", {})

        if geom.get("type") != "LineString":
            continue

        # #396: no spline through a tunnel. The way stays in the network, so
        # nothing is stitched or snapped across a portal; it is only not built.
        if is_road_tunnel(props):
            tunnels_left_out += 1
            continue

        coords = geom.get("coordinates", [])
        if len(coords) < 2:
            continue

        highway_type = props["highway"]
        # #375: the one predicate the deck planner and the masks read too.
        is_bridge = is_deck_bridge(props)
        is_tunnel = False  # #396: tunnels are left out above

        # Surface and width come from the one classifier the masks also read
        # (#265) — never inferred again here.
        surface = props[ROAD_SURFACE_PROP]
        width = props[ROAD_WIDTH_PROP]
        kind = props.get(ROAD_KIND_PROP) or ""
        prefab = select_road_prefab(highway_type, surface, width, kind)

        # Convert coordinates to spline control points
        spline_points = []
        for lng, lat in coords:
            spline_points.append({
                "x": lng,
                "y": lat,
                "z": 0,  # Elevation will be set from heightmap
            })

        road_data = {
            "osm_id": props.get("osm_id"),
            # Every OSM way stitched into this road (road_topology), so a
            # sign on any of them finds the road's built width (#323).
            "osm_ids": props.get("osm_ids") or None,
            "name": props.get("name", ""),
            # A runway's designator ("08/26"), for its markings (#425). Kept
            # apart from "ref": the entity namer would rename numbered roads.
            "runway_ref": props.get("ref", "") if props.get("aeroway") == "runway" else "",
            # #635: where the way came from when not OSM (config.lm_trails).
            "source": props.get("source") or "",
            "highway_type": highway_type,
            "surface": surface,
            "width_m": width,
            # What the generator builds, which is what the heightmap's road
            # bed and the road paint were made for (#317): the real width for
            # a narrow asphalt road, the layer writing it as RoadWidth (#323).
            "built_width_m": road_width_for(prefab, width, kind),
            # #637: a foot or cycle path, a tractor road, or "" (config.roads).
            "road_kind": kind,
            "is_bridge": is_bridge,
            "is_tunnel": is_tunnel,
            "enfusion_prefab": prefab,
            # #420: painted, bedded and kept clear, but no spline is written.
            "paint_only": index in stubs,
            "spline_points": spline_points,
            "point_count": len(spline_points),
        }
        processed.append(road_data)

    if tunnels_left_out:
        logger.info(f"Left out {tunnels_left_out} road(s) in a tunnel: the road ends at the portals")
        if job:
            job.add_log(
                f"{tunnels_left_out} road(s) in a tunnel left out: the road "
                f"ends at the portals instead of running over the hill"
            )
    if stubs:
        logger.info(f"{len(stubs)} short service stub(s) painted, not built (#420)")
        if job:
            job.add_log(
                f"{len(stubs)} short service stub(s) (driveways, parking spurs) "
                f"are painted on the ground without a road spline"
            )

    # Built from the processed list, not accumulated in the loop, so that
    # clip_roads_to_terrain() can rebuild it from the clipped list (#268).
    stats = build_road_stats(processed)

    # Get top 5 road types
    top_types = dict(sorted(stats["by_type"].items(), key=lambda x: x[1], reverse=True)[:5])

    logger.info(
        f"Processed {stats['total']} road segments. "
        f"By surface: {stats['by_surface']}. "
        f"Top types: {top_types}"
    )

    if job:
        # Format detailed breakdown for activity log
        surface_details = ", ".join([f"{k}: {v}" for k, v in stats['by_surface'].items()])
        type_details = ", ".join([f"{k}: {v}" for k, v in list(top_types.items())[:5]])
        job.add_log(
            f"✓ Classified {stats['total']} roads by surface ({surface_details}) "
            f"and type ({type_details})",
            "success"
        )

    return {
        "roads": processed,
        "stats": stats,
    }


def build_road_stats(roads: list[dict]) -> dict:
    """
    Build the ``stats`` block from a list of processed roads.

    Derived from the road list rather than accumulated while classifying, so
    that it can be rebuilt after :func:`clip_roads_to_terrain` drops roads.
    ``metadata.json``'s ``roads.total_segments``/``by_surface``/``by_type``
    read this, and they are supposed to describe what actually shipped.
    """
    stats: dict = {"total": 0, "by_surface": {}, "by_type": {}}
    for road in roads:
        surface = road.get("surface", "")
        highway_type = road.get("highway_type", "")
        stats["total"] += 1
        stats["by_surface"][surface] = stats["by_surface"].get(surface, 0) + 1
        stats["by_type"][highway_type] = stats["by_type"].get(highway_type, 0) + 1
    return stats


def _edge_exit(
    inside: tuple[float, float],
    outside: tuple[float, float],
    width_m: float,
    depth_m: float,
) -> dict:
    """Where a road leaves the terrain between a kept vertex and a dropped
    one (#893), in local metres.

    ``x``/``z`` is the point on the terrain's edge, ``edge`` the side it is
    on (``"W"``, ``"E"``, ``"S"`` or ``"N"``: x = 0, x = width, z = 0,
    z = depth) and ``heading`` the compass bearing of the road going out.
    The kept vertex may itself sit in the clip margin, just outside the
    rectangle: the point is then that vertex moved onto the edge.
    """
    ax, az = inside
    bx, bz = outside
    dx, dz = bx - ax, bz - az

    # The first side the segment reaches going out, as a share of its length.
    reach: list[tuple[float, str]] = []
    if dx > 0:
        reach.append(((width_m - ax) / dx, "E"))
    elif dx < 0:
        reach.append(((0.0 - ax) / dx, "W"))
    if dz > 0:
        reach.append(((depth_m - az) / dz, "N"))
    elif dz < 0:
        reach.append(((0.0 - az) / dz, "S"))
    # Only the sides the dropped vertex is beyond can be the way out.
    beyond = {
        "E": bx > width_m, "W": bx < 0.0, "N": bz > depth_m, "S": bz < 0.0,
    }
    way_out = [(t, side) for t, side in reach if beyond[side]]
    if way_out:
        t, edge = min(way_out)
    else:
        # The dropped vertex is inside the rectangle's sides but in no way
        # beyond them: it cannot happen with a positive margin, so fall back
        # to the nearest side rather than fail a whole road network.
        t = 1.0
        edge = min(
            (("W", bx), ("E", width_m - bx), ("S", bz), ("N", depth_m - bz)),
            key=lambda side: side[1],
        )[0]
    t = min(1.0, max(0.0, t))
    x = min(width_m, max(0.0, ax + dx * t))
    z = min(depth_m, max(0.0, az + dz * t))
    heading = math.degrees(math.atan2(dx, dz)) % 360.0 if (dx or dz) else 0.0
    return {
        "x": round(x, 3),
        "z": round(z, 3),
        "edge": edge,
        "heading": round(heading, 1),
    }


def _add_road_end_exits(
    roads: list[dict],
    own_ends: list[tuple[bool, bool]],
    transformer,
    width_m: float,
    depth_m: float,
) -> int:
    """Stamp ``edge_exits`` on the roads that stop in the terrain's margin
    (#893, config.roads ROAD_EDGE_*): an end of the road's own, outside the
    drawn box and joined to no other road. Returns how many were found.

    Such an exit has ``kind: "end"`` and is the road's last point, with the
    bearing the road has there; an exit the clip found is the point on the
    terrain's edge. A failure here leaves the roads as they are: the map is
    still a map without its edge barriers.
    """
    bbox = getattr(transformer, "bbox", None)
    if not roads or not bbox:
        return 0
    try:
        import shapely
        from shapely.strtree import STRtree

        west, south = float(bbox["west"]), float(bbox["south"])
        east, north = float(bbox["east"]), float(bbox["north"])
        # The slack in degrees, from the terrain's own scale at its middle.
        mid_lat = math.radians((south + north) / 2.0)
        slack_lat = ROAD_EDGE_BOX_SLACK_M / 111_320.0
        slack_lon = ROAD_EDGE_BOX_SLACK_M / (111_320.0 * max(math.cos(mid_lat), 0.01))

        def beyond_box(point: dict) -> bool:
            return not (west + slack_lon < point["x"] < east - slack_lon
                        and south + slack_lat < point["y"] < north - slack_lat)

        local = [
            [transformer.wgs84_to_local(p["x"], p["y"]) for p in road["spline_points"]]
            for road in roads
        ]
        lines = [shapely.LineString(coords) for coords in local]
        tree = STRtree(lines)

        found = 0
        for index, road in enumerate(roads):
            coords = local[index]
            points = road["spline_points"]
            for is_own, end, step in (
                (own_ends[index][0], 0, 1),
                (own_ends[index][1], len(coords) - 1, -1),
            ):
                if not is_own or not beyond_box(points[end]):
                    continue
                x, z = coords[end]
                if not (0.0 <= x <= width_m and 0.0 <= z <= depth_m):
                    continue   # in the clip's slack, already past the edge
                here = shapely.Point(x, z)
                near = tree.query(here.buffer(ROAD_EDGE_JOIN_M))
                if any(int(other) != index
                       and lines[int(other)].distance(here) < ROAD_EDGE_JOIN_M
                       for other in near):
                    continue   # a junction
                # The road's direction over its last metres, going out.
                back = end
                while 0 <= back + step < len(coords):
                    back += step
                    if math.hypot(coords[back][0] - x, coords[back][1] - z) >= ROAD_EDGE_HEADING_M:
                        break
                dx, dz = x - coords[back][0], z - coords[back][1]
                if math.hypot(dx, dz) < 1e-6:
                    continue
                road.setdefault("edge_exits", []).append({
                    "x": round(x, 3),
                    "z": round(z, 3),
                    "kind": "end",
                    "heading": round(math.degrees(math.atan2(dx, dz)) % 360.0, 1),
                })
                found += 1
        return found
    except Exception as exc:  # noqa: BLE001 - never fail the road step for this
        logger.warning("Roads stopping short of the map's edge were not looked for: %s", exc)
        return 0


def clip_roads_to_terrain(
    processed_roads: dict,
    transformer,
    margin: float = ROAD_CLIP_MARGIN_M,
    job=None,
) -> dict:
    """
    Drop road spline vertices outside the terrain, and roads left with < 2.

    ``roads.layer`` has always applied this filter when it emits splines
    (``EnfusionProjectGenerator._generate_roads_layer``), but the four
    ``Reference/`` exports were written straight from :func:`process_roads`,
    i.e. *before* the clip. On ``SE_59N_16E`` that put 99 of 1475 vertices
    (6.7%) outside the 1792 m terrain, reaching 390 m past the north edge,
    so anything drawing the reference files — a GUI, a preview, QGIS — drew
    roads off the map (#268).

    Clipping once, here, puts every export and the layer on the same
    geometry. The predicate matches the layer's exactly: the same margin from
    :data:`config.roads.ROAD_CLIP_MARGIN_M`, and the same 3-decimal rounding
    that ``CoordinateTransformer.transform_points`` applies before the
    layer's own test — so a vertex cannot be kept by one path and dropped by
    the other.

    Where the line crosses the terrain's edge is kept on the clipped road as
    ``edge_exits`` (#893, :func:`_edge_exit`): the clip drops vertices, it
    does not cut the line at the edge, so nothing downstream can tell a road
    that leaves the map from one that ends near its edge. A road that stops
    in the terrain's margin, outside the drawn box, is in the same list with
    ``kind: "end"`` (:func:`_add_road_end_exits`). The key is absent on a
    road that stays inside.

    Returns a new dict; ``processed_roads`` is not mutated. Returns it
    unchanged when the transformer carries no terrain size, since then there
    are no bounds to clip to.
    """
    terrain_size = getattr(transformer, "terrain_size_m", None) if transformer else None
    if not terrain_size:
        return processed_roads

    width_m, depth_m = terrain_size
    clipped_roads: list[dict] = []
    dropped_vertices = 0
    dropped_roads = 0
    own_ends: list[tuple[bool, bool]] = []

    for road in processed_roads.get("roads", []):
        points = road.get("spline_points", [])
        kept = []
        exits: list[dict] = []
        before = None   # (x, z, inside) of the vertex before this one
        for p in points:
            local_x, local_z = transformer.wgs84_to_local(p["x"], p["y"])
            local_x = round(local_x, 3)
            local_z = round(local_z, 3)
            inside = (-margin <= local_x <= width_m + margin
                      and -margin <= local_z <= depth_m + margin)
            if inside:
                kept.append(p)
            if before is not None and before[2] != inside:
                here = (local_x, local_z)
                if inside:
                    exits.append(_edge_exit(here, before[:2], width_m, depth_m))
                else:
                    exits.append(_edge_exit(before[:2], here, width_m, depth_m))
            before = (local_x, local_z, inside)

        dropped_vertices += len(points) - len(kept)
        if len(kept) < 2:
            dropped_roads += 1
            continue

        clipped = dict(road)
        clipped["spline_points"] = kept
        clipped["point_count"] = len(kept)
        if exits:
            clipped["edge_exits"] = exits
        clipped_roads.append(clipped)
        # An end the clip did not make: the road's own first or last vertex.
        own_ends.append((kept[0] is points[0], kept[-1] is points[-1]))

    _add_road_end_exits(clipped_roads, own_ends, transformer, width_m, depth_m)

    result = dict(processed_roads)
    result["roads"] = clipped_roads
    result["stats"] = build_road_stats(clipped_roads)

    if dropped_vertices or dropped_roads:
        logger.info(
            f"Clipped roads to terrain: dropped {dropped_vertices} vertex/vertices "
            f"and {dropped_roads} road(s) outside {width_m:.0f}x{depth_m:.0f} m"
        )
        if job:
            job.add_log(
                f"Clipped {dropped_vertices} road vertex/vertices outside the "
                f"terrain ({dropped_roads} road(s) dropped entirely)"
            )

    return result


def export_roads_geojson(processed_roads: dict) -> dict:
    """
    Export processed roads as GeoJSON with Enfusion metadata.
    """
    features = []
    for road in processed_roads.get("roads", []):
        coords = [[p["x"], p["y"]] for p in road["spline_points"]]
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
            "properties": {
                "osm_id": road["osm_id"],
                "name": road["name"],
                "highway_type": road["highway_type"],
                "surface": road["surface"],
                "width_m": road["width_m"],
                "is_bridge": road["is_bridge"],
                "is_tunnel": road["is_tunnel"],
                "paint_only": road.get("paint_only", False),
                "enfusion_prefab": road["enfusion_prefab"],
            },
        }
        # #635: only a way that is not OSM's says so; an OSM way's
        # properties are what they were.
        if road.get("source"):
            feature["properties"]["source"] = road["source"]
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def export_roads_spline_csv(processed_roads: dict, transformer=None,
                            elevation_array=None) -> str:
    """
    Export road spline data as CSV for potential scripted import.

    If a CoordinateTransformer is provided, coordinates are output in
    Enfusion local metres.  If *elevation_array* is also provided,
    elevation values are sampled from the DEM so spline points follow
    the terrain surface (matching the Enfusion layer file behaviour).

    Args:
        processed_roads: Processed road data dict.
        transformer: Optional CoordinateTransformer for local coordinates.
        elevation_array: Optional DEM array (metres, north-up).  Used with
            *transformer* to sample terrain elevation at each spline point.

    Returns:
        CSV string with road spline data.
    """
    if transformer:
        lines = ["road_id,prefab,name,surface,width_m,point_index,local_x,local_z,elevation"]
        for i, road in enumerate(processed_roads.get("roads", [])):
            # Use transform_points to get local coords with elevation
            local_pts = transformer.transform_points(
                road["spline_points"],
                elevation_array=elevation_array,
            )
            for j, lp in enumerate(local_pts):
                lines.append(
                    f"{road['osm_id']},{road['enfusion_prefab']},"
                    f"\"{road['name']}\",{road['surface']},{road['width_m']},"
                    f"{j},{lp['x']:.3f},{lp['z']:.3f},{lp['y']:.2f}"
                )
    else:
        lines = ["road_id,prefab,name,surface,width_m,point_index,longitude,latitude,elevation"]
        for i, road in enumerate(processed_roads.get("roads", [])):
            for j, point in enumerate(road["spline_points"]):
                lines.append(
                    f"{road['osm_id']},{road['enfusion_prefab']},"
                    f"\"{road['name']}\",{road['surface']},{road['width_m']},"
                    f"{j},{point['x']:.8f},{point['y']:.8f},{point['z']:.2f}"
                )
    return "\n".join(lines)


def export_roads_geojson_local(processed_roads: dict, transformer) -> dict:
    """
    Export processed roads as GeoJSON with Enfusion local metre coordinates.

    Args:
        processed_roads: Processed road data dict.
        transformer: CoordinateTransformer for WGS84 -> local conversion.

    Returns:
        GeoJSON FeatureCollection with local coordinates.
    """
    features = []
    for road in processed_roads.get("roads", []):
        coords = []
        for p in road["spline_points"]:
            local_x, local_z = transformer.wgs84_to_local(p["x"], p["y"])
            coords.append([round(local_x, 3), round(local_z, 3)])

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": coords,
            },
            "properties": {
                "osm_id": road["osm_id"],
                "name": road["name"],
                "highway_type": road["highway_type"],
                "surface": road["surface"],
                "width_m": road["width_m"],
                "is_bridge": road["is_bridge"],
                "is_tunnel": road["is_tunnel"],
                "paint_only": road.get("paint_only", False),
                "enfusion_prefab": road["enfusion_prefab"],
                "coordinate_system": "enfusion_local_metres",
            },
        }
        if road.get("source"):
            feature["properties"]["source"] = road["source"]
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "features": features,
    }


def export_roads_reference_csv(processed_roads: dict) -> str:
    """
    Export a roads reference CSV for manual prefab setup in Enfusion World Editor.

    Lists each road's type, surface, width, and suggested prefab name so the user
    can manually attach RoadGeneratorEntity children to the splines.

    Args:
        processed_roads: Output from process_roads().

    Returns:
        CSV string content.
    """
    lines = ["road_index,osm_id,name,highway_type,surface,width_m,suggested_prefab,point_count"]
    for i, road in enumerate(processed_roads.get("roads", [])):
        name = road.get("name", "").replace('"', "'").replace(",", " ")
        lines.append(
            f'{i},{road["osm_id"]},"{name}",{road["highway_type"]},'
            f'{road["surface"]},{road["width_m"]},{road["enfusion_prefab"]},'
            f'{road["point_count"]}'
        )
    return "\n".join(lines)
