"""Masts, towers and boulders from OSM, as base-game prefabs (#390), and
the point objects of #567: bus stops, water towers, lighthouses, chimneys,
silos and tanks, wayside crosses and wells.

``plan_landmarks`` decides, per OSM point, whether it is placed and as which
prefab (config.landmarks), and ``landmark_entities`` turns the plan into the
entities landmarks.layer writes. Pure functions: the project generator
supplies the terrain heights and the ground that is taken.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

from config.landmarks import (
    BUS_SHED_EDGE_GAP_M,
    BUS_SHED_MAX_DROP_M,
    BUS_SHEDS,
    BUS_PLATFORM_SAME_STOP_M,
    BUS_SHELTER_TAGS,
    BUS_SIGN,
    BUS_SIGN_ALONG_M,
    BUS_SIGN_EDGE_GAP_M,
    BUS_SIGN_WITH_SHED,
    BUS_STOP_NO_ROAD,
    BUS_STOP_ON_LINE_M,
    BUS_STOP_ROAD_REACH_M,
    LANDMARK_CLAIM_MAX_AREA_M2,
    LANDMARK_CLEARANCE_M,
    LANDMARK_CROSSES,
    LANDMARK_FACE_ROAD_REACH_M,
    LANDMARK_HEIGHT_DEFAULT,
    LANDMARK_HEIGHT_LADDERS,
    LANDMARK_BUS_PLATFORM_VALUE,
    LANDMARK_HIGHWAY_NODE_VALUES,
    LANDMARK_HISTORIC_VALUES,
    LANDMARK_MAN_MADE_KIND,
    LANDMARK_PREFABS,
    LANDMARK_SHRINES,
    LANDMARK_SILO_02_COLOURS,
    LANDMARK_SILO_BY_DIAMETER_M,
    LANDMARK_SILO_TALL_M,
    LANDMARK_SMALLER,
    LANDMARK_SPRING_SINK_M,
    LANDMARK_STONES,
    LANDMARK_TANK_BY_DIAMETER_M,
    LANDMARK_TANK_DEFAULT,
    LANDMARK_TOWER_DEFAULT,
    LANDMARK_TOWER_LADDER,
    LANDMARK_TOWER_TYPES,
    LANDMARK_WELL_01_SINK_M,
    LANDMARK_WELLS,
)
from config.scandi_landmarks import SCANDI_LANDMARKS, STAND_IN_M, STREET_OBJECTS, landmark_row

logger = logging.getLogger(__name__)


@dataclass
class LandmarkSpot:
    kind: str          # "tower", "stone", "spring", "control_tower" (#424), or
                       # #567: "bus_stop", "water_tower", "lighthouse",
                       # "chimney", "silo", "storage_tank", "cross", "well"
    prefab: str        # a key of LANDMARK_PREFABS
    osm_id: int
    osm_type: str
    x: float           # terrain-local metres, east
    z: float           # terrain-local metres, north
    yaw: float         # degrees, compass bearing of local +Z
    name: str = ""
    # #567: a bus stop that should get a shed (else the sign alone).
    shelter: bool = False
    # #766, set by services.street_objects on a map with the pack: the stop
    # sign, the prefabs tried before ``prefab`` (a water tower's), the mapped
    # width and the bearing of a canopy's long side.
    sign: str = BUS_SIGN
    instead: tuple[str, ...] = ()
    diameter_m: Optional[float] = None
    axis_deg: Optional[float] = None


def _parse_height_m(value) -> Optional[float]:
    """An OSM ``height`` in metres (``"45"``, ``"45 m"``, ``"45m"``), or None."""
    if value in (None, ""):
        return None
    text = str(value).strip().lower().replace(",", ".")
    if text.endswith("m"):
        text = text[:-1].strip()
    try:
        height = float(text)
    except ValueError:
        return None
    return height if math.isfinite(height) and height > 0 else None


def tower_prefab(height_tag) -> str:
    """The transmitter tower for a mast or tower of the tagged height: the
    shortest at least as tall, else the tallest; untagged, the default."""
    height = _parse_height_m(height_tag)
    if height is None:
        return LANDMARK_TOWER_DEFAULT
    for prefab in LANDMARK_TOWER_LADDER:
        if LANDMARK_PREFABS[prefab].height >= height:
            return prefab
    return LANDMARK_TOWER_LADDER[-1]


def landmark_kind(props: dict, forest_furniture: bool = True) -> tuple[Optional[str], str]:
    """``(kind, reason)``: ``kind`` is "tower", "stone", "spring",
    "control_tower" or None (left out,
    and ``reason`` says why). An ``amenity=hunting_stand`` is
    services.forest_furniture's deer stand while that pass is on; with it
    off, the point is judged as before (a ``man_made=tower`` stays a tower)."""
    hunting_stand = (props.get("amenity") or "") == "hunting_stand"
    if hunting_stand and forest_furniture:
        return None, "hunting_stand"
    kind, reason = _landmark_kind(props)
    if kind is None and hunting_stand and reason == "other":
        return None, "hunting_stand"      # fetched only for forest furniture
    return kind, reason


def _landmark_kind(props: dict) -> tuple[Optional[str], str]:
    # #766: fetched and named by osm_service.fetch_street_objects.
    if props.get("street_object") in STREET_OBJECTS:
        return props["street_object"], ""
    man_made = props.get("man_made") or ""
    # #567: these stand where a building may be mapped too; whether the
    # building or the object is kept is decided by claim_buildings.
    if (props.get("highway") or "") in LANDMARK_HIGHWAY_NODE_VALUES or is_bus_platform(props):
        if (props.get("osm_type") or "node") != "node":
            return None, "bus_stop_way"
        return "bus_stop", ""
    if (props.get("historic") or "") in LANDMARK_HISTORIC_VALUES:
        return "cross", ""
    if man_made in LANDMARK_MAN_MADE_KIND:
        if props.get("inside_building"):
            return None, "inside_building"
        return LANDMARK_MAN_MADE_KIND[man_made], ""
    if props.get("building"):
        return None, "building"
    # #424: an airfield control tower.
    if (props.get("aeroway") or "") == "tower" or (
            man_made == "tower" and (props.get("service") or "") == "aircraft_control"):
        return "control_tower", ""
    if man_made == "mast":
        return "tower", ""
    if man_made == "tower":
        if (props.get("tower_type") or "") in LANDMARK_TOWER_TYPES:
            return "tower", ""
        return None, "tower_type"
    if (props.get("natural") or "") == "stone":
        return "stone", ""
    if (props.get("natural") or "") == "spring":
        return "spring", ""
    return None, "other"


def _parse_m(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _by_height(kind: str, height_tag) -> str:
    """#567: the prefab of the kind's height ladder for the tagged height."""
    height = _parse_height_m(height_tag)
    if height is None:
        return LANDMARK_HEIGHT_DEFAULT[kind]
    ladder = LANDMARK_HEIGHT_LADDERS[kind]
    for prefab in ladder:
        if LANDMARK_PREFABS[prefab].height >= height:
            return prefab
    return ladder[-1]


def _by_diameter(table, diameter) -> Optional[str]:
    d = _parse_m(diameter)
    if d is None:
        return None
    for limit, prefab in table:
        if d <= limit:
            return prefab
    return table[-1][1]


def wants_shelter(props: dict, osm_id: int) -> bool:
    """#567: does a bus stop get a shed? Only ``shelter=yes`` (or
    ``separate``: there is one, mapped as its own object); ``shelter=no``
    and an untagged stop get the sign alone (owner decision)."""
    return (props.get("shelter") or "").strip().lower() in BUS_SHELTER_TAGS


def is_bus_platform(props: dict) -> bool:
    """#567: a stop mapped as ``public_transport=platform`` + ``bus=yes``
    with no ``highway=bus_stop``."""
    return ((props.get("public_transport") or "") == LANDMARK_BUS_PLATFORM_VALUE
            and (props.get("bus") or "") == "yes"
            and (props.get("highway") or "") not in LANDMARK_HIGHWAY_NODE_VALUES)


def landmark_prefab(kind: str, props: dict, osm_id: int) -> str:
    """The prefab (a key of LANDMARK_PREFABS) for a point of ``kind``."""
    if kind in STREET_OBJECTS:
        return STREET_OBJECTS[kind][0]        # services.street_objects.use_pack chooses
    if kind == "control_tower":
        return "ControlTower_01"
    if kind == "tower":
        return tower_prefab(props.get("height"))
    if kind == "spring":
        return "Spring_01"
    if kind == "stone":
        return LANDMARK_STONES[osm_id % len(LANDMARK_STONES)]
    if kind in LANDMARK_HEIGHT_LADDERS:
        return _by_height(kind, props.get("height"))
    if kind == "silo":
        prefab = _by_diameter(LANDMARK_SILO_BY_DIAMETER_M, props.get("diameter_m"))
        if prefab is None:
            height = _parse_height_m(props.get("height"))
            prefab = "Silo_01" if height is not None and height <= LANDMARK_SILO_TALL_M else "Silo_02"
        if prefab == "Silo_02":
            prefab = LANDMARK_SILO_02_COLOURS[osm_id % len(LANDMARK_SILO_02_COLOURS)]
        return prefab
    if kind == "storage_tank":
        return (_by_diameter(LANDMARK_TANK_BY_DIAMETER_M, props.get("diameter_m"))
                or LANDMARK_TANK_DEFAULT)
    if kind == "cross":
        pool = LANDMARK_SHRINES if props.get("historic") == "wayside_shrine" else LANDMARK_CROSSES
        return pool[osm_id % len(pool)]
    if kind == "well":
        return LANDMARK_WELLS[osm_id % len(LANDMARK_WELLS)]
    if kind == "bus_stop":
        return BUS_SHEDS[osm_id % len(BUS_SHEDS)] if wants_shelter(props, osm_id) else BUS_SIGN
    raise ValueError(f"unknown landmark kind {kind!r}")


def _yaw(osm_id: int) -> float:
    """A fixed yaw per OSM object, so a map is the same on every run."""
    return float((int(osm_id) * 2654435761) % 360)


def plan_landmarks(
    collection: Optional[dict], transformer, bounds: tuple[float, float],
    forest_furniture: bool = True,
) -> tuple[list[LandmarkSpot], dict]:
    """The spots for the points of ``collection`` (osm_service
    ``landmarks``) that lie on the terrain, and counts of what was kept and
    left out and why."""
    import numpy as np

    stats: dict[str, int] = {}

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    spots: list[LandmarkSpot] = []
    platforms: list[LandmarkSpot] = []      # #567: stops mapped only as a platform
    features = (collection or {}).get("features") or []
    if not features or transformer is None:
        return spots, stats
    for feature in features:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        if geom.get("type") != "Point":
            continue
        kind, reason = landmark_kind(props, forest_furniture)
        if kind is None:
            if reason != "hunting_stand":       # forest_furniture's, not left out
                count(f"skipped_{reason}")
            continue
        lon, lat = geom["coordinates"][:2]
        xs, zs = transformer.wgs84_to_local_arrays(np.array([lon]), np.array([lat]))
        x, z = float(xs[0]), float(zs[0])
        if not (0.0 <= x <= bounds[0] and 0.0 <= z <= bounds[1]):
            count("off_terrain")
            continue
        osm_id = int(props.get("osm_id") or 0)
        prefab = landmark_prefab(kind, props, osm_id)
        spot = LandmarkSpot(
            kind=kind, prefab=prefab, osm_id=osm_id,
            osm_type=props.get("osm_type") or "node", x=x, z=z,
            yaw=_yaw(osm_id), name=props.get("name") or "",
            shelter=prefab in BUS_SHEDS,
            diameter_m=_parse_m(props.get("diameter_m")),
            axis_deg=props.get("axis_deg"),
        )
        (platforms if kind == "bus_stop" and is_bus_platform(props) else spots).append(spot)
    # #567: a platform beside a highway=bus_stop node is that stop mapped twice.
    stops = [(s.x, s.z) for s in spots if s.kind == "bus_stop"]
    reach2 = BUS_PLATFORM_SAME_STOP_M ** 2
    spots += [p for p in platforms
              if all((p.x - x) ** 2 + (p.z - z) ** 2 > reach2 for x, z in stops)]
    return spots, stats


def footprint(spot: LandmarkSpot, grow_m: float = 0.0):
    """The spot's measured box on the ground (shapely Polygon, local
    metres), rotated by its yaw, grown by ``grow_m``."""
    from shapely import affinity
    from shapely.geometry import box

    p = landmark_row(spot.prefab)
    hx, hz = p.size_x / 2.0 + grow_m, p.size_z / 2.0 + grow_m
    local = box(p.centre_x - hx, p.centre_z - hz, p.centre_x + hx, p.centre_z + hz)
    # Yaw is the compass bearing of local +Z, clockwise (contract 11.12 /
    # the footprint probe): a clockwise turn in (east, north).
    turned = affinity.rotate(local, -spot.yaw, origin=(0.0, 0.0))
    return affinity.translate(turned, spot.x, spot.z)


def keep_off_taken_ground(
    spots: list[LandmarkSpot], taken: list, stats: dict,
) -> list[LandmarkSpot]:
    """The spots whose footprint (grown by ``LANDMARK_CLEARANCE_M``) reaches
    none of ``taken`` (shapely geometries in local metres: buildings, roads
    as built, water). The others are counted as ``on_taken_ground``."""
    if not spots or not taken:
        return list(spots)
    from shapely.strtree import STRtree

    index = STRtree(taken)
    kept = []
    for spot in spots:
        shape = footprint(spot, LANDMARK_CLEARANCE_M)
        if len(index.query(shape, predicate="intersects")):
            stats["on_taken_ground"] = stats.get("on_taken_ground", 0) + 1
            continue
        kept.append(spot)
    return kept


def landmark_entities(spots: list[LandmarkSpot], heights) -> list[dict]:
    """``{"path", "guid", "cls", "coords", "yaw", "spot"}`` per spot.
    ``heights`` (``TerrainHeights``) gives an absolute-Y prefab its altitude;
    without it no absolute-Y prefab is placed."""
    import numpy as np

    out = []
    for spot in spots:
        p = landmark_row(spot.prefab)
        if p.relative_y:
            # #567: a Well_01 stands sunk in, as the base game's.
            y = -LANDMARK_WELL_01_SINK_M if spot.prefab == "Well_01" else 0.0
        elif spot.kind == "spring":
            # Set into the ground at its origin, as the base game's springs.
            if heights is None:
                continue
            y = float(heights.at(np.array([spot.x]), np.array([spot.z]))[0]) - LANDMARK_SPRING_SINK_M
            if not math.isfinite(y):
                continue
        else:
            if heights is None:
                continue
            # The lowest ground under the box, so no leg stands in the air
            # on a slope; the foundation below the origin takes up the rest.
            xs, zs = footprint(spot).exterior.coords.xy
            ground = heights.at(np.append(np.asarray(xs), spot.x),
                                np.append(np.asarray(zs), spot.z))
            y = float(np.min(ground))
            if spot.prefab in SCANDI_LANDMARKS:
                # Half way up the fall, as deep as its foundation covers.
                # A shelter's floor is all the way up: grass stood in it.
                fall = float(np.max(ground)) - y
                y += min(fall if spot.shelter else fall / 2.0, STAND_IN_M)
            if not math.isfinite(y):
                continue
        out.append({
            "path": p.path, "guid": p.guid, "cls": p.cls,
            "coords": (spot.x, y, spot.z), "yaw": spot.yaw, "spot": spot,
        })
    return out


# ---------------------------------------------------------------------------
# #567: a building that is the object
# ---------------------------------------------------------------------------

def _area_m2(geom) -> float:
    """Area of a lon/lat geometry in m2, on a local equirectangular plane."""
    from shapely import affinity

    lat0 = math.radians(geom.centroid.y)
    return affinity.scale(geom, 111320.0 * math.cos(lat0), 110540.0, origin=(0, 0)).area


def claim_buildings(landmarks: Optional[dict], buildings: Optional[dict]) -> tuple[Optional[dict], dict]:
    """``(buildings, stats)``: a water tower, lighthouse, chimney, silo or
    tank that stands in a building outline no larger than its kind's
    LANDMARK_CLAIM_MAX_AREA_M2 is that building: it keeps the outline
    (``claimed_outline``) and gets its size (``diameter_m``) from it when it
    was a node. The building itself stays in ``buildings``, levelled and
    de-overlapped as any other, and the generator holds it back for the
    object (hold_claimed_buildings), placing it after all when the object
    is left out. One in a larger building stands on or in it (a chimney on
    a factory) and is marked ``inside_building`` and left out. Matched by
    geometry, in WGS84, so it works on Lantmäteriet footprints, which carry
    no OSM tags. ``landmarks`` is changed in place; ``buildings`` is
    returned as it came."""
    stats = {"claimed": 0, "inside_building": 0}
    feats = (landmarks or {}).get("features") or []
    bfeats = (buildings or {}).get("features") or []
    if not feats or not bfeats:
        return buildings, stats
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree

    shapes, index = [], []
    for i, f in enumerate(bfeats):
        try:
            g = shape(f["geometry"])
        except Exception:  # noqa: BLE001 - a bad outline is not a claim
            continue
        if g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        shapes.append(g)
        index.append(i)
    if not shapes:
        return buildings, stats
    tree = STRtree(shapes)
    claimed: set[int] = set()     # one outline, one object
    for f in feats:
        props = f.get("properties") or {}
        geom = f.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        kind, _ = _landmark_kind(props)
        if kind not in LANDMARK_CLAIM_MAX_AREA_M2:
            continue
        pt = Point(geom["coordinates"][:2])
        hits = [int(k) for k in tree.query(pt, predicate="intersects")
                if index[int(k)] not in claimed]
        if not hits:
            continue
        k = min(hits, key=lambda h: shapes[h].area)
        area = _area_m2(shapes[k])
        if area <= LANDMARK_CLAIM_MAX_AREA_M2[kind]:
            claimed.add(index[k])
            stats["claimed"] += 1
            props["claimed_building_m2"] = round(area, 1)
            # The outline itself, WGS84: the garden fences keep off it as
            # off the building it was (EnfusionProjectGenerator).
            outline = shapes[k]
            if outline.geom_type == "MultiPolygon":
                outline = max(outline.geoms, key=lambda g: g.area)
            if outline.geom_type == "Polygon":
                props["claimed_outline"] = [[float(x), float(y)] for x, y in outline.exterior.coords]
            if _parse_m(props.get("diameter_m")) is None:
                props["diameter_m"] = round(2.0 * math.sqrt(area / math.pi), 2)
        else:
            props["inside_building"] = True
            stats["inside_building"] += 1
    return buildings, stats


def hold_claimed_buildings(
    landmark_features: list, buildings: list,
) -> tuple[dict[tuple[str, int], list[dict]], list[dict]]:
    """``(held, kept)``: the extracted buildings (feature_extractor dicts,
    WGS84 ``geometry`` and ``center``) that are a landmark's claimed outline,
    by the landmark's ``(osm_type, osm_id)``, and the rest. A building is the outline when
    a point inside it lies in the outline and most of it overlaps it."""
    from shapely.geometry import Point, Polygon, shape
    from shapely.strtree import STRtree

    outlines, owners = [], []
    for f in landmark_features or []:
        props = f.get("properties") or {}
        ring = props.get("claimed_outline")
        if not ring or len(ring) < 4:
            continue
        poly = Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        outlines.append(poly)
        owners.append((props.get("osm_type") or "node", int(props.get("osm_id") or 0)))
    if not outlines:
        return {}, list(buildings or [])
    tree = STRtree(outlines)
    held: dict[tuple[str, int], list[dict]] = {}
    kept: list[dict] = []
    for b in buildings or []:
        geom = None
        try:
            if b.get("geometry"):
                geom = shape(b["geometry"])
        except Exception:  # noqa: BLE001 - a bad footprint is matched by its centre
            geom = None
        if geom is not None and not geom.is_empty:
            probe = geom.representative_point()
        elif b.get("center") and len(b["center"]) >= 2:
            probe, geom = Point(float(b["center"][0]), float(b["center"][1])), None
        else:
            kept.append(b)
            continue
        owner = None
        for k in tree.query(probe, predicate="intersects"):
            outline = outlines[int(k)]
            if geom is None or geom.area <= 0 or (
                    geom.intersection(outline).area >= 0.5 * min(geom.area, outline.area)):
                owner = owners[int(k)]
                break
        if owner is None:
            kept.append(b)
        else:
            held.setdefault(owner, []).append(b)
    return held, kept


# ---------------------------------------------------------------------------
# #567: by the road: bus stops, and crosses that face it
# ---------------------------------------------------------------------------

@dataclass
class StopRoad:
    """A road as built: centre line (shapely LineString, terrain metres),
    half its built width, its OSM class and whether it is on a bridge or in
    a tunnel."""

    line: object
    half: float
    highway: str = ""
    bridge: bool = False
    tunnel: bool = False


def _bearing(dx: float, dz: float) -> float:
    """Enfusion yaw (compass bearing of local +Z) of the direction (dx, dz)."""
    return math.degrees(math.atan2(dx, dz)) % 360.0


def _tangent(line, s: float) -> tuple[float, float]:
    a = line.interpolate(max(0.0, s - 1.0))
    b = line.interpolate(min(line.length, s + 1.0))
    tx, tz = b.x - a.x, b.y - a.y
    n = math.hypot(tx, tz) or 1.0
    return tx / n, tz / n


def _ground_drop(spot: LandmarkSpot, heights) -> float:
    """The fall of the built ground under the spot's box (0 without
    heights)."""
    if heights is None:
        return 0.0
    import numpy as np

    poly = footprint(spot)
    xs, zs = poly.exterior.coords.xy
    xs = np.append(np.asarray(xs), poly.centroid.x)
    zs = np.append(np.asarray(zs), poly.centroid.y)
    ground = np.asarray(heights.at(xs, zs), dtype=float)
    ground = ground[np.isfinite(ground)]
    return float(ground.max() - ground.min()) if ground.size else 0.0


class _Taken:
    """What a roadside object keeps off: the given ground and every road's
    built carriageway. The objects' own footprints are grown by
    LANDMARK_CLEARANCE_M when they are tested, so that is the gap kept.

    ``ground`` holds geometries, or ``(label, geometry)`` pairs; a road is
    labelled "road" and an object added here "placed". ``what`` names what a
    shape reaches, for the left-out count."""

    def __init__(self, ground: list, roads: list[StopRoad]):
        from shapely.strtree import STRtree

        pairs = [g if isinstance(g, tuple) else ("ground", g) for g in ground]
        pairs += [("road", r.line.buffer(r.half)) for r in roads]
        pairs = [(label, g) for label, g in pairs if g is not None and not g.is_empty]
        self.labels = [label for label, _ in pairs]
        geoms = [g for _, g in pairs]
        self.tree = STRtree(geoms) if geoms else None
        # What was placed since, in a tree of its own: the first one holds
        # every road and building of the map and is built once.
        self.placed: list = []
        self.placed_tree = None

    def what(self, shape) -> Optional[str]:
        if self.tree is not None:
            hit = self.tree.query(shape, predicate="intersects")
            if len(hit):
                return self.labels[int(min(hit))]
        if self.placed_tree is not None and len(self.placed_tree.query(shape, predicate="intersects")):
            return "placed"
        return None

    def hits(self, shape) -> bool:
        return self.what(shape) is not None

    def add(self, shape) -> None:
        from shapely.strtree import STRtree

        self.placed.append(shape)
        self.placed_tree = STRtree(self.placed)


# What a left-out object reached, as the left-out count names it.
_ON = {"road": "on_road", "building": "on_building", "placed": "on_placed", "water": "in_water"}


def place_by_roads(
    spots: list[LandmarkSpot], roads: list[StopRoad], ground: list, heights,
    stats: dict, notes: Optional[dict] = None,
) -> list[LandmarkSpot]:
    """The #567 roadside rules, and the keep-off for every new kind.

    * A bus stop belongs to the nearest road that carries buses within
      BUS_STOP_ROAD_REACH_M, on the node's side (the right of the way when
      the node is on the centre line). Its shed stands BUS_SHED_EDGE_GAP_M
      outside the built edge, its +Z towards the road; with it, or alone,
      the sign BUS_SIGN_EDGE_GAP_M outside the edge. A shed that would
      reach taken ground or stand on a fall of the ground larger than
      BUS_SHED_MAX_DROP_M gives way to the sign; a sign with no room, to
      nothing.
    * A cross turns its +Z to the nearest road within
      LANDMARK_FACE_ROAD_REACH_M.
    * Every new kind is left out when its footprint, grown by
      LANDMARK_CLEARANCE_M, reaches ``ground`` (buildings' boxes, water and
      what is already placed, without the trees' road verges) or a road as
      built.

    ``stats`` counts what was left out, and why (the setup guide prints it
    as such); ``notes`` counts what was done: sheds and signs placed, crosses
    turned to a road.

    Other kinds pass through untouched."""
    from shapely.geometry import Point
    from shapely.strtree import STRtree

    from config.landmarks import LANDMARK_ROADSIDE_KINDS
    from services.street_objects import RoadIndex, pack_water_tower, place_street_object

    notes = {} if notes is None else notes

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    mine = [s for s in spots if s.kind in LANDMARK_ROADSIDE_KINDS or s.kind in STREET_OBJECTS]
    if not mine:
        return list(spots)
    out = [s for s in spots if s.kind not in LANDMARK_ROADSIDE_KINDS and s.kind not in STREET_OBJECTS]
    roads = [r for r in roads if r.line is not None and not r.line.is_empty and r.line.length > 0]
    from config.landmarks import BUS_STOP_STANDS_ON

    taken = _Taken(ground, roads)
    # A stop's shed and sign may stand on the sidewalk or the platform.
    stop_taken = _Taken(ground, [r for r in roads if r.highway not in BUS_STOP_STANDS_ON])
    bus = [r for r in roads if r.highway not in BUS_STOP_NO_ROAD and not r.tunnel]
    bus_tree = STRtree([r.line for r in bus]) if bus else None
    road_tree = STRtree([r.line for r in roads]) if roads else None
    # #766: the big ones first, so that a post box does not take the ground
    # of the station it stands at.
    street = sorted((s for s in mine if s.kind in STREET_OBJECTS),
                    key=lambda s: list(STREET_OBJECTS).index(s.kind))
    mine = [s for s in mine if s.kind not in STREET_OBJECTS] + street
    street_roads = RoadIndex(roads) if street else None
    forecourt = _Taken(ground, [r for r in roads if r.highway != "service"]) if street else None

    def fits(spot: LandmarkSpot) -> bool:
        return not taken.hits(footprint(spot, LANDMARK_CLEARANCE_M))

    def stop_fits(spot: LandmarkSpot) -> bool:
        # The sign is a pole: no margin round it.
        grow = 0.0 if spot.prefab == spot.sign else LANDMARK_CLEARANCE_M
        return not stop_taken.hits(footprint(spot, grow))

    def keep(spot: LandmarkSpot) -> None:
        taken.add(footprint(spot))
        stop_taken.add(footprint(spot))
        if forecourt is not None:
            forecourt.add(footprint(spot))
        out.append(spot)

    for spot in mine:
        if spot.kind in STREET_OBJECTS:
            placed, reason = place_street_object(
                spot, street_roads, taken, forecourt, lambda s: _ground_drop(s, heights))
            for s in placed:
                keep(s)
            if not placed:
                count(f"{spot.kind}_{_ON.get(reason, reason)}")
            continue
        if spot.instead:
            tower = pack_water_tower(spot, taken, lambda s: _ground_drop(s, heights))
            if tower is not None:
                keep(tower)
                continue
        if spot.kind == "bus_stop":
            placed = _place_stop(spot, bus, bus_tree, stop_fits, heights, stats, notes)
            for s in placed:
                keep(s)
            continue
        if spot.kind == "cross" and road_tree is not None:
            p = Point(spot.x, spot.z)
            road = roads[int(road_tree.nearest(p))]
            if road.line.distance(p) <= LANDMARK_FACE_ROAD_REACH_M:
                foot = road.line.interpolate(road.line.project(p))
                if math.hypot(foot.x - spot.x, foot.y - spot.z) > 1e-6:
                    spot.yaw = _bearing(foot.x - spot.x, foot.y - spot.z)
                    notes["cross_facing_road"] = notes.get("cross_facing_road", 0) + 1
        why = taken.what(footprint(spot, LANDMARK_CLEARANCE_M))
        smaller = LANDMARK_SMALLER.get(spot.prefab)
        if why is not None and smaller is not None:
            # A tank or silo with no room: the smaller one, where it fits.
            prefab, spot.prefab = spot.prefab, smaller
            if taken.what(footprint(spot, LANDMARK_CLEARANCE_M)) is None:
                notes["smaller_prefab"] = notes.get("smaller_prefab", 0) + 1
                why = None
            else:
                spot.prefab = prefab
        if why is None:
            keep(spot)
        else:
            count(_ON.get(why, "on_taken_ground"))
    return out


def _place_stop(spot: LandmarkSpot, roads: list[StopRoad], tree, fits, heights,
                stats: dict, notes: dict) -> list[LandmarkSpot]:
    """The shed and sign (or the sign alone, or nothing) of one stop."""
    from shapely.geometry import Point

    def count(key: str) -> None:
        stats[key] = stats.get(key, 0) + 1

    if tree is None:
        count("bus_stop_no_road")
        return []
    p = Point(spot.x, spot.z)
    road = roads[int(tree.nearest(p))]
    if road.line.distance(p) > BUS_STOP_ROAD_REACH_M:
        count("bus_stop_no_road")
        return []
    if road.bridge:
        count("bus_stop_on_bridge")
        return []
    line = road.line
    s = line.project(p)
    tx, tz = _tangent(line, s)
    foot = line.interpolate(s)
    cross = tx * (spot.z - foot.y) - tz * (spot.x - foot.x)
    # Left of the way's direction is +1; on the line, the right.
    side = 1 if cross > 0 else -1
    if abs(cross) < BUS_STOP_ON_LINE_M:
        side = -1
    nx, nz = -tz * side, tx * side           # outwards, away from the road

    def at(station: float, out_m: float, prefab: str, kind_yaw: float) -> LandmarkSpot:
        t = min(max(station, 0.0), line.length)
        fx, fz = _tangent(line, t)
        f = line.interpolate(t)
        ox, oz = -fz * side, fx * side
        x, z = f.x + ox * out_m, f.y + oz * out_m
        return LandmarkSpot(
            kind="bus_stop", prefab=prefab, osm_id=spot.osm_id, osm_type=spot.osm_type,
            x=x, z=z, yaw=(_bearing(-ox, -oz) + kind_yaw) % 360.0, name=spot.name,
            shelter=prefab == spot.prefab and spot.shelter, sign=spot.sign)

    from config.landmarks import BUS_SHED_YAW_FROM_ROAD_DEG, BUS_SIGN_YAW_FROM_ROAD_DEG

    placed: list[LandmarkSpot] = []
    if spot.shelter:
        shed_p = landmark_row(spot.prefab)
        # Its +Z faces the road, so the box's +Z face is the one nearest the
        # road: that face stands BUS_SHED_EDGE_GAP_M outside the built edge.
        out = road.half + BUS_SHED_EDGE_GAP_M + shed_p.centre_z + shed_p.size_z / 2.0
        shed = at(s, out, spot.prefab, BUS_SHED_YAW_FROM_ROAD_DEG)
        if not fits(shed):
            count("bus_shed_no_room")
        elif _ground_drop(shed, heights) > BUS_SHED_MAX_DROP_M:
            count("bus_shed_on_slope")
        else:
            placed.append(shed)
            notes["bus_shed"] = notes.get("bus_shed", 0) + 1
    if placed and not BUS_SIGN_WITH_SHED:
        return placed
    sign_out = road.half + BUS_SIGN_EDGE_GAP_M
    # Ahead of the shed in the direction of travel on its side: along the
    # way on the right (side -1), against it on the left.
    ahead = -side
    stations = [s + ahead * BUS_SIGN_ALONG_M, s - ahead * BUS_SIGN_ALONG_M] if placed else [s]
    for station in stations:
        # The base game's sign has its back (+Z) to the road, the pack's its front.
        sign = at(station, sign_out, spot.sign,
                  BUS_SIGN_YAW_FROM_ROAD_DEG if spot.sign == BUS_SIGN else 0.0)
        if placed and footprint(sign).intersects(footprint(placed[0], LANDMARK_CLEARANCE_M)):
            continue
        if fits(sign):
            placed.append(sign)
            notes["bus_sign"] = notes.get("bus_sign", 0) + 1
            break
    else:
        if not placed:
            count("bus_stop_no_room")
    return placed
