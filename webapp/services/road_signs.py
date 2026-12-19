"""
Road signs where OpenStreetMap says there is one (issue #311), and the
give-way triangle where a minor road meets a major one (#377).

Decided by the user on 2026-12-08, and widened on 2026-12-09 (#377: "give
way or stop where a smaller road meets a larger one"):

* a stop sign at ``highway=stop``;
* a give-way triangle at ``highway=give_way``, and on every approach of a
  minor road to a junction with a major one (road rank, ``_ROAD_RANK``),
  unless OSM puts a stop, give-way or traffic signals there; entering a
  roundabout is always give-way;
* a railway-crossing warning on each road approach to a
  ``railway=level_crossing`` (with or without barriers);
* a pedestrian-crossing sign, one per direction, at a marked
  ``highway=crossing``;
* a speed-limit sign where two road ways meet end to end and their
  ``maxspeed`` differs, for the limits the object pack has a sign for.

Sweden only, from the SFP Objects pack, behind the same switch as its
buildings. The pack has no give-way triangle; that one is the base game's.
Town names are not signed (no prefab).

This module turns the points into *where a sign stands and which way the
traffic it is for travels*. Which prefab that is, and how it is turned to
face that traffic, is ``config.road_signs``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# How far from the level crossing its warning stands. Swedish practice is
# 150-250 m outside towns and 50-100 m inside; one distance keeps it simple
# and stays inside a 2 km map. A way that is shorter than this before it
# meets another way gets the sign at its far end, if that is at least
# RAIL_SIGN_MIN_M from the crossing.
RAIL_SIGN_DISTANCE_M = 80.0
RAIL_SIGN_MIN_M = 25.0
# A speed sign stands this far into the way whose limit it announces.
SPEED_SIGN_SETBACK_M = 6.0
# A stop sign stands this far before the stop line (the node).
STOP_SIGN_SETBACK_M = 1.0
# Signs of one kind closer than this to each other are one sign.
SIGN_MERGE_M = 4.0
# A junction give-way stands this far before the major road's edge (#377).
JUNCTION_SIGN_SETBACK_M = 3.0
# A junction gets a give-way only where the major road is at least this
# rank (tertiary): two residential streets meet under the right-hand rule.
JUNCTION_MAJOR_MAX_RANK = 4
# Minor roads that never get a junction sign: driveways, yards, parking.
JUNCTION_MINOR_SKIP = frozenset({"service", "living_street"})
# An OSM stop or give-way this close along the same approach is the sign;
# no derived give-way beside it.
JUNCTION_OSM_SIGN_M = 40.0
# An approach that crossed a major road this short a way before the
# junction is between a dual carriageway's two ways: no give-way there.
JUNCTION_CHAIN_M = 40.0

# Speed limits the pack has a sign for (SignMaxSpeed<N>).
SIGNED_SPEEDS = (30, 50, 70, 90, 110)

_MARKED = {"marked", "zebra", "uncontrolled"}
_BARRIER = {"yes", "full", "half", "double_half", "gates"}

_ROAD_RANK = {
    "motorway": 0, "trunk": 1, "primary": 2, "secondary": 3, "tertiary": 4,
    "motorway_link": 1, "trunk_link": 2, "primary_link": 3,
    "secondary_link": 4, "tertiary_link": 5,
    "unclassified": 6, "residential": 7, "living_street": 8, "service": 9,
}


@dataclass(frozen=True)
class SignSpot:
    """A sign to place: ``kind`` (``stop``, ``give_way``, ``rail_barrier``,
    ``rail``, ``pedestrian``, ``speed``), ``value`` (the limit for ``speed``), the
    point on the road's centre line it stands beside (terrain x east,
    z north), the compass bearing the traffic it is for travels in, and the
    OSM way and node it was read from."""

    kind: str
    value: Optional[int]
    x: float
    z: float
    travel_bearing_deg: float
    highway: str
    way_id: int
    node_id: int


def is_marked_crossing(tags: dict) -> bool:
    """A pedestrian crossing that carries a sign: marked, not signal-run."""
    if tags.get("crossing") in ("unmarked", "no", "traffic_signals"):
        return False
    markings = tags.get("crossing:markings")
    if markings is not None:
        return markings != "no"
    return tags.get("crossing") in _MARKED or tags.get("crossing_ref") == "zebra"


def has_barrier(tags: dict) -> bool:
    barrier = tags.get("crossing:barrier")
    if barrier is not None:
        return barrier in _BARRIER
    return tags.get("crossing") in ("barrier", "full", "half")


def parse_speed(value) -> Optional[int]:
    """``maxspeed`` as an int of km/h, or ``None`` for anything else
    (``none``, ``walk``, mph, a zone code)."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _bearing(ax: float, az: float, bx: float, bz: float) -> float:
    return math.degrees(math.atan2(bx - ax, bz - az)) % 360.0


class _Way:
    def __init__(self, way: dict, local: list[tuple[float, float]]):
        self.id = way["id"]
        self.tags = way.get("tags") or {}
        self.nodes = way["nodes"]
        self.pts = local
        self.highway = self.tags.get("highway", "")

    def oneway(self) -> int:
        """1 forward only, -1 backward only, 0 both."""
        value = self.tags.get("oneway")
        if value in ("yes", "true", "1"):
            return 1
        if value == "-1":
            return -1
        if self.highway in ("motorway",) or self.tags.get("junction") == "roundabout":
            return 1
        return 0

    def allows(self, forward: bool) -> bool:
        one = self.oneway()
        return one == 0 or (one == 1) == forward

    def walk(self, index: int, step: int, distance: float) -> Optional[tuple[float, float, float]]:
        """The point ``distance`` metres from vertex ``index`` walking in
        ``step`` (+1/-1), and the bearing of travel *towards* the vertex
        (the opposite of the walk). ``None`` past the way's end."""
        x, z = self.pts[index]
        left = distance
        i = index
        while 0 <= i + step < len(self.pts):
            nx, nz = self.pts[i + step]
            seg = math.hypot(nx - x, nz - z)
            if seg >= left and seg > 0:
                f = left / seg
                px, pz = x + (nx - x) * f, z + (nz - z) * f
                return px, pz, _bearing(nx, nz, x, z)
            left -= seg
            x, z = nx, nz
            i += step
        return None

    def length_from(self, index: int, step: int) -> float:
        total, i = 0.0, index
        while 0 <= i + step < len(self.pts):
            (ax, az), (bx, bz) = self.pts[i], self.pts[i + step]
            total += math.hypot(bx - ax, bz - az)
            i += step
        return total


def plan_sign_spots(sign_data: Optional[dict], transformer) -> list[SignSpot]:
    """Every sign the OSM points in ``sign_data`` (``fetch_road_sign_points``)
    call for, in terrain coordinates."""
    if not sign_data or transformer is None:
        return []
    ways: list[_Way] = []
    for way in sign_data.get("ways") or []:
        if way.get("tags", {}).get("bridge") not in (None, "no") or \
                way.get("tags", {}).get("tunnel") not in (None, "no"):
            continue
        pts = transformer.transform_points(
            [{"x": lon, "y": lat, "z": 0} for lon, lat in way["coords"]]
        )
        if len(pts) != len(way["coords"]):
            continue
        ways.append(_Way(way, [(float(p["x"]), float(p["z"])) for p in pts]))
    by_node: dict[int, list[tuple[_Way, int]]] = {}
    for way in ways:
        for i, node in enumerate(way.nodes):
            by_node.setdefault(node, []).append((way, i))

    spots: list[SignSpot] = []
    controlled: set[int] = set()
    for node in sign_data.get("nodes") or []:
        tags = node.get("tags") or {}
        if tags.get("highway") in ("stop", "give_way", "traffic_signals") or tags.get("railway"):
            controlled.add(node["id"])
        on = by_node.get(node["id"], [])
        if not on:
            continue
        if tags.get("highway") in ("stop", "give_way"):
            spots.extend(_stop(node, tags, on, kind=tags["highway"]))
        elif tags.get("railway") == "level_crossing":
            kind = "rail_barrier" if has_barrier(tags) else "rail"
            spots.extend(_approaches(node, on, kind, RAIL_SIGN_DISTANCE_M, RAIL_SIGN_MIN_M))
        elif tags.get("highway") == "crossing" and is_marked_crossing(tags):
            spots.extend(_approaches(node, on, "pedestrian", 0.0, 0.0))
    spots.extend(_speed_changes(by_node))
    osm_signs = [s for s in spots if s.kind in ("stop", "give_way")]
    spots.extend(j for j in _junctions(by_node, controlled) if not _beside(j, osm_signs))
    return _merge(spots)


def _spot(kind, value, way: _Way, node_id: int, at) -> SignSpot:
    x, z, bearing = at
    return SignSpot(kind, value, x, z, bearing, way.highway, way.id, node_id)


def _approaches(node, on, kind, distance, minimum) -> list[SignSpot]:
    """One sign per direction of travel towards ``node``, ``distance`` before
    it (or as far as the way goes, if that is at least ``minimum``)."""
    out = []
    for way, i in on:
        for step in (-1, 1):
            # Walking back with `step` means travelling towards the node in
            # the direction -step along the way.
            if not way.allows(forward=(step == -1)):
                continue
            if 0 <= i + step < len(way.pts):
                reach = min(distance, way.length_from(i, step))
                if distance and reach < minimum:
                    continue
                at = way.walk(i, step, max(reach, 1e-6) if distance else 1e-6)
                if at is None:
                    continue
                if not distance:
                    # At the node itself: the bearing of the segment it ends.
                    at = (*way.pts[i], at[2])
                out.append(_spot(kind, None, way, node["id"], at))
    return out


def _stop(node, tags, on, kind: str = "stop") -> list[SignSpot]:
    """A stop (or give-way) sign for the traffic that stops at ``node``."""
    direction = tags.get("direction")
    if direction in ("forward", "backward") and len(on) == 1:
        way, i = on[0]
        step = -1 if direction == "forward" else 1
        at = way.walk(i, step, STOP_SIGN_SETBACK_M)
        return [_spot(kind, None, way, node["id"], at)] if at else []
    if len(on) >= 2:
        # At the junction itself: the minor way(s) stop.
        worst = max(_ROAD_RANK.get(w.highway, 10) for w, _ in on)
        candidates = [(w, i) for w, i in on if _ROAD_RANK.get(w.highway, 10) == worst]
        out = []
        for way, i in candidates:
            step = 1 if i == 0 else -1 if i == len(way.pts) - 1 else 0
            if step == 0 or not way.allows(forward=(step == -1)):
                continue
            at = way.walk(i, step, STOP_SIGN_SETBACK_M)
            if at:
                out.append(_spot(kind, None, way, node["id"], at))
        return out
    # On one way, short of the junction: traffic runs towards the nearer end.
    way, i = on[0]
    to_end = way.length_from(i, 1)
    to_start = way.length_from(i, -1)
    step = -1 if to_end <= to_start else 1      # walk away from that end
    if not way.allows(forward=(step == -1)):
        return []
    at = way.walk(i, step, STOP_SIGN_SETBACK_M)
    return [_spot(kind, None, way, node["id"], at)] if at else []


def _rank(way: _Way) -> int:
    return _ROAD_RANK.get(way.highway, 10)


def _is_link(way: _Way) -> bool:
    return way.highway.endswith("_link")


def _link_base(way: _Way) -> str:
    return way.highway[: -len("_link")] if _is_link(way) else way.highway


def _junctions(by_node, controlled: set) -> list[SignSpot]:
    """A give-way on every approach of a minor road to a junction with a
    major one (#377). Entering a roundabout is always one."""
    out = []
    for node_id, on in by_node.items():
        if len({w.id for w, _ in on}) < 2 or node_id in controlled:
            continue
        ring = {w.id for w, _ in on if w.tags.get("junction") in ("roundabout", "circular")}
        if ring:
            major = None
            minors = [(w, i) for w, i in on if w.id not in ring]
        else:
            # E2E 2026-12-14: a slip road is never the major road. Ranked by
            # its own class, a primary_link outranked the tertiary it ends
            # on, and the through road got the give-way. The major road is
            # the best ranked way that is not a link; a link yields to it
            # unless it belongs to it (it merges into its own road).
            through = [w for w, _ in on if not _is_link(w)]
            if not through:
                continue
            major = min(through, key=_rank)
            if _rank(major) > JUNCTION_MAJOR_MAX_RANK or major.highway == "motorway":
                continue
            minors = [(w, i) for w, i in on
                      if (_is_link(w) and _link_base(w) != major.highway)
                      or (not _is_link(w) and _rank(w) > _rank(major))]
        for way, i in minors:
            if way.highway in JUNCTION_MINOR_SKIP:
                continue
            setback = JUNCTION_SIGN_SETBACK_M + (
                road_half_width_m(major.highway) if major is not None else 4.0)
            for step in (-1, 1):
                # Travelling towards the node means moving with -step.
                if not (0 <= i + step < len(way.pts)) or not way.allows(forward=(step == -1)):
                    continue
                if _crossing_from_major(way, i, step, node_id, by_node):
                    continue
                at = way.walk(i, step, setback)
                if at is not None:
                    out.append(_spot("give_way", None, way, node_id, at))
    return out


def _crossing_from_major(way: _Way, index: int, step: int, node_id: int, by_node) -> bool:
    """Whether the traffic approaching ``node_id`` along ``way`` (walking
    back with ``step``) has just crossed another major road: the gap between
    a dual carriageway's two ways. Its give-way stands at the first one
    (E2E 2026-12-14: four triangles where a track crossed road 61)."""
    travelled, i = 0.0, index
    while 0 <= i + step < len(way.pts) and travelled < JUNCTION_CHAIN_M:
        (ax, az), (bx, bz) = way.pts[i], way.pts[i + step]
        travelled += math.hypot(bx - ax, bz - az)
        i += step
        other = way.nodes[i]
        if other == node_id or travelled > JUNCTION_CHAIN_M:
            continue
        for w, _ in by_node.get(other, []):
            if w.id != way.id and not _is_link(w) and _rank(w) <= JUNCTION_MAJOR_MAX_RANK:
                return True
    return False


def _beside(spot: SignSpot, signs: list[SignSpot]) -> bool:
    """An OSM stop or give-way already stands on this approach."""
    return any(
        s.way_id == spot.way_id
        and math.hypot(s.x - spot.x, s.z - spot.z) < JUNCTION_OSM_SIGN_M
        and abs((s.travel_bearing_deg - spot.travel_bearing_deg + 180) % 360 - 180) < 60
        for s in signs
    )


def _speed_changes(by_node) -> list[SignSpot]:
    """Where exactly two road ways meet end to end with different limits,
    a sign at the start of each for the traffic entering it."""
    out = []
    for node_id, on in by_node.items():
        if len(on) != 2:
            continue
        ends = [(w, i) for w, i in on if i in (0, len(w.pts) - 1)]
        if len(ends) != 2:
            continue
        speeds = [parse_speed(w.tags.get("maxspeed")) for w, _ in ends]
        if None in speeds or speeds[0] == speeds[1]:
            continue
        for (way, i), speed in zip(ends, speeds):
            if speed not in SIGNED_SPEEDS:
                continue
            step = 1 if i == 0 else -1
            # Entering this way from the node means travelling with `step`.
            if not way.allows(forward=(step == 1)):
                continue
            at = way.walk(i, step, SPEED_SIGN_SETBACK_M)
            if at is None:
                continue
            x, z, towards_node = at
            out.append(_spot("speed", speed, way, node_id, (x, z, (towards_node + 180.0) % 360.0)))
    return out


def _merge(spots: list[SignSpot]) -> list[SignSpot]:
    """Drop a sign that repeats one of the same kind, value and direction
    within ``SIGN_MERGE_M`` (two OSM ways meeting at a crossing)."""
    kept: list[SignSpot] = []
    for spot in spots:
        if any(
            k.kind == spot.kind and k.value == spot.value
            and math.hypot(k.x - spot.x, k.z - spot.z) < SIGN_MERGE_M
            and abs((k.travel_bearing_deg - spot.travel_bearing_deg + 180) % 360 - 180) < 45
            for k in kept
        ):
            continue
        kept.append(spot)
    return kept


# ---------------------------------------------------------------------------
# From spot to entity
# ---------------------------------------------------------------------------


def sign_prefab(spot: SignSpot) -> Optional[str]:
    """The measured prefab for ``spot``, or ``None`` when the pack has none."""
    from config.road_signs import SIGN_FOR_KIND, SIGN_FOR_SPEED

    if spot.kind == "speed":
        return SIGN_FOR_SPEED.get(spot.value)
    return SIGN_FOR_KIND.get(spot.kind)


def road_half_width_m(highway: str, built_width_m: Optional[float] = None) -> float:
    """Half the width of the road built along the sign's way.

    ``built_width_m`` is that road's own width as the splines build it
    (``config.roads.road_width_for``, #323: a narrow asphalt road is built at
    its own width, not the prefab's 8 m). Without it, the width the highway
    type's prefab builds for the type's default width."""
    from config.roads import (
        ROAD_DEFAULT_WIDTH, ROAD_ENFUSION_PREFAB, ROAD_FOOT_CYCLE_CLASSES,
        ROAD_KIND_FOOT_CYCLE, road_width_for,
    )

    if built_width_m is not None and built_width_m > 0:
        return float(built_width_m) / 2.0
    try:
        default = ROAD_DEFAULT_WIDTH.get(highway, {}).get("width", 8.0)
        kind = ROAD_KIND_FOOT_CYCLE if highway in ROAD_FOOT_CYCLE_CLASSES else ""
        return road_width_for(ROAD_ENFUSION_PREFAB[highway], default, kind) / 2.0
    except (KeyError, ValueError):
        return 4.0


def sign_yaw_deg(travel_bearing_deg: float) -> float:
    """The written yaw that turns the plate's face towards the traffic.

    The yaw is the compass bearing of the prefab's local +Z (measured, see
    ``config.buildings`` yaw block). The face must look against the travel
    direction."""
    from config.road_signs import SIGN_FRONT_LOCAL_Z

    facing = (travel_bearing_deg + 180.0) % 360.0
    yaw = facing if SIGN_FRONT_LOCAL_Z > 0 else (facing + 180.0) % 360.0
    return round(yaw, 2) % 360.0


def sign_position(
    spot: SignSpot, prefab: str, built_width_m: Optional[float] = None,
) -> tuple[float, float]:
    """(x, z) of the pole: right of the traffic, clear of the built road.
    ``built_width_m``: the width the road of ``spot.way_id`` is built at."""
    from config.road_signs import SIGN_EDGE_CLEARANCE_M, SIGN_PREFAB_WIDTH_M

    offset = (road_half_width_m(spot.highway, built_width_m) + SIGN_EDGE_CLEARANCE_M
              + SIGN_PREFAB_WIDTH_M[prefab] / 2.0)
    right = math.radians(spot.travel_bearing_deg + 90.0)
    return spot.x + offset * math.sin(right), spot.z + offset * math.cos(right)


def sign_entities(
    spots: list[SignSpot], heights, bounds: tuple[float, float],
    built_widths: Optional[dict] = None,
    road_lines: Optional[list] = None,
) -> list[dict]:
    """The entities for ``spots``: ``{"path", "guid", "cls", "coords",
    "yaw", "kind", "value", "osm_node"}``. ``heights`` is the built ground
    (``TerrainHeights``), needed because the signs are absolute-Y; without
    it no sign is placed. A sign outside the terrain ``bounds`` (width,
    depth) is left out. ``built_widths`` maps an OSM way id to the width its
    road is built at (#323), so a sign stands just off the real road edge.
    ``road_lines`` (``[(coords, half_width), ...]``, local x/z) are the roads
    as written: a pole that would stand on any of them, a slip road or the
    other carriageway beside its own, is left out (E2E 2026-12-14)."""
    import numpy as np

    from config.road_signs import (
        SIGN_PREFAB_CLASS, SIGN_PREFAB_GUIDS, SIGN_PREFAB_RELATIVE_Y,
    )

    if heights is None:
        return []
    on_road = _road_hit_test(road_lines)
    out = []
    for spot in spots:
        prefab = sign_prefab(spot)
        if prefab is None:
            continue
        x, z = sign_position(spot, prefab, (built_widths or {}).get(spot.way_id))
        if not (0.0 <= x <= bounds[0] and 0.0 <= z <= bounds[1]):
            continue
        if on_road(x, z, spot.way_id):
            continue
        y = float(heights.at(np.array([x]), np.array([z]))[0])
        if not math.isfinite(y):
            continue
        if SIGN_PREFAB_RELATIVE_Y[prefab]:  # pragma: no cover - none are, measured
            y = 0.0
        out.append({
            "path": prefab, "guid": SIGN_PREFAB_GUIDS[prefab],
            "cls": SIGN_PREFAB_CLASS[prefab], "coords": (x, y, z),
            "yaw": sign_yaw_deg(spot.travel_bearing_deg),
            "kind": spot.kind, "value": spot.value, "osm_node": spot.node_id,
        })
    return out


# A pole stands at least this far outside the built edge of every road but
# its own (its own sets the offset in ``sign_position``).
SIGN_OTHER_ROAD_CLEAR_M = 0.5


def _road_hit_test(road_lines: Optional[list]):
    """``f(x, z, way_id) -> bool``: whether a point lies on one of
    ``road_lines`` (``(coords, half_width[, osm_way_ids])``), within
    ``SIGN_OTHER_ROAD_CLEAR_M`` of its built edge, leaving out the road the
    sign's own way is part of. Always ``False`` without roads."""
    if not road_lines:
        return lambda x, z, way_id=None: False
    from shapely.geometry import LineString, Point
    from shapely.strtree import STRtree

    shapes, owners = [], []
    for entry in road_lines:
        coords, half = entry[0], entry[1]
        ids = frozenset(entry[2]) if len(entry) > 2 and entry[2] else frozenset()
        pts = [(float(c[0]), float(c[-1])) for c in coords]
        if len(pts) >= 2:
            shapes.append(LineString(pts).buffer(float(half) + SIGN_OTHER_ROAD_CLEAR_M))
            owners.append(ids)
    if not shapes:
        return lambda x, z, way_id=None: False
    index = STRtree(shapes)

    def hit(x: float, z: float, way_id=None) -> bool:
        p = Point(x, z)
        return any(way_id not in owners[i] and shapes[i].contains(p)
                   for i in index.query(p))

    return hit
