"""
Road signs where OpenStreetMap says there is one (issue #311).

Only what the data states is placed; nothing is inferred from the road
network. Decided by the user on 2026-12-08:

* a stop sign at ``highway=stop``;
* a railway-crossing warning on each road approach to a
  ``railway=level_crossing`` (with or without barriers);
* a pedestrian-crossing sign, one per direction, at a marked
  ``highway=crossing``;
* a speed-limit sign where two road ways meet end to end and their
  ``maxspeed`` differs, for the limits the object pack has a sign for.

Sweden only, from the SFP Objects pack, behind the same switch as its
buildings. The pack has no place-name sign and no give-way triangle, so
``highway=give_way`` (the most common of these in Swedish OSM) and town
names are not signed.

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
    """A sign to place: ``kind`` (``stop``, ``rail_barrier``, ``rail``,
    ``pedestrian``, ``speed``), ``value`` (the limit for ``speed``), the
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
    for node in sign_data.get("nodes") or []:
        tags = node.get("tags") or {}
        on = by_node.get(node["id"], [])
        if not on:
            continue
        if tags.get("highway") == "stop":
            spots.extend(_stop(node, tags, on))
        elif tags.get("railway") == "level_crossing":
            kind = "rail_barrier" if has_barrier(tags) else "rail"
            spots.extend(_approaches(node, on, kind, RAIL_SIGN_DISTANCE_M, RAIL_SIGN_MIN_M))
        elif tags.get("highway") == "crossing" and is_marked_crossing(tags):
            spots.extend(_approaches(node, on, "pedestrian", 0.0, 0.0))
    spots.extend(_speed_changes(by_node))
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


def _stop(node, tags, on) -> list[SignSpot]:
    """A stop sign for the traffic that stops at ``node``."""
    direction = tags.get("direction")
    if direction in ("forward", "backward") and len(on) == 1:
        way, i = on[0]
        step = -1 if direction == "forward" else 1
        at = way.walk(i, step, STOP_SIGN_SETBACK_M)
        return [_spot("stop", None, way, node["id"], at)] if at else []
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
                out.append(_spot("stop", None, way, node["id"], at))
        return out
    # On one way, short of the junction: traffic runs towards the nearer end.
    way, i = on[0]
    to_end = way.length_from(i, 1)
    to_start = way.length_from(i, -1)
    step = -1 if to_end <= to_start else 1      # walk away from that end
    if not way.allows(forward=(step == -1)):
        return []
    at = way.walk(i, step, STOP_SIGN_SETBACK_M)
    return [_spot("stop", None, way, node["id"], at)] if at else []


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
    from config.roads import ROAD_DEFAULT_WIDTH, ROAD_ENFUSION_PREFAB, road_width_for

    if built_width_m is not None and built_width_m > 0:
        return float(built_width_m) / 2.0
    try:
        default = ROAD_DEFAULT_WIDTH.get(highway, {}).get("width", 8.0)
        return road_width_for(ROAD_ENFUSION_PREFAB[highway], default) / 2.0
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
) -> list[dict]:
    """The entities for ``spots``: ``{"path", "guid", "cls", "coords",
    "yaw", "kind", "value", "osm_node"}``. ``heights`` is the built ground
    (``TerrainHeights``), needed because the signs are absolute-Y; without
    it no sign is placed. A sign outside the terrain ``bounds`` (width,
    depth) is left out. ``built_widths`` maps an OSM way id to the width its
    road is built at (#323), so a sign stands just off the real road edge."""
    import numpy as np

    from config.road_signs import (
        SIGN_PREFAB_CLASS, SIGN_PREFAB_GUIDS, SIGN_PREFAB_RELATIVE_Y,
    )

    if heights is None:
        return []
    out = []
    for spot in spots:
        prefab = sign_prefab(spot)
        if prefab is None:
            continue
        x, z = sign_position(spot, prefab, (built_widths or {}).get(spot.way_id))
        if not (0.0 <= x <= bounds[0] and 0.0 <= z <= bounds[1]):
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
