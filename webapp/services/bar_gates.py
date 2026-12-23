"""Bar gates across the roads at the mapped barriers (#765).

Pure geometry in terrain metres (x east, z north); the numbers and where they
were measured are in ``config.bar_gates``. The national points come first.
Each is put on its road, turned with the road at that point, and moved along
it when it has no room there. An OSM node within ``BAR_GATE_SAME_M`` of a
national point whose gate stands, on the same road, is the same barrier. A
national point that got no gate hides no OSM node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from config.bar_gates import (
    BAR_GATE_CLEAR_M,
    BAR_GATE_HIGHWAYS,
    BAR_GATE_NATIONAL_SNAP_M,
    BAR_GATE_NOT_ROADS,
    BAR_GATE_OSM_SNAP_M,
    BAR_GATE_OSM_TIE_M,
    BAR_GATE_ROAD_KINDS,
    BAR_GATE_ROTATION_TOLERANCE_DEG,
    BAR_GATE_SAME_M,
    BAR_GATE_SLIDE_M,
)
from config.military import BAR_GATE, BAR_GATE_POST_INNER_X, BAR_GATE_REST_INNER_X, BAR_GATE_SPAN_M
from services.military import Placement, _bearing

NATIONAL, OSM = "national", "osm"


@dataclass
class Barrier:
    """A mapped barrier. ``bearing``: the road's direction there, clockwise
    from north, where the source has it."""

    x: float
    z: float
    source: str                      # NATIONAL | OSM
    key: str
    bearing: Optional[float] = None


@dataclass
class GateRoad:
    """A road as written: its line, half its built width, what it is."""

    line: object
    half: float
    highway: str
    kind: str = ""
    bridge: bool = False

    @property
    def for_vehicles(self) -> bool:
        return self.kind in BAR_GATE_ROAD_KINDS or self.highway not in BAR_GATE_NOT_ROADS

    @property
    def takes_a_gate(self) -> bool:
        return self.kind in BAR_GATE_ROAD_KINDS or self.highway in BAR_GATE_HIGHWAYS


@dataclass
class BarGatePlan:
    placements: list = field(default_factory=list)
    by_source: dict = field(default_factory=lambda: {NATIONAL: 0, OSM: 0})
    mapped: dict = field(default_factory=lambda: {NATIONAL: 0, OSM: 0})
    moved: int = 0
    # reason -> count: no_road, road_class, too_wide, on_bridge,
    # military_gate, no_room, same_as_national
    left_out: dict = field(default_factory=dict)


def _direction(line, s: float) -> tuple[float, float]:
    a = line.interpolate(max(0.0, s - 1.0))
    b = line.interpolate(min(line.length, s + 1.0))
    n = math.hypot(b.x - a.x, b.y - a.y) or 1.0
    return (b.x - a.x) / n, (b.y - a.y) / n


def gate_at(line, s: float, source: str) -> Placement:
    """The gate across ``line`` at station ``s``: local +Z along the road,
    the gap between its two posts centred on the road."""
    at = line.interpolate(s)
    tx, tz = _direction(line, s)
    offset = -(BAR_GATE_POST_INNER_X + BAR_GATE_REST_INNER_X) / 2.0
    return Placement(BAR_GATE, at.x + tz * offset, at.y - tx * offset, _bearing(tx, tz),
                     "bar_gate", source)


def _angle_off(line, point, bearing: float) -> float:
    """How far ``line``'s direction at ``point`` is from ``bearing``, either
    way along it: 0 to 90 degrees."""
    d = _bearing(*_direction(line, line.project(point)))
    return abs((d - bearing + 90.0) % 180.0 - 90.0)


def _road_for(barrier: Barrier, point, roads: Sequence[GateRoad], tree) -> Optional[int]:
    """The road ``barrier`` is on, whatever its class, or None."""
    national = barrier.source == NATIONAL
    reach = BAR_GATE_NATIONAL_SNAP_M if national else BAR_GATE_OSM_SNAP_M
    near = sorted((roads[i].line.distance(point), int(i))
                  for i in tree.query(point, predicate="dwithin", distance=reach))
    if national:
        near = [(d, i) for d, i in near if roads[i].for_vehicles]
        if barrier.bearing is not None:
            along = [(d, i) for d, i in near if _angle_off(
                roads[i].line, point, barrier.bearing) <= BAR_GATE_ROTATION_TOLERANCE_DEG]
            near = along or near
    # A barrier at a bridge's end belongs on the road leading to it.
    near = [(d, i) for d, i in near if not roads[i].bridge] or near
    if not near:
        return None
    # A node where a service road leaves a street is on both: of the roads as
    # near as the nearest, one that takes a gate.
    for d, i in near:
        if d <= near[0][0] + BAR_GATE_OSM_TIE_M and roads[i].takes_a_gate:
            return i
    return near[0][1]


def plan_bar_gates(barriers: Sequence[Barrier], roads: Sequence[GateRoad], bounds,
                   keep_out: Sequence = (), military_gates: Sequence[Placement] = ()) -> BarGatePlan:
    """A gate for each of ``barriers`` that is on a road that takes one.

    ``keep_out``: shapely geometries no part of a gate stands on (buildings,
    water, railway beds, bridge decks, fords, power poles). ``military_gates``:
    the gates into the military areas; a barrier mapped at one is that gate.
    """
    from shapely import STRtree
    from shapely.geometry import Point, box

    plan = BarGatePlan()
    roads = [r for r in roads if r.line.length >= 2.0]

    def out(reason: str) -> None:
        plan.left_out[reason] = plan.left_out.get(reason, 0) + 1

    for b in barriers:
        plan.mapped[b.source] += 1
    if not barriers:
        return plan
    tree = STRtree([r.line for r in roads])
    # The built ground of a road, cut square at its ends: a road written in
    # two parts goes on where the first ends, and that is no junction.
    beds = [r.line.buffer(r.half, cap_style="flat") for r in roads]
    bed_tree = STRtree(beds)
    blocked = list(keep_out)
    blocked_tree = STRtree(blocked)
    width, depth = bounds
    terrain = box(1.0, 1.0, width - 1.0, depth - 1.0)
    standing: list = []                      # footprints of the gates placed
    national: list = []                      # (point, road index)

    def has_room(gate: Placement, own: int) -> bool:
        ground = gate.footprint()
        if not terrain.contains(ground) or len(blocked_tree.query(ground, predicate="intersects")):
            return False
        ground = gate.footprint(BAR_GATE_CLEAR_M)
        if any(ground.intersects(g) for g in standing):
            return False
        return not any(i != own and roads[i].for_vehicles
                       for i in bed_tree.query(ground, predicate="intersects"))

    # National first (the sort is stable: each source keeps its order).
    for b in sorted(barriers, key=lambda b: b.source != NATIONAL):
        point = Point(b.x, b.z)
        i = _road_for(b, point, roads, tree)
        if i is None:
            out("no_road")
            continue
        road = roads[i]
        if not road.takes_a_gate:
            out("road_class")
            continue
        if road.bridge:
            out("on_bridge")
            continue
        if 2.0 * road.half > BAR_GATE_SPAN_M:
            out("too_wide")
            continue
        if any(math.hypot(m.x - b.x, m.z - b.z) <= BAR_GATE_SAME_M for m in military_gates):
            out("military_gate")
            continue
        if b.source == OSM and any(
            p.distance(point) <= BAR_GATE_SAME_M
            and (j == i or roads[j].line.distance(road.line) <= 1.0) for p, j in national
        ):
            out("same_as_national")
            continue
        s = road.line.project(point)
        for step in sorted(range(-BAR_GATE_SLIDE_M, BAR_GATE_SLIDE_M + 1), key=abs):
            if step and not 0.0 <= s + step <= road.line.length:
                continue
            gate = gate_at(road.line, s + step, b.key)
            if has_room(gate, i):
                break
        else:
            out("no_room")
            continue
        plan.placements.append(gate)
        plan.by_source[b.source] += 1
        plan.moved += step != 0
        standing.append(gate.footprint())
        if b.source == NATIONAL:
            national.append((point, i))
    return plan
