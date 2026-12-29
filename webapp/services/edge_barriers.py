"""A solid barrier where a road leaves the map (#893).

A generated terrain ends at its rectangle, and a road that goes on in the
real world is cut there. Nothing stood at the cut, so a vehicle following the
road at speed drove off the terrain. This module plans a run of large,
indestructible pieces (config.edge_barriers) across every such road.

Two kinds of run, by how the road ends (``edge_exits`` on a clipped road,
``road_processor.clip_roads_to_terrain``):

* The road crosses the terrain's edge. The run lies **parallel to the edge**,
  a few metres inside it, not square to the road: it is then inside the
  terrain whatever the road's angle, and neighbouring roads' runs join into
  one. A wall round the whole map would be the same code with longer runs.
* The road stops short of the edge, in the margin the terrain has round the
  drawn box (``kind: "end"``). The run stands **across the road** just past
  its end. Such a road may run along the edge, so a barrier at the edge
  could be hundreds of metres further on. One that is heading for the edge
  and stops within ``EDGE_BARRIER_END_TO_EDGE_M`` of it has no room for that
  run and is taken as crossing the edge (:func:`ends_at_the_edge`).

Either way the run reaches ``EDGE_BARRIER_FLANK_M`` past the road on both
sides, so a driver cannot simply steer round it.

Where a road leaves the map comes from the road clip, never from "an end
point near the edge": a real dead end inside the drawn area gets no barrier.

Pure geometry in terrain metres (x east, z north). Heights, the layer text
and what keeps clear of the pieces are the generator's
(``services.edge_barrier_layer``).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Iterable, Optional, Sequence

from config.edge_barriers import (
    EDGE_BARRIER_END_INSET_M,
    EDGE_BARRIER_END_TO_EDGE_M,
    EDGE_BARRIER_FLANK_M,
    EDGE_BARRIER_FOOT_CLASSES,
    EDGE_BARRIER_INSET_M,
    EDGE_BARRIER_MAX_SKEW,
    EDGE_BARRIER_OVERLAP_M,
    EDGE_BARRIER_ROAD_END_GAP_M,
    EdgeBarrierPiece,
)
from config.roads import ROAD_KIND_FOOT_CYCLE, ROAD_KIND_TRACTOR
from services.military import Placement

# The four sides: (axis the side runs along, bearing of the way into the map).
_SIDES: dict[str, tuple[str, float]] = {
    "S": ("x", 0.0),
    "N": ("x", 180.0),
    "W": ("z", 90.0),
    "E": ("z", 270.0),
}

KIND_EDGE = "edge"
KIND_ROAD_END = "end"


@dataclass(frozen=True)
class RoadExit:
    """One place where a built road leaves the map: ``kind`` ``"edge"`` at
    the point where it crosses the terrain's edge, ``"end"`` at its last
    point where it stops short of the edge."""

    x: float
    z: float
    heading: float
    half_width: float
    kind: str = KIND_EDGE
    edge: str = ""
    osm_id: Optional[int] = None
    highway: str = ""
    name: str = ""

    @property
    def along(self) -> float:
        """Position along its side of the map (``"edge"`` exits)."""
        return self.x if _SIDES[self.edge][0] == "x" else self.z


@dataclass(frozen=True)
class EdgeRun:
    """A straight stretch of barrier: its middle, the bearing of the way a
    vehicle comes from (``inward`` points from the barrier back at it), the
    bearing the pieces are laid along, and its length."""

    kind: str
    cx: float
    cz: float
    inward: float
    along: float
    length_m: float
    exits: tuple
    edge: str = ""

    def point(self, offset_m: float) -> tuple[float, float]:
        """The point ``offset_m`` along the run from its middle."""
        rad = math.radians(self.along)
        return self.cx + math.sin(rad) * offset_m, self.cz + math.cos(rad) * offset_m


@dataclass
class EdgePiece(Placement):
    """One piece. ``x``/``z`` is the prefab's origin and ``yaw`` the bearing
    of its local +Z (``services.military.Placement``); ``cx``/``cz`` is the
    middle of its box on the ground."""

    cx: float = 0.0
    cz: float = 0.0
    run: int = 0


@dataclass
class EdgeBarrierPlan:
    runs: list = field(default_factory=list)
    pieces: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _empty_stats() -> dict:
    return {
        "exits": 0, "runs": 0, "pieces": 0, "length_m": 0.0,
        "at_edge": 0, "at_road_end": 0,
        "by_class": {}, "by_piece": {},
        "skipped": 0, "skipped_by": {},
        "kept_on_the_road": 0,
    }


def _skip(stats: dict, reason: str, count: int = 1) -> None:
    stats["skipped"] += count
    stats["skipped_by"][reason] = stats["skipped_by"].get(reason, 0) + count


def is_driven(road: dict) -> bool:
    """Whether vehicles are driven on a road. Told by its road kind first:
    a tractor road may arrive as a ``highway=path`` (#635)."""
    kind = road.get("road_kind") or ""
    if kind == ROAD_KIND_TRACTOR:
        return True
    if kind == ROAD_KIND_FOOT_CYCLE:
        return False
    return (road.get("highway_type") or "") not in EDGE_BARRIER_FOOT_CLASSES


def road_exits(roads: Iterable[dict], stats: Optional[dict] = None) -> list[RoadExit]:
    """The places where the clipped roads leave the map and get a barrier.

    Left out, each counted in ``stats["skipped_by"]``: foot and cycle paths
    (nobody arrives on one at speed), roads on a bridge deck (the deck is
    above the ground a piece would stand on) and painted-only stubs.
    """
    out: list[RoadExit] = []
    for road in roads:
        crossings = road.get("edge_exits") or ()
        if not crossings:
            continue
        if not is_driven(road):
            reason = "foot_or_cycle_path"
        elif road.get("is_bridge"):
            reason = "bridge"
        elif road.get("paint_only"):
            reason = "painted_only"
        else:
            reason = ""
        if reason:
            if stats is not None:
                _skip(stats, reason, len(crossings))
            continue
        width = max(float(road.get("width_m") or 4.0), float(road.get("built_width_m") or 0.0))
        for crossing in crossings:
            kind = KIND_ROAD_END if crossing.get("kind") == KIND_ROAD_END else KIND_EDGE
            edge = crossing.get("edge") or ""
            if kind == KIND_EDGE and edge not in _SIDES:
                continue
            out.append(RoadExit(
                x=float(crossing["x"]), z=float(crossing["z"]),
                heading=float(crossing.get("heading") or 0.0),
                half_width=width / 2.0, kind=kind, edge=edge,
                osm_id=road.get("osm_id"), highway=road.get("highway_type") or "",
                name=road.get("name") or "",
            ))
    return out


def _ray_to_edge(x: float, z: float, heading: float,
                 bounds: Sequence[float]) -> Optional[tuple[float, str, float, float]]:
    """``(distance, side, x, z)`` where a line from ``(x, z)`` on bearing
    ``heading`` reaches the terrain's edge; None from outside the terrain."""
    width, depth = float(bounds[0]), float(bounds[1])
    if not (0.0 <= x <= width and 0.0 <= z <= depth):
        return None
    dx, dz = math.sin(math.radians(heading)), math.cos(math.radians(heading))
    hits = []
    if dx > 1e-9:
        hits.append(((width - x) / dx, "E"))
    elif dx < -1e-9:
        hits.append((x / -dx, "W"))
    if dz > 1e-9:
        hits.append(((depth - z) / dz, "N"))
    elif dz < -1e-9:
        hits.append((z / -dz, "S"))
    if not hits:
        return None
    distance, side = min(hits)
    at_x = min(max(x + dx * distance, 0.0), width)
    at_z = min(max(z + dz * distance, 0.0), depth)
    if side in ("E", "W"):
        at_x = width if side == "E" else 0.0
    else:
        at_z = depth if side == "N" else 0.0
    return distance, side, at_x, at_z


def ends_at_the_edge(exits: Sequence[RoadExit], bounds: Sequence[float],
                     reach_m: float = EDGE_BARRIER_END_TO_EDGE_M) -> list[RoadExit]:
    """Road ends that are all but at the edge, as crossings of it.

    A road that stops within ``reach_m`` of the edge it is heading for has
    no room for a run across it past its end. It becomes an ``"edge"`` exit
    where its own line reaches the edge, and its run lies along the edge as
    for a road the clip cut. Every other exit is passed on unchanged.
    """
    out = []
    for exit_ in exits:
        if exit_.kind == KIND_ROAD_END:
            hit = _ray_to_edge(exit_.x, exit_.z, exit_.heading, bounds)
            if hit is not None and hit[0] <= reach_m:
                _, side, at_x, at_z = hit
                exit_ = replace(exit_, kind=KIND_EDGE, edge=side, x=at_x, z=at_z)
        out.append(exit_)
    return out


def _skew(exit_: RoadExit) -> float:
    """How far along its side a road moves per metre it comes in from the
    edge, signed along the side's axis and capped: a road meeting the edge at
    a flat angle reaches the barrier's line well before the crossing."""
    axis, inward = _SIDES[exit_.edge]
    # The road going INTO the map runs opposite to its heading out.
    into = math.radians((exit_.heading + 180.0) % 360.0)
    east, north = math.sin(into), math.cos(into)
    normal = math.radians(inward)
    depth = east * math.sin(normal) + north * math.cos(normal)
    along = east if axis == "x" else north
    if depth <= 1e-6:
        return 0.0
    return max(-EDGE_BARRIER_MAX_SKEW, min(EDGE_BARRIER_MAX_SKEW, along / depth))


def _side_length(edge: str, bounds: Sequence[float]) -> float:
    return float(bounds[0]) if _SIDES[edge][0] == "x" else float(bounds[1])


def line_inset(pieces: Sequence[EdgeBarrierPiece]) -> float:
    """How far inside the edge the pieces' middles stand: the deepest piece's
    outer side is ``EDGE_BARRIER_INSET_M`` inside the terrain."""
    deepest = max((p.size_z for p in pieces), default=0.0)
    return EDGE_BARRIER_INSET_M + deepest / 2.0


def edge_runs(exits: Sequence[RoadExit], bounds: Sequence[float],
              line_inset_m: float, join_gap_m: float) -> list[EdgeRun]:
    """The stretches of each side that get a barrier, for the roads that
    cross the edge.

    A road's stretch is its width plus the flank on both sides, measured
    where the road crosses the barrier's line (``line_inset_m`` inside the
    edge) as well as at the edge itself. Stretches closer than
    ``join_gap_m`` are joined.
    """
    runs: list[EdgeRun] = []
    width_m, depth_m = float(bounds[0]), float(bounds[1])
    for edge, (axis, inward) in _SIDES.items():
        side = sorted((e for e in exits if e.kind == KIND_EDGE and e.edge == edge),
                      key=lambda e: e.along)
        if not side:
            continue
        low = EDGE_BARRIER_END_INSET_M
        high = _side_length(edge, bounds) - EDGE_BARRIER_END_INSET_M
        if high <= low:
            continue
        spans: list[list] = []
        for exit_ in side:
            at_line = exit_.along + _skew(exit_) * line_inset_m
            reach = exit_.half_width + EDGE_BARRIER_FLANK_M
            start = max(low, min(exit_.along, at_line) - reach)
            end = min(high, max(exit_.along, at_line) + reach)
            if end <= start:
                continue
            if spans and start - spans[-1][1] <= join_gap_m:
                spans[-1][1] = max(spans[-1][1], end)
                spans[-1][2].append(exit_)
            else:
                spans.append([start, end, [exit_]])
        across = {"S": line_inset_m, "N": depth_m - line_inset_m,
                  "W": line_inset_m, "E": width_m - line_inset_m}[edge]
        for start, end, members in spans:
            middle = (start + end) / 2.0
            cx, cz = (middle, across) if axis == "x" else (across, middle)
            runs.append(EdgeRun(
                kind=KIND_EDGE, cx=cx, cz=cz, inward=inward,
                along=90.0 if axis == "x" else 0.0,
                length_m=end - start, exits=tuple(members), edge=edge,
            ))
    return runs


def road_end_runs(exits: Sequence[RoadExit], pieces: Sequence[EdgeBarrierPiece]) -> list[EdgeRun]:
    """A run across each road that stops short of the edge, just past its
    last point."""
    deepest = max((p.size_z for p in pieces), default=0.0)
    runs: list[EdgeRun] = []
    for exit_ in exits:
        if exit_.kind != KIND_ROAD_END:
            continue
        rad = math.radians(exit_.heading)
        ahead = EDGE_BARRIER_ROAD_END_GAP_M + deepest / 2.0
        runs.append(EdgeRun(
            kind=KIND_ROAD_END,
            cx=exit_.x + math.sin(rad) * ahead,
            cz=exit_.z + math.cos(rad) * ahead,
            inward=(exit_.heading + 180.0) % 360.0,
            along=(exit_.heading + 90.0) % 360.0,
            length_m=2.0 * (exit_.half_width + EDGE_BARRIER_FLANK_M),
            exits=(exit_,),
        ))
    return runs


def road_strip(exit_: RoadExit, pieces: Sequence[EdgeBarrierPiece]):
    """The carriageway where the barrier crosses it: the road's own width
    from the exit back through the depth of the run (ahead of the road's end
    for a ``"end"`` exit). A piece standing on it is the barrier itself, the
    rest of the run only keeps a driver from steering round it."""
    from shapely.geometry import LineString

    deepest = max(p.size_z for p in pieces)
    if exit_.kind == KIND_EDGE:
        # At a flat angle the road is inside the run's depth for longer.
        reach = (EDGE_BARRIER_INSET_M + deepest) * math.hypot(1.0, _skew(exit_))
        bearing = math.radians(exit_.heading + 180.0)
    else:
        reach = EDGE_BARRIER_ROAD_END_GAP_M + deepest
        bearing = math.radians(exit_.heading)
    far = (exit_.x + math.sin(bearing) * reach, exit_.z + math.cos(bearing) * reach)
    return LineString([(exit_.x, exit_.z), far]).buffer(max(exit_.half_width, 0.5), cap_style="flat")


def piece_yaw(inward: float) -> float:
    """Bearing of a piece's local +Z with its local -Z side toward the map
    (the side the crash test hit, config.edge_barriers)."""
    return (inward + 180.0) % 360.0


def lay_run(run: EdgeRun, index: int, bounds: Sequence[float],
            pieces: Sequence[EdgeBarrierPiece],
            overlap_m: float = EDGE_BARRIER_OVERLAP_M, seed: int = 0) -> list[EdgePiece]:
    """The pieces of one run, centred on it and covering all of it.

    Pieces are picked by weight with a seed made from the run's place, so a
    map is laid the same way every time. The chain is at least as long as the
    run. Along the edge, a chain that would pass the side's end is moved back
    in; a piece that still does not stand wholly inside the terrain is left
    out (the caller counts it).
    """
    if not pieces:
        return []
    rng = random.Random(f"{seed}:{run.kind}:{round(run.cx)}:{round(run.cz)}:{round(run.length_m)}")
    weights = [max(p.weight, 0.0) for p in pieces]
    if not any(weights):
        weights = [1.0] * len(pieces)

    chain: list[tuple[EdgeBarrierPiece, float]] = []   # piece, its middle along the chain
    cursor = 0.0
    while cursor < run.length_m or not chain:
        piece = rng.choices(list(pieces), weights=weights)[0]
        chain.append((piece, cursor + piece.size_x / 2.0))
        # The next piece starts `overlap_m` before this one ends, and the run
        # counts as covered only up to there: the last piece's far end is
        # then never short of the run's end.
        cursor += max(piece.size_x - overlap_m, 0.5)
    covered = chain[-1][1] + chain[-1][0].size_x / 2.0

    first = -covered / 2.0
    if run.kind == KIND_EDGE:
        # Positions along the side, so the chain can be kept off the corners.
        axis = _SIDES[run.edge][0]
        middle = run.cx if axis == "x" else run.cz
        low = EDGE_BARRIER_END_INSET_M
        high = _side_length(run.edge, bounds) - EDGE_BARRIER_END_INSET_M
        start = max(low, min(middle - covered / 2.0, high - covered))
        first = start - middle

    yaw = piece_yaw(run.inward)

    def lay(start: float) -> list[EdgePiece]:
        out: list[EdgePiece] = []
        for piece, offset in chain:
            cx, cz = run.point(start + offset)
            item = EdgePiece.centred(piece, cx, cz, yaw, run.kind, run.edge or "road_end")
            item.cx, item.cz, item.run = cx, cz, index
            out.append(item)
        return out

    placed = lay(first)
    if run.kind == KIND_ROAD_END:
        # A road that stops beside the edge: slide the chain along itself
        # until it stands on the terrain. The ground it gives up on the far
        # side is off the map, so it may slide until the road's own middle
        # is at the chain's end (half the chain), not just by the flank: a
        # road 2 m inside the edge is itself half off the terrain.
        slide = _slide_onto_terrain(placed, run.along, bounds, covered / 2.0)
        if slide:
            placed = lay(first + slide)
    return placed


def _slide_onto_terrain(pieces: Sequence[EdgePiece], along: float,
                        bounds: Sequence[float], most_m: float = EDGE_BARRIER_FLANK_M) -> float:
    """How far along bearing ``along`` a chain has to move to stand inside
    the terrain's inset; 0.0 when it does already or when no move of at most
    ``most_m`` can put it there."""
    boxes = [p.footprint().bounds for p in pieces]
    min_x, min_z = min(b[0] for b in boxes), min(b[1] for b in boxes)
    max_x, max_z = max(b[2] for b in boxes), max(b[3] for b in boxes)
    low = EDGE_BARRIER_INSET_M
    high_x, high_z = float(bounds[0]) - low, float(bounds[1]) - low
    need_x = low - min_x if min_x < low else (high_x - max_x if max_x > high_x else 0.0)
    need_z = low - min_z if min_z < low else (high_z - max_z if max_z > high_z else 0.0)
    east, north = math.sin(math.radians(along)), math.cos(math.radians(along))
    slides = []
    if need_x and abs(east) > 0.2:
        slides.append(need_x / east)
    if need_z and abs(north) > 0.2:
        slides.append(need_z / north)
    if not slides:
        return 0.0
    slide = max(slides, key=abs)
    return slide if abs(slide) <= most_m else 0.0


def inside_terrain(piece: EdgePiece, bounds: Sequence[float], inset_m: float = 0.0) -> bool:
    """Whether a piece's whole box stands on the terrain."""
    min_x, min_z, max_x, max_z = piece.footprint().bounds
    return (min_x >= inset_m - 1e-6 and min_z >= inset_m - 1e-6
            and max_x <= float(bounds[0]) - inset_m + 1e-6
            and max_z <= float(bounds[1]) - inset_m + 1e-6)


def plan_edge_barriers(roads: Iterable[dict], bounds: Sequence[float],
                       pieces: Sequence[EdgeBarrierPiece],
                       overlap_m: float = EDGE_BARRIER_OVERLAP_M,
                       keep_out: Sequence = (), seed: int = 0) -> EdgeBarrierPlan:
    """Runs and pieces for every road that leaves a ``bounds`` (width, depth)
    terrain.

    ``keep_out`` are shapes a piece must not stand in (buildings, standing
    water): a piece whose box meets one is left out and counted. The run is
    not moved or closed round it, since what stands there is in the way too.

    **Not the pieces on a road that crosses the edge** (:func:`road_strip`).
    They are the barrier; one left out leaves the road open, which is the
    one thing this layer is for. They stay and are counted in
    ``kept_on_the_road``. Found on the first real map: a stream beside a
    track took both pieces that stood on the track.

    A run across a road's END keeps the plain rule. Such a road may be a real
    dead end (config.roads), and a house or a lake just past it is then what
    the road leads to: a cliff through the farmhouse is worse than none.
    """
    plan = EdgeBarrierPlan(stats=_empty_stats())
    stats = plan.stats
    exits = ends_at_the_edge(road_exits(roads, stats), bounds)
    stats["exits"] = len(exits)
    if not exits or not pieces:
        return plan
    for exit_ in exits:
        stats["by_class"][exit_.highway] = stats["by_class"].get(exit_.highway, 0) + 1

    shortest = min(p.size_x for p in pieces)
    plan.runs = (edge_runs(exits, bounds, line_inset(pieces), join_gap_m=shortest)
                 + road_end_runs(exits, pieces))

    shapes = [s for s in keep_out if s is not None and not s.is_empty]
    tree = None
    if shapes:
        from shapely.strtree import STRtree
        tree = STRtree(shapes)

    for index, run in enumerate(plan.runs):
        strips = ([road_strip(exit_, pieces) for exit_ in run.exits]
                  if tree is not None and run.kind == KIND_EDGE else [])
        for piece in lay_run(run, index, bounds, pieces, overlap_m, seed):
            if not inside_terrain(piece, bounds, EDGE_BARRIER_INSET_M
                                  if run.kind == KIND_ROAD_END else 0.0):
                _skip(stats, "off_the_terrain")
                continue
            if tree is not None:
                ground = piece.footprint()
                if any(shapes[int(i)].intersects(ground) for i in tree.query(ground)):
                    if not any(strip.intersects(ground) for strip in strips):
                        _skip(stats, "occupied")
                        continue
                    stats["kept_on_the_road"] += 1
            plan.pieces.append(piece)
            stats["by_piece"][piece.prefab.key] = stats["by_piece"].get(piece.prefab.key, 0) + 1
        stats["at_edge" if run.kind == KIND_EDGE else "at_road_end"] += 1
        stats["length_m"] += run.length_m
    stats["runs"] = len(plan.runs)
    stats["pieces"] = len(plan.pieces)
    stats["length_m"] = round(stats["length_m"], 1)
    return plan
