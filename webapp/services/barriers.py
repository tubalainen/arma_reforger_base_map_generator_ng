"""Fences, walls, retaining walls and guard rails along OSM barriers (#389).

Each barrier way becomes one or more runs: the way in terrain metres, less
what it must keep off (roads, railway beds, buildings, water, bridge decks)
and less a gap at each mapped gate. A guard rail mapped on or at the
carriageway is first pushed out to the road's edge (owner, 2026-12-12).

A run is laid the way the vanilla ``WallGeneratorEntity`` lays a polyline
(``scripts/Game/Generators/WallGeneratorEntity.c``, ``GenerateInStraightLine``,
read from the game's data007.pak on 1.9.0.42): walk each segment from the
first point, put the longest piece shorter than what is left, add the
paddings, carry the rest into the next segment, and close with the last
object. The pieces are written inside the generator as Workbench saves a
built one, so the map loads with them and Workbench rebuilds the same kind
of wall when the line is edited.

Pure geometry: no layer text here (``enfusion_project_generator`` writes it).
"""

from __future__ import annotations

import logging
import math
import random
import zlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from config.barriers import (
    BARRIER_DENSIFY_M,
    BARRIER_END_TOLERANCE_M,
    BARRIER_MIN_RUN_M,
    BARRIER_OPENING_HALF_M,
    BARRIER_ROAD_CLEARANCE_M,
    BARRIER_TERRAIN_INSET_M,
    GUARD_RAIL_EDGE_M,
    GUARD_RAIL_SNAP_M,
    WallFamily,
    WallPiece,
    family_for,
)

logger = logging.getLogger(__name__)


@dataclass
class PlacedPiece:
    """One piece, in the run's own frame (relative to its first point)."""

    piece: WallPiece
    x: float
    y: float
    z: float
    yaw: float      # Enfusion angle Y, degrees
    pitch: float    # Enfusion angle X, degrees (0: level, as vanilla places them)


@dataclass
class BarrierRun:
    """One polyline with its generator and its pieces."""

    osm_id: Optional[int]
    kind: str
    family: WallFamily
    points: list[tuple[float, float, float]]   # absolute local (x, y, z)
    pieces: list[PlacedPiece] = field(default_factory=list)
    pushed_m: float = 0.0                       # guard rail: how far it was moved out

    @property
    def length_m(self) -> float:
        p = np.asarray(self.points)
        return float(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1).sum())


# ---------------------------------------------------------------------------
# The vanilla wall generator, ported
# ---------------------------------------------------------------------------

def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _right_of(direction: np.ndarray) -> np.ndarray:
    """``np.cross(direction, (0, 1, 0))``, term for term as numpy works it
    out for two 3-vectors (a product less a product per component, signed
    zeros and all), without its thirty microseconds of axis bookkeeping per
    call: a densified fence asks once per two metres."""
    a0, a1, a2 = direction.tolist()
    b0, b1, b2 = 0.0, 1.0, 0.0
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _yaw_deg(direction: np.ndarray, use_x_forward: bool, rotate180: bool) -> float:
    """Enfusion yaw for a piece facing ``direction``: VectorToAngles gives
    atan2(dx, dz) (0 along +Z, 90 along +X); a piece modelled along +X is
    turned back by 90 (``UseXAsForward``)."""
    yaw = math.degrees(math.atan2(float(direction[0]), float(direction[2])))
    if use_x_forward:
        yaw -= 90.0
    if rotate180:
        yaw += 180.0
    return (yaw + 180.0) % 360.0 - 180.0


def lay_wall(points: Sequence[Sequence[float]], family: WallFamily, seed: int) -> list[PlacedPiece]:
    """The pieces ``WallGeneratorEntity.GenerateInStraightLine`` puts along
    ``points`` (3D, in the run's frame), with no point data, no exact
    placement and not started from the end. The random choice within a
    length group is ours (seeded per run): Workbench's own rebuild picks
    its own variants of the same lengths."""
    anchors = [np.asarray(p, dtype=np.float64) for p in points]
    n = len(anchors)
    if n < 2 or not family.groups:
        return []
    rng = random.Random(seed)
    smallest = family.groups[0].length
    if smallest <= 0:
        return []
    placed: list[PlacedPiece] = []
    last_len = family.last.length if family.last is not None else 0.0
    # ``family.group_under``, with each group's length (the longest of its
    # pieces) found once per run, not once per piece laid.
    groups = [(group.length, group) for group in reversed(family.groups)]

    def place(piece: Optional[WallPiece], pos: np.ndarray, d: np.ndarray, pre: float,
              post: float, length: float, offset_right: np.ndarray, offset_up: float) -> np.ndarray:
        if piece is None:
            return pos
        pos = pos + d * pre
        at = pos + offset_right
        flat = math.hypot(float(d[0]), float(d[2]))
        placed.append(PlacedPiece(
            piece, float(at[0]), float(at[1]) + offset_up, float(at[2]),
            _yaw_deg(d, family.use_x_forward, family.rotate180),
            -math.degrees(math.atan2(float(d[1]), flat)) if family.pitch_along else 0.0,
        ))
        return pos + d * max(0.1, length + post)

    start = anchors[0].copy()
    direction = None
    for i in range(n):
        last_point = i == n - 1
        last_segment = i == n - 2
        if last_point:
            break  # the last anchor places nothing without point data
        to = anchors[i + 1]
        span = to - start
        reach = float(np.linalg.norm(span))        # once: it is ``_norm``'s own
        direction = span / reach if reach > 1e-9 else span
        remaining = reach + family.overshoot
        right = _right_of(direction)
        first_pass = True
        exhausted = False
        while not exhausted:
            pre, post = family.pre_padding, family.post_padding
            best: Optional[WallPiece] = None
            best_len = 0.0
            offset_right = np.zeros(3)
            offset_up = 0.0
            if i == 0 and first_pass and family.first is not None:
                best = family.first
                best_len = best.length
                pre, post = family.first_pre, family.first_post
                offset_right = right * family.first_offset_right
                offset_up = family.first_offset_up
            else:
                group = next((g for length, g in groups if length < remaining), None)
                if group is not None:
                    pick = group.pick(rng.random())
                    best = pick
                    best_len = pick.length
                    pre += pick.pre
                    post += pick.post
            if best is None and not (i == 0 and first_pass):
                # Nothing shorter than what is left: the vanilla loop only
                # gets here with paddings that eat the rest; stop the
                # segment rather than spin.
                exhausted_now = True
            else:
                exhausted_now = False
            if best_len + family.pre_padding <= 0:
                pre = 0.0
            if not family.pre_pad_first and first_pass:
                pre = 0.0
            start = place(best, start, direction, pre, post, best_len, offset_right, offset_up)
            remaining -= best_len + pre + post
            place_last = last_segment and family.last is not None
            need = smallest + (last_len if place_last else 0.0)
            if remaining < need or exhausted_now:
                exhausted = True
            if exhausted and place_last:
                lpre = family.last_pre
                start = place(family.last, start, direction, lpre, 0.0, last_len,
                              right * family.last_offset_right, family.last_offset_up)
                remaining -= last_len + lpre
            first_pass = False
    return _trim_past_end(placed, anchors, family)


def _trim_past_end(placed: list[PlacedPiece], anchors: list, family: WallFamily) -> list[PlacedPiece]:
    """Ours, not the generator's: the trailing pieces that reach more than
    ``BARRIER_END_TOLERANCE_M`` past the line's last point are dropped. The
    vanilla loop lays its last object (PoleFence_01's 3.3 m end panel) after
    the line is used up, so on a short line it sticks out past the end; our
    lines end at a road's edge or a gate, where it would stand in the way."""
    if not placed:
        return placed
    end = anchors[-1]
    d = _norm(anchors[-1] - anchors[-2])
    d_flat = np.array([d[0], 0.0, d[2]])
    norm = float(np.linalg.norm(d_flat))
    if norm < 1e-9:
        return placed
    d_flat /= norm
    while placed:
        p = placed[-1]
        yaw = math.radians(p.yaw + (90.0 if family.use_x_forward else 0.0)
                           - (180.0 if family.rotate180 else 0.0))
        tip = np.array([p.x + math.sin(yaw) * p.piece.length, 0.0, p.z + math.cos(yaw) * p.piece.length])
        if float(np.dot(tip - np.array([end[0], 0.0, end[2]]), d_flat)) <= BARRIER_END_TOLERANCE_M:
            break
        placed.pop()
    return placed


# ---------------------------------------------------------------------------
# From OSM lines to runs
# ---------------------------------------------------------------------------

def _local_line(coords, transformer):
    pts = [{"x": float(c[0]), "y": float(c[1])} for c in coords if len(c) >= 2]
    local = transformer.transform_points(pts) if pts else []
    return [(p["x"], p["z"]) for p in local]


def _push_off_roads(line, roads, stats):
    """A guard rail on or at a carriageway, moved out sideways to the
    road's edge + ``GUARD_RAIL_EDGE_M`` on the side it lies (owner Q3).
    Each vertex is moved on its own, against the nearest road within reach.
    Returns ``(line, metres moved at most)``."""
    from shapely.geometry import LineString, Point

    if not roads:
        return line, 0.0
    moved = 0.0
    out = []
    for x, z in line.coords:
        p = Point(x, z)
        best = None
        for road_line, half in roads:
            d = road_line.distance(p)
            if d < half + GUARD_RAIL_SNAP_M and (best is None or d - half < best[0] - best[2]):
                best = (d, road_line, half)
        if best is None or best[0] >= best[2] + GUARD_RAIL_EDGE_M:
            out.append((x, z))
            continue
        d, road_line, half = best
        s = road_line.project(p)
        foot = road_line.interpolate(s)
        a = road_line.interpolate(max(0.0, s - 0.5))
        b = road_line.interpolate(min(road_line.length, s + 0.5))
        tx, tz = b.x - a.x, b.y - a.y
        tn = math.hypot(tx, tz) or 1.0
        nx, nz = -tz / tn, tx / tn
        side = (x - foot.x) * nx + (z - foot.y) * nz
        if abs(side) < 1e-6:
            side = 1.0
        sign = 1.0 if side > 0 else -1.0
        target = half + GUARD_RAIL_EDGE_M
        nxp, nzp = foot.x + sign * nx * target, foot.y + sign * nz * target
        moved = max(moved, math.hypot(nxp - x, nzp - z))
        out.append((nxp, nzp))
    if moved > 0:
        stats["guard_rails_pushed"] += 1
    return LineString(out), moved


def _face_road(part, roads):
    """A guard rail's line turned so the nearest road lies on its left:
    the beam of a CrashBarrier piece hangs on its local +Z side, the left of
    the direction the generator lays along, and its posts on the right.
    #507: the #389 reading (-Z, road on the right) put every post toward the
    road; Workbench shots at road 61 on ESOK2, from the carriageway, show
    the posts in front of the beam, and a vanilla piece seen from the field
    shows them on the field side. ``part`` unchanged when no road is near."""
    from shapely.geometry import LineString, Point

    if not roads:
        return part
    mid = part.interpolate(0.5, normalized=True)
    road_line = min((r for r, _ in roads), key=lambda r: r.distance(mid))
    foot = road_line.interpolate(road_line.project(mid))
    s = part.project(mid)
    a = part.interpolate(max(0.0, s - 0.5))
    b = part.interpolate(min(part.length, s + 0.5))
    tx, tz = b.x - a.x, b.y - a.y
    rx, rz = foot.x - mid.x, foot.y - mid.y
    if rx * tz - rz * tx > 0:  # road on the right: lay the other way
        return LineString(list(part.coords)[::-1])
    return part


def _densify(coords: list[tuple[float, float]], step: float) -> list[tuple[float, float]]:
    """Extra vertices so no segment is longer than ``step``: the pieces are
    laid along straight 3D segments between ground heights, so a long
    segment over a hump would bury or float them."""
    out = [coords[0]]
    for (ax, az), (bx, bz) in zip(coords, coords[1:]):
        d = math.hypot(bx - ax, bz - az)
        k = max(1, int(math.ceil(d / step)))
        for j in range(1, k + 1):
            out.append((ax + (bx - ax) * j / k, az + (bz - az) * j / k))
    return out


def _empty_stats() -> dict:
    return {
        "ways": 0, "openings": 0, "runs": 0, "pieces": 0, "length_m": 0.0,
        "by_kind": {}, "guard_rails_pushed": 0, "max_push_m": 0.0,
        "cut_by_roads": 0, "cut_by_openings": 0, "dropped_short": 0,
        "outside": 0, "no_family": 0,
    }


def _lay_parts(parts, kind: str, family: WallFamily, osm_id, heights, road_lines, road_tree,
               salt: str, stats: dict, runs: list, pushed: float = 0.0, face_roads=None,
               seed_key=None) -> None:
    """Lay each line of ``parts`` as a run of ``family`` (#389): turned so
    a guard rail's beam faces its road, densified, set on the ground and
    laid as the vanilla wall generator lays it. ``face_roads``: the roads a
    rail faces, in place of the nearest of ``road_lines``."""
    for k, part in enumerate(parts):
        if part.is_empty or part.geom_type != "LineString":
            continue
        if part.length < max(BARRIER_MIN_RUN_M, family.groups[0].length):
            stats["dropped_short"] += 1
            continue
        if face_roads is not None:
            part = _face_road(part, face_roads)
        elif kind == "guard_rail" and road_tree is not None:
            part = _face_road(part, [road_lines[i] for i in road_tree.query(part.buffer(30.0))])
        flat = _densify(list(part.coords), BARRIER_DENSIFY_M)
        ys = heights.at([p[0] for p in flat], [p[1] for p in flat])
        if not np.all(np.isfinite(ys)):
            stats["outside"] += 1
            continue
        pts = [(x, float(y), z) for (x, z), y in zip(flat, ys)]
        o = np.asarray(pts[0])
        rel = [tuple(np.asarray(p) - o) for p in pts]
        seed = zlib.crc32(f"{salt}|{seed_key if seed_key is not None else osm_id}|{k}".encode("utf-8"))
        pieces = lay_wall(rel, family, seed)
        if not pieces:
            stats["dropped_short"] += 1
            continue
        # Origins on the ground, not on the chord between two points.
        gy = heights.at([o[0] + p.x for p in pieces], [o[2] + p.z for p in pieces])
        for p, y in zip(pieces, gy):
            if np.isfinite(y):
                p.y = float(y) - float(o[1])
        run = BarrierRun(osm_id, kind, family, pts, pieces, pushed)
        runs.append(run)
        stats["runs"] += 1
        stats["pieces"] += len(pieces)
        stats["length_m"] += run.length_m
        by = stats["by_kind"].setdefault(kind, {"runs": 0, "pieces": 0, "length_m": 0.0})
        by["runs"] += 1
        by["pieces"] += len(pieces)
        by["length_m"] = round(by["length_m"] + run.length_m, 1)


def plan_barriers(features, transformer, heights, bounds, roads=(), keep_out=(),
                  salt: str = "", extra=(), joined_keep_out=None, gates=()) -> dict:
    """Plan every barrier run.

    ``extra``: more lines to lay, already in terrain metres, as
    ``(LineString, kind, WallFamily, key)``: the fences round house plots
    (#466). They are cut and laid as the OSM ways are.

    ``roads``: ``(shapely LineString, half built width)`` per road as built,
    in terrain metres; every one opens a gap where it crosses. ``keep_out``:
    shapely geometries nothing stands on (buildings, water, rail beds, bridge
    decks), already grown by their margins. ``joined_keep_out``:
    ``shapely.union_all(list(keep_out))`` where the caller has it already
    (the whole map's keep-out is 8 s to join on a 16 km map, and the
    carriageway rails need the same one). ``gates``: the ground of the bar
    gates across the roads (#765), an opening each. ``heights``: ``TerrainHeights``.
    Returns ``{"runs": [BarrierRun], "stats": {...}}``.
    """
    import shapely
    from shapely.geometry import LineString, Point, box

    stats = _empty_stats()
    runs: list[BarrierRun] = []
    feats = (features or {}).get("features") or []
    width, depth = bounds
    terrain = box(BARRIER_TERRAIN_INSET_M, BARRIER_TERRAIN_INSET_M,
                  width - BARRIER_TERRAIN_INSET_M, depth - BARRIER_TERRAIN_INSET_M)

    openings = []
    for f in feats:
        g = f.get("geometry") or {}
        if (f.get("properties") or {}).get("type") == "opening" and g.get("type") == "Point":
            pts = _local_line([g.get("coordinates") or []], transformer)
            if pts:
                openings.append(Point(pts[0]).buffer(BARRIER_OPENING_HALF_M))
    stats["openings"] = len(openings)
    openings += gates
    opening_area = shapely.union_all(openings) if openings else None
    road_lines = [(line, float(half)) for line, half in roads if line is not None and not line.is_empty]
    road_area = shapely.union_all(
        [line.buffer(half + BARRIER_ROAD_CLEARANCE_M) for line, half in road_lines]
    ) if road_lines else None
    # A guard rail stands GUARD_RAIL_EDGE_M off the edge it was pushed to;
    # its own cut must leave that line whole. Joined when the first guard
    # rail asks: only a guard rail is cut by it, and a map with none mapped
    # joined every road of the map for nothing (8 s of a 16 km export).
    rail_road_area = None
    rail_roads_joined = not road_lines
    blocked = None
    if keep_out:
        blocked = joined_keep_out if joined_keep_out is not None else shapely.union_all(list(keep_out))
    road_tree = shapely.STRtree([line for line, _ in road_lines]) if road_lines else None
    # Every way asks each of these whether it reaches it. Unprepared, that
    # walked the whole map's joined outline per way (52 s of a 16 km export
    # on the keep-out alone); prepared, the answer is the same and indexed.
    # The prepared area is the one asked (``area.intersects(way)``): asked
    # the other way round its index is not used.
    for area in (road_area, opening_area, blocked):
        if area is not None:
            shapely.prepare(area)

    def ways():
        for f in feats:
            props = f.get("properties") or {}
            g = f.get("geometry") or {}
            kind = props.get("type")
            if kind == "opening" or g.get("type") != "LineString":
                continue
            stats["ways"] += 1
            family = family_for(props)
            if family is None:
                stats["no_family"] += 1
                continue
            coords = _local_line(g.get("coordinates") or [], transformer)
            if len(coords) < 2:
                continue
            yield LineString(coords), kind, family, props.get("osm_id")
        for line, kind, family, key in extra:
            if line is not None and not line.is_empty and family is not None:
                yield line, kind, family, key

    for line, kind, family, osm_id in ways():
        pushed = 0.0
        if kind == "guard_rail" and road_tree is not None:
            near = [road_lines[i] for i in road_tree.query(line.buffer(30.0))]
            line, pushed = _push_off_roads(line, near, stats)
            stats["max_push_m"] = max(stats["max_push_m"], round(pushed, 2))
        geom = line.intersection(terrain)
        if geom.is_empty:
            stats["outside"] += 1
            continue
        if kind == "guard_rail" and not rail_roads_joined:
            rail_roads_joined = True
            rail_road_area = shapely.union_all(
                [line.buffer(half + GUARD_RAIL_EDGE_M - 0.1) for line, half in road_lines])
            shapely.prepare(rail_road_area)
        cut = rail_road_area if kind == "guard_rail" else road_area
        if cut is not None and cut.intersects(geom):
            stats["cut_by_roads"] += 1
            geom = geom.difference(cut)
        if opening_area is not None and opening_area.intersects(geom):
            stats["cut_by_openings"] += 1
            geom = geom.difference(opening_area)
        if blocked is not None and blocked.intersects(geom):
            geom = geom.difference(blocked)
        parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        if geom.geom_type == "MultiLineString":
            geom = shapely.line_merge(geom)
            parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        _lay_parts(parts, kind, family, osm_id, heights, road_lines, road_tree,
                   salt, stats, runs, pushed)
    stats["length_m"] = round(stats["length_m"], 1)
    return {"runs": runs, "stats": stats}


# ---------------------------------------------------------------------------
# Guard rails along dual carriageways (#467)
# ---------------------------------------------------------------------------

@dataclass
class CarriagewayRoad:
    """A road as written for the carriageway rails: its centre line in
    terrain metres (in the direction of travel when one-way), half its built
    width, its OSM class and ``oneway``."""

    line: object
    half: float
    highway: str
    oneway: str = ""
    osm_id: Optional[int] = None


_ONEWAY_FORWARD = ("yes", "true", "1")


def is_carriageway_candidate(road: CarriagewayRoad) -> bool:
    """One way of a dual carriageway's class: a one-way trunk, primary or
    secondary, or any motorway (#467)."""
    from config.street_lights import CARRIAGEWAY_CLASSES

    if road.highway not in CARRIAGEWAY_CLASSES:
        return False
    return road.highway == "motorway" or road.oneway in _ONEWAY_FORWARD or road.oneway == "-1"


def _travel_line(road: CarriagewayRoad):
    from shapely.geometry import LineString

    if road.oneway == "-1":
        return LineString(list(road.line.coords)[::-1])
    return road.line


def _unit_tangent(line, s: float) -> tuple[float, float]:
    a = line.interpolate(max(0.0, s - 2.0))
    b = line.interpolate(min(line.length, s + 2.0))
    tx, tz = b.x - a.x, b.y - a.y
    n = math.hypot(tx, tz) or 1.0
    return tx / n, tz / n


def carriageway_stretches(roads: Sequence[CarriagewayRoad]) -> list[dict]:
    """Where each carriageway has its twin alongside: ``{"road", "line"
    (travel direction), "s0", "s1", "outer" (+1 left / -1 right of travel),
    "twins" (indices)}`` per stretch of at least CARRIAGEWAY_MIN_RUN_M."""
    import shapely
    from shapely.geometry import Point

    from config.street_lights import (
        CARRIAGEWAY_MIN_RUN_M, CARRIAGEWAY_STEP_M, CARRIAGEWAY_TWIN_ANGLE_DEG,
        CARRIAGEWAY_TWIN_MAX_M, CARRIAGEWAY_TWIN_MIN_M,
    )

    cands = [r for r in roads if r.line is not None and not r.line.is_empty and is_carriageway_candidate(r)]
    if len(cands) < 2:
        return []
    lines = [_travel_line(r) for r in cands]
    tree = shapely.STRtree(lines)
    cos_max = math.cos(math.radians(CARRIAGEWAY_TWIN_ANGLE_DEG))
    out = []
    for i, (road, line) in enumerate(zip(cands, lines)):
        length = line.length
        n = max(2, int(math.ceil(length / CARRIAGEWAY_STEP_M)) + 1)
        marks = []
        for k in range(n):
            s = length * k / (n - 1)
            p = line.interpolate(s)
            tx, tz = _unit_tangent(line, s)
            side = 0
            twin = None
            for j in tree.query(p.buffer(CARRIAGEWAY_TWIN_MAX_M)):
                if j == i:
                    continue
                other = lines[j]
                d = other.distance(p)
                if not (CARRIAGEWAY_TWIN_MIN_M <= d <= CARRIAGEWAY_TWIN_MAX_M):
                    continue
                so = other.project(p)
                if so <= 0.5 or so >= other.length - 0.5:
                    continue                            # past the twin's end: not alongside
                ox, oz = _unit_tangent(other, so)
                if -(tx * ox + tz * oz) < cos_max:      # not running the other way
                    continue
                foot = other.interpolate(so)
                cross = tx * (foot.y - p.y) - tz * (foot.x - p.x)
                if twin is None or d < twin[0]:
                    twin = (d, int(j), 1 if cross > 0 else -1)
            if twin is not None:
                side = twin[2]
            marks.append((s, side, twin[1] if twin else None))
        k = 0
        while k < len(marks):
            if marks[k][1] == 0:
                k += 1
                continue
            j = k
            while j + 1 < len(marks) and marks[j + 1][1] == marks[k][1]:
                j += 1
            s0, s1 = marks[k][0], marks[j][0]
            if s1 - s0 >= CARRIAGEWAY_MIN_RUN_M:
                twins = sorted({m[2] for m in marks[k:j + 1] if m[2] is not None})
                out.append({"road": road, "line": line, "s0": s0, "s1": s1,
                            "outer": -marks[k][1], "twins": [cands[t] for t in twins]})
            k = j + 1
    return out


def _offset_line(line, s0: float, s1: float, side: int, reach: float):
    """The line ``reach`` to the ``side`` (+1 left) of ``line`` between
    stations ``s0`` and ``s1``, sampled every 2.5 m."""
    from shapely.geometry import LineString

    n = max(2, int(math.ceil((s1 - s0) / 2.5)) + 1)
    pts = []
    for k in range(n):
        s = s0 + (s1 - s0) * k / (n - 1)
        tx, tz = _unit_tangent(line, s)
        p = line.interpolate(s)
        pts.append((p.x - tz * side * reach, p.y + tx * side * reach))
    return LineString(pts)


def plan_carriageway_rails(roads: Sequence[CarriagewayRoad], heights, bounds, all_roads=(),
                           keep_out=(), decks=(), osm_rails=(), salt: str = "",
                           joined_keep_out=None) -> dict:
    """Guard rails along the outer edges of every dual carriageway (#467),
    laid as the #389 guard rails are (CrashBarrier_01, GUARD_RAIL_EDGE_M
    outside the built edge). Gaps where another road meets or crosses it
    (a junction, a slip road), at bridge decks, and where OSM maps a guard
    rail already. No median rail: vanilla has none to copy.

    ``all_roads``: ``(LineString, half, highway)`` of every road as built.
    ``keep_out``: what no rail stands on (buildings, water, rail beds),
    grown by its margin. ``decks``: the bridge decks' footprints.
    ``osm_rails``: the lines of the guard rails already laid from OSM.
    ``joined_keep_out``: ``shapely.union_all(list(keep_out))`` where the
    caller has it already (``plan_barriers`` joins the same one).
    Returns ``{"runs": [BarrierRun], "stats": {...}}``."""
    import shapely
    from shapely.geometry import box

    from config.barriers import FAMILIES
    from config.street_lights import (
        CARRIAGEWAY_DECK_GAP_M, CARRIAGEWAY_JUNCTION_GAP_M, CARRIAGEWAY_MIN_RAIL_M,
        CARRIAGEWAY_OSM_RAIL_M, CARRIAGEWAY_RAIL_FAMILY,
    )

    stats = _empty_stats()
    stats.update({"carriageways": 0, "stretches": 0, "cut_by_junctions": 0,
                  "cut_by_decks": 0, "cut_by_osm_rails": 0})
    runs: list[BarrierRun] = []
    stretches = carriageway_stretches(roads)
    stats["stretches"] = len(stretches)
    stats["carriageways"] = len({id(st["road"]) for st in stretches})
    if not stretches:
        return {"runs": runs, "stats": stats}
    family = FAMILIES[CARRIAGEWAY_RAIL_FAMILY]
    width, depth = bounds
    terrain = box(BARRIER_TERRAIN_INSET_M, BARRIER_TERRAIN_INSET_M,
                  width - BARRIER_TERRAIN_INSET_M, depth - BARRIER_TERRAIN_INSET_M)
    others = [(r[0], float(r[1])) for r in all_roads if r[0] is not None and not r[0].is_empty]
    other_class = [r[2] if len(r) > 2 else "" for r in all_roads if r[0] is not None and not r[0].is_empty]
    other_tree = shapely.STRtree([line for line, _ in others]) if others else None
    blocked = None
    if keep_out:
        blocked = joined_keep_out if joined_keep_out is not None else shapely.union_all(list(keep_out))
    deck_area = shapely.union_all([d.buffer(CARRIAGEWAY_DECK_GAP_M) for d in decks]) if decks else None
    osm_area = shapely.union_all([r.buffer(CARRIAGEWAY_OSM_RAIL_M) for r in osm_rails]) if osm_rails else None
    for area in (blocked, deck_area, osm_area):      # asked per stretch, as in plan_barriers
        if area is not None:
            shapely.prepare(area)
    cos_par = math.cos(math.radians(30.0))
    for n_st, st in enumerate(stretches):
        road, line = st["road"], st["line"]
        reach = road.half + GUARD_RAIL_EDGE_M
        rail = _offset_line(line, st["s0"], st["s1"], st["outer"], reach)
        geom = rail.intersection(terrain)
        if geom.is_empty:
            stats["outside"] += 1
            continue
        # Junctions and slip roads: every other road near the rail cuts it,
        # but not the carriageway's own pieces nor its twins (they run
        # alongside: a piece of the same carriageway, or the other one).
        cuts = []
        if other_tree is not None:
            for j in other_tree.query(geom.buffer(CARRIAGEWAY_JUNCTION_GAP_M + 30.0)):
                oline, ohalf = others[j]
                if _runs_alongside(oline, other_class[j], line, geom, cos_par):
                    continue
                cuts.append(oline.buffer(ohalf + CARRIAGEWAY_JUNCTION_GAP_M))
        if cuts:
            cut = shapely.union_all(cuts)
            if geom.intersects(cut):
                stats["cut_by_junctions"] += 1
                geom = geom.difference(cut)
        if deck_area is not None and deck_area.intersects(geom):
            stats["cut_by_decks"] += 1
            geom = geom.difference(deck_area)
        if osm_area is not None and osm_area.intersects(geom):
            stats["cut_by_osm_rails"] += 1
            geom = geom.difference(osm_area)
        if blocked is not None and blocked.intersects(geom):
            geom = geom.difference(blocked)
        if geom.geom_type == "MultiLineString":
            geom = shapely.line_merge(geom)
        parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        short = [p for p in parts if p.length < CARRIAGEWAY_MIN_RAIL_M]
        stats["dropped_short"] += len(short)
        parts = [p for p in parts if p.length >= CARRIAGEWAY_MIN_RAIL_M]
        _lay_parts(parts, "carriageway_rail", family, road.osm_id, heights, others, other_tree,
                   salt, stats, runs, face_roads=[(road.line, road.half)],
                   seed_key=f"cw{road.osm_id}|{n_st}")
    stats["length_m"] = round(stats["length_m"], 1)
    return {"runs": runs, "stats": stats}


def _runs_alongside(other, highway: str, line, rail, cos_par: float) -> bool:
    """``other`` runs along the carriageway where it comes nearest the rail:
    a piece of the same carriageway or of its twin (a road of a dual
    carriageway's class, parallel there), not a road that meets or crosses
    it. A slip road (``*_link``) or any lesser road always meets it."""
    from shapely.ops import nearest_points

    from config.street_lights import CARRIAGEWAY_CLASSES

    if highway not in CARRIAGEWAY_CLASSES:
        return False
    p_other, p_rail = nearest_points(other, rail)
    ox, oz = _unit_tangent(other, other.project(p_other))
    tx, tz = _unit_tangent(line, line.project(p_rail))
    return abs(ox * tx + oz * tz) >= cos_par
