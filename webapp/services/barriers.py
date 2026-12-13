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
    up = np.array([0.0, 1.0, 0.0])
    placed: list[PlacedPiece] = []
    last_len = family.last.length if family.last is not None else 0.0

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
        direction = _norm(to - start)
        remaining = float(np.linalg.norm(to - start)) + family.overshoot
        right = np.cross(direction, up)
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
                group = family.group_under(remaining)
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
    """A guard rail's line turned so the nearest road lies on its right:
    the beam of a CrashBarrier piece hangs on its local -Z side, which is
    the right of the direction the generator lays along. ``part`` unchanged
    when no road is near."""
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
    if rx * tz - rz * tx < 0:  # road on the left: lay the other way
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


def plan_barriers(features, transformer, heights, bounds, roads=(), keep_out=(),
                  salt: str = "", extra=()) -> dict:
    """Plan every barrier run.

    ``extra``: more lines to lay, already in terrain metres, as
    ``(LineString, kind, WallFamily, key)``: the fences round house plots
    (#466). They are cut and laid as the OSM ways are.

    ``roads``: ``(shapely LineString, half built width)`` per road as built,
    in terrain metres; every one opens a gap where it crosses. ``keep_out``:
    shapely geometries nothing stands on (buildings, water, rail beds, bridge
    decks), already grown by their margins. ``heights``: ``TerrainHeights``.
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
    opening_area = shapely.union_all(openings) if openings else None
    road_lines = [(line, float(half)) for line, half in roads if line is not None and not line.is_empty]
    road_area = shapely.union_all(
        [line.buffer(half + BARRIER_ROAD_CLEARANCE_M) for line, half in road_lines]
    ) if road_lines else None
    # A guard rail stands GUARD_RAIL_EDGE_M off the edge it was pushed to;
    # its own cut must leave that line whole.
    rail_road_area = shapely.union_all(
        [line.buffer(half + GUARD_RAIL_EDGE_M - 0.1) for line, half in road_lines]
    ) if road_lines else None
    blocked = shapely.union_all(list(keep_out)) if keep_out else None
    road_tree = shapely.STRtree([line for line, _ in road_lines]) if road_lines else None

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
        cut = rail_road_area if kind == "guard_rail" else road_area
        if cut is not None and geom.intersects(cut):
            stats["cut_by_roads"] += 1
            geom = geom.difference(cut)
        if opening_area is not None and geom.intersects(opening_area):
            stats["cut_by_openings"] += 1
            geom = geom.difference(opening_area)
        if blocked is not None and geom.intersects(blocked):
            geom = geom.difference(blocked)
        parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        if geom.geom_type == "MultiLineString":
            geom = shapely.line_merge(geom)
            parts = [geom] if geom.geom_type == "LineString" else list(getattr(geom, "geoms", []))
        for k, part in enumerate(parts):
            if part.is_empty or part.geom_type != "LineString":
                continue
            if part.length < max(BARRIER_MIN_RUN_M, family.groups[0].length):
                stats["dropped_short"] += 1
                continue
            if kind == "guard_rail" and road_tree is not None:
                part = _face_road(part, [road_lines[i] for i in road_tree.query(part.buffer(30.0))])
            flat = _densify(list(part.coords), BARRIER_DENSIFY_M)
            ys = heights.at([p[0] for p in flat], [p[1] for p in flat])
            if not np.all(np.isfinite(ys)):
                stats["outside"] += 1
                continue
            pts = [(x, float(y), z) for (x, z), y in zip(flat, ys)]
            o = np.asarray(pts[0])
            rel = [tuple(np.asarray(p) - o) for p in pts]
            seed = zlib.crc32(f"{salt}|{osm_id}|{k}".encode("utf-8"))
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
    stats["length_m"] = round(stats["length_m"], 1)
    return {"runs": runs, "stats": stats}
