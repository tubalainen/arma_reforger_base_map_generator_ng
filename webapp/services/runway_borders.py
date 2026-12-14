"""The worn grey edge band round the paved airfield (#462), as the base game draws it.

(RG_RunwayBorder_01 is the ragged concrete edge, not the white paint line; that
is RG_Runway_Line80_01, laid by services.runway_furniture.plan_edge_lines.)

Vanilla (census of Everon and Arland, config.runway_furniture) traces the
outline of the whole paved area with RG_RunwayBorder_01: centred on the
concrete edge, along a runway's sides and across its ends, breaking where a
taxiway leaves and following the taxiway's edge round the fillet, round the
aprons and the infields too. So the line here is the outline of the same
paved shape the concrete is painted from (services.airfield_paint.paved_shape),
built in terrain-local metres from the centre lines roads.layer wrote.

Pure: the project generator supplies the lines, the aprons and the bounds, and
writes the result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from config import runway_furniture as cfg
from services.airfield_paint import paved_shape


@dataclass
class BorderLine:
    points: list[tuple[float, float]]   # terrain-local (east, north) metres, open
    width: float                        # the line's Width, metres
    on_runway: bool                     # along a runway's sides or ends


def _polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]


def _on_map_edge(a, b, bounds, eps=1e-6) -> bool:
    w, d = bounds
    return ((abs(a[0]) < eps and abs(b[0]) < eps) or (abs(a[1]) < eps and abs(b[1]) < eps)
            or (abs(a[0] - w) < eps and abs(b[0] - w) < eps)
            or (abs(a[1] - d) < eps and abs(b[1] - d) < eps))


def _bracket_corners(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """A sharp inner vertex replaced by a point either side of it."""
    out = [points[0]]
    for i in range(1, len(points) - 1):
        (x0, z0), (x1, z1), (x2, z2) = points[i - 1], points[i], points[i + 1]
        l1 = math.hypot(x1 - x0, z1 - z0)
        l2 = math.hypot(x2 - x1, z2 - z1)
        if l1 <= 0 or l2 <= 0:
            continue
        u1 = ((x1 - x0) / l1, (z1 - z0) / l1)
        u2 = ((x2 - x1) / l2, (z2 - z1) / l2)
        turn = math.degrees(math.acos(max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))))
        b = min(cfg.RUNWAY_BORDER_CORNER_BRACKET_M, l1 / 3.0, l2 / 3.0)
        if turn > cfg.RUNWAY_BORDER_CORNER_DEG and b > 0.05:
            out.append((x1 - u1[0] * b, z1 - u1[1] * b))
            out.append((x1 + u2[0] * b, z1 + u2[1] * b))
        else:
            out.append(points[i])
    out.append(points[-1])
    return out


def _densify(points, step: float) -> list[tuple[float, float]]:
    """Points added along every segment longer than ``step`` so no gap
    exceeds it, as dense as Everon's line (a point every ~34 m)."""
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        n = int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
        for k in range(1, n):
            t = k / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        out.append(b)
    return out


def _length(points) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _chunks(points, max_points: int):
    """Pieces of at most ``max_points`` points that share their end points."""
    if len(points) <= max_points:
        return [points]
    out, start = [], 0
    while start < len(points) - 1:
        end = min(start + max_points - 1, len(points) - 1)
        out.append(points[start:end + 1])
        start = end
    return out


def _ring_runs(ring, runway_edges, bounds):
    """The ring's segments in runs of one kind: ``(points, kind)`` with kind
    "runway", "other", or "edge" (on the map's edge, left out)."""
    pts = [(float(x), float(z)) for x, z in ring.coords]
    if len(pts) < 3:
        return []
    if pts[0] != pts[-1]:
        pts.append(pts[0])

    def kind(a, b):
        if _on_map_edge(a, b, bounds):
            return "edge"
        if runway_edges is not None:
            from shapely.geometry import Point
            mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
            tol = cfg.RUNWAY_BORDER_ON_RUNWAY_M
            if all(runway_edges.distance(Point(p)) <= tol for p in (a, mid, b)):
                return "runway"
        return "other"

    segs = [(pts[i], pts[i + 1], kind(pts[i], pts[i + 1])) for i in range(len(pts) - 1)]
    kinds = [k for _, _, k in segs]
    if len(set(kinds)) == 1:
        # One loop of one kind: begin and end in the middle of its longest
        # side, stopping just short of the start.
        if kinds[0] == "edge":
            return []
        i = max(range(len(segs)), key=lambda j: math.dist(segs[j][0], segs[j][1]))
        a, b, _ = segs[i]
        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        loop = [mid] + [s[1] for s in segs[i:]] + [s[1] for s in segs[:i]]
        # loop now ends on segs[i][0]; close it to just short of mid.
        gap = cfg.RUNWAY_BORDER_LOOP_GAP_M
        half = math.dist(a, mid)
        t = max(0.0, (half - gap) / half) if half > 0 else 0.0
        loop.append((a[0] + (mid[0] - a[0]) * t, a[1] + (mid[1] - a[1]) * t))
        return [(loop, kinds[0])]
    # Begin at a change of kind, so no run is split by where the ring starts.
    start = next(i for i in range(len(segs)) if segs[i][2] != segs[i - 1][2])
    segs = segs[start:] + segs[:start]
    runs = []
    for a, b, k in segs:
        if runs and runs[-1][1] == k:
            runs[-1][0].append(b)
        else:
            runs.append(([a, b], k))
    return runs


def _shapes(lines):
    shapes = [(LineString(p), float(w), bool(r)) for p, w, r in lines if len(p) >= 2]
    return [s for s in shapes if s[0].length > 0]


def paved_area(lines, aprons, bounds):
    """The paved airfield (``lines`` and ``aprons`` as for
    ``plan_runway_borders``) inside the terrain ``bounds``, or None. The edge
    band follows its outline; ``paved_mask.png`` is it rasterised (#462)."""
    paved = paved_shape(_shapes(lines), aprons, unit_m=1.0)
    if paved is None or paved.is_empty:
        return None
    paved = paved.intersection(box(0.0, 0.0, float(bounds[0]), float(bounds[1])))
    return None if paved.is_empty else paved


def plan_runway_borders(lines, aprons, bounds, max_points: int = 200) -> tuple[list[BorderLine], dict]:
    """The edge band of the airfield paved from ``lines`` (each
    ``(centre line [(x, z), ...], built width, is runway)``, terrain-local
    metres) and ``aprons`` (shapely polygons, same plane), clipped to the
    terrain ``bounds`` (width, depth). A stretch of outline on the map's
    edge gets no line: the airfield goes on past it."""
    stats: dict[str, int] = {}
    shapes = _shapes(lines)
    paved = paved_area(lines, aprons, bounds)
    if paved is None:
        return [], stats
    paved = paved.simplify(cfg.RUNWAY_BORDER_SIMPLIFY_M, preserve_topology=True)
    rects = [line.buffer(w / 2.0, cap_style="flat", join_style="mitre").exterior
             for line, w, runway in shapes if runway and w > 0]
    from shapely.ops import unary_union
    runway_edges = unary_union(rects) if rects else None

    out: list[BorderLine] = []
    for poly in _polygons(paved):
        for ring in [poly.exterior, *poly.interiors]:
            for points, kind in _ring_runs(ring, runway_edges, bounds):
                if kind == "edge":
                    stats["map_edge_runs"] = stats.get("map_edge_runs", 0) + 1
                    continue
                points = _densify(_bracket_corners(points), cfg.RUNWAY_BORDER_MAX_SEGMENT_M)
                if _length(points) < cfg.RUNWAY_BORDER_MIN_LENGTH_M:
                    stats["short"] = stats.get("short", 0) + 1
                    continue
                on_runway = kind == "runway"
                width = (cfg.RUNWAY_BORDER_RUNWAY_WIDTH_M if on_runway
                         else cfg.RUNWAY_BORDER_TAXIWAY_WIDTH_M)
                for piece in _chunks(points, max_points):
                    out.append(BorderLine(piece, width, on_runway))
                    key = "runway_lines" if on_runway else "other_lines"
                    stats[key] = stats.get(key, 0) + 1
                    stats["length_m"] = stats.get("length_m", 0) + round(_length(piece))
    return out, stats
