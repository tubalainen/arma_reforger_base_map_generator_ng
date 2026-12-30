"""Where two sheets of water meet in plan (#903).

A Lake Generator fills the ground inside its closed spline that lies below
it; a RiverEntity lays a ribbon along its spline. Each is its own
transparent sheet, and Enfusion draws them one over the other where they
overlap. Two things showed on the first map looked at from the ground:

- **Bare bed at a mouth.** A stream's water ends where the heightmap's
  raster says the lake's ring begins, the ring itself is that shoreline
  simplified to a few points, and the ribbon ends square. Between the two
  lay a straight-edged patch of carved bed under no water at all (28 of 82
  lakes on a 9 km map, about 500 m2 in all).
- **One sheet exactly on another.** A lake's ring lies 3 m outside its
  shore and a flat river area's ring a cell and a metre outside its own, so
  where the two bodies touch the rings overlapped over a strip: 80 to
  330 m2 of two sheets 4 to 16 mm apart in height.

This module holds the plan geometry that mends both, as pure functions on
shapely polygons in local metres: the lake's sheet reaches out to the end
of every stream that meets it, and no Lake Generator's ring lies over
another's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

from config.lakes import (
    LAKE_MOUTH_OVERLAP_M,
    LAKE_MOUTH_POINT_SPACING_M,
    LAKE_MOUTH_REACH_M,
    LAKE_MOUTH_SIDE_M,
    LAKE_MOUTH_STEP_M,
    LAKE_SHEET_MIN_NECK_M,
    LAKE_SHEET_MIN_PIECE_M2,
    LAKE_SHEET_SEAM_M,
)

# Samples of the drawn curve per ring edge, for the area a sheet covers.
_DRAWN_SAMPLES = 12
_DRAWN_TOLERANCE_M = 0.05


@dataclass(frozen=True)
class WaterEnd:
    """One end of a stretch of river water: where it is, which way the
    water leaves it (unit vector pointing away from the stretch), how wide
    it is there and how high its surface."""

    x: float
    z: float
    out_x: float
    out_z: float
    width_m: float
    y: float


def stretch_ends(stretches: Optional[Iterable]) -> list[WaterEnd]:
    """Both ends of every stretch (``RiverStretch``: ``points`` as
    (x, y, z), ``width_m`` and, where the width varies, ``widths``)."""
    ends: list[WaterEnd] = []
    for st in stretches or []:
        pts = getattr(st, "points", None) or []
        if len(pts) < 2:
            continue
        widths = getattr(st, "widths", None)
        if widths is None or len(widths) != len(pts):
            widths = [float(st.width_m)] * len(pts)
        for at, towards in ((0, 1), (len(pts) - 1, len(pts) - 2)):
            ax, ay, az = pts[at]
            bx, _by, bz = pts[towards]
            dx, dz = ax - bx, az - bz
            length = math.hypot(dx, dz)
            if length < 1e-6:
                continue
            ends.append(WaterEnd(
                float(ax), float(az), dx / length, dz / length,
                float(widths[at]), float(ay),
            ))
    return ends


def reach_river_ends(poly, water_y: float, ends: Iterable[WaterEnd]):
    """``poly`` (a lake's ring) with a tongue out to the end of every
    stream that meets this lake, and how many it took.

    An end meets the lake where it lies within ``LAKE_MOUTH_REACH_M`` of
    the ring and its water within ``LAKE_MOUTH_STEP_M`` of the lake's: a
    stream that comes in over a fall, or leaves below the bank, ends
    further off in height and keeps its own end. The tongue is as wide as
    the stream's water there plus ``LAKE_MOUTH_SIDE_M`` a side, and lies
    ``LAKE_MOUTH_OVERLAP_M`` over the ribbon's end, as a tributary's water
    lies over the river it joins (``RIVER_JOIN_OVERLAP_M``)."""
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points, unary_union

    tongues = []
    for end in ends:
        if abs(end.y - water_y) > LAKE_MOUTH_STEP_M:
            continue
        here = Point(end.x, end.z)
        gap = poly.distance(here)
        if gap > LAKE_MOUTH_REACH_M:
            continue
        back = (
            end.x - end.out_x * LAKE_MOUTH_OVERLAP_M,
            end.z - end.out_z * LAKE_MOUTH_OVERLAP_M,
        )
        line = [back, (end.x, end.z)]
        if gap > 1e-6:
            shore = nearest_points(here, poly)[1]
            # A metre past the ring's edge, so the two join over an area
            # and not along a line.
            ux, uz = (shore.x - end.x) / gap, (shore.y - end.z) / gap
            line.append((shore.x + ux, shore.y + uz))
        else:
            line.append((
                end.x + end.out_x * LAKE_MOUTH_OVERLAP_M,
                end.z + end.out_z * LAKE_MOUTH_OVERLAP_M,
            ))
        half = max(end.width_m, 0.0) / 2.0 + LAKE_MOUTH_SIDE_M
        # Points every LAKE_MOUTH_POINT_SPACING_M round the tongue: Enfusion
        # draws a curve through the ring's points, and through the four
        # corners alone it cuts the tongue's sides in by a third.
        tongues.append(
            LineString(line)
            .buffer(half, cap_style="flat", join_style="round", quad_segs=2)
            .segmentize(LAKE_MOUTH_POINT_SPACING_M)
        )
    if not tongues:
        return poly, 0
    joined = unary_union([poly] + tongues)
    if joined.geom_type != "Polygon":
        # A tongue that does not touch the ring after all: leave it out.
        parts = [g for g in getattr(joined, "geoms", []) if g.geom_type == "Polygon"]
        if not parts:
            return poly, 0
        joined = max(parts, key=lambda g: g.area)
    return _shell(joined), len(tongues)


def clear_of(poly, others: Iterable) -> tuple[list, float]:
    """``poly`` without what lies under the sheets in ``others``: its
    pieces of at least ``LAKE_SHEET_MIN_PIECE_M2`` (largest first) and the
    square metres taken away. Untouched, it comes back as it is."""
    from shapely.ops import unary_union

    near = [o for o in others if o is not None and not o.is_empty and o.intersects(poly)]
    if not near:
        return [poly], 0.0
    taken = unary_union(near)
    overlap = float(poly.intersection(taken).area)
    if overlap <= 0.0:
        return [poly], 0.0
    # LAKE_SHEET_SEAM_M of the strip stays, so the two sheets lap a little.
    left = poly.difference(taken.buffer(-LAKE_SHEET_SEAM_M))
    # A spike thinner than LAKE_SHEET_MIN_NECK_M (where the other ring cuts
    # this one at a shallow angle) goes with what was taken: Enfusion draws a
    # curve through the points, and at a needle's tip the curve crosses itself.
    half = LAKE_SHEET_MIN_NECK_M / 2.0
    left = left.buffer(-half, join_style="mitre").buffer(half, join_style="mitre")
    parts = [left] if left.geom_type == "Polygon" else [
        g for g in getattr(left, "geoms", []) if g.geom_type == "Polygon"
    ]
    parts = [_shell(g) for g in parts if g.area >= LAKE_SHEET_MIN_PIECE_M2]
    parts.sort(key=lambda g: -g.area)
    return parts, overlap


def _shell(poly):
    """The polygon without its holes: a closed spline cannot show one."""
    from shapely.geometry import Polygon

    return Polygon(poly.exterior) if len(poly.interiors) else poly


def ring_points(poly, y: float, max_points: int) -> list[dict]:
    """The polygon's outline as the ring writer's points (no closing
    point), all at ``y``. Every point is kept, those along a straight side
    too (a tongue's are there on purpose); only points within a decimetre
    of the one before are merged. An outline with more than ``max_points``
    is simplified, a little at a time, until it fits."""
    coords = _merged(list(poly.exterior.coords)[:-1])
    if len(coords) > max_points:
        for tol in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0):
            out = poly.simplify(tol, preserve_topology=True)
            if out.geom_type != "Polygon":
                continue
            coords = _merged(list(out.exterior.coords)[:-1])
            if len(coords) <= max_points:
                break
    return [{"x": float(cx), "y": float(y), "z": float(cz)} for cx, cz in coords]


def _merged(coords: list, within: float = 0.1) -> list:
    """``coords`` (a closed outline without its closing point) without
    the points that lie within ``within`` of the one kept before them."""
    kept: list = []
    for c in coords:
        if kept and math.hypot(c[0] - kept[-1][0], c[1] - kept[-1][1]) < within:
            continue
        kept.append(c)
    while len(kept) > 3 and math.hypot(kept[0][0] - kept[-1][0], kept[0][1] - kept[-1][1]) < within:
        kept.pop()
    return kept


def grade_ring(points: list[dict]) -> list[dict]:
    """A closed ring (no closing point) with points added on its long
    edges so that no edge is more than ``spline_spacing.MAX_SEGMENT_RATIO``
    times a neighbour: Enfusion draws a uniform Catmull-Rom curve through
    the points, and beside the short edges of a tongue or of a trimmed
    corner a long edge's curve swings wide of the ring, or crosses it. Every
    new point lies on the edge it splits. The seam is graded too: the ring
    is graded twice, the second time cut open half way round."""
    from services.spline_spacing import grade_spacing

    if len(points) < 3:
        return points
    first = points[0]
    once = grade_spacing(points + [first])[:-1]
    half = len(once) // 2
    turned = once[half:] + once[:half]
    twice = grade_spacing(turned + [turned[0]])[:-1]
    at = next(i for i, q in enumerate(twice) if q is first)
    return twice[at:] + twice[:at]


def drawn_polygon(points: list[dict]):
    """The area a ring's water covers as Enfusion draws it: inside the
    uniform Catmull-Rom curve through the points (``closed_spline``), which
    bulges up to a metre or two outside a sparse ring's chords. None where
    the curve gives no polygon."""
    from shapely.geometry import Polygon

    from services.closed_spline import drawn_curve

    ring = [(q["x"], q["z"]) for q in points]
    if len(ring) < 3:
        return None
    curve = drawn_curve(ring + [ring[0]], _DRAWN_SAMPLES)
    poly = Polygon(curve)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.geom_type != "Polygon":
        parts = [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
        if not parts:
            return None
        poly = max(parts, key=lambda g: g.area)
    if poly.is_empty:
        return None
    # A few centimetres' worth of points: what a later ring is cut to.
    return poly.simplify(_DRAWN_TOLERANCE_M, preserve_topology=True)
