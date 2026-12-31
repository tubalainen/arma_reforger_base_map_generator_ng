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

What a sheet covers is the polygon of its ring's points (``sheet_polygon``).
The spline is drawn as a curve through those points, but the Lake Generator
lays its water inside the straight lines between them: on a 14.6 m edge
whose curve swings 0.9 m out, the water ended on the straight line to within
a decimetre (Workbench, 2026-12-30). So rings are cut to each other's
polygons, and the added points (a tongue's, the graded ones) all lie on the
outline they were added to.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import logging
from typing import Iterable, NamedTuple, Optional

import numpy as np

from config.lakes import (
    LAKE_MOUTH_OVERLAP_M,
    LAKE_MOUTH_POINT_SPACING_M,
    LAKE_MOUTH_REACH_M,
    LAKE_MOUTH_SIDE_M,
    LAKE_MOUTH_STEP_M,
    LAKE_RING_FIT_TRIES,
    LAKE_RING_LOOSER_RATIOS,
    LAKE_RING_MIN_OWN_POINTS,
    LAKE_RING_MIN_OWN_SHARE,
    LAKE_RING_SPIKE_MAX_M2,
    LAKE_RING_THIN_WATER_WEIGHT,
    LAKE_SHEET_MIN_NECK_M,
    LAKE_SHEET_MIN_PIECE_M2,
    LAKE_SHEET_SEAM_M,
)

logger = logging.getLogger(__name__)

# ``ring_points`` with this many allowed keeps every point of the outline.
_EVERY_POINT = 1_000_000


class Sheets:
    """The sheets of water written so far, found by where they lie: a map
    of lakeland has thousands, and each new ring asks which of them it
    touches. A list that answers ``near`` from the sheets' bounding boxes."""

    def __init__(self) -> None:
        self._polys: list = []
        self._bounds = np.empty((64, 4), dtype=np.float64)

    def __len__(self) -> int:
        return len(self._polys)

    def __iter__(self):
        return iter(self._polys)

    def append(self, poly) -> None:
        count = len(self._polys)
        if count == len(self._bounds):
            self._bounds = np.concatenate([self._bounds, np.empty_like(self._bounds)])
        self._bounds[count] = poly.bounds
        self._polys.append(poly)

    def near(self, geom, pad: float = 0.0) -> list:
        """The sheets whose bounding box meets ``geom``'s, ``pad`` wider."""
        count = len(self._polys)
        if not count:
            return []
        x0, z0, x1, z1 = geom.bounds
        b = self._bounds[:count]
        hit = (b[:, 0] <= x1 + pad) & (b[:, 2] >= x0 - pad) & (b[:, 1] <= z1 + pad) & (b[:, 3] >= z0 - pad)
        return [self._polys[i] for i in np.flatnonzero(hit)]


def _near(others, geom) -> list:
    """``others`` (a ``Sheets`` or a plain list) that may meet ``geom``."""
    if isinstance(others, Sheets):
        return others.near(geom)
    return [o for o in others if o is not None]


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


def _meeting(poly, water_y: float, ends: Iterable[WaterEnd], reach: float):
    """``(end, its distance from the ring)`` for every end that meets the
    lake ``poly``: within ``reach`` of the ring, its water within
    ``LAKE_MOUTH_STEP_M`` of the lake's. An end far off costs no geometry."""
    from shapely.geometry import Point

    x0, z0, x1, z1 = poly.bounds
    x0, z0, x1, z1 = x0 - reach, z0 - reach, x1 + reach, z1 + reach
    for end in ends:
        if abs(end.y - water_y) > LAKE_MOUTH_STEP_M:
            continue
        if not (x0 <= end.x <= x1 and z0 <= end.z <= z1):
            continue
        gap = poly.distance(Point(end.x, end.z))
        if gap > reach:
            continue
        yield end, gap


def meeting_ends(
    poly, water_y: float, ends: Iterable[WaterEnd], reach: float = LAKE_MOUTH_REACH_M,
) -> list[WaterEnd]:
    """The ends in ``ends`` that meet the lake ``poly`` (``_meeting``)."""
    return [end for end, _gap in _meeting(poly, water_y, ends, reach)]


def reach_river_ends(
    poly, water_y: float, ends: Iterable[WaterEnd], reach: float = LAKE_MOUTH_REACH_M,
):
    """``poly`` (a lake's ring) with a tongue out to the end of every
    stream that meets this lake, and how many it took.

    An end meets the lake where it lies within ``reach``
    (``LAKE_MOUTH_REACH_M``) of the ring and its water within
    ``LAKE_MOUTH_STEP_M`` of the lake's: a stream that comes in over a
    fall, or leaves below the bank, ends further off in height and keeps
    its own end. The tongue is as wide as the stream's water there plus
    ``LAKE_MOUTH_SIDE_M`` a side, and lies ``LAKE_MOUTH_OVERLAP_M`` over
    the ribbon's end, as a tributary's water lies over the river it joins
    (``RIVER_JOIN_OVERLAP_M``)."""
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points, unary_union

    tongues = []
    for end, gap in _meeting(poly, water_y, ends, reach):
        here = Point(end.x, end.z)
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
        # Points every LAKE_MOUTH_POINT_SPACING_M round the tongue: the
        # spline is drawn as a curve through the ring's points, and through
        # the four corners alone that curve crosses the ring.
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
    square metres taken away. Untouched, it comes back as it is.

    A sheet that lies wholly inside the ring stays under it: a closed
    spline has no hole to leave for it."""
    from shapely.ops import unary_union

    near = [o for o in _near(others, poly) if not o.is_empty and o.intersects(poly)]
    if not near:
        return [poly], 0.0
    taken = unary_union(near)
    if float(poly.intersection(taken).area) <= 0.0:
        return [poly], 0.0
    # LAKE_SHEET_SEAM_M of the strip stays, so the two sheets lap a little.
    left = poly.difference(taken.buffer(-LAKE_SHEET_SEAM_M))
    # A spike thinner than LAKE_SHEET_MIN_NECK_M (where the other ring cuts
    # this one at a shallow angle) goes with what was taken: a strip of water
    # that thin is a line on the bed, and the curve the spline is drawn as
    # crosses itself at a needle's tip.
    half = LAKE_SHEET_MIN_NECK_M / 2.0
    left = left.buffer(-half, join_style="mitre").buffer(half, join_style="mitre")
    parts = [left] if left.geom_type == "Polygon" else [
        g for g in getattr(left, "geoms", []) if g.geom_type == "Polygon"
    ]
    parts = [_shell(g) for g in parts if g.area >= LAKE_SHEET_MIN_PIECE_M2]
    parts.sort(key=lambda g: -g.area)
    removed = float(poly.area - sum(g.area for g in parts))
    if len(parts) == 1 and removed < 0.01:
        return [poly], 0.0
    return parts, max(removed, 0.0)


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


def grade_ring(points: list[dict], max_ratio: Optional[float] = None) -> list[dict]:
    """A closed ring (no closing point) with points added on its long
    edges so that no edge is more than ``max_ratio`` times a neighbour
    (``spline_spacing.MAX_SEGMENT_RATIO`` when not given): Enfusion draws a
    uniform Catmull-Rom curve through the points, and beside the short
    edges of a tongue or of a trimmed corner a long edge's curve swings
    wide of the ring, or crosses it. Every new point lies on the edge it
    splits. The seam is graded too: the ring is graded twice, the second
    time cut open half way round."""
    from services.spline_spacing import MAX_SEGMENT_RATIO, grade_spacing

    if len(points) < 3:
        return points
    ratio = MAX_SEGMENT_RATIO if max_ratio is None else max_ratio
    first = points[0]
    once = grade_spacing(points + [first], ratio)[:-1]
    half = len(once) // 2
    turned = once[half:] + once[:half]
    twice = grade_spacing(turned + [turned[0]], ratio)[:-1]
    at = next(i for i, q in enumerate(twice) if q is first)
    return twice[at:] + twice[:at]


def sheet_polygon(points: list[dict]):
    """The area a ring's water covers: the Lake Generator lays its water
    inside the straight lines between the ring's points. (The spline itself
    is drawn as a curve through them, and the water does not follow it:
    measured in Workbench on a 14.6 m edge whose curve swings 0.9 m out,
    where the water ended on the straight line to within a decimetre.)
    None where the points give no polygon."""
    from shapely.geometry import Polygon

    ring = [(q["x"], q["z"]) for q in points]
    if len(ring) < 3:
        return None
    poly = Polygon(ring)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.geom_type != "Polygon":
        parts = [g for g in getattr(poly, "geoms", []) if g.geom_type == "Polygon"]
        if not parts:
            return None
        poly = max(parts, key=lambda g: g.area)
    return None if poly.is_empty else poly


def _xz(points: list[dict]) -> list[tuple]:
    return [(q["x"], q["z"]) for q in points]


def simple_ring(points: list[dict], max_pts: int, name: str = "") -> list[dict]:
    """``points`` (a lake's ring, no closing point) such that the curve
    the spline is drawn as does not cross itself, as no forest's does
    (#555). A ring whose curve is simple comes back as it is. The water is
    laid inside the ring's straight lines either way (``sheet_polygon``),
    and points added on them leave it where it was.

    Otherwise the ring is graded and then untangled with
    ``LAKE_RING_SPIKE_MAX_M2``: points are added on its edges, so the water
    keeps its outline (12 of 82 rings on one map crossed themselves; all 12
    come out with no area changed, and two of them only when graded first).
    Should that leave a crossing, the ring is repaired as a forest's is, by
    dropping the zig-zag: a sliver of water less, and no crossing."""
    from services.closed_spline import ring_crossings, untangle_closed_ring

    if len(points) < 4 or not ring_crossings(_xz(points)):
        return points
    out = grade_ring(points)
    if ring_crossings(_xz(out)):
        out = untangle_closed_ring(
            out, max_pts, name=name, spike_max_area_m2=LAKE_RING_SPIKE_MAX_M2,
        )
    if ring_crossings(_xz(out)):
        out = untangle_closed_ring(points, max_pts, name=name)
    return out


def thinned(poly, max_points: int):
    """``poly`` with at most ``max_points`` points in its outline; as it
    is when it has no more. The point that goes is each time the one the
    lake loses least by, as long as the outline stays a valid polygon: the
    one whose triangle with its two neighbours is smallest (Visvalingam),
    a triangle of water counted ``LAKE_RING_THIN_WATER_WEIGHT`` times one
    of bank. Without a hollow corner the ring lies further out over the
    bank, where it fills nothing that is not below the water; without an
    outward one a strip of the lake's own bed lies bare. Where that does
    not get there, the outline is simplified by growing tolerances."""
    from shapely.geometry import Polygon

    coords = [tuple(c[:2]) for c in poly.exterior.coords[:-1]]
    if len(coords) <= max_points:
        return poly
    turn = 1.0 if poly.exterior.is_ccw else -1.0
    stuck: set = set()
    while len(coords) > max(max_points, 3):
        xy = np.asarray(coords, dtype=np.float64)
        before, after = np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0)
        cross = (
            (xy[:, 0] - before[:, 0]) * (after[:, 1] - before[:, 1])
            - (after[:, 0] - before[:, 0]) * (xy[:, 1] - before[:, 1])
        )
        # An outward corner (the outline turns the polygon's own way at
        # it): the triangle is water, and goes with the point.
        cost = 0.5 * np.abs(cross) * np.where(cross * turn > 0.0, LAKE_RING_THIN_WATER_WEIGHT, 1.0)
        for k in np.argsort(cost, kind="stable"):
            if coords[k] in stuck:
                continue
            left = coords[:k] + coords[k + 1:]
            if Polygon(left).is_valid:
                coords = left
                break
            stuck.add(coords[k])
        else:
            break
    if len(coords) <= max_points:
        return Polygon(coords)
    tol = 0.1
    while tol <= 1024.0:
        out = poly.simplify(tol, preserve_topology=True)
        if (
            out.geom_type == "Polygon" and not out.is_empty
            and 3 <= len(out.exterior.coords) - 1 <= max_points
        ):
            return _shell(out)
        tol *= 1.5
    return Polygon(coords)


def capped_ring(points: list[dict], cap: int) -> list[dict]:
    """``points`` (a ring, no closing point) as at most ``cap`` points: as
    they are when they fit, else the ring simplified until it does. The
    last net under every Lake Generator's ring (#906): one point too many
    and the lake has no water."""
    if len(points) <= cap:
        return points
    y = points[0]["y"]
    poly = sheet_polygon(points)
    if poly is not None:
        out = ring_points(thinned(poly, cap), y, cap)
        if 3 <= len(out) <= cap:
            return out
    return points[:: math.ceil(len(points) / max(cap, 3))]


class WrittenRing(NamedTuple):
    """What ``written_ring`` settles on."""

    points: list          # the ring's points, no closing point
    mouths: int           # stream ends the ring reaches out to
    polygon: object       # the polygon the ring was made from
    fitted: bool = False  # written in fewer points to fit the Lake Generator
    mouths_left_out: int = 0


def written_ring(
    part, water_y: float, ends: Iterable[WaterEnd], others: Iterable, cap: int,
    untouched: Optional[list[dict]] = None, name: str = "",
) -> WrittenRing:
    """The ring one Lake Generator is written with, for ``part`` of a
    lake's water: with its tongues out to the streams that meet it
    (``reach_river_ends``), clear of the sheets in ``others``, graded and
    with a curve that does not cross itself (``simple_ring``), and of at
    most ``cap`` points all told (#906).

    ``untouched`` is the lake's ring as it was simplified before, written
    as it is where no stream and no other sheet touches ``part``.

    A ring that comes out over the cap is written, of these, as the first
    kind that fits:

    1. with the same water exactly, in fewer points: the points along a
       tongue's straight sides left out, the ring graded less closely
       (``LAKE_RING_LOOSER_RATIOS``) or not at all. Of those that fit,
       the first whose drawn curve does not cross itself, else the one
       with the fewest crossings (the water lies inside the straight
       lines either way; the grading and the untangling are for the
       curve);
    2. with points of the lake's own outline given up, those it loses
       least by first (``thinned``), down to ``LAKE_RING_MIN_OWN_SHARE``
       of them (the streams that met the lake still get their tongues,
       however far the thinned shore has moved);
    3. with fewer tongues, the widest streams keeping theirs;
    4. as the lake's ring alone, as it was written before #903.

    A curve that crosses itself is a flaw in the spline as drawn, a shore
    moved or a tongue left out is bare bed or water over a bank, and a
    ring over the cap is a lake with no water."""
    from services.closed_spline import ring_crossings, untangle_closed_ring

    meet = meeting_ends(part, water_y, ends)

    def grown_from(base, kept):
        grown, mouths = reach_river_ends(base, water_y, kept, reach=math.inf)
        if mouths:
            # The tongue is this water's; it gives way to a ring already
            # written as the ring itself does.
            again, _ = clear_of(grown, others)
            grown = again[0] if again else base
        return grown, mouths

    def corners(poly):
        out = poly.simplify(0.01, preserve_topology=True)
        return out if out.geom_type == "Polygon" and not out.is_empty else poly

    grown, mouths = grown_from(part, meet)
    as_it_was = untouched is not None and grown is part
    plain = untouched if as_it_was else ring_points(grown, water_y, _EVERY_POINT)
    if len(plain) < 3:
        return WrittenRing(plain, mouths, grown)
    pts = plain if as_it_was else grade_ring(plain)
    if len(pts) <= cap:
        # Room to untangle with added points alone; the cap is read below.
        pts = simple_ring(pts, 4 * cap, name=name)
        if len(pts) <= cap:
            return WrittenRing(pts, mouths, grown)
    full = len(pts)

    tried: list[tuple] = []  # (crossings left, points, mouths, polygon, what was given up)

    def attempt(points, count, poly, what) -> Optional[int]:
        """Untangle ``points`` within the cap and note the outcome: the
        crossings its curve is left with, None for a ring over the cap."""
        if not 3 <= len(points) <= cap:
            return None
        out = untangle_closed_ring(
            points, cap, name=name,
            spike_max_area_m2=LAKE_RING_SPIKE_MAX_M2, quiet=True,
        )
        if not 3 <= len(out) <= cap:
            return None
        left = len(ring_crossings([(p["x"], p["z"]) for p in out]))
        tried.append((left, out, count, poly, what))
        return left

    def written():
        left, out, count, poly, what = min(tried, key=lambda t: t[0])
        log = logger.warning if (left or count < mouths) else logger.info
        log(
            f"{name}: lake ring of {full} points written with {len(out)} to "
            f"fit the Lake Generator's limit, without {what} (#906)"
            + (f"; {mouths - count} of {mouths} stream mouth(s) left out" if count < mouths else "")
            + (f"; its drawn curve crosses itself in {left} place(s)" if left else "")
        )
        return WrittenRing(out, count, poly, True, max(mouths - count, 0))

    smallest = [0]  # points of the leanest ring last tried, over the cap or not

    def kinds(poly, count, less=""):
        """The rings that hold ``poly``'s water in fewer points, noted in
        ``tried``; True as soon as one fits with a simple curve."""
        cornered = ring_points(corners(poly), water_y, _EVERY_POINT)
        smallest[0] = len(cornered)
        if len(cornered) > cap:
            return False
        ways = [(grade_ring(cornered), "the points along its tongues")]
        ways += [
            (grade_ring(cornered, ratio), "the points along its tongues and some of its graded points")
            for ratio in LAKE_RING_LOOSER_RATIOS
        ]
        ways += [
            (ring_points(poly, water_y, _EVERY_POINT), "its graded points"),
            (cornered, "its graded points and the points along its tongues"),
        ]
        for points, what in ways:
            if attempt(points, count, poly, what + less) == 0:
                return True
        return False

    if kinds(grown, mouths) or tried:
        return written()

    own = len(part.exterior.coords) - 1
    least = max(LAKE_RING_MIN_OWN_POINTS, int(math.ceil(own * LAKE_RING_MIN_OWN_SHARE)))
    base, count = part, own
    for _ in range(LAKE_RING_FIT_TRIES):
        # As many points fewer as the leanest ring was over, and two more:
        # the tongues stand a little differently on a thinned shore.
        budget = count - max(smallest[0] - cap, 0) - 2
        if budget < least:
            break
        base = thinned(part, budget)
        if len(base.exterior.coords) - 1 >= count:
            break
        count = len(base.exterior.coords) - 1
        thin, thin_mouths = grown_from(base, meet)
        if kinds(thin, thin_mouths, f" and {own - count} of its outline's {own} points") or tried:
            return written()
    else:
        base = thinned(part, least)

    # Fewer tongues, on the outline thinned as far as it goes: the widest
    # streams keep theirs, as many as fit (found by halving).
    widest = sorted(meet, key=lambda e: -e.width_m)
    low, high, best = 1, len(widest) - 1, None
    while low <= high:
        keep = (low + high) // 2
        fewer, fewer_mouths = grown_from(base, widest[:keep])
        points = ring_points(corners(fewer), water_y, _EVERY_POINT)
        if 3 <= len(points) <= cap:
            best = (points, fewer_mouths, fewer, keep)
            low = keep + 1
        else:
            high = keep - 1
    if best is not None:
        points, fewer_mouths, fewer, keep = best
        attempt(grade_ring(points), fewer_mouths, fewer, f"{len(widest) - keep} of its {len(widest)} tongues")
        if not tried or tried[-1][0]:
            attempt(
                points, fewer_mouths, fewer,
                f"its graded points and {len(widest) - keep} of its {len(widest)} tongues",
            )
        if tried:
            return written()

    # The lake itself before its mouths: the ring without a tongue is the
    # water as it was written before #903, bare bed at a stream's end and
    # all, and that is less to lose than the lake.
    bare = untouched if untouched is not None else ring_points(part, water_y, _EVERY_POINT)
    if attempt(capped_ring(bare, cap), 0, part, "its tongues") is not None:
        return written()
    logger.warning(
        f"{name}: lake ring of {full} points simplified to the "
        f"Lake Generator's {cap} (#906)"
    )
    return WrittenRing(capped_ring(bare, cap), 0, part, True, mouths)
