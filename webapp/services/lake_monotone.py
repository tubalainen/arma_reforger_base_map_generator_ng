"""A lake's ring as pieces the Lake Generator lays exactly (#905).

Measured in Workbench 1.9.0.42 (2026-12-31, 65 test rings and one real
lake; contract 11.92): a Lake Generator lays exactly the water of its ring
only when each of the ring's two sides, from its westmost point to its
eastmost, runs **strictly one way in x**, x being the entity's own axis.

- **Two neighbouring points with the same written x lose water.** A square
  along the axes got none at all; one north-south edge cost a seven-point
  ring a sixth of its water. A millimetre between the two cures it.
- **A ring that turns back in x gets a hollow filled, or does not**, by how
  many points it has, and nothing short of the generator's own
  triangulation tells which. On a real lake that was 100 m2 of water over
  the tip of a headland.
- The same ring cut along diagonals between its own points into pieces that
  each run one way in x, one spline and one Lake Generator a piece, got
  exactly its water, with no seam to be seen in a still picture.

So a ring is written as such pieces. Everything here is done in the
coordinates the layer is written in: whole millimetres from one origin,
which every piece of the lake shares. A point two pieces have in common is
then the same text in both, and what is strict here is strict as written.

No water is added and none is dropped: the cuts run between the ring's
own points, the pieces' union is the ring's polygon, and two pieces meet
along a whole edge of each. Points are then added along the cuts, the same
ones in both pieces a cut parts (``grade_pieces``), and a piece may start
at another of its points than the ring did (``simple_pieces``): both for
the curve Workbench draws the spline as, neither moves any water.
"""
from __future__ import annotations

import logging
import math
from typing import NamedTuple

from config.lakes import (
    LAKE_RING_CUT_MIN_DX_M,
    LAKE_RING_MAX_POINTS,
    LAKE_RING_PART_MAX_M,
    LAKE_RING_PART_STEP_M,
)
from services.spline_spacing import MAX_SEGMENT_RATIO

logger = logging.getLogger(__name__)

_MM = 1000.0
# A ring is cut once per turn; one of 124 points cannot need more.
_MAX_CUTS = 400
# Bound on the points grading adds to one lake's pieces.
_MAX_GRADE_POINTS = 1500
# An edge shorter than this is not graded from (spline_spacing's rule).
_MIN_EDGE_MM = 50.0
# How many times the edges of a piece whose drawn curve crosses itself are
# halved before it is written as it is.
_MAX_UNTANGLE_ROUNDS = 6

Point = tuple[int, int]  # (x, z) in whole millimetres from the lake's origin


class Pieces(NamedTuple):
    """What ``monotone_pieces`` makes of one ring."""

    origin: dict        # the coords every piece's entity is written at
    rings: list         # each a ring of point dicts, no closing point
    parted: int         # points moved in x to part neighbours that shared one
    turning: int        # pieces that still turn back in x (0 unless no cut was found)


def _sign(v: int) -> int:
    return (v > 0) - (v < 0)


def _valid(pts: list[Point]) -> bool:
    from shapely.geometry import Polygon

    return len(pts) >= 3 and Polygon(pts).is_valid


def one_way(xs: list) -> bool:
    """Whether a ring with these x (in ring order, no closing point) runs
    strictly one way in x on each of its two sides: from its lowest x to
    its highest along either side, x never stands still and never goes
    back. Two points on the lowest x, or on the highest, are a side that
    stands still or a second end, and fail."""
    n = len(xs)
    if n < 3:
        return False
    lo = min(range(n), key=lambda k: xs[k])
    hi = max(range(n), key=lambda k: xs[k])
    for step in (1, -1):
        k = lo
        while k != hi:
            m = (k + step) % n
            if xs[m] <= xs[k]:
                return False
            k = m
    return True


def part_equal_x(pts: list[Point], step: int, most: int) -> tuple[list[Point], int]:
    """``pts`` with no two neighbours on one x, and how many points moved.

    A run of neighbours sharing an x is spread ``step`` mm apart (less when
    the run is long: the whole run moves ``most`` mm at the most), **the
    way the ring was going when it came to the run**, so that the nudge
    makes no turn back in x that was not there (an L whose points were
    moved 2 to 4 mm the wrong way got 7.9 m2 of water too much). A run the
    ring passes through is spread before the x it goes on to; a run the
    ring turns at becomes the way up to the turn. A spread that would make
    the ring cross itself is tried the other way round, then left."""
    n = len(pts)
    if n < 3:
        return pts, 0
    start = next((k for k in range(n) if pts[k][0] != pts[k - 1][0]), None)
    if start is None:
        return pts, 0  # every point on one x: no ring to speak of
    out = list(pts)
    moved = 0
    k = 0
    while k < n:
        first = (start + k) % n
        length = 1
        while length < n and out[(first + length) % n][0] == out[first][0]:
            length += 1
        k += length
        if length < 2:
            continue
        run = [(first + t) % n for t in range(length)]
        x0 = out[first][0]
        before = out[(first - 1) % n][0]
        after = out[(run[-1] + 1) % n][0]
        way_in, way_out = _sign(x0 - before), _sign(after - x0)
        gaps = length - 1
        steps = [max(1, min(step, most // gaps))]
        if steps[0] > 1:
            steps.append(1)
        done = False
        for s in steps:
            # Forward from the run's first point, or back from its last.
            forward = [x0 + way_in * s * t for t in range(length)]
            backward = [x0 - way_in * s * (gaps - t) for t in range(length)]
            for xs in (forward, backward):
                if way_in == way_out and (after - xs[-1]) * way_in < 1:
                    continue  # would reach or pass the x the ring goes on to
                if (xs[0] - before) * way_in < 1:
                    continue  # would reach or fall behind the x it came from
                trial = list(out)
                for idx, x in zip(run, xs):
                    trial[idx] = (x, out[idx][1])
                if _valid(trial):
                    moved += sum(1 for idx in run if trial[idx] != out[idx])
                    out = trial
                    done = True
                    break
            if done:
                break
    return out, moved


def _turns(pts: list[Point]) -> list[tuple[int, int]]:
    """The hollow corners where the ring turns back in x: (index, side),
    side -1 when both neighbours lie east of the corner (a cut from it
    must go west) and +1 when both lie west."""
    n = len(pts)
    area2 = sum(
        pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1]
        for k in range(n)
    )
    ccw = area2 > 0
    out = []
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if not (cross < 0 if ccw else cross > 0):
            continue
        if a[0] > b[0] and c[0] > b[0]:
            out.append((i, -1))
        elif a[0] < b[0] and c[0] < b[0]:
            out.append((i, 1))
    return out


def _cut(pts: list[Point], min_dx: int):
    """One cut that takes a turn out of ``pts``: (i, j), the shortest
    diagonal from a turn to a point of the ring at least ``min_dx`` mm
    beyond it in x, on the side the turn needs, that lies inside the ring
    and touches it at its two ends only. None when no turn has one."""
    from shapely.geometry import LineString, Polygon

    n = len(pts)
    poly = None
    for i, side in _turns(pts):
        v = pts[i]
        ranked = sorted(
            (
                ((pts[j][0] - v[0]) ** 2 + (pts[j][1] - v[1]) ** 2, j)
                for j in range(n)
                if j != i and (j - i) % n not in (1, n - 1)
                and (pts[j][0] - v[0]) * side >= min_dx
            ),
        )
        if not ranked:
            continue
        if poly is None:
            poly = Polygon(pts)
        for _, j in ranked:
            # Inside the ring all along, its ends alone on the outline.
            if LineString([v, pts[j]]).relate_pattern(poly, "TFF******"):
                return i, j
    return None


def split_one_way(pts: list[Point], min_dx: int) -> list[list[Point]]:
    """``pts`` cut into pieces that each run one way in x, along diagonals
    between its own points: every cut joins a turn to a point beyond it,
    which takes that turn out and adds no point. A piece no cut is found
    for is returned as it is."""
    todo, done = [list(pts)], []
    cuts = 0
    while todo:
        ring = todo.pop()
        found = _cut(ring, min_dx) if len(ring) >= 4 and cuts < _MAX_CUTS else None
        if found is None:
            done.append(ring)
            continue
        cuts += 1
        i, j = sorted(found)
        todo.append(ring[i:j + 1])
        todo.append(ring[j:] + ring[:i + 1])
    return done


def _insert(pieces: list[list[Point]], a: Point, b: Point, new: Point) -> None:
    """``new`` between ``a`` and ``b`` in every piece that has that edge:
    a point added on a cut is added to both pieces it parts."""
    for ring in pieces:
        n = len(ring)
        for k in range(n):
            p, q = ring[k], ring[(k + 1) % n]
            if (p == a and q == b) or (p == b and q == a):
                ring.insert(k + 1, new)
                break


def _on_edge(a: Point, b: Point, dist: float):
    """The point ``dist`` mm from ``a`` on the way to ``b``, on the
    millimetre, its x strictly between theirs (so that the edge still runs
    one way in x). None when there is no such millimetre, or none that is
    not all but one of the two ends."""
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    t = dist / length
    x = round(a[0] + (b[0] - a[0]) * t)
    lo, hi = min(a[0], b[0]) + 1, max(a[0], b[0]) - 1
    if lo > hi:
        return None
    new = (min(max(x, lo), hi), round(a[1] + (b[1] - a[1]) * t))
    if min(math.dist(new, a), math.dist(new, b)) < _MIN_EDGE_MM:
        return None
    return new


def grade_pieces(pieces: list[list[Point]], ratio: float, cap: int) -> list[list[Point]]:
    """``pieces`` with points added along their cuts, so that in no piece
    a stretch of a cut is more than ``ratio`` times the edge before or
    after it, nor any edge more than ``ratio`` times a stretch beside it
    that this grading made (``spline_spacing.grade_spacing``'s rule, round
    each closed piece). The shore's own edges are graded already, as far
    as the ring's point limit let them be (``lake_sheets.written_ring``),
    and are left as they are among themselves. An edge under twice what it
    may be is halved, not cut at the limit: the rest would be a short edge
    of its own.

    A cut is a long straight edge between two of the shore's short ones,
    and Workbench draws each piece's spline as a curve through its points:
    ungraded, the curve of one piece swings metres wide of a cut one way
    and its neighbour's the other, and 12 of 367 pieces on a 9 km map had
    a curve that crossed itself. A point added on a cut goes into both of
    its pieces, the same point; every added point lies on the edge it
    splits, so no piece's water changes. No piece is taken over ``cap``
    points for it."""
    pieces = [list(ring) for ring in pieces]
    seen: dict = {}
    for ring in pieces:
        for k in range(len(ring)):
            edge = frozenset((ring[k], ring[(k + 1) % len(ring)]))
            seen[edge] = seen.get(edge, 0) + 1
    # The edges grading starts from: the cuts, and then whatever it makes.
    fresh = {edge for edge, count in seen.items() if count > 1}
    if not fresh:
        return pieces
    stuck: set = set()
    for _ in range(_MAX_GRADE_POINTS):
        found = None
        for ring in pieces:
            n = len(ring)
            if n < 3:
                continue
            lengths = [
                math.hypot(ring[(k + 1) % n][0] - ring[k][0], ring[(k + 1) % n][1] - ring[k][1])
                for k in range(n)
            ]
            for k in range(n):
                a, b = ring[k], ring[(k + 1) % n]
                if frozenset((a, b)) in stuck:
                    continue
                here = lengths[k]
                is_fresh = frozenset((a, b)) in fresh
                over = [
                    (other * ratio, side)
                    for other, side, beside in (
                        (lengths[k - 1], "start", frozenset((ring[k - 1], a))),
                        (lengths[(k + 1) % n], "end", frozenset((b, ring[(k + 2) % n]))),
                    )
                    if (is_fresh or beside in fresh)
                    # (2 mm over: the points are on the millimetre, and an
                    # edge cut at 3 times its neighbour is not 3.0000 times it)
                    and other >= _MIN_EDGE_MM and here > other * ratio + 2.0
                ]
                if not over:
                    continue
                lim, side = min(over)
                if here <= 2.0 * lim:
                    lim = here / 2.0
                new = _on_edge(a, b, lim if side == "start" else here - lim)
                full = any(
                    len(r) >= cap for r in pieces
                    if any({r[j], r[(j + 1) % len(r)]} == {a, b} for j in range(len(r)))
                )
                if new is None or full:
                    stuck.add(frozenset((a, b)))
                    continue
                found = (a, b, new)
                break
            if found:
                break
        if not found:
            break
        a, b, new = found
        _insert(pieces, a, b, new)
        fresh.discard(frozenset((a, b)))
        fresh.update((frozenset((a, new)), frozenset((new, b))))
    return pieces


def simple_seam(ring: list[Point]) -> tuple[list[Point], bool]:
    """``ring`` started at a point from which the curve Workbench draws
    through it does not cross itself (``closed_spline``, #555), and whether
    there is such a point. The closing point a spline is written with is a
    control point of its own, so where a ring starts shapes its curve
    there: a piece that starts in a sharp corner between a cut and the
    shore can loop over itself, and the same piece started elsewhere does
    not (8 of 367 pieces on a 9 km map, every one cured this way). The
    piece and its water are the same wherever it starts."""
    from services.closed_spline import ring_crossings

    if len(ring) < 4 or not ring_crossings(ring):
        return ring, True
    for k in range(1, len(ring)):
        turned = ring[k:] + ring[:k]
        if not ring_crossings(turned):
            return turned, True
    return ring, False


def simple_pieces(pieces: list[list[Point]], cap: int) -> tuple[list[list[Point]], int]:
    """``pieces`` such that the curve Workbench draws through each does
    not cross itself, and how many still do. A piece is first started at
    another of its points (``simple_seam``). Where none will do, the edges
    that cross get a point half way along, in every piece that has the
    edge, and the curve follows them more closely; that is tried
    ``_MAX_UNTANGLE_ROUNDS`` times, and takes no piece over ``cap``
    points. No water moves either way."""
    from services.closed_spline import ring_crossings

    pieces = [list(ring) for ring in pieces]
    left = 0
    for attempt in range(_MAX_UNTANGLE_ROUNDS + 1):
        left = 0
        added = False
        for idx in range(len(pieces)):
            pieces[idx], ok = simple_seam(pieces[idx])
            if ok:
                continue
            left += 1
            if attempt == _MAX_UNTANGLE_ROUNDS:
                continue
            ring = pieces[idx]
            n = len(ring)
            edges = {
                int(pos) for pair in ring_crossings(ring) for pos in pair if int(pos) < n
            }
            for k in sorted(edges, reverse=True):
                a, b = ring[k], ring[(k + 1) % n]
                holders = [
                    r for r in pieces
                    if any({r[j], r[(j + 1) % len(r)]} == {a, b} for j in range(len(r)))
                ]
                new = _on_edge(a, b, math.dist(a, b) / 2.0)
                if new is None or any(len(r) >= cap for r in holders):
                    continue
                _insert(pieces, a, b, new)
                added = True
            # (``ring`` is pieces[idx] itself: the points went into it.)
        if not left or not added:
            break
    return pieces, left


def monotone_pieces(points: list[dict], name: str = "") -> Pieces:
    """The ring ``points`` (dicts with x, y, z in local metres, no closing
    point, flat) as the rings one Lake Generator each is written with:
    neighbours parted in x, then cut into pieces that run strictly one way
    in x (module docstring). Every piece is written from ``origin``.

    A ring that already runs one way comes back as one piece, its points
    on the millimetre they are written at. Several pieces are graded along
    their cuts and started where their drawn curve is simple."""
    origin = {
        "x": round(points[0]["x"], 3),
        "y": points[0]["y"],
        "z": round(points[0]["z"], 3),
    }
    y = points[0]["y"]

    def back(ring: list[Point]) -> list[dict]:
        return [
            {"x": origin["x"] + x / _MM, "y": y, "z": origin["z"] + z / _MM}
            for x, z in ring
        ]

    mm: list[Point] = []
    for p in points:
        q = (round((p["x"] - origin["x"]) * _MM), round((p["z"] - origin["z"]) * _MM))
        if not mm or q != mm[-1]:
            mm.append(q)
    if len(mm) > 1 and mm[-1] == mm[0]:
        mm.pop()
    if len(mm) < 3 or not _valid(mm):
        # Nothing to cut safely: the ring as it would have been written.
        turning = 0 if one_way([p[0] for p in mm]) else 1
        return Pieces(origin, [back(mm) if len(mm) >= 3 else points], 0, turning)

    step = max(1, round(LAKE_RING_PART_STEP_M * _MM))
    most = max(step, round(LAKE_RING_PART_MAX_M * _MM))
    parted, moved = part_equal_x(mm, step, most)
    rings = split_one_way(parted, max(1, round(LAKE_RING_CUT_MIN_DX_M * _MM)))
    crossing = 0
    if len(rings) > 1:
        # Graded, then untangled; an edge halved to untangle a curve is
        # graded from in its turn.
        for _ in range(3):
            rings = grade_pieces(rings, MAX_SEGMENT_RATIO, LAKE_RING_MAX_POINTS)
            count = sum(len(ring) for ring in rings)
            rings, crossing = simple_pieces(rings, LAKE_RING_MAX_POINTS)
            if sum(len(ring) for ring in rings) == count:
                break
    if crossing:
        logger.warning(
            f"{name}: the drawn curve of {crossing} of {len(rings)} piece(s) "
            f"of this lake's ring crosses itself; the in-game map may show "
            f"the lake's outline wrong there (#555)"
        )
    turning = sum(1 for ring in rings if not one_way([p[0] for p in ring]))
    if turning:
        logger.warning(
            f"{name}: {turning} of {len(rings)} piece(s) of this lake's ring "
            f"still turn back in x; the Lake Generator may lay water "
            f"outside it there (#905)"
        )
    return Pieces(origin, [back(ring) for ring in rings], moved, turning)
