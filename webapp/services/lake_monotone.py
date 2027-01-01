"""A lake's ring as pieces the Lake Generator lays exactly, and once
(#905, #911).

Measured in Workbench 1.9.0.42 (2026-12-31 and 2027-01-01, 65 test rings
and one real lake; contract 11.92):

- **Two neighbouring points with the same written x lose water** (x being
  the entity's own axis). A square along the axes got none at all; one
  north-south edge cost a seven-point ring a sixth of its water. A
  millimetre between the two cures it.
- **A ring that turns back in x gets a hollow filled, or does not**, by
  how many points it has. On a real lake that was 100 m2 of water over the
  tip of a headland.
- **At a hollow corner the generator's mesh is not the ring's** (#911).
  Top-down wireframe pictures of a real lake's piece, which ran one way in
  x, show water laid over the land in a hollow corner, and small fans of
  triangles lying over the big ones beside it: one sheet, its water twice
  in one plane. In Play a dark band then lies across the lake from some
  views, and 1 degree of pitch switches it on and off. Which points the
  generator fans from could not be predicted (four rules tried).
- **A ring with no hollow corner showed none of that**: the same lake as
  40 such pieces, the same 45 views in Play: no band in any, where the
  whole ring of v3.2.2 had one in 16 and the one-way pieces in 25.

So a ring is written as pieces with no hollow corner (``split_convex``):
whatever triangles a generator makes of one, they cover it once. Such a
piece also runs one way in x, but for a cut between two points on one x,
which has an end moved a centimetre (``part_cuts``). One spline and one
Lake Generator a piece.

Everything here is done in the coordinates the layer is written in: whole
millimetres from one origin, which every piece of the lake shares. A point
two pieces have in common is then the same text in both, and what is
strict here is strict as written.

No water is added and none is dropped: the cuts run between the ring's
own points, the pieces' union is the ring's polygon, and two pieces meet
along a whole edge of each.

The rest is for the curve Workbench draws each spline as, which is what
the in-game map fills a lake from (``pin_cuts``): points are added at the
ends of the cuts and along them, the same ones in both pieces a cut parts
(``pin_cuts``, ``grade_pieces``); a piece may start at another of its
points than the ring did, and edges whose curves cross are halved
(``simple_pieces``); a piece left with no room for its points is cut in
two (``halve``). None of it moves any water, and a point put on an edge
makes no corner (``convex`` allows the millimetre it is rounded to). On
the 82 rings of a 9 km map: 940 pieces (8 a lake at the median, 39 at the
most), none with a hollow corner or a curve that crosses itself.
"""
from __future__ import annotations

import logging
import math
from typing import NamedTuple

from config.lakes import (
    LAKE_RING_CUT_MIN_DX_M,
    LAKE_RING_CUT_PIN_M,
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
# halved, and graded from, before it is written as it is.
_MAX_UNTANGLE_ROUNDS = 8
# How many times a lake's full pieces are cut in two and the lake done again.
_MAX_HALVINGS = 6

# How many cuts of one ring may have an end moved in x because the two ends
# shared one (``part_cuts``).
_MAX_CUT_PARTINGS = 12
# A corner this far (mm) on the hollow side of the line between its two
# neighbours is no hollow: the points grading and pinning put on an edge
# are on the millimetre, so up to 0.7 mm off it (``convex``).
_CONVEX_SLACK_MM = 2.0

Point = tuple[int, int]  # (x, z) in whole millimetres from the lake's origin


class Pieces(NamedTuple):
    """What ``monotone_pieces`` makes of one ring."""

    origin: dict        # the coords every piece's entity is written at
    rings: list         # each a ring of point dicts, no closing point
    parted: int         # points moved in x to part neighbours that shared one
    turning: int        # pieces that still turn back in x (0 unless no cut was found)
    hollow: int = 0     # pieces with a hollow corner left (0 unless the convex cut failed)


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


def _area2(a: Point, b: Point, c: Point) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])


def _hollow(a: Point, b: Point, c: Point, sign: int) -> bool:
    """Whether the ring turns the wrong way at ``b``, between ``a`` and
    ``c``, by more than ``_CONVEX_SLACK_MM``; ``sign`` is +1 for a ring
    that runs counter-clockwise and -1 for one that runs clockwise."""
    cross = _area2(a, b, c) * sign
    if cross >= 0:
        return False
    base = math.dist(a, c)
    return (-cross / base if base else math.dist(a, b)) > _CONVEX_SLACK_MM


def convex(ring: list[Point]) -> bool:
    """Whether ``ring`` has no hollow corner: every corner turns the way
    the ring runs, or lies on the line between its neighbours (within
    ``_CONVEX_SLACK_MM``)."""
    n = len(ring)
    if n < 3:
        return False
    twice = sum(
        ring[k][0] * ring[(k + 1) % n][1] - ring[(k + 1) % n][0] * ring[k][1]
        for k in range(n)
    )
    if not twice:
        return False
    sign = 1 if twice > 0 else -1
    return not any(
        _hollow(ring[k - 1], ring[k], ring[(k + 1) % n], sign) for k in range(n)
    )


def split_convex(pts: list[Point], min_dx: int, cap: int):
    """``pts`` cut into pieces with no hollow corner (``convex``), along
    diagonals between its own points: the ring is cut into triangles, and
    every diagonal is then taken away again whose two pieces make a piece
    with no hollow corner together (Hertel and Mehlhorn; at most four
    times the fewest pieces there could be). The diagonals whose ends are
    under ``min_dx`` mm apart in x go first, for such a cut would be a
    piece's whole west or east end (``one_way``), then the longest. No
    piece is joined past ``cap`` points. A ring without a hollow corner
    comes back as it is.

    None when the pieces cannot be made or do not add up to the ring: the
    caller cuts the ring another way."""
    import shapely
    from shapely.geometry import Polygon

    n = len(pts)
    if n < 4 or convex(pts):
        return [list(pts)]
    poly = Polygon(pts)
    sign = 1 if poly.exterior.is_ccw else -1
    index = {p: k for k, p in enumerate(pts)}
    if len(index) != n:
        return None
    pieces: dict[int, list[int]] = {}
    try:
        for g in shapely.constrained_delaunay_triangles(poly).geoms:
            tri = [index[(round(x), round(z))] for x, z in list(g.exterior.coords)[:3]]
            turn = _area2(*(pts[k] for k in tri)) * sign
            if turn == 0:
                return None
            pieces[len(pieces)] = tri if turn > 0 else tri[::-1]
    except (KeyError, AttributeError, shapely.errors.GEOSException):
        return None
    owner = {
        (a, b): k for k, ring in pieces.items() for a, b in zip(ring, ring[1:] + ring[:1])
    }
    cuts = sorted(
        {(min(a, b), max(a, b)) for a, b in owner if (b, a) in owner},
        key=lambda e: (
            abs(pts[e[0]][0] - pts[e[1]][0]) >= min_dx,
            -math.dist(pts[e[0]], pts[e[1]]),
            e,
        ),
    )

    def sound(ring: list[int], k: int) -> bool:
        return not _hollow(
            pts[ring[k - 1]], pts[ring[k]], pts[ring[(k + 1) % len(ring)]], sign,
        )

    again = True
    while again:
        again = False
        for a, b in cuts:
            p, q = owner.get((a, b)), owner.get((b, a))
            if p is None or q is None or p == q:
                continue
            one, two = pieces[p], pieces[q]
            if len(one) + len(two) - 2 > cap:
                continue
            i, j = one.index(a), two.index(b)
            # ``one`` from b round to a, then ``two``'s points between them.
            ring = one[i + 1:] + one[:i + 1] + (two[j + 1:] + two[:j + 1])[1:-1]
            if not (sound(ring, ring.index(a)) and sound(ring, ring.index(b))):
                continue
            pieces[p] = ring
            del pieces[q], owner[(a, b)], owner[(b, a)]
            for u, v in zip(ring, ring[1:] + ring[:1]):
                owner[(u, v)] = p
            again = True
    out = [[pts[k] for k in ring] for ring in pieces.values()]

    def twice(ring: list[Point]) -> int:
        return sum(
            ring[k][0] * ring[(k + 1) % len(ring)][1] - ring[(k + 1) % len(ring)][0] * ring[k][1]
            for k in range(len(ring))
        )

    # Every piece runs the way the ring does, so their areas add up to the
    # ring's exactly when they cover it once and nothing else.
    if sum(twice(ring) for ring in out) != twice(pts) or not all(_valid(r) for r in out):
        return None
    return out


def _cut_edges(pieces: list[list[Point]]) -> list[tuple[Point, Point]]:
    """The edges two of ``pieces`` share: the cuts."""
    seen: dict = {}
    for ring in pieces:
        for k in range(len(ring)):
            edge = frozenset((ring[k], ring[(k + 1) % len(ring)]))
            seen[edge] = seen.get(edge, 0) + 1
    return sorted(tuple(sorted(edge)) for edge, count in seen.items() if count > 1)


def part_cuts(pts: list[Point], min_dx: int, cap: int):
    """``pts`` cut into pieces with no hollow corner (``split_convex``),
    with the ends of a cut parted in x where they shared one: the ring as
    it is then, its pieces (None when it could not be cut) and how many
    points were moved.

    A cut is an edge of both its pieces, and one that runs due north is
    the whole west end of one and the whole east end of the other: two
    neighbours on one x, which is what loses a Lake Generator its water
    (``one_way``). Some cuts have to be made all the same: the tongue a
    lake reaches out to a stream's end with leaves it between two points
    on one x. One end of such a cut is then moved ``min_dx`` mm in x, the
    way that leaves the fewest pieces standing still, and the ring is cut
    again."""
    pieces = split_convex(pts, min_dx, cap)
    moved = 0
    for _ in range(_MAX_CUT_PARTINGS):
        if pieces is None:
            break
        still = sum(1 for ring in pieces if not one_way([p[0] for p in ring]))
        tight = [(a, b) for a, b in _cut_edges(pieces) if abs(a[0] - b[0]) < min_dx]
        if not still or not tight:
            break
        best = None
        for a, b in tight:
            for point, other in ((b, a), (a, b)):
                for way in (1, -1):
                    new = (other[0] + way * min_dx, point[1])
                    trial = [new if p == point else p for p in pts]
                    if len(set(trial)) != len(trial) or not _valid(trial):
                        continue
                    got = split_convex(trial, min_dx, cap)
                    if got is None:
                        continue
                    left = sum(1 for ring in got if not one_way([p[0] for p in ring]))
                    if best is None or left < best[0]:
                        best = (left, trial, got)
            if best is not None and best[0] < still:
                break
        if best is None or best[0] >= still:
            break
        _, pts, pieces = best
        moved += 1
    return pts, pieces, moved


def halve(pts: list[Point], min_dx: int):
    """A one-way piece cut in two along its shortest diagonal that leaves
    each half at least a third of its points, or failing that the most
    even one; None when no diagonal will do. Any diagonal of a piece that
    runs one way in x, its ends ``min_dx`` apart in x, parts it into two
    that do.

    For a piece that has no room left for the points its cuts need: the
    open body of a lake with many bays has every one of their cuts on it,
    and a cut is pinned and graded in both of its pieces or in neither
    (``pin_cuts``, ``grade_pieces``)."""
    from shapely.geometry import LineString, Polygon

    n = len(pts)
    if n < 6:
        return None
    poly = Polygon(pts)
    ranked = sorted(
        (
            (
                0 if min(j - i, n - (j - i)) + 1 >= n / 3.0 else 1,
                -(min(j - i, n - (j - i))) if min(j - i, n - (j - i)) + 1 < n / 3.0 else 0,
                (pts[j][0] - pts[i][0]) ** 2 + (pts[j][1] - pts[i][1]) ** 2,
                i, j,
            )
            for i in range(n) for j in range(i + 2, n)
            if (j - i) != n - 1 and abs(pts[j][0] - pts[i][0]) >= min_dx
        ),
    )
    for _, _, _, i, j in ranked[:4000]:
        if not LineString([pts[i], pts[j]]).relate_pattern(poly, "TFF******"):
            continue
        halves = [pts[i:j + 1], pts[j:] + pts[:i + 1]]
        if all(one_way([p[0] for p in half]) for half in halves):
            return halves
    return None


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


def _holders(pieces: list[list[Point]], a: Point, b: Point) -> list[list[Point]]:
    """The pieces that have the edge between ``a`` and ``b``."""
    return [
        ring for ring in pieces
        if any({ring[j], ring[(j + 1) % len(ring)]} == {a, b} for j in range(len(ring)))
    ]


def pin_cuts(pieces: list[list[Point]], dist: float, cap: int) -> tuple[list[list[Point]], set]:
    """``pieces`` with a point ``dist`` mm from each end of every cut: on
    the cut, and on the shore edge to either side of it. With them, the
    edges grading has to start from (``grade_pieces``): the cuts' own and
    the shore's beside them.

    The in-game map fills a lake from the curve Workbench draws through
    each spline's points, not from the straight lines between them
    (measured on the exported map of a test world, 2026-12-31: its water
    was 445 m2 off the drawn curve of Sodra Annabosjon's ring and 2 564 m2
    off its polygon). The curve leaves a point half way between the
    directions of the two edges that meet there, and at the end of a cut
    the two pieces come in along different stretches of shore: one piece's
    curve leans into the cut and the other's away from it, and between
    them the map showed a lens of land or of doubled water as long as the
    cut's first stretch, up to 2.5 m wide. Past a point both pieces have
    on the cut, both curves run along the cut and are the same curve. So
    the lens is held to ``dist``; the shore's points keep the curve from
    swinging wide where it now meets a short edge. Every point lies on the
    edge it splits: no water moves. No piece is taken over ``cap``."""
    pieces = [list(ring) for ring in pieces]
    seen: dict = {}
    for ring in pieces:
        for k in range(len(ring)):
            edge = frozenset((ring[k], ring[(k + 1) % len(ring)]))
            seen[edge] = seen.get(edge, 0) + 1
    fresh = {edge for edge, count in seen.items() if count > 1}
    for end in sorted({p for edge in fresh for p in edge}):
        beside = []
        for ring in pieces:
            if end in ring:
                k = ring.index(end)
                beside += [ring[k - 1], ring[(k + 1) % len(ring)]]
        for other in sorted(set(beside)):
            if math.dist(end, other) <= 2.0 * dist:
                fresh.add(frozenset((end, other)))
                continue
            new = _on_edge(end, other, dist)
            if new is None or any(len(r) >= cap for r in _holders(pieces, end, other)):
                continue
            _insert(pieces, end, other, new)
            fresh.discard(frozenset((end, other)))
            fresh.update((frozenset((end, new)), frozenset((new, other))))
    return pieces, fresh


def grade_pieces(
    pieces: list[list[Point]], ratio: float, cap: int, fresh: set | None = None,
) -> list[list[Point]]:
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
    # The edges grading starts from: the cuts and ``fresh``, and then
    # whatever it makes.
    fresh = {edge for edge, count in seen.items() if count > 1} | set(fresh or ())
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


def _at_seam(crossings: list, n: int) -> bool:
    """Whether any of ``crossings`` (``closed_spline.ring_crossings`` of a
    ring of ``n`` points) lies where the ring's start shapes its curve:
    the stretch into the closing point, the closing point's own, and the
    stretch out of the first."""
    return any(pos < 1.0 or pos >= n - 1.0 for pair in crossings for pos in pair)


def simple_seam(ring: list[Point]) -> tuple[list[Point], bool]:
    """``ring`` started at a point from which the curve Workbench draws
    through it does not cross itself (``closed_spline``, #555), and whether
    there is such a point. The closing point a spline is written with is a
    control point of its own, so where a ring starts shapes its curve
    there: a piece that starts in a sharp corner between a cut and the
    shore can loop over itself, and the same piece started elsewhere does
    not (8 of 367 pieces on a 9 km map, every one cured this way). The
    piece and its water are the same wherever it starts.

    Only a crossing at the start is looked for a cure this way, and a few
    points spread round the ring are tried, not every one (a lake of 17
    pieces took 25 s with every point tried; on the 82 rings of a 9 km map
    the result is the same)."""
    from services.closed_spline import ring_crossings

    n = len(ring)
    if n < 4:
        return ring, True
    crossings = ring_crossings(ring)
    if not crossings:
        return ring, True
    if not _at_seam(crossings, n):
        return ring, False
    starts = [round(n * odd / part) % n for part in (2, 4, 8) for odd in range(1, part, 2)]
    for k in dict.fromkeys(k for k in starts if k):
        turned = ring[k:] + ring[:k]
        if not ring_crossings(turned):
            return turned, True
    return ring, False


def simple_pieces(
    pieces: list[list[Point]], cap: int, mend: bool = True,
) -> tuple[list[list[Point]], int, set]:
    """One round of making the curve Workbench draws through each of
    ``pieces`` not cross itself: the pieces, how many still cross, and the
    edges this round made. A piece is first started at another of its
    points (``simple_seam``). Where none will do and ``mend`` is set, the
    edges that cross get a point half way along, in every piece that has
    the edge. The halves are for ``grade_pieces`` to grade from before the
    next round: a curve loops where a short edge meets a long one, and
    halving the short one alone makes that worse (Tysslingen, a 445 m
    shore edge into a corner 4.6 m from a cut). No piece is taken over
    ``cap`` points, and no water moves either way."""
    from services.closed_spline import ring_crossings

    pieces = [list(ring) for ring in pieces]
    left = 0
    made: set = set()
    for idx in range(len(pieces)):
        pieces[idx], ok = simple_seam(pieces[idx])
        if ok:
            continue
        left += 1
        if not mend:
            continue
        ring = pieces[idx]
        n = len(ring)
        edges = {
            int(pos) for pair in ring_crossings(ring) for pos in pair if int(pos) < n
        }
        for a, b in [(ring[k], ring[(k + 1) % n]) for k in sorted(edges)]:
            new = _on_edge(a, b, math.dist(a, b) / 2.0)
            if new is None or any(len(r) >= cap for r in _holders(pieces, a, b)):
                continue
            _insert(pieces, a, b, new)
            made.update((frozenset((a, new)), frozenset((new, b))))
        # (``ring`` is pieces[idx] itself: the points went into it.)
    return pieces, left, made


def dress_pieces(
    bare: list[list[Point]], pin: float, ratio: float, cap: int,
) -> tuple[list[list[Point]], int]:
    """The cut pieces ``bare`` as they are written, and how many of them
    still have a drawn curve that crosses itself: the cuts' ends pinned
    (``pin_cuts``), then graded (``grade_pieces``) and untangled
    (``simple_pieces``) in turns, each round grading from the edges the
    last one halved. The same pieces in the same order, the same water."""
    rings, fresh = pin_cuts(bare, pin, cap)
    crossing = 0
    for attempt in range(_MAX_UNTANGLE_ROUNDS + 1):
        rings = grade_pieces(rings, ratio, cap, fresh)
        rings, crossing, fresh = simple_pieces(
            rings, cap, mend=attempt < _MAX_UNTANGLE_ROUNDS,
        )
        if not fresh:
            break
    return rings, crossing


def monotone_pieces(points: list[dict], name: str = "") -> Pieces:
    """The ring ``points`` (dicts with x, y, z in local metres, no closing
    point, flat) as the rings one Lake Generator each is written with:
    neighbours parted in x, then cut into pieces with no hollow corner,
    each of which runs strictly one way in x (module docstring). Every
    piece is written from ``origin``.

    A ring with no hollow corner comes back as one piece, its points on
    the millimetre they are written at. Several pieces are graded along
    their cuts and started where their drawn curve is simple. A ring that
    cannot be cut into pieces with no hollow corner is cut into pieces
    that run one way in x, as #905 had it, and ``hollow`` counts them."""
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
    min_dx = max(1, round(LAKE_RING_CUT_MIN_DX_M * _MM))
    parted, bare, moved_more = part_cuts(parted, min_dx, LAKE_RING_MAX_POINTS)
    moved += moved_more
    if bare is None:
        logger.warning(
            f"{name}: this lake's ring could not be cut into pieces without "
            f"a hollow corner; it is cut into pieces that run one way in x (#911)"
        )
        bare = split_one_way(parted, min_dx)
    rings, crossing = bare, 0
    for _ in range(_MAX_HALVINGS + 1):
        if len(bare) < 2:
            break
        rings, crossing = dress_pieces(
            bare, LAKE_RING_CUT_PIN_M * _MM, MAX_SEGMENT_RATIO, LAKE_RING_MAX_POINTS,
        )
        # A piece that came out full may have kept points from its cuts,
        # and from the pieces across them: it is cut in two, and all of it
        # done again.
        again, parted_more = [], False
        for was, ring in zip(bare, rings):
            halves = halve(was, min_dx) if len(ring) >= LAKE_RING_MAX_POINTS else None
            if halves:
                again += halves
                parted_more = True
            else:
                again.append(was)
        if not parted_more:
            break
        bare = again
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
    hollow = sum(1 for ring in rings if not convex(ring))
    if hollow:
        logger.warning(
            f"{name}: {hollow} of {len(rings)} piece(s) of this lake's ring "
            f"have a hollow corner; the Lake Generator may lay water twice "
            f"there, and dark triangles may show on the lake from some views (#911)"
        )
    return Pieces(origin, [back(ring) for ring in rings], moved, turning, hollow)
