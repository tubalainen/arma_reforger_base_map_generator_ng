"""
Even out the point spacing of an open road spline (#598).

Workbench draws a ``SplineShapeEntity`` as a uniform Catmull-Rom curve
(see :mod:`services.closed_spline`): the tangent at a point is half the
chord between its two neighbours, whatever the length of the segments
beside it. A short segment between long ones therefore gets tangents
several times its own length, and the curve over it runs past its end
point and back (or nearly stops and turns back): it is not monotone along
its own chord.

The road generator builds its mesh along that curve and conforms it to the
terrain grid. On SE_59N_15E (v1.48.1) one such segment, 2.0 m between
segments of 13.3 m and 7.2 m where a tertiary road meets a bridge deck
(``hold_on_decks``' edge and inner point; the curve stalls and backs up
1.8 cm), crashed Workbench whenever the camera came near it, in the editor
or Game Master: an access violation reading a vertex index the engine never
wrote (0x7ff60f23ebd6, Tools 1.9.0.42). Sthlm584 crashed the same way at
load from a 7.7 m segment beside a 56 m one; ESOK2 had a Workbench crash
from a 0.5 m segment between 70 m and 137 m ones (#509). Splines that back
up metres at a sharp bend flew clean, so the engine's exact trigger is not
isolated; grading the spacing removed both crashes.

The fix keeps the drawn road on the same line and grades the spacing
instead: a segment longer than ``max_ratio`` times a neighbour gets a point
on itself, on the straight line, ``max_ratio`` times that neighbour's
length from their shared point. That repeats outwards (3, 9, 27 … times the
short segment) until the long segment is used up, so a 2 m segment beside a
125 m one costs about four extra points, all on the road's own chords.
With every pair of neighbours within a ratio of 3, no tangent is more than
twice its segment, and a uniform Catmull-Rom segment is monotone along its
chord while both its end tangents stay within 3 times it. On SE_59N_15E
that is 2385 points over 263 of 752 roads (ratio 2 would add 20442), and
none of its 49 backing-up road segments is left.
"""

from __future__ import annotations

import math

import numpy as np

# Two neighbouring segments of a road spline differ at most this much in
# length after :func:`grade_spacing`.
MAX_SEGMENT_RATIO = 3.0
# Segments shorter than this are treated as a repeated point and left alone
# (a chunk boundary or a deck edge never writes one; nothing to grade from).
_MIN_SEGMENT_M = 0.05
# Bound on inserted points per spline, against a pathological input.
_MAX_INSERTS = 2000


def _xz_len(a: dict, b: dict) -> float:
    return math.hypot(b["x"] - a["x"], b["z"] - a["z"])


def _along(a: dict, b: dict, dist: float) -> dict:
    """The point ``dist`` metres from ``a`` towards ``b``, on the straight
    segment (x, y and z only)."""
    t = dist / _xz_len(a, b)
    return {k: a[k] + (b[k] - a[k]) * t for k in ("x", "y", "z")}


def grade_spacing(points: list[dict], max_ratio: float = MAX_SEGMENT_RATIO) -> list[dict]:
    """``points`` with extra points on the long segments, so that no segment
    is more than ``max_ratio`` times as long as a neighbour.

    Points are ``{"x", "y", "z", …}`` dicts in local metres; the originals are
    kept unchanged and in order, every inserted point lies on the straight
    segment it splits (``y`` interpolated). Returns the input list itself
    when nothing needs a point.
    """
    if len(points) < 3:
        return points
    pts = list(points)
    inserted = 0
    changed = True
    while changed and inserted < _MAX_INSERTS:
        changed = False
        i = 0
        while i < len(pts) - 1:
            here = _xz_len(pts[i], pts[i + 1])
            if here < _MIN_SEGMENT_M:
                i += 1
                continue
            limits = []
            if i > 0:
                before = _xz_len(pts[i - 1], pts[i])
                if before >= _MIN_SEGMENT_M:
                    limits.append((before * max_ratio, "start"))
            if i + 2 < len(pts):
                after = _xz_len(pts[i + 1], pts[i + 2])
                if after >= _MIN_SEGMENT_M:
                    limits.append((after * max_ratio, "end"))
            over = [(lim, side) for lim, side in limits if here > lim * (1 + 1e-9)]
            if not over:
                i += 1
                continue
            lim, side = min(over)
            # the new point sits ``lim`` from the end next to the short
            # neighbour, on this segment's straight line
            dist = lim if side == "start" else here - lim
            pts.insert(i + 1, _along(pts[i], pts[i + 1], dist))
            inserted += 1
            changed = True
            i += 1
    return pts if inserted else points


def catmull_rom_backtracks(xz, samples: int = 64, tolerance_m: float = 1e-3) -> list[tuple[int, float]]:
    """Segments of the open uniform Catmull-Rom curve through ``xz`` (an
    (n, 2) sequence) that run backwards along their own chord, as Workbench
    draws a road spline. The end points stand in for the missing neighbour
    at either end. Returns ``(segment index, metres backwards)`` for each
    segment that backs up more than ``tolerance_m``.
    """
    p = np.asarray(xz, dtype=np.float64)
    n = len(p)
    out: list[tuple[int, float]] = []
    if n < 2:
        return out
    t = np.linspace(0.0, 1.0, samples + 1)[:, None]
    t2, t3 = t * t, t * t * t
    for i in range(n - 1):
        p0, p1, p2, p3 = p[max(i - 1, 0)], p[i], p[i + 1], p[min(i + 2, n - 1)]
        chord = p2 - p1
        length = float(np.hypot(*chord))
        if length < _MIN_SEGMENT_M:
            continue
        curve = 0.5 * (
            2 * p1
            + (p2 - p0) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
        )
        s = (curve - p1) @ (chord / length)
        back = float(np.max(np.maximum.accumulate(s) - s))
        if back > tolerance_m:
            out.append((i, back))
    return out
