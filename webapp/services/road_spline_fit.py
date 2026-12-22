"""Road splines the engine builds without invalid segments (#589).

Workbench interpolates a ``SplineShapeEntity`` as a cubic Hermite curve through its points. A
point with no ``SplinePointData`` gets the uniform Catmull-Rom tangent ``(P[i+1] - P[i-1]) / 2``,
so a short segment next to a long one overshoots into a tiny loop, and a corner with short arms
bends tighter than the road is wide. Where the curve's radius drops below half the road's built
width, the inner edge of the road mesh folds: the engine logs "There are N invalid segments on
the road of …" and Workbench draws its red fans (#421, #478). Measured on the Karlstad census
(253 roads, 90 logging): "radius < width / 2 on the auto-tangent curve" flags 89 of the 90.

This module chooses the spline instead of leaving it to the engine, without adding points:

1. explicit tangents on every point (written as ``SplinePointData``, which the road generator
   copies into the built ``RoadEntity``): direction along the corner's bisector, length the
   adjacent segment's length times a factor chosen per point, so no segment overshoots;
2. where a segment still bends too tightly, an interior point is dropped or moved towards the
   inside of its corner, if the new curve stays within a tolerance of the road's polyline;
3. the segments left are reported (``bad_segments``) for the generator's check.

Points are local metres, ``(x, y, z)`` with y up; the bend is measured in plan (x, z).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# How tight a road may bend, as a share of its built width. With the engine's own tangents no
# road with a plan radius above 0.53 x width logged invalid segments (Karlstad, Lanna2 censuses);
# with explicit tangents one Forest_01 road at 0.58 did, while five others at 0.55-0.58 did not
# (Workbench 1.9.0.42, 2026-12-17). The engine's rule is not plan radius alone, so the fit aims
# well clear of it, and a spline is counted (and a bend split) only below CHECK_RADIUS_PER_WIDTH.
MIN_RADIUS_PER_WIDTH = 0.75
CHECK_RADIUS_PER_WIDTH = 0.6
# How far the fitted curve may stray from the road's polyline where a point is dropped or moved:
# half the built width (the built road still covers the mapped centre line), at least
# DROP_TOLERANCE_M and at most DROP_TOLERANCE_MAX_M, the flat shoulder the road bed levels beyond
# the road's edge (ENFUSION_CONTRACT 11.29: built / 2 + 2 m).
DROP_TOLERANCE_M = 1.5
DROP_TOLERANCE_PER_WIDTH = 0.5
DROP_TOLERANCE_MAX_M = 2.0
# A point whose height is further than this from the line through its neighbours holds the road
# on the ground (the simplifier's vertical tolerance, #161): it is never dropped.
DROP_VERTICAL_TOLERANCE_M = 0.05
# Tangent length factors tried per point (1.0: the adjacent segment's length).
_K_GRID = (1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.2, 0.12, 0.06)
_STEPS = 48

_u = np.linspace(0.0, 1.0, _STEPS)
# Hermite basis, its first and second derivatives: rows p0, m0, p1, m1.
_H = np.stack([2 * _u**3 - 3 * _u**2 + 1, _u**3 - 2 * _u**2 + _u, -2 * _u**3 + 3 * _u**2, _u**3 - _u**2])
_D1 = np.stack([6 * _u**2 - 6 * _u, 3 * _u**2 - 4 * _u + 1, -6 * _u**2 + 6 * _u, 3 * _u**2 - 2 * _u])
_D2 = np.stack([12 * _u - 6, 6 * _u - 4, -12 * _u + 6, 6 * _u - 2])


@dataclass
class FittedSpline:
    """The spline to write: its points, and per point the (in, out) tangents."""

    points: list[tuple[float, float, float]]
    tangents: list[tuple[tuple[float, float, float], tuple[float, float, float]]]
    # Segment indices whose curve still bends tighter than the limit (expected invalid).
    bad_segments: list[int] = field(default_factory=list)
    # Tightest radius of the fitted curve, metres; and the limit it was held to.
    min_radius_m: float = math.inf
    limit_m: float = 0.0
    points_dropped: int = 0
    points_moved: int = 0
    # Per point: must not be moved (carried over from the caller's mask).
    fixed: list[bool] = field(default_factory=list)


class _Kept(dict):
    """What this module's kernels gave for one road, by their exact inputs.

    Fitting one tight bend tries up to ten changes to the road, and each trial tunes the whole
    road again: most of what a trial works out, it worked out for the trial before it, from the
    same numbers (measured on a 5 km map: 60 % of the ``_ctrl_metrics`` calls, half of the
    ``_min_radii`` and ``_tangents`` calls, 80 % of the ``_directions`` calls; 105 s of a 16 km
    export were spent in them). A kernel asked again with the same bytes in the same shapes is
    answered from here: the same call would have given the same floats. Nothing is looked up by
    value, only by the bytes of every input."""

    # The keys are the inputs themselves: a road of a thousand points is 72 kB a key.
    MAX_BYTES = 32 * 1024 * 1024

    def __init__(self):
        super().__init__()
        self.held = 0

    def ask(self, fn, *args):
        key = (fn.__name__, *[(a.shape, a.tobytes()) if isinstance(a, np.ndarray) else a for a in args])
        hit = self.get(key)
        if hit is None:
            hit = fn(*args)
            size = sum(len(part[1]) for part in key[1:] if isinstance(part, tuple))
            if self.held + size > self.MAX_BYTES:
                self.clear()
                self.held = 0
            self.held += size
            self[key] = hit
        # The callers write into what they are given (``_tune`` updates tangents and radii in
        # place): each gets its own copy.
        return tuple(a.copy() for a in hit) if isinstance(hit, tuple) else hit.copy()


def _ask(kept, fn, *args):
    return fn(*args) if kept is None else kept.ask(fn, *args)


def _min_radii(P: np.ndarray, Tout: np.ndarray, Tin: np.ndarray) -> np.ndarray:
    """Tightest plan-view radius of each Hermite segment i (P[i] -> P[i+1], tangents Tout[i] at
    the start and Tin[i+1] at the end). A cusp (zero speed) counts as radius 0."""
    if len(P) < 2:
        return np.zeros(0)
    a, b = P[:-1], P[1:]
    ta, tb = Tout[:-1], Tin[1:]
    ctrl = np.stack([a, ta, b, tb], axis=1)  # (n, 4, 3)
    d1 = np.einsum("ks,nkc->nsc", _D1, ctrl)
    d2 = np.einsum("ks,nkc->nsc", _D2, ctrl)
    x1, z1, x2, z2 = d1[..., 0], d1[..., 2], d2[..., 0], d2[..., 2]
    speed = np.hypot(x1, z1)
    cross = np.abs(x1 * z2 - z1 * x2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(cross > 1e-12, speed**3 / cross, np.inf)
    # Zero speed inside a segment is a cusp (radius 0); at a spline's end it is the engine's own
    # zero end tangent, which turns nothing.
    stop = speed < 1e-6
    stop[0, 0] = False
    stop[-1, -1] = False
    r = np.where(stop, 0.0, r)
    return r.min(axis=1)


def _sample(P: np.ndarray, Tout: np.ndarray, Tin: np.ndarray, seg: int) -> np.ndarray:
    ctrl = np.stack([P[seg], Tout[seg], P[seg + 1], Tin[seg + 1]])
    return _H.T @ ctrl


def catmull_rom_tangents(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The engine's own tangents for a point without SplinePointData: ``(P[i+1] - P[i-1]) / 2``,
    and zero at both ends (read back with ``SplineShapeEntity.GetTangents``, Workbench 1.9)."""
    T = np.zeros_like(P)
    T[1:-1] = (P[2:] - P[:-2]) * 0.5
    return T, T


def _directions(P: np.ndarray) -> np.ndarray:
    seg = P[1:] - P[:-1]
    L = np.linalg.norm(seg, axis=1, keepdims=True)
    u = seg / np.where(L > 1e-9, L, 1.0)
    d = np.empty_like(P)
    d[0], d[-1] = u[0], u[-1]
    d[1:-1] = u[:-1] + u[1:]
    n = np.linalg.norm(d, axis=1, keepdims=True)
    # A full reversal has no bisector: fall back to the incoming direction.
    d[1:-1] = np.where(n[1:-1] > 1e-6, d[1:-1] / np.where(n[1:-1] > 1e-6, n[1:-1], 1.0), u[:-1])
    d[0], d[-1] = u[0], u[-1]
    return d


def _tangents(P: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = _directions(P)
    L = np.linalg.norm(P[1:] - P[:-1], axis=1)
    lin = np.concatenate([[L[0]], L])
    lout = np.concatenate([L, [L[-1]]])
    k = k if k.ndim == 2 else np.stack([k, k], axis=1)
    return d * (k[:, 0] * lin)[:, None], d * (k[:, 1] * lout)[:, None]


def _segment_deviation(P: np.ndarray, Tout: np.ndarray, Tin: np.ndarray) -> np.ndarray:
    """Per segment, how far its curve strays (in plan) from the segment's own chord."""
    if len(P) < 2:
        return np.zeros(0)
    a, b = P[:-1], P[1:]
    ctrl = np.stack([a, Tout[:-1], b, Tin[1:]], axis=1)  # (n, 4, 3)
    pts = np.einsum("ks,nkc->nsc", _H, ctrl)[..., [0, 2]]  # (n, steps, 2)
    a2, ab = a[:, [0, 2]], (b - a)[:, [0, 2]]
    ll = np.maximum((ab**2).sum(axis=1), 1e-12)
    t = np.clip(((pts - a2[:, None]) * ab[:, None]).sum(axis=2) / ll[:, None], 0.0, 1.0)
    proj = a2[:, None] + t[..., None] * ab[:, None]
    return np.linalg.norm(pts - proj, axis=2).max(axis=1)


def _ctrl_metrics(ctrl: np.ndarray, free_start: bool, free_end: bool) -> tuple[np.ndarray, np.ndarray]:
    """For G versions of one segment (``ctrl``: (G, 4, 3) as start, its out tangent, end, its
    in tangent): each version's tightest plan radius and largest plan distance from its chord.
    ``free_start`` / ``free_end``: zero speed there is a spline end, not a cusp."""
    d1 = np.einsum("ks,gkc->gsc", _D1, ctrl)
    d2 = np.einsum("ks,gkc->gsc", _D2, ctrl)
    x1, z1, x2, z2 = d1[..., 0], d1[..., 2], d2[..., 0], d2[..., 2]
    speed = np.hypot(x1, z1)
    cross = np.abs(x1 * z2 - z1 * x2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(cross > 1e-12, speed**3 / cross, np.inf)
    stop = speed < 1e-6
    if free_start:
        stop[:, 0] = False
    if free_end:
        stop[:, -1] = False
    r = np.where(stop, 0.0, r).min(axis=1)
    pts = np.einsum("ks,gkc->gsc", _H, ctrl)[..., [0, 2]]
    a2 = ctrl[:, 0, [0, 2]]
    ab = ctrl[:, 2, [0, 2]] - a2
    ll = np.maximum((ab**2).sum(axis=1), 1e-12)
    t = np.clip(((pts - a2[:, None]) * ab[:, None]).sum(axis=2) / ll[:, None], 0.0, 1.0)
    dev = np.linalg.norm(pts - (a2[:, None] + t[..., None] * ab[:, None]), axis=2).max(axis=1)
    return r, dev


def _tune(P: np.ndarray, k: np.ndarray, lim: float, tol: float | None = None,
          kept: _Kept | None = None) -> np.ndarray:
    """Per point, the tangent factors (in and out, each its own) that best open up its two
    segments' tightest radius and, once they are wide enough, keep their curve closest to the
    road's line (the bed under it is levelled along that line). With ``tol``, also the points of
    segments whose curve strays further than that from their chord (a long segment leaving a
    corner along the corner's bisector swings wide). ``kept``: the road's ``_Kept``."""
    n = len(P)
    if n < 2:
        return k
    d = _ask(kept, _directions, P)
    L = np.linalg.norm(P[1:] - P[:-1], axis=1)
    lin = np.concatenate([[L[0]], L])
    lout = np.concatenate([L, [L[-1]]])
    grid = np.asarray(_K_GRID)
    for _ in range(2):
        Tin, Tout = _ask(kept, _tangents, P, k)
        r = _ask(kept, _min_radii, P, Tout, Tin)
        dev = _ask(kept, _segment_deviation, P, Tout, Tin)
        tight = set()
        for s in np.nonzero(r < lim)[0]:
            tight.update((int(s), int(s) + 1))
        if tol is not None:
            for s in np.nonzero(dev > tol)[0]:
                tight.update((int(s), int(s) + 1))
        if not tight:
            break
        for i in sorted(tight):
            for side in (0, 1):
                # The in tangent shapes only the segment before the point, the out tangent only
                # the one after it.
                s = i - 1 if side == 0 else i
                if s < 0 or s > n - 2:
                    continue
                o = i if side == 0 else i - 1  # the point's other segment, unchanged here
                other_r = r[o] if 0 <= o <= n - 2 else math.inf
                other_dev = dev[o] if 0 <= o <= n - 2 else 0.0
                own, nb = (lin[i], lout[i]) if side == 0 else (lout[i], lin[i])
                # Lengths scaled from this side's segment and from the point's other one: a
                # 6 m arm meeting a 1 km stretch needs a tangent nearer 6 m than 60 m.
                mags = np.concatenate([grid * own, grid * nb])
                tang = d[i][None] * mags[:, None]
                ctrl = np.empty((len(mags), 4, 3))
                ctrl[:, 0], ctrl[:, 2] = P[s], P[s + 1]
                if side == 0:
                    ctrl[:, 1], ctrl[:, 3] = Tout[s], tang
                else:
                    ctrl[:, 1], ctrl[:, 3] = tang, Tin[s + 1]
                rs, ds = _ask(kept, _ctrl_metrics, ctrl, s == 0, s == n - 2)
                m = np.minimum(np.minimum(rs, other_r), lim).tolist()
                dv = np.maximum(ds, other_dev).tolist()
                # Wide enough first; then closest to the line.
                best = max(range(len(mags)), key=lambda g: (m[g], -dv[g]))
                k[i, side] = mags[best] / own if own > 1e-9 else 1.0
                if side == 0:
                    Tin[i] = tang[best]
                else:
                    Tout[i] = tang[best]
                r[s], dev[s] = rs[best], ds[best]
    return k


def _polyline_distance(pts: np.ndarray, line: np.ndarray) -> float:
    """Largest plan distance from any of ``pts`` to the polyline ``line``."""
    a, b = line[:-1, [0, 2]], line[1:, [0, 2]]
    q = pts[:, [0, 2]]
    ab = b - a
    ll = np.maximum((ab**2).sum(axis=1), 1e-12)
    t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(axis=2) / ll[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(q[:, None, :] - proj, axis=2).min(axis=1)
    return float(d.max())


def _dedupe(P: np.ndarray, gap: float) -> list[int]:
    """Indices of the points kept when every point closer than ``gap`` to the one kept before it
    goes; the last point is always kept (it replaces a kept point it is too close to)."""
    keep = [0]
    for i in range(1, len(P) - 1):
        if np.linalg.norm(P[i] - P[keep[-1]]) >= gap:
            keep.append(i)
    if len(P) > 1:
        if len(keep) > 1 and np.linalg.norm(P[-1] - P[keep[-1]]) < gap:
            keep[-1] = len(P) - 1
        else:
            keep.append(len(P) - 1)
    return keep


def _vertical_error(P: np.ndarray, i: int) -> float:
    """How far point i's height is from the line through its neighbours (plan-interpolated)."""
    a, b, p = P[i - 1], P[i + 1], P[i]
    ab = (b - a)[[0, 2]]
    ll = float(ab @ ab)
    t = 0.0 if ll < 1e-12 else float(np.clip((p - a)[[0, 2]] @ ab / ll, 0.0, 1.0))
    return abs(float(p[1] - (a[1] + t * (b[1] - a[1]))))


def _candidates(P: np.ndarray, k: np.ndarray, fixed: np.ndarray, src: np.ndarray, s: int, tol: float):
    """Changes that may open up the tight segment ``s``: drop one of its interior end points, or
    move one towards the inside of its corner (no point is added). A fixed point (a bridge deck's
    edge) is never changed, and a point that holds the road's height is never dropped. Yields
    ``(points, tangent factors, fixed mask, source indices, index the change is at)``."""
    n = len(P)
    for i in (s, s + 1):
        if i == 0 or i == n - 1 or fixed[i]:
            continue
        if _vertical_error(P, i) <= DROP_VERTICAL_TOLERANCE_M:
            yield np.delete(P, i, axis=0), np.delete(k, i, axis=0), np.delete(fixed, i), np.delete(src, i), i
        u = P[i] - P[i - 1]
        v = P[i + 1] - P[i]
        u2, v2 = u[[0, 2]], v[[0, 2]]
        nu, nv = np.linalg.norm(u2), np.linalg.norm(v2)
        if nu < 1e-9 or nv < 1e-9:
            continue
        inward = v2 / nv - u2 / nu  # points to the inside of the corner
        m = np.linalg.norm(inward)
        if m < 1e-6:
            continue
        inward /= m
        for f in (0.25, 0.5, 0.75, 1.0):
            Q = P.copy()
            Q[i, 0] += inward[0] * f * tol
            Q[i, 2] += inward[1] * f * tol
            yield Q, k.copy(), fixed, src, i


def _as_tuples(points) -> list:
    if points and isinstance(points[0], dict):
        return [(p["x"], p["y"], p["z"]) for p in points]
    return list(points)


def fit_road_spline(points, width_m: float, fixed=None, tolerance_m: float | None = None) -> FittedSpline:
    """Fit explicit tangents (and drop or move points where needed) so that no segment of the
    road's spline bends tighter than ``MIN_RADIUS_PER_WIDTH * width_m``; ``bad_segments`` are
    those left tighter than ``CHECK_RADIUS_PER_WIDTH * width_m``. ``points`` are
    ``(x, y, z)`` tuples or ``{"x", "y", "z"}`` dicts in local metres; ``fixed`` marks points
    that must stay where they are. The first and last points are always kept.
    ``tolerance_m``: how far the curve may stray from the polyline (default from the width)."""
    points = _as_tuples(points)
    orig = np.asarray(points, dtype=float)
    lim = MIN_RADIUS_PER_WIDTH * float(width_m)
    keep = _dedupe(orig, 0.05) if len(orig) else []
    P = orig[keep]
    src = np.asarray(keep, dtype=int)  # each point's index in the polyline given
    fx = np.zeros(len(orig), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    fx = fx[keep] if len(keep) else fx
    if len(P) < 2:
        T = [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))] * len(P)
        return FittedSpline([tuple(map(float, p)) for p in P], T, limit_m=lim, fixed=list(map(bool, fx)))
    if tolerance_m is None:
        tolerance_m = min(max(DROP_TOLERANCE_M, DROP_TOLERANCE_PER_WIDTH * float(width_m)), DROP_TOLERANCE_MAX_M)
    tol = float(tolerance_m)
    kept = _Kept()
    k = _tune(P, np.ones((len(P), 2)), lim, kept=kept)
    dropped = moved = 0
    for _ in range(4 * len(P)):
        if len(P) <= 2:
            break
        Tin, Tout = kept.ask(_tangents, P, k)
        r = kept.ask(_min_radii, P, Tout, Tin)
        bad = np.nonzero(r < lim)[0]
        if not len(bad):
            break
        s = int(bad[np.argmin(r[bad])])
        best = None
        for cand, kind, fxc, srcc, at in _candidates(P, k, fx, src, s, tol):
            kq = _tune(cand, kind, lim, kept=kept)
            lo, hi = max(at - 3, 0), min(at + 3, len(cand) - 1)
            Qin, Qout = kept.ask(_tangents, cand, kq)
            rq = kept.ask(_min_radii, cand, Qout, Qin)
            window = rq[lo:hi]
            score = float(window.min()) if len(window) else math.inf
            if best is not None and not score > best[0] + 1e-9:
                continue  # not taken whatever its curve: the two checks below are not needed
            curve = np.concatenate([_sample(cand, Qout, Qin, j) for j in range(lo, hi)])
            # Both ways: the curve near the road, and the road's own points (the ones this
            # stretch replaces) near the curve, or dropping a hairpin's tip would pass.
            if _polyline_distance(curve, orig) > tol:
                continue
            if _polyline_distance(orig[srcc[lo]:srcc[hi] + 1], curve) > tol:
                continue
            if best is None or score > best[0] + 1e-9:
                best = (score, cand, kq, fxc, srcc, len(cand) < len(P))
        if best is None or best[0] <= float(r[s]) + 1e-9:
            break
        _, P, k, fx, src, was_drop = best
        dropped += was_drop
        moved += not was_drop
    k = _tune(P, k, lim, tol, kept)
    Tin, Tout = kept.ask(_tangents, P, k)
    r = kept.ask(_min_radii, P, Tout, Tin)
    bad = [int(i) for i in np.nonzero(r < CHECK_RADIUS_PER_WIDTH * float(width_m))[0]]
    return FittedSpline(
        points=[tuple(map(float, p)) for p in P],
        tangents=[(tuple(map(float, a)), tuple(map(float, b))) for a, b in zip(Tin, Tout)],
        bad_segments=bad,
        min_radius_m=float(r.min()) if len(r) else math.inf,
        limit_m=lim,
        points_dropped=dropped,
        points_moved=moved,
        fixed=list(map(bool, fx)),
    )


def auto_tangent_bad_segments(points, width_m: float) -> list[int]:
    """Segments the engine would build too tight with its own (Catmull-Rom) tangents."""
    points = _as_tuples(points)
    P = np.asarray(points, dtype=float)
    P = P[_dedupe(P, 1e-6)] if len(P) else P
    if len(P) < 2:
        return []
    Tin, Tout = catmull_rom_tangents(P)
    r = _min_radii(P, Tout, Tin)
    return [int(i) for i in np.nonzero(r < CHECK_RADIUS_PER_WIDTH * float(width_m))[0]]


def _turn(P: np.ndarray, i: int) -> float:
    """Plan-view turn at interior point i, radians (0 straight, pi a reversal)."""
    u = (P[i] - P[i - 1])[[0, 2]]
    v = (P[i + 1] - P[i])[[0, 2]]
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    return float(np.arccos(np.clip(u @ v / (nu * nv), -1.0, 1.0)))


def fit_road_pieces(points, width_m: float, fixed=None, tolerance_m: float | None = None,
                    _depth: int = 0) -> list[FittedSpline]:
    """``fit_road_spline``, and where a bend still cannot be opened up (a hairpin, a U-turn at
    the end of a service road), the road split at that bend into pieces that end there and share
    the point, each fitted again. A road end has no bend, so every piece is clean. Returns the
    pieces in order along the road; one piece when no split was needed."""
    fit = fit_road_spline(points, width_m, fixed, tolerance_m)
    if not fit.bad_segments or len(fit.points) <= 2 or _depth > 64:
        return [fit]
    P = np.asarray(fit.points, dtype=float)
    s = fit.bad_segments[0]
    ends = [i for i in (s, s + 1) if 0 < i < len(P) - 1]
    if not ends:
        return [fit]
    at = max(ends, key=lambda i: _turn(P, i))
    fx = fit.fixed
    first = fit_road_pieces(fit.points[: at + 1], width_m, fx[: at + 1], tolerance_m, _depth + 1)
    rest = fit_road_pieces(fit.points[at:], width_m, fx[at:], tolerance_m, _depth + 1)
    return first + rest


def expected_invalid_segments(points, tangents, width_m: float) -> list[int]:
    """The segments of a spline as written that the engine is expected to build invalid: its
    curve bends tighter than ``CHECK_RADIUS_PER_WIDTH`` x the built width.
    ``tangents``: per point ``(in, out)``, or ``None`` for a spline written without them (the
    engine's own Catmull-Rom tangents). The check behind ``import_manifest.json``'s
    ``road_spline_check`` (#589)."""
    points = _as_tuples(points)
    if len(points) < 2:
        return []
    if tangents is None:
        return auto_tangent_bad_segments(points, width_m)
    P = np.asarray(points, dtype=float)
    Tin = np.asarray([t[0] for t in tangents], dtype=float)
    Tout = np.asarray([t[1] for t in tangents], dtype=float)
    r = _min_radii(P, Tout, Tin)
    return [int(i) for i in np.nonzero(r < CHECK_RADIUS_PER_WIDTH * float(width_m))[0]]
