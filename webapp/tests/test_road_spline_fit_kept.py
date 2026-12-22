"""The road fit answers a kernel asked twice with the same numbers once.

Opening up one tight bend tries up to ten changes to the road, and every trial tunes the whole
road again: most of what a trial works out was worked out for the trial before it. Each kernel
call is now kept per road by the bytes of its inputs (``_Kept``), and a trial that cannot be
taken skips its two distance checks. The optimiser's choices hang on float comparisons, so the
splines have to be the ones the old computation gave, to the last bit: the old ``_tune`` and
``fit_road_spline`` are kept here as the reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from services import road_spline_fit as rsf
from services.road_spline_fit import (
    CHECK_RADIUS_PER_WIDTH,
    DROP_TOLERANCE_M,
    DROP_TOLERANCE_MAX_M,
    DROP_TOLERANCE_PER_WIDTH,
    MIN_RADIUS_PER_WIDTH,
    _K_GRID,
    FittedSpline,
    _as_tuples,
    _candidates,
    _ctrl_metrics,
    _dedupe,
    _directions,
    _min_radii,
    _polyline_distance,
    _sample,
    _segment_deviation,
    _tangents,
    _turn,
)

FIXTURE = Path(__file__).parent / "fixtures" / "road_splines_karlstad_589.json"


# --- the old computation (commit 9277ca2), word for word --------------------------------------

def _old_tune(P, k, lim, tol=None):
    n = len(P)
    if n < 2:
        return k
    d = _directions(P)
    L = np.linalg.norm(P[1:] - P[:-1], axis=1)
    lin = np.concatenate([[L[0]], L])
    lout = np.concatenate([L, [L[-1]]])
    grid = np.asarray(_K_GRID)
    for _ in range(2):
        Tin, Tout = _tangents(P, k)
        r = _min_radii(P, Tout, Tin)
        dev = _segment_deviation(P, Tout, Tin)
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
                s = i - 1 if side == 0 else i
                if s < 0 or s > n - 2:
                    continue
                o = i if side == 0 else i - 1
                other_r = r[o] if 0 <= o <= n - 2 else math.inf
                other_dev = dev[o] if 0 <= o <= n - 2 else 0.0
                own, nb = (lin[i], lout[i]) if side == 0 else (lout[i], lin[i])
                mags = np.concatenate([grid * own, grid * nb])
                tang = d[i][None] * mags[:, None]
                ctrl = np.empty((len(mags), 4, 3))
                ctrl[:, 0], ctrl[:, 2] = P[s], P[s + 1]
                if side == 0:
                    ctrl[:, 1], ctrl[:, 3] = Tout[s], tang
                else:
                    ctrl[:, 1], ctrl[:, 3] = tang, Tin[s + 1]
                rs, ds = _ctrl_metrics(ctrl, s == 0, s == n - 2)
                m = np.minimum(np.minimum(rs, other_r), lim)
                dv = np.maximum(ds, other_dev)
                best = max(range(len(mags)), key=lambda g: (m[g], -dv[g]))
                k[i, side] = mags[best] / own if own > 1e-9 else 1.0
                if side == 0:
                    Tin[i] = tang[best]
                else:
                    Tout[i] = tang[best]
                r[s], dev[s] = rs[best], ds[best]
    return k


def _old_fit_road_spline(points, width_m, fixed=None, tolerance_m=None):
    points = _as_tuples(points)
    orig = np.asarray(points, dtype=float)
    lim = MIN_RADIUS_PER_WIDTH * float(width_m)
    keep = _dedupe(orig, 0.05) if len(orig) else []
    P = orig[keep]
    src = np.asarray(keep, dtype=int)
    fx = np.zeros(len(orig), dtype=bool) if fixed is None else np.asarray(fixed, dtype=bool)
    fx = fx[keep] if len(keep) else fx
    if len(P) < 2:
        T = [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))] * len(P)
        return FittedSpline([tuple(map(float, p)) for p in P], T, limit_m=lim, fixed=list(map(bool, fx)))
    if tolerance_m is None:
        tolerance_m = min(max(DROP_TOLERANCE_M, DROP_TOLERANCE_PER_WIDTH * float(width_m)), DROP_TOLERANCE_MAX_M)
    tol = float(tolerance_m)
    k = _old_tune(P, np.ones((len(P), 2)), lim)
    dropped = moved = 0
    for _ in range(4 * len(P)):
        if len(P) <= 2:
            break
        Tin, Tout = _tangents(P, k)
        r = _min_radii(P, Tout, Tin)
        bad = np.nonzero(r < lim)[0]
        if not len(bad):
            break
        s = int(bad[np.argmin(r[bad])])
        best = None
        for cand, kind, fxc, srcc, at in _candidates(P, k, fx, src, s, tol):
            kq = _old_tune(cand, kind, lim)
            lo, hi = max(at - 3, 0), min(at + 3, len(cand) - 1)
            Qin, Qout = _tangents(cand, kq)
            rq = _min_radii(cand, Qout, Qin)
            window = rq[lo:hi]
            score = float(window.min()) if len(window) else math.inf
            curve = np.concatenate([_sample(cand, Qout, Qin, j) for j in range(lo, hi)])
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
    k = _old_tune(P, k, lim, tol)
    Tin, Tout = _tangents(P, k)
    r = _min_radii(P, Tout, Tin)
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


def _old_fit_road_pieces(points, width_m, fixed=None, tolerance_m=None, _depth=0):
    fit = _old_fit_road_spline(points, width_m, fixed, tolerance_m)
    if not fit.bad_segments or len(fit.points) <= 2 or _depth > 64:
        return [fit]
    P = np.asarray(fit.points, dtype=float)
    s = fit.bad_segments[0]
    ends = [i for i in (s, s + 1) if 0 < i < len(P) - 1]
    if not ends:
        return [fit]
    at = max(ends, key=lambda i: _turn(P, i))
    fx = fit.fixed
    first = _old_fit_road_pieces(fit.points[: at + 1], width_m, fx[: at + 1], tolerance_m, _depth + 1)
    rest = _old_fit_road_pieces(fit.points[at:], width_m, fx[at:], tolerance_m, _depth + 1)
    return first + rest


# --- roads -------------------------------------------------------------------------------------

def _mapped_road(rng) -> tuple[list, float, list]:
    """A road as OSM maps one: mostly gentle, with sharp corners, short segments beside long
    ones and now and then a hairpin; a point here and there held (a bridge deck's edge)."""
    n = int(rng.integers(3, 22))
    x, z = rng.uniform(100.0, 16000.0, 2)
    h = rng.uniform(0, 2 * math.pi)
    pts = [(float(x), float(rng.uniform(20, 60)), float(z))]
    for _ in range(n):
        kind = rng.random()
        if kind < 0.8:
            h += rng.normal(0, 0.15)
        elif kind < 0.96:
            h += rng.choice([-1, 1]) * rng.uniform(0.6, 1.8)
        else:
            h += rng.choice([-1, 1]) * rng.uniform(2.4, 3.1)
        d = float(rng.choice([rng.uniform(0.5, 4.0), rng.uniform(4.0, 25.0), rng.uniform(25.0, 120.0)]))
        x += d * math.sin(h)
        z += d * math.cos(h)
        y = pts[-1][1] + float(rng.normal(0, 0.02 * d)) * float(rng.random() < 0.5)
        pts.append((float(x), y, float(z)))
    width = float(rng.choice([3.0, 4.5, 6.0, 9.0, 12.0]))
    fixed = [bool(v) for v in rng.random(len(pts)) < 0.05]
    return pts, width, fixed


def _as_written(fits) -> list:
    return [(f.points, f.tangents, f.bad_segments, f.min_radius_m, f.limit_m,
             f.points_dropped, f.points_moved, f.fixed) for f in fits]


class TestTheFitIsTheSame:
    def test_the_karlstad_census_is_fitted_to_the_same_floats(self):
        roads = json.loads(FIXTURE.read_text(encoding="utf-8"))["roads"]
        dropped = moved = split = 0
        for r in roads:
            want = _old_fit_road_pieces(r["points"], r["width_m"])
            assert _as_written(rsf.fit_road_pieces(r["points"], r["width_m"])) == _as_written(want)
            dropped += sum(f.points_dropped for f in want)
            moved += sum(f.points_moved for f in want)
            split += len(want) > 1
        # The control: the census is the roads that needed the fit, and points went and moved.
        assert len(roads) == 90 and dropped >= 4 and moved >= 10
        assert all(rsf.auto_tangent_bad_segments(r["points"], r["width_m"]) for r in roads)

    @pytest.mark.parametrize("seed", range(3))
    def test_mapped_roads_with_held_points_are_fitted_to_the_same_floats(self, seed):
        rng = np.random.default_rng(seed)
        dropped = moved = split = held = tight = 0
        for _ in range(14):
            pts, width, fixed = _mapped_road(rng)
            want = _old_fit_road_pieces(pts, width, fixed)
            assert _as_written(rsf.fit_road_pieces(pts, width, fixed)) == _as_written(want)
            dropped += sum(f.points_dropped for f in want)
            moved += sum(f.points_moved for f in want)
            split += len(want) > 1
            held += any(fixed)
            tight += bool(rsf.auto_tangent_bad_segments(pts, width))
        assert dropped >= 3 and moved >= 1 and split >= 3 and held >= 3 and tight >= 8, (dropped, moved, split, held, tight)

    def test_a_given_tolerance_is_fitted_the_same(self):
        rng = np.random.default_rng(11)
        for _ in range(8):
            pts, width, fixed = _mapped_road(rng)
            tol = float(rng.uniform(0.3, 4.0))
            assert _as_written(rsf.fit_road_pieces(pts, width, None, tol)) \
                == _as_written(_old_fit_road_pieces(pts, width, None, tol))


class TestKept:
    def _road(self):
        rng = np.random.default_rng(5)
        P = np.cumsum(rng.uniform(-20, 20, (12, 3)), axis=0)
        return P, rng.uniform(0.1, 1.0, (12, 2))

    def test_a_kernel_asked_again_gives_what_it_gave(self):
        P, k = self._road()
        kept = rsf._Kept()
        Tin, Tout = _tangents(P, k)
        for _ in range(2):
            got = kept.ask(_tangents, P, k)
            assert got[0].tolist() == Tin.tolist() and got[1].tolist() == Tout.tolist()
            assert kept.ask(_min_radii, P, Tout, Tin).tolist() == _min_radii(P, Tout, Tin).tolist()
            assert kept.ask(_segment_deviation, P, Tout, Tin).tolist() == _segment_deviation(P, Tout, Tin).tolist()
            assert kept.ask(_directions, P).tolist() == _directions(P).tolist()
        assert len(kept) == 4

    def test_what_a_caller_writes_into_its_answer_stays_its_own(self):
        """``_tune`` updates the tangents and radii it is given, in place."""
        P, k = self._road()
        kept = rsf._Kept()
        Tin, Tout = kept.ask(_tangents, P, k)
        r = kept.ask(_min_radii, P, Tout, Tin)
        want_t, want_r = Tin.tolist(), r.tolist()
        Tin[:] = 0.0
        r[:] = -1.0
        again = kept.ask(_tangents, P, k)
        assert again[0].tolist() == want_t
        assert kept.ask(_min_radii, P, again[1], again[0]).tolist() == want_r

    def test_another_number_another_shape_or_another_flag_is_another_answer(self):
        P, k = self._road()
        kept = rsf._Kept()
        kept.ask(_directions, P)
        Q = P.copy()
        Q[3, 0] = np.nextafter(Q[3, 0], np.inf)
        kept.ask(_directions, Q)
        kept.ask(_directions, P[:6])
        assert len(kept) == 3
        ctrl = np.cumsum(np.random.default_rng(2).uniform(-5, 5, (18, 4, 3)), axis=1)
        ctrl[:, 1] = 0.0                      # zero speed at the start: a cusp, unless it is an end
        inside = kept.ask(_ctrl_metrics, ctrl, False, False)
        at_end = kept.ask(_ctrl_metrics, ctrl, True, False)
        assert inside[0].tolist() == _ctrl_metrics(ctrl, False, False)[0].tolist()
        assert at_end[0].tolist() == _ctrl_metrics(ctrl, True, False)[0].tolist()
        assert inside[0].tolist() != at_end[0].tolist()

    def test_it_forgets_before_it_grows_past_its_limit(self, monkeypatch):
        monkeypatch.setattr(rsf._Kept, "MAX_BYTES", 2000)
        P, _ = self._road()
        kept = rsf._Kept()
        for j in range(40):
            Q = P.copy()
            Q[0, 0] += j
            assert kept.ask(_directions, Q).tolist() == _directions(Q).tolist()
            assert kept.held <= 2000
        assert 0 < len(kept) < 40
