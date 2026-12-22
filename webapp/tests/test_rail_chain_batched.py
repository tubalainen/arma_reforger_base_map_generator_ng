"""The chaining search asks the line once per joint, not once per piece.

``_Line.nearest`` was a dozen small array operations per piece tried, 1.2
million times on a 16 km map. It now keeps the segments' own figures, finds
its window by bisection, and takes the points of every piece tried from one
joint in one call (``_lay_each``). The distances feed the cost that picks the
chain, so every float has to be the one the old computation gave: the old
computation is kept here as the reference.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.rail_track import RAIL_BRIDGE_KEY, RAIL_CHAIN_KEYS, RAIL_CROSSING_KEYS
from services import rail_track as rt
from services.rail_track import _Line


def _old_nearest(self, pts, s_hint: float, back: float = 60.0, ahead: float = 120.0):
    """``_Line.nearest`` as it was (commit 9277ca2), word for word."""
    lo = max(int(np.searchsorted(self.cum, s_hint - back)) - 1, 0)
    hi = min(int(np.searchsorted(self.cum, s_hint + ahead)) + 1, len(self.p) - 1)
    a = self.p[lo:hi]
    b = self.p[lo + 1:hi + 1]
    ab = b - a
    q = np.asarray(pts, dtype=np.float64)
    ap = q[:, None, :] - a[None, :, :]
    den = np.maximum((ab * ab).sum(1), 1e-12)
    t = np.clip((ap * ab[None]).sum(2) / den[None], 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    d = np.hypot(*(q[:, None, :] - proj).transpose(2, 0, 1))
    i = d.argmin(1)
    rows = np.arange(len(q))
    stations = self.cum[lo + i] + t[rows, i] * (self.cum[lo + i + 1] - self.cum[lo + i])
    return d[rows, i], stations


def _old_lay_each(line, pos, heading, s, options):
    """What ``_chain_segment`` did per option: ``_lay``, one at a time."""
    return [rt._lay(line, pos, heading, s, keys, kind, trim) for keys, kind, trim in options]


def _old_arc_points(pos, heading, end, heading_end, k: int = rt._SAMPLES_PER_PIECE):
    out = []
    d = math.dist(pos, end)
    turn = math.radians(heading_end - heading)
    for i in range(1, k + 1):
        t = i / k
        h = math.radians(heading) + turn * t / 2.0
        length = d * t if abs(turn) < 1e-9 else d * math.sin(turn * t / 2.0) / math.sin(turn / 2.0)
        out.append((pos[0] + length * math.sin(h), pos[1] + length * math.cos(h)))
    return out


@pytest.fixture
def old(monkeypatch):
    """Switch the module back to the old computation."""
    def switch():
        monkeypatch.setattr(_Line, "nearest", _old_nearest)
        monkeypatch.setattr(rt, "_lay_each", _old_lay_each)
        monkeypatch.setattr(rt, "arc_points", _old_arc_points)
    return switch


def _mapped_line(seed: int, length_m: float = 3000.0) -> list:
    """A line as OSM maps one: straights and curves of 400-2500 m radius,
    a vertex every 8-45 m on a curve and 30-200 m on a straight, a few
    centimetres of noise, and now and then a point mapped twice."""
    rng = np.random.default_rng(seed)
    x, z = rng.uniform(500.0, 30000.0, 2)
    h = rng.uniform(0, 2 * math.pi)
    pts = [(float(x), float(z))]
    done = 0.0
    while done < length_m:
        if rng.random() < 0.45:
            run, lo, hi, curv = rng.uniform(150.0, 900.0), 30.0, 200.0, 0.0
        else:
            run, lo, hi = rng.uniform(120.0, 700.0), 8.0, 45.0
            curv = (1.0 if rng.random() < 0.5 else -1.0) / rng.uniform(400.0, 2500.0)
        s = 0.0
        while s < run:
            d = float(rng.uniform(lo, hi))
            h += curv * d
            x += d * math.sin(h) + rng.normal(0, 0.04)
            z += d * math.cos(h) + rng.normal(0, 0.04)
            pts.append((float(x), float(z)))
            if rng.random() < 0.02:
                pts.append((float(x), float(z)))
            s += d
        done += run
    return pts


class TestNearest:
    @pytest.mark.parametrize("seed", range(6))
    def test_random_points_match_the_old_search_exactly(self, seed):
        line = _Line(_mapped_line(seed))
        rng = np.random.default_rng(50 + seed)
        on_a_vertex = inside_a_segment = short_window = 0
        for _ in range(400):
            s = float(rng.uniform(0.0, line.length))
            n = int(rng.integers(1, 60))
            st = np.clip(s + rng.uniform(-80.0, 150.0, n), 0.0, line.length)
            pts = np.column_stack([np.interp(st, line.cum, line.p[:, 0]),
                                   np.interp(st, line.cum, line.p[:, 1])])
            pts += rng.normal(0, rng.choice([0.0, 0.3, 5.0, 60.0]), pts.shape)
            want_d, want_s = _old_nearest(line, pts, s)
            got_d, got_s = line.nearest(pts, s)
            assert got_d.tolist() == want_d.tolist()
            assert got_s.tolist() == want_s.tolist()
            # The same from tuples, as ``_lay`` gives them.
            got_d, got_s = line.nearest([tuple(p) for p in pts.tolist()], s)
            assert got_d.tolist() == want_d.tolist() and got_s.tolist() == want_s.tolist()
            on_a_vertex += int(np.isin(want_s, line.cum).sum())
            inside_a_segment += int((~np.isin(want_s, line.cum)).sum())
            lo = np.searchsorted(line.cum, s - 60.0)
            short_window += int(np.searchsorted(line.cum, s + 120.0) - lo < len(line.cum) - 2)
        # The control: both ends of the clip were met, and a window was searched.
        assert on_a_vertex > 50 and inside_a_segment > 1000 and short_window > 300

    def test_a_point_between_two_segments_takes_the_first(self):
        """A tie: the corner of a line is the end of one segment and the
        start of the next. The first one wins, as before."""
        line = _Line([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (20.0, 10.0)])
        pts = [(12.0, -2.0), (10.0, 0.0), (8.0, 12.0), (10.0, 10.0), (0.0, 0.0), (20.0, 10.0)]
        want_d, want_s = _old_nearest(line, pts, 5.0)
        got_d, got_s = line.nearest(pts, 5.0)
        assert got_d.tolist() == want_d.tolist()
        assert got_s.tolist() == want_s.tolist()

    def test_a_line_of_one_segment_and_a_point_mapped_twice(self):
        for coords in ([(0.0, 0.0), (30.0, 40.0)],
                       [(0.0, 0.0), (10.0, 0.0), (10.0, 0.0), (20.0, 5.0)]):
            line = _Line(coords)
            pts = [(-5.0, 1.0), (10.0, 0.0), (11.0, 3.0), (40.0, 40.0)]
            for s in (0.0, 10.0, 15.0, line.length):
                want_d, want_s = _old_nearest(line, pts, s)
                got_d, got_s = line.nearest(pts, s)
                assert got_d.tolist() == want_d.tolist() and got_s.tolist() == want_s.tolist()


class TestArcPoints:
    def test_the_points_of_a_piece_are_the_same_floats(self):
        rng = np.random.default_rng(3)
        turning = 0
        for _ in range(5000):
            pos = tuple(rng.uniform(0, 30000, 2).tolist())
            heading = float(rng.uniform(-400, 400))
            piece = rt.RAIL_PIECES[str(rng.choice(RAIL_CHAIN_KEYS))]
            end, h2, _, _ = rt.step(pos, heading, piece)
            assert rt.arc_points(pos, heading, end, h2) == _old_arc_points(pos, heading, end, h2)
            turning += abs(h2 - heading) > 1.0
        assert turning > 1000
        assert rt.arc_points((1.0, 2.0), 30.0, (6.0, 9.0), 30.0) == _old_arc_points((1.0, 2.0), 30.0, (6.0, 9.0), 30.0)


class TestLayEach:
    def _options(self, rng):
        options = []
        if rng.random() < 0.4:
            options.append((RAIL_CROSSING_KEYS, "crossing", 0.0))
        if rng.random() < 0.4:
            options.append(((RAIL_BRIDGE_KEY,) * int(rng.integers(1, 4)), "bridge", 0.0))
        for key in RAIL_CHAIN_KEYS:
            options.append(((key,), None, 0.0))
        if rng.random() < 0.6:
            trim = float(rng.uniform(-2.0, 2.0))
            for key in RAIL_CHAIN_KEYS:
                if not key.startswith("curve_"):
                    options.append(((key,), None, trim))
        return options

    @pytest.mark.parametrize("seed", range(4))
    def test_every_option_from_a_joint_is_laid_as_one_at_a_time(self, seed, monkeypatch):
        line = _Line(_mapped_line(20 + seed))
        rng = np.random.default_rng(seed)
        cases = []
        for _ in range(300):
            s = float(rng.uniform(0.0, line.length))
            x, z = line.at(s)
            off = float(rng.choice([0.0, 0.2, 1.5, 6.0]))
            pos = (x + float(rng.normal(0, 1)) * off, z + float(rng.normal(0, 1)) * off)
            heading = line.heading(s + 5.0, 5.0) + float(rng.normal(0, 3.0))
            cases.append((pos, heading, s, self._options(rng)))
        got = [rt._lay_each(line, *case) for case in cases]
        monkeypatch.setattr(_Line, "nearest", _old_nearest)
        monkeypatch.setattr(rt, "arc_points", _old_arc_points)
        want = [_old_lay_each(line, *case) for case in cases]
        assert got == want
        # The control: single pieces, trimmed ones, crossing runs and bridge
        # runs were all laid, on and off the line.
        flat = [laid for case in want for laid in case]
        placed = [p for laid in flat for p in laid[0]]
        assert sum(1 for p in placed if p.anchor == "crossing") > 100
        assert sum(1 for p in placed if p.anchor == "bridge") > 100
        assert sum(1 for p in placed if p.anchor is None and p.kink_deg != 0.0) > 100
        assert sum(1 for p in placed if p.key.startswith("curve_")) > 1000
        assert len({laid[4] for laid in flat}) > 2000          # the costs differ
        assert max(laid[5] for laid in flat) > 5.0 and min(laid[5] for laid in flat) < 0.5

    def test_no_single_piece_is_no_search(self):
        line = _Line(_mapped_line(9, 600.0))
        options = [(RAIL_CROSSING_KEYS, "crossing", 0.0)]
        pos, heading = line.at(100.0), line.heading(105.0, 5.0)
        assert rt._lay_each(line, pos, heading, 100.0, options) == _old_lay_each(line, pos, heading, 100.0, options)
        assert rt._lay_each(line, pos, heading, 100.0, []) == []


class TestTheChainIsTheSame:
    @pytest.mark.parametrize("seed", [0, 4])
    def test_a_line_with_curves_a_crossing_and_a_bridge(self, seed, old):
        def line():
            tl = rt.TrackLine(line=_Line(_mapped_line(seed, 900.0)))
            tl.crossings = [260.0, 266.0]
            tl.bridges = [(520.0, 575.0)]
            return tl

        new = rt.chain_line(line())
        old()
        ref = rt.chain_line(line())
        assert new.pieces == ref.pieces
        assert new.gaps == ref.gaps
        assert len(ref.pieces) > 25
        assert any(p.anchor == "crossing" for p in ref.pieces)
        assert any(p.anchor == "bridge" for p in ref.pieces)

    def test_a_winding_line_gets_curves_and_trimmed_straights(self, old):
        def line():
            return rt.TrackLine(line=_Line(_mapped_line(2, 1500.0)))

        new = rt.chain_line(line())
        old()
        ref = rt.chain_line(line())
        assert new.pieces == ref.pieces and new.gaps == ref.gaps
        assert any(p.key.startswith("curve_") for p in ref.pieces)
        assert any(p.anchor is None and p.kink_deg != 0.0 for p in ref.pieces)
