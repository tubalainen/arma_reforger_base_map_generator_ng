"""#905: a Lake Generator lays exactly its ring's water only when each side
of the ring runs strictly one way in x.

Measured in Workbench 1.9.0.42 (2026-12-31, contract 11.92): two
neighbouring points on one written x lose water (a square along the axes
got none), and a ring that turns back in x can get a hollow filled (100 m2
of water over a headland on a real lake). A ring cut into pieces that each
run one way got exactly its water.

The guard here reads the layer's text, as Workbench does: the written x of
every spline with a Lake Generator, the ``coords`` its pieces share, and
the points two pieces have in common.
"""
from __future__ import annotations

import math
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.lakes import (  # noqa: E402
    LAKE_GENERATOR_MAX_WRITTEN_POINTS,
    LAKE_GENERATOR_PATH,
    LAKE_RING_CUT_MIN_DX_M,
    LAKE_RING_CUT_PIN_M,
    LAKE_RING_MAX_POINTS,
    LAKE_RING_PART_MAX_M,
    LAKE_RING_PART_STEP_M,
)
from services import lake_monotone  # noqa: E402
from services.closed_spline import drawn_curve, ring_crossings  # noqa: E402
from services.lake_monotone import (  # noqa: E402
    dress_pieces, grade_pieces, halve, monotone_pieces, one_way, part_cuts, part_equal_x, pin_cuts,
    simple_pieces, simple_seam, split_one_way,
)

WATER = 6.75


def _dicts(xz):
    return [{"x": float(x), "y": WATER, "z": float(z)} for x, z in xz]


def _xz(ring):
    return [(p["x"], p["z"]) for p in ring]


def _u(turn_deg=0.0, centre=(500.0, 500.0)):
    """A U of eight points, 6 x 9.3 m with a notch 2.6 x 4.5 m, as the test
    ring whose notch Workbench filled."""
    pts = [(-4.65, -3.0), (4.65, -3.0), (4.65, 3.0), (1.3, 3.0), (1.3, -1.5), (-1.3, -1.5), (-1.3, 3.0), (-4.65, 3.0)]
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    return [(centre[0] + x * c - z * s, centre[1] + x * s + z * c) for x, z in pts]


def _bays(points=60, radius=120.0, lobes=7, swing=30.0, centre=(1500.0, 1500.0), turn=0.1):
    """A lake with ``lobes`` bays: its shore turns back in x many times.
    Turned ``turn`` radians, so that no two points mirror each other
    across the x axis (a circle of 31 points starting due east has its two
    westmost points on one x)."""
    out = []
    for k in range(points):
        a = turn + 2.0 * math.pi * k / points
        r = radius + swing * math.sin(lobes * a)
        out.append((centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)))
    return out


SQUARE = [(100.0, 100.0), (106.0, 100.0), (106.0, 106.0), (100.0, 106.0)]


# --- one_way ---------------------------------------------------------------


class TestOneWay:
    def test_a_convex_ring_in_general_position_runs_one_way(self):
        assert one_way([0, 4, 9, 7, 2])

    def test_neighbours_on_one_x_do_not(self):
        assert not one_way([0, 6, 6, 0])          # the square along the axes
        assert not one_way([0, 3, 6, 6, 3, 1])    # one north-south edge

    def test_a_ring_that_turns_back_does_not(self):
        assert not one_way([0, 5, 3, 8, 6, 2])

    def test_the_same_x_on_points_that_are_not_neighbours_is_fine(self):
        # Workbench: a hexagon with two such points got exactly its water.
        assert one_way([0, 3, 6, 9, 6, 3])

    def test_two_points_on_the_lowest_x_fail_when_they_are_not_one_end(self):
        assert not one_way([0, 5, 0, 5, 9])


# --- parting neighbours ----------------------------------------------------


class TestPartingEqualX:
    def _mm(self, xz, origin=(100.0, 100.0)):
        return [(round((x - origin[0]) * 1000), round((z - origin[1]) * 1000)) for x, z in xz]

    def test_the_square_along_the_axes_comes_out_one_way(self):
        pts, moved = part_equal_x(self._mm(SQUARE), 10, 50)
        assert moved == 2
        assert one_way([x for x, _ in pts])
        assert all(abs(a[0] - b[0]) <= 10 and a[1] == b[1] for a, b in zip(pts, self._mm(SQUARE)))

    def test_no_neighbours_share_an_x_afterwards(self):
        for ring in (SQUARE, _u(), _u(90.0), [(0, 0), (8, 0), (8, 4), (4, 4), (4, 8), (0, 8)]):
            pts, _ = part_equal_x(self._mm(ring, (0.0, 0.0)), 10, 50)
            assert all(pts[k][0] != pts[k - 1][0] for k in range(len(pts)))
            assert Polygon(pts).is_valid

    def test_a_run_is_spread_the_way_the_ring_was_going(self):
        # Rising in x into a north-south edge of four points, and on.
        ring = [(0, 0), (5000, -1000), (9000, 0), (9000, 1000), (9000, 2000), (9000, 3000), (12000, 4000), (4000, 9000)]
        pts, moved = part_equal_x(ring, 10, 50)
        xs = [x for x, _ in pts[2:6]]
        assert xs == sorted(xs) and len(set(xs)) == 4 and moved == 3
        assert pts[1][0] < xs[0] and xs[-1] < pts[6][0]
        # It made no turn back in x: the ring ran one way before but for
        # the edge, and does now.
        assert one_way([x for x, _ in pts])

    def test_a_run_with_no_room_ahead_is_spread_backwards(self):
        # The next point is 2 mm on: three points cannot go forward 1 cm each.
        ring = [(0, 0), (9000, -500), (9000, 1000), (9000, 2000), (9002, 3000), (12000, 4000), (4000, 9000)]
        pts, _ = part_equal_x(ring, 10, 50)
        xs = [x for x, _ in pts[1:5]]
        assert xs == sorted(xs) and len(set(xs)) == 4
        assert one_way([x for x, _ in pts])

    def test_a_long_run_moves_five_centimetres_at_the_most(self):
        # A shore cut by the map's east edge and graded: 30 points on one x.
        n = 30
        ring = [(0, 0), (50000, 0)] + [(50000, 1000 * k) for k in range(1, n)] + [(0, 1000 * n)]
        pts, moved = part_equal_x(ring, 10, 50)
        assert all(pts[k][0] != pts[k - 1][0] for k in range(len(pts)))
        assert max(abs(a[0] - b[0]) for a, b in zip(pts, ring)) <= 50
        assert moved >= n - 1

    def test_a_ring_with_no_such_neighbours_is_left_alone(self):
        ring = self._mm(_u(5.0), (0.0, 0.0))
        assert part_equal_x(ring, 10, 50) == (ring, 0)


# --- cutting ---------------------------------------------------------------


def _mm_ring(xz):
    return [(round(x * 1000), round(z * 1000)) for x, z in xz]


class TestCutting:
    @pytest.mark.parametrize("turn", [5.0, 50.0, 95.0, 140.0, 185.0, 230.0, 275.0, 320.0])
    def test_a_u_is_cut_into_pieces_that_run_one_way(self, turn):
        ring = _mm_ring(_u(turn))
        assert not one_way([x for x, _ in ring]), "the scene turns back in x"
        pieces = split_one_way(ring, 10)
        assert len(pieces) >= 2
        assert all(one_way([x for x, _ in p]) for p in pieces)

    def test_the_pieces_are_the_ring_no_more_and_no_less(self):
        ring = _mm_ring(_bays())
        pieces = split_one_way(ring, 10)
        assert len(pieces) >= 4
        polys = [Polygon(p) for p in pieces]
        whole = unary_union(polys)
        assert whole.symmetric_difference(Polygon(ring)).area < 1e-3       # mm2
        assert sum(p.area for p in polys) == pytest.approx(Polygon(ring).area, rel=1e-12)
        # No point is added, none is lost.
        assert {q for p in pieces for q in p} == set(ring)

    def test_two_pieces_meet_along_a_whole_edge(self):
        ring = _mm_ring(_bays())
        outline = Polygon(ring).exterior
        seen: dict = {}
        for piece in split_one_way(ring, 10):
            for a, b in zip(piece, piece[1:] + piece[:1]):
                seen[frozenset((a, b))] = seen.get(frozenset((a, b)), 0) + 1
        assert set(seen.values()) == {1, 2}
        for edge, count in seen.items():
            a, b = tuple(edge)
            on_shore = outline.distance(Point((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)) < 1e-6
            assert on_shore == (count == 1)

    def test_a_cut_never_joins_two_points_close_in_x(self):
        ring = _mm_ring(_bays(points=90, lobes=11))
        for piece in split_one_way(ring, 10):
            for a, b in zip(piece, piece[1:] + piece[:1]):
                assert abs(a[0] - b[0]) >= 1
                if frozenset((a, b)) not in {frozenset(e) for e in zip(ring, ring[1:] + ring[:1])}:
                    assert abs(a[0] - b[0]) >= 10

    def test_a_cut_goes_round_a_spit_not_through_it(self):
        """A bay from the east ends at V; the point of the ring nearest V
        to its west is on the far side of a spit of land. The cut goes to
        the nearest point it can reach through water."""
        v, far_side, tip = (12000, 5000), (9850, 5000), (10100, 8000)
        ring = [
            (0, 0), (9800, 0), far_side, (9900, 8000), tip, (10200, 0), (20000, 0),
            (20500, 3000), v, (20500, 7000), (20000, 10000), (500, 10000),
        ]
        assert Polygon(ring).is_valid
        assert math.dist(v, far_side) < math.dist(v, tip), "the scene's nearest point is behind the spit"
        pieces = split_one_way(ring, 10)
        assert len(pieces) == 2 and all(one_way([x for x, _ in p]) for p in pieces)
        polys = [Polygon(p) for p in pieces]
        assert all(p.is_valid for p in polys)
        assert sum(p.area for p in polys) == pytest.approx(Polygon(ring).area, rel=1e-12)
        assert all(v in p and tip in p for p in pieces), "the cut runs from the bay's end to the spit's tip"

    def test_a_cut_passes_over_a_point_millimetres_beyond_the_turn(self):
        """The two points nearest V are 3 and 4 mm west of it in x: a cut
        to either would write neighbours that all but share an x."""
        v = (5000, 5000)
        ring = [(-6000, 5000), (4996, 1000), (9000, 1000), v, (9000, 9000), (4997, 9000)]
        assert Polygon(ring).is_valid and not one_way([x for x, _ in ring])
        pieces = split_one_way(ring, 10)
        assert len(pieces) == 2 and all(one_way([x for x, _ in p]) for p in pieces)
        assert all(v in p and (-6000, 5000) in p for p in pieces)
        for piece in pieces:
            assert min(abs(a[0] - b[0]) for a, b in zip(piece, piece[1:] + piece[:1])) >= 10

    def test_a_ring_that_runs_one_way_is_one_piece(self):
        ring = _mm_ring(_bays(lobes=0, swing=0.0, points=31))
        assert one_way([x for x, _ in ring])
        assert split_one_way(ring, 10) == [ring]


# --- the pieces as Workbench draws them -------------------------------------


def _edges(ring):
    return [math.dist(a, b) for a, b in zip(ring, ring[1:] + ring[:1])]


class TestGradingTheCuts:
    """A cut is a long straight edge between the shore's short ones. The
    spline is drawn as a curve through its points; a long edge beside a
    short one swings wide, or crosses the ring."""

    # Two pieces that share the cut (0, 0)-(60000, 3000): one with a 1 m
    # edge at the cut's west end, one with long edges only.
    NORTH = [(0, 0), (60000, 3000), (59000, 30000), (-800, 600)]
    SOUTH = [(60000, 3000), (0, 0), (20000, -40000), (61000, -30000)]

    def _cut_points(self, ring):
        """The points of ``ring`` on the cut, in order from its west end."""
        on = [p for p in ring if abs(p[1] - p[0] * 0.05) <= 1 and 0 <= p[0] <= 60000]
        return sorted(on)

    def test_a_cut_gets_the_same_points_in_both_its_pieces(self):
        north, south = grade_pieces([self.NORTH, self.SOUTH], 3.0, 124)
        cut = self._cut_points(north)
        assert len(cut) > 4, "the cut was graded"
        assert cut == self._cut_points(south)
        # Away from the 1 m edge the stretches grow, 3 times at the most.
        steps = [math.dist(a, b) for a, b in zip(cut, cut[1:])]
        assert steps[0] <= 3.0 * 1000.0 + 2.0
        assert all(b <= 3.0 * a + 2.0 for a, b in zip(steps, steps[1:]))

    def test_no_edge_is_over_three_times_a_graded_one_beside_it(self):
        for ring in grade_pieces([self.NORTH, self.SOUTH], 3.0, 124):
            lengths = _edges(ring)
            cut = set(self._cut_points(ring))
            for k, p in enumerate(ring):
                q = ring[(k + 1) % len(ring)]
                if p in cut and q in cut:
                    assert lengths[k] <= 3.0 * lengths[k - 1] + 2.0
                    assert lengths[k] <= 3.0 * lengths[(k + 1) % len(ring)] + 2.0

    def test_grading_moves_no_water(self):
        graded = grade_pieces([self.NORTH, self.SOUTH], 3.0, 124)
        for before, after in zip((self.NORTH, self.SOUTH), graded):
            assert set(before) <= set(after)
            # (A point on the millimetre is under a millimetre off its edge.)
            assert Polygon(after).symmetric_difference(Polygon(before)).area < 1.0 * Polygon(before).length
        # The pieces still meet along the cut: nothing of one lies over
        # the other, and nothing between them is bare.
        north, south = (Polygon(r) for r in graded)
        assert north.intersection(south).area == 0.0
        whole = Polygon(self.NORTH).union(Polygon(self.SOUTH))
        assert whole.difference(north.union(south)).area < 1.0 * whole.length

    def test_a_graded_cut_still_runs_one_way_in_x(self):
        # A cut all but north-south: 3 mm in x over 40 m, so there are
        # two millimetres to put points on, and the first point belongs
        # 3 m along it, a quarter of a millimetre in.
        west = [(0, 0), (3, 40000), (-30000, 41000), (-1000, 300)]
        east = [(3, 40000), (0, 0), (30000, -1000), (31000, 40500)]
        for ring in grade_pieces([west, east], 3.0, 124):
            on = [p for p in ring if 0 <= p[0] <= 3 and 0 <= p[1] <= 40000]
            xs = [p[0] for p in sorted(on, key=lambda p: p[1])]
            assert xs == [0, 1, 2, 3]
            assert one_way([x for x, _ in ring])

    def test_no_piece_is_taken_over_the_cap(self):
        graded = grade_pieces([self.NORTH, self.SOUTH], 3.0, 6)
        assert max(len(r) for r in graded) <= 6
        assert self._cut_points(graded[0]) == self._cut_points(graded[1])

    def test_one_piece_alone_is_left_as_it_is(self):
        assert grade_pieces([self.NORTH], 3.0, 124) == [self.NORTH]


def _drawn(ring):
    """The area inside the curve Workbench draws through ``ring``."""
    return Polygon(drawn_curve(list(ring) + [ring[0]], 32)).buffer(0)


def _doubled(pieces):
    """Square metres that lie inside the drawn curve of two of ``pieces``
    (millimetres): what the in-game map would fill twice."""
    curves = [_drawn(ring) for ring in pieces]
    return sum(a.intersection(b).area for k, a in enumerate(curves) for b in curves[k + 1:]) / 1e6


class TestPinningTheCuts:
    """The in-game map fills a lake from each spline's drawn curve. At the
    end of a cut its two pieces come in along different shores, and their
    curves part along the cut's first stretch."""

    NORTH = TestGradingTheCuts.NORTH
    SOUTH = TestGradingTheCuts.SOUTH
    PIN = 5000.0

    def test_each_end_of_a_cut_gets_a_point_in_both_its_pieces(self):
        (north, south), _ = pin_cuts([self.NORTH, self.SOUTH], self.PIN, 124)
        for end in ((0, 0), (60000, 3000)):
            for ring in (north, south):
                k = ring.index(end)
                near = [ring[k - 1], ring[(k + 1) % len(ring)]]
                on_cut = [p for p in near if abs(p[1] - p[0] * 0.05) <= 1 and 0 < p[0] < 60000]
                assert len(on_cut) == 1
                assert math.dist(end, on_cut[0]) == pytest.approx(self.PIN, abs=1.5)
        added = lambda ring, was: sorted(set(ring) - set(was))  # noqa: E731
        on_cut = [p for p in added(north, self.NORTH) if abs(p[1] - p[0] * 0.05) <= 1]
        assert len(on_cut) == 2 and on_cut == [p for p in added(south, self.SOUTH) if abs(p[1] - p[0] * 0.05) <= 1]

    def test_the_shore_beside_a_cut_is_pinned_too(self):
        (north, south), fresh = pin_cuts([self.NORTH, self.SOUTH], self.PIN, 124)
        # NORTH's shore edge at the cut's west end is 1 m: left as it is,
        # and graded from. Its other three shore edges at the cut's ends,
        # and SOUTH's, are long: a point 5 m along each.
        assert len(north) == len(self.NORTH) + 2 + 1
        assert len(south) == len(self.SOUTH) + 2 + 2
        assert frozenset(((0, 0), (-800, 600))) in fresh
        for ring in (north, south):
            for end in ((0, 0), (60000, 3000)):
                k = ring.index(end)
                for other in (ring[k - 1], ring[(k + 1) % len(ring)]):
                    assert math.dist(end, other) <= self.PIN + 1.5
                    assert frozenset((end, other)) in fresh

    def test_a_cut_under_twice_the_distance_is_left_for_the_grading(self):
        west = [(0, 0), (9000, 500), (8000, 30000), (-500, 28000)]
        east = [(9000, 500), (0, 0), (500, -30000), (9500, -29000)]
        (a, b), fresh = pin_cuts([west, east], self.PIN, 124)
        assert a.index((9000, 500)) - a.index((0, 0)) == 1, "no point on the cut"
        assert frozenset(((0, 0), (9000, 500))) in fresh

    def test_pinning_moves_no_water_and_keeps_every_piece_one_way(self):
        pinned, _ = pin_cuts([self.NORTH, self.SOUTH], self.PIN, 124)
        for before, after in zip((self.NORTH, self.SOUTH), pinned):
            assert set(before) <= set(after)
            assert Polygon(after).symmetric_difference(Polygon(before)).area < 1.0 * Polygon(before).length
            assert one_way([x for x, _ in after])

    def test_a_full_piece_gets_no_point(self):
        pinned, _ = pin_cuts([self.NORTH, self.SOUTH], self.PIN, 4)
        assert pinned == [self.NORTH, self.SOUTH]

    def test_the_two_curves_keep_together_along_a_pinned_cut(self):
        graded = grade_pieces([self.NORTH, self.SOUTH], 3.0, 124)
        pinned, fresh = pin_cuts([self.NORTH, self.SOUTH], self.PIN, 124)
        pinned = grade_pieces(pinned, 3.0, 124, fresh)
        assert _doubled(graded) > 20.0, "graded alone, the curves lie 28 m2 over each other"
        assert _doubled(pinned) < _doubled(graded) / 10.0

    def test_lakes_with_bays_are_drawn_closer_to_one_area(self):
        for lobes, swing, points in ((11, 80.0, 124), (7, 30.0, 60)):
            bare = split_one_way(_mm_ring(_bays(points=points, lobes=lobes, swing=swing)), 10)
            graded = grade_pieces(bare, 3.0, 124)
            dressed, crossing = dress_pieces(bare, self.PIN, 3.0, 124)
            assert crossing == 0
            assert _doubled(graded) > 100.0
            assert _doubled(dressed) < _doubled(graded) / 5.0


class TestHalvingAFullPiece:
    """The open body of a lake with many bays has every one of their cuts
    on it. A cut is pinned and graded in both its pieces or in neither, so
    a body with no room left keeps points from all of them."""

    def test_a_piece_is_cut_in_two_that_each_run_one_way(self):
        ring = _mm_ring(_bays(lobes=0, swing=0.0, points=40))
        halves = halve(ring, 10)
        assert halves and len(halves) == 2
        assert all(one_way([x for x, _ in half]) for half in halves)
        assert min(len(half) for half in halves) >= len(ring) / 3.0
        a, b = (Polygon(half) for half in halves)
        assert a.intersection(b).area == 0.0
        assert a.union(b).symmetric_difference(Polygon(ring)).area < 1.0
        # Along its shortest even diagonal: nothing of the ring is added.
        assert set(halves[0]) | set(halves[1]) == set(ring)

    def test_the_cut_stays_inside_the_piece(self):
        # A crescent: the straight line between most of its points leaves it.
        outer = [(round(100000 * math.cos(a)), round(100000 * math.sin(a))) for a in (0.31 + k * 0.2 for k in range(12))]
        inner = [(round(80000 * math.cos(a)), round(80000 * math.sin(a))) for a in (0.31 + k * 0.2 for k in range(11, -1, -1))]
        ring = outer + inner
        assert one_way([x for x, _ in ring])
        halves = halve(ring, 10)
        assert halves
        a, b = (Polygon(half) for half in halves)
        assert a.is_valid and b.is_valid and a.intersection(b).area == 0.0
        assert a.union(b).symmetric_difference(Polygon(ring)).area < 1.0

    def test_a_piece_too_small_is_left(self):
        assert halve([(0, 0), (1000, 10), (900, 1000), (10, 900)], 10) is None

    @pytest.mark.parametrize("lobes,swing,radius", [(23, 40.0, 400.0), (20, 150.0, 1200.0)])
    def test_no_piece_of_a_lake_with_many_bays_comes_out_full(self, lobes, swing, radius, monkeypatch):
        ring = _bays(points=124, lobes=lobes, swing=swing, radius=radius)

        def crossing(got):
            return sum(
                1 for r in got.rings
                if ring_crossings([(round((p["x"] - got.origin["x"]) * 1000), round((p["z"] - got.origin["z"]) * 1000)) for p in r])
            )

        got = monotone_pieces(_dicts(ring), "Lake_Many")
        assert got.turning == 0
        assert max(len(r) for r in got.rings) < LAKE_RING_MAX_POINTS
        assert crossing(got) == 0
        whole = unary_union([Polygon(_xz(r)) for r in got.rings])
        assert whole.symmetric_difference(Polygon(ring)).area < 0.001 * Polygon(ring).length
        # The control: with the body left whole it fills up, its cuts go
        # ungraded and the pieces' curves cross.
        monkeypatch.setattr(lake_monotone, "halve", lambda *a: None)
        whole_body = monotone_pieces(_dicts(ring), "Lake_Many")
        assert max(len(r) for r in whole_body.rings) == LAKE_RING_MAX_POINTS
        assert len(whole_body.rings) < len(got.rings)
        assert crossing(whole_body) >= 5


class TestTheSeam:
    """The closing point a spline is written with is a control point of
    its own: where a piece starts shapes the curve drawn through it."""

    def _pieces(self):
        # Lakes with deep bays, cut and graded: sharp corners between a
        # cut and the shore.
        out = []
        for lobes, swing, points in ((11, 80.0, 124), (13, 100.0, 124), (17, 110.0, 124)):
            ring = _mm_ring(_bays(points=points, lobes=lobes, swing=swing))
            out.append(grade_pieces(split_one_way(ring, 10), 3.0, 124))
        return out

    def test_a_piece_is_started_where_its_curve_is_simple(self):
        cured = 0
        for pieces in self._pieces():
            for ring in pieces:
                if not ring_crossings(ring):
                    continue
                turned, ok = simple_seam(ring)
                if not ok:
                    continue
                cured += 1
                assert not ring_crossings(turned)
                k = ring.index(turned[0])
                assert k and turned == ring[k:] + ring[:k], "the same ring, started elsewhere"
        assert cured >= 3, "the scenes have pieces a new start cures"

    def test_a_simple_ring_is_left_as_it_is(self):
        ring = _mm_ring(_bays(lobes=0, swing=0.0, points=31))
        assert simple_seam(ring) == (ring, True)

    def test_no_piece_is_left_with_a_curve_that_crosses_itself(self):
        crossing = stubborn = 0
        for pieces in self._pieces():
            crossing += sum(1 for ring in pieces if ring_crossings(ring))
            stubborn += sum(1 for ring in pieces if not simple_seam(ring)[1])
            out, left = pieces, 0
            for _ in range(9):
                out, left, made = simple_pieces(grade_pieces(out, 3.0, 124, made if _ else None), 124)
                if not made:
                    break
            assert left == 0 and not any(ring_crossings(ring) for ring in out)
            # The same pieces, the same water, each still one way in x.
            assert len(out) == len(pieces)
            for before, after in zip(pieces, out):
                assert set(before) <= set(after)
                assert Polygon(after).symmetric_difference(Polygon(before)).area < 1.0 * Polygon(before).length
                assert one_way([x for x, _ in after])
        assert crossing >= 5, "the scenes have curves that cross themselves"
        assert stubborn >= 1, "and one that no start cures: its edges are halved"


class TestUntanglingInRounds:
    """A curve loops where a short edge meets a long one. Halving the
    edges that cross makes one of them shorter: the long edge beside it
    has to be graded before the next round, or the loop grows."""

    def test_a_round_gives_the_edges_it_made(self):
        crossing = 0
        for lobes, swing in ((13, 100.0), (17, 110.0)):
            bare = split_one_way(_mm_ring(_bays(points=124, lobes=lobes, swing=swing)), 10)
            out, left, made = simple_pieces(bare, 124)
            crossing += left
            assert bool(made) == bool(left)
            added = {p for ring in out for p in ring} - {p for ring in bare for p in ring}
            assert {p for edge in made for p in edge} >= added
            for edge in made:
                a, b = tuple(edge)
                assert any(
                    {ring[k], ring[(k + 1) % len(ring)]} == {a, b}
                    for ring in out for k in range(len(ring))
                ), "an edge of the pieces as they are now"
            still, left_again, made_again = simple_pieces(bare, 124, mend=False)
            assert left_again == left and not made_again
            assert sorted(map(sorted, still)) == sorted(map(sorted, bare)), "only started elsewhere"
        assert crossing >= 1, "the scenes have a curve no start cures"

    def test_grading_starts_from_the_edges_it_is_given_as_well(self):
        # A piece alone: no cut to grade from. Given its 1 m edge, the
        # long edges either side of it are graded.
        ring = [(0, 0), (1000, 0), (60000, 30000), (-50000, 40000)]
        assert grade_pieces([ring], 3.0, 124) == [ring]
        (graded,) = grade_pieces([ring], 3.0, 124, {frozenset(((0, 0), (1000, 0)))})
        assert len(graded) > len(ring) + 4
        lengths = _edges(graded)
        k = graded.index((0, 0))
        assert lengths[k - 1] <= 3.0 * 1000.0 + 2.0
        assert lengths[(k + 1) % len(graded)] <= 3.0 * 1000.0 + 2.0

    def test_a_long_shore_edge_into_a_corner_beside_a_cut(self):
        """Tysslingen's case: a 445 m shore edge ends in a corner, and a
        cut passes 4.6 m from it. The curve swings wide of the corner and
        over the cut. Halving alone took the short edge to 10 cm and left
        the 445 m beside it."""
        sliver = [(0, 0), (-437400, 27500), (-2850, 124700), (3800, 265000)]
        body = [(3800, 265000), (0, 0), (250000, -40000), (300000, 200000)]
        assert all(one_way([x for x, _ in r]) for r in (sliver, body))
        assert ring_crossings(grade_pieces([sliver, body], 3.0, 124)[0])
        out, crossing = dress_pieces([sliver, body], 5000.0, 3.0, 124)
        assert crossing == 0 and not any(ring_crossings(r) for r in out)
        assert min(_edges(out[0])) >= 400.0, "no edge was halved down to centimetres"
        for before, after in zip((sliver, body), out):
            assert Polygon(after).symmetric_difference(Polygon(before)).area < 1.0 * Polygon(before).length


# --- a ring as it is written -----------------------------------------------


class TestMonotonePieces:
    def test_the_square_that_got_no_water_is_one_piece_that_runs_one_way(self):
        got = monotone_pieces(_dicts(SQUARE), "Lake_Square")
        assert len(got.rings) == 1 and got.parted == 2 and got.turning == 0
        xs = [round((p["x"] - got.origin["x"]) * 1000) for p in got.rings[0]]
        assert one_way(xs)
        moved = max(abs(p["x"] - x) for p, (x, _) in zip(got.rings[0], SQUARE))
        assert moved <= LAKE_RING_PART_MAX_M + 1e-9 and LAKE_RING_PART_STEP_M <= LAKE_RING_PART_MAX_M

    def test_a_lake_with_bays_is_several_pieces_from_one_origin(self):
        ring = _bays()
        got = monotone_pieces(_dicts(ring), "Lake_Bays")
        assert len(got.rings) >= 4 and got.turning == 0
        assert got.origin == {"x": round(ring[0][0], 3), "y": WATER, "z": round(ring[0][1], 3)}
        whole = unary_union([Polygon(_xz(r)) for r in got.rings])
        # The points are on the millimetre they are written at: under a
        # millimetre of the shore's length in all.
        assert whole.symmetric_difference(Polygon(ring)).area < 0.001 * Polygon(ring).length
        assert all(len(r) + 1 <= LAKE_GENERATOR_MAX_WRITTEN_POINTS for r in got.rings)
        assert all(p["y"] == WATER for r in got.rings for p in r)
        # As drawn: no piece's curve crosses itself.
        assert not any(ring_crossings(_xz(r)) for r in got.rings)

    def test_the_pieces_are_graded_along_their_cuts_and_cross_nowhere_as_drawn(self):
        """A lake of thirteen deep bays. Cut only, two of its pieces have
        a drawn curve that crosses itself and its cuts are bare edges up
        to 14 times the shore edge beside them."""
        ring = _bays(points=124, lobes=13, swing=100.0)
        _, bare, _ = part_cuts(_mm_ring(ring), 10, LAKE_RING_MAX_POINTS)
        assert sum(1 for p in bare if ring_crossings(p)) >= 2
        got = monotone_pieces(_dicts(ring), "Lake_Thirteen")
        assert len(got.rings) == len(bare) and got.turning == 0
        assert not any(ring_crossings(_xz(r)) for r in got.rings)
        shore = Polygon(ring).exterior
        worst_bare = worst = 0.0
        for rings, scale in ((bare, 0.001), ([_xz(r) for r in got.rings], 1.0)):
            for piece in rings:
                pts = [(x * scale, z * scale) for x, z in piece]
                lengths = _edges(pts)
                for k, (a, b) in enumerate(zip(pts, pts[1:] + pts[:1])):
                    if shore.distance(Point((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)) < 0.01:
                        continue  # a shore edge
                    ratio = lengths[k] / min(lengths[k - 1], lengths[(k + 1) % len(pts)])
                    if rings is bare:
                        worst_bare = max(worst_bare, ratio)
                    else:
                        worst = max(worst, ratio)
        assert worst_bare > 6.0, "the scene has cuts to grade"
        assert worst <= 3.0 + 0.01
        assert all(len(r) + 1 <= LAKE_GENERATOR_MAX_WRITTEN_POINTS for r in got.rings)

    def test_a_circle_from_due_east_has_two_points_to_part(self):
        """31 points round a circle, the first due east: the two westmost
        mirror each other, neighbours on one x."""
        ring = _bays(lobes=0, swing=0.0, points=31, turn=0.0)
        got = monotone_pieces(_dicts(ring))
        assert len(got.rings) == 1 and got.parted == 1 and got.turning == 0

    def test_a_ring_that_runs_one_way_keeps_its_points_to_the_millimetre(self):
        ring = _bays(lobes=0, swing=0.0, points=31)
        got = monotone_pieces(_dicts(ring))
        assert len(got.rings) == 1 and got.parted == 0
        assert all(
            abs(p["x"] - x) <= 0.00051 and abs(p["z"] - z) <= 0.00051
            for p, (x, z) in zip(got.rings[0], ring)
        )

    def test_a_ring_too_broken_to_cut_comes_back_whole(self):
        bow = [(0.0, 0.0), (10.0, 10.0), (10.0, 0.0), (0.0, 10.0)]  # crosses itself
        got = monotone_pieces(_dicts(bow), "Lake_Bow")
        assert len(got.rings) == 1 and len(got.rings[0]) == 4

    def test_the_cut_width_is_not_under_the_parting_step(self):
        assert LAKE_RING_CUT_MIN_DX_M >= LAKE_RING_PART_STEP_M >= 0.001


# --- the water layer -------------------------------------------------------


def lake_splines(layer: str) -> dict:
    """name -> (coords text, [(x text, z text)] without the closing point)
    of every spline with a Lake Generator, as the layer's text has them."""
    out = {}
    for block in re.split(r"(?m)^(?=SplineShapeEntity )", layer):
        if "LakeGeneratorEntity" not in block:
            continue
        name = re.match(r"SplineShapeEntity (\S+)", block).group(1)
        coords = re.search(r"(?m)^ coords (\S+ \S+ \S+)$", block).group(1)
        pts = [(x, z) for x, _y, z in re.findall(r"Position (\S+) (\S+) (\S+)", block)]
        assert pts[0] == pts[-1], f"{name}: the spline is closed"
        out[name] = (coords, pts[:-1])
    return out


def _by_lake(splines: dict) -> dict:
    out: dict = {}
    for name, value in splines.items():
        out.setdefault(re.sub(r"_p\d\d$", "", name), {})[name] = value
    return out


def assert_every_lake_spline_runs_one_way(layer: str) -> dict:
    """The guard of #905, on what is written: each spline with a Lake
    Generator runs strictly one way in its written x on both its sides,
    the pieces of one lake are written at one ``coords``, and an edge two
    pieces share is the same text in both. Returns the splines by lake."""
    splines = lake_splines(layer)
    assert splines, "the layer has lake splines to read"
    turning = [name for name, (_c, pts) in splines.items() if not one_way([Decimal(x) for x, _z in pts])]
    assert not turning, f"Lake Generator splines that do not run one way in x: {turning}"
    lakes = _by_lake(splines)
    for lake, pieces in lakes.items():
        assert len({coords for coords, _ in pieces.values()}) == 1, f"{lake}: its pieces share one origin"
        if len(pieces) < 2:
            continue
        ox, _oy, oz = (float(v) for v in next(iter(pieces.values()))[0].split())
        polys = [Polygon([(ox + float(x), oz + float(z)) for x, z in pts]) for _c, pts in pieces.values()]
        whole = unary_union(polys)
        assert whole.geom_type == "Polygon", f"{lake}: its pieces are one water"
        assert sum(p.area for p in polys) == pytest.approx(whole.area, rel=1e-9), f"{lake}: no piece lies over another"
        edges: dict = {}
        for _c, pts in pieces.values():
            for a, b in zip(pts, pts[1:] + pts[:1]):
                edges[frozenset((a, b))] = edges.get(frozenset((a, b)), 0) + 1
        for edge, count in edges.items():
            (ax, az), (bx, bz) = tuple(edge)
            mid = Point(ox + (float(ax) + float(bx)) / 2.0, oz + (float(az) + float(bz)) / 2.0)
            if whole.exterior.distance(mid) > 1e-4:
                # Inside the lake: a cut, and so written in two pieces,
                # the same text in both.
                assert count == 2, f"{lake}: a cut's two ends are the same text in both pieces"
            else:
                assert count == 1
    return lakes


def _scene(ring, **kwargs):
    from tests.test_lake_sheets_903 import _disc_level
    from tests.test_river_water import _fc, _gen, _polygon_feature

    lonlat = [[x / 1000.0, z / 1000.0] for x, z in ring]
    cx = sum(x for x, _ in ring) / len(ring)
    cz = sum(z for _, z in ring) / len(ring)
    reach = max(math.hypot(x - cx, z - cz) for x, z in ring) + 20.0
    return _gen(
        _fc(_polygon_feature([lonlat + [lonlat[0]]], water_type="lake", **kwargs)),
        lake_level=_disc_level(cx, cz, reach, 7.25),
    )


class TestTheWaterLayer:
    def test_a_lake_with_bays_is_written_as_pieces_that_run_one_way(self):
        gen = _scene(_bays(radius=300.0, swing=60.0))
        layer = gen._generate_water_layer()
        ((lake, pieces),) = assert_every_lake_spline_runs_one_way(layer).items()
        assert len(pieces) >= 4
        # The first piece has the lake's name, the others that and _pNN.
        assert sorted(pieces) == [lake] + [f"{lake}_p{k:02d}" for k in range(2, len(pieces) + 1)]
        block = gen.lakes_block()
        assert block["with_generator"] == 1
        assert block["splines"] == len(pieces) == gen.generator_children["LakeGeneratorEntity"]
        assert block["rings_split"] == 1 and block["pieces_turning"] == 0
        # Every piece is a lake spline like any other: the generator under
        # it, and the shore it paints.
        assert layer.count(f'LakeGeneratorEntity : "{{') == len(pieces)
        assert layer.count("// paints:") == len(pieces)

    def test_the_guard_has_something_to_find(self, monkeypatch):
        """The same lake written whole, as v3.2.2 wrote it, turns back in
        x: the guard fails on it."""
        import services.enfusion_project_generator as epg

        monkeypatch.setattr(
            epg.lake_monotone, "monotone_pieces",
            lambda pts, name="": lake_monotone.Pieces(pts[0], [pts], 0, 0),
        )
        gen = _scene(_bays(radius=300.0, swing=60.0))
        with pytest.raises(AssertionError, match="do not run one way"):
            assert_every_lake_spline_runs_one_way(gen._generate_water_layer())

    def test_a_lake_along_the_axes_is_parted_not_cut(self, monkeypatch):
        """A rectangular pond: four points, two north-south edges. As it
        was written it got no water at all in Workbench."""
        import services.enfusion_project_generator as epg

        pond = [(1400.0, 1400.0), (1460.0, 1400.0), (1460.0, 1440.0), (1400.0, 1440.0)]
        gen = _scene(pond)
        ((lake, pieces),) = assert_every_lake_spline_runs_one_way(gen._generate_water_layer()).items()
        assert len(pieces) == 1
        block = gen.lakes_block()
        assert block["points_parted"] >= 2 and block["rings_split"] == 0 and block["splines"] == 1

        monkeypatch.setattr(
            epg.lake_monotone, "monotone_pieces",
            lambda pts, name="": lake_monotone.Pieces(pts[0], [pts], 0, 0),
        )
        with pytest.raises(AssertionError, match="do not run one way"):
            assert_every_lake_spline_runs_one_way(_scene(pond)._generate_water_layer())

    def test_the_pieces_cover_the_lake_and_nothing_else(self):
        from tests.test_lake_sheets_903 import _sheet_water, _sheets

        ring = _bays(radius=300.0, swing=60.0)
        gen = _scene(ring)
        layer = gen._generate_water_layer()
        ((pieces, y),) = _sheets(layer).values()
        assert y == pytest.approx(7.25 - 0.5)
        water = _sheet_water(pieces)
        # What v3.2.2 wrote for this lake, whole.
        import services.enfusion_project_generator as epg

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                epg.lake_monotone, "monotone_pieces",
                lambda pts, name="": lake_monotone.Pieces(pts[0], [pts], 0, 0),
            )
            ((before, _y),) = _sheets(_scene(ring)._generate_water_layer()).values()
        whole = _sheet_water(before)
        assert water.symmetric_difference(whole).area < 0.001 * whole.length + 0.01

    def test_trees_keep_clear_of_the_whole_lake_once(self, monkeypatch):
        gen = _scene(_bays(radius=300.0, swing=60.0))
        calls = []
        monkeypatch.setattr(gen, "_keep_clear_ring", lambda ring, margin, holes=None: calls.append(len(ring)))
        layer = gen._generate_water_layer()
        assert len(lake_splines(layer)) >= 4 and len(calls) == 1

    def test_a_lake_that_cannot_be_cut_is_written_whole(self, monkeypatch, caplog):
        import services.enfusion_project_generator as epg

        def boom(pts, name=""):
            raise RuntimeError("no")

        monkeypatch.setattr(epg.lake_monotone, "monotone_pieces", boom)
        gen = _scene(_bays(radius=300.0, swing=60.0))
        layer = gen._generate_water_layer()
        assert len(lake_splines(layer)) == 1
        block = gen.lakes_block()
        assert block["pieces_turning"] == 1 and block["splines"] == 1 and block["with_generator"] == 1

    def test_a_river_area_is_cut_the_same_way(self):
        from tests.test_river_water import _area_level, _fc, _gen, _polygon_feature

        # A flat river stretch with a bend: its ring turns back in x.
        bend = [
            [1.0, 1.0], [1.6, 1.0], [1.6, 1.5], [1.2, 1.5], [1.2, 1.3], [1.4, 1.3],
            [1.4, 1.2], [1.0, 1.2], [1.0, 1.0],
        ]
        gen = _gen(
            _fc(_polygon_feature([bend], water_type="river")),
            river_area_level=_area_level((1024, 1537, 500, 1001, 7.25)),
        )
        lakes = assert_every_lake_spline_runs_one_way(gen._generate_water_layer())
        assert sum(len(p) for p in lakes.values()) >= 2
        block = gen.lakes_block()
        assert block["splines"] >= 2 and block["rings_split"] >= 1

    def test_the_manifest_block_fits_its_schema(self):
        import json

        from tests.test_import_manifest import _validate

        schema = json.loads(
            (Path(__file__).parent.parent / "schemas" / "import_manifest.schema.json").read_text(encoding="utf-8")
        )
        gen = _scene(_bays(radius=300.0, swing=60.0))
        gen._generate_water_layer()
        lakes = schema["properties"]["lakes"]
        block = gen.lakes_block()
        assert block["splines"] >= 4, "the block has pieces to describe"
        assert _validate(block, lakes, root=schema) == []
        assert _validate({**block, "splines": -1}, lakes, root=schema), "the check reads the new fields"
        for key in ("splines", "rings_split", "points_parted", "pieces_turning", "pieces_hollow"):
            assert key in lakes["properties"]
