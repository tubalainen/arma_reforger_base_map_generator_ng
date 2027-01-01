"""#911: a Lake Generator lays water twice, and outside its ring, where the
ring has a hollow corner.

Seen in Workbench 1.9.0.42 (2027-01-01, contract 11.92): top-down wireframe
pictures of one real lake piece show triangles of the generator's mesh
lying over its other triangles at the ring's hollow corners, and water over
the land in them. In Play a dark band lies on such water from some views,
and 1 degree of pitch switches it. A ring with no hollow corner leaves the
generator nothing to get wrong, so every lake is written as such pieces.

The guard here reads the layer's text, as Workbench does.
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.lakes import LAKE_RING_MAX_POINTS  # noqa: E402
from services import lake_monotone  # noqa: E402
from services.closed_spline import ring_crossings  # noqa: E402
from services.lake_monotone import (  # noqa: E402
    convex, monotone_pieces, one_way, part_cuts, part_equal_x, split_convex, split_one_way,
)
from tests.test_lake_monotone_905 import (  # noqa: E402
    _bays, _by_lake, _dicts, _mm_ring, _scene, _u, _xz, lake_splines,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "lake_911_sodra_annabosjon.json").read_text(encoding="utf-8")
)
LAKE = [tuple(p) for p in FIXTURE["ring"]]

# (mm) an L: one hollow corner, at (4000, 4000).
ELL = [(0, 0), (10000, 10), (10010, 4000), (4000, 4010), (4010, 10000), (10, 10010)]


def _written_mm(got) -> list:
    """The pieces of ``got`` in the whole millimetres they are written in."""
    return [
        [(round((p["x"] - got.origin["x"]) * 1000), round((p["z"] - got.origin["z"]) * 1000)) for p in ring]
        for ring in got.rings
    ]


def _cuts(pieces) -> dict:
    edges: dict = {}
    for ring in pieces:
        for a, b in zip(ring, ring[1:] + ring[:1]):
            edges[frozenset((a, b))] = edges.get(frozenset((a, b)), 0) + 1
    return edges


# --- convex ----------------------------------------------------------------


class TestConvex:
    def test_a_square_has_no_hollow_corner_either_way_round(self):
        square = [(0, 0), (1000, 0), (1000, 1000), (0, 1000)]
        assert convex(square) and convex(square[::-1])

    def test_an_l_has_one(self):
        assert not convex(ELL) and not convex(ELL[::-1])

    def test_a_point_on_an_edge_is_no_corner(self):
        assert convex([(0, 0), (500, 0), (1000, 0), (1000, 1000), (0, 1000)])

    def test_a_point_a_millimetre_off_its_edge_is_none_either(self):
        """Grading and pinning put points on an edge on the millimetre:
        up to 0.7 mm to the hollow side of it."""
        assert convex([(0, 0), (500, 1), (1000, 0), (1000, 1000), (0, 1000)])

    def test_one_five_millimetres_in_is(self):
        assert not convex([(0, 0), (500, 5), (1000, 0), (1000, 1000), (0, 1000)])

    def test_nothing_under_three_points_or_without_area(self):
        assert not convex([(0, 0), (1000, 0)])
        assert not convex([(0, 0), (500, 0), (1000, 0)])


# --- the cut ---------------------------------------------------------------


class TestSplitConvex:
    def test_an_l_is_two_pieces(self):
        pieces = split_convex(ELL, 10, LAKE_RING_MAX_POINTS)
        assert len(pieces) == 2 and all(convex(p) for p in pieces)

    @pytest.mark.parametrize("turn", [5.0, 50.0, 95.0, 140.0, 185.0, 230.0, 275.0, 320.0])
    def test_a_u_is_three(self, turn):
        pieces = split_convex(_mm_ring(_u(turn)), 10, LAKE_RING_MAX_POINTS)
        assert len(pieces) == 3 and all(convex(p) for p in pieces)

    def test_a_ring_without_a_hollow_corner_comes_back_as_it_is(self):
        ring = _mm_ring(_bays(lobes=0, swing=0.0, points=31))
        assert split_convex(ring, 10, LAKE_RING_MAX_POINTS) == [ring]

    @pytest.mark.parametrize("ring", [_mm_ring(_bays()), _mm_ring(_bays(points=124, lobes=13, swing=100.0)), _mm_ring(LAKE)])
    def test_the_pieces_are_the_ring_no_more_and_no_less(self, ring):
        pieces = split_convex(ring, 10, LAKE_RING_MAX_POINTS)
        assert len(pieces) >= 4 and all(convex(p) for p in pieces)
        polys = [Polygon(p) for p in pieces]
        whole = unary_union(polys)
        assert whole.symmetric_difference(Polygon(ring)).area < 1e-3       # mm2
        # No piece lies over another.
        assert sum(p.area for p in polys) == pytest.approx(Polygon(ring).area, rel=1e-12)
        # No point is added, and none is left out.
        assert {p for piece in pieces for p in piece} == set(ring)

    def test_two_pieces_meet_along_a_whole_edge_of_each(self):
        ring = _mm_ring(LAKE)
        pieces = split_convex(ring, 10, LAKE_RING_MAX_POINTS)
        shore = {frozenset((a, b)) for a, b in zip(ring, ring[1:] + ring[:1])}
        counts = _cuts(pieces)
        assert set(counts.values()) == {1, 2}
        assert {edge for edge, count in counts.items() if count == 1} == shore

    def test_no_piece_is_joined_past_the_cap(self):
        ring = _mm_ring(_bays(lobes=0, swing=0.0, points=31))
        hollowed = ring[:5] + [(round(1500 * 1000), round(1500 * 1000))] + ring[5:]   # one deep hollow corner
        free = split_convex(hollowed, 10, LAKE_RING_MAX_POINTS)
        capped = split_convex(hollowed, 10, 12)
        assert max(len(p) for p in free) > 12, "the scene has a piece over the small cap"
        assert max(len(p) for p in capped) <= 12 and all(convex(p) for p in capped)

    def test_a_ring_the_triangles_cannot_be_made_of_gives_none(self, monkeypatch):
        import shapely

        def broken(*args, **kwargs):
            raise shapely.errors.GEOSException("no triangles today")

        monkeypatch.setattr(shapely, "constrained_delaunay_triangles", broken)
        assert split_convex(ELL, 10, LAKE_RING_MAX_POINTS) is None


class TestPartingACutsEnds:
    # (mm) a tarn with a tongue to the east, as a lake reaches out to a
    # stream's end: the tongue leaves it between two points on one x.
    def _ring(self):
        ring = [
            (0, 0), (20000, -8000), (40000, 0), (48000, 17700), (56000, 17710), (56010, 22300),
            (48000, 22290), (40000, 40000), (20000, 48000), (0, 40000), (-8000, 20000),
        ]
        assert Polygon(ring).is_valid and not convex(ring)
        return ring

    def test_the_scene_has_a_cut_that_runs_due_north(self):
        pieces = split_convex(self._ring(), 10, LAKE_RING_MAX_POINTS)
        assert any(not one_way([x for x, _ in p]) for p in pieces)

    def test_one_end_is_moved_a_centimetre_and_every_piece_runs_one_way(self):
        ring = self._ring()
        parted, pieces, moved = part_cuts(ring, 10, LAKE_RING_MAX_POINTS)
        assert moved == 1
        assert all(one_way([x for x, _ in p]) and convex(p) for p in pieces)
        changed = [(a, b) for a, b in zip(ring, parted) if a != b]
        assert len(changed) == 1 and changed[0][0][1] == changed[0][1][1]
        assert abs(changed[0][0][0] - changed[0][1][0]) == 10
        assert {p for piece in pieces for p in piece} == set(parted)

    def test_a_ring_with_no_such_cut_is_not_touched(self):
        ring = _mm_ring(LAKE)
        parted, pieces, moved = part_cuts(ring, 10, LAKE_RING_MAX_POINTS)
        assert moved == 0 and parted == ring
        assert pieces == split_convex(ring, 10, LAKE_RING_MAX_POINTS)


# --- a ring as it is written -----------------------------------------------


class TestThePiecesWritten:
    @pytest.mark.parametrize("ring", [LAKE, _bays(), _bays(points=124, lobes=23, swing=40.0, radius=400.0)])
    def test_no_piece_has_a_hollow_corner_and_each_runs_one_way(self, ring):
        got = monotone_pieces(_dicts(ring), "Lake_Test")
        written = _written_mm(got)
        assert len(written) >= 4 and got.hollow == 0 and got.turning == 0
        assert all(convex(p) for p in written)
        assert all(one_way([x for x, _ in p]) for p in written)
        assert all(len(p) < LAKE_RING_MAX_POINTS for p in written)
        # The same water, laid once.
        polys = [Polygon(_xz(r)) for r in got.rings]
        whole = unary_union(polys)
        assert whole.symmetric_difference(Polygon(ring)).area < 0.001 * Polygon(ring).length
        assert sum(p.area for p in polys) == pytest.approx(whole.area, rel=1e-9)
        # As drawn: no piece's curve crosses itself.
        assert not any(ring_crossings(_xz(r)) for r in got.rings)

    def test_the_real_lake_cut_only_one_way_in_x_has_the_hollow_corners_the_band_lay_at(self):
        """The control: the pieces of #905, which gave the dark band."""
        ring = _mm_ring(LAKE)
        parted, _ = part_equal_x(ring, 10, 50)
        one_way_pieces = split_one_way(parted, 10)
        assert all(one_way([x for x, _ in p]) for p in one_way_pieces)
        hollow = [p for p in one_way_pieces if not convex(p)]
        assert hollow, "the pieces of #905 have hollow corners"
        # The band lay along the cut between the bay and the open lake.
        x0, x1 = FIXTURE["band_pieces_x"]
        cz = FIXTURE["camera"][1]
        at_band = Point((x0 + x1) / 2.0 * 1000.0, cz * 1000.0)
        assert any(Polygon(p).distance(at_band) < 5000.0 for p in hollow)

    def test_a_ring_that_cannot_be_cut_that_way_is_cut_one_way_and_said_so(self, monkeypatch, caplog):
        monkeypatch.setattr(lake_monotone, "split_convex", lambda *a: None)
        with caplog.at_level(logging.WARNING, logger="services.lake_monotone"):
            got = monotone_pieces(_dicts(LAKE), "Lake_Test")
        assert got.turning == 0 and got.hollow >= 1
        assert got.hollow == sum(1 for p in _written_mm(got) if not convex(p))
        assert "could not be cut" in caplog.text and "hollow corner" in caplog.text

    def test_a_ring_without_a_hollow_corner_is_one_piece(self):
        got = monotone_pieces(_dicts(_bays(lobes=0, swing=0.0, points=31)), "Lake_Round")
        assert len(got.rings) == 1 and got.hollow == 0 and got.turning == 0


# --- the water layer -------------------------------------------------------


def assert_no_lake_spline_has_a_hollow_corner(layer: str) -> dict:
    """The guard of #911, on what is written: no spline with a Lake
    Generator has a hollow corner in its written points. Returns the
    splines by lake."""
    splines = lake_splines(layer)
    assert splines, "the layer has lake splines to read"
    hollow = [
        name for name, (_c, pts) in splines.items()
        if not convex([(round(float(x) * 1000), round(float(z) * 1000)) for x, z in pts])
    ]
    assert not hollow, f"Lake Generator splines with a hollow corner: {hollow}"
    return _by_lake(splines)


class TestTheWaterLayer:
    def test_a_lake_with_bays_is_written_as_pieces_with_no_hollow_corner(self):
        gen = _scene(_bays(radius=300.0, swing=60.0))
        ((_, pieces),) = assert_no_lake_spline_has_a_hollow_corner(gen._generate_water_layer()).items()
        assert len(pieces) >= 8
        block = gen.lakes_block()
        assert block["pieces_hollow"] == 0 and block["pieces_turning"] == 0
        assert block["splines"] == len(pieces)

    def test_the_real_lake_is(self):
        gen = _scene(LAKE)
        lakes = assert_no_lake_spline_has_a_hollow_corner(gen._generate_water_layer())
        assert sum(len(p) for p in lakes.values()) >= 20
        assert gen.lakes_block()["pieces_hollow"] == 0

    def test_the_guard_has_something_to_find(self, monkeypatch):
        """The control: cut one way in x only, as #905 wrote it."""
        monkeypatch.setattr(lake_monotone, "split_convex", lambda *a: None)
        gen = _scene(_bays(radius=300.0, swing=60.0))
        layer = gen._generate_water_layer()
        with pytest.raises(AssertionError, match="hollow corner"):
            assert_no_lake_spline_has_a_hollow_corner(layer)
        assert gen.lakes_block()["pieces_hollow"] >= 1

    def test_a_ring_written_whole_is_counted(self, monkeypatch):
        import services.enfusion_project_generator as epg

        def boom(*args, **kwargs):
            raise RuntimeError("no pieces today")

        monkeypatch.setattr(epg.lake_monotone, "monotone_pieces", boom)
        gen = _scene(_bays(radius=300.0, swing=60.0))
        gen._generate_water_layer()
        block = gen.lakes_block()
        assert block["pieces_hollow"] == 1 and block["splines"] == 1
