"""Where two sheets of water meet (#903).

Seen from the ground on a 9 km map: a straight-edged patch of bare bed where
a stream's water ends and a tarn's begins (28 of 82 lakes, about 500 m2), and
a lake's ring lying over a flat river area's with 4 to 16 mm between the two
sheets (80 to 330 m2 a place). The lake's ring now reaches out to the end of
every stream that meets it, and no Lake Generator's ring lies over another's.

The water of a ring is the polygon of its points: the Lake Generator lays it
inside the straight lines between them, not inside the curve the spline is
drawn as (seen in Workbench on the first test map of this change, where a
ring cut to the curve stood 0.7 m off the water along a 15 m edge).
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

_WEBAPP = Path(__file__).resolve().parent.parent
if str(_WEBAPP) not in sys.path:
    sys.path.insert(0, str(_WEBAPP))

from config.lakes import (  # noqa: E402
    LAKE_MOUTH_BELOW_WATER_M,
    LAKE_MOUTH_OVERLAP_M,
    LAKE_MOUTH_POINT_SPACING_M,
    LAKE_MOUTH_REACH_M,
    LAKE_MOUTH_SIDE_M,
    LAKE_MOUTH_STEP_M,
    LAKE_SHEET_MIN_NECK_M,
    LAKE_SHEET_MIN_PIECE_M2,
    LAKE_SHEET_SEAM_M,
    LAKE_SURFACE_BELOW_LEVEL_M,
    lake_ring_buffer_m,
)
from config.rivers import RIVER_AREA_RING_BUFFER_M  # noqa: E402
from services import lake_sheets  # noqa: E402
from services.closed_spline import drawn_curve, ring_crossings  # noqa: E402
from services.lake_sheets import WaterEnd  # noqa: E402
from services.river_water import RiverStretch  # noqa: E402
from services.spline_spacing import MAX_SEGMENT_RATIO  # noqa: E402

WATER = 24.78
LAKE = box(0.0, 0.0, 40.0, 40.0)
# A tarn as its ring is written: 16 points round 40 m.
TARN = Point(20.0, 20.0).buffer(20.0, quad_segs=4)


def _end(x, z=20.0, width=4.0, y=WATER - LAKE_MOUTH_BELOW_WATER_M, out=(-1.0, 0.0)):
    """A stream's end east of the lake, its water running west into it."""
    return WaterEnd(x, z, out[0], out[1], width, y)


def test_the_constants_fit_what_was_measured():
    # Every mouth on the map lay within 2.8 m of its ring.
    assert LAKE_MOUTH_REACH_M >= 2 * lake_ring_buffer_m(2.0)
    # The stream's end is written LAKE_MOUTH_BELOW_WATER_M under the lake's
    # water; a fall (RIVER_FALL_STEP_M and more) is not a mouth.
    assert LAKE_MOUTH_BELOW_WATER_M < LAKE_MOUTH_STEP_M <= 0.3
    assert 0.5 <= LAKE_MOUTH_OVERLAP_M <= 2.0 and 0.0 < LAKE_MOUTH_SIDE_M <= 0.5
    assert LAKE_SHEET_MIN_PIECE_M2 > 0 and LAKE_SHEET_MIN_NECK_M > 0


class TestTheLakeReachesTheStreamsEnd:
    def test_no_bed_is_left_between_the_two(self):
        end = _end(46.0)
        grown, count = lake_sheets.reach_river_ends(LAKE, WATER, [end])
        assert count == 1
        # The stream's whole end, bank to bank, and the ground from there to
        # the ring lie under the lake's water.
        cap = LineString([(46.0, 18.0), (46.0, 22.0)])
        assert grown.contains(cap)
        assert grown.contains(box(40.0, 18.0, 46.0, 22.0))
        # It lies over the stream's own water by LAKE_MOUTH_OVERLAP_M, no more.
        assert grown.contains(Point(46.0 + LAKE_MOUTH_OVERLAP_M - 0.05, 20.0))
        assert not grown.contains(Point(46.0 + LAKE_MOUTH_OVERLAP_M + 0.05, 20.0))
        # And is the stream's water wide, with LAKE_MOUTH_SIDE_M a side.
        assert grown.contains(Point(44.0, 22.0 + LAKE_MOUTH_SIDE_M - 0.05))
        assert not grown.contains(Point(44.0, 22.0 + LAKE_MOUTH_SIDE_M + 0.05))
        # The lake itself is all still there.
        assert grown.contains(LAKE)

    def test_an_end_inside_the_ring_is_covered_to_its_corners(self):
        # The ribbon ends square 0.5 m inside the ring, but its line comes in
        # at a slant: one corner of its end lies outside.
        out = (-math.cos(math.radians(50)), -math.sin(math.radians(50)))
        end = _end(39.5, 20.0, 6.0, out=out)
        corner = (39.5 - out[1] * 3.0, 20.0 + out[0] * 3.0)
        assert not LAKE.contains(Point(corner)), "the scene has a corner outside"
        grown, count = lake_sheets.reach_river_ends(LAKE, WATER, [end])
        assert count == 1 and grown.contains(Point(corner))

    def test_water_over_a_fall_keeps_its_own_end(self):
        for y in (WATER + LAKE_MOUTH_STEP_M + 0.05, WATER - LAKE_MOUTH_STEP_M - 0.05, WATER - 1.5):
            grown, count = lake_sheets.reach_river_ends(LAKE, WATER, [_end(42.0, y=y)])
            assert count == 0 and grown is LAKE, y

    def test_an_end_further_off_than_the_reach_is_no_mouth(self):
        grown, count = lake_sheets.reach_river_ends(
            LAKE, WATER, [_end(40.0 + LAKE_MOUTH_REACH_M + 0.5)],
        )
        assert count == 0 and grown is LAKE
        grown, count = lake_sheets.reach_river_ends(
            LAKE, WATER, [_end(40.0 + LAKE_MOUTH_REACH_M - 0.5)],
        )
        assert count == 1

    def test_both_ends_of_every_stretch_are_read(self):
        st = RiverStretch(
            "stream", "", 3.0,
            [(10.0, 5.0, 0.0), (20.0, 4.9, 0.0), (20.0, 4.8, 30.0)],
            widths=[2.0, 3.0, 5.0],
        )
        first, last = lake_sheets.stretch_ends([st])
        assert (first.x, first.z, first.y, first.width_m) == (10.0, 0.0, 5.0, 2.0)
        assert (first.out_x, first.out_z) == pytest.approx((-1.0, 0.0))
        assert (last.x, last.z, last.y, last.width_m) == (20.0, 30.0, 4.8, 5.0)
        assert (last.out_x, last.out_z) == pytest.approx((0.0, 1.0))
        # One width for the whole stretch where none is given per point.
        even = RiverStretch("river", "", 15.0, [(0.0, 1.0, 0.0), (9.0, 1.0, 0.0)])
        assert [e.width_m for e in lake_sheets.stretch_ends([even])] == [15.0, 15.0]


class TestNoSheetLiesOverAnother:
    def test_the_later_ring_gives_way(self):
        other = box(30.0, -10.0, 80.0, 50.0)
        parts, overlap = lake_sheets.clear_of(LAKE, [other])
        # What was taken away: the 400 m2 under the other, less the seam.
        assert overlap == pytest.approx(400.0 - LAKE_SHEET_SEAM_M * 40.0)
        (part,) = parts
        # All but a seam of LAKE_SHEET_SEAM_M along the 40 m they share.
        assert part.intersection(other).area == pytest.approx(LAKE_SHEET_SEAM_M * 40.0)
        assert part.area == pytest.approx(1200.0 + LAKE_SHEET_SEAM_M * 40.0)

    def test_a_ring_nothing_touches_is_itself(self):
        parts, overlap = lake_sheets.clear_of(LAKE, [box(100.0, 0.0, 140.0, 40.0), None])
        assert overlap == 0.0 and parts == [LAKE] and parts[0] is LAKE

    def test_a_sheet_wholly_inside_the_ring_stays_under_it(self):
        """A closed spline has no hole: the ring is written as it is, and
        nothing is counted as taken away."""
        island = box(10.0, 10.0, 20.0, 20.0)
        parts, overlap = lake_sheets.clear_of(LAKE, [island])
        assert parts == [LAKE] and parts[0] is LAKE and overlap == 0.0
        # With one across its edge as well, only that one is cut out.
        parts, overlap = lake_sheets.clear_of(LAKE, [island, box(30.0, -10.0, 80.0, 50.0)])
        (part,) = parts
        assert overlap == pytest.approx(400.0 - LAKE_SHEET_SEAM_M * 40.0)
        assert part.contains(island) and not part.interiors

    def test_a_scrap_is_not_written_and_two_real_pieces_are(self):
        # A band across the lake leaves two halves; a band along its edge a
        # strip thinner than a neck and a scrap smaller than a piece.
        parts, _ = lake_sheets.clear_of(LAKE, [box(18.0, -5.0, 22.0, 45.0)])
        assert [p.area for p in parts] == pytest.approx([(18.0 + LAKE_SHEET_SEAM_M) * 40.0] * 2)
        parts, _ = lake_sheets.clear_of(LAKE, [box(0.5 - LAKE_SHEET_SEAM_M, -5.0, 45.0, 45.0)])
        assert parts == []

    def test_a_needle_is_cut_off(self):
        # The other ring cuts this one at a shallow angle: what is left
        # tapers to a needle 30 m long, far thinner than a neck at its tip.
        other = Polygon([(10.0, 36.0), (40.0, 40.0), (40.0, -5.0), (10.0, -5.0)])
        (part,) = lake_sheets.clear_of(LAKE, [other])[0]
        assert not part.contains(Point(39.0, 39.95))
        assert part.contains(Point(12.0, 39.0))
        # Nothing but the seam lies where the other sheet does.
        assert part.intersection(other.buffer(-LAKE_SHEET_SEAM_M - 0.01)).area < 1e-6


class TestTheRingAsItIsWritten:
    def test_no_edge_is_far_longer_than_its_neighbour(self):
        ring = [
            {"x": 0.0, "y": 1.0, "z": 0.0}, {"x": 1.0, "y": 1.0, "z": 0.0},
            {"x": 60.0, "y": 1.0, "z": 0.0}, {"x": 60.0, "y": 1.0, "z": 45.0},
            {"x": 0.0, "y": 1.0, "z": 45.0},
        ]
        graded = lake_sheets.grade_ring(ring)
        lengths = [
            math.hypot(b["x"] - a["x"], b["z"] - a["z"])
            for a, b in zip(graded, graded[1:] + graded[:1])
        ]
        ratios = [max(a, b) / min(a, b) for a, b in zip(lengths, lengths[1:] + lengths[:1])]
        # The seam (last edge, first edge) included.
        assert max(ratios) <= MAX_SEGMENT_RATIO + 1e-6
        # The ring's own points are kept, in order, from the same first point.
        assert graded[0] is ring[0]
        kept = [p for p in graded if any(p is q for q in ring)]
        assert [id(p) for p in kept] == [id(p) for p in ring]
        # Every new point lies on the ring.
        outline = Polygon([(p["x"], p["z"]) for p in ring]).exterior
        assert all(outline.distance(Point(p["x"], p["z"])) < 1e-9 for p in graded)
        assert all(p["y"] == 1.0 for p in graded)

    def test_points_carry_the_waters_height_and_the_tongues_own_points(self):
        grown, _ = lake_sheets.reach_river_ends(LAKE, WATER, [_end(46.0)])
        pts = lake_sheets.ring_points(grown, WATER, 200)
        assert all(p["y"] == WATER for p in pts)
        written = Polygon([(p["x"], p["z"]) for p in pts])
        assert written.symmetric_difference(grown).area < 1e-6
        # The tongue's sides carry a point every LAKE_MOUTH_POINT_SPACING_M
        # (a simplify would take the ones along a straight side away).
        on_tongue = [p for p in pts if p["x"] > 40.05]
        assert len(on_tongue) >= 2 * int(7.0 / LAKE_MOUTH_POINT_SPACING_M)
        # Over the cap the outline is simplified, and stays one ring.
        few = lake_sheets.ring_points(grown, WATER, 10)
        assert 3 <= len(few) <= 10 and few != pts

    @pytest.mark.parametrize("x", [46.0, 41.0, 39.5])
    def test_the_water_written_is_the_tongue_and_the_ring(self, x):
        """The ring as written (a point every 2 m round the tongue, graded
        into the ring's long edges) holds the stream's end and the tongue,
        to the square centimetre: every added point lies on the outline.
        And the curve the spline is drawn as crosses nothing."""
        grown, count = lake_sheets.reach_river_ends(TARN, WATER, [_end(x)])
        assert count == 1
        pts = lake_sheets.grade_ring(lake_sheets.ring_points(grown, WATER, 200))
        pts = lake_sheets.simple_ring(pts, 400, name="tarn")
        assert not ring_crossings([(p["x"], p["z"]) for p in pts])
        water = lake_sheets.sheet_polygon(pts)
        assert water.symmetric_difference(grown).area < 1e-4
        assert water.buffer(1e-6).contains(LineString([(x, 18.05), (x, 21.95)]))

    def test_the_water_of_a_ring_is_inside_its_straight_lines(self):
        """Not inside the curve the spline is drawn as, which lies up to
        5 m outside a sparse ring."""
        corners = ((0, 0), (40, 0), (40, 40), (0, 40))
        square = [{"x": x, "y": 0.0, "z": z} for x, z in corners]
        assert lake_sheets.sheet_polygon(square).equals(box(0, 0, 40, 40))
        curve = Polygon(drawn_curve(list(corners) + [corners[0]], 12))
        assert curve.area > 1.1 * 1600.0
        assert lake_sheets.sheet_polygon(square[:2]) is None
        # A ring that crosses itself gives its larger part, not an error.
        bow = [{"x": x, "y": 0.0, "z": z} for x, z in ((0, 0), (40, 40), (40, 0), (10, 10), (0, 40))]
        assert lake_sheets.sheet_polygon(bow).is_valid


class TestNoLakesCurveCrossesItself:
    # Lake_SE_001 of the map the fault was seen on (v3.1.2), 12 points,
    # relative to its first: a long narrow water whose drawn curve crosses
    # itself three times. 12 of that map's 82 lake rings did.
    RING = [
        (0.0, 0.0), (16.1, 3.5), (38.5, -76.6), (46.6, -99.6), (97.7, -151.4),
        (112.1, -162.5), (127.5, -191.8), (117.5, -191.3), (110.4, -186.0),
        (30.9, -110.1), (26.4, -99.6), (-0.3, -10.1),
    ]

    def test_it_is_repaired_with_added_points_only(self):
        from services.closed_spline import untangle_closed_ring

        ring = [{"x": x, "y": 3.0, "z": z} for x, z in self.RING]
        assert len(ring_crossings(self.RING)) == 3
        fixed = lake_sheets.simple_ring(ring, 400, name="Lake_SE_001")
        assert not ring_crossings([(p["x"], p["z"]) for p in fixed])
        # The water's outline is what it was: every point kept, the new
        # ones on its edges.
        before = Polygon(self.RING)
        after = Polygon([(p["x"], p["z"]) for p in fixed])
        assert len(fixed) > len(ring)
        assert after.symmetric_difference(before).area < 1e-6
        assert all(p["y"] == 3.0 for p in fixed)
        # A forest's outline is repaired by dropping the zig-zag (#555):
        # that takes water away here.
        dropped = untangle_closed_ring(ring, 400, name="as a forest")
        assert len(dropped) < len(ring)
        assert Polygon([(p["x"], p["z"]) for p in dropped]).symmetric_difference(before).area > 50.0

    # Lake_RiverArea_SE_004 of the same map, 27 points: adding points where
    # the curve crosses does not untangle this one; graded first, it does.
    ARM = [
        (0.0, 0.0), (-13.2, -1.6), (-20.3, 5.2), (-27.5, 143.9), (-24.1, 157.9),
        (-31.2, 195.1), (-25.0, 266.7), (12.8, 463.9), (26.8, 461.1), (28.5, 447.2),
        (-6.4, 254.0), (-4.6, 246.3), (150.1, 267.9), (175.3, 278.3), (211.3, 313.1),
        (236.4, 319.1), (256.5, 335.9), (266.0, 337.1), (274.4, 322.2), (286.5, 313.0),
        (282.6, 290.2), (256.1, 312.5), (218.2, 303.2), (202.4, 276.6), (156.2, 251.4),
        (-3.9, 231.1), (-7.5, 183.0),
    ]

    def test_a_ring_that_added_points_alone_do_not_untangle_is_graded_first(self):
        from config.lakes import LAKE_RING_SPIKE_MAX_M2
        from services.closed_spline import untangle_closed_ring

        ring = [{"x": x, "y": 3.0, "z": z} for x, z in self.ARM]
        assert len(ring_crossings(self.ARM)) == 1
        alone = untangle_closed_ring(
            ring, 400, name="alone", spike_max_area_m2=LAKE_RING_SPIKE_MAX_M2,
        )
        assert ring_crossings([(p["x"], p["z"]) for p in alone]), "the scene needs the grading"
        fixed = lake_sheets.simple_ring(ring, 400, name="Lake_RiverArea_SE_004")
        assert not ring_crossings([(p["x"], p["z"]) for p in fixed])
        after = Polygon([(p["x"], p["z"]) for p in fixed])
        assert after.symmetric_difference(Polygon(self.ARM)).area < 1e-6

    def test_a_ring_with_a_simple_curve_is_not_touched(self):
        ring = lake_sheets.ring_points(TARN, WATER, 200)
        assert lake_sheets.simple_ring(ring, 400) is ring

    def test_the_layer_writes_it_so(self, whole_rings):
        from tests.test_river_water import _fc, _gen, _polygon_feature

        ring = [[(1500.0 + x) / 1000.0, (1800.0 + z) / 1000.0] for x, z in self.RING]
        ring.append(ring[0])
        gen = _gen(
            _fc(_polygon_feature([ring], water_type="lake")),
            lake_level=np.full((2049, 2049), 7.25),
        )
        ((pts, _y),) = _rings(gen._generate_water_layer()).values()
        assert not ring_crossings(pts)


class TestTheSheetsWrittenSoFar:
    def test_near_gives_the_sheets_whose_box_meets_the_ring(self):
        sheets = lake_sheets.Sheets()
        assert len(sheets) == 0 and sheets.near(LAKE) == []
        boxes = [box(100.0 * k, 0.0, 100.0 * k + 40.0, 40.0) for k in range(200)]
        for b in boxes:
            sheets.append(b)
        assert len(sheets) == 200 and list(sheets) == boxes
        assert sheets.near(box(130.0, 10.0, 210.0, 20.0)) == [boxes[1], boxes[2]]
        assert sheets.near(box(141.0, 10.0, 199.0, 20.0)) == []
        assert sheets.near(box(141.0, 10.0, 199.0, 20.0), pad=1.5) == [boxes[1], boxes[2]]

    def test_the_cut_is_the_same_from_the_index_as_from_a_list(self):
        others = [box(30.0, -5.0, 60.0, 45.0), box(500.0, 500.0, 600.0, 600.0)]
        sheets = lake_sheets.Sheets()
        for o in others:
            sheets.append(o)
        a, over_a = lake_sheets.clear_of(LAKE, others)
        b, over_b = lake_sheets.clear_of(LAKE, sheets)
        assert over_a == over_b > 0 and [g.wkt for g in a] == [g.wkt for g in b]

    def test_a_stream_end_far_from_the_lake_costs_no_geometry(self, monkeypatch):
        from shapely.geometry import Polygon as P

        asked = []
        real = P.distance
        monkeypatch.setattr(P, "distance", lambda self, other: asked.append(1) or real(self, other))
        far = [WaterEnd(5000.0 + k, 20.0, -1.0, 0.0, 4.0, WATER - 0.05) for k in range(50)]
        grown, count = lake_sheets.reach_river_ends(LAKE, WATER, far + [_end(46.0)])
        assert count == 1 and len(asked) == 1


class TestTheLaterRingMeetsTheEarliersWater:
    """Seen in Workbench: a lake's ring with a 14.6 m edge, and a river
    area's ring cut to the curve the lake's spline is drawn as, which swings
    0.9 m out over that edge. The lake's water ended on the straight line,
    and 5 m2 of bed lay bare between the two."""

    # The earlier water: a sparse ring, 40 m a side. Its curve bulges 5 m.
    FIRST = [{"x": x, "y": WATER, "z": z} for x, z in ((0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0))]
    # The later one overlaps its east side by 3 m.
    LATER = box(37.0, 5.0, 90.0, 35.0)

    def _written(self):
        sheets = lake_sheets.Sheets()
        first = lake_sheets.sheet_polygon(self.FIRST)
        sheets.append(first)
        (part,), removed = lake_sheets.clear_of(self.LATER, sheets)
        return first, part, removed

    def test_no_bed_lies_bare_between_them(self):
        first, part, _ = self._written()
        bodies = box(0.0, 0.0, 40.0, 40.0).union(self.LATER)
        assert bodies.difference(first.union(part)).area < 1e-6

    def test_they_lap_by_the_seam_and_no_more(self):
        first, part, removed = self._written()
        assert first.intersection(part).area == pytest.approx(LAKE_SHEET_SEAM_M * 30.0)
        assert removed == pytest.approx((3.0 - LAKE_SHEET_SEAM_M) * 30.0)

    def test_cut_to_the_curve_it_would_stand_off_the_water(self):
        """What the first version of this did, and why it is not done."""
        corners = [(p["x"], p["z"]) for p in self.FIRST]
        curve = Polygon(drawn_curve(corners + [corners[0]], 12))
        (part,), _ = lake_sheets.clear_of(self.LATER, [curve])
        bare = box(0.0, 0.0, 40.0, 40.0).union(self.LATER).difference(box(0.0, 0.0, 40.0, 40.0).union(part))
        assert bare.area > 50.0


# --- the water layer -------------------------------------------------------


@pytest.fixture
def whole_rings(monkeypatch):
    """The rings as they are before they are cut into pieces (#905, #911):
    a tongue is a piece of its own once cut."""
    import services.enfusion_project_generator as epg

    monkeypatch.setattr(
        epg.lake_monotone, "monotone_pieces",
        lambda pts, name="": epg.lake_monotone.Pieces(pts[0], [pts], 0, 0),
    )


def _rings(layer: str) -> dict:
    """name -> (points (x, z) without the closing one, y) of every closed
    spline with a Lake Generator in a water layer."""
    out = {}
    for block in re.split(r"(?m)^(?=SplineShapeEntity )", layer):
        if "LakeGeneratorEntity" not in block:
            continue
        name = re.match(r"SplineShapeEntity (\S+)", block).group(1)
        ox, oy, oz = map(float, re.search(r"(?m)^ coords (\S+) (\S+) (\S+)$", block).groups())
        pts = [
            (ox + float(x), oz + float(z))
            for x, _y, z in re.findall(r"Position (\S+) (\S+) (\S+)", block)
        ]
        assert pts[0] == pts[-1]
        out[name] = (pts[:-1], oy)
    return out


def _water(points):
    """What a written ring's Lake Generator covers: inside its straight lines."""
    return lake_sheets.sheet_polygon([{"x": x, "z": z} for x, z in points])


def _sheets(layer: str) -> dict:
    """lake name -> (the rings it is written as, y). Since #905 a sheet of
    water is one spline or several (``Name``, ``Name_p02``, ...), each
    running one way in x."""
    out: dict = {}
    for name, (pts, y) in _rings(layer).items():
        base = re.sub(r"_p\d\d$", "", name)
        out.setdefault(base, ([], y))[0].append(pts)
    return out


def _sheet_water(pieces):
    """What a lake's pieces cover together."""
    return unary_union([_water(pts) for pts in pieces])


def _outline(pieces) -> list:
    """The points round what a lake's pieces cover together."""
    whole = _sheet_water(pieces)
    assert whole.geom_type == "Polygon", "the pieces of one lake are one water"
    return list(whole.exterior.coords)[:-1]


def _disc_level(cx, cz, radius, value, shape=(2049, 2049), cell=2.0):
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    x, z = cols * cell, (shape[0] - 1 - rows) * cell
    level = np.full(shape, np.nan)
    level[np.hypot(x - cx, z - cz) <= radius] = value
    return level


class TestTheWaterLayer:
    # A round lake 800 m across at (1500, 1500), its ring 32 points, and a
    # flat river area 1000 m by 400 m that runs into its east side.
    CX, CZ, R = 1500.0, 1500.0, 400.0
    LAKE_RING = [
        [(1500.0 + 400.0 * math.cos(2 * math.pi * k / 32)) / 1000.0,
         (1500.0 + 400.0 * math.sin(2 * math.pi * k / 32)) / 1000.0]
        for k in range(32)
    ]
    AREA_RING = [[1.8, 1.3], [2.8, 1.3], [2.8, 1.7], [1.8, 1.7], [1.8, 1.3]]

    def _lake_only(self, **kwargs):
        from tests.test_river_water import _fc, _gen, _polygon_feature

        ring = self.LAKE_RING + [self.LAKE_RING[0]]
        return _gen(
            _fc(_polygon_feature([ring], water_type="lake")),
            lake_level=_disc_level(self.CX, self.CZ, self.R, 7.25), **kwargs,
        )

    def _scene(self, stretches=None):
        from tests.test_river_water import _area_level, _fc, _gen, _polygon_feature

        ring = self.LAKE_RING + [self.LAKE_RING[0]]
        features = _fc(
            _polygon_feature([ring], water_type="lake"),
            _polygon_feature([self.AREA_RING], water_type="river"),
        )
        return _gen(
            features,
            lake_level=_disc_level(self.CX, self.CZ, self.R, 7.25),
            river_area_level=_area_level((1198, 1399, 900, 1401, 7.25)),
            river_stretches=stretches,
            river_plan_stats={"wet_km": 0.1} if stretches else None,
        )

    def test_a_lake_and_the_river_area_beside_it_do_not_overlap(self):
        gen = self._scene()
        sheets = _sheets(gen._generate_water_layer())
        assert len(sheets) == 2
        lake, area = sorted((pieces for pieces, _y in sheets.values()), key=lambda p: min(x for r in p for x, _ in r))
        a, b = _sheet_water(lake), _sheet_water(area)
        # What the area's ring had under the lake's: the piece of it
        # inside the lake's shore and the 3 m of the lake's ring.
        area_ring = box(1800.0, 1300.0, 2800.0, 1700.0).buffer(RIVER_AREA_RING_BUFFER_M + 2.0)
        under = area_ring.intersection(a).area
        assert under > 20_000.0, "the scene has two rings that overlap"
        seam = a.intersection(b).area
        assert seam < 0.01 * under
        # They lap by the seam, so no sliver of bed lies between them:
        # together they cover both bodies.
        assert seam > 0.5 * LAKE_SHEET_SEAM_M * 400.0
        both = a.union(b)
        assert both.contains(Point(self.CX, self.CZ).buffer(self.R - 2.0))
        assert box(1802.0, 1302.0, 2798.0, 1698.0).difference(both).area < 0.01
        block = gen.lakes_block()
        assert block["overlap_removed_m2"] == pytest.approx(under, rel=0.05)
        assert block["surface_below_level_m"] == LAKE_SURFACE_BELOW_LEVEL_M
        assert block["mouths"] == 0
        # The curve through each ring written does not cross itself.
        assert not any(ring_crossings(pts) for pts in lake + area)

    def test_no_bed_lies_bare_beside_a_sparse_lake_ring(self):
        """A lake whose ring is six points, 400 m apart: the curve its
        spline is drawn as lies metres outside the straight lines the water
        is laid in. The river area beside it is cut to those lines."""
        from tests.test_river_water import _area_level, _fc, _gen, _polygon_feature

        hexagon = [
            [(self.CX + self.R * math.cos(math.pi * k / 3)) / 1000.0,
             (self.CZ + self.R * math.sin(math.pi * k / 3)) / 1000.0]
            for k in range(6)
        ]
        gen = _gen(
            _fc(
                _polygon_feature([hexagon + [hexagon[0]]], water_type="lake"),
                _polygon_feature([self.AREA_RING], water_type="river"),
            ),
            lake_level=_disc_level(self.CX, self.CZ, self.R, 7.25),
            river_area_level=_area_level((1198, 1399, 900, 1401, 7.25)),
        )
        sheets = _sheets(gen._generate_water_layer())
        assert len(sheets) == 2
        lake, area = sorted((pieces for pieces, _y in sheets.values()), key=lambda p: min(x for r in p for x, _ in r))
        a, b = _sheet_water(lake), _sheet_water(area)
        (lake,) = lake  # six points round a hexagon: one way in x as it is
        curve = Polygon(drawn_curve(lake + [lake[0]], 12)).buffer(0)
        reach = box(1802.0, 1302.0, 2798.0, 1698.0)
        assert curve.difference(a).intersection(reach).area > 100.0, "the scene has a curve well outside the ring"
        # Nothing of the area's own water is missing, right up to the lake's.
        assert reach.difference(a.union(b)).area < 0.01
        # And the two lap by the seam.
        lap = a.intersection(b)
        assert lap.buffer(-LAKE_SHEET_SEAM_M / 2.0 - 0.01).is_empty and lap.area > 10.0

    def test_the_lake_reaches_out_to_a_streams_end(self, whole_rings):
        water = 7.25 - LAKE_SURFACE_BELOW_LEVEL_M
        ring_edge = self.CX - self.R - lake_ring_buffer_m(2.0)
        # A stream from the west that ends 2 m short of the ring, its water
        # LAKE_MOUTH_BELOW_WATER_M under the lake's.
        end = (ring_edge - 2.0, water - LAKE_MOUTH_BELOW_WATER_M, 1500.0)
        stream = RiverStretch("stream", "", 4.0, [(900.0, 9.0, 1500.0), (950.0, 8.0, 1500.0), end])
        # One that comes down a fall north of it keeps its end.
        north = (self.CX, water + 1.0, self.CZ + self.R + lake_ring_buffer_m(2.0) + 2.0)
        fall = RiverStretch("stream", "", 4.0, [(self.CX, 12.0, 2100.0), north])
        gen = self._lake_only(river_stretches=[stream, fall], river_plan_stats={"wet_km": 0.1})
        ((lake, y),) = _rings(gen._generate_water_layer()).values()
        assert y == pytest.approx(water)
        water_poly = _water(lake)
        assert water_poly.contains(LineString([(end[0], 1498.1), (end[0], 1501.9)]))
        assert water_poly.contains(box(end[0], 1498.2, ring_edge + 1.0, 1501.8))
        assert not water_poly.contains(Point(north[0], north[2]))
        assert gen.lakes_block()["mouths"] == 1
        assert not ring_crossings(lake)

    def test_a_small_lakes_tongue_is_graded_into_its_ring(self, whole_rings):
        """A tarn 120 m across, 16 points round it: the tongue's points 2 m
        apart are graded into the ring's 23 m edges, and the water written
        holds the tongue."""
        from tests.test_river_water import _fc, _gen, _polygon_feature

        radius = 60.0
        ring = [
            [(1500.0 + radius * math.cos(2 * math.pi * k / 16)) / 1000.0,
             (1500.0 + radius * math.sin(2 * math.pi * k / 16)) / 1000.0]
            for k in range(16)
        ]
        ring.append(ring[0])
        water = 7.25 - LAKE_SURFACE_BELOW_LEVEL_M
        end = (1500.0 + radius + lake_ring_buffer_m(2.0) + 5.0, water - LAKE_MOUTH_BELOW_WATER_M, 1500.0)
        stream = RiverStretch("stream", "", 4.0, [(1700.0, 9.0, 1500.0), (1640.0, 8.0, 1500.0), end])
        gen = _gen(
            _fc(_polygon_feature([ring], water_type="lake")),
            lake_level=_disc_level(1500.0, 1500.0, radius, 7.25),
            river_stretches=[stream], river_plan_stats={"wet_km": 0.1},
        )
        ((pts, _y),) = _rings(gen._generate_water_layer()).values()
        assert gen.lakes_block()["mouths"] == 1
        tongue = box(1500.0 + radius + lake_ring_buffer_m(2.0) + 0.5, 1498.0, end[0] + 0.9, 1502.0)
        assert tongue.difference(_water(pts)).area < 1e-6
        # No edge is more than three times the one beside it.
        closed = pts + [pts[0]]
        edges = [math.dist(a, b) for a, b in zip(closed, closed[1:])]
        worst = max(max(a, b) / min(a, b) for a, b in zip(edges, edges[1:] + edges[:1]))
        assert worst <= MAX_SEGMENT_RATIO + 0.01

    def test_a_ring_cut_in_two_is_written_as_two_lakes(self):
        """A lake that lies across a flat river area: the area's ring is
        cut in two, and each half is a spline of its own with its own
        name and its own Lake Generator."""
        from tests.test_river_water import _area_level, _fc, _gen, _polygon_feature

        band = [[2.2, 1.0], [2.3, 1.0], [2.3, 2.0], [2.2, 2.0], [2.2, 1.0]]
        gen = _gen(
            _fc(
                _polygon_feature([band], water_type="lake"),
                _polygon_feature([self.AREA_RING], water_type="river"),
            ),
            lake_level=_area_level((1048, 1549, 1100, 1151, 7.25)),
            river_area_level=_area_level((1198, 1399, 900, 1401, 7.25)),
        )
        layer = gen._generate_water_layer()
        rings = _rings(layer)
        assert len(rings) == 3, sorted(rings)
        assert layer.count("LakeGeneratorEntity") == 3
        assert len(set(re.findall(r"(?m)^SplineShapeEntity (\S+)", layer))) == layer.count("SplineShapeEntity ")
        # One lake, and two splines for the one river area.
        assert gen.lakes_block()["with_generator"] == 1
        assert gen.river_area_stats["with_generator"] == 2
        west, lake, east = sorted(
            (pts for pts, _y in rings.values()), key=lambda pts: Polygon(pts).centroid.x,
        )
        sheets = [_water(lake), _water(west), _water(east)]
        assert sheets[1].centroid.x < 2200.0 < 2300.0 < sheets[2].centroid.x
        # The halves hold the area on each side of the lake, and lie over
        # the lake by no more than a seam.
        assert sheets[1].contains(box(1802.0, 1302.0, 2180.0, 1698.0))
        assert sheets[2].contains(box(2320.0, 1302.0, 2798.0, 1698.0))
        for half in sheets[1:]:
            lap = half.intersection(sheets[0])
            assert lap.buffer(-LAKE_SHEET_SEAM_M / 2.0 - 0.01).is_empty and lap.area > 50.0
        # And no bed lies bare between the three.
        assert box(1802.0, 1302.0, 2798.0, 1698.0).difference(sheets[0].union(sheets[1]).union(sheets[2])).area < 0.01
        for pts in (lake, west, east):
            assert not ring_crossings(pts)

    def test_a_lake_nothing_meets_is_written_as_before(self):
        gen = self._lake_only()
        ((pieces, y),) = _sheets(gen._generate_water_layer()).values()
        assert y == pytest.approx(7.25 - LAKE_SURFACE_BELOW_LEVEL_M)
        pts = _outline(pieces)
        assert len(pts) <= 32
        shore = Point(self.CX, self.CZ).buffer(self.R + lake_ring_buffer_m(2.0))
        assert Polygon(pts).symmetric_difference(shore).area < 0.02 * shore.area
        assert gen.lake_stats["with_generator"] == 1 and gen.lake_stats["no_level"] == 0
        block = gen.lakes_block()
        assert block["overlap_removed_m2"] == 0.0 and block["mouths"] == 0

    def test_a_second_layer_from_one_generator_starts_clean(self):
        gen = self._scene()
        first = _rings(gen._generate_water_layer())
        gen._reset_naming_state()
        again = _rings(gen._generate_water_layer())
        # The rings of the first run are not what the second gives way to.
        assert again == first


def test_the_guide_says_how_the_waters_meet():
    from services.setup_guide_generator import SetupGuideGenerator
    from tests.test_phase3_generators import TestSetupGuidePhase3

    guide = TestSetupGuidePhase3()._make_guide()._phase_vegetation_water()
    assert f"{LAKE_SURFACE_BELOW_LEVEL_M:g} m under the level" in guide
    assert "no bare bed between them" in guide
    assert "lakes.mouths" in guide and "lakes.overlap_removed_m2" in guide
