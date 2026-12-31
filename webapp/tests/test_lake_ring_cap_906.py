"""#906: a Lake Generator builds no water from a spline of more than 128
points.

Measured in Workbench 1.9.0.42 (2026-12-30) on nine rings over one carved
bed: rings written with 126, 127 and 128 points (the repeated closing point
counted) had water, rings of 129, 130, 131, 132 and 141 had none, a circle
3 m across among them. Workbench logs one line for each,
``ENTITY (E): Too many points to generate, terminating``, and the bed lies
bare.

v3.2.1 gave a lake's ring a tongue out to every stream that meets it, graded
points beside the tongues and points that untangle the drawn curve, under a
cap of 400. Replayed over the 82 lake rings of a 9 km map, ten came out
over 128 (the largest 272), every one of them a lake with no water.

What is held here:

- no spline with a Lake Generator is written with more than the limit, by
  any path (the guard reads the layer's text);
- a ring over the cap is first written with the same water in fewer points,
  and only then gives up outline points, then tongues (the narrowest
  streams' first);
- a ring that fits is written as it was.
"""
from __future__ import annotations

import logging
import math
import re
import sys
from pathlib import Path

import pytest
from shapely.geometry import Point, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.enfusion import MAX_SPLINE_POINTS_NATURAL  # noqa: E402
from config.lakes import (  # noqa: E402
    LAKE_GENERATOR_MAX_WRITTEN_POINTS,
    LAKE_GENERATOR_PATH,
    LAKE_MOUTH_BELOW_WATER_M,
    LAKE_RING_MAX_POINTS,
    LAKE_RING_MIN_OWN_SHARE,
    LAKE_RING_SPIKE_MAX_M2,
    LAKE_SURFACE_BELOW_LEVEL_M,
    lake_ring_buffer_m,
)
from services import lake_sheets  # noqa: E402
from services.closed_spline import ring_crossings  # noqa: E402
from services.lake_sheets import WaterEnd  # noqa: E402
from services.river_water import RiverStretch  # noqa: E402

WATER = 6.75
CAP = LAKE_RING_MAX_POINTS


def written_points(layer: str) -> dict:
    """name -> the number of ShapePoints (closing point counted) of every
    spline with a Lake Generator in a layer's text. The guard of #906 reads
    what is written, not what a function returned."""
    out = {}
    for block in re.split(r"(?m)^(?=SplineShapeEntity )", layer):
        if "LakeGeneratorEntity" not in block:
            continue
        name = re.match(r"SplineShapeEntity (\S+)", block).group(1)
        out[name] = len(re.findall(r"(?m)^\s*ShapePoint ", block))
    return out


def _lakes(counts: dict) -> int:
    """Sheets of water among the splines of ``written_points``: one lake
    is one spline or several, ``Name``, ``Name_p02``, ... (#905)."""
    return len({re.sub(r"_p\d\d$", "", name) for name in counts})


def assert_every_lake_ring_fits(layer: str) -> dict:
    counts = written_points(layer)
    over = {n: c for n, c in counts.items() if c > LAKE_GENERATOR_MAX_WRITTEN_POINTS}
    assert not over, f"Lake Generator rings over {LAKE_GENERATOR_MAX_WRITTEN_POINTS} points: {over}"
    return counts


def _wavy(points=119, radius=400.0, lobes=5, swing=6.0, centre=(1500.0, 1500.0)):
    """A lake outline of ``points`` points: a circle with ``lobes`` bays."""
    cx, cz = centre
    out = []
    for k in range(points):
        a = 2.0 * math.pi * k / points
        r = radius + swing * math.sin(lobes * a)
        out.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return out


def _ends(poly, bearings_deg, off=3.0, width=4.0, centre=(1500.0, 1500.0)):
    """A stream end ``off`` metres outside ``poly`` on each bearing, its
    water at the lake's, flowing in."""
    from shapely.geometry import LineString

    cx, cz = centre
    ends = []
    for n, deg in enumerate(bearings_deg):
        a = math.radians(deg)
        ux, uz = math.cos(a), math.sin(a)
        hit = poly.exterior.intersection(LineString([(cx, cz), (cx + ux * 5000.0, cz + uz * 5000.0)]))
        d = math.hypot(hit.centroid.x - cx, hit.centroid.y - cz) + off
        w = width[n] if isinstance(width, (list, tuple)) else width
        ends.append(WaterEnd(cx + ux * d, cz + uz * d, -ux, -uz, w, WATER - LAKE_MOUTH_BELOW_WATER_M))
    return ends


def _under(points, end) -> bool:
    return lake_sheets.sheet_polygon(points).contains(Point(end.x, end.z))


def test_the_constants_are_what_was_measured():
    assert LAKE_GENERATOR_MAX_WRITTEN_POINTS == 128
    # The cap counts the ring without its closing point and leaves room.
    assert LAKE_RING_MAX_POINTS + 1 <= LAKE_GENERATOR_MAX_WRITTEN_POINTS - 3
    # A lake's own outline, thinned as every natural outline is, fits.
    assert MAX_SPLINE_POINTS_NATURAL <= LAKE_RING_MAX_POINTS


class TestThinned:
    def test_an_outline_that_fits_is_itself(self):
        poly = Polygon(_wavy(40))
        assert lake_sheets.thinned(poly, 40) is poly

    def test_the_point_it_loses_least_by_goes_first(self):
        # A square with a point 5 cm off one side and one 20 m off another.
        poly = Polygon([(0, 0), (50, -0.05), (100, 0), (100, 100), (50, 120), (0, 100)])
        out = lake_sheets.thinned(poly, 5)
        assert sorted(out.exterior.coords[:-1]) == sorted(
            [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (50.0, 120.0), (0.0, 100.0)]
        )

    @pytest.mark.parametrize("clockwise", [False, True])
    def test_a_hollow_corner_goes_before_an_outward_one(self, clockwise):
        """Two corners with the same triangle, 300 m2: one a bay of land
        into the lake, one a point of water out of it. Without the first
        the ring lies over the bank; without the second the bed is bare."""
        ring = [(0, 0), (50, -6), (100, 0), (100, 100), (50, 94), (0, 100)]
        poly = Polygon(ring[::-1] if clockwise else ring)
        out = lake_sheets.thinned(poly, 5)
        assert (50.0, 94.0) not in set(out.exterior.coords) and (50.0, -6.0) in set(out.exterior.coords)
        assert out.area == pytest.approx(poly.area + 300.0)
        # Not at any price: a sliver of water goes before a hectare of bank.
        ring = [(0, 0), (50, -0.05), (100, 0), (100, 100), (50, 20), (0, 100)]
        out = lake_sheets.thinned(Polygon(ring[::-1] if clockwise else ring), 5)
        assert (50.0, -0.05) not in set(out.exterior.coords)

    def test_a_real_outline_loses_next_to_no_water(self):
        ring = _wavy(119, lobes=17, swing=25.0)
        poly = Polygon(ring)
        out = lake_sheets.thinned(poly, 100)
        assert len(out.exterior.coords) - 1 == 100
        assert poly.difference(out).area < 0.25 * out.difference(poly).area

    def test_it_keeps_the_count_the_outline_and_its_own_points(self):
        ring = _wavy(119, lobes=17, swing=25.0)
        poly = Polygon(ring)
        out = lake_sheets.thinned(poly, 80)
        kept = list(out.exterior.coords[:-1])
        assert len(kept) == 80 and out.is_valid
        assert set(kept) <= set(ring)
        assert out.symmetric_difference(poly).area < 0.02 * poly.area

    def test_a_point_whose_loss_would_fold_the_outline_stays(self):
        # A spiral arm: dropping its inner points lets the outline cross.
        ring = [(0, 0), (100, 0), (100, 100), (0, 100), (0, 20), (80, 20), (80, 80), (20, 80), (20, 40),
                (10, 40), (10, 90), (90, 90), (90, 10), (0, 10)]
        out = lake_sheets.thinned(Polygon(ring), 8)
        assert out.is_valid and len(out.exterior.coords) - 1 <= len(ring)


class TestCappedRing:
    def test_a_ring_that_fits_is_itself(self):
        ring = [{"x": x, "y": WATER, "z": z} for x, z in _wavy(100)]
        assert lake_sheets.capped_ring(ring, CAP) is ring

    def test_a_long_ring_comes_out_under_the_cap_with_its_water(self):
        ring = [{"x": x, "y": WATER, "z": z} for x, z in _wavy(300)]
        out = lake_sheets.capped_ring(ring, CAP)
        assert 3 <= len(out) <= CAP
        assert all(p["y"] == WATER for p in out)
        before, after = lake_sheets.sheet_polygon(ring), lake_sheets.sheet_polygon(out)
        assert before.symmetric_difference(after).area < 0.01 * before.area


class TestTheRingWritten:
    def test_a_ring_that_fits_is_written_as_before(self):
        poly = Polygon(_wavy(60))
        ring = [{"x": x, "y": WATER, "z": z} for x, z in poly.exterior.coords[:-1]]
        got = lake_sheets.written_ring(poly, WATER, [], [], CAP, untouched=ring)
        assert got.points is ring and not got.fitted and got.mouths == 0

    def test_a_tongue_that_fits_is_graded_as_before(self):
        poly = Polygon(_wavy(24, radius=60.0, swing=0.0))
        (end,) = _ends(poly, [0])
        got = lake_sheets.written_ring(poly, WATER, [end], [], CAP)
        grown, _ = lake_sheets.reach_river_ends(poly, WATER, [end])
        before = lake_sheets.simple_ring(
            lake_sheets.grade_ring(lake_sheets.ring_points(grown, WATER, 10**6)), 4 * CAP,
        )
        assert got.points == before and not got.fitted and got.mouths == 1

    def test_a_big_lake_with_six_mouths_keeps_its_water_in_fewer_points(self):
        """Tysslingen's case: 46 points round 2 km2, six streams. Graded
        as closely as a small lake's ring it takes 180 points."""
        poly = Polygon(_wavy(46, radius=800.0, lobes=3, swing=60.0))
        ends = _ends(poly, [10, 70, 130, 190, 250, 310])
        grown, mouths = lake_sheets.reach_river_ends(poly, WATER, ends)
        closely = lake_sheets.grade_ring(lake_sheets.ring_points(grown, WATER, 10**6))
        assert mouths == 6 and len(closely) > LAKE_GENERATOR_MAX_WRITTEN_POINTS, "the scene is over the limit"

        got = lake_sheets.written_ring(poly, WATER, ends, [], CAP)
        assert got.fitted and len(got.points) <= CAP
        assert got.mouths == 6 and got.mouths_left_out == 0
        # The same water, of 2 km2: all that may go is a corner the
        # untangling trims (LAKE_RING_SPIKE_MAX_M2 at a time).
        moved = lake_sheets.sheet_polygon(got.points).symmetric_difference(grown).area
        assert moved <= 2 * LAKE_RING_SPIKE_MAX_M2
        assert all(_under(got.points, end) for end in ends)
        assert not ring_crossings([(p["x"], p["z"]) for p in got.points])

    def test_a_full_outline_gives_up_points_before_a_tongue(self):
        """119 points of outline and five streams: the tongues' corners
        alone put it over. The shore gives way, by little."""
        poly = Polygon(_wavy(119, lobes=17, swing=25.0))
        ends = _ends(poly, [0, 72, 144, 216, 288])
        grown, mouths = lake_sheets.reach_river_ends(poly, WATER, ends)
        corners = lake_sheets.ring_points(grown.simplify(0.01), WATER, 10**6)
        assert mouths == 5 and len(corners) > CAP, "the scene does not fit with its whole outline"

        got = lake_sheets.written_ring(poly, WATER, ends, [], CAP)
        assert got.fitted and len(got.points) <= CAP
        assert got.mouths == 5 and got.mouths_left_out == 0
        assert all(_under(got.points, end) for end in ends)
        sheet = lake_sheets.sheet_polygon(got.points)
        assert sheet.symmetric_difference(grown).area < 0.01 * grown.area
        # No further than it must: the outline keeps well over its floor.
        own = sum(1 for p in got.points if poly.exterior.distance(Point(p["x"], p["z"])) < 1e-6)
        assert own > LAKE_RING_MIN_OWN_SHARE * 119

    def test_more_streams_than_fit_leave_out_the_narrowest(self, caplog):
        poly = Polygon(_wavy(32, lobes=5, swing=6.0))
        bearings = list(range(0, 360, 9))
        widths = [2.0 + (k * 7 % 40) * 0.25 for k in range(len(bearings))]
        ends = _ends(poly, bearings, width=widths)
        with caplog.at_level(logging.WARNING):
            got = lake_sheets.written_ring(poly, WATER, ends, [], CAP, name="Lake_Many")
        assert got.fitted and len(got.points) <= CAP
        assert 0 < got.mouths < len(ends)
        assert got.mouths_left_out == len(ends) - got.mouths
        wet = [end for end in ends if _under(got.points, end)]
        assert len(wet) == got.mouths
        dry = [end for end in ends if end not in wet]
        assert min(e.width_m for e in wet) >= max(e.width_m for e in dry)
        assert any("Lake_Many" in r.message and "left out" in r.message for r in caplog.records)

    @pytest.mark.parametrize("points,lobes,swing", [(119, 17, 25.0), (64, 5, 6.0), (20, 3, 30.0)])
    @pytest.mark.parametrize("streams", [1, 6, 24])
    def test_no_ring_comes_out_over_the_cap(self, points, lobes, swing, streams):
        poly = Polygon(_wavy(points, lobes=lobes, swing=swing))
        ends = _ends(poly, [k * 360.0 / streams + 3.0 for k in range(streams)])
        got = lake_sheets.written_ring(poly, WATER, ends, [], CAP)
        assert 3 <= len(got.points) <= CAP
        assert got.mouths + got.mouths_left_out == streams
        assert lake_sheets.sheet_polygon(got.points) is not None


# --- the water layer -------------------------------------------------------


def _lake_scene(streams=5, points=119, lobes=17, swing=25.0, **kwargs):
    """A lake 800 m across with ``streams`` streams ending just outside its
    ring, as the generator is given them."""
    from tests.test_lake_sheets_903 import _disc_level
    from tests.test_river_water import _fc, _gen, _polygon_feature

    cx = cz = 1500.0
    ring = _wavy(points, lobes=lobes, swing=swing)
    water = 7.25 - LAKE_SURFACE_BELOW_LEVEL_M
    stretches, ends = [], []
    for k in range(streams):
        a = 2.0 * math.pi * k / streams
        ux, uz = math.cos(a), math.sin(a)
        r = 400.0 + swing * math.sin(lobes * a)
        d = r + lake_ring_buffer_m(2.0) + 3.0
        end = (cx + ux * d, water - LAKE_MOUTH_BELOW_WATER_M, cz + uz * d)
        ends.append(end)
        stretches.append(RiverStretch("stream", "", 4.0, [
            (cx + ux * (d + 200.0), 9.0, cz + uz * (d + 200.0)),
            (cx + ux * (d + 60.0), 8.0, cz + uz * (d + 60.0)),
            end,
        ]))
    lonlat = [[x / 1000.0, z / 1000.0] for x, z in ring]
    gen = _gen(
        _fc(_polygon_feature([lonlat + [lonlat[0]]], water_type="lake")),
        lake_level=_disc_level(cx, cz, 400.0 + swing + 15.0, 7.25),
        river_stretches=stretches, river_plan_stats={"wet_km": 0.1}, **kwargs,
    )
    return gen, ends


class TestTheWaterLayer:
    def test_a_lake_with_five_mouths_is_written_under_the_limit(self, monkeypatch):
        gen, ends = _lake_scene()
        layer = gen._generate_water_layer()
        counts = assert_every_lake_ring_fits(layer)
        assert _lakes(counts) == 1 and max(counts.values()) <= LAKE_RING_MAX_POINTS + 1
        block = gen.lakes_block()
        assert block["ring_max_points"] == 128
        assert block["mouths"] == 5 and block["mouths_left_out"] == 0
        assert block["rings_fitted"] == 1 and block["rings_capped"] == 0

        # The guard has something to find: the same lake, written as v3.2.1
        # wrote it, is over the limit.
        import services.enfusion_project_generator as epg

        monkeypatch.setattr(epg, "LAKE_RING_MAX_POINTS", 10**6)
        monkeypatch.setattr(epg, "LAKE_GENERATOR_MAX_WRITTEN_POINTS", 10**6)
        # (Read before the ring is cut into one-way pieces, #905: a piece
        # is shorter than its ring.)
        monkeypatch.setattr(
            epg.lake_monotone, "monotone_pieces",
            lambda pts, name="": epg.lake_monotone.Pieces(pts[0], [pts], 0, 0),
        )
        again, _ = _lake_scene()
        ((_, uncapped),) = written_points(again._generate_water_layer()).items()
        assert uncapped > LAKE_GENERATOR_MAX_WRITTEN_POINTS

    def test_every_mouth_is_still_under_the_lakes_water(self):
        from tests.test_lake_sheets_903 import _sheet_water, _sheets

        gen, ends = _lake_scene()
        ((pieces, _y),) = _sheets(gen._generate_water_layer()).values()
        sheet = _sheet_water(pieces).buffer(0.001)  # an end on a cut is under the water
        assert all(sheet.contains(Point(x, z)) for x, _y, z in ends)

    def test_a_lake_that_fits_is_not_counted(self):
        gen, _ = _lake_scene(streams=1, points=32, lobes=5, swing=6.0)
        assert_every_lake_ring_fits(gen._generate_water_layer())
        block = gen.lakes_block()
        assert block["mouths"] == 1 and block["rings_fitted"] == 0 and block["rings_capped"] == 0

    def test_a_river_area_goes_the_same_way(self):
        from tests.test_river_water import _area_level, _fc, _gen, _polygon_feature

        area = [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0], [1.0, 1.0]]
        water = 7.25 - LAKE_SURFACE_BELOW_LEVEL_M
        stretches = []
        # Forty streams down the west bank, 20 m apart.
        for k in range(40):
            z = 1100.0 + 20.0 * k
            end = (1000.0 - 3.0 - 3.0, water - LAKE_MOUTH_BELOW_WATER_M, z)
            stretches.append(RiverStretch("stream", "", 3.0, [(700.0, 9.0, z), (900.0, 8.0, z), end]))
        gen = _gen(
            _fc(_polygon_feature([area], water_type="river")),
            river_area_level=_area_level((1024, 1537, 500, 1001, 7.25)),
            river_stretches=stretches, river_plan_stats={"wet_km": 0.1},
        )
        counts = assert_every_lake_ring_fits(gen._generate_water_layer())
        assert _lakes(counts) == 1
        block = gen.lakes_block()
        assert block["rings_fitted"] == 1
        assert block["mouths"] + block["mouths_left_out"] == 40 and block["mouths"] > 0


class TestTheLastNet:
    """Whatever hands the spline writer a ring: with a Lake Generator under
    it, it is not written over the limit."""

    def _ring(self, n=300):
        return [{"x": x, "y": WATER, "z": z} for x, z in _wavy(n)]

    def test_a_ring_too_long_for_a_lake_generator_is_shortened(self, caplog):
        from tests.test_river_water import _gen

        gen = _gen(None)
        with caplog.at_level(logging.WARNING):
            text = gen._render_closed_spline(self._ring(), "Lake", 0, child_prefab=LAKE_GENERATOR_PATH)
        ((_, count),) = written_points(text).items()
        assert count <= LAKE_GENERATOR_MAX_WRITTEN_POINTS
        assert gen.lake_stats["capped"] == 1 and gen.lakes_block()["rings_capped"] == 1
        assert any("#906" in r.message for r in caplog.records)

    def test_the_longest_ring_that_fits_is_written_whole(self):
        from tests.test_river_water import _gen

        gen = _gen(None)
        ring = self._ring(LAKE_GENERATOR_MAX_WRITTEN_POINTS - 1)
        text = gen._render_closed_spline(ring, "Lake", 0, child_prefab=LAKE_GENERATOR_PATH)
        ((_, count),) = written_points(text).items()
        assert count == LAKE_GENERATOR_MAX_WRITTEN_POINTS and "capped" not in gen.lake_stats

    def test_a_spline_with_no_lake_generator_is_left_alone(self):
        from tests.test_river_water import _gen

        gen = _gen(None)
        text = gen._render_closed_spline(self._ring(), "Lake", 0)
        assert len(re.findall(r"(?m)^\s*ShapePoint ", text)) == 301
        assert "LakeGeneratorEntity" not in text


def test_the_guide_names_the_limit():
    from tests.test_phase3_generators import TestSetupGuidePhase3

    guide = TestSetupGuidePhase3()._make_guide()._phase_vegetation_water()
    assert f"more than\n> **{LAKE_GENERATOR_MAX_WRITTEN_POINTS} points**" in guide
    assert "Too many points to generate, terminating" in guide
    assert f"at most {LAKE_RING_MAX_POINTS + 1} (`lakes.rings_fitted`" in guide
