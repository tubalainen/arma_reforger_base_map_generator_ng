"""#589: road splines the engine builds without invalid segments (Workbench's red fans).

The engine gives a spline point without ``SplinePointData`` the uniform Catmull-Rom tangent
(and zero at the ends); a road logs "There are N invalid segments" where that curve bends
tighter than half the road's built width. ``services.road_spline_fit`` writes explicit tangents
and opens up or splits too-tight bends. Measured in Workbench 1.9.0.42 on the Karlstad census
(the fixture): 90 roads / 745 segments as generated, 0 / 0 fitted.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.road_spline_fit import (  # noqa: E402
    auto_tangent_bad_segments,
    expected_invalid_segments,
    fit_road_pieces,
    fit_road_spline,
)

FIXTURE = WEBAPP_DIR / "tests" / "fixtures" / "road_splines_karlstad_589.json"


def _karlstad():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["roads"]


class TestKarlstadCensus:
    """The 90 splines that logged invalid segments in Workbench, as written by v1.40.0."""

    def test_fixture_is_the_census(self):
        roads = _karlstad()
        assert len(roads) == 90
        assert sum(r["invalid_segments"] for r in roads) == 745

    def test_the_check_flags_every_logged_road_as_written(self):
        # The check must fail on unfitted input, or a 0 after fitting proves nothing.
        flagged = [r["name"] for r in _karlstad()
                   if expected_invalid_segments(r["points"], None, r["width_m"])]
        assert len(flagged) == 90

    def test_fitted_splines_expect_none(self):
        left = []
        for r in _karlstad():
            for piece in fit_road_pieces(r["points"], r["width_m"]):
                if expected_invalid_segments(piece.points, piece.tangents, r["width_m"]):
                    left.append(r["name"])
        assert left == []

    def test_the_fit_adds_no_points(self):
        for r in _karlstad():
            pieces = fit_road_pieces(r["points"], r["width_m"])
            written = sum(len(p.points) for p in pieces) - (len(pieces) - 1)
            assert written <= len(r["points"]), r["name"]

    def test_the_fit_keeps_the_ends(self):
        for r in _karlstad():
            pieces = fit_road_pieces(r["points"], r["width_m"])
            assert pieces[0].points[0] == pytest.approx(tuple(r["points"][0]))
            assert pieces[-1].points[-1] == pytest.approx(tuple(r["points"][-1]))


class TestShapes:
    def test_short_segment_beside_a_long_one(self):
        """The overshoot case of #421: a 3 m arm next to 60 m ones, a 10 deg bend."""
        a = math.radians(10)
        pts = [(0, 0, 0), (60, 0, 0), (63, 0, 0),
               (63 + 60 * math.cos(a), 0, 60 * math.sin(a))]
        assert auto_tangent_bad_segments(pts, 8.0)
        fit = fit_road_spline(pts, 8.0)
        assert fit.bad_segments == []
        assert expected_invalid_segments(fit.points, fit.tangents, 8.0) == []

    def test_a_hairpin_is_split_at_its_bend(self):
        """A 150 deg switchback with 6 m arms on an 8 m road: no curve within the tolerance
        bends wide enough, so the road ends at the bend and a second piece starts there."""
        a = math.radians(150)
        pts = [(0, 0, 0), (20, 0, 0), (26, 0, 0),
               (26 + 6 * math.cos(a), 0, 6 * math.sin(a)),
               (26 + 26 * math.cos(a), 0, 26 * math.sin(a))]
        assert auto_tangent_bad_segments(pts, 8.0)
        pieces = fit_road_pieces(pts, 8.0)
        assert len(pieces) == 2
        assert pieces[0].points[-1] == pytest.approx((26, 0, 0))
        assert pieces[1].points[0] == pytest.approx((26, 0, 0))
        for p in pieces:
            assert expected_invalid_segments(p.points, p.tangents, 8.0) == []

    def test_a_fixed_point_is_never_moved_or_dropped(self):
        """A bridge deck's edge (#375) stays where hold_on_decks put it."""
        pts = [(0, 0, 0), (30, 0, 0), (32, 0, 3), (34, 0, 30)]
        fixed = [False, True, True, False]
        for piece in fit_road_pieces(pts, 8.0, fixed):
            for p, f in zip(piece.points, piece.fixed):
                if f:
                    assert p in [pytest.approx(q) for q in pts]
        kept = [p for piece in fit_road_pieces(pts, 8.0, fixed) for p in piece.points]
        assert any(p == pytest.approx((30, 0, 0)) for p in kept)
        assert any(p == pytest.approx((32, 0, 3)) for p in kept)

    def test_a_point_that_holds_the_height_is_not_dropped(self):
        """#161: a point kept for its height (a crest) must stay, or the road cuts the hill."""
        pts = [(0, 0, 0), (40, 0, 0), (42, 3.0, 1.5), (44, 0, 40)]
        fit = fit_road_spline(pts, 8.0)
        assert any(abs(p[1] - 3.0) < 1e-9 for p in fit.points)

    def test_a_straight_road_gets_tangents_along_it(self):
        fit = fit_road_spline([(0, 0, 0), (100, 0, 0)], 8.0)
        assert fit.tangents == [((100.0, 0.0, 0.0), (100.0, 0.0, 0.0))] * 2
        assert fit.bad_segments == []

    def test_engine_tangents_are_zero_at_the_ends(self):
        """Read back with SplineShapeEntity.GetTangents (Workbench 1.9): a straight two-point
        road with its own tangents is not invalid however short."""
        assert auto_tangent_bad_segments([(0, 0, 0), (1, 0, 0)], 12.0) == []


class _Transformer:
    """WGS84 lon/lat × 1000 = terrain-local x/z metres; flat ground."""

    def transform_points(self, points, elevation_array=None):
        return [{"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
                for p in points]


def _generator(roads):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "2689x2689", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 5.376, "west": 0.0, "east": 5.376}},
        },
        road_data={"roads": roads},
        transformer=_Transformer(),
        elevation_array=None,
    )
    gen._reset_naming_state()
    return gen


def _karlstad_as_osm_roads():
    roads = []
    for i, r in enumerate(_karlstad()):
        prefab = r["prefab"].rsplit("/", 1)[-1].removesuffix(".et")
        roads.append({
            "osm_id": 5890000 + i, "name": "", "highway_type": "unclassified",
            "surface": "asphalt", "width_m": r["width_m"], "is_bridge": False,
            "is_tunnel": False, "enfusion_prefab": prefab,
            "spline_points": [{"x": x / 1000, "y": z / 1000, "z": 0} for x, _, z in r["points"]],
            "point_count": len(r["points"]),
        })
    return roads


class TestGeneratorCheck:
    """The roads.layer the generator writes, counted the way import_manifest.json reports it."""

    def test_the_census_roads_are_written_without_invalid_segments(self):
        gen = _generator([r for r in _karlstad_as_osm_roads()
                          if not r["enfusion_prefab"].startswith("RG_Runway")])
        out = gen._generate_roads_layer()
        check = gen.spline_check_summary()
        assert check["splines_checked"] >= 80
        assert check["splines_expected_invalid"] == 0
        assert check["segments_expected_invalid"] == 0
        assert check["splines"] == []
        # Every spline point carries its tangents, in the shape and in its RoadEntity.
        assert out.count("SplinePointData SplinePointData {") == out.count("ShapePoint ")

    def test_the_check_counts_splines_written_without_tangents(self):
        gen = _generator([])
        r = next(r for r in _karlstad() if r["invalid_segments"] >= 5)
        gen._check_spline("Road_X", "roads", [{"x": x, "y": y, "z": z} for x, y, z in r["points"]],
                          r["width_m"])
        check = gen.spline_check_summary()
        assert check["splines_expected_invalid"] == 1
        assert check["splines"][0]["entity"] == "Road_X"
        assert check["segments_expected_invalid"] > 0


class TestCurveFollowsTheRoad:
    """The heightmap levels the road's bed along its mapped line (#317), so the built curve must
    not leave that line further than the engine's own curve did, or than the fit's tolerance."""

    def test_no_census_road_strays_further_than_before(self):
        import numpy as np

        from services.road_spline_fit import (
            DROP_TOLERANCE_M, DROP_TOLERANCE_MAX_M, DROP_TOLERANCE_PER_WIDTH,
            _polyline_distance, _sample, catmull_rom_tangents,
        )

        def stray(P, tin, tout, line):
            curve = np.concatenate([_sample(P, tout, tin, j) for j in range(len(P) - 1)])
            return _polyline_distance(curve, line)

        over = []
        for r in _karlstad():
            P = np.asarray(r["points"], dtype=float)
            T, _ = catmull_rom_tangents(P)
            before = stray(P, T, T, P)
            tol = min(max(DROP_TOLERANCE_M, DROP_TOLERANCE_PER_WIDTH * r["width_m"]), DROP_TOLERANCE_MAX_M)
            for piece in fit_road_pieces(r["points"], r["width_m"]):
                Q = np.asarray(piece.points)
                tin = np.asarray([t[0] for t in piece.tangents])
                tout = np.asarray([t[1] for t in piece.tangents])
                if stray(Q, tin, tout, P) > max(before, tol) + 0.5:
                    over.append(r["name"])
        assert over == []
