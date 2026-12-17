"""
#598: no road spline whose Catmull-Rom curve backs up over a short segment.

SE_59N_15E (v1.48.1) crashed Workbench in Game Master twice at the same
instruction, building the road mesh of a tertiary road at (2599, 4520). The
spline there had a 2.0 m segment between segments of 13.3 m and 7.2 m
(points 21-24 of ``Road_Asphalt_NE_004``, where the road meets a bridge
deck: ``hold_on_decks`` puts a point on the deck's end and one
``_INSIDE_STEP_M`` = 2 m from it): drawn as Workbench draws it (uniform
Catmull-Rom), the curve over the short segment stalls and backs up 1.8 cm.
Those points are the fixture here, as written to ``roads.layer`` (relative
to the spline origin).

What the runs showed (Tools 1.9.0.42): this spline, and Sthlm584's
Vasagatan_013 (a 7.7 m segment beside a 56 m one), crash at load or in the
editor every time; with the spacing graded both load and fly clean. Splines
that back up metres at a sharp bend did not crash, so the engine's exact
trigger is not isolated: the rule is the graded spacing, and "no segment
backs up" is how the tests see that it holds.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.spline_spacing import (  # noqa: E402
    MAX_SEGMENT_RATIO,
    catmull_rom_backtracks,
    grade_spacing,
)

# Road_Asphalt_NE_004 sp_19..sp_24 (x, y, z), SE_59N_15E v1.48.1.
NE_004_END = [
    (-31.357, -4.309, 486.236),
    (-39.479, -5.178, 543.834),
    (-48.544, -5.505, 597.011),
    (-51.563, -5.400, 610.005),
    (-52.016, -5.290, 611.953),
    (-53.645, -5.328, 618.967),
]


def _pts(rows):
    return [{"x": x, "y": y, "z": z} for x, y, z in rows]


def _xz(points):
    return [(p["x"], p["z"]) for p in points]


def _seg_lengths(points):
    return [math.hypot(b["x"] - a["x"], b["z"] - a["z"]) for a, b in zip(points, points[1:])]


def _on_segment(p, a, b, tol=1e-6):
    """p lies on the straight segment a-b (x, y and z)."""
    ab = [b[k] - a[k] for k in ("x", "y", "z")]
    ap = [p[k] - a[k] for k in ("x", "y", "z")]
    n2 = sum(c * c for c in ab)
    t = sum(u * v for u, v in zip(ab, ap)) / n2
    if not -tol <= t <= 1 + tol:
        return False
    return all(abs(ap[i] - t * ab[i]) < 1e-6 for i in range(3))


class TestCrashFixture:
    def test_the_crash_spline_backs_up(self):
        """The fixture really is the bad shape: the 2 m segment (index 3
        here, sp_22 -> sp_23 in the layer) runs backwards as drawn."""
        back = dict(catmull_rom_backtracks(_xz(_pts(NE_004_END))))
        assert 3 in back
        assert back[3] > 0.01

    def test_graded_spline_does_not(self):
        pts = _pts(NE_004_END)
        out = grade_spacing(pts)
        assert catmull_rom_backtracks(_xz(out)) == []
        assert len(out) > len(pts)

    def test_originals_kept_in_order_and_new_points_on_the_line(self):
        pts = _pts(NE_004_END)
        out = grade_spacing(pts)
        # every original point is still there, unchanged, in order
        idx = [next(i for i, q in enumerate(out) if q is p) for p in pts]
        assert idx == sorted(idx)
        # every added point lies on the original segment it splits
        for k in range(len(pts) - 1):
            for q in out[idx[k] + 1:idx[k + 1]]:
                assert _on_segment(q, pts[k], pts[k + 1])

    def test_neighbour_ratio_capped(self):
        out = grade_spacing(_pts(NE_004_END))
        lengths = _seg_lengths(out)
        for a, b in zip(lengths, lengths[1:]):
            assert max(a, b) <= MAX_SEGMENT_RATIO * min(a, b) * (1 + 1e-6)


class TestGradeSpacing:
    def test_even_spline_untouched(self):
        pts = _pts([(0, 0, 0), (10, 0, 0), (20, 0, 1), (30, 0, 0)])
        assert grade_spacing(pts) is pts

    def test_short_two_point_inputs_untouched(self):
        pts = _pts([(0, 0, 0), (100, 0, 0)])
        assert grade_spacing(pts) is pts

    @pytest.mark.parametrize("short,long_", [(0.5, 137.0), (2.0, 125.0), (2.0, 13.3)])
    def test_short_between_long_graded(self, short, long_):
        """#509's ESOK2 crash shape (0.5 m between 70-137 m) and this one."""
        rows = [(0, 0, 0), (long_, 0, 0.0), (long_ + short, 0, 0.3), (2 * long_ + short, 0, 0.0)]
        pts = _pts(rows)
        assert catmull_rom_backtracks(_xz(pts))
        out = grade_spacing(pts)
        assert catmull_rom_backtracks(_xz(out)) == []
        # graded geometrically, not densified throughout
        assert len(out) - len(pts) <= 2 * math.ceil(math.log(long_ / short, MAX_SEGMENT_RATIO)) + 2

    def test_repeated_point_is_left_alone(self):
        pts = _pts([(0, 0, 0), (50, 0, 0), (50, 0, 0), (100, 0, 0)])
        assert grade_spacing(pts) is pts


class _HeightTransformer:
    """x = lon * 1000, z = lat * 1000, y = the input's z (a height)."""

    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": float(p["z"]), "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def test_roads_layer_writes_no_backing_up_spline():
    """The writer grades the spacing: the NE_004 end, written through the
    roads layer (its heights keep the 2 m pair through the simplifier here),
    no longer backs up anywhere, in ShapePoints or SplinePoints."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    origin = (2651.01, 3909.472)
    pts = [{"x": (origin[0] + x) / 1000, "y": (origin[1] + z) / 1000, "z": 40 + y}
           for x, y, z in NE_004_END]
    road = {
        "osm_id": 28918842, "name": "", "highway_type": "tertiary", "surface": "asphalt",
        "width_m": 5.0, "is_bridge": False, "is_tunnel": False,
        "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow", "spline_points": pts,
        "point_count": len(pts),
    }
    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "2433x2433", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 4.864, "west": 0.0, "east": 4.864}},
        },
        road_data={"roads": [road]},
        transformer=_HeightTransformer(),
        elevation_array=None,
    )
    gen._reset_naming_state()
    out = gen._generate_roads_layer()

    shape = re.search(r"\n Points \{\n(.*?)\n \}\n", out, re.S)
    assert shape, out[:2000]
    written = [tuple(map(float, m)) for m in re.findall(
        r"Position ([-\d.]+) ([-\d.]+) ([-\d.]+)", shape.group(1))]
    # populated: the short pair survived simplification, so the case is real
    gaps = [math.hypot(b[0] - a[0], b[2] - a[2]) for a, b in zip(written, written[1:])]
    assert min(gaps) < 2.5
    assert catmull_rom_backtracks([(x, z) for x, _, z in written]) == []
    assert gen.road_points_graded > 0

    spline = re.search(r"\n(\s+)SplinePoints \{\n(.*?)\n\1\}\n", out, re.S)
    assert spline
    built = [tuple(map(float, m)) for m in re.findall(
        r"Position ([-\d.]+) ([-\d.]+) ([-\d.]+)", spline.group(2))]
    assert built == written
