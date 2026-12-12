"""#398: the map's biggest forest was dropped from vegetation.layer.

Two causes, both tested here with populated input and a control:

* A forest that fills most of the map has a long, ragged edge. At the old
  50 m ceiling of the topology-preserving simplify it still had more than
  MAX_SPLINE_POINTS_NATURAL points, so it fell to uniform decimation. That
  ring cut across itself, ``_ensure_simple_ring`` gave up, and the forest was
  skipped ("fewer than 3 in-bounds points after clipping").
* ``normalize_polygons`` unioned touching forests of every type, so scrub
  against a conifer wood became conifer forest.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

pytest.importorskip("shapely")

from shapely.geometry import Polygon  # noqa: E402

from config.enfusion import MAX_SPLINE_POINTS_NATURAL  # noqa: E402
from services.enfusion_project_generator import EnfusionProjectGenerator  # noqa: E402
from services.spline_cleanup import normalize_polygons  # noqa: E402
from tests.test_forest_planter import _collection, _generate, _poly, _ring  # noqa: E402

# A 257 x 257 vertex grid at 2 m: a 512 m terrain.
DIMS = "257x257"
SIZE_M = 512.0


def _comb(teeth: int, depth_m: float, *, x0=-0.1, x1=0.62, base_z=0.12, top=0.62):
    """A forest that covers the map north of a ragged southern edge: *teeth*
    narrow tongues reaching *depth_m* south of ``base_z`` (all in km, the
    test transformer's lon/lat x 1000). The other three sides lie outside
    the terrain."""
    ring = [[x0, top], [x0, base_z]]
    span = x1 - x0
    for i in range(teeth):
        a = x0 + span * (i + 0.2) / teeth
        b = x0 + span * (i + 0.5) / teeth
        ring += [[a, base_z], [a, base_z - depth_m / 1000.0],
                 [b, base_z - depth_m / 1000.0], [b, base_z]]
    ring += [[x1, base_z], [x1, top], [x0, top]]
    return ring


def _local(ring):
    return [{"x": x * 1000.0, "y": 0.0, "z": z * 1000.0} for x, z in ring[:-1]]


class TestRaggedRingSurvivesSimplify:
    def test_ring_is_simple_and_within_the_cap(self):
        pts = _local(_comb(150, 80.0))
        assert len(pts) > 4 * MAX_SPLINE_POINTS_NATURAL  # populated input
        out = EnfusionProjectGenerator._simplify_local_ring(pts)
        assert 3 <= len(out) <= MAX_SPLINE_POINTS_NATURAL
        assert EnfusionProjectGenerator._ensure_simple_ring(out) is not None
        poly = Polygon([(p["x"], p["z"]) for p in out])
        assert poly.is_valid
        # Still the same forest, not a sliver of it.
        source = Polygon([(p["x"], p["z"]) for p in pts])
        assert poly.symmetric_difference(source).area < 0.15 * source.area

    def test_control_a_plain_ring_keeps_its_points(self):
        pts = _local(_comb(10, 80.0))
        assert len(pts) < MAX_SPLINE_POINTS_NATURAL
        out = EnfusionProjectGenerator._simplify_local_ring(pts)
        assert len(out) == len(pts)


def _forest_splines(gen):
    return [f for f in gen.forest_splines if f.get("generator_fq")]


class TestBigForestIsPlanted:
    """The whole generation path, with the test transformer (km x 1000)."""

    @pytest.mark.parametrize("ring", [
        pytest.param(_comb(150, 80.0), id="ragged-edge"),
        pytest.param(_ring(-0.5, -0.5, 1.0, 1.0), id="encloses-the-map"),
    ])
    def test_forest_is_written_and_planted(self, tmp_path, ring):
        gen, layers = _generate(
            tmp_path, forest=[_poly(ring, leaf_type="needleleaved")],
            obstacles=False, dims=DIMS,
        )
        splines = _forest_splines(gen)
        assert len(splines) == 1, layers["vegetation"][:400]
        planted = splines[0]["tree_count"]
        # The forest covers most of the map; its trees must too.
        covered = Polygon(ring).intersection(
            Polygon(_ring(0, 0, SIZE_M / 1000, SIZE_M / 1000))
        ).area * 1e6
        assert covered > 0.5 * SIZE_M ** 2
        assert planted > 0
        assert gen.tree_summary()["tree_count"] >= planted


class TestForestTypesStayApart:
    SCRUB = _ring(0.1, 0.1, 0.2, 0.2)
    WOOD = _ring(0.2, 0.1, 0.3, 0.2)  # shares the edge x = 0.2

    def _features(self, scrub_type="scrub"):
        return [
            _poly(self.SCRUB, forest_type=scrub_type, type=scrub_type),
            _poly(self.WOOD, forest_type="coniferous", type="wood"),
        ]

    def test_touching_scrub_and_conifer_stay_two(self):
        out = normalize_polygons(self._features(), "forest", group_by="forest_type")
        types = sorted(f["properties"]["forest_type"] for f in out)
        assert types == ["coniferous", "scrub"]

    def test_control_same_type_still_merges(self):
        out = normalize_polygons(
            self._features(scrub_type="coniferous"), "forest",
            group_by="forest_type",
        )
        assert len(out) == 1

    def test_control_without_group_by_they_merge(self):
        assert len(normalize_polygons(self._features(), "forest")) == 1

    def test_generator_keeps_scrub_as_scrub(self, tmp_path):
        scrub = _poly(self.SCRUB, type="scrub")
        wood = _poly(self.WOOD, type="wood", leaf_type="needleleaved")
        gen, layers = _generate(
            tmp_path, forest=[scrub, wood], obstacles=False, dims=DIMS,
        )
        kinds = sorted(f.get("forest_type") for f in gen.forest_splines)
        assert len(gen.forest_splines) == 2, kinds
        assert "scrub" in kinds and "coniferous" in kinds
