"""#398: the map's biggest forest was dropped from vegetation.layer.

Two causes, both tested here with populated input and a control:

* A forest that fills most of the map has a long, ragged edge. At the old
  50 m ceiling of the topology-preserving simplify it still had more than
  MAX_SPLINE_POINTS_NATURAL points, so it fell to uniform decimation. That
  ring cut across itself, ``_ensure_simple_ring`` gave up, and the forest was
  skipped (then logged as "fewer than 3 in-bounds points after clipping").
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


class TestSkipLogTellsOutsideFromLost:
    """A forest beyond the map edge is harmless; one that reaches the map
    and yields no spline is lost. The log must never mix them up (#398:
    the lost forest hid behind a line that read like the harmless case)."""

    INSIDE = _ring(0.1, 0.1, 0.3, 0.3)
    OUTSIDE = _ring(0.6, 0.6, 0.7, 0.7)  # past the 512 m terrain

    def _run(self, tmp_path, caplog, forests):
        import logging
        caplog.set_level(logging.INFO, logger="services.enfusion_project_generator")
        gen, _ = _generate(
            tmp_path, forest=[_poly(r, leaf_type="needleleaved") for r in forests],
            obstacles=False, dims=DIMS,
        )
        lines = [r.getMessage() for r in caplog.records
                 if r.getMessage().startswith("ForestArea:")]
        return gen, lines

    def test_outside_forest_is_counted_as_outside(self, tmp_path, caplog):
        gen, lines = self._run(tmp_path, caplog, [self.INSIDE, self.OUTSIDE])
        assert len(_forest_splines(gen)) == 1
        assert any("1 polygon(s) lie wholly outside the terrain" in m for m in lines), lines
        assert not any("dropped" in m for m in lines), lines

    def test_lost_forest_is_reported_as_dropped(self, tmp_path, caplog, monkeypatch):
        # Force the #398 failure: the in-map forest's ring cannot be made
        # simple. It must be reported as dropped, not as outside the map.
        monkeypatch.setattr(
            EnfusionProjectGenerator, "_ensure_simple_ring",
            staticmethod(lambda pts: None),
        )
        gen, lines = self._run(tmp_path, caplog, [self.INSIDE])
        assert not _forest_splines(gen)
        dropped = [r for r in caplog.records
                   if "dropped 1 polygon(s) that reach the terrain" in r.getMessage()]
        assert dropped, lines
        import logging
        assert dropped[0].levelno == logging.WARNING
        assert not any("outside the terrain" in m for m in lines), lines

    def test_failed_clip_of_an_in_map_ring_is_dropped(self, tmp_path, caplog, monkeypatch):
        # The clip itself comes back empty for a ring that does cover the
        # map: that is a loss too, never "outside".
        monkeypatch.setattr(
            EnfusionProjectGenerator, "_clip_ring_to_terrain",
            lambda self, pts: [],
        )
        gen, lines = self._run(tmp_path, caplog, [self.INSIDE])
        assert not _forest_splines(gen)
        assert any("dropped 1 polygon(s)" in m for m in lines), lines
        assert not any("outside the terrain" in m for m in lines), lines


class TestRingMissesTerrain:
    def _gen(self):
        g = EnfusionProjectGenerator.__new__(EnfusionProjectGenerator)
        g.terrain_width = g.terrain_depth = SIZE_M
        return g

    @pytest.mark.parametrize("ring, outside", [
        ((600, 600, 700, 700), True),      # beyond the north-east corner
        ((-300, 100, -10, 200), True),     # west of the map
        ((100, 100, 200, 200), False),     # inside
        ((-100, -100, 50, 50), False),     # across the corner
        ((-100, -100, 900, 900), False),   # encloses the map
    ])
    def test_overlap(self, ring, outside):
        x0, z0, x1, z1 = ring
        pts = [{"x": x, "y": 0.0, "z": z}
               for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
        assert self._gen()._ring_misses_terrain(pts) is outside
