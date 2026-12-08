"""#304: rivers and streams are carved along their own downhill profile.

The old pass levelled every connected river region to one level, so a
stream network climbing a valley side was cut down to the river it joins.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from services.heightmap_generator import (
    FLOW_MAX_CUT_M,
    _carve_flowing_water_step,
    _rasterize_river_mask,
    bounded_downhill_levels,
    carve_flowing_water,
    flatten_water_in_heightmap,
)

CELL = 2.0
N = 200                                    # 400 m x 400 m
BBOX = (0.0, 0.0, N * CELL, N * CELL)      # projected metres, north up
RIVER_Y = 20.0                             # the river runs west-east here
STREAM_X = 200.0                           # the stream runs north-south here


def _valley_side() -> np.ndarray:
    """Flat floor along the river, then ground rising 0.15 m/m northwards."""
    rows = np.arange(N)
    north_m = (N - 0.5 - rows) * CELL       # row 0 is the north edge
    z = 10.0 + np.maximum(0.0, north_m - 40.0) * 0.15
    return np.repeat(z[:, None], N, axis=1)


def _line(water_type, coords):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {"water_type": water_type},
    }


def _features(*features):
    return {"type": "FeatureCollection", "features": list(features)}


RIVER = _line("river", [[0.0, RIVER_Y], [N * CELL, RIVER_Y]])
# Drawn downstream, as OSM draws a waterway: from the top of the slope to
# the river.
STREAM = _line("stream", [[STREAM_X, 380.0], [STREAM_X, RIVER_Y]])


def _px(x_m, y_m):
    return int((N * CELL - y_m) / CELL), int(x_m / CELL)


def _lower_bank_30m(terrain, row, col):
    off = int(30 / CELL)
    return min(terrain[row, col - off], terrain[row, col + off])


class TestTheIssueFixture:
    """A stream down a slope joining a flat river (the issue's own test)."""

    def test_the_fixture_reproduces_the_issue(self):
        # Presence first: the stream and the river are one connected
        # region, and the slope is far more than the 2 m carve ceiling.
        terrain = _valley_side()
        mask = _rasterize_river_mask(_features(RIVER, STREAM), N, N, BBOX, CELL)
        labels, _ = ndimage.label(mask)
        top = _px(STREAM_X, 370.0)
        mouth = _px(10.0, RIVER_Y)
        assert labels[top] != 0 and labels[top] == labels[mouth]
        assert terrain[top] - terrain[mouth] > 40.0

        # The old per-region level cut the top of the stream by the slope.
        old = flatten_water_in_heightmap(
            terrain, mask, transition_px=3, pixel_size_m=CELL,
            max_depth_m=2.0, shore_slope_m_per_m=0.3,
        )
        assert terrain[top] - old[top] > 40.0

    def test_no_stream_pixel_is_cut_far_below_the_ground_beside_it(self):
        terrain = _valley_side()
        out, stats = carve_flowing_water(terrain, _features(RIVER, STREAM), BBOX, CELL)
        assert stats["lines"] == 2
        _, col = _px(STREAM_X, 0.0)
        worst = 0.0
        for y in np.arange(40.0, 370.0, CELL):
            row, _ = _px(STREAM_X, y)
            worst = max(worst, _lower_bank_30m(terrain, row, col) - out[row, col])
        assert worst <= 3.0
        # And the stream does have a bed.
        row, _ = _px(STREAM_X, 200.0)
        assert out[row, col] < terrain[row, col] - 0.2

    def test_the_river_is_still_carved(self):
        terrain = _valley_side()
        out, _ = carve_flowing_water(terrain, _features(RIVER, STREAM), BBOX, CELL)
        row, col = _px(100.0, RIVER_Y)
        assert out[row, col] == pytest.approx(terrain[row, col] - 2.0, abs=0.01)


class TestLoneStream:
    """Comment 1 of the issue: a stream joined to nothing was levelled too."""

    def test_the_bed_spans_the_slope(self):
        terrain = _valley_side()
        out, _ = carve_flowing_water(terrain, _features(STREAM), BBOX, CELL)
        _, col = _px(STREAM_X, 0.0)
        rows = [_px(STREAM_X, y)[0] for y in np.arange(60.0, 360.0, CELL)]
        bed = out[rows, col]
        ground = terrain[rows, col]
        assert bed.max() - bed.min() == pytest.approx(ground.max() - ground.min(), abs=1.0)
        assert np.all(ground - bed <= 2.0 + 1e-6)

    def test_a_stream_drawn_uphill_still_follows_the_ground(self):
        terrain = _valley_side()
        reversed_stream = _line("stream", [[STREAM_X, RIVER_Y], [STREAM_X, 380.0]])
        out, stats = carve_flowing_water(terrain, _features(reversed_stream), BBOX, CELL)
        _, col = _px(STREAM_X, 0.0)
        row, _ = _px(STREAM_X, 300.0)
        assert terrain[row, col] - out[row, col] <= 2.0
        assert stats["capped"] == 0


class TestLevels:
    def test_never_rise_and_never_above_the_ground(self):
        rng = np.random.default_rng(304)
        ground = np.linspace(100.0, 60.0, 400) + rng.normal(0.0, 0.4, 400)
        levels, capped = bounded_downhill_levels(ground, FLOW_MAX_CUT_M)
        assert capped == 0                              # presence of the plain case
        assert np.all(levels <= ground + 1e-9)
        assert np.all(np.diff(levels) <= 1e-9)
        assert np.max(ground - levels) <= FLOW_MAX_CUT_M

    def test_an_embankment_is_cut_only_down_to_the_cap(self):
        ground = np.linspace(50.0, 40.0, 101)
        levels, capped = bounded_downhill_levels(ground, FLOW_MAX_CUT_M)
        assert capped == 0
        bumped = ground.copy()
        bumped[45:55] += 10.0                           # a road embankment
        levels, capped = bounded_downhill_levels(bumped, FLOW_MAX_CUT_M)
        assert capped > 0
        assert np.max(bumped - levels) == pytest.approx(FLOW_MAX_CUT_M)
        # Downstream of the embankment the level follows the ground again.
        assert levels[70] == pytest.approx(ground[70])

    def test_a_pit_is_not_carried_downstream(self):
        ground = np.linspace(50.0, 40.0, 101)
        ground[20] -= 15.0
        levels, _ = bounded_downhill_levels(ground, FLOW_MAX_CUT_M)
        assert np.all(ground[30:] - levels[30:] <= FLOW_MAX_CUT_M + 1e-9)
        assert levels[60] == pytest.approx(ground[60])

    def test_a_start_level_ties_the_line_to_the_one_flowing_in(self):
        ground = np.full(10, 20.0)
        levels, _ = bounded_downhill_levels(ground, FLOW_MAX_CUT_M, start_level=19.0)
        assert levels[0] == pytest.approx(19.0)


class TestOnlyFlowingWater:
    def test_lakes_and_nothing_flowing_leave_the_ground_alone(self):
        terrain = _valley_side()
        lake = {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[[50, 50], [90, 50], [90, 90], [50, 50]]]},
            "properties": {"water_type": "lake", "natural": "water"},
        }
        out, stats = carve_flowing_water(terrain, _features(lake), BBOX, CELL)
        assert stats["lines"] == 0
        assert np.array_equal(out, terrain)

    def test_ground_is_only_ever_lowered(self):
        terrain = _valley_side()
        out, _ = carve_flowing_water(terrain, _features(RIVER, STREAM), BBOX, CELL)
        assert (out < terrain - 0.1).any()              # something was carved
        assert np.all(out <= terrain + 1e-9)


class TestStep:
    class _Job:
        def __init__(self):
            self.logs = []
            self.degradations = []

        def add_log(self, message, level="info"):
            self.logs.append((level, message))

    def test_the_step_carves(self):
        terrain = _valley_side()
        job = self._Job()
        out = _carve_flowing_water_step(terrain, _features(STREAM), BBOX, CELL, None, job)
        assert (out < terrain - 0.1).any()
        assert not job.degradations

    def test_ground_inside_a_lake_is_left_to_the_lake_pass(self):
        terrain = _valley_side()
        lake = np.zeros(terrain.shape, bool)
        row, col = _px(STREAM_X, 200.0)
        lake[row - 5:row + 5, col - 5:col + 5] = True
        job = self._Job()
        out = _carve_flowing_water_step(terrain, _features(STREAM), BBOX, CELL, None, job)
        assert out[row, col] < terrain[row, col] - 0.2          # carved without the lake
        out = _carve_flowing_water_step(
            terrain, _features(STREAM), BBOX, CELL, None, job, standing_mask=lake,
        )
        assert out[row, col] == terrain[row, col]
        assert out[row + 20, col] < terrain[row + 20, col] - 0.2

    def test_a_failure_leaves_the_streams_uncarved_and_flags_the_run(self, monkeypatch):
        import services.heightmap_generator as hg

        def _boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(hg, "carve_flowing_water", _boom)
        terrain = _valley_side()
        job = self._Job()
        out = hg._carve_flowing_water_step(terrain, _features(STREAM), BBOX, CELL, None, job)
        assert out is terrain
        assert [d["key"] for d in job.degradations] == ["stream_beds_unavailable"]
