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

from config.rivers import STREAM_DEPTH_M, STREAM_SOURCE_TAPER_M  # noqa: E402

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


# ---------------------------------------------------------------------------
# #315: a river drawn as an area
# ---------------------------------------------------------------------------

LAKE_TOP_Y = 60.0                          # the lake fills the flat floor below this


def _area(water_type, x0, y0, x1, y1, natural="water"):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]},
        "properties": {"water_type": water_type, "natural": natural},
    }


# A 30 m wide river area down the slope, its foot inside the lake.
RIVER_AREA = _area("river", STREAM_X - 15.0, 40.0, STREAM_X + 15.0, 380.0)
LAKE = _area("lake", 0.0, 0.0, N * CELL, LAKE_TOP_Y)
CENTRE = _line("river", [[STREAM_X, 380.0], [STREAM_X, 20.0]])


class TestRiverArea:
    def test_the_fixture_reproduces_the_issue(self):
        # Presence first: the river area is in the lake pass's mask, one
        # region with the lake, and the old lake levelling cut its top down.
        from services.heightmap_generator import STANDING_WATER_TAGS
        from services.utils.rasterize import rasterize_features_to_mask
        terrain = _valley_side()
        lake_mask = rasterize_features_to_mask(
            _features(RIVER_AREA, LAKE), N, N, BBOX, filter_tags=STANDING_WATER_TAGS,
        )
        labels, _ = ndimage.label(lake_mask)
        top = _px(STREAM_X, 360.0)
        assert labels[top] != 0 and labels[top] == labels[_px(10.0, 20.0)]
        old = flatten_water_in_heightmap(terrain, lake_mask, transition_px=3, pixel_size_m=CELL)
        assert terrain[top] - old[top] > 40.0

    def test_the_area_follows_its_centre_line_downhill(self):
        terrain = _valley_side()
        out, stats = carve_flowing_water(
            terrain, _features(RIVER_AREA, LAKE, CENTRE), BBOX, CELL,
        )
        assert stats["areas"] == 1 and stats["areas_without_line"] == 0
        for y in (100.0, 200.0, 300.0, 360.0):
            for dx in (-10.0, 0.0, 10.0):
                row, col = _px(STREAM_X + dx, y)
                assert 0.0 < terrain[row, col] - out[row, col] <= FLOW_MAX_CUT_M + 2.0
        # Across the width the level is the centre line's: flat across
        # (to within the shore ramp of one pixel).
        row, _ = _px(0.0, 300.0)
        _, c_left = _px(STREAM_X - 10.0, 0.0)
        _, c_right = _px(STREAM_X + 10.0, 0.0)
        assert out[row, c_left] == pytest.approx(out[row, c_right], abs=0.5)

    def test_an_area_with_no_centre_line_is_levelled_on_its_own_ground(self):
        terrain = _valley_side()
        out, stats = carve_flowing_water(terrain, _features(RIVER_AREA), BBOX, CELL)
        assert stats["areas"] == 1 and stats["areas_without_line"] == 1
        assert np.all(out <= terrain + 1e-9)

    def test_lines_alone_do_not_make_an_area(self):
        from services.heightmap_generator import _rasterize_flowing_area_mask
        assert not _rasterize_flowing_area_mask(_features(CENTRE, STREAM), N, N, BBOX).any()
        assert _rasterize_flowing_area_mask(_features(RIVER_AREA, CENTRE), N, N, BBOX).any()


class TestRiverAreaShore:
    def test_river_areas_have_a_shore_and_centre_lines_do_not(self):
        from services.surface_mask_generator import shore_water_polygons
        shore = shore_water_polygons(_features(LAKE, RIVER_AREA, CENTRE, STREAM))
        kinds = sorted(
            (f["properties"]["water_type"], f["geometry"]["type"]) for f in shore["features"]
        )
        assert kinds == [("lake", "Polygon"), ("river", "Polygon")]
        wet = _area("wetland", 0, 0, 10, 10, natural="wetland")
        assert shore_water_polygons(_features(wet))["features"] == []


# ---------------------------------------------------------------------------
# #628: the channel is cut below the surface the water is written at
# ---------------------------------------------------------------------------

TREAD_TOP_Y = 300.0
LIP_Y = 200.0                              # the ground drops here, going south


def _tread_and_drop(step_m: float) -> np.ndarray:
    """Level ground north of the lip, ``step_m`` lower south of it."""
    rows = np.arange(N)
    north_m = (N - 0.5 - rows) * CELL
    z = 20.0 + np.where(north_m >= LIP_Y, step_m, 0.0)
    return np.repeat(z[:, None], N, axis=1)


TREAD_STREAM = _line("stream", [[STREAM_X, TREAD_TOP_Y], [STREAM_X, 100.0]])


def _profile(terrain, feature):
    profiles: list = []
    out, _ = carve_flowing_water(terrain, _features(feature), BBOX, CELL, profiles_out=profiles)
    assert len(profiles) == 1
    return out, profiles[0]


def _bed_under(out, prof):
    rc = np.rint(prof["px"]).astype(int)
    return out[rc[:, 1], rc[:, 0]]


class TestTheChannelIsCutBelowTheWater:
    def test_the_fixture_has_a_tread_and_a_step(self):
        # Presence: the stepped level stays up along the tread and drops at
        # the lip, and the eased surface is most of the step below it there.
        _, prof = _profile(_tread_and_drop(0.6), TREAD_STREAM)
        level, surface = prof["level"], prof["surface_level"]
        assert np.diff(level).min() < -0.5
        assert (level - surface).max() > 0.45
        assert (surface <= level + 1e-9).all()

    def test_the_water_is_as_deep_on_the_tread_as_below_it(self):
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M
        out, prof = _profile(_tread_and_drop(0.6), TREAD_STREAM)
        depth = (prof["surface_level"] - RIVER_SURFACE_BELOW_LEVEL_M) - _bed_under(out, prof)
        # Past the source, where the channel grows to its depth (#620).
        grown = int(STREAM_SOURCE_TAPER_M / (0.5 * CELL)) + 1
        assert prof["source"] and depth[grown:].min() >= 0.30
        # The old carve cut below the stepped level only: the same water
        # would be under the bed at the lip.
        old_bed = prof["level"] - 0.6
        assert ((prof["surface_level"] - RIVER_SURFACE_BELOW_LEVEL_M) - old_bed).min() < 0.0

    def test_ground_is_still_only_lowered_and_the_level_is_as_before(self):
        terrain = _tread_and_drop(0.6)
        out, prof = _profile(terrain, TREAD_STREAM)
        assert np.all(out <= terrain + 1e-9)
        # ``level`` is what dams, joins and the area carve read: the stepped
        # level, never above the ground under the line.
        assert np.all(np.diff(prof["level"]) <= 1e-9)
        assert len(np.unique(np.round(prof["level"], 3))) == 2

    def test_a_high_step_is_cut_no_deeper_than_the_cap(self):
        from services.heightmap_generator import FLOW_EASE_MAX_DROP_M
        terrain = _tread_and_drop(1.6)
        out, prof = _profile(terrain, TREAD_STREAM)
        assert (prof["level"] - prof["surface_level"]).max() == pytest.approx(
            FLOW_EASE_MAX_DROP_M, abs=1e-6,
        )
        row, col = _px(STREAM_X, LIP_Y + 10.0)
        assert terrain[row, col] - out[row, col] <= FLOW_EASE_MAX_DROP_M + STREAM_DEPTH_M + 1e-6

    def test_a_ditch_is_not_eased(self):
        ditch = _line("ditch", [[STREAM_X, TREAD_TOP_Y], [STREAM_X, 100.0]])
        _, prof = _profile(_tread_and_drop(0.6), ditch)
        assert np.array_equal(prof["level"], prof["surface_level"])


class TestEaseLevelSteps:
    def test_a_level_with_a_rise_is_eased_section_by_section(self):
        from services.heightmap_generator import ease_level_steps
        # Falls in steps, rises over a barrier, falls in steps again.
        level = np.concatenate((
            np.repeat([10.0, 9.8, 9.6], 10), np.repeat([12.0], 4), np.repeat([9.5, 9.3], 10),
        ))
        along = np.arange(len(level), dtype=float)
        eased = ease_level_steps(level, along)
        assert (eased <= level + 1e-9).all()
        assert eased[30] == pytest.approx(12.0)             # the barrier's own level
        assert (eased[:30] <= 10.0 + 1e-9).all()            # nothing leaks across the rise
        assert np.abs(np.diff(eased[:30])).max() < 0.05     # no 0.2 m jump left
        assert np.abs(np.diff(eased[34:])).max() < 0.05

    def test_the_drop_below_the_level_is_bounded(self):
        from services.heightmap_generator import ease_level_steps
        level = np.concatenate((np.full(50, 10.0), np.full(50, 7.0)))
        eased = ease_level_steps(level, np.arange(100.0), max_drop_m=1.0)
        assert (level - eased).max() == pytest.approx(1.0)
        assert (eased <= level + 1e-9).all()


# ---------------------------------------------------------------------------
# #628: a wetland levelled after the carve leaves the streams their channel
# ---------------------------------------------------------------------------

class TestWetlandsLeaveTheChannel:
    WET_BESIDE = _area("wetland", STREAM_X + 6.0, 220.0, STREAM_X + 80.0, 320.0, natural="wetland")
    WET_ACROSS = _area("wetland", STREAM_X - 60.0, 220.0, STREAM_X + 60.0, 320.0, natural="wetland")

    def _run(self, wetland, keep):
        from services.heightmap_generator import flow_band_mask
        from services.utils.rasterize import rasterize_features_to_mask
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.02 * north_m)[:, None], N, axis=1)
        carved, _ = carve_flowing_water(terrain, _features(STREAM), BBOX, CELL)
        river_mask = _rasterize_river_mask(_features(STREAM), N, N, BBOX, CELL)
        wet = rasterize_features_to_mask(
            _features(wetland), N, N, BBOX, filter_tags={"water_type": ["wetland"]},
        )
        assert wet.sum() > 0
        band = flow_band_mask(river_mask)
        out = flatten_water_in_heightmap(
            carved, wet, transition_px=3, pixel_size_m=CELL, max_depth_m=1.0,
            shore_slope_m_per_m=0.3, keep_mask=band if keep else None,
        )
        return carved, out, band

    @pytest.mark.parametrize("wetland", [WET_BESIDE, WET_ACROSS])
    def test_the_fixture_reproduces_the_issue(self, wetland):
        # Presence: without the exception the levelling moves the channel.
        carved, out, band = self._run(wetland, keep=False)
        assert np.abs(out - carved)[band].max() > 0.2

    @pytest.mark.parametrize("wetland", [WET_BESIDE, WET_ACROSS])
    def test_the_channel_and_its_banks_are_left_as_carved(self, wetland):
        carved, out, band = self._run(wetland, keep=True)
        assert np.array_equal(out[band], carved[band])
        # ... and the wetland is still levelled beyond them.
        assert np.abs(out - carved)[~band].max() > 0.2


# ---------------------------------------------------------------------------
# #633: a flat river area's level is held by its shore
# ---------------------------------------------------------------------------

class TestAFlatAreaIsHeldByItsShore:
    # A pond-like widening, 30 m x 40 m, on level ground at 10 m; the water
    # in it (the ground the line reads) stands 0.8 m above that.
    # Its line lies inside it (as #602 draws one for an area that has
    # none), so the level it reads is the pond's own.
    POND = _area("stream", STREAM_X - 15.0, 180.0, STREAM_X + 15.0, 220.0)
    THROUGH = _line("stream", [[STREAM_X, 214.0], [STREAM_X, 186.0]])
    # The next pieces of the river, 4 m off at each end (an area split at a
    # bridge), with no line of their own here.
    ABOVE = _area("river", STREAM_X - 15.0, 224.0, STREAM_X + 15.0, 260.0)
    BELOW = _area("river", STREAM_X - 15.0, 140.0, STREAM_X + 15.0, 176.0)

    def _terrain(self, corridor=None):
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.0005 * north_m)[:, None], N, axis=1)
        r0, c0 = _px(STREAM_X - 15.0, 220.0)
        r1, c1 = _px(STREAM_X + 15.0, 180.0)
        if corridor is not None:
            ra, _ = _px(0.0, 262.0)
            rb, _ = _px(0.0, 138.0)
            terrain[ra:r0, c0:c1 + 1] += corridor
            terrain[r1 + 1:rb + 1, c0:c1 + 1] += corridor
        terrain[r0:r1 + 1, c0:c1 + 1] = 10.0 + 0.0005 * north_m[r0:r1 + 1, None] + 0.8
        return terrain

    def _flat_level(self, terrain, *more):
        flat = np.full(terrain.shape, np.nan)
        pond_only = np.zeros(terrain.shape, dtype=bool)
        r0, c0 = _px(STREAM_X - 14.0, 218.0)
        r1, c1 = _px(STREAM_X + 14.0, 182.0)
        pond_only[r0:r1 + 1, c0:c1 + 1] = True
        out, stats = carve_flowing_water(
            terrain, _features(self.POND, self.THROUGH, *more), BBOX, CELL,
            flat_area_level_out=flat,
        )
        return out, float(np.nanmedian(flat[pond_only])), stats

    def test_the_level_comes_down_to_the_shore(self):
        terrain = self._terrain()
        out, level, stats = self._flat_level(terrain)
        assert level == pytest.approx(10.1, abs=0.1)
        assert stats["areas_level_capped"] == 1
        # Presence: the line through the pond reads the pond's own height.
        profiles: list = []
        carve_flowing_water(
            terrain, _features(self.POND, self.THROUGH), BBOX, CELL, profiles_out=profiles,
        )
        assert profiles[0]["level"].max() == pytest.approx(10.9, abs=0.05)
        # The bed is carved below that level.
        row, col = _px(STREAM_X + 6.0, 200.0)
        assert out[row, col] < level - 0.5

    def test_the_inlet_and_the_outlet_are_not_the_shore(self):
        # The river's own bed lies 2 m lower at both ends: over a third of
        # the rim. It must not drain the pond.
        terrain = self._terrain(corridor=-2.0)
        _, level, stats = self._flat_level(terrain, self.ABOVE, self.BELOW)
        assert stats["areas"] == 3
        assert level == pytest.approx(10.1, abs=0.1)
        # Presence: read with those ends, the shore would be the river bed.
        _, drained, _ = self._flat_level(terrain)
        assert drained < 9.0

    def test_a_contained_area_keeps_the_lines_level(self):
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.0005 * north_m)[:, None], N, axis=1)
        r0, c0 = _px(STREAM_X - 15.0, 220.0)
        r1, c1 = _px(STREAM_X + 15.0, 180.0)
        terrain[r0:r1 + 1, c0:c1 + 1] -= 0.8               # a pool below its shore
        _, level, stats = self._flat_level(terrain)
        assert level == pytest.approx(9.3, abs=0.1)
        assert "areas_level_capped" not in stats


class TestALineThroughANarrowAreaLeavesItsShore:
    """#633 on SE_59N_15E: a river line (a 16 m channel) through a river
    area 12 m wide cut the shore away on both sides, and the area's water
    stood over the sunken bank along most of its outline. Inside an area the
    area's own carve cuts the bed; the line's channel stops at the outline."""

    # 12 m wide, 100 m long, on a gentle slope; a river line down its middle
    # that runs on past both ends.
    AREA = _area("river", STREAM_X - 6.0, 150.0, STREAM_X + 6.0, 250.0)
    LINE = _line("river", [[STREAM_X, 330.0], [STREAM_X, 70.0]])

    def _carve(self):
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.001 * north_m)[:, None], N, axis=1)
        flat = np.full(terrain.shape, np.nan)
        out, stats = carve_flowing_water(
            terrain, _features(self.AREA, self.LINE), BBOX, CELL, flat_area_level_out=flat,
        )
        return terrain, out, flat, stats

    def test_the_fixture_is_narrower_than_the_lines_channel(self):
        _, out, flat, stats = self._carve()
        assert stats["areas"] == 1 and stats["areas_flat"] == 1
        # Away from the area the river's channel is cut 3 px to each side.
        row, col = _px(STREAM_X, 110.0)
        assert out[row, col + 3] < 10.0 and out[row, col - 3] < 10.0
        assert np.isfinite(flat).sum() > 100

    def test_the_shore_holds_the_areas_level(self):
        terrain, out, flat, _ = self._carve()
        own = np.isfinite(flat)
        level = float(np.nanmedian(flat[own]))
        outside = ndimage.distance_transform_edt(~own)
        rim = (outside > 0) & (outside <= 1.5)
        # The sides of the area, away from where the line enters and leaves.
        r0, _ = _px(0.0, 240.0)
        r1, _ = _px(0.0, 160.0)
        sides = np.zeros_like(rim)
        sides[r0:r1 + 1, :] = True
        assert (rim & sides).sum() > 60                       # presence
        assert np.all(out[rim & sides] >= level - 0.05)
        # And the bed inside is cut below it.
        row, col = _px(STREAM_X, 200.0)
        assert out[row, col] < level - 0.5

    def test_the_bed_is_cut_below_the_eased_surface(self):
        """The area is carved from the surface the water is written at."""
        profiles: list = []
        carve_flowing_water(
            _valley_side(), _features(self.AREA, self.LINE), BBOX, CELL, profiles_out=profiles,
        )
        prof = profiles[0]
        out, _ = carve_flowing_water(_valley_side(), _features(self.AREA, self.LINE), BBOX, CELL)
        rc = np.rint(prof["px"][:, ::-1]).astype(int)
        r0, _ = _px(0.0, 240.0)
        r1, _ = _px(0.0, 160.0)
        inside = (rc[:, 0] >= r0) & (rc[:, 0] <= r1)
        assert inside.sum() > 50
        depth = prof["surface_level"][inside] - out[rc[inside, 0], rc[inside, 1]]
        assert depth.min() > 0.5


class TestAnAreasBedIsCutBelowTheEasedSurface:
    """A river area over a step in its line's level: the water is written
    at the eased surface, which leaves the stepped level well before the
    lip. Cut below the stepped level, the area's bed stood above that water
    along the tread (the same fault as #628's, in an area)."""

    AREA = _area("river", STREAM_X - 14.0, LIP_Y - 60.0, STREAM_X + 14.0, LIP_Y + 60.0)

    def _depth(self):
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M
        profiles: list = []
        out, stats = carve_flowing_water(
            _tread_and_drop(0.6), _features(self.AREA, TREAD_STREAM), BBOX, CELL,
            profiles_out=profiles,
        )
        prof = profiles[0]
        rc = np.rint(prof["px"]).astype(int)
        _, col0 = _px(STREAM_X, 0.0)
        r_top, _ = _px(0.0, LIP_Y + 50.0)
        r_bot, _ = _px(0.0, LIP_Y - 50.0)
        inside = (rc[:, 1] >= r_top) & (rc[:, 1] <= r_bot)
        water = prof["surface_level"] - RIVER_SURFACE_BELOW_LEVEL_M
        return (water - out[rc[:, 1], rc[:, 0]])[inside], prof, inside, stats

    def test_the_fixture_is_a_sloping_area_over_a_step(self):
        depth, prof, inside, stats = self._depth()
        assert stats["areas"] == 1 and not stats.get("areas_flat")
        assert inside.sum() > 40
        assert (prof["level"] - prof["surface_level"])[inside].max() > 0.45

    def test_the_water_covers_the_bed_all_the_way(self):
        depth, prof, inside, _ = self._depth()
        assert depth.min() >= 0.30

    def test_and_from_shore_to_shore(self):
        """Near the shore the bed is shallow: there the stepped level put
        it above the water along the tread."""
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M
        profiles: list = []
        out, _ = carve_flowing_water(
            _tread_and_drop(0.6), _features(self.AREA, TREAD_STREAM), BBOX, CELL,
            profiles_out=profiles,
        )
        prof = profiles[0]
        rc = np.rint(prof["px"]).astype(int)
        water_by_row = {}
        for r, w in zip(rc[:, 1], prof["surface_level"] - RIVER_SURFACE_BELOW_LEVEL_M):
            water_by_row[r] = min(w, water_by_row.get(r, np.inf))
        r_top, c0 = _px(STREAM_X - 12.5, LIP_Y + 50.0)
        r_bot, c1 = _px(STREAM_X + 12.5, LIP_Y - 50.0)
        depths = np.array([
            water_by_row[r] - out[r, c0:c1 + 1].max() for r in range(r_top, r_bot + 1)
        ])
        assert len(depths) > 40
        assert depths.min() >= 0.2


class TestANarrowFlatAreaIsCappedByItsShore:
    """The line through a narrow area runs within a few pixels of its whole
    shore: only where the line enters and leaves is left out of the shore."""

    def test_a_narrow_pond_above_its_shore_is_capped(self):
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.0005 * north_m)[:, None], N, axis=1)
        r0, c0 = _px(STREAM_X - 3.0, 240.0)
        r1, c1 = _px(STREAM_X + 3.0, 160.0)
        terrain[r0:r1 + 1, c0:c1 + 1] += 0.8
        area = _area("stream", STREAM_X - 3.0, 160.0, STREAM_X + 3.0, 240.0)
        line = _line("stream", [[STREAM_X, 236.0], [STREAM_X, 164.0]])
        flat = np.full(terrain.shape, np.nan)
        _, stats = carve_flowing_water(
            terrain, _features(area, line), BBOX, CELL, flat_area_level_out=flat,
        )
        assert stats.get("areas_level_capped") == 1
        assert float(np.nanmedian(flat[np.isfinite(flat)])) == pytest.approx(10.1, abs=0.1)


class TestAStreamsChannel:
    """#628, #620: a stream's channel is ``STREAM_DEPTH_M`` deep (it was
    0.6 m: 0.33 m of water at the median, the bed showing through), and it
    grows to that from a quarter over ``STREAM_SOURCE_TAPER_M`` where the
    stream starts from nothing."""

    GROWN = int(STREAM_SOURCE_TAPER_M / (0.5 * CELL)) + 2

    @staticmethod
    def _depth(feature, *more):
        profiles: list = []
        terrain = _valley_side()
        out, _ = carve_flowing_water(
            terrain, _features(feature, *more), BBOX, CELL, profiles_out=profiles,
        )
        prof = next(p for p in profiles if p["water_type"] == feature["properties"]["water_type"])
        return prof, prof["surface_level"] - _bed_under(out, prof)

    def test_a_metre_deep_past_its_source(self):
        prof, depth = self._depth(STREAM)
        assert prof["source"]
        grown = depth[self.GROWN:-self.GROWN]
        assert len(grown) > 50
        assert np.median(grown) == pytest.approx(STREAM_DEPTH_M, abs=0.05)
        assert grown.min() > STREAM_DEPTH_M - 0.2

    def test_a_source_grows_to_its_depth(self):
        _, depth = self._depth(STREAM)
        # (The fixture's ground is steep: the level steps down a cell at a
        # time, so the depth is read over a few samples.)
        start, half, grown = (
            depth[k:k + 4].mean() for k in (0, self.GROWN // 2, self.GROWN)
        )
        assert start < 0.5 * STREAM_DEPTH_M
        assert start + 0.2 < half < grown - 0.1

    def test_a_stream_out_of_a_lake_or_off_the_map_is_no_source(self):
        tarn = _area("lake", STREAM_X - 30.0, 360.0, STREAM_X + 30.0, 399.0)
        prof, depth = self._depth(STREAM, tarn)
        assert not prof["source"]
        # Past the tarn's own shore the channel is at its depth at once.
        first = int((380.0 - 356.0) / (0.5 * CELL))
        assert depth[first:first + 6].min() > STREAM_DEPTH_M - 0.2
        off_map = _line("stream", [[STREAM_X, N * CELL - 1.0], [STREAM_X, RIVER_Y]])
        prof, _ = self._depth(off_map)
        assert not prof["source"]

    def test_a_ditch_is_cut_as_before(self):
        _, depth = self._depth(_line("ditch", [[STREAM_X, 380.0], [STREAM_X, RIVER_Y]]))
        assert np.median(depth) < 0.75 * STREAM_DEPTH_M
