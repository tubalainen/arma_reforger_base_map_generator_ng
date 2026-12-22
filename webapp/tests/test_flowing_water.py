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

from config.rivers import (  # noqa: E402
    FIELD_STREAM_DEPTH_M,
    FIELD_STREAM_MIN_RUN_M,
    STREAM_BED_NOISE_M,
    STREAM_DEPTH_M,
    STREAM_MEANDER_SHARE,
    STREAM_SOURCE_TAPER_M,
)

CELL = 2.0
N = 200                                    # 400 m x 400 m
# #684: N vertices span N - 1 cells; vertex (r, c) is at (c, N - 1 - r) cells.
SPAN = (N - 1) * CELL
BBOX = (0.0, 0.0, SPAN, SPAN)              # projected metres, north up
RIVER_Y = 20.0                             # the river runs west-east here
STREAM_X = 200.0                           # the stream runs north-south here


def _valley_side() -> np.ndarray:
    """Flat floor along the river, then ground rising 0.15 m/m northwards."""
    rows = np.arange(N)
    north_m = (N - 1 - rows) * CELL       # row 0 is the north edge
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


RIVER = _line("river", [[0.0, RIVER_Y], [SPAN, RIVER_Y]])
# Drawn downstream, as OSM draws a waterway: from the top of the slope to
# the river.
STREAM = _line("stream", [[STREAM_X, 380.0], [STREAM_X, RIVER_Y]])


def _px(x_m, y_m):
    return int(round((SPAN - y_m) / CELL)), int(round(x_m / CELL))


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
LAKE = _area("lake", 0.0, 0.0, SPAN, LAKE_TOP_Y)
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
    north_m = (N - 1 - rows) * CELL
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
        assert terrain[row, col] - out[row, col] <= (
            FLOW_EASE_MAX_DROP_M + STREAM_DEPTH_M + STREAM_BED_NOISE_M / 2.0 + 1e-6
        )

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
        north_m = (N - 1 - rows) * CELL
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
        north_m = (N - 1 - rows) * CELL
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
        north_m = (N - 1 - rows) * CELL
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
        north_m = (N - 1 - rows) * CELL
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
        north_m = (N - 1 - rows) * CELL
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
        # Its pools and shallows (#620) are half STREAM_BED_NOISE_M either way.
        assert np.median(grown) == pytest.approx(STREAM_DEPTH_M, abs=STREAM_BED_NOISE_M / 2.0 + 0.05)
        assert grown.min() > STREAM_DEPTH_M - STREAM_BED_NOISE_M / 2.0 - 0.2
        assert np.ptp(grown) > 0.05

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
        off_map = _line("stream", [[STREAM_X, SPAN - 1.0], [STREAM_X, RIVER_Y]])
        prof, _ = self._depth(off_map)
        assert not prof["source"]

    def test_a_ditch_is_cut_as_before(self):
        _, depth = self._depth(_line("ditch", [[STREAM_X, 380.0], [STREAM_X, RIVER_Y]]))
        assert np.median(depth) < 0.75 * STREAM_DEPTH_M


def _field_rows(y0: float, y1: float, x0: float = 0.0, x1: float = SPAN) -> np.ndarray:
    """A crop field's cells: north ``y0``..``y1``, east ``x0``..``x1``."""
    rows = np.arange(N)[:, None]
    cols = np.arange(N)[None, :]
    north = (N - 1 - rows) * CELL
    east = (cols + 0.5) * CELL
    return (north >= y0) & (north <= y1) & (east >= x0) & (east <= x1)


class TestAFieldWatercourseIsTold:
    """#621: a stream is a dug watercourse between fields where it has no
    name, runs straight and has a crop field on both sides, for 80 m."""

    PTS = np.column_stack((np.full(300, STREAM_X / CELL - 0.5), 20.0 + 0.5 * np.arange(300)))
    NONE = np.zeros(300, dtype=bool)

    def _told(self, mask, pts=None, named=None):
        from services.heightmap_generator import field_stream_samples

        return field_stream_samples(
            self.PTS if pts is None else pts, mask, self.NONE if named is None else named, CELL,
        )

    def test_between_two_fields(self):
        told = self._told(_field_rows(100.0, 300.0))
        assert 150 < told.sum() < 220                    # 200 m of the 300 m line
        assert not told[:20].any() and not told[-20:].any()

    def test_not_with_a_field_on_one_side_only(self):
        assert not self._told(_field_rows(100.0, 300.0, x1=STREAM_X - 2.0)).any()

    def test_not_a_named_stream(self):
        assert not self._told(_field_rows(100.0, 300.0), named=~self.NONE).any()

    def test_not_a_stream_that_winds(self):
        pts = self.PTS.copy()
        pts[:, 0] += 4.0 * np.sin(np.arange(300) / 8.0)     # 8 m to each side every 50 m
        assert not self._told(_field_rows(0.0, 400.0), pts=pts).any()

    def test_not_a_short_stretch(self):
        short = FIELD_STREAM_MIN_RUN_M - 20.0
        assert not self._told(_field_rows(100.0, 100.0 + short)).any()

    def test_without_fields(self):
        assert not self._told(None).any()
        assert not self._told(np.zeros((N, N), dtype=bool)).any()


class TestAFieldWatercoursesChannel:
    """#621: there the channel is one cell wide and FIELD_STREAM_DEPTH_M
    deep; the level, the sources and the rest of the stream are as without
    fields, and the depth has no step where the field begins."""

    @staticmethod
    def _carve(mask):
        profiles: list = []
        terrain = _valley_side()
        out, stats = carve_flowing_water(
            terrain, _features(STREAM), BBOX, CELL, profiles_out=profiles, field_mask=mask,
        )
        return terrain, out, profiles[0], stats

    def test_narrower_and_shallower_in_the_field(self):
        terrain, out, prof, stats = self._carve(_field_rows(100.0, 300.0))
        field = prof["field"]
        assert stats["field_stream_km"] == pytest.approx(0.2, abs=0.03)
        depth = prof["surface_level"] - _bed_under(out, prof)
        inner = np.flatnonzero(field)[15:-15]
        assert len(inner) > 50
        assert np.median(depth[inner]) == pytest.approx(FIELD_STREAM_DEPTH_M, abs=0.1)
        # One cell wide: the cell beside the line's is on the bank there.
        # (Outside the field a stream's channel goes by the true distance to
        # its line since 2026-12-20, so the cell beside it need not be cut
        # deeper; the field's water is still the narrower,
        # test_river_water.TestAFieldWatercoursesWater.)
        in_row, _ = _px(STREAM_X, 200.0)
        out_row, _ = _px(STREAM_X, 60.0)
        cut = terrain - out
        col = int(np.argmax(cut[in_row]))                         # the line's own cells
        assert cut[in_row, col] > 0.8 * FIELD_STREAM_DEPTH_M      # presence: the line's cell
        beside_in = max(cut[in_row, col - 1], cut[in_row, col + 1])
        assert beside_in < 0.35 * cut[in_row, col]

    def test_the_level_and_the_sources_are_as_without_fields(self):
        _, _, plain, plain_stats = self._carve(None)
        terrain, out, prof, stats = self._carve(_field_rows(100.0, 300.0))
        assert not plain["field"].any() and prof["field"].any()
        assert np.array_equal(prof["level"], plain["level"])
        assert np.array_equal(prof["surface_level"], plain["surface_level"])
        assert stats["sources"] == plain_stats["sources"]
        assert np.all(out <= terrain + 1e-9)

    def test_no_step_in_the_bed_where_the_field_begins(self):
        _, out, prof, _ = self._carve(_field_rows(100.0, 300.0))
        k = int(np.flatnonzero(prof["field"])[0])
        px = prof["px"][k - 12:k + 12]
        bed = out[np.rint(px[:, 1]).astype(int), np.rint(px[:, 0]).astype(int)]
        level = prof["surface_level"][k - 12:k + 12]
        # (0.1 m is the fixture's own: its level steps a cell at a time.)
        assert np.abs(np.diff(level - bed)).max() < 0.35


class TestAStreamsBedAndBanksVary:
    """#620: the deep side of a stream's channel wanders from bank to bank
    (the slight meander), its bed has pools and shallows; other water is
    cut as before."""

    @staticmethod
    def _sides(feature):
        terrain = _valley_side()
        out, _ = carve_flowing_water(terrain, _features(feature), BBOX, CELL)
        rows = slice(_px(STREAM_X, 340.0)[0], _px(STREAM_X, 60.0)[0])
        cut = terrain - out
        col = int(np.argmax(cut[_px(STREAM_X, 200.0)[0]]))        # the line's own cells
        return cut[rows, col - 1], cut[rows, col], cut[rows, col + 1]

    @staticmethod
    def _lean(x0):
        """Per row along a stream at ``x0``: how far the vertex left of the
        line's lies under the water's level, less the one right of it (the
        deep side, owner 2026-12-20: the channel by the true distance to the
        line, the deep side's core reaching further out)."""
        line = _line("stream", [[x0, 380.0], [x0, RIVER_Y]])
        terrain = _valley_side()
        profiles: list = []
        out, _ = carve_flowing_water(
            terrain, _features(line), BBOX, CELL, profiles_out=profiles)
        prof = profiles[0]
        order = np.argsort(prof["px"][:, 1])
        rows = np.arange(_px(x0, 340.0)[0], _px(x0, 60.0)[0])
        level = np.interp(rows, prof["px"][order, 1], prof["surface_level"][order])
        col = int(np.rint(np.median(prof["px"][:, 0])))
        under = lambda c: np.clip(level - out[rows, c], 0.0, None)
        return under(col - 1) - under(col + 1)

    def test_the_deep_side_wanders(self):
        lean = self._lean(STREAM_X)
        # It varies along the stream, and the other way round on another
        # stream (the noise is the map's, not the line's).
        assert np.ptp(lean) > 0.2
        other = self._lean(STREAM_X + 60.0)
        # About each stream's own middle (the line lies off a vertex, so
        # one side is the nearer and deeper throughout).
        for each in (lean, other):
            wander = each - np.median(each)
            assert wander.max() > 0.1 and wander.min() < -0.1
        # Never far past the channel's own depth (its pools included).
        assert np.abs(np.concatenate((lean, other))).max() <= 1.5 * STREAM_DEPTH_M

    def test_a_canal_is_cut_evenly(self):
        canal = _line("canal", [[STREAM_X, 380.0], [STREAM_X, RIVER_Y]])
        left, _, right = self._sides(canal)
        assert np.abs(left - right).max() < 1e-9


class TestNoStreamThroughALargeBuilding:
    """#622 (owner, 2026-12-19): a large building on a stream is kept, and
    the stream is not carved under it and round it."""

    GAP = _field_rows(180.0, 220.0, STREAM_X - 20.0, STREAM_X + 20.0)

    @staticmethod
    def _carve(mask, line=STREAM):
        terrain = _valley_side()
        out, stats = carve_flowing_water(terrain, _features(line), BBOX, CELL, stream_gap_mask=mask)
        return terrain, out, stats

    def test_the_stream_cuts_there_without_the_gap(self):
        terrain, out, _ = self._carve(None)
        assert (terrain - out)[self.GAP].max() > 0.8

    def test_nothing_is_cut_inside_the_gap(self):
        terrain, out, stats = self._carve(self.GAP)
        assert np.array_equal(out[self.GAP], terrain[self.GAP])
        assert stats["building_gap_samples"] > 5

    def test_the_stream_is_cut_as_ever_outside_it(self):
        terrain, plain, _ = self._carve(None)
        _, gapped, _ = self._carve(self.GAP)
        far = ~_field_rows(160.0, 240.0)
        assert np.array_equal(gapped[far], plain[far])
        assert (terrain - gapped)[far].max() > 0.8

    def test_a_stream_along_the_gaps_edge_leaves_no_half_bank(self):
        """The stream runs a metre inside the gap's east edge: its samples
        there cut nothing, the far bank outside the gap included."""
        gap = _field_rows(180.0, 220.0, STREAM_X - 40.0, STREAM_X + 1.5)
        row, col = _px(STREAM_X, 200.0)
        assert gap[row, col] and not gap[row, col + 1]
        terrain, plain, _ = self._carve(None)
        # Presence: the bank is cut there (a cell out: the bank is two
        # cells long since 2026-12-20).
        assert (terrain - plain)[row, col + 1] > 0.1
        _, out, _ = self._carve(gap)
        beside = _field_rows(186.0, 214.0, STREAM_X + 2.0, STREAM_X + 20.0)
        assert np.array_equal(out[beside], terrain[beside])

    def test_a_river_is_not_held_back(self):
        """Only a stream gives way: a building in a river is a building in
        the water."""
        river = _line("river", [[STREAM_X, 380.0], [STREAM_X, RIVER_Y]])
        terrain, out, stats = self._carve(self.GAP, river)
        assert (terrain - out)[self.GAP].max() > 0.5
        assert not stats.get("building_gap_samples")


class TestALineEndingJustPastItsAreaCutsNoPit:
    """#682 (SE_59N_15E, ``Lake_RiverArea_SW_001``): a river line ends one
    cell outside its own river area. Inside the area the line cuts nothing
    (#633), but its last sample outside cut the river's full channel: a pit
    1.9 m under the ground beside the area, which pulled the lake's spline
    down. A stub of line that only reaches past the area within the
    channel's half width is the area's, and cuts nothing either."""

    AREA = _area("river", STREAM_X - 15.0, 150.0, STREAM_X + 15.0, 250.0)

    def _carve(self, end_y):
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.001 * north_m)[:, None], N, axis=1)
        line = _line("river", [[STREAM_X, 330.0], [STREAM_X, end_y]])
        flat = np.full(terrain.shape, np.nan)
        out, stats = carve_flowing_water(
            terrain, _features(self.AREA, line), BBOX, CELL, flat_area_level_out=flat,
        )
        return terrain, out, flat

    def test_no_pit_past_the_areas_end(self):
        terrain, out, flat = self._carve(end_y=148.0)
        level = float(np.nanmedian(flat[np.isfinite(flat)]))
        # The cells south of the area, round where the line ends.
        r0, c0 = _px(STREAM_X - 12.0, 148.0)
        r1, c1 = _px(STREAM_X + 12.0, 140.0)
        south = out[r0:r1 + 1, c0:c1 + 1]
        assert south.size > 20                                  # presence
        assert south.min() >= level - 0.2

    def test_a_line_running_on_past_the_area_still_cuts(self):
        """Guard: a line that goes on beyond the area cuts its channel there."""
        terrain, out, _ = self._carve(end_y=60.0)
        row, col = _px(STREAM_X, 100.0)
        assert out[row, col] < terrain[row, col] - 1.0

    def test_a_line_ending_short_of_the_area_still_cuts(self):
        """Guard: a line that ends before it reaches an area is no stub."""
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        terrain = np.repeat((10.0 + 0.001 * north_m)[:, None], N, axis=1)
        line = _line("river", [[STREAM_X + 80.0, 330.0], [STREAM_X + 80.0, 148.0]])
        out, _ = carve_flowing_water(terrain, _features(self.AREA, line), BBOX, CELL)
        row, col = _px(STREAM_X + 80.0, 150.0)
        assert out[row, col] < terrain[row, col] - 1.0


class TestAnOutletOverAWeirKeepsItsCrest:
    """#683 (SE_59N_15E, ``Lake_SW_004``): a stream leaves a lake over a
    weir that is in the height data but not in OSM. Its level was read off
    the weir's downstream face (the 3x3 minimum at the lip), so the channel
    cut the crest from 57.3 to 54.2 under a lake at 56.77, and the lake
    drained through it. The crest is now kept: its samples hold the lake's
    level and cut nothing, and no channel cuts its ground."""

    LAKE_Y = 300.0       # the lake's south shore
    CREST_Y = (292.0, 300.0)
    LEVEL = 56.8

    def _terrain(self, fall=True):
        rows = np.arange(N)
        north_m = (N - 0.5 - rows) * CELL
        z = np.where(north_m >= self.LAKE_Y, self.LEVEL, 0.0)
        crest = (north_m >= self.CREST_Y[0]) & (north_m < self.CREST_Y[1])
        z = np.where(crest, self.LEVEL + 0.5, z)
        below = north_m < self.CREST_Y[0]
        foot = (self.LEVEL - 4.5) if fall else (self.LEVEL - 0.05)
        z = np.where(below, foot - 0.01 * (self.CREST_Y[0] - north_m), z)
        return np.repeat(z[:, None], N, axis=1)

    def _carve(self, terrain, standing=True):
        lake = _area("lake", 0.0, self.LAKE_Y, N * CELL, N * CELL)
        stream = _line("stream", [[STREAM_X, 360.0], [STREAM_X, 100.0]])
        mask = None
        if standing:
            from services.utils.rasterize import rasterize_features_to_mask

            mask = rasterize_features_to_mask(_features(lake), N, N, BBOX).astype(bool)
        out, stats = carve_flowing_water(
            terrain, _features(stream), BBOX, CELL, standing_mask=mask,
        )
        return out, stats

    def test_the_fixture_cuts_the_crest_without_the_rule(self):
        terrain = self._terrain()
        out, _ = self._carve(terrain, standing=False)
        row, col = _px(STREAM_X, 295.0)
        assert out[row, col] < self.LEVEL - 1.0                 # presence

    def test_the_crest_is_kept(self):
        terrain = self._terrain()
        out, stats = self._carve(terrain)
        assert stats.get("outlet_crests") == 1
        r0, c = _px(STREAM_X, self.CREST_Y[1] - 1.0)
        r1, _ = _px(STREAM_X, self.CREST_Y[0] + 1.0)
        crest = out[r0:r1 + 1, c - 3:c + 4]
        assert crest.size and crest.min() >= self.LEVEL
        # Below the weir the stream is carved as ever.
        row, col = _px(STREAM_X, 250.0)
        assert out[row, col] < terrain[row, col] - 0.5

    def test_a_gentle_outlet_is_cut_as_before(self):
        """No fall within the reach: the lip is the start of a stream, cut."""
        terrain = self._terrain(fall=False)
        with_rule, stats = self._carve(terrain)
        without, _ = self._carve(terrain, standing=False)
        assert "outlet_crests" not in stats
        np.testing.assert_array_equal(with_rule, without)


class TestTheGroundUnderTheLinesIsReadAtTheirPoints:
    """``carve_flowing_water`` reads the lowest ground across each line's
    width at the line's own points (``tiles.minimum_filter_at``). The carve
    is the one of filtering the whole map once per width."""

    @staticmethod
    def _whole(src, size, rows, cols, tile=64):
        return ndimage.minimum_filter(src, size=size)[rows, cols]

    def test_the_same_carve(self, monkeypatch):
        from services.utils import tiles

        rng = np.random.default_rng(2)
        terrain = _valley_side() + ndimage.gaussian_filter(rng.normal(0.0, 12.0, (N, N)), 4)
        features = _features(
            RIVER, STREAM,
            _line("stream", [[40.0, 390.0], [90.0, 250.0], [60.0, 120.0], [150.0, RIVER_Y]]),
            _line("river", [[SPAN, 300.0], [300.0, 260.0], [330.0, 100.0], [398.0, 2.0]]),
            _line("stream", [[0.0, 200.0], [120.0, 180.0]]),          # in over the edge
        )
        got, stats = carve_flowing_water(terrain, features, BBOX, CELL)
        asked = []

        def whole(src, size, rows, cols, tile=64):
            asked.append((size, len(rows)))
            return self._whole(src, size, rows, cols)

        monkeypatch.setattr(tiles, "minimum_filter_at", whole)
        want, want_stats = carve_flowing_water(terrain, features, BBOX, CELL)
        assert stats["lines"] >= 5 and stats["max_cut_m"] > 1.0
        assert (np.abs(want - terrain) > 0.2).sum() > 1500                    # presence
        assert len({size for size, _ in asked}) >= 2 and min(size for size, _ in asked) > 1
        assert stats == want_stats
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
        # The filter matters: read at the centre line alone the carve is another.
        monkeypatch.setattr(tiles, "minimum_filter_at", lambda src, size, rows, cols, tile=64: src[rows, cols])
        bare, _ = carve_flowing_water(terrain, features, BBOX, CELL)
        assert bare.tobytes() != want.tobytes()

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_each_run_gets_its_own_ground(self, dtype):
        """Against the loop it replaces: one filter of the whole map per
        width, read at each run's points."""
        from services.heightmap_generator import _ground_under_runs

        rng = np.random.default_rng(4)
        source = (_valley_side() + ndimage.gaussian_filter(rng.normal(0.0, 12.0, (N, N)), 3)).astype(dtype)
        runs = []
        for k, radius in enumerate([2, 1, 2, 0, 3, 1, 2]):
            n = 40 + 25 * k
            x = np.clip(np.linspace(rng.uniform(0, N - 1), rng.uniform(0, N - 1), n) + rng.normal(0, 0.6, n), 0, N - 1)
            y = np.clip(np.linspace(rng.uniform(0, N - 1), rng.uniform(0, N - 1), n), 0, N - 1)
            runs.append((radius, 1.0, np.column_stack([x, y]), "stream", None))
        want, by_radius = [], {}
        for radius, _, pts, _, _ in runs:
            if radius not in by_radius:
                by_radius[radius] = ndimage.minimum_filter(source, size=2 * radius + 1)
            rc = np.rint(pts[:, ::-1]).astype(np.intp)
            want.append(by_radius[radius][rc[:, 0], rc[:, 1]])
        got = _ground_under_runs(source, runs)
        assert len(got) == len(runs) == 7
        assert len({w.tobytes() for w in want}) == 7                           # no two runs alike
        assert sum(int((w < source[np.rint(r[2][:, 1]).astype(int), np.rint(r[2][:, 0]).astype(int)]).sum())
                   for w, r in zip(want, runs)) > 300                          # the filter does something
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and g.tobytes() == w.tobytes()
            assert g.flags.writeable
        assert _ground_under_runs(source, []) == []
