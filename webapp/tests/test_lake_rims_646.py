"""
The shore of standing water holds it (#646).

On the owner's SE_59N_15E map 53 m of lake and river-area ring ended in the
air, up to 5.5 m above the ground: at outlets over a dam or weir that is in
the elevation data but not on the map (Lake_SW_004, Lake_NE_007,
Lake_SW_002), and where a river's centre line ends a cell outside its own
area and cuts a pit there (Lake_RiverArea_SW_001). Every fixture below first
shows that the low ground a test guards is there, so no guard passes over an
empty scene.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.lakes import (  # noqa: E402
    LAKE_RIM_LIP_M,
    LAKE_RIM_MAX_FILL_M,
    LAKE_RIM_MOUTH_TOLERANCE_M,
    LAKE_RIM_SLOPE_RUN,
    lake_ring_buffer_m,
)
from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M  # noqa: E402
from services.road_bed import RAIL_BED_WIDTH_PROP  # noqa: E402
from services import heightmap_generator as hg  # noqa: E402
from services import lake_rims  # noqa: E402
from services.lake_rims import (  # noqa: E402
    RESHAPED_MIN_M,
    bank_after,
    hold_standing_water,
    rim_width_m,
    standing_levels,
)

CELL = 2.0
N = 129
C = 64                 # the lake's centre cell
R = 12                 # its radius in cells
LEVEL = 9.0
GROUND = 10.0
# The row of the lake's south shore, and the rows south of it.
SHORE = C + R
EPS = 1e-6


def _lake_mask(centre=(C, C), radius=R):
    rr, cc = np.mgrid[0:N, 0:N]
    return (rr - centre[0]) ** 2 + (cc - centre[1]) ** 2 <= radius ** 2


def _scene(fall_m=3.0):
    """A lake at LEVEL on a plateau at GROUND. South of its shore the
    ground stands 0.3 m above the water for one row (the crest of a weir)
    and then lies ``fall_m`` below it, as below a dam."""
    lake = _lake_mask()
    ground = np.full((N, N), GROUND)
    rows, cols = np.mgrid[0:N, 0:N]
    off = ndimage.distance_transform_edt(~lake)
    south = (rows > C + 4) & (np.abs(cols - C) <= 10) & ~lake
    ground[south] = LEVEL - fall_m
    ground[south & (off <= 1.5)] = LEVEL + 0.3
    dist = ndimage.distance_transform_edt(lake) * CELL
    ground[lake] = LEVEL - np.minimum(15.0, dist * 0.5)[lake]
    levels = np.where(lake, LEVEL, np.nan)
    return ground, levels, lake


def _rim(lake, width_m=None):
    """The land cells within the rim's width of the water."""
    width_m = rim_width_m(CELL) if width_m is None else width_m
    dist = ndimage.distance_transform_edt(~lake) * CELL
    return (~lake) & (dist <= width_m + EPS), dist


def _profile(points_rc, surface, kind="stream", half=1, dry=False):
    """A carved line through ``points_rc`` (row, column), densified to half
    a cell, its water written ``surface`` metres high."""
    pts = np.asarray(points_rc, dtype=np.float64)
    out = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.ceil(np.hypot(*(b - a)) / 0.5)))
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    rc = np.vstack(out)
    surface = np.broadcast_to(np.asarray(surface, dtype=np.float64), (len(rc),)).copy()
    return {
        "water_type": kind, "name": "", "half_width_px": half,
        "px": rc[:, ::-1].copy(),
        "level": surface + RIVER_SURFACE_BELOW_LEVEL_M,
        "surface_level": surface + RIVER_SURFACE_BELOW_LEVEL_M,
        "intermittent": np.full(len(rc), bool(dry)),
    }


def _cut(ground, profile, depth=1.0):
    """The channel of ``profile`` cut into ``ground``: its centre cells and
    one cell either side, ``depth`` below its water."""
    out = ground.copy()
    px = profile["px"]
    r = np.rint(px[:, 1]).astype(int)
    c = np.rint(px[:, 0]).astype(int)
    bed = profile["surface_level"] - RIVER_SURFACE_BELOW_LEVEL_M - depth
    for dc in (-1, 0, 1):
        np.minimum.at(out, (r, np.clip(c + dc, 0, N - 1)), bed)
    return out, (r, c)


class TestScene:
    def test_the_ring_lies_over_low_ground(self):
        ground, levels, lake = _scene()
        rim, dist = _rim(lake, lake_ring_buffer_m(CELL) + CELL)
        low = rim & (ground < LEVEL - 0.3)
        assert low.sum() >= 10, "the fixture has no low ground at the ring"
        # ... and the raw shore held the water there: one row above it.
        crest = (~lake) & (ndimage.distance_transform_edt(~lake) <= 1.5)
        assert (ground[crest] > LEVEL).all()


class TestBank:
    def test_the_rim_holds_the_water(self):
        ground, levels, lake = _scene()
        out, result = hold_standing_water(ground, levels, CELL)
        rim, _ = _rim(lake)
        assert (ground[rim] < LEVEL).any()
        assert (out[rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["cells"] > 0
        assert result["stats"]["max_fill_m"] == pytest.approx(3.0 + LAKE_RIM_LIP_M, abs=0.01)

    def test_the_rim_reaches_the_vertices_round_the_ring(self):
        # The ring lies lake_ring_buffer_m outside the shore and its ground
        # is read between vertices up to a cell's diagonal further out.
        assert rim_width_m(CELL) >= lake_ring_buffer_m(CELL) + CELL * 2 ** 0.5

    def test_only_raises_and_leaves_the_water_alone(self):
        ground, levels, lake = _scene()
        out, _ = hold_standing_water(ground, levels, CELL)
        assert (out >= ground - EPS).all()
        assert np.array_equal(out[lake], ground[lake])

    def test_a_shore_that_holds_is_untouched(self):
        ground, levels, lake = _scene()
        out, result = hold_standing_water(ground, levels, CELL)
        north = np.zeros_like(lake)
        north[:C, :] = True
        assert np.array_equal(out[north], ground[north])
        # Nothing is marked as earthworks there either.
        assert not result["reshaped"][north].any()

    def test_the_bank_falls_at_the_slope_beyond_the_rim(self):
        ground, levels, lake = _scene(fall_m=5.0)
        out, _ = hold_standing_water(ground, levels, CELL)
        _, dist = _rim(lake)
        beyond = dist - rim_width_m(CELL)
        want = LEVEL + LAKE_RIM_LIP_M - beyond / LAKE_RIM_SLOPE_RUN
        slope = (beyond > 0) & (want > ground + EPS) & ~lake
        assert slope.sum() >= 20
        assert np.allclose(out[slope], want[slope])
        # Further out than the slope reaches, nothing moved.
        far = (want < ground - EPS) & ~lake
        assert np.array_equal(out[far], ground[far])

    def test_the_fill_is_capped(self):
        ground, levels, lake = _scene(fall_m=LAKE_RIM_MAX_FILL_M + 10.0)
        out, result = hold_standing_water(ground, levels, CELL)
        assert float((out - ground).max()) == pytest.approx(LAKE_RIM_MAX_FILL_M)
        assert result["stats"]["capped_cells"] > 0

    def test_reshaped_marks_the_real_earthworks_only(self):
        ground, levels, lake = _scene()
        # A shore 0.1 m above the water: raised by a decimetre, not earthworks.
        ground[C - R - 1, C] = LEVEL + 0.1
        out, result = hold_standing_water(ground, levels, CELL)
        assert out[C - R - 1, C] == pytest.approx(LEVEL + LAKE_RIM_LIP_M)
        assert not result["reshaped"][C - R - 1, C]
        assert np.array_equal(result["reshaped"], (out - ground) > RESHAPED_MIN_M)

    def test_keep_is_never_raised(self):
        ground, levels, lake = _scene()
        keep = np.zeros_like(lake)
        keep[SHORE + 2:SHORE + 6, C - 3:C + 4] = True
        assert (ground[keep] < LEVEL).all()
        out, _ = hold_standing_water(ground, levels, CELL, keep=keep)
        assert np.array_equal(out[keep], ground[keep])

    def test_no_water_no_change(self):
        ground, levels, _ = _scene()
        for none in (None, np.full(ground.shape, np.nan), levels[:-1]):
            out, result = hold_standing_water(ground, none, CELL)
            assert result is None and out is ground

    def test_a_shore_that_holds_everywhere_gives_no_result(self):
        lake = _lake_mask()
        ground = np.where(lake, LEVEL - 1.0, GROUND)
        out, result = hold_standing_water(ground, np.where(lake, LEVEL, np.nan), CELL)
        assert result is None and out is ground


class TestObjects:
    """A building, a road or a railway by the water (#646, owner 2026-12-19):
    the slope of the bank is not laid over it; on the rim the bank comes
    first and the object rides on it."""

    def _scene(self):
        ground, levels, lake = _scene(fall_m=5.0)
        objects = np.zeros_like(lake)
        objects[SHORE + 1:SHORE + 14, C - 2:C + 3] = True        # from the shore out over the slope
        _, dist = _rim(lake)
        on_rim = objects & (dist <= rim_width_m(CELL) + EPS)
        in_slope = objects & ~on_rim
        return ground, levels, lake, objects, on_rim, in_slope

    def test_the_slope_is_not_laid_over_it(self):
        ground, levels, lake, objects, _, in_slope = self._scene()
        plain, _ = hold_standing_water(ground, levels, CELL)
        assert (plain[in_slope] > ground[in_slope] + 0.5).sum() >= 10, "nothing to spare"
        out, result = hold_standing_water(ground, levels, CELL, objects=objects)
        assert np.array_equal(out[in_slope], ground[in_slope])
        assert result["stats"]["object_cells_spared"] == int((plain[in_slope] > ground[in_slope]).sum())
        # Beside it the slope is laid as without it.
        assert np.array_equal(out[~objects], plain[~objects])

    def test_on_the_rim_it_rides_on_the_bank(self):
        ground, levels, lake, objects, on_rim, _ = self._scene()
        assert (ground[on_rim] < LEVEL).sum() >= 5
        out, _ = hold_standing_water(ground, levels, CELL, objects=objects)
        assert (out[on_rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        # ... and no higher than the bank: 0.2 m over the water.
        low = on_rim & (ground < LEVEL)
        assert np.allclose(out[low], LEVEL + LAKE_RIM_LIP_M)

    def test_without_objects_nothing_is_spared(self):
        ground, levels, _, _, _, _ = self._scene()
        _, result = hold_standing_water(ground, levels, CELL)
        assert result["stats"]["object_cells_spared"] == 0


class TestBankAfter:
    def _banked(self):
        ground, levels, lake = _scene()
        out, result = hold_standing_water(ground, levels, CELL)
        return out, result

    def test_a_whole_bank_counts_nothing(self):
        out, result = self._banked()
        assert result["rim"].sum() >= 10
        # The rim only: the slope beyond it may be cut by what stands there.
        ground, _, lake = _scene()
        _, dist = _rim(lake)
        assert (dist[result["rim"]] <= rim_width_m(CELL) + EPS).all()
        assert ((out > ground) & (dist > rim_width_m(CELL) + EPS)).any()
        bank_after(result, out, [], CELL)
        stats = result["stats"]
        assert (stats["cut_later_cells"], stats["cut_later_max_m"], stats["crossings_on_bank"]) == (0, 0.0, 0)

    def test_a_later_cut_is_counted(self):
        out, result = self._banked()
        rr, cc = np.nonzero(result["rim"])
        final = out.copy()
        final[rr[:3], cc[:3]] -= 1.0
        final[rr[3], cc[3]] -= 0.02          # under the noise limit
        final[~result["rim"]] -= 2.0         # off the rim: not the bank's business
        bank_after(result, final, None, CELL)
        assert result["stats"]["cut_later_cells"] == 3
        assert result["stats"]["cut_later_max_m"] == pytest.approx(1.0)

    def test_a_crossing_on_the_bank_is_counted(self):
        out, result = self._banked()
        rr, cc = np.nonzero(result["rim"])
        on = {"x": cc[0] * CELL, "z": (N - 1 - rr[0]) * CELL}
        off = {"x": 4.0, "z": 4.0}
        bank_after(result, out, [on, off, {"x": None}], CELL)
        assert result["stats"]["crossings_on_bank"] == 1

    def test_no_result_no_count(self):
        bank_after(None, np.zeros((3, 3)))


class TestNeighbours:
    def _two(self):
        """Two ponds two cells apart, the east one 1 m lower."""
        west = _lake_mask((C, 40), 10)
        east = _lake_mask((C, 63), 10)
        assert not ndimage.binary_dilation(west, iterations=1)[east].any()
        ground = np.full((N, N), GROUND)
        ground[west] = LEVEL - 1.0
        ground[east] = LEVEL - 2.0
        between = np.zeros_like(west)
        between[C - 3:C + 4, 51:53] = True
        assert not (west | east)[between].any()
        ground[between] = LEVEL - 1.5
        levels = np.full((N, N), np.nan)
        levels[west] = LEVEL
        levels[east] = LEVEL - 1.0
        return ground, levels, west, east, between

    def test_another_lakes_bed_is_never_raised(self):
        ground, levels, west, east, _ = self._two()
        out, _ = hold_standing_water(ground, levels, CELL)
        assert np.array_equal(out[east], ground[east])
        assert np.array_equal(out[west], ground[west])

    def test_the_land_between_holds_the_higher_one(self):
        ground, levels, _, _, between = self._two()
        out, _ = hold_standing_water(ground, levels, CELL)
        assert (out[between] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()


class TestMouths:
    def _outlet(self, drop_m, **kwargs):
        """The scene with a stream leaving the lake southwards, its water
        ``drop_m`` below the lake's, and its channel cut."""
        ground, levels, lake = _scene(fall_m=0.0)
        ground[~lake] = np.maximum(ground[~lake], GROUND)      # no fall: a flat plateau
        profile = _profile([(SHORE - 2, C), (N - 1, C)], LEVEL - drop_m, **kwargs)
        ground, (r, c) = _cut(ground, profile)
        ground[lake] = LEVEL - 1.0
        channel = np.zeros_like(lake)
        channel[r, c] = True
        channel &= ~lake
        return ground, levels, lake, profile, channel

    def test_a_stream_at_the_lakes_level_keeps_its_channel(self):
        ground, levels, lake, profile, channel = self._outlet(0.1)
        rim, _ = _rim(lake)
        assert (ground[channel & rim] < LEVEL).all() and (channel & rim).sum() >= 3
        out, result = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert np.array_equal(out[channel], ground[channel])
        assert result is None or result["stats"]["mouths_open"] == 1

    def test_the_mouth_is_as_wide_as_the_channel_and_no_wider(self):
        # Low ground beside the channel has no water of the stream's: it is
        # banked, or the lake's water would lie dry next to the stream.
        ground, levels, lake, profile, channel = self._outlet(0.1)
        rim, _ = _rim(lake)
        rows = np.flatnonzero((channel & rim)[:, C])
        beside = np.zeros_like(lake)
        for dc in (-2, 2):
            beside[rows, C + dc] = True
        beside &= rim
        assert beside.sum() >= 4
        ground[beside] = LEVEL - 1.0
        out, _ = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert (out[beside] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        for dc in (-1, 0, 1):
            assert np.array_equal(out[rows, C + dc], ground[rows, C + dc])

    def test_without_its_profile_the_channel_is_closed(self):
        ground, levels, lake, _profile_, channel = self._outlet(0.1)
        rim, _ = _rim(lake)
        out, result = hold_standing_water(ground, levels, CELL)
        assert (out[channel & rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["mouths_open"] == 0

    def test_the_tolerance_is_the_limit(self):
        rim_of = lambda lake: _rim(lake)[0]
        just = LAKE_RIM_MOUTH_TOLERANCE_M - 0.02
        ground, levels, lake, profile, channel = self._outlet(just)
        out, _ = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert np.array_equal(out[channel], ground[channel])
        over = LAKE_RIM_MOUTH_TOLERANCE_M + 0.02
        ground, levels, lake, profile, channel = self._outlet(over)
        out, result = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert (out[channel & rim_of(lake)] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["mouths_open"] == 0

    def test_an_outlet_over_a_fall_gets_the_bank_across_it(self):
        ground, levels, lake = _scene(fall_m=3.0)
        profile = _profile([(SHORE - 2, C), (N - 1, C)], LEVEL - 3.0)
        ground, (r, c) = _cut(ground, profile)
        ground[lake] = LEVEL - 1.0
        rim, _ = _rim(lake)
        channel = np.zeros_like(lake)
        channel[r, c] = True
        channel &= rim
        # The carve cut the weir's crest too: the breach of #646.
        assert ground[SHORE + 1, C] < LEVEL - 3.0
        out, result = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert (out[channel] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["mouths_open"] == 0

    @pytest.mark.parametrize("kwargs", [{"kind": "ditch"}, {"kind": "drain"}, {"dry": True}])
    def test_a_line_without_water_is_no_mouth(self, kwargs):
        ground, levels, lake, profile, channel = self._outlet(0.1, **kwargs)
        rim, _ = _rim(lake)
        out, result = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert (out[channel & rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["mouths_open"] == 0

    def test_a_line_that_ends_a_cell_outside_the_water_is_no_mouth(self):
        # Lake_RiverArea_SW_001: the river's centre line runs through its
        # area and ends one cell outside it, where its channel is a pit.
        ground, levels, lake = _scene(fall_m=0.0)
        ground[~lake] = GROUND
        profile = _profile([(C, C), (SHORE + 1, C)], LEVEL - 0.05, kind="river", half=3)
        pit = _lake_mask((SHORE + 1, C), 4) & ~lake
        ground[pit] = LEVEL - 1.5
        out, result = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        rim, _ = _rim(lake)
        assert (pit & rim).sum() >= 10
        assert (out[pit & rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["mouths_open"] == 0

    def test_a_stream_passing_by_keeps_its_channel_beyond_the_rim(self):
        ground, levels, lake = _scene(fall_m=3.0)
        row = SHORE + 6             # 12 m south of the shore: on the bank's slope
        profile = _profile([(row, 0), (row, N - 1)], LEVEL - 3.2)
        ground, (r, c) = _cut(ground, profile)
        ground[lake] = LEVEL - 1.0
        _, dist = _rim(lake)
        on_slope = np.zeros_like(lake)
        on_slope[r, c] = True
        on_slope &= (dist > rim_width_m(CELL)) & (dist <= rim_width_m(CELL) + 6)
        assert on_slope.sum() >= 5
        # Without the stream's profile the slope fills its channel there.
        filled, _ = hold_standing_water(ground, levels, CELL)
        assert (filled[on_slope] > ground[on_slope] + 0.5).any()
        out, result = hold_standing_water(ground, levels, CELL, river_profiles=[profile])
        assert np.array_equal(out[on_slope], ground[on_slope])
        assert result["stats"]["mouths_open"] == 0

    def test_a_river_area_is_open_as_wide_as_it_is(self):
        ground, levels, lake = _scene(fall_m=0.0)
        ground[~lake] = GROUND
        area = np.zeros_like(lake)
        area[SHORE:N, C - 8:C + 9] = True
        area &= ~lake
        ground[area] = LEVEL - 1.2
        profile = _profile([(SHORE - 2, C), (N - 1, C)], LEVEL - 0.1, kind="river", half=2)
        rim, _ = _rim(lake)
        assert (area & rim).sum() >= 30
        out, _ = hold_standing_water(
            ground, levels, CELL, river_profiles=[profile], sloping_area_mask=area,
        )
        assert np.array_equal(out[area], ground[area])
        # Over a fall the bank goes across the whole area.
        low = _profile([(SHORE - 2, C), (N - 1, C)], LEVEL - 2.0, kind="river", half=2)
        out, _ = hold_standing_water(
            ground, levels, CELL, river_profiles=[low], sloping_area_mask=area,
        )
        assert (out[area & rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()


class TestLevels:
    def test_a_lakes_level_wins_its_cells(self):
        lake = np.full((4, 4), np.nan)
        area = np.full((4, 4), np.nan)
        lake[0, 0] = 5.0
        area[0, 0] = 3.0
        area[1, 1] = 2.0
        got = standing_levels(lake, area)
        assert got[0, 0] == 5.0 and got[1, 1] == 2.0 and np.isnan(got[2, 2])

    def test_none_without_water(self):
        assert standing_levels(None, None) is None
        assert standing_levels(np.full((3, 3), np.nan), None) is None


class TestHeightmapStep:
    def test_step_raises_and_reports(self):
        ground, levels, lake = _scene()
        result = hg._hold_lake_rims_step(
            ground, levels, None, None, CELL, None, None, None, None,
        )
        rim, _ = _rim(lake)
        assert (result["elevation"][rim] >= LEVEL + LAKE_RIM_LIP_M - EPS).all()
        assert result["stats"]["cells"] > 0 and result["reshaped"].any()

    def test_step_reads_the_river_areas_too(self):
        ground, levels, lake = _scene()
        result = hg._hold_lake_rims_step(
            ground, None, levels, None, CELL, None, None, None, None,
        )
        assert result is not None and result["stats"]["cells"] > 0

    def test_step_keeps_the_sea_and_the_dam_crest(self):
        ground, levels, lake = _scene()
        sea = np.zeros_like(lake)
        sea[SHORE + 2:SHORE + 4, C - 3:C + 4] = True
        crest = np.zeros_like(lake)
        crest[SHORE + 4:SHORE + 6, C - 3:C + 4] = True
        result = hg._hold_lake_rims_step(
            ground, levels, None, None, CELL, sea, crest, None, None,
        )
        out = result["elevation"]
        assert np.array_equal(out[sea | crest], ground[sea | crest])

    def _transformer(self):
        from services.coordinate_transformer import CoordinateTransformer

        tr = CoordinateTransformer(
            bbox={"south": 59.217, "north": 59.2193, "west": 14.851, "east": 14.8555}, crs="EPSG:3006",
        )
        tr.set_terrain_size(((N - 1) * CELL, (N - 1) * CELL))
        return tr

    def _line(self, tr, points_xz, **props):
        return {"type": "Feature", "properties": props, "geometry": {
            "type": "LineString", "coordinates": [list(tr.local_to_wgs84(x, z)) for x, z in points_xz]}}

    def test_objects_mask_draws_roads_rails_and_buildings(self):
        tr = self._transformer()
        row = SHORE + 10
        z = (N - 1 - row) * CELL
        roads = {"type": "FeatureCollection", "features": [
            self._line(tr, [(40.0, z), (216.0, z)], highway="track")]}
        mask = hg._bank_objects_mask(None, roads, None, tr, (N, N), CELL)
        assert mask is not None and mask[row, 30:100].all()
        assert not mask[row - 4, :].any() and not mask[row + 4, :].any()
        assert hg._bank_objects_mask(None, None, None, tr, (N, N), CELL) is None
        rails = {"type": "FeatureCollection", "features": [
            self._line(tr, [(40.0, z + 40.0), (216.0, z + 40.0)], **{RAIL_BED_WIDTH_PROP: 6.0})]}
        both = hg._bank_objects_mask(None, roads, rails, tr, (N, N), CELL)
        assert both[row, 30:100].all() and both[row - 20, 30:100].all()
        lon, lat = tr.local_to_wgs84(128.0, 60.0)
        house = {"center": [lon, lat], "rotation_deg": 0.0, "building_type": "house", "name": "",
                 "osm_id": 1, "enfusion_prefab":
                 "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"}
        built = hg._bank_objects_mask([house], None, None, tr, (N, N), CELL)
        assert built is not None and built[N - 1 - 30, 64] and 9 <= built.sum() <= 400
        assert hg._bank_objects_mask(None, roads, None, None, (N, N), CELL) is None

    def test_step_spares_a_road_in_the_slope(self):
        tr = self._transformer()
        ground, levels, lake = _scene(fall_m=5.0)
        row = SHORE + 6                                  # 12 m from the shore: in the slope
        z = (N - 1 - row) * CELL
        roads = {"type": "FeatureCollection", "features": [
            self._line(tr, [(40.0, z), (216.0, z)], highway="track")]}
        plain = hg._hold_lake_rims_step(ground, levels, None, None, CELL, None, None, None, None)
        assert (plain["elevation"][row, C - 2:C + 3] > ground[row, C - 2:C + 3] + 0.3).all()
        result = hg._hold_lake_rims_step(
            ground, levels, None, None, CELL, None, None, None, None,
            road_features=roads, transformer=tr,
        )
        assert np.array_equal(result["elevation"][row, C - 2:C + 3], ground[row, C - 2:C + 3])
        assert result["stats"]["object_cells_spared"] > 0

    def test_step_lays_the_bank_when_the_objects_cannot_be_drawn(self, monkeypatch):
        ground, levels, lake = _scene()

        def boom(*_a, **_k):
            raise RuntimeError("no roads today")

        monkeypatch.setattr(hg, "_bank_objects_mask", boom)
        result = hg._hold_lake_rims_step(ground, levels, None, None, CELL, None, None, None, None)
        assert result is not None and result["stats"]["cells"] > 0

    def test_step_without_water_does_nothing(self):
        ground, _, _ = _scene()
        assert hg._hold_lake_rims_step(
            ground, None, None, None, CELL, None, None, None, None,
        ) is None

    def test_step_never_fails_the_run(self, monkeypatch):
        ground, levels, _ = _scene()

        def boom(*_a, **_k):
            raise RuntimeError("no banks today")

        monkeypatch.setattr(lake_rims, "hold_standing_water", boom)
        assert hg._hold_lake_rims_step(
            ground, levels, None, None, CELL, None, None, None, None,
        ) is None

    def test_the_bank_is_laid_after_the_wet_buildings_and_before_the_road_bed(self):
        # A building under a lake's level is skipped (#622), not lifted; the
        # slope is laid round the ones kept; the road bed lies on the bank.
        import inspect

        src = inspect.getsource(hg.generate_heightmap)
        dams, wet, rims, bed, after = (src.index(call) for call in (
            "_raise_dams_step(", "_skip_wet_buildings_step(", "_hold_lake_rims_step(",
            "_road_bed_step(", "bank_after("))
        assert dams < wet < rims < bed < after

    def test_earthworks_joins_the_dams_and_the_banks(self):
        a = np.zeros((3, 3), dtype=bool)
        b = a.copy()
        a[0, 0] = True
        b[2, 2] = True
        assert hg._earthworks(None, None) is None
        assert np.array_equal(hg._earthworks({"reshaped": a}, None), a)
        assert np.array_equal(hg._earthworks(None, {"reshaped": b}), b)
        assert np.array_equal(hg._earthworks({"reshaped": a}, {"reshaped": b}), a | b)


class TestInTheHeightmap:
    """``generate_heightmap`` for real: a pond on a plane that falls east
    and south. Its level is the low tenth of its own ground, so the shore
    on the low side lies under it."""

    SIZE = (512.0, 512.0)
    VERTS = 257
    BBOX = {"south": 59.217, "north": 59.2215, "west": 14.851, "east": 14.860}

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        pytest.importorskip("rasterio")
        from rasterio.io import MemoryFile
        from rasterio.transform import from_origin

        from services.coordinate_transformer import CoordinateTransformer

        tr = CoordinateTransformer(bbox=self.BBOX, crs="EPSG:3006")
        tr.set_terrain_size(self.SIZE)
        margin = 0.004
        west, north = self.BBOX["west"] - margin, self.BBOX["north"] + margin
        east, south = self.BBOX["east"] + margin, self.BBOX["south"] - margin
        step = 0.00005
        w, h = int(round((east - west) / step)), int(round((north - south) / step))
        lon = west + (np.arange(w) + 0.5) * step
        lat = north - (np.arange(h) + 0.5) * step
        arr = (200.0 - (lon[None, :] - west) * 57_000.0 * 0.03
               + (lat[:, None] - south) * 111_000.0 * 0.03).astype(np.float32)
        with MemoryFile() as mem:
            with mem.open(
                driver="GTiff", height=h, width=w, count=1, dtype="float32",
                transform=from_origin(west, north, step, step), crs="EPSG:4326",
            ) as ds:
                ds.write(arr, 1)
            dem = mem.read()
        ring = [(200.0, 200.0), (280.0, 200.0), (280.0, 280.0), (200.0, 280.0), (200.0, 200.0)]
        water = {"type": "FeatureCollection", "features": [{
            "type": "Feature",
            "geometry": {"type": "Polygon",
                         "coordinates": [[list(tr.local_to_wgs84(x, z)) for x, z in ring]]},
            "properties": {"water_type": "pond", "natural": "water"},
        }]}
        out = {}
        for name in ("off", "on"):
            with pytest.MonkeyPatch.context() as patch:
                if name == "off":
                    patch.setattr(hg, "_hold_lake_rims_step", lambda *a, **k: None)
                out[name] = hg.generate_heightmap(
                    dem, water_features=water, target_size=self.VERTS,
                    target_resolution_m=CELL, output_dir=tmp_path_factory.mktemp(name),
                    transformer=tr,
                )
        return out

    def _rim(self, result, width_m):
        level = result["_lake_level"]
        lake = np.isfinite(level)
        dist, (ir, ic) = ndimage.distance_transform_edt(~lake, return_indices=True)
        rim = (~lake) & (dist * CELL <= width_m + EPS)
        return rim, level[ir, ic], result["_elevation_array"]

    def test_without_the_step_the_shore_lies_under_the_level(self, runs):
        rim, level, ground = self._rim(runs["off"], lake_ring_buffer_m(CELL))
        assert rim.sum() > 100
        assert ((level - ground)[rim] > 0.3).sum() >= 10
        assert "lake_rims" not in runs["off"]

    def test_with_it_the_shore_holds_the_water(self, runs):
        rim, level, ground = self._rim(runs["on"], rim_width_m(CELL))
        assert (ground[rim] >= level[rim] + LAKE_RIM_LIP_M - 1e-3).all()
        stats = runs["on"]["lake_rims"]
        assert stats["cells"] > 0 and stats["bodies"] == 1 and stats["mouths_open"] == 0

    def test_the_banks_are_earthworks_for_the_surface_masks(self, runs):
        assert runs["off"]["_dam_reshaped"] is None
        reshaped = runs["on"]["_dam_reshaped"]
        assert reshaped is not None and reshaped.sum() == runs["on"]["lake_rims"]["cells"]
        assert runs["on"]["_dam_crest"] is None

    def test_nothing_else_moved(self, runs):
        off, on = runs["off"]["_elevation_array"], runs["on"]["_elevation_array"]
        shift = runs["on"]["land_datum_m"] - runs["off"]["land_datum_m"]
        assert ((on + shift) >= off - 1e-3).all()
        lake = np.isfinite(runs["on"]["_lake_level"])
        far = ndimage.distance_transform_edt(~lake) * CELL > 40.0
        assert np.allclose((on + shift)[far], off[far], atol=1e-3)


class TestAFordKeepsTheBank:
    """#692: a path that fords a stream at an open mouth inside the bank's
    strip cut its ramps down to the stream's bed, about a metre under the
    lake's level, after the bank was laid, and the lake's sheet ended in the
    air over them. A ford's cut never leaves a raised rim cell lower than
    ``FORD_RIM_FREEBOARD_M`` over the water, nor higher than it was before
    the road bed."""

    def _banked(self):
        ground, levels, lake = _scene()
        out, result = hold_standing_water(ground, levels, CELL)
        assert result is not None and result["rim"].any()
        return out, result

    @staticmethod
    def _ford_cut(before, at_rc, radius=3, depth=1.0):
        """The ford's ramps cut ``depth`` under the water round ``at_rc``."""
        cut = before.copy()
        rr, cc = np.mgrid[0:N, 0:N]
        here = (rr - at_rc[0]) ** 2 + (cc - at_rc[1]) ** 2 <= radius ** 2
        cut[here] = np.minimum(cut[here], LEVEL - depth)
        return cut, here

    def test_the_rim_under_a_ford_holds_the_water(self):
        from services.lake_rims import FORD_RIM_FREEBOARD_M, hold_rim_under_fords

        banked, result = self._banked()
        rim = result["rim"]
        r, c = SHORE + 2, C
        assert rim[r, c]                                          # presence
        cut, here = self._ford_cut(banked, (r, c))
        assert (cut[rim & here] < LEVEL).all()                   # the bug
        size = ((N - 1) * CELL, (N - 1) * CELL)
        ford = {"x": c * CELL, "z": (N - 1 - r) * CELL, "reach_m": 4.0}
        was = cut.copy()
        stats = hold_rim_under_fords(result, cut, banked, [ford], size)
        assert stats["cells"] > 0
        held = rim & here
        assert np.all(cut[held] >= np.minimum(LEVEL + FORD_RIM_FREEBOARD_M, banked[held]) - 1e-5)
        assert np.all(cut <= banked + 1e-5)
        # Off the rim, the ford's cut stays (the stream's channel, the path).
        np.testing.assert_array_equal(cut[~rim], was[~rim])

    def test_a_cut_far_from_any_ford_is_left(self):
        from services.lake_rims import hold_rim_under_fords

        banked, result = self._banked()
        r, c = SHORE + 2, C
        cut, _ = self._ford_cut(banked, (r, c))
        size = ((N - 1) * CELL, (N - 1) * CELL)
        far = {"x": 5 * CELL, "z": 5 * CELL, "reach_m": 4.0}
        before = cut.copy()
        assert hold_rim_under_fords(result, cut, banked, [far], size)["cells"] == 0
        np.testing.assert_array_equal(cut, before)

    def test_the_step_holds_the_banks_after_the_bed(self):
        """The call sits after the road bed in ``generate_heightmap``."""
        import inspect

        src = inspect.getsource(hg.generate_heightmap)
        assert src.index("_road_bed_step(") < src.index("hold_rim_under_fords(") < src.index(
            "bank_after(")
