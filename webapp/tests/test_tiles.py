"""Tiled filters give the whole-map filter's answer where it is asked for."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from services.utils.tiles import grey_dilation_at, grey_dilation_where, tiles_holding


def _cone(r: int, slope: float = 0.5) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    drop = (np.hypot(yy, xx) * slope).astype(np.float32)
    drop[np.hypot(yy, xx) > r] = np.inf
    return -drop


class TestTilesHolding:
    def test_only_the_tiles_with_a_wanted_cell(self):
        need = np.zeros((70, 100), dtype=bool)
        need[0, 0] = need[69, 99] = need[33, 40] = True
        got = list(tiles_holding(need, tile=32))
        assert got == [
            (slice(0, 32), slice(0, 32)),
            (slice(32, 64), slice(32, 64)),
            (slice(64, 70), slice(96, 100)),
        ]

    def test_nothing_wanted_nothing_yielded(self):
        assert list(tiles_holding(np.zeros((50, 50), dtype=bool), tile=16)) == []
        assert list(tiles_holding(np.zeros((0, 5), dtype=bool), tile=16)) == []

    def test_every_wanted_cell_is_in_exactly_one_tile(self):
        rng = np.random.default_rng(4)
        need = rng.random((137, 211)) > 0.97
        seen = np.zeros(need.shape, dtype=np.int32)
        for rs, cs in tiles_holding(need, tile=20):
            assert need[rs, cs].any()
            seen[rs, cs] += 1
        assert seen.max() == 1
        assert (seen[need] == 1).all()


class TestGreyDilationWhere:
    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("tile", [16, 37, 256])
    def test_same_as_the_whole_raster_where_wanted(self, seed, tile):
        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(60, 180)), int(rng.integers(60, 180)))
        src = rng.normal(50.0, 8.0, shape).astype(np.float32)
        src[rng.random(shape) > 0.2] = -np.inf          # beds are sparse
        need = rng.random(shape) > 0.985
        need[0, 0] = need[-1, -1] = True                # corners: the raster's edge
        structure = _cone(int(rng.integers(3, 13)))
        whole = ndimage.grey_dilation(src, structure=structure, mode="constant", cval=-np.inf)
        tiled = grey_dilation_where(src, structure, need, tile=tile)
        np.testing.assert_array_equal(tiled[need], whole[need])

    def test_tiles_without_a_wanted_cell_hold_the_fill(self):
        src = np.full((64, 64), 5.0, dtype=np.float32)
        need = np.zeros((64, 64), dtype=bool)
        need[3, 3] = True
        tiled = grey_dilation_where(src, _cone(2), need, tile=16)
        assert np.isneginf(tiled[32:, 32:]).all()
        assert tiled[3, 3] == 5.0

    def test_nothing_wanted_is_all_fill(self):
        src = np.ones((20, 20), dtype=np.float32)
        tiled = grey_dilation_where(src, _cone(2), np.zeros((20, 20), dtype=bool))
        assert np.isneginf(tiled).all() and tiled.dtype == np.float32

    def test_bad_shapes_are_refused(self):
        src = np.ones((20, 20), dtype=np.float32)
        with pytest.raises(ValueError):
            grey_dilation_where(src, _cone(2), np.zeros((20, 21), dtype=bool))
        with pytest.raises(ValueError):
            grey_dilation_where(src, np.zeros((4, 5), dtype=np.float32), np.zeros((20, 20), dtype=bool))


class TestEdtTiles:
    @staticmethod
    def _whole(mask, reach):
        return ndimage.distance_transform_edt(mask)

    @staticmethod
    def _tiled(mask, reach, tile, workers=None):
        from services.utils.tiles import edt_tiles

        out = np.full(mask.shape, np.nan)

        def keep(rows, cols, dist):
            assert dist.shape == (rows.stop - rows.start, cols.stop - cols.start)
            out[rows, cols] = dist
            return rows.start, cols.start

        order = edt_tiles(mask, reach, keep, tile=tile, workers=workers)
        return out, order

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("tile", [16, 50, 512])
    @pytest.mark.parametrize("reach", [1.0, 3.0, 7.5])
    def test_exact_below_the_reach_and_never_under_it_beyond(self, seed, tile, reach):
        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(40, 160)), int(rng.integers(40, 160)))
        # Blobs: wide insides, so some cells lie far from any background.
        mask = ndimage.gaussian_filter(rng.random(shape), 4) > 0.5
        whole = self._whole(mask, reach)
        tiled, _ = self._tiled(mask, reach, tile)
        near = whole < reach
        assert near.any() and (~near).any()
        np.testing.assert_array_equal(tiled[near], whole[near])
        assert (tiled[~near] >= reach).all()
        # What a caller that clips at the reach reads: the same raster.
        np.testing.assert_array_equal(np.clip(tiled / reach, 0, 1), np.clip(whole / reach, 0, 1))

    def test_one_thread_and_many_give_the_same(self):
        rng = np.random.default_rng(9)
        mask = ndimage.gaussian_filter(rng.random((200, 230)), 5) > 0.5
        one, order_one = self._tiled(mask, 4.0, 32, workers=1)
        many, order_many = self._tiled(mask, 4.0, 32, workers=6)
        np.testing.assert_array_equal(one, many)
        assert order_one == order_many == sorted(order_one)

    def test_all_background_is_zero_everywhere(self):
        tiled, _ = self._tiled(np.zeros((70, 90), dtype=bool), 3.0, 32)
        assert (tiled == 0.0).all()

    def test_no_background_keeps_scipys_own_answer(self):
        mask = np.ones((40, 60), dtype=bool)
        tiled, order = self._tiled(mask, 3.0, 16)
        np.testing.assert_array_equal(tiled, ndimage.distance_transform_edt(mask))
        assert order == [(0, 0)]

    def test_a_tile_with_no_background_in_reach_is_far(self):
        mask = np.ones((100, 100), dtype=bool)
        mask[0, 0] = False
        tiled, _ = self._tiled(mask, 3.0, 20)
        assert np.isinf(tiled[60:, 60:]).all()
        assert tiled[0, 1] == 1.0 and tiled[0, 0] == 0.0

    def test_an_empty_raster(self):
        from services.utils.tiles import edt_tiles

        assert edt_tiles(np.zeros((0, 4), dtype=bool), 3.0, lambda *a: 1) == []


class TestMapTiles:
    @staticmethod
    def _grow(steps):
        def fn(mask):
            return ndimage.binary_dilation(mask, iterations=steps).astype(np.float32)
        return fn

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("tile", [16, 50, 512])
    @pytest.mark.parametrize("steps", [1, 3, 6])
    def test_a_morphology_of_that_many_steps_is_the_whole_rasters(self, seed, tile, steps):
        from services.utils.tiles import map_tiles

        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(40, 170)), int(rng.integers(40, 170)))
        mask = rng.random(shape) < 0.01
        mask[0, :7] = True                      # at the raster's edge too
        mask[-1, -3:] = True
        want = self._grow(steps)(mask)
        got = map_tiles(self._grow(steps), steps, mask, dtype=np.float32, tile=tile)
        assert got.dtype == np.float32 and 0 < want.mean() < 1
        np.testing.assert_array_equal(got, want)

    def test_too_small_a_halo_is_caught_by_this_test(self):
        """The control for the test above: with less halo than steps the
        seams show, so the equality above is not a tautology."""
        from services.utils.tiles import map_tiles

        rng = np.random.default_rng(1)
        mask = rng.random((120, 120)) < 0.01
        want = self._grow(6)(mask)
        short = map_tiles(self._grow(6), 2, mask, dtype=np.float32, tile=16)
        assert not np.array_equal(short, want)

    def test_several_arrays_and_one_thread(self):
        from services.utils.tiles import map_tiles

        rng = np.random.default_rng(4)
        a = rng.random((90, 70)).astype(np.float32)
        b = rng.random((90, 70)) < 0.5

        def fn(x, keep):
            return np.where(keep, ndimage.maximum_filter(x, size=5), x)

        want = fn(a, b)
        for workers in (1, 5):
            got = map_tiles(fn, 2, a, b, dtype=np.float32, tile=32, workers=workers)
            np.testing.assert_array_equal(got, want)

    def test_the_tile_size_is_read_when_called(self, monkeypatch):
        from services.utils import tiles

        seen = []

        def fn(x):
            seen.append(x.shape)
            return x

        monkeypatch.setattr(tiles, "EDT_TILE", 10)
        tiles.map_tiles(fn, 0, np.zeros((25, 20), dtype=np.float32), dtype=np.float32, workers=1)
        assert len(seen) == 6 and max(seen) == (10, 10)


class TestEdtTilesNearestCell:
    """With ``indices`` each cell's nearest background cell is the whole
    raster's, ties included, wherever it lies within the reach."""

    @pytest.mark.parametrize("seed", range(8))
    @pytest.mark.parametrize("tile", [16, 37, 512])
    @pytest.mark.parametrize("reach", [2.0, 5.0, 9.5])
    def test_the_nearest_cell_is_the_whole_rasters(self, seed, tile, reach):
        from services.utils.tiles import edt_tiles

        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(60, 180)), int(rng.integers(60, 180)))
        source = rng.random(shape) < [0.002, 0.01, 0.05, 0.3][seed % 4]
        if seed % 2:
            # Blobs on a whole-number grid: many cells with two nearest.
            source = ndimage.binary_dilation(source, iterations=1 + seed % 3)
        source[5, 5] = True
        for invert, mask in ((True, source), (False, ~source), (True, source.astype(np.uint8))):
            dist, (ir, ic) = ndimage.distance_transform_edt(~source, return_indices=True)
            got_d = np.full(shape, np.nan)
            got_r = np.full(shape, -1, dtype=np.int64)
            got_c = np.full(shape, -1, dtype=np.int64)

            def keep(rows, cols, d, r, c):
                got_d[rows, cols] = d
                if r is not None:
                    got_r[rows, cols] = r
                    got_c[rows, cols] = c
                else:
                    assert np.isinf(d).all()

            edt_tiles(mask, reach, keep, tile=tile, invert=invert, indices=True)
            near = dist < reach
            assert near.any()
            if seed % 4 == 0:
                assert (~near).any()        # the sparse ones leave cells out of reach
            np.testing.assert_array_equal(got_d[near], dist[near])
            np.testing.assert_array_equal(got_r[near], ir[near])
            np.testing.assert_array_equal(got_c[near], ic[near])
            assert (got_d[~near] >= reach).all()

    def test_invert_takes_any_mask_type(self):
        from services.utils.tiles import edt_within

        line = np.zeros((40, 50), dtype=np.uint8)
        line[20, 10:30] = 1
        want = ndimage.distance_transform_edt(line == 0)
        got = edt_within(line, 6.0, dtype=np.float64, invert=True)
        np.testing.assert_array_equal(got[want < 6.0], want[want < 6.0])
        assert (got[want >= 6.0] >= 6.0).all()

    def test_nothing_to_measure_from_keeps_scipys_answer_with_indices(self):
        from services.utils.tiles import edt_tiles

        mask = np.ones((30, 40), dtype=bool)
        dist, (ir, ic) = ndimage.distance_transform_edt(mask, return_indices=True)
        seen = []
        edt_tiles(mask, 3.0, lambda rows, cols, d, r, c: seen.append((d, r, c)), tile=8, indices=True)
        assert len(seen) == 1
        np.testing.assert_array_equal(seen[0][0], dist)
        np.testing.assert_array_equal(seen[0][1], ir)
        np.testing.assert_array_equal(seen[0][2], ic)


class TestGreyDilationAt:
    """The dilation at a list of cells, from a source handed out a window
    at a time, is the whole raster's there."""

    @staticmethod
    def _source(src, asked=None):
        def source(rs, cs):
            if asked is not None:
                asked.append((rs.stop - rs.start) * (cs.stop - cs.start))
            return src[rs, cs]
        return source

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("tile", [1, 16, 37, 64, 1000])
    def test_same_as_the_whole_raster_at_the_cells(self, seed, tile):
        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(60, 180)), int(rng.integers(60, 180)))
        src = rng.normal(50.0, 8.0, shape).astype(np.float32)
        src[rng.random(shape) > 0.2] = -np.inf          # beds are sparse
        need = rng.random(shape) > 0.985
        need[0, 0] = need[-1, -1] = need[0, -1] = True  # corners: the raster's edge
        structure = _cone(int(rng.integers(3, 13)))
        whole = ndimage.grey_dilation(src, structure=structure, mode="constant", cval=-np.inf)
        rows, cols = np.nonzero(need)
        # In any order: the answers come back in the order asked.
        order = rng.permutation(rows.size)
        rows, cols = rows[order], cols[order]
        got = grey_dilation_at(self._source(src), shape, structure, rows, cols, tile=tile)
        assert got.dtype == whole.dtype and rows.size > 20
        assert np.isfinite(whole[rows, cols]).sum() > 10                       # not all fill
        np.testing.assert_array_equal(got, whole[rows, cols])

    def test_only_the_cells_neighbourhoods_are_asked_for(self):
        src = np.full((2000, 2000), 5.0, dtype=np.float32)
        asked = []
        rows, cols = np.array([3, 4, 1500]), np.array([3, 5, 900])
        got = grey_dilation_at(self._source(src, asked), src.shape, _cone(10), rows, cols)
        np.testing.assert_array_equal(got, [5.0, 5.0, 5.0])
        assert len(asked) == 2 and sum(asked) < 2 * 23 * 23

    def test_no_cells_no_work(self):
        src = np.ones((20, 20), dtype=np.float32)
        got = grey_dilation_at(self._source(src), src.shape, _cone(2), np.zeros(0, int), np.zeros(0, int))
        assert got.shape == (0,) and got.dtype == np.float32

    def test_bad_shapes_are_refused(self):
        src = np.ones((20, 20), dtype=np.float32)
        with pytest.raises(ValueError):
            grey_dilation_at(self._source(src), src.shape, np.zeros((4, 5), dtype=np.float32),
                             np.array([1]), np.array([1]))
        with pytest.raises(ValueError):
            grey_dilation_at(self._source(src), src.shape, _cone(2), np.array([1, 2]), np.array([1]))


class TestTrueCells:
    """``true_cells`` is ``np.nonzero`` of a boolean raster: the same rows
    and columns, in the same order, of the same type."""

    @pytest.mark.parametrize("share", [0.0, 0.0005, 0.05, 0.6, 1.0])
    def test_the_same_cells_as_nonzero(self, share):
        from services.utils.tiles import true_cells

        rng = np.random.default_rng(int(share * 10000))
        mask = rng.random((157, 263)) < share
        assert mask.any() == (share > 0.0)
        for view in (mask, mask[20:90], mask[:, 10:200], mask[::2, ::3], np.asfortranarray(mask)):
            rr, cc = true_cells(view)
            want_r, want_c = np.nonzero(view)
            assert rr.dtype == want_r.dtype and cc.dtype == want_c.dtype
            np.testing.assert_array_equal(rr, want_r)
            np.testing.assert_array_equal(cc, want_c)
            assert rr.flags.writeable and cc.flags.writeable


class TestMinimumFilterAt:
    """The minimum filter at a list of cells is the whole raster's there."""

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("tile", [1, 16, 64, 1000])
    def test_same_as_the_whole_raster_at_the_cells(self, seed, tile):
        from services.utils.tiles import minimum_filter_at

        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(40, 160)), int(rng.integers(40, 160)))
        src = rng.normal(50.0, 8.0, shape).astype([np.float64, np.float32][seed % 2])
        size = 2 * int(rng.integers(0, 9)) + 1
        whole = ndimage.minimum_filter(src, size=size)
        # Points along lines, the corners and the edges, some twice.
        n = 300
        rows = np.clip(np.rint(np.linspace(0, shape[0] - 1, n) + rng.normal(0, 2, n)), 0, shape[0] - 1).astype(np.intp)
        cols = np.clip(np.rint(rng.uniform(0, shape[1] - 1, n)), 0, shape[1] - 1).astype(np.intp)
        rows = np.concatenate([rows, [0, 0, shape[0] - 1, shape[0] - 1, 5, 5], np.zeros(20, int), rows[:10]])
        cols = np.concatenate([cols, [0, shape[1] - 1, 0, shape[1] - 1, 0, 0], np.arange(20), cols[:10]])
        got = minimum_filter_at(src, size, rows, cols, tile=tile)
        assert got.dtype == whole.dtype
        if size > 1:
            assert (whole[rows, cols] < src[rows, cols]).sum() > 100          # the filter does something
        np.testing.assert_array_equal(got, whole[rows, cols])

    def test_a_raster_smaller_than_the_filter(self):
        from services.utils.tiles import minimum_filter_at

        src = np.arange(12, dtype=np.float64).reshape(3, 4)[::-1].copy()
        rows, cols = np.array([0, 1, 2, 2]), np.array([0, 3, 1, 3])
        np.testing.assert_array_equal(
            minimum_filter_at(src, 11, rows, cols), ndimage.minimum_filter(src, size=11)[rows, cols])

    @pytest.mark.parametrize("seed", range(4))
    def test_a_raster_with_holes_is_filtered_whole(self, seed):
        """Near a not-a-number scipy's answer depends on cells further back
        than the filter is wide: only the whole raster gives the same."""
        from services.utils.tiles import minimum_filter_at

        rng = np.random.default_rng(seed)
        src = rng.normal(50.0, 8.0, (90, 120))
        src[rng.random(src.shape) < 0.02] = np.nan
        src[40, 60] = np.nan
        whole = ndimage.minimum_filter(src, size=7)
        rows, cols = np.nonzero(rng.random(src.shape) < 0.3)
        assert np.isfinite(whole[rows, cols]).sum() > 500
        # The control: a window of its own, with the filter's reach round the
        # cells read, does not give the whole raster's values here.
        assert any(
            ndimage.minimum_filter(src[a:a + 50, b:b + 70], size=7)[3:-3, 3:-3].tobytes()
            != whole[a + 3:a + 47, b + 3:b + 67].tobytes()
            for a in range(0, 40, 5) for b in range(0, 50, 5)
        )
        got = minimum_filter_at(src, 7, rows, cols, tile=16)
        assert got.tobytes() == whole[rows, cols].tobytes()
        # And infinities are ordered: those stay with the tiles.
        src = np.where(np.isnan(src), -np.inf, src)
        src[10:14, 10:14] = np.inf
        np.testing.assert_array_equal(
            minimum_filter_at(src, 7, rows, cols, tile=16), ndimage.minimum_filter(src, size=7)[rows, cols])

    def test_no_cells_and_bad_sizes(self):
        from services.utils.tiles import minimum_filter_at

        src = np.ones((20, 20), dtype=np.float32)
        got = minimum_filter_at(src, 5, np.zeros(0, int), np.zeros(0, int))
        assert got.shape == (0,) and got.dtype == np.float32
        with pytest.raises(ValueError):
            minimum_filter_at(src, 4, np.array([1]), np.array([1]))
        with pytest.raises(ValueError):
            minimum_filter_at(src, 5, np.array([1, 2]), np.array([1]))
