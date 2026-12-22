"""Tiled filters give the whole-map filter's answer where it is asked for."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from services.utils.tiles import grey_dilation_where, tiles_holding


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
