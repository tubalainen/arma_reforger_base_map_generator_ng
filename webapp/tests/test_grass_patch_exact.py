"""The tall-grass patch weight, worked out tile by tile, is the whole-map
transform's weight to the last bit (services.grass_variety.grass_patch_weight)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from config.surfaces import (
    GRASS_PATCH_DETAIL_M, GRASS_PATCH_DETAIL_WEIGHT, GRASS_PATCH_EDGE_M,
    GRASS_PATCH_SEED, GRASS_PATCH_SHARE, GRASS_PATCH_WAVELENGTH_M,
)
from services import grass_variety as gv
from services.utils import tiles


def _reference(open_grass, eligible, bounds, cell_size_m, share=GRASS_PATCH_SHARE, room=None):
    """grass_patch_weight as it was: one transform of the whole raster."""
    h, w = eligible.shape
    sample = eligible & (open_grass >= 0.5)
    usable = sample if room is None else sample & room
    if share <= 0 or not usable.any():
        return np.zeros((h, w), dtype=np.float32)
    xs, ys = gv.raster_axes_m(bounds, w, h, cell_size_m)
    noise = gv.value_noise(xs, ys, GRASS_PATCH_WAVELENGTH_M, GRASS_PATCH_SEED)
    noise += GRASS_PATCH_DETAIL_WEIGHT * gv.value_noise(
        xs, ys, GRASS_PATCH_DETAIL_M, GRASS_PATCH_SEED + "/detail")
    values = noise[usable]
    target = min(0.9, share * sample.sum() / usable.sum())
    edge_px = max(1.0, GRASS_PATCH_EDGE_M / cell_size_m)

    def cut_at(s):
        inside = noise > float(np.quantile(values, 1.0 - min(0.95, s)))
        return np.clip(ndimage.distance_transform_edt(inside) / edge_px, 0.0, 1.0)

    weight = cut_at(target)
    got = float((weight[usable] >= 0.5).mean())
    if got > 0:
        weight = cut_at(target * target / got)
    weight = weight.astype(np.float32)
    weight[~eligible] = 0.0
    if room is not None:
        weight[~room] = 0.0
    return weight


def _scene(seed, shape=(300, 420)):
    rng = np.random.default_rng(seed)
    open_grass = np.clip(ndimage.gaussian_filter(rng.random(shape), 6) * 2.2 - 0.4, 0, 1).astype(np.float32)
    eligible = ndimage.gaussian_filter(rng.random(shape), 9) > 0.47
    room = ndimage.gaussian_filter(rng.random(shape), 12) > 0.49
    bounds = (512000.0 + seed * 37.0, 6590000.0, 512000.0 + seed * 37.0 + shape[1] * 2.0,
              6590000.0 + shape[0] * 2.0)
    return open_grass, eligible, room, bounds


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cell", [2.0, 1.0, 3.0])
@pytest.mark.parametrize("with_room", [False, True])
def test_bit_identical_to_the_whole_map_transform(seed, cell, with_room, monkeypatch):
    monkeypatch.setattr(tiles, "EDT_TILE", 64)          # several tiles on a small raster
    open_grass, eligible, room, bounds = _scene(seed)
    room = room if with_room else None
    got = gv.grass_patch_weight(open_grass, eligible, bounds, cell, room=room)
    want = _reference(open_grass, eligible, bounds, cell, room=room)
    assert got.dtype == np.float32
    assert 0.02 < float((got > 0.5).mean()) < 0.9, "populated control: there are patches"
    np.testing.assert_array_equal(got, want)


def test_the_tiles_are_really_used(monkeypatch):
    calls = []
    real = tiles.edt_tiles

    def spy(mask, reach, consume, tile=None, workers=None):
        def counted(rows, cols, dist):
            calls.append((rows.start, cols.start))
            return consume(rows, cols, dist)

        return real(mask, reach, counted, tile=tile, workers=workers)

    monkeypatch.setattr(tiles, "EDT_TILE", 64)
    monkeypatch.setattr(gv, "edt_tiles", spy)
    open_grass, eligible, _room, bounds = _scene(1)
    gv.grass_patch_weight(open_grass, eligible, bounds, 2.0)
    # Two cuts, each over every 64-cell tile of the 300 x 420 raster.
    assert len(calls) == 2 * 5 * 7


def test_nothing_usable_is_all_zero():
    open_grass, eligible, _room, bounds = _scene(2)
    out = gv.grass_patch_weight(open_grass, np.zeros_like(eligible), bounds, 2.0)
    assert out.dtype == np.float32 and not out.any()
