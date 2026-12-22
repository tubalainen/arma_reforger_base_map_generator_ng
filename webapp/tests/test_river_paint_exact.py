"""The river bank paint and the river bed's scale, worked out tile by tile,
are what one transform of the rivers' whole box gave, to the last bit."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from config.river_banks import (
    RIVER_BANK_CROP_FREE_M, RIVER_BANK_GRASS_FADE_M, RIVER_BANK_GRASS_M,
    RIVER_BANK_GRASS_NOISE_M, RIVER_BANK_GRASS_WEIGHT, RIVER_BED_FADE_M, RIVER_BED_FRINGE_M,
)
from services import river_banks as rbk
from services.utils import tiles


def _reference_paint(channel, bounds, cell_size_m, scale=None):
    """river_bank_paint as it was before the tiles."""
    channel = channel.astype(bool)
    h, w = channel.shape
    reach_m = max(
        RIVER_BED_FRINGE_M + RIVER_BED_FADE_M,
        RIVER_BANK_GRASS_M + RIVER_BANK_GRASS_NOISE_M + RIVER_BANK_GRASS_FADE_M,
        RIVER_BANK_CROP_FREE_M,
    )
    reach_px = int(np.ceil(reach_m / cell_size_m)) + 1
    near = ndimage.binary_dilation(channel, iterations=reach_px)
    distance = np.full((h, w), np.inf, dtype=np.float32)
    rows, cols = np.nonzero(near)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    window, (ir, ic) = ndimage.distance_transform_edt(~channel[r0:r1, c0:c1], return_indices=True)
    distance[r0:r1, c0:c1] = window.astype(np.float32) * cell_size_m
    distance[~near] = np.inf
    share = np.ones((h, w), dtype=np.float32)
    if scale is not None:
        share[r0:r1, c0:c1] = np.clip(scale[r0:r1, c0:c1][ir, ic], 0.0, 1.0)
    noise = rbk.bank_noise(bounds, w, h, cell_size_m)
    reach = RIVER_BED_FRINGE_M * share * noise
    fade = np.maximum(RIVER_BED_FADE_M * share, 1e-3)
    bed = np.clip((reach + fade - distance) / fade, 0.0, 1.0)
    bed[channel] = 1.0
    bed = bed.astype(np.float32)
    out_to = RIVER_BANK_GRASS_M + RIVER_BANK_GRASS_NOISE_M * (1.0 - noise)
    bank = np.clip((out_to + RIVER_BANK_GRASS_FADE_M - distance) / RIVER_BANK_GRASS_FADE_M, 0.0, 1.0)
    bank = (RIVER_BANK_GRASS_WEIGHT * bank * (1.0 - bed)).astype(np.float32)
    bank[channel] = 0.0
    crop_free = near & (distance <= RIVER_BANK_CROP_FREE_M)
    return bed, bank, crop_free


def _rivers(seed, shape=(230, 310)):
    """A few winding channels of different widths, one along the edge."""
    rng = np.random.default_rng(seed)
    channel = np.zeros(shape, dtype=bool)
    scale = np.ones(shape, dtype=np.float32)
    for k in range(3):
        r = float(rng.uniform(20, shape[0] - 20))
        half = int(rng.integers(0, 4))
        share = float(rng.uniform(0.1, 1.0))
        for c in range(int(rng.integers(0, 60)), shape[1] - int(rng.integers(0, 60))):
            r = min(max(r + rng.normal(0, 0.8), 1), shape[0] - 2)
            rows = slice(max(int(r) - half, 0), int(r) + half + 1)
            channel[rows, c] = True
            scale[rows, c] = share
    channel[:2, 40:120] = True
    scale[:2, 40:120] = 0.3
    return channel, scale


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("cell", [2.0, 1.0])
@pytest.mark.parametrize("scaled", [True, False])
def test_the_paint_is_bit_identical(seed, cell, scaled, monkeypatch):
    channel, scale = _rivers(seed)
    bounds = (512000.0, 6590000.0, 512000.0 + channel.shape[1] * cell, 6590000.0 + channel.shape[0] * cell)
    want = _reference_paint(channel, bounds, cell, scale if scaled else None)
    monkeypatch.setattr(tiles, "EDT_TILE", 40)
    got = rbk.river_bank_paint(channel, bounds, cell, scale if scaled else None)
    # Populated control: gravel fringe, grass and a strip free of crops.
    assert 0 < float((want[0] > 0).mean()) < 1 and (want[1] > 0).any() and want[2].any()
    assert ((want[0] > 0) & (want[0] < 1)).any()
    for name, a, b in zip(("bed", "bank", "crop_free"), (got.bed, got.bank, got.crop_free), want):
        assert a.dtype == b.dtype, name
        np.testing.assert_array_equal(a, b, err_msg=name)


def test_the_share_matters_in_this_test():
    """The control for the scaled cases: the scale changes the bed."""
    channel, scale = _rivers(1)
    bounds = (0.0, 0.0, channel.shape[1] * 2.0, channel.shape[0] * 2.0)
    with_scale = rbk.river_bank_paint(channel, bounds, 2.0, scale).bed
    without = rbk.river_bank_paint(channel, bounds, 2.0, None).bed
    assert not np.array_equal(with_scale, without)


class TestTheBedScaleAtASegmentsEdge:
    @staticmethod
    def _fill_whole(scale, narrow):
        """The edge fill as it was: one transform of the segments' box."""
        height, width = narrow.shape
        rows, cols = np.nonzero(narrow)
        pad = 3
        r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, height)
        c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad + 1, width)
        window = narrow[r0:r1, c0:c1]
        dist, (ir, ic) = ndimage.distance_transform_edt(~window, return_indices=True)
        fill = (dist > 0) & (dist <= 2.0)
        sub = scale[r0:r1, c0:c1]
        sub[fill] = sub[ir[fill], ic[fill]]
        return scale

    @staticmethod
    def _features(seed):
        """Bed polygons of several widths, some touching, as the mask step
        hands them to river_bed_scale."""
        rng = np.random.default_rng(seed)
        box = (13.0, 55.0, 13.004, 55.0023)
        feats = []
        for _ in range(7):
            c0 = float(rng.uniform(2, 100)); c1 = c0 + float(rng.uniform(8, 40))
            r0 = float(rng.uniform(5, 110)); r1 = r0 + float(rng.uniform(1, 6))
            lng = lambda c: box[0] + c / 128 * (box[2] - box[0])
            lat = lambda r: box[1] + r / 128 * (box[3] - box[1])
            ring = [[lng(c0), lat(r0)], [lng(c1), lat(r0)], [lng(c1), lat(r1)], [lng(c0), lat(r1)],
                    [lng(c0), lat(r0)]]
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                          "properties": {"surface": "river_bed",
                                         "width_m": float(rng.choice([1.0, 2.0, 4.0, 12.0]))}})
        return {"type": "FeatureCollection", "features": feats}, box

    @pytest.mark.parametrize("seed", range(8))
    def test_the_tiled_fill_is_the_whole_boxs(self, seed, monkeypatch):
        import services.surface_mask_generator as smg

        fc, box = self._features(seed)
        seen = {}
        real = smg._rasterize_polygons

        def keep_narrow(*a, **k):
            cells = real(*a, **k)
            seen["narrow"] = seen.get("narrow", np.zeros_like(cells)) | cells
            return cells

        monkeypatch.setattr(smg, "_rasterize_polygons", keep_narrow)
        monkeypatch.setattr(tiles, "EDT_TILE", 24)
        got = smg.river_bed_scale(fc, box, 128, 128)
        assert got is not None
        narrow = seen["narrow"]
        # The same scale before its edge fill: a segment's cells keep theirs.
        before = np.where(narrow, got, np.float32(1.0)).astype(np.float32)
        want = self._fill_whole(before.copy(), narrow)
        assert (want != before).any(), "populated control: the fill touches cells"
        np.testing.assert_array_equal(got, want)
