"""
River banks (#600): the paint along the water of streams, rivers and canals.

``river_bank_paint`` turns the wet channel's cells (the #569 gravel bed, as
``services.river_water.stretch_polygons_projected`` draws it) into three
masks for ``services.surface_mask_generator``: the gravel bed with an
irregular, fading fringe past it, the tall-grass bank beyond, and the ground
a crop field stays off. The numbers are ``config.river_banks``'s, measured on
Everon's and Arland's rivers.

The edge is made irregular by smooth value noise anchored to the ground
(``services.grass_variety.value_noise``), so the same bank comes out the
same on every run and across chunk boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from config.river_banks import (
    RIVER_BANK_CROP_FREE_M,
    RIVER_BANK_DETAIL_M,
    RIVER_BANK_DETAIL_WEIGHT,
    RIVER_BANK_GRASS_FADE_M,
    RIVER_BANK_GRASS_M,
    RIVER_BANK_GRASS_NOISE_M,
    RIVER_BANK_GRASS_WEIGHT,
    RIVER_BANK_NOISE_M,
    RIVER_BANK_SEED,
    RIVER_BED_FADE_M,
    RIVER_BED_FRINGE_M,
)
from services.grass_variety import raster_axes_m, value_noise
from services.utils.tiles import edt_tiles, map_tiles


@dataclass
class RiverBankPaint:
    """``bed``: the gravel, 1.0 on the channel's cells and fading past them.
    ``bank``: the tall grass's share (Grass_03), 0 on the bed itself.
    ``crop_free``: cells a crop field keeps off."""

    bed: np.ndarray
    bank: np.ndarray
    crop_free: np.ndarray


def bank_noise(
    bounds: tuple[float, float, float, float], width: int, height: int, cell_size_m: float,
    seed: str = RIVER_BANK_SEED,
) -> np.ndarray:
    """Smooth noise in [0, 1] over the raster: a coarse field along the bank
    plus a finer one at the scale of the mask cells."""
    xs, ys = raster_axes_m(bounds, width, height, cell_size_m)
    coarse = value_noise(xs, ys, RIVER_BANK_NOISE_M, seed)
    fine = value_noise(xs, ys, RIVER_BANK_DETAIL_M, seed + "/detail")
    mixed = (coarse + RIVER_BANK_DETAIL_WEIGHT * fine) / (1.0 + RIVER_BANK_DETAIL_WEIGHT)
    return mixed.astype(np.float32)


def river_bank_paint(
    channel: np.ndarray,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    scale: np.ndarray | None = None,
) -> RiverBankPaint:
    """The bed, bank and crop-free masks round ``channel`` (bool, the wet
    channel's mask cells). All zero where there is no channel.

    ``scale`` (#677, 0..1 on the channel's cells, 1 where not given): the
    gravel's fringe and fade past each cell are this share of
    RIVER_BED_FRINGE_M and RIVER_BED_FADE_M, read at the nearest channel
    cell. The bank's grass and the crop-free strip keep their widths."""
    channel = channel.astype(bool)
    h, w = channel.shape
    zeros = np.zeros((h, w), dtype=np.float32)
    if not channel.any():
        return RiverBankPaint(zeros, zeros.copy(), np.zeros((h, w), dtype=bool))
    # Distance in metres from the nearest channel cell (cell centre to cell
    # centre): one cell beside the channel is cell_size_m out. Only the
    # ground within reach of the widest rule is measured.
    reach_m = max(
        RIVER_BED_FRINGE_M + RIVER_BED_FADE_M,
        RIVER_BANK_GRASS_M + RIVER_BANK_GRASS_NOISE_M + RIVER_BANK_GRASS_FADE_M,
        RIVER_BANK_CROP_FREE_M,
    )
    reach_px = int(np.ceil(reach_m / cell_size_m)) + 1

    def grow(part):
        if not part.any():
            return np.zeros(part.shape, dtype=bool)
        return ndimage.binary_dilation(part, iterations=reach_px)

    # Both tile by tile (services.utils.tiles): the ground within reach, and
    # on it the distance to the nearest channel cell and which cell that is.
    # One transform of the rivers' whole box was most of a river map.
    near = map_tiles(grow, reach_px, channel, dtype=bool)
    distance = np.full((h, w), np.inf, dtype=np.float32)
    # #677: the nearest channel cell's share of the full fringe and fade
    # (read within reach only: beyond it the distance leaves no paint).
    share = np.ones((h, w), dtype=np.float32)

    def measure(rows, cols, dist, ir, ic):
        here = near[rows, cols]
        if ir is None or not here.any():
            return
        metres = dist.astype(np.float32) * cell_size_m
        distance[rows, cols][here] = metres[here]
        if scale is not None:
            share[rows, cols][here] = np.clip(scale[ir[here], ic[here]], 0.0, 1.0)

    # A cell within reach (so many steps of the dilation) is no further
    # than that from the channel: exact a cell past it.
    edt_tiles(channel, reach_px + 1.0, measure, invert=True, indices=True)

    noise = bank_noise(bounds, w, h, cell_size_m)
    # Gravel: full on the channel, then out to 0..RIVER_BED_FRINGE_M more
    # by the noise, fading over RIVER_BED_FADE_M.
    reach = RIVER_BED_FRINGE_M * share * noise
    fade = np.maximum(RIVER_BED_FADE_M * share, 1e-3)
    bed = np.clip((reach + fade - distance) / fade, 0.0, 1.0)
    bed[channel] = 1.0
    bed = bed.astype(np.float32)
    # Tall grass beside it, out to RIVER_BANK_GRASS_M and 0..NOISE_M more,
    # fading; where the gravel holds the ground the grass gives way.
    out_to = RIVER_BANK_GRASS_M + RIVER_BANK_GRASS_NOISE_M * (1.0 - noise)
    bank = np.clip((out_to + RIVER_BANK_GRASS_FADE_M - distance) / RIVER_BANK_GRASS_FADE_M, 0.0, 1.0)
    bank = (RIVER_BANK_GRASS_WEIGHT * bank * (1.0 - bed)).astype(np.float32)
    bank[channel] = 0.0
    crop_free = near & (distance <= RIVER_BANK_CROP_FREE_M)
    return RiverBankPaint(bed=bed, bank=bank, crop_free=crop_free)
