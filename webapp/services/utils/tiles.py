"""Whole-map filters computed only where their answer is read.

A neighbourhood filter (a grey dilation, a distance out to a limit) costs
its footprint times every cell of the raster. Several pipeline steps ran one
over the whole map and then read it near a few features: the ground round the
bridges, the cells within reach of a house. On a 32 km map the raster is 268 M
cells and the features cover a fraction of a percent of it.

The helpers here run the same scipy call on the tiles that hold a wanted
cell, each with a halo as wide as the filter reaches, and leave the rest at
the filter's fill value. At a wanted cell the result is the whole-map call's,
bit for bit: the halo holds every input that cell's answer depends on.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np

DEFAULT_TILE = 256


def tiles_holding(need: np.ndarray, tile: int = DEFAULT_TILE) -> Iterator[tuple[slice, slice]]:
    """The ``tile`` x ``tile`` blocks of ``need`` (a boolean raster) that hold
    a True, as ``(rows, cols)`` slices, in row-major order."""
    rows, cols = need.shape
    if not rows or not cols:
        return
    # One pass over the raster: any() per block, without a Python loop over
    # every block of a large map.
    pad_r, pad_c = (-rows) % tile, (-cols) % tile
    blocks = need
    if pad_r or pad_c:
        blocks = np.pad(need, ((0, pad_r), (0, pad_c)), constant_values=False)
    held = blocks.reshape(blocks.shape[0] // tile, tile, blocks.shape[1] // tile, tile).any(axis=(1, 3))
    for tr, tc in zip(*np.nonzero(held)):
        r0, c0 = int(tr) * tile, int(tc) * tile
        yield slice(r0, min(r0 + tile, rows)), slice(c0, min(c0 + tile, cols))


def grey_dilation_where(src: np.ndarray, structure: np.ndarray, need: np.ndarray,
                        cval: float = -np.inf, tile: int = DEFAULT_TILE) -> np.ndarray:
    """``ndimage.grey_dilation(src, structure=structure, mode="constant",
    cval=cval)`` at the cells of ``need``; ``cval`` in the tiles that hold
    none of them.

    ``structure`` has odd sides. A tile's halo is half the structure, so
    every input a cell of the tile reads is in the window; past the raster's
    edge the window ends and scipy fills with ``cval``, as it does for the
    whole raster.
    """
    from scipy import ndimage

    if src.shape != need.shape:
        raise ValueError(f"src {src.shape} and need {need.shape} differ")
    if structure.shape[0] % 2 != 1 or structure.shape[1] % 2 != 1:
        raise ValueError(f"structure sides must be odd, got {structure.shape}")
    halo_r, halo_c = structure.shape[0] // 2, structure.shape[1] // 2
    out = np.full(src.shape, cval, dtype=src.dtype)
    rows, cols = src.shape
    for rs, cs in tiles_holding(need, tile):
        r0, r1 = max(rs.start - halo_r, 0), min(rs.stop + halo_r, rows)
        c0, c1 = max(cs.start - halo_c, 0), min(cs.stop + halo_c, cols)
        window = ndimage.grey_dilation(
            src[r0:r1, c0:c1], structure=structure, mode="constant", cval=cval,
        )
        out[rs, cs] = window[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0]
    return out
