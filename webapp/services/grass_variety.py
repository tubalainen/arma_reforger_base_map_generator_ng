"""#449: the open grass varied by place.

Two weights over the mask raster, each a share of the base grass that goes to
another grass surface (config.surfaces, the #449 block):

* ``grass_patch_weight``: patches of tall grass (the meadow surface) placed
  by seeded value noise in metres, so the same input gives the same map and
  a patch does not move when the raster's cell size changes;
* ``dry_slope_weight``: open grass on a south-facing slope (the fell
  surface).

Both are plain numpy and scipy; the mask generator decides where they may go.
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage

from services.utils.tiles import edt_tiles

from config.surfaces import (
    DRY_SLOPE_DEG,
    DRY_SLOPE_FACING_COS,
    DRY_SLOPE_RAMP_DEG,
    DRY_SLOPE_SMOOTH_M,
    GRASS_PATCH_DETAIL_M,
    GRASS_PATCH_DETAIL_WEIGHT,
    GRASS_PATCH_EDGE_M,
    GRASS_PATCH_SEED,
    GRASS_PATCH_SHARE,
    GRASS_PATCH_WAVELENGTH_M,
)

_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_NOISE_STRIP_ROWS = 256


def _seed_int(seed: str) -> np.uint64:
    return np.uint64(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little"))


def _lattice_values(ix: np.ndarray, iy: np.ndarray, seed: np.uint64) -> np.ndarray:
    """A value in [0, 1) for each integer lattice point: splitmix64 of the
    point and the seed, so a point's value never depends on the raster."""
    with np.errstate(over="ignore"):
        z = (ix.astype(np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
             ^ iy.astype(np.int64).astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
             ^ seed) & _MASK64
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def _strip_rows(width: int) -> int:
    """Rows per strip of ``value_noise``: a strip's float64 temporaries stay
    under 8 MiB. From 16 MiB up a large map keeps an array in a file (#739,
    services.big_alloc), and a 256-row strip of a 32 km map was 32 MiB: every
    temporary of every strip went through the disk."""
    return max(8, min(_NOISE_STRIP_ROWS, (8 << 20) // (8 * max(1, int(width)))))


def value_noise(xs: np.ndarray, ys: np.ndarray, wavelength_m: float, seed: str) -> np.ndarray:
    """Smooth value noise in [0, 1] on the grid ``xs`` (columns) x ``ys``
    (rows), both in metres. One lattice point every ``wavelength_m``,
    smoothstep between them.

    The lattice is far coarser than the raster (one point per
    ``wavelength_m``, a cell every 2 m), so its values are hashed once per
    lattice point and each lattice row is interpolated along x once; a raster
    row then blends the two lattice rows it lies between. The arithmetic per
    cell is the one a cell-by-cell evaluation does, in the same order, so the
    numbers are the same to the last bit; it is some twenty passes over the
    raster fewer (70 minutes of a 32 km map's mask step).
    """
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    out = np.empty((len(ys), len(xs)), dtype=np.float32)
    if not out.size:
        return out
    seed_i = _seed_int(seed)
    gx, gy = xs / wavelength_m, ys / wavelength_m
    x0, y0 = np.floor(gx), np.floor(gy)
    tx, ty = gx - x0, gy - y0
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)
    ix_lo = int(ix.min())
    lattice_x = np.arange(ix_lo, int(ix.max()) + 2, dtype=np.int64)
    col = ix - ix_lo
    step = _strip_rows(len(xs))
    for top in range(0, len(ys), step):
        rows = slice(top, top + step)
        iy_rows = iy[rows]
        iy_lo = int(iy_rows.min())
        lattice_y = np.arange(iy_lo, int(iy_rows.max()) + 2, dtype=np.int64)
        LX, LY = np.meshgrid(lattice_x, lattice_y)
        values = _lattice_values(LX, LY, seed_i)
        left, right = values[:, col], values[:, col + 1]
        along = left + (right - left) * tx              # each lattice row, along x
        row = iy_rows - iy_lo
        upper, lower = along[row], along[row + 1]
        out[rows] = upper + (lower - upper) * ty[rows, None]
    return out


def raster_axes_m(
    bounds: tuple[float, float, float, float], width: int, height: int, cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre coordinates in metres, x east along a row and y north down
    the rows (row 0 is the north edge). Projected bounds are used as they
    are, so the noise is anchored to the ground; bounds in degrees (the
    fallback without pyproj) fall back to metres from the raster's corner."""
    west, _south, _east, north = bounds
    projected = max(abs(v) for v in bounds) > 360.0
    x0, y_top = (west, north) if projected else (0.0, height * cell_size_m)
    xs = x0 + (np.arange(width) + 0.5) * cell_size_m
    ys = y_top - (np.arange(height) + 0.5) * cell_size_m
    return xs, ys


def grass_patch_weight(
    open_grass: np.ndarray,
    eligible: np.ndarray,
    bounds: tuple[float, float, float, float],
    cell_size_m: float,
    share: float = GRASS_PATCH_SHARE,
    room: np.ndarray | None = None,
) -> np.ndarray:
    """The tall-grass patch weight, 0..1, on ``eligible`` cells only.

    ``share`` is of the eligible open grass (``open_grass`` at least half the
    pixel). The noise is cut so that much of it ends up mostly tall grass:
    where only the cells in ``room`` may take a patch (the blocks with room
    for one more surface), the cut is made over those, at the higher share
    that keeps the whole at ``share``; and it is corrected once for the
    GRASS_PATCH_EDGE_M fade on a patch's inside."""
    h, w = eligible.shape
    sample = eligible & (open_grass >= 0.5)
    usable = sample if room is None else sample & room
    if share <= 0 or not usable.any():
        return np.zeros((h, w), dtype=np.float32)
    xs, ys = raster_axes_m(bounds, w, h, cell_size_m)
    noise = value_noise(xs, ys, GRASS_PATCH_WAVELENGTH_M, GRASS_PATCH_SEED)
    noise += GRASS_PATCH_DETAIL_WEIGHT * value_noise(
        xs, ys, GRASS_PATCH_DETAIL_M, GRASS_PATCH_SEED + "/detail",
    )
    values = noise[usable]
    target = min(0.9, share * sample.sum() / usable.sum())
    edge_px = max(1.0, GRASS_PATCH_EDGE_M / cell_size_m)

    usable_count = int(usable.sum())

    def cut_at(s: float) -> tuple[np.ndarray, float]:
        """``(the patch weight, the share of usable cells at least half
        tall grass)``. The fade is the distance in from a patch's edge, cut
        off at ``edge_px``: only cells that near an edge need a distance, so
        it is worked out tile by tile (services.utils.tiles), not by one
        transform of the whole map."""
        inside = noise > float(np.quantile(values, 1.0 - min(0.95, s)))
        weight = np.empty((h, w), dtype=np.float32)

        def fade(rows, cols, dist):
            part = np.clip(dist / edge_px, 0.0, 1.0)
            weight[rows, cols] = part
            return int((part[usable[rows, cols]] >= 0.5).sum())

        half = sum(edt_tiles(inside, edge_px, fade))
        return weight, half / usable_count

    weight, got = cut_at(target)
    if got > 0:
        weight, _ = cut_at(target * target / got)
    weight[~eligible] = 0.0
    if room is not None:
        weight[~room] = 0.0
    return weight


def _ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def dry_slope_weight(elevation: np.ndarray, cell_size_m: float) -> np.ndarray:
    """0..1 where the ground is a dry, sunny hillside: sloping at least
    DRY_SLOPE_DEG and facing south (row 0 is the north edge).

    Read from the ground smoothed by DRY_SLOPE_SMOOTH_M, so the weight
    follows the hillside rather than a 2 m DEM's micro-relief. No upper
    slope: rock takes over from 25 degrees and the normalisation shares the
    pixel out as before."""
    sigma = max(1.0, DRY_SLOPE_SMOOTH_M / cell_size_m)
    ground = ndimage.gaussian_filter(elevation.astype(np.float32), sigma=sigma, mode="nearest")
    d_south, d_east = np.gradient(ground, cell_size_m)
    grad = np.hypot(d_south, d_east)
    slope_deg = np.degrees(np.arctan(grad))
    # Downhill points along -grad; its south component is -d_south / |grad|.
    with np.errstate(invalid="ignore", divide="ignore"):
        facing_south = np.where(grad > 0, -d_south / grad, 0.0)
    weight = _ramp(slope_deg, DRY_SLOPE_DEG, DRY_SLOPE_DEG + DRY_SLOPE_RAMP_DEG)
    weight *= _ramp(facing_south, *DRY_SLOPE_FACING_COS)
    return weight.astype(np.float32)
