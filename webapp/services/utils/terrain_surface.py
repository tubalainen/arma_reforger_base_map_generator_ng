"""
The terrain as the engine draws it, between heightmap vertices.

Every terrain cell is two triangles that meet on the cell's NW-SE diagonal
(ENFUSION_CONTRACT 11.27: against engine-placed objects that split fits with
p95 12 mm, bilinear interpolation with p95 89 mm, the other diagonal 199 mm).
Anything that has to lie *on* the ground - a road spline's control points, a
check that the ground does not rise through a road - reads its height here,
never from the nearest vertex.
"""

from __future__ import annotations

import numpy as np


def sample_surface(elevation: np.ndarray, col, row) -> np.ndarray:
    """Terrain height at fractional raster positions.

    ``elevation`` is north-up (row 0 is the north edge), ``col`` and ``row``
    are fractional indices into it and may be scalars or arrays. Positions
    outside the raster are clamped onto its edge.
    """
    h, w = elevation.shape
    col = np.clip(np.asarray(col, dtype=np.float64), 0.0, w - 1.0)
    row = np.clip(np.asarray(row, dtype=np.float64), 0.0, h - 1.0)
    c0 = np.minimum(np.floor(col).astype(np.intp), max(w - 2, 0))
    r0 = np.minimum(np.floor(row).astype(np.intp), max(h - 2, 0))
    c1 = np.minimum(c0 + 1, w - 1)
    r1 = np.minimum(r0 + 1, h - 1)
    u = col - c0            # 0 on the cell's west edge, 1 on its east edge
    v = row - r0            # 0 on its north edge, 1 on its south edge

    nw = elevation[r0, c0].astype(np.float64)
    ne = elevation[r0, c1].astype(np.float64)
    sw = elevation[r1, c0].astype(np.float64)
    se = elevation[r1, c1].astype(np.float64)

    # The diagonal runs NW (u=0, v=0) to SE (u=1, v=1).
    north_east = nw + u * (ne - nw) + v * (se - ne)     # triangle NW, NE, SE
    south_west = nw + v * (sw - nw) + u * (se - sw)     # triangle NW, SW, SE
    return np.where(u >= v, north_east, south_west)


def sample_surface_local(
    elevation: np.ndarray,
    local_x,
    local_z,
    terrain_size_m: tuple[float, float],
) -> np.ndarray:
    """Terrain height at terrain-local metres (x east, z north from the
    south-west corner), on a raster that spans ``terrain_size_m``."""
    h, w = elevation.shape
    width_m, depth_m = terrain_size_m
    col = np.asarray(local_x, dtype=np.float64) / width_m * (w - 1)
    row = (h - 1) - np.asarray(local_z, dtype=np.float64) / depth_m * (h - 1)
    return sample_surface(elevation, col, row)
