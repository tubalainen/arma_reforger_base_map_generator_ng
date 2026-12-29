"""Where the ground was a wall before the pipeline touched it (#878).

The heightmap step carves water, lays road beds and levels plots, and its own
banks are as steep as a cliff, so the finished heightmap cannot tell the two
apart (#411, #434). The source elevation can: this module reads it as soon as
it lies on the terrain grid and keeps one small raster for the surface masks.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy import ndimage

from config.surfaces import NATURAL_WALL_RELIEF_M, NATURAL_WALL_WINDOW_M
from services.utils.tiles import for_row_strips, strip_rows

logger = logging.getLogger(__name__)


def natural_wall_slope(
    source: np.ndarray,
    cell_size_m: float,
    relief_m: float = NATURAL_WALL_RELIEF_M,
    window_m: float = NATURAL_WALL_WINDOW_M,
) -> np.ndarray:
    """The slope of the source elevation in whole degrees (uint8), per terrain
    *face*, 0 where the ground within ``window_m`` has less relief than
    ``relief_m``.

    ``source`` is at vertex resolution (N+1), the result at face resolution
    (N), as the masks are. Worked a strip of rows at a time.
    """
    h, w = source.shape[0] - 1, source.shape[1] - 1
    reach = max(1, int(round(window_m / 2.0 / cell_size_m)))
    size = 2 * reach + 1
    out = np.empty((h, w), dtype=np.uint8)

    def strip(r0, r1):
        top, bottom = max(0, r0 - reach), min(h, r1 + reach)
        v = source[top:bottom + 1].astype(np.float32)
        faces = 0.25 * (v[:-1, :-1] + v[1:, :-1] + v[:-1, 1:] + v[1:, 1:])
        dy, dx = np.gradient(faces, cell_size_m)
        slope = np.degrees(np.arctan(np.hypot(dx, dy)))
        relief = (
            ndimage.maximum_filter(faces, size=size, mode="nearest")
            - ndimage.minimum_filter(faces, size=size, mode="nearest")
        )
        # A comparison with NaN is False: a hole in the source is no wall.
        slope = np.where((relief >= relief_m) & np.isfinite(slope), slope, 0.0)
        out[r0:r1] = np.rint(slope[r0 - top:r1 - top]).astype(np.uint8)

    for_row_strips(h, max(strip_rows(w, 48), 2 * reach), strip)
    return out


def natural_walls_step(source: np.ndarray, cell_size_m: float) -> Optional[np.ndarray]:
    """``natural_wall_slope``, or None when it fails: the masks then judge the
    walls by the finished heightmap, off the carved banks."""
    try:
        return natural_wall_slope(source, cell_size_m)
    except Exception:  # noqa: BLE001 - a map is always built
        logger.warning("Could not read the natural walls of the source elevation", exc_info=True)
        return None
