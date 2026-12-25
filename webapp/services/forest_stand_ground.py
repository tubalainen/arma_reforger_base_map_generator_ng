"""
The ground under a forest's stands (#769, config.forest_stands).

The planter deals a forest into stands by where the ground is in the
country's projected coordinates (services.forest_stands). The surface masks
are made before any tree is planted, from the same coordinates: this module
tells them which ground of a forest lies in a young or a clear-felled stand.
That ground is left out of the forest floor, so the open grass takes it.

It reads the mosaic, and in Sweden the real growth stages (#750). A forest's mapped bare rock and wooded wetland are
surfaces of their own in the masks already.

**Which forests.** The planter merges the forests of one type that touch
(spline_cleanup, #398), cuts them to the terrain, and gives a forest under
STAND_SMALL_FOREST_HA no young and no clear-felled stand. Here the same is
read off a coarse raster of each type: ground that hangs together is one
forest. The two can differ for a wood right at the limit (the planter
measures it without its roads and houses); such a wood then has grown trees
on grass in a corner, or a thicket on the forest floor as before #769.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from config.forest_stands import (
    FOREST_STANDS,
    STAND_GRASS_CLASSES,
    STAND_GROUND_GRID_M,
    STAND_SMALL_FOREST_HA,
)

logger = logging.getLogger(__name__)

# The forest types whose generators are planted in stands
# (config.forest_decor.DECOR_FOREST_GENERATORS, by config.forests' type keys).
STAND_FOREST_TYPES = ("coniferous", "deciduous", "mixed")
_STRIP_ROWS = 256               # of the coarse grid


def _by_type(forests: Optional[dict]) -> dict[str, dict]:
    from config.forests import forest_type_from_osm

    out: dict[str, list] = {}
    for feature in (forests or {}).get("features") or []:
        kind = forest_type_from_osm(feature.get("properties") or {})
        if kind in STAND_FOREST_TYPES:
            out.setdefault(kind, []).append(feature)
    return {k: {"type": "FeatureCollection", "features": v} for k, v in out.items()}


def grass_stand_grid(forests: Optional[dict], bounds, width: int, height: int, stages=None
                     ) -> Optional[tuple[np.ndarray, int]]:
    """``(grid, step)``: a coarse raster, ``step`` mask cells to a side, True
    where a forest's stand has grass for ground (STAND_GRASS_CLASSES).

    ``bounds`` is the masks' rectangle ``(min_x, min_y, max_x, max_y)`` in
    the country's projected metres, the features in the same; row 0 is the
    north edge. ``stages`` (#750): the real growth stages the planter reads
    too, which hold in a forest of any size. None when there is nothing to do:
    stands off, no forest of the size, or bounds in degrees (no projection, so
    no mosaic)."""
    if not FOREST_STANDS or not STAND_GRASS_CLASSES or width <= 0 or height <= 0:
        return None
    west, south, east, north = (float(v) for v in bounds)
    cell_x, cell_y = (east - west) / width, (north - south) / height
    if not (0.1 <= cell_x <= 100.0 and 0.1 <= cell_y <= 100.0):
        return None
    by_type = _by_type(forests)
    if not by_type:
        return None
    from scipy import ndimage

    from services.forest_stands import mosaic_classes
    from services.utils.rasterize import rasterize_features_to_mask

    step = max(1, int(round(STAND_GROUND_GRID_M / min(cell_x, cell_y))))
    cols, rows = -(-width // step), -(-height // step)
    # The coarse raster covers whole coarse cells, so it may reach past the
    # masks' east and south edges by a part of one.
    coarse_bounds = (west, north - rows * step * cell_y, west + cols * step * cell_x, north)
    least = STAND_SMALL_FOREST_HA * 1e4 / (step * cell_x * step * cell_y)
    grid = np.zeros((rows, cols), dtype=bool)
    small = np.zeros((rows, cols), dtype=bool) if stages is not None else None
    for collection in by_type.values():
        forest = rasterize_features_to_mask(collection, cols, rows, coarse_bounds).astype(bool)
        if not forest.any():
            continue
        labels, count = ndimage.label(forest)
        if not count:
            continue
        large = np.bincount(labels.ravel(), minlength=count + 1) >= least
        large[0] = False
        in_large = large[labels]
        grid |= in_large
        if small is not None:
            small |= forest & ~in_large
        del labels
    if small is not None:
        small &= ~grid
        grid |= small
    if not grid.any():
        return None
    # The centre of each coarse cell, in projected metres.
    x = west + (np.arange(cols) * step + step / 2.0) * cell_x
    grass = np.asarray(STAND_GRASS_CLASSES)
    for r0 in range(0, rows, _STRIP_ROWS):
        part = grid[r0:r0 + _STRIP_ROWS]
        at_r, at_c = np.nonzero(part)
        if not at_r.size:
            continue
        y = north - ((r0 + at_r) * step + step / 2.0) * cell_y
        hit = np.isin(mosaic_classes(x[at_c], y, stages=stages), grass)
        if small is not None:
            # In a small wood only what is real, not what the mosaic deals.
            hit &= ~small[r0 + at_r, at_c] | (stages.at(x[at_c], y) > 0)
        part[at_r, at_c] = hit
    return (grid, step) if grid.any() else None


def grass_stand_ground(forests: Optional[dict], bounds, width: int, height: int, stages=None
                       ) -> Optional[np.ndarray]:
    """``grass_stand_grid`` at the masks' own size: True for each mask cell
    in a stand whose ground is grass. For tests and small maps; the mask
    step uses ``take_grass_stands``, a strip at a time."""
    found = grass_stand_grid(forests, bounds, width, height, stages)
    if found is None:
        return None
    grid, step = found
    return np.repeat(np.repeat(grid, step, axis=0), step, axis=1)[:height, :width]


def take_grass_stands(found: Optional[tuple[np.ndarray, int]], forest: np.ndarray,
                      *floors: np.ndarray) -> int:
    """Clear each of ``floors`` (the masks' forest floor rasters, changed in
    place) where ``forest`` lies in a stand with grass for ground. Returns
    the number of mask cells cleared."""
    if found is None:
        return 0
    grid, step = found
    height, width = forest.shape
    taken = 0
    for r0 in range(0, grid.shape[0], _STRIP_ROWS):
        part = grid[r0:r0 + _STRIP_ROWS]
        rows = slice(r0 * step, min((r0 + part.shape[0]) * step, height))
        if rows.start >= height or not part.any():
            continue
        hit = np.repeat(np.repeat(part, step, axis=0), step, axis=1)[: rows.stop - rows.start, :width]
        hit = hit & forest[rows].astype(bool)
        taken += int(hit.sum())
        for floor in floors:
            floor[rows] &= ~hit
    return taken
