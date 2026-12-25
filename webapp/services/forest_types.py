"""
What a forest is made of at each spot (#749, config.forest_types).

``build_types`` turns the land cover raster into a grid of forest kinds;
``ForestMix`` is one forest planted with several recipes at once: which kind
stands at a point, how thick, and with which of the merged species. The
planter asks it through ``services.forest_stands.ForestStands``, the
decoration through its ``families``; ``PineFloor`` tells the surface masks
where the needle floor lies. All read the same grid, so trees, decoration and
ground agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Optional

import numpy as np

from config.forest_decor import CONIFEROUS
from config.forest_stands import STAGE_CELL_M
from config.forest_trees import FOREST_RECIPES, ForestRecipe, TreeKind
from config.forest_types import (
    FOREST_TYPES,
    NO_TYPE,
    TYPE_FLOOR_BLEND_CELLS,
    TYPE_REACH_M,
    TYPE_SMOOTH_M,
)
from services.forest_stage_source import NMD_TYPED, CodeGrid


class TypeGrid(CodeGrid):
    """Kinds of forest on the ground (config.forest_types' codes)."""

    KINDS: ClassVar[int] = len(FOREST_TYPES) + 1


def build_types(nmd: np.ndarray, nmd_fallback: np.ndarray, box) -> TypeGrid:
    """The kind of forest at every cell of ``box``, forest or not: only the
    ground inside a forest outline is ever asked for.

    Where NMD2023 has no kind, NMD2018's: in the northern mountains it has no
    data, and on felled ground the older raster knows what stood there."""
    from scipy import ndimage

    raw = np.where(nmd > NMD_TYPED, nmd, nmd_fallback)
    raw = np.where(raw > NMD_TYPED, raw - NMD_TYPED, NO_TYPE).astype(np.uint8)
    side = max(int(round(TYPE_SMOOTH_M / STAGE_CELL_M)) | 1, 1)
    best = np.zeros(raw.shape, dtype=np.float32)
    codes = np.zeros(raw.shape, dtype=np.uint8)
    for kind in FOREST_TYPES:
        here = (raw == kind).astype(np.float32)
        # Nothing outside the raster counts; of two as common, the cell's own.
        count = ndimage.uniform_filter(here, side, mode="constant") + here * (0.5 / side ** 2)
        more = count > best + 1e-5
        codes[more] = kind
        best = np.where(more, count, best)
    del best
    bare = codes == NO_TYPE
    if bare.any() and not bare.all():
        row, col = ndimage.distance_transform_edt(bare, return_distances=False, return_indices=True)
        r, c = np.nonzero(bare)
        nr, nc = row[r, c], col[r, c]
        near = np.hypot(nr - r, nc - c) * STAGE_CELL_M <= TYPE_REACH_M
        codes[r[near], c[near]] = codes[nr[near], nc[near]]
    west, _, _, north = box
    return TypeGrid(codes=codes, west=float(west), north=float(north))


@dataclass(frozen=True)
class Family:
    """The part of a forest planted and decorated as one generator's."""

    generator: str
    recipe: ForestRecipe        # at its level (forest_stands.level_objects_per_ha)
    share: float                # of the forest's ground


class ForestMix:
    """One forest planted by the kinds of ``grid``. ``shares`` is the share
    of its ground under each code; code 0 is planted as ``generator``, the
    outline's own kind."""

    def __init__(self, grid: TypeGrid, generator: str, shares: np.ndarray, origin):
        from services.forest_stands import level_objects_per_ha

        self._grid = grid
        self._origin = origin
        self.shares = shares
        own = [generator] + [FOREST_TYPES[k].generator for k in sorted(FOREST_TYPES)]
        # A kind the forest does not hold is planted as the outline's own:
        # its species are not in the list. The outline's own always is.
        held = np.asarray(shares) > 0
        self._code = np.where(held, np.arange(grid.KINDS), NO_TYPE)
        self._genus = [()] + [FOREST_TYPES[k].genus for k in sorted(FOREST_TYPES)]
        generators = [generator]
        for g, h in zip(own, held):
            if h and g not in generators:
                generators.append(g)
        self._family = np.array([generators.index(own[k]) if held[k] else 0
                                 for k in range(grid.KINDS)])
        self.families: list[Family] = []
        species: list[TreeKind] = []
        self._rows: list[slice] = []
        for n, g in enumerate(generators):
            recipe = FOREST_RECIPES[g]
            share = float(np.asarray(shares)[self._family == n].sum())
            level = ForestRecipe(level_objects_per_ha(recipe), recipe.species)
            self.families.append(Family(g, level, share))
            total = sum(k.weight for k in recipe.species)
            self._rows.append(slice(len(species), len(species) + len(recipe.species)))
            species += [TreeKind(k.guid, k.path, 100.0 * share * k.weight / total,
                                 k.scale_min, k.scale_max) for k in recipe.species]
        self.species = tuple(species)
        base = self.families[0].recipe.objects_per_ha
        # Each code's density relative to the outline's own kind.
        self.density = np.array(
            [self.families[f].recipe.objects_per_ha / base for f in self._family])
        self.mean = float((np.asarray(shares) * self.density).sum())

    def codes(self, x, z) -> np.ndarray:
        """The kind planted at each terrain-local ``(x, z)``."""
        at = self._grid.at(np.asarray(x, dtype=np.float64) + self._origin[0],
                           np.asarray(z, dtype=np.float64) + self._origin[1])
        return self._code[at]

    def family_at(self, x, z) -> np.ndarray:
        """An index into ``families`` for each point."""
        return self._family[self.codes(x, z)]

    def weights(self, code: int) -> np.ndarray:
        """``forest_stands.class_weights`` of this kind over ``species``."""
        from services.forest_stands import class_weights

        family = int(self._family[code])
        own = class_weights(self.families[family].recipe.species, self._genus[code])
        out = np.zeros((own.shape[0], len(self.species)))
        out[:, self._rows[family]] = own
        return out


class PineFloor:
    """How much of the forest floor is needles, over the masks' rectangle:
    1 under the conifers, 0 under broadleaf and mixed wood, blended over the
    line between them. ``bounds`` as the masks', in projected metres."""

    def __init__(self, grid: TypeGrid, bounds, width: int, height: int):
        from scipy import ndimage

        west, south, east, north = (float(v) for v in bounds)
        cell_x, cell_y = (east - west) / width, (north - south) / height
        known = grid.codes != NO_TYPE
        needles = np.isin(grid.codes, [k for k, t in FOREST_TYPES.items()
                                       if t.generator == CONIFEROUS])
        weight = ndimage.gaussian_filter(known.astype(np.float32), TYPE_FLOOR_BLEND_CELLS)
        share = ndimage.gaussian_filter((needles & known).astype(np.float32),
                                        TYPE_FLOOR_BLEND_CELLS)
        self._share = np.divide(share, weight, out=np.zeros_like(share), where=weight > 1e-6)
        self._known = known
        # Where each mask cell's centre lies among the grid's cell centres.
        self._col = (west + (np.arange(width) + 0.5) * cell_x - grid.west) / grid.cell - 0.5
        self._row = (grid.north - north + (np.arange(height) + 0.5) * cell_y) / grid.cell - 0.5

    @staticmethod
    def _between(at, size):
        low = np.clip(np.floor(at).astype(np.int64), 0, size - 1)
        high = np.minimum(low + 1, size - 1)
        return low, high, np.clip(at - low, 0.0, 1.0).astype(np.float32)

    def rows(self, rows: slice, outline: np.ndarray) -> np.ndarray:
        """The share (float32) for the mask rows ``rows``; where the grid has
        no kind, ``outline`` (those rows, True under a conifer outline)."""
        n_rows, n_cols = self._share.shape
        r0, r1, fr = self._between(self._row[rows], n_rows)
        c0, c1, fc = self._between(self._col, n_cols)
        top = self._share[r0][:, c0] * (1 - fc) + self._share[r0][:, c1] * fc
        low = self._share[r1][:, c0] * (1 - fc) + self._share[r1][:, c1] * fc
        share = top * (1 - fr)[:, None] + low * fr[:, None]
        r, c = np.rint(self._row[rows]).astype(int), np.rint(self._col).astype(int)
        inside = ((r >= 0) & (r < n_rows))[:, None] & ((c >= 0) & (c < n_cols))
        known = self._known[np.clip(r, 0, n_rows - 1)][:, np.clip(c, 0, n_cols - 1)] & inside
        return np.where(known, share, outline.astype(np.float32))


def pine_floor(types: Optional[TypeGrid], bounds, width: int, height: int) -> Optional[PineFloor]:
    """``PineFloor`` for the masks, or None: no kinds, or bounds in degrees."""
    if types is None or width <= 0 or height <= 0:
        return None
    if not 0.1 <= (float(bounds[2]) - float(bounds[0])) / width <= 100.0:
        return None
    return PineFloor(types, bounds, width, height)
