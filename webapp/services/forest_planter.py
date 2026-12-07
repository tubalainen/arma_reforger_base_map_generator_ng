"""
Plants a forest polygon with trees (issue #308).

Pure geometry and numpy: no file IO, no network, no clock. The project
generator hands over a polygon in terrain-local metres, the ground it must
stay clear of, a height sampler and a seed; it gets back where each tree
stands. The same inputs always give the same forest.

Three measured facts shape this module (contract §11.26 and §11.27):

* A tree written into a layer stands exactly where its ``coords`` say.
  Nothing snaps it to the ground on load, so the height written here is the
  height it gets.
* Enfusion splits each terrain cell along its north-west to south-east
  diagonal. Sampled that way, the heightmap matched the engine's own trees
  to 12 mm (95th percentile) over 14 000 of them; bilinear was 89 mm off.
* The engine's build plants trees on roads and outside the terrain. The
  clear ground is therefore cut out of the polygon before anything is
  planted, not filtered afterwards. The one exception is ground known
  only as a raster (the sea bed the heightmap carved): a tree whose
  terrain cell touches it is dropped, like a tree with no ground.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from config.forest_trees import (
    TREE_MAX_TILT_DEG,
    TREE_MIN_SPACING_M,
    ForestRecipe,
)


class TerrainHeights:
    """The ground height at any point of the terrain, as Enfusion builds it.

    ``grid`` is one value per terrain vertex, row 0 at the north edge
    (the heightmap's own layout); ``cell_m`` is the vertex spacing.
    """

    def __init__(self, grid: np.ndarray, cell_m: float):
        if grid.ndim != 2 or min(grid.shape) < 2:
            raise ValueError(f"not a vertex grid: shape {grid.shape}")
        if not cell_m > 0:
            raise ValueError(f"cell size must be positive, got {cell_m}")
        self._grid = np.asarray(grid, dtype=np.float64)
        self._cell = float(cell_m)
        self.rows, self.cols = self._grid.shape
        self.width_m = (self.cols - 1) * self._cell
        self.depth_m = (self.rows - 1) * self._cell

    def at(self, x, z) -> np.ndarray:
        """Height at local ``(x, z)``; NaN outside the terrain."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        fx, fz = x / self._cell, z / self._cell
        c0 = np.clip(np.floor(fx).astype(np.int64), 0, self.cols - 2)
        r0 = np.clip(np.floor(fz).astype(np.int64), 0, self.rows - 2)
        u, v = fx - c0, fz - r0                     # 0..1 east, 0..1 north
        north = (self.rows - 1) - r0                # z grows north, rows grow south
        sw = self._grid[north, c0]
        se = self._grid[north, c0 + 1]
        nw = self._grid[north - 1, c0]
        ne = self._grid[north - 1, c0 + 1]
        # The cell is two triangles meeting on the NW-SE diagonal.
        lower = sw + (se - sw) * u + (nw - sw) * v
        upper = ne + (nw - ne) * (1.0 - u) + (se - ne) * (1.0 - v)
        y = np.where(u + v <= 1.0, lower, upper)
        outside = (x < 0) | (z < 0) | (x > self.width_m) | (z > self.depth_m)
        return np.where(outside, np.nan, y)


class GroundMask:
    """Ground the trees keep off, known as one flag per terrain vertex.

    The layout is ``TerrainHeights``': row 0 at the north edge, ``cell_m``
    between vertices.
    """

    def __init__(self, grid: np.ndarray, cell_m: float):
        grid = np.asarray(grid)
        if grid.ndim != 2 or min(grid.shape) < 2:
            raise ValueError(f"not a vertex grid: shape {grid.shape}")
        if not cell_m > 0:
            raise ValueError(f"cell size must be positive, got {cell_m}")
        self._grid = grid.astype(bool)
        self._cell = float(cell_m)
        self.rows, self.cols = self._grid.shape
        self.width_m = (self.cols - 1) * self._cell
        self.depth_m = (self.rows - 1) * self._cell

    def touches(self, x, z) -> np.ndarray:
        """True where any corner of the terrain cell under ``(x, z)`` is
        flagged: the flagged ground and up to one cell around it. False
        outside the terrain."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        c0 = np.clip(np.floor(x / self._cell).astype(np.int64), 0, self.cols - 2)
        r0 = np.clip(np.floor(z / self._cell).astype(np.int64), 0, self.rows - 2)
        north = (self.rows - 1) - r0                # z grows north, rows grow south
        hit = (
            self._grid[north, c0] | self._grid[north, c0 + 1]
            | self._grid[north - 1, c0] | self._grid[north - 1, c0 + 1]
        )
        outside = (x < 0) | (z < 0) | (x > self.width_m) | (z > self.depth_m)
        return hit & ~outside


@dataclass(frozen=True)
class PlantedForest:
    """Where each object of one forest stands, as parallel arrays.

    ``kind`` indexes the recipe's ``species``. ``y`` is the ground height in
    terrain-local metres (NaN never appears: such points are dropped).
    """

    kind: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    pitch: np.ndarray
    yaw: np.ndarray
    roll: np.ndarray
    scale: np.ndarray

    def __len__(self) -> int:
        return int(self.x.size)


_EMPTY = PlantedForest(*(np.zeros(0, dtype=np.int64),) + (np.zeros(0),) * 7)


def forest_seed(name: str, salt: str = "") -> int:
    """A seed that depends on the forest's name and nothing else, so the
    same map is planted the same way on every run and every machine."""
    return zlib.crc32(f"{salt}|{name}".encode("utf-8"))


def plantable_area(polygon, clear_ground: Sequence = ()):
    """``polygon`` without the ground that must stay clear.

    Both are shapely geometries in terrain-local metres. Returns a (possibly
    empty) polygonal geometry.
    """
    from shapely.ops import unary_union

    if polygon is None or polygon.is_empty:
        return polygon
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    blockers = [g for g in clear_ground if g is not None and not g.is_empty]
    if not blockers:
        return polygon
    return polygon.difference(unary_union(blockers))


def plant_forest(
    area,
    recipe: ForestRecipe,
    heights: Optional[TerrainHeights],
    seed: int,
    density_factor: float = 1.0,
    keep_off: Optional[GroundMask] = None,
) -> PlantedForest:
    """Plant ``area`` (a shapely polygonal geometry, already without the
    clear ground) according to ``recipe``.

    ``density_factor`` thins every forest of a map by the same share when the
    map would otherwise exceed its object budget. No tree is planted in a
    terrain cell that touches ``keep_off``; the rest of the forest keeps
    its density.
    """
    import shapely

    if area is None or area.is_empty or not recipe.species:
        return _EMPTY
    wanted = int(round(recipe.objects_per_ha * density_factor * area.area / 1e4))
    if wanted <= 0:
        return _EMPTY

    rng = np.random.default_rng(seed)
    minx, minz, maxx, maxz = area.bounds
    box_area = max((maxx - minx) * (maxz - minz), 1e-9)
    shapely.prepare(area)

    # Candidates: uniform in the bounding box, kept where they fall inside.
    # A third more than wanted, because the spacing rule removes some.
    need = int(math.ceil(wanted * 1.35)) + 8
    xs: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    have = 0
    fill = max(area.area / box_area, 1e-4)
    for _ in range(24):
        batch = int(min(max((need - have) / fill * 1.2 + 64, 256), 4_000_000))
        cx = rng.uniform(minx, maxx, batch)
        cz = rng.uniform(minz, maxz, batch)
        inside = shapely.contains_xy(area, cx, cz)
        xs.append(cx[inside])
        zs.append(cz[inside])
        have += int(inside.sum())
        if have >= need:
            break
    x = np.concatenate(xs)[:need]
    z = np.concatenate(zs)[:need]
    if x.size == 0:
        return _EMPTY

    # Spacing: of two candidates too close together, the later one goes.
    # (A point can lose to a neighbour that itself goes; that only makes the
    # forest a little thinner, never closer.)
    if x.size > 1 and TREE_MIN_SPACING_M > 0:
        from scipy.spatial import cKDTree

        pairs = cKDTree(np.column_stack([x, z])).query_pairs(
            TREE_MIN_SPACING_M, output_type="ndarray"
        )
        if pairs.size:
            keep = np.ones(x.size, dtype=bool)
            keep[np.max(pairs, axis=1)] = False
            x, z = x[keep], z[keep]
    x, z = x[:wanted], z[:wanted]

    if keep_off is not None:
        dry = ~keep_off.touches(x, z)
        x, z = x[dry], z[dry]

    if heights is not None:
        y = heights.at(x, z)
        ok = np.isfinite(y)
        x, z, y = x[ok], z[ok], y[ok]
    else:
        y = np.zeros_like(x)
    n = x.size
    if n == 0:
        return _EMPTY

    weights = np.array([k.weight for k in recipe.species], dtype=np.float64)
    kind = rng.choice(len(recipe.species), size=n, p=weights / weights.sum())
    lo = np.array([k.scale_min for k in recipe.species])[kind]
    hi = np.array([k.scale_max for k in recipe.species])[kind]
    return PlantedForest(
        kind=kind,
        x=x,
        y=y,
        z=z,
        pitch=rng.uniform(-TREE_MAX_TILT_DEG, TREE_MAX_TILT_DEG, n),
        yaw=rng.uniform(-180.0, 180.0, n),
        roll=rng.uniform(-TREE_MAX_TILT_DEG, TREE_MAX_TILT_DEG, n),
        scale=rng.uniform(lo, hi),
    )


def render_trees(
    forest: PlantedForest,
    recipe: ForestRecipe,
    origin: tuple[float, float, float],
    entity_class: str,
    indent: str = "",
) -> list[str]:
    """The planted forest as layer text lines: the block Workbench saves
    inside a built generator, one ``$grp`` per prefab.

    ``origin`` is the generator's world position (the spline's first point)
    **as it is printed in the layer**: tree coordinates are relative to it,
    so a tree's height is only right if the same rounded number is used.
    """
    if not len(forest):
        return []
    ox, oy, oz = origin
    lines = [f"{indent}{{"]
    for index, tree_kind in enumerate(recipe.species):
        picked = np.flatnonzero(forest.kind == index)
        if not picked.size:
            continue
        ref = f'{entity_class} : "{tree_kind.reference}"'

        def body(i: int, pad: str) -> list[str]:
            return [
                f"{pad}coords {forest.x[i] - ox:.3f} {forest.y[i] - oy:.3f} {forest.z[i] - oz:.3f}",
                f"{pad}angles {forest.pitch[i]:.3f} {forest.yaw[i]:.3f} {forest.roll[i]:.3f}",
                f"{pad}scale {forest.scale[i]:.3f}",
            ]

        if picked.size == 1:
            lines.append(f"{indent} {ref} {{")
            lines.extend(body(int(picked[0]), indent + "  "))
            lines.append(f"{indent} }}")
            continue
        lines.append(f"{indent} $grp {ref} {{")
        for i in picked:
            lines.append(f"{indent}  {{")
            lines.extend(body(int(i), indent + "   "))
            lines.append(f"{indent}  }}")
        lines.append(f"{indent} }}")
    lines.append(f"{indent}}}")
    return lines
