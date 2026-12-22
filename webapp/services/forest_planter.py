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
    LineRecipe,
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

    def on(self, x, z) -> np.ndarray:
        """True where the terrain vertex nearest ``(x, z)`` is flagged: the
        flagged ground itself, without the cell of margin ``touches`` adds.
        False outside the terrain."""
        x = np.asarray(x, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        c = np.clip(np.rint(x / self._cell).astype(np.int64), 0, self.cols - 1)
        r = np.clip(np.rint(z / self._cell).astype(np.int64), 0, self.rows - 1)
        hit = self._grid[(self.rows - 1) - r, c]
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
    stands=None,
) -> PlantedForest:
    """Plant ``area`` (a shapely polygonal geometry, already without the
    clear ground) according to ``recipe``.

    ``density_factor`` thins every forest of a map by the same share when the
    map would otherwise exceed its object budget. No tree is planted in a
    terrain cell that touches ``keep_off``; the rest of the forest keeps
    its density.

    ``stands`` (a ``services.forest_stands.ForestStands``) plants the forest
    in stands: at its level instead of the recipe's density, denser and
    thinner by the ground, each stand with its own mix of the recipe's
    growth stages. Without it the forest is uniform at the recipe's density.
    """
    import shapely

    if area is None or area.is_empty or not recipe.species:
        return _EMPTY
    per_ha = recipe.objects_per_ha if stands is None else stands.objects_per_ha
    # With stands the candidates are drawn at the densest stand's density and
    # each is kept with its own stand's share of that.
    peak = 1.0 if stands is None else stands.peak
    wanted = int(round(per_ha * peak * density_factor * area.area / 1e4))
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

    cls = None
    if stands is not None:
        relative, cls = stands.at(x, z)
        # What the forest holds: the level times the mean of its stands'
        # densities, read off the same uniform candidates.
        wanted = int(round(per_ha * density_factor * area.area / 1e4 * float(relative.mean())))
        kept = rng.uniform(0.0, peak, x.size) < relative
        x, z, cls = x[kept], z[kept], cls[kept]
        if wanted <= 0 or x.size == 0:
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
            cls = cls[keep] if cls is not None else None
    x, z = x[:wanted], z[:wanted]
    cls = cls[:wanted] if cls is not None else None

    if keep_off is not None:
        dry = ~keep_off.touches(x, z)
        x, z = x[dry], z[dry]
        cls = cls[dry] if cls is not None else None

    return _stand(x, z, recipe.species, heights, rng, stands, cls)


def _stand(x, z, species, heights, rng, stands=None, cls=None) -> PlantedForest:
    """Give the objects at ``(x, z)`` their ground height, prefab, tilt,
    heading and scale. A point with no ground is dropped. With ``stands``
    and each point's stand class ``cls`` the prefab is picked by the class."""
    if heights is not None:
        y = heights.at(x, z)
        ok = np.isfinite(y)
        x, z, y = x[ok], z[ok], y[ok]
        cls = cls[ok] if cls is not None else None
    else:
        y = np.zeros_like(x)
    n = x.size
    if n == 0 or not species:
        return _EMPTY

    if stands is not None and cls is not None:
        kind = stands.pick_kinds(species, cls, rng)
    else:
        weights = np.array([k.weight for k in species], dtype=np.float64)
        kind = rng.choice(len(species), size=n, p=weights / weights.sum())
    lo = np.array([k.scale_min for k in species])[kind]
    hi = np.array([k.scale_max for k in species])[kind]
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


def _clear_of(x, z, blocked, keep_off: Optional[GroundMask]):
    """Keep the points that are outside ``blocked`` (a shapely geometry of
    ground that must stay clear, or None) and off ``keep_off``."""
    import shapely

    keep = np.ones(x.size, dtype=bool)
    if blocked is not None and not blocked.is_empty and x.size:
        keep &= ~shapely.intersects_xy(blocked, x, z)
    if keep_off is not None and x.size:
        keep &= ~keep_off.touches(x, z)
    return x[keep], z[keep]


def plant_line(
    line,
    recipe: LineRecipe,
    heights: Optional[TerrainHeights],
    seed: int,
    blocked=None,
    keep_off: Optional[GroundMask] = None,
) -> PlantedForest:
    """Plant a tree row or a hedge along ``line`` (a shapely LineString in
    terrain-local metres): one object every ``recipe.gap_m`` (each gap
    drawn within ``gap_jitter`` of it), set off the line sideways by up to
    ``offset_m``. Objects that fall in ``blocked`` or on ``keep_off`` are
    dropped; the rest of the row keeps its spacing."""
    if line is None or line.is_empty or not recipe.species or not line.length > 0:
        return _EMPTY
    rng = np.random.default_rng(seed)
    length = float(line.length)
    count = int(length / recipe.gap_m * (1.0 + recipe.gap_jitter)) + 2
    gaps = recipe.gap_m * rng.uniform(
        1.0 - recipe.gap_jitter, 1.0 + recipe.gap_jitter, count
    )
    along = rng.uniform(0.0, recipe.gap_m) + np.concatenate([[0.0], np.cumsum(gaps)])
    along = along[along <= length]
    if not along.size:
        along = np.array([length / 2.0])
    side = rng.uniform(-recipe.offset_m, recipe.offset_m, along.size)

    import shapely
    here = shapely.line_interpolate_point(line, along)
    ahead = shapely.line_interpolate_point(line, np.minimum(along + 0.5, length))
    behind = shapely.line_interpolate_point(line, np.maximum(along - 0.5, 0.0))
    px, pz = shapely.get_x(here), shapely.get_y(here)
    dx = shapely.get_x(ahead) - shapely.get_x(behind)
    dz = shapely.get_y(ahead) - shapely.get_y(behind)
    norm = np.hypot(dx, dz)
    norm[norm == 0] = 1.0
    x = px - dz / norm * side
    z = pz + dx / norm * side
    x, z = _clear_of(x, z, blocked, keep_off)
    return _stand(x, z, recipe.species, heights, rng)


def plant_points(
    xs,
    zs,
    species,
    heights: Optional[TerrainHeights],
    seed: int,
    blocked=None,
    keep_off: Optional[GroundMask] = None,
) -> PlantedForest:
    """One object at each mapped point (a single tree), unless the point is
    in ``blocked`` or on ``keep_off``."""
    x = np.asarray(xs, dtype=np.float64)
    z = np.asarray(zs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    x, z = _clear_of(x, z, blocked, keep_off)
    return _stand(x, z, species, heights, rng)


def patch_field(x, z, grain_m: float, seed: int) -> np.ndarray:
    """A smooth random field in [0, 1] at ``(x, z)``: one random value per
    point of a ``grain_m`` lattice, blended between them. The same seed
    gives the same field; it is defined everywhere, so two calls over
    neighbouring ground agree."""
    x = np.asarray(x, dtype=np.float64) / grain_m
    z = np.asarray(z, dtype=np.float64) / grain_m
    i0, j0 = np.floor(x).astype(np.int64), np.floor(z).astype(np.int64)
    u, v = x - i0, z - j0
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)      # smoothstep

    def value(i, j) -> np.ndarray:
        # A lattice point's value is a hash of its indices and the seed
        # (splitmix64), so it does not depend on which points are asked for.
        with np.errstate(over="ignore"):
            h = (i.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
                 ^ j.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
                 ^ np.uint64(seed & 0xFFFFFFFFFFFFFFFF))
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
        return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)

    top = value(i0, j0) * (1 - u) + value(i0 + 1, j0) * u
    bottom = value(i0, j0 + 1) * (1 - u) + value(i0 + 1, j0 + 1) * u
    return top * (1 - v) + bottom * v


@dataclass(frozen=True)
class EdgeBand:
    """What one forest's edge was planted with, and how long that edge is
    (the part of the outline that faces open ground)."""
    shrubs: PlantedForest
    edge_m: float


def plant_edge_band(
    forest,
    species,
    heights: Optional[TerrainHeights],
    seed: int,
    *,
    width_m: float,
    per_100m: float,
    grain_m: float,
    gap_share: float,
    closed=None,
    blocked=None,
    rivals=None,
    terrain=None,
    keep_off: Optional[GroundMask] = None,
) -> EdgeBand:
    """Plant the shrubs in front of ``forest`` (a shapely polygon in
    terrain-local metres, its outline the trunk line) where it meets open
    ground (#392).

    The band is the ground up to ``width_m`` outside the outline, less
    ``closed`` (other vegetation, built-up land: no band there), less
    ``blocked`` (the clear ground of roads, water, buildings, railways),
    within ``terrain``. A piece of it that no longer touches the outline
    is dropped: past a road along the edge is the road's far verge, not
    the forest's edge. Ground nearer to ``rivals`` (the other planted
    forests) than to this one is theirs.

    ``per_100m`` shrubs per 100 m of the outline that still has band in
    front of it, fewer with distance from the outline (to none at
    ``width_m``), in clumps: a smooth random field of grain ``grain_m``
    leaves ``gap_share`` of the band empty.
    """
    import shapely

    empty = EdgeBand(_EMPTY, 0.0)
    if forest is None or forest.is_empty or not species or width_m <= 0 or per_100m <= 0:
        return empty
    if not forest.is_valid:
        forest = shapely.make_valid(forest)
    if forest.geom_type not in ("Polygon", "MultiPolygon"):
        # make_valid (here or in the caller) can return a GeometryCollection:
        # a spike in the ring becomes a stray line, and a collection's
        # boundary is None. Keep the area only. A WorldCover outline was the
        # first to do it (#394 G5), and the failure lost every tree on the map.
        forest = shapely.union_all(
            [g for g in getattr(forest, "geoms", [forest]) if g.geom_type in ("Polygon", "MultiPolygon")]
        )
        if forest.is_empty:
            return empty
    band = forest.buffer(width_m).difference(forest)
    for cut in (closed, blocked):
        if cut is not None and not cut.is_empty:
            band = band.difference(cut)
    if terrain is not None:
        band = band.intersection(terrain)
    pieces = [
        g for g in getattr(band, "geoms", [band])
        if g.geom_type == "Polygon" and g.area > 0 and g.distance(forest) < 0.05
    ]
    if not pieces:
        return empty
    band = shapely.union_all(pieces)
    edge_m = float(forest.boundary.intersection(band.buffer(0.05)).length)
    wanted = per_100m / 100.0 * edge_m
    if wanted <= 0 or band.area <= 0:
        return empty

    rng = np.random.default_rng(seed)
    shapely.prepare(band)
    minx, minz, maxx, maxz = band.bounds
    box_area = max((maxx - minx) * (maxz - minz), 1e-9)
    # Candidates evenly over the band, many more than wanted; each is kept
    # with a chance that falls off with distance and is zero in the gaps.
    need = int(max(wanted * 12, band.area / 4.0)) + 64
    xs, zs, have = [], [], 0
    fill = max(band.area / box_area, 1e-4)
    for _ in range(24):
        batch = int(min(max((need - have) / fill * 1.2 + 64, 256), 4_000_000))
        cx = rng.uniform(minx, maxx, batch)
        cz = rng.uniform(minz, maxz, batch)
        inside = shapely.contains_xy(band, cx, cz)
        xs.append(cx[inside])
        zs.append(cz[inside])
        have += int(inside.sum())
        if have >= need:
            break
    x = np.concatenate(xs)[:need]
    z = np.concatenate(zs)[:need]
    if not x.size:
        return empty
    points = shapely.points(x, z)
    d = shapely.distance(forest, points)
    weight = np.clip(1.0 - d / width_m, 0.0, 1.0)
    field = patch_field(x, z, grain_m, seed)
    if 0.0 < gap_share < 1.0:
        floor = float(np.quantile(field, gap_share))
        weight *= np.clip((field - floor) / max(1.0 - floor, 1e-9), 0.0, 1.0)
    if rivals is not None and not rivals.is_empty:
        weight[shapely.distance(rivals, points) < d] = 0.0
    total = float(weight.sum())
    if total <= 0:
        return EdgeBand(_EMPTY, edge_m)
    chance = np.minimum(weight * (wanted / total), 1.0)
    keep = rng.uniform(0.0, 1.0, x.size) < chance
    x, z = x[keep], z[keep]

    if x.size > 1 and TREE_MIN_SPACING_M > 0:
        from scipy.spatial import cKDTree

        pairs = cKDTree(np.column_stack([x, z])).query_pairs(
            TREE_MIN_SPACING_M, output_type="ndarray"
        )
        if pairs.size:
            ok = np.ones(x.size, dtype=bool)
            ok[np.max(pairs, axis=1)] = False
            x, z = x[ok], z[ok]
    if keep_off is not None:
        dry = ~keep_off.touches(x, z)
        x, z = x[dry], z[dry]
    return EdgeBand(_stand(x, z, species, heights, rng), edge_m)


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


def plant_rows(
    area,
    species,
    row_gap_m: float,
    tree_gap_m: float,
    jitter_m: float,
    heights: Optional[TerrainHeights],
    seed: int,
    keep_off: Optional[GroundMask] = None,
) -> PlantedForest:
    """Plant ``area`` (an orchard, already without its clear ground) in
    rows ``row_gap_m`` apart, ``tree_gap_m`` between trees in a row, each
    tree moved by up to ``jitter_m``. The rows run along the long side of
    the area's minimum rotated rectangle, as orchards are laid out."""
    import shapely

    if area is None or area.is_empty or not species or row_gap_m <= 0 or tree_gap_m <= 0:
        return _EMPTY
    rng = np.random.default_rng(seed)
    rect = area.minimum_rotated_rectangle
    corners = np.asarray(rect.exterior.coords)[:4]
    edges = np.diff(np.vstack([corners, corners[:1]]), axis=0)
    long_edge = edges[int(np.argmax(np.hypot(edges[:, 0], edges[:, 1])))]
    angle = math.atan2(long_edge[1], long_edge[0])
    ux, uz = math.cos(angle), math.sin(angle)       # along the rows
    vx, vz = -uz, ux                               # across them
    cx, cz = area.centroid.x, area.centroid.y
    reach = math.hypot(*np.ptp(corners, axis=0)) / 2 + max(row_gap_m, tree_gap_m)
    a = np.arange(-reach, reach + 1e-9, tree_gap_m) + rng.uniform(0, tree_gap_m)
    b = np.arange(-reach, reach + 1e-9, row_gap_m) + rng.uniform(0, row_gap_m)
    aa, bb = np.meshgrid(a, b)
    x = cx + aa.ravel() * ux + bb.ravel() * vx
    z = cz + aa.ravel() * uz + bb.ravel() * vz
    if jitter_m > 0:
        x = x + rng.uniform(-jitter_m, jitter_m, x.size)
        z = z + rng.uniform(-jitter_m, jitter_m, z.size)
    inside = shapely.contains_xy(area, x, z)
    x, z = x[inside], z[inside]
    x, z = _clear_of(x, z, None, keep_off)
    return _stand(x, z, species, heights, rng)
