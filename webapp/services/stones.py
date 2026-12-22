"""Scatters stones over the map by land class (issue #422).

Pure geometry and numpy, like the forest planter: the project generator hands
over the land cover as polygons in terrain-local metres, the water it knows,
the ground that must stay clear and a seed; it gets back where each stone lies.
The same inputs always give the same stones.

How:
1. A class raster over the terrain (config.stones.STONE_CLASS_CODES), painted
   in a fixed order so the more specific ground wins: the land classes
   (grass < forest < fell < rock), then the Jordbruksverket fields (block,
   then parcel), then the "no" land (cropland, ley, built-up land), then the
   shore band around the water, then Blockig mark. "No" land is never
   overwritten by the shore or Blockig mark.
2. Per class, its density times its area, thinned to the map's budget
   (Blockig mark first). Each class is a Poisson process per 256 m tile with
   its own random stream, kept where its cell has that class: a stone depends
   only on the map, its seed and the ground where it lies.
3. Stones on the clear ground (roads, buildings, landmarks, railways, water
   outside the shore band) or too close to another stone are dropped.
"""

from __future__ import annotations

import logging
import math
import zlib
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from config.stones import (
    STONE_CLASS_CODES,
    STONE_CLEARANCE_M,
    STONE_CLUSTER_LEAN_DEG,
    STONE_GROUND_FOLLOW_PREFABS,
    STONE_GROUND_NORMAL_MIN_M,
    STONE_MAX_OBJECTS,
    STONE_MIN_SPACING_M,
    STONE_PREFABS,
    STONE_RASTER_MAX_CELLS,
    STONE_SHORE_LAND_M,
    STONE_SHORE_WATER_M,
    STONE_UPRIGHT_TILT_DEG,
    StoneRecipe,
)

logger = logging.getLogger(__name__)

_TILE_M = 256.0
_NONE = STONE_CLASS_CODES["none"]
_OPEN = STONE_CLASS_CODES["open"]
_SHORE = STONE_CLASS_CODES["shore"]
_BLOCKIG = STONE_CLASS_CODES["blockig"]


@dataclass(frozen=True)
class ClassRaster:
    """One class code per cell. Row 0 is the north edge (z = depth)."""
    codes: np.ndarray      # uint8, (rows, cols)
    cell_m: float
    width_m: float
    depth_m: float

    def cell_area_m2(self) -> float:
        return self.cell_m * self.cell_m

    def counts(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for r0 in range(0, self.codes.shape[0], 4096):
            hist = np.bincount(self.codes[r0:r0 + 4096].ravel(), minlength=256)
            for code in np.flatnonzero(hist):
                out[int(code)] = out.get(int(code), 0) + int(hist[code])
        return out


@dataclass(frozen=True)
class Stones:
    """Where each stone lies, as parallel arrays. ``prefab`` holds keys of
    STONE_PREFABS, ``cls`` the class code it was scattered for. ``y`` is the
    height above the terrain (0: on the ground)."""
    prefab: np.ndarray
    cls: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    pitch: np.ndarray
    yaw: np.ndarray
    roll: np.ndarray
    scale: np.ndarray

    def __len__(self) -> int:
        return int(self.x.size)

    def take(self, keep: np.ndarray) -> "Stones":
        return Stones(*(getattr(self, f)[keep] for f in _FIELDS))

    def radius(self) -> np.ndarray:
        """Each stone's reach on the ground at its scale (metres)."""
        r = np.array([STONE_PREFABS[p].radius_m for p in self.prefab], dtype=np.float64)
        return r * self.scale


_FIELDS = ("prefab", "cls", "x", "y", "z", "pitch", "yaw", "roll", "scale")


def empty_stones() -> Stones:
    return Stones(
        np.zeros(0, dtype=object), np.zeros(0, dtype=np.uint8),
        *(np.zeros(0) for _ in range(7)),
    )


def raster_cell(width_m: float, depth_m: float, terrain_cell_m: float) -> float:
    """The class raster's cell: the terrain's, or coarser on a wide terrain."""
    longest = max(width_m, depth_m) / terrain_cell_m
    factor = max(1, math.ceil(longest / STONE_RASTER_MAX_CELLS))
    return terrain_cell_m * factor


def _transform(cell_m: float, depth_m: float):
    from rasterio.transform import Affine
    # Column 0 at x = 0, row 0 at z = depth (north), z grows north.
    return Affine(cell_m, 0.0, 0.0, 0.0, -cell_m, depth_m)


def _paint(codes: np.ndarray, shapes: Iterable, value: int, cell_m: float, depth_m: float,
           keep: Optional[np.ndarray] = None) -> None:
    """Set ``value`` on every cell whose centre is inside one of ``shapes``,
    except where ``keep`` (a bool array) is True."""
    from rasterio.features import rasterize

    geoms = [g for g in shapes if g is not None and not g.is_empty]
    if not geoms:
        return
    mask = rasterize(
        ((g, 1) for g in geoms), out_shape=codes.shape, transform=_transform(cell_m, depth_m),
        fill=0, dtype="uint8",
    ).astype(bool)
    if keep is not None:
        mask &= ~keep
    codes[mask] = value


def build_class_raster(
    width_m: float,
    depth_m: float,
    cell_m: float,
    land: dict[str, Sequence],
    no_land: Sequence = (),
    water: Optional[np.ndarray] = None,
    water_shapes: Sequence = (),
    blockig: Sequence = (),
    paint_order: Sequence[str] = (),
) -> ClassRaster:
    """The class raster.

    ``land``: class name -> polygons (terrain-local metres), painted in
    ``paint_order``, later over earlier; ``"none"`` among them paints "no"
    ground at its place in the order. ``no_land``: polygons painted "none"
    last of the land (cropland, ley, built-up land). ``water``: a bool array
    of the raster's shape (sea and lake beds), with ``water_shapes`` painted
    into it too. ``blockig``: Blockig mark polygons.
    """
    rows = max(1, int(math.ceil(depth_m / cell_m)))
    cols = max(1, int(math.ceil(width_m / cell_m)))
    codes = np.full((rows, cols), _OPEN, dtype=np.uint8)
    for name in paint_order:
        _paint(codes, land.get(name) or (), STONE_CLASS_CODES[name], cell_m, depth_m)
    _paint(codes, no_land, _NONE, cell_m, depth_m)
    # Jordbruksverket's fields decide over Marktäcke and OSM: the blocks,
    # then the parcels over them (config.jordbruksverket.FIELD_LEVELS).
    fields = land.get("fields") or ()
    for level in (0, 1):
        for name in ("grass", "none"):
            _paint(codes, [g for lv, cls, g in fields if lv == level and cls == name],
                   STONE_CLASS_CODES[name], cell_m, depth_m)
    no = codes == _NONE

    wet = np.zeros_like(no) if water is None else np.asarray(water, dtype=bool).copy()
    if wet.shape != codes.shape:
        raise ValueError(f"water mask {wet.shape} is not the raster's {codes.shape}")
    if water_shapes:
        tmp = np.zeros(codes.shape, dtype=np.uint8)
        _paint(tmp, water_shapes, 1, cell_m, depth_m)
        wet |= tmp.astype(bool)
    if wet.any():
        from scipy import ndimage

        up = max(1, int(round(STONE_SHORE_LAND_M / cell_m)))
        out = max(1, int(round(STONE_SHORE_WATER_M / cell_m)))
        land_band = ndimage.binary_dilation(wet, iterations=up) & ~wet
        water_band = wet & ndimage.binary_dilation(~wet, iterations=out)
        # The water itself has no stones; the band at its edge does.
        codes[wet & ~no] = _OPEN
        codes[(land_band | water_band) & ~no] = _SHORE
        no |= wet & ~water_band
    if blockig:
        _paint(codes, blockig, _BLOCKIG, cell_m, depth_m, keep=no)
    return ClassRaster(codes, float(cell_m), float(width_m), float(depth_m))


def resample_vertex_mask(mask: np.ndarray, cell_m: float, terrain_cell_m: float,
                         shape: tuple[int, int]) -> np.ndarray:
    """A terrain vertex mask (rows = vertices, row 0 north) at the class
    raster's cells: a cell is set when any vertex in it is."""
    mask = np.asarray(mask, dtype=bool)
    step = max(1, int(round(cell_m / terrain_cell_m)))
    faces = mask[:-1, :-1] | mask[1:, :-1] | mask[:-1, 1:] | mask[1:, 1:]
    rows, cols = shape
    out = np.zeros(shape, dtype=bool)
    if step == 1:
        r, c = min(rows, faces.shape[0]), min(cols, faces.shape[1])
        out[:r, :c] = faces[:r, :c]
        return out
    r_full, c_full = faces.shape[0] // step * step, faces.shape[1] // step * step
    blocks = faces[:r_full, :c_full].reshape(r_full // step, step, c_full // step, step).any(axis=(1, 3))
    r, c = min(rows, blocks.shape[0]), min(cols, blocks.shape[1])
    out[:r, :c] = blocks[:r, :c]
    return out


def budget(raster: ClassRaster, recipes: dict[int, StoneRecipe],
           max_objects: int = STONE_MAX_OBJECTS) -> tuple[dict[int, float], dict[int, float]]:
    """``(wanted, factor)`` per class code: the stones its area asks for, and
    the share kept so the map stays within ``max_objects``. Blockig mark is
    thinned first, then every class by one factor."""
    counts = raster.counts()
    area_ha = raster.cell_area_m2() / 1e4
    wanted = {
        code: recipe.per_ha * counts.get(code, 0) * area_ha
        for code, recipe in recipes.items()
    }
    factor = {code: 1.0 for code in recipes}
    total = sum(wanted.values())
    if total <= max_objects:
        return wanted, factor
    block = wanted.get(_BLOCKIG, 0.0)
    rest = total - block
    if rest < max_objects and block > 0:
        factor[_BLOCKIG] = (max_objects - rest) / block
    else:
        for code in factor:
            factor[code] = 0.0 if code == _BLOCKIG else max_objects / max(rest, 1e-9)
    return wanted, factor


def _tile_rng(seed: int, code: int, ti: int, tj: int) -> np.random.Generator:
    return np.random.default_rng([seed & 0xFFFFFFFF, code, ti, tj])


def scatter(
    raster: ClassRaster,
    recipes: dict[int, StoneRecipe],
    seed: int,
    factor: Optional[dict[int, float]] = None,
    inset_m: float = 1.0,
) -> Stones:
    """Stones over the raster's classes, ``recipes[code].per_ha`` per hectare
    of each, times ``factor[code]``.

    Local by construction: each class has its own Poisson process per
    ``_TILE_M`` tile, drawn from the tile's own random stream over the whole
    tile, and a point is kept where its cell has that class. A change of class
    in one place adds or removes stones there and nowhere else (a stone never
    moves because ground far away changed), and the share kept is a separate
    draw, so thinning keeps a subset of the same stones."""
    codes = raster.codes
    rows, cols = codes.shape
    cell = raster.cell_m
    tile_cells = max(1, int(round(_TILE_M / cell)))
    tile_m = tile_cells * cell
    tile_ha = tile_m * tile_m / 1e4
    parts: dict[str, list] = {f: [] for f in _FIELDS}
    for code, recipe in recipes.items():
        if recipe.per_ha <= 0 or not recipe.kinds:
            continue
        share = 1.0 if factor is None else float(factor.get(code, 1.0))
        if share <= 0:
            continue
        weights = np.array([k.weight for k in recipe.kinds], dtype=np.float64)
        weights /= weights.sum()
        lo_k = np.array([k.scale_min for k in recipe.kinds])
        hi_k = np.array([k.scale_max for k in recipe.kinds])
        names_k = np.array([k.prefab for k in recipe.kinds], dtype=object)
        upright_k = np.array([STONE_PREFABS[k.prefab].upright for k in recipe.kinds], dtype=bool)
        present = codes == code
        for tj, r0 in enumerate(range(0, rows, tile_cells)):
            band = present[r0:r0 + tile_cells]
            if not band.any():
                continue
            for ti, c0 in enumerate(range(0, cols, tile_cells)):
                if not band[:, c0:c0 + tile_cells].any():
                    continue
                rng = _tile_rng(seed, code, ti, tj)
                n = int(rng.poisson(recipe.per_ha * tile_ha))
                if n <= 0:
                    continue
                # Every draw is made for all n points, kept or not, so the
                # stream does not depend on the classes.
                x = (c0 + rng.uniform(0.0, tile_cells, n)) * cell
                z = raster.depth_m - (r0 + rng.uniform(0.0, tile_cells, n)) * cell
                keep_u = rng.uniform(0.0, 1.0, n)
                kind = rng.choice(len(recipe.kinds), size=n, p=weights)
                scale = rng.uniform(lo_k[kind], hi_k[kind])
                yaw = rng.uniform(-180.0, 180.0, n)
                free_pitch = rng.uniform(-90.0, 90.0, n)
                free_roll = rng.uniform(-180.0, 180.0, n)
                lean_p = rng.uniform(-STONE_UPRIGHT_TILT_DEG, STONE_UPRIGHT_TILT_DEG, n)
                lean_r = rng.uniform(-STONE_UPRIGHT_TILT_DEG, STONE_UPRIGHT_TILT_DEG, n)
                r = ((raster.depth_m - z) / cell).astype(np.int64)
                c = (x / cell).astype(np.int64)
                ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols) & (keep_u < share)
                ok[ok] = codes[r[ok], c[ok]] == code
                if not ok.any():
                    continue
                k = kind[ok]
                upright = upright_k[k]
                parts["prefab"].append(names_k[k])
                parts["cls"].append(np.full(int(ok.sum()), code, dtype=np.uint8))
                parts["x"].append(x[ok])
                parts["y"].append(np.zeros(int(ok.sum())))
                parts["z"].append(z[ok])
                parts["pitch"].append(np.where(upright, lean_p[ok], free_pitch[ok]))
                parts["yaw"].append(yaw[ok])
                parts["roll"].append(np.where(upright, lean_r[ok], free_roll[ok]))
                parts["scale"].append(scale[ok])
    if not parts["x"]:
        return empty_stones()
    stones = Stones(*(np.concatenate(parts[f]) for f in _FIELDS))
    inside = (
        (stones.x >= inset_m) & (stones.z >= inset_m)
        & (stones.x <= raster.width_m - inset_m) & (stones.z <= raster.depth_m - inset_m)
    )
    return stones.take(inside)


def follow_ground(stones: Stones, heights) -> Stones:
    """The clusters (STONE_GROUND_FOLLOW_PREFABS) turned to lie along the
    ground (#529); every other stone as it was. ``heights`` is a
    forest_planter.TerrainHeights.

    A cluster's up axis becomes the terrain normal over its own reach on the
    ground; its compass bearing is kept, and the lean it was drawn with
    (within STONE_UPRIGHT_TILT_DEG) is scaled down to STONE_CLUSTER_LEAN_DEG
    and applied in the ground's frame. Nothing is drawn, so the positions and the random stream
    are those of the scatter. Off the terrain the cluster keeps the scaled
    lean about the level. (A pitched forward axis moves the written yaw a
    little; the bearing is kept before the lean.)

    Angles follow forest_decor.axes_to_angles (measured in Workbench): yaw
    about Y, then pitch about the turned X (positive lifts +Z), then roll
    about the turned Z (positive dips +X).
    """
    follow = np.isin(stones.prefab, list(STONE_GROUND_FOLLOW_PREFABS))
    if not follow.any():
        return stones
    i = np.flatnonzero(follow)
    x, z = stones.x[i], stones.z[i]
    d = np.maximum(stones.radius()[i], STONE_GROUND_NORMAL_MIN_M)
    gx = (heights.at(x + d, z) - heights.at(x - d, z)) / (2.0 * d)
    gz = (heights.at(x, z + d) - heights.at(x, z - d)) / (2.0 * d)
    level = ~(np.isfinite(gx) & np.isfinite(gz))
    gx = np.where(level, 0.0, gx)
    gz = np.where(level, 0.0, gz)
    up = np.stack([-gx, np.ones_like(gx), -gz], axis=1)
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    # The ground's own frame, keeping the compass bearing of local +Z.
    yaw = np.radians(stones.yaw[i])
    sy, cy = np.sin(yaw), np.cos(yaw)
    fwd = np.stack([sy, -(up[:, 0] * sy + up[:, 2] * cy) / up[:, 1], cy], axis=1)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    right = np.cross(up, fwd)
    # Then the drawn lean, scaled down, in that frame: pitch about its X
    # (lifts +Z), roll about the turned Z (dips +X).
    shrink = STONE_CLUSTER_LEAN_DEG / STONE_UPRIGHT_TILT_DEG
    lp = np.radians(stones.pitch[i] * shrink)[:, None]
    lr = np.radians(stones.roll[i] * shrink)[:, None]
    fwd1 = np.cos(lp) * fwd + np.sin(lp) * up
    up1 = np.cos(lp) * up - np.sin(lp) * fwd
    right1 = np.cos(lr) * right - np.sin(lr) * up1
    up2 = np.cos(lr) * up1 + np.sin(lr) * right
    pitch = stones.pitch.copy()
    roll = stones.roll.copy()
    new_yaw = stones.yaw.copy()
    pitch[i] = np.degrees(np.arcsin(np.clip(fwd1[:, 1], -1.0, 1.0)))
    new_yaw[i] = np.degrees(np.arctan2(fwd1[:, 0], fwd1[:, 2]))
    roll[i] = np.degrees(np.arctan2(-right1[:, 1], up2[:, 1]))
    return Stones(stones.prefab, stones.cls, stones.x, stones.y, stones.z,
                  pitch, new_yaw, roll, stones.scale)


def drop_on_clear_ground(stones: Stones, clear: Sequence, water_ids: set,
                         keep_off=None, group_ids: frozenset = frozenset(),
                         bank_keep_off=None) -> tuple[Stones, int]:
    """The stones that reach none of ``clear`` (shapely geometries, local
    metres) and are not on ``keep_off`` (a forest_planter.GroundMask of the
    water beds). Shore stones ignore the water: ``water_ids`` are the ids of
    the clear-ground shapes that are water, and the bed mask. Returns the
    stones kept and how many were dropped. Rock-group stones ignore the
    shapes in ``group_ids`` (the footprints of the OSM boulders they lie
    round). Stones on ditch banks (#544) lie on a ditch's cut, which
    ``keep_off`` holds: they keep off ``bank_keep_off`` instead (the water
    beds alone)."""
    import shapely
    from shapely.strtree import STRtree

    n = len(stones)
    if not n:
        return stones, 0
    keep = np.ones(n, dtype=bool)
    shore = stones.cls == _SHORE
    group = stones.cls == STONE_CLASS_CODES["group"]
    reach = stones.radius() + STONE_CLEARANCE_M
    points = shapely.points(stones.x, stones.z)
    live = [g for g in clear if g is not None and not g.is_empty]
    for subset, shapes in (
        (~shore & ~group, live),
        (shore, [g for g in live if id(g) not in water_ids]),
        (group, [g for g in live if id(g) not in group_ids]),
    ):
        idx = np.flatnonzero(subset)
        if not idx.size or not shapes:
            continue
        tree = STRtree(shapes)
        hit_pts, _ = tree.query(points[idx], predicate="dwithin", distance=reach[idx])
        keep[idx[np.unique(hit_pts)]] = False
    bank = stones.cls == STONE_CLASS_CODES["ditch_bank"]
    if keep_off is not None:
        dry = ~keep_off.touches(stones.x, stones.z)
        keep &= dry | shore | bank
    if bank_keep_off is not None and bank.any():
        keep &= ~(bank & bank_keep_off.touches(stones.x, stones.z))
    return stones.take(keep), int(n - keep.sum())


def space_out(stones: Stones, min_spacing_m: float = STONE_MIN_SPACING_M) -> Stones:
    """Of two stones closer than ``min_spacing_m``, the later one goes."""
    if len(stones) < 2 or min_spacing_m <= 0:
        return stones
    from scipy.spatial import cKDTree

    pairs = cKDTree(np.column_stack([stones.x, stones.z])).query_pairs(
        min_spacing_m, output_type="ndarray",
    )
    if not pairs.size:
        return stones
    keep = np.ones(len(stones), dtype=bool)
    keep[np.max(pairs, axis=1)] = False
    return stones.take(keep)


def drop_rings_outside(geometry, bounds, margin_m: float = 1.0):
    """``geometry`` (a Polygon or MultiPolygon, any validity) less the parts
    and holes whose bounding boxes miss ``bounds`` (minx, miny, maxx, maxy)
    grown by ``margin_m``: the same ground inside ``bounds``, for a fraction
    of the vertices. Other geometry types come back as they are; None when
    no part is left. Only bounding boxes are read, so it is linear in the
    vertices and never validates anything."""
    import shapely
    from shapely.geometry import MultiPolygon, Polygon

    if geometry.geom_type not in ("Polygon", "MultiPolygon"):
        return geometry
    minx, miny, maxx, maxy = bounds
    minx, miny, maxx, maxy = minx - margin_m, miny - margin_m, maxx + margin_m, maxy + margin_m

    def touches(rings) -> np.ndarray:
        b = shapely.bounds(rings).reshape(-1, 4)
        return (b[:, 0] <= maxx) & (b[:, 2] >= minx) & (b[:, 1] <= maxy) & (b[:, 3] >= miny)

    changed = False
    parts = []
    for part in getattr(geometry, "geoms", [geometry]):
        if not touches(np.array([part.exterior], dtype=object))[0]:
            changed = True
            continue
        holes = np.array(list(part.interiors), dtype=object)
        if holes.size:
            keep = touches(holes)
            if not keep.all():
                changed = True
                part = Polygon(part.exterior, list(holes[keep]))
        parts.append(part)
    if not changed:
        return geometry
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def local_geometry_fn(transformer, width_m: float, depth_m: float, pad_m: float = 50.0):
    """A function: lon/lat shapely geometry -> terrain-local polygons, cut to
    the terrain (plus ``pad_m``), valid; None when nothing is left."""
    import shapely
    from shapely.geometry import box

    frame = box(-pad_m, -pad_m, width_m + pad_m, depth_m + pad_m)

    arrays = getattr(transformer, "wgs84_to_local_arrays", None)

    def project(xy: np.ndarray) -> np.ndarray:
        if arrays is not None:
            x, z = arrays(xy[:, 0], xy[:, 1])
            return np.column_stack([x, z])
        # Any transformer has transform_points (lon/lat dicts -> x/z dicts).
        pts = transformer.transform_points(
            [{"x": float(lon), "y": float(lat)} for lon, lat in xy]
        )
        return np.array([[p["x"], p["z"]] for p in pts], dtype=float).reshape(-1, 2)

    def convert(geometry):
        if geometry is None or geometry.is_empty:
            return None
        local = shapely.transform(geometry, project)
        if not local.intersects(frame):
            return None
        # A lake as big as Vänern (1.2 M vertices, 12 763 islands) took 19 s
        # to validate in one C call, holding the GIL and stalling /status
        # (#422 follow-up; #408 is the same trap in the water code). The
        # islands and parts wholly outside the frame cannot change what is
        # left inside it, so they go before anything is validated or cut.
        local = drop_rings_outside(local, frame.bounds)
        if local is None:
            return None
        if not shapely.is_valid(local):
            local = shapely.make_valid(local)
        local = local.intersection(frame)
        polys = [g for g in getattr(local, "geoms", [local])
                 if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not polys:
            return None
        return polys[0] if len(polys) == 1 else shapely.union_all(polys)

    return convert


def _field_class(props: dict) -> str:
    """A Jordbruksverket field feature's stone class (owner 2026-12-13)."""
    from config.stones import STONE_FIELD_GROUPS_GRASS, STONE_FIELD_LAND_TYPES_GRASS

    t = props.get("type") or ""
    if not t.endswith("_grass"):
        return "none"                                  # crop, row_crop
    if props.get("crop_group") is not None:
        return "grass" if props["crop_group"] in STONE_FIELD_GROUPS_GRASS else "none"
    return "grass" if props.get("land_type") in STONE_FIELD_LAND_TYPES_GRASS else "none"


def collect_land(
    to_local,
    forest_features: Optional[dict] = None,
    land_use_features: Optional[dict] = None,
    field_features: Optional[dict] = None,
    water_features: Optional[dict] = None,
) -> tuple[dict[str, list], list, list, dict[str, int]]:
    """``(land, no_land, water_shapes, unknown)``: the polygons of each stone
    class in terrain metres, the "no" ground (cropland, ley, built-up land,
    painted over the classes), the standing water and sea, and the land-cover
    types met that config.stones does not know (counted, left out)."""
    from shapely.geometry import shape

    from config.forests import forest_type_from_osm
    from config.stones import STONE_LAND_CLASS
    from services.heightmap_generator import STANDING_WATER_TAGS
    from services.utils.rasterize import feature_matches_tags

    land: dict[str, list] = {}
    no_land: list = []
    water: list = []
    unknown: dict[str, int] = {}

    def polygons(collection):
        for feature in (collection or {}).get("features", []) or []:
            geometry = feature.get("geometry") or {}
            if geometry.get("type") not in ("Polygon", "MultiPolygon"):
                continue
            try:
                local = to_local(shape(geometry))
            except Exception:  # noqa: BLE001 - one bad outline must not cost the stones
                logger.warning("Could not read an outline for the stones", exc_info=True)
                continue
            if local is not None:
                yield feature.get("properties") or {}, feature, local

    for collection, default in ((forest_features, "forest"), (land_use_features, "")):
        for props, _, local in polygons(collection):
            # A polygon in the forest collection is a forest unless it says
            # otherwise (scrub, heath).
            t = props.get("type") or default
            cls = STONE_LAND_CLASS.get(t)
            if cls is None:
                unknown[t] = unknown.get(t, 0) + 1
                continue
            if cls == "forest":
                ft = forest_type_from_osm(props)
                cls = "fell" if ft in ("scrub", "heath") else f"forest_{ft}"
            if cls == "field":
                cls = _field_class(props)
            if cls == "none":
                no_land.append(local)
            elif cls != "open":
                land.setdefault(cls, []).append(local)

    # Fields: a block, then a parcel over it (FIELD_LEVELS: parcel decides).
    fields: list = []
    for props, _, local in polygons(field_features):
        level = 1 if "_parcel_" in (props.get("type") or "") else 0
        fields.append((level, _field_class(props), local))
    land["fields"] = fields

    for props, feature, local in polygons(water_features):
        if props.get("water_type") == "coastline" or feature_matches_tags(feature, STANDING_WATER_TAGS):
            water.append(local)
    return land, no_land, water, unknown


def stone_seed(map_name: str) -> int:
    return zlib.crc32(f"stones|{map_name}".encode("utf-8"))


def render_stones(stones: Stones, class_names: dict[int, str]) -> list[str]:
    """One top-level entity per stone, in the form landmarks.layer writes a
    boulder: ``coords`` Y is the height above the terrain (RELATIVE_Y), so 0
    lies it on the ground."""
    out: list[str] = []
    if not len(stones):
        return out
    order = np.lexsort((stones.x, stones.z, stones.cls))
    for i in order:
        p = STONE_PREFABS[stones.prefab[i]]
        out.append(
            f'{p.cls} : "{p.reference}" {{\n'
            f" coords {stones.x[i]:.3f} {stones.y[i]:.3f} {stones.z[i]:.3f}\n"
            f" angles {stones.pitch[i]:.2f} {stones.yaw[i]:.2f} {stones.roll[i]:.2f}\n"
            f" scale {stones.scale[i]:.3f}\n"
            "}"
        )
    return out


def large_stones(stones: Stones, min_radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """``(xz, radius)`` of the stones a tree keeps off."""
    r = stones.radius()
    big = r >= min_radius_m
    return np.column_stack([stones.x[big], stones.z[big]]), r[big]


def stone_index(xz: np.ndarray):
    """A KD-tree of the stone centres ``xz`` for ``trees_clear_of_stones``,
    or None when there are no stones. Build it once per set of stones."""
    if not len(xz):
        return None
    from scipy.spatial import cKDTree

    return cKDTree(xz)


def _stones_in_reach(x: np.ndarray, z: np.ndarray, xz: np.ndarray, reach: float,
                     index) -> np.ndarray:
    """Rows of ``xz`` that lie within ``reach`` of the trees' bounding box,
    in ascending order. A stone outside it cannot touch any of the trees."""
    slack = 1e-6
    lo_x, hi_x = float(x.min()), float(x.max())
    lo_z, hi_z = float(z.min()), float(z.max())
    centre = [(lo_x + hi_x) / 2.0, (lo_z + hi_z) / 2.0]
    around = np.hypot(hi_x - lo_x, hi_z - lo_z) / 2.0 + reach + slack
    rows = np.asarray(index.query_ball_point(centre, around), dtype=np.intp)
    if not rows.size:
        return rows
    sx, sz = xz[rows, 0], xz[rows, 1]
    inside = ((sx >= lo_x - reach - slack) & (sx <= hi_x + reach + slack)
              & (sz >= lo_z - reach - slack) & (sz <= hi_z + reach + slack))
    return np.sort(rows[inside])


def trees_clear_of_stones(x: np.ndarray, z: np.ndarray, xz: np.ndarray, radius: np.ndarray,
                          margin_m: float, index=None) -> np.ndarray:
    """True for each tree at ``(x, z)`` that stands outside every large
    stone's radius plus ``margin_m``.

    ``index`` is ``stone_index(xz)``. With it only the stones near these trees
    are looked at: one garden's trees were checked against every large stone
    on the map, once per garden, yard and forest, which grew with the square
    of the map (140 s of an 8 km export). The answer is the same either way.
    """
    if not xz.size or not x.size:
        return np.ones(x.size, dtype=bool)
    from scipy.spatial import cKDTree

    reach = radius + margin_m
    if index is not None:
        rows = _stones_in_reach(x, z, xz, float(np.max(reach)), index)
        if not rows.size:
            return np.ones(x.size, dtype=bool)
        xz, reach = xz[rows], reach[rows]
    trees = cKDTree(np.column_stack([x, z]))
    ok = np.ones(x.size, dtype=bool)
    for near in trees.query_ball_point(xz, reach):
        if near:
            ok[near] = False
    return ok


# --- Rock groups (forest decoration phase 3) ---------------------------------

_GROUP = STONE_CLASS_CODES["group"]
# Random streams of the rule zones, apart from every class code's.
_STREAM_RULE_GROUPS = 1002
# Rule-group labels (rule_group_rates): where a centre fell, for the counts.
GROUP_NEAR, GROUP_BAND, GROUP_OUTER, GROUP_FAR = 0, 1, 2, 3


def concat_stones(*parts: Stones) -> Stones:
    """The stones of ``parts``, in order."""
    parts = tuple(p for p in parts if p is not None and len(p))
    if not parts:
        return empty_stones()
    if len(parts) == 1:
        return parts[0]
    return Stones(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))


def slope_cells(elevation: np.ndarray, terrain_cell_m: float, shape: tuple[int, int],
                raster_cell_m: float, smooth_m: float, sample_m: float = 0.0) -> np.ndarray:
    """Slope in degrees per class-raster cell (row 0 north), measured as the
    rock-group study measured it: the terrain's vertex grid (row 0 north)
    sampled every ``sample_m`` (0: every vertex), smoothed by a gaussian of
    ``smooth_m`` (so a ditch wall or a road cut is not a slope), central
    differences; a cell takes the slope at its centre (bilinear)."""
    from scipy import ndimage

    grid = np.asarray(elevation, dtype=np.float64)
    finite = np.isfinite(grid)
    if not finite.any():
        return np.zeros(shape)
    if not finite.all():
        grid = np.where(finite, grid, np.nanmean(grid))
    k = max(1, int(round(sample_m / terrain_cell_m))) if sample_m > 0 else 1
    grid = grid[::k, ::k]
    step_m = terrain_cell_m * k
    sigma = max(0.0, smooth_m / step_m)
    if sigma > 0:
        grid = ndimage.gaussian_filter(grid, sigma, mode="nearest")
    if min(grid.shape) < 2:
        return np.zeros(shape)
    gz, gx = np.gradient(grid, step_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    rows, cols = shape
    r = np.clip((np.arange(rows) + 0.5) * raster_cell_m / step_m, 0, slope.shape[0] - 1)
    c = np.clip((np.arange(cols) + 0.5) * raster_cell_m / step_m, 0, slope.shape[1] - 1)
    # A cell's slope is read at its own centre, whatever is asked beside it:
    # strips of rows give the whole raster's answer, side by side (scipy
    # lets go of the GIL), without two whole-map rasters of coordinates.
    from services.utils.tiles import for_row_strips, strip_rows

    out = np.empty((rows, cols), dtype=np.float64)

    def strip(r0: int, r1: int) -> None:
        rr, cc = np.meshgrid(r[r0:r1], c, indexing="ij")
        out[r0:r1] = ndimage.map_coordinates(slope, [rr, cc], order=1, mode="nearest")

    for_row_strips(rows, strip_rows(cols, 24), strip)
    return out


def rule_group_rates(raster: ClassRaster, slope_deg: Optional[np.ndarray]
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(boulders per ha, label, exposed rock)`` per cell, as Arland places
    its boulders (config.stones, rock groups): by the distance from exposed
    rock (mapped bare rock and scree, Blockig mark, else ground at least
    ROCK_GROUP_OUTCROP_DEG steep), the near band by slope; only on the
    natural land classes and in Blockig mark."""
    from scipy import ndimage

    from config.stones import (
        ROCK_GROUP_BAND_BOULDERS_PER_HA, ROCK_GROUP_DISTANCE_BANDS_M,
        ROCK_GROUP_FAR_BOULDERS_PER_HA, ROCK_GROUP_LAND_CLASSES,
        ROCK_GROUP_NEAR_BOULDERS_PER_HA, ROCK_GROUP_NEAR_SLOPE_DEG, ROCK_GROUP_OUTCROP_DEG,
    )

    codes = raster.codes
    land = np.isin(codes, [STONE_CLASS_CODES[c] for c in ROCK_GROUP_LAND_CLASSES] + [_BLOCKIG])
    outcrop = (codes == STONE_CLASS_CODES["rock"]) | (codes == _BLOCKIG)
    if slope_deg is not None:
        outcrop |= land & (slope_deg >= ROCK_GROUP_OUTCROP_DEG)
    rate = np.zeros(codes.shape, dtype=np.float32)
    label = np.full(codes.shape, GROUP_FAR, dtype=np.uint8)
    if not land.any():
        return rate, label, outcrop
    near, band, outer = ROCK_GROUP_DISTANCE_BANDS_M
    if outcrop.any():
        # Only "nearer than" is asked, up to the widest band: the distance
        # within that reach, tile by tile on threads, is the whole-map
        # transform's to the bit, and beyond it is beyond every band. The
        # whole-map transform was one thread and several whole-map float64
        # rasters of its own (10 s of a 16 km export).
        from services.utils.tiles import edt_within

        dist = edt_within(outcrop, max(near, band, outer) / raster.cell_m + 1.0,
                          scale=raster.cell_m, dtype=np.float64, invert=True)
    else:
        dist = np.full(codes.shape, np.inf, dtype=np.float32)
    rate[:] = ROCK_GROUP_FAR_BOULDERS_PER_HA
    m = dist < outer
    rate[m] = ROCK_GROUP_BAND_BOULDERS_PER_HA[1]
    label[m] = GROUP_OUTER
    m = dist < band
    rate[m] = ROCK_GROUP_BAND_BOULDERS_PER_HA[0]
    label[m] = GROUP_BAND
    m = dist < near
    label[m] = GROUP_NEAR
    slope = slope_deg if slope_deg is not None else np.zeros(codes.shape)
    which = np.searchsorted(np.asarray(ROCK_GROUP_NEAR_SLOPE_DEG), slope, side="right") - 1
    near_rate = np.asarray(ROCK_GROUP_NEAR_BOULDERS_PER_HA, dtype=np.float32)[
        np.clip(which, 0, len(ROCK_GROUP_NEAR_BOULDERS_PER_HA) - 1)]
    rate[m] = near_rate[m]
    rate[~land] = 0.0
    return rate, label, outcrop


def rule_group_centres(raster: ClassRaster, rate_per_ha: np.ndarray, label: np.ndarray,
                       seed: int, share: float = 1.0,
                       inset_m: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """``(xz, label)``: group centres at ``rate_per_ha`` (centres per ha per
    cell), a Poisson process per ``_TILE_M`` tile at the tile's highest rate
    from the tile's own random stream (as ``scatter``), each kept with the
    chance its cell's rate is of that; ``share`` keeps a subset of the same
    centres."""
    rows, cols = raster.codes.shape
    cell = raster.cell_m
    tile_cells = max(1, int(round(_TILE_M / cell)))
    tile_ha = (tile_cells * cell) ** 2 / 1e4
    xs, zs, labels = [], [], []
    for tj, r0 in enumerate(range(0, rows, tile_cells)):
        band = rate_per_ha[r0:r0 + tile_cells]
        if not (band > 0).any():
            continue
        for ti, c0 in enumerate(range(0, cols, tile_cells)):
            top = float(band[:, c0:c0 + tile_cells].max())
            if top <= 0:
                continue
            rng = _tile_rng(seed, _STREAM_RULE_GROUPS, ti, tj)
            n = int(rng.poisson(top * tile_ha))
            if n <= 0:
                continue
            x = (c0 + rng.uniform(0.0, tile_cells, n)) * cell
            z = raster.depth_m - (r0 + rng.uniform(0.0, tile_cells, n)) * cell
            keep_u = rng.uniform(0.0, 1.0, n)
            share_u = rng.uniform(0.0, 1.0, n)
            r = ((raster.depth_m - z) / cell).astype(np.int64)
            c = (x / cell).astype(np.int64)
            ok = (r >= 0) & (r < rows) & (c >= 0) & (c < cols) & (share_u < share)
            ok &= (x >= inset_m) & (z >= inset_m)
            ok &= (x <= raster.width_m - inset_m) & (z <= raster.depth_m - inset_m)
            ok[ok] = keep_u[ok] * top < rate_per_ha[r[ok], c[ok]]
            xs.append(x[ok]); zs.append(z[ok]); labels.append(label[r[ok], c[ok]])
    if not xs:
        return np.zeros((0, 2)), np.zeros(0, dtype=np.uint8)
    return np.column_stack([np.concatenate(xs), np.concatenate(zs)]), np.concatenate(labels)


def _pick(rng, kinds) -> tuple[str, float]:
    w = np.array([k.weight for k in kinds], dtype=np.float64)
    k = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
    return k.prefab, float(rng.uniform(k.scale_min, k.scale_max))


def build_groups(centres: np.ndarray, with_boulder: np.ndarray, seed: int,
                 large: Optional[np.ndarray] = None,
                 centre_radius_m: float = 1.95, with_index: bool = False):
    """A rock group round each centre: a boulder there when ``with_boulder``
    (else one is already there, as an OSM boulder, of about
    ``centre_radius_m``), and stones round it as Arland has them within 6 m
    of a boulder: how many from ROCK_GROUP_MEMBER_COUNTS (a ``large`` group,
    a mapped or named stone, from its upper part), how far from
    ROCK_GROUP_RADIUS_QUANTILES. Each group is drawn from its own random
    stream, keyed by its centre. With ``with_index`` also each stone's
    group (its centre's index), as ``(stones, index)``."""
    from config.stones import (
        ROCK_GROUP_CENTRE, ROCK_GROUP_LARGE_CENTRE_SCALE, ROCK_GROUP_LARGE_MIN_MEMBERS,
        ROCK_GROUP_MEMBER_COUNTS, ROCK_GROUP_MEMBER_GAP_SHARE, ROCK_GROUP_MEMBERS,
        ROCK_GROUP_RADIUS_QUANTILES, ROCK_GROUP_TRIES,
    )

    counts = np.asarray(ROCK_GROUP_MEMBER_COUNTS, dtype=np.float64)
    p_all = counts / counts.sum()
    big = counts.copy()
    big[:ROCK_GROUP_LARGE_MIN_MEMBERS] = 0.0
    p_big = big / big.sum()
    q = np.array([a for a, _ in ROCK_GROUP_RADIUS_QUANTILES])
    radii = np.array([b for _, b in ROCK_GROUP_RADIUS_QUANTILES])
    out: dict[str, list] = {f: [] for f in _FIELDS}
    index: list[int] = []
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 2)
    with_boulder = np.asarray(with_boulder, dtype=bool)
    large = (np.zeros(len(centres), dtype=bool) if large is None
             else np.asarray(large, dtype=bool))
    for gi, ((cx, cz), boulder, is_large) in enumerate(zip(centres, with_boulder, large)):
        rng = np.random.default_rng([
            seed & 0xFFFFFFFF, _GROUP,
            int(round(cx * 100)) & 0xFFFFFFFF, int(round(cz * 100)) & 0xFFFFFFFF,
        ])
        placed: list[tuple[float, float, float]] = []

        def add(name: str, scale: float, x: float, z: float) -> None:
            p = STONE_PREFABS[name]
            if p.upright:
                pitch = rng.uniform(-STONE_UPRIGHT_TILT_DEG, STONE_UPRIGHT_TILT_DEG)
                roll = rng.uniform(-STONE_UPRIGHT_TILT_DEG, STONE_UPRIGHT_TILT_DEG)
            else:
                pitch, roll = rng.uniform(-90.0, 90.0), rng.uniform(-180.0, 180.0)
            for f, v in (("prefab", name), ("cls", _GROUP), ("x", x), ("y", 0.0), ("z", z),
                         ("pitch", pitch), ("yaw", rng.uniform(-180.0, 180.0)),
                         ("roll", roll), ("scale", scale)):
                out[f].append(v)
            index.append(gi)
            placed.append((x, z, p.radius_m * scale))

        if boulder:
            name, scale = _pick(rng, ROCK_GROUP_CENTRE)
            if is_large:
                scale = float(rng.uniform(*ROCK_GROUP_LARGE_CENTRE_SCALE))
            add(name, scale, float(cx), float(cz))
        else:
            placed.append((float(cx), float(cz), centre_radius_m))
        wanted = int(rng.choice(len(counts), p=p_big if is_large else p_all))
        for _ in range(wanted):
            name, scale = _pick(rng, ROCK_GROUP_MEMBERS)
            r = STONE_PREFABS[name].radius_m * scale
            for _ in range(ROCK_GROUP_TRIES):
                ang = rng.uniform(0.0, 2.0 * math.pi)
                dist = float(np.interp(rng.uniform(0.0, 1.0), q, radii))
                x, z = cx + dist * math.cos(ang), cz + dist * math.sin(ang)
                if all(math.hypot(x - px, z - pz)
                       >= max(STONE_MIN_SPACING_M, ROCK_GROUP_MEMBER_GAP_SHARE * (r + pr))
                       for px, pz, pr in placed):
                    add(name, scale, float(x), float(z))
                    break
    if not out["x"]:
        stones = empty_stones()
    else:
        stones = Stones(
            np.array(out["prefab"], dtype=object), np.array(out["cls"], dtype=np.uint8),
            *(np.array(out[f], dtype=np.float64) for f in _FIELDS[2:]),
        )
    if with_index:
        return stones, np.array(index, dtype=np.int64)
    return stones


def trim_whole_groups(index: np.ndarray, n_groups: int, room: int,
                      seed: int) -> np.ndarray:
    """``keep``, a mask of the groups (by centre index) to keep so that at
    most ``room`` stones are left: whole groups, dropped in a seeded random
    order, never by position (a cut by tile order would always fall on the
    map's south edge and could split a group)."""
    room = max(0, int(room))
    sizes = np.bincount(np.asarray(index, dtype=np.int64), minlength=n_groups)
    keep = np.ones(n_groups, dtype=bool)
    if sizes.sum() <= room:
        return keep
    order = np.random.default_rng([seed & 0xFFFFFFFF, _GROUP, 7]).permutation(n_groups)
    fits = np.cumsum(sizes[order]) <= room
    keep[:] = False
    keep[order[fits]] = True
    return keep


def inside_terrain(stones: Stones, width_m: float, depth_m: float,
                   inset_m: float) -> tuple[Stones, int]:
    """``(kept, dropped)``: the stones at least ``inset_m`` inside the
    terrain. A group's stones reach up to the largest radius of
    ROCK_GROUP_RADIUS_QUANTILES from a
    centre that is itself only kept inside."""
    if not len(stones):
        return stones, 0
    ok = ((stones.x >= inset_m) & (stones.z >= inset_m)
          & (stones.x <= width_m - inset_m) & (stones.z <= depth_m - inset_m))
    return stones.take(ok), int((~ok).sum())


def group_seed(map_name: str) -> int:
    return zlib.crc32(f"rock_groups|{map_name}".encode("utf-8"))
