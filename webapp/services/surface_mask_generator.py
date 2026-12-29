"""
Surface mask generation service.

Generates per-material grayscale PNG masks for Enfusion surface painting.
Masks are derived from:
- OSM land use data (forests, farmland, urban, etc.)
- DEM analysis (slope -> rock, shoreline -> sand)
- Road buffers (asphalt/gravel strips)

Key improvements over original:
- Distance-field soft edges (scipy distance_transform_edt)
- Full normalization pass (all masks sum to 1.0 at every pixel)
- Block saturation analysis (max 5 surfaces per 33x33 block)
- Coverage statistics for metadata and SETUP_GUIDE
- Resolution-aware road buffer widths
- Resolution-scaled Gaussian sigma
- Recommended default surface and import order
"""

import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage

from config import TREELINE_ELEVATION
from config.forest_trees import WETLAND_KEPT_OPEN
from config.jordbruksverket import (
    FIELD_CLASSES,
    FIELD_LEVELS,
    TALL_GRASS_CROP_GROUPS,
    field_type,
)
from config.surfaces import (
    CROP_EDGE_PX,
    CROP_STAGE_LAND_USE,
    CLIFF_BLOCK_MIN_FACES,
    EXPOSED_ROCK_KEPT,
    EXPOSED_ROCK_SHARE,
    GRASS_VARIETY_EXCLUDED,
    OUTCROP_BUILDING_CLEAR_M,
    FIELD_MARGIN_FOREST_M,
    FIELD_MARGIN_MAX_LOSS,
    FIELD_MARGIN_MIN_FIELD_M2,
    FIELD_MARGIN_ROAD_M,
    ROAD_VERGE_MIN_BUILT_WIDTH_M,
    YARD_EDGE_M,
    land_cover_types_for,
)
from config.enfusion import (
    BLOCK_FACE_SIZE,
    BLOCK_VERTEX_SIZE,
    MAX_SURFACES_PER_BLOCK,
    BLOCK_SURFACE_THRESHOLD,
    MIN_STRONG_SURFACE_PIXELS,
    STRONG_SURFACE_INTENSITY,
    SURFACE_MATERIAL_MAP,
    SURFACE_IMPORT_ORDER,
)
from config.lakes import LAKE_SHORE_BLEND_PX
from config.power_corridors import (
    CORRIDOR_HEATH_PATCH_M,
    CORRIDOR_HEATH_SEED,
    CORRIDOR_HEATH_SHARE,
    CORRIDOR_SURFACE_EDGE_M,
    CORRIDOR_SURFACE_ENABLED,
)
from config.sites import (
    GOLF_COLOUR_NOISE_SCALE,
    GOLF_COLOUR_PRIORITY,
    GOLF_COLOUR_SRGB,
    GOLF_COURSE_TYPE,
    GOLF_SURFACES,
    SITE_TYPES,
)
from services import big_alloc
from services.crop_stage import staged
from services.grass_variety import dry_slope_weight, grass_patch_weight
from services.river_banks import river_bank_paint
from config.river_banks import RIVER_BANKS_ENABLED
from services.heightmap_generator import (
    FLOW_BANK_PX,
    STANDING_WATER_TAGS,
    _rasterize_flowing_area_mask,
    _rasterize_river_mask,
    rasterize_features_to_mask,
)
from config.roads import (
    ROAD_BED_MARGIN_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_OUTER_M,
    ROAD_DITCH_PROP,
    ROAD_KIND_FOOT_CYCLE,
    ROAD_KIND_PROP,
    ROAD_NO_VERGE_KINDS,
    ROAD_PAINT_FADE_PX,
    ROAD_SURFACE_PROP,
)
from services.road_bridges import is_deck_bridge
from services.road_bed import half_width_px
from services.road_processor import (
    classify_road_features, feature_built_width_m, is_road_tunnel,
)
from services.utils.cpu_budget import cpu_budget
from services.utils.parallel import (
    default_workers, parallel_gaussian_filter, parallel_edt, share_of_cpus,
)
from services.utils.tiles import for_row_strips, strip_rows
from services.airfield_paint import airfield_zone
from services.sites import site_features_by_surface
from services.utils.rasterize import (
    rasterize_lines_coverage, rasterize_lines_per_feature_width,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Soft edge utilities
# ---------------------------------------------------------------------------

def stamp_airfield_concrete(
    mask_arrays: dict[str, np.ndarray], zone: np.ndarray,
    keep_asphalt: np.ndarray | None = None,
    fade_px: int = ROAD_PAINT_FADE_PX,
) -> np.ndarray:
    """Pave the airfield (#425, #464) and return its concrete mask: every
    cell of ``zone`` (services.airfield_paint.airfield_zone) is concrete at
    full weight and every other mask is cleared there, so no grass, land
    cover or block merge shows through. Hard-edged, as on Arland: no cell is
    part concrete.

    The road paint faded the airfield out over ``fade_px`` cells beyond it;
    that asphalt is given back to the strongest other surface on its cell
    (grass where there is none), so the edge is not a ring of the project's
    default surface. Asphalt that a road or a yard paints there
    (``keep_asphalt``) stays. The masks still sum to what they did on every
    cell outside the airfield. A map without an airfield gets an empty
    concrete mask and the same masks.
    """
    zone = zone.astype(bool)
    shape = next(iter(mask_arrays.values())).shape
    if not zone.any():
        return np.zeros(shape, dtype=np.uint8)
    for name in mask_arrays:
        mask_arrays[name] = np.where(zone, 0, mask_arrays[name]).astype(np.uint8)
    if fade_px > 0:
        ring = ndimage.binary_dilation(zone, iterations=fade_px) & ~zone
        if keep_asphalt is not None:
            ring &= ~keep_asphalt.astype(bool)
        asphalt = mask_arrays["asphalt"]
        give = np.where(ring, asphalt, 0).astype(np.int32)
        if give.any():
            others = [n for n in mask_arrays if n != "asphalt"]
            stack = np.stack([mask_arrays[n] for n in others])
            best = stack.argmax(axis=0)
            best = np.where(stack.max(axis=0) > 0, best, others.index("grass"))
            ys, xs = np.nonzero(give)
            for i, name in enumerate(others):
                sel = best[ys, xs] == i
                if sel.any():
                    m = mask_arrays[name].astype(np.int32)
                    m[ys[sel], xs[sel]] += give[ys[sel], xs[sel]]
                    mask_arrays[name] = np.clip(m, 0, 255).astype(np.uint8)
            mask_arrays["asphalt"] = np.where(ring, 0, asphalt).astype(np.uint8)
    return np.where(zone, 255, 0).astype(np.uint8)


def road_paint_mask(
    binary_mask: np.ndarray, fade_px: int = ROAD_PAINT_FADE_PX,
) -> np.ndarray:
    """Road paint: full weight on every cell of ``binary_mask``, fading to
    nothing over ``fade_px`` cells *outside* it (#317).

    ``soft_edge_mask`` fades inwards, which is right for a forest edge and
    wrong for a road: the fade used to take two cells off each side of a road
    three cells wide, so a street reached 188 of 255 on its centre line and
    121 at its edge, with grass making up the rest. The road is drawn at the
    width it is built with, and the cells under it are road.

    With the default one cell of fade, the cell beside the road is an even
    split with whatever lies there.
    """
    inside = binary_mask.astype(bool)
    if fade_px <= 0 or not inside.any():
        return inside.astype(np.float32)
    weight = inside.astype(np.float32)
    grown = inside
    for step in range(1, fade_px + 1):
        wider = ndimage.binary_dilation(grown)
        weight[wider & ~grown] = 1.0 - step / (fade_px + 1.0)
        grown = wider
    return weight


def soft_edge_mask(binary_mask: np.ndarray, transition_px: int = 8) -> np.ndarray:
    """
    Convert a binary mask to a soft-edge float mask using distance transform.

    Creates smooth transitions at the boundaries of masked regions:
    - 1.0 deep inside the masked area
    - Gradual ramp from 1.0 to 0.0 over `transition_px` pixels at edges
    - 0.0 outside the masked area

    **The raster border is not a boundary.** A forest that runs off the side of
    the map continues off the side of the map; it does not stop there. Before
    the fix for issue #202 this function fed the raw mask to the EDT, and the
    `edt` fast path treats the array border as background — so every mask was
    feathered inward from all four map edges over exactly `transition_px`
    pixels. On a 2 m/px map with the 20 m forest transition that painted a
    ~20 m ring of wrong surface around the entire terrain: forest and pine
    ramped to zero at the edge, and grass (which is ``1 - sum(others)``) rose
    to fill the gap, producing the bright border reported on #202.

    The mask is therefore padded with edge replication before the transform and
    cropped afterwards. Replication means a region touching the border is
    treated as continuing outward, so no ramp is generated there, while genuine
    interior boundaries are unaffected. Padding by more than `transition_px`
    also puts the padded array's own border beyond the clip range, which makes
    the result identical whether `parallel_edt` uses the `edt` package or the
    scipy fallback (those two disagree about border semantics — see
    `parallel_edt`).

    Args:
        binary_mask: Boolean or uint8 mask (non-zero = inside).
        transition_px: Width of the transition zone in pixels.

    Returns:
        Float array [0.0, 1.0] with soft edges.
    """
    if transition_px <= 0:
        return binary_mask.astype(np.float32)

    bool_mask = binary_mask.astype(bool)

    if not np.any(bool_mask):
        return np.zeros_like(binary_mask, dtype=np.float32)

    if np.all(bool_mask):
        return np.ones_like(binary_mask, dtype=np.float32)

    # Pad past the clip range so neither the real map edge nor the padded
    # array's own edge can produce a ramp inside the returned window.
    pad = int(np.ceil(transition_px)) + 1
    padded = np.pad(bool_mask, pad, mode="edge")

    # Distance from nearest False pixel (grows inward from boundary)
    # Uses multi-threaded EDT via `edt` package when available
    inner_dist = parallel_edt(padded)[pad:-pad, pad:-pad]

    # Normalize: ramp from 0 at boundary to 1.0 at transition_px depth. A
    # strip of rows at a time: over the whole map the quotient was a raster
    # of its own beside the result.
    def ramp(distance):
        return np.clip(distance / transition_px, 0.0, 1.0)

    soft = np.empty(inner_dist.shape, dtype=ramp(inner_dist[:1]).dtype)

    def strip(r0, r1):
        soft[r0:r1] = ramp(inner_dist[r0:r1])

    for_row_strips(soft.shape[0], strip_rows(soft.shape[1], 2 * soft.itemsize), strip)
    return soft


def slope_ramp_mask(
    slope_deg: np.ndarray,
    start_deg: float = 25.0,
    full_deg: float = 40.0,
) -> np.ndarray:
    """
    Create a smooth ramp mask based on slope angle.

    Args:
        slope_deg: Slope angles in degrees.
        start_deg: Slope angle where coverage starts (0.0).
        full_deg: Slope angle where coverage reaches 1.0.

    Returns:
        Float array [0.0, 1.0].
    """
    if full_deg <= start_deg:
        return (slope_deg >= start_deg).astype(np.float32)

    return np.clip((slope_deg - start_deg) / (full_deg - start_deg), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Float weights -> uint8 masks
# ---------------------------------------------------------------------------

def quantize_masks_to_uint8(
    weights: list[np.ndarray],
    chunk_pixels: int = 1 << 20,
) -> list[np.ndarray]:
    """
    Round stacked surface weights to uint8 so each pixel keeps its total (#270).

    Largest-remainder rounding across the stack: every value is the floor or
    the ceiling of ``255 * weight``, and the ceilings go to the largest
    fractional parts (ties to the earlier mask in ``weights``, so the result is
    deterministic) until the pixel's values add up to ``round(255 * sum)``.
    Where the weights sum to 1.0 — every land pixel — the masks therefore sum
    to exactly 255; where they are all 0 — water — they stay 0.

    Truncating each mask on its own, as this replaced, lost up to one count per
    surface sharing the pixel: on SE_59N_16E 47% of land pixels summed to
    247–254, and Enfusion fills the shortfall with the project's default
    surface.

    A channel whose weight is exactly 0 never receives a count: rounding never
    paints a surface where it has no weight. (The guard below is defensive:
    the number of positive fractional parts is always at least the shortfall.)
    Rounding up can still lift a value just under the block-count threshold
    (``BLOCK_SURFACE_THRESHOLD``) over it; on the reference maps the number of
    over-full blocks did not change.
    Works on about ``chunk_pixels`` pixels at a time, and only the pixels that
    are short are ranked, to keep a 16384² map's working set small.
    """
    if not weights:
        return []
    h, w = weights[0].shape
    n = len(weights)
    out = [np.empty((h, w), dtype=np.uint8) for _ in range(n)]
    # Strips small enough that none of their float64 stacks is a file of its
    # own on a large map (#739), side by side: every strip is its own rows.
    chunk_rows = strip_rows(w, n * 8, chunk_pixels)
    channel = np.arange(n)

    def strip(r0, r1):
        scaled = np.stack(
            [np.clip(np.asarray(wt[r0:r1], dtype=np.float64), 0.0, 1.0) for wt in weights],
            axis=-1,
        ).reshape(-1, n)
        scaled *= 255.0
        counts = np.floor(scaled)
        short = np.rint(scaled.sum(axis=1)) - counts.sum(axis=1)
        need = np.flatnonzero(short > 0)
        if need.size:
            remainder = scaled[need] - counts[need]
            # Rank each channel's remainder within its pixel, largest first;
            # a stable sort sends ties to the earlier mask.
            order = np.argsort(-remainder, axis=1, kind="stable")
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, channel[np.newaxis, :], axis=1)
            bump = (rank < short[need][:, np.newaxis]) & (remainder > 0.0)
            counts[need] += bump
        np.clip(counts, 0.0, 255.0, out=counts)
        counts = counts.reshape(r1 - r0, w, n)
        for i in range(n):
            out[i][r0:r1] = counts[..., i]

    for_row_strips(h, chunk_rows, strip)
    return out


# #687: a 10 km map at 2 m held ~90 whole-map float32 rasters at once and
# went to 15.5 GB, so the kernel killed the server and every job on it. Past
# SPILL_MIN_PIXELS the rasters that live through the step are parked in
# memory-mapped files in the job's folder: the arithmetic is the same, but the
# pages are the file's, so the kernel writes them out to disk under memory
# pressure instead of killing the process. SURFACE_MASK_SPILL=1 spills at any
# size, 0 never.
SPILL_MIN_PIXELS = 2048 * 2048
# Soft-edge masks computed at once: each distance transform holds a few
# whole-map rasters of its own while it runs.
SOFT_EDGE_WORKERS = 9
SOFT_EDGE_WORKERS_SPILLING = 3


class RasterSpill:
    """Park whole-map rasters in memory-mapped files (#687).

    Calling it with an array returns a ``np.memmap`` holding the same values,
    or the array itself when spilling is off. On POSIX each file is unlinked
    as soon as it is mapped: it lives as long as its mapping and leaves
    nothing behind, even when the process dies.
    """

    def __init__(self, directory: Optional[Path], enabled: bool):
        self.enabled = bool(enabled and directory is not None)
        self.directory = Path(directory) if directory is not None else None
        self.count = 0
        self._lock = threading.Lock()   # the soft-edge threads park their own results
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_map(cls, output_dir: Optional[Path], pixels: int) -> "RasterSpill":
        mode = os.environ.get("SURFACE_MASK_SPILL", "auto").strip().lower()
        if mode in ("0", "off", "false", "no"):
            enabled = False
        elif mode in ("1", "on", "true", "yes"):
            enabled = True
        else:
            enabled = pixels >= SPILL_MIN_PIXELS
        directory = None if output_dir is None else Path(output_dir) / ".spill"
        return cls(directory, enabled)

    def __call__(self, array):
        if (not self.enabled or not isinstance(array, np.ndarray) or array.ndim < 2
                or getattr(array, "_mmap", None) is not None  # already a file's
                # #739: on a large map every raster is made in a file. Parking
                # it copied the whole raster into a second one, a write of its
                # full size for nothing (a fifth of the mask step at 16 km).
                or big_alloc.in_a_file(array)):
            return array
        parked = self._file(array.shape, array.dtype)
        parked[...] = array
        return parked

    def empty(self, shape, dtype) -> np.ndarray:
        """A raster to fill, where ``self(np.empty(shape, dtype))`` would
        park it, without the copy: a raster that is written tile by tile
        (``in_tiles``) is made in its file at once."""
        array = np.empty(shape, dtype=dtype)
        if not self.enabled or array.ndim < 2 or big_alloc.in_a_file(array):
            return array
        return self._file(array.shape, array.dtype)

    def _file(self, shape, dtype) -> np.ndarray:
        with self._lock:
            self.count += 1
            path = self.directory / f"raster_{self.count}.bin"
        parked = np.memmap(path, dtype=dtype, mode="w+", shape=shape)
        if os.name == "posix":
            path.unlink(missing_ok=True)
        return parked

    def close(self) -> None:
        if self.enabled and self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)


def normalize_with_grass(
    covers: list[np.ndarray],
    water: np.ndarray,
    chunk_pixels: int = 1 << 20,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Scale the non-grass masks down where they sum to more than 1, and return
    the grass as what is left (0 on ``water``).

    The same arithmetic, pixel for pixel, as stacking all of them on a last
    axis and normalising the stack at once, but on about ``chunk_pixels``
    pixels at a time, written back into the masks (#687). A mask that is not
    of the common dtype, or is the same array as an earlier one, is replaced
    by a copy first, so no write changes another mask or upcasts badly.
    """
    h, w = covers[0].shape
    dtype = np.result_type(*covers)
    seen: set[int] = set()
    out = []
    for cover in covers:
        if cover.dtype != dtype or id(cover) in seen or not cover.flags.writeable:
            cover = np.array(cover, dtype=dtype)
        seen.add(id(cover))
        out.append(cover)
    grass = np.empty((h, w), dtype=dtype)
    # Strips small enough that their stack is never a file of its own on a
    # large map (#739), side by side: every strip is its own rows.
    chunk_rows = strip_rows(w, len(out) * np.dtype(dtype).itemsize, chunk_pixels)

    def strip(r0, r1):
        stack, grass[r0:r1] = _normalise_part([c[r0:r1] for c in out], water[r0:r1])
        for i, cover in enumerate(out):
            cover[r0:r1] = stack[..., i]

    for_row_strips(h, chunk_rows, strip)
    return out, grass


def _normalise_part(covers: list[np.ndarray], water: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``normalize_with_grass`` for one part of the map (a row strip, a
    tile): the covers there, scaled, stacked on a last axis, and the grass.
    Every pixel is its own sum, so the part's shape does not matter."""
    stack = np.stack(covers, axis=-1)
    total = stack.sum(axis=-1)
    over = total > 1.0
    if np.any(over):
        # np.maximum keeps the division off the pixels that are not
        # over (np.where evaluates both branches).
        safe_total = np.maximum(total, 1e-10)
        scale = np.where(over, 1.0 / safe_total, 1.0)
        stack *= scale[..., np.newaxis]
        total = stack.sum(axis=-1)
    left = np.clip(1.0 - total, 0.0, 1.0)
    left[water] = 0
    return stack, left


# ---------------------------------------------------------------------------
# Block saturation analysis
# ---------------------------------------------------------------------------

def _count_pixels(test, *rasters: np.ndarray) -> int:
    """How many pixels ``test(*rasters)`` holds on, a strip of rows at a
    time: the count of ``test`` over the whole rasters, without its boolean
    rasters as large as the map."""
    h, w = rasters[0].shape

    def strip(r0, r1):
        return int(test(*(raster[r0:r1] for raster in rasters)).sum())

    return sum(for_row_strips(h, strip_rows(w, 4), strip))


def _side_by_side(fn, items) -> list:
    """``fn(item)`` for every item, on the threads of the CPU budget (or of
    the caller's share of it); the results in the items' order. For work
    that numpy, GDAL or Pillow does outside the GIL."""
    items = list(items)
    workers = max(1, min(default_workers(), len(items)))
    if workers == 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="side-by-side") as pool:
        return list(pool.map(fn, items))


def _block_max(mask: np.ndarray, block_size: int) -> np.ndarray:
    """
    Per-block maximum of `mask`, as a (blocks_y, blocks_x) array.

    Zero-padded up to a whole number of blocks: the masks are uint8, so the
    padding can never raise a block's maximum and a partial edge block sees
    exactly the pixels it saw when this was a Python loop over slices.
    """
    h, w = mask.shape
    n_by = -(-h // block_size)
    n_bx = -(-w // block_size)
    pad_y = n_by * block_size - h
    pad_x = n_bx * block_size - w
    if pad_y or pad_x:
        mask = np.pad(mask, ((0, pad_y), (0, pad_x)))
    return mask.reshape(n_by, block_size, n_bx, block_size).max(axis=(1, 3))


def _room_in_blocks(
    present: list[np.ndarray],
    additions: list[tuple[np.ndarray, np.ndarray]],
    block_size: int = BLOCK_FACE_SIZE,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
) -> list[np.ndarray]:
    """#449: where an optional surface may go without crowding a block.

    ``present`` are the 0..1 masks already in place; ``additions`` are
    ``(addition, surface)`` pairs in order of priority: the 0..1 share an
    optional rule would add, and the mask it adds to. An addition may go into
    a block that already holds its surface, or that has room for one more
    (MAX_SURFACES_PER_BLOCK); there it takes the room. Returns, per addition,
    a pixel mask of the blocks it may use, so an optional grass gives way
    instead of the block merge taking out a road or a rock."""
    if not additions:
        return []
    h, w = additions[0][0].shape
    level = threshold / 255.0
    counts = sum((_block_max(m, block_size) > level).astype(np.int32) for m in present)
    allowed_px = []
    for addition, surface in additions:
        has_surface = _block_max(surface, block_size) > level
        wants = _block_max(addition, block_size) > level
        allowed = has_surface | (counts < MAX_SURFACES_PER_BLOCK)
        counts = counts + (allowed & wants & ~has_surface)
        allowed_px.append(
            np.repeat(np.repeat(allowed, block_size, axis=0), block_size, axis=1)[:h, :w]
        )
    return allowed_px


# ---------------------------------------------------------------------------
# Whole-map statements, a tile at a time
# ---------------------------------------------------------------------------
#
# The masks are composed by dozens of whole-map statements one after another
# (``cover *= under_road``, ``gravel = np.maximum(gravel, bed)``...). On a
# large map every raster is a file (#739), each statement reads and dirties
# all of one or two of them, and each intermediate (``1.0 - np.maximum(a,
# b)``) is a file of its own: at 16 km the step wrote 12 GiB that way and
# waited for the disk most of the time. Run tile by tile instead, a group of
# statements reads each raster once and writes it once, and the intermediates
# are a tile's size, in memory.
#
# That is the same arithmetic, to the last bit, for statements that are
# pixel by pixel (ufuncs, comparisons, masked assignments) and for the block
# rules (``_room_in_blocks``), which read one 32 px block each: the tiles
# are whole blocks. It is not for anything that reads a pixel's
# neighbourhood (a filter, a distance transform) or adds floats over the map
# (``.sum()`` of a float raster: the order of the additions is part of the
# result); those stay whole-map statements between the passes.

# Pixels in a tile: its intermediates fit a CPU's cache (65 536 float32 are
# 256 KiB), and there are enough tiles for every thread.
TILE_PIXELS = 1 << 16
TILE_ROWS = 32


def _tile_shape(block: int, bytes_per_pixel: int) -> tuple[int, int]:
    """``(rows, cols)`` of a tile: whole blocks of ``block`` px, and no
    more pixels than keep an intermediate of ``bytes_per_pixel`` under the
    size from which a large map makes it a file (``strip_rows``)."""
    pixels = strip_rows(1, bytes_per_pixel, TILE_PIXELS)
    rows = block * max(1, min(TILE_ROWS // block, pixels // (block * block)))
    cols = block * max(1, pixels // rows // block)
    return rows, cols


class _Tile:
    """One tile of a set of whole-map rasters, each under its name.

    A step reads and writes it as the whole-map statement did its rasters.
    ``tile.rock *= tile.under_road`` and ``tile.rock[tile.water] = 0``
    change the raster's own pixels. Binding a raster's name
    (``tile.gravel = np.maximum(tile.gravel, tile.bed)``) writes the value
    into the raster there and then, so nothing of a tile's size outlives its
    statement; any other name is the tile's own (an intermediate handed to a
    later step, a count)."""

    def __init__(self, owner: "_TilePass", box: tuple[slice, slice], flags: dict):
        fields = self.__dict__
        fields.update(flags)
        fields["_owner"], fields["_box"], fields["_bound"] = owner, box, {}
        for name, raster in owner.rasters.items():
            fields[name] = raster[box]

    def __setattr__(self, name, value):
        fields = self.__dict__
        owner = fields["_owner"]
        if name in owner.names and value is not fields.get(name):
            raster = owner.raster_for(name, value.dtype)
            part = raster[fields["_box"]]
            if value.shape != part.shape:
                raise ValueError(f"{name}: {value.shape} is not the tile's {part.shape}")
            part[...] = value
            fields["_bound"][name] = raster
            value = part
        fields[name] = value


class _TilePass:
    """The rasters of one ``in_tiles`` pass, and the new ones it makes."""

    def __init__(self, rasters: dict, new, spill, fresh: bool):
        self.rasters = rasters
        self.names = frozenset(rasters) | frozenset(new)
        self.shape = next(iter(rasters.values())).shape
        self.spill = spill
        self.fresh = fresh
        self._made: dict = {}
        self._lock = threading.Lock()

    def raster_for(self, name: str, dtype) -> np.ndarray:
        """Where a value bound to ``name`` is written: the raster of that
        name when it holds the dtype, else a new one."""
        raster = self.rasters.get(name)
        if raster is not None and raster.dtype == dtype and not self.fresh:
            return raster
        key = (name, np.dtype(dtype))
        with self._lock:
            if key not in self._made:
                # A float raster is parked as the whole-map statement
                # parked its result (``spill(...)``).
                parks = self.spill is not None and key[1].kind == "f"
                self._made[key] = (
                    self.spill.empty(self.shape, key[1]) if parks
                    else np.empty(self.shape, dtype=key[1])
                )
            return self._made[key]


def in_tiles(
    rasters: dict[str, np.ndarray],
    steps,
    new: tuple[str, ...] = (),
    tally: tuple[str, ...] = (),
    flags: dict | None = None,
    spill: "RasterSpill | None" = None,
    block: int = 1,
    bytes_per_pixel: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Run ``steps`` over ``rasters`` a tile at a time, side by side.

    ``rasters`` are whole-map arrays of one shape, by name. Each step is
    called with a ``_Tile`` and is the whole-map statements it replaces,
    written for the tile. ``new`` names the rasters the steps make,
    ``tally`` the whole numbers they count per tile (added up over the
    map), ``flags`` the values every tile is given as they are (what was
    decided on the whole map: ``.any()`` of a raster). ``block``: the
    side of the blocks a step reads (``_room_in_blocks``); a tile is whole
    blocks. ``bytes_per_pixel``: of the largest intermediate.

    Returns the rasters by name after the steps, the new ones included, and
    the tallies. **A raster whose name a step binds is overwritten** where
    the bound value has its dtype (the whole-map statement made a new array
    and dropped the old one); the caller must not read the old values
    after. A value of another dtype, or under a new name, goes to a new
    raster.

    Rasters that share memory are worked as one tile, the whole map, and
    every bound name is then a new raster: what the whole-map statements
    did, at their cost.
    """
    flags = flags or {}
    arrays = list(rasters.values())
    h, w = arrays[0].shape
    shared = any(
        np.may_share_memory(a, b) for i, a in enumerate(arrays) for b in arrays[:i]
    )
    owner = _TilePass(rasters, new, spill, fresh=shared)
    rows, cols = (h, w) if shared else _tile_shape(block, bytes_per_pixel)

    def band(r0, r1):
        counts = dict.fromkeys(tally, 0)
        bound: dict = {}
        for c0 in range(0, w, cols):
            tile = _Tile(owner, (slice(r0, r1), slice(c0, min(w, c0 + cols))), flags)
            for step in steps:
                step(tile)
            for name in tally:
                counts[name] += int(getattr(tile, name, 0))
            bound = tile._bound
        return counts, bound

    after = dict(rasters)
    totals = dict.fromkeys(tally, 0)
    for counts, bound in for_row_strips(h, rows, band):
        after.update(bound)
        for name in tally:
            totals[name] += counts[name]
    return after, totals


def check_block_saturation(
    masks: dict[str, np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
) -> dict:
    """
    Check if any terrain block exceeds the max surface limit.

    Each Enfusion block covers 32x32 faces (33x33 vertices, with adjacent
    blocks sharing the boundary vertex row/column) and supports at most 5
    surfaces. Surface masks are stored at *face* resolution, so we iterate
    with a 32-pixel step over a 32-pixel window — perfectly tiling the
    block grid. A surface is counted if any pixel in the block exceeds the
    threshold.

    Args:
        masks: Dict mapping surface name to uint8 mask array, sized at
            face resolution (N for an N-cell terrain).
        block_size: Block size in pixels (default 32 = face-cell block).
        threshold: Minimum pixel value to count as "meaningful coverage".

    Returns:
        Dict with violation count, total blocks, and per-block details.
    """
    if not masks:
        return {
            "violations": 0, "total_blocks": 0, "details": [],
            "block_max": None, "surface_order": [],
        }

    # One vectorized reduction per surface instead of a Python loop over every
    # (block, surface) pair. A 4993x4993 map has 24,649 blocks, so the old
    # nested loop made ~250,000 tiny numpy calls per pass — and
    # generate_surface_masks runs this up to eleven times (issue #185).
    names = list(masks.keys())
    block_max = np.stack(_side_by_side(lambda n: _block_max(masks[n], block_size), names))
    over = block_max > threshold
    counts = over.sum(axis=0)

    violating = counts > MAX_SURFACES_PER_BLOCK
    violation_details = [
        {
            "block_x": int(bx),
            "block_y": int(by),
            "surfaces": int(counts[by, bx]),
            "surface_names": [names[i] for i in np.flatnonzero(over[:, by, bx])],
        }
        for by, bx in np.argwhere(violating)
    ]

    return {
        "violations": int(violating.sum()),
        "total_blocks": int(counts.size),
        "details": violation_details,
        # Reused by auto_merge_violations so it does not rescan the masks.
        "block_max": block_max,
        "surface_order": names,
    }


# How far outside a road's built edge its paint's 50 % edge runs (#464, the
# owner's choice 2026-12-13): the paint reaches full weight at about the edge
# of the road mesh, so no grass grows through it, and fades over one cell
# beyond.
ROAD_PAINT_MARGIN_M = 0.5
# A road or trail narrower than a mask cell still gets full weight down its
# middle (owner, 2026-12-13): its paint edge stays at least one cell from the
# centre line, which is what full weight on every cross-section takes.
ROAD_PAINT_MIN_EDGE_CELLS = 1.0

# The strip between two one-way carriageways is paved when their built edges
# are at most this far apart (#477). Rv 61 at Karlstad is a 2+1 road drawn in
# OSM as two one-way ways, 8 m and 5 m built, centre lines ~7 m apart: the
# edges lie 0-1 m apart on most of it and up to 3 m on ~5 %. Each road's
# paint fades over its last half metre and overlapping roads take the
# strongest weight, not the sum, so the seam kept ~15 % grass and the
# importer grew grass blades along the middle of the road. A wider median is
# a real one (a motorway's grass strip) and stays grass.
CARRIAGEWAY_MEDIAN_MAX_GAP_M = 3.0
_ONEWAY_VALUES = frozenset({"yes", "true", "1", "-1"})


def is_one_way_road(feature: dict) -> bool:
    """A carriageway of a road drawn as one way per direction: a one-way way
    or any motorway (OSM motorways are one-way by default)."""
    props = feature.get("properties") or {}
    oneway = str(props.get("oneway") or "").strip().lower()
    return oneway in _ONEWAY_VALUES or props.get("highway") == "motorway"


def carriageway_median_cover(
    roads: dict,
    width: int,
    height: int,
    bbox_wgs84: tuple[float, float, float, float],
    half_width_px_fn,
    max_gap_px: float,
    margin_px: float = 0.0,
    filter_fn=None,
) -> np.ndarray:
    """Full-weight paint (0/1 float32) of the selected roads taken as one
    surface, with the strip between them filled where their built edges are
    at most ``max_gap_px`` apart (#477).

    Each road's paint (``rasterize_lines_coverage``) is full weight to
    ``half + margin - 0.5`` cells from its centre line and fades beyond, and
    roads that overlap take the strongest weight, not the sum. Where two
    carriageways touch or nearly touch, the cells on the seam are inside
    both fades and neither reaches full weight. Here the roads' footprints
    (centre line buffered by the half width, in cells) are unioned, closed
    by ``max_gap_px / 2`` so a narrower gap is filled and a wider one is not,
    and taken in to where the paint is full weight. Its outer edge is the
    paint's own; only the seams and the gaps gain weight. Same pixel space
    as ``rasterize_lines_coverage``.
    """
    out = np.zeros((height, width), dtype=np.float32)
    west, south, east, north = bbox_wgs84
    if east <= west or north <= south or max_gap_px <= 0:
        return out
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    sx = width / (east - west)
    sy = height / (north - south)
    footprints = []
    for feature in roads.get("features", []):
        if filter_fn is not None and not filter_fn(feature):
            continue
        half = float(half_width_px_fn(feature))
        if half <= 0:
            continue
        geom = feature.get("geometry") or {}
        kind = geom.get("type", "")
        coords = geom.get("coordinates") or []
        lines = [coords] if kind == "LineString" else (
            list(coords) if kind == "MultiLineString" else []
        )
        for line in lines:
            pts = [
                ((float(c[0]) - west) * sx, (north - float(c[1])) * sy)
                for c in line if isinstance(c, (list, tuple)) and len(c) >= 2
            ]
            if len(pts) >= 2:
                footprints.append(LineString(pts).buffer(half))
    # One road alone is painted full by its own cover already.
    if len(footprints) < 2:
        return out
    r = max_gap_px / 2.0
    full = unary_union(footprints).buffer(r).buffer(-r + margin_px - 0.5)
    if full.is_empty:
        return out
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    burnt = rasterize(
        [(full, 1)], out_shape=(height, width), transform=Affine.identity(),
        fill=0, dtype="uint8",
    )
    out[burnt > 0] = 1.0
    return out


# Surfaces the block merge never takes out of a block (#464): the airfield's
# concrete is the ground under the runway decal, and grass through it reads as
# a hole in the runway. Its cells hold nothing else, so a block over the limit
# drops one of the surfaces beside it instead.
MERGE_PROTECTED_SURFACES = ("concrete",)

# The surfaces a road paints (#549): in a block that holds a building's
# gravel bed, the merge never takes one of these out while it can take a
# surface no road paints, or the bed itself, instead. A bed must never cost
# a road its paint (coordinator, 2026-12-16).
ROAD_SURFACES = ("asphalt", "gravel", "dirt")
# The surfaces that lie in narrow strips: roads, paths and shores (#749).
_NARROW_SURFACES = ROAD_SURFACES + ("sand", "water_edge")
# In such a block, before the beds go: a lawn (Grass_01, merged into the
# base grass) or any surface no stronger than BED_MERGE_FRINGE of 255 there.
BED_MERGE_CHEAP = ("lawn",)
BED_MERGE_FRINGE = 64


def auto_merge_violations(
    masks: dict[str, np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
    default_surface: str = "grass",
    saturation: dict | None = None,
    merged: dict[str, int] | None = None,
    bed: np.ndarray | None = None,
    wet_bed: np.ndarray | None = None,
    cliff: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Auto-merge surfaces in blocks that exceed the 5-surface limit.

    In each violating block, the surface with the lowest maximum coverage
    is merged into the default surface; never one of
    ``MERGE_PROTECTED_SURFACES``.

    ``bed`` (#549) marks the cells of the buildings' gravel beds. In a block
    with bed cells no road surface (``ROAD_SURFACES``) is taken out while
    another can be. The weakest of a lawn and the faint fringes goes first
    (``BED_MERGE_CHEAP``, ``BED_MERGE_FRINGE``); then the gravel when the
    block's gravel is all bed, which takes the beds out there; then the
    weakest other surface no road paints.

    ``wet_bed`` (#688) marks the gravel under water: a stream's wet channel
    and the bed of standing water. In a block with such cells the gravel is
    not taken out while another surface can be: with it gone, the stream
    bed took the default layer (standing wheat in the water on SE_632P0).
    Nor is a road surface while a surface no road paints can be.

    ``cliff`` (#878) marks the faces whose ground the rock won: a steep
    natural wall, or mapped bare rock. In a block with at least
    ``CLIFF_BLOCK_MIN_FACES`` of them the rock is not taken out while another
    land cover can be, nor a road for its sake; of equally strong covers the
    one with the least paint goes.

    Args:
        masks: Dict mapping surface name to uint8 mask array.
        block_size: Block size in pixels.
        threshold: Minimum pixel value threshold.
        default_surface: Name of the default surface to merge into.
        merged: When given, counts the blocks each surface was taken out of.

    Returns:
        Modified masks dict (modified in-place and returned).
    """
    # The caller has usually just run this scan; reuse it rather than paying
    # for a second full pass over every mask.
    if saturation is None:
        saturation = check_block_saturation(masks, block_size, threshold)

    if saturation["violations"] == 0:
        return masks

    logger.info(f"Found {saturation['violations']} block saturation violations, auto-merging...")

    # Block maxima already came out of the scan, so picking the weakest
    # surface in a block is a lookup rather than another slice-and-max.
    block_max = saturation.get("block_max")
    order = {n: i for i, n in enumerate(saturation.get("surface_order") or [])}

    for detail in saturation["details"]:
        bx = detail["block_x"] * block_size
        by = detail["block_y"] * block_size

        # Find the surface with lowest max value in this block (excluding default)
        min_max_val = 256
        min_surface = None

        candidates = [
            n for n in detail["surface_names"]
            if n != default_surface and n not in MERGE_PROTECTED_SURFACES
        ]
        land_cover = [n for n in candidates if n != "rock" and n not in ROAD_SURFACES]
        has_rock = "rock" in candidates
        if bed is not None:
            block_bed = bed[by:by + block_size, bx:bx + block_size]
            if block_bed.any():
                spared = [n for n in candidates if n not in ROAD_SURFACES]
                gravel = masks.get("gravel")
                bed_only = False
                if gravel is not None and "gravel" in candidates:
                    off_bed = gravel[by:by + block_size, bx:bx + block_size][~block_bed]
                    bed_only = off_bed.size == 0 or int(off_bed.max()) <= threshold

                def _max(name):
                    if block_max is not None and name in order:
                        return int(block_max[order[name], detail["block_y"], detail["block_x"]])
                    return int(masks[name][by:by + block_size, bx:bx + block_size].max())

                # Cheapest first: a lawn (it merges into grass) or a faint
                # fringe; then the beds themselves; then a land cover that
                # holds ground in the block. Never a road while one is left.
                cheap = [n for n in spared if n in BED_MERGE_CHEAP or _max(n) <= BED_MERGE_FRINGE]
                if cheap:
                    candidates = cheap
                elif bed_only:
                    candidates = ["gravel"]
                elif spared:
                    candidates = spared
        if wet_bed is not None and len(candidates) > 1:
            if wet_bed[by:by + block_size, bx:bx + block_size].any():
                # The wet bed's gravel stays, and (as beside a building's
                # bed) no road loses its paint while a land cover can go.
                keep = [n for n in candidates if n != "gravel"] or candidates
                candidates = [n for n in keep if n not in ROAD_SURFACES] or keep
        on_cliff = (
            cliff is not None and has_rock
            and np.count_nonzero(cliff[by:by + block_size, bx:bx + block_size])
            >= CLIFF_BLOCK_MIN_FACES
        )
        if on_cliff:
            # Only roads beside it: they win over the rock, as on the ground.
            candidates = (
                [n for n in candidates if n in land_cover] or land_cover or ["rock"]
            )
            candidates.sort(key=lambda n: int(
                masks[n][by:by + block_size, bx:bx + block_size].sum()))

        for name in candidates:
            if block_max is not None and name in order:
                max_val = int(
                    block_max[order[name], detail["block_y"], detail["block_x"]]
                )
            else:
                max_val = int(
                    masks[name][by:by + block_size, bx:bx + block_size].max()
                )
            if max_val < min_max_val:
                min_max_val = max_val
                min_surface = name

        # #878: a little rock, stronger than it was, does not cost a block its
        # road or a building its bed. Of the two, the one with less paint goes,
        # as in the terrain import.
        if min_surface in ROAD_SURFACES and has_rock:
            block = np.s_[by:by + block_size, bx:bx + block_size]
            if masks["rock"][block].sum() < masks[min_surface][block].sum():
                min_surface = "rock"
        if min_surface:
            # Zero out the weakest surface in this block
            masks[min_surface][by:by + block_size, bx:bx + block_size] = 0
            if merged is not None:
                merged[min_surface] = merged.get(min_surface, 0) + 1
            logger.debug(
                f"Merged {min_surface} (max={min_max_val}) in block "
                f"({detail['block_x']}, {detail['block_y']})"
            )

    return masks


def faint_rock_gives_way(
    masks: dict[str, np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
) -> int:
    """#878: take the rock out of the blocks where the merge does not count it,
    in place. The blur of a cliff leaves traces of a few hundredths round it,
    and the terrain import gives any trace one of a block's five places: of
    too many surfaces it drops the one with the least paint, a road's too.
    ``fill_unpainted`` gives the ground back. Returns the blocks changed."""
    rock = masks.get("rock")
    if rock is None:
        return 0
    most = _block_max(rock, block_size)
    faint = np.argwhere((most > 0) & (most <= threshold))
    for by, bx in faint * block_size:
        rock[by:by + block_size, bx:bx + block_size] = 0
    return len(faint)


def leave_out_what_does_not_ship(masks: dict[str, np.ndarray]) -> int:
    """Empty the masks step 7 will not write and give their ground to another
    surface of the block (``fill_unpainted``). Returns the pixels filled."""
    for name, array in masks.items():
        if name != "grass" and not _mask_ships(array, array.size):
            array[:] = 0
    return fill_unpainted(masks)


def one_floor_in_full_blocks(
    masks: dict[str, np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
) -> int:
    """#749: in a block over the limit that holds both forest floors, give
    the smaller one's ground to the other, in place. Which floor lies under
    the trees matters less than the rock, shore or road the block merge would
    take out for it. Returns the blocks changed."""
    pine, leaf = masks.get("pine_floor"), masks.get("forest_floor")
    if pine is None or leaf is None:
        return 0
    found = check_block_saturation(masks, block_size, threshold)["details"]
    changed = 0
    for detail in found:
        if not {"pine_floor", "forest_floor"} <= set(detail["surface_names"]):
            continue
        by, bx = detail["block_y"] * block_size, detail["block_x"] * block_size
        a = pine[by:by + block_size, bx:bx + block_size]
        b = leaf[by:by + block_size, bx:bx + block_size]
        if int(a.sum()) < int(b.sum()):
            a, b = b, a
        a[:] = np.minimum(a.astype(np.uint16) + b, 255).astype(a.dtype)
        b[:] = 0
        changed += 1
    return changed


def _blocks_as_the_import_counts(shape: tuple[int, int], block_size: int):
    """For each row of blocks ``(rows, blocks, paint)``: its rows and each
    block's columns, with the one pixel round a block that the terrain import
    blends into it, and ``paint(mask)``, a mask's paint in each block."""
    height, width = shape
    left = np.maximum(np.arange(0, width, block_size) - 1, 0)
    right = np.minimum(np.arange(0, width, block_size) + block_size + 1, width)
    blocks = [slice(int(a), int(b)) for a, b in zip(left, right)]
    for top in range(0, height, block_size):
        rows = slice(max(top - 1, 0), min(top + block_size + 1, height))

        def paint(mask, rows=rows):
            total = np.concatenate(([0], mask[rows].sum(axis=0, dtype=np.int64).cumsum()))
            return total[right] - total[left]

        yield rows, blocks, paint


def one_floor_where_the_import_counts(
    masks: dict[str, np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    max_surfaces: int = MAX_SURFACES_PER_BLOCK,
) -> int:
    """#749: the same, after the merge, by the terrain import's own count.
    There a surface takes one of a block's places by any trace at all, and the
    import blends half a pixel over the block's edge, so the pixels round the
    block count, and change, too. Of too many it drops the surface with the
    least paint, a narrow road before a faint floor.

    Two full blocks side by side with a floor each both want the pixels
    between them: the one with the smallest road or shore comes last and gets
    them. A neighbour that this fills over the merge's limit
    (``one_floor_in_full_blocks``) takes them back: that limit always holds."""
    pine, leaf = masks.get("pine_floor"), masks.get("forest_floor")
    if pine is None or leaf is None:
        return 0
    others = [name for name in masks if name not in ("pine_floor", "forest_floor")]
    full: list[tuple[float, slice, slice]] = []
    for rows, blocks, paint in _blocks_as_the_import_counts(pine.shape, block_size):
        both = (paint(pine) > 0) & (paint(leaf) > 0)
        if not both.any():
            continue
        painted = {name: paint(masks[name]) for name in others}
        count = sum((p > 0).astype(np.int64) for p in painted.values())
        narrow = np.full(len(blocks), np.inf)
        for name in _NARROW_SURFACES:
            if name in painted:
                narrow = np.where(painted[name] > 0, np.minimum(narrow, painted[name]), narrow)
        for i in np.flatnonzero(both & (count + 2 > max_surfaces)):
            full.append((float(narrow[i]), rows, blocks[i]))
    changed = 0
    for _, rows, cols in sorted(full, key=lambda block: -block[0]):
        a, b = pine[rows, cols], leaf[rows, cols]
        if not a.any() or not b.any():
            continue                            # a neighbour settled it
        if int(a.sum()) < int(b.sum()):
            a, b = b, a
        a[:] = np.minimum(a.astype(np.uint16) + b, 255).astype(a.dtype)
        b[:] = 0
        changed += 1
    one_floor_in_full_blocks(masks, block_size)
    return changed


# What the brown ground of a fresh clear-cut takes the place of (#750): the
# grass there and its varieties.
_CLEARING_TAKES = ("grass", "meadow", "fell")


def _clearing_makes_room(at: dict[str, np.ndarray], step: int, threshold: int) -> bool:
    """The ``step``-th (of ``_CLEARING_STEPS``) thing a full block gives up
    for the brown ground in it, in place on ``at``, every mask of the block:

    0. surfaces too faint there for the merge to count, to the strongest;
    1. the tall-grass patches, to the grass;
    2. the tallest grass, if there is less of it than of the clearing;
    3. the grass left beside the clearing, on the same terms, to the clearing;
    4. the smaller of the two forest floors, to the other.

    Returns whether there was such a thing."""
    size = {name: int(mask.sum()) for name, mask in at.items()}

    def hand(giver: str, taker: str, only_less_than_clearing: bool = False) -> bool:
        if not size.get(giver) or taker not in at:
            return False
        if only_less_than_clearing and size[giver] >= size["clearing"]:
            return False
        at[taker] += at[giver]                  # the masks sum to 255
        at[giver][:] = 0
        return True

    if step == 0:
        faint = [name for name in at if size[name] and int(at[name].max()) <= threshold]
        if faint:
            names = [name for name in at if name not in faint]
            strongest = np.argmax([at[name] for name in names], axis=0)
            left = sum(at[name] for name in faint)
            for k, name in enumerate(names):
                at[name] += np.where(strongest == k, left, 0).astype(np.uint8)
            for name in faint:
                at[name][:] = 0
        return bool(faint)
    if step == 1:
        return hand("meadow", "grass")
    if step == 2:
        return hand("fell", "grass", True)
    if step == 3:
        return hand("grass", "clearing", True)
    return hand(*sorted(("pine_floor", "forest_floor"), key=lambda name: size.get(name, 0)))


_CLEARING_STEPS = 5


def brown_the_bare_clearings(
    masks: dict[str, np.ndarray],
    ground: Optional[np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    max_surfaces: int = MAX_SURFACES_PER_BLOCK,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
) -> int:
    """#750: hand the grass on ``ground`` (bool, the fresh clear-cuts) to the
    ``clearing`` surface, which is added to ``masks``.

    It must not cost a block a road, a shore or a rock. So by the merge's
    count a block may not go over the limit, and the terrain import, which
    counts any trace and the pixels round the block too, may drop no surface
    it kept before, but for the edge of grass or clearing next door. A block that would gives up
    optional ground (``_clearing_makes_room``); one that still would keeps its
    grass. Nothing is added when the mask would be too small to ship: that
    ground would have no paint at all. Returns the pixels changed."""
    if ground is None or not ground.any():
        return 0
    height, width = ground.shape
    takes = [masks[name] for name in _CLEARING_TAKES if name in masks]
    clearing = np.zeros(ground.shape, dtype=np.uint8)
    for mask in takes:
        np.add(clearing, mask, out=clearing, where=ground)

    def around(block):
        return tuple(slice(max(b * block_size - 1, 0), min((b + 1) * block_size + 1, n))
                     for b, n in zip(block, ground.shape))

    def neighbours(block):
        return [(r, c) for r in range(max(block[0] - 1, 0), block[0] + 2)
                for c in range(max(block[1] - 1, 0), block[1] + 2)
                if r * block_size < height and c * block_size < width]

    def surfaces(block):
        """Which surfaces it holds by the merge's count, and which the import
        drops by its own: those with the least paint, past the limit."""
        paint = {}
        merged = set()
        place = around(block)
        inside = tuple(slice(b * block_size, (b + 1) * block_size) for b in block)
        for name, mask in masks.items():
            total = int(mask[place].sum())
            if total:
                paint[name] = total
                if (mask[inside] > threshold).any():
                    merged.add(name)
        by_paint = sorted(paint, key=lambda name: -paint[name])
        return merged, set(by_paint[max_surfaces:])

    # The blocks with brown ground in them or in the pixels round them, and
    # those beside, which share those pixels: these can give something up. What
    # they do reaches one block further. All kept as they were, to go back to.
    wanted = set()
    for top, (rows, _, paint) in enumerate(_blocks_as_the_import_counts(ground.shape, block_size)):
        wanted.update((top, int(c)) for c in np.flatnonzero(paint(clearing)))
    beside = {block for near in wanted for block in neighbours(near)}
    before = {block: surfaces(block) for near in beside for block in neighbours(near)}
    kept = {block: {name: mask[around(block)].copy() for name, mask in masks.items()
                    if mask[around(block)].any()} for block in before}

    def put_back(block):
        for name, mask in masks.items():
            mask[around(block)] = kept[block].get(name, 0)
        clearing[around(block)] = 0             # not in ``masks`` before

    for mask in takes:
        mask[ground] = 0
    masks["clearing"] = clearing
    step = {block: 0 if block in beside else _CLEARING_STEPS for block in before}
    to_check = dict.fromkeys(sorted(beside))
    while to_check:
        block = next(iter(to_check))
        del to_check[block]
        merged, dropped = before[block]
        now_merged, now_dropped = surfaces(block)
        edges = {"clearing", *_CLEARING_TAKES} - now_merged
        if len(now_merged) <= max(len(merged), max_surfaces) and now_dropped <= dropped | edges:
            continue
        at = {name: mask[around(block)] for name, mask in masks.items()}
        gave = False
        while not gave and step[block] < _CLEARING_STEPS:
            gave = _clearing_makes_room(at, step[block], threshold)
            step[block] += 1
        if not gave:
            put_back(block)
        # Its edge is its neighbours' too. This ends: every block has so many
        # things to give up, and then goes back to what it was.
        to_check.update(dict.fromkeys(b for b in neighbours(block) if b in before))
    if not _mask_ships(clearing, clearing.size):
        for block in before:
            put_back(block)
        del masks["clearing"]
        return 0
    return int(np.count_nonzero(clearing))


# A mask ships (step 7) when this many pixels, 0.1 % of the map, are painted
# at MEANINGFUL_INTENSITY or more, or MIN_STRONG_SURFACE_PIXELS above
# STRONG_SURFACE_INTENSITY (#217: a road is thin).
MEANINGFUL_INTENSITY = 64


def _mask_ships(array: np.ndarray, total_pixels: int) -> bool:
    """Whether step 7 writes this mask (grass is always written)."""
    min_meaningful = max(1, total_pixels // 1000)
    if _count_pixels(lambda m: m >= MEANINGFUL_INTENSITY, array) >= min_meaningful:
        return True
    return _count_pixels(lambda m: m > STRONG_SURFACE_INTENSITY, array) >= MIN_STRONG_SURFACE_PIXELS


def fill_unpainted(
    masks: dict[str, np.ndarray],
    block_size: int = BLOCK_FACE_SIZE,
    threshold: int = BLOCK_SURFACE_THRESHOLD,
) -> int:
    """#688: give every pixel the masks leave short of 255 its shortfall.

    The importer fills a shortfall with the default layer, the map's most
    common surface (Crop_Field_01 on a farmland map), whatever stands round
    the pixel. The shortfall goes to the strongest surface at the pixel that
    its block counts already (over ``threshold``), else to the block's
    strongest surface, so no block gains a surface. The rock of a cliff does
    not spread over the ground beside it (#878): it takes a shortfall only
    where it has at least half the pixel, or is alone in the block. Returns
    the pixels filled; the masks are changed in place."""
    names = [n for n in masks if n != "concrete"]
    if not names:
        return 0
    total = np.zeros(next(iter(masks.values())).shape, dtype=np.uint16)
    for array in masks.values():
        total += array
    short = total < 255
    if not short.any():
        return 0
    rows, cols = np.nonzero(short)
    deficit = (255 - total[rows, cols]).astype(np.int32)
    vals = np.stack([masks[n][rows, cols] for n in names]).astype(np.int32)
    block_max = np.stack(_side_by_side(lambda n: _block_max(masks[n], block_size), names))
    br, bc = rows // block_size, cols // block_size
    counted = block_max[:, br, bc] > threshold
    if "rock" in names:
        i = names.index("rock")
        others = np.delete(counted, i, axis=0).any(axis=0)
        counted[i] &= (vals[i] >= 128) | ~others
    at_pixel = np.where(counted, vals, -1)
    in_block = np.where(counted, block_max[:, br, bc].astype(np.int32), -1)
    pick = np.where(at_pixel.max(axis=0) > 0, at_pixel.argmax(axis=0), in_block.argmax(axis=0))
    # A block with nothing counted in it (all of it short): the grass.
    nothing = ~counted.any(axis=0)
    if nothing.any() and "grass" in names:
        pick[nothing] = names.index("grass")
    for i, name in enumerate(names):
        sel = pick == i
        if sel.any():
            arr = masks[name]
            arr[rows[sel], cols[sel]] = (
                arr[rows[sel], cols[sel]].astype(np.int32) + deficit[sel]
            ).astype(arr.dtype)
    return int(rows.size)


# ---------------------------------------------------------------------------
# Coverage statistics
# ---------------------------------------------------------------------------

def compute_coverage_stats(
    masks: dict[str, np.ndarray], land: np.ndarray | None = None,
) -> dict:
    """
    Compute coverage statistics for each surface mask.

    Args:
        masks: Dict mapping surface name to uint8 mask array.

    Returns:
        Dict with per-surface stats and recommended default.
    """
    if not masks:
        return {}

    h, w = next(iter(masks.values())).shape
    total_pixels = h * w

    coverage = {}
    for name, mask in masks.items():
        dominant_pixels = _count_pixels(lambda m: m > 128, mask)
        any_pixels = _count_pixels(lambda m: m > 0, mask)
        mean_val = float(mask.mean())

        coverage[name] = {
            "percentage": round(dominant_pixels / total_pixels * 100, 1),
            "any_coverage_pct": round(any_pixels / total_pixels * 100, 1),
            "pixels_dominant": dominant_pixels,
            "pixels_any": any_pixels,
            "mean_value": round(mean_val, 1),
        }

    # Determine recommended default surface
    # The default should be the surface with the highest coverage. #695:
    # on ``land`` when given: the bed under a lake is not the map's ground.
    if land is not None:
        on_land = {
            name: _count_pixels(lambda m, on: (m > 128) & on, mask, land)
            for name, mask in masks.items()
        }
        recommended_default = max(on_land, key=on_land.get)
    else:
        recommended_default = max(coverage, key=lambda k: coverage[k]["percentage"])

    # Override: for mountain terrains, use rock if it's significant
    rock_pct = coverage.get("rock", {}).get("percentage", 0)
    grass_pct = coverage.get("grass", {}).get("percentage", 0)

    if rock_pct > 40:
        recommended_default = "rock"
    elif grass_pct > 50:
        recommended_default = "grass"

    return {
        "per_surface": coverage,
        "recommended_default": recommended_default,
        "recommended_default_material": SURFACE_MATERIAL_MAP.get(
            recommended_default, "Grass_02.emat"
        ),
    }


# ---------------------------------------------------------------------------
# Helper: generate slope mask
# ---------------------------------------------------------------------------

def generate_slope_mask(elevation: np.ndarray, cell_size_m: float = 2.0) -> np.ndarray:
    """
    Generate slope angle mask from DEM.

    Returns array of slope angles in degrees.

    A strip of rows at a time: over the whole map the two gradients, their
    squares, the sum, the root and the angle were nine rasters beside the
    result.
    """
    h, w = elevation.shape

    def slope_of(r0, r1):
        # The gradient reads the row above and the row below; the map's own
        # first and last row get its one-sided difference, as they did.
        top, bottom = max(0, r0 - 1), min(h, r1 + 1)
        dy, dx = np.gradient(elevation[top:bottom], cell_size_m)
        dy, dx = dy[r0 - top:r1 - top], dx[r0 - top:r1 - top]
        slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
        return np.degrees(slope_rad)

    slope_deg = np.empty((h, w), dtype=slope_of(0, 1).dtype)

    def strip(r0, r1):
        slope_deg[r0:r1] = slope_of(r0, r1)

    for_row_strips(h, strip_rows(w, 48), strip)
    return slope_deg


# ---------------------------------------------------------------------------
# Helper: rasterization wrappers
# ---------------------------------------------------------------------------

def _rasterize_polygons(
    features: dict | None,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    filter_tags: dict[str, list[str]] | None = None,
) -> np.ndarray:
    """
    Fast polygon rasterization wrapper.
    Returns a boolean mask (True where polygons exist).
    """
    if not features or not features.get("features"):
        return np.zeros((height, width), dtype=bool)

    mask = rasterize_features_to_mask(
        features, width, height, bounds,
        filter_tags=filter_tags,
    )
    return mask.astype(bool)


def river_bed_scale(
    river_bed: dict | None,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
) -> np.ndarray | None:
    """#677: per mask cell of the wet channel, its water's share of
    RIVER_BED_FULL_WIDTH_M (0..1): the share of the full gravel fringe and
    fade it gets past the bed. Each segment of a feature's ``line`` with its
    two points' ``widths`` (else the feature's ``width_m``), rasterised in
    0.5 m steps; the widest water wins a shared cell. None when all of it is
    that wide or has no width."""
    from shapely.geometry import LineString, mapping

    from config.river_banks import RIVER_BED_FULL_WIDTH_M
    from config.rivers import RIVER_BED_MARGIN_M

    groups: dict[float, list] = {}
    for f in (river_bed or {}).get("features") or []:
        props = f.get("properties") or {}
        line, widths, wm = props.get("line"), props.get("widths"), props.get("width_m")
        if wm is None:
            continue
        if not line or len(line) < 2:
            key = min(round(float(wm) * 2.0) / 2.0, RIVER_BED_FULL_WIDTH_M)
            groups.setdefault(key, []).append(f)
            continue
        for i in range(len(line) - 1):
            seg_w = (
                (float(widths[i]) + float(widths[i + 1])) / 2.0
                if widths and len(widths) == len(line) else float(wm)
            )
            poly = LineString(line[i:i + 2]).buffer(
                seg_w / 2.0 + RIVER_BED_MARGIN_M, cap_style="flat",
            )
            if not poly.is_empty:
                key = min(round(seg_w * 2.0) / 2.0, RIVER_BED_FULL_WIDTH_M)
                groups.setdefault(key, []).append(
                    {"type": "Feature", "geometry": mapping(poly), "properties": {}})
    if not groups or max(groups) >= RIVER_BED_FULL_WIDTH_M and len(groups) == 1:
        return None
    scale = np.ones((height, width), dtype=np.float32)
    # Widest first: a cell two segments share takes the wider water's.
    narrow = np.zeros((height, width), dtype=bool)
    for wm in sorted(groups, reverse=True):
        cells = _rasterize_polygons(
            {"type": "FeatureCollection", "features": groups[wm]}, bounds, width, height,
        ) & ~narrow
        scale[cells] = min(max(wm, 0.5) / RIVER_BED_FULL_WIDTH_M, 1.0)
        narrow |= cells
    # The bed's own raster (one polygon per stretch) can take a cell more at
    # an edge than these segments: such a cell takes its nearest segment's
    # share, not the full fringe.
    # Only cells within two cells of a segment are read: tile by tile, not
    # one transform of the rivers' whole box (services.utils.tiles). A cell
    # filled is never a segment's own, so no tile reads what another writes.
    from services.utils.tiles import edt_tiles

    def fill_edge(rows, cols, dist, ir, ic):
        if ir is None:
            return
        fill = (dist > 0) & (dist <= 2.0)
        if fill.any():
            scale[rows, cols][fill] = scale[ir[fill], ic[fill]]

    edt_tiles(narrow, 3.0, fill_edge, invert=True, indices=True)
    return scale


# The water types whose polygons have a shore: standing water, and a river,
# canal or stream drawn as an area (#315), whose bed and banks are painted
# like a lake's.
SHORE_WATER_TYPES = (
    "lake", "pond", "reservoir", "water", "river", "canal", "stream", "rapids",
)


def shore_water_polygons(water: dict | None) -> dict:
    """The water polygons the shoreline is painted around. Polygons only:
    the centre lines of rivers and streams share their water_type and are
    not shore."""
    return {
        "type": "FeatureCollection",
        "features": [
            f for f in (water or {}).get("features", []) or []
            if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")
            and (f.get("properties") or {}).get("water_type") in SHORE_WATER_TYPES
        ],
    }


# #391: the sea's shore. Wider than a lake's (owner, 2026-12-12): full sand
# from the waterline out to SEA_SAND_WIDTH_M, fading to nothing over the
# next SEA_SAND_FADE_M, with the water-edge ring centred where it ends.
SEA_SAND_WIDTH_M = 20.0
SEA_SAND_FADE_M = 10.0


def _sea_to_faces(sea_mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """The heightmap step's sea mask at the masks' face resolution: a face is
    sea when at least two of its four corners are."""
    return _vertices_to_faces(sea_mask, shape, min_corners=2)


def _vertices_to_faces(
    mask: np.ndarray | None, shape: tuple[int, int], min_corners: int,
) -> np.ndarray:
    """A mask of the heightmap step at the masks' face resolution.

    It comes at vertex resolution (N+1), the shape of the elevation array;
    a face is set when at least ``min_corners`` of its four corners are. Any
    other shape is resampled nearest-neighbour.
    """
    h, w = shape
    if mask is None:
        return np.zeros((h, w), dtype=bool)
    sea = np.asarray(mask).astype(bool)
    if sea.shape == (h, w):
        return sea
    if sea.shape == (h + 1, w + 1):
        corners = (
            sea[:-1, :-1].astype(np.uint8) + sea[1:, :-1] + sea[:-1, 1:] + sea[1:, 1:]
        )
        return corners >= min_corners
    zoomed = ndimage.zoom(
        sea.astype(np.uint8), (h / sea.shape[0], w / sea.shape[1]), order=0,
    )
    out = np.zeros((h, w), dtype=bool)
    zh, zw = min(h, zoomed.shape[0]), min(w, zoomed.shape[1])
    out[:zh, :zw] = zoomed[:zh, :zw].astype(bool)
    return out


def _distance_to(target: np.ndarray) -> np.ndarray | None:
    """Distance in pixels from every pixel to the nearest ``target`` pixel,
    or None when there is no target. ``parallel_edt`` does not count the
    array border as background (#202), so no shore appears along a map edge.
    """
    if not target.any():
        return None
    return parallel_edt(~target.astype(bool)).astype(np.float32)


def _sea_polygons(water: dict | None) -> dict:
    """A provider's sea drawn as an area (Lantmäteriet "Hav", objekttyp 2631,
    arrives as ``water_type: coastline`` polygons)."""
    return {
        "type": "FeatureCollection",
        "features": [
            f for f in (water or {}).get("features", []) or []
            if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")
            and (f.get("properties") or {}).get("water_type") == "coastline"
        ],
    }


def _features_of_type(collection: dict | None, types) -> dict:
    """The features of ``collection`` whose ``type`` is in ``types``."""
    wanted = set(types)
    return {
        "type": "FeatureCollection",
        "features": [
            f for f in (collection or {}).get("features", []) or []
            if (f.get("properties") or {}).get("type") in wanted
        ],
    }


# #450: the type a cut farmland polygon is given in the copy the masks
# rasterise. Not a fetched type, so nothing else ever sees it.
CROP_CUT_TYPE = "farmland_cut"


def field_surfaces(
    farmland: np.ndarray,
    fields: dict | None,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    farmland_cut: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(crop, row_crop)`` once Jordbruksverket's fields have their say (#394 C2).

    ``farmland`` is the crop land Marktäcke or OSM mapped. A crop parcel
    decides what its ground is, a field block decides where no parcel does,
    and the mapped farmland is left only where neither does: a ley parcel or
    a pasture block takes the field away (grass is the complement), and a
    block nobody mapped as farmland adds one. Without fields the farmland is
    returned as it came, and row_crop is empty.

    ``farmland_cut`` (#450) is mapped farmland whose crop is cut: stubble,
    the row_crop surface, wherever the mapped farmland is left.
    """
    crop = farmland.copy()
    cut = np.zeros_like(farmland) if farmland_cut is None else farmland_cut
    if not fields or not fields.get("features"):
        return crop, cut.copy()
    row_crop = np.zeros_like(farmland)
    crop[:] = False
    claimed = np.zeros_like(farmland)
    for level in FIELD_LEVELS:
        free = ~claimed
        crop |= _rasterize_polygons(
            fields, bounds, width, height,
            filter_tags={"type": [field_type(level, "crop")]},
        ) & free
        row_crop |= _rasterize_polygons(
            fields, bounds, width, height,
            filter_tags={"type": [field_type(level, "row_crop")]},
        ) & free
        claimed |= _rasterize_polygons(
            fields, bounds, width, height,
            filter_tags={"type": [field_type(level, c) for c in FIELD_CLASSES]},
        )
    crop |= farmland & ~claimed
    row_crop |= cut & ~claimed
    return crop, row_crop


def road_margin_width_m(feature: dict) -> float:
    """Full width, centre line to centre line of the strip, of the ground a
    crop field keeps off along a road (#430): the built road, its level bed,
    its ditch where it has one (#332), and FIELD_MARGIN_ROAD_M of grass."""
    props = feature.get("properties") or {}
    side = ROAD_BED_MARGIN_M + FIELD_MARGIN_ROAD_M
    if props.get(ROAD_DITCH_PROP):
        side += ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M
    return feature_built_width_m(feature) + 2.0 * side


def has_road_verge(feature: dict) -> bool:
    """Whether a road gets a grass verge through a forest (#453): every road
    built at least ROAD_VERGE_MIN_BUILT_WIDTH_M wide. A trail runs through
    the forest floor, and so does a foot or cycle path or a tractor road at
    any width (#637, ROAD_NO_VERGE_KINDS)."""
    if (feature.get("properties") or {}).get(ROAD_KIND_PROP) in ROAD_NO_VERGE_KINDS:
        return False
    return feature_built_width_m(feature) >= ROAD_VERGE_MIN_BUILT_WIDTH_M


def path_strip_zone(
    roads: dict, bounds: tuple[float, float, float, float], width: int, height: int,
    cell_size_m: float, painted=None,
) -> tuple[np.ndarray, dict]:
    """The ground between a road and a foot or cycle path running along it
    (#637, ``services.path_strips``): grass, whatever the land cover says
    (owner, 2026-12-19). ``painted(feature)``: whether the feature is on the
    ground at all (not a deck, not a tunnel). Returns the cells and
    ``{"strips", "length_m"}``."""
    from services.path_strips import StripLine, find_path_strips, rasterize_polygons

    west, south, east, north = bounds
    zone = np.zeros((height, width), dtype=bool)
    stats = {"strips": 0, "length_m": 0.0}
    if east <= west or north <= south:
        return zone, stats
    kx = width * cell_size_m / (east - west)
    kz = height * cell_size_m / (north - south)
    lines = []
    for feature in (roads or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") != "LineString" or len(coords) < 2:
            continue
        if ROAD_SURFACE_PROP not in props or (painted is not None and not painted(feature)):
            continue
        arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
        lines.append(StripLine(
            (arr[:, 0] - west) * kx, (north - arr[:, 1]) * kz,
            feature_built_width_m(feature),
            path=props.get(ROAD_KIND_PROP) == ROAD_KIND_FOOT_CYCLE,
            ditch=bool(props.get(ROAD_DITCH_PROP)),
        ))
    strips = find_path_strips(lines)
    if not strips:
        return zone, stats
    zone = rasterize_polygons(
        [s.strip for s in strips], (height, width),
        lambda x, z: (x / cell_size_m, z / cell_size_m),
    )
    stats = {"strips": len(strips), "length_m": round(sum(s.length_m for s in strips), 1)}
    return zone, stats


def road_verge_keep(verge_zone: np.ndarray) -> np.ndarray:
    """The share of a forest floor that is kept beside the roads (#453): none
    in ``verge_zone`` (the road, its bed and ditch and the grass strip, as
    the field margin draws it), half on the cell beside it, all beyond. The
    share taken goes to grass, the complement of the masks."""
    return 1.0 - road_paint_mask(verge_zone)


def corridor_heath_patches(conifer_corridor: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Where a power line's corridor through coniferous forest is heather
    (#636): patches of ``CORRIDOR_HEATH_PATCH_M`` grain covering
    ``CORRIDOR_HEATH_SHARE`` of ``conifer_corridor`` (a boolean mask). The
    rest of the corridor is tall grass."""
    out = np.zeros(conifer_corridor.shape, dtype=bool)
    rows, cols = np.nonzero(conifer_corridor)
    if not rows.size or CORRIDOR_HEATH_SHARE <= 0:
        return out
    from services.forest_planter import patch_field

    field = patch_field(cols * cell_size_m, rows * cell_size_m, CORRIDOR_HEATH_PATCH_M,
                        CORRIDOR_HEATH_SEED)
    pick = field >= np.quantile(field, 1.0 - CORRIDOR_HEATH_SHARE)
    out[rows[pick], cols[pick]] = True
    return out


def field_margin(
    crop: np.ndarray,
    row_crop: np.ndarray,
    forest: np.ndarray,
    road_zone: np.ndarray,
    cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Take the grass strip off the crop fields (#430).

    No crop within FIELD_MARGIN_FOREST_M of a forest pixel, nor in
    ``road_zone`` (the road, its bed and ditch and the road strip, drawn by
    the caller with ``road_margin_width_m``). The pixels taken become grass:
    grass is the complement of the masks. A field (a connected patch of crop
    and row crop) of at least FIELD_MARGIN_MIN_FIELD_M2 that would lose more
    than FIELD_MARGIN_MAX_LOSS of its area keeps its whole outline.

    Returns the new ``(crop, row_crop)`` and the numbers for metadata.json.
    """
    fields = crop | row_crop
    stats = {
        "forest_m": FIELD_MARGIN_FOREST_M,
        "road_m": FIELD_MARGIN_ROAD_M,
        "crop_px_before": int(fields.sum()),
        "crop_px_after": int(fields.sum()),
        "area_lost_m2": 0.0,
        "fields_kept_whole": 0,
    }
    if not fields.any():
        return crop, row_crop, stats
    margin = road_zone.astype(bool).copy()
    forest_distance = _distance_to(forest)
    if forest_distance is not None:
        margin |= forest_distance <= FIELD_MARGIN_FOREST_M / cell_size_m
    lost = fields & margin
    if lost.any():
        labels, n = ndimage.label(fields)
        size = np.bincount(labels.ravel(), minlength=n + 1)
        gone = np.bincount(labels[lost], minlength=n + 1)
        whole = (gone > FIELD_MARGIN_MAX_LOSS * np.maximum(size, 1)) & (
            size * cell_size_m ** 2 >= FIELD_MARGIN_MIN_FIELD_M2
        )
        whole[0] = False
        stats["fields_kept_whole"] = int(whole.sum())
        take = lost & ~whole[labels]
        crop = crop & ~take
        row_crop = row_crop & ~take
    after = int((crop | row_crop).sum())
    stats["crop_px_after"] = after
    stats["area_lost_m2"] = round((stats["crop_px_before"] - after) * cell_size_m ** 2, 1)
    return crop, row_crop, stats


def _wetland_polygons(water: dict | None, kept_open_only: bool = False) -> dict:
    """Wetland areas (OSM natural=wetland, Lantmäteriet sankmark). With
    ``kept_open_only``, only the subtypes kept free of trees (#316)."""
    return {
        "type": "FeatureCollection",
        "features": [
            f for f in (water or {}).get("features", []) or []
            if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")
            and (f.get("properties") or {}).get("water_type") == "wetland"
            and (
                not kept_open_only
                or (f.get("properties") or {}).get("wetland") in WETLAND_KEPT_OPEN
            )
        ],
    }


def carved_water_banks(
    water: dict | None,
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    cell_size_m: float,
) -> np.ndarray:
    """The ground the water levelling carved, with its banks (#411).

    The heightmap step lowers every lake, pond, reservoir and wetland polygon
    into a bowl and blends ``LAKE_SHORE_BLEND_PX`` of land beyond it toward
    the water surface; it cuts rivers and streams with a bank of
    ``FLOW_BANK_PX``. Those walls are 25-58 degrees on flat farmland, steep
    enough for the slope-rock rule, and they are the pipeline's own work, not
    a cliff. The same polygons and lines as the heightmap step, widened by
    the wider of the two banks plus one pixel for the half-pixel offset
    between the heightmap's vertices and the masks' faces.
    """
    water = water or {"type": "FeatureCollection", "features": []}
    if not water.get("features"):
        return np.zeros((height, width), dtype=bool)
    carved = (
        rasterize_features_to_mask(
            water, width, height, bounds, filter_tags=STANDING_WATER_TAGS,
        ).astype(bool)
        | rasterize_features_to_mask(
            water, width, height, bounds, filter_tags={"water_type": ["wetland"]},
        ).astype(bool)
        | _rasterize_flowing_area_mask(water, width, height, bounds)
        | _rasterize_river_mask(water, width, height, bounds, cell_size_m).astype(bool)
    )
    if not carved.any():
        return carved
    bank_px = max(LAKE_SHORE_BLEND_PX, FLOW_BANK_PX) + 1
    return ndimage.binary_dilation(carved, iterations=bank_px)


# ---------------------------------------------------------------------------
# Step 3 of generate_surface_masks: its pixel-by-pixel rules, a tile at a time
# ---------------------------------------------------------------------------
#
# The distance transforms and the blur of step 3 work on the whole map; the
# statements between them are run through ``in_tiles``.

def _above_the_treeline(tile: _Tile) -> None:
    # Bare ground from the treeline (``treeline_m``) up, all of it 200 m above.
    tile.treeline = np.clip((tile.elevation - tile.treeline_m) / 200.0, 0.0, 1.0)


def _covers_yield_to_the_wetland(tile: _Tile) -> None:
    # A bog mapped inside a heath, a fell or a meadow is the more specific
    # polygon (on a Danish heath map wetland came out 39% against heath 58%).
    for cover in (tile.heath, tile.fell, tile.meadow):
        cover *= 1.0 - tile.wetland


def _rock_before_the_blur(tile: _Tile) -> None:
    # Steep slopes are rock, but not the banks the water levelling and the
    # road bed carved (#411, #434, #605): taken out before the blur, so a
    # carved wall does not bleed rock onto the land beside it either. Above
    # the treeline the ground is rock where no land cover polygon says what
    # it is (#391).
    cover_claim = np.maximum.reduce([tile.heath, tile.fell, tile.meadow, tile.wetland])
    rock = slope_ramp_mask(tile.slope, start_deg=25.0, full_deg=40.0)
    rock[tile.carved_banks] = 0.0
    if getattr(tile, "has_walls", False):
        # #878: a wall that was there before the water was carved is rock down
        # to the shore. As steep as the source has it: a bank cut into a
        # hillside is no cliff. The road beds and the dams stay out of it.
        wall = slope_ramp_mask(
            np.minimum(tile.slope, tile.natural_walls), start_deg=25.0, full_deg=40.0,
        )
        wall[tile.earthworks] = 0.0
        rock = np.maximum(rock, wall)
    else:
        wall = rock
    tile.wall = wall.astype(np.float32)
    tile.rock = np.maximum(rock, tile.treeline * (1.0 - cover_claim))


def _sand_by_the_sea(tile: _Tile) -> None:
    if tile.has_sea:
        # #391: the sea's shore, full sand to SEA_SAND_WIDTH_M and fading
        # over SEA_SAND_FADE_M beyond.
        sea_sand = np.clip(
            (tile.sea_sand_px + tile.sea_fade_px - tile.sea_distance) / tile.sea_fade_px, 0.0, 1.0,
        )
        tile.ring = np.maximum(tile.ring, sea_sand)
    # A shore that is mapped as rock is a rocky shore.
    tile.ring *= tile.not_rock_cover


def _water_edge_by_the_sea(tile: _Tile) -> None:
    if tile.has_sea:
        # #391: the ring beyond the sea's sand, at most 0.7 like a lake's.
        centre = tile.sea_sand_px + tile.sea_fade_px
        sea_edge = 0.7 * np.clip(
            1.0 - np.abs(tile.sea_distance - centre) / tile.sea_fade_px, 0.0, 1.0,
        )
        tile.ring = np.maximum(tile.ring, sea_edge)
    tile.ring = tile.ring * tile.not_rock_cover


def _floor_below_the_treeline(tile: _Tile) -> None:
    # A forest floor thins out over the treeline's 200 m, and beside the
    # roads it keeps ``road_verge_keep``'s share (#453).
    tile.floor *= (1.0 - tile.treeline)
    tile.floor *= tile.verge_keep


# ---------------------------------------------------------------------------
# Step 4 of generate_surface_masks: who gets the ground, a tile at a time
# ---------------------------------------------------------------------------
#
# Each function below is one rule of step 4, the whole-map statements it was
# in ``_generate_surface_masks`` written for a tile (``in_tiles``): in the
# same order, with the same operations, so the masks are the same to the last
# bit. ``share_the_ground`` runs them as one pass over the rasters.

# The masks that share a pixel's ground, in the order they are normalised
# (the order of the additions in a pixel's total) and counted in a block.
_SHARING = (
    "rock", "forest", "pine", "asphalt", "gravel", "crop", "dirt", "sand", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop", "lawn",
)
# Nothing but the bed is painted on water.
_OFF_WATER = (
    "rock", "forest", "pine", "asphalt", "gravel", "crop", "dirt", "sand", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop", "lawn", "yard_asphalt", "yard_dirt",
    "bed", "site_gravel", "site_sand",
)
# The land cover a road clears under itself, a cliff, a lawn, and a bunker.
_UNDER_ROAD = (
    "rock", "forest", "pine", "crop", "sand", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop", "lawn",
)
_UNDER_ROCK = (
    "forest", "pine", "crop", "sand", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop",
)
_UNDER_LAWN = (
    "rock", "forest", "pine", "crop", "sand", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop",
)
_UNDER_SITE_SAND = (
    "rock", "forest", "pine", "crop", "water_edge",
    "heath", "fell", "meadow", "wetland", "row_crop", "lawn",
)


def _present_in_blocks(tile: _Tile) -> list[np.ndarray]:
    """What ``_room_in_blocks`` counts in a block: the sharing masks, and
    the grass, which is everywhere. With ``one_floor`` (#749: the kinds of
    forest lay two floors in one outline) the two count as one: in a block
    that comes out too full, ``one_floor_in_full_blocks`` makes them one."""
    present = [getattr(tile, name) for name in _SHARING]
    if tile.one_floor:
        present = [getattr(tile, name) for name in _SHARING if name not in ("forest", "pine")]
        present.append(np.minimum(tile.forest + tile.pine, 1.0))
    return present + [np.ones(tile.water.shape, dtype=np.float32)]


def _optional_paints(tile: _Tile) -> None:
    """Whether the map has a gravel site, a sand site and a river bank's
    grass at all: what ``.any()`` of each said on the whole map, the sites
    after the water was cleared off them."""
    land = ~tile.water
    tile.site_gravel_tiles = int(np.any(tile.site_gravel, where=land))
    tile.site_sand_tiles = int(np.any(tile.site_sand, where=land))
    tile.river_bank_tiles = int(tile.river_bank.any())


def _clear_the_water(tile: _Tile) -> None:
    # Zero all surface masks on water pixels, then paint the bed below.
    # #391: the sea too. It was painted before (grass, or rock on the
    # carved shelf's slope) because only lake polygons were "water" here.
    # #695/#688: the water does not hide what grows under it. Left at 0, a
    # pixel took the import's default layer, the map's most common surface:
    # Crop_Field_01 on a farmland map, so wheat stood in the lakes. The bed
    # under standing water, river areas and the sea is the clutter-free
    # gravel of the stream beds (Pebbles_01, #569), and vanilla's own river
    # beds are stony (config.river_banks).
    if not tile.water.any():
        return
    for name in _OFF_WATER:
        getattr(tile, name)[tile.water] = 0
    tile.bed[tile.water] = 1.0


def _yards_and_beds_join_the_roads(tile: _Tile) -> None:
    # #428: a yard is the building's, but a road keeps its own surface
    # through it: an asphalt yard does not repaint a gravel or a dirt road,
    # nor a dirt yard an asphalt or gravel one. What is left of the yard is
    # added to the road surface of its kind, so it wins its ground over the
    # land cover below just as a road does (#271), and over a lawn.
    tile.yard_asphalt *= 1.0 - np.maximum(tile.gravel, tile.dirt)
    tile.yard_dirt *= 1.0 - np.maximum(tile.asphalt, tile.gravel)
    tile.asphalt = np.maximum(tile.asphalt, tile.yard_asphalt)
    tile.dirt = np.maximum(tile.dirt, tile.yard_dirt)
    # #549: the gravel bed joins the gravel the same way. An asphalt or dirt
    # road, or a neighbour's paved or dirt yard, keeps its own ground through
    # it; over everything else (the lawn, the land cover) it wins as a road
    # does, below.
    tile.bed *= 1.0 - np.maximum(tile.asphalt, tile.dirt)
    tile.gravel = np.maximum(tile.gravel, tile.bed)
    # For the block merge: a building's bed (ROAD_SURFACES), and the wet bed
    # under water and in the channel, whose gravel stays (#688).
    tile.bed_cells = (tile.bed > 0.0) & tile.merge_bed & ~tile.water
    tile.wet_bed_cells = tile.river_bed | tile.water
    # #565: a gravel car park or court the same way, but it is not a bed.
    if tile.has_site_gravel:
        tile.site_gravel *= 1.0 - np.maximum(tile.asphalt, tile.dirt)
        tile.gravel = np.maximum(tile.gravel, tile.site_gravel)
    # #605: the dam's top, gravel over the land cover as a road is.
    if tile.has_crest:
        tile.gravel = np.maximum(tile.gravel, tile.crest.astype(np.float32))


def _river_bank_grass(tile: _Tile) -> None:
    # #600: the tall wild grass along a river's bank (Grass_03, the meadow
    # surface), sharing the ground with the land cover there. Optional, like
    # the #449 grass: only in a block that holds the surface already or has
    # room for one more. Added before the roads take their footprint, so a
    # road, a yard or a lawn keeps its own ground.
    if not tile.has_river_bank:
        return
    tile.river_bank[tile.water] = 0.0
    bank_room = _room_in_blocks(
        _present_in_blocks(tile),
        [(tile.river_bank, np.maximum(tile.meadow, tile.wetland))],
    )[0]
    tile.river_bank = tile.river_bank * bank_room
    tile.meadow = np.maximum(tile.meadow, tile.river_bank)


def _power_corridor_floor(tile: _Tile) -> None:
    # #636: the floor of a power line's corridor through forest. Tall wild
    # grass (the meadow surface) instead of forest floor, with heather in
    # patches where the forest is coniferous; only inside the forest
    # outlines, so open ground under a line keeps what it had. Optional like
    # the bank's grass: where a block has no room for the surface the forest
    # floor stays. Before the roads take their footprint, so a road through
    # the corridor keeps its own ground.
    if not tile.has_corridor:
        return
    floor = np.clip(tile.forest + tile.pine, 0.0, 1.0)
    wants = [tile.corridor * ~tile.heather, tile.corridor * tile.heather]
    room = _room_in_blocks(
        _present_in_blocks(tile),
        [(wants[0] * floor, tile.meadow), (wants[1] * floor, tile.heath)],
    )
    # A heather patch with no room for heath is tall grass where that
    # has room. Only the forest floor's own share of a cell is repainted:
    # a yard, a verge or a clearing that lies inside a forest outline is
    # not forest floor and stays what it is, and the masks keep their sum.
    share_meadow = wants[0] * room[0] + wants[1] * ~room[1] * room[0]
    share_heath = wants[1] * room[1]
    painted = share_meadow + share_heath
    # Kept as rasters: their sums are the corridor's figures, and a float
    # sum is the whole map's, in its order.
    tile.to_meadow = share_meadow * floor
    tile.to_heath = share_heath * floor
    tile.forest *= 1.0 - painted
    tile.pine *= 1.0 - painted
    tile.meadow = np.clip(tile.meadow + tile.to_meadow, 0.0, 1.0)
    tile.heath = np.clip(tile.heath + tile.to_heath, 0.0, 1.0)
    tile.corridor_kept = (tile.corridor - painted).clip(min=0.0) * floor


def _outcrops_take_their_room(tile: _Tile) -> None:
    # #878: the rock patches of the weaker classes are optional, like the tall
    # grass of a river bank: in a full block the land cover stays as it was.
    if not tile.has_rock_ground or not tile.rock_patch.any():
        return
    room = _room_in_blocks(_present_in_blocks(tile), [(tile.rock_patch, tile.rock)])[0]
    tile.rock_patch *= room
    tile.rock_patch[tile.water] = 0.0
    tile.rock = np.maximum(tile.rock, tile.rock_patch)
    under_patch = 1.0 - tile.rock_patch
    for name in _UNDER_ROCK:
        cover = getattr(tile, name)
        cover *= under_patch


def _rock_wins_its_ground(tile: _Tile) -> None:
    # #878: a cliff and mapped bare rock win their ground over the land cover,
    # as a road does (#271). Normalised against a forest floor at full weight,
    # rock was at most half of a wall. Before the roads, the lawns and the
    # bunkers, which then take theirs from the rock too.
    if not tile.has_rock_ground or not tile.rock_ground.any():
        return
    under_rock = 1.0 - tile.rock_ground
    for name in _UNDER_ROCK:
        cover = getattr(tile, name)
        cover *= under_rock


def _mark_the_cliffs(tile: _Tile) -> None:
    # #878, for the block merge: the faces where the rock holds the ground it
    # won, no road, lawn or water having taken it.
    if tile.has_rock_ground:
        tile.cliff_cells = (tile.rock_ground >= 0.5) & (tile.rock >= 0.5) & ~tile.water


def _roads_win_their_footprint(tile: _Tile) -> None:
    # Roads win their own footprint (#271). Land cover is cleared under a road
    # in proportion to the road's weight there, before the normalisation
    # below. Without this a gravel road through a forest kept pine floor at
    # 1.0 on its centreline and normalisation split the pixel 0.44 gravel /
    # 0.56 pine floor — the road was a minority surface on its own line. Every
    # land-cover mask competes, not just forest: crop, rock, sand and the water
    # edge all did the same. Roads still share a pixel with each other at
    # junctions, proportionally, as before.
    road_cover = np.maximum(np.maximum(tile.asphalt, tile.gravel), tile.dirt)
    tile.under_road = 1.0 - road_cover
    for name in _UNDER_ROAD:
        cover = getattr(tile, name)
        cover *= tile.under_road


def _lawns_win_the_land_cover(tile: _Tile) -> None:
    # #428: the lawn wins its ground over the land cover (a forest, a field
    # or a meadow mapped up to the house) as a road does; the road and the
    # yards have already taken theirs from it.
    # Where there is no lawn the factor is 1.0 and ``cover * 1.0`` is
    # ``cover``: a tile without lawn is left alone, as a map without was.
    if not tile.lawn.any():
        return
    under_lawn = 1.0 - tile.lawn
    for name in _UNDER_LAWN:
        cover = getattr(tile, name)
        cover *= under_lawn


def _site_sand_wins(tile: _Tile) -> None:
    # #565: a bunker, or a beach-volleyball court, is sand over everything but
    # a road: over the fairway round it as much as over the land cover.
    if not tile.has_site_sand:
        return
    tile.site_sand *= tile.under_road
    under_sand = 1.0 - tile.site_sand
    for name in _UNDER_SITE_SAND:
        cover = getattr(tile, name)
        cover *= under_sand
    tile.sand = np.maximum(tile.sand, tile.site_sand)


def _normalise_and_leave_the_grass(tile: _Tile) -> None:
    # Normalise the non-grass masks where they sum to more than 1, and take
    # the grass as the complement (``normalize_with_grass``).
    stack, tile.grass = _normalise_part([getattr(tile, name) for name in _SHARING], tile.water)
    for i, name in enumerate(_SHARING):
        setattr(tile, name, stack[..., i])


def _count_river_paint(tile: _Tile) -> None:
    # #600: cells where the bed's fringe or the bank's tall grass took at
    # least half the ground.
    if tile.has_river_paint:
        tile.fringe_cells = int(((tile.bed >= 0.5) & ~tile.bed_binary).sum())
    if tile.has_river_bank:
        tile.grass_cells = int((tile.river_bank >= 0.5).sum())


def share_the_ground(
    rasters: dict[str, np.ndarray],
    has_river_paint: bool,
    spill: "RasterSpill | None" = None,
    one_floor: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Step 4 of the surface masks, from the soft-edged masks to the masks
    that share every land pixel (they sum to 1 with the grass), in one pass
    over the map.

    ``rasters``, by name: the float masks ``_SHARING``, ``yard_asphalt``,
    ``yard_dirt``, ``bed``, ``site_gravel``, ``site_sand``, ``river_bank``;
    the boolean ``water``, ``merge_bed``, ``river_bed``, ``bed_binary``,
    ``crest``; and, on a map with a power line's corridor through forest,
    the float ``corridor`` and the boolean ``heather``; and the float
    ``rock_ground`` and ``rock_patch`` (#878), the share of the rock that wins
    its ground over the land cover everywhere, and where a block has room.
    They are changed in place (``in_tiles``).

    Returns the rasters after, with ``grass``, ``bed_cells`` and
    ``wet_bed_cells`` (and ``to_meadow``, ``to_heath``, ``corridor_kept``
    with a corridor, ``cliff_cells`` with a ``rock_ground``), and the counts
    ``fringe_cells`` and ``grass_cells``.
    """
    # What was asked of a whole raster stays asked of the whole raster.
    _, found = in_tiles(
        {name: rasters[name] for name in ("water", "site_gravel", "site_sand", "river_bank")},
        [_optional_paints],
        tally=("site_gravel_tiles", "site_sand_tiles", "river_bank_tiles"),
    )
    has_corridor = "corridor" in rasters
    has_rock_ground = "rock_ground" in rasters
    return in_tiles(
        rasters,
        [
            _clear_the_water,
            _yards_and_beds_join_the_roads,
            _river_bank_grass,
            _power_corridor_floor,
            _outcrops_take_their_room,
            _rock_wins_its_ground,
            _roads_win_their_footprint,
            _lawns_win_the_land_cover,
            _site_sand_wins,
            _normalise_and_leave_the_grass,
            _mark_the_cliffs,
            _count_river_paint,
        ],
        new=("grass", "bed_cells", "wet_bed_cells") + (
            ("to_meadow", "to_heath", "corridor_kept") if has_corridor else ()
        ) + (("cliff_cells",) if has_rock_ground else ()),
        tally=("fringe_cells", "grass_cells"),
        flags={
            "has_site_gravel": found["site_gravel_tiles"] > 0,
            "has_site_sand": found["site_sand_tiles"] > 0,
            "has_river_bank": found["river_bank_tiles"] > 0,
            "has_crest": bool(rasters["crest"].any()),
            "has_corridor": has_corridor,
            "has_rock_ground": has_rock_ground,
            "has_river_paint": bool(has_river_paint),
            "one_floor": one_floor,
        },
        spill=spill,
        block=BLOCK_FACE_SIZE,
        # The normalisation's stack, in float64 at worst.
        bytes_per_pixel=len(_SHARING) * 8,
    )


def _where_the_grass_varies(tile: _Tile) -> None:
    # The road zone (#453's verge: the road, its bed and ditch and the grass
    # strip) stays the mown base grass, as a crop field stops short of it (#430).
    tile.varied = ~tile.kept_short & ~tile.water & ~tile.verge_zone
    if not tile.grass_variety:
        tile.varied[:] = False
    tile.dry[~tile.varied | tile.carved_banks] = 0.0
    tile.tall_field[tile.water | tile.verge_zone] = 0.0
    tile.dry_tiles = int(tile.dry.any())
    tile.tall_field_tiles = int(tile.tall_field.any())


def _varieties_take_their_room(tile: _Tile) -> None:
    # Optional, so they give way: a dry slope or a patch adds its surface only
    # to a block that holds it already or has room for it. A block already at
    # five surfaces keeps its road, rock and crop rather than the merge taking
    # one of them out for a grass. Grass counts as present throughout.
    present = _present_in_blocks(tile)
    dry_room, field_room, patch_room = _room_in_blocks(present, [
        (tile.grass * tile.dry, tile.fell),
        (tile.grass * (1.0 - tile.dry) * tile.tall_field, tile.fell),
        (tile.grass * (1.0 - tile.dry) * tile.patches, tile.meadow),
    ])
    tile.dry *= dry_room
    tile.tall_field *= field_room
    # What the patches are cut over again: the blocks with room, and the
    # open grass the dry slopes leave.
    tile.patch_room = patch_room
    tile.open_grass = tile.grass * (1.0 - tile.dry)


def _grass_gives_way(tile: _Tile) -> None:
    # Each is a share of the base grass handed to another grass surface, so
    # the masks still sum to one: dry hillsides, then ley and meadow parcels,
    # to the fell surface; then the patches to the meadow surface.
    take = tile.grass * tile.dry
    tile.fell = tile.fell + take
    tile.grass = tile.grass - take
    tile.dry_slope_px = int((take >= 0.5).sum())
    take = tile.grass * tile.tall_field
    tile.fell = tile.fell + take
    tile.grass = tile.grass - take
    tile.tall_field_px = int((take >= 0.5).sum())
    take = tile.grass * tile.patches
    tile.meadow = tile.meadow + take
    tile.grass = tile.grass - take
    tile.patch_px = int((take >= 0.5).sum())


def vary_the_grass(
    rasters: dict[str, np.ndarray],
    grass_variety: bool,
    patch_weight,
    spill: "RasterSpill | None" = None,
    one_floor: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """#449: the open grass varied by place, in three passes over the map
    round the two cuts of the tall-grass patches.

    ``rasters``, by name: the float masks ``_SHARING`` and ``grass`` as
    ``share_the_ground`` left them, the weights ``dry`` (the dry hillsides)
    and ``tall_field`` (ley and meadow parcels), and the boolean
    ``kept_short``, ``water``, ``verge_zone`` and ``carved_banks``.
    ``patch_weight(open_grass, eligible, room=None)`` is
    ``grass_variety.grass_patch_weight`` on this map: it cuts its noise
    over the whole map, so it is called between the passes.

    Returns the rasters after (``fell``, ``meadow`` and ``grass`` changed in
    place) and the pixels each variety took at least half of.
    """
    park = spill if spill is not None else (lambda array: array)
    names = ("kept_short", "water", "verge_zone", "carved_banks", "dry", "tall_field")
    zoned, found = in_tiles(
        {name: rasters[name] for name in names},
        [_where_the_grass_varies],
        new=("varied",),
        tally=("dry_tiles", "tall_field_tiles"),
        flags={"grass_variety": bool(grass_variety)},
    )
    varied = zoned["varied"]
    patches = park(patch_weight(rasters["grass"], varied))
    if found["dry_tiles"] or patches.any() or found["tall_field_tiles"]:
        names = _SHARING + ("grass", "dry", "tall_field")
        roomed, _ = in_tiles(
            {**{name: rasters[name] for name in names}, "patches": patches,
             "water": rasters["water"]},
            [_varieties_take_their_room],
            new=("patch_room", "open_grass"),
            flags={"one_floor": one_floor},
            spill=spill,
            block=BLOCK_FACE_SIZE,
        )
        # Cut again over the blocks with room, so the patches still take
        # their share of the open grass as a whole.
        patches = park(patch_weight(roomed["open_grass"], varied, room=roomed["patch_room"]))
        del roomed
    names = ("fell", "meadow", "grass", "dry", "tall_field")
    taken, counts = in_tiles(
        {**{name: rasters[name] for name in names}, "patches": patches},
        [_grass_gives_way],
        tally=("dry_slope_px", "tall_field_px", "patch_px"),
        spill=spill,
    )
    after = dict(rasters)
    after.update({name: taken[name] for name in ("fell", "meadow", "grass")})
    return after, counts


# The masks the preview is drawn from.
PREVIEW_MASKS = (
    "grass", "forest_floor", "pine_floor", "meadow", "wetland", "fell", "heath",
    "rock", "dirt", "gravel", "asphalt", "water_edge", "sand",
)


def _preview_part(masks: dict[str, np.ndarray], water: np.ndarray) -> np.ndarray:
    """The preview's colours for a piece of the map: every pixel is its own."""
    preview = np.zeros(water.shape + (3,), dtype=np.uint8)
    # #750: brown, and only on a map with fresh clear-cuts.
    clearing = masks["clearing"].astype(np.int16) if "clearing" in masks else 0
    # Green channel = grass + forest blend
    preview[:, :, 1] = np.clip(
        masks["grass"].astype(np.int16)
        + masks["forest_floor"].astype(np.int16) * 0.3
        + masks["pine_floor"].astype(np.int16) * 0.2
        + masks["meadow"].astype(np.int16) * 0.8
        + masks["wetland"].astype(np.int16) * 0.5
        + masks["fell"].astype(np.int16) * 0.6
        + masks["heath"].astype(np.int16) * 0.3
        + clearing * 0.4,
        0, 255,
    ).astype(np.uint8)
    # Red channel = rock + dirt + gravel blend
    preview[:, :, 0] = np.clip(
        masks["rock"].astype(np.int16) * 0.5
        + masks["heath"].astype(np.int16) * 0.5
        + masks["dirt"].astype(np.int16) * 0.4
        + masks["gravel"].astype(np.int16) * 0.3
        + clearing * 0.5,
        0, 255,
    ).astype(np.uint8)
    # Blue channel = asphalt + water_edge blend
    preview[:, :, 2] = np.clip(
        masks["asphalt"].astype(np.int16)
        + masks["water_edge"].astype(np.int16) * 0.5
        + masks["wetland"].astype(np.int16) * 0.4
        + masks["heath"].astype(np.int16) * 0.4,
        0, 255,
    ).astype(np.uint8)
    # Sand/seabed overlay (warm yellow-brown)
    sand_mask = masks["sand"] > 30
    preview[sand_mask] = np.clip(
        preview[sand_mask].astype(np.int16) * 0.3
        + np.array([180, 160, 80], dtype=np.int16) * 0.7,
        0, 255,
    ).astype(np.uint8)
    # Deep water overlay
    preview[water] = [30, 30, 200]
    return preview


def surface_preview(mask_arrays: dict[str, np.ndarray], water: np.ndarray) -> np.ndarray:
    """The combined preview picture (H, W, 3), a strip of rows at a time: the
    blends are float64 sums of seven masks, a few whole maps each when they
    were taken over the map at once."""
    h, w = water.shape
    preview = np.empty((h, w, 3), dtype=np.uint8)

    def strip(r0, r1):
        preview[r0:r1] = _preview_part(
            {name: mask_arrays[name][r0:r1] for name in (*PREVIEW_MASKS, "clearing")
             if name in mask_arrays}, water[r0:r1],
        )

    # Float64 blends and their int16 terms, a handful alive at once.
    for_row_strips(h, strip_rows(w, 64), strip)
    return preview


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------

def generate_surface_masks(
    elevation: np.ndarray,
    osm_data: dict,
    bounds: tuple[float, float, float, float],
    cell_size_m: float = 2.0,
    output_dir: Optional[Path] = None,
    country_code: str = "UNKNOWN",
    heightmap_dimensions: Optional[tuple[int, int]] = None,
    job=None,
    centre_lat: Optional[float] = None,
    sea_mask: Optional[np.ndarray] = None,
    road_bed_reshaped: Optional[np.ndarray] = None,
    field_ditch_mask: Optional[np.ndarray] = None,
    grass_variety: bool = True,
    dam_crest: Optional[np.ndarray] = None,
    dam_reshaped: Optional[np.ndarray] = None,
    deck_bare_mask: Optional[np.ndarray] = None,
    deck_way_ids: Optional[frozenset] = None,
    golf_photo_path: Optional[Path] = None,
    forest_stages=None,
    forest_types=None,
    natural_walls: Optional[np.ndarray] = None,
) -> dict:
    """
    Generate all surface masks for Enfusion (see ``_generate_surface_masks``).

    Past ``SPILL_MIN_PIXELS`` the step's whole-map rasters are parked in
    memory-mapped files under ``output_dir/.spill`` (#687), removed when the
    step ends however it ends.
    """
    if output_dir is None:
        import tempfile
        output_dir = Path(tempfile.mkdtemp())
    spill = RasterSpill.for_map(output_dir, int(elevation.shape[0]) * int(elevation.shape[1]))
    try:
        return _generate_surface_masks(
            elevation=elevation,
            osm_data=osm_data,
            bounds=bounds,
            cell_size_m=cell_size_m,
            output_dir=output_dir,
            country_code=country_code,
            heightmap_dimensions=heightmap_dimensions,
            job=job,
            centre_lat=centre_lat,
            sea_mask=sea_mask,
            road_bed_reshaped=road_bed_reshaped,
            field_ditch_mask=field_ditch_mask,
            grass_variety=grass_variety,
            dam_crest=dam_crest,
            dam_reshaped=dam_reshaped,
            deck_bare_mask=deck_bare_mask,
            deck_way_ids=deck_way_ids,
            golf_photo_path=golf_photo_path,
            forest_stages=forest_stages,
            forest_types=forest_types,
            natural_walls=natural_walls,
            spill=spill,
        )
    finally:
        spill.close()


def _generate_surface_masks(
    elevation: np.ndarray,
    osm_data: dict,
    bounds: tuple[float, float, float, float],
    cell_size_m: float = 2.0,
    output_dir: Optional[Path] = None,
    country_code: str = "UNKNOWN",
    heightmap_dimensions: Optional[tuple[int, int]] = None,
    job=None,
    centre_lat: Optional[float] = None,
    sea_mask: Optional[np.ndarray] = None,
    road_bed_reshaped: Optional[np.ndarray] = None,
    field_ditch_mask: Optional[np.ndarray] = None,
    grass_variety: bool = True,
    dam_crest: Optional[np.ndarray] = None,
    dam_reshaped: Optional[np.ndarray] = None,
    deck_bare_mask: Optional[np.ndarray] = None,
    deck_way_ids: Optional[frozenset] = None,
    golf_photo_path: Optional[Path] = None,
    forest_stages=None,
    forest_types=None,
    natural_walls: Optional[np.ndarray] = None,
    spill: Optional[RasterSpill] = None,
) -> dict:
    """
    Generate all surface masks for Enfusion.

    ``forest_stages`` (#750, services.forest_stage_source): the real young and
    clear-felled ground, which is grass; None where the stands are made up.
    ``forest_types`` (#749, services.forest_types): the kinds of forest, which
    say where its floor is needles; None where the outline says it.

    ``natural_walls`` (#878, ``services.natural_walls``): the source
    elevation's slope on its natural walls, per face; a wall down to a lake
    is rock there, though the water's banks are not (#411). None: the walls
    are those of ``elevation`` off the carved banks.
    ``osm_data["exposed_rock"]`` (#878): mapped bedrock from any source beside
    the land cover, each feature with a ``rock_class`` of
    ``config.surfaces.EXPOSED_ROCK_SHARE``: painted whole, as an OSM
    ``natural=bare_rock`` is, or in patches (``services.exposed_rock``).

    ``golf_photo_path`` (#671): the orthophoto, warped onto the terrain
    rectangle, when it is one fine enough to read a golf course from
    (``services.golf_ortho.photo_is_usable``). The golf ground no mapped
    part claims is then split into turf (lawn), greens, bunkers (sand) and
    rough (fell) from it; ``None`` keeps the #606 even lawn.

    ``deck_bare_mask`` (#631, ``road_bridges.bare_ground_under_decks``, the
    shape of ``elevation``): the ground close under a bridge deck, painted
    as the clutter-free gravel bed so no grass grows up through the deck.
    ``deck_way_ids``: the OSM ids of the bridge ways that lie on a deck;
    ``None`` when the decks are not known (every bridge way is then left
    unpainted, as before #631).

    Since #391 every fetched land-cover type paints a surface or is on the
    explicit grass list (``config.surfaces``): wetland, heath, fell and
    meadow have masks of their own, bare rock, scree and quarries paint
    rock, beaches paint sand, and the sea's shore gets a sand ring.
    ``sea_mask`` is the open sea the heightmap step carved, at elevation
    resolution; nothing is painted on it, as on lakes.
    ``grass_variety`` (#449) varies the open grass by place; tests of other
    rules turn it off so their base grass is all one surface.
    ``road_bed_reshaped`` is the ground the road bed step moved (bed,
    shoulders, ditches, fills), at elevation resolution: it is the
    pipeline's own earthwork, and no slope rock is painted on it (#434).
    ``field_ditch_mask`` (same resolution) is the ditches between crop
    fields (#488): no crop is painted in them, nor ``FIELD_DITCH_VERGE_M``
    beside them.
    ``dam_crest`` and ``dam_reshaped`` (same resolution, #605) are the dams'
    tops and their whole embankments. The embankment is land even where it
    crosses a water polygon, and earthwork (no slope rock); the top is gravel.

    Since #394 (C2) Jordbruksverket's parcels and blocks decide the fields
    of a Swedish map (``field_surfaces``): two field materials, crop and
    row_crop, and grass.

    The original nine (plus crop):
    1. Grass (default complement — fills wherever no other surface claims)
    2. Forest floor (deciduous forest areas)
    3. Pine floor (coniferous forest areas)
    4. Asphalt (paved roads, per-feature width — matches road splines)
    5. Gravel (gravel/unpaved roads)
    6. Dirt (farmland, dirt paths)
    7. Rock (steep slopes + above treeline)
    8. Sand (beaches, shorelines, underwater seabed)
    9. Water edge (near-water transition zone)

    The masks are mutually normalized: at every land pixel, all mask values
    sum to exactly 255 (water pixels are 0 in every mask), ensuring clean
    Enfusion import regardless of order. That holds for the masks as rounded;
    two later steps can take a surface away from a pixel, and Enfusion then
    fills that share with the project's default surface: block saturation
    (max 5 surfaces per 33x33 block) is enforced by zeroing the weakest
    surface in each violating block, and a mask with too little coverage is
    not written.

    Args:
        elevation: DEM numpy array.
        osm_data: Dict with roads, water, forests, buildings, land_use.
        bounds: (min_x, min_y, max_x, max_y) of the raster, in the same CRS as
            the feature coordinates in ``osm_data``. Since #203 the pipeline
            passes the terrain rectangle in its projected CRS (with features
            projected to match) so the masks land on exactly the same ground as
            the heightmap; WGS84 degrees still work for callers without a CRS.
        centre_lat: Real centre latitude, for rules that need one (the
            treeline). Derived from ``bounds`` when absent, which is only valid
            if ``bounds`` is in degrees.
        cell_size_m: Grid cell size in metres.
        output_dir: Output directory for mask PNGs.
        country_code: ISO country code for country-specific rules.
        heightmap_dimensions: (width, height) target size for the saved
            masks. Pass at *face* resolution (= heightmap vertex count − 1)
            so the masks line up with Enfusion's 32-face block grid. Passing
            vertex resolution (N+1) ships PNGs that crash Workbench's NVTT
            bake on the first manual paint stroke (issue #100).
        job: Optional MapGenerationJob for logging.

    Returns:
        Dict with mask file paths, coverage stats, block saturation info.
    """
    if output_dir is None:
        import tempfile
        output_dir = Path(tempfile.mkdtemp())
    if spill is None:
        spill = RasterSpill(None, False)

    h, w = elevation.shape

    # If heightmap_dimensions specified, verify or resize
    if heightmap_dimensions is not None:
        target_w, target_h = heightmap_dimensions
        if (w, h) != (target_w, target_h):
            logger.info(
                f"Resizing elevation for mask generation: {w}x{h} -> {target_w}x{target_h}"
            )
            # The vertex→face resize is always exactly N+1 → N (issue #100
            # introduced this step in v1.4.9). Use direct face-centre
            # averaging instead of a cubic spline zoom: every face value is
            # the average of its 4 corner vertices, which is what a terrain
            # face physically is. The previous parallel_zoom(order=3) path
            # used scipy's default mode='constant', cval=0.0 which pulled
            # the outermost rows/columns of the elevation toward zero. That
            # boundary discontinuity then spiked np.gradient (the slope
            # input to the rock mask), saturating rock along the perimeter;
            # normalization redistributed that to pine/forest_floor and
            # produced the dark "frame" artifact reported as issue #115.
            if (w, h) == (target_w + 1, target_h + 1):
                elevation = 0.25 * (
                    elevation[:-1, :-1].astype(np.float32)
                    + elevation[1:, :-1].astype(np.float32)
                    + elevation[:-1, 1:].astype(np.float32)
                    + elevation[1:, 1:].astype(np.float32)
                )
            else:
                # Fallback for any unexpected non-(N+1→N) call: use a
                # boundary-preserving spline resample. mode='reflect' mirrors
                # values across the boundary so the cubic kernel doesn't pad
                # with zeros (the cval=0 default that caused issue #115).
                from scipy.ndimage import zoom
                zoom_y = target_h / h
                zoom_x = target_w / w
                elevation = zoom(
                    elevation, (zoom_y, zoom_x), order=3, mode="reflect"
                )
            h, w = elevation.shape
            elevation = spill(elevation)

    logger.info(f"Generating surface masks for {w}x{h} terrain (cell size: {cell_size_m}m)")
    if job:
        job.add_log(f"Generating surface masks for {w}x{h} terrain (cell size: {cell_size_m}m)...")

    # Resolution-scaled parameters. All road surfaces (asphalt / gravel / dirt
    # roads) now rasterize each feature at its own OSM-derived width via
    # `rasterize_lines_per_feature_width`; only the polygon-derived farmland
    # dirt layer and the forest/shore soft edges still use scalar widths.
    sigma = max(1.0, 2.0 * (cell_size_m / 2.0))
    forest_transition_px = max(3, int(20.0 / cell_size_m))  # ~20m forest edge transition
    sand_transition_px = max(2, int(10.0 / cell_size_m))    # ~10m shoreline transition
    # #391: the soft edge of a land-cover polygon (wetland, heath, fell,
    # meadow, bare rock, beach), ~10 m like the shore.
    cover_transition_px = max(2, int(10.0 / cell_size_m))
    sea_sand_px = max(1.0, SEA_SAND_WIDTH_M / cell_size_m)
    sea_fade_px = max(1.0, SEA_SAND_FADE_M / cell_size_m)

    logger.info(
        f"Resolution-scaled params: sigma={sigma:.1f}, "
        f"forest_edge={forest_transition_px}px"
    )

    # =========================================================================
    # Step 1: Compute DEM-derived features
    # =========================================================================
    if job:
        job.add_log("Computing slope and aspect from elevation...")
    logger.info("Computing slope mask from DEM...")
    slope = spill(generate_slope_mask(elevation, cell_size_m))

    # Get treeline for this country (latitude-interpolated if possible)
    treeline = _get_treeline_elevation(
        country_code,
        bounds if centre_lat is None else (bounds[0], centre_lat, bounds[2], centre_lat),
    )
    logger.info(f"Using treeline elevation: {treeline}m for country {country_code}")
    if job:
        job.add_log(f"Using treeline elevation: {treeline}m for {country_code}")

    # =========================================================================
    # Step 2: Generate raw binary masks from data sources
    # =========================================================================
    # Count features for logging
    n_forest = len((osm_data.get("forests") or {}).get("features", []))
    n_roads = len((osm_data.get("roads") or {}).get("features", []))
    n_water = len((osm_data.get("water") or {}).get("features", []))
    n_buildings = len((osm_data.get("buildings") or {}).get("features", []))
    n_land_use = len((osm_data.get("land_use") or {}).get("features", []))

    if job:
        job.add_log(
            f"Rasterizing geographic features ({n_roads} roads, {n_water} water, "
            f"{n_forest} forests, {n_buildings} buildings, {n_land_use} land use)..."
        )
        job.progress = 62

    # #391: land cover with a surface of its own. A type may arrive in the
    # land_use or in the forests collection (heath is fetched as a forest
    # polygon, Kalfjäll as land use), so each surface reads both.
    land_use = osm_data.get("land_use")
    forests = osm_data.get("forests")

    def _land_cover_binary(surface: str) -> np.ndarray:
        # #565: the golf course parts, car parks and pitches are painted
        # below, hard-edged, each after its own tags.
        types = [t for t in land_cover_types_for(surface) if t not in SITE_TYPES]
        return (
            _rasterize_polygons(_features_of_type(land_use, types), bounds, w, h)
            | _rasterize_polygons(_features_of_type(forests, types), bounds, w, h)
        )

    logger.info("Rasterizing land cover (heath, fell, meadow, bare rock, beach, wetland)...")
    heath_binary = _land_cover_binary("heath")
    fell_binary = _land_cover_binary("fell")
    meadow_binary = _land_cover_binary("meadow")
    # #449: meadow and ley parcels (Jordbruksverket) are tall grass too. They
    # are grass fields, so the grass gives way to them below, like the
    # patches: in a block with no room for another surface they stay the base.
    tall_field_binary = _rasterize_polygons(
        osm_data.get("fields"), bounds, w, h,
        filter_tags={"crop_group": sorted(TALL_GRASS_CROP_GROUPS)},
    )
    # #878: mapped bedrock from the other sources, by class. An outline that
    # is the rock itself is land cover like OSM's bare rock.
    exposed_rock = {
        name: _rasterize_polygons(
            osm_data.get("exposed_rock"), bounds, w, h, filter_tags={"rock_class": [name]},
        ).astype(bool)
        for name in EXPOSED_ROCK_SHARE
    } if (osm_data.get("exposed_rock") or {}).get("features") else {}
    rock_cover_binary = _land_cover_binary("rock")
    for name, binary in exposed_rock.items():
        if EXPOSED_ROCK_SHARE[name] >= 1.0:
            rock_cover_binary = rock_cover_binary | binary
    sand_cover_binary = _land_cover_binary("sand")
    wetland_binary = _rasterize_polygons(
        _wetland_polygons(osm_data.get("water")), bounds, w, h,
    )
    wetland_open_binary = _rasterize_polygons(
        _wetland_polygons(osm_data.get("water"), kept_open_only=True), bounds, w, h,
    )
    # #565: golf course parts, car parks, pitches and tracks, by the surface
    # each paints (services.sites.site_surface). Where two overlap (a bunker
    # in a fairway in the rough) the first in SITE_PAINT_PRIORITY wins.
    site_binary: dict[str, np.ndarray] = {}
    site_taken = np.zeros((h, w), dtype=bool)
    for surface, collection in site_features_by_surface(land_use).items():
        binary = _rasterize_polygons(collection, bounds, w, h) & ~site_taken
        site_taken |= binary
        site_binary[surface] = binary
    if site_binary:
        logger.info(
            "Golf, parking and sports grounds: "
            + ", ".join(f"{int(b.sum())} px {n}" for n, b in site_binary.items())
        )

    # Forest polygons (all types; heath is taken out below)
    logger.info("Rasterizing forest areas...")
    forest_binary = _rasterize_polygons(forests, bounds, w, h)

    # Coniferous forests (leaf_type=needleleaved)
    logger.info("Rasterizing coniferous forest areas...")
    coniferous_binary = _rasterize_polygons(
        forests, bounds, w, h,
        filter_tags={"leaf_type": ["needleleaved"]},
    )

    # #391: heath is fetched as a forest polygon and is not forest floor.
    # A more specific polygon inside a forest polygon says what the ground
    # is there too: a meadow or a scree is not forest floor, and
    # an open mire (the subtypes kept free of trees, #316) is not either.
    # A wooded wetland (swamp, or a wetland with no subtype, which the
    # planter fills with trees) keeps its forest floor.
    not_forest = (
        heath_binary | fell_binary | meadow_binary | tall_field_binary | rock_cover_binary
        | sand_cover_binary | wetland_open_binary
    )
    # #565: a fairway, a green, a car park or a pitch is not forest floor
    # either. The rough is: it is where a course's trees stand.
    for surface, binary in site_binary.items():
        if surface != "fell":
            not_forest = not_forest | binary
    forest_binary &= ~not_forest
    coniferous_binary &= ~not_forest
    wetland_binary &= ~forest_binary
    # #749: the needle floor lies where the conifers really stand, not under
    # a whole outline.
    from services.forest_stand_ground import type_the_floor

    needles = type_the_floor(forest_types, forests, bounds, coniferous_binary, forest_binary,
                             park=spill)
    # Deciduous = all forest minus coniferous
    deciduous_binary = forest_binary & ~coniferous_binary
    # #769: a young and a clear-felled stand stand on grass, not on the
    # forest floor (the stands the planter deals the forest into).
    from services.forest_stand_ground import grass_stand_grid, take_grass_stands

    stand_grass_px = take_grass_stands(
        grass_stand_grid(forests, bounds, w, h, stages=forest_stages), forest_binary,
        coniferous_binary, deciduous_binary,
    )
    if stand_grass_px:
        logger.info(
            f"Forest stands: {stand_grass_px * cell_size_m ** 2 / 1e4:.1f} ha of young and "
            f"clear-felled stands stand on grass "
            f"({stand_grass_px / max(_count_pixels(lambda f: f, forest_binary), 1) * 100:.0f}% of the forest ground)"
        )
    # #750: and a clearing felled in the last few years on brown ground.
    from services.forest_stand_ground import bare_clearing_ground

    bare_ground = (bare_clearing_ground(forest_stages, forest_binary, bounds)
                   if stand_grass_px else None)
    if bare_ground is not None:
        bare_ground = spill(bare_ground)

    # Water bodies (for sand/shoreline transition).
    if job:
        job.progress = 66
    water_binary = _rasterize_polygons(
        shore_water_polygons(osm_data.get("water")), bounds, w, h,
    )

    # #391: the open sea, from the heightmap step (an OSM sea is a coastline
    # line and a flood fill that only it knows) and from a provider's sea
    # polygons. Nothing is painted on it; its shore gets the sea's sand ring.
    sea_binary = _sea_to_faces(sea_mask, (h, w)) | _rasterize_polygons(
        _sea_polygons(osm_data.get("water")), bounds, w, h,
    )
    if sea_binary.any():
        logger.info(f"Sea: {int(sea_binary.sum())} px ({sea_binary.mean() * 100:.1f}% of the map)")

    # Farmland areas
    # #450: each field stands or is cut (services.crop_stage). A cut field
    # is retyped in the copies rasterised here, and paints the row_crop
    # surface (stubble); the features themselves keep their types.
    # #481/#543: a standing field paints its wheat at full weight.
    staged_land_use, lu_counts = staged(
        land_use, {t: CROP_CUT_TYPE for t in CROP_STAGE_LAND_USE},
    )
    staged_fields, sjv_counts = staged(
        osm_data.get("fields"),
        {field_type(level, "crop"): field_type(level, "row_crop") for level in FIELD_LEVELS},
    )
    crop_stage = {k: lu_counts[k] + sjv_counts[k] for k in lu_counts}
    if any(crop_stage.values()):
        logger.info(
            f"Crop fields: {crop_stage['tall']} tall, {crop_stage['cut']} cut"
        )
    farmland_binary = _rasterize_polygons(
        staged_land_use, bounds, w, h,
        filter_tags={"type": land_cover_types_for("crop")},
    )
    farmland_cut_binary = _rasterize_polygons(
        staged_land_use, bounds, w, h, filter_tags={"type": [CROP_CUT_TYPE]},
    )
    # #394 C2: Jordbruksverket's parcels and blocks (Sweden) over that.
    farmland_binary, row_crop_binary = field_surfaces(
        farmland_binary, staged_fields, bounds, w, h, farmland_cut=farmland_cut_binary,
    )

    # Road surfaces — rasterize each feature at its own width, with the surface
    # the one road classifier stamped on it (#265). road_processor reads the
    # same stamp for the splines, so each OSM road ends up in exactly the mask
    # that matches its exported spline surface. The pipeline classifies once,
    # up front, before the features are projected; this call is then a no-op
    # and only does the work for callers that pass raw roads.
    #
    # Urban polygons are no longer rasterized here. Pre-v1.2.5 they (plus all
    # building footprints) were painted as ~50% asphalt, which produced large
    # rectangular asphalt patches in residential areas with no actual roads
    # (issue #55); since then they only fed the road classifier, which now
    # tests them as vectors.
    logger.info("Rasterizing road network (per-feature widths)...")
    if job:
        job.progress = 64

    roads_collection = classify_road_features(
        osm_data.get("roads") or {"features": []},
        osm_data.get("land_use"),
        country_code,
        osm_data.get("forests"),
    )

    def _road_surface(feature: dict) -> str | None:
        # #375: a road on a bridge is carried by a concrete deck with its own
        # asphalt; the ground under it (water, a cutting, a track) is not
        # painted as road.
        props = feature.get("properties") or {}
        if is_deck_bridge(props):
            # #631: a bridge way that got no deck (a path bridge, #601; a
            # lone bridge; a bend too tight for the spans) is built on the
            # ground like any road, and painted like one: unpainted, grass
            # grew through it.
            ids = props.get("osm_ids") or [props.get("osm_id")]
            if deck_way_ids is None or any(i in deck_way_ids for i in ids):
                return None
        # #396: nor is a road in a tunnel: the ground above it is a hill.
        if is_road_tunnel(props):
            return None
        return props.get(ROAD_SURFACE_PROP)

    def _feature_buffer_px(feature: dict) -> int:
        # The width of the road that is built along this line, not the OSM
        # width (#317): before #323 a 5 m street was built 8 m wide, and the
        # 1.5 m to each side that the paint did not reach grew grass through
        # the road. A narrow asphalt road is now built at its own width.
        return half_width_px(feature_built_width_m(feature), cell_size_m)

    # The asphalt roads. The airfield is added to the paint below as one solid
    # shape, not drawn line by line with them (#464).
    asphalt_roads_binary = rasterize_lines_per_feature_width(
        roads_collection,
        width=w,
        height=h,
        bbox_wgs84=bounds,
        buffer_px_fn=_feature_buffer_px,
        filter_fn=lambda f: _road_surface(f) == "asphalt",
    ).astype(bool)
    # #425: the airfield's paved ground, runways and taxiways at their built
    # width and the aprons. The runway decal (RunwayConcrete_01, AlphaBlend,
    # ~38 % opacity) is drawn over the terrain, so the terrain under it must
    # be concrete: Arland lays all 21 of its 20/40 m runway and taxiway pieces
    # on Concrete_02 at their own width, Everon its runway on Concrete_01.
    # #464: built as geometry (services.airfield_paint) so it is solid and
    # straight-edged; it is painted concrete over everything after rounding.
    aprons = osm_data.get("aprons")
    airfield_binary = airfield_zone(
        [f for f in roads_collection.get("features", []) if _road_surface(f) == "concrete"],
        (aprons or {}).get("features") or [],
        bounds, w, h, cell_size_m, feature_built_width_m,
    )
    if airfield_binary.any():
        logger.info(f"Airfield: {int(airfield_binary.sum())} px paved as concrete")
    # #390: a runway or taxiway is paved like a road (the road bed, the verge,
    # the land cover cleared under it).
    asphalt_binary = asphalt_roads_binary | airfield_binary

    gravel_binary = rasterize_lines_per_feature_width(
        roads_collection,
        width=w,
        height=h,
        bbox_wgs84=bounds,
        buffer_px_fn=_feature_buffer_px,
        filter_fn=lambda f: _road_surface(f) == "gravel",
    ).astype(bool)

    dirt_roads_binary = rasterize_lines_per_feature_width(
        roads_collection,
        width=w,
        height=h,
        bbox_wgs84=bounds,
        buffer_px_fn=_feature_buffer_px,
        filter_fn=lambda f: _road_surface(f) == "dirt",
    ).astype(bool)

    # #464: the road paint itself is each road's exact cover, its 50 % edge
    # ROAD_PAINT_MARGIN_M outside the built edge (owner, 2026-12-13), straight
    # at any angle. The binaries above still mark where a road is (the verge,
    # the field margin, the ballast...); they stepped by a cell and drew a
    # 6 m road 6 to 8.25 m wide depending on its angle.
    def _road_cover(surface: str) -> np.ndarray:
        return rasterize_lines_coverage(
            roads_collection, width=w, height=h, bbox_wgs84=bounds,
            half_width_px_fn=lambda f: feature_built_width_m(f) / 2.0 / cell_size_m,
            margin_px=ROAD_PAINT_MARGIN_M / cell_size_m,
            min_edge_px=ROAD_PAINT_MIN_EDGE_CELLS,
            filter_fn=lambda f: _road_surface(f) == surface,
        )

    asphalt_cover = _road_cover("asphalt")
    # #477: a dual carriageway's two ways are paved as one road, the seam
    # between them full weight and a gap up to CARRIAGEWAY_MEDIAN_MAX_GAP_M
    # filled.
    median_cover = carriageway_median_cover(
        roads_collection, width=w, height=h, bbox_wgs84=bounds,
        half_width_px_fn=lambda f: feature_built_width_m(f) / 2.0 / cell_size_m,
        max_gap_px=CARRIAGEWAY_MEDIAN_MAX_GAP_M / cell_size_m,
        margin_px=ROAD_PAINT_MARGIN_M / cell_size_m,
        filter_fn=lambda f: _road_surface(f) == "asphalt" and is_one_way_road(f),
    )
    median_gain = int((median_cover > asphalt_cover).sum())
    if median_gain:
        logger.info(
            f"Dual carriageways: {median_gain} px of seam and median paved as asphalt"
        )
    asphalt_cover = spill(np.maximum(asphalt_cover, median_cover))
    median_cover = None
    gravel_cover = spill(_road_cover("gravel"))
    dirt_cover = spill(_road_cover("dirt"))
    gravel_line_binary = np.zeros_like(gravel_binary)

    # #355: the ballast on top of a track bed, painted as gravel
    # (Pebbles_01.emat), the width of the bed's top. Not on a bridge, in a
    # tunnel or on an old bed, and not where a road is: at a level crossing
    # the road keeps its own surface. A map without rail has no
    # ``railways`` here and its masks are made exactly as before.
    railways = osm_data.get("railways")
    if railways and railways.get("features"):
        from services.railways import ballast_features, bed_width_m

        ballast_binary = rasterize_lines_per_feature_width(
            ballast_features(railways),
            width=w,
            height=h,
            bbox_wgs84=bounds,
            buffer_px_fn=lambda f: half_width_px(
                bed_width_m(f.get("properties") or {}), cell_size_m,
            ),
        ).astype(bool)
        gravel_line_binary = ballast_binary & ~asphalt_binary & ~dirt_roads_binary
        gravel_binary = gravel_binary | gravel_line_binary
        logger.info(f"Railway ballast: {int(ballast_binary.sum())} pixels painted as gravel")

    # #430: a field stops short of the forest and the road, and the strip
    # between is grass. The road zone is every road the paint paints, at
    # its built width plus its bed, its ditch and the strip.
    road_margin_zone = rasterize_lines_per_feature_width(
        roads_collection,
        width=w,
        height=h,
        bbox_wgs84=bounds,
        buffer_px_fn=lambda f: half_width_px(road_margin_width_m(f), cell_size_m),
        filter_fn=lambda f: _road_surface(f) is not None,
    ).astype(bool)
    # #637: the strip between a road and a foot or cycle path beside it is
    # grass: no crop on it, and (below) no forest floor.
    path_strip_cells, path_strip_stats = path_strip_zone(
        roads_collection, bounds, w, h, cell_size_m,
        painted=lambda f: _road_surface(f) is not None,
    )
    road_margin_zone |= path_strip_cells
    farmland_binary, row_crop_binary, field_margin_stats = field_margin(
        farmland_binary, row_crop_binary, forest_binary, road_margin_zone, cell_size_m,
    )
    # #488: no crop in a ditch between two fields, nor on the verge beside
    # it where its hedgerow stands: it is grass, as a road ditch is.
    field_ditch_faces = _vertices_to_faces(field_ditch_mask, (h, w), min_corners=1)
    if field_ditch_faces.any():
        from config.field_ditches import FIELD_DITCH_VERGE_M

        field_ditch_faces = ndimage.binary_dilation(
            field_ditch_faces, iterations=max(1, int(round(FIELD_DITCH_VERGE_M / cell_size_m))),
        )
        field_margin_stats["field_ditch_m2"] = round(
            float((field_ditch_faces & (farmland_binary.astype(bool) | row_crop_binary.astype(bool))).sum())
            * cell_size_m ** 2, 1,
        )
        farmland_binary = farmland_binary & ~field_ditch_faces
        row_crop_binary = row_crop_binary & ~field_ditch_faces
    # #569: the wet channel of every stream, river and canal that holds
    # water (services.river_water). #600: its bank, painted below, is no
    # crop field's: a field stops RIVER_BANK_CROP_FREE_M short of the bed.
    river_bed_binary = _rasterize_polygons(osm_data.get("river_bed"), bounds, w, h)
    river_paint = (
        river_bank_paint(
            river_bed_binary, bounds, cell_size_m,
            scale=river_bed_scale(osm_data.get("river_bed"), bounds, w, h),
        )
        if RIVER_BANKS_ENABLED and river_bed_binary.any() else None
    )
    if river_paint is not None:
        crop_free = river_paint.crop_free
        field_margin_stats["river_bank_m2"] = round(
            float((crop_free & (farmland_binary.astype(bool) | row_crop_binary.astype(bool))).sum())
            * cell_size_m ** 2, 1,
        )
        farmland_binary = farmland_binary & ~crop_free
        row_crop_binary = row_crop_binary & ~crop_free
    # #453: the same zone is the grass verge of a road through a forest, for
    # every road but a trail.
    verge_zone = rasterize_lines_per_feature_width(
        roads_collection,
        width=w,
        height=h,
        bbox_wgs84=bounds,
        buffer_px_fn=lambda f: half_width_px(road_margin_width_m(f), cell_size_m),
        filter_fn=lambda f: _road_surface(f) is not None and has_road_verge(f),
    ).astype(bool)
    verge_zone |= path_strip_cells
    verge_keep = spill(road_verge_keep(verge_zone))
    road_verge_stats = {
        "path_strips": path_strip_stats,
        "min_built_width_m": ROAD_VERGE_MIN_BUILT_WIDTH_M,
        "forest_floor_to_grass_m2": round(
            float((
                verge_zone & forest_binary.astype(bool)
                & ~(asphalt_binary.astype(bool) | gravel_binary.astype(bool)
                    | dirt_roads_binary.astype(bool))
            ).sum()) * cell_size_m ** 2, 1,
        ),
    }
    if road_verge_stats["forest_floor_to_grass_m2"]:
        logger.info(
            f"Road verge: {road_verge_stats['forest_floor_to_grass_m2'] / 1e4:.1f} ha "
            f"of forest floor beside the roads turned to grass"
        )
    if field_margin_stats["crop_px_before"]:
        logger.info(
            f"Field margin: {field_margin_stats['area_lost_m2'] / 1e4:.1f} ha of crop "
            f"turned to grass along forests and roads "
            f"({field_margin_stats['fields_kept_whole']} small field(s) kept whole)"
        )

    # #428: the ground round the buildings, a lawn round a house and a yard
    # of asphalt or dirt round a shop, a works, a garage or a barn
    # (services.building_yards, in the masks' CRS). Full weight to the reach,
    # fading over YARD_EDGE_M beyond.
    yards = osm_data.get("yards") or {}
    yard_fade_px = max(1, int(round(YARD_EDGE_M / cell_size_m)))

    def _yard_float(kind: str) -> np.ndarray:
        binary = _rasterize_polygons(yards.get(kind), bounds, w, h)
        if not binary.any():
            return np.zeros((h, w), dtype=np.float32)
        return road_paint_mask(binary, fade_px=yard_fade_px)

    lawn_float = _yard_float("lawn")
    yard_asphalt_float = _yard_float("asphalt")
    yard_dirt_float = _yard_float("dirt")

    # #565: the sites paint like a yard: full weight on their cells, fading
    # out over one cell beyond. Lawn joins the lawns round the houses, asphalt
    # and dirt the yards of their kind, so a road keeps its own surface
    # through a car park; gravel and sand are added below.
    def _site_float(surface: str) -> np.ndarray:
        binary = site_binary.get(surface)
        if binary is None or not binary.any():
            return np.zeros((h, w), dtype=np.float32)
        return road_paint_mask(binary)

    site_gravel_float = _site_float("gravel")
    site_sand_float = _site_float("sand")
    if site_binary:
        lawn_float = np.maximum(lawn_float, _site_float("lawn"))
        yard_asphalt_float = np.maximum(yard_asphalt_float, _site_float("asphalt"))
        yard_dirt_float = np.maximum(yard_dirt_float, _site_float("dirt"))
    # #606: the rest of a golf course is mown lawn too, where nothing more
    # specific is mapped: last of all the sites, so a tagged part (the rough
    # included) keeps its own surface, and off the woods (the lawn would win
    # over their floor below), the water, the fields and mapped land cover.
    golf_course_binary = _rasterize_polygons(
        _features_of_type(land_use, [GOLF_COURSE_TYPE]), bounds, w, h,
    )
    golf_ground = np.zeros((h, w), dtype=bool)
    if golf_course_binary.any():
        golf_ground = golf_course_binary & ~(
            site_taken | forest_binary | water_binary | sea_binary | wetland_binary
            | farmland_binary | row_crop_binary | tall_field_binary
            | heath_binary | fell_binary | meadow_binary | rock_cover_binary
            | sand_cover_binary
        )
        logger.info(
            f"Golf courses: {int(golf_ground.sum())} px of "
            f"{int(golf_course_binary.sum())} px outside their mapped parts painted lawn"
        )
    # #671: what OSM leaves open of a course, read from the orthophoto:
    # rough (the tall grass, as a tagged golf=rough), bunkers (sand), and
    # turf and greens that stay the lawn. Non-fatal: on any doubt the
    # course stays the #606 even lawn.
    golf_photo = None
    golf_photo_stats: dict = {"reason": "no golf ground"}
    if golf_ground.any():
        if golf_photo_path is None:
            golf_photo_stats = {"reason": "no orthophoto"}
        else:
            try:
                from services.golf_ortho import classify_golf_from_photo
                golf_photo, golf_photo_stats = classify_golf_from_photo(
                    golf_photo_path, golf_ground, cell_size_m,
                )
            except Exception as e:  # noqa: BLE001 - the even lawn is the fallback
                golf_photo = None
                golf_photo_stats = {"reason": f"failed: {type(e).__name__}: {e}"}
                logger.warning("Golf courses from the orthophoto failed", exc_info=True)
                if job:
                    job.add_log(f"Golf courses not read from the orthophoto: {e}", "warning")
        if golf_photo is not None:
            site_sand_float = np.maximum(site_sand_float, road_paint_mask(golf_photo.bunker))
            site_binary["fell"] = site_binary.get(
                "fell", np.zeros((h, w), dtype=bool),
            ) | golf_photo.rough
            # A course the photo did not hold up for stays even lawn.
            golf_ground = golf_ground & ~(golf_photo.rough | golf_photo.bunker)
            logger.info(
                "Golf courses from the orthophoto: "
                f"{int(golf_photo.turf.sum())} px turf, {int(golf_photo.green.sum())} px "
                f"greens, {int(golf_photo.bunker.sum())} px bunkers, "
                f"{int(golf_photo.rough.sum())} px rough"
            )
            if job:
                job.add_log(
                    f"Golf courses read from the orthophoto: "
                    f"{golf_photo_stats.get('classified', 0)} course(s), fairways, "
                    f"greens, bunkers and rough"
                )
        else:
            logger.info(
                f"Golf courses stay even lawn: {golf_photo_stats.get('reason')}"
            )
        if golf_ground.any():
            lawn_float = np.maximum(lawn_float, road_paint_mask(golf_ground))
    lawn_float, yard_asphalt_float, yard_dirt_float = (
        spill(lawn_float), spill(yard_asphalt_float), spill(yard_dirt_float),
    )
    site_gravel_float, site_sand_float = spill(site_gravel_float), spill(site_sand_float)
    # #549: the gravel bed under a building and round its walls, full weight
    # on its cells with no fade: it is a narrow strip by design, and the lawn
    # starts where it ends.
    bed_binary = _rasterize_polygons(yards.get("bed"), bounds, w, h)
    # #569: the wet channel of every stream, river and canal that holds
    # water (services.river_water) is the same gravel, with no grass: grass
    # stood up through the water where the channel was painted as land
    # cover. It is the stretches the water layer writes, nothing more.
    if river_bed_binary.any():
        bed_binary = bed_binary | river_bed_binary
    # #631: the ground close under a bridge deck is the same gravel. The
    # deck does not hide what grows under it (a building does), and its
    # drive surface lies 0.1 m over the ground at every end on land: grass
    # rooted there stood up through the asphalt. A road passing under keeps
    # its own surface and water stays unpainted, as for every bed.
    deck_bed_binary = _vertices_to_faces(deck_bare_mask, (h, w), min_corners=2)
    if deck_bed_binary.any():
        bed_binary = bed_binary | deck_bed_binary
    # #688: the beds the block merge treats as a building's (#549): not the
    # wet channel, whose gravel it must keep (see auto_merge_violations).
    merge_bed_binary = bed_binary & ~river_bed_binary
    bed_float = bed_binary.astype(np.float32)
    # The lawn's fade does not reach into the bed it is cut round.
    lawn_float[bed_binary] = 0.0
    # #600: past the channel the river's gravel thins out over an irregular
    # fringe instead of stopping on a cell edge (the building beds of #549
    # keep their hard edge). The lawn gives way to it in proportion.
    river_bank_float = np.zeros((h, w), dtype=np.float32)
    if river_paint is not None:
        bed_float = np.maximum(bed_float, river_paint.bed)
        lawn_float *= 1.0 - river_paint.bed
        river_bank_float = river_paint.bank
    bed_float, river_bank_float = spill(bed_float), spill(river_bank_float)
    has_river_paint = river_paint is not None
    river_paint = None

    # =========================================================================
    # Step 3: Compute soft-edge float masks [0.0, 1.0]
    # =========================================================================
    if job:
        job.add_log("Computing soft-edge surface transitions (parallel)...")
        job.progress = 68

    logger.info("Computing soft-edge masks (parallel)...")

    # #391: land cover painted from its polygons. Computed before the rock
    # below: where a polygon says what is above the treeline (a fell, a
    # heath), the treeline rule does not turn it to rock. Steep slopes are
    # still rock everywhere.
    heath_float = spill(soft_edge_mask(heath_binary, transition_px=cover_transition_px))
    fell_float = spill(soft_edge_mask(fell_binary, transition_px=cover_transition_px))
    # #565: a golf course's rough is the tall grass, where no forest stands
    # in it (a wood mapped over the rough keeps its floor and its trees).
    if "fell" in site_binary:
        fell_float = spill(np.maximum(
            fell_float, road_paint_mask(site_binary["fell"] & ~forest_binary),
        ))
    meadow_float = spill(soft_edge_mask(meadow_binary, transition_px=cover_transition_px))
    wetland_float = spill(soft_edge_mask(wetland_binary, transition_px=cover_transition_px))
    # One pass over the map: the treeline's share (needed by rock and
    # forest), and the land cover gives way to a bog mapped inside it.
    treeline_mask = in_tiles(
        {
            "elevation": elevation, "heath": heath_float, "fell": fell_float,
            "meadow": meadow_float, "wetland": wetland_float,
        },
        [_above_the_treeline, _covers_yield_to_the_wetland],
        new=("treeline",),
        flags={"treeline_m": treeline},
        spill=spill,
    )[0]["treeline"]
    # Mapped bare rock, scree or a quarry. A shore that is mapped as rock is a
    # rocky shore: the sand and water-edge rings yield to it (on Lofoten the
    # sea ring painted the skerries 41% sand).
    rock_cover_float = spill(soft_edge_mask(rock_cover_binary, transition_px=cover_transition_px))
    not_rock_cover = spill(1.0 - rock_cover_float)

    # --- Define per-surface compute functions for parallel execution ---
    # scipy.ndimage operations (distance_transform_edt, gaussian_filter)
    # release the GIL, so threads achieve true parallelism for these.

    # #411: the banks the water levelling carved are not rock. Taken out of
    # the slope rule before the blur, so a carved wall does not bleed rock
    # onto the land beside it either; the shore's sand and water-edge rings
    # (or the wetland, or grass) take the share. Mapped rock and the treeline
    # still paint rock there.
    water_banks = carved_water_banks(osm_data.get("water"), bounds, w, h, cell_size_m)
    earthworks = np.zeros((h, w), dtype=bool)
    # #434: so are the road bed's own earthworks: its fills, shoulders and
    # ditch walls. One pixel wider, so the blur of a wall does not reach
    # past it either.
    bed_faces = _vertices_to_faces(road_bed_reshaped, (h, w), min_corners=1)
    if bed_faces.any():
        earthworks |= ndimage.binary_dilation(bed_faces, iterations=1)
    # #605: the dams' embankments, the same way.
    dam_faces = _vertices_to_faces(dam_reshaped, (h, w), min_corners=1)
    crest_faces = _vertices_to_faces(dam_crest, (h, w), min_corners=2)
    if dam_faces.any():
        earthworks |= ndimage.binary_dilation(dam_faces, iterations=1)
    carved_banks = water_banks | earthworks
    del water_banks
    if natural_walls is not None and natural_walls.shape != (h, w):
        logger.warning(
            f"The natural walls are {natural_walls.shape}, not {(h, w)}: not used"
        )
        natural_walls = None

    # #878: the rest of the mapped bedrock, in patches: off the water, the
    # wetlands and the pipeline's own earthworks (both in ``carved_banks``),
    # the crop fields, the lawns and yards, and the ground beside a building.
    outcrops: dict[str, np.ndarray] = {}
    if exposed_rock:
        try:
            from services.exposed_rock import outcrops_by_class

            settled = _rasterize_polygons(osm_data.get("buildings"), bounds, w, h).astype(bool)
            if settled.any():
                settled = ndimage.binary_dilation(
                    settled, np.ones((3, 3), dtype=bool),
                    iterations=max(1, int(round(OUTCROP_BUILDING_CLEAR_M / cell_size_m))),
                )
            for ground in (lawn_float, yard_asphalt_float, yard_dirt_float):
                settled |= ground > 0
            outcrops = outcrops_by_class(
                exposed_rock,
                ~(water_binary | sea_binary | carved_banks | farmland_binary.astype(bool)
                  | row_crop_binary.astype(bool) | settled),
                elevation, slope, bounds, cell_size_m, park=spill,
            )
        except Exception:  # noqa: BLE001 - the steep faces are painted all the same
            logger.warning("The mapped bedrock could not be painted in patches", exc_info=True)
        exposed_rock_stats = {
            name: {
                "mapped_ha": round(float(binary.sum()) * cell_size_m ** 2 / 1e4, 2),
                "share": EXPOSED_ROCK_SHARE[name],
            } for name, binary in exposed_rock.items() if binary.any()
        }
        logger.info(f"Mapped bedrock beside the land cover: {exposed_rock_stats}")
    else:
        exposed_rock_stats = {}
    rock_patch = np.zeros((h, w), dtype=np.float32)
    for name, weight in outcrops.items():
        if name not in EXPOSED_ROCK_KEPT:
            np.maximum(rock_patch, weight, out=rock_patch)
    rock_patch = spill(rock_patch)

    def _compute_rock():
        walls = {} if natural_walls is None else {
            "natural_walls": natural_walls, "earthworks": earthworks,
        }
        steep = in_tiles(
            {
                "slope": slope, "carved_banks": carved_banks, "treeline": treeline_mask,
                "heath": heath_float, "fell": fell_float, "meadow": meadow_float,
                "wetland": wetland_float, **walls,
            },
            [_rock_before_the_blur],
            new=("rock", "wall"),
            flags={"has_walls": natural_walls is not None},
        )[0]
        rock = ndimage.gaussian_filter(steep["rock"], sigma=sigma)
        # Bare rock, scree and quarries (#391), at full weight; and the walls
        # (#878): the blur softens the ground beside a wall, but took nearly
        # half the rock off one two or three faces wide.
        ground = np.maximum(steep["wall"], rock_cover_float)
        for name, weight in outcrops.items():
            if name in EXPOSED_ROCK_KEPT:
                np.maximum(ground, weight, out=ground)
        return np.maximum(rock, ground), spill(ground)

    def _shared_floor(needles: bool, share=needles):
        """#749: one forest floor with one soft edge, towards the open ground,
        split between the two floors. Each with its own edge would leave a
        strip of grass along every line between pine and birch."""
        floor = soft_edge_mask(coniferous_binary | deciduous_binary,
                               transition_px=forest_transition_px)
        share.split(floor, needles)
        return floor

    def _compute_forest_floor():
        """Deciduous forest floor."""
        if needles is None:
            forest = soft_edge_mask(deciduous_binary, transition_px=forest_transition_px)
        else:
            forest = _shared_floor(needles=False)
        in_tiles(
            {"floor": forest, "treeline": treeline_mask, "verge_keep": verge_keep},
            [_floor_below_the_treeline],
        )
        return forest

    def _compute_pine_floor():
        """Coniferous (needleleaved) forest floor."""
        if needles is None:
            pine = soft_edge_mask(coniferous_binary, transition_px=forest_transition_px)
        else:
            pine = _shared_floor(needles=True)
        in_tiles(
            {"floor": pine, "treeline": treeline_mask, "verge_keep": verge_keep},
            [_floor_below_the_treeline],
        )
        return pine

    def _compute_asphalt():
        # The airfield at full weight; services.airfield_paint shapes it and
        # stamp_airfield_concrete paints it concrete after rounding.
        return np.maximum(asphalt_cover, airfield_binary.astype(np.float32))

    def _compute_gravel():
        """Gravel/unpaved roads.

        Full weight on the road, like asphalt and dirt (decided on #271). It
        used to be scaled by 0.8, so even on open ground a gravel road was an
        80/20 blend with grass on its own centreline. The soft edge is
        soft_edge_mask's job.
        """
        # The railway ballast is still drawn as lines (#355).
        return np.maximum(gravel_cover, road_paint_mask(gravel_line_binary))

    def _compute_crop():
        """Agricultural land: farmland polygons (farmland, farmyard, allotments, orchard).

        Full weight inside the field (#481). It used to be scaled by 0.7, so
        every field was a 70/30 blend with grass, and the engine draws a
        surface's procedural plants (cp_wheat_01) in proportion to its layer
        weight: the wheat stood short and sparse where Everon's, at full
        weight, stands tall. The soft edge is soft_edge_mask's job, over
        CROP_EDGE_PX (#543: was 8 px, a 16 m strip of thin wheat).
        """
        return soft_edge_mask(farmland_binary, transition_px=CROP_EDGE_PX)

    def _compute_row_crop():
        """Row crops, vegetables, orchards, energy wood (#394 C2): as crop."""
        if not row_crop_binary.any():
            return np.zeros((h, w), dtype=np.float32)
        return soft_edge_mask(row_crop_binary, transition_px=CROP_EDGE_PX)

    def _compute_dirt():
        """Dirt roads and paths only (farmland is now classified as crop)."""
        return dirt_cover

    def _compute_sand():
        """Sandy shoreline transition zone around water polygons.

        Previously this also painted underwater pixels as sand ("seabed").
        That assumption is wrong for inland Sweden — Lake Storsjön is not a
        beach — and produced surface_sand.png masks where the entire lake
        polygon was painted full-coverage sand (often >30% of the map).
        Underwater pixels are the gravel bed since #695 (they took the
        project's default surface before, wheat on a farmland map).
        """
        sand = np.zeros((h, w), dtype=np.float32)
        if np.any(water_binary):
            water_dilated = ndimage.binary_dilation(water_binary, iterations=sand_transition_px)
            shore_zone = water_dilated & ~water_binary
            sand = soft_edge_mask(shore_zone, transition_px=sand_transition_px)
        # The sea's shore joins the lakes', and mapped rock takes both.
        sand = in_tiles(
            {"ring": sand, "not_rock_cover": not_rock_cover, **by_the_sea},
            [_sand_by_the_sea],
            flags=sea_rings,
        )[0]["ring"]
        if sand_cover_binary.any():
            # Beaches and sand mapped as areas (#391).
            sand = np.maximum(
                sand, soft_edge_mask(sand_cover_binary, transition_px=cover_transition_px),
            )
        return sand

    def _compute_water_edge():
        """Near-water transition zone (outer ring beyond immediate shoreline)."""
        edge = np.zeros((h, w), dtype=np.float32)
        if np.any(water_binary):
            outer_dilated = ndimage.binary_dilation(water_binary, iterations=sand_transition_px * 2)
            inner_dilated = ndimage.binary_dilation(water_binary, iterations=sand_transition_px)
            edge_only = outer_dilated & ~inner_dilated
            edge = soft_edge_mask(edge_only, transition_px=sand_transition_px) * 0.7
        return in_tiles(
            {"ring": edge, "not_rock_cover": not_rock_cover, **by_the_sea},
            [_water_edge_by_the_sea],
            flags=sea_rings,
        )[0]["ring"]

    # #391: distance from the sea, in pixels; one transform feeds both rings.
    # A map with no sea skips it.
    sea_distance = spill(_distance_to(sea_binary))
    by_the_sea = {} if sea_distance is None else {"sea_distance": sea_distance}
    sea_rings = {
        "has_sea": sea_distance is not None,
        "sea_sand_px": sea_sand_px, "sea_fade_px": sea_fade_px,
    }

    # Run all 9 mask computations in parallel threads
    # The pool's width is the CPU budget, and each task's distance transform
    # gets its share of it: three tasks of eight threads each ran on four CPUs.
    workers = SOFT_EDGE_WORKERS_SPILLING if spill.enabled else SOFT_EDGE_WORKERS
    workers = max(1, min(workers, cpu_budget()))

    def _in_share(compute):
        def task():
            with share_of_cpus(workers):
                made = compute()
                return made if isinstance(made, tuple) else spill(made)
        return task

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_rock = pool.submit(_in_share(_compute_rock))
        future_forest = pool.submit(_in_share(_compute_forest_floor))
        future_pine = pool.submit(_in_share(_compute_pine_floor))
        future_asphalt = pool.submit(_in_share(_compute_asphalt))
        future_gravel = pool.submit(_in_share(_compute_gravel))
        future_crop = pool.submit(_in_share(_compute_crop))
        future_row_crop = pool.submit(_in_share(_compute_row_crop))
        future_dirt = pool.submit(_in_share(_compute_dirt))
        future_sand = pool.submit(_in_share(_compute_sand))
        future_water_edge = pool.submit(_in_share(_compute_water_edge))

        rock_float, rock_ground = future_rock.result()
        rock_float = spill(rock_float)
        forest_float = future_forest.result()
        pine_float = future_pine.result()
        asphalt_float = future_asphalt.result()
        gravel_float = future_gravel.result()
        crop_float = future_crop.result()
        row_crop_float = future_row_crop.result()
        dirt_float = future_dirt.result()
        sand_float = future_sand.result()
        water_edge_float = future_water_edge.result()

    # #861: no forest floor close round a building; the grass takes its place,
    # being the complement below. Whatever else is painted there stays.
    clearing_float = _yard_float("clearing")
    if clearing_float.any():
        np.subtract(1.0, clearing_float, out=clearing_float)
        forest_float *= clearing_float
        pine_float *= clearing_float
    del clearing_float

    # =========================================================================
    # Step 4: Normalize all masks to sum to 1.0 at every pixel
    # =========================================================================
    if job:
        job.add_log("Normalizing surface masks (ensuring clean Enfusion import)...")
        job.progress = 70

    logger.info("Normalizing surface masks...")

    # The water nothing but its bed is painted on (``_clear_the_water``):
    # the lakes and river areas, and since #391 the sea.
    water_mask_bool = water_binary.astype(bool) | sea_binary
    # #605: a dam crossing a water polygon is land: its embankment is
    # painted, its top gravel.
    if dam_faces.any():
        water_mask_bool &= ~dam_faces

    # #636: the floor of a power line's corridor through forest
    # (``_power_corridor_floor``): its soft-edged outline, and where its
    # heather grows.
    power_corridor_stats = {"corridor_m2": 0.0, "meadow_m2": 0.0, "heath_m2": 0.0,
                            "kept_forest_floor_m2": 0.0}
    corridor_binary = np.zeros((h, w), dtype=bool)
    if CORRIDOR_SURFACE_ENABLED:
        corridor_binary = (
            _rasterize_polygons(osm_data.get("power_corridors"), bounds, w, h)
            & forest_binary.astype(bool) & ~water_mask_bool
        )
    ground = {
        "rock": rock_float, "forest": forest_float, "pine": pine_float,
        "asphalt": asphalt_float, "gravel": gravel_float, "crop": crop_float,
        "dirt": dirt_float, "sand": sand_float, "water_edge": water_edge_float,
        "heath": heath_float, "fell": fell_float, "meadow": meadow_float,
        "wetland": wetland_float, "row_crop": row_crop_float, "lawn": lawn_float,
        "yard_asphalt": yard_asphalt_float, "yard_dirt": yard_dirt_float,
        "bed": bed_float, "site_gravel": site_gravel_float, "site_sand": site_sand_float,
        "river_bank": river_bank_float, "rock_ground": rock_ground,
        "rock_patch": rock_patch, "water": water_mask_bool, "merge_bed": merge_bed_binary,
        "river_bed": river_bed_binary, "bed_binary": bed_binary, "crest": crest_faces,
    }
    if corridor_binary.any():
        ground["corridor"] = spill(soft_edge_mask(
            corridor_binary,
            transition_px=max(1, int(round(CORRIDOR_SURFACE_EDGE_M / cell_size_m))),
        ))
        ground["heather"] = corridor_heath_patches(
            # By the outline, as the corridor's plants: the scrub under a
            # line says nothing of the forest beside it (#749).
            corridor_binary & (coniferous_binary.astype(bool) if needles is None
                               else needles.conifer_outline()), cell_size_m,
        )

    # The rules of step 4, one pass over the map (``share_the_ground``): the
    # water is cleared, the yards and beds join the roads, the river banks
    # and the power corridors get their grass, the roads, the lawns and the
    # bunkers win their ground, and the masks are normalised, the grass the
    # complement.
    ground, ground_counts = share_the_ground(
        ground, has_river_paint, spill, one_floor=needles is not None)
    (
        rock_float, forest_float, pine_float, asphalt_float,
        gravel_float, crop_float, dirt_float, sand_float, water_edge_float,
        heath_float, fell_float, meadow_float, wetland_float, row_crop_float,
        lawn_float,
    ) = (ground[name] for name in _SHARING)
    grass_float = ground["grass"]
    # For the block merge: a building's bed (ROAD_SURFACES), and the wet bed
    # under water and in the channel, whose gravel stays (#688).
    bed_cells, wet_bed_cells = ground["bed_cells"], ground["wet_bed_cells"]
    # #878: and the cliffs, whose rock stays.
    cliff_cells = ground["cliff_cells"]
    if "corridor" in ground:
        cell_m2 = cell_size_m * cell_size_m
        power_corridor_stats = {
            "corridor_m2": round(float(corridor_binary.sum()) * cell_m2, 1),
            "meadow_m2": round(float(ground["to_meadow"].sum()) * cell_m2, 1),
            "heath_m2": round(float(ground["to_heath"].sum()) * cell_m2, 1),
            "kept_forest_floor_m2": round(float(ground["corridor_kept"].sum()) * cell_m2, 1),
        }
        logger.info(
            f"Power-line corridors: {power_corridor_stats['corridor_m2'] / 1e4:.1f} ha through "
            f"forest, {power_corridor_stats['meadow_m2'] / 1e4:.1f} ha tall grass and "
            f"{power_corridor_stats['heath_m2'] / 1e4:.1f} ha heather"
        )
    # #687: the corridor's rasters, which nothing below reads.
    del ground

    # #449: the open grass varied by place (services.grass_variety). Each is a
    # share of the base grass handed to another grass surface, so the masks
    # still sum to one: dry south-facing hillsides to the fell surface, then
    # tall-grass patches to the meadow surface. Ley and meadow parcels go to
    # the fell surface too (#543: MountainGrass_01, the tallest base-game
    # grass; it was the meadow surface, Grass_03). None reaches the grass that
    # is grass on purpose (built-up land, parks, pasture...) nor an airfield.
    kept_short = _rasterize_polygons(
        land_use, bounds, w, h, filter_tags={"type": sorted(GRASS_VARIETY_EXCLUDED)},
    ) | _rasterize_polygons(
        osm_data.get("fields"), bounds, w, h,
        filter_tags={"type": sorted(GRASS_VARIETY_EXCLUDED)},
    ) | _rasterize_polygons(
        osm_data.get("aeroways"), bounds, w, h, filter_tags={"aeroway": ["aerodrome"]},
    )
    dry = spill(dry_slope_weight(elevation, cell_size_m))
    tall_field = spill(soft_edge_mask(tall_field_binary, transition_px=cover_transition_px))
    # The varieties are optional, so they give way: each adds its surface
    # only to a block that holds it already or has room for it, and the
    # patches are cut again over the blocks with room (``vary_the_grass``).
    varied_ground, variety = vary_the_grass(
        {
            "rock": rock_float, "forest": forest_float, "pine": pine_float,
            "asphalt": asphalt_float, "gravel": gravel_float, "crop": crop_float,
            "dirt": dirt_float, "sand": sand_float, "water_edge": water_edge_float,
            "heath": heath_float, "fell": fell_float, "meadow": meadow_float,
            "wetland": wetland_float, "row_crop": row_crop_float, "lawn": lawn_float,
            "grass": grass_float, "dry": dry, "tall_field": tall_field,
            "kept_short": kept_short, "water": water_mask_bool,
            "verge_zone": verge_zone, "carved_banks": carved_banks,
        },
        grass_variety,
        lambda open_grass, eligible, room=None: grass_patch_weight(
            open_grass, eligible, bounds, cell_size_m, room=room,
        ),
        spill,
        one_floor=needles is not None,
    )
    fell_float, meadow_float, grass_float = (
        varied_ground["fell"], varied_ground["meadow"], varied_ground["grass"],
    )
    del varied_ground
    logger.info(
        f"Grass variety: {variety['dry_slope_px']} px dry hillside, "
        f"{variety['patch_px']} px tall-grass patches"
    )

    # =========================================================================
    # Step 5: Convert to uint8 and save
    # =========================================================================
    if job:
        job.add_log("Saving surface mask files...")
        job.progress = 72

    # Rounded together, not one mask at a time, so the masks sum to exactly
    # 255 on every land pixel (#270). The block merge and the save threshold
    # below can still take a surface away from a pixel; fill_unpainted then
    # gives that share to a surface of its block (#688), not to the
    # project's default surface.
    mask_floats = {
        "grass": grass_float,
        "forest_floor": forest_float,
        "pine_floor": pine_float,
        "asphalt": asphalt_float,
        "gravel": gravel_float,
        "crop": crop_float,
        "row_crop": row_crop_float,
        "dirt": dirt_float,
        "rock": rock_float,
        "sand": sand_float,
        "water_edge": water_edge_float,
        "wetland": wetland_float,
        "heath": heath_float,
        "fell": fell_float,
        "meadow": meadow_float,
        "lawn": lawn_float,
    }
    # Ties between equal fractional parts go to the earlier mask, so the order
    # is a priority: roads first — a road edge pixel is an exact 0.5/0.5 split
    # with the cover beside it, and the road keeps its footprint (#271) — and
    # grass, the complement, last.
    tie_order = [
        "asphalt", "gravel", "dirt", "lawn", "rock", "forest_floor", "pine_floor",
        "wetland", "heath", "fell", "meadow",
        "crop", "row_crop", "sand", "water_edge", "grass",
    ]
    rounded = dict(zip(
        tie_order, quantize_masks_to_uint8([mask_floats[n] for n in tie_order]),
    ))
    mask_arrays = {name: rounded[name] for name in mask_floats}
    mask_arrays["concrete"] = stamp_airfield_concrete(
        mask_arrays, airfield_binary,
        keep_asphalt=(
            (asphalt_cover > 0) | (yard_asphalt_float > 0)
            if airfield_binary.any() else None
        ),
    )

    # #687: the float masks are done with: everything below works on the
    # rounded uint8 masks. Free them before the merge, the saves and the
    # colour map, which on a 10 km map otherwise ran over ~11 GB of floats
    # still held here. The river-bank figures are the last to read them.
    river_bank_stats = {
        "fringe_cells": ground_counts["fringe_cells"],
        "grass_cells": ground_counts["grass_cells"],
    }
    del (
        rounded, mask_floats, dry, tall_field,
        grass_float, rock_float, forest_float, pine_float, asphalt_float, gravel_float,
        crop_float, row_crop_float, dirt_float, sand_float, water_edge_float,
        wetland_float, heath_float, fell_float, meadow_float, lawn_float,
        yard_asphalt_float, yard_dirt_float, bed_float, site_gravel_float,
        site_sand_float, river_bank_float, river_paint, asphalt_cover, median_cover,
        gravel_cover, dirt_cover, treeline_mask, slope, rock_ground, natural_walls, earthworks,
        rock_patch, outcrops, exposed_rock,
        rock_cover_float, not_rock_cover, sea_distance, verge_keep,
        elevation,
    )

    # =========================================================================
    # Step 6: Block saturation check and auto-merge
    # =========================================================================
    if job:
        job.progress = 73

    if needles is not None:
        folded = one_floor_in_full_blocks(mask_arrays)
        if folded:
            logger.info(f"Forest floors: {folded} full block(s) keep one floor of the two")

    faint_rock_gives_way(mask_arrays)

    # Each pass takes one surface out of every over-full block, so a block
    # can need as many passes as there are surfaces over the limit (#391
    # took the count from 10 to 14).
    # Determine default surface for merging (highest coverage).
    # #695: on land: the bed painted under a lake must not make the gravel
    # the surface every merge falls back to.
    land_px = ~water_mask_bool
    coverage_quick = {
        name: _count_pixels(lambda m, on: (m > 128) & on, mask, land_px)
        for name, mask in mask_arrays.items()
    }
    default_surface = max(coverage_quick, key=coverage_quick.get)

    max_merge_passes = max(1, len(mask_arrays) - MAX_SURFACES_PER_BLOCK)
    # What the limit cost (#394 C2): the blocks over it before any merge, and
    # how many blocks each surface was taken out of, over all passes.
    violations_before_merge = 0
    merged_by_surface: dict[str, int] = {}
    for merge_pass in range(max_merge_passes):
        saturation = check_block_saturation(mask_arrays)
        if merge_pass == 0:
            violations_before_merge = saturation["violations"]
        if saturation["violations"] == 0:
            break

        logger.info(
            f"Block saturation pass {merge_pass + 1}: {saturation['violations']} violations "
            f"out of {saturation['total_blocks']} blocks, auto-merging..."
        )
        if job and merge_pass == 0:
            job.add_log(
                f"Found {saturation['violations']} block saturation violations, "
                f"auto-merging to stay within 5-surface limit..."
            )

        mask_arrays = auto_merge_violations(
            mask_arrays,
            default_surface=default_surface,
            saturation=saturation,
            merged=merged_by_surface,
            bed=bed_cells,
            wet_bed=wet_bed_cells,
            cliff=cliff_cells,
        )

    # #688: what the merge took out, and a mask too faint to ship (step 7),
    # would leave the pixel short of 255, and the import fills a shortfall
    # with the default layer (wheat in a stream on SE_632P0). It goes to a
    # surface the block holds instead.
    total_pixels = h * w
    unpainted_filled = leave_out_what_does_not_ship(mask_arrays)
    if unpainted_filled:
        logger.info(f"Unpainted ground: {unpainted_filled} px given to a surface of their block")

    if needles is not None:
        folded = one_floor_where_the_import_counts(mask_arrays)
        if folded:
            logger.info(f"Forest floors: {folded} more block(s) keep one floor for the import")

    bare_px = brown_the_bare_clearings(mask_arrays, bare_ground)
    if bare_px:
        leave_out_what_does_not_ship(mask_arrays)       # it took from other surfaces
        logger.info(f"Fresh clear-cuts: {bare_px * cell_size_m ** 2 / 1e4:.1f} ha of brown ground")

    saturation_final = check_block_saturation(mask_arrays)
    if saturation_final["violations"] > 0:
        logger.warning(
            f"After {max_merge_passes} merge passes, {saturation_final['violations']} "
            f"violations remain"
        )
        if job:
            job.add_log(
                f"WARNING: {saturation_final['violations']} terrain block(s) still exceed the "
                f"5-surface-material limit after auto-merge. Workbench will show "
                f"'Too many layers' warnings when importing the surface masks — see "
                f"SETUP_GUIDE Step 3.5 for how to resolve this in Workbench.",
                "warning",
            )

    # =========================================================================
    # Step 7: Save mask files (only those with actual coverage)
    # =========================================================================
    masks = {}
    skipped_surfaces = []
    # The files are written side by side once the loop below has decided
    # which: Pillow's encoder works outside the GIL, and one PNG after
    # another was 14 s of a 16 km map on one core. What the loop has to say
    # about each mask is logged after they are written, in the same order.
    to_write: list[tuple[Path, np.ndarray]] = []
    mask_notes: list[str] = []

    def _save_mask(name: str, data: np.ndarray):
        path = output_dir / f"surface_{name}.png"
        to_write.append((path, data))
        masks[name] = str(path)

    def _write_png(item):
        path, data = item
        img = Image.fromarray(data)  # uint8 -> "L", no `mode=` (Pillow 13)
        img.save(str(path))

    # A mask is "meaningful" only if it has more than a trivial amount of
    # actual coverage. Anti-aliased polygon edges produce a few thousand
    # dim non-zero pixels along boundaries, which used to ship as nearly-
    # empty PNGs (e.g. surface_water_edge.png at 0.0% coverage with only
    # faint outlines). Require >0.1% of pixels to have meaningful intensity
    # (>=64/255 ≈ 25%) before considering the mask worth saving.
    #
    # Issue #217: that area test alone discards **linear** surfaces. Roads are
    # thin — a 6 m road is 3 px wide at 2 m/px — so even one crossing the whole
    # map covers a tiny fraction of its area, and the bar scales with map size
    # while a road's width does not. On the reported 4096² map the threshold was
    # 16777 px and the asphalt mask had 3911, so the main north-south road
    # shipped with splines but no surface to paint. The same map kept
    # `water_edge`, which is strongly painted *nowhere* (0 px above 128) but
    # hugs enough shoreline to clear an area bar — the rule dropped a surface
    # that wins and kept one that never does.
    #
    # So a mask also ships when it is strongly painted on a meaningful number of
    # pixels, using the same `> 128` measure `compute_coverage_stats` reports as
    # `pixels_dominant`. Faint-outline masks are still excluded, because that is
    # what the intensity test is for — `rock` on that map had 4427 non-zero
    # pixels and none above 128, and is still skipped.
    min_meaningful_pixels = max(1, total_pixels // 1000)  # 0.1% of pixels
    meaningful_intensity_threshold = MEANINGFUL_INTENSITY

    for name, array in mask_arrays.items():
        # Grass is always saved (it's the complement/default surface).
        if name == "grass":
            _save_mask(name, array)
            mask_notes.append(
                f"Wrote surface_{name}.png — {array.shape[1]}x{array.shape[0]} px, "
                f"{float((array >= meaningful_intensity_threshold).mean()) * 100:.1f}% "
                f"coverage (always written as the base surface)"
            )
            continue
        meaningful_pixels = _count_pixels(lambda m: m >= meaningful_intensity_threshold, array)
        strong_pixels = _count_pixels(lambda m: m > STRONG_SURFACE_INTENSITY, array)
        covers_enough_area = meaningful_pixels >= min_meaningful_pixels
        strongly_painted = strong_pixels >= MIN_STRONG_SURFACE_PIXELS
        if covers_enough_area or strongly_painted:
            _save_mask(name, array)
            why = "area" if covers_enough_area else "strongly painted (linear)"
            mask_notes.append(
                f"Wrote surface_{name}.png — {array.shape[1]}x{array.shape[0]} px, "
                f"{meaningful_pixels} painted px "
                f"({meaningful_pixels / total_pixels * 100:.1f}% coverage), "
                f"{strong_pixels} px above {STRONG_SURFACE_INTENSITY} — kept on {why}"
            )
        else:
            skipped_surfaces.append(name)
            mask_notes.append(
                f"Skipping surface_{name}.png — only {meaningful_pixels} "
                f"meaningful pixels (<{min_meaningful_pixels} threshold) and "
                f"{strong_pixels} px above {STRONG_SURFACE_INTENSITY} "
                f"(<{MIN_STRONG_SURFACE_PIXELS})"
            )

    Image.preinit()   # the PNG plugin, loaded before the threads ask for it
    _side_by_side(_write_png, to_write)
    for note in mask_notes:
        logger.info(note)

    if skipped_surfaces:
        logger.info(f"Omitted {len(skipped_surfaces)} empty surface masks: {', '.join(skipped_surfaces)}")
        if job:
            job.add_log(
                f"Omitted {len(skipped_surfaces)} surface masks with no coverage: "
                f"{', '.join(skipped_surfaces)}",
                "info",
            )
    if job:
        job.add_log(f"Saved {len(masks)} surface mask files")

    # =========================================================================
    # Step 8: Compute coverage statistics
    # =========================================================================
    coverage_stats = compute_coverage_stats(mask_arrays, land=land_px)

    logger.info(
        f"Surface coverage: "
        + ", ".join(
            f"{name}: {stats['percentage']}%"
            for name, stats in coverage_stats["per_surface"].items()
        )
    )
    logger.info(
        f"Recommended default: {coverage_stats['recommended_default']} "
        f"({coverage_stats['recommended_default_material']})"
    )
    logger.info(
        f"Block saturation: {violations_before_merge} block(s) over the limit before the merge, "
        f"{saturation_final['violations']} after, out of {saturation_final['total_blocks']}; "
        f"surfaces taken out: "
        + (", ".join(f"{n} {c}" for n, c in sorted(merged_by_surface.items(),
                                                   key=lambda kv: -kv[1])) or "none")
    )

    # =========================================================================
    # Step 8b: The colour map the satellite-map import takes (#448)
    # =========================================================================
    # #630: a golf course's own colours, over the lawn and the sand it has
    # (config.sites.GOLF_COLOUR_SRGB). A pitch, a garden's lawn and a beach
    # are not in it; the weight is the saved mask's, so a block where the
    # lawn gave way to another surface keeps that surface's colour.
    colour_overlay = None
    colour_overlay_info = None
    try:
        from services.colour_overlay import build_colour_overlay, write_colour_overlay
        parts = []
        for kind in GOLF_COLOUR_PRIORITY:
            if kind == GOLF_COURSE_TYPE:
                where, surface = golf_ground, "lawn"
            else:
                where = _rasterize_polygons(_features_of_type(land_use, [kind]), bounds, w, h)
                surface = GOLF_SURFACES[kind]
                # #671: the greens and bunkers read from the photo.
                if golf_photo is not None and kind == "golf_green":
                    where = where | golf_photo.green
                elif golf_photo is not None and kind == "golf_bunker":
                    where = where | golf_photo.bunker
            if where.any() and surface in masks:
                parts.append((where, GOLF_COLOUR_SRGB[kind], mask_arrays[surface]))
        colour_overlay = build_colour_overlay(parts)
        if colour_overlay is not None:
            colour_overlay_info = write_colour_overlay(
                colour_overlay, output_dir, GOLF_COLOUR_NOISE_SCALE,
            )
            covered = np.logical_or.reduce([where for where, _, _ in parts])
            bare = int((covered & (colour_overlay[..., 3] < 128)).sum())
            logger.info(
                f"Golf colours: {colour_overlay_info['painted_px']} px painted; "
                f"{bare} px of {int(covered.sum())} on the courses keep another "
                f"surface's colour (a road, a bed, a wood's edge, a full block)"
            )
    except Exception as e:
        colour_overlay = None
        colour_overlay_info = None
        logger.error(f"Failed to write the colour overlay: {e}", exc_info=True)
        if job:
            job.add_log(f"Could not write colour_overlay.png: {e}", "warning")

    colour_map_path = None
    try:
        from services.colour_map import write_colour_map
        colour_map_path = str(write_colour_map(
            {name: mask_arrays[name] for name in masks},
            coverage_stats["recommended_default"],
            output_dir,
            cell_size_m,
            colour_overlay,
            GOLF_COLOUR_NOISE_SCALE,
        ))
    except Exception as e:
        logger.error(f"Failed to write the colour map: {e}", exc_info=True)
        if job:
            job.add_log(f"Could not write colour_map.png: {e}", "warning")

    # =========================================================================
    # Step 9: Generate combined preview
    # =========================================================================
    try:
        preview = surface_preview(mask_arrays, water_mask_bool)

        preview_path = output_dir / "surface_preview.png"
        # uint8 (H, W, 3) -> "RGB", no `mode=` (removed in Pillow 13).
        Image.fromarray(preview).save(str(preview_path))
        masks["preview"] = str(preview_path)
        logger.info(f"Saved surface preview: {preview_path}")
    except Exception as e:
        logger.error(f"Failed to generate surface preview: {e}", exc_info=True)
        masks["preview"] = None

    # =========================================================================
    # Log summary
    # =========================================================================
    if job:
        default_name = coverage_stats["recommended_default"]
        default_pct = coverage_stats["per_surface"].get(default_name, {}).get("percentage", 0)
        job.add_log(
            f"Surface masks generated: "
            + ", ".join(
                f"{name} {stats['percentage']}%"
                for name, stats in coverage_stats["per_surface"].items()
            ),
            "success"
        )
        job.add_log(
            f"Recommended default surface: {default_name} ({default_pct}%). "
            f"Block violations: {saturation_final['violations']}/{saturation_final['total_blocks']}",
            "success"
        )

    surfaces_present = [s for s in mask_arrays.keys() if s in masks]

    return {
        "masks": masks,
        "mask_count": len(masks) - (1 if "preview" in masks else 0),
        "dimensions": f"{w}x{h}",
        "surfaces": list(mask_arrays.keys()),
        "surfaces_present": surfaces_present,
        "skipped_surfaces": skipped_surfaces,
        "colour_map": colour_map_path,
        # #630: the golf courses' own colours over it, or None.
        "colour_overlay": colour_overlay_info if colour_map_path else None,
        # #671: the golf ground read from the orthophoto (px per class), or
        # the reason it stayed even lawn.
        "golf_photo": golf_photo_stats,
        "coverage": coverage_stats,
        "field_margin": field_margin_stats,
        "road_verge": road_verge_stats,
        # #636: the floor painted in the power lines' corridors through forest.
        "power_corridor": power_corridor_stats,
        # #449: how much of the open grass the dry slopes and patches took.
        "grass_variety": variety,
        # #878: the mapped bedrock beside the land cover, by class.
        "exposed_rock": exposed_rock_stats,
        # #450: how many fields stand and how many are cut.
        "crop_stage": crop_stage,
        # #569: the mask cells painted as a river's wet gravel bed.
        "river_bed_cells": int(river_bed_binary.sum()),
        "deck_bed_cells": int(deck_bed_binary.sum()),
        # #600: cells where the bed's fringe or the bank's tall grass took
        # at least half the ground.
        "river_bank": river_bank_stats,
        # #428: how many lawns and yards were painted, by surface.
        "yards": {kind: len((yards.get(kind) or {}).get("features") or [])
                  for kind in ("lawn", "asphalt", "dirt", "bed", "clearing")},
        "block_saturation": {
            "violations": saturation_final["violations"],
            "total_blocks": saturation_final["total_blocks"],
            "violations_before_merge": violations_before_merge,
            # surface -> blocks it was taken out of to meet the limit
            "merged_by_surface": dict(
                sorted(merged_by_surface.items(), key=lambda kv: -kv[1])
            ),
        },
    }


# ---------------------------------------------------------------------------
# Helper: latitude-interpolated treeline
# ---------------------------------------------------------------------------

def _get_treeline_elevation(country_code: str, bounds: tuple) -> int:
    """
    Get treeline elevation, interpolated by latitude if possible.

    For countries with latitude-dependent treelines (like Norway, where
    treeline ranges from ~1200m in the south to ~900m in the north),
    interpolate based on the centre latitude of the bounding box.

    Args:
        country_code: ISO country code.
        bounds: (west, south, east, north) bounding box.

    Returns:
        Treeline elevation in metres.
    """
    base_treeline = TREELINE_ELEVATION.get(country_code, 1200)

    # Country-specific latitude interpolation
    TREELINE_RANGES = {
        # country: (min_lat, max_lat, treeline_at_min_lat, treeline_at_max_lat)
        "NO": (58.0, 71.0, 1200, 800),    # Southern Norway -> Northern Norway
        "SE": (55.5, 69.0, 1100, 800),     # Southern Sweden -> Northern Sweden
        "FI": (60.0, 70.0, 700, 400),      # Southern Finland -> Northern Finland
    }

    if country_code in TREELINE_RANGES:
        min_lat, max_lat, treeline_south, treeline_north = TREELINE_RANGES[country_code]
        center_lat = (bounds[1] + bounds[3]) / 2  # (south + north) / 2

        # Clamp latitude to range
        t = np.clip((center_lat - min_lat) / (max_lat - min_lat), 0.0, 1.0)
        # Interpolate: south has higher treeline, north has lower
        treeline = int(treeline_south + t * (treeline_north - treeline_south))

        logger.info(
            f"Treeline interpolation for {country_code}: "
            f"lat={center_lat:.1f} -> treeline={treeline}m "
            f"(range: {treeline_south}m @ {min_lat}N to {treeline_north}m @ {max_lat}N)"
        )
        return treeline

    return base_treeline
