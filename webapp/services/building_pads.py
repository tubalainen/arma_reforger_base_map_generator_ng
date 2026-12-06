"""
Where a building stands, and the ground under it (issue #309).

Two things live here because they must never disagree:

* ``place_building`` turns an extracted building into the position, yaw and
  box the buildings layer writes. The layer emitter uses it, and so does the
  leveller below, so a pad is cut exactly where the building is put.
* ``level_building_pads`` flattens the terrain under a building whose
  foundation is shallower than the slope it stands on.

Why the second exists. The engine stands a building's *origin* on the terrain
and the model hangs from there. A prefab reaches some distance below its
origin (``config.buildings.BUILDING_PREFAB_FOUNDATION_M``): 4-6 m for the
base game's houses, which were built for hillsides, but 0.15 m for a house
modelled for flat ground. On 2 523 real building plots of a generated map the
ground fell below a 0.15 m foundation somewhere inside the box on 96 % of
them, against 1 % for the base game's village house. ``origin - terrain`` is
0 for every one of those buildings, so nothing that checks the origin sees
it; from the street the downhill wall hangs in the air.

Only buildings that need it are touched: the trigger is the measured
foundation, per prefab, so a deep-foundation house on a gentle slope keeps
its natural ground.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config.buildings import (
    BUILDING_PAD_CLEARANCE_M,
    BUILDING_PAD_GROW_M,
    BUILDING_PAD_MAX_CHANGE_M,
    BUILDING_PAD_RING_M,
    BUILDING_PAD_RING_PER_M,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_FOUNDATION_M,
    BUILDING_PREFAB_RELATIVE_Y,
    local_to_world,
    prefab_placement_offset,
    written_yaw_deg,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlacedBuilding:
    """A building as the layer places it, in terrain-local metres
    (x = east, z = north, the frame ``coords`` is written in)."""

    prefab: Optional[str]
    centre_x: float     # the footprint centroid = the prefab's box centre
    centre_z: float
    ground_y: float     # terrain height at the centroid (0 without a DEM)
    yaw_deg: float      # the yaw as written (``written_yaw_deg``)

    @property
    def origin(self) -> tuple[float, float]:
        """(x, z) of the prefab's origin: what ``coords`` gets (#302)."""
        shift_x, shift_z = prefab_placement_offset(self.prefab, self.yaw_deg)
        return self.centre_x - shift_x, self.centre_z - shift_z

    @property
    def half_size(self) -> Optional[tuple[float, float]]:
        """Half the measured box along the prefab's own X and Z, or ``None``
        for an unmeasured prefab."""
        size = BUILDING_PREFAB_FOOTPRINT_M.get(self.prefab or "")
        if not size:
            return None
        return size[0] / 2.0, size[1] / 2.0

    def corners(self) -> Optional[list[tuple[float, float]]]:
        """The box's four corners as terrain (x, z)."""
        half = self.half_size
        if half is None:
            return None
        out = []
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            east, north = local_to_world(sx * half[0], sz * half[1], self.yaw_deg)
            out.append((self.centre_x + east, self.centre_z + north))
        return out


def place_building(
    building: dict,
    transformer,
    elevation_array: Optional[np.ndarray] = None,
) -> Optional[PlacedBuilding]:
    """Where the layer puts ``building`` (an ``extract_building_features``
    entry), or ``None`` when it has no usable centre.

    The one place a building's WGS84 centre becomes terrain coordinates.
    """
    center = building.get("center")
    if not center or len(center) < 2 or transformer is None:
        return None
    points = transformer.transform_points(
        [{"x": float(center[0]), "y": float(center[1]), "z": 0}],
        elevation_array=elevation_array,
    )
    if not points:
        return None
    point = points[0]
    return PlacedBuilding(
        prefab=building.get("enfusion_prefab"),
        centre_x=float(point["x"]),
        centre_z=float(point["z"]),
        ground_y=float(point["y"]),
        yaw_deg=written_yaw_deg(building.get("rotation_deg")),
    )


def _bilinear(elevation: np.ndarray, col: float, row: float) -> float:
    """Terrain height at a fractional (col, row), clamped to the raster."""
    h, w = elevation.shape
    col = min(max(col, 0.0), w - 1.0)
    row = min(max(row, 0.0), h - 1.0)
    c0, r0 = int(math.floor(col)), int(math.floor(row))
    c1, r1 = min(c0 + 1, w - 1), min(r0 + 1, h - 1)
    fc, fr = col - c0, row - r0
    top = elevation[r0, c0] * (1 - fc) + elevation[r0, c1] * fc
    bottom = elevation[r1, c0] * (1 - fc) + elevation[r1, c1] * fc
    return float(top * (1 - fr) + bottom * fr)


def level_building_pads(
    elevation: np.ndarray,
    buildings: Optional[list[dict]],
    transformer,
    cell_size_m: float,
    protect_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """Flatten the ground under every building whose foundation is too
    shallow for the terrain inside its box.

    ``elevation`` is the terrain raster the layer's coordinates resolve
    against: one value per heightmap vertex, row 0 at the north edge, vertex
    spacing ``cell_size_m`` (the convention ``transform_points`` samples
    with). Returns ``(new elevation, stats)``; the input is not modified.

    Per building:

    1. Take the placed box (``place_building``), grown by
       ``BUILDING_PAD_GROW_M``: the *core*.
    2. The building needs a pad when the terrain on the core falls more than
       ``foundation - BUILDING_PAD_CLEARANCE_M`` below the height its origin
       stands at (the centroid's, for a prefab with absolute Y).
    3. The pad is flat at the median terrain height of the core, so cut and
       fill balance and the building keeps its altitude as nearly as it can.
       A pad that would move the ground more than
       ``BUILDING_PAD_MAX_CHANGE_M`` is not cut (``too_steep``).
    4. Around the core the ground returns to the natural terrain over a
       ring: ``BUILDING_PAD_RING_M`` wide, or ``BUILDING_PAD_RING_PER_M``
       metres per metre of the pad's largest cut or fill when that is more.

    Every decision reads the *original* terrain, so the result does not
    depend on the order of the buildings, except where two rings overlap
    (blended in order) or two cores overlap (the later one wins). Cores are
    written after all rings: a neighbour's ring never tilts a pad.

    ``protect_mask`` (truthy = keep) marks vertices that roads and water
    have already shaped. A pad never rewrites those, and it does not read
    them either: a boathouse half over a carved sea bed 20 m down is not a
    house on a 20 m slope, and levelling "under" it would fill the harbour.
    The decision and the pad height come from the building's dry ground
    only; a building with none is left alone and counted as ``over_water``.
    """
    stats = {
        "considered": 0,
        "levelled": 0,
        "unmeasured": 0,
        "over_water": 0,
        "too_steep": 0,
        "max_cut_m": 0.0,
        "max_fill_m": 0.0,
        "median_change_m": 0.0,
        "changed_vertices": 0,
    }
    if not buildings or transformer is None or cell_size_m <= 0:
        return elevation, stats

    height, width = elevation.shape
    protect = None
    if protect_mask is not None and protect_mask.any():
        protect = protect_mask.astype(bool)
    result = elevation.copy()
    cores: list[tuple[slice, slice, np.ndarray, float]] = []
    largest_changes: list[float] = []

    for building in buildings:
        placed = place_building(building, transformer)
        if placed is None or not placed.prefab:
            continue
        half = placed.half_size
        foundation = BUILDING_PREFAB_FOUNDATION_M.get(placed.prefab)
        relative = BUILDING_PREFAB_RELATIVE_Y.get(placed.prefab)
        if half is None or foundation is None or relative is None:
            stats["unmeasured"] += 1
            continue
        if not (
            0.0 <= placed.centre_x <= (width - 1) * cell_size_m
            and 0.0 <= placed.centre_z <= (height - 1) * cell_size_m
        ):
            continue
        stats["considered"] += 1

        # Vertex window that can hold the core. The ring is sized later,
        # once the cut is known.
        reach = math.hypot(half[0], half[1]) + BUILDING_PAD_GROW_M
        core_window = _window(placed, reach, cell_size_m, width, height)
        if core_window is None:
            continue
        rows, cols, dist = _distance_to_box(placed, half, core_window, cell_size_m, height)
        core = dist <= BUILDING_PAD_GROW_M
        if not core.any():
            continue
        ground = elevation[rows, cols]
        if protect is not None:
            dry = core & ~protect[rows, cols]
            if not dry.any():
                stats["over_water"] += 1
                continue
            core_heights = ground[dry]
        else:
            core_heights = ground[core]

        # The height the building's origin stands at, before any pad.
        if relative:
            ref_x, ref_z = placed.origin
        else:
            ref_x, ref_z = placed.centre_x, placed.centre_z
        stands_at = _bilinear(
            elevation, ref_x / cell_size_m, (height - 1) - ref_z / cell_size_m,
        )
        drop = stands_at - float(core_heights.min())
        if drop <= foundation - BUILDING_PAD_CLEARANCE_M:
            continue

        pad_height = float(np.median(core_heights))
        change = np.abs(core_heights - pad_height)
        largest = float(change.max())
        if largest > BUILDING_PAD_MAX_CHANGE_M:
            stats["too_steep"] += 1
            continue
        ring_m = max(BUILDING_PAD_RING_M, BUILDING_PAD_RING_PER_M * largest)

        window = _window(placed, reach + ring_m, cell_size_m, width, height)
        rows, cols, dist = _distance_to_box(placed, half, window, cell_size_m, height)
        weight = np.clip(1.0 - (dist - BUILDING_PAD_GROW_M) / ring_m, 0.0, 1.0)
        view = result[rows, cols]
        view[...] = view * (1.0 - weight) + pad_height * weight
        cores.append((rows, cols, dist <= BUILDING_PAD_GROW_M, pad_height))

        stats["levelled"] += 1
        stats["max_cut_m"] = max(stats["max_cut_m"], float(core_heights.max()) - pad_height)
        stats["max_fill_m"] = max(stats["max_fill_m"], pad_height - float(core_heights.min()))
        largest_changes.append(largest)

    for rows, cols, core, pad_height in cores:
        result[rows, cols][core] = pad_height

    if protect is not None and stats["levelled"]:
        np.copyto(result, elevation, where=protect)

    if largest_changes:
        stats["median_change_m"] = float(np.median(largest_changes))
        stats["changed_vertices"] = int(
            np.count_nonzero(np.abs(result - elevation) > 1e-4)
        )
    for key in ("max_cut_m", "max_fill_m", "median_change_m"):
        stats[key] = round(stats[key], 2)

    if stats["too_steep"]:
        logger.warning(
            f"{stats['too_steep']} building(s) stand on ground that falls too "
            f"far inside their footprint to level (more than "
            f"{BUILDING_PAD_MAX_CHANGE_M:.0f} m of cut or fill); left as is"
        )
    if stats["unmeasured"]:
        logger.warning(
            f"{stats['unmeasured']} building(s) use a prefab with no measured "
            "box, foundation or RELATIVE_Y flag and were not checked for "
            "levelling"
        )
    logger.info(
        f"Building pads: {stats['levelled']} of {stats['considered']} "
        f"buildings levelled (largest cut {stats['max_cut_m']:.2f} m, largest "
        f"fill {stats['max_fill_m']:.2f} m, median largest change "
        f"{stats['median_change_m']:.2f} m, {stats['changed_vertices']} "
        "vertices changed)"
    )
    return result, stats


def _window(
    placed: PlacedBuilding, reach_m: float, cell: float, width: int, height: int,
) -> Optional[tuple[int, int, int, int]]:
    """(col0, col1, row0, row1), end-exclusive, of the vertices within
    ``reach_m`` of the box centre; ``None`` when it misses the raster."""
    col0 = max(int(math.floor((placed.centre_x - reach_m) / cell)), 0)
    col1 = min(int(math.ceil((placed.centre_x + reach_m) / cell)) + 1, width)
    z0 = max(int(math.floor((placed.centre_z - reach_m) / cell)), 0)
    z1 = min(int(math.ceil((placed.centre_z + reach_m) / cell)) + 1, height)
    if col0 >= col1 or z0 >= z1:
        return None
    # Row 0 is the north edge: vertex z index k is row (height - 1) - k.
    return col0, col1, height - z1, height - z0


def _distance_to_box(
    placed: PlacedBuilding,
    half: tuple[float, float],
    window: tuple[int, int, int, int],
    cell: float,
    height: int,
) -> tuple[slice, slice, np.ndarray]:
    """Row and column slices of ``window`` and, per vertex in it, the
    distance in metres to the placed box (0 inside)."""
    col0, col1, row0, row1 = window
    east = np.arange(col0, col1, dtype=np.float64) * cell - placed.centre_x
    north = ((height - 1) - np.arange(row0, row1, dtype=np.float64)) * cell - placed.centre_z
    east, north = np.meshgrid(east, north)
    # world -> the prefab's own frame: the inverse of local_to_world.
    t = math.radians(placed.yaw_deg)
    c, s = math.cos(t), math.sin(t)
    local_x = east * c - north * s
    local_z = east * s + north * c
    out_x = np.maximum(np.abs(local_x) - half[0], 0.0)
    out_z = np.maximum(np.abs(local_z) - half[1], 0.0)
    return slice(row0, row1), slice(col0, col1), np.hypot(out_x, out_z)
