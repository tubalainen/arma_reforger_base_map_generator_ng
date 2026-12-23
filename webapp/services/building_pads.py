"""
Where a building stands, and the ground under it (issue #309).

Two things live here because they must never disagree:

* ``place_building`` turns an extracted building into the position, yaw and
  box the buildings layer writes. The layer emitter uses it, and so does the
  leveller below, so a pad is cut exactly where the building is put.
* ``level_building_pads`` flattens the terrain under a building whose
  foundation is shallower than the slope it stands on, or whose floor the
  ground inside its box rises into (#540).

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
from scipy import ndimage

from config.buildings import (
    BUILDING_FLOOR_CLEARANCE_M,
    BUILDING_PAD_CLEARANCE_M,
    BUILDING_PAD_GROW_M,
    BUILDING_PAD_MAX_CHANGE_M,
    BUILDING_PAD_RING_M,
    BUILDING_PAD_RING_PER_M,
    BUILDING_PAD_ROAD_STEP_M,
    BUILDING_PREFAB_ADDON,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_FOUNDATION_M,
    BUILDING_PREFAB_RELATIVE_Y,
    PACK_SLOPE_FALLBACK,
    building_floor_above_origin_m,
    building_floor_lift_m,
    building_sink_m,
    building_yaw_deg,
    local_to_world,
    prefab_placement_offset,
    select_building_prefab,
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


@dataclass
class _Plan:
    """One considered building: where it stands and what was decided."""

    building: dict
    placed: PlacedBuilding
    half: tuple[float, float]
    reach: float                # metres from the box centre the window covers
    rows: slice
    cols: slice
    under: np.ndarray           # every vertex of every cell its box touches
    stand: np.ndarray           # ``under`` without water: the ground it stands on
    free: np.ndarray            # pad vertices (``stand`` and the apron) a pad may rewrite
    ref: tuple[float, float]    # (col, row) the building's height is read at
    foundation: float           # below where it stands, its floor lift taken off
    gap_before: float           # see ``_gap``, on the natural terrain
    floor: float = 0.0          # its floor's height above where it stands (#540)
    rise_before: float = 0.0    # see ``_rise``, on the natural terrain
    inside: Optional[tuple[np.ndarray, np.ndarray]] = None  # see ``_inside``
    pad: Optional[float] = None
    largest: float = 0.0        # the pad's largest cut or fill on its core
    shielded: bool = False      # keeps its natural ground (see below)


def _gap(terrain: np.ndarray, plan: _Plan, dry_only: bool = False) -> float:
    """How far the lowest ground under the building's box lies below the
    bottom of its foundation: > 0 is daylight under a wall. Read at the
    vertices, and the terrain between them is their interpolation, so this
    is never less than the true gap. ``dry_only`` leaves water out."""
    stands_at = _bilinear(terrain, *plan.ref)
    where = plan.stand if dry_only else plan.under
    lowest = float(terrain[plan.rows, plan.cols][where].min())
    return stands_at - plan.foundation - lowest


def _rise(terrain: np.ndarray, plan: _Plan, window: Optional[np.ndarray] = None) -> float:
    """How far the highest ground inside the building's box reaches above
    ``BUILDING_FLOOR_CLEARANCE_M`` under its floor: > 0 is terrain, and its
    grass, coming up through the floor (#540).

    Unlike ``_gap`` this is not read at the vertices: the vertices of the
    cells a box touches reach up to a cell beyond its walls, and ground
    outside the walls may lie above the floor (on 651 buildings of the
    owner's map the vertices saw 72 % of them breached, the ground inside
    the box 38 %). The terrain is sampled inside the box (``_inside``).
    ``window`` replaces the plan's window of ``terrain`` when given.
    """
    if plan.inside is None or not plan.stand.any():
        return -math.inf
    if window is None:
        window = terrain[plan.rows, plan.cols]
        stands_at = _bilinear(terrain, *plan.ref)
    else:
        stands_at = _bilinear_patched(terrain, plan, window)
    highest = float(_bilinear_many(window, *plan.inside).max())
    return highest - (stands_at + plan.floor - BUILDING_FLOOR_CLEARANCE_M)


# Spacing of the points ``_rise`` reads inside a box.
_INSIDE_STEP_M = 0.5


def _inside(placed: PlacedBuilding, half: tuple[float, float], rows: slice,
            cols: slice, cell: float, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(col, row) in the plan's window of points every ``_INSIDE_STEP_M``
    over the placed box, edges included."""
    def axis(h: float) -> np.ndarray:
        n = max(int(math.ceil(2.0 * h / _INSIDE_STEP_M)), 1)
        return np.linspace(-h, h, n + 1)
    lx, lz = np.meshgrid(axis(half[0]), axis(half[1]))
    t = math.radians(placed.yaw_deg)
    c, s = math.cos(t), math.sin(t)
    east = placed.centre_x + lx * c + lz * s          # local_to_world
    north = placed.centre_z - lx * s + lz * c
    col = east.ravel() / cell - cols.start
    row = (height - 1) - north.ravel() / cell - rows.start
    return col, row


def _bilinear_many(window: np.ndarray, col: np.ndarray, row: np.ndarray) -> np.ndarray:
    """``_bilinear`` at many fractional (col, row) of ``window``, clamped."""
    h, w = window.shape
    col = np.clip(col, 0.0, w - 1.0)
    row = np.clip(row, 0.0, h - 1.0)
    c0 = np.minimum(np.floor(col).astype(np.intp), max(w - 2, 0))
    r0 = np.minimum(np.floor(row).astype(np.intp), max(h - 2, 0))
    c1, r1 = np.minimum(c0 + 1, w - 1), np.minimum(r0 + 1, h - 1)
    fc, fr = col - c0, row - r0
    top = window[r0, c0] * (1 - fc) + window[r0, c1] * fc
    bottom = window[r1, c0] * (1 - fc) + window[r1, c1] * fc
    return top * (1 - fr) + bottom * fr


# A rise below this is rounding, not ground in the floor.
_RISE_EPS_M = 1e-6


def _seat(prefab: str) -> tuple[Optional[float], float]:
    """``(foundation, floor)`` of a prefab as the layer stands it: both
    measured from where the engine puts its origin, after the floor lift
    (``building_floor_lift_m``) raised it; the floor also after the sink
    (``building_sink_m``, #541) lowered it. ``(None, 0)`` when unmeasured."""
    foundation = BUILDING_PREFAB_FOUNDATION_M.get(prefab)
    if foundation is None or prefab not in BUILDING_PREFAB_RELATIVE_Y:
        return None, 0.0
    # Not the sink (#541): the villa set down reaches deeper, but its door
    # is on one side, and ground falling away there would leave the door up
    # in the air again. Its pad is judged on its own 0.15 m of foundation.
    return foundation - building_floor_lift_m(prefab), building_floor_above_origin_m(prefab)


def building_ground_masks(
    buildings: Optional[list[dict]],
    transformer,
    shape: tuple[int, int],
    cell_size_m: float,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Where the buildings of a map stand, as two boolean rasters of
    ``shape``: the vertices a building's seat is read from (what ``_gap``
    reads), and those plus the apron of ``BUILDING_PAD_GROW_M`` a pad is
    laid on.

    For whatever shapes the terrain before the plots are levelled and must
    leave a building its ground: the road bed (#317). ``None`` when no
    building has a measured box on the raster.

    An object-pack house also gets the box of the base game building that
    replaces it when its plot cannot be levelled (``_fall_back_to_base``):
    that one is a different size, and it is the one that ships.
    """
    if not buildings or transformer is None or cell_size_m <= 0:
        return None
    height, width = shape
    under_all = np.zeros(shape, dtype=bool)
    apron_all = np.zeros(shape, dtype=bool)
    found = False
    candidates = []
    for building in buildings:
        candidates.append(building)
        swapped = dict(building)
        if _fall_back_to_base(swapped):
            candidates.append(swapped)
    for building in candidates:
        placed = place_building(building, transformer)
        if placed is None or not placed.prefab:
            continue
        half = placed.half_size
        if half is None:
            continue
        reach = math.hypot(half[0], half[1]) + max(BUILDING_PAD_GROW_M, 2.0 * cell_size_m)
        window = _window(placed, reach, cell_size_m, width, height)
        if window is None:
            continue
        rows, cols, dist, under = _box_fields(placed, half, window, cell_size_m, height)
        under_all[rows, cols] |= under
        apron_all[rows, cols] |= under | (dist <= BUILDING_PAD_GROW_M)
        found = True
    return (under_all, apron_all) if found else None


class NaturalSeats:
    """Each building's seat on one natural terrain, for a caller that asks
    ``buildings_needing_their_ground`` about the same buildings on that
    terrain more than once (the road bed, laid again round the buildings it
    harms): ``_gap`` and ``_rise`` on ``natural`` read only the building and
    the natural terrain, so they are the same every time. By the building's
    identity; the caller's, for as long as it holds ``natural`` unchanged."""

    def __init__(self, natural: np.ndarray):
        self.natural = natural
        self.gap: dict[int, float] = {}
        self.rise: dict[int, float] = {}


def buildings_needing_their_ground(
    natural: np.ndarray,
    shaped: np.ndarray,
    buildings: Optional[list[dict]],
    transformer,
    cell_size_m: float,
    seats: Optional[NaturalSeats] = None,
    skip: Optional[set] = None,
) -> list[dict]:
    """The buildings that must keep the ground they stand on when something
    reshapes the terrain before the plots are levelled (the road bed, #317).

    ``natural`` is the terrain before, ``shaped`` what the reshaping would
    make of it with no regard for buildings. A building is returned when

    * ``shaped`` leaves more open ground under it than ``natural`` did, or
    * it needs a pad, on either terrain: a pad is worked out from the plot's
      own ground, and a plot half cut away by a driveway's bed is too steep
      to level (``too_steep``), which costs an object-pack house its place,
      or
    * ``shaped`` pushes ground further into its floor than ``natural`` did
      (#540; a fill that raises the box).

    A building with foundation to spare on both terrains is not returned:
    the road beside it can be level right up to its wall.

    ``seats``: a ``NaturalSeats`` of ``natural``, read and filled.
    ``skip``: the identities (``id``) of buildings the caller has its answer
    for already; they are not looked at and not returned.

    The ground inside the box is read (``_rise``, a point every half metre)
    only where ``shaped`` differs from ``natural`` in the building's window
    or under the point its height is read at: where they are the same, to
    the bit, so are both rises, and the last rule cannot hold.
    """
    if not buildings or transformer is None or cell_size_m <= 0:
        return []
    if natural.shape != shaped.shape:
        return [b for b in buildings if not skip or id(b) not in skip]
    if seats is not None and seats.natural is not natural:
        seats = None
    same_type = natural.dtype == shaped.dtype
    height, width = natural.shape
    out = []
    for building in buildings:
        if skip and id(building) in skip:
            continue
        placed = place_building(building, transformer)
        if placed is None or not placed.prefab:
            continue
        half = placed.half_size
        foundation, floor = _seat(placed.prefab)
        relative = BUILDING_PREFAB_RELATIVE_Y.get(placed.prefab)
        if half is None or foundation is None or relative is None:
            continue
        reach = math.hypot(half[0], half[1]) + max(BUILDING_PAD_GROW_M, 2.0 * cell_size_m)
        window = _window(placed, reach, cell_size_m, width, height)
        if window is None:
            continue
        rows, cols, _, under = _box_fields(placed, half, window, cell_size_m, height)
        if not under.any():
            continue
        ref_x, ref_z = placed.origin if relative else (placed.centre_x, placed.centre_z)
        plan = _Plan(
            building=building, placed=placed, half=half, reach=reach,
            rows=rows, cols=cols, under=under, stand=under, free=under,
            ref=(ref_x / cell_size_m, (height - 1) - ref_z / cell_size_m),
            foundation=foundation, gap_before=0.0, floor=floor,
        )
        key = id(building)
        before = seats.gap.get(key) if seats is not None else None
        if before is None:
            before = _gap(natural, plan)
            if seats is not None:
                seats.gap[key] = before
        after = _gap(shaped, plan)
        risen = False
        if not (
            same_type
            and np.array_equal(natural[rows, cols], shaped[rows, cols])
            and _bilinear(natural, *plan.ref) == _bilinear(shaped, *plan.ref)
        ):
            plan.inside = _inside(placed, half, rows, cols, cell_size_m, height)
            rise_before = seats.rise.get(key) if seats is not None else None
            if rise_before is None:
                rise_before = _rise(natural, plan)
                if seats is not None:
                    seats.rise[key] = rise_before
            # #540: ground pushed into the floor. Ground that was there
            # already is the pads' to level, on whichever terrain.
            risen = _rise(shaped, plan) > max(rise_before, 0.0) + _RISE_EPS_M
        if (
            after > max(before, 0.0) + 1e-6
            or before > -BUILDING_PAD_CLEARANCE_M
            or after > -BUILDING_PAD_CLEARANCE_M
            or risen
        ):
            out.append(building)
    return out


def level_building_pads(
    elevation: np.ndarray,
    buildings: Optional[list[dict]],
    transformer,
    cell_size_m: float,
    protect_mask: Optional[np.ndarray] = None,
    road_mask: Optional[np.ndarray] = None,
    still_open: Optional[list] = None,
    baseline: Optional[np.ndarray] = None,
    road_distance: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """Flatten the ground under every building whose foundation is too
    shallow for the terrain inside its box.

    ``elevation`` is the terrain raster the layer's coordinates resolve
    against: one value per heightmap vertex, row 0 at the north edge, vertex
    spacing ``cell_size_m`` (the convention ``transform_points`` samples
    with). Returns ``(new elevation, stats)``; the input is not modified.

    Per building:

    1. The ground it *stands on* is every vertex of every cell its placed
       box touches (``place_building``): the terrain under the box is the
       interpolation of exactly those.
    2. It needs a pad when that ground falls more than
       ``foundation - BUILDING_PAD_CLEARANCE_M`` below the height its origin
       stands at (the centroid's, for a prefab with absolute Y), or when its
       dry part rises to within ``BUILDING_FLOOR_CLEARANCE_M`` of the floor
       (``_rise``, #540: the terrain and its grass come up through the
       floor). Floor and foundation are measured per prefab, and a prefab
       whose floor lies at its origin is written that much higher
       (``building_floor_lift_m``), so a flat pad always clears its floor.
    3. The pad is flat at the median natural height of the box grown by
       ``BUILDING_PAD_GROW_M`` (the ground it stands on plus an apron), so
       cut and fill balance and the building keeps its altitude as nearly as
       it can. A pad that would move the ground more than
       ``BUILDING_PAD_MAX_CHANGE_M`` is not cut (``too_steep``).
    4. Around the pad the ground returns to the natural terrain over a ring:
       ``BUILDING_PAD_RING_M`` wide, or ``BUILDING_PAD_RING_PER_M`` metres
       per metre of the pad's largest cut or fill when that is more. No
       vertex anywhere moves more than ``BUILDING_PAD_MAX_CHANGE_M``.

    Every decision reads the *original* terrain, so the result does not
    depend on the order of the buildings. Where the ground two buildings
    stand on overlaps, the higher claim wins: higher ground under a wall
    buries it a little, lower ground leaves it in the air.

    Two masks (truthy = keep) mark ground that is not the pad's to move:

    * ``protect_mask``: water and its banks. Never rewritten, and not read
      to decide on a pad or its height: a boathouse half over a carved sea
      bed 20 m down is not a house on a 20 m slope. A building with no dry
      ground gets no pad (``over_water``).
    * ``road_mask``: streets. Never rewritten, but real ground: a building
      stands on the part of a street inside its box like on anything else.

    A building with kept ground inside its box is never raised: its pad is
    at most as high as the building stood, so the part that cannot move does
    not end up further below it.

    The promise, checked on the finished raster for every building, water
    included, and reported as ``made_worse``: no building ends with more
    daylight under it than it had. A pad that would do that to its own
    building is not cut, and one that turns out to do it to a neighbour is
    withdrawn (both ``blocked``); a building that a neighbour's ring would
    undermine keeps its natural ground. What the pads could not fix
    is ``still_open``; those building dicts are appended to the
    ``still_open`` list when one is given.

    ``baseline`` is the terrain "than it had" is measured on, when that is
    not ``elevation``: the raster before the road bed was cut into it (#317).
    A bed that reaches under a house can open ground there as a pad can, and
    counting from the terrain after it would hide that. The pads themselves
    are still decided, and withdrawn, against ``elevation``: that is the only
    ground they can give back.

    ``road_distance``: per vertex, metres to the nearest kept road measured
    from the road itself (its built width and margin), not from the nearest
    kept vertex (#722); ``inf`` where not known. The withdrawal and the bank
    (#712) read the lesser of the two. On a 2 m grid a road's edge lies
    between vertices and reads the next one out; counted from the nearest
    kept vertex, that one stood a whole cell away and could move 0.75 m,
    and the edge with it.
    """
    stats = {
        "considered": 0,
        "levelled": 0,
        "unmeasured": 0,
        "over_water": 0,
        "too_steep": 0,
        "blocked": 0,
        "still_open": 0,
        "made_worse": 0,
        "floor_breached": 0,
        "floor_still_breached": 0,
        "floor_made_worse": 0,
        "floor_buried": 0,
        "near_road": 0,
        "max_cut_m": 0.0,
        "max_fill_m": 0.0,
        "median_change_m": 0.0,
        "changed_vertices": 0,
    }
    if not buildings or transformer is None or cell_size_m <= 0:
        return elevation, stats

    height, width = elevation.shape

    def _mask(mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if mask is None or mask.shape != elevation.shape or not mask.any():
            return None
        return mask.astype(bool)

    if baseline is not None and baseline.shape != elevation.shape:
        baseline = None
    wet, streets = _mask(protect_mask), _mask(road_mask)
    if streets is None or road_distance is None or road_distance.shape != elevation.shape:
        road_distance = None
    kept = wet if streets is None else (streets if wet is None else (wet | streets))

    road_reach: Optional[np.ndarray] = None   # metres to the nearest kept road
    plans: list[_Plan] = []
    for building in buildings:
        placed = place_building(building, transformer)
        if placed is None or not placed.prefab:
            continue
        half = placed.half_size
        foundation, floor = _seat(placed.prefab)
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

        reach = math.hypot(half[0], half[1]) + max(BUILDING_PAD_GROW_M, 2.0 * cell_size_m)
        window = _window(placed, reach, cell_size_m, width, height)
        if window is None:
            continue
        rows, cols, dist, under = _box_fields(placed, half, window, cell_size_m, height)
        stand = under if wet is None else (under & ~wet[rows, cols])
        core = under | (dist <= BUILDING_PAD_GROW_M)
        free = core if kept is None else (core & ~kept[rows, cols])

        # The height the building stands at: its origin's, or the centroid's
        # for a prefab the layer places at an absolute altitude.
        ref_x, ref_z = placed.origin if relative else (placed.centre_x, placed.centre_z)
        plan = _Plan(
            building=building, placed=placed, half=half, reach=reach,
            rows=rows, cols=cols, under=under, stand=stand, free=free,
            ref=(ref_x / cell_size_m, (height - 1) - ref_z / cell_size_m),
            foundation=foundation, gap_before=0.0, floor=floor,
            inside=_inside(placed, half, rows, cols, cell_size_m, height),
        )
        plan.gap_before = _gap(elevation, plan)
        plan.rise_before = _rise(elevation, plan)
        plans.append(plan)
        if plan.rise_before > _RISE_EPS_M:
            stats["floor_breached"] += 1
        if not stand.any():
            stats["over_water"] += 1    # no pad, but it is still judged below
            continue
        if (
            _gap(elevation, plan, dry_only=True) <= -BUILDING_PAD_CLEARANCE_M
            and plan.rise_before <= _RISE_EPS_M
        ):
            continue                # seated, with the clearance to spare,
                                    # and no ground in its floor (#540)

        ground = elevation[rows, cols]
        if not (free & under).any():
            stats["blocked"] += 1   # it stands on kept ground only
            continue
        pad = float(np.median(ground[free]))
        if (under & ~free).any():
            # Kept ground inside the box does not move, so the building is
            # not raised above where it stood.
            pad = min(pad, _bilinear(elevation, *plan.ref))
        largest = float(np.abs(ground[free] - pad).max())
        if largest > BUILDING_PAD_MAX_CHANGE_M:
            stats["too_steep"] += 1
            continue
        if streets is not None:
            # #712: the pad's own ground is not capped by the bank, so a pad
            # that would change it more than a 1-in-RING_PER_M bank from a
            # kept road allows is withdrawn: else the road meets the pad's
            # wall, a trench beside a plinth.
            if road_reach is None:
                # Only read against a change of at most
                # BUILDING_PAD_MAX_CHANGE_M (a pad that would change more
                # was passed over above), so a road further off than that
                # change's bank never withdraws a pad: the distance is
                # worked out that far and a cell more, tile by tile
                # (services.utils.tiles), not over the whole map.
                from services.utils.tiles import edt_within

                road_reach = edt_within(
                    streets,
                    math.ceil(BUILDING_PAD_MAX_CHANGE_M * BUILDING_PAD_RING_PER_M / cell_size_m) + 1,
                    scale=cell_size_m, invert=True,
                )
                if road_distance is not None:
                    np.minimum(road_reach, road_distance, out=road_reach)
            allowed = road_reach[rows, cols] / BUILDING_PAD_RING_PER_M + BUILDING_PAD_ROAD_STEP_M
            if (np.abs(ground - pad) > allowed)[free].any():
                stats["near_road"] += 1
                stats["blocked"] += 1
                continue
        if (under & ~free).any():
            # Would the pad still help? Try it on this building alone.
            patch = ground.copy()
            patch[free] = pad
            stands_at = _bilinear_patched(elevation, plan, patch)
            rise = _rise(elevation, plan, window=patch)
            if (
                stands_at - foundation - float(patch[under].min()) > max(plan.gap_before, 0.0)
                or rise > max(plan.rise_before, 0.0) + _RISE_EPS_M
            ):
                stats["blocked"] += 1
                continue
        plan.pad, plan.largest = pad, largest

    # Each pad was decided alone. Together they can still undermine a
    # building: a ring tilts the ground under a neighbour with little
    # foundation, or two boxes overlap and one pad lifts the other house.
    # Whatever is left worse off than on the natural terrain is given its
    # natural ground back; a pad that harms its own building, or reaches
    # under a building that natural ground alone cannot restore, is
    # withdrawn. Every round only withdraws, so it ends, and in the worst
    # case with the terrain as it was.
    result = elevation.copy()
    banks: dict = {}    # #712: the street bank per band, computed once
    touched = _apply(result, elevation, plans, kept, cell_size_m, None, streets, banks,
                     road_distance)
    for _ in range(_MAX_REPAIR_ROUNDS):
        harmed = [
            plan for plan in plans
            if _gap(result, plan) > max(plan.gap_before, 0.0) + 1e-6
        ]
        # A seated building that a neighbour's ring has pushed ground into
        # the floor of keeps its natural ground (#540). A pad is never
        # withdrawn for that: daylight under a wall is the worse lie.
        raised = [
            plan for plan in plans
            if plan.pad is None and not plan.shielded and plan not in harmed
            and _rise(result, plan) > max(plan.rise_before, 0.0) + _RISE_EPS_M
        ]
        if not harmed and not raised:
            break
        changed = False
        for plan in raised:
            plan.shielded = True
            changed = True
        for plan in harmed:
            if plan.pad is not None:
                plan.pad, plan.shielded = None, True
                stats["blocked"] += 1
                changed = True
            elif not plan.shielded:
                plan.shielded = True
                changed = True
            else:
                for other in plans:
                    if other.pad is not None and _share_ground(plan, other):
                        other.pad, other.shielded = None, True
                        stats["blocked"] += 1
                        changed = True
        if not changed:
            break
        touched = _apply(result, elevation, plans, kept, cell_size_m, touched, streets, banks,
                         road_distance)

    largest_changes = []
    worse: list[str] = []
    for plan in plans:
        after = _gap(result, plan)
        # #541: a house set into the ground (building_sink_m) with ground
        # still in its floor is not seated either; like an open one, it
        # goes back to the base game.
        buried = (
            building_sink_m(plan.placed.prefab or "") > 0.0
            and _rise(result, plan) > _RISE_EPS_M
        )
        if buried:
            stats["floor_buried"] += 1
        if after > 1e-6 or buried:
            stats["still_open"] += 1
            if still_open is not None:
                still_open.append(plan.building)
        had = plan.gap_before if baseline is None else _gap(baseline, plan)
        if after > max(had, 0.0) + 1e-6:
            stats["made_worse"] += 1
            worse.append(
                f"{plan.building.get('osm_id')} "
                f"({(plan.placed.prefab or '').rsplit('/', 1)[-1]}, "
                f"{had:+.2f} m to {after:+.2f} m)"
            )
        rise = _rise(result, plan)
        if rise > _RISE_EPS_M:
            stats["floor_still_breached"] += 1
        rise_had = plan.rise_before if baseline is None else _rise(baseline, plan)
        if rise > max(rise_had, 0.0) + _RISE_EPS_M:
            stats["floor_made_worse"] += 1
        if plan.pad is not None:
            stats["levelled"] += 1
            largest_changes.append(plan.largest)

    if largest_changes and touched is not None:
        # Nothing outside ``touched`` moved, so the raster is read there only,
        # a band of rows at a time.
        rows, cols = touched
        cut = fill = 0.0
        changed = 0
        for top in range(rows.start, rows.stop, _BAND_ROWS):
            band = slice(top, min(top + _BAND_ROWS, rows.stop))
            moved = result[band, cols] - elevation[band, cols]
            cut = max(cut, float(-moved.min()))
            fill = max(fill, float(moved.max()))
            changed += int(np.count_nonzero(np.abs(moved) > 1e-4))
        stats["max_cut_m"] = cut
        stats["max_fill_m"] = fill
        stats["median_change_m"] = float(np.median(largest_changes))
        stats["changed_vertices"] = changed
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
    if stats["made_worse"]:
        logger.warning(
            f"{stats['made_worse']} building(s) have more open ground under "
            "them after levelling than before: OSM "
            + ", ".join(worse[:10]) + (" ..." if len(worse) > 10 else "")
        )
    logger.info(
        f"Building pads: {stats['levelled']} of {stats['considered']} "
        f"buildings levelled (largest cut {stats['max_cut_m']:.2f} m, largest "
        f"fill {stats['max_fill_m']:.2f} m, median largest change "
        f"{stats['median_change_m']:.2f} m, {stats['changed_vertices']} "
        f"vertices changed); {stats['still_open']} still stand over ground "
        "lower than their foundation; ground reached into the floor of "
        f"{stats['floor_breached']}, still {stats['floor_still_breached']}"
    )
    return result, stats


_MAX_REPAIR_ROUNDS = 12


def _share_ground(a: _Plan, b: _Plan) -> bool:
    """Whether two buildings stand on at least one common vertex."""
    r0, r1 = max(a.rows.start, b.rows.start), min(a.rows.stop, b.rows.stop)
    c0, c1 = max(a.cols.start, b.cols.start), min(a.cols.stop, b.cols.stop)
    if r0 >= r1 or c0 >= c1:
        return False
    in_a = a.under[r0 - a.rows.start:r1 - a.rows.start, c0 - a.cols.start:c1 - a.cols.start]
    in_b = b.under[r0 - b.rows.start:r1 - b.rows.start, c0 - b.cols.start:c1 - b.cols.start]
    return bool((in_a & in_b).any())


def seat_buildings(
    elevation: np.ndarray,
    buildings: Optional[list[dict]],
    transformer,
    cell_size_m: float,
    protect_mask: Optional[np.ndarray] = None,
    road_mask: Optional[np.ndarray] = None,
    baseline: Optional[np.ndarray] = None,
    road_distance: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """``level_building_pads``, and for what levelling cannot seat, a
    building that can stand there.

    An object pack's houses are modelled for flat plots. Where the ground
    under one is too steep to level, or is a street's, the building is
    replaced by the base game's choice for the same footprint
    (``select_building_prefab`` without a pack), which has metres of
    foundation, and the pads are worked out again for the new set.

    The swap is made in the building dicts themselves (``enfusion_prefab``,
    ``rotation_deg``, and ``object_pack_fallback`` naming what was there),
    because they are what the buildings layer is written from: the layer,
    the dependency count and the pads then cannot disagree. Reported as
    ``fell_back`` in the stats.
    """
    fell_back = 0
    for _ in range(_MAX_FALLBACK_ROUNDS):
        unseated: list[dict] = []
        result, stats = level_building_pads(
            elevation, buildings, transformer, cell_size_m,
            protect_mask=protect_mask, road_mask=road_mask, still_open=unseated,
            baseline=baseline, road_distance=road_distance,
        )
        swapped = sum(1 for building in unseated if _fall_back_to_base(building))
        if not swapped:
            break
        fell_back += swapped
    else:
        # The last round swapped something: the pads belong to the old set.
        result, stats = level_building_pads(
            elevation, buildings, transformer, cell_size_m,
            protect_mask=protect_mask, road_mask=road_mask, baseline=baseline,
            road_distance=road_distance,
        )
    if fell_back:
        logger.info(
            f"{fell_back} object-pack building(s) stood on ground that could "
            "not be levelled for them and were replaced by the base game's "
            "building for the same footprint"
        )
    stats["fell_back"] = fell_back
    return result, stats


# A swap changes a box, and the pads around it with that, which can leave a
# neighbour open that was seated before. Three rounds settle a town.
_MAX_FALLBACK_ROUNDS = 3


def revert_object_pack(buildings: Optional[list[dict]]) -> int:
    """Give every object-pack building with less foundation than the base
    game's prefab for its footprint that prefab; returns how many changed.

    For a run in which the plots were not levelled at all. The pack's villa
    reaches 0.15 m below its floor: without a pad it shows daylight on almost
    any ground (97 % of them on the Norwegian reference town), where the
    base game's houses bring metres of foundation. A pack building that
    stands as deep as the base game's (the barn) stays.
    """
    return sum(1 for building in buildings or () if _fall_back_to_base(building))


def base_fallback(building: dict) -> Optional[tuple[str, float]]:
    """``(prefab, rotation_deg)`` the building would get if its plot cannot
    be levelled: the base game's choice for the same footprint, when the
    building has an object-pack prefab and that choice has more foundation.
    ``None`` otherwise. Changes nothing."""
    prefab = building.get("enfusion_prefab")
    if prefab not in BUILDING_PREFAB_ADDON:
        return None
    if "road_fallback" in building:
        # #843: that choice would stand on a road (services.houses_off_roads).
        own = building["road_fallback"]
        return (own[0], own[1]) if own else None
    box = building.get("footprint_box_m") or (0.0, 0.0)
    base = PACK_SLOPE_FALLBACK.get(prefab) or select_building_prefab(
        building.get("prefab_category") or "Building_Generic",
        building.get("footprint_bbox_m2") or 0.0,
        (box[0], box[1]),
    )
    if base == prefab or (
        BUILDING_PREFAB_FOUNDATION_M.get(base, 0.0) <= BUILDING_PREFAB_FOUNDATION_M[prefab]
    ):
        return None
    rotation = (
        building_yaw_deg(base, building.get("footprint_bearing_deg") or 0.0)
        if box[0] else 0.0
    )
    return base, rotation


def _fall_back_to_base(building: dict) -> bool:
    """Replace an object-pack prefab by the base game's choice for the same
    footprint, when that has more foundation. ``True`` when it did."""
    fallback = base_fallback(building)
    if fallback is None:
        return False
    building["object_pack_fallback"] = building.get("enfusion_prefab")
    building["enfusion_prefab"], building["rotation_deg"] = fallback
    return True


def _bilinear_patched(elevation: np.ndarray, plan: _Plan, patch: np.ndarray) -> float:
    """``_bilinear`` at the plan's reference point, on the terrain with the
    plan's window replaced by ``patch``."""
    col, row = plan.ref
    height, width = elevation.shape
    col = min(max(col, 0.0), width - 1.0)
    row = min(max(row, 0.0), height - 1.0)
    c0, r0 = int(math.floor(col)), int(math.floor(row))
    c1, r1 = min(c0 + 1, width - 1), min(r0 + 1, height - 1)

    def at(r: int, c: int) -> float:
        if plan.rows.start <= r < plan.rows.stop and plan.cols.start <= c < plan.cols.stop:
            return float(patch[r - plan.rows.start, c - plan.cols.start])
        return float(elevation[r, c])

    fc, fr = col - c0, row - r0
    top = at(r0, c0) * (1 - fc) + at(r0, c1) * fc
    bottom = at(r1, c0) * (1 - fc) + at(r1, c1) * fc
    return top * (1 - fr) + bottom * fr


# Rows of the raster worked on at a time when pads are cut. The scratch
# arrays are this tall, not as tall as the terrain.
_BAND_ROWS = 1024


def _apply(
    result: np.ndarray,
    elevation: np.ndarray,
    plans: list[_Plan],
    kept: Optional[np.ndarray],
    cell: float,
    previous: Optional[tuple[slice, slice]],
    streets: Optional[np.ndarray] = None,
    banks: Optional[dict] = None,
    road_distance: Optional[np.ndarray] = None,
) -> Optional[tuple[slice, slice]]:
    """Cut every planned pad into ``result`` (a copy of ``elevation`` that an
    earlier call may already have cut into; ``previous`` is what that call
    returned). Returns the rectangle of the raster it wrote in, or ``None``.

    #712: ``streets`` (kept, never rewritten) are met on a bank of at most
    1 in ``BUILDING_PAD_RING_PER_M``: an apron or ring vertex moves no more
    than its distance to the nearest street over that. A track or a drive
    the pad lifts with its plot (only streets are kept) otherwise rose a
    metre in the two metres before the street it ends at. The ground a
    building stands on keeps its pad. ``banks`` keeps the bank between
    calls, a tile at a time: the streets never change. ``road_distance``: as for
    ``level_building_pads``, the distance the bank is measured over (#722).

    The work is confined to that rectangle, the one that holds all pads and
    their rings, and done a band of rows at a time: a 16 384 vertex terrain
    must not cost three more arrays of its own size.
    """
    if previous is not None:
        result[previous] = elevation[previous]
    height, width = elevation.shape
    levelled = [plan for plan in plans if plan.pad is not None]
    if not levelled:
        return None

    # The windows: each pad with its ring, and each shielded building.
    rings = []
    for plan in levelled:
        ring_m = max(BUILDING_PAD_RING_M, BUILDING_PAD_RING_PER_M * plan.largest)
        rings.append((plan, ring_m, _window(plan.placed, plan.reach + ring_m, cell, width, height)))
    shielded = [plan for plan in plans if plan.pad is None and plan.shielded]
    row0 = min([w[2] for _, _, w in rings] + [plan.rows.start for plan in shielded])
    row1 = max([w[3] for _, _, w in rings] + [plan.rows.stop for plan in shielded])
    col0 = min([w[0] for _, _, w in rings] + [plan.cols.start for plan in shielded])
    col1 = max([w[1] for _, _, w in rings] + [plan.cols.stop for plan in shielded])
    span = slice(col0, col1)

    for top in range(row0, row1, _BAND_ROWS):
        bottom = min(top + _BAND_ROWS, row1)
        natural = elevation[top:bottom, span]
        out = result[top:bottom, span]

        def local(rows: slice, cols: slice) -> tuple[slice, slice]:
            return (
                slice(rows.start - top, rows.stop - top),
                slice(cols.start - col0, cols.stop - col0),
            )

        # 1. Aprons and rings. Each pad asks every vertex around it for a
        #    change: all of its own (never more than its largest cut or
        #    fill) on the apron, tapering to nothing across the ring. Where
        #    several pads ask, the answer is their average, weighted by how
        #    near each is, so the order of the buildings does not matter and
        #    no vertex moves further than the largest single request.
        asked = np.zeros(natural.shape, dtype=natural.dtype)
        weights = np.zeros(natural.shape, dtype=natural.dtype)
        for plan, ring_m, window in rings:
            if window[3] <= top or window[2] >= bottom:
                continue
            clipped = (window[0], window[1], max(window[2], top), min(window[3], bottom))
            rows, cols, dist, _ = _box_fields(plan.placed, plan.half, clipped, cell, height)
            weight = np.clip(1.0 - (dist - BUILDING_PAD_GROW_M) / ring_m, 0.0, 1.0)
            change = np.clip(plan.pad - elevation[rows, cols], -plan.largest, plan.largest)
            where = local(rows, cols)
            asked[where] += weight * weight * change
            weights[where] += weight
        moved = weights > 0
        change = np.zeros(natural.shape, dtype=natural.dtype)
        change[moved] = asked[moved] / weights[moved]
        if streets is not None and moved.any():
            _cap_to_street_bank(change, moved, streets, top, bottom, span, cell,
                                road_distance, {} if banks is None else banks)
        out[moved] += change[moved]
        del asked, weights, moved, change

        # 2. The ground each building stands on: its pad, or for a shielded
        #    building its natural ground. The highest claim wins.
        claim = np.full(natural.shape, -np.inf, dtype=natural.dtype)
        for plan in plans:
            if plan.pad is None and not plan.shielded:
                continue
            first, last = max(plan.rows.start, top), min(plan.rows.stop, bottom)
            if first >= last:
                continue
            rows = slice(first, last)
            own = slice(first - plan.rows.start, last - plan.rows.start)
            view = claim[local(rows, plan.cols)]
            if plan.pad is not None:
                target = plan.under[own] & plan.free[own]
                view[target] = np.maximum(view[target], plan.pad)
            else:
                target = plan.under[own]
                view[target] = np.maximum(view[target], elevation[rows, plan.cols][target])
        claimed = np.isfinite(claim)
        out[claimed] = claim[claimed]
        del claim, claimed

        if kept is not None:
            np.copyto(out, natural, where=kept[top:bottom, span])
    return slice(row0, row1), span


# The street bank is worked out a tile of this many vertices at a time.
_BANK_TILE = 256


def _cap_to_street_bank(
    change: np.ndarray, moved: np.ndarray, streets: np.ndarray, top: int, bottom: int,
    span: slice, cell: float, road_distance: Optional[np.ndarray], banks: dict,
) -> None:
    """Clip ``change`` (rows ``top:bottom``, columns ``span``) to the street
    bank, in place, where a pad asks for a change (``moved``).

    The bank (``_street_bank``) is a distance transform. It was worked out
    for every band of rows over the whole width between the first pad and
    the last, 18 s of a 16 km map, and read on the few vertices round the
    pads. Here it is worked out for the tiles of a fixed grid that hold such
    a vertex, each once (``banks``, by its place in the grid), side by side.

    What comes out is the same change, to the bit. A tile's window reaches
    ``BUILDING_PAD_MAX_CHANGE_M * BUILDING_PAD_RING_PER_M`` and a cell more
    past it, as a band's did, so a street nearer than that is found by both
    and gives the same bank. With none that near, each of them has a bank of
    more than ``BUILDING_PAD_MAX_CHANGE_M`` (or none), and no pad asks for
    more than that: the clip leaves the change as it is, whichever of the
    two it is given. Where ``road_distance`` is the nearer it is the same
    number in both. And outside ``moved`` the change is not read.
    """
    from concurrent.futures import ThreadPoolExecutor

    from services.utils.parallel import default_workers

    height, width = streets.shape
    tile = _BANK_TILE
    wanted = []
    for tr in range(top // tile, (bottom - 1) // tile + 1):
        r0, r1 = max(tr * tile, top), min((tr + 1) * tile, bottom)
        for tc in range(span.start // tile, (span.stop - 1) // tile + 1):
            c0, c1 = max(tc * tile, span.start), min((tc + 1) * tile, span.stop)
            part = (slice(r0 - top, r1 - top), slice(c0 - span.start, c1 - span.start))
            if moved[part].any():
                own = (slice(r0 - tr * tile, r1 - tr * tile), slice(c0 - tc * tile, c1 - tc * tile))
                wanted.append(((tr, tc), part, own))

    def bank(key):
        tr, tc = key
        return _street_bank(
            streets, tr * tile, min((tr + 1) * tile, height),
            slice(tc * tile, min((tc + 1) * tile, width)), cell, road_distance,
        )

    missing = [key for key, _, _ in wanted if key not in banks]
    count = max(1, min(default_workers(), len(missing)))
    if count == 1:
        made = [bank(key) for key in missing]
    else:
        with ThreadPoolExecutor(max_workers=count, thread_name_prefix="street-bank") as pool:
            made = list(pool.map(bank, missing))
    banks.update(zip(missing, made))
    for key, part, own in wanted:
        cap = banks[key]
        if cap is not None:
            cap = cap[own]
            np.clip(change[part], -cap, cap, out=change[part])


def _street_bank(
    streets: np.ndarray, top: int, bottom: int, span: slice, cell: float,
    road_distance: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """For the rows ``top:bottom`` and columns ``span``: how far each vertex
    may move, its distance to the nearest street over
    ``BUILDING_PAD_RING_PER_M`` (#712), or to the street itself where
    ``road_distance`` says it is nearer (#722). ``None`` with no street
    near."""
    from scipy import ndimage

    height, width = streets.shape
    pad = int(math.ceil(BUILDING_PAD_MAX_CHANGE_M * BUILDING_PAD_RING_PER_M / cell)) + 1
    r0, r1 = max(0, top - pad), min(height, bottom + pad)
    c0, c1 = max(0, span.start - pad), min(width, span.stop + pad)
    near = streets[r0:r1, c0:c1]
    if not near.any():
        return None
    metres = ndimage.distance_transform_edt(~near) * cell
    if road_distance is not None:
        np.minimum(metres, road_distance[r0:r1, c0:c1], out=metres)
    cap = metres[top - r0:bottom - r0, span.start - c0:span.stop - c0] / BUILDING_PAD_RING_PER_M
    return cap.astype(np.float32)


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


def _box_fields(
    placed: PlacedBuilding,
    half: tuple[float, float],
    window: tuple[int, int, int, int],
    cell: float,
    height: int,
) -> tuple[slice, slice, np.ndarray, np.ndarray]:
    """Row and column slices of ``window`` and, per vertex in it:

    * the distance in metres to the placed box (0 inside);
    * whether the vertex is a corner of a cell the box touches. That is the
      case exactly when the box meets the square of the four cells around
      the vertex, and two rectangles meet when none of their four edge
      directions separates them.
    """
    col0, col1, row0, row1 = window
    # A row of eastings and a column of northings: they broadcast to the
    # window (np.meshgrid here was 40 % of this function's time).
    east = (np.arange(col0, col1, dtype=np.float64) * cell - placed.centre_x)[None, :]
    north = (
        ((height - 1) - np.arange(row0, row1, dtype=np.float64)) * cell - placed.centre_z
    )[:, None]
    # world -> the prefab's own frame: the inverse of local_to_world.
    t = math.radians(placed.yaw_deg)
    c, s = math.cos(t), math.sin(t)
    local_x = east * c - north * s
    local_z = east * s + north * c
    out_x = np.maximum(np.abs(local_x) - half[0], 0.0)
    out_z = np.maximum(np.abs(local_z) - half[1], 0.0)

    spread = cell * (abs(c) + abs(s))       # the square, seen along the box's axes
    reach_east = half[0] * abs(c) + half[1] * abs(s)     # the box, along the grid's
    reach_north = half[0] * abs(s) + half[1] * abs(c)
    under = (
        (np.abs(local_x) <= half[0] + spread)
        & (np.abs(local_z) <= half[1] + spread)
        & (np.abs(east) <= reach_east + cell)
        & (np.abs(north) <= reach_north + cell)
    )
    return slice(row0, row1), slice(col0, col1), np.hypot(out_x, out_z), under
