"""
The shore of standing water holds it (#646).

A lake, pond or flat river area is one sheet of water at one level: its
spline lies a cell and a metre outside the source shoreline
(``config.lakes.lake_ring_buffer_m``) and the Lake Generator fills every bit
of ground inside it that is lower than the level. Nothing made sure the
ground at that ring *is* at the level. Where it is not, the sheet ends in
the air:

* at an outlet that falls (a dam or weir that is in the elevation data but
  not on the map): the ground drops a metre or five within a cell or two of
  the shore, so the ring lies on the downstream face;
* where a stream's channel and its banks were cut through the ground that
  held the water (the flowing carve reads the ground along its own line and
  knows nothing of the lake's level);
* where a river's centre line ends just outside its own area and cuts a
  full-width pit there.

``hold_standing_water`` runs on the finished water carve, after the final
smoothing and the dams: within ``LAKE_RIM_CELLS`` cells beyond the ring of
every levelled water cell the ground is raised to ``LAKE_RIM_LIP_M`` above
that water's level wherever it is lower, and from there it falls at
1 : ``LAKE_RIM_SLOPE_RUN`` until it meets the ground. Ground is only ever
raised, by ``LAKE_RIM_MAX_FILL_M`` at most.

Left open is a **mouth**: the channel (its carved half width, no bank) of a
stream, river or canal that gets
water (``WET_WATER_TYPES``, not intermittent) whose surface there is no more
than ``LAKE_RIM_MOUTH_TOLERANCE_M`` below the standing water, and that runs
on beyond the rim. There water meets water. A stream that leaves over a
fall gets the bank across it, a small earth dam, and comes out at its foot.

Never raised: standing water itself (another lake's bed), and whatever
``keep`` marks (the sea, a dam's crest).

Coordinates: the heightmap's own vertex raster; every raster here has its
shape.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
from scipy import ndimage

from config.lakes import (
    LAKE_RIM_CELLS,
    LAKE_RIM_LIP_M,
    LAKE_RIM_MAX_FILL_M,
    LAKE_RIM_MOUTH_TOLERANCE_M,
    LAKE_RIM_SLOPE_RUN,
    lake_ring_buffer_m,
)
from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M, WET_WATER_TYPES

logger = logging.getLogger(__name__)

# A cell counts as reshaped (for the surface masks: earthworks, no slope
# rock, no water paint) when it was raised by more than this.
RESHAPED_MIN_M = 0.3
# A stream "runs on" beyond a rim when it has a sample this many cells
# beyond the rim's outer edge.
_RUN_ON_CELLS = 3
# A stretch of a line meets a water body when it comes this close (cells).
_TOUCH_CELLS = 1.5
# #692: a path's ford never cuts a cell of a raised rim lower than this over
# the water's level.
FORD_RIM_FREEBOARD_M = 0.2


def rim_width_m(cell_size_m: float) -> float:
    """How far beyond a levelled water cell the ground is held above the
    water: the ring's own distance and ``LAKE_RIM_CELLS`` cells, so that
    every vertex the ring's ground is read between is on the bank."""
    return lake_ring_buffer_m(cell_size_m) + LAKE_RIM_CELLS * float(cell_size_m)


def standing_levels(
    lake_level: Optional[np.ndarray], flat_area_level: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """One raster of the level of every standing-water and flat river-area
    cell (NaN elsewhere); a lake's level wins its cells. None without any."""
    levels = None
    for raster in (flat_area_level, lake_level):
        if raster is None:
            continue
        raster = np.asarray(raster, dtype=np.float64)
        levels = raster.copy() if levels is None else np.where(
            np.isfinite(raster), raster, levels,
        )
    if levels is None or not np.isfinite(levels).any():
        return None
    return levels


def _wet_samples(river_profiles, shape) -> Optional[tuple]:
    """Every sample of the lines that get water: ``(cols, rows, surface,
    half_width_px, line index)`` as arrays, the samples on the raster only.
    ``surface`` is the water as written (the carve's surface less
    ``RIVER_SURFACE_BELOW_LEVEL_M``)."""
    rows_n, cols_n = shape
    cols, rows, surf, half, owner = [], [], [], [], []
    for k, profile in enumerate(river_profiles or ()):
        if profile.get("water_type") not in WET_WATER_TYPES:
            continue
        px = np.asarray(profile.get("px"), dtype=np.float64)
        level = profile.get("surface_level")
        if level is None:
            level = profile.get("level")
        level = np.asarray(level, dtype=np.float64)
        if px.ndim != 2 or len(px) < 2 or len(level) != len(px):
            continue
        c = np.rint(px[:, 0]).astype(np.intp)
        r = np.rint(px[:, 1]).astype(np.intp)
        ok = (c >= 0) & (c < cols_n) & (r >= 0) & (r < rows_n) & np.isfinite(level)
        dry = profile.get("intermittent")
        if dry is not None and len(np.atleast_1d(dry)) == len(px):
            ok &= ~np.asarray(dry, dtype=bool)
        if not ok.any():
            continue
        cols.append(c[ok])
        rows.append(r[ok])
        surf.append(level[ok] - RIVER_SURFACE_BELOW_LEVEL_M)
        half.append(np.full(int(ok.sum()), float(profile.get("half_width_px") or 1)))
        owner.append(np.full(int(ok.sum()), k, dtype=np.intp))
    if not cols:
        return None
    return tuple(np.concatenate(v) for v in (cols, rows, surf, half, owner))


def _mouths(
    window, dist_px: np.ndarray, level: np.ndarray, samples, rim_px: float,
    reach_px: float, sloping: Optional[np.ndarray],
) -> tuple[np.ndarray, int]:
    """The cells of one water body's window left open for a stream's water:
    ``(mask, mouths)``. ``dist_px`` / ``level``: each cell's distance to the
    body and the level of its nearest cell of it.

    Each line is read stretch by stretch outside the body. A stretch that
    does not run on beyond the rim (a river's centre line ending a cell
    outside its own area) keeps nothing open. One that meets the body is a
    mouth when its water on the rim is within the tolerance of the body's
    level, and is then open all the way; over a fall it is closed. One that
    only passes by keeps its channel beyond the rim."""
    rs, cs = window
    mask = np.zeros(dist_px.shape, dtype=bool)
    if samples is None:
        return mask, 0
    cols, rows, surf, half, owner = samples
    inside = (rows >= rs.start) & (rows < rs.stop) & (cols >= cs.start) & (cols < cs.stop)
    if not inside.any():
        return mask, 0
    stamp = np.zeros(dist_px.shape)
    count = 0
    for k in np.unique(owner[inside]):
        sel = np.flatnonzero(owner == k)
        here = inside[sel]
        r = rows[sel] - rs.start
        c = cols[sel] - cs.start
        d = np.full(len(sel), np.inf)
        d[here] = dist_px[r[here], c[here]]
        lvl = np.full(len(sel), np.nan)
        lvl[here] = level[r[here], c[here]]
        out = d > 0
        edges = np.flatnonzero(np.diff(np.concatenate(([0], out.astype(np.int8), [0]))))
        for a, b in zip(edges[::2], edges[1::2]):
            dd = d[a:b]
            if float(dd.max()) <= reach_px + _RUN_ON_CELLS:
                continue
            on_rim = dd <= rim_px
            if float(dd.min()) <= _TOUCH_CELLS:
                held = surf[sel][a:b][on_rim] >= lvl[a:b][on_rim] - LAKE_RIM_MOUTH_TOLERANCE_M
                if not held.all():
                    continue
                keep = dd <= reach_px
                count += 1
            else:
                keep = (dd > rim_px) & (dd <= reach_px)
            if keep.any():
                np.maximum.at(
                    stamp, (r[a:b][keep], c[a:b][keep]), half[sel][a:b][keep],
                )
    seeds = stamp > 0
    if not seeds.any():
        return mask, count
    away, (ir, ic) = ndimage.distance_transform_edt(~seeds, return_indices=True)
    mask = away <= stamp[ir, ic]
    if sloping is not None:
        # A river area's water is as wide as the area: the area is open as
        # far as it hangs together with an open channel.
        area = sloping[rs, cs] & (dist_px <= reach_px)
        if (area & mask).any():
            mask |= ndimage.binary_propagation(area & mask, mask=area)
    return mask, count


def hold_standing_water(
    elevation: np.ndarray,
    levels: Optional[np.ndarray],
    cell_size_m: float,
    river_profiles=None,
    keep: Optional[np.ndarray] = None,
    sloping_area_mask: Optional[np.ndarray] = None,
    objects: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[dict]]:
    """Raise the ground round standing water that does not hold it.

    ``levels``: the level of every standing-water and flat river-area cell,
    NaN elsewhere (``standing_levels``). ``river_profiles``: the carved
    flowing lines (``carve_flowing_water``'s ``profiles_out``), for the
    mouths. ``keep``: cells never raised. ``sloping_area_mask``: the river
    areas that flow (no single level).

    Returns ``(elevation, result)``; ``result`` is None when nothing was
    raised, else ``reshaped`` (bool: the cells raised by more than
    ``RESHAPED_MIN_M``) and ``stats``.
    """
    if levels is None or np.shape(levels) != elevation.shape:
        return elevation, None
    levels = np.asarray(levels, dtype=np.float64)
    standing = np.isfinite(levels)
    if not standing.any():
        return elevation, None
    cell = float(cell_size_m)
    rim_px = rim_width_m(cell) / cell
    # The slope beyond the rim can be no longer than the largest fill.
    slope_px = (LAKE_RIM_MAX_FILL_M + LAKE_RIM_LIP_M) * LAKE_RIM_SLOPE_RUN / cell
    reach_px = rim_px + slope_px
    pad = int(math.ceil(reach_px)) + _RUN_ON_CELLS + 2
    rows_n, cols_n = elevation.shape
    blocked = standing.copy()
    if keep is not None and np.shape(keep) == elevation.shape:
        blocked |= np.asarray(keep, dtype=bool)
    sloping = None
    if sloping_area_mask is not None and np.shape(sloping_area_mask) == elevation.shape:
        sloping = np.asarray(sloping_area_mask, dtype=bool) & ~standing
    samples = _wet_samples(river_profiles, elevation.shape)

    target = np.full(elevation.shape, -np.inf)
    on_rim = np.zeros(elevation.shape, dtype=bool)
    # The level of the water each rim cell holds (its nearest water cell's).
    rim_level = np.full(elevation.shape, np.nan)
    mouth_all = np.zeros(elevation.shape, dtype=bool)
    mouths = 0
    # Bodies that touch (a lake and the river area that enters it) are one
    # body here; each cell takes the level of its nearest water cell.
    labels, n = ndimage.label(standing, structure=np.ones((3, 3), dtype=bool))
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        rs = slice(max(0, sl[0].start - pad), min(rows_n, sl[0].stop + pad))
        cs = slice(max(0, sl[1].start - pad), min(cols_n, sl[1].stop + pad))
        own = labels[rs, cs] == i
        dist, (ir, ic) = ndimage.distance_transform_edt(~own, return_indices=True)
        level = levels[rs, cs][ir, ic]
        want = level + LAKE_RIM_LIP_M - np.maximum(dist - rim_px, 0.0) * cell / LAKE_RIM_SLOPE_RUN
        want[dist > reach_px] = -np.inf
        mouth, count = _mouths((rs, cs), dist, level, samples, rim_px, reach_px, sloping)
        mouths += count
        mouth_all[rs, cs] |= mouth & (dist <= reach_px)
        np.maximum(target[rs, cs], want, out=target[rs, cs])
        on_rim[rs, cs] |= dist <= rim_px
        here = (dist <= rim_px) & ~(rim_level[rs, cs] >= level)
        rim_level[rs, cs][here] = level[here]

    ground = np.asarray(elevation, dtype=np.float64)
    fill = np.where(blocked | mouth_all, 0.0, np.maximum(target - ground, 0.0))
    # What stands in the slope beyond the rim keeps its ground: the bank
    # ends steeper at it. On the rim itself the bank comes first (a road or
    # a house there would stand under the water's level without it).
    spared = 0
    if objects is not None and np.shape(objects) == elevation.shape:
        spare = np.asarray(objects, dtype=bool) & ~on_rim & (fill > 0)
        spared = int(spare.sum())
        fill[spare] = 0.0
    capped = fill > LAKE_RIM_MAX_FILL_M
    fill = np.minimum(fill, LAKE_RIM_MAX_FILL_M)
    raised = fill > 0
    if not raised.any():
        return elevation, None
    out = np.asarray(elevation).copy()
    out[raised] = (ground + fill)[raised].astype(out.dtype, copy=False)
    reshaped = fill > RESHAPED_MIN_M
    stats = {
        "bodies": int(n),
        "cells": int(reshaped.sum()),
        "cells_touched": int(raised.sum()),
        "max_fill_m": round(float(fill.max()), 2),
        "fill_m3": round(float(fill.sum()) * cell * cell, 1),
        "capped_cells": int(capped.sum()),
        "mouths_open": int(mouths),
        "object_cells_spared": spared,
    }
    logger.info(
        f"Lake rims: {stats['bodies']} water bodies, ground raised by more than "
        f"{RESHAPED_MIN_M} m on {stats['cells']} cells (up to {stats['max_fill_m']} m, "
        f"{stats['fill_m3']:.0f} m3 in all; {stats['capped_cells']} capped at "
        f"{LAKE_RIM_MAX_FILL_M:.0f} m), {stats['mouths_open']} stream mouth(s) left open"
    )
    rim = raised & on_rim
    return out, {
        "reshaped": reshaped, "stats": stats, "rim": rim,
        "rim_heights": np.asarray(out[rim], dtype=np.float64),
        "rim_levels": np.asarray(rim_level[rim], dtype=np.float64),
    }


def hold_rim_under_fords(
    result: Optional[dict], elevation: np.ndarray, before: np.ndarray, fords,
    size: tuple[float, float],
) -> dict:
    """#692: a path's ford, shaped after the banks were laid, never leaves a
    cell of a raised rim lower than ``FORD_RIM_FREEBOARD_M`` over the water's
    level. A path that fords a stream at an open mouth within the bank's
    strip cut its ramps down to the stream's bed, about a metre under the
    lake's level, and the lake's sheet ended in the air over them.

    ``elevation`` is changed in place: within ``reach_m`` of each ford
    record (``path_fords.shape_fords``' records, terrain-local ``x``,
    ``z``), every rim cell left under that height is put back to it, never
    higher than it was before the road bed (``before``). Returns
    ``{"cells", "max_raise_m"}``."""
    stats = {"cells": 0, "max_raise_m": 0.0}
    if not result or result.get("rim") is None or result.get("rim_levels") is None or not fords:
        return stats
    rim = result["rim"]
    if np.shape(elevation) != rim.shape or np.shape(before) != rim.shape:
        return stats
    rows, cols = rim.shape
    cell_x = float(size[0]) / (cols - 1)
    cell_z = float(size[1]) / (rows - 1)
    rr, cc = np.nonzero(rim)
    floor = np.asarray(result["rim_levels"], dtype=np.float64) + FORD_RIM_FREEBOARD_M
    near = np.zeros(len(rr), dtype=bool)
    xs, zs = cc * cell_x, ((rows - 1) - rr) * cell_z
    for ford in fords:
        try:
            x, z, reach = float(ford["x"]), float(ford["z"]), float(ford["reach_m"])
        except (KeyError, TypeError, ValueError):
            continue
        # The ford's bed is laid across the path too: a few metres more.
        near |= np.hypot(xs - x, zs - z) <= reach + 2.0 * max(cell_x, cell_z)
    now = np.asarray(elevation, dtype=np.float64)[rr, cc]
    want = np.minimum(floor, np.asarray(before, dtype=np.float64)[rr, cc])
    fix = near & np.isfinite(floor) & (now < want - 1e-6)
    if not fix.any():
        return stats
    elevation[rr[fix], cc[fix]] = want[fix].astype(elevation.dtype, copy=False)
    stats["cells"] = int(fix.sum())
    stats["max_raise_m"] = round(float((want - now)[fix].max()), 2)
    logger.info(
        f"Lake rims: {stats['cells']} rim cell(s) under a ford put back to "
        f"{FORD_RIM_FREEBOARD_M} m over the water (up to {stats['max_raise_m']} m)"
    )
    return stats


def bank_after(result: Optional[dict], final: np.ndarray, crossings=None,
               cell_size_m: float = 1.0) -> None:
    """What the later steps (road bed, pads, fords) did to the bank on the
    rim, into ``result["stats"]``: ``cut_later_cells`` / ``cut_later_max_m``
    (rim cells that ended more than 0.05 m lower than the bank left them)
    and ``crossings_on_bank`` (culverts and fords on a raised rim cell).
    ``final`` is on the datum the bank was laid on."""
    if not result or result.get("rim") is None:
        return
    rim = result["rim"]
    if np.shape(final) != rim.shape:
        return
    cut = result["rim_heights"] - np.asarray(final, dtype=np.float64)[rim]
    stats = result["stats"]
    stats["cut_later_cells"] = int((cut > 0.05).sum())
    stats["cut_later_max_m"] = round(float(max(cut.max(initial=0.0), 0.0)), 2)
    rows = rim.shape[0]
    on = 0
    for c in crossings or ():
        try:
            r = int(round((rows - 1) - float(c["z"]) / cell_size_m))
            k = int(round(float(c["x"]) / cell_size_m))
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= r < rows and 0 <= k < rim.shape[1] and rim[r, k]:
            on += 1
    stats["crossings_on_bank"] = on
    if stats["cut_later_cells"] or on:
        logger.warning(
            f"Lake rims: {stats['cut_later_cells']} rim cell(s) cut after the bank was laid "
            f"(up to {stats['cut_later_max_m']} m), {on} stream crossing(s) on the bank"
        )
