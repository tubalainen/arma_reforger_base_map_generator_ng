"""
Water in rivers, streams and canals (#569).

The heightmap step carves every flowing line along its own downhill profile
(``carve_flowing_water``, #304) and hands out, for each line, the samples it
carved and the water level it cut the channel below (``_river_profiles``).
This module turns those into the stretches that hold water: the samples where
water at that level stands in the channel of the *finished* heightmap (after
the smoothing, the road bed and the lakes) and nowhere else.

A sample is dry where

* the line is a ditch, a drain or an intermittent waterway (owner,
  2026-12-16: only streams, rivers and canals get water);
* it lies in standing water, the sea or a river area that got a Lake
  Generator, or within ``RIVER_STANDING_WATER_CLEAR_M`` of one (that water is
  the lake's);
* a road crosses on its embankment there (the culverts of #336);
* the water would not stand ``RIVER_MIN_DEPTH_M`` over the lowest ground
  across the channel (the road bed raised it, the line left the carve), or
  would hang over a bank lower than itself.

The rest, in runs of at least ``RIVER_MIN_STRETCH_M``, is written by the
project generator as a spline at the water surface with a ``RiverEntity``
child, and painted without grass by the surface masks. One plan serves both,
so the masks paint exactly the water the layer writes.

Coordinates: the profiles are in the heightmap raster's pixels (column, row;
row 0 is the north edge). A pixel index maps to terrain-local metres as the
whole pipeline reads the raster (``sample_surface_local``): x = column / (w-1)
x width, z = (h-1-row) / (h-1) x depth.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from config.rivers import (
    RIVER_AREA_BANK_STEP_M,
    RIVER_AREA_EDGE_OVERLAP_M,
    RIVER_AREA_MAX_WIDTH_M,
    RIVER_AREA_SHIFT_RATE,
    RIVER_AREA_SMOOTH_M,
    RIVER_BED_MARGIN_M,
    RIVER_SIMPLIFY_WIDTH_WEIGHT,
    RIVER_CROSSING_CLEAR_M,
    RIVER_GAP_FILL_M,
    RIVER_MAX_POINT_SPACING_M,
    RIVER_MAX_SPLINE_POINTS,
    RIVER_MIN_POINT_SPACING_M,
    RIVER_AREA_SEGMENT_RATIO,
    RIVER_MIN_DEPTH_M,
    RIVER_MIN_STRETCH_M,
    RIVER_SIMPLIFY_HEIGHT_WEIGHT,
    RIVER_SIMPLIFY_TOLERANCE_M,
    RIVER_SPILL_TOLERANCE_M,
    RIVER_STANDING_WATER_CLEAR_M,
    RIVER_SURFACE_BELOW_LEVEL_M,
    WET_WATER_TYPES,
)
from services.utils.terrain_surface import sample_surface

logger = logging.getLogger(__name__)

# The water's width by type, as everywhere else in the pipeline (the carve
# itself, feature_extractor._estimate_river_width).
_WIDTH_M = {"river": 15.0, "stream": 3.0, "canal": 8.0}

# Why a sample is dry, in the order the checks run.
DRY_REASONS = (
    "standing_water", "crossing", "intermittent", "joins_river", "barrier", "unbanked",
    "too_wide", "shallow", "spill",
)

# #628: a rise in the level smaller than this is not reported as a barrier
# (and not dried): the tie of two lines at a junction can leave centimetres.
BARRIER_MIN_RISE_M = 0.3


@dataclass
class RiverStretch:
    """One run of wet samples, downstream order, terrain-local metres.

    ``points`` are (x, y, z): y is the water surface. ``width_m`` is the
    ribbon's width; ``widths``, when set, the width at each point (a river
    drawn as an area, step 2), and ``width_m`` is then their median."""

    water_type: str
    name: str
    width_m: float
    points: list[tuple[float, float, float]] = field(default_factory=list)
    widths: Optional[list[float]] = None

    @property
    def length_m(self) -> float:
        return sum(
            math.hypot(b[0] - a[0], b[2] - a[2])
            for a, b in zip(self.points, self.points[1:])
        )


def empty_stats() -> dict:
    return {
        "lines": 0,
        "lines_wet": 0,
        "lines_dry_type": 0,
        "lines_intermittent": 0,
        "stretches": 0,
        "wet_km": 0.0,
        "dry_km": {reason: 0.0 for reason in DRY_REASONS},
        "short_stretches_dropped": 0,
        # Step 2: water across sloping river areas.
        "area_km": 0.0,
        "area_max_width_m": 0.0,
        # #628: where the ground bars a line higher than the carve cuts (the
        # level rises downstream there): x, z in local metres, the rise.
        "barriers": [],
    }


def _close_gaps(wet: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill runs of False no longer than ``max_gap`` that have True on both
    sides."""
    if max_gap <= 0 or wet.all() or not wet.any():
        return wet
    out = wet.copy()
    n = len(wet)
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        j = i
        while j < n and not wet[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = True
        i = j
    return out


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _rdp(points: np.ndarray, tol: float) -> np.ndarray:
    """Indices kept by Douglas-Peucker on ``points`` (N x D)."""
    n = len(points)
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = points[b] - points[a]
        seg_len2 = float(seg @ seg)
        rel = points[a + 1:b] - points[a]
        if seg_len2 == 0.0:
            dist = np.sqrt((rel * rel).sum(axis=1))
        else:
            t = np.clip(rel @ seg / seg_len2, 0.0, 1.0)
            off = rel - np.outer(t, seg)
            dist = np.sqrt((off * off).sum(axis=1))
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    return np.flatnonzero(keep)


def simplify_stretch(xyz: np.ndarray) -> list[tuple[float, float, float]]:
    """The samples of one wet run reduced to the spline's points: Douglas-
    Peucker in plan and (weighted) height, then no gap longer than
    ``RIVER_MAX_POINT_SPACING_M``. ``xyz`` is N x 3 (x, y, z)."""
    return [
        (float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2]))
        for i in simplify_indices(xyz)
    ]


def simplify_indices(xyz: np.ndarray, widths: Optional[np.ndarray] = None) -> list[int]:
    """The indices ``simplify_stretch`` keeps; with ``widths`` (one per
    sample) the width counts too (``RIVER_SIMPLIFY_WIDTH_WEIGHT``), so a
    point is kept where the river widens or narrows."""
    cols = [xyz[:, 0], xyz[:, 1] * RIVER_SIMPLIFY_HEIGHT_WEIGHT, xyz[:, 2]]
    if widths is not None:
        cols.append(np.asarray(widths, dtype=np.float64) * RIVER_SIMPLIFY_WIDTH_WEIGHT)
    space = np.column_stack(cols)
    idx = _rdp(space, RIVER_SIMPLIFY_TOLERANCE_M)
    # Add back samples where two kept points lie too far apart.
    along = np.concatenate(([0.0], np.cumsum(np.hypot(
        np.diff(xyz[:, 0]), np.diff(xyz[:, 2])))))
    out = [int(idx[0])]
    for b in idx[1:]:
        a = out[-1]
        while along[b] - along[a] > RIVER_MAX_POINT_SPACING_M:
            target = along[a] + RIVER_MAX_POINT_SPACING_M
            nxt = int(np.searchsorted(along, target, side="right")) - 1
            if nxt <= a:
                nxt = a + 1
            if nxt >= b:
                break
            out.append(nxt)
            a = nxt
        out.append(int(b))
    # No two points closer than RIVER_MIN_POINT_SPACING_M (a short segment
    # beside long ones bends the spline's tangents into a fold).
    kept = [out[0]]
    for b in out[1:-1]:
        if along[b] - along[kept[-1]] >= RIVER_MIN_POINT_SPACING_M:
            kept.append(b)
    if len(out) > 1:
        if len(kept) > 1 and along[out[-1]] - along[kept[-1]] < RIVER_MIN_POINT_SPACING_M:
            kept.pop()
        kept.append(out[-1])
    out = kept
    if widths is not None:
        out = _unfold_indices(xyz[:, [0, 2]], np.asarray(widths, dtype=np.float64), out)
    return out


def _unfold_indices(xz: np.ndarray, widths: np.ndarray, idx: list[int]) -> list[int]:
    """Drop interior points of ``idx`` where the water's inner edge would
    fold over itself, the sharpest turn first: where the two end cuts
    h * tan(turn / 2) of a segment (h half the width) exceed its length.
    Workbench reports a fold as "Degenerated triangles detected" in the
    river mesh: on Munich's Isar (importer E2E, 2026-12-17) at 6 points,
    each a bend tighter than half the width or a 170 deg double-back.
    Then, while a segment is ``RIVER_AREA_SEGMENT_RATIO`` times longer than
    its neighbour, the short one's far end goes (the smoothed spline swings
    wide beside a long segment: the one report left after the first pass)."""
    keep = list(idx)
    while len(keep) > 2:
        pts = xz[keep]
        seg = np.diff(pts, axis=0)
        seg_len = np.hypot(seg[:, 0], seg[:, 1])
        unit = seg / np.maximum(seg_len, 1e-9)[:, None]
        turn = np.zeros(len(keep))
        turn[1:-1] = np.arccos(np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1.0, 1.0))
        cut = widths[keep] / 2.0 * np.tan(np.minimum(turn, math.radians(179.0)) / 2.0)
        fold = cut[:-1] + cut[1:] > seg_len
        bad = np.zeros(len(keep), dtype=bool)
        bad[:-1] |= fold
        bad[1:] |= fold
        bad[0] = bad[-1] = False
        if bad.any():
            del keep[int(np.argmax(np.where(bad, turn, -1.0)))]
            continue
        drop = None
        for k in range(len(seg_len) - 1):
            if k > 0 and seg_len[k + 1] > RIVER_AREA_SEGMENT_RATIO * seg_len[k]:
                drop = k          # segment k is short: drop its end away from k + 1
                break
            if k + 2 < len(keep) - 1 and seg_len[k] > RIVER_AREA_SEGMENT_RATIO * seg_len[k + 1]:
                drop = k + 2      # segment k + 1 is short: drop its end away from k
                break
        if drop is None:
            break
        del keep[drop]
    return keep


def _split_long(points: list, limit: int) -> list[list]:
    """Pieces of at most ``limit`` points that share their end points."""
    if len(points) <= limit:
        return [points]
    pieces = []
    start = 0
    while start < len(points) - 1:
        stop = min(start + limit, len(points))
        pieces.append(points[start:stop])
        start = stop - 1
    return pieces


def _running_median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values
    from scipy.ndimage import median_filter

    return median_filter(values, size=window, mode="nearest")


def _ease_steps(level: np.ndarray, along_m: np.ndarray) -> np.ndarray:
    """The level eased through the foot of every step: see
    ``heightmap_generator.ease_level_steps``, which the carve uses to cut
    the channel below this surface (#628). Kept here for a profile that
    carries no ``surface_level`` of its own."""
    from services.heightmap_generator import ease_level_steps

    return ease_level_steps(level, along_m)


def _barrier_runs(level: np.ndarray) -> list[tuple[int, int, float]]:
    """Where the level rises downstream (#628): the carve caps its cut at
    ``FLOW_MAX_CUT_M``, so over a barrier in the ground higher than that (an
    old mill dam, a causeway no road data knows) the level climbs to the
    barrier and falls again behind it. Water does not climb. Each run is
    ``(start, stop, rise_m)``: the samples from the first rise until the
    level is back at or under what it was before it (or the line's end)."""
    level = np.asarray(level, dtype=np.float64)
    out = []
    n = len(level)
    i = 1
    while i < n:
        if level[i] > level[i - 1] + 1e-6:
            before = level[i - 1]
            j = i
            top = level[i]
            while j < n and level[j] > before + 1e-6:
                top = max(top, level[j])
                j += 1
            out.append((i, j, float(top - before)))
            i = j
        else:
            i += 1
    return out


def _territories(profiles, sloping: np.ndarray, line_no: dict) -> np.ndarray:
    """Per pixel of a river area, ``line_no`` of the nearest carved wet line
    (0 outside the areas): where two lines share one area (a canal in its
    own polygon touching the river's), each line's water spans its part."""
    from scipy import ndimage

    h, w = sloping.shape
    seeds = np.zeros((h, w), dtype=np.int32)
    for prof in profiles:
        if prof.get("water_type", "") not in WET_WATER_TYPES:
            continue
        px = np.asarray(prof.get("px"), dtype=np.float64)
        if px.ndim != 2 or len(px) < 2:
            continue
        rc = np.rint(np.clip(px[:, 1], 0.0, h - 1.0)).astype(np.intp)
        cc = np.rint(np.clip(px[:, 0], 0.0, w - 1.0)).astype(np.intp)
        seeds[rc, cc] = line_no[id(prof)]
    if not seeds.any():
        return np.zeros((h, w), dtype=np.int32)
    _, (ir, ic) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    return np.where(sloping, seeds[ir, ic], 0).astype(np.int32)


def _tributaries_in_areas(
    profiles, sloping, reach_mask, elevation, sx, sz, territory, line_no,
) -> dict:
    """{id(profile): mask of its samples inside a sloping river area it only
    flows into}. A tributary ends on the main line (OSM joins them at a
    node): a line whose end lies inside a sloping area, within
    ``_JOIN_PX`` of another line's sample that is not near that line's own
    ends (``_END_GAP_PX``), is dry along the run of its samples inside the area that holds
    that end, as far as the main line's water reaches there (its banks,
    found as ``plan_river_water`` finds them). A line that merely continues
    another (end to end) and a second channel through the area keep their
    water."""
    from scipy.spatial import cKDTree

    h, w = elevation.shape

    lines = []
    for prof in profiles:
        if prof.get("water_type", "") not in WET_WATER_TYPES:
            continue
        px = np.asarray(prof.get("px"), dtype=np.float64)
        if px.ndim != 2 or len(px) < 2:
            continue
        level = np.asarray(prof.get("level"), dtype=np.float64)
        if len(level) != len(px):
            continue
        lines.append((prof, px, level))
    if len(lines) < 2:
        return {}
    pts = np.concatenate([px for _, px, _ in lines])
    owner = np.concatenate([np.full(len(px), k) for k, (_, px, _) in enumerate(lines)])
    local = np.concatenate([np.arange(len(px)) for _, px, _ in lines])
    alongs = [
        np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(px, axis=0).T)))) for _, px, _ in lines
    ]
    along = np.concatenate(alongs)
    total = np.concatenate([np.full(len(a), a[-1]) for a in alongs])
    tree = cKDTree(pts)
    out = {}
    for k, (prof, px, _) in enumerate(lines):
        n = len(px)
        rc = np.rint(np.clip(px[:, 1], 0.0, h - 1.0)).astype(np.intp)
        cc = np.rint(np.clip(px[:, 0], 0.0, w - 1.0)).astype(np.intp)
        inside = sloping[rc, cc]
        mask = np.zeros(n, dtype=bool)
        for end in (0, n - 1):
            if not inside[end]:
                continue
            near = tree.query_ball_point(px[end], _JOIN_PX)
            hits = [
                q for q in near
                if owner[q] != k and _END_GAP_PX < along[q] < total[q] - _END_GAP_PX
            ]
            if not hits:
                continue
            # How far the main line's water reaches at the join: its banks.
            q = hits[0]
            _, mpx, mlevel = lines[owner[q]]
            i = int(local[q])
            j0, j1 = max(i - 2, 0), min(i + 2, len(mpx) - 1)
            t = (mpx[j1] - mpx[j0]) * np.array([sx, -sz])
            t /= max(float(np.hypot(*t)), 1e-9)
            mx, mz = mpx[i, 0] * sx, (h - 1 - mpx[i, 1]) * sz
            (dp, _), (dn, _) = _bank_distances(
                elevation, np.array([mx]), np.array([mz]),
                np.array([-t[1]]), np.array([t[0]]),
                np.array([mlevel[i] - RIVER_SURFACE_BELOW_LEVEL_M]), sx, sz,
                RIVER_AREA_MAX_WIDTH_M, reach_mask, territory, line_no[id(lines[owner[q]][0])],
            )
            reach = float(max(dp[0], dn[0])) + RIVER_AREA_EDGE_OVERLAP_M
            # The run of inside samples that holds this end, as far as that.
            dist = np.hypot((px[:, 0] - mpx[i, 0]) * sx, (px[:, 1] - mpx[i, 1]) * sz)
            a = b = end
            while a > 0 and inside[a - 1] and dist[a - 1] <= reach:
                a -= 1
            while b < n - 1 and inside[b + 1] and dist[b + 1] <= reach:
                b += 1
            mask[a:b + 1] = True
        if mask.any():
            out[id(prof)] = mask
    return out


# A tributary's end lies on the main line: within this many pixels of one
# of its samples, and that sample is more than _END_GAP_PX along the main
# line from its own ends (one line continuing another is no tributary).
_JOIN_PX = 3.0
_END_GAP_PX = 2.0 * _JOIN_PX


def _limit_rate(values: np.ndarray, seg: np.ndarray, rate: float) -> np.ndarray:
    """``values`` moved toward 0 where needed so that it changes by at most
    ``rate`` per metre along the run and is 0 just outside both of its ends
    (``seg``: the metres from the previous sample to each)."""
    out = np.asarray(values, dtype=np.float64).copy()
    prev = 0.0
    for i in range(len(out)):
        lim = rate * float(seg[i])
        out[i] = min(max(out[i], prev - lim), prev + lim)
        prev = out[i]
    prev = 0.0
    nxt = np.concatenate((seg[1:], seg[-1:]))
    for i in range(len(out) - 1, -1, -1):
        lim = rate * float(nxt[i])
        out[i] = min(max(out[i], prev - lim), prev + lim)
        prev = out[i]
    return out


def _bank_distances(
    elevation, x, z, nx, nz, surface, sx, sz, max_half_m, limit, territory=None, own=0,
):
    """For each sample, how far out along +n and -n the ground first rises
    to the water ``surface``, in steps of ``RIVER_AREA_BANK_STEP_M``.

    Returns, per side, (distance, status): status 0 found, 1 the search left
    ``limit`` (the river area and its bank ramp) without finding ground that
    high, 2 no bank within ``max_half_m``. With ``territory`` (per pixel of
    a river area, 1 + the index of the nearest line; 0 elsewhere) the search
    also stops, as at a bank, where it enters another line's part of the
    area: two lines in one area share it, half and half."""
    h, w = elevation.shape
    steps = np.arange(RIVER_AREA_BANK_STEP_M, max_half_m + 1e-9, RIVER_AREA_BANK_STEP_M)
    out = []
    for sign in (1.0, -1.0):
        dist = np.full(len(x), max_half_m)
        status = np.full(len(x), 2, dtype=np.int8)
        open_ = np.ones(len(x), dtype=bool)
        for d in steps:
            idx = np.flatnonzero(open_)
            if not len(idx):
                break
            bx = x[idx] + sign * nx[idx] * d
            bz = z[idx] + sign * nz[idx] * d
            cols = bx / sx
            rows = (h - 1) - bz / sz
            ground = sample_surface(elevation, cols, rows)
            hit = ground >= surface[idx]
            if territory is not None:
                tr = territory[
                    np.clip(np.rint(rows).astype(np.intp), 0, h - 1),
                    np.clip(np.rint(cols).astype(np.intp), 0, w - 1),
                ]
                hit |= (tr != 0) & (tr != own)
            dist[idx[hit]] = d
            status[idx[hit]] = 0
            open_[idx[hit]] = False
            rest = idx[~hit]
            rc = np.clip(np.rint(rows[~hit]).astype(np.intp), 0, h - 1)
            cc = np.clip(np.rint(cols[~hit]).astype(np.intp), 0, w - 1)
            gone = ~limit[rc, cc]
            dist[rest[gone]] = d
            status[rest[gone]] = 1
            open_[rest[gone]] = False
        out.append((dist, status))
    return out


def _disk_offsets(radius_px: float) -> tuple[np.ndarray, np.ndarray]:
    r = int(math.ceil(radius_px))
    dr, dc = np.mgrid[-r:r + 1, -r:r + 1]
    keep = dr * dr + dc * dc <= radius_px * radius_px + 1e-9
    return dr[keep], dc[keep]


def _any_at(mask: np.ndarray, rc: np.ndarray, cc: np.ndarray, offsets) -> np.ndarray:
    """Whether ``mask`` is set at any offset round each (row, col)."""
    h, w = mask.shape
    out = np.zeros(len(rc), dtype=bool)
    for dr, dc in zip(*offsets):
        out |= mask[np.clip(rc + dr, 0, h - 1), np.clip(cc + dc, 0, w - 1)]
    return out


def _min_at(raster: np.ndarray, rc: np.ndarray, cc: np.ndarray, half: int) -> np.ndarray:
    """The lowest value of ``raster`` in the (2*half+1)^2 window round each
    (row, col) -- a minimum filter read at the samples only, which costs
    nothing on a 16384 grid."""
    h, w = raster.shape
    out = np.full(len(rc), np.inf)
    for dr in range(-half, half + 1):
        rr = np.clip(rc + dr, 0, h - 1)
        for dc in range(-half, half + 1):
            np.minimum(out, raster[rr, np.clip(cc + dc, 0, w - 1)], out=out)
    return out


def plan_river_water(
    profiles: Optional[Iterable[dict]],
    elevation: Optional[np.ndarray],
    terrain_size_m: Optional[tuple[float, float]],
    *,
    lake_level: Optional[np.ndarray] = None,
    river_area_level: Optional[np.ndarray] = None,
    sea_mask: Optional[np.ndarray] = None,
    sloping_area_mask: Optional[np.ndarray] = None,
    stream_crossings: Iterable[dict] = (),
) -> tuple[Optional[list[RiverStretch]], dict]:
    """The wet stretches of every carved flowing line (see the module doc).

    ``profiles``: the heightmap step's ``_river_profiles``; None when the
    carve did not run or failed, and then the result is ``(None, stats)``:
    no plan, so the lines stay bare splines. ``elevation``: the finished
    heightmap (``_elevation_array``), whose raster the profiles' pixels
    index. ``lake_level`` / ``river_area_level``: the heightmap's per-vertex
    water level of standing water and of the river areas carved flat (NaN
    elsewhere). ``sea_mask``: the sea it carved. ``sloping_area_mask``: the
    river areas it did not level flat. Their floor is carved across the whole
    area, so a line's water there spans it (step 2): a width per sample from
    bank to bank, up to ``RIVER_AREA_MAX_WIDTH_M``; a sample with no bank on
    a side inside the area and its bank ramp is dry (``unbanked``), one wider
    than the limit too (``too_wide``).
    ``stream_crossings``:
    ``find_stream_crossings`` records (local metres, ``road_half_m``).
    """
    from services.heightmap_generator import FLOW_BANK_PX as _BANK_PX

    stats = empty_stats()
    if profiles is None or elevation is None or not terrain_size_m:
        return None, stats
    profiles = list(profiles)
    stretches: list[RiverStretch] = []
    if not profiles:
        return stretches, stats

    elevation = np.asarray(elevation, dtype=np.float64)
    h, w = elevation.shape
    width_m, depth_m = float(terrain_size_m[0]), float(terrain_size_m[1])
    sx = width_m / (w - 1)          # metres per pixel, x
    sz = depth_m / (h - 1)          # metres per pixel, z
    cell_m = 0.5 * (sx + sz)

    # Standing water (lakes, ponds, reservoirs, flat river areas) and the
    # sea, read within the reach of their own water round each sample.
    standing = np.zeros((h, w), dtype=bool)
    for raster in (lake_level, river_area_level):
        if raster is not None and np.shape(raster) == (h, w):
            standing |= np.isfinite(np.asarray(raster, dtype=np.float64))
    if sea_mask is not None and np.shape(sea_mask) == (h, w):
        standing |= np.asarray(sea_mask, dtype=bool)
    standing_offsets = _disk_offsets(RIVER_STANDING_WATER_CLEAR_M / cell_m)
    has_standing = bool(standing.any())
    sloping = None
    if sloping_area_mask is not None and np.shape(sloping_area_mask) == (h, w):
        sloping = np.asarray(sloping_area_mask, dtype=bool)
        if not sloping.any():
            sloping = None
    sloping_reach = None
    if sloping is not None:
        from scipy import ndimage

        # The area and its bank ramp: a bank search that leaves it has found
        # no ground to hold the water.
        sloping_reach = ndimage.binary_dilation(sloping, iterations=_BANK_PX + 2)
    # Which line a sloping area belongs to, and which lines only flow into
    # one (a tributary ends at the main line, inside the area): the area's
    # water is its own line's, spread bank to bank, and a tributary widened
    # across it as well would lay a second sheet of water over the first.
    territory = None
    line_no = {id(p): k + 1 for k, p in enumerate(profiles)}
    if sloping is not None:
        territory = _territories(profiles, sloping, line_no)
    joins = (
        _tributaries_in_areas(
            profiles, sloping, sloping_reach, elevation, sx, sz, territory, line_no,
        )
        if sloping is not None else {}
    )

    crossings = [
        (float(c["x"]), float(c["z"]), float(c.get("road_half_m") or 0.0) + RIVER_CROSSING_CLEAR_M)
        for c in (stream_crossings or [])
        if c.get("x") is not None and c.get("z") is not None
    ]
    crossing_tree = None
    if crossings:
        from scipy.spatial import cKDTree

        crossing_tree = cKDTree(np.array([(c[0], c[1]) for c in crossings]))
        crossing_reach = np.array([c[2] for c in crossings])

    for prof in profiles:
        stats["lines"] += 1
        water_type = prof.get("water_type", "")
        if water_type not in WET_WATER_TYPES:
            stats["lines_dry_type"] += 1
            continue
        px = np.asarray(prof.get("px"), dtype=np.float64)
        level = np.asarray(prof.get("level"), dtype=np.float64)
        if px.ndim != 2 or len(px) < 2 or len(level) != len(px):
            continue
        n = len(px)
        intermittent = np.broadcast_to(
            np.asarray(prof.get("intermittent", False), dtype=bool), (n,)
        ) if np.ndim(prof.get("intermittent", False)) == 0 else np.asarray(
            prof.get("intermittent"), dtype=bool,
        )
        if len(intermittent) != n:
            intermittent = np.zeros(n, dtype=bool)
        if intermittent.all():
            stats["lines_intermittent"] += 1
            continue

        cols = np.clip(px[:, 0], 0.0, w - 1.0)
        rows = np.clip(px[:, 1], 0.0, h - 1.0)
        x = cols * sx
        z = (h - 1 - rows) * sz
        step0 = np.hypot(np.diff(cols * sx), np.diff((h - 1 - rows) * sz))
        # #628: the surface the carve cut the channel below; a profile
        # without one (an older caller) is eased here as before.
        eased = prof.get("surface_level")
        if eased is None or len(eased) != n:
            eased = _ease_steps(level, np.concatenate(([0.0], np.cumsum(step0))))
        surface = np.asarray(eased, dtype=np.float64) - RIVER_SURFACE_BELOW_LEVEL_M
        # Water does not climb over a barrier the carve could not cut.
        dry_barrier = np.zeros(n, dtype=bool)
        for b0, b1, rise in _barrier_runs(level):
            if rise < BARRIER_MIN_RISE_M:
                continue
            dry_barrier[b0:b1] = True
            k = b0 + int(np.argmax(level[b0:b1]))
            stats["barriers"].append({
                "x": round(float(x[k]), 1),
                "z": round(float(z[k]), 1),
                "rise_m": round(rise, 2),
                "name": str(prof.get("name") or ""),
                "water_type": water_type,
            })
        width = _WIDTH_M.get(water_type, 5.0)
        step = np.hypot(np.diff(x), np.diff(z))
        seg_len = np.concatenate(([step[0]], step))

        rc = np.rint(rows).astype(np.intp)
        cc = np.rint(cols).astype(np.intp)

        # 1. Standing water and the sea.
        dry_standing = (
            _any_at(standing, rc, cc, standing_offsets) if has_standing
            else np.zeros(n, dtype=bool)
        )

        # 1b. Step 2: a river area with no single level. Its floor is carved
        # across the whole area, so the water spans it: at each sample, from
        # the bank on one side to the bank on the other (where the ground
        # rises to the water surface), centred between them.
        widths = np.full(n, width)
        in_area = (
            sloping[rc, cc] & ~dry_standing if sloping is not None
            else np.zeros(n, dtype=bool)
        )
        dry_joins = in_area & joins.get(id(prof), np.zeros(n, dtype=bool))
        in_area &= ~dry_joins
        dry_unbanked = np.zeros(n, dtype=bool)
        dry_too_wide = np.zeros(n, dtype=bool)
        if in_area.any():
            tx0 = np.gradient(x)
            tz0 = np.gradient(z)
            nrm = np.hypot(tx0, tz0)
            nrm[nrm == 0] = 1.0
            ax, az = -tz0 / nrm, tx0 / nrm
            (d_pos, st_pos), (d_neg, st_neg) = _bank_distances(
                elevation, x[in_area], z[in_area], ax[in_area], az[in_area],
                surface[in_area], sx, sz, RIVER_AREA_MAX_WIDTH_M, sloping_reach,
                territory, line_no[id(prof)],
            )
            dp = np.zeros(n)
            dn = np.zeros(n)
            dp[in_area] = d_pos
            dn[in_area] = d_neg
            status = np.zeros(n, dtype=np.int8)
            status[in_area] = np.maximum(st_pos, st_neg)
            dry_unbanked = in_area & (status == 1)
            # The line need not run down the middle, so each side may reach
            # the whole limit; it is the span that may not.
            dry_too_wide = in_area & (status != 1) & (
                (status == 2) | (dp + dn + 2.0 * RIVER_AREA_EDGE_OVERLAP_M > RIVER_AREA_MAX_WIDTH_M)
            )
            mean_step0 = float(np.mean(step)) if len(step) else 1.0
            window = max(1, int(round(RIVER_AREA_SMOOTH_M / max(mean_step0, 1e-6))) | 1)
            shift = np.zeros(n)
            for a, b in _runs(in_area):
                # A running median takes out a tributary's mouth or a bay; the
                # minimum with the raw distance keeps every narrows (never
                # wider than the banks measured here).
                dp[a:b] = np.minimum(dp[a:b], _running_median(dp[a:b], window))
                dn[a:b] = np.minimum(dn[a:b], _running_median(dn[a:b], window))
                # The centre moves over to the middle of the area gradually,
                # from nothing where the line enters and back where it
                # leaves: a spline that turns sharply sideways tilts its
                # cross-section, and the water's edge with it.
                shift[a:b] = _limit_rate(
                    (dp[a:b] - dn[a:b]) / 2.0, seg_len[a:b], RIVER_AREA_SHIFT_RATE,
                )
            half = np.minimum(dp - shift, dn + shift)
            widths[in_area] = np.minimum(
                np.maximum(width, 2.0 * (half[in_area] + RIVER_AREA_EDGE_OVERLAP_M)),
                RIVER_AREA_MAX_WIDTH_M,
            )
            x = np.where(in_area, x + ax * shift, x)
            z = np.where(in_area, z + az * shift, z)
            stats["area_km"] += float(seg_len[in_area].sum()) / 1000.0
            ok = in_area & ~dry_unbanked & ~dry_too_wide
            if ok.any():
                stats["area_max_width_m"] = max(
                    stats["area_max_width_m"], float(widths[ok].max()),
                )
            cols = np.clip(x / sx, 0.0, w - 1.0)
            rows = np.clip((h - 1) - z / sz, 0.0, h - 1.0)
            rc = np.rint(rows).astype(np.intp)
            cc = np.rint(cols).astype(np.intp)

        # 2. Road crossings on an embankment.
        dry_crossing = np.zeros(n, dtype=bool)
        if crossing_tree is not None:
            dist, idx = crossing_tree.query(
                np.column_stack((x, z)), distance_upper_bound=float(crossing_reach.max()),
            )
            hit = np.isfinite(dist)
            dry_crossing[hit] = dist[hit] <= crossing_reach[idx[hit]]

        # 3. Depth over the ground: at the written point itself (where a
        # road embankment's toe or a smoothed channel can lift it), and over
        # the lowest ground across the channel.
        hw_px = max(1, int(prof.get("half_width_px") or 1))
        bed = np.maximum(
            _min_at(elevation, rc, cc, hw_px), sample_surface(elevation, cols, rows),
        )
        dry_shallow = (surface - bed) < RIVER_MIN_DEPTH_M

        # 4. The banks hold it: on each side, the ground rises to the water
        # surface somewhere between the channel's edge and the top of its
        # bank ramp (the carve's hw_px + bank px).
        tx = np.gradient(x)
        tz = np.gradient(z)
        norm = np.hypot(tx, tz)
        norm[norm == 0] = 1.0
        nx, nz = -tz / norm, tx / norm
        offsets_m = np.arange(hw_px, hw_px + _BANK_PX + 1.01, 0.5) * cell_m
        contained = np.ones(n, dtype=bool)
        for sign in (1.0, -1.0):
            side_max = np.full(n, -np.inf)
            for d in offsets_m:
                bx = x + sign * nx * d
                bz = z + sign * nz * d
                np.maximum(
                    side_max, sample_surface(elevation, bx / sx, (h - 1) - bz / sz),
                    out=side_max,
                )
            contained &= side_max >= surface - RIVER_SPILL_TOLERANCE_M
        # Across a river area the banks are where the water's edge was found.
        dry_spill = ~contained & ~in_area

        hard = dry_standing | dry_crossing | intermittent | dry_joins | dry_barrier
        soft = (dry_unbanked | dry_too_wide | dry_shallow | dry_spill) & ~hard
        wet = ~(hard | soft)
        mean_step = float(np.mean(step)) if len(step) else 1.0
        gap = int(RIVER_GAP_FILL_M / max(mean_step, 1e-6))
        wet = _close_gaps(wet, gap) & ~hard

        # The dry metres, by the first reason that holds.
        for reason, flags in (
            ("standing_water", dry_standing),
            ("crossing", dry_crossing & ~dry_standing),
            ("intermittent", intermittent & ~dry_standing & ~dry_crossing),
            ("joins_river", dry_joins & ~dry_standing & ~dry_crossing & ~intermittent),
            (
                "barrier",
                dry_barrier & ~dry_standing & ~dry_crossing & ~intermittent & ~dry_joins,
            ),
            ("unbanked", dry_unbanked & ~hard & ~wet),
            ("too_wide", dry_too_wide & ~hard & ~wet),
            ("shallow", dry_shallow & ~dry_unbanked & ~dry_too_wide & ~hard & ~wet),
            ("spill", dry_spill & ~dry_shallow & ~hard & ~wet),
        ):
            stats["dry_km"][reason] += float(seg_len[flags].sum()) / 1000.0

        line_wet = False
        for a, b in _runs(wet):
            if b - a < 2:
                continue
            xyz = np.column_stack((x[a:b], surface[a:b], z[a:b]))
            length = float(np.hypot(np.diff(xyz[:, 0]), np.diff(xyz[:, 2])).sum())
            if length < RIVER_MIN_STRETCH_M:
                stats["short_stretches_dropped"] += 1
                continue
            varying = bool(np.any(widths[a:b] != width))
            idx = simplify_indices(xyz, widths[a:b] if varying else None)
            for piece in _split_long(idx, RIVER_MAX_SPLINE_POINTS):
                if len(piece) < 2:
                    continue
                pts = [(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])) for i in piece]
                pw = (
                    [round(float(widths[a + i]), 2) for i in piece] if varying else None
                )
                stretches.append(RiverStretch(
                    water_type=water_type,
                    name=str(prof.get("name") or ""),
                    width_m=float(np.median(pw)) if pw else width,
                    points=pts,
                    widths=pw,
                ))
            stats["wet_km"] += length / 1000.0
            line_wet = True
        if line_wet:
            stats["lines_wet"] += 1

    stats["stretches"] = len(stretches)
    stats["wet_km"] = round(stats["wet_km"], 3)
    stats["area_km"] = round(stats["area_km"], 3)
    stats["area_max_width_m"] = round(stats["area_max_width_m"], 1)
    stats["dry_km"] = {k: round(v, 3) for k, v in stats["dry_km"].items()}
    return stretches, stats


def stretch_ribbon(st: RiverStretch, margin_m: float = 0.0, origin=(0.0, 0.0)):
    """The water of one stretch as a polygon in plan (local metres plus
    ``origin``), ``margin_m`` wider on each side, flat ends: a buffer of the
    line for one width, the two offset edges for a width per point."""
    from shapely.geometry import LineString, Polygon

    ox, oz = origin
    xy = np.array([(p[0] + ox, p[2] + oz) for p in st.points], dtype=np.float64)
    if st.widths is None or len(st.widths) != len(xy):
        return LineString(xy).buffer(st.width_m / 2.0 + margin_m, cap_style="flat")
    t = np.gradient(xy, axis=0)
    norm = np.hypot(t[:, 0], t[:, 1])
    norm[norm == 0] = 1.0
    nvec = np.column_stack((-t[:, 1] / norm, t[:, 0] / norm))
    half = (np.asarray(st.widths, dtype=np.float64) / 2.0 + margin_m)[:, None]
    ring = np.vstack((xy + nvec * half, (xy - nvec * half)[::-1]))
    poly = Polygon(ring)
    return poly if poly.is_valid else poly.buffer(0)


def stretch_polygons_projected(
    stretches: Iterable[RiverStretch], origin: tuple[float, float],
) -> dict:
    """The wet channel of every stretch as a GeoJSON FeatureCollection of
    polygons in the terrain's projected CRS (local metres + ``origin``), for
    the surface masks: the water's width and ``RIVER_BED_MARGIN_M`` on
    each side, flat ends."""
    from shapely.geometry import mapping

    ox, oz = origin
    features = []
    for st in stretches or []:
        if len(st.points) < 2:
            continue
        poly = stretch_ribbon(st, RIVER_BED_MARGIN_M, (ox, oz))
        if poly.is_empty:
            continue
        features.append({
            "type": "Feature",
            "geometry": mapping(poly),
            "properties": {"surface": "river_bed", "water_type": st.water_type},
        })
    return {"type": "FeatureCollection", "features": features}
