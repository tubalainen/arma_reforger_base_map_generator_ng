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
  Generator, or within its ring's reach of one (that water is the lake's);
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
from typing import Iterable, Optional, Union

import numpy as np
import shapely

from config.rivers import (
    RIVER_AREA_BANK_STEP_M,
    RIVER_AREA_EDGE_OVERLAP_M,
    RIVER_AREA_MAX_WIDTH_M,
    RIVER_AREA_RING_BUFFER_M,
    RIVER_AREA_SHIFT_RATE,
    RIVER_AREA_SMOOTH_M,
    RIVER_BED_MARGIN_M,
    RIVER_FALL_REACH_M,
    RIVER_FALL_STEP_M,
    RIVER_SIMPLIFY_WIDTH_WEIGHT,
    RIVER_CROSSING_CLEAR_M,
    RIVER_GAP_FILL_M,
    RIVER_JOIN_OVERLAP_M,
    RIVER_MAX_POINT_SPACING_M,
    RIVER_MAX_SPLINE_POINTS,
    RIVER_MIN_POINT_SPACING_M,
    RIVER_CORNER_CUT_SHARE,
    RIVER_CORNER_MIN_WIDTH_SHARE,
    RIVER_WIDTH_RAMP_SHARE,
    RIVER_AREA_SEGMENT_RATIO,
    RIVER_MIN_DEPTH_M,
    RIVER_MIN_STRETCH_M,
    RIVER_SIMPLIFY_HEIGHT_WEIGHT,
    RIVER_SIMPLIFY_TOLERANCE_M,
    RIVER_SPILL_TOLERANCE_M,
    RIVER_SURFACE_BELOW_LEVEL_M,
    FIELD_STREAM_MAX_HALF_WIDTH_M,
    STREAM_BANK_STEP_M,
    STREAM_CORE_ZERO_PX,
    STREAM_END_SINK_M,
    STREAM_END_TAPER_M,
    STREAM_END_WIDTH_M,
    STREAM_MAX_HALF_WIDTH_M,
    STREAM_MIN_WIDTH_M,
    STREAM_SOURCE_TAPER_M,
    STREAM_WIDTH_SMOOTH_M,
    STREAM_WIDTH_TYPES,
    WET_WATER_TYPES,
)
from config.lakes import (
    LAKE_MOUTH_BELOW_WATER_M,
    LAKE_MOUTH_SLOPE_M_PER_M,
    LAKE_RIM_MOUTH_TOLERANCE_M,
    LAKE_SURFACE_BELOW_LEVEL_M,
    lake_ring_buffer_m,
)
from services.utils.terrain_surface import sample_surface

logger = logging.getLogger(__name__)

# The water's width by type, as everywhere else in the pipeline (the carve
# itself, feature_extractor._estimate_river_width).
_WIDTH_M = {"river": 15.0, "stream": 3.0, "canal": 8.0}

# Why a sample is dry, in the order the checks run.
DRY_REASONS = (
    "standing_water", "crossing", "intermittent", "joins_river", "barrier", "building",
    "unbanked",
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
    # #621: per point, whether the stream is a dug watercourse between
    # fields there (None: nowhere).
    in_field: Optional[list[bool]] = None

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


def simplify_indices(
    xyz: np.ndarray, widths: Optional[np.ndarray] = None, narrow_to: Optional[Union[float, np.ndarray]] = None,
) -> list[int]:
    """The indices ``simplify_stretch`` keeps; with ``widths`` (one per
    sample) the width counts too (``RIVER_SIMPLIFY_WIDTH_WEIGHT``), so a
    point is kept where the river widens or narrows. With ``narrow_to`` a
    bend too tight for its width is narrowed (``widths`` is changed in
    place) before a point is dropped: see ``_unfold_indices``."""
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
    out = _min_chord_indices(xyz[:, [0, 2]], kept)
    if widths is not None:
        # Dropping a point can bring its neighbours back under the spacing,
        # and dropping one for the spacing can fold the water: both until
        # neither drops anything (each pass only drops, so it ends).
        while True:
            n = len(out)
            out = _min_chord_indices(
                xyz[:, [0, 2]], _unfold_indices(xyz[:, [0, 2]], widths, out, narrow_to))
            if len(out) == n:
                break
    return out


def _min_chord_indices(xz: np.ndarray, idx: list[int]) -> list[int]:
    """Drop interior points of ``idx`` until no two consecutive ones lie
    closer than ``RIVER_MIN_POINT_SPACING_M`` in a straight line. The spacing
    above is measured along the samples, which the shift to the channel's
    centre bends: on SE_59N_15E 353 segments came out shorter than 3 m (the
    shortest 2.53 m) and Workbench reported "Degenerated triangles" at 28
    river points (bugfix round 1). The ends stay; a short last segment
    loses the point before it."""
    keep = [idx[0]]
    for i in idx[1:-1]:
        if math.hypot(*(xz[i] - xz[keep[-1]])) >= RIVER_MIN_POINT_SPACING_M:
            keep.append(i)
    if len(idx) > 1:
        while len(keep) > 1 and math.hypot(*(xz[idx[-1]] - xz[keep[-1]])) < RIVER_MIN_POINT_SPACING_M:
            keep.pop()
        keep.append(idx[-1])
    return keep


def _unfold_indices(
    xz: np.ndarray, widths: np.ndarray, idx: list[int], narrow_to: Optional[Union[float, np.ndarray]] = None,
) -> list[int]:
    """Drop interior points of ``idx`` where the water's inner edge would
    fold over itself, the sharpest turn first: where the two end cuts
    h * tan(turn / 2) of a segment (h half the width) exceed its length.
    Workbench reports a fold as "Degenerated triangles detected" in the
    river mesh: on Munich's Isar (importer E2E, 2026-12-17) at 6 points,
    each a bend tighter than half the width or a 170 deg double-back.
    Then, while a segment is ``RIVER_AREA_SEGMENT_RATIO`` times longer than
    its neighbour, the short one's far end goes (the smoothed spline swings
    wide beside a long segment: the one report left after the first pass).

    With ``narrow_to`` (#620, a stream as wide as its channel) the water at
    the sharpest turn is narrowed first, a fifth at a time down to
    ``narrow_to``, and the point dropped only then: a stream's meander loop
    is a few metres across, and dropping its points sent the water straight
    over the neck with the loop left dry. ``widths`` is changed in place."""
    keep = list(idx)
    # ``narrow_to``: one width or one per sample. Without it the water may
    # still narrow to RIVER_CORNER_MIN_WIDTH_SHARE of its width at a corner
    # before the point goes: dropping a river's corner sends its water
    # straight across the bend, over dry ground.
    floor = (
        np.broadcast_to(np.asarray(narrow_to, dtype=np.float64), np.shape(widths))
        if narrow_to is not None
        else np.asarray(widths, dtype=np.float64) * RIVER_CORNER_MIN_WIDTH_SHARE
    ).copy()
    # The corner rule holds only where the water may narrow: a river area's
    # line stays bank to bank, and dropping its corners cut it across the
    # area (a 184 m dry run on SE_59N_15E).
    corner_rule = floor < np.asarray(widths, dtype=np.float64) - 1e-6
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
        # Workbench smooths the line through the points: at a corner the
        # curve's radius is about half the shorter segment over tan(turn/2),
        # so the inner edge folds once the end cut passes half that segment
        # (bugfix round 1: 25 of 26 "Degenerated triangles" on SE_59N_15E
        # were such corners, each still inside the whole-segment rule above).
        # The width is the widest of the corner and its two neighbours:
        # Workbench blends the width along the curve, so a corner narrowed
        # alone still folds just beside it (12 of the 14 reports left on
        # SE_59N_15E_RF after the rule took the corner's own width).
        wk = widths[keep]
        wide = np.maximum(np.maximum(wk[:-2], wk[1:-1]), wk[2:])
        corner_cut = wide / 2.0 * np.tan(np.minimum(turn[1:-1], math.radians(179.0)) / 2.0)
        corner = np.zeros(len(keep), dtype=bool)
        corner[1:-1] = corner_rule[keep][1:-1] & (
            corner_cut > RIVER_CORNER_CUT_SHARE * np.minimum(seg_len[:-1], seg_len[1:]))
        bad |= corner
        bad[0] = bad[-1] = False
        if bad.any():
            worst = int(np.argmax(np.where(bad, turn, -1.0)))
            # A corner narrows with its neighbours; a fold at its own point.
            near = (worst - 1, worst, worst + 1) if corner[worst] else (worst,)
            narrowed = False
            for j in near:
                i = keep[j]
                if widths[i] > floor[i] + 1e-6:
                    widths[i] = max(floor[i], 0.8 * widths[i])
                    narrowed = True
            if narrowed:
                continue
            del keep[worst]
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
    # The width changes by at most RIVER_WIDTH_RAMP_SHARE metres a metre
    # along the line: a narrowed corner widened again within one segment
    # still folded beside it (the last report on SE_59N_15E after the
    # corner rule, 2.95 m to 6.80 m over 5.6 m). Narrowing only, so no new
    # fold can come of it; a river area's line keeps its width.
    pts = xz[keep]
    steps = np.hypot(*np.diff(pts, axis=0).T)
    for order in (range(1, len(keep)), range(len(keep) - 2, -1, -1)):
        for j in order:
            o = j - 1 if order.step == 1 else j + 1
            i = keep[j]
            if corner_rule[i]:
                limit = widths[keep[o]] + RIVER_WIDTH_RAMP_SHARE * steps[min(j, o)]
                if widths[i] > limit:
                    widths[i] = limit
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


def _territories(
    profiles, sloping: np.ndarray, line_no: dict, relabel: Optional[dict] = None,
) -> np.ndarray:
    """Per pixel of a river area, ``line_no`` of the nearest carved wet line
    (0 outside the areas): where two lines share one area (a canal in its
    own polygon touching the river's), each line's water spans its part.

    ``relabel``: {id(profile): per sample, -1 not a seed, 0 the line's own
    number, > 0 that line's number instead}. A tributary's samples in the
    water of the line it joins (#626) count as that line's: the mouth is
    the main line's water, not a wedge of the tributary's cut into it."""
    from scipy import ndimage

    h, w = sloping.shape
    seeds = np.zeros((h, w), dtype=np.int32)
    # Samples under another line's number last: at a shared pixel (the node
    # where a tributary ends on the main line) the main line keeps it.
    for own_pass in (True, False):
        for prof in profiles:
            if prof.get("water_type", "") not in WET_WATER_TYPES:
                continue
            px = np.asarray(prof.get("px"), dtype=np.float64)
            if px.ndim != 2 or len(px) < 2:
                continue
            number = np.full(len(px), line_no[id(prof)], dtype=np.int32)
            other = (relabel or {}).get(id(prof))
            if other is not None and len(other) == len(px):
                number = np.where(other > 0, other, np.where(other < 0, 0, number))
                keep = (other == 0) if own_pass else (other > 0)
            elif own_pass:
                keep = np.ones(len(px), dtype=bool)
            else:
                continue
            rc = np.rint(np.clip(px[:, 1], 0.0, h - 1.0)).astype(np.intp)
            cc = np.rint(np.clip(px[:, 0], 0.0, w - 1.0)).astype(np.intp)
            seeds[rc[keep], cc[keep]] = number[keep]
    if not seeds.any():
        return np.zeros((h, w), dtype=np.int32)
    _, (ir, ic) = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    return np.where(sloping, seeds[ir, ic], 0).astype(np.int32)


def _join_ends(profiles) -> list[tuple[int, int, int, int]]:
    """Where one wet line ends on another: (tributary, its end sample (0 or
    n - 1), main line, the main line's sample there), the lines as indices
    into ``profiles``. A line's end within ``_JOIN_PX`` of another line's
    sample that is not near that line's own ends (``_END_GAP_PX``; a line
    that merely continues another, end to end, is no tributary)."""
    from scipy.spatial import cKDTree

    lines = []
    for k, prof in enumerate(profiles):
        if prof.get("water_type", "") not in WET_WATER_TYPES:
            continue
        px = np.asarray(prof.get("px"), dtype=np.float64)
        if px.ndim != 2 or len(px) < 2:
            continue
        if len(np.asarray(prof.get("level"))) != len(px):
            continue
        lines.append((k, px))
    if len(lines) < 2:
        return []
    pts = np.concatenate([px for _, px in lines])
    owner = np.concatenate([np.full(len(px), k) for k, px in lines])
    local = np.concatenate([np.arange(len(px)) for _, px in lines])
    alongs = [
        np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(px, axis=0).T)))) for _, px in lines
    ]
    along = np.concatenate(alongs)
    total = np.concatenate([np.full(len(a), a[-1]) for a in alongs])
    tree = cKDTree(pts)
    out = []
    for k, px in lines:
        for end in (0, len(px) - 1):
            hits = [
                q for q in tree.query_ball_point(px[end], _JOIN_PX)
                if owner[q] != k and _END_GAP_PX < along[q] < total[q] - _END_GAP_PX
            ]
            if not hits:
                continue
            q = min(hits, key=lambda q: float(np.hypot(*(pts[q] - px[end]))))
            out.append((k, end, int(owner[q]), int(local[q])))
    return out


def _join_zones(
    joins, profiles, sloping, reach_mask, elevation, sx, sz, territory, line_no,
) -> dict:
    """{id(profile): per sample, the ``line_no`` of the main line whose water
    covers it (0 elsewhere)}, for every tributary of ``joins``.

    A tributary is not spread across the main river: along the run of its
    samples from the joined end, it lies in the main line's water as far as
    that water reaches. Inside a sloping river area that is the main line's
    bank on the far side from the tributary (the median over
    ``RIVER_AREA_SMOOTH_M`` along the main line: the near side is open, it
    is the mouth), found as ``plan_river_water`` finds banks; elsewhere half
    the main line's width."""
    h, w = elevation.shape
    out: dict = {}
    for k, end, m, mi in joins:
        prof, main = profiles[k], profiles[m]
        px = np.asarray(prof["px"], dtype=np.float64)
        mpx = np.asarray(main["px"], dtype=np.float64)
        n = len(px)
        rc = np.rint(np.clip(px[:, 1], 0.0, h - 1.0)).astype(np.intp)
        cc = np.rint(np.clip(px[:, 0], 0.0, w - 1.0)).astype(np.intp)
        in_area = sloping is not None and bool(sloping[rc[end], cc[end]])
        reach = _WIDTH_M.get(main.get("water_type", ""), 5.0) / 2.0
        inside = np.ones(n, dtype=bool)
        if in_area:
            inside = sloping[rc, cc]
            mlevel = np.asarray(main.get("surface_level", main["level"]), dtype=np.float64)
            step_m = max(float(np.hypot(*((mpx[min(mi + 1, len(mpx) - 1)] - mpx[max(mi - 1, 0)])
                                          * np.array([sx, sz])))) / 2.0, 1e-6)
            half = max(2, int(round(RIVER_AREA_SMOOTH_M / 2.0 / step_m)))
            j = np.arange(max(mi - half, 0), min(mi + half, len(mpx) - 1) + 1)
            mx, mz = mpx[j, 0] * sx, (h - 1 - mpx[j, 1]) * sz
            tx, tz = np.gradient(mpx[:, 0] * sx)[j], np.gradient((h - 1 - mpx[:, 1]) * sz)[j]
            norm = np.hypot(tx, tz)
            norm[norm == 0] = 1.0
            nx, nz = -tz / norm, tx / norm
            (dp, sp), (dn, sn) = _bank_distances(
                elevation, mx, mz, nx, nz, mlevel[j] - RIVER_SURFACE_BELOW_LEVEL_M, sx, sz,
                RIVER_AREA_MAX_WIDTH_M, reach_mask, territory, line_no[id(main)],
            )
            # Which side the tributary comes from, at the join.
            back = px[min(5, n - 1) if end == 0 else max(n - 6, 0)]
            at = int(np.flatnonzero(j == mi)[0])
            side = ((back[0] - mpx[mi, 0]) * sx * nx[at]
                    + (-(back[1] - mpx[mi, 1])) * sz * nz[at])
            far, status = (dn, sn) if side > 0 else (dp, sp)
            found = far[status == 0]
            if len(found):
                reach = float(np.median(found)) + RIVER_AREA_EDGE_OVERLAP_M
            else:
                reach = float(max(dp[at], dn[at])) + RIVER_AREA_EDGE_OVERLAP_M
        dist = np.hypot((px[:, 0] - mpx[mi, 0]) * sx, (px[:, 1] - mpx[mi, 1]) * sz)
        zone = out.setdefault(id(prof), np.zeros(n, dtype=np.int32))
        a = b = end
        while a > 0 and inside[a - 1] and dist[a - 1] <= reach:
            a -= 1
        while b < n - 1 and inside[b + 1] and dist[b + 1] <= reach:
            b += 1
        zone[a:b + 1] = line_no[id(main)]
    return out


# A tributary's end lies on the main line: within this many pixels of one
# of its samples, and that sample is more than _END_GAP_PX along the main
# line from its own ends (one line continuing another is no tributary).
_JOIN_PX = 3.0
# A sample is in a chain of pipes when it lies between its two mouths and no
# further from the chain's line than this (or half the chain's longer side).
_CHAIN_SIDE_MIN_M = 4.0
# An end of a line is at other water when another line's sample or open
# water lies within this many pixels of it.
_END_WATER_PX = 3.0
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
    step_m=RIVER_AREA_BANK_STEP_M,
):
    """For each sample, how far out along +n and -n the ground first rises
    to the water ``surface``, in steps of ``step_m``. ``limit`` None: the
    search is not bounded by an area (a stream's own channel, #620).

    Returns, per side, (distance, status): status 0 found, 1 the search left
    ``limit`` (the river area and its bank ramp) without finding ground that
    high, 2 no bank within ``max_half_m``. With ``territory`` (per pixel of
    a river area, 1 + the index of the nearest line; 0 elsewhere) the search
    also stops, as at a bank, where it enters another line's part of the
    area: two lines in one area share it, half and half."""
    h, w = elevation.shape
    steps = np.arange(step_m, max_half_m + 1e-9, step_m)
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
            if limit is None:
                continue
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


def _level_at(levels: np.ndarray, rc: np.ndarray, cc: np.ndarray, offsets) -> np.ndarray:
    """A finite value of ``levels`` found at an offset round each (row,
    col); NaN where there is none."""
    h, w = levels.shape
    out = np.full(len(rc), np.nan)
    for dr, dc in zip(*offsets):
        found = levels[np.clip(rc + dr, 0, h - 1), np.clip(cc + dc, 0, w - 1)]
        out = np.where(np.isnan(out), found, out)
    return out


def meet_standing_water(
    surface: np.ndarray, along_m: np.ndarray, in_body: np.ndarray, body_water: np.ndarray,
) -> np.ndarray:
    """#903: a line's water where it enters and leaves a lake or a flat
    river area, whose own water is written below its level.

    ``surface``: the line's water per sample, downstream order.
    ``in_body``: the samples in such a body's water or within its ring's
    reach. ``body_water``: that body's water as written (NaN elsewhere).

    Per body the line passes: its samples there lie no higher than
    ``LAKE_MOUTH_BELOW_WATER_M`` under the body's water; upstream the line
    comes down to that over its last metres, ``LAKE_MOUTH_SLOPE_M_PER_M``
    steeper than it ran; downstream it stays there until its own surface
    falls below it (it never rises on the way).
    The water is only ever lowered, and only water that met the body at its
    level: a line that comes in over a fall, more than
    ``LAKE_RIM_MOUTH_TOLERANCE_M`` above the level, is left as it is."""
    out = np.asarray(surface, dtype=np.float64).copy()
    n = len(out)
    # The line's water lies RIVER_SURFACE_BELOW_LEVEL_M under its own level.
    most = (
        LAKE_SURFACE_BELOW_LEVEL_M + LAKE_MOUTH_BELOW_WATER_M + LAKE_RIM_MOUTH_TOLERANCE_M
        - RIVER_SURFACE_BELOW_LEVEL_M
    )
    for a, b in _runs(np.asarray(in_body, dtype=bool)):
        water = np.asarray(body_water[a:b], dtype=np.float64)
        water = water[np.isfinite(water)]
        if not water.size:
            continue
        cap = float(np.median(water)) - LAKE_MOUTH_BELOW_WATER_M
        here = out[a:b]
        out[a:b] = np.where(here - cap <= most, np.minimum(here, cap), here)
        # Upstream: what the last sample before the body is lowered by is
        # taken off the samples above it, less with every metre (a ramp
        # against the line's own surface: against the level alone it would
        # never end on a stream steeper than the slope).
        i = a - 1
        first = float(surface[i] - cap) if i >= 0 else 0.0
        while i >= 0 and not in_body[i] and 0.0 < first <= most:
            lower = first - LAKE_MOUTH_SLOPE_M_PER_M * float(along_m[a - 1] - along_m[i])
            if lower <= 0.0:
                break
            out[i] = min(out[i], float(surface[i]) - lower)
            i -= 1
        i = b if b < n and surface[b] - cap <= most else n
        while i < n and not in_body[i] and out[i] > cap:
            if surface[i] > surface[i - 1] + 1e-6:
                break       # the line climbs (a barrier): not this water's
            out[i] = cap
            i += 1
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


# How far a crossing's line (``water_line``) runs on straight past its ends:
# the chain of pipes does (``culverts.chain_path``), and so must the stretch
# of water it dries, or the water would stop short of a mouth where the
# stream's line ends at the road (a stream split there, a stretch under
# ground).
_CHAIN_LINE_ON_M = 100.0


def _chain_line(line, at: float):
    """``(LineString, at)``: ``line`` run on straight past both its ends by
    ``_CHAIN_LINE_ON_M``, and the crossing ``at`` metres along it."""
    from shapely.geometry import LineString

    pts = np.asarray(line, dtype=np.float64)
    steps = np.hypot(*np.diff(pts, axis=0).T)
    pts = pts[np.concatenate([[True], steps > 1e-6])]
    if len(pts) < 2:
        return None
    head = pts[0] - pts[1]
    tail = pts[-1] - pts[-2]
    head = pts[0] + head / np.hypot(*head) * _CHAIN_LINE_ON_M
    tail = pts[-1] + tail / np.hypot(*tail) * _CHAIN_LINE_ON_M
    return LineString(np.vstack([head, pts, tail])), at + _CHAIN_LINE_ON_M


def _past_the_chain(
    level: np.ndarray, start: int, stop: int, in_chain: np.ndarray,
) -> list[tuple[int, int, float]]:
    """#789: the parts of a barrier (``_barrier_runs``: ``start``, ``stop``)
    that lie outside the chain of pipes under it, as ``(start, stop, level)``
    with the level the stream has there.

    A road's embankment is a barrier too where the level climbs over it, but
    the chain takes the water through. The barrier runs on until the level is
    back under what it was before, past the pipes' mouth: the stream stood dry
    for up to 6.6 m in front of it. Below the chain the water lies at the
    level the stream has where the barrier ends, above it at the one before
    the barrier: never at the embankment's own. A side whose level rises to a
    crest outside the chain is still a barrier, and so is a line that ends
    before its level is back down."""
    inside = np.flatnonzero(in_chain[start:stop])
    if not len(inside):
        return []
    first, last = start + int(inside[0]), start + int(inside[-1])
    out = []
    if stop < len(level) and last + 1 < stop and not (np.diff(level[last:stop]) > 1e-6).any():
        out.append((last + 1, stop, float(level[stop])))
    if start > 0 and start < first and not (np.diff(level[start:first + 1]) < -1e-6).any():
        out.append((start, first, float(level[start - 1])))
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
    building_gap_mask: Optional[np.ndarray] = None,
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
    ``building_gap_mask`` (#622): where a stream has no water, under and
    round a large building (``building_water.stream_gap_mask``, the mask the
    carve left uncut).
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
    lake_levels = area_levels = None        # #903: read where a line meets them
    if lake_level is not None and np.shape(lake_level) == (h, w):
        lake_levels = np.asarray(lake_level, dtype=np.float64)
        standing |= np.isfinite(lake_levels)
    if sea_mask is not None and np.shape(sea_mask) == (h, w):
        standing |= np.asarray(sea_mask, dtype=bool)
    # #622: as far as the lake's own ring lies outside it (it was 5 m).
    standing_offsets = _disk_offsets(lake_ring_buffer_m(cell_m) / cell_m)
    has_standing = bool(standing.any())
    # A flat river area's ring lies a cell and RIVER_AREA_RING_BUFFER_M
    # outside it (#633): the line's water runs up to it
    # (#626).
    flat_area = np.zeros((h, w), dtype=bool)
    if river_area_level is not None and np.shape(river_area_level) == (h, w):
        area_levels = np.asarray(river_area_level, dtype=np.float64)
        flat_area = np.isfinite(area_levels)
    flat_offsets = _disk_offsets((RIVER_AREA_RING_BUFFER_M + cell_m) / cell_m)
    has_flat = bool(flat_area.any())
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
    join_ends = _join_ends(profiles)
    if sloping is not None:
        # The main line keeps its own pixels round a node a tributary ends on.
        near_end = {}
        for k, end, _m, _mi in join_ends:
            n_k = len(profiles[k]["px"])
            skip = near_end.setdefault(id(profiles[k]), np.zeros(n_k, dtype=np.int32))
            reach_px = int(math.ceil(_END_GAP_PX)) + 1
            skip[max(end - reach_px, 0):end + reach_px + 1] = -1
        territory = _territories(profiles, sloping, line_no, near_end)
    join_zones = _join_zones(
        join_ends, profiles, sloping, sloping_reach, elevation, sx, sz, territory, line_no,
    )
    if sloping is not None and join_zones:
        territory = _territories(profiles, sloping, line_no, join_zones)
    joined_to: dict = {}
    for k, _end, m, _mi in join_ends:
        joined_to.setdefault(k, set()).add(m)

    # Every wet line's samples, by line: another line's channel beside a
    # sample is water, not a bank too low to hold it (#626).
    channel = np.zeros((h, w), dtype=np.int32)
    for prof in profiles:
        if prof.get("water_type", "") not in WET_WATER_TYPES:
            continue
        ppx = np.asarray(prof.get("px"), dtype=np.float64)
        if ppx.ndim != 2 or len(ppx) < 2:
            continue
        channel[
            np.rint(np.clip(ppx[:, 1], 0.0, h - 1.0)).astype(np.intp),
            np.rint(np.clip(ppx[:, 0], 0.0, w - 1.0)).astype(np.intp),
        ] = line_no[id(prof)]
    open_water = standing | flat_area
    if sloping is not None:
        open_water = open_water | sloping
    has_open_water = bool(open_water.any())

    # #628: under a road the water is in the pipes, from one mouth of the
    # chain to the other (``culverts.stream_chain_ends``, along the stream
    # as the chain lies: along the stream's own line where the record
    # carries it, #627, else straight through the crossing). A record with no
    # direction (an older caller) is dry by its radius, as before.
    crossings = []
    crossing_lines: list = []
    crossing_ground = None
    if stream_crossings and elevation is not None and terrain_size_m:
        from services.forest_planter import TerrainHeights

        grid = np.asarray(elevation, dtype=np.float64)
        if grid.ndim == 2 and min(grid.shape) >= 2:
            crossing_ground = TerrainHeights(grid, float(terrain_size_m[0]) / (grid.shape[1] - 1))
    for c in (stream_crossings or []):
        if c.get("x") is None or c.get("z") is None:
            continue
        direction = c.get("water_dir")
        if direction is not None and c.get("angle_deg") is not None:
            from services.culverts import stream_large_mouths, stream_water_ends

            # #634: into a large pipe's open mouths, on the finished ground.
            back, ahead = stream_water_ends(c, crossing_ground)
            # #664: and those mouths, where the water narrows (NaN: none).
            m_back, m_ahead = stream_large_mouths(c, crossing_ground)
            crossings.append((
                float(c["x"]), float(c["z"]), float(direction[0]), float(direction[1]),
                float(back), float(ahead),
                math.nan if m_back is None else float(m_back),
                math.nan if m_ahead is None else float(m_ahead),
            ))
            line = c.get("water_line")
            if line is not None and len(line) >= 2:
                crossing_lines.append(_chain_line(line, float(c.get("water_at_m") or 0.0)))
            else:
                crossing_lines.append(None)
        else:
            crossing_lines.append(None)
            reach = float(c.get("road_half_m") or 0.0) + RIVER_CROSSING_CLEAR_M
            crossings.append((
                float(c["x"]), float(c["z"]), 0.0, 0.0, reach, reach, math.nan, math.nan,
            ))
    crossing_tree = None
    from services.culverts import (
        STREAM_CULVERT_LARGE_MOUTH_WIDTH_M,
        STREAM_CULVERT_LARGE_ON_AXIS_M,
        STREAM_CULVERT_LARGE_WATER_IN_M,
        large_mouth_width_m,
    )

    mouth_taper_m = (
        2.0 * STREAM_MAX_HALF_WIDTH_M - STREAM_CULVERT_LARGE_MOUTH_WIDTH_M
    ) / RIVER_WIDTH_RAMP_SHARE
    if crossings:
        from scipy.spatial import cKDTree

        crossing_tree = cKDTree(np.array([(c[0], c[1]) for c in crossings]))
        crossing_data = np.array(crossings)
        crossing_reach = float(crossing_data[:, 4:6].max()) * 1.2 + 1.0
        if np.isfinite(crossing_data[:, 6:8]).any():
            crossing_reach += mouth_taper_m

    def _at_crossings(x, z):
        """For the samples at ``x``/``z``, every crossing in reach of each:
        ``(hit, c, along, across, by_chain, reach_side, dist)`` per
        neighbour, ``along`` and ``across`` on the stream's own line where
        the crossing's record carries it (#627), else on its direction."""
        k_near = min(3, len(crossings))
        dist, idx = crossing_tree.query(
            np.column_stack((x, z)), k=k_near, distance_upper_bound=crossing_reach,
        )
        dist = dist.reshape(len(x), k_near)
        idx = idx.reshape(len(x), k_near)
        for j in range(k_near):
            hit = np.flatnonzero(np.isfinite(dist[:, j]))
            if not len(hit):
                continue
            c = crossing_data[idx[hit, j]]
            ddx = x[hit] - c[:, 0]
            ddz = z[hit] - c[:, 1]
            along = ddx * c[:, 2] + ddz * c[:, 3]
            across = np.abs(ddx * c[:, 3] - ddz * c[:, 2])
            for ci in np.unique(idx[hit, j]):
                if crossing_lines[ci] is None:
                    continue
                line, at = crossing_lines[ci]
                sel = idx[hit, j] == ci
                pts = shapely.points(x[hit][sel], z[hit][sel])
                along[sel] = shapely.line_locate_point(line, pts) - at
                across[sel] = shapely.distance(line, pts)
            by_chain = (c[:, 2] != 0.0) | (c[:, 3] != 0.0)
            reach_side = np.maximum(_CHAIN_SIDE_MIN_M, 0.5 * np.maximum(c[:, 4], c[:, 5]))
            yield hit, c, along, across, by_chain, reach_side, dist[hit, j]

    def _in_a_large_chain(x, z):
        """Which samples lie in a chain of large pipes with an open mouth,
        between its water's ends."""
        inside = np.zeros(len(x), dtype=bool)
        for hit, c, along, across, by_chain, reach_side, _d in _at_crossings(x, z):
            inside[hit[
                by_chain & np.isfinite(c[:, 6:8]).any(axis=1)
                & (along >= -c[:, 4]) & (along <= c[:, 5]) & (across <= reach_side)
            ]] = True
        return inside

    # Main lines first: a tributary is dry where the water of the line it
    # joins lies, as that water was written.
    order = sorted(range(len(profiles)), key=lambda k: (k in joined_to, k))
    planned: dict[int, list[RiverStretch]] = {}
    ribbons: dict[int, object] = {}

    def _water_of(k: int):
        """The written water of line ``k`` in plan, drawn in by the overlap
        a tributary keeps (None: not planned yet, or dry)."""
        if k not in planned:
            return None
        if k not in ribbons:
            from shapely.ops import unary_union

            parts = [stretch_ribbon(st) for st in planned[k] if len(st.points) >= 2]
            water = unary_union(parts).buffer(-RIVER_JOIN_OVERLAP_M) if parts else None
            ribbons[k] = None if water is None or water.is_empty else water
        return ribbons[k]

    for prof_index in order:
        prof = profiles[prof_index]
        line_stretches = planned.setdefault(prof_index, [])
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
            if crossing_tree is not None:
                # #789: but the chain of pipes through it does take it on.
                for u0, u1, held in _past_the_chain(level, b0, b1, _in_a_large_chain(x, z)):
                    dry_barrier[u0:u1] = False
                    surface[u0:u1] = np.minimum(
                        surface[u0:u1], held - RIVER_SURFACE_BELOW_LEVEL_M)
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
        dry_flat = (
            _any_at(flat_area, rc, cc, flat_offsets) & ~dry_standing if has_flat
            else np.zeros(n, dtype=bool)
        )
        dry_standing = dry_standing | dry_flat
        # #903: the Lake Generators' water lies below their level, and the
        # line meets it there.
        if LAKE_SURFACE_BELOW_LEVEL_M > 0 and dry_standing.any():
            at = np.flatnonzero(dry_standing)
            body = np.full(n, np.nan)
            for raster, offsets in ((area_levels, flat_offsets), (lake_levels, standing_offsets)):
                if raster is None:
                    continue
                found = _level_at(raster, rc[at], cc[at], offsets)
                body[at] = np.where(np.isfinite(found), found, body[at])
            surface = meet_standing_water(
                surface, np.concatenate(([0.0], np.cumsum(step))), dry_standing,
                body - LAKE_SURFACE_BELOW_LEVEL_M,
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
        # 1a. #626: the water of the line this one joins. Where that line
        # is planned, its written water; else as far as it should reach.
        dry_joins = np.zeros(n, dtype=bool)
        zone = join_zones.get(id(prof))
        for k, end, m, _mi in join_ends:
            if k != prof_index:
                continue
            water = _water_of(m)
            if m in planned:
                covered = (
                    shapely.contains_xy(water, x, z) if water is not None
                    else np.zeros(n, dtype=bool)
                )
            else:
                covered = (
                    zone == line_no[id(profiles[m])] if zone is not None
                    else np.zeros(n, dtype=bool)
                )
            a = b = end
            if covered[end]:
                while a > 0 and covered[a - 1]:
                    a -= 1
                while b < n - 1 and covered[b + 1]:
                    b += 1
                dry_joins[a:b + 1] = True
        dry_joins &= ~dry_standing
        in_area &= ~dry_joins
        if zone is not None:
            # In the main line's part of the area the tributary keeps its own
            # width: it is not spread from bank to bank there.
            in_area &= zone == 0
        dry_unbanked = np.zeros(n, dtype=bool)
        dry_too_wide = np.zeros(n, dtype=bool)
        # 1c. #620: a stream's water is as wide as its carved channel, at
        # each sample from the bank on one side to the bank on the other.
        in_chan = (
            ~in_area & ~dry_standing & ~dry_joins
            if water_type in STREAM_WIDTH_TYPES else np.zeros(n, dtype=bool)
        )
        # #621: a dug watercourse between fields (the carve's ``field``).
        field_flag = prof.get("field")
        in_field = (
            in_chan & np.asarray(field_flag, dtype=bool)
            if field_flag is not None and np.shape(field_flag) == (n,)
            else np.zeros(n, dtype=bool)
        )
        if in_area.any() or in_chan.any():
            tx0 = np.gradient(x)
            tz0 = np.gradient(z)
            nrm = np.hypot(tx0, tz0)
            nrm[nrm == 0] = 1.0
            ax, az = -tz0 / nrm, tx0 / nrm
            dp = np.zeros(n)
            dn = np.zeros(n)
            if in_area.any():
                (d_pos, st_pos), (d_neg, st_neg) = _bank_distances(
                    elevation, x[in_area], z[in_area], ax[in_area], az[in_area],
                    surface[in_area], sx, sz, RIVER_AREA_MAX_WIDTH_M, sloping_reach,
                    territory, line_no[id(prof)],
                )
                dp[in_area] = d_pos
                dn[in_area] = d_neg
                status = np.zeros(n, dtype=np.int8)
                status[in_area] = np.maximum(st_pos, st_neg)
                dry_unbanked = in_area & (status == 1)
                # The line need not run down the middle, so each side may
                # reach the whole limit; it is the span that may not.
                dry_too_wide = in_area & (status != 1) & (
                    (status == 2)
                    | (dp + dn + 2.0 * RIVER_AREA_EDGE_OVERLAP_M > RIVER_AREA_MAX_WIDTH_M)
                )
            if in_chan.any():
                (d_pos, st_pos), (d_neg, st_neg) = _bank_distances(
                    elevation, x[in_chan], z[in_chan], ax[in_chan], az[in_chan],
                    surface[in_chan], sx, sz, STREAM_MAX_HALF_WIDTH_M, None,
                    step_m=STREAM_BANK_STEP_M,
                )
                # A side with no bank in reach (a mouth, the lip of a fall)
                # is as wide as the other; with neither, the type's width.
                # Whether the water lies there at all is step 4's to say.
                found_p, found_n = st_pos == 0, st_neg == 0
                dp[in_chan] = np.where(found_p, d_pos, np.where(found_n, d_neg, width / 2.0))
                dn[in_chan] = np.where(found_n, d_neg, np.where(found_p, d_pos, width / 2.0))
            mean_step0 = float(np.mean(step)) if len(step) else 1.0
            shift = np.zeros(n)
            for mask, smooth_m in (
                (in_area, RIVER_AREA_SMOOTH_M), (in_chan, STREAM_WIDTH_SMOOTH_M),
            ):
                window = max(1, int(round(smooth_m / max(mean_step0, 1e-6))) | 1)
                for a, b in _runs(mask):
                    # A running median takes out a tributary's mouth or a
                    # bay; the minimum with the raw distance keeps every
                    # narrows (never wider than the banks measured here).
                    dp[a:b] = np.minimum(dp[a:b], _running_median(dp[a:b], window))
                    dn[a:b] = np.minimum(dn[a:b], _running_median(dn[a:b], window))
                    # The centre moves over to the middle gradually, from
                    # nothing where the run starts and back where it ends:
                    # a spline that turns sharply sideways tilts its
                    # cross-section, and the water's edge with it.
                    shift[a:b] = _limit_rate(
                        (dp[a:b] - dn[a:b]) / 2.0, seg_len[a:b], RIVER_AREA_SHIFT_RATE,
                    )
            if crossing_tree is not None and in_chan.any() and np.isfinite(
                    crossing_data[:, 6:8]).any():
                # #667: in front of a large pipe's mouth the water lies on
                # the pipe's axis, as the bed does
                # (culverts.narrow_large_mouths): no shift as far as
                # STREAM_CULVERT_LARGE_ON_AXIS_M outside the mouth, and from
                # there no more of it than its own rate allows. The middle
                # between the banks lay up to 0.45 m beside the line at the
                # water's end (SE_59N_15E; the rest of the 1.4 m measured
                # there was the crossing's own place, off the carve's
                # frame until #684 put both on the vertex rule).
                room = np.full(n, np.inf)
                for hit, c, along, across, by_chain, reach_side, _d in _at_crossings(x, z):
                    for col, side in ((6, -1.0), (7, 1.0)):
                        out = side * along - c[:, col]
                        at = np.flatnonzero(
                            by_chain & np.isfinite(out) & (across <= reach_side)
                            & (out >= -STREAM_CULVERT_LARGE_WATER_IN_M - 1e-6)
                            & (out <= mouth_taper_m)
                        )
                        np.minimum.at(room, hit[at], RIVER_AREA_SHIFT_RATE * np.maximum(
                            out[at] - STREAM_CULVERT_LARGE_ON_AXIS_M, 0.0))
                shift = np.where(in_chan, np.clip(shift, -room, room), shift)
            half = np.minimum(dp - shift, dn + shift)
            half = np.where(in_field, np.minimum(half, FIELD_STREAM_MAX_HALF_WIDTH_M), half)
            widths[in_area] = np.minimum(
                np.maximum(width, 2.0 * (half[in_area] + RIVER_AREA_EDGE_OVERLAP_M)),
                RIVER_AREA_MAX_WIDTH_M,
            )
            widths[in_chan] = np.clip(
                2.0 * (half[in_chan] + RIVER_AREA_EDGE_OVERLAP_M),
                STREAM_MIN_WIDTH_M, 2.0 * STREAM_MAX_HALF_WIDTH_M,
            )
            spread = in_area | in_chan
            x = np.where(spread, x + ax * shift, x)
            z = np.where(spread, z + az * shift, z)
            if in_area.any():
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
        # #664: in a large pipe's open mouth, from the mouth to the water's
        # end inside it (on the embankment's slope, which is not the bed).
        in_mouth = np.zeros(n, dtype=bool)
        if crossing_tree is not None:
            for hit, c, along, across, by_chain, reach_side, dist in _at_crossings(x, z):
                inside = np.where(
                    by_chain,
                    (along >= -c[:, 4]) & (along <= c[:, 5]) & (across <= reach_side),
                    dist <= c[:, 4],
                )
                dry_crossing[hit[inside]] = True
                # #664: the water is no wider than the bed narrowed before a
                # large pipe's mouth (culverts.narrow_large_mouths):
                # STREAM_CULVERT_LARGE_MOUTH_WIDTH_M at the mouth and
                # RIVER_AREA_EDGE_OVERLAP_M into each bank, as everywhere,
                # RIVER_WIDTH_RAMP_SHARE wider a metre away from the mouth
                # and as much narrower a metre inside it: the width between
                # two points of the spline runs straight, so the water's end
                # inside the mouth sets its width at the mouth.
                for col, side in ((6, -1.0), (7, 1.0)):
                    out = side * along - c[:, col]
                    at = np.flatnonzero(
                        by_chain & in_chan[hit] & np.isfinite(out) & (across <= reach_side)
                        & (out >= -STREAM_CULVERT_LARGE_WATER_IN_M - 1e-6)
                        & (out <= mouth_taper_m) & ~inside
                    )
                    if not len(at):
                        continue
                    # #667: the mouth's width is the bed's as it is narrowed
                    # there (culverts.large_mouth_width_m: no narrower than
                    # the mesh holds water in). From it the water's width
                    # runs straight, as it does between two points of the
                    # spline whichever of them are kept.
                    cap = (
                        float(large_mouth_width_m(0.0, cell_m))
                        + RIVER_WIDTH_RAMP_SHARE * out[at] + 2.0 * RIVER_AREA_EDGE_OVERLAP_M
                    )
                    widths[hit[at]] = np.where(
                        out[at] <= 0.0, cap, np.minimum(widths[hit[at]], cap))
                    in_mouth[hit[at[out[at] <= 0.0]]] = True

        # 3. Depth over the ground: at the written point itself (where a
        # road embankment's toe or a smoothed channel can lift it), and over
        # the lowest ground across the channel.
        hw_px = max(1, int(prof.get("half_width_px") or 1))
        lowest = _min_at(elevation, rc, cc, hw_px)
        bed = np.maximum(lowest, sample_surface(elevation, cols, rows))
        # Down a fall the water follows the channel's floor (#628).
        fall = np.abs(np.gradient(surface)) > RIVER_FALL_STEP_M
        bed = np.where(fall, lowest, bed)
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
        # #628: nor at a fall, where the ground drops away beside the lip.
        if dry_spill.any() and fall.any():
            reach = max(1, int(round(RIVER_FALL_REACH_M / max(float(np.mean(step)), 1e-6))))
            # "full", then the centred n samples: "same" gives max(n, kernel)
            # samples, so a stretch shorter than the reach raised a
            # broadcasting error and the whole water plan fell back (#739).
            near_fall = np.convolve(
                fall.astype(np.int8), np.ones(2 * reach + 1, np.int8), "full",
            )[reach:reach + n] > 0
            dry_spill &= ~near_fall
        # #626: at a mouth the bank opens onto the other water's carved
        # floor. That is no bank too low: the water runs into it.
        if dry_spill.any():
            mouth_offsets = _disk_offsets(hw_px + _BANK_PX + 1.0)
            idx = np.flatnonzero(dry_spill)
            at_mouth = np.zeros(len(idx), dtype=bool)
            if has_open_water:
                at_mouth |= _any_at(open_water, rc[idx], cc[idx], mouth_offsets)
            own = line_no[id(prof)]
            for dr, dc in zip(*_disk_offsets(hw_px + _BANK_PX + 2.0)):
                other = channel[
                    np.clip(rc[idx] + dr, 0, h - 1), np.clip(cc[idx] + dc, 0, w - 1),
                ]
                at_mouth |= (other != 0) & (other != own)
            dry_spill[idx[at_mouth]] = False

        # 5. #622: a large building on the stream. Kept; the stream is dry.
        dry_building = np.zeros(n, dtype=bool)
        if (building_gap_mask is not None and water_type in STREAM_WIDTH_TYPES
                and np.shape(building_gap_mask) == (h, w)):
            dry_building = np.asarray(building_gap_mask, dtype=bool)[rc, cc]

        hard = (
            dry_standing | dry_crossing | intermittent | dry_joins | dry_barrier | dry_building
        )
        soft = (dry_unbanked | dry_too_wide | dry_shallow | dry_spill) & ~hard & ~in_mouth
        wet = ~(hard | soft)
        mean_step = float(np.mean(step)) if len(step) else 1.0
        gap = int(RIVER_GAP_FILL_M / max(mean_step, 1e-6))
        # A soft gap next to the water this line joins is closed as well,
        # and one next to standing water (#622): where a river area opens
        # onto a lake it has no bank, and the lake's ring, 3 m out, no
        # longer lies over those last metres as it did 5 m out.
        wet = _close_gaps(wet | dry_joins | dry_standing, gap) & ~hard
        # The last sample before a flat river area's water lies in it: the
        # two waters meet under the area's ring, 1 m outside the area.
        if dry_flat.any():
            before = np.concatenate(([False], wet[:-1]))
            after = np.concatenate((wet[1:], [False]))
            wet |= dry_flat & ~intermittent & ~dry_crossing & (before | after)

        # The dry metres, by the first reason that holds.
        for reason, flags in (
            ("standing_water", dry_standing & ~wet),
            ("crossing", dry_crossing & ~dry_standing),
            ("intermittent", intermittent & ~dry_standing & ~dry_crossing),
            ("joins_river", dry_joins & ~dry_standing & ~dry_crossing & ~intermittent),
            (
                "barrier",
                dry_barrier & ~dry_standing & ~dry_crossing & ~intermittent & ~dry_joins,
            ),
            (
                "building",
                dry_building & ~dry_standing & ~dry_crossing & ~intermittent & ~dry_joins
                & ~dry_barrier,
            ),
            ("unbanked", dry_unbanked & ~hard & ~wet),
            ("too_wide", dry_too_wide & ~hard & ~wet),
            ("shallow", dry_shallow & ~dry_unbanked & ~dry_too_wide & ~hard & ~wet),
            ("spill", dry_spill & ~dry_shallow & ~hard & ~wet),
        ):
            stats["dry_km"][reason] += float(seg_len[flags].sum()) / 1000.0

        # #620: a stream's stretch that ends on dry ground narrows and sinks
        # into the bed; one that starts from nothing grows out of it.
        y = surface.copy()
        tapered = np.zeros(n, dtype=bool)
        if water_type in STREAM_WIDTH_TYPES:
            hard_water = dry_standing | dry_crossing | dry_joins
            own = line_no[id(prof)]
            reach_px = int(math.ceil(_END_WATER_PX))

            def _at_water(i: int) -> bool:
                """The line's own end ``i`` lies at the raster's edge, at
                open water or at another line."""
                r, c = int(rc[i]), int(cc[i])
                if not (reach_px <= r < h - reach_px and reach_px <= c < w - reach_px):
                    return True
                win = (slice(r - reach_px, r + reach_px + 1), slice(c - reach_px, c + reach_px + 1))
                near = channel[win]
                return bool(open_water[win].any() or np.any((near != 0) & (near != own)))

            for a, b in _runs(wet):
                if b - a < 2:
                    continue
                along_run = np.concatenate(
                    ([0.0], np.cumsum(np.hypot(np.diff(x[a:b]), np.diff(z[a:b])))),
                )
                total = float(along_run[-1])
                if total < RIVER_MIN_STRETCH_M:
                    continue
                for at_start in (True, False):
                    outside = a - 1 if at_start else b
                    end = a if at_start else b - 1
                    if 0 <= outside < n:
                        if hard_water[outside]:
                            continue
                        taper = STREAM_END_TAPER_M
                    elif _at_water(end):
                        continue
                    elif at_start and prof.get("source", True):
                        taper = STREAM_SOURCE_TAPER_M
                    else:
                        taper = STREAM_END_TAPER_M
                    taper = min(taper, total / 3.0)
                    from_end = along_run if at_start else total - along_run
                    sel = np.flatnonzero(from_end < taper)
                    share = from_end[sel] / taper
                    sel = sel + a
                    # #690: a round head, not a wedge: the width follows a
                    # quarter ellipse (most of it within the first metres),
                    # so the few points the simplifier keeps no longer draw
                    # a triangle with straight edges. The sink stays linear.
                    round_share = np.sqrt(1.0 - (1.0 - share) ** 2)
                    widths[sel] = np.maximum(STREAM_END_WIDTH_M, widths[sel] * round_share)
                    tapered[sel] = True
                    drop = max(0.0, float(surface[end] - bed[end])) + STREAM_END_SINK_M
                    y[sel] -= drop * (1.0 - share)
                    stats["tapered_ends"] = stats.get("tapered_ends", 0) + 1

        line_wet = False
        for a, b in _runs(wet):
            if b - a < 2:
                continue
            xyz = np.column_stack((x[a:b], y[a:b], z[a:b]))
            length = float(np.hypot(np.diff(xyz[:, 0]), np.diff(xyz[:, 2])).sum())
            if length < RIVER_MIN_STRETCH_M:
                stats["short_stretches_dropped"] += 1
                continue
            varying = bool(np.any(widths[a:b] != width))
            # How far the water may narrow at a corner before its point is
            # dropped: a stream in its channel to STREAM_MIN_WIDTH_M, a river
            # area's line not at all (bank to bank), any other river to
            # RIVER_CORNER_MIN_WIDTH_SHARE of its width.
            floor = np.where(
                in_chan[a:b], STREAM_MIN_WIDTH_M,
                np.where(in_area[a:b], widths[a:b], widths[a:b] * RIVER_CORNER_MIN_WIDTH_SHARE),
            )
            # #690: a tapered end keeps its round shape: the width ramp
            # (RIVER_WIDTH_RAMP_SHARE) would draw it as a straight wedge again.
            floor = np.where(tapered[a:b], widths[a:b], floor)
            idx = simplify_indices(
                xyz, widths[a:b] if varying else None, narrow_to=floor,
            )
            for piece in _split_long(idx, RIVER_MAX_SPLINE_POINTS):
                if len(piece) < 2:
                    continue
                pts = [(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])) for i in piece]
                pw = (
                    [round(float(widths[a + i]), 2) for i in piece] if varying else None
                )
                line_stretches.append(RiverStretch(
                    water_type=water_type,
                    name=str(prof.get("name") or ""),
                    width_m=float(np.median(pw)) if pw else width,
                    points=pts,
                    widths=pw,
                    in_field=(
                        [bool(in_field[a + i]) for i in piece]
                        if in_field[a:b].any() else None
                    ),
                ))
            stats["wet_km"] += length / 1000.0
            stats["field_stream_km"] = stats.get("field_stream_km", 0.0) + float(
                seg_len[a:b][in_field[a:b]].sum()) / 1000.0
            line_wet = True
        if line_wet:
            stats["lines_wet"] += 1

    for k in range(len(profiles)):
        stretches.extend(planned.get(k, []))
    stats["stretches"] = len(stretches)
    stats["wet_km"] = round(stats["wet_km"], 3)
    stats["area_km"] = round(stats["area_km"], 3)
    stats["area_max_width_m"] = round(stats["area_max_width_m"], 1)
    stats["dry_km"] = {k: round(v, 3) for k, v in stats["dry_km"].items()}
    return stretches, stats


def stream_water_half_width_m(cell_m: float) -> float:
    """Half the width of a stream's water on a ``cell_m`` grid, for what
    must stay out of it (trees): the carve cuts to STREAM_CORE_ZERO_PX cells
    from the line, and the water reaches a little up the banks (6 m wide at
    the median on the 2 m grid since 2026-12-20; 7.5 m before)."""
    return min(STREAM_CORE_ZERO_PX * float(cell_m) + 1.0, STREAM_MAX_HALF_WIDTH_M)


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
            # #677: the water's width, which the gravel's fringe past the
            # bed scales with: the stretch's median, and the centre line
            # with a width per point where it varies.
            "properties": {
                "surface": "river_bed", "water_type": st.water_type,
                "width_m": round(float(st.width_m), 2),
                "line": [[round(p[0] + ox, 2), round(p[2] + oz, 2)] for p in st.points],
                "widths": list(st.widths) if st.widths is not None
                and len(st.widths) == len(st.points) else None,
            },
        })
    return {"type": "FeatureCollection", "features": features}
