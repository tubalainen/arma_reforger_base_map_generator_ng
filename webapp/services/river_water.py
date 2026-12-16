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
    RIVER_BED_MARGIN_M,
    RIVER_CROSSING_CLEAR_M,
    RIVER_GAP_FILL_M,
    RIVER_MAX_POINT_SPACING_M,
    RIVER_MAX_SPLINE_POINTS,
    RIVER_MIN_POINT_SPACING_M,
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
    "standing_water", "crossing", "intermittent", "sloping_river_area", "shallow", "spill",
)


@dataclass
class RiverStretch:
    """One run of wet samples, downstream order, terrain-local metres.

    ``points`` are (x, y, z): y is the water surface. ``width_m`` is the
    ribbon's width."""

    water_type: str
    name: str
    width_m: float
    points: list[tuple[float, float, float]] = field(default_factory=list)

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
    space = np.column_stack(
        (xyz[:, 0], xyz[:, 1] * RIVER_SIMPLIFY_HEIGHT_WEIGHT, xyz[:, 2])
    )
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
    return [(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])) for i in kept]


def _ease_steps(level: np.ndarray, along_m: np.ndarray) -> np.ndarray:
    """The carve's level falls in steps (a drop of a decimetre or two, then
    flat for several metres). Written as it is, the spline gets point pairs
    a metre apart with the drop between them, and Workbench reports
    degenerate triangles in the river mesh there (drawn as red quads across
    the river). This draws the water through the foot of every step
    instead: a straight slope from each step's foot to the next one's. That
    is never above the level (the level only falls downstream), so the
    water stays in the channel the carve cut, and it is at most one step
    lower. A level that does not fall all the way is left as it is.
    ``along_m``: each sample's distance along the line."""
    level = np.asarray(level, dtype=np.float64)
    n = len(level)
    if n < 3:
        return level
    rising = level[-1] > level[0]
    v = level[::-1] if rising else level
    a = np.asarray(along_m, dtype=np.float64)
    a = (a[-1] - a[::-1]) if rising else a
    d = np.diff(v)
    if (d > 1e-6).any():
        return level
    knots = np.concatenate(([0], np.flatnonzero(d < -1e-6) + 1, [n - 1]))
    knots = np.unique(knots)
    eased = np.interp(a, a[knots], v[knots])
    eased = np.minimum(eased, v)
    return eased[::-1] if rising else eased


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
    river areas it did not level flat: a line through one is dry, since the
    area's floor is carved flat across its whole width and a ribbon of the
    line's width would hang over it (water across the area is step 2).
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
        step0 = np.hypot(np.diff(x), np.diff(z))
        surface = _ease_steps(
            level, np.concatenate(([0.0], np.cumsum(step0))),
        ) - RIVER_SURFACE_BELOW_LEVEL_M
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

        # 1b. A river area with no single level (step 2).
        dry_sloping = (
            sloping[rc, cc] & ~dry_standing if sloping is not None
            else np.zeros(n, dtype=bool)
        )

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
        dry_spill = ~contained

        hard = dry_standing | dry_crossing | intermittent | dry_sloping
        soft = (dry_shallow | dry_spill) & ~hard
        wet = ~(hard | soft)
        mean_step = float(np.mean(step)) if len(step) else 1.0
        gap = int(RIVER_GAP_FILL_M / max(mean_step, 1e-6))
        wet = _close_gaps(wet, gap) & ~hard

        # The dry metres, by the first reason that holds.
        for reason, flags in (
            ("standing_water", dry_standing),
            ("crossing", dry_crossing & ~dry_standing),
            ("intermittent", intermittent & ~dry_standing & ~dry_crossing),
            ("sloping_river_area", dry_sloping & ~dry_crossing & ~intermittent),
            ("shallow", dry_shallow & ~hard & ~wet),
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
            points = simplify_stretch(xyz)
            for piece in _split_long(points, RIVER_MAX_SPLINE_POINTS):
                if len(piece) >= 2:
                    stretches.append(RiverStretch(
                        water_type=water_type,
                        name=str(prof.get("name") or ""),
                        width_m=width,
                        points=piece,
                    ))
            stats["wet_km"] += length / 1000.0
            line_wet = True
        if line_wet:
            stats["lines_wet"] += 1

    stats["stretches"] = len(stretches)
    stats["wet_km"] = round(stats["wet_km"], 3)
    stats["dry_km"] = {k: round(v, 3) for k, v in stats["dry_km"].items()}
    return stretches, stats


def stretch_polygons_projected(
    stretches: Iterable[RiverStretch], origin: tuple[float, float],
) -> dict:
    """The wet channel of every stretch as a GeoJSON FeatureCollection of
    polygons in the terrain's projected CRS (local metres + ``origin``), for
    the surface masks: the water's width and ``RIVER_BED_MARGIN_M`` on
    each side, flat ends."""
    from shapely.geometry import LineString, mapping

    ox, oz = origin
    features = []
    for st in stretches or []:
        if len(st.points) < 2:
            continue
        line = LineString([(p[0] + ox, p[2] + oz) for p in st.points])
        poly = line.buffer(st.width_m / 2.0 + RIVER_BED_MARGIN_M, cap_style="flat")
        if poly.is_empty:
            continue
        features.append({
            "type": "Feature",
            "geometry": mapping(poly),
            "properties": {"surface": "river_bed", "water_type": st.water_type},
        })
    return {"type": "FeatureCollection", "features": features}
