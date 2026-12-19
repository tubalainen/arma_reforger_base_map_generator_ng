"""The strip between a road and a foot or cycle path running along it (#637).

Owner, 2026-12-19: between a road and a path beside it there is a flat grass
strip, no road ditch. This module finds those strips as plain geometry, in
any planar frame in metres, for its two readers:

* the road bed (``services.road_bed``) cuts no ditch on the path's side of
  the road along the stretch, and lets the ditch fade out before it; the
  road's other side keeps its ditch;
* the surface masks (``services.surface_mask_generator``) paint the ground
  between the two as grass.

The rule and its numbers are in ``config.roads`` (ROAD_PATH_STRIP_*).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from config.roads import (
    ROAD_BED_MARGIN_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_FADE_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_OUTER_M,
    ROAD_PATH_STRIP_MAX_ANGLE_DEG,
    ROAD_PATH_STRIP_MIN_RUN_M,
    ROAD_PATH_STRIP_STEP_M,
)

# The ditch's reach beyond the edge of a road's level bed.
_DITCH_TOTAL_M = ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M
# A gap in the path's run along the road this short is part of the run (a
# kink in either line, a junction's node).
_GAP_STATIONS = 3


@dataclass
class StripLine:
    """A way's centre line (metres, any planar frame), its built width, and
    what it is: a foot or cycle path, or a road (``ditch``: one that may have
    a ditch)."""

    x: np.ndarray
    z: np.ndarray
    width: float
    path: bool = False
    ditch: bool = False


@dataclass
class PathStrip:
    """One stretch of a road with a path beside it, on one side.

    ``strip``: the ground from the road's centre line to the path's.
    ``ditch_free``: from the road's centre line out past the ditch's reach
    (or the path's far edge, when that is further): no ditch is cut here.
    ``fade``: ``ditch_free`` carried ROAD_DITCH_FADE_M further along the road
    at both ends: the only ground the ditch gets shallower on.
    ``length_m``: the stretch, along the road. ``ditch``: the road is one
    that may have a ditch.
    """

    strip: object
    ditch_free: object
    fade: object
    length_m: float
    ditch: bool


def _resample(x: np.ndarray, z: np.ndarray, step: float):
    """The line at ``step`` along itself, with its unit tangent there."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if len(x) < 2:
        return None
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
    length = float(s[-1])
    if length <= 0.0:
        return None
    at = np.linspace(0.0, length, max(2, int(math.ceil(length / step)) + 1))
    rx, rz = np.interp(at, s, x), np.interp(at, s, z)
    tx, tz = np.gradient(rx), np.gradient(rz)
    norm = np.hypot(tx, tz)
    norm[norm == 0.0] = 1.0
    return rx, rz, tx / norm, tz / norm, at


def _polygon(inner: np.ndarray, outer: np.ndarray):
    from shapely.geometry import Polygon

    ring = np.vstack([inner, outer[::-1]])
    poly = Polygon(ring)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def find_path_strips(lines: list[StripLine]) -> list[PathStrip]:
    """Every stretch of a road in ``lines`` that a path in ``lines`` runs
    along (module docstring, ``config.roads`` ROAD_PATH_STRIP_*)."""
    from scipy.spatial import cKDTree

    paths = [line for line in lines if line.path]
    roads = [line for line in lines if not line.path]
    if not paths or not roads:
        return []
    px, pz, ptx, ptz, phalf = [], [], [], [], []
    for path in paths:
        sampled = _resample(path.x, path.z, ROAD_PATH_STRIP_STEP_M / 2.0)
        if sampled is None:
            continue
        rx, rz, tx, tz, _ = sampled
        px.append(rx), pz.append(rz), ptx.append(tx), ptz.append(tz)
        phalf.append(np.full(len(rx), path.width / 2.0))
    if not px:
        return []
    px, pz = np.concatenate(px), np.concatenate(pz)
    ptx, ptz, phalf = np.concatenate(ptx), np.concatenate(ptz), np.concatenate(phalf)
    tree = cKDTree(np.column_stack([px, pz]))
    max_path_half = float(phalf.max())
    min_cos = math.cos(math.radians(ROAD_PATH_STRIP_MAX_ANGLE_DEG))
    fade_stations = int(math.ceil(ROAD_DITCH_FADE_M / ROAD_PATH_STRIP_STEP_M))
    min_stations = int(math.ceil(ROAD_PATH_STRIP_MIN_RUN_M / ROAD_PATH_STRIP_STEP_M))

    out: list[PathStrip] = []
    for road in roads:
        sampled = _resample(road.x, road.z, ROAD_PATH_STRIP_STEP_M)
        if sampled is None:
            continue
        rx, rz, tx, tz, at = sampled
        n = len(rx)
        # From the road's centre line to the outer edge of its ditch.
        ditch_reach = road.width / 2.0 + ROAD_BED_MARGIN_M + _DITCH_TOTAL_M
        reach = ditch_reach + max_path_half + ROAD_BED_MARGIN_M
        near = tree.query_ball_point(np.column_stack([rx, rz]), reach)
        for side in (1.0, -1.0):
            # Left of the road (side +1) is where the way along it turns
            # anticlockwise.
            nx, nz = -tz * side, tx * side
            dist = np.full(n, np.nan)
            far = np.full(n, np.nan)
            for i, hits in enumerate(near):
                if not hits:
                    continue
                hits = np.asarray(hits)
                dx, dz = px[hits] - rx[i], pz[hits] - rz[i]
                lateral = dx * nx[i] + dz * nz[i]
                along = np.abs(dx * tx[i] + dz * tz[i])
                cos = np.abs(ptx[hits] * tx[i] + ptz[hits] * tz[i])
                ok = (
                    (lateral > 0.0) & (along <= ROAD_PATH_STRIP_STEP_M) & (cos >= min_cos)
                    & (lateral <= ditch_reach + phalf[hits] + ROAD_BED_MARGIN_M)
                )
                if not ok.any():
                    continue
                k = int(np.argmin(np.where(ok, lateral, np.inf)))
                dist[i] = lateral[k]
                far[i] = lateral[k] + phalf[hits][k]
            found = ~np.isnan(dist)
            if not found.any():
                continue
            # Short gaps closed, with the path's distance carried across.
            idx = np.flatnonzero(found)
            for a, b in zip(idx, idx[1:]):
                if 1 < b - a <= _GAP_STATIONS + 1:
                    span = np.arange(a + 1, b)
                    dist[span] = np.interp(span, [a, b], [dist[a], dist[b]])
                    far[span] = np.interp(span, [a, b], [far[a], far[b]])
            found = ~np.isnan(dist)
            i = 0
            while i < n:
                if not found[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n and found[j + 1]:
                    j += 1
                if j - i >= min_stations:
                    run = np.arange(i, j + 1)
                    centre = np.column_stack([rx[run], rz[run]])
                    normal = np.column_stack([nx[run], nz[run]])
                    free = np.maximum(far[run], ditch_reach) + 1.0
                    lo, hi = max(0, i - fade_stations), min(n - 1, j + fade_stations)
                    wide = np.arange(lo, hi + 1)
                    free_wide = np.interp(wide, run, free)
                    out.append(PathStrip(
                        strip=_polygon(centre, centre + normal * dist[run][:, None]),
                        ditch_free=_polygon(centre, centre + normal * free[:, None]),
                        fade=_polygon(
                            np.column_stack([rx[wide], rz[wide]]),
                            np.column_stack([rx[wide], rz[wide]])
                            + np.column_stack([nx[wide], nz[wide]]) * free_wide[:, None],
                        ),
                        length_m=float(at[j] - at[i]),
                        ditch=road.ditch,
                    ))
                i = j + 1
    return out


def rasterize_polygons(polygons, shape: tuple[int, int], to_pixel) -> np.ndarray:
    """Boolean raster of ``polygons`` (shapely, in the frame they were found
    in). ``to_pixel(x, z)`` gives ``(column, row)`` arrays for coordinates of
    that frame."""
    from PIL import Image, ImageDraw

    rows, cols = shape
    image = Image.new("L", (cols, rows), 0)
    draw = ImageDraw.Draw(image)
    for polygon in polygons:
        for part in getattr(polygon, "geoms", [polygon]):
            if part.is_empty or part.geom_type != "Polygon":
                continue
            xs, zs = np.asarray(part.exterior.coords.xy)
            c, r = to_pixel(xs, zs)
            ring = list(zip(np.asarray(c).tolist(), np.asarray(r).tolist()))
            if len(ring) >= 3:
                draw.polygon(ring, fill=255)
    return np.asarray(image) > 0
