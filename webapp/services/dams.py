"""
Dams as earth embankments in the heightmap (#605).

OSM draws a dam (``waterway=dam``) as the line of its crest, or as a closed
way round its outline. Until #605 dams were never fetched, and the water
carve cut its channel straight through where the dam stands. Each dam is now
raised on the finished water carve (``raise_dams``):

* the **crest**, the line drawn ``width`` metres wide (``DAM_CREST_WIDTH_M``
  without the tag) or the outline, is levelled at one height: the higher of
  the lower abutment (the ground where the dam meets the bank) and the
  highest water beside it plus ``DAM_FREEBOARD_M``, so the water the map
  draws never covers it;
* the **side slopes** fall from the crest at 1 : ``DAM_SIDE_SLOPE_RUN`` until
  they meet the ground or the bed of the water on either side.

Ground is only ever raised, never cut. The crest is painted gravel and the
slopes keep the land's own surface (no slope rock: they are earthworks) by
the surface masks, from the masks this returns.

Coordinates: a north-up vertex raster spanning the terrain, as
``road_bed.road_pixel_lines`` maps it (column = x / width x (cols - 1),
row = (rows - 1) - z / depth x (rows - 1)).
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from config.dams import (
    DAM_ABUTMENT_RADIUS_M,
    DAM_CREST_WIDTH_M,
    DAM_FREEBOARD_M,
    DAM_MAX_CREST_WIDTH_M,
    DAM_MAX_HEIGHT_M,
    DAM_MAX_SLOPE_REACH_M,
    DAM_MIN_CREST_WIDTH_M,
    DAM_SIDE_SLOPE_RUN,
    DAM_WATER_REACH_M,
)

logger = logging.getLogger(__name__)

# A cell counts as raised (for the surface masks) above this.
_RAISED_MIN_M = 0.05


def crest_width_m(props: dict) -> float:
    """The crest width of a dam line: its ``width`` tag within
    ``DAM_MIN_CREST_WIDTH_M``..``DAM_MAX_CREST_WIDTH_M``, else
    ``DAM_CREST_WIDTH_M``."""
    raw = str((props or {}).get("width") or "").strip().lower().removesuffix("m").strip()
    try:
        width = float(raw.replace(",", "."))
    except ValueError:
        return DAM_CREST_WIDTH_M
    if not math.isfinite(width) or width <= 0:
        return DAM_CREST_WIDTH_M
    return min(max(width, DAM_MIN_CREST_WIDTH_M), DAM_MAX_CREST_WIDTH_M)


def _to_px(coords, transformer, shape) -> Optional[np.ndarray]:
    """WGS84 ``coords`` as (column, row) floats on the raster."""
    size = getattr(transformer, "terrain_size_m", None)
    if not size or len(coords) < 2:
        return None
    rows, cols = shape
    width_m, depth_m = size
    arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
    x, z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
    px = np.asarray(x, dtype=np.float64) / width_m * (cols - 1)
    py = (rows - 1) - np.asarray(z, dtype=np.float64) / depth_m * (rows - 1)
    return np.column_stack([px, py])


def _long_axis(ring_px: np.ndarray) -> np.ndarray:
    """The two ends of the long axis of an outline: the middles of the short
    sides of its minimum rotated rectangle."""
    from shapely.geometry import Polygon

    rect = Polygon(ring_px).minimum_rotated_rectangle
    corners = np.asarray(rect.exterior.coords)[:4]
    sides = [np.hypot(*(corners[(i + 1) % 4] - corners[i])) for i in range(4)]
    i = int(np.argmin(sides))
    a = (corners[i] + corners[(i + 1) % 4]) / 2.0
    b = (corners[(i + 2) % 4] + corners[(i + 3) % 4]) / 2.0
    return np.vstack([a, b])


def dam_crests(dam_features: Optional[dict], transformer, shape, cell_size_m: float) -> list[dict]:
    """Each dam of ``dam_features`` (WGS84) on the raster: ``osm_id``,
    ``crest`` (bool raster, the dam's top) and ``ends`` (2 x 2 array of
    column, row: where it meets the banks). Dams that miss the raster are
    left out."""
    rows, cols = shape
    out = []
    for feature in (dam_features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        props = feature.get("properties") or {}
        image = Image.new("L", (cols, rows), 0)
        draw = ImageDraw.Draw(image)
        if geom.get("type") == "LineString":
            px = _to_px(geom.get("coordinates") or [], transformer, shape)
            if px is None:
                continue
            width = max(1, int(round(crest_width_m(props) / cell_size_m)))
            run = [tuple(p) for p in px.tolist()]
            draw.line(run, fill=255, width=width)
            radius = (width - 1) / 2.0
            for x, y in run:
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
            ends = px[[0, -1]]
        elif geom.get("type") == "Polygon":
            rings = geom.get("coordinates") or []
            px = _to_px(rings[0] if rings else [], transformer, shape)
            if px is None or len(px) < 4:
                continue
            ring = [tuple(p) for p in px.tolist()]
            draw.polygon(ring, fill=255, outline=255)
            try:
                ends = _long_axis(px)
            except Exception:  # noqa: BLE001 - a degenerate outline: no abutments
                ends = px[[0, len(px) // 2]]
        else:
            continue
        crest = np.asarray(image) > 0
        if not crest.any():
            continue
        out.append({"osm_id": props.get("osm_id"), "crest": crest, "ends": ends})
    return out


def _window(mask: np.ndarray, pad: int) -> tuple[slice, slice]:
    rr, cc = np.nonzero(mask)
    r0, r1 = max(0, rr.min() - pad), min(mask.shape[0], rr.max() + pad + 1)
    c0, c1 = max(0, cc.min() - pad), min(mask.shape[1], cc.max() + pad + 1)
    return slice(r0, r1), slice(c0, c1)


def _abutment(elevation: np.ndarray, ends: np.ndarray, radius_px: float) -> Optional[float]:
    """The lower of the two ends' ground (each the median within
    ``radius_px``); ``None`` when neither end is on the raster."""
    rows, cols = elevation.shape
    r = int(math.ceil(radius_px))
    heights = []
    for col, row in ends:
        c, rw = int(round(col)), int(round(row))
        if not (0 <= c < cols and 0 <= rw < rows):
            continue
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        disc = yy ** 2 + xx ** 2 <= radius_px ** 2
        ry, rx = rw + yy[disc], c + xx[disc]
        inside = (ry >= 0) & (ry < rows) & (rx >= 0) & (rx < cols)
        heights.append(float(np.median(elevation[ry[inside], rx[inside]])))
    return min(heights) if heights else None


def _water_level(
    crest: np.ndarray, reach_px: int, levels: Optional[np.ndarray], river_profiles,
) -> Optional[float]:
    """The highest water within ``reach_px`` of the crest: standing water and
    flat river areas (``levels``, NaN where none) and the carved flowing
    lines (``river_profiles``)."""
    near = ndimage.binary_dilation(crest, iterations=reach_px) if reach_px > 0 else crest
    best = -math.inf
    if levels is not None and levels.shape == crest.shape:
        vals = levels[near]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            best = max(best, float(vals.max()))
    rows, cols = crest.shape
    for profile in river_profiles or ():
        px = np.asarray(profile.get("px"))
        lv = np.asarray(profile.get("level"))
        if px.ndim != 2 or not len(px):
            continue
        c = np.rint(px[:, 0]).astype(int)
        r = np.rint(px[:, 1]).astype(int)
        ok = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
        if not ok.any():
            continue
        hit = np.zeros(len(px), dtype=bool)
        hit[ok] = near[r[ok], c[ok]]
        vals = lv[hit]
        vals = vals[np.isfinite(vals)]
        if vals.size:
            best = max(best, float(vals.max()))
    return best if math.isfinite(best) else None


def raise_dams(
    elevation: np.ndarray,
    dam_features: Optional[dict],
    transformer,
    cell_size_m: float,
    levels: Optional[np.ndarray] = None,
    river_profiles=None,
    keep: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[dict]]:
    """Raise each dam of ``dam_features`` (WGS84) as an embankment on
    ``elevation`` (a north-up vertex raster spanning the terrain).

    ``levels``: the water level of every standing-water or flat river-area
    cell, NaN elsewhere; ``river_profiles``: the carved flowing lines
    (``carve_flowing_water``'s profiles_out). The crest clears both by
    ``DAM_FREEBOARD_M``. ``keep``: cells never raised.

    Returns ``(elevation, result)``. ``result`` is ``None`` when no dam is on
    the raster, else ``crest`` (bool: the dams' tops), ``reshaped`` (bool:
    every cell the step raised, and the crests) and ``stats``.
    """
    dams = dam_crests(dam_features, transformer, elevation.shape, cell_size_m)
    if not dams:
        return elevation, None
    out = elevation.copy()
    crest_all = np.zeros(elevation.shape, dtype=bool)
    stats = {"dams": len(dams), "raised": 0, "skipped": 0, "max_fill_m": 0.0, "crests": []}
    reach_px = int(math.ceil(DAM_WATER_REACH_M / cell_size_m))
    slope_px = int(math.ceil(DAM_MAX_SLOPE_REACH_M / cell_size_m))
    for dam in dams:
        crest = dam["crest"]
        abutment = _abutment(out, dam["ends"], DAM_ABUTMENT_RADIUS_M / cell_size_m)
        water = _water_level(crest, reach_px, levels, river_profiles)
        candidates = [h for h in (abutment, None if water is None else water + DAM_FREEBOARD_M)
                      if h is not None]
        if not candidates:
            stats["skipped"] += 1
            continue
        height = max(candidates)
        floor = float(out[crest].min())
        height = min(height, floor + DAM_MAX_HEIGHT_M)
        rs, cs = _window(crest, slope_px + 1)
        crest_w = crest[rs, cs]
        ground = out[rs, cs]
        dist_m = ndimage.distance_transform_edt(~crest_w) * cell_size_m
        target = height - dist_m / DAM_SIDE_SLOPE_RUN
        fill = (target > ground) & (dist_m <= DAM_MAX_SLOPE_REACH_M)
        if keep is not None and keep.shape == out.shape:
            fill &= ~keep[rs, cs]
        if fill.any():
            stats["max_fill_m"] = max(
                stats["max_fill_m"], float((target - ground)[fill].max()),
            )
        out[rs, cs] = np.where(fill, target, ground)
        crest_all |= crest
        stats["raised"] += 1
        stats["crests"].append({
            "osm_id": dam["osm_id"],
            "crest_m": round(float(height), 2),
            "abutment_m": None if abutment is None else round(abutment, 2),
            "water_m": None if water is None else round(water, 2),
        })
    if not stats["raised"]:
        return elevation, None
    reshaped = (np.abs(out - elevation) > _RAISED_MIN_M) | crest_all
    stats["cells"] = int(reshaped.sum())
    stats["max_fill_m"] = round(stats["max_fill_m"], 2)
    logger.info(
        f"Dams: {stats['raised']} raised as embankments ({stats['cells']} cells, "
        f"up to {stats['max_fill_m']} m of fill); {stats['skipped']} with no "
        f"bank or water to set a crest by"
    )
    return out, {"crest": crest_all, "reshaped": reshaped, "stats": stats}


def _metres(lat0: float):
    """Local metres (east, north) of WGS84 lon/lat round latitude ``lat0``:
    an equirectangular plane, exact enough over a few metres."""
    k = 111_320.0
    kx = k * math.cos(math.radians(lat0))

    def to_m(x, y, z=None):
        return np.asarray(x) * kx, np.asarray(y) * k
    return to_m


def drop_buildings_at_dams(buildings: Optional[dict], dams: Optional[dict]) -> tuple[Optional[dict], list]:
    """``buildings`` (a WGS84 FeatureCollection) without the small ones at a
    dam (owner, #605): footprint at most ``DAM_BUILDING_MAX_AREA_M2`` and
    within ``DAM_BUILDING_CLEAR_M`` of a dam of ``dams``; and without the
    dam's power station (owner, #624): a building of any size whose
    ``power`` tag is one of ``DAM_POWER_BUILDING_VALUES``, within
    ``DAM_POWER_BUILDING_CLEAR_M`` of a dam. Returns the collection (the
    same object when nothing goes) and the dropped features."""
    from shapely.geometry import shape
    from shapely.ops import transform, unary_union

    from config.dams import (
        DAM_BUILDING_CLEAR_M,
        DAM_BUILDING_MAX_AREA_M2,
        DAM_POWER_BUILDING_CLEAR_M,
        DAM_POWER_BUILDING_VALUES,
    )

    features = (buildings or {}).get("features") or []
    dam_geoms = []
    for feature in (dams or {}).get("features") or []:
        try:
            dam_geoms.append(shape(feature["geometry"]))
        except Exception:  # noqa: BLE001 - a broken dam outline drops nothing
            continue
    if not features or not dam_geoms:
        return buildings, []
    lat0 = unary_union(dam_geoms).centroid.y
    to_m = _metres(lat0)
    dam_m = unary_union([transform(to_m, g) for g in dam_geoms])
    near = dam_m.buffer(DAM_BUILDING_CLEAR_M)
    near_power = dam_m.buffer(DAM_POWER_BUILDING_CLEAR_M)
    keep, dropped = [], []
    for feature in features:
        try:
            footprint = transform(to_m, shape(feature["geometry"]))
        except Exception:  # noqa: BLE001 - not ours to judge
            keep.append(feature)
            continue
        power = str((feature.get("properties") or {}).get("power") or "")
        if footprint.area <= DAM_BUILDING_MAX_AREA_M2 and footprint.intersects(near):
            dropped.append(feature)
        elif power in DAM_POWER_BUILDING_VALUES and footprint.intersects(near_power):
            dropped.append(feature)
        else:
            keep.append(feature)
    if not dropped:
        return buildings, []
    logger.info(f"Dams: {len(dropped)} building(s) at a dam left out (huts and power stations)")
    return {**buildings, "features": keep}, dropped
