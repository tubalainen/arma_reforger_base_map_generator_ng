"""
Real heights where a national elevation model has none (#775, #776).

A national model stops at the border, or at the edge of its coverage (#741).
What the services write past it differs, and none of them tags it:

* Denmark, Poland and Estonia write exactly 0 m, which is also their sea.
* Finland writes -9999.

Those cells are taken from Copernicus GLO-30, which covers both sides. Its
heights are shifted to meet the national model along the seam, and the shift
fades out over ``BORDER_BLEND_M``: Copernicus measures the tree tops, so it can
stand many metres above the national ground.

The country's own cells are never changed, but for a two-cell rim along a
neighbour's side written as 0 m: the Polish and Estonian servers mix the zeros
into it before they answer.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from config.elevation import (
    BORDER_BLEND_M, BORDER_SEARCH_M, BORDER_SLIVER_M, COPERNICUS_LAND_M,
    HOLE_DEPTH_M,
)

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]

_RIM_CELLS = 2
# The zero areas are told apart on cells of about this size: half a
# Copernicus cell, so a large raster costs no more than a small one.
_CLASSIFY_CELL_M = 15.0


def _box_mean(a: np.ndarray, size: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    return uniform_filter(uniform_filter(a, size, mode="nearest"), size, mode="nearest")


def foreign_polygons(country: str, bbox: BBox, crs: str) -> list:
    """Other countries' land within ``BORDER_SEARCH_M`` of ``bbox``, in ``crs``.
    Empty for a map well inside the country."""
    import shapely
    from rasterio.warp import transform_bounds
    from pyproj import Transformer
    from shapely.geometry import box

    from services.country_detector import countries_near

    x_min, y_min, x_max, y_max = bbox
    m = 2 * BORDER_SEARCH_M
    clip = box(*transform_bounds(crs, "EPSG:4326", x_min - m, y_min - m, x_max + m, y_max + m))
    to_native = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    area = box(*bbox)
    found = []
    for geom in countries_near(clip, exclude=country):
        part = shapely.transform(
            geom.intersection(clip), to_native.transform, interleaved=False)
        if part.distance(area) <= BORDER_SEARCH_M:
            found.append(part)
    return found


def zeros_abroad(
    z: np.ndarray, copernicus: np.ndarray, foreign: list, transform,
) -> np.ndarray:
    """The 0 m cells near the border that are missing land and not sea.

    First, on the neighbour's side of the bundled border, every zero that
    Copernicus does not have as open sea (exactly 0 m there).

    Then, an area of exact zeros where Copernicus shows land, joined to the
    neighbour's side. The bundled border is up to 2.5 km off
    (Flensburg), so it only says which areas are looked at; the area itself
    runs to where the national data starts. Narrow strips are left out: they
    are the country's own shore, where the 30 m model puts land on the sea.

    Last, holes in the national data itself (Denmark's has slits a few metres
    wide along the border, Poland's 75 m long ones in the Tatras): zeros with
    ground above them and no sea among them. By more than ``HOLE_DEPTH_M``
    away from the border, where a zero can be a real ditch near sea level.
    """
    from rasterio.features import rasterize
    from rasterio.transform import Affine
    from scipy.ndimage import (
        binary_dilation, binary_opening, binary_propagation, label, maximum,
        maximum_filter, mean,
    )

    zero = z == 0.0
    beyond = rasterize(
        [(g, 1) for g in foreign], z.shape, transform=transform,
    ).astype(bool) & zero & (copernicus != 0.0)
    candidate = zero & (np.abs(copernicus) > COPERNICUS_LAND_M)
    if not candidate.any():
        return beyond
    px, py = abs(transform.a), abs(transform.e)
    sx, sy = max(1, int(_CLASSIFY_CELL_M / px)), max(1, int(_CLASSIFY_CELL_M / py))
    coarse = candidate[::sy, ::sx]
    reach = max(1, round(BORDER_SLIVER_M / 2 / max(px * sx, py * sy)))
    # Padded with the edge cells: an area cut by the map's edge is not narrow.
    solid = binary_opening(
        np.pad(coarse, reach, mode="edge"), np.ones((3, 3)), iterations=reach,
    )[reach:-reach, reach:-reach]
    near = rasterize(
        [(g.buffer(BORDER_SEARCH_M), 1) for g in foreign], coarse.shape,
        transform=transform * Affine.scale(sx, sy), all_touched=True,
    ).astype(bool)
    chosen = binary_propagation(solid & near, np.ones((3, 3)), mask=solid)
    chosen = binary_dilation(chosen, np.ones((3, 3)), iterations=reach + 1)
    h, w = z.shape

    def full(a):
        return np.repeat(np.repeat(a, sy, axis=0), sx, axis=1)[:h, :w]

    chosen = beyond | candidate & full(chosen)
    labels, n = label(zero & ~chosen, np.ones((3, 3)))
    if n:
        ids = np.arange(1, n + 1)
        depth = np.where(
            maximum(full(near), labels, ids) > 0, COPERNICUS_LAND_M, HOLE_DEPTH_M)
        hole = (mean(candidate, labels, ids) > 0.5) & (
            maximum(maximum_filter(np.abs(z), 3), labels, ids) > depth)
        chosen |= candidate & np.concatenate(([False], hole))[labels]
    return chosen


def blend_in(z: np.ndarray, missing: np.ndarray, copernicus: np.ndarray, cell_m: float) -> None:
    """Fill ``missing`` in place from ``copernicus``, meeting ``z`` at the seam."""
    from scipy.ndimage import distance_transform_edt

    reach = int(BORDER_BLEND_M / cell_m) + 2
    rows, cols = np.flatnonzero(missing.any(axis=1)), np.flatnonzero(missing.any(axis=0))
    if not rows.size:
        return
    cut = (slice(max(0, rows[0] - reach), rows[-1] + reach + 1),
           slice(max(0, cols[0] - reach), cols[-1] + reach + 1))
    z, missing, copernicus = z[cut], missing[cut], copernicus[cut]
    if missing.all():
        z[:] = copernicus
        return
    distance, nearest = distance_transform_edt(missing, return_indices=True)
    distance = distance.astype(np.float32) * cell_m
    shift = (z - copernicus)[tuple(nearest)]
    del nearest
    # At the seam the shift is the nearest cell's own, so the ground is
    # continuous. Further out it is the average along the seam: single trees
    # and houses in Copernicus would otherwise be drawn out as ridges.
    average = _box_mean(shift, max(3, int(BORDER_BLEND_M / 4 / cell_m) | 1))
    t = np.minimum(distance / (BORDER_BLEND_M / 4), 1.0)
    shift = shift * (1 - t) + average * t
    fade = np.clip(1.0 - distance / BORDER_BLEND_M, 0.0, 1.0)
    # Low ground and tidal water are not to be moved by the tree tops or the
    # dyke at the seam: no more than their own height, or a metre.
    limit = np.maximum(np.abs(copernicus), COPERNICUS_LAND_M)
    shift = np.clip(shift, -limit, limit)
    # Copernicus writes the open sea as exactly 0 m; that stays the sea.
    shift[copernicus == 0.0] = 0.0
    z[missing] = (copernicus + shift * fade * fade * (3 - 2 * fade))[missing]


def _on_grid(dem: Optional[bytes], shape: tuple[int, int], transform, crs) -> np.ndarray:
    import rasterio
    from rasterio.warp import Resampling, reproject

    from services.utils.cpu_budget import cpu_budget

    if dem is None:
        return np.zeros(shape, dtype=np.float32)
    out = np.full(shape, np.nan, dtype=np.float32)
    with rasterio.MemoryFile(dem) as mem, mem.open() as src:
        reproject(
            src.read(1).astype(np.float32), out,
            src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
            dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear, num_threads=cpu_budget(),
        )
    # Every tile that exists was read (``complete``): the rest is open ocean.
    return np.nan_to_num(out, copy=False, nan=0.0)


def fill_from_copernicus(
    data: bytes, dem: Optional[bytes], nil_value: Optional[float], foreign: list,
) -> tuple[Optional[bytes], float]:
    """``(raster, share filled)``; the raster is None when the national model
    has no height of its own on the map. ``dem`` is None where Copernicus has
    no tiles, which is open ocean. Synchronous: run it in a thread."""
    import rasterio
    from scipy.ndimage import binary_dilation

    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        z = src.read(1).astype(np.float32)
        transform, crs = src.transform, src.crs
    copernicus = _on_grid(dem, z.shape, transform, crs)
    missing = np.isnan(z)
    if nil_value == 0.0:
        abroad = zeros_abroad(z, copernicus, foreign, transform)
        if abroad.any():
            abroad = binary_dilation(abroad, np.ones((3, 3)), iterations=_RIM_CELLS)
        missing |= abroad
    elif nil_value is not None:
        missing |= z == nil_value
    share = float(missing.mean())
    if not share:
        return data, 0.0
    if not (~missing & (z != 0.0)).any():
        return None, share
    blend_in(z, missing, copernicus, (abs(transform.a) + abs(transform.e)) / 2)
    with rasterio.MemoryFile() as mem:
        with mem.open(
            driver="GTiff", width=z.shape[1], height=z.shape[0], count=1,
            dtype="float32", crs=crs, transform=transform,
        ) as dst:
            dst.write(z, 1)
        return mem.read(), share


def holds(data: bytes, nil_value: Optional[float]) -> tuple[bool, bool]:
    """Whether the raster has ``(NaN cells, nil_value cells)``."""
    import rasterio

    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        z = src.read(1)
    return bool(np.isnan(z).any()), nil_value is not None and bool((z == nil_value).any())


async def fill_past_the_border(
    data: bytes, country: str, bbox: BBox, crs: str, nil_value: Optional[float],
    foreign: list, job=None,
) -> Optional[bytes]:
    """The national raster with every cell it lacks taken from Copernicus.
    ``foreign`` is ``foreign_polygons`` for a service that writes 0 m.

    Returned untouched when it lacks none. None when there is nothing national
    on the map, or when Copernicus did not answer for all of it: a cell without
    an answer must not pass as sea. The caller then uses its global fallback,
    which says so to the user.
    """
    import asyncio

    from rasterio.warp import transform_bounds

    from services.global_dem.cop30_aws import Cop30NoAnswer, fetch_elevation_cop30_aws

    gap, nil = await asyncio.to_thread(holds, data, nil_value)
    if not gap and not nil:
        return data

    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bbox)
    pad = 0.001  # two Copernicus cells, for the bilinear resample at the edge
    try:
        dem = await fetch_elevation_cop30_aws({
            "west": west - pad, "south": south - pad, "east": east + pad, "north": north + pad,
        }, complete=True)
    except Cop30NoAnswer as e:
        logger.warning(f"The land past the national model ({country}) cannot be filled: {e}")
        return None
    filled, share = await asyncio.to_thread(
        fill_from_copernicus, data, dem, nil_value, foreign)
    if filled is None:
        logger.warning(f"The national model ({country}) has no heights on this map")
    elif share:
        msg = f"{share:.0%} of the map lies outside the national elevation model; filled from Copernicus 30 m"
        logger.info(msg)
        if job:
            job.add_log(msg)
    return filled
