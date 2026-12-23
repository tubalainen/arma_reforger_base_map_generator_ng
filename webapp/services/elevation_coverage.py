"""
Keep a national DEM when the map reaches past the edge of its coverage (#741).

A WCS answers a request that lies wholly outside its coverage with an error,
and one such tile used to throw away every good tile of the map. The request
is instead cut to the coverage before it is sent, and the raster that comes
back is laid on the full map area with NaN where the model has no data. The
heightmap step fills NaN from the nearest valid cell
(``heightmap_generator.geotiff_to_array``), so sea past the edge continues the
0 m sea inside it.

Everything here is geometry decided *before* a request. A server's reply is
never read as "outside the coverage", so a timeout, a 5xx or a rejected key
inside the coverage stays a failure.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config.elevation import COVERAGE_GAP_LAND_M, COVERAGE_GAP_MAX_LAND_SHARE

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]

# Grid the land check works on: about the 30 m of the Copernicus model.
_CHECK_CELL_M = 30.0
_CHECK_MAX_CELLS = 2048


@dataclass(frozen=True)
class CoverageWindow:
    """The part of a ``width`` x ``height`` raster over ``bbox`` that the
    coverage reaches, on whole pixels so that padding it moves nothing."""

    bbox: BBox
    width: int
    height: int


def clip_to_coverage(
    bbox: BBox, width: int, height: int, extent: Optional[BBox],
) -> Optional[CoverageWindow]:
    """The pixels of the raster that lie wholly inside ``extent``.

    Rounded inwards to the pixel grid: a server rejects a request a fraction
    of a pixel too far out, and the sub-pixel strip lost is filled again.
    Returns None when the coverage does not reach the area.
    """
    if extent is None:
        return CoverageWindow(bbox, width, height)
    x_min, y_min, x_max, y_max = bbox
    px, py = (x_max - x_min) / width, (y_max - y_min) / height
    # The epsilon keeps a bbox that ends exactly on the extent whole.
    eps = 1e-6
    left = max(0, math.ceil((extent[0] - x_min) / px - eps))
    right = min(width, math.floor((extent[2] - x_min) / px + eps))
    top = max(0, math.ceil((y_max - extent[3]) / py - eps))
    bottom = min(height, math.floor((y_max - extent[1]) / py + eps))
    # A single row or column is no terrain, and servers inset a bbox by half
    # a pixel per side, which leaves nothing of it.
    if right - left < 2 or bottom - top < 2:
        return None
    return CoverageWindow(
        (
            x_min + left * px if left else x_min,
            y_max - bottom * py if bottom < height else y_min,
            x_min + right * px if right < width else x_max,
            y_max - top * py if top else y_max,
        ),
        right - left, bottom - top,
    )


def pad_to_bbox(data: bytes, bbox: BBox, crs: str, width: int, height: int) -> bytes:
    """Lay a GeoTIFF on the full ``bbox``, NaN (tagged nodata) where it has no
    data. Synchronous GDAL work: call it through ``asyncio.to_thread``."""
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    from services.utils.cpu_budget import cpu_budget

    transform = from_bounds(*bbox, width, height)
    out = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        reproject(
            src.read(1).astype(np.float32), out,
            src_transform=src.transform, src_crs=crs, src_nodata=src.nodata,
            dst_transform=transform, dst_crs=crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear, num_threads=cpu_budget(),
        )
    if np.isnan(out).all():
        raise ValueError("The elevation service's raster does not lie in the requested area")
    with rasterio.MemoryFile() as mem:
        with mem.open(
            driver="GTiff", width=width, height=height, count=1, dtype="float32",
            crs=crs, transform=transform, nodata=np.nan,
        ) as dst:
            dst.write(out, 1)
        return mem.read()


def gap_land_share(dem: bytes, bbox: BBox, crs: str, inside: BBox) -> float:
    """Share of ``bbox`` outside ``inside`` that ``dem`` (a global model)
    shows as land. Synchronous GDAL work."""
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    x_min, y_min, x_max, y_max = bbox
    cols = min(_CHECK_MAX_CELLS, max(16, math.ceil((x_max - x_min) / _CHECK_CELL_M)))
    rows = min(_CHECK_MAX_CELLS, max(16, math.ceil((y_max - y_min) / _CHECK_CELL_M)))
    z = np.full((rows, cols), np.nan, dtype=np.float32)
    with rasterio.MemoryFile(dem) as mem, mem.open() as src:
        reproject(
            src.read(1).astype(np.float32), z,
            src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
            dst_transform=from_bounds(*bbox, cols, rows), dst_crs=crs, dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
    # NaN compares False below: a cell the global model lacks is open ocean.
    x = x_min + (np.arange(cols) + 0.5) * (x_max - x_min) / cols
    y = y_max - (np.arange(rows) + 0.5) * (y_max - y_min) / rows
    covered = np.outer(
        (y >= inside[1]) & (y <= inside[3]), (x >= inside[0]) & (x <= inside[2]),
    )
    gap = z[~covered]
    return float((gap > COVERAGE_GAP_LAND_M).mean()) if gap.size else 0.0


async def gap_is_sea(bbox_wgs84: BBox, bbox: BBox, crs: str, inside: BBox) -> bool:
    """Whether the part of the map the national model does not reach is sea.

    The national models end at sea on some sides and at a neighbour's land on
    others, and write 0 m for both, so only another model can tell. Continuing
    a 0 m edge over a neighbour's hills would be a worse map than the 30 m
    model gives. No answer reads as sea: it means Copernicus could not be
    reached (or has no tile, over open ocean), and Copernicus is also the
    source the caller would fall back to.
    """
    from services.global_dem.cop30_aws import fetch_elevation_cop30_aws

    west, south, east, north = bbox_wgs84
    dem = await fetch_elevation_cop30_aws(
        {"west": west, "south": south, "east": east, "north": north})
    if not dem:
        logger.warning("No Copernicus data to check the national model's edge with; taking it as open sea")
        return True
    share = await asyncio.to_thread(gap_land_share, dem, bbox, crs, inside)
    logger.info(f"Land share past the national model's edge: {share:.1%}")
    return share <= COVERAGE_GAP_MAX_LAND_SHARE
