"""
Keep a national DEM when the map reaches past the edge of its coverage (#741).

A WCS answers a request that lies wholly outside its coverage with an error,
and one such tile used to throw away every good tile of the map. The request
is instead cut to the coverage before it is sent, and the raster that comes
back is laid on the full map area with NaN where the model has no data.
``services/elevation_border.py`` then gives those cells real heights.

Everything here is geometry decided *before* a request. A server's reply is
never read as "outside the coverage", so a timeout, a 5xx or a rejected key
inside the coverage stays a failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

BBox = tuple[float, float, float, float]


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


def pad_to_bbox(
    data: bytes, bbox: BBox, crs: str, width: int, height: int,
    nil_value: Optional[float] = None,
) -> bytes:
    """Lay a GeoTIFF on the full ``bbox``, NaN (tagged nodata) where it has no
    data. A ``nil_value`` that is no height (Finland's -9999) counts as no data;
    0 m does not, being the sea too, and is on whole cells already. Synchronous GDAL work: call it through
    ``asyncio.to_thread``."""
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject

    from services.utils.cpu_budget import cpu_budget

    transform = from_bounds(*bbox, width, height)
    out = np.full((height, width), np.nan, dtype=np.float32)
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        reproject(
            src.read(1).astype(np.float32), out,
            src_transform=src.transform, src_crs=crs, src_nodata=nil_value or src.nodata,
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
