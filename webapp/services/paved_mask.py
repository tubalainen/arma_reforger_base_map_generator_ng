"""paved_mask.png: where the airfield is paved, for the terrain colour map's alpha (#462).

The base game's runway concrete and edge-line materials (RunwayConcrete_01_*,
RunwayBorder_01/02, Runway_Line80) carry ``UseAlphaMulSatmap 1`` /
``AlphaMulSatmap 0``: they draw only where the terrain's colour map
(``_supertexture.edds``) has a low alpha. Everon's has alpha 0 over exactly the
paved runway and 255 elsewhere; a colour map that is 255 everywhere hides them
(the importer wrote one, so the concrete strip of #425 and the edge band and
line of #462 drew nothing).

The mask is 8-bit grayscale, row 0 north like the surface masks, 255 where the
ground is paved (runways, taxiways, aprons: ``airfield_paint.paved_shape``,
the same outline the edge band follows) and 0 elsewhere, with an anti-aliased
edge whose half-way point lies ``PAVED_MASK_EDGE_OUT_M`` outside the paved
outline. Everon's colour-map alpha (Eden_2218, bilinear) is 0 up to 1 m inside
its concrete edge, 25 at 0.55 m inside, 77 on the edge and half-way (128)
about 0.4 m outside it. That matters for the white edge line
(Runway_Line80_01, 1 m inside the edge, 0.9 m wide): its emat has AlphaTest
0.98, so alpha left under its outer half cuts it into holes. A hard 1 m
raster stair-steps along a diagonal runway and left up to 96 there (ESOK,
2026-12-14), against Everon's 25. A pixel is at most
``PAVED_MASK_MAX_M`` metres and the raster at most ``PAVED_MASK_MAX_PX`` a
side. Optional in the import contract: an importer that does not know it, and
a map without an airfield, leave the alpha as it was.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

PAVED_MASK_FILE = "paved_mask.png"
PAVED_MASK_MAX_M = 1.0
PAVED_MASK_MAX_PX = 8192
PAVED_MASK_EDGE_OUT_M = 0.4


def mask_size(width_m: float, depth_m: float) -> tuple[int, int]:
    """(columns, rows) of the mask for a terrain ``width_m`` x ``depth_m``."""
    cols = min(PAVED_MASK_MAX_PX, max(1, math.ceil(width_m / PAVED_MASK_MAX_M)))
    rows = min(PAVED_MASK_MAX_PX, max(1, math.ceil(depth_m / PAVED_MASK_MAX_M)))
    return cols, rows


def rasterise(paved, width_m: float, depth_m: float) -> np.ndarray:
    """``paved`` (terrain-local metres, z north) as a uint8 (rows, cols) array,
    row 0 north: 255 well inside, 0 well outside, and along the outline the
    share of each pixel inside the outline moved ``PAVED_MASK_EDGE_OUT_M``
    out (from the signed distance of its centre), so the edge follows the
    true outline whatever its angle to the grid."""
    import shapely
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from scipy.ndimage import binary_dilation, binary_erosion

    cols, rows = mask_size(width_m, depth_m)
    if paved is None or paved.is_empty:
        return np.zeros((rows, cols), np.uint8)
    grown = paved.buffer(PAVED_MASK_EDGE_OUT_M)
    transform = from_bounds(0.0, 0.0, width_m, depth_m, cols, rows)
    arr = rasterize([(grown, 255)], out_shape=(rows, cols), transform=transform,
                    fill=0, dtype="uint8")
    inside = arr > 0
    edge = binary_dilation(inside, iterations=2) & ~binary_erosion(inside, iterations=2)
    r, c = np.nonzero(edge)
    if r.size:
        px, pz = width_m / cols, depth_m / rows
        xs, zs = (c + 0.5) * px, depth_m - (r + 0.5) * pz
        dist = shapely.distance(grown.boundary, shapely.points(xs, zs))
        signed = np.where(inside[r, c], -dist, dist) / min(px, pz)
        arr[r, c] = np.round(255.0 * np.clip(0.5 - signed, 0.0, 1.0)).astype(np.uint8)
    return arr


def write_paved_mask(paved, width_m: float, depth_m: float, output_dir: Path) -> dict:
    """Write ``paved_mask.png`` under ``output_dir``; what was written, for the
    import manifest (``file``, ``dimensions``, ``metres_per_pixel``, ``paved_m2``)."""
    arr = rasterise(paved, width_m, depth_m)
    path = Path(output_dir) / PAVED_MASK_FILE
    Image.fromarray(arr, "L").save(str(path), optimize=True)
    rows, cols = arr.shape
    info = {
        "file": PAVED_MASK_FILE,
        "dimensions": {"x": cols, "z": rows},
        "metres_per_pixel": {"x": width_m / cols, "z": depth_m / rows},
        "paved_m2": round(float(paved.area)) if paved is not None else 0,
    }
    logger.info(f"Wrote {PAVED_MASK_FILE}: {cols} x {rows}, {info['paved_m2']} m² paved")
    return info
