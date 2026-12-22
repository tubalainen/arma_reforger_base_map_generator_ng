"""
Finnish orthophoto from the Maanmittauslaitos WMTS for the satellite map (#394, G4a).

Same contract as the Swedish STAC Bild reader: image bytes covering ``bbox_wgs84`` on a
WGS84 grid of ``width`` x ``height``, which the pipeline then warps to the terrain CRS.

House rules:
- Never raises; ``None`` when the orthophoto cannot be had, with ``outcome`` saying why:
  ``not_covered`` (no Finnish imagery here: the normal Sentinel-2 case, not a degradation)
  or ``failed`` (the service failed: the caller flags the run as degraded).
- 200 OK is not a tile: an answer counts only if it decodes to a 256 x 256 image.
- Flaky upstream: every tile once, in parallel; one serial retry sweep over the failures;
  a watchdog over both. A tile still missing after that fails the whole fetch: a map with
  holes punched by a flaky server is not passed off as the orthophoto.
- The API key goes in the query string and httpx puts the URL in its exceptions, and the
  service echoes the URL in its 404 body: only exception type names are ever logged.
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
from typing import Awaitable, Callable, Optional

import numpy as np

from config.mml import (
    MML_CONCURRENCY,
    MML_GAP_GROW_PX,
    MML_GAP_MIN_PX,
    MML_GAP_OPEN_PX,
    MML_LEVEL_RES_M,
    MML_MAX_TILES,
    MML_MIN_COVERAGE,
    MML_ORTHO_CRS,
    MML_ORTHO_TILE_URL,
    MML_TILE_ORIGIN,
    MML_TILE_PX,
    MML_TIMEOUT_S,
    MML_WATCHDOG_S,
    MML_WHITE_MIN,
)
from services.utils.cpu_budget import cpu_budget

logger = logging.getLogger(__name__)

FillSource = Callable[[tuple, int, int], Awaitable[Optional[bytes]]]


def projected_bounds(bbox_wgs84: tuple) -> tuple[float, float, float, float]:
    """The EPSG:3067 rectangle that holds the whole WGS84 box (edges densified)."""
    from rasterio.warp import transform_bounds

    return transform_bounds("EPSG:4326", MML_ORTHO_CRS, *bbox_wgs84, densify_pts=21)


def tile_range(bounds: tuple, level: int) -> tuple[int, int, int, int]:
    """``(col0, col1, row0, row1)``, inclusive, of the tiles covering ``bounds``."""
    span = MML_LEVEL_RES_M[level] * MML_TILE_PX
    x0, y0 = MML_TILE_ORIGIN
    minx, miny, maxx, maxy = bounds
    return (int(math.floor((minx - x0) / span)), int(math.floor((maxx - x0) / span)),
            int(math.floor((y0 - maxy) / span)), int(math.floor((y0 - miny) / span)))


def pick_level(bounds: tuple, width: int, height: int) -> int:
    """The coarsest level at least as sharp as the output, but never more tiles than
    ``MML_MAX_TILES`` (then coarser)."""
    minx, miny, maxx, maxy = bounds
    need = min((maxx - minx) / max(width, 1), (maxy - miny) / max(height, 1))
    levels = sorted(MML_LEVEL_RES_M)                      # coarse -> fine
    level = next((z for z in levels if MML_LEVEL_RES_M[z] <= need), levels[-1])
    while level > levels[0]:
        c0, c1, r0, r1 = tile_range(bounds, level)
        if (c1 - c0 + 1) * (r1 - r0 + 1) <= MML_MAX_TILES:
            break
        level -= 1
    return level


def decode_tile(data: bytes) -> Optional[np.ndarray]:
    """``(256, 256, 3)`` uint8, or ``None`` for a no-imagery tile. Raises ``ValueError``
    when the bytes are not a tile at all."""
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:  # noqa: BLE001 - re-raised as "not a tile"
        raise ValueError("not an image") from e
    if im.size != (MML_TILE_PX, MML_TILE_PX):
        raise ValueError(f"tile is {im.size}")
    if im.mode == "P":
        # Outside the imagery the service sends a palette PNG of one index.
        if np.array(im).max() == 0:
            return None
    a = np.asarray(im.convert("RGB"))
    if a.min() == 255:
        return None                                       # plain white: no imagery
    return a


async def _get_tile(client, key: str, level: int, row: int, col: int) -> Optional[np.ndarray]:
    r = await client.get(MML_ORTHO_TILE_URL.format(z=level, row=row, col=col),
                         params={"api-key": key})
    if r.status_code == 404:
        return None                                       # outside the tile matrix
    r.raise_for_status()
    return decode_tile(r.content)


async def _fetch_tiles(client, key: str, level: int, cells: list) -> dict:
    """``{(row, col): array | None}``. Raises if a tile fails twice."""
    sem = asyncio.Semaphore(MML_CONCURRENCY)

    async def one(cell):
        async with sem:
            return await _get_tile(client, key, level, *cell)

    first = await asyncio.gather(*(one(c) for c in cells), return_exceptions=True)
    got: dict = {}
    failed: list = []
    for cell, res in zip(cells, first):
        if isinstance(res, BaseException):
            failed.append(cell)
        else:
            got[cell] = res
    if failed:
        logger.info(f"MML orthophoto: {len(failed)} of {len(cells)} tile(s) failed, retrying")
    for cell in failed:
        try:
            got[cell] = await _get_tile(client, key, level, *cell)
        except Exception as e:  # noqa: BLE001 - logged by type only (the URL has the key)
            raise RuntimeError(f"tile failed twice ({type(e).__name__})") from None
    return got


def mosaic(tiles: dict, rng: tuple) -> tuple[np.ndarray, np.ndarray]:
    """``(rgb, valid)`` for the tile range ``rng``; ``valid`` is False under no-imagery tiles."""
    c0, c1, r0, r1 = rng
    h, w = (r1 - r0 + 1) * MML_TILE_PX, (c1 - c0 + 1) * MML_TILE_PX
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = np.zeros((h, w), dtype=bool)
    for (row, col), a in tiles.items():
        if a is None:
            continue
        y, x = (row - r0) * MML_TILE_PX, (col - c0) * MML_TILE_PX
        rgb[y:y + MML_TILE_PX, x:x + MML_TILE_PX] = a
        valid[y:y + MML_TILE_PX, x:x + MML_TILE_PX] = True
    return rgb, valid & ~white_gaps(rgb)


def white_gaps(rgb: np.ndarray) -> np.ndarray:
    """Pixels inside a tile that have no imagery: the service pads a tile at the edge of
    its coverage (the border, the coast of the data) with white. Near-white, so the JPEG
    fringe counts; opened, so a speck of glare is not a gap; then only a patch of at least
    ``MML_GAP_MIN_PX`` that reaches a tile edge, as the pad always does (a bright roof in
    Hämeenlinna was a 168 px white patch in the middle of a tile); then grown a little to
    eat the fringe that is left. The mosaic starts on a tile corner."""
    from scipy import ndimage

    white = (rgb >= MML_WHITE_MIN).all(axis=-1)
    if not white.any():
        return white
    # An opening by hand: the erosion treats outside the mosaic as white, so a pad that
    # runs to the edge is not eaten there; the dilations treat it as imagery, so the edge
    # of real imagery does not turn into a gap.
    core = ndimage.binary_erosion(white, iterations=MML_GAP_OPEN_PX, border_value=1)
    if not core.any():
        return core
    gaps = ndimage.binary_dilation(core, iterations=MML_GAP_OPEN_PX) & white
    lab, n = ndimage.label(gaps)
    if n == 0:
        return gaps
    h, w = gaps.shape
    edge = np.zeros_like(gaps)
    edge[np.arange(h) % MML_TILE_PX == 0, :] = True
    edge[np.arange(h) % MML_TILE_PX == MML_TILE_PX - 1, :] = True
    edge[:, np.arange(w) % MML_TILE_PX == 0] = True
    edge[:, np.arange(w) % MML_TILE_PX == MML_TILE_PX - 1] = True
    idx = np.arange(1, n + 1)
    size = ndimage.sum(gaps, lab, idx)
    on_edge = ndimage.maximum(edge, lab, idx)
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = (size >= MML_GAP_MIN_PX) & (on_edge > 0)
    gaps = keep[lab]
    return ndimage.binary_dilation(gaps, iterations=MML_GAP_GROW_PX) if gaps.any() else gaps


def warp_to_wgs84(rgb: np.ndarray, valid: np.ndarray, rng: tuple, level: int,
                  bbox_wgs84: tuple, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """The mosaic on the WGS84 output grid: ``(rgb (h, w, 3), valid (h, w))``."""
    from rasterio.crs import CRS
    from rasterio.transform import from_bounds, from_origin
    from rasterio.warp import Resampling, reproject

    c0, _c1, r0, _r1 = rng
    res = MML_LEVEL_RES_M[level]
    span = res * MML_TILE_PX
    src_t = from_origin(MML_TILE_ORIGIN[0] + c0 * span, MML_TILE_ORIGIN[1] - r0 * span, res, res)
    dst_t = from_bounds(*bbox_wgs84, width, height)
    src_crs, dst_crs = CRS.from_string(MML_ORTHO_CRS), CRS.from_epsg(4326)
    threads = cpu_budget()
    out = np.zeros((3, height, width), dtype=np.uint8)
    reproject(rgb.transpose(2, 0, 1), out, src_transform=src_t, src_crs=src_crs,
              dst_transform=dst_t, dst_crs=dst_crs, resampling=Resampling.lanczos,
              num_threads=threads)
    # 2 = imagery, 1 = a no-imagery tile, 0 = outside the mosaic. A plain 0/1 mask does
    # not survive: GDAL bumps a source 0 to 1 so that it is not read as nodata.
    ok = np.zeros((height, width), dtype=np.uint8)
    reproject(np.where(valid, 2, 1).astype(np.uint8), ok, src_transform=src_t,
              src_crs=src_crs, dst_transform=dst_t, dst_crs=dst_crs,
              resampling=Resampling.nearest, src_nodata=0, dst_nodata=0,
              num_threads=threads)
    return out.transpose(1, 2, 0), ok == 2


def _png(a: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    return buf.getvalue()


async def fetch_mml_orthophoto(
    bbox_wgs84: tuple,
    width: int,
    height: int,
    job=None,
    fill_source: Optional[FillSource] = None,
    outcome: Optional[dict] = None,
    client=None,
) -> Optional[bytes]:
    """PNG bytes of the Finnish orthophoto over ``bbox_wgs84`` at ``width`` x ``height``.

    Gaps (sea, the border) are filled from ``fill_source`` when given. Never raises.
    """
    outcome = outcome if outcome is not None else {}
    key = os.environ.get("NLS_FINLAND_API_KEY", "")
    if not key:
        outcome["no_credentials"] = True
        return None
    try:
        bounds = projected_bounds(bbox_wgs84)
        level = pick_level(bounds, width, height)
        rng = tile_range(bounds, level)
        c0, c1, r0, r1 = rng
        cells = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
        if job is not None:
            job.add_log(f"Maanmittauslaitos orthophoto: {len(cells)} tile(s) at "
                        f"{MML_LEVEL_RES_M[level]:g} m/px...")

        async def run(c):
            return await _fetch_tiles(c, key, level, cells)

        if client is not None:
            tiles = await asyncio.wait_for(run(client), MML_WATCHDOG_S)
        else:
            import httpx

            async with httpx.AsyncClient(timeout=MML_TIMEOUT_S, follow_redirects=True) as c:
                tiles = await asyncio.wait_for(run(c), MML_WATCHDOG_S)

        rgb, valid = mosaic(tiles, rng)
        out, ok = await asyncio.to_thread(warp_to_wgs84, rgb, valid, rng, level,
                                          bbox_wgs84, width, height)
    except Exception as e:  # noqa: BLE001 - includes the watchdog; type only (key in URL)
        logger.warning(f"Maanmittauslaitos orthophoto failed ({type(e).__name__})")
        outcome["failed"] = True
        return None

    coverage = float(ok.mean()) if ok.size else 0.0
    outcome["coverage"] = coverage
    if coverage < MML_MIN_COVERAGE:
        outcome["not_covered"] = True
        return None
    if coverage < 1.0 and fill_source is not None:
        try:
            fill = await fill_source(bbox_wgs84, width, height)
        except Exception as e:  # noqa: BLE001 - the orthophoto still ships with its gaps
            logger.warning(f"Orthophoto gap fill failed ({type(e).__name__})")
            fill = None
        if fill:
            from PIL import Image

            base = np.asarray(Image.open(io.BytesIO(fill)).convert("RGB")
                              .resize((width, height), Image.LANCZOS))
            out = np.where(ok[..., None], out, base)
            outcome["filled"] = True
    return await asyncio.to_thread(_png, np.ascontiguousarray(out))
