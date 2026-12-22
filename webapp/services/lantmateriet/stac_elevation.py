"""
Lantmäteriet STAC Höjd (elevation) service.

Fetches high-resolution elevation data (LiDAR-derived DTM) from the
Lantmäteriet STAC API. Returns GeoTIFF bytes compatible with
the existing elevation_service.py pipeline.

Architecture notes:
- The STAC catalog (api.lantmateriet.se) is OPEN — no auth needed for search.
- The asset downloads (dl1.lantmateriet.se) require HTTP Basic Auth, and each
  collection is a separate entitlement: no credentials gives 401, credentials
  without that product give 403.
- The catalog holds three collections. We read only dtm-cog (Markhöjdmodell,
  bare earth). dsm-cog (Ythöjdmodell) is a surface model with tree canopy and
  rooftops, wrong for a heightmap and a separate subscription; dsm-skoglig-copc
  is point clouds. An unfiltered search returns DSM first, so the filter is
  required: without it the first DSM tile 403s and aborts the whole fetch.
- dtm-cog tiles are 10 km × 10 km COGs, e.g. grid/mhm/67_5/m672_51.tif.
- Each item has a "data" asset (COG GeoTIFF), "metadata" (JSON), "thumbnail" (JPEG).

Reading the tiles (windowed COG range reads):
- A dtm-cog tile is a 10000x10000 float32 COG at 1 m (~190-270 MB), DEFLATE
  with predictor 3, 512 px blocks and internal overviews at x2..x32. A
  maximum-size 32.8 km map touches 16-25 of them.
- Each tile is opened through GDAL /vsicurl/ with Basic Auth, the same way
  stac_orthophoto_service.py reads STAC Bild, and only the blocks of its
  window that intersects the bbox are fetched, from the coarsest overview
  that is still at least as fine as the requested pixel size. The pipeline
  asks for 8192 px over 32.8 km (4 m), so the x4 overview serves it.
- Downloading whole tiles instead pulled 3.2 GB for a 32.8 km map; the
  windowed read pulls a few per cent of that (measured 2026-12-05, see the
  PR that introduced this).
- Each tile's window is written as a small local GeoTIFF and the merge reads
  those, so the merge never sees a remote file and never holds a tile whole.
- The windows are laid out as one VRT on their shared overview grid (integer
  offsets, no resampling) and warped once onto the output grid, which is the
  bbox at the requested size. Only the output array lives in memory. Merging
  the full union of the tiles instead peaked at 5.85 GB for a 6 km map on a
  four-tile corner (the container limit is 6 GB).
- rasterio.merge is not used: it snaps each tile's placement to a whole
  output pixel (up to 0.9 px off at every tile seam that falls mid-pixel,
  in every release up to v1.20.8), and in the Linux image it also truncates
  a fractional source window when source and output share a pixel size
  (v1.20.7's edge-tile shift). See _merge_tiles_to_geotiff.

Workflow:
1. Convert native CRS bbox to WGS84 (STAC spec requires WGS84 bbox)
2. Query the STAC search endpoint for dtm-cog items intersecting the bbox
3. Range-read each tile's window at the matching overview (parallel single
   attempt, then one serial retry sweep; a partial tile set is rejected)
4. Mosaic the windows and warp the mosaic onto the bbox at the requested size
5. Return the GeoTIFF bytes
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import random
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import httpx
import numpy as np

# Imported as a module, with the attribute read at call time. A
# `from ... import LANTMATERIET_CONFIG` binds the object that existed when this
# module was first imported, so a reassignment of
# `config.lantmateriet.LANTMATERIET_CONFIG` - the only way the config is ever
# reloaded - would never be seen here. See config/lantmateriet.py.
from config import lantmateriet as lm_config
from services.lantmateriet.auth import get_basic_auth_header
from services.utils.cpu_budget import cpu_budget

logger = logging.getLogger(__name__)


# Jittered pause before each serial retry of a tile that failed in the parallel
# phase, so retries do not stampede dl1.lantmateriet.se. Tests patch it to 0.
RETRY_BACKOFF_S = (1.0, 3.0)

# Tiles read at once in the parallel phase. Each read is a handful of range
# requests of a few MB, not a 260 MB download.
PARALLEL_TILE_READS = 4

# Wall-clock bound on one tile attempt. GDAL_HTTP_TIMEOUT bounds each range
# request, but a read is many requests; this turns anything that still stalls
# into an ordinary failed tile (retried once, then the set is rejected).
TILE_READ_TIMEOUT_S = 180.0

# GDAL's own retry of a single range request on 429/5xx, inside one attempt.
# dl1.lantmateriet.se drops connections mid-read now and then (see
# stac_orthophoto_service.py). Tests set it to 0 to count attempts exactly.
GDAL_HTTP_MAX_RETRY = 3

# Use an overview up to this much coarser than the requested pixel size. The
# requested size is bbox width / pixel cap, which lands a hair off the
# overviews' power-of-two sizes (a 32.8 km map asks for 4.0002 m, say); a
# strict "finer or equal" would then read the next finer level at 4x the bytes
# for detail the merge immediately resamples away.
OVERVIEW_TOLERANCE = 1.10

# How GDAL reports an HTTP status through rasterio ("HTTP response code: 403").
_AUTH_STATUS_RE = re.compile(r"HTTP response code: (401|403)\b")


class _TileAuthError(Exception):
    """dl1.lantmateriet.se refused the credentials (401) or the product (403)."""

    def __init__(self, status: int, href: str):
        super().__init__(f"HTTP {status} for {href}")
        self.status = status
        self.href = href


def _is_raster_asset(asset: Optional[dict]) -> bool:
    """
    True if a STAC 'data' asset is a raster GeoTIFF we can merge.

    The STAC Höjd catalog mixes raster grid products (grid1m, mhm — served as
    .tif under /grid1m/ and /grid/mhm/) with LiDAR point clouds (COPC LAS/LAZ —
    served as .copc.laz under /pointcloud/). The point clouds are not rasters:
    downloading them wastes hundreds of MB and they are then rejected by the
    TIFF magic-byte check. Filter them out up front (see issue #149).
    """
    if not asset:
        return False
    href = (asset.get("href") or "").lower()
    media = (asset.get("type") or "").lower()
    if href.endswith((".tif", ".tiff")):
        return True
    if "tiff" in media or "geotiff" in media:
        return True
    return False


def _get_download_headers() -> dict:
    """
    Get headers for downloading assets from dl1.lantmateriet.se.

    The download endpoint requires Basic Auth but expects binary data,
    so we set Accept to wildcard (not application/json).
    """
    headers = {
        "User-Agent": "ArmaReforgerMapGenerator/1.0",
        "Accept": "*/*",
    }
    auth = get_basic_auth_header()
    if auth:
        headers.update(auth)
    return headers


def _gdal_vsicurl_env() -> dict:
    """
    GDAL config for authenticated /vsicurl/ range reads of dl1.lantmateriet.se.

    Mirrors stac_orthophoto_service._gdal_vsicurl_env(). Set through
    rasterio.Env inside each worker thread, so it applies to that thread's
    reads only and never leaks into other GDAL users in the process.
    """
    cfg = lm_config.LANTMATERIET_CONFIG
    return {
        "GDAL_HTTP_AUTH": "BASIC",
        "GDAL_HTTP_USERPWD": f"{cfg.username}:{cfg.password}",
        "GDAL_HTTP_TIMEOUT": "60",
        "GDAL_HTTP_CONNECTTIMEOUT": "20",
        # Abort a transfer that trickles below 1 KB/s for 30 s instead of
        # waiting out the full timeout on every block.
        "GDAL_HTTP_LOW_SPEED_TIME": "30",
        "GDAL_HTTP_LOW_SPEED_LIMIT": "1024",
        "GDAL_HTTP_MAX_RETRY": str(GDAL_HTTP_MAX_RETRY),
        "GDAL_HTTP_RETRY_DELAY": "1",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        # Drop a file's cached state when its handle closes. Without it a
        # failed attempt's cached "does not exist" / partial blocks would be
        # served to the retry instead of asking the server again.
        "CPL_VSIL_CURL_NON_CACHED": "/vsicurl/",
    }


def _overview_level(ds, target_res: float | None) -> tuple[int, int]:
    """
    Pick the overview to read for a requested pixel size.

    Returns (overview_level, factor): level -1 / factor 1 is full resolution,
    level k is ds.overviews(1)[k]. The coarsest overview whose pixel is at most
    OVERVIEW_TOLERANCE times the requested size wins; nothing coarser, so the
    merge never upsamples data that a finer level had.
    """
    if not target_res:
        return -1, 1
    native = max(abs(ds.res[0]), abs(ds.res[1]))
    level, factor = -1, 1
    for k, f in enumerate(ds.overviews(1)):
        if native * f <= target_res * OVERVIEW_TOLERANCE:
            level, factor = k, f
    return level, factor


def _read_tile_window(
    href: str,
    bbox_native: tuple[float, float, float, float],
    crs: str,
    target_res: float | None,
    out_path: Path,
) -> Optional[Path]:
    """
    Range-read one tile's part of the bbox into a small local GeoTIFF.

    Blocking (GDAL network I/O): the caller runs it in a worker thread.
    Returns the written path, or None when the tile has no pixels in the bbox
    (the WGS84 search box is wider than the projected one, so neighbours that
    miss it come back too; that is a skip, not a failure). Raises
    _TileAuthError on 401/403 and lets any other error propagate as a failed
    attempt.

    The window is read at the chosen overview's own pixel grid, with no
    resampling: GDAL reads exactly those overview blocks, the piece's
    transform is exact, and nodata cannot be smeared into valid cells here.
    All resampling happens once, in the merge.
    """
    import rasterio
    import rasterio.warp
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window

    vsi = f"/vsicurl/{href}"
    with rasterio.Env(**_gdal_vsicurl_env()):
        try:
            with rasterio.open(vsi) as base:
                level, factor = _overview_level(base, target_res)
                tile_crs = base.crs
        except RasterioIOError as e:
            m = _AUTH_STATUS_RE.search(str(e))
            if m:
                raise _TileAuthError(int(m.group(1)), href) from e
            raise

        open_kw = {"overview_level": level} if level >= 0 else {}
        with rasterio.open(vsi, **open_kw) as ds:
            res_x, res_y = abs(ds.res[0]), abs(ds.res[1])
            left, bottom, right, top = rasterio.warp.transform_bounds(
                crs, tile_crs, *bbox_native, densify_pts=21
            )
            # Pad by three pixels at the coarser of the two sizes, so bilinear
            # (scaled up when the output is coarser than the overview) still
            # has real neighbours at the bbox edge.
            pad_x = 3 * max(res_x, target_res or 0.0)
            pad_y = 3 * max(res_y, target_res or 0.0)
            t = ds.transform
            col0 = math.floor((left - pad_x - t.c) / res_x)
            col1 = math.ceil((right + pad_x - t.c) / res_x)
            row0 = math.floor((t.f - (top + pad_y)) / res_y)
            row1 = math.ceil((t.f - (bottom - pad_y)) / res_y)
            col0, row0 = max(col0, 0), max(row0, 0)
            col1, row1 = min(col1, ds.width), min(row1, ds.height)
            if col1 <= col0 or row1 <= row0:
                return None

            win = Window(col0, row0, col1 - col0, row1 - row0)
            data = ds.read(window=win)
            profile = {
                "driver": "GTiff",
                "width": data.shape[2],
                "height": data.shape[1],
                "count": data.shape[0],
                "dtype": data.dtype,
                "crs": tile_crs,
                "transform": ds.window_transform(win),
                "nodata": ds.nodata,
            }

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data)
    logger.info(
        f"  Tile window OK: {href.rsplit('/', 1)[-1]} "
        f"{data.shape[2]}x{data.shape[1]} px at x{factor} ({res_x:g} m)"
    )
    return out_path


def _mosaic_vrt(pieces: list, work_dir: Path) -> str:
    """
    Lay the windowed pieces side by side as one VRT on their common pixel grid.

    Every piece of one fetch comes from the same overview level of 10 km
    tiles, so the pieces share a grid: tile corners sit a whole number of
    overview pixels apart (10000 / 313 px at x32 too). Each piece is placed
    at an integer pixel offset, with no resampling. A piece that does not
    sit on the grid (never seen; a tile of a different size or overview
    structure would do it) is warped onto it first, so it can never be
    copied off by a fraction of a pixel.

    Returns the VRT document. GDAL opens the XML text as a dataset.
    """
    import rasterio
    import rasterio.warp
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from xml.sax.saxutils import escape

    first = pieces[0]
    res_x, res_y = first.transform.a, -first.transform.e
    ox, oy = first.transform.c, first.transform.f

    def grid_offset(t):
        return (t.c - ox) / res_x, (oy - t.f) / res_y

    placed = []  # (path, col, row, width, height)
    for ds in pieces:
        t = ds.transform
        fc, fr = grid_offset(t)
        on_grid = (
            abs(t.a - res_x) <= 1e-9 * res_x
            and abs(-t.e - res_y) <= 1e-9 * res_y
            and abs(fc - round(fc)) < 1e-6
            and abs(fr - round(fr)) < 1e-6
        )
        if on_grid:
            placed.append((ds.name, round(fc), round(fr), ds.width, ds.height))
            continue
        # Warp the piece onto the grid, keeping only the cells whose bilinear
        # footprint lies wholly inside it (centre at least half a source pixel
        # in from its edge). An edge cell interpolated from fewer neighbours
        # would be biased and could overwrite a neighbour's good cell.
        left, bottom, right, top = ds.bounds
        hx, hy = abs(t.a) / 2, abs(t.e) / 2
        c0 = math.ceil((left + hx - ox) / res_x - 0.5)
        c1 = math.floor((right - hx - ox) / res_x - 0.5) + 1
        r0 = math.ceil((oy - (top - hy)) / res_y - 0.5)
        r1 = math.floor((oy - (bottom + hy)) / res_y - 0.5) + 1
        w, h = c1 - c0, r1 - r0
        if w <= 0 or h <= 0:
            continue
        dst_t = Affine(res_x, 0, ox + c0 * res_x, 0, -res_y, oy - r0 * res_y)
        out = np.full((ds.count, h, w), ds.nodata, dtype=ds.dtypes[0])
        rasterio.warp.reproject(
            ds.read(), out,
            src_transform=t, src_crs=ds.crs,
            dst_transform=dst_t, dst_crs=first.crs,
            resampling=Resampling.bilinear,
            src_nodata=ds.nodata, dst_nodata=ds.nodata,
        )
        path = work_dir / f"ongrid_{len(placed):03d}.tif"
        with rasterio.open(
            path, "w", driver="GTiff", width=w, height=h, count=ds.count,
            dtype=out.dtype, crs=first.crs, transform=dst_t, nodata=ds.nodata,
        ) as dst:
            dst.write(out)
        logger.warning(
            f"STAC Höjd piece {Path(ds.name).name} was off the mosaic grid "
            f"(offset {fc:.4f}, {fr:.4f} px); warped onto it"
        )
        placed.append((str(path), c0, r0, w, h))

    c_min = min(p[1] for p in placed)
    r_min = min(p[2] for p in placed)
    width = max(p[1] + p[3] for p in placed) - c_min
    height = max(p[2] + p[4] for p in placed) - r_min
    gt = (ox + c_min * res_x, res_x, 0.0, oy - r_min * res_y, 0.0, -res_y)
    nodata = first.nodata
    dtype = {"float32": "Float32", "float64": "Float64"}.get(first.dtypes[0], "Float32")

    bands = []
    for b in range(1, first.count + 1):
        sources = "".join(
            f"<ComplexSource><SourceFilename relativeToVRT=\"0\">{escape(str(Path(p).resolve()))}"
            f"</SourceFilename><SourceBand>{b}</SourceBand>"
            f"<SrcRect xOff=\"0\" yOff=\"0\" xSize=\"{w}\" ySize=\"{h}\"/>"
            f"<DstRect xOff=\"{c - c_min}\" yOff=\"{r - r_min}\" xSize=\"{w}\" ySize=\"{h}\"/>"
            + (f"<NODATA>{nodata!r}</NODATA>" if nodata is not None else "")
            + "</ComplexSource>"
            for p, c, r, w, h in placed
        )
        nd = f"<NoDataValue>{nodata!r}</NoDataValue>" if nodata is not None else ""
        bands.append(
            f"<VRTRasterBand dataType=\"{dtype}\" band=\"{b}\">{nd}{sources}</VRTRasterBand>"
        )
    return (
        f"<VRTDataset rasterXSize=\"{width}\" rasterYSize=\"{height}\">"
        f"<SRS>{escape(first.crs.to_wkt())}</SRS>"
        f"<GeoTransform>{', '.join(repr(float(v)) for v in gt)}</GeoTransform>"
        + "".join(bands)
        + "</VRTDataset>"
    )


def _merge_tiles_to_geotiff(
    tile_paths: list[Path],
    bbox_native: tuple[float, float, float, float],
    crs: str,
    target_width: int | None,
    target_height: int | None,
) -> tuple[bytes, int, int]:
    """
    Merge the tile windows over the bbox and return (GeoTIFF bytes, w, h).

    Synchronous and CPU/IO heavy: the caller runs it in a worker thread. On the
    event loop it froze the whole app for 18 s on a 16 km map (measured
    2026-12-05), so /status polling and every other request stalled with it.

    The pieces are laid out as one VRT on their own pixel grid (integer
    offsets, no resampling), and that mosaic is warped once onto the output
    grid, which is the bbox at the requested size. The warper places each
    output pixel by its coordinates, so a bbox origin a fraction of a pixel
    off the source grid is interpolated, never rounded, and bilinear runs
    across tile seams as if they were one raster.

    rasterio.merge is not used, for two placement errors measured with a
    planar ramp (tests/test_stac_elevation.py, TestPlanarRampRegistration):
    - It snaps each source's destination window to whole output pixels
      (floor(offset + 0.1)). Every tile whose seam falls mid-pixel lands up
      to 0.9 output pixel off, on every platform. Every release up to
      v1.20.8 had this: about 1 m on a 4 m map, depending on the bbox.
    - It reads each source through a fractional window. When that window and
      the output share a pixel size (the x4 overview under a 4 m map, or 1 m
      tiles under a 1 m map), GDAL in the Linux image (rasterio 1.5.2 /
      GDAL 3.12.2) truncates the offset; the Windows wheels interpolate it.
      v1.20.7 shipped that on its edge tiles and was reverted in v1.20.8.
    """
    import os

    import rasterio
    import rasterio.warp
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds

    x_min, y_min, x_max, y_max = bbox_native

    pieces = [rasterio.open(p) for p in tile_paths]
    try:
        # Lantmäteriet tiles are EPSG:5845 (SWEREF 99 TM + RH 2000): the
        # request CRS EPSG:3006 plus heights, horizontally an identity.
        src_crs = pieces[0].crs
        nodata_val = pieces[0].nodata
        count = pieces[0].count
        dtype = pieces[0].dtypes[0]
        if target_width and target_height:
            out_w, out_h = target_width, target_height
        else:
            out_w = max(1, round((x_max - x_min) / abs(pieces[0].res[0])))
            out_h = max(1, round((y_max - y_min) / abs(pieces[0].res[1])))
        with tempfile.TemporaryDirectory(prefix="stac_mosaic_") as work:
            vrt_doc = _mosaic_vrt(pieces, Path(work))
            for ds in pieces:
                ds.close()
            target_transform = from_bounds(x_min, y_min, x_max, y_max, out_w, out_h)
            # Pre-filled with nodata: the warper leaves pixels with no valid
            # source untouched (sea, outside coverage).
            fill_val = nodata_val if nodata_val is not None else 0
            merged = np.full((count, out_h, out_w), fill_val, dtype=dtype)
            with rasterio.open(vrt_doc) as mosaic:
                logger.info(
                    f"Mosaic of {len(tile_paths)} tile windows: "
                    f"{mosaic.width}x{mosaic.height} px at {mosaic.res[0]:g} m "
                    f"-> {out_w}x{out_h} px"
                )
                rasterio.warp.reproject(
                    rasterio.band(mosaic, list(range(1, count + 1))),
                    merged,
                    src_transform=mosaic.transform,
                    src_crs=src_crs,
                    dst_transform=target_transform,
                    dst_crs=crs,
                    resampling=Resampling.bilinear,
                    src_nodata=nodata_val,
                    dst_nodata=nodata_val,
                    num_threads=cpu_budget(),
                )
    finally:
        for ds in pieces:
            try:
                ds.close()
            except Exception:
                pass

    # Release memory from the large merge/reproject buffers.
    # Python's glibc allocator often holds freed memory as resident
    # (RSS) instead of returning it to the OS, which can cause OOM
    # kills when subsequent pipeline steps allocate large arrays.
    # gc.collect() releases Python objects, and malloc_trim() tells
    # glibc to return unused heap pages to the OS.
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass  # Not on glibc (e.g. musl/macOS) — skip

    # Write the output GeoTIFF. The profile is set here, not copied from a
    # piece: the pieces are uncompressed scratch files, and copying theirs
    # doubled the output (268 vs 140 MB at 8192 px). Nodata is kept so
    # downstream geotiff_to_array() can find and fill sea/void pixels.
    profile = {
        "driver": "GTiff",
        "width": out_w,
        "height": out_h,
        "count": count,
        "dtype": dtype,
        "crs": crs,
        "transform": target_transform,
        "nodata": nodata_val,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "predictor": 3 if np.dtype(dtype).kind == "f" else 2,
    }
    output = io.BytesIO()
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(merged)
    del merged

    merged_bytes = output.getvalue()
    return merged_bytes, out_w, out_h


async def fetch_stac_elevation(
    bbox_native: tuple[float, float, float, float],
    crs: str = "EPSG:3006",
    target_width: int | None = None,
    target_height: int | None = None,
    job=None,
) -> Optional[bytes]:
    """
    Fetch elevation data from Lantmäteriet STAC Höjd API.

    Args:
        bbox_native: (min_x, min_y, max_x, max_y) in the native CRS (EPSG:3006)
        crs: Native CRS string (default: EPSG:3006 — SWEREF99 TM)
        target_width: Desired raster width in pixels (or None for native)
        target_height: Desired raster height in pixels (or None for native)

    Returns:
        GeoTIFF bytes covering the bbox, or None on failure.
    """
    if not lm_config.LANTMATERIET_CONFIG.has_credentials():
        logger.error("Cannot fetch STAC elevation: no authentication credentials")
        return None

    download_headers = _get_download_headers()
    if "Authorization" not in download_headers:
        logger.error("Cannot fetch STAC elevation: auth header generation failed")
        return None

    search_url = f"{lm_config.LANTMATERIET_CONFIG.stac_hojd_endpoint}search"

    # STAC search: bbox must be WGS84 per STAC specification.
    # Convert from native CRS (EPSG:3006) to EPSG:4326.
    from pyproj import Transformer

    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    x_min, y_min, x_max, y_max = bbox_native
    lon_min, lat_min = transformer.transform(x_min, y_min)
    lon_max, lat_max = transformer.transform(x_max, y_max)
    bbox_wgs84 = [lon_min, lat_min, lon_max, lat_max]

    # STAC search — no auth needed for the catalog API
    search_headers = {
        "User-Agent": "ArmaReforgerMapGenerator/1.0",
        "Accept": "application/json",
    }

    collection = lm_config.LANTMATERIET_CONFIG.stac_hojd_collection
    query = {
        "bbox": bbox_wgs84,
        "limit": 100,
        # Markhöjdmodell only. See the module docstring: an unfiltered search
        # returns the DSM surface model first, which is the wrong product and,
        # for most accounts, a 403 that aborts the whole fetch.
        "collections": [collection],
    }

    # Create a temporary directory for tile files (cleaned up in finally block)
    tmp_dir = tempfile.mkdtemp(prefix="stac_elev_")

    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            # 1. Search for STAC items covering the bbox
            if job:
                job.add_log("Searching Lantmäteriet STAC API for elevation tiles...")
            logger.info(
                f"STAC Höjd: searching for elevation items "
                f"(bbox WGS84: [{lon_min:.4f}, {lat_min:.4f}, {lon_max:.4f}, {lat_max:.4f}])"
            )
            resp = await client.post(search_url, json=query, headers=search_headers)
            resp.raise_for_status()

            stac_result = resp.json()
            features = stac_result.get("features", [])

            if not features:
                logger.warning("No elevation data found in STAC Höjd search")
                return None

            logger.info(f"STAC Höjd returned {len(features)} item(s)")

            # Belt and braces: never let a surface-model tile into the merge,
            # even if the server ignores the collections filter. A DSM tile
            # merged with DTM puts forest canopy into the terrain.
            off_collection = [
                f for f in features if f.get("collection") != collection
            ]
            if off_collection:
                logger.warning(
                    f"STAC Höjd: dropping {len(off_collection)} item(s) outside "
                    f"'{collection}' (got: "
                    f"{sorted({str(f.get('collection')) for f in off_collection})})"
                )
                features = [
                    f for f in features if f.get("collection") == collection
                ]

            # Keep only items whose 'data' asset is a raster GeoTIFF. The catalog
            # also returns LiDAR point-cloud (.copc.laz) items for the same bbox;
            # those are not mergeable rasters and downloading them just wastes
            # bandwidth before the TIFF check rejects them (see issue #149).
            raster_features = [
                feat for feat in features
                if _is_raster_asset(feat.get("assets", {}).get("data"))
            ]
            skipped_nonraster = len(features) - len(raster_features)
            if skipped_nonraster:
                logger.info(
                    f"STAC Höjd: skipping {skipped_nonraster} non-raster "
                    f"(point-cloud) item(s), {len(raster_features)} raster tile(s) remain"
                )
            features = raster_features

            if not features:
                logger.warning("No raster elevation tiles found in STAC Höjd search")
                return None

            if job:
                job.add_log(
                    f"Found {len(features)} elevation tiles; reading only the "
                    f"part of each that covers the map"
                )

            # 2. Range-read each tile's window over /vsicurl/ into a small
            #    local GeoTIFF. Only the blocks that intersect the bbox are
            #    fetched, at the overview that matches the requested size.
            target_res: float | None = None
            if target_width and target_height:
                target_res = min(
                    (x_max - x_min) / target_width,
                    (y_max - y_min) / target_height,
                )

            tile_paths: list[Path] = []
            auth_error: Optional[_TileAuthError] = None
            _tiles_completed = 0  # Counter for activity log progress
            _total_tiles = len(features)
            sem = asyncio.Semaphore(PARALLEL_TILE_READS)

            # Sentinel for "tile has no pixels in the bbox": a skip, which
            # must never count as a missing tile.
            _SKIP = object()

            _attempt_seq = 0

            async def _read_tile(tile_idx: int, feat: dict):
                """One attempt at one tile: a Path, _SKIP, or an exception."""
                nonlocal _tiles_completed, _attempt_seq
                href = feat["assets"]["data"]["href"]
                tile_id = feat.get("id", f"tile_{tile_idx}")
                # Every attempt writes its own file. A timed-out attempt's
                # thread cannot be stopped and finishes later; with a shared
                # name it would truncate the retry's good copy, possibly while
                # the merge is reading it. Its own name means it can only ever
                # write a file nobody reads.
                _attempt_seq += 1
                out_path = (
                    Path(tmp_dir) / f"{tile_idx:03d}_{tile_id}_a{_attempt_seq}.tif"
                )
                logger.info(f"Reading STAC tile window: {tile_id} from {href}")
                path = await asyncio.wait_for(
                    asyncio.to_thread(
                        _read_tile_window,
                        href, bbox_native, crs, target_res, out_path,
                    ),
                    timeout=TILE_READ_TIMEOUT_S,
                )
                _tiles_completed += 1
                if job:
                    job.add_log(
                        f"Read elevation tile {_tiles_completed}/{_total_tiles}: {tile_id}"
                    )
                return _SKIP if path is None else path

            async def _bounded(tile_idx: int, feat: dict):
                nonlocal auth_error
                async with sem:
                    # A 401/403 on one tile will be the same on the rest:
                    # stop starting new reads.
                    if auth_error is not None:
                        return None
                    try:
                        return await _read_tile(tile_idx, feat)
                    except _TileAuthError as e:
                        auth_error = auth_error or e
                        raise

            def _log_auth(err: _TileAuthError) -> None:
                if err.status == 403:
                    logger.error(
                        f"STAC Höjd tile read returned HTTP 403 Forbidden "
                        f"for {err.href}. Your Lantmäteriet credentials are "
                        f"valid but not entitled to this product. Elevation "
                        f"needs 'Markhöjdmodell Nedladdning' "
                        f"(api.lantmateriet.se/stac-hojd/v1) under "
                        f"Behörigheter on https://geotorget.lantmateriet.se/"
                    )
                else:
                    logger.error(
                        f"STAC Höjd tile read returned HTTP 401 Unauthorized. "
                        f"Check LANTMATERIET_USERNAME and LANTMATERIET_PASSWORD in .env"
                    )

            # Parallel phase: one attempt per tile.
            results = await asyncio.gather(
                *(_bounded(i, f) for i, f in enumerate(features)),
                return_exceptions=True,
            )

            failed: list[int] = []
            for idx, r in enumerate(results):
                if isinstance(r, Path):
                    tile_paths.append(r)
                elif r is _SKIP:
                    continue
                elif isinstance(r, _TileAuthError):
                    auth_error = auth_error or r
                else:
                    if isinstance(r, BaseException):
                        logger.warning(
                            f"Tile read failed: {type(r).__name__}: "
                            f"{str(r).splitlines()[0][:200] if str(r) else ''}"
                        )
                    failed.append(idx)

            # 401/403 is an entitlement problem: no retry sweep, no fallback
            # mosaic from whatever got through.
            if auth_error is not None:
                _log_auth(auth_error)
                return None

            # One serial retry sweep for tiles that failed in the parallel
            # phase (dropped connection, stalled read, disk error). Serial
            # with jitter, so a struggling server is not hit with a burst.
            if failed:
                logger.info(
                    f"STAC Höjd: retrying {len(failed)} failed tile(s) serially"
                )
                still_failed: list[int] = []
                for idx in failed:
                    await asyncio.sleep(random.uniform(*RETRY_BACKOFF_S))
                    try:
                        r = await _read_tile(idx, features[idx])
                    except _TileAuthError as e:
                        _log_auth(e)
                        return None
                    except Exception as e:
                        logger.warning(
                            f"Tile retry failed: {type(e).__name__}: "
                            f"{str(e).splitlines()[0][:200] if str(e) else ''}"
                        )
                        r = None
                    if isinstance(r, Path):
                        tile_paths.append(r)
                    elif r is not _SKIP:
                        still_failed.append(idx)
                failed = still_failed

            # A partial tile set is a failure, not a smaller success. Each
            # dtm-cog tile is 10 km x 10 km, so one missing tile is a large
            # hole, and the heightmap step would nearest-neighbour fill it with
            # smeared edge values and report success. Count missing tiles
            # rather than nodata pixels: coastal tiles carry legitimate nodata
            # over the sea. Returning None lets the caller fall back to a
            # complete (coarser) source.
            if failed:
                missing = [features[i].get("id", f"tile_{i}") for i in failed]
                logger.error(
                    f"STAC Höjd: {len(failed)} of {len(features)} elevation "
                    f"tile(s) could not be read ({', '.join(missing)}). "
                    f"Rejecting the partial mosaic so the caller falls back."
                )
                if job:
                    job.add_log(
                        f"{len(failed)} of {len(features)} Lantmäteriet elevation "
                        f"tiles failed — falling back to another elevation source",
                        "warning",
                    )
                return None

            if not tile_paths:
                logger.warning("No STAC Höjd tile intersects the requested bbox")
                return None

            logger.info(f"Read {len(tile_paths)} tile window(s) to disk")
            if job:
                job.add_log(f"Read {len(tile_paths)} tile windows, merging...")

            # 3-5. Merge, reproject and encode in a worker thread: this is
            #      seconds of CPU and disk work that must not block the loop.
            if job:
                job.add_log(f"Merging and reprojecting elevation to {crs}...")
            merged_bytes, out_w, out_h = await asyncio.to_thread(
                _merge_tiles_to_geotiff,
                tile_paths, bbox_native, crs, target_width, target_height,
            )
            logger.info(
                f"STAC Höjd: merged {len(tile_paths)} tile(s) "
                f"into {out_w}x{out_h} px GeoTIFF ({len(merged_bytes)} bytes)"
            )
            if job:
                job.add_log(
                    f"Elevation data ready: {out_w}×{out_h} pixels ({len(merged_bytes) / 1024 / 1024:.1f} MB)",
                    "success"
                )
            return merged_bytes

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error fetching STAC elevation: {e.response.status_code}")
        if e.response.text:
            logger.error(f"Response: {e.response.text[:500]}")
        return None
    except Exception as e:
        logger.error(f"Error fetching STAC elevation: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None
    finally:
        # Always clean up temp directory and all tile files
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.debug(f"Cleaned up temp tile directory: {tmp_dir}")
        except Exception:
            pass
