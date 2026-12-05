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
- dtm-cog tiles are 10 km × 10 km COGs (~260 MB each), e.g. grid/mhm/67_5/m672_51.tif.
- Each item has a "data" asset (COG GeoTIFF), "metadata" (JSON), "thumbnail" (JPEG).

Memory management:
- A dtm-cog tile is 10000x10000 float32 at 1 m (~260 MB on the wire), and a
  maximum-size 32.8 km map touches up to 16-25 of them.
- Downloads stream straight to temporary files and are opened as disk-backed
  rasterio datasets, so no tile is ever held in RAM whole.
- The merge is bounded to the requested bbox and runs at the requested pixel
  size, so only the output grid lives in memory. Merging the full union of the
  tiles instead peaked at 5.85 GB for a 6 km map on a four-tile corner (the
  container limit is 6 GB); bounded, the same map peaks at 0.30 GB and a 16 km
  map at 0.99 GB (measured 2026-12-05).

Workflow:
1. Convert native CRS bbox to WGS84 (STAC spec requires WGS84 bbox)
2. Query the STAC search endpoint for items intersecting the bbox
3. Download COG GeoTIFF assets with Basic Auth (saved to temp files)
4. Merge tiles from disk and crop to requested bbox
5. Optionally resample to requested dimensions
6. Return merged GeoTIFF bytes
"""

from __future__ import annotations

import asyncio
import io
import logging
import random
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

logger = logging.getLogger(__name__)


# Jittered pause before each serial retry of a tile that failed in the parallel
# phase, so retries do not stampede dl1.lantmateriet.se. Tests patch it to 0.
RETRY_BACKOFF_S = (1.0, 3.0)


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


def _merge_tiles_to_geotiff(
    tile_paths: list[Path],
    bbox_native: tuple[float, float, float, float],
    crs: str,
    target_width: int | None,
    target_height: int | None,
) -> tuple[bytes, int, int]:
    """
    Merge downloaded tiles over the bbox and return (GeoTIFF bytes, w, h).

    Synchronous and CPU/IO heavy: the caller runs it in a worker thread. On the
    event loop it froze the whole app for 18 s on a 16 km map (measured
    2026-12-05), so /status polling and every other request stalled with it.
    """
    import rasterio
    import rasterio.warp
    from rasterio.merge import merge as rasterio_merge
    from rasterio.transform import from_bounds

    x_min, y_min, x_max, y_max = bbox_native

    # 3. Merge all tiles from disk-backed datasets
    #    Open datasets from files (disk-backed, not in-memory).
    datasets = [rasterio.open(p) for p in tile_paths]
    try:
        # Detect the source CRS from the first tile
        # (Lantmäteriet tiles use EPSG:5845 = SWEREF 99 TM + RH 2000)
        src_crs = str(datasets[0].crs)
        logger.info(f"Source tile CRS: {src_crs}")

        # Read nodata value from the tiles — needed for merge and
        # reproject to correctly handle sea/void pixels.
        nodata_val = datasets[0].nodata
        logger.info(f"Source tile nodata value: {nodata_val}")

        # Merge only the requested area, not the union of the tiles.
        # A dtm-cog tile is 10 km at 1 m, so the unbounded union of
        # four tiles is a 20000x20000 float32 array (1.6 GB) for a
        # 6 km map; measured peak was 5.85 GB against the container's
        # 6 GB limit. When the caller asks for a pixel size, merge at
        # that size too: the output is resampled to it anyway.
        # The bbox is moved into the tile CRS (EPSG:5845, which is
        # EPSG:3006 plus RH 2000 heights, so horizontally an identity)
        # and padded by two pixels so bilinear has data at the edges.
        from rasterio.enums import Resampling

        src_bounds = rasterio.warp.transform_bounds(
            crs, src_crs, x_min, y_min, x_max, y_max, densify_pts=21
        )
        merge_kwargs: dict = {"nodata": nodata_val}
        if target_width and target_height:
            res = (
                (x_max - x_min) / target_width,
                (y_max - y_min) / target_height,
            )
            merge_kwargs["res"] = res
            merge_kwargs["resampling"] = Resampling.bilinear
        else:
            res = datasets[0].res
        pad_x, pad_y = 2 * res[0], 2 * res[1]
        merge_kwargs["bounds"] = (
            src_bounds[0] - pad_x, src_bounds[1] - pad_y,
            src_bounds[2] + pad_x, src_bounds[3] + pad_y,
        )

        # rasterio_merge reads windows from the disk-backed datasets;
        # only the output array lives in memory. Pass nodata so gaps
        # fill as nodata instead of 0 (a valid sea-level elevation).
        merged_array, merged_transform = rasterio_merge(
            datasets, **merge_kwargs
        )
        profile = datasets[0].profile.copy()
        profile.update(
            width=merged_array.shape[2],
            height=merged_array.shape[1],
            transform=merged_transform,
            count=merged_array.shape[0],
        )

        logger.info(
            f"Merged {len(datasets)} tiles into "
            f"{merged_array.shape[2]}x{merged_array.shape[1]} px array"
        )
    finally:
        # Close all tile datasets — we have the merged array now
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass

    # 4. Reproject to target CRS (EPSG:3006) and crop to bbox
    # Native size: the bbox at the merge resolution (the merged array
    # itself carries a two-pixel pad on every side).
    out_w = max(1, round((x_max - x_min) / res[0]))
    out_h = max(1, round((y_max - y_min) / res[1]))
    needs_reproject = (
        (target_width and target_height) or
        (src_crs != crs and src_crs != f"EPSG:{crs.split(':')[1] if ':' in crs else crs}")
    )

    if target_width and target_height:
        out_w, out_h = target_width, target_height

    if needs_reproject:
        from rasterio.enums import Resampling

        target_transform = from_bounds(
            x_min, y_min, x_max, y_max, out_w, out_h
        )
        # Initialize with nodata value instead of np.empty() —
        # np.empty() leaves garbage in pixels that reproject
        # doesn't fill (sea areas, outside tile coverage).
        fill_val = nodata_val if nodata_val is not None else 0
        resampled = np.full(
            (merged_array.shape[0], out_h, out_w),
            fill_value=fill_val,
            dtype=merged_array.dtype,
        )
        import os
        rasterio.warp.reproject(
            merged_array,
            resampled,
            src_transform=merged_transform,
            src_crs=src_crs,
            dst_transform=target_transform,
            dst_crs=crs,
            resampling=Resampling.bilinear,
            src_nodata=nodata_val,
            dst_nodata=nodata_val,
            num_threads=os.cpu_count() or 2,
        )
        # Free the merged array before writing output
        del merged_array
        merged_array = resampled
        merged_transform = target_transform
        profile.update(crs=crs, nodata=nodata_val)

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

    # 5. Write merged GeoTIFF to bytes
    #    Ensure nodata is preserved so downstream geotiff_to_array()
    #    can identify and interpolate sea/void pixels.
    profile.update(
        width=out_w,
        height=out_h,
        transform=merged_transform,
        count=merged_array.shape[0],
        nodata=nodata_val,
    )
    output = io.BytesIO()
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(merged_array)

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
                job.add_log(f"Found {len(features)} elevation tiles to download")

            # 2. Download COG assets to temporary files on disk
            #    This avoids holding all tiles in memory simultaneously,
            #    which would cause OOM for large areas (16+ tiles × ~260 MB each).
            #    Downloads run concurrently (up to 4 at a time) for speed.
            import rasterio
            import rasterio.warp
            from rasterio.merge import merge as rasterio_merge
            from rasterio.transform import from_bounds

            tile_paths: list[Path] = []
            download_errors = 0
            _auth_abort = False  # Set True on 401/403 to stop all downloads
            _tiles_completed = 0  # Counter for activity log progress
            _total_tiles = len(features)

            # Semaphore limits concurrent downloads to avoid overwhelming
            # Lantmäteriet's download server while still being much faster
            # than sequential (4 concurrent vs 1 sequential).
            sem = asyncio.Semaphore(4)

            async def _download_tile(
                tile_idx: int,
                feat: dict,
            ) -> Optional[Path]:
                """Download a single STAC tile. Returns tile path or None."""
                nonlocal download_errors, _auth_abort

                if _auth_abort:
                    return None

                assets = feat.get("assets", {})
                data_asset = assets.get("data")
                if data_asset is None:
                    return None

                asset_url = data_asset["href"]
                asset_size = data_asset.get("file:size", "unknown")
                tile_id = feat.get("id", f"tile_{tile_idx}")

                async with sem:
                    if _auth_abort:
                        return None

                    # Small throttle per-connection to be polite
                    await asyncio.sleep(0.15)

                    logger.info(
                        f"Downloading STAC tile: {tile_id} "
                        f"({asset_size} bytes) from {asset_url}"
                    )

                    tile_path = Path(tmp_dir) / f"{tile_id}.tif"

                    # Stream straight to disk. A dtm-cog tile is ~260 MB, and
                    # holding .content for four concurrent downloads costs
                    # ~1 GB of RAM before the merge has even started.
                    async with client.stream(
                        "GET",
                        asset_url,
                        headers=download_headers,
                        follow_redirects=True,
                    ) as data_resp:
                        if data_resp.status_code != 200:
                            if data_resp.status_code == 403:
                                logger.error(
                                    f"STAC Höjd tile download returned HTTP 403 Forbidden "
                                    f"for {asset_url}. Your Lantmäteriet credentials are "
                                    f"valid but not entitled to this product. Elevation "
                                    f"needs 'Markhöjdmodell Nedladdning' "
                                    f"(api.lantmateriet.se/stac-hojd/v1) under "
                                    f"Behörigheter on https://geotorget.lantmateriet.se/"
                                )
                                _auth_abort = True
                                return None
                            elif data_resp.status_code == 401:
                                logger.error(
                                    f"STAC Höjd tile download returned HTTP 401 Unauthorized. "
                                    f"Check LANTMATERIET_USERNAME and LANTMATERIET_PASSWORD in .env"
                                )
                                _auth_abort = True
                                return None
                            logger.warning(
                                f"Failed to download tile {tile_id}: "
                                f"HTTP {data_resp.status_code}"
                            )
                            download_errors += 1
                            return None

                        n_bytes = 0
                        with open(tile_path, "wb") as fh:
                            async for chunk in data_resp.aiter_bytes(1 << 20):
                                fh.write(chunk)
                                n_bytes += len(chunk)

                    # Validate TIFF magic bytes
                    with open(tile_path, "rb") as fh:
                        head = fh.read(20)
                    if len(head) < 4 or head[:4] not in (b"II*\x00", b"MM\x00*"):
                        logger.warning(
                            f"STAC asset is not valid TIFF data "
                            f"(first 20 bytes: {head!r}), skipping"
                        )
                        tile_path.unlink(missing_ok=True)
                        download_errors += 1
                        return None

                    # Quick validation — open and close immediately
                    with rasterio.open(tile_path) as ds:
                        logger.info(
                            f"  Tile OK: {ds.width}x{ds.height} px, "
                            f"CRS={ds.crs}, {n_bytes} bytes"
                        )

                    # Update activity log with download progress
                    nonlocal _tiles_completed
                    _tiles_completed += 1
                    if job:
                        job.add_log(
                            f"Downloading elevation tile {_tiles_completed}/{_total_tiles}: {tile_id}"
                        )

                    return tile_path

            # Launch all tile downloads concurrently (semaphore limits to 4)
            tasks = [
                _download_tile(idx, feat)
                for idx, feat in enumerate(features)
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            failed: list[int] = []
            for idx, r in enumerate(results):
                if isinstance(r, Path):
                    tile_paths.append(r)
                    continue
                if isinstance(r, BaseException):
                    logger.warning(
                        f"Tile download raised exception: {type(r).__name__}: {r}"
                    )
                    download_errors += 1
                failed.append(idx)

            if _auth_abort:
                return None

            # One serial retry sweep for tiles that failed in the parallel
            # phase (dropped connection, truncated body, disk error). Serial
            # with jitter, so a struggling server is not hit with a burst.
            if failed:
                logger.info(
                    f"STAC Höjd: retrying {len(failed)} failed tile(s) serially"
                )
                still_failed: list[int] = []
                for idx in failed:
                    await asyncio.sleep(random.uniform(*RETRY_BACKOFF_S))
                    try:
                        r = await _download_tile(idx, features[idx])
                    except Exception as e:
                        logger.warning(
                            f"Tile retry raised exception: {type(e).__name__}: {e}"
                        )
                        r = None
                    if _auth_abort:
                        return None
                    if isinstance(r, Path):
                        tile_paths.append(r)
                    else:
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
                    f"tile(s) could not be downloaded ({', '.join(missing)}). "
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
                logger.warning("No usable assets found in STAC results")
                return None

            logger.info(
                f"Downloaded {len(tile_paths)} tiles to disk "
                f"({download_errors} failed)"
            )
            if job:
                job.add_log(f"Downloaded {len(tile_paths)} tiles, merging...")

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
