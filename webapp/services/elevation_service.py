"""
Elevation data acquisition service.

Fetches DEM data from country-specific WCS services (1.0, 1.1, 2.0)
with OpenTopography global fallback (COP30, SRTM, ALOS).

Includes automatic area chunking for APIs with maximum SUBSET size limits
(e.g. Finland NLS limits elevation requests to 10 000 × 10 000 m).
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
from typing import Optional

import httpx
import numpy as np

from config import (
    ELEVATION_CONFIGS,
    OPENTOPOGRAPHY_ENDPOINT,
    OPENTOPOGRAPHY_API_KEY,
)
from config.terrain import DEFAULT_GRID_CELL_SIZE
from services.elevation_border import fill_past_the_border, foreign_polygons
from services.elevation_coverage import clip_to_coverage, pad_to_bbox
from services.utils.geo import (
    bounds_in_crs, estimate_bbox_dimensions_m, fetch_box, grid_box, transform_bbox_to_crs,
)
from services.utils.cpu_budget import cpu_budget
from services.utils.redact import sanitize_url as _sanitize_url

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Retry configuration for WCS requests
# ---------------------------------------------------------------------------

# Retryable HTTP status codes: gateway errors and rate limiting
RETRYABLE_STATUS_CODES = (429, 502, 503, 504)
MAX_WCS_RETRIES = 3
WCS_RETRY_WAIT_S = 5.0


async def _wcs_request_with_retry(
    client: httpx.AsyncClient,
    endpoint: str,
    params: dict | list,
    max_retries: int = MAX_WCS_RETRIES,
    job=None,
) -> httpx.Response:
    """
    Execute a WCS request with retry logic for transient errors.

    Retries on 429, 502, 503, 504 status codes with exponential backoff
    before giving up, and once when the request timed out or was cut off.

    Args:
        client: httpx AsyncClient instance
        endpoint: WCS endpoint URL
        params: Request parameters (dict or list of tuples)
        max_retries: Maximum number of retry attempts

    Returns:
        httpx.Response on success

    Raises:
        httpx.HTTPStatusError: On non-retryable HTTP errors or after exhausting retries
    """
    last_exception = None
    retried = False

    for attempt in range(max_retries):
        try:
            resp = await client.get(endpoint, params=params)

            # Success - return immediately
            if resp.status_code == 200:
                return resp

            # Check if status code is retryable
            if resp.status_code in RETRYABLE_STATUS_CODES:
                logger.warning(
                    f"WCS request returned retryable status {resp.status_code} "
                    f"(attempt {attempt + 1}/{max_retries})"
                )

                # Don't wait after the last attempt
                if attempt < max_retries - 1:
                    wait_time = WCS_RETRY_WAIT_S * (2 ** attempt)  # Exponential backoff
                    logger.info(f"Retrying in {wait_time}s...")
                    if job:
                        job.add_log(
                            f"Elevation server returned {resp.status_code}, retrying in {wait_time:.0f}s ({attempt + 1}/{max_retries})...",
                            "warning"
                        )
                    await asyncio.sleep(wait_time)
                    continue

            # Non-retryable status code - raise immediately
            resp.raise_for_status()

        except httpx.HTTPStatusError as e:
            last_exception = e
            # If it's a retryable status code and we have retries left, continue
            if e.response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries - 1:
                wait_time = WCS_RETRY_WAIT_S * (2 ** attempt)
                logger.warning(
                    f"WCS request failed with status {e.response.status_code}, "
                    f"retrying in {wait_time}s (attempt {attempt + 1}/{max_retries})"
                )
                await asyncio.sleep(wait_time)
                continue
            # Otherwise, raise the exception
            raise
        except Exception as e:
            last_exception = e
            # One more try for a request that timed out or was cut off. Of 36
            # tiles from Poland's service 2 hung past the 120 s, small ones as
            # well as large, and one such tile costs the whole national model
            # (#836). Only one: a dead service must not hold the job up for long.
            if isinstance(e, httpx.TransportError) and not retried and attempt < max_retries - 1:
                retried = True
                logger.warning(f"WCS request failed ({type(e).__name__}), one more try")
                await asyncio.sleep(WCS_RETRY_WAIT_S)
                continue
            logger.error(
                f"WCS request failed with {type(e).__name__}: {_sanitize_url(str(e))}")
            raise

    # If we get here, all retries were exhausted
    if last_exception:
        raise last_exception

    # This shouldn't happen, but just in case
    raise httpx.HTTPStatusError(
        f"WCS request failed after {max_retries} retries",
        request=resp.request,
        response=resp,
    )


# ---------------------------------------------------------------------------
# WCS fetch functions (version-specific)
# ---------------------------------------------------------------------------

def _parse_wcs_xml_error(xml_bytes: bytes) -> str:
    """
    Parse WCS XML exception/error response to extract error message.

    WCS services return errors in XML format (ServiceExceptionReport or ExceptionReport).
    This function attempts to extract the human-readable error message.
    """
    try:
        import xml.etree.ElementTree as ET
        xml_str = xml_bytes.decode('utf-8', errors='replace')
        root = ET.fromstring(xml_str)

        # Try common WCS error message paths
        # WCS 1.0.0 uses ServiceExceptionReport/ServiceException
        # WCS 1.1.1+ uses ExceptionReport/Exception/ExceptionText
        error_texts = []

        # Look for any text content in exception elements
        for tag in ['ServiceException', 'ExceptionText', 'Exception']:
            for elem in root.iter():
                if tag in elem.tag:
                    if elem.text and elem.text.strip():
                        error_texts.append(elem.text.strip())

        if error_texts:
            return " | ".join(error_texts)

        # Fallback: return first 500 chars of XML
        return xml_str[:500]

    except Exception as e:
        # If XML parsing fails, return the first part of the raw response
        try:
            return xml_bytes.decode('utf-8', errors='replace')[:500]
        except:
            return f"Unable to parse error response (parsing error: {e})"


async def fetch_elevation_wcs_1_0(
    endpoint: str,
    coverage_id: str,
    bbox: tuple[float, float, float, float],
    crs: str,
    width: int,
    height: int,
    auth_params: dict | None = None,
    format: str = "image/tiff",
) -> bytes:
    """Fetch elevation via WCS 1.0.0 (e.g. Norway Kartverket, Denmark Datafordeleren)."""
    params = {
        "SERVICE": "WCS",
        "VERSION": "1.0.0",
        "REQUEST": "GetCoverage",
        "COVERAGE": coverage_id,
        "CRS": crs,
        "BBOX": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "FORMAT": format,
    }
    if auth_params:
        params.update(auth_params)

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await _wcs_request_with_retry(client, endpoint, params)

        # Check if the response is valid TIFF data
        content = resp.content
        content_type = resp.headers.get("content-type", "").lower()

        # Check for error responses (XML, plain text, HTML, etc.)
        if content.startswith(b"<?xml") or content.startswith(b"<"):
            error_msg = _parse_wcs_xml_error(content)
            logger.error(f"WCS 1.0.0 returned XML error: {error_msg}")
            raise ValueError(f"WCS service returned an error: {error_msg}")

        # Check for plain text errors
        if "text/plain" in content_type or content_type.startswith("text/"):
            error_text = content.decode('utf-8', errors='replace')[:500]
            logger.error(f"WCS 1.0.0 returned text error: {error_text}")
            raise ValueError(f"WCS service returned an error: {error_text}")

        # Validate TIFF magic bytes
        if len(content) < 4 or content[:4] not in (b"II*\x00", b"MM\x00*"):
            logger.error(f"WCS 1.0.0 returned invalid TIFF data. First 100 bytes: {content[:100]}")
            logger.error(f"Content-Type: {content_type}")
            raise ValueError(f"WCS service did not return valid TIFF data (Content-Type: {content_type})")

        return content


async def fetch_elevation_wcs_1_1(
    endpoint: str,
    coverage_id: str,
    bbox: tuple[float, float, float, float],
    crs: str,
    width: int,
    height: int,
    auth_params: dict | None = None,
) -> bytes:
    """Fetch elevation via WCS 1.1.1."""
    params = {
        "service": "WCS",
        "version": "1.1.1",
        "request": "GetCoverage",
        "COVERAGE": coverage_id,
        "FORMAT": "GTiff",
        "CRS": crs,
        "RESPONSE_CRS": crs,
        "BBOX": f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}",
        "WIDTH": str(width),
        "HEIGHT": str(height),
    }
    if auth_params:
        params.update(auth_params)

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await _wcs_request_with_retry(client, endpoint, params)

        # Check if the response is XML (error response)
        content = resp.content
        if content.startswith(b"<?xml") or content.startswith(b"<"):
            error_msg = _parse_wcs_xml_error(content)
            logger.error(f"WCS 1.1.1 returned XML error: {error_msg}")
            raise ValueError(f"WCS service returned an error: {error_msg}")

        # WCS 1.1.1 may return multipart MIME; extract TIFF if needed
        content_type = resp.headers.get("content-type", "")
        return _extract_tiff_from_wcs_response(content, content_type)


async def fetch_elevation_wcs_2_0(
    endpoint: str,
    coverage_id: str,
    bbox: tuple[float, float, float, float],
    crs: str,
    axis_labels: tuple[str, str] = ("E", "N"),
    width: int | None = None,
    height: int | None = None,
    auth_params: dict | None = None,
    supports_scalesize: bool = True,
) -> bytes:
    """Fetch elevation via WCS 2.0.1 (e.g. Finland NLS, Estonia Maa-amet)."""
    # Build base parameters
    params = [
        ("SERVICE", "WCS"),
        ("VERSION", "2.0.1"),
        ("REQUEST", "GetCoverage"),
        ("CoverageID", coverage_id),
        ("FORMAT", "image/tiff"),
    ]

    # Add authentication parameters if provided
    if auth_params:
        for key, value in auth_params.items():
            params.append((key, value))

    # Add SUBSET parameters (multiple parameters with same name)
    # WCS 2.0.1 SUBSET format: SUBSET=axisLabel(low,high)
    params.append(("SUBSET", f"{axis_labels[0]}({bbox[0]},{bbox[2]})"))
    params.append(("SUBSET", f"{axis_labels[1]}({bbox[1]},{bbox[3]})"))

    # Add SCALESIZE to limit output dimensions and prevent "Raster size out of range" errors
    # WCS 2.0.1 SCALESIZE format: SCALESIZE=axis1(size1),axis2(size2)
    # Note: SCALESIZE is optional in WCS 2.0.1 and not supported by all servers
    if supports_scalesize and width is not None and height is not None:
        params.append(("SCALESIZE", f"{axis_labels[0]}({width}),{axis_labels[1]}({height})"))

    async with httpx.AsyncClient(timeout=120.0) as client:
        # Use params list to properly handle multiple SUBSET parameters
        resp = await _wcs_request_with_retry(client, endpoint, params)
        logger.debug(f"WCS 2.0.1 request URL: {_sanitize_url(str(resp.request.url))}")

        # Check if the response is XML (error response)
        content = resp.content
        if content.startswith(b"<?xml") or content.startswith(b"<"):
            error_msg = _parse_wcs_xml_error(content)
            logger.error(f"WCS 2.0.1 returned XML error: {error_msg}")
            raise ValueError(f"WCS service returned an error: {error_msg}")

        return content


# ---------------------------------------------------------------------------
# Chunked fetch helpers (shared between WCS versions)
# ---------------------------------------------------------------------------

def _whole_metres(span: float, pixels: int | None) -> int:
    """A pixel's size when ``span`` is ``pixels`` of a whole number of metres, else 0."""
    cell = span / pixels if pixels else 0.0
    return round(cell) if abs(cell - round(cell)) < 1e-9 * span else 0


def _chunk_pixels(pixels: int, part: float, span: float) -> int:
    """The pixels of a chunk ``part`` metres wide."""
    cell = _whole_metres(span, pixels)
    return max(64, round(part / cell) if cell else int(pixels * part / span))


def _compute_chunks_1d(
    low: float, high: float, max_span: float, pixels: int | None = None,
) -> list[tuple[float, float]]:
    """Split a 1-D range [low, high] into chunks no wider than *max_span*.

    Where a pixel of the ``pixels`` asked for is a whole number of metres, the
    chunks end on pixels. The merge lays each tile on a whole pixel, so a tile
    that began inside one came out up to a pixel off (#836).
    """
    span = high - low
    cell = _whole_metres(span, pixels)
    if cell:
        n = math.ceil(pixels / int(max_span // cell))
        cuts = [low + cell * (pixels * i // n) for i in range(n)] + [high]
        return list(zip(cuts, cuts[1:]))
    n = math.ceil(span / max_span)
    step = span / n
    chunks = []
    for i in range(n):
        c_low = low + i * step
        c_high = low + (i + 1) * step
        # Clamp the last chunk to the exact boundary to avoid float drift
        if i == n - 1:
            c_high = high
        chunks.append((c_low, c_high))
    return chunks


# ---------------------------------------------------------------------------
# WCS 1.0.0 chunked fetch (for APIs with area/pixel limits)
# ---------------------------------------------------------------------------


def _merge_chunk_tiles(
    tile_bytes: list[bytes],
    bbox: tuple[float, float, float, float],
    crs: str,
    width: int | None,
    height: int | None,
    label: str,
    nil_value: float | None = None,
) -> bytes:
    """
    Merge downloaded chunk tiles into one GeoTIFF, resampled to the caller's
    width x height when the mosaic comes out a different size.

    Synchronous and GDAL-bound: the chunked fetchers call it with
    ``await asyncio.to_thread(...)``. It used to run inline on the event loop,
    which froze the whole server for the length of the merge: ``/status``,
    ``/api/health`` and every other job. When GDAL itself blocked, the freeze
    had no end (#283). In a worker thread a slow merge only delays the job
    that waits for it.

    This does NOT make a stuck GDAL call return. The job awaiting it still
    waits, and a thread cannot be cancelled; only the rest of the server is
    spared.

    ``nil_value`` is what the service writes, untagged, where it has no data
    (#775, #776). It is kept out of the resample, which would otherwise mix it
    into the ground beside it, and kept in the result.

    Every rasterio object is opened and closed here, inside the worker
    thread, so no dataset handle crosses threads. ``tile_bytes`` is emptied.
    """
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.merge import merge as rasterio_merge

    x_min, y_min, x_max, y_max = bbox
    tiles = []
    try:
        for data in tile_bytes:
            memfile = rasterio.MemoryFile(data)
            try:
                ds = memfile.open()
            except Exception:
                memfile.close()
                raise
            tiles.append((memfile, ds))

        datasets = [ds for _, ds in tiles]
        merged_array, merged_transform = rasterio_merge(datasets, nodata=nil_value)

        # If the caller requested a specific output size, resample
        out_h, out_w = merged_array.shape[1], merged_array.shape[2]
        if width and height and (out_w != width or out_h != height):
            from rasterio.enums import Resampling
            # `import rasterio` does not load the warp submodule, and this
            # resample branch is the only place in this file that needs it.
            # Without this import the call below raises AttributeError on
            # the first chunked fetch in a fresh process — the national DEM
            # is lost and the job silently falls back to COP30 30 m (#278).
            # It only ever worked because some other module (the heightmap
            # warp, satellite, STAC Höjd) had already imported it, which is
            # what made the failure look intermittent.
            from rasterio.warp import reproject
            target_transform = from_bounds(
                x_min, y_min, x_max, y_max, width, height
            )
            resampled = np.empty((merged_array.shape[0], height, width), dtype=merged_array.dtype)
            reproject(
                merged_array, resampled,
                src_transform=merged_transform,
                src_crs=crs,
                dst_transform=target_transform,
                dst_crs=crs,
                src_nodata=nil_value,
                dst_nodata=nil_value,
                resampling=Resampling.bilinear,
                num_threads=cpu_budget(),
            )
            merged_array = resampled
            merged_transform = target_transform
            out_h, out_w = height, width

        # Write merged GeoTIFF to bytes
        profile = datasets[0].profile.copy()
        profile.update(
            width=out_w,
            height=out_h,
            transform=merged_transform,
            count=merged_array.shape[0],
        )
        # The tiles are in ``merged_array`` now. On a 32 km map they and the
        # raster below are over 1 GB each, in memory and not in files (#739),
        # so the two are not held at the same time (#836).
        n_tiles = len(tile_bytes)
        for memfile, ds in tiles:
            ds.close()
            memfile.close()
        del datasets
        tiles.clear()
        tile_bytes.clear()
        with rasterio.MemoryFile() as memfile:
            with memfile.open(**profile) as dst:
                dst.write(merged_array)
            merged_bytes = memfile.read()

        logger.info(
            f"Merged {n_tiles} {label} tile(s) into {out_w}x{out_h} px GeoTIFF "
            f"({len(merged_bytes)} bytes)"
        )
        return merged_bytes

    finally:
        for memfile, ds in tiles:
            try:
                ds.close()
                memfile.close()
            except Exception:
                pass


async def fetch_elevation_wcs_1_0_chunked(
    endpoint: str,
    coverage_id: str,
    bbox: tuple[float, float, float, float],
    crs: str,
    width: int | None = None,
    height: int | None = None,
    auth_params: dict | None = None,
    format: str = "image/tiff",
    max_area_m: int = 2000,
    resolution_m: float = 1.0,
    max_request_px: int = 3840,
    nil_value: float | None = None,
    job=None,
) -> bytes:
    """
    Fetch elevation via WCS 1.0.0 with automatic area chunking.

    WCS 1.0.0 uses explicit WIDTH/HEIGHT parameters, so each chunk requests
    a specific pixel count proportional to its geographic extent.  Tiles are
    fetched independently and merged via rasterio.

    Args:
        endpoint:       WCS endpoint URL
        coverage_id:    WCS COVERAGE name
        bbox:           (min_x, min_y, max_x, max_y) in the native CRS
        crs:            Native CRS string (e.g. EPSG:25833)
        width:          Desired total raster width (pixels)
        height:         Desired total raster height (pixels)
        auth_params:    Authentication query parameters
        format:         WCS FORMAT parameter (e.g. "GeoTIFF", "GTiff")
        max_area_m:     Maximum metres per axis before chunking
        resolution_m:   Native pixel resolution (for computing per-chunk px)
        max_request_px: Maximum pixel dimension per single request
        nil_value:      What the service writes where it has no data

    Returns:
        Merged GeoTIFF bytes
    """
    x_min, y_min, x_max, y_max = bbox
    x_span = x_max - x_min
    y_span = y_max - y_min

    # Do we actually need chunking?
    if x_span <= max_area_m and y_span <= max_area_m:
        # Small enough for a single request
        return await fetch_elevation_wcs_1_0(
            endpoint, coverage_id, bbox, crs,
            width or max_request_px, height or max_request_px,
            auth_params, format=format,
        )

    # Compute chunk grid
    x_chunks = _compute_chunks_1d(x_min, x_max, max_area_m, width)
    y_chunks = _compute_chunks_1d(y_min, y_max, max_area_m, height)
    n_tiles = len(x_chunks) * len(y_chunks)
    logger.info(
        f"WCS 1.0.0 area {x_span:.0f}x{y_span:.0f} m exceeds {max_area_m} m limit — "
        f"splitting into {len(x_chunks)}x{len(y_chunks)} = {n_tiles} tile(s)"
    )
    if job:
        job.add_log(f"Splitting elevation area into {len(x_chunks)}x{len(y_chunks)} = {n_tiles} tiles for download...")

    # Fetch each tile. Only the downloads run here; parsing and merging the
    # tiles is GDAL work and happens in a worker thread (#283).
    tile_bytes: list[bytes] = []
    tile_counter = 0
    for yi, (cy_lo, cy_hi) in enumerate(y_chunks):
        for xi, (cx_lo, cx_hi) in enumerate(x_chunks):
            # Throttle: small delay between chunk requests
            if tile_counter > 0:
                await asyncio.sleep(0.3)
            tile_counter += 1

            chunk_bbox = (cx_lo, cy_lo, cx_hi, cy_hi)

            # Per-chunk pixel dimensions — proportional to the caller's
            # desired output (see WCS 2.0.1 chunked fetcher for rationale).
            if width and height:
                chunk_w = _chunk_pixels(width, cx_hi - cx_lo, x_span)
                chunk_h = _chunk_pixels(height, cy_hi - cy_lo, y_span)
            else:
                chunk_w = min(max_request_px, max(64, int((cx_hi - cx_lo) / resolution_m)))
                chunk_h = min(max_request_px, max(64, int((cy_hi - cy_lo) / resolution_m)))
            # Still cap to server maximum
            chunk_w = min(chunk_w, max_request_px)
            chunk_h = min(chunk_h, max_request_px)

            logger.info(
                f"  Fetching tile [{yi},{xi}] "
                f"({cx_lo:.0f},{cy_lo:.0f})-({cx_hi:.0f},{cy_hi:.0f}) "
                f"-> {chunk_w}x{chunk_h} px"
            )
            if job:
                job.add_log(f"Downloading elevation tile {tile_counter}/{n_tiles}...")

            tile_bytes.append(await fetch_elevation_wcs_1_0(
                endpoint, coverage_id, chunk_bbox, crs,
                chunk_w, chunk_h,
                auth_params, format=format,
            ))

    if job:
        job.add_log(f"Merging {n_tiles} elevation tiles...")
    # Off the event loop: the merge and resample are GDAL calls that froze
    # the whole server while they ran, for good if GDAL blocked (#283).
    return await asyncio.to_thread(
        _merge_chunk_tiles, tile_bytes, bbox, crs, width, height, "WCS 1.0.0", nil_value,
    )


# ---------------------------------------------------------------------------
# WCS 2.0.1 chunked fetch (for APIs with area limits)
# ---------------------------------------------------------------------------

async def fetch_elevation_wcs_2_0_chunked(
    endpoint: str,
    coverage_id: str,
    bbox: tuple[float, float, float, float],
    crs: str,
    axis_labels: tuple[str, str] = ("E", "N"),
    width: int | None = None,
    height: int | None = None,
    auth_params: dict | None = None,
    supports_scalesize: bool = True,
    max_area_m: int = 10000,
    resolution_m: float = 2.0,
    max_request_px: int = 5000,
    nil_value: float | None = None,
    job=None,
) -> bytes:
    """
    Fetch elevation via WCS 2.0.1 with automatic area chunking.

    When the requested bounding box exceeds *max_area_m* on either axis the
    area is split into a grid of tiles, each tile is fetched independently,
    and the results are stitched into a single GeoTIFF in memory.

    Args:
        endpoint:         WCS endpoint URL
        coverage_id:      WCS CoverageID
        bbox:             (min_x, min_y, max_x, max_y) in the native CRS
        crs:              Native CRS string (e.g. EPSG:3067)
        axis_labels:      Axis label pair for SUBSET parameters
        width:            Desired total raster width (pixels)
        height:           Desired total raster height (pixels)
        auth_params:      Authentication query parameters
        supports_scalesize: Whether the server supports SCALESIZE
        max_area_m:       Maximum metres per SUBSET axis before chunking
        resolution_m:     Native pixel resolution (for computing per-chunk px)
        max_request_px:   Maximum pixel dimension per single request
        nil_value:        What the service writes where it has no data

    Returns:
        Merged GeoTIFF bytes
    """
    x_min, y_min, x_max, y_max = bbox
    x_span = x_max - x_min
    y_span = y_max - y_min

    # Do we actually need chunking?
    if x_span <= max_area_m and y_span <= max_area_m:
        # Small enough for a single request
        return await fetch_elevation_wcs_2_0(
            endpoint, coverage_id, bbox, crs,
            axis_labels=axis_labels, width=width, height=height,
            auth_params=auth_params, supports_scalesize=supports_scalesize,
        )

    # Compute chunk grid
    x_chunks = _compute_chunks_1d(x_min, x_max, max_area_m, width)
    y_chunks = _compute_chunks_1d(y_min, y_max, max_area_m, height)
    n_tiles = len(x_chunks) * len(y_chunks)
    logger.info(
        f"Area {x_span:.0f}×{y_span:.0f} m exceeds {max_area_m} m limit — "
        f"splitting into {len(x_chunks)}×{len(y_chunks)} = {n_tiles} tile(s)"
    )
    if job:
        job.add_log(f"Splitting elevation area into {len(x_chunks)}×{len(y_chunks)} = {n_tiles} tiles for download...")

    # Fetch each tile. Only the downloads run here; parsing and merging the
    # tiles is GDAL work and happens in a worker thread (#283).
    tile_bytes: list[bytes] = []
    tile_counter = 0
    for yi, (cy_lo, cy_hi) in enumerate(y_chunks):
        for xi, (cx_lo, cx_hi) in enumerate(x_chunks):
            # Throttle: small delay between chunk requests to avoid
            # overwhelming country elevation APIs.
            if tile_counter > 0:
                await asyncio.sleep(0.3)
            tile_counter += 1

            chunk_bbox = (cx_lo, cy_lo, cx_hi, cy_hi)

            # Per-chunk pixel dimensions — proportional to the caller's
            # desired output, NOT the native resolution.  Using native
            # resolution would request e.g. 4096×4096 px per tile for a
            # 5 km chunk at 1 m, producing ~67 MB GeoTIFFs × 9 tiles =
            # 600 MB of data to merge, when the final output is only
            # 2049×2049.  Instead, scale pixels proportionally to the
            # chunk's fraction of the total extent.
            if width and height:
                chunk_w = _chunk_pixels(width, cx_hi - cx_lo, x_span)
                chunk_h = _chunk_pixels(height, cy_hi - cy_lo, y_span)
            else:
                chunk_w = min(max_request_px, max(64, int((cx_hi - cx_lo) / resolution_m)))
                chunk_h = min(max_request_px, max(64, int((cy_hi - cy_lo) / resolution_m)))
            # Still cap to server maximum
            chunk_w = min(chunk_w, max_request_px)
            chunk_h = min(chunk_h, max_request_px)

            logger.info(
                f"  Fetching tile [{yi},{xi}] "
                f"E({cx_lo:.0f},{cx_hi:.0f}) N({cy_lo:.0f},{cy_hi:.0f}) "
                f"→ {chunk_w}×{chunk_h} px"
            )
            if job:
                job.add_log(f"Downloading elevation tile {tile_counter}/{n_tiles}...")

            tile_bytes.append(await fetch_elevation_wcs_2_0(
                endpoint, coverage_id, chunk_bbox, crs,
                axis_labels=axis_labels,
                width=chunk_w, height=chunk_h,
                auth_params=auth_params,
                supports_scalesize=supports_scalesize,
            ))

    if job:
        job.add_log(f"Merging {n_tiles} elevation tiles...")
    # Off the event loop: the merge and resample are GDAL calls that froze
    # the whole server while they ran, for good if GDAL blocked (#283).
    return await asyncio.to_thread(
        _merge_chunk_tiles, tile_bytes, bbox, crs, width, height, "WCS 2.0.1", nil_value,
    )


# ---------------------------------------------------------------------------
# OpenTopography global fallback
# ---------------------------------------------------------------------------

async def fetch_elevation_opentopography(
    bbox: dict,
    dem_type: str = "COP30",
    api_key: str | None = None,
) -> Optional[bytes]:
    """
    Fetch elevation data from OpenTopography Global DEM API.

    Supports: COP30 (Copernicus 30 m), SRTMGL1 (SRTM 30 m), AW3D30 (ALOS 30 m).

    Args:
        bbox: Dict with west, south, east, north in EPSG:4326
        dem_type: DEM dataset identifier
        api_key: OpenTopography API key

    Returns:
        GeoTIFF bytes or None on failure
    """
    if api_key is None:
        api_key = OPENTOPOGRAPHY_API_KEY

    if not api_key:
        logger.error(
            "OpenTopography API key not configured. "
            "Register for free at https://portal.opentopography.org/ "
            "and set OPENTOPOGRAPHY_API_KEY in your .env file"
        )
        return None

    params = {
        "demtype": dem_type,
        "south": bbox["south"],
        "north": bbox["north"],
        "west": bbox["west"],
        "east": bbox["east"],
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }

    logger.info(f"Fetching {dem_type} from OpenTopography: {bbox}")

    async with httpx.AsyncClient(timeout=120) as client:
        try:
            resp = await _wcs_request_with_retry(client, OPENTOPOGRAPHY_ENDPOINT, params)
            content_type = resp.headers.get("content-type", "")
            if "tiff" in content_type or "octet-stream" in content_type or len(resp.content) > 1000:
                logger.info(f"Received {len(resp.content)} bytes of elevation data")
                return resp.content
            else:
                # An error body may echo the request URL; mask before truncating
                # so a cut can't split a key away from its parameter name.
                body = _sanitize_url(resp.text)[:500]
                logger.error(f"OpenTopography returned non-TIFF response: {body}")
                return None
        except Exception as e:
            # str() of an HTTPStatusError carries the request URL, API_Key included.
            logger.error(f"OpenTopography request failed: {_sanitize_url(str(e))}")
            return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_tiff_from_wcs_response(data: bytes, content_type: str) -> bytes:
    """
    Extract GeoTIFF from WCS multipart response if needed.

    TIFF files start with magic bytes:
    - Little-endian: b'II*\x00' (0x49 0x49 0x2A 0x00)
    - Big-endian: b'MM\x00*' (0x4D 0x4D 0x00 0x2A)
    """
    # Check if data already starts with valid TIFF magic bytes
    if len(data) >= 4:
        if data[:4] in (b"II*\x00", b"MM\x00*"):
            logger.debug("Data already contains valid TIFF magic bytes")
            return data

    # Try to extract from multipart MIME response
    if "multipart" in content_type.lower():
        logger.debug(f"Parsing multipart response, content-type: {content_type}")
        boundary = None
        for part in content_type.split(";"):
            part = part.strip()
            if part.startswith("boundary="):
                boundary = part.split("=", 1)[1].strip('"').strip("'")
                break

        if boundary:
            logger.debug(f"Found boundary: {boundary}")
            # Split by boundary marker
            parts = data.split(f"--{boundary}".encode())
            logger.debug(f"Split into {len(parts)} parts")

            for i, part in enumerate(parts):
                # Look for TIFF data
                # Check for content-type header indicating TIFF
                if b"image/tiff" in part.lower() or b"application/tiff" in part.lower():
                    logger.debug(f"Found TIFF content-type in part {i}")
                    # Find the end of headers (double newline)
                    header_end = part.find(b"\r\n\r\n")
                    if header_end > 0:
                        tiff_data = part[header_end + 4:]
                        if len(tiff_data) >= 4 and tiff_data[:4] in (b"II*\x00", b"MM\x00*"):
                            logger.info(f"Successfully extracted TIFF data from multipart ({len(tiff_data)} bytes)")
                            return tiff_data
                    header_end = part.find(b"\n\n")
                    if header_end > 0:
                        tiff_data = part[header_end + 2:]
                        if len(tiff_data) >= 4 and tiff_data[:4] in (b"II*\x00", b"MM\x00*"):
                            logger.info(f"Successfully extracted TIFF data from multipart ({len(tiff_data)} bytes)")
                            return tiff_data

                # Also check if this part contains TIFF magic bytes directly
                tiff_le_pos = part.find(b"II*\x00")
                tiff_be_pos = part.find(b"MM\x00*")
                if tiff_le_pos >= 0:
                    logger.info(f"Found little-endian TIFF magic bytes at position {tiff_le_pos} in part {i}")
                    return part[tiff_le_pos:]
                if tiff_be_pos >= 0:
                    logger.info(f"Found big-endian TIFF magic bytes at position {tiff_be_pos} in part {i}")
                    return part[tiff_be_pos:]
        else:
            logger.warning("Multipart content-type but no boundary found")

    # If we get here, we couldn't extract TIFF data properly
    # Log the first 100 bytes to help debug
    logger.warning(f"Could not extract valid TIFF data. First 100 bytes: {data[:100]}")
    logger.warning(f"Content-Type: {content_type}")

    return data


def transform_bbox_to_country_crs(
    bbox_wgs84: tuple[float, float, float, float],
    target_crs: str,
) -> tuple[float, float, float, float]:
    """Transform a WGS84 bbox (west, south, east, north) to a target CRS."""
    return transform_bbox_to_crs(bbox_wgs84, target_crs)


# ---------------------------------------------------------------------------
# Country-specific elevation dispatcher
# ---------------------------------------------------------------------------

def missing_credential_env(config) -> Optional[str]:
    """The env var(s) a national source needs and does not have, or None.

    Mirrors the checks in fetch_elevation_for_country, which returns None in
    that case exactly as it does for a failed request. The two need different
    advice — "regenerate" cannot fix a missing key — so the caller asks.
    """
    if config.auth_type in ("token", "api_key"):
        if not os.environ.get(config.auth_env_var, ""):
            return config.auth_env_var
    elif config.auth_type == "basic":
        password_env = config.extra_params.get("password_env_var", "")
        password = os.environ.get(password_env, "") if password_env else ""
        if not os.environ.get(config.auth_env_var, "") or not password:
            return " / ".join(v for v in (config.auth_env_var, password_env) if v)
    return None


async def _fetch_wcs(
    country_code: str,
    config,
    bbox_native: tuple[float, float, float, float],
    target_width: int,
    target_height: int,
    auth_params: dict | None,
    nil_value: float | None = None,
    job=None,
) -> Optional[bytes]:
    """One area from a country's WCS, in tiles where the service limits a
    request. Raises on a failed request."""
    native_crs = config.native_crs
    if config.version == "1.0.0":
        # Use chunked fetch if the API has an area limit and the
        # request exceeds it on either axis
        if config.max_area_m > 0:
            x_span = bbox_native[2] - bbox_native[0]
            y_span = bbox_native[3] - bbox_native[1]
            if x_span > config.max_area_m or y_span > config.max_area_m:
                logger.info(
                    f"{config.name} area {x_span:.0f}x{y_span:.0f} m "
                    f"exceeds limit {config.max_area_m} m — using chunked fetch"
                )
                return await fetch_elevation_wcs_1_0_chunked(
                    config.endpoint, config.coverage_id,
                    bbox_native, native_crs,
                    width=target_width,
                    height=target_height,
                    auth_params=auth_params,
                    format=config.format,
                    max_area_m=config.max_area_m,
                    resolution_m=config.resolution_m,
                    max_request_px=config.max_request_size,
                    nil_value=nil_value,
                    job=job,
                )

        return await fetch_elevation_wcs_1_0(
            config.endpoint, config.coverage_id,
            bbox_native, native_crs,
            target_width, target_height,
            auth_params,
            format=config.format,
        )
    elif config.version == "1.1.1":
        return await fetch_elevation_wcs_1_1(
            config.endpoint, config.coverage_id,
            bbox_native, native_crs,
            target_width, target_height,
            auth_params,
        )
    elif config.version == "2.0.1":
        # Default axis labels for WCS 2.0.1
        axis_labels = ("E", "N")
        # Projected coordinate systems use X,Y axis labels
        # Estonia uses X,Y for EPSG:3301
        # Poland uses X,Y for EPSG:2180
        if country_code in ("EE", "PL"):
            axis_labels = ("X", "Y")

        # Use chunked fetch if the API has an area limit and the
        # request exceeds it on either axis
        if config.max_area_m > 0:
            x_span = bbox_native[2] - bbox_native[0]
            y_span = bbox_native[3] - bbox_native[1]
            if x_span > config.max_area_m or y_span > config.max_area_m:
                logger.info(
                    f"{config.name} area {x_span:.0f}×{y_span:.0f} m "
                    f"exceeds limit {config.max_area_m} m — using chunked fetch"
                )
                return await fetch_elevation_wcs_2_0_chunked(
                    config.endpoint, config.coverage_id,
                    bbox_native, native_crs,
                    axis_labels=axis_labels,
                    width=target_width,
                    height=target_height,
                    auth_params=auth_params,
                    supports_scalesize=config.supports_scalesize,
                    max_area_m=config.max_area_m,
                    resolution_m=config.resolution_m,
                    max_request_px=config.max_request_size,
                    nil_value=nil_value,
                    job=job,
                )

        return await fetch_elevation_wcs_2_0(
            config.endpoint, config.coverage_id,
            bbox_native, native_crs,
            axis_labels=axis_labels,
            width=target_width,
            height=target_height,
            auth_params=auth_params,
            supports_scalesize=config.supports_scalesize,
        )
    else:
        logger.warning(f"Unsupported WCS version {config.version} for {config.name}")
        return None


async def fetch_elevation_for_country(
    country_code: str,
    bbox_wgs84: tuple[float, float, float, float],
    target_width: int,
    target_height: int,
    job=None,
    bbox_native: tuple[float, float, float, float] | None = None,
) -> Optional[bytes]:
    """
    Fetch elevation GeoTIFF for a given country and bounding box.

    Dispatches to the correct WCS version based on the country's config.

    Args:
        country_code: ISO 3166-1 alpha-2 code
        bbox_wgs84: (west, south, east, north) in WGS84
        target_width: Desired raster width in pixels
        target_height: Desired raster height in pixels
        bbox_native: The box to fetch in the country's CRS. Default: the one
            around the whole of bbox_wgs84.

    Returns:
        GeoTIFF bytes, or None if unavailable.
    """
    config = ELEVATION_CONFIGS.get(country_code)
    if config is None:
        logger.warning(f"No elevation config for country {country_code}")
        return None

    native_crs = config.native_crs
    if bbox_native is None:
        bbox_native = transform_bbox_to_country_crs(bbox_wgs84, native_crs)

    # Build auth params
    auth_params: dict = {}
    if config.auth_type == "token":
        token = os.environ.get(config.auth_env_var, "")
        if token:
            auth_params[config.auth_param or "token"] = token
        else:
            logger.warning(f"No token configured for {config.name} ({config.auth_env_var})")
            return None
    elif config.auth_type == "api_key":
        api_key = os.environ.get(config.auth_env_var, "")
        if api_key:
            auth_params[config.auth_param or "api-key"] = api_key
        else:
            logger.warning(f"No API key configured for {config.name} ({config.auth_env_var})")
            return None
    elif config.auth_type == "basic":
        import base64
        username = os.environ.get(config.auth_env_var, "")
        password_env = config.extra_params.get("password_env_var", "")
        password = os.environ.get(password_env, "") if password_env else ""
        if not username or not password:
            logger.warning(
                f"No credentials configured for {config.name} "
                f"({config.auth_env_var} / {password_env})"
            )
            return None
        # Basic auth is passed as an HTTP header, not query params.
        # For STAC APIs, the auth is handled by the STAC fetcher directly.
        # For WCS APIs (if any used basic auth), we'd need to pass headers.
        credentials = f"{username}:{password}"
        encoded = base64.b64encode(credentials.encode()).decode()
        auth_params["_basic_auth_header"] = f"Basic {encoded}"

    try:
        # STAC-based APIs (e.g. Lantmäteriet STAC Höjd)
        if config.api_type == "stac":
            from services.lantmateriet.stac_elevation import fetch_stac_elevation

            logger.info(f"Fetching STAC elevation for {config.name}")
            data = await fetch_stac_elevation(
                bbox_native,
                crs=native_crs,
                target_width=target_width,
                target_height=target_height,
                job=job,
            )
            if data is None:
                return None
            # The open sea far from the shore is nodata too. Without another
            # country nearby that is all there is, and it stays as it was (#799).
            foreign = await asyncio.to_thread(
                foreign_polygons, country_code, bbox_native, native_crs)
            if not foreign:
                return data
            return await fill_past_the_border(
                data, country_code, bbox_native, native_crs, None, foreign, job,
                keep_unfilled=True)

        # WCS-based APIs. The part of the map past the model's coverage is not
        # asked for: the service answers it with an error, and one such tile
        # threw away the whole national model (#741).
        window = clip_to_coverage(
            bbox_native, target_width, target_height, config.coverage_extent)
        if window is None:
            logger.warning(f"The area lies outside the coverage of {config.name}")
            return None
        # A service that writes 0 m where it has no height writes it on the sea
        # too. Only near another country is a zero anything but the sea (#775),
        # or in a hole in the model itself where the service has those (#798).
        nil_value, foreign = config.nil_value, []
        if nil_value == 0.0:
            foreign = await asyncio.to_thread(
                foreign_polygons, country_code, bbox_native, native_crs)
            if not foreign and not config.nil_inland:
                nil_value = None

        data = await _fetch_wcs(
            country_code, config, window.bbox, window.width, window.height,
            auth_params or None, nil_value, job,
        )
        if data is None or (window.bbox == bbox_native and nil_value is None):
            return data
        if window.bbox != bbox_native:
            data = await asyncio.to_thread(
                pad_to_bbox, data, bbox_native, native_crs, target_width, target_height,
                nil_value)
        return await fill_past_the_border(
            data, country_code, bbox_native, native_crs, nil_value, foreign, job)

    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error fetching elevation from {config.name}: {e.response.status_code}")
        logger.error(f"Request URL: {_sanitize_url(str(e.request.url))}")
        if e.response.text:
            logger.error(f"Response body: {e.response.text[:500]}")
        return None
    except Exception as e:
        logger.error(f"Error fetching elevation from {config.name}: {_sanitize_url(str(e))}")
        return None


# ---------------------------------------------------------------------------
# Main elevation entry point (tries country WCS then OpenTopography)
# ---------------------------------------------------------------------------

async def fetch_elevation(
    bbox: dict,
    country_code: str,
    job = None,
    target_resolution_m: float = 30,
    max_pixels: int | None = None,
    terrain: tuple[tuple[float, float, float, float], str] | None = None,
) -> dict:
    """
    Main entry point: fetch elevation data using the best available source.

    Tries country-specific high-resolution source first, then falls back
    to Copernicus DEM 30 m via OpenTopography.

    Args:
        bbox: Dict with west, south, east, north in EPSG:4326
        country_code: ISO 2-letter country code
        job: Optional MapGenerationJob for logging
        target_resolution_m: Desired resolution (informational)
        max_pixels: Optional cap on output raster width/height. When set,
            the fetched elevation is limited to at most this many pixels per
            axis, avoiding huge intermediate arrays for small heightmaps.
        terrain: The terrain rectangle inside bbox and its CRS. A national
            source is asked for that instead of the box around bbox (#829).

    Returns:
        Dict with data (GeoTIFF bytes), source, resolution_m, crs.
    """
    result: dict = {
        "data": None,
        "source": None,
        "resolution_m": None,
        "crs": None,
        # True when the country's national model served the data. Lets the
        # orchestrator tell a national model that later fell back (degraded)
        # from a country that never had one (clean on 30 m).
        "national": False,
        # Set when a national model exists but did not serve this job:
        # {"source": <config name>, "missing_credential": <env var> | None}.
        "fallback_from": None,
    }

    # Convert bbox dict to tuple for country-specific fetcher
    bbox_tuple = (bbox["west"], bbox["south"], bbox["east"], bbox["north"])

    # Estimate pixel dimensions from bbox and resolution
    width_m, height_m = estimate_bbox_dimensions_m(bbox)

    config = ELEVATION_CONFIGS.get(country_code)
    if config:
        native_res = config.resolution_m
        max_size = config.max_request_size
        # Apply caller-supplied pixel cap (e.g. 2× heightmap size) to
        # avoid fetching far more pixels than needed and consuming huge
        # amounts of memory during the tile merge step.
        if max_pixels is not None:
            max_size = min(max_size, max_pixels)
        target_w = min(max_size, max(64, int(width_m / native_res)))
        target_h = min(max_size, max(64, int(height_m / native_res)))
        bbox_native = None
        if terrain is not None:
            bounds, crs = terrain
            if crs != config.native_crs:
                bounds = bounds_in_crs(bounds, crs, config.native_crs)
            bbox_native, target_w, target_h = fetch_box(
                bbox_tuple, bounds, config.native_crs, target_w, target_h, native_res)
            # max_request_size is a limit on one request, and an area too large
            # for one is fetched in tiles. The raster they are merged into was
            # held to it too: 5.8 m per pixel from a 1 m model on a 22 km map,
            # 8.6 m on a 32 km one. It is now as fine as the terrain (#836),
            # but for Poland (``fine_large_maps``).
            cell = max(float(DEFAULT_GRID_CELL_SIZE), native_res)
            cut_down = max(target_w, target_h) == config.max_request_size
            coarse = max((bbox_native[2] - bbox_native[0]) / target_w,
                         (bbox_native[3] - bbox_native[1]) / target_h) > 1.01 * cell
            in_tiles = config.max_area_m > 0 or config.api_type == "stac"
            if cut_down and coarse and in_tiles and config.fine_large_maps:
                on_grid = grid_box(bounds, cell)
                if max_pixels is None or max(on_grid[1:]) <= max_pixels:
                    bbox_native, target_w, target_h = on_grid
            width_m = bbox_native[2] - bbox_native[0]
            height_m = bbox_native[3] - bbox_native[1]

        logger.info(f"Attempting {config.name} ({native_res} m)...")
        if job:
            # Inform the user if chunking will be needed
            if config.max_area_m > 0 and (width_m > config.max_area_m or height_m > config.max_area_m):
                n_x = math.ceil(width_m / config.max_area_m)
                n_y = math.ceil(height_m / config.max_area_m)
                job.add_log(
                    f"Attempting {config.name} ({native_res}m) — area {width_m:.0f}×{height_m:.0f}m "
                    f"exceeds {config.max_area_m}m limit, will fetch in {n_x}×{n_y} tiles..."
                )
            else:
                job.add_log(f"Attempting to fetch elevation data from {config.name} ({native_res}m resolution)...")
            job.progress = 12
        data = await fetch_elevation_for_country(
            country_code, bbox_tuple, target_w, target_h, job=job, bbox_native=bbox_native)
        if data:
            result["data"] = data
            result["source"] = f"{config.name} ({native_res} m)"
            result["resolution_m"] = native_res
            result["crs"] = config.native_crs
            result["national"] = True
            if job:
                job.add_log(f"Successfully fetched elevation data from {config.name} ({len(data)} bytes)", "success")
                job.progress = 23
            return result
        else:
            result["fallback_from"] = {
                "source": config.name,
                "missing_credential": missing_credential_env(config),
            }
            if job:
                job.add_log(f"Failed to fetch from {config.name}, will try fallback source...", "warning")

    # Fallback 1: COP30 directly from AWS Open Data — same data as OpenTopography
    # serves, but no API key and no rate limit. Try this first; if it fails,
    # fall through to OpenTopography (different infrastructure, same dataset).
    from services.global_dem.cop30_aws import cop30_hosts, fetch_elevation_cop30_aws

    logger.info("Trying Copernicus DEM 30 m directly from AWS Open Data...")
    if job:
        job.add_log("Trying Copernicus DEM 30m directly from AWS Open Data (no API key)...")
        job.progress = 15
    data = await fetch_elevation_cop30_aws(bbox, job=job)
    if data:
        result["data"] = data
        # Named after who served it: OpenTopography asks for that (#884).
        result["source"] = f"Copernicus DEM GLO-30 ({cop30_hosts(bbox)})"
        result["resolution_m"] = 30
        result["crs"] = "EPSG:4326"
        if job:
            job.add_log(f"Successfully fetched elevation data from AWS COP30 ({len(data)} bytes)", "success")
            job.progress = 23
        return result

    # Fallback 2: OpenTopography Copernicus DEM 30 m (same data, different host)
    logger.info("AWS COP30 unavailable — trying OpenTopography COP30 fallback...")
    if job:
        job.add_log("AWS COP30 unavailable, falling back to OpenTopography COP30...", "warning")
    data = await fetch_elevation_opentopography(bbox, "COP30")
    if data:
        result["data"] = data
        result["source"] = "Copernicus DEM GLO-30 (OpenTopography)"
        result["resolution_m"] = 30
        result["crs"] = "EPSG:4326"
        if job:
            job.add_log(f"Successfully fetched elevation data from OpenTopography ({len(data)} bytes)", "success")
            job.progress = 23
        return result

    # SRTM fallback (only works below 60 deg N)
    if bbox["north"] < 60:
        logger.info("Trying SRTM 30 m as last resort...")
        data = await fetch_elevation_opentopography(bbox, "SRTMGL1")
        if data:
            result["data"] = data
            result["source"] = "SRTM GL1 30 m (OpenTopography)"
            result["resolution_m"] = 30
            result["crs"] = "EPSG:4326"
            return result

    # ALOS fallback
    logger.info("Trying ALOS World 3D 30 m...")
    data = await fetch_elevation_opentopography(bbox, "AW3D30")
    if data:
        result["data"] = data
        result["source"] = "ALOS World 3D 30 m (OpenTopography)"
        result["resolution_m"] = 30
        result["crs"] = "EPSG:4326"
        return result

    logger.error("All elevation sources failed!")
    return result


