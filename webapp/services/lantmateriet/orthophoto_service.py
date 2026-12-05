"""
Lantmäteriet historical orthophotos (WMS) service — fallback only.

Serves as the secondary fallback for Swedish aerial imagery after the STAC Bild
service (api.lantmateriet.se/stac-bild/v1/, 2007–2025, 0.16 m/px). This WMS
endpoint is tried when STAC Bild is unavailable or returns no data, before
the system falls back further to Sentinel-2.

Dispatch order for Swedish maps:
  1. Lantmäteriet STAC Bild  (2007–2025, 0.16 m/px)   ← primary
  2. Lantmäteriet WMS        (2005 colour,  ~0.5 m)    ← this service
  3. Sentinel-2 Cloudless    (2021, 10 m)               ← global fallback

Important notes:
- The most recent COLOR layer is from 2005 (OI.Histortho_color_2005).
  This means imagery may look dated for areas that have changed since 2005.
- Resolution varies by year/layer but is generally better than Sentinel-2 (10 m).
- Protocol: WMS 1.1.1.
- Authentication: Basic auth (username/password).
- Available layers include: OI.Histortho_color_2005, OI.Histortho_bw_1960,
  OI.Histortho_bw_1975, etc.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

import httpx

# Imported as a module, with the attribute read at call time. A
# `from ... import LANTMATERIET_CONFIG` binds the object that existed when this
# module was first imported, so a reassignment of
# `config.lantmateriet.LANTMATERIET_CONFIG` - the only way the config is ever
# reloaded - would never be seen here. See config/lantmateriet.py.
from config import lantmateriet as lm_config
from services.lantmateriet.auth import get_authenticated_headers
# The same limit the end-of-run raster contract enforces on satellite_map.png,
# so an image this service accepts can never fail the contract for holes.
from services.raster_contract import SATELLITE_MAX_NODATA_FRACTION

logger = logging.getLogger(__name__)


def blank_fraction(image_bytes: bytes) -> float:
    """Fraction of an image's pixels that carry no imagery.

    A pixel is blank if it is fully transparent or pure black. Where the 2005
    colour layer has no coverage the WMS still answers 200 with an image/png —
    an RGBA image that is alpha 0 everywhere (the Jönköping map, 2026-12-05:
    65 KB for 4096x4096). Converted to RGB downstream that is solid black, so
    transparency has to count, not just black. Pure black is a nodata signal
    on its own: real orthophotos never reach (0, 0, 0) (see
    stac_orthophoto_service.MAX_NODATA_FRACTION).

    Bytes that do not decode as an image count as entirely blank.
    """
    import io

    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgba = np.asarray(img.convert("RGBA"))
    except Exception:  # noqa: BLE001 - anything undecodable is unusable
        return 1.0
    if rgba.size == 0:
        return 1.0
    blank = (rgba[..., 3] == 0) | np.all(rgba[..., :3] == 0, axis=2)
    return float(blank.mean())

# Retry configuration (matches satellite_service.py)
MAX_RETRIES = 3
RETRY_WAIT_S = 5.0
RETRYABLE_STATUS_CODES = (429, 502, 503, 504)


async def fetch_historical_orthophoto(
    bbox_wgs84: tuple[float, float, float, float],
    width: int,
    height: int,
    layer: str = "OI.Histortho_color_2005",
    year: Optional[str] = None,
) -> Optional[bytes]:
    """
    Fetch historical orthophoto from Lantmäteriet WMS.

    Drop-in replacement for fetch_sentinel2_cloudless() when used
    for Swedish maps. Returns PNG image bytes.

    Args:
        bbox_wgs84: (west, south, east, north) in WGS84
        width: Image width in pixels (max 4096)
        height: Image height in pixels (max 4096)
        layer: WMS layer name (default: "OI.Histortho_color_2005")
        year: Optional year filter for WMS TIME parameter

    Returns:
        PNG bytes or None on failure.
    """
    headers = get_authenticated_headers()
    if "Authorization" not in headers:
        logger.warning("No Lantmäteriet credentials — cannot fetch orthophoto")
        return None

    # Lantmäteriet WMS max dimension is 4096 pixels
    width = min(width, lm_config.LANTMATERIET_CONFIG.max_tile_size)
    height = min(height, lm_config.LANTMATERIET_CONFIG.max_tile_size)

    w, s, e, n = bbox_wgs84
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": layer,
        "STYLES": "",
        "SRS": "EPSG:4326",
        "BBOX": f"{w},{s},{e},{n}",
        "WIDTH": str(width),
        "HEIGHT": str(height),
        "FORMAT": "image/png",
    }

    if year:
        params["TIME"] = year  # WMS temporal parameter

    last_exception = None
    for attempt in range(MAX_RETRIES):
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.get(
                    lm_config.LANTMATERIET_CONFIG.orthophoto_wms,
                    params=params,
                    headers=headers,
                )

                if resp.status_code == 200:
                    content_type = resp.headers.get("content-type", "")
                    if "image" in content_type:
                        logger.info(
                            f"Received {len(resp.content)} bytes of Lantmäteriet "
                            f"orthophoto ({width}x{height} px)"
                        )
                        # A 200 with an image is not imagery: outside the
                        # layer's coverage the image is empty. Measure it, and
                        # return None so the caller falls through to
                        # Sentinel-2 instead of shipping a black texture.
                        # Decoding 4096² px is CPU-bound: keep it off the loop.
                        blank = await asyncio.to_thread(
                            blank_fraction, resp.content
                        )
                        if blank > SATELLITE_MAX_NODATA_FRACTION:
                            logger.warning(
                                f"Lantmäteriet orthophoto WMS ({layer}) image is "
                                f"{blank:.1%} blank (transparent or black; limit "
                                f"{SATELLITE_MAX_NODATA_FRACTION:.1%}) — the "
                                f"layer does not cover this area; not using it"
                            )
                            return None
                        return resp.content
                    else:
                        logger.error(
                            f"Unexpected content type from orthophoto WMS: {content_type}"
                        )
                        # Check if it's an XML error
                        if "xml" in content_type.lower():
                            logger.error(f"WMS error response: {resp.text[:500]}")
                        return None

                # Retryable status codes
                if resp.status_code in RETRYABLE_STATUS_CODES:
                    logger.warning(
                        f"Orthophoto WMS returned {resp.status_code} "
                        f"(attempt {attempt + 1}/{MAX_RETRIES})"
                    )
                    if attempt < MAX_RETRIES - 1:
                        wait_time = RETRY_WAIT_S * (2 ** attempt)
                        logger.info(f"Retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue

                # Non-retryable error
                resp.raise_for_status()

        except httpx.HTTPStatusError as exc:
            last_exception = exc
            if (
                exc.response.status_code in RETRYABLE_STATUS_CODES
                and attempt < MAX_RETRIES - 1
            ):
                wait_time = RETRY_WAIT_S * (2 ** attempt)
                logger.warning(
                    f"Orthophoto WMS error {exc.response.status_code}, "
                    f"retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
                continue
            logger.error(f"Orthophoto WMS HTTP error: {exc.response.status_code}")
            return None
        except Exception as exc:
            logger.error(f"Error fetching historical orthophoto: {exc}")
            return None

    if last_exception:
        logger.error(f"Orthophoto WMS failed after {MAX_RETRIES} retries")
    return None
