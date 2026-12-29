"""
Copernicus DEM GLO-30 (COP30) direct fetch from AWS Open Data.

Worldwide 30 m elevation, no API key required. Identical pixel data to what
OpenTopography serves for `demtype=COP30`, but accessed directly from the
AWS Open Data bucket (`copernicus-dem-30m`) so there's no rate limit and no
`OPENTOPOGRAPHY_API_KEY` dependency.

Tiles are 1°×1° COGs anchored at their SW corner. URL pattern:

    https://copernicus-dem-30m.s3.amazonaws.com/
        Copernicus_DSM_COG_10_<lat>_00_<lon>_00_DEM/
        Copernicus_DSM_COG_10_<lat>_00_<lon>_00_DEM.tif

Where <lat> is `N00`–`N89` / `S01`–`S90` (zero-padded 2 digits) and
<lon> is `E000`–`E179` / `W001`–`W180` (zero-padded 3 digits).

Tiles over open ocean (no land in the cell) simply don't exist — a 404 is
expected and treated as "no data here" rather than an error.

25 cells of land over Armenia and Azerbaijan have no tile in the bucket either
(#884). They are named in ``config.elevation.COP30_TILES_NOT_ON_AWS`` and read
from OpenTopography's open copy of the same model. Such a cell is land: only a
tile counts as an answer there, and a map that needs one it could not read gets
no raster at all, never one with that cell at 0 m.

Only the part of such a tile that the map needs is read, with range requests.
A whole tile from that bucket is 55 MB and took 45 s alone on the line, four to
seven minutes beside other work, and once ended in an HTTP 408 (measured
2026-12-29).
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
from typing import Optional

import httpx

from config.elevation import COP30_OPENTOPOGRAPHY_BASE, COP30_TILES_NOT_ON_AWS

logger = logging.getLogger(__name__)

COP30_AWS_BASE = "https://copernicus-dem-30m.s3.amazonaws.com"
TILE_REQUEST_TIMEOUT = 60.0
MAX_CONCURRENT_DOWNLOADS = 8
# One range read of a tile the AWS bucket lacks: open, read and all.
WINDOW_READ_TIMEOUT = 90.0
# Cells kept round the map's part of such a tile, for the merge's resampling.
WINDOW_PAD_CELLS = 2


class Cop30NoAnswer(Exception):
    """A tile the area needs could not be read, so nothing is known there."""


def _tile_id(lat_int: int, lon_int: int) -> str:
    """Return the COP30 tile basename for the 1°×1° cell anchored at (lat_int, lon_int)."""
    lat_str = f"N{lat_int:02d}" if lat_int >= 0 else f"S{abs(lat_int):02d}"
    lon_str = f"E{lon_int:03d}" if lon_int >= 0 else f"W{abs(lon_int):03d}"
    return f"Copernicus_DSM_COG_10_{lat_str}_00_{lon_str}_00_DEM"


def _tile_url(lat_int: int, lon_int: int) -> str:
    tid = _tile_id(lat_int, lon_int)
    if (lat_int, lon_int) in COP30_TILES_NOT_ON_AWS:
        # The original tile name, without the "COG" of the AWS copy.
        return f"{COP30_OPENTOPOGRAPHY_BASE}/{tid.replace('_COG_', '_')}.tif"
    return f"{COP30_AWS_BASE}/{tid}/{tid}.tif"


def cop30_hosts(bbox: dict) -> str:
    """Who serves the tiles of this area, for the elevation source label.

    OpenTopography asks to be named beside the data it gives access to.
    """
    tiles = _tiles_intersecting_bbox(bbox)
    elsewhere = [t for t in tiles if t in COP30_TILES_NOT_ON_AWS]
    if not elsewhere:
        return "AWS Open Data"
    if len(elsewhere) == len(tiles):
        return "OpenTopography"
    return "AWS Open Data and OpenTopography"


def _tiles_intersecting_bbox(bbox: dict) -> list[tuple[int, int]]:
    """
    Return list of (lat_int, lon_int) tile origins that intersect the bbox.

    Each tile covers [lat, lat+1) × [lon, lon+1) so we floor the south/west
    edges and ceil the north/east edges.
    """
    lat_min = math.floor(bbox["south"])
    lat_max = math.ceil(bbox["north"])
    lon_min = math.floor(bbox["west"])
    lon_max = math.ceil(bbox["east"])

    # If the bbox edge sits exactly on a tile boundary, ceil() would add an
    # extra empty row/column — clamp it back.
    if lat_max == lat_min:
        lat_max += 1
    if lon_max == lon_min:
        lon_max += 1

    return [(lat, lon) for lat in range(lat_min, lat_max) for lon in range(lon_min, lon_max)]


def _gdal_env() -> dict:
    """GDAL settings for the range reads; as services/worldcover.py reads its bucket."""
    return {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_TIMEOUT": str(int(TILE_REQUEST_TIMEOUT)),
        "GDAL_HTTP_CONNECTTIMEOUT": "20",
        "GDAL_HTTP_LOW_SPEED_TIME": "30",
        "GDAL_HTTP_LOW_SPEED_LIMIT": "1024",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        # A failed attempt's "does not exist" must not be served to the retry.
        "CPL_VSIL_CURL_NON_CACHED": "/vsicurl/",
    }


def _open_path(lat_int: int, lon_int: int) -> str:
    """What GDAL opens for a tile that is read in part."""
    return "/vsicurl/" + _tile_url(lat_int, lon_int)


def _read_window(lat_int: int, lon_int: int, bbox: dict) -> bytes:
    """The part of a tile that the bbox needs, as a GeoTIFF on the tile's own grid.

    Whole cells of the tile, so the merge lays them where it would lay the
    whole tile. Raises when the tile cannot be read.
    """
    import rasterio
    from rasterio.windows import Window, from_bounds

    with rasterio.Env(**_gdal_env()):
        with rasterio.open(_open_path(lat_int, lon_int)) as ds:
            part = from_bounds(bbox["west"], bbox["south"], bbox["east"], bbox["north"],
                               ds.transform)
            col0 = max(0, math.floor(part.col_off) - WINDOW_PAD_CELLS)
            row0 = max(0, math.floor(part.row_off) - WINDOW_PAD_CELLS)
            col1 = min(ds.width, math.ceil(part.col_off + part.width) + WINDOW_PAD_CELLS)
            row1 = min(ds.height, math.ceil(part.row_off + part.height) + WINDOW_PAD_CELLS)
            if col1 <= col0 or row1 <= row0:
                raise ValueError("no part of the tile lies on the map")
            window = Window(col0, row0, col1 - col0, row1 - row0)
            cells = ds.read(window=window)
            profile = dict(
                driver="GTiff", width=window.width, height=window.height,
                count=ds.count, dtype=cells.dtype, crs=ds.crs,
                transform=ds.window_transform(window), nodata=ds.nodata,
                compress="deflate", tiled=True, blockxsize=512, blockysize=512,
            )
    with rasterio.MemoryFile() as mem:
        with mem.open(**profile) as out:
            out.write(cells)
        return mem.read()


async def _fetch_window(
    semaphore: asyncio.Semaphore,
    lat_int: int,
    lon_int: int,
    bbox: dict,
    no_answer: list[tuple[int, int]],
) -> Optional[bytes]:
    """The map's part of a tile the AWS bucket lacks, or None and ``no_answer``.

    The cell is land, so there is no "does not exist" here: whatever went
    wrong, nothing is known about it.
    """
    # GDAL's network state is freed in the thread that used it (#284).
    from services.lantmateriet.stac_orthophoto_service import _gdal_task

    async with semaphore:
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_gdal_task(_read_window), lat_int, lon_int, bbox),
                timeout=WINDOW_READ_TIMEOUT,
            )
        except Exception as e:  # noqa: BLE001 - every failure is "no answer"
            logger.warning(
                f"COP30 tile {lat_int},{lon_int} could not be read from "
                f"OpenTopography's copy: {type(e).__name__}: {e}"
            )
            no_answer.append((lat_int, lon_int))
            return None


async def _fetch_tile(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    lat_int: int,
    lon_int: int,
    no_answer: list[tuple[int, int]],
    bbox: dict,
) -> Optional[bytes]:
    """The tile, or None. A tile that exists or may exist but was not read is
    added to ``no_answer``; one that does not exist (404, open ocean) is not.
    A cell of ``COP30_TILES_NOT_ON_AWS`` is land and comes from the other
    bucket, as the part of it that ``bbox`` needs."""
    if (lat_int, lon_int) in COP30_TILES_NOT_ON_AWS:
        return await _fetch_window(semaphore, lat_int, lon_int, bbox, no_answer)
    url = _tile_url(lat_int, lon_int)
    async with semaphore:
        try:
            resp = await client.get(url, timeout=TILE_REQUEST_TIMEOUT)
        except httpx.HTTPError as e:
            logger.warning(f"COP30 tile request failed ({lat_int},{lon_int}): {e}")
            no_answer.append((lat_int, lon_int))
            return None

    if resp.status_code == 404:
        logger.debug(
            f"COP30 tile not present at {lat_int},{lon_int} "
            f"(open ocean cells have no tile)"
        )
        return None
    if resp.status_code != 200:
        logger.warning(
            f"COP30 tile {lat_int},{lon_int} returned HTTP {resp.status_code}"
        )
        no_answer.append((lat_int, lon_int))
        return None

    content = resp.content
    if len(content) < 4 or content[:4] not in (b"II*\x00", b"MM\x00*"):
        logger.warning(
            f"COP30 tile {lat_int},{lon_int} did not return valid TIFF "
            f"(first 8 bytes: {content[:8]!r})"
        )
        no_answer.append((lat_int, lon_int))
        return None

    return content


async def fetch_elevation_cop30_aws(
    bbox: dict,
    job=None,
    complete: bool = False,
) -> Optional[bytes]:
    """
    Fetch COP30 elevation directly from AWS Open Data.

    Args:
        bbox: dict with west, south, east, north in EPSG:4326
        job:  optional MapGenerationJob for progress logging
        complete: every tile must have answered. For a caller that reads
            "no data" as open ocean: None then only means that no tile
            exists here, and ``Cop30NoAnswer`` is raised for a tile that
            timed out or failed twice, or could not be merged. Without it a tile that
            failed is left out like an ocean tile, unless it is one of
            ``COP30_TILES_NOT_ON_AWS``: that cell is land, and None is returned.

    Returns:
        Merged GeoTIFF bytes cropped to the requested bbox, or None on failure
        (e.g. no land cells in the bbox, all tile requests failed, or a cell
        known to be land could not be read).
    """
    tiles = _tiles_intersecting_bbox(bbox)
    if not tiles:
        logger.error(f"COP30: no tiles intersect bbox {bbox}")
        return None

    n_tiles = len(tiles)
    hosts = cop30_hosts(bbox)
    logger.info(f"COP30 AWS: fetching {n_tiles} tile(s) for bbox {bbox} from {hosts}")
    if job:
        job.add_log(
            f"Downloading {n_tiles} Copernicus DEM tile(s) from {hosts}..."
        )

    no_answer: list[tuple[int, int]] = []
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)
    async with httpx.AsyncClient(follow_redirects=True) as client:
        tile_bytes = await asyncio.gather(
            *[_fetch_tile(client, semaphore, lat, lon, no_answer, bbox) for lat, lon in tiles]
        )

        # One more try, one at a time: the caller gives up a finer model when
        # a tile stays silent, and a map gets no raster when a tile known to
        # be land does.
        again = [t for t in no_answer if complete or t in COP30_TILES_NOT_ON_AWS]
        no_answer = [t for t in no_answer if t not in again]
        for lat, lon in again:
            tile_bytes[tiles.index((lat, lon))] = await _fetch_tile(
                client, semaphore, lat, lon, no_answer, bbox)

    if complete and no_answer:
        raise Cop30NoAnswer(f"no answer for COP30 tile(s) {sorted(no_answer)}")

    land_unread = sorted(t for t in no_answer if t in COP30_TILES_NOT_ON_AWS)
    if land_unread:
        # Left out, the cell would lie at 0 m beside its neighbours (#884).
        logger.error(
            f"COP30: no answer for tile(s) {land_unread}, which are land that "
            f"only OpenTopography's copy has: no raster for this area"
        )
        if job:
            job.add_log(
                f"{len(land_unread)} Copernicus DEM tile(s) over land could not "
                f"be read from OpenTopography's open copy",
                "warning",
            )
        return None

    valid = [(t, b) for t, b in zip(tiles, tile_bytes) if b is not None]
    if not valid and complete:
        logger.info(f"COP30 AWS: none of the {n_tiles} tile(s) exists: open ocean")
        return None
    if not valid:
        logger.error(
            f"COP30 AWS: all {n_tiles} tile fetches failed (or area is "
            f"entirely open ocean with no tiles)"
        )
        return None

    if len(valid) < n_tiles:
        logger.info(
            f"COP30 AWS: {len(valid)}/{n_tiles} tile(s) returned data — "
            f"the rest are likely ocean cells without tiles"
        )

    merged = _merge_and_crop(valid, bbox)
    if complete and merged is None:
        raise Cop30NoAnswer("the COP30 tiles could not be merged")
    return merged


def _merge_and_crop(valid_tiles: list[tuple[tuple[int, int], bytes]], bbox: dict) -> Optional[bytes]:
    """Merge tile bytes via rasterio and crop to bbox; return GeoTIFF bytes."""
    import rasterio
    from rasterio.merge import merge as rasterio_merge

    memfiles: list = []
    datasets: list = []
    try:
        for _, tiff_bytes in valid_tiles:
            mf = rasterio.MemoryFile(tiff_bytes)
            ds = mf.open()
            memfiles.append(mf)
            datasets.append(ds)

        merged_arr, merged_transform = rasterio_merge(
            datasets,
            bounds=(bbox["west"], bbox["south"], bbox["east"], bbox["north"]),
        )

        profile = datasets[0].profile.copy()
        profile.update(
            driver="GTiff",
            width=merged_arr.shape[2],
            height=merged_arr.shape[1],
            transform=merged_transform,
            count=merged_arr.shape[0],
        )

        out = io.BytesIO()
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(merged_arr)
        result = out.getvalue()

        logger.info(
            f"COP30 AWS: merged {len(valid_tiles)} tile(s) into "
            f"{merged_arr.shape[2]}×{merged_arr.shape[1]} px GeoTIFF "
            f"({len(result)} bytes)"
        )
        return result
    except Exception as e:
        logger.error(f"COP30 AWS: failed to merge tiles: {e}")
        return None
    finally:
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass
        for mf in memfiles:
            try:
                mf.close()
            except Exception:
                pass
