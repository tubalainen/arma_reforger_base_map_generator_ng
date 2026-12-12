"""
ESA WorldCover land cover in the gaps OSM leaves, outside the Nordics (#394, G5).

The map's window is read from the public COGs (one to four 3 x 3 degree tiles), small patches
are merged into their neighbours (``WORLDCOVER_MIN_PATCH_M2``), the classes are vectorised,
and every polygon OSM has (land use of any type, forest, water, wetland) is cut out: OSM wins
wherever it has data. What is left becomes features of the existing types
(``config.worldcover.WORLDCOVER_CLASSES``), added to the forests, land_use and water
collections, so the surface table and the tree planter treat them like OSM.

House rules:
- Never raises. A failure is a warning, a degraded run (``land_cover_worldcover_unavailable``)
  and ``None``; the map keeps what OSM has.
- 200 OK is not enough: a window whose values are not WorldCover legend codes is rejected.
- A tile that does not exist (404) is open ocean: no data, not a failure.
- Flaky upstream: all tiles once in parallel, then a serial retry sweep, under a watchdog.
- GDAL /vsicurl/ threads free their thread-local state before they exit (#284).
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

from config.worldcover import (
    WORLDCOVER_CLASSES,
    WORLDCOVER_EXCLUDED_COUNTRIES,
    WORLDCOVER_MAX_PX,
    WORLDCOVER_MIN_PATCH_M2,
    WORLDCOVER_RES_DEG,
    WORLDCOVER_SOURCE,
    WORLDCOVER_TILE_DEG,
    WORLDCOVER_TIMEOUT_S,
    WORLDCOVER_URL,
    WORLDCOVER_WATCHDOG_S,
)

logger = logging.getLogger(__name__)

_PX_PER_DEG = round(1.0 / WORLDCOVER_RES_DEG)  # 12000
_M_PER_DEG = 111_320.0


class TileMissing(Exception):
    """The tile does not exist: open ocean."""


def applies_to(primary_country: Optional[str]) -> bool:
    """Whether WorldCover fills in on a map of this country."""
    return bool(primary_country) and primary_country not in WORLDCOVER_EXCLUDED_COUNTRIES


def tile_name(lat0: int, lon0: int) -> str:
    """``N48E006`` for the tile whose south-west corner is (lat0, lon0)."""
    return (f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}"
            f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}")


def _floor3(v: float) -> int:
    return int(math.floor(v / WORLDCOVER_TILE_DEG) * WORLDCOVER_TILE_DEG)


def tiles_for_bbox(bbox: dict) -> list[tuple[str, int, int]]:
    """``(name, lat0, lon0)`` of every tile the bbox touches; negative coordinates floor down."""
    out = []
    lat = _floor3(bbox["south"])
    while lat < bbox["north"]:
        lon = _floor3(bbox["west"])
        while lon < bbox["east"]:
            out.append((tile_name(lat, lon), lat, lon))
            lon += WORLDCOVER_TILE_DEG
        lat += WORLDCOVER_TILE_DEG
    return out


def grid_for_bbox(bbox: dict) -> tuple[int, int, int, int]:
    """``(row0, col0, rows, cols)`` of the bbox on WorldCover's global pixel grid, whose
    origin is (90 N, 180 W). Every tile sits on this grid, so tiles mosaic without resampling."""
    col0 = int(math.floor((bbox["west"] + 180.0) * _PX_PER_DEG))
    col1 = int(math.ceil((bbox["east"] + 180.0) * _PX_PER_DEG))
    row0 = int(math.floor((90.0 - bbox["north"]) * _PX_PER_DEG))
    row1 = int(math.ceil((90.0 - bbox["south"]) * _PX_PER_DEG))
    return row0, col0, row1 - row0, col1 - col0


def check_codes(arr: np.ndarray) -> np.ndarray:
    """The window, if every value is a legend code or 0 (no data); else ValueError."""
    bad = set(np.unique(arr).tolist()) - set(WORLDCOVER_CLASSES) - {0}
    if bad:
        raise ValueError(f"not WorldCover legend codes: {sorted(bad)[:5]}")
    return arr


def _gdal_env() -> dict:
    return {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_TIMEOUT": str(WORLDCOVER_TIMEOUT_S),
        "GDAL_HTTP_CONNECTTIMEOUT": "20",
        "GDAL_HTTP_LOW_SPEED_TIME": "30",
        "GDAL_HTTP_LOW_SPEED_LIMIT": "1024",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    }


def _read_tile(tile: tuple[str, int, int], grid: tuple[int, int, int, int]):
    """``(row_off, col_off, array)``: this tile's part of the mosaic. TileMissing on 404."""
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio.windows import Window

    name, lat0, lon0 = tile
    row0, col0, rows, cols = grid
    t_row0 = int(round((90.0 - (lat0 + WORLDCOVER_TILE_DEG)) * _PX_PER_DEG))
    t_col0 = int(round((lon0 + 180.0) * _PX_PER_DEG))
    size = WORLDCOVER_TILE_DEG * _PX_PER_DEG
    r_a, r_b = max(row0, t_row0), min(row0 + rows, t_row0 + size)
    c_a, c_b = max(col0, t_col0), min(col0 + cols, t_col0 + size)
    if r_a >= r_b or c_a >= c_b:
        return 0, 0, np.zeros((0, 0), dtype=np.uint8)
    url = "/vsicurl/" + WORLDCOVER_URL.format(tile=name)
    try:
        with rasterio.Env(**_gdal_env()):
            with rasterio.open(url) as ds:
                arr = ds.read(1, window=Window(c_a - t_col0, r_a - t_row0, c_b - c_a, r_b - r_a))
    except RasterioIOError as e:
        text = str(e).lower()
        if "404" in text or "does not exist" in text or "no such file" in text:
            raise TileMissing(name) from None
        raise
    return r_a - row0, c_a - col0, check_codes(arr)


def read_mosaic(bbox: dict, reader=None) -> np.ndarray:
    """The bbox's WorldCover window as uint8 on the global grid (0 = no data, open ocean).

    All tiles once in parallel, then a serial retry sweep; raises if a tile still fails.
    ``reader`` replaces :func:`_read_tile` in tests.
    """
    from services.lantmateriet.stac_orthophoto_service import _gdal_task

    grid = grid_for_bbox(bbox)
    if grid[2] * grid[3] > WORLDCOVER_MAX_PX:
        raise ValueError(f"window too large ({grid[2]} x {grid[3]} px)")
    read = reader or _read_tile
    tiles = tiles_for_bbox(bbox)
    out = np.zeros((grid[2], grid[3]), dtype=np.uint8)

    def place(result) -> None:
        r, c, arr = result
        out[r:r + arr.shape[0], c:c + arr.shape[1]] = arr

    failed = []
    with ThreadPoolExecutor(max_workers=min(4, len(tiles)) or 1) as pool:
        futures = {t: pool.submit(_gdal_task(read), t, grid) for t in tiles}
        for t, fut in futures.items():
            try:
                place(fut.result())
            except TileMissing:
                logger.info(f"WorldCover tile {t[0]} does not exist: open ocean")
            except Exception as e:  # noqa: BLE001 - retried below
                logger.info(f"WorldCover tile {t[0]}: first attempt failed ({type(e).__name__})")
                failed.append(t)
    for t in failed:
        try:
            place(_gdal_task(read)(t, grid))
        except TileMissing:
            pass
    return out


def _px_area_m2(centre_lat: float) -> float:
    return (WORLDCOVER_RES_DEG * _M_PER_DEG) ** 2 * math.cos(math.radians(centre_lat))


def vectorise(arr: np.ndarray, bbox: dict) -> dict[str, list]:
    """``{collection: [feature]}`` from the mosaic: small patches merged into their
    neighbours, then one polygon per patch of a class that adds something."""
    from rasterio.features import shapes, sieve
    from rasterio.transform import from_origin
    from shapely.geometry import box, mapping, shape

    row0, col0, _, _ = grid_for_bbox(bbox)
    transform = from_origin(col0 * WORLDCOVER_RES_DEG - 180.0,
                            90.0 - row0 * WORLDCOVER_RES_DEG,
                            WORLDCOVER_RES_DEG, WORLDCOVER_RES_DEG)
    centre_lat = (bbox["south"] + bbox["north"]) / 2.0
    min_px = max(1, math.ceil(WORLDCOVER_MIN_PATCH_M2 / _px_area_m2(centre_lat)))
    if arr.any():
        arr = sieve(arr, size=min_px, connectivity=8)
    mapped = [code for code, target in WORLDCOVER_CLASSES.items() if target is not None]
    clip = box(bbox["west"], bbox["south"], bbox["east"], bbox["north"])
    out: dict[str, list] = {"forests": [], "land_use": [], "water": []}
    for geom, value in shapes(arr, mask=np.isin(arr, mapped), transform=transform, connectivity=8):
        collection, props = WORLDCOVER_CLASSES[int(value)]
        g = shape(geom).simplify(WORLDCOVER_RES_DEG * 0.75, preserve_topology=True).intersection(clip)
        if g.is_empty:
            continue
        out[collection].append({"type": "Feature", "geometry": mapping(g),
                                "properties": {**props, "source": WORLDCOVER_SOURCE,
                                               "worldcover_class": int(value)}})
    return out


def _osm_polygons(osm_data: dict) -> list:
    """Every polygon OSM (or a national source) already has: any land use, forest, water or
    wetland. Any of them means "OSM has data here"."""
    from shapely.geometry import shape

    polys = []
    for key in ("land_use", "forests", "water"):
        for f in (osm_data.get(key) or {}).get("features") or []:
            g = f.get("geometry") or {}
            if g.get("type") in ("Polygon", "MultiPolygon"):
                try:
                    polys.append(shape(g).buffer(0))
                except Exception:  # noqa: BLE001 - one broken OSM polygon must not cost the rest
                    continue
    return [p for p in polys if not p.is_empty]


def cut_out_osm(fill: dict[str, list], osm_data: dict, bbox: dict) -> dict[str, list]:
    """``fill`` with every OSM polygon cut out; pieces under the minimum patch size dropped."""
    from shapely import STRtree, make_valid
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    osm = _osm_polygons(osm_data)
    tree = STRtree(osm) if osm else None
    deg2_to_m2 = _M_PER_DEG ** 2 * math.cos(math.radians((bbox["south"] + bbox["north"]) / 2.0))
    min_deg2 = WORLDCOVER_MIN_PATCH_M2 / deg2_to_m2
    out: dict[str, list] = {}
    for collection, features in fill.items():
        kept = []
        for f in features:
            g = make_valid(shape(f["geometry"]))
            if tree is not None:
                hits = [osm[i] for i in tree.query(g, predicate="intersects")]
                if hits:
                    g = g.difference(unary_union(hits))
            parts = getattr(g, "geoms", [g])
            parts = [p for p in parts if p.geom_type == "Polygon" and p.area >= min_deg2]
            for p in parts:
                kept.append({**f, "geometry": mapping(p)})
        out[collection] = kept
    return out


def build_fill(bbox: dict, osm_data: dict, reader=None) -> dict:
    """The WorldCover features to add, with counts. Raises on a failed read."""
    arr = read_mosaic(bbox, reader=reader)
    fill = cut_out_osm(vectorise(arr, bbox), osm_data, bbox)
    by_class = Counter(f["properties"]["worldcover_class"] for fs in fill.values() for f in fs)
    return {**fill, "counts": {str(k): v for k, v in sorted(by_class.items())}}


async def fetch_worldcover_fill(bbox: dict, osm_data: dict, job=None) -> Optional[dict]:
    """:func:`build_fill` in a thread under a watchdog. Never raises; ``None`` on failure."""
    from services.degraded_run import mark

    try:
        fill = await asyncio.wait_for(asyncio.to_thread(build_fill, bbox, osm_data),
                                      WORLDCOVER_WATCHDOG_S)
    except Exception as e:  # noqa: BLE001 - includes the watchdog's TimeoutError
        logger.warning(f"ESA WorldCover could not be read ({type(e).__name__}: {e})")
        mark(job, "land_cover_worldcover_unavailable")
        return None
    if job is not None and hasattr(job, "add_log"):
        n = sum(len(fill[k]) for k in ("forests", "land_use", "water"))
        job.add_log(f"ESA WorldCover: {n} land cover area(s) added where OpenStreetMap has none")
    return fill


def merge_fill(osm_data: dict, fill: Optional[dict]) -> dict:
    """``osm_data`` with the fill's features appended to forests, land_use and water."""
    if not fill:
        return osm_data
    out = dict(osm_data)
    for key in ("forests", "land_use", "water"):
        extra = fill.get(key) or []
        if not extra:
            continue
        base = out.get(key) or {"type": "FeatureCollection", "features": []}
        out[key] = {**base, "features": list(base.get("features") or []) + extra}
    return out
