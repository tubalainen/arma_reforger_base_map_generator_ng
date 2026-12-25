"""
Real clear-cuts and young forest in Sweden (#750, config.forest_stands), and
what the forests are made of (#749, services.forest_types).

Two keyless agency services are read for the terrain rectangle:
Naturvårdsverket's land cover raster (NMD), whose class "temporarily not
forest" is ground without grown trees, and Skogsstyrelsen's polygons of
fellings with their date. Together they give a 10 m raster of growth stages
(``StageGrid``), which ``services.forest_stands.mosaic_classes`` reads instead
of dealing young and clear-felled stands itself. The planter and the surface
masks both ask that function, so the trees and the ground agree.

House rules:
- Never raises. If either service fails, no stages: the whole map keeps the
  mosaic and the run is marked degraded. Half an answer would show the real
  stands and the made-up ones together. The kinds of forest need the raster
  alone, so they stay when only the fellings fail.
- 200 OK is not enough. The raster counts only if its palette still has the
  forest colours known here; the fellings only if every one the service
  counted arrived.
- Parallel once, then one serial retry, all under a watchdog.
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import ClassVar, Optional

import numpy as np

from config.forest_stands import (
    FELLED_BARE_MAX_YEARS,
    FELLED_CLEARCUT_MAX_YEARS,
    FELLED_YOUNG_MAX_YEARS,
    FELLINGS_KIND,
    FELLINGS_MAX,
    FELLINGS_PAGE,
    FELLINGS_SIMPLIFY_M,
    FELLINGS_SOURCE,
    FELLINGS_URL,
    FOREST_REAL_STAGES,
    NMD_FALLBACK_LAYER,
    NMD_GROWN_FOREST_COLOURS,
    NMD_LAYER,
    NMD_MAX_SIDE_PX,
    NMD_NO_DATA_COLOUR,
    NMD_OPEN_FOREST_COLOURS,
    NMD_SOURCE,
    NMD_WMS_URL,
    REAL_STAGE_MIN_PATCH_HA,
    STAGE_CELL_M,
    STAGE_CRS,
    STAGE_MARGIN_M,
    STAGE_REQUESTS_AT_ONCE,
    STAGE_RIM_CELLS,
    STAGE_TIMEOUT_S,
    STAGE_WATCHDOG_S,
    YOUNG_BUILDING_CLEAR_M,
)

from config.forest_types import FOREST_REAL_TYPES, NMD_GROWN_FOREST_TYPES

logger = logging.getLogger(__name__)

# The codes of a StageGrid's cells. UNKNOWN: no data, the mosaic decides.
UNKNOWN, STAGE_GROWN, STAGE_YOUNG, STAGE_CLEARCUT = range(4)


class StageBadAnswer(RuntimeError):
    """A service answered, but not with something usable."""


@dataclass(frozen=True)
class CodeGrid:
    """A code for each cell of the ground: ``codes`` (uint8, row 0 the north
    edge, 0 for no data), ``cell`` metres to a side, its north-west corner at
    ``(west, north)`` in projected metres."""

    codes: np.ndarray
    west: float
    north: float
    cell: float = float(STAGE_CELL_M)

    KINDS: ClassVar[int] = 4        # how many codes there are, 0 included

    def at(self, x, y) -> np.ndarray:
        """The code at each projected ``(x, y)``; 0 outside."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        col = np.floor((x - self.west) / self.cell).astype(np.int64)
        row = np.floor((self.north - y) / self.cell).astype(np.int64)
        rows, cols = self.codes.shape
        inside = (row >= 0) & (row < rows) & (col >= 0) & (col < cols)
        out = np.zeros(np.broadcast(x, y).shape, dtype=np.uint8)
        row, col, inside = np.broadcast_arrays(row, col, inside)
        out[inside] = self.codes[row[inside], col[inside]]
        return out

    def shares(self, area, origin=(0.0, 0.0)) -> np.ndarray:
        """The share of ``area`` (shapely, in metres from ``origin``) under
        each code. Cells the outline touches count, and what lies outside
        the grid is 0."""
        from rasterio.features import rasterize
        from rasterio.transform import from_origin

        unknown = np.eye(1, self.KINDS)[0]
        if area is None or area.is_empty:
            return unknown
        minx, miny, maxx, maxy = area.bounds
        rows, cols = self.codes.shape
        c0 = max(int((minx + origin[0] - self.west) // self.cell), 0)
        c1 = min(int((maxx + origin[0] - self.west) // self.cell) + 1, cols)
        r0 = max(int((self.north - maxy - origin[1]) // self.cell), 0)
        r1 = min(int((self.north - miny - origin[1]) // self.cell) + 1, rows)
        if c1 <= c0 or r1 <= r0:
            return unknown
        inside = rasterize(
            [(area, 1)], out_shape=(r1 - r0, c1 - c0), dtype="uint8", all_touched=True,
            transform=from_origin(self.west + c0 * self.cell - origin[0],
                                  self.north - r0 * self.cell - origin[1],
                                  self.cell, self.cell),
        ).astype(bool)
        counts = np.bincount(self.codes[r0:r1, c0:c1][inside], minlength=self.KINDS)
        counts = counts[:self.KINDS].astype(float)
        return counts / counts.sum() if counts.sum() else unknown


@dataclass(frozen=True)
class StageGrid(CodeGrid):
    """Growth stages on the ground (UNKNOWN ... STAGE_CLEARCUT). ``bare``:
    the clear-felled cells so fresh that the ground is brown (bool, the shape
    of ``codes``), None for none."""

    bare: Optional[np.ndarray] = None


def grid_box(bounds) -> tuple[int, int, int, int]:
    """``bounds`` with the margin, out to whole cells: the raster is asked for
    on its own grid, so that no cell is resampled."""
    c, m = STAGE_CELL_M, STAGE_MARGIN_M
    west, south, east, north = (float(v) for v in bounds)
    return (math.floor((west - m) / c) * c, math.floor((south - m) / c) * c,
            math.ceil((east + m) / c) * c, math.ceil((north + m) / c) * c)


# ---------------------------------------------------------------------------
# The land cover raster
# ---------------------------------------------------------------------------

NMD_WHITE, NMD_OTHER, NMD_OPEN_FOREST = range(3)
# Grown forest: this plus its kind (config.forest_types).
NMD_TYPED = 10


def read_nmd(content: bytes, width: int, height: int) -> np.ndarray:
    """``NMD_WHITE`` / ``NMD_OTHER`` / ``NMD_OPEN_FOREST``, or ``NMD_TYPED``
    plus the kind of forest, for each cell of a palette GeoTIFF. StageBadAnswer for anything else: an error message as
    XML, another size, or a palette without the forest colours."""
    import rasterio

    try:
        with rasterio.MemoryFile(content) as mem, mem.open() as src:
            if (src.width, src.height) != (width, height):
                raise StageBadAnswer(f"raster of {src.width}x{src.height}, asked {width}x{height}")
            palette = {i: tuple(c[:3]) for i, c in src.colormap(1).items()}
            index = src.read(1)
    except StageBadAnswer:
        raise
    except Exception as e:  # noqa: BLE001 - rasterio's own errors, and no palette
        raise StageBadAnswer(f"not a palette raster ({type(e).__name__})") from None
    if index.dtype != np.uint8:
        raise StageBadAnswer(f"not an 8 bit raster ({index.dtype})")
    known = set(palette.values())
    missing = [c for c in NMD_OPEN_FOREST_COLOURS + NMD_GROWN_FOREST_COLOURS if c not in known]
    if missing:
        raise StageBadAnswer(f"{len(missing)} forest colour(s) are not in the palette")
    kinds = dict(zip(NMD_GROWN_FOREST_COLOURS, NMD_GROWN_FOREST_TYPES))
    table = np.full(256, NMD_OTHER, dtype=np.uint8)
    for i, colour in palette.items():
        if colour in NMD_OPEN_FOREST_COLOURS:
            table[i] = NMD_OPEN_FOREST
        elif colour == NMD_NO_DATA_COLOUR:
            table[i] = NMD_WHITE
        elif colour in kinds:
            table[i] = NMD_TYPED + kinds[colour]
    return table[index]


async def _fetch_nmd(client, layer: str, box) -> np.ndarray:
    west, south, east, north = box
    width, height = (east - west) // STAGE_CELL_M, (north - south) // STAGE_CELL_M
    if max(width, height) > NMD_MAX_SIDE_PX:
        raise StageBadAnswer(f"{width}x{height} cells is more than the service gives")
    r = await client.get(NMD_WMS_URL, params={
        "service": "WMS", "version": "1.1.1", "request": "GetMap", "layers": layer,
        "styles": "", "srs": STAGE_CRS, "bbox": f"{west},{south},{east},{north}",
        "width": width, "height": height, "format": "image/geotiff8",
    })
    r.raise_for_status()
    return await asyncio.to_thread(read_nmd, r.content, width, height)


# ---------------------------------------------------------------------------
# The fellings
# ---------------------------------------------------------------------------


def _answer(r) -> dict:
    """The JSON of an ArcGIS answer, which reports its errors with 200 OK."""
    r.raise_for_status()
    j = r.json()
    if not isinstance(j, dict) or "error" in j:
        raise StageBadAnswer("the fellings service answered with an error")
    return j


async def _fetch_fellings(client, box, year: int) -> list[dict]:
    """Every regeneration felling of the last FELLED_YOUNG_MAX_YEARS that
    touches ``box``, all pages of it."""
    query = {
        "geometry": ",".join(str(v) for v in box), "geometryType": "esriGeometryEnvelope",
        "spatialRel": "esriSpatialRelIntersects", "inSR": 3006, "outSR": 3006,
        "where": (f"Avverktyp='{FELLINGS_KIND}' AND "
                  f"Avvdatum>=DATE '{year - FELLED_YOUNG_MAX_YEARS}-01-01'"),
    }
    count = _answer(await client.get(
        FELLINGS_URL, params={**query, "returnCountOnly": "true", "f": "json"})).get("count")
    if not isinstance(count, int) or not 0 <= count <= FELLINGS_MAX:
        raise StageBadAnswer(f"count of fellings: {count!r}")
    gate = asyncio.Semaphore(STAGE_REQUESTS_AT_ONCE)

    async def page(offset: int) -> list:
        async with gate:
            r = await client.get(FELLINGS_URL, params={
                **query, "f": "geojson", "outFields": "OBJECTID,Avvdatum",
                "orderByFields": "OBJECTID", "resultOffset": offset,
                "resultRecordCount": FELLINGS_PAGE, "geometryPrecision": 0,
                "maxAllowableOffset": FELLINGS_SIMPLIFY_M,
            })
        features = _answer(r).get("features")
        if not isinstance(features, list):
            raise StageBadAnswer("no features list")
        return features

    pages = await asyncio.gather(*(page(o) for o in range(0, count, FELLINGS_PAGE)))
    found: dict = {}
    for f in (f for p in pages for f in p):
        found[(f.get("properties") or {}).get("OBJECTID", f.get("id"))] = f
    if len(found) < count:
        raise StageBadAnswer(f"cut answer: {len(found)} of {count} fellings")
    return list(found.values())


def felling_year(feature: dict) -> Optional[int]:
    stamp = (feature.get("properties") or {}).get("Avvdatum")
    if not isinstance(stamp, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(stamp / 1000.0, timezone.utc).year
    except (ValueError, OSError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


def build_stages(nmd: np.ndarray, nmd_fallback: np.ndarray, fellings: list[dict], box,
                 year: int, buildings=()) -> StageGrid:
    """The stage of every cell of ``box``. ``buildings``: shapely footprints
    in projected metres."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from scipy import ndimage

    west, _, _, north = box
    transform = from_origin(west, north, STAGE_CELL_M, STAGE_CELL_M)
    cover = np.where(nmd == NMD_WHITE, nmd_fallback, nmd)
    codes = np.full(nmd.shape, STAGE_GROWN, dtype=np.uint8)
    codes[cover == NMD_WHITE] = UNKNOWN
    codes[cover == NMD_OPEN_FOREST] = STAGE_YOUNG
    del cover

    # The last felling of a cell decides: painted oldest first.
    cut = []
    for f in fellings:
        felled = felling_year(f)
        if felled is None or not (f.get("geometry") or {}).get("coordinates"):
            continue
        age = max(year - felled, 0)
        if age <= FELLED_YOUNG_MAX_YEARS:
            cut.append((age, f["geometry"]))
    cut.sort(key=lambda a: -a[0])
    bare = None
    if cut:
        # (geometry, value) with the stage as the value; 0 where nothing was felled.
        felled_stage = rasterize(
            [(g, STAGE_CLEARCUT if age <= FELLED_CLEARCUT_MAX_YEARS else STAGE_YOUNG)
             for age, g in cut],
            out_shape=codes.shape, transform=transform, dtype="uint8", fill=0)
        codes = np.where(felled_stage > 0, felled_stage, codes)
        # The two sources draw the edge of one clearing a cell or two apart:
        # that rim belongs to the clearing, it is no strip of young forest.
        fresh = felled_stage == STAGE_CLEARCUT
        rim = ndimage.binary_dilation(fresh, iterations=STAGE_RIM_CELLS) & (felled_stage == 0)
        codes[rim & (codes == STAGE_YOUNG)] = STAGE_CLEARCUT
        bare = rasterize([(g, int(age <= FELLED_BARE_MAX_YEARS)) for age, g in cut],
                         out_shape=codes.shape, transform=transform, dtype="uint8", fill=0) > 0
        bare |= ndimage.binary_dilation(bare, iterations=STAGE_RIM_CELLS) & rim

    if len(buildings):
        import shapely

        near = [g for g in shapely.buffer(np.asarray(buildings, dtype=object),
                                          YOUNG_BUILDING_CLEAR_M, quad_segs=4)
                if g is not None and not g.is_empty]
        if near:
            close = rasterize([(g, 1) for g in near], out_shape=codes.shape,
                              transform=transform, dtype="uint8", fill=0)
            codes[(close > 0) & (codes == STAGE_YOUNG)] = STAGE_GROWN

    open_ground = codes >= STAGE_YOUNG
    labels, count = ndimage.label(open_ground)
    if count:
        least = REAL_STAGE_MIN_PATCH_HA * 1e4 / STAGE_CELL_M ** 2
        small = np.bincount(labels.ravel(), minlength=count + 1) < least
        small[0] = False
        codes[small[labels]] = STAGE_GROWN
    if bare is not None:
        bare &= codes == STAGE_CLEARCUT
        if not bare.any():
            bare = None
    return StageGrid(codes=codes, west=float(west), north=float(north), bare=bare)


def building_shapes(buildings: Optional[dict], transformer) -> list:
    """The outlines of a FeatureCollection in lon/lat as shapely geometries in
    projected metres."""
    import shapely
    from shapely.geometry import shape

    to_crs = transformer._transformer_to_local
    out = []
    for f in (buildings or {}).get("features") or []:
        try:
            geom = shape(f["geometry"])
        except Exception:  # noqa: BLE001 - one bad outline must not cost the stages
            continue
        if not geom.is_empty:
            out.append(geom)
    if not out:
        return []
    return list(shapely.transform(
        out, lambda xy: np.column_stack(to_crs.transform(xy[:, 0], xy[:, 1]))))


async def _fetch_all(box, year: int, client, fellings: bool) -> list:
    """``[NMD2023, NMD2018, fellings]``, the exception in place of what could
    not be had: together once, then those that failed one at a time.
    ``fellings`` False: they are not asked for (None)."""
    asks = [lambda: _fetch_nmd(client, NMD_LAYER, box),
            lambda: _fetch_nmd(client, NMD_FALLBACK_LAYER, box)]
    if fellings:
        asks.append(lambda: _fetch_fellings(client, box, year))
    got = await asyncio.gather(*(ask() for ask in asks), return_exceptions=True)
    for i, ask in enumerate(asks):
        if isinstance(got[i], asyncio.CancelledError):
            raise got[i]
        if isinstance(got[i], BaseException):
            logger.info(f"Forest stages: request {i + 1} failed ({type(got[i]).__name__}), once more")
            try:
                got[i] = await ask()
            except Exception as e:  # noqa: BLE001 - the caller says what it costs
                got[i] = e
    return got if fellings else [*got, None]


def _why(e: BaseException) -> str:
    return type(e).__name__ + (f": {e}" if isinstance(e, StageBadAnswer) else "")


async def fetch_forest_ground(transformer, country: str, forests: Optional[dict],
                              buildings: Optional[dict] = None, job=None, client=None,
                              year: Optional[int] = None) -> tuple:
    """``(stages, types)``: the real growth stages (``StageGrid``, #750) and
    the kinds of forest (``services.forest_types.TypeGrid``, #749) of the
    terrain. Each is ``None`` outside Sweden, with no forest on the map, when
    switched off, and when its source failed (then the run is marked
    degraded). Never raises."""
    if (not (FOREST_REAL_STAGES or FOREST_REAL_TYPES) or country != "SE"
            or not (forests or {}).get("features")
            or not getattr(transformer, "_use_pyproj", False)
            or getattr(transformer, "crs", None) != STAGE_CRS):
        return None, None
    from services.degraded_run import mark
    from services.forest_types import build_types

    year = year or date.today().year
    sources = getattr(job, "feature_sources", None)
    sources = sources if isinstance(sources, dict) else {}
    try:
        import httpx

        box = grid_box(transformer.terrain_bounds_projected)

        async def run(c):
            return await asyncio.wait_for(
                _fetch_all(box, year, c, FOREST_REAL_STAGES), STAGE_WATCHDOG_S)

        if client is not None:
            nmd, fallback, fellings = await run(client)
        else:
            async with httpx.AsyncClient(timeout=STAGE_TIMEOUT_S, follow_redirects=True) as c:
                nmd, fallback, fellings = await run(c)
    except Exception as e:  # noqa: BLE001 - a national source must never cost the map
        nmd = fallback = fellings = e
    no_raster = next((a for a in (nmd, fallback) if isinstance(a, BaseException)), None)

    stages = types = None
    if FOREST_REAL_STAGES:
        try:
            for a in (no_raster, fellings):
                if isinstance(a, BaseException):
                    raise a
            stages = await asyncio.to_thread(
                lambda: build_stages(nmd, fallback, fellings, box, year,
                                     building_shapes(buildings, transformer)))
            sources["forest_stages"] = f"{NMD_SOURCE} + {FELLINGS_SOURCE}"
            logger.info(f"Forest stages: {len(fellings)} felling(s) since "
                        f"{year - FELLED_YOUNG_MAX_YEARS}, "
                        f"{stages.codes.shape[1]}x{stages.codes.shape[0]} cells of {STAGE_CELL_M} m")
        except Exception as e:  # noqa: BLE001
            stages = None
            logger.warning(f"Real forest stages could not be fetched ({_why(e)}); "
                           "the forests keep made-up stands")
            mark(job, "forest_stages_unavailable")
    if FOREST_REAL_TYPES:
        try:
            if no_raster is not None:
                raise no_raster
            types = await asyncio.to_thread(build_types, nmd, fallback, box)
            sources["forest_types"] = NMD_SOURCE
        except Exception as e:  # noqa: BLE001
            types = None
            logger.warning(f"The kinds of forest could not be fetched ({_why(e)}); "
                           "each forest is planted as its outline says")
            mark(job, "forest_types_unavailable")
    return stages, types
