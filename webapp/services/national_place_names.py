"""National gazetteers for the map's place names (#490).

* Sweden: Lantmäteriet Topografi 50, text theme (``textpunkt``), CC0, from
  the operator's geodata folder (config.user_geodata, as #422 stones). The
  Geotorget download ``text_sverige.zip`` (or the ``text_sverige.gpkg`` in
  it) is read through the GeoPackage's own R-tree; a zip is unpacked once
  into a cache under ``OUTPUT_DIR``.
* Norway: Kartverket Stedsnavn ``/punkt`` (CC BY 4.0, no key). The API only
  answers a point and a radius of at most 5 km, so the map is covered with
  circles.
* Finland: NLS geographic names, OGC API Features ``placenames_simple``
  (CC BY 4.0, the free ``NLS_FINLAND_API_KEY``).

Every fetcher returns ``(places, status)``. ``places`` is ``None`` when the
source could not be had (no file, no key, a failure): the caller then uses
OSM's names. Nothing here raises.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import shutil
import sqlite3
import threading
import zipfile
from pathlib import Path
from typing import Optional

from config import place_names as cfg
from services.place_names import PlaceName, clean_name, is_stone_name

logger = logging.getLogger(__name__)

USER_AGENT = "ArmaReforgerMapGenerator/1.0 (place names)"


# --- Sweden: Topografi 50 text ----------------------------------------------------

TOPOGRAFI_CACHE_DIRNAME = ".user_geodata_cache"
_TOPO_LOCK = threading.Lock()


def find_topografi_text(folder: Optional[Path]) -> tuple[Optional[Path], str]:
    """``(file, status)``: the text GeoPackage or its zip in the operator's
    folder. status ``off`` (no folder configured), ``missing``, ``found``."""
    if folder is None:
        return None, "off"
    if not folder.is_dir():
        return None, "missing"
    try:
        names = {p.name.lower(): p for p in folder.iterdir() if not p.name.startswith(".")}
    except OSError:
        return None, "missing"
    for wanted in (cfg.TOPOGRAFI_TEXT_GPKG_NAME, cfg.TOPOGRAFI_TEXT_ZIP_NAME):
        hit = names.get(wanted.lower())
        if hit is not None and hit.is_file():
            return hit, "found"
    return None, "missing"


def _topografi_gpkg(source: Path) -> Path:
    """The GeoPackage to read: ``source`` itself, or the copy unpacked from
    the zip once (rebuilt when the zip changes)."""
    if source.suffix.lower() != ".zip":
        return source
    from config import OUTPUT_DIR

    work = Path(OUTPUT_DIR) / TOPOGRAFI_CACHE_DIRNAME
    work.mkdir(parents=True, exist_ok=True)
    target = work / cfg.TOPOGRAFI_TEXT_GPKG_NAME
    stamp_file = work / (cfg.TOPOGRAFI_TEXT_GPKG_NAME + ".stamp")
    st = source.stat()
    stamp = f"{source.name}|{st.st_size}|{int(st.st_mtime)}"
    with _TOPO_LOCK:
        if target.is_file() and stamp_file.is_file() and stamp_file.read_text() == stamp:
            return target
        with zipfile.ZipFile(source) as z:
            members = [i for i in z.infolist() if i.filename.lower().endswith(".gpkg")]
            if not members:
                raise ValueError("no .gpkg in the zip")
            member = next((i for i in members
                           if Path(i.filename).name.lower() == cfg.TOPOGRAFI_TEXT_GPKG_NAME),
                          members[0])
            if shutil.disk_usage(work).free < member.file_size * 1.05:
                raise OSError("not enough free space to unpack the text theme")
            part = work / (cfg.TOPOGRAFI_TEXT_GPKG_NAME + ".unpacking")
            with z.open(member) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
        part.replace(target)
        stamp_file.write_text(stamp)
        logger.info(f"Topografi 50 text: unpacked {source.name} once into the cache")
        return target


def topografi_kind(category: str, size_class, name: str) -> Optional[str]:
    """The kind a Topografi 50 text point names, or None to leave it out."""
    kind = cfg.TOPOGRAFI_CATEGORY_KINDS.get(category)
    if kind is None:
        return None
    try:
        size = int(size_class)
    except (TypeError, ValueError):
        size = 0
    if category == "Tätort":
        return "city" if size >= cfg.TOPOGRAFI_TATORT_CITY_MIN_CLASS else "town"
    if category == "Bebyggelse":
        if size >= cfg.TOPOGRAFI_BEBYGGELSE_VILLAGE_MIN_CLASS:
            return "village"
        if size >= cfg.TOPOGRAFI_BEBYGGELSE_SETTLEMENT_MIN_CLASS:
            return "settlement"
        return "farm"
    low = name.casefold()
    by_suffix = None
    for suffix in sorted(cfg.TOPOGRAFI_SUFFIX_KINDS, key=len, reverse=True):
        if low.endswith(suffix):
            by_suffix = cfg.TOPOGRAFI_SUFFIX_KINDS[suffix]
            break
    if category == "Hydrografi":
        if by_suffix in ("sea", "sea_major"):
            return by_suffix
        return "lake_major" if size >= cfg.TOPOGRAFI_HYDRO_MAJOR_MIN_CLASS else "lake"
    # Terrängnamn: a hill, an island, a point, else a named piece of land.
    if by_suffix in ("hill", "major", "ridge", "island", "local"):
        return by_suffix
    return "local"


def topografi_is_stone(category: str, name: str) -> bool:
    """A Topografi 50 text point that names a single natural stone
    (config.place_names TOPOGRAFI_STONE_CATEGORIES; Kulturhistorisk lämning
    is a monument, never)."""
    return category in cfg.TOPOGRAFI_STONE_CATEGORIES and is_stone_name(name)


def _read_topografi(gpkg: Path, box: tuple[float, float, float, float]) -> list[tuple]:
    """``(name, category, size class, x, y)`` per text point in ``box``
    (SWEREF 99 TM). Split names (textdelnr 1, 2, ...) come once, from part
    1, whose ``textstrang`` is the whole name."""
    from services.user_geodata import gpkg_geometry

    minx, miny, maxx, maxy = box
    con = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro", uri=True)
    try:
        sql = (
            f"SELECT t.textstrang, t.textkategori, t.textstorleksklass, t.geom "
            f"FROM {cfg.TOPOGRAFI_TEXT_TABLE} t "
            f"JOIN rtree_{cfg.TOPOGRAFI_TEXT_TABLE}_geom r ON t.fid = r.id "
            f"WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ? "
            f"AND t.texttyp = 'N' AND t.textdelnr IN (0, 1) ORDER BY t.fid"
        )
        rows = con.execute(sql, (minx, maxx, miny, maxy)).fetchall()
    finally:
        con.close()
    out = []
    for name, category, size, blob in rows:
        try:
            geom = gpkg_geometry(blob)
        except ValueError:
            continue
        if geom is None or geom.is_empty:
            continue
        out.append((name, category, size, geom.x, geom.y))
    return out


def fetch_topografi_places(transformer) -> tuple[Optional[list[PlaceName]], str]:
    """Swedish names from Topografi 50 for the terrain rectangle (blocking:
    call in a thread)."""
    from config.user_geodata import user_geodata_dir
    from services.user_geodata import sweref_box

    source, status = find_topografi_text(user_geodata_dir())
    if source is None:
        return None, status
    box = sweref_box(transformer, pad_m=0.0)
    if box is None:
        return None, "no_box"
    try:
        rows = _read_topografi(_topografi_gpkg(source), box)
        from pyproj import Transformer

        to_wgs = Transformer.from_crs(cfg.TOPOGRAFI_TEXT_CRS, "EPSG:4326", always_xy=True)
    except Exception:  # noqa: BLE001 - OSM names instead
        logger.warning("Topografi 50 text could not be read; OSM place names", exc_info=True)
        return None, "unreadable"
    places: list[PlaceName] = []
    for name, category, size, x, y in rows:
        name = clean_name(name)
        if not name:
            continue
        kind = topografi_kind(category, size, name)
        stone = topografi_is_stone(category, name)
        if kind is None and stone:
            kind = "stone"
        if kind is None:
            continue
        lon, lat = to_wgs.transform(x, y)
        try:
            rank = float(size)
        except (TypeError, ValueError):
            rank = 0.0
        places.append(PlaceName(name, kind, lon, lat, rank, "topografi50", category, stone))
    return places, "found"


# --- Norway: Kartverket Stedsnavn -----------------------------------------------------

def kartverket_circles(west: float, south: float, east: float, north: float,
                       radius_m: float) -> list[tuple[float, float]]:
    """Centres (lon, lat) of circles of ``radius_m`` covering the box: a
    square grid of side radius·√2, so the circles leave no gap."""
    lat0 = (south + north) / 2.0
    m_per_deg_lat = 110_540.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
    step = radius_m * math.sqrt(2.0) * 0.98
    nx = max(1, math.ceil((east - west) * m_per_deg_lon / step))
    ny = max(1, math.ceil((north - south) * m_per_deg_lat / step))
    return [
        (west + (i + 0.5) * (east - west) / nx, south + (j + 0.5) * (north - south) / ny)
        for j in range(ny) for i in range(nx)
    ]


def _kartverket_name(entry: dict) -> str:
    names = entry.get("stedsnavn") or []
    ordered = sorted(
        names,
        key=lambda n: (n.get("navnestatus") != "hovednavn",
                       "prioritert" not in str(n.get("skrivemåtestatus", ""))),
    )
    return ordered[0].get("skrivemåte", "") if ordered else ""


def kartverket_places(payloads: list[dict]) -> list[PlaceName]:
    """Records from the ``/punkt`` answers, one per ``stedsnummer``."""
    seen: set = set()
    out: list[PlaceName] = []
    for payload in payloads:
        for entry in (payload or {}).get("navn") or []:
            number = entry.get("stedsnummer")
            if number in seen:
                continue
            seen.add(number)
            if entry.get("stedstatus") not in (None, "aktiv"):
                continue
            kind = cfg.KARTVERKET_TYPE_KINDS.get(entry.get("navneobjekttype", ""))
            if kind is None:
                continue
            name = clean_name(_kartverket_name(entry))
            point = entry.get("representasjonspunkt") or {}
            lon, lat = point.get("øst"), point.get("nord")
            if not name or lon is None or lat is None:
                continue
            out.append(PlaceName(name, kind, float(lon), float(lat), 0.0, "kartverket",
                                 stone=(kind == "stone"), ref=
                                 f"stedsnummer {number}"))
    return out


async def fetch_kartverket_places(bbox: dict) -> tuple[Optional[list[PlaceName]], str]:
    import httpx

    circles = kartverket_circles(bbox["west"], bbox["south"], bbox["east"], bbox["north"],
                                 cfg.KARTVERKET_RADIUS_M)
    if len(circles) > cfg.KARTVERKET_MAX_QUERIES:
        return None, "too_large"
    payloads: list[dict] = []
    sem = asyncio.Semaphore(4)

    async def one(client, lon, lat):
        async with sem:
            for page in range(1, cfg.KARTVERKET_MAX_PAGES + 1):
                r = await client.get(cfg.KARTVERKET_STEDSNAVN_URL, params={
                    "nord": f"{lat:.6f}", "ost": f"{lon:.6f}", "koordsys": 4258,
                    "radius": cfg.KARTVERKET_RADIUS_M, "treffPerSide": cfg.KARTVERKET_PAGE_SIZE,
                    "side": page, "utkoordsys": 4258,
                })
                r.raise_for_status()
                data = r.json()
                if not isinstance(data, dict) or "navn" not in data:
                    raise ValueError("not a Stedsnavn answer")
                payloads.append(data)
                total = int((data.get("metadata") or {}).get("totaltAntallTreff") or 0)
                if page * cfg.KARTVERKET_PAGE_SIZE >= total:
                    break

    try:
        async with httpx.AsyncClient(timeout=30.0, headers={"User-Agent": USER_AGENT}) as client:
            await asyncio.gather(*(one(client, lon, lat) for lon, lat in circles))
    except Exception as e:  # noqa: BLE001 - OSM names instead
        logger.warning(f"Kartverket Stedsnavn failed ({type(e).__name__}); OSM place names")
        return None, "failed"
    return kartverket_places(payloads), "found"


# --- Finland: NLS geographic names ------------------------------------------------------

def nls_places(features: list[dict]) -> list[PlaceName]:
    """Records from ``placenames_simple`` features: one name per place, in
    the first language of ``NLS_LANGUAGES`` it has. A place on Åland takes
    ``NLS_TERRITORY_LANGUAGES`` instead (Swedish first, #644)."""
    from services.country_detector import territory_at

    by_place: dict = {}
    orders: dict = {}
    for feature in features:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        kind = cfg.NLS_TYPE_KINDS.get(props.get("placeType"))
        if kind is None:
            continue
        pid = props.get("placeId")
        languages = orders.get(pid)
        if languages is None:
            languages = cfg.NLS_LANGUAGES
            try:
                lon, lat = geom["coordinates"][:2]
                languages = cfg.NLS_TERRITORY_LANGUAGES.get(
                    territory_at(float(lon), float(lat)), languages)
            except (KeyError, TypeError, ValueError):
                pass
            orders[pid] = languages
        lang = props.get("language")
        if lang not in languages:
            continue
        order = languages.index(lang)
        prev = by_place.get(pid)
        if prev is not None and prev[0] <= order:
            continue
        by_place[pid] = (order, props, geom)
    out = []
    for pid, (_order, props, geom) in by_place.items():
        name = clean_name(props.get("spelling"))
        if not name:
            continue
        kind = cfg.NLS_TYPE_KINDS[props["placeType"]]
        scale = props.get("scaleRelevance") or 0
        try:
            scale = int(scale)
        except (TypeError, ValueError):
            scale = 0
        if scale >= cfg.NLS_MAJOR_SCALE:
            kind = {"lake": "lake_major", "village": "town", "hill": "major"}.get(kind, kind)
        lon, lat = geom["coordinates"][:2]
        out.append(PlaceName(name, kind, float(lon), float(lat), float(scale), "nls",
                             f"place {pid}", stone=(kind == "stone")))
    return out


async def fetch_nls_places(bbox: dict) -> tuple[Optional[list[PlaceName]], str]:
    import httpx

    key = os.getenv("NLS_FINLAND_API_KEY", "").strip()
    if not key:
        return None, "no_key"
    params = {
        "bbox": f"{bbox['west']},{bbox['south']},{bbox['east']},{bbox['north']}",
        "limit": cfg.NLS_PAGE_SIZE, "f": "json", "api-key": key,
    }
    features: list[dict] = []
    try:
        async with httpx.AsyncClient(timeout=60.0, headers={"User-Agent": USER_AGENT}) as client:
            url, query = cfg.NLS_PLACENAMES_URL, params
            for _ in range(cfg.NLS_MAX_PAGES):
                r = await client.get(url, params=query)
                r.raise_for_status()
                data = r.json()
                if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
                    raise ValueError("not a FeatureCollection")
                features.extend(data.get("features") or [])
                nxt = next((link.get("href") for link in data.get("links") or []
                            if link.get("rel") == "next"), None)
                if not nxt or not data.get("features"):
                    break
                # The next link does not carry the key (NLS's own note).
                url, query = nxt, {"api-key": key}
            else:
                logger.warning("NLS place names: page limit reached; the rest is left out")
    except Exception as e:  # noqa: BLE001 - OSM names instead
        logger.warning(f"NLS geographic names failed ({type(e).__name__}); OSM place names")
        return None, "failed"
    return nls_places(features), "found"


# --- The chain ---------------------------------------------------------------------------

async def fetch_national_places(country: Optional[str], bbox: dict, transformer
                                ) -> tuple[Optional[list[PlaceName]], str, str]:
    """``(places, source, status)`` from the country's national gazetteer,
    or ``(None, source, status)`` when there is none or it failed."""
    source = cfg.NATIONAL_PLACE_SOURCES.get((country or "").upper(), "")
    try:
        if source == "topografi50":
            places, status = await asyncio.to_thread(fetch_topografi_places, transformer)
        elif source == "kartverket":
            places, status = await fetch_kartverket_places(bbox)
        elif source == "nls":
            places, status = await fetch_nls_places(bbox)
        else:
            return None, "", "none"
    except Exception:  # noqa: BLE001 - never block a generation
        logger.warning(f"National place names ({source}) failed; OSM place names", exc_info=True)
        return None, source, "failed"
    if places is not None and not places:
        return None, source, "empty"
    return places, source, status
