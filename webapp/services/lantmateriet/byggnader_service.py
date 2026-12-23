"""
Lantmäteriet Byggnader: Swedish building footprints with their registered purpose (#397).

The owner chose 2026-12-12 that LM is the footprint source in Sweden. This
module fetches the municipality GeoPackages that cover the map, reads the
buildings inside it, maps each building's purpose (``andamal1``) to an OSM
``building=*`` value, and merges them with the OSM buildings:

* every OSM building inside Sweden, or over an LM building, is replaced;
* OSM buildings outside Sweden on a border map are kept;
* an OSM building over an LM one lends it what LM lacks: a name (if LM has
  none), a height, and a church tag (for the Samfund rule).

Transport: STAC search (open catalogue) -> one zip per municipality on
dl1.lantmateriet.se (Basic Auth, the same credentials as STAC Höjd and
Marktäcke) -> one GeoPackage, read with sqlite3 through its R-tree, so no
GDAL. Files are cached per (kommunkod, item ``updated``) under
``output/.lm_byggnader_cache``.

House rules: every failure is :class:`LantmaterietUnavailable` with a fixed
message (request errors can carry credentials) and the caller falls back to
OSM and flags the run; downloads go parallel once, then one serial retry
sweep; blocking IO runs in worker threads.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import re
import sqlite3
import uuid
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import httpx

from config import lantmateriet as lm_config
from config import lm_buildings as cfg
from config.paths import BASE_DIR
from services.lantmateriet.auth import get_basic_auth_header
from services.lantmateriet.ogc_features_client import LantmaterietUnavailable

logger = logging.getLogger(__name__)

CACHE_DIR = BASE_DIR / "output" / cfg.LM_BUILDINGS_CACHE_DIRNAME
_DL_HOST = "https://dl1.lantmateriet.se/"
_KOMMUN_ID = re.compile(r"^\d{4}$")
# Seconds between the retry sweep's attempts. Tests set it to 0.
RETRY_DELAY_S = 5.0
_ENVELOPE = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


class LantmaterietRefused(LantmaterietUnavailable):
    """dl1 refused the credentials or the product: ordering it is the fix,
    regenerating is not."""


class _AuthRefused(Exception):
    """dl1 refused the credentials (401) or the product (403): no retry."""


# ---------------------------------------------------------------------------
# Purpose -> OSM building value
# ---------------------------------------------------------------------------

def lm_building_type(
    objekttypnr: object, andamal: Optional[str], name: Optional[str] = "",
    osm_church: bool = False,
) -> tuple[str, bool]:
    """``(OSM building value, known)`` for an LM building.

    The detail string decides where it is in ``LM_ANDAMAL_BUILDING_TYPE``,
    else the main class ``objekttypnr``. Neither known: ``("yes", False)``,
    the generic ladder, and the caller counts it. A Samfund building is a
    church only when its name says so or OSM tags it a church.
    """
    andamal = (andamal or "").strip()
    if andamal == cfg.LM_SAMFUND:
        if osm_church or cfg.LM_CHURCH_NAME_RE.search(name or ""):
            return "church", True
        return cfg.LM_ANDAMAL_BUILDING_TYPE[andamal], True
    if andamal in cfg.LM_ANDAMAL_BUILDING_TYPE:
        return cfg.LM_ANDAMAL_BUILDING_TYPE[andamal], True
    try:
        main = cfg.LM_OBJEKTTYP_BUILDING_TYPE.get(int(objekttypnr))
    except (TypeError, ValueError):
        main = None
    if main is not None:
        return main, True
    return "yes", False


# ---------------------------------------------------------------------------
# GeoPackage reading
# ---------------------------------------------------------------------------

def gpkg_geometry(blob: bytes):
    """A shapely geometry from a GeoPackage blob (header + WKB); None if empty."""
    from shapely import wkb

    if not blob or bytes(blob[:2]) != b"GP":
        raise ValueError("not a GeoPackage geometry")
    flags = blob[3]
    env = _ENVELOPE.get((flags >> 1) & 0x07)
    if env is None:
        raise ValueError("bad envelope flag")
    if flags & 0x10:
        return None
    return wkb.loads(bytes(blob[8 + env:]))


def validate_gpkg(path: Path) -> None:
    """Raise ValueError unless ``path`` is the building table we know."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = con.execute(
            "SELECT g.srs_id FROM gpkg_geometry_columns g WHERE g.table_name = ?",
            (cfg.LM_BUILDINGS_TABLE,),
        ).fetchone()
        if row is None:
            raise ValueError("no building table")
        if int(row[0]) != cfg.LM_BUILDINGS_SRID:
            raise ValueError("unexpected CRS")
        cols = {r[1] for r in con.execute(f"PRAGMA table_info('{cfg.LM_BUILDINGS_TABLE}')")}
        missing = [c for c in cfg.LM_BUILDINGS_REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise ValueError(f"columns missing: {missing}")
    finally:
        con.close()


def read_gpkg_buildings(path: Path, bbox_3006: tuple[float, float, float, float]) -> list[dict]:
    """The buildings of one GeoPackage whose box meets ``bbox_3006``
    ``(minx, miny, maxx, maxy)``, as ``{"geom", "id", "objekttypnr",
    "andamal", "name"}`` in EPSG:3006. Uses the R-tree when there is one."""
    t = cfg.LM_BUILDINGS_TABLE
    minx, miny, maxx, maxy = bbox_3006
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        cols = "b.geometri, b.objektidentitet, b.objekttypnr, b.andamal1, b.byggnadsnamn1"
        rtree = f"rtree_{t}_geometri"
        has_rtree = con.execute(
            "SELECT 1 FROM sqlite_master WHERE name = ?", (rtree,)
        ).fetchone()
        if has_rtree:
            pk = next(r[1] for r in con.execute(f"PRAGMA table_info('{t}')") if r[5])
            rows = con.execute(
                f"SELECT {cols} FROM '{t}' b JOIN '{rtree}' r ON b.\"{pk}\" = r.id "
                "WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?",
                (minx, maxx, miny, maxy),
            )
        else:
            rows = con.execute(f"SELECT {cols} FROM '{t}' b")
        out = []
        for blob, oid, typ, andamal, name in rows:
            geom = gpkg_geometry(blob)
            if geom is None or geom.is_empty:
                continue
            gx0, gy0, gx1, gy1 = geom.bounds
            if gx1 < minx or gx0 > maxx or gy1 < miny or gy0 > maxy:
                continue
            out.append({"geom": geom, "id": str(oid), "objekttypnr": typ,
                        "andamal": andamal, "name": name or ""})
        return out
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Catalogue and download
# ---------------------------------------------------------------------------

def parse_items(payload: object) -> list[dict]:
    """The usable municipality items of a STAC search page.

    Liveness: a FeatureCollection whose items carry a 4-digit id, an
    ``updated`` stamp and a dl1 zip asset with its size. Anything else is
    not this product, and raises ValueError.
    """
    if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
        raise ValueError("not a STAC FeatureCollection")
    features = payload.get("features")
    if not isinstance(features, list):
        raise ValueError("no features list")
    items = []
    for feat in features:
        kid = str(feat.get("id", ""))
        asset = (feat.get("assets") or {}).get("data") or {}
        href = asset.get("href") or ""
        size = asset.get("file:size")
        updated = (feat.get("properties") or {}).get("updated") or ""
        if (not _KOMMUN_ID.match(kid) or not href.startswith(_DL_HOST)
                or not href.endswith(".zip") or not isinstance(size, int)
                or size <= 0 or not updated):
            raise ValueError("item is not a municipality building file")
        items.append({"id": kid, "href": href, "size": size, "updated": updated})
    return items


async def search_items(client: httpx.AsyncClient,
                       bbox_wgs84: tuple[float, float, float, float]) -> list[dict]:
    """Every municipality item whose box meets the map (follows ``next``)."""
    base = lm_config.LANTMATERIET_CONFIG.stac_vektor_endpoint.rstrip("/")
    url: Optional[str] = f"{base}/collections/{cfg.LM_BUILDINGS_COLLECTION}/items"
    params: Optional[dict] = {"bbox": ",".join(f"{v:.6f}" for v in bbox_wgs84),
                              "limit": 100}
    items: list[dict] = []
    for _ in range(20):
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        payload = resp.json()
        items.extend(parse_items(payload))
        url = next((link.get("href") for link in payload.get("links") or []
                    if link.get("rel") == "next"), None)
        params = None
        if not url:
            break
    seen: dict[str, dict] = {}
    for item in items:
        seen.setdefault(item["id"], item)
    return list(seen.values())


def _cache_path(item: dict) -> Path:
    stamp = re.sub(r"[^0-9A-Za-z]", "", item["updated"])[:20]
    return CACHE_DIR / f"byggnad_kn{item['id']}_{stamp}.gpkg"


def _install(zip_path: Path, item: dict) -> Path:
    """Unpack, check and cache a downloaded municipality zip (worker thread)."""
    if zip_path.stat().st_size != item["size"]:
        raise ValueError("download size differs from the catalogue")
    target = _cache_path(item)
    tmp = target.with_name(f"{target.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if m.filename.lower().endswith(".gpkg")]
        if len(members) != 1:
            raise ValueError("zip does not hold one GeoPackage")
        with zf.open(members[0]) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    try:
        validate_gpkg(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(target)
    for old in CACHE_DIR.glob(f"byggnad_kn{item['id']}_*.gpkg"):
        if old != target:
            old.unlink(missing_ok=True)
    _evict_over_cap(keep=target)
    return target


def _evict_over_cap(keep: Path) -> None:
    try:
        files = sorted(CACHE_DIR.glob("*.gpkg"), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in files)
        cap = cfg.LM_BUILDINGS_CACHE_MAX_MB * 1024 * 1024
        for p in files:
            if total <= cap:
                break
            if p == keep:
                continue
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
    except OSError:
        pass


async def _download(client: httpx.AsyncClient, item: dict) -> Path:
    """The cached GeoPackage for ``item``, downloading it if needed."""
    cached = _cache_path(item)
    if cached.is_file():
        try:
            await asyncio.to_thread(validate_gpkg, cached)
            os.utime(cached)
            return cached
        except Exception:
            cached.unlink(missing_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Unique per call: two jobs fetching the same municipality at once must
    # not write, or delete, each other's download.
    zip_path = CACHE_DIR / f"byggnad_kn{item['id']}.{os.getpid()}.{uuid.uuid4().hex[:8]}.zip.part"
    try:
        async with client.stream("GET", item["href"], headers=get_basic_auth_header()) as resp:
            if resp.status_code in (401, 403):
                raise _AuthRefused(resp.status_code)
            resp.raise_for_status()
            with open(zip_path, "wb") as fh:
                async for chunk in resp.aiter_bytes(1 << 20):
                    fh.write(chunk)
        return await asyncio.to_thread(_install, zip_path, item)
    finally:
        zip_path.unlink(missing_ok=True)


async def _download_all(client: httpx.AsyncClient, items: list[dict]) -> list[Path]:
    """Parallel single attempt, then one serial retry for each failure."""
    sem = asyncio.Semaphore(cfg.LM_BUILDINGS_PARALLEL)

    async def one(item):
        async with sem:
            return await _download(client, item)

    results = await asyncio.gather(*(one(i) for i in items), return_exceptions=True)
    paths: list[Path] = []
    for item, res in zip(items, results):
        if isinstance(res, _AuthRefused):
            raise res
        if isinstance(res, BaseException):
            logger.warning(f"LM Byggnader: kommun {item['id']} failed "
                           f"({type(res).__name__}); retrying")
            await asyncio.sleep(RETRY_DELAY_S)
            res = await _download(client, item)  # raises on the second failure
        paths.append(res)
    return paths


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def _whole_buildings(records: Iterable[dict]) -> list[dict]:
    """One record per building id, its rows' outlines unioned (#604).

    Lantmäteriet stores one building as several rows under one
    ``objektidentitet``, every attribute equal: pieces of the roof outline
    (Hidinge nya kyrka is 63 + 645 + 33 m²). Keeping only the first row kept
    the 63 m² porch and dropped the church. About 7 % of ids have several
    rows (Lekeberg 1012 of 14 932, Karlstad 3311 of 59 453), and the first is
    not the largest in almost half of them. A row repeated with the same
    outline (one building read from two files) counts once. Parts that do
    not touch stay parts, and the caller places them one by one. First-seen
    id order is kept.
    """
    from shapely.ops import unary_union

    groups: dict[str, list[dict]] = {}
    for rec in records:
        groups.setdefault(rec["id"], []).append(rec)
    out: list[dict] = []
    for rows in groups.values():
        if len(rows) == 1:
            out.append(rows[0])
            continue
        geoms: list = []
        for row in rows:
            if not any(row["geom"].equals(g) for g in geoms):
                geoms.append(row["geom"])
        if len(geoms) == 1:
            out.append(rows[0])
            continue
        valid = [g if g.is_valid else g.buffer(0) for g in geoms]
        out.append(dict(rows[0], geom=unary_union(valid)))
    return out


def _to_wgs84_features(records: Iterable[dict], bbox_3006) -> tuple[list[dict], collections.Counter]:
    """GeoJSON building features (WGS84) in the osm_service schema."""
    from pyproj import Transformer
    from shapely import box
    from shapely import transform as shp_transform
    from shapely.geometry import mapping

    tr = Transformer.from_crs(cfg.LM_BUILDINGS_SRID, 4326, always_xy=True)

    def to_wgs(coords):
        import numpy as np
        x, y = tr.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y])

    clip = box(*bbox_3006)
    unknown: collections.Counter = collections.Counter()
    features: list[dict] = []
    for rec in _whole_buildings(records):
        geom = rec["geom"]
        if not geom.intersects(clip):
            continue
        parts = list(getattr(geom, "geoms", [geom]))
        btype, known = lm_building_type(rec["objekttypnr"], rec["andamal"], rec["name"])
        if not known:
            unknown[f"{rec['objekttypnr']}|{rec['andamal']}"] += 1
        for n, part in enumerate(parts):
            if part.geom_type != "Polygon" or part.area < cfg.LM_MIN_BUILDING_M2:
                continue
            wgs = shp_transform(part, to_wgs)
            features.append({
                "type": "Feature",
                "geometry": mapping(wgs),
                "properties": {
                    "osm_id": rec["id"] if n == 0 else f"{rec['id']}#{n + 1}",
                    "building_type": btype,
                    "height": 0,
                    "levels": "",
                    "name": rec["name"],
                    "material": "",
                    "roof_shape": "",
                    "source": "lantmateriet",
                    "lm_purpose": rec["andamal"] or "",
                    "lm_objekttypnr": rec["objekttypnr"],
                },
            })
    return features, unknown


async def fetch_lm_buildings(bbox_wgs84: tuple[float, float, float, float],
                             job=None) -> dict:
    """LM buildings over ``bbox_wgs84`` ``(west, south, east, north)`` as a
    GeoJSON FeatureCollection in the osm_service building schema.

    Zero buildings is a valid answer (an empty area). Any failure raises
    :class:`LantmaterietUnavailable` with fixed text.
    """
    auth = get_basic_auth_header()
    if not auth:
        raise LantmaterietUnavailable("no Lantmäteriet credentials")
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, cfg.LM_BUILDINGS_SRID, always_xy=True)
    w, s, e, n = bbox_wgs84
    xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
    bbox_3006 = (min(xs), min(ys), max(xs), max(ys))
    try:
        async with httpx.AsyncClient(timeout=cfg.LM_BUILDINGS_TIMEOUT_S,
                                     follow_redirects=True) as client:
            try:
                items = await search_items(client, bbox_wgs84)
            except Exception:  # noqa: BLE001 - one retry, then give up
                await asyncio.sleep(RETRY_DELAY_S)
                items = await search_items(client, bbox_wgs84)
            if not items:
                # A Swedish map always meets a municipality: an empty catalogue
                # answer is a broken service, not an empty area. Treated as a
                # failure, or the merge would drop every OSM building unflagged.
                raise ValueError("no municipality items")
            if job is not None:
                job.add_log(f"Lantmäteriet Byggnader: {len(items)} municipality file(s)")
            paths = await _download_all(client, items)
        records: list[dict] = []
        for path in paths:
            records.extend(await asyncio.to_thread(read_gpkg_buildings, path, bbox_3006))
        features, unknown = await asyncio.to_thread(_to_wgs84_features, records, bbox_3006)
    except _AuthRefused as exc:
        logger.warning(f"LM Byggnader refused ({exc.args[0]}): is the product ordered?")
        raise LantmaterietRefused("Lantmäteriet Byggnader refused the credentials") from None
    except LantmaterietUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - non-fatal by design
        logger.warning(f"LM Byggnader failed ({type(exc).__name__})")
        raise LantmaterietUnavailable("Lantmäteriet Byggnader download failed") from None
    if unknown:
        logger.warning(f"LM Byggnader: unknown purposes (generic prefab): {dict(unknown)}")
    return {
        "type": "FeatureCollection",
        "features": features,
        "lm_unknown_purposes": dict(unknown),
        "lm_municipalities": sorted(i["id"] for i in items),
    }


def merge_with_osm(lm_fc: dict, osm_fc: Optional[dict], sweden) -> tuple[dict, dict]:
    """LM buildings, plus the OSM buildings outside Sweden (owner, 2026-12-12).

    An OSM building is replaced when its centre is inside ``sweden`` (a
    shapely geometry, or None for "the whole map is Sweden") or it overlaps
    an LM building. Replaced OSM buildings lend the LM building they overlap
    most a name (when LM has none), a height, a church tag (Samfund), an
    airfield type (hangar, terminal, control tower: #424) and what a shop
    is (#578): its ``shop``, ``amenity`` and ``tourism`` tags, its ``power``
    tag (#624) and its OSM
    building type as ``osm_building_type``; a business building drawn in OSM
    as ``building=retail`` becomes ``retail``.
    #812: Lantmäteriet has no roofs on posts. The replaced ``building=roof``
    outlines clear of its buildings are in the collection's ``osm_roofs``,
    for the petrol stations' canopies, and not among the buildings. One that
    has the outline of a Lantmäteriet building names it (``lm_building``).
    Returns ``(FeatureCollection, stats)``.
    """
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    lm_feats = [dict(f, properties=dict(f["properties"])) for f in lm_fc.get("features") or []]
    lm_geoms = [shape(f["geometry"]) for f in lm_feats]
    tree = STRtree(lm_geoms)
    kept_osm: list[dict] = []
    replaced = 0
    roofs: list[dict] = []
    hints: dict[int, tuple[float, dict]] = {}
    for feat in (osm_fc or {}).get("features") or []:
        try:
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
        except Exception:
            continue
        props = feat.get("properties") or {}
        best_i, best_a = None, 0.0
        shared = 0.0                    # the most of an outline, its or theirs
        for i in tree.query(geom):
            area = geom.intersection(lm_geoms[int(i)]).area
            shared = max(shared, area / max(min(geom.area, lm_geoms[int(i)].area), 1e-15))
            if area > best_a:
                best_i, best_a = int(i), area
        in_sweden = sweden is None or sweden.contains(geom.representative_point())
        if best_i is None and not in_sweden:
            kept_osm.append(feat)
            continue
        replaced += 1
        if props.get("building_type") == "roof" and shared <= cfg.OSM_ROOF_MAX_OVERLAP:
            roofs.append(feat)
        elif props.get("building_type") == "roof" and best_i is not None and (
                best_a >= cfg.OSM_ROOF_SAME_OUTLINE * (geom.area + lm_geoms[best_i].area - best_a)):
            roofs.append(dict(feat, properties=dict(
                props, lm_building=lm_feats[best_i]["properties"]["osm_id"])))
        if best_i is not None and best_a > hints.get(best_i, (0.0, {}))[0]:
            hints[best_i] = (best_a, props)
    churches = 0
    airfield = 0
    shops = 0
    for i, (_, props) in hints.items():
        lm_props = lm_feats[i]["properties"]
        if not lm_props.get("name") and props.get("name"):
            lm_props["name"] = props["name"]
        if props.get("height"):
            lm_props["height"] = props["height"]
            lm_props["levels"] = props.get("levels", "")
        if (lm_props.get("lm_purpose") == cfg.LM_SAMFUND
                and str(props.get("building_type")) in cfg.OSM_CHURCH_TYPES
                and lm_props.get("building_type") != "church"):
            lm_props["building_type"] = "church"
            churches += 1
        if (str(props.get("building_type")) in cfg.OSM_AIRFIELD_TYPES
                and lm_props.get("building_type") != props["building_type"]):
            lm_props["building_type"] = props["building_type"]
            airfield += 1
        lent = [key for key in cfg.OSM_SHOP_TAGS if props.get(key) and not lm_props.get(key)]
        for key in lent:
            lm_props[key] = props[key]
        if str(props.get("building_type")) in cfg.OSM_SHOP_BUILDING_TYPES:
            lm_props["osm_building_type"] = props["building_type"]
            lent.append("building")
            if (props["building_type"] == "retail"
                    and lm_props.get("building_type") in cfg.LM_RETAIL_FROM_OSM_TYPES):
                lm_props["building_type"] = "retail"
        if lent:
            shops += 1
        # #624: what OSM says the building is for power (a dam's power
        # station is an outbuilding to Lantmäteriet).
        if props.get("power") and not lm_props.get("power"):
            lm_props["power"] = props["power"]
    by_type = collections.Counter(f["properties"]["building_type"] for f in lm_feats)
    stats = {
        "lm_buildings": len(lm_feats),
        "osm_replaced": replaced,
        "osm_kept_outside_sweden": len(kept_osm),
        "churches_from_osm": churches,
        "airfield_from_osm": airfield,
        "shops_from_osm": shops,
        "by_type": dict(by_type),
        "unknown_purposes": lm_fc.get("lm_unknown_purposes", {}),
    }
    return {"type": "FeatureCollection", "features": lm_feats + kept_osm,
            "osm_roofs": roofs}, stats
