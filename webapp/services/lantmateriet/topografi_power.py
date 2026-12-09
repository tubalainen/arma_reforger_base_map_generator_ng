"""Swedish power lines from Lantmäteriet Topografi 50 Nedladdning, vektor (#370).

Topografi 50 is CC0 and free, but it is not a query API: it is an order on
Geotorget, delivered as one GeoPackage per theme. The project's order is
read with the Geotorget Nedladdning API (Basic Auth, the same API user):

    GET /geotorget/nedladdning/v1/{OrderID}                     the order
    GET /geotorget/nedladdning/v1/{OrderID}/leverans/latest     its delivery
    GET /geotorget/nedladdning/v1/{OrderID}/leverans/latest/files

Only the ``ledningar`` theme is downloaded, once per delivery, into
``output/.topografi_cache`` (kept by the startup sweep, like the Overpass
cache). A map reads its own box from that file. The OrderID comes from
``LANTMATERIET_TOPOGRAFI50_ORDER_ID``; without it there is no Swedish source
and nothing is degraded.

Layer ``ledningslinje``, attribute ``objekttypnr``: 1702 Kraftledning stam
(usually > 200 kV), 1703 Kraftledning region (25-200 kV), 1704 Kraftledning
fördelning (6-24 kV, only inside the mountain coverage area), 1707
Telefonledning (skipped). The product has no voltage figure and no masts:
the class comes from the type (``config.power_lines.TOPOGRAFI_TYPES``) and
poles are filled at the vanilla span.

Never logged or kept: the OrderID (it is in every URL), the download
``q=`` token, and the order's contact fields.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

from config.power_lines import TOPOGRAFI_MAX_BYTES, TOPOGRAFI_TIMEOUT_S, TOPOGRAFI_TYPES

logger = logging.getLogger(__name__)

API = "https://api.lantmateriet.se/geotorget/nedladdning/v1"
ORDER_ENV = "LANTMATERIET_TOPOGRAFI50_ORDER_ID"
THEME = "ledningar"
LAYER = "ledningslinje"
TIMEOUT_S = 120.0
MAX_DEPTH = 3


def order_id() -> str:
    return os.getenv(ORDER_ENV, "").strip()


def cache_dir() -> Path:
    from config.paths import BASE_DIR

    return BASE_DIR / "output" / ".topografi_cache"


class NotConfigured(Exception):
    """No order id or no credentials: Sweden has no national source."""


class NotSetUp(Exception):
    """An order id is set, but this Lantmäteriet account cannot read it
    (HTTP 401/403/404: the order is not on this account, or the API user has
    no access to Geotorget Nedladdning). A missing setup, not a failure:
    every user of the image orders Topografi 50 on their own account."""


class DeliveryGone(Exception):
    """The order's latest delivery cannot be downloaded any more (Geotorget
    keeps a delivery 14 days) or was cancelled or failed. The user starts a
    new delivery in Geotorget; see ``DELIVERY_GONE_HELP``."""


DELIVERY_GONE_HELP = (
    "Topografi 50: the order's latest delivery can no longer be downloaded (Geotorget keeps a "
    "delivery for 14 days) and none is cached. In Geotorget, log in as the API user, open "
    "Mitt konto -> Ärenden, find the Topografi 50 Nedladdning, vektor order and start a new "
    "delivery (or order the product again and put the new OrderID in "
    "LANTMATERIET_TOPOGRAFI50_ORDER_ID), then regenerate. Swedish power lines are "
    "OpenStreetMap's until then.")


def _check(r, gone_on_404: bool = False) -> None:
    if gone_on_404 and r.status_code in (404, 410):
        raise DeliveryGone()
    if r.status_code in (401, 403, 404):
        raise NotSetUp()
    r.raise_for_status()


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------

def _find_theme(client, base: str, entries: list, depth: int = 0) -> Optional[dict]:
    """The ``ledningar`` file entry among ``entries``, recursing into the
    ``application/json`` (sub-folder) entries."""
    for e in entries:
        title = str(e.get("title") or "").lower()
        if e.get("type") == "application/octet-stream" and title.startswith(THEME) \
                and title.endswith((".gpkg", ".zip")):
            return e
    if depth >= MAX_DEPTH:
        return None
    for e in entries:
        if e.get("type") == "application/json" and e.get("path"):
            r = client.get(base + e["path"])
            _check(r, gone_on_404=True)
            sub = r.json()
            if isinstance(sub, list):
                found = _find_theme(client, base, sub, depth + 1)
                if found:
                    return found
    return None


def _download(client, url: str, length: Optional[int], dest: Path, progress=None) -> None:
    """Stream ``url`` into ``dest`` (via a temp file), unzipping the one
    ``ledningar`` GeoPackage from a zip."""
    if length is not None and length > TOPOGRAFI_MAX_BYTES:
        raise RuntimeError("Topografi delivery file is larger than allowed")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    os.close(fd)
    tmp = Path(tmp)
    try:
        got = 0
        step = 25 * 1024 * 1024
        with client.stream("GET", url) as r:
            _check(r, gone_on_404=True)
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes():
                    got += len(chunk)
                    if got > TOPOGRAFI_MAX_BYTES:
                        raise RuntimeError("Topografi delivery file is larger than allowed")
                    f.write(chunk)
                    if progress and got // step != (got - len(chunk)) // step:
                        progress(f"Topografi 50: {got // (1024 * 1024)} MB downloaded")
        if zipfile.is_zipfile(tmp):
            with zipfile.ZipFile(tmp) as z:
                names = [n for n in z.namelist()
                         if Path(n).name.lower().startswith(THEME) and n.lower().endswith(".gpkg")]
                if len(names) != 1:
                    raise RuntimeError("Topografi zip holds no single ledningar GeoPackage")
                fd2, tmp2 = tempfile.mkstemp(dir=dest.parent, suffix=".part")
                os.close(fd2)
                with z.open(names[0]) as src, open(tmp2, "wb") as out:
                    while True:
                        b = src.read(1 << 20)
                        if not b:
                            break
                        out.write(b)
            tmp.unlink()
            tmp = Path(tmp2)
        with open(tmp, "rb") as f:
            if f.read(16) != b"SQLite format 3\x00":
                raise RuntimeError("Topografi file is not a GeoPackage")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def ensure_file(client=None, progress=None) -> tuple[Path, dict]:
    """The cached ``ledningar`` GeoPackage of the order's latest delivery,
    downloaded if the delivery changed. ``(path, info)``; ``info`` says
    whether a stale cached file was used. Raises ``NotConfigured`` without an
    order id or credentials, and on any failure when there is no cached file."""
    import httpx

    from services.lantmateriet.auth import get_authenticated_headers

    oid = order_id()
    headers = get_authenticated_headers()
    if not oid or "Authorization" not in headers:
        raise NotConfigured()
    folder = cache_dir()
    dest = folder / "ledningar.gpkg"
    meta_path = folder / "ledningar.json"
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    own = client is None
    if own:
        client = httpx.Client(timeout=TIMEOUT_S, follow_redirects=True, headers=headers)
    base = f"{API}/{oid}"
    try:
        r = client.get(f"{base}/leverans/latest")
        _check(r)
        lev = r.json()
        if lev.get("status") in ("MAKULERAD", "MISSLYCKAD"):
            raise DeliveryGone()
        if lev.get("status") != "LYCKAD":
            raise RuntimeError("Topografi delivery is not ready")
        stamp = {"delivery": lev.get("objektidentitet"), "created": lev.get("skapad")}
        if dest.is_file() and {k: meta.get(k) for k in stamp} == stamp:
            return dest, {"stale": False, "delivered": stamp["created"]}
        r = client.get(f"{base}/leverans/latest/files")
        _check(r, gone_on_404=True)
        entries = r.json()
        entry = _find_theme(client, base, entries if isinstance(entries, list) else [])
        if entry is None:
            raise RuntimeError("Topografi delivery has no ledningar file")
        if progress:
            size = entry.get("displaySize") or "unknown size"
            progress(f"Topografi 50: downloading the power-line file ({size}), once per delivery")
        _download(client, base + entry["path"], entry.get("length"), dest, progress)
        meta = dict(stamp, file=str(entry.get("title")), bytes=dest.stat().st_size)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return dest, {"stale": False, "delivered": stamp["created"]}
    except NotConfigured:
        raise
    except Exception as e:  # noqa: BLE001 - fall back on the cached file
        if dest.is_file() and meta.get("delivery"):
            logger.warning(f"Topografi delivery could not be read ({type(e).__name__}); "
                           "using the cached file")
            return dest, {"stale": True, "delivered": meta.get("created")}
        raise
    finally:
        if own:
            client.close()


# ---------------------------------------------------------------------------
# GeoPackage reading (sqlite3; no GDAL vector driver in the image)
# ---------------------------------------------------------------------------

_ENVELOPE = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


def gpkg_geometry(blob: bytes):
    """A shapely geometry from a GeoPackage geometry blob (header + WKB)."""
    from shapely import wkb

    if not blob or blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry")
    flags = blob[3]
    env = _ENVELOPE.get((flags >> 1) & 0x07)
    if env is None:
        raise ValueError("bad envelope flag")
    if flags & 0x10:          # empty geometry
        return None
    return wkb.loads(bytes(blob[8 + env:]))


def _layer(con) -> tuple[str, str, int]:
    """``(table, geometry column, srs id)`` of the ledningslinje layer."""
    rows = con.execute(
        "SELECT c.table_name, g.column_name, g.srs_id FROM gpkg_contents c "
        "JOIN gpkg_geometry_columns g ON g.table_name = c.table_name "
        "WHERE c.data_type = 'features'").fetchall()
    for table, col, srs in rows:
        if table.lower() == LAYER or table.lower().endswith("_" + LAYER) or table.lower().endswith(LAYER):
            return table, col, int(srs)
    raise RuntimeError("Topografi file has no ledningslinje layer")


def _extent(con, table: str):
    row = con.execute("SELECT min_x, min_y, max_x, max_y FROM gpkg_contents WHERE table_name = ?",
                      (table,)).fetchone()
    return row if row and None not in row else None


def read_lines(path: Path, bbox: dict) -> tuple[list, dict]:
    """``(features, info)``: the Topografi power lines crossing ``bbox``
    (WGS84) as OSM-like features. ``info["covered"]`` is False when the
    file's extent misses the box (an order for another län)."""
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform

    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        table, col, srs = _layer(con)
        to_file = Transformer.from_crs("EPSG:4326", f"EPSG:{srs}", always_xy=True)
        to_wgs = Transformer.from_crs(f"EPSG:{srs}", "EPSG:4326", always_xy=True)
        xs, ys = to_file.transform(
            [bbox["west"], bbox["east"], bbox["west"], bbox["east"]],
            [bbox["south"], bbox["south"], bbox["north"], bbox["north"]])
        area = box(min(xs), min(ys), max(xs), max(ys))
        ext = _extent(con, table)
        if ext is not None and not area.intersects(box(*ext)):
            return [], {"covered": False}
        cols = {r[1].lower(): r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}
        if "objekttypnr" not in cols:
            raise RuntimeError("Topografi ledningslinje has no objekttypnr")
        rtree = f"rtree_{table}_{col}"
        has_rtree = con.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (rtree,)).fetchone()
        sel = f'SELECT t."{col}", t."{cols["objekttypnr"]}" FROM "{table}" t'
        if has_rtree:
            sel += (f' JOIN "{rtree}" r ON r.id = t.fid WHERE r.maxx >= ? AND r.minx <= ? '
                    "AND r.maxy >= ? AND r.miny <= ?")
            rows = con.execute(sel, (area.bounds[0], area.bounds[2], area.bounds[1], area.bounds[3]))
        else:
            rows = con.execute(sel)
        out = []
        for blob, nr in rows:
            kind = TOPOGRAFI_TYPES.get(int(nr) if nr is not None else -1)
            if kind is None:
                continue
            g = gpkg_geometry(blob)
            if g is None or g.is_empty or not g.intersects(area):
                continue
            g = transform(lambda x, y, z=None: to_wgs.transform(x, y), g)
            parts = getattr(g, "geoms", [g])
            for p in parts:
                if p.geom_type != "LineString" or len(p.coords) < 2:
                    continue
                coords = [list(c[:2]) for c in mapping(p)["coordinates"]]
                out.append({
                    "type": "Feature",
                    "geometry": {"type": "LineString", "coordinates": coords},
                    "properties": {
                        "power": "line", "voltage": str(kind["voltage"]),
                        "cables": str(kind["cables"]),
                        "national_source": "lantmateriet", "lm_objekttypnr": int(nr),
                        "osm_id": None, "supports": [False] * len(coords),
                    },
                })
        return out, {"covered": True}
    finally:
        con.close()


async def fetch_topografi(bbox: dict, progress=None) -> tuple[list, dict]:
    """``(features, status)``. Raises ``NotConfigured`` when Sweden has no
    source, ``NotSetUp`` when the account cannot read the order, and anything
    else when the configured source failed. The download and the read run
    off the event loop, within ``TOPOGRAFI_TIMEOUT_S``."""
    import asyncio

    def work():
        path, info = ensure_file(progress=progress)
        feats, cov = read_lines(path, bbox)
        return feats, info, cov

    feats, info, cov = await asyncio.wait_for(asyncio.to_thread(work), TOPOGRAFI_TIMEOUT_S)
    if not cov["covered"]:
        return [], {"fetched": False, "reason": "outside the order's area"}
    status = {"fetched": True, "ways": len(feats)}
    if info.get("stale"):
        status["stale"] = True
    if info.get("delivered"):
        status["delivered"] = str(info["delivered"])[:10]
    return feats, status
