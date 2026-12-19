"""Lantmäteriet's ``Blockig mark`` from a file the operator supplies (#422).

The app never downloads it: the operator orders Topografi 50 Nedladdning, vektor
on Geotorget and puts ``mark_sverige.gpkg`` or ``mark_sverige.zip`` in the folder
``USER_GEODATA_DIR`` names (config.user_geodata). On first use the ``Blockig
mark`` polygons are copied into a small cache (about 20 MB instead of 5.8 GB);
a run reads only the polygons near its map from there. A newer download (another
size or modification time) rebuilds the cache by itself.

Every outcome is a value, never an exception: a map is always built, and the
stones then follow the land-class rule alone. The five cases (issue #422):

=========================  ==============================================
``off``                    folder unset, or set and empty: one log line
``missing`` / ``invalid``  no such file, or not the expected file: a
                           warning naming the path looked at
``unreadable``             the file is there but cannot be read: degraded
``not_sweden``             not opened at all, nothing logged
``ok``                     read; ``polygons`` may be empty (none here)
=========================  ==============================================
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import user_geodata as cfg

logger = logging.getLogger(__name__)

# One cache build at a time in this process; two jobs that start together wait
# for the first build and then both read the cache.
_BUILD_LOCK = threading.Lock()

# GeoPackage geometry header: "GP", version, flags, srs_id (int32), envelope.
# Envelope size by the flags' indicator (bits 1-3), in bytes.
_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}


class BlockigUnreadable(Exception):
    """The source is there and is the expected kind of file, but reading it
    failed (damaged, truncated, locked)."""


class BlockigNotExpected(Exception):
    """The file is there but is not Topografi 50's mark GeoPackage."""


@dataclass
class BlockigResult:
    status: str                      # off | missing | invalid | unreadable | not_sweden | ok
    looked_at: Optional[str] = None  # the path the warning names
    source: Optional[str] = None     # the file read (gpkg or zip)
    polygons: list = field(default_factory=list)   # shapely, SWEREF 99 TM
    bare_rock: list = field(default_factory=list)  # Berg i dagen, the same
    cache_built: bool = False
    total_in_source: Optional[int] = None

    def summary(self) -> dict:
        """What metadata.json records. ``polygons`` 0 with status ``ok`` is
        "none here", told apart from "not loaded" (any other status)."""
        out = {"status": self.status, "used": self.status == "ok"}
        if self.status == "ok":
            out["polygons"] = len(self.polygons)
            out["hectares"] = round(sum(p.area for p in self.polygons) / 1e4, 2)
            out["bare_rock_polygons"] = len(self.bare_rock)
            out["bare_rock_hectares"] = round(sum(p.area for p in self.bare_rock) / 1e4, 2)
            out["source_file"] = Path(self.source).name if self.source else None
            if self.total_in_source is not None:
                out["polygons_in_file"] = self.total_in_source
        if self.status in ("missing", "invalid", "unreadable") and self.looked_at:
            out["looked_at"] = self.looked_at
        return out


def gpkg_geometry(blob: bytes):
    """A GeoPackage geometry blob as a shapely geometry, or None when empty."""
    from shapely import wkb

    if blob is None or len(blob) < 8 or blob[:2] != b"GP":
        raise ValueError("not a GeoPackage geometry")
    flags = blob[3]
    if flags & 0x10:                 # empty geometry
        return None
    envelope = _ENVELOPE_BYTES.get((flags >> 1) & 0x07)
    if envelope is None:
        raise ValueError("bad GeoPackage envelope indicator")
    return wkb.loads(bytes(blob[8 + envelope:]))


def find_source(folder: Path) -> tuple[Optional[Path], str]:
    """``(file, status)``: the GeoPackage or the zip in ``folder``.

    status ``off`` (empty folder), ``missing`` (folder gone, or neither file
    in it), ``found``."""
    if not folder.is_dir():
        return None, "missing"
    try:
        names = {p.name.lower(): p for p in folder.iterdir() if not p.name.startswith(".")}
    except OSError:
        return None, "missing"
    if not names:
        return None, "off"
    for wanted in (cfg.BLOCKIG_GPKG_NAME, cfg.BLOCKIG_ZIP_NAME):
        hit = names.get(wanted.lower())
        if hit is not None and hit.is_file():
            return hit, "found"
    return None, "missing"


def _cache_dir() -> Path:
    from config import OUTPUT_DIR
    return Path(OUTPUT_DIR) / cfg.BLOCKIG_CACHE_DIRNAME


def _stamp(source: Path) -> str:
    st = source.stat()
    return f"v{cfg.BLOCKIG_CACHE_VERSION}|{source.name}|{st.st_size}|{int(st.st_mtime)}"


def _read_cache_stamp(cache: Path) -> Optional[str]:
    if not cache.is_file():
        return None
    try:
        con = sqlite3.connect(f"file:{cache.as_posix()}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT value FROM meta WHERE key = 'stamp'").fetchone()
        finally:
            con.close()
        return row[0] if row else None
    except sqlite3.Error:
        return None


def _check_gpkg(con: sqlite3.Connection) -> None:
    """Raise BlockigNotExpected unless this is Topografi 50's mark GeoPackage."""
    try:
        row = con.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name = ?",
            (cfg.BLOCKIG_TABLE,),
        ).fetchone()
    except sqlite3.DatabaseError as exc:
        if "no such table" in str(exc):
            raise BlockigNotExpected("no gpkg_geometry_columns") from exc
        raise
    if row is None:
        raise BlockigNotExpected(f"no table {cfg.BLOCKIG_TABLE}")
    if int(row[0]) != cfg.BLOCKIG_SRS_ID:
        raise BlockigNotExpected(f"srs {row[0]}, expected {cfg.BLOCKIG_SRS_ID}")
    columns = {r[1] for r in con.execute(f"PRAGMA table_info({cfg.BLOCKIG_TABLE})")}
    if cfg.BLOCKIG_TYPE_COLUMN not in columns or "geom" not in columns:
        raise BlockigNotExpected("columns missing")


def _build_cache_from_gpkg(gpkg: Path, cache: Path, stamp: str) -> int:
    """Copy the Blockig mark polygons of ``gpkg`` into ``cache``; their count."""
    try:
        src = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error as exc:
        raise BlockigUnreadable("cannot open") from exc
    tmp = cache.with_name(cache.name + ".building")
    try:
        try:
            _check_gpkg(src)
        except BlockigNotExpected:
            raise
        except sqlite3.DatabaseError as exc:
            # "file is not a database" is a wrong file, anything else damage.
            if "not a database" in str(exc):
                raise BlockigNotExpected("not a SQLite file") from exc
            raise BlockigUnreadable("schema unreadable") from exc
        if tmp.exists():
            tmp.unlink()
        out = sqlite3.connect(tmp.as_posix())
        try:
            out.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            out.execute(
                "CREATE TABLE polys (id INTEGER PRIMARY KEY, typ INTEGER, minx REAL, "
                "miny REAL, maxx REAL, maxy REAL, wkb BLOB)"
            )
            count = 0
            rock_count = 0
            rows = src.execute(
                f"SELECT fid, {cfg.BLOCKIG_TYPE_COLUMN}, geom FROM {cfg.BLOCKIG_TABLE} "
                f"WHERE {cfg.BLOCKIG_TYPE_COLUMN} IN (?, ?)",
                (cfg.BLOCKIG_OBJEKTTYPNR, cfg.BERG_I_DAGEN_OBJEKTTYPNR),
            )
            batch = []
            for fid, typ, blob in rows:
                geom = gpkg_geometry(blob)
                if geom is None or geom.is_empty:
                    continue
                minx, miny, maxx, maxy = geom.bounds
                batch.append((int(fid), int(typ), minx, miny, maxx, maxy, geom.wkb))
                if int(typ) == cfg.BLOCKIG_OBJEKTTYPNR:
                    count += 1
                else:
                    rock_count += 1
                if len(batch) >= 2000:
                    out.executemany("INSERT INTO polys VALUES (?,?,?,?,?,?,?)", batch)
                    batch = []
            if batch:
                out.executemany("INSERT INTO polys VALUES (?,?,?,?,?,?,?)", batch)
            out.execute("CREATE INDEX polys_box ON polys (typ, minx, maxx, miny, maxy)")
            out.executemany("INSERT INTO meta VALUES (?, ?)", [
                ("stamp", stamp), ("count", str(count)), ("bare_rock_count", str(rock_count)),
                ("source", gpkg.name), ("built", time.strftime("%Y-%m-%dT%H:%M:%S")),
            ])
            out.commit()
        finally:
            out.close()
    except (BlockigNotExpected, BlockigUnreadable):
        tmp.unlink(missing_ok=True)
        raise
    except (sqlite3.Error, ValueError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise BlockigUnreadable("read failed") from exc
    finally:
        src.close()
    os.replace(tmp, cache)
    return count


def _extract_gpkg(zip_path: Path, work: Path) -> Path:
    """Stream the GeoPackage out of the Geotorget zip into ``work``."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            members = [i for i in z.infolist() if i.filename.lower().endswith(".gpkg")]
            if not members:
                raise BlockigNotExpected("no .gpkg in the zip")
            member = next(
                (i for i in members
                 if Path(i.filename).name.lower() == cfg.BLOCKIG_GPKG_NAME), members[0],
            )
            free = shutil.disk_usage(work).free
            if free < member.file_size * 1.05:
                raise BlockigUnreadable(
                    f"not enough free space to unpack ({member.file_size} bytes)"
                )
            target = work / "mark_sverige.unpacking.gpkg"
            with z.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
            return target
    except zipfile.BadZipFile as exc:
        raise BlockigNotExpected("not a zip") from exc
    except (BlockigNotExpected, BlockigUnreadable):
        raise
    except (OSError, EOFError, zipfile.LargeZipFile, RuntimeError) as exc:
        raise BlockigUnreadable("unpack failed") from exc


def ensure_cache(source: Path) -> tuple[Path, bool]:
    """``(cache, built)``: the cache for ``source``, built now if it is missing
    or was made from another file. Raises BlockigNotExpected or
    BlockigUnreadable."""
    work = _cache_dir()
    work.mkdir(parents=True, exist_ok=True)
    cache = work / cfg.BLOCKIG_CACHE_NAME
    stamp = _stamp(source)
    if _read_cache_stamp(cache) == stamp:
        return cache, False
    with _BUILD_LOCK:
        if _read_cache_stamp(cache) == stamp:
            return cache, False
        t0 = time.monotonic()
        if source.suffix.lower() == ".zip":
            logger.info(f"Blockig mark: unpacking {source.name} once to build its cache")
            gpkg = _extract_gpkg(source, work)
            try:
                count = _build_cache_from_gpkg(gpkg, cache, stamp)
            finally:
                gpkg.unlink(missing_ok=True)
        else:
            count = _build_cache_from_gpkg(source, cache, stamp)
        logger.info(
            f"Blockig mark: cache built from {source.name}, {count} polygon(s), "
            f"{time.monotonic() - t0:.0f} s"
        )
        return cache, True


def read_cache(cache: Path, bbox: tuple[float, float, float, float],
               typ: Optional[int] = None) -> tuple[list, int]:
    """``(polygons, total)``: the cached polygons of objekttypnr ``typ``
    (default Blockig mark) whose box meets ``bbox`` (minx, miny, maxx, maxy
    in SWEREF 99 TM), and how many Blockig mark polygons the cache holds."""
    if typ is None:
        typ = cfg.BLOCKIG_OBJEKTTYPNR
    from shapely import wkb

    minx, miny, maxx, maxy = bbox
    con = sqlite3.connect(f"file:{cache.as_posix()}?mode=ro", uri=True)
    try:
        total = int(con.execute("SELECT value FROM meta WHERE key = 'count'").fetchone()[0])
        rows = con.execute(
            "SELECT wkb FROM polys WHERE typ = ? AND maxx >= ? AND minx <= ? AND maxy >= ? "
            "AND miny <= ? ORDER BY id",
            (int(typ), minx, maxx, miny, maxy),
        ).fetchall()
    finally:
        con.close()
    return [wkb.loads(r[0]) for r in rows], total


def sweref_box(transformer, pad_m: float = 100.0) -> Optional[tuple[float, float, float, float]]:
    """The terrain rectangle in SWEREF 99 TM, grown by ``pad_m``."""
    try:
        x0, y0, x1, y1 = transformer.terrain_bounds_projected
        crs = str(getattr(transformer, "crs", "") or "").upper()
        if crs != cfg.BLOCKIG_CRS:
            from pyproj import Transformer

            t = Transformer.from_crs(crs, cfg.BLOCKIG_CRS, always_xy=True)
            xs, ys = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return (x0 - pad_m, y0 - pad_m, x1 + pad_m, y1 + pad_m)
    except Exception:  # noqa: BLE001 - no box, no file read
        logger.warning("Blockig mark: could not place the map in SWEREF 99 TM", exc_info=True)
        return None


def to_terrain_local(polygons: list, transformer) -> list:
    """SWEREF 99 TM polygons in terrain-local metres (x east, z north from
    the terrain's south-west corner), cut to the terrain."""
    import numpy as np
    import shapely
    from shapely.geometry import box

    if not polygons:
        return []
    x0, y0, x1, y1 = transformer.terrain_bounds_projected
    crs = str(getattr(transformer, "crs", "") or "").upper()
    reproject = None
    if crs != cfg.BLOCKIG_CRS:
        from pyproj import Transformer

        reproject = Transformer.from_crs(cfg.BLOCKIG_CRS, crs, always_xy=True)

    def shift(xy):
        if reproject is not None:
            px, py = reproject.transform(xy[:, 0], xy[:, 1])
            xy = np.column_stack([px, py])
        return xy - np.array([x0, y0])

    frame = box(0.0, 0.0, x1 - x0, y1 - y0)
    out = []
    for poly in polygons:
        local = shapely.transform(poly, shift)
        if not local.is_valid:
            local = shapely.make_valid(local)
        local = local.intersection(frame)
        if not local.is_empty and local.area > 0:
            out.append(local)
    return out


def load_blockig(
    country_codes, bbox_sweref: Optional[tuple[float, float, float, float]],
) -> BlockigResult:
    """The Blockig mark polygons around a map (SWEREF 99 TM box), whatever
    the folder holds. Never raises; see the module docstring for the cases."""
    codes = {str(c).upper() for c in (country_codes or [])}
    if cfg.BLOCKIG_COUNTRY not in codes:
        return BlockigResult("not_sweden")
    folder = cfg.user_geodata_dir()
    if folder is None:
        return BlockigResult("off")
    source, found = find_source(folder)
    if found == "off":
        return BlockigResult("off", looked_at=str(folder))
    if source is None:
        return BlockigResult(
            "missing",
            looked_at=str(folder / cfg.BLOCKIG_GPKG_NAME) + " or " + cfg.BLOCKIG_ZIP_NAME,
        )
    if bbox_sweref is None:
        return BlockigResult("unreadable", looked_at=str(source))
    try:
        cache, built = ensure_cache(source)
        polygons, total = read_cache(cache, bbox_sweref)
        bare_rock, _ = read_cache(cache, bbox_sweref, cfg.BERG_I_DAGEN_OBJEKTTYPNR)
    except BlockigNotExpected:
        logger.warning("Blockig mark: %s is not the expected file", source, exc_info=True)
        return BlockigResult("invalid", looked_at=str(source))
    except BlockigUnreadable:
        logger.warning("Blockig mark: %s could not be read", source, exc_info=True)
        return BlockigResult("unreadable", looked_at=str(source))
    except Exception:  # noqa: BLE001 - a map is always built
        logger.warning("Blockig mark: %s could not be read", source, exc_info=True)
        return BlockigResult("unreadable", looked_at=str(source))
    return BlockigResult(
        "ok", looked_at=str(source), source=str(source), polygons=polygons,
        bare_rock=bare_rock, cache_built=built, total_in_source=total,
    )


# --- Point sources (forest decoration phase 3) -------------------------------
#
# Single points (springs; boulders if a product ever holds them) from the
# Topografi files in the same folder, config.user_geodata.POINT_SOURCES. The
# same promises as Blockig mark: a value, never an exception; a cache built
# once per download; Topografi 10 before Topografi 50, per source.


class _TableMissing(Exception):
    """None of the matched files holds the table."""


@dataclass
class PointResult:
    name: str
    # off | not_sweden | no_source | missing | unreadable | ok
    status: str
    product: Optional[str] = None
    files: list = field(default_factory=list)       # names of the files read
    points: list = field(default_factory=list)      # (east, north), SWEREF 99 TM
    # One per point: the source's value column (a mast's height), else None.
    values: list = field(default_factory=list)
    total_in_source: Optional[int] = None
    tried: list = field(default_factory=list)       # (product, status) per table tried
    cache_built: bool = False

    def summary(self) -> dict:
        out = {"status": self.status, "used": self.status == "ok"}
        if self.status == "ok":
            out["product"] = self.product
            out["points"] = len(self.points)
            out["files"] = list(self.files)
            if self.total_in_source is not None:
                out["points_in_files"] = self.total_in_source
        if self.tried:
            out["tried"] = {p: s for p, s in self.tried}
        return out


def match_files(folder: Path, patterns) -> list[Path]:
    """The files under ``folder`` matching any of ``patterns`` (relative
    globs, case-insensitive), sorted by name; hidden names are skipped. A
    GeoPackage and the zip it came in: only the GeoPackage is kept."""
    import fnmatch

    found: dict[str, Path] = {}
    for pattern in patterns:
        sub, _, leaf = pattern.rpartition("/")
        base = folder / sub if sub else folder
        if not base.is_dir():
            continue
        try:
            entries = list(base.iterdir())
        except OSError:
            continue
        for p in entries:
            if p.name.startswith(".") or not p.is_file():
                continue
            if fnmatch.fnmatch(p.name.lower(), leaf.lower()):
                found[str(p).lower()] = p
    files = sorted(found.values(), key=lambda p: p.name.lower())
    gpkg_stems = {p.stem.lower() for p in files if p.suffix.lower() == ".gpkg"}
    return [p for p in files if not (p.suffix.lower() == ".zip" and p.stem.lower() in gpkg_stems)]


def _points_stamp(spec, files: list[Path]) -> str:
    parts = [f"v{cfg.POINT_CACHE_VERSION}", spec.table, str(spec.type_value),
             ",".join(spec.subtype_values), spec.value_column or ""]
    for f in files:
        st = f.stat()
        parts.append(f"{f.name}|{st.st_size}|{int(st.st_mtime)}")
    return "|".join(parts)


def _read_gpkg_points(gpkg: Path, spec) -> Optional[list[tuple]]:
    """The points of ``spec`` in ``gpkg`` as ``(east, north, value)`` in
    SWEREF 99 TM (``value``: the spec's value column, else None), or None
    when the file has no such table. Raises BlockigUnreadable on a damaged
    file."""
    try:
        con = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error as exc:
        raise BlockigUnreadable("cannot open") from exc
    try:
        try:
            row = con.execute(
                "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name = ?", (spec.table,),
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            if "no such table" in str(exc) or "not a database" in str(exc):
                return None
            raise BlockigUnreadable("schema unreadable") from exc
        if row is None:
            return None
        srs = int(row[0])
        columns = {r[1] for r in con.execute(f'PRAGMA table_info("{spec.table}")')}
        if spec.type_column not in columns or "geom" not in columns:
            return None
        # A file without the value column still gives its points.
        value = (f'"{spec.value_column}"'
                 if spec.value_column and spec.value_column in columns else "NULL")
        sql = f'SELECT geom, {value} FROM "{spec.table}" WHERE "{spec.type_column}" = ?'
        args: list = [spec.type_value]
        if spec.subtype_column:
            if spec.subtype_column not in columns:
                return None
            sql += f' AND "{spec.subtype_column}" IN ({",".join("?" * len(spec.subtype_values))})'
            args += list(spec.subtype_values)
        xy = []
        for blob, val in con.execute(sql, args):
            geom = gpkg_geometry(blob)
            if geom is None or geom.is_empty:
                continue
            pt = geom if geom.geom_type == "Point" else geom.representative_point()
            try:
                val = float(val) if val is not None else None
            except (TypeError, ValueError):
                val = None
            xy.append((float(pt.x), float(pt.y), val))
    except BlockigUnreadable:
        raise
    except (sqlite3.Error, ValueError) as exc:
        raise BlockigUnreadable("read failed") from exc
    finally:
        con.close()
    if xy and srs != cfg.POINT_SRS_ID:
        from pyproj import Transformer

        t = Transformer.from_crs(f"EPSG:{srs}", f"EPSG:{cfg.POINT_SRS_ID}", always_xy=True)
        xs, ys = t.transform([p[0] for p in xy], [p[1] for p in xy])
        xy = list(zip(map(float, xs), map(float, ys), [p[2] for p in xy]))
    return xy


def _zip_gpkgs(zip_path: Path, work: Path) -> list[Path]:
    """Every GeoPackage in ``zip_path``, unpacked into ``work``."""
    out = []
    try:
        with zipfile.ZipFile(zip_path) as z:
            for i, member in enumerate(m for m in z.infolist() if m.filename.lower().endswith(".gpkg")):
                if shutil.disk_usage(work).free < member.file_size * 1.05:
                    raise BlockigUnreadable("not enough free space to unpack")
                target = work / f"points.unpacking.{i}.gpkg"
                with z.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
                out.append(target)
    except zipfile.BadZipFile as exc:
        raise BlockigUnreadable("not a zip") from exc
    except BlockigUnreadable:
        for p in out:
            p.unlink(missing_ok=True)
        raise
    except (OSError, EOFError, RuntimeError) as exc:
        for p in out:
            p.unlink(missing_ok=True)
        raise BlockigUnreadable("unpack failed") from exc
    return out


def _build_points_cache(name: str, spec, files: list[Path]) -> tuple[Path, bool]:
    """``(cache, built)`` for ``spec`` over ``files``. Raises _TableMissing
    when no file holds the table, BlockigUnreadable on a damaged file."""
    import re

    work = _cache_dir()
    work.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"\W+", "_", spec.product.lower()).strip("_")
    cache = work / f"points_{name}_{slug}.sqlite"
    stamp = _points_stamp(spec, files)
    if _read_cache_stamp(cache) == stamp:
        return cache, False
    with _BUILD_LOCK:
        if _read_cache_stamp(cache) == stamp:
            return cache, False
        points: list[tuple] = []
        any_table = False
        for f in files:
            unpacked = _zip_gpkgs(f, work) if f.suffix.lower() == ".zip" else []
            try:
                for gpkg in unpacked or [f]:
                    got = _read_gpkg_points(gpkg, spec)
                    if got is not None:
                        any_table = True
                        points += got
            finally:
                for p in unpacked:
                    p.unlink(missing_ok=True)
        if not any_table:
            raise _TableMissing(spec.table)
        tmp = cache.with_name(cache.name + ".building")
        tmp.unlink(missing_ok=True)
        out = sqlite3.connect(tmp.as_posix())
        try:
            out.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            out.execute("CREATE TABLE pts (id INTEGER PRIMARY KEY, x REAL, y REAL, v REAL)")
            out.executemany("INSERT INTO pts (x, y, v) VALUES (?, ?, ?)", points)
            out.execute("CREATE INDEX pts_xy ON pts (x, y)")
            out.executemany("INSERT INTO meta VALUES (?, ?)", [
                ("stamp", stamp), ("count", str(len(points))),
                ("files", ",".join(f.name for f in files)),
            ])
            out.commit()
        finally:
            out.close()
        os.replace(tmp, cache)
        logger.info(f"{spec.product} {name} points: cache built from "
                    f"{len(files)} file(s), {len(points)} point(s)")
        return cache, True


def _read_points_cache(cache: Path, bbox) -> tuple[list, list, int]:
    minx, miny, maxx, maxy = bbox
    con = sqlite3.connect(f"file:{cache.as_posix()}?mode=ro", uri=True)
    try:
        total = int(con.execute("SELECT value FROM meta WHERE key = 'count'").fetchone()[0])
        rows = con.execute(
            "SELECT x, y, v FROM pts WHERE x BETWEEN ? AND ? AND y BETWEEN ? AND ? ORDER BY id",
            (minx, maxx, miny, maxy),
        ).fetchall()
    finally:
        con.close()
    return [(float(x), float(y)) for x, y, _ in rows], [v for _, _, v in rows], total


def load_points(name: str, country_codes,
                bbox_sweref: Optional[tuple[float, float, float, float]]) -> PointResult:
    """The points of source ``name`` (config.user_geodata.POINT_SOURCES)
    around a map. Never raises."""
    codes = {str(c).upper() for c in (country_codes or [])}
    if cfg.BLOCKIG_COUNTRY not in codes:
        return PointResult(name, "not_sweden")
    folder = cfg.user_geodata_dir()
    if folder is None:
        return PointResult(name, "off")
    specs = cfg.POINT_SOURCES.get(name) or ()
    if not specs:
        return PointResult(name, "no_source")
    if not folder.is_dir():
        return PointResult(name, "missing")
    tried: list = []
    for spec in specs:
        files = match_files(folder, spec.file_patterns)
        if not files:
            tried.append((spec.product, "missing"))
            sub = {p.rpartition("/")[0] for p in spec.file_patterns} - {""}
            for d in sub:
                there = [p.name for p in (folder / d).glob("*") if p.is_file()] \
                    if (folder / d).is_dir() else []
                if there:
                    logger.warning(
                        f"{spec.product} {name}: {folder / d} holds {len(there)} file(s) but "
                        f"none matches {', '.join(spec.file_patterns)}; not read")
            continue
        if bbox_sweref is None:
            tried.append((spec.product, "unreadable"))
            continue
        try:
            cache, built = _build_points_cache(name, spec, files)
            points, values, total = _read_points_cache(cache, bbox_sweref)
        except _TableMissing:
            tried.append((spec.product, "no_table"))
            continue
        except Exception:  # noqa: BLE001 - a map is always built
            logger.warning(f"{spec.product} {name} points could not be read", exc_info=True)
            tried.append((spec.product, "unreadable"))
            continue
        tried.append((spec.product, "ok"))
        return PointResult(name, "ok", product=spec.product, files=[f.name for f in files],
                           points=points, values=values, total_in_source=total, tried=tried,
                           cache_built=built)
    status = "unreadable" if any(s == "unreadable" for _, s in tried) else "missing"
    return PointResult(name, status, tried=tried)


def points_to_lonlat(points: list) -> list[tuple[float, float]]:
    """SWEREF 99 TM points as (lon, lat)."""
    if not points:
        return []
    from pyproj import Transformer

    t = Transformer.from_crs(cfg.BLOCKIG_CRS, "EPSG:4326", always_xy=True)
    lon, lat = t.transform([p[0] for p in points], [p[1] for p in points])
    return list(zip(map(float, lon), map(float, lat)))
