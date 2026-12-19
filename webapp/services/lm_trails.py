"""Paths and tractor roads from Lantmäteriet Topografi 50 as road features (#635).

The rules and the measurements are in ``config.lm_trails``. Two parts:

* :func:`load_trails` reads the lines around a map from the operator's
  ``kommunikation_sverige`` file (``config.user_geodata.user_geodata_dir``)
  through a small cache, the way ``services.user_geodata`` reads Blockig
  mark. It returns a value for every state of the folder and never raises.
* :func:`trail_road_features` keeps what OSM does not have, joins each piece
  to the OSM way it left, and returns OSM-shaped road features. From there
  on a Lantmäteriet path is a ``highway=path`` like any other: classified,
  stitched, bedded, painted, kept clear of trees and written as a spline by
  the same code.

Coordinates in the cache and in this module's geometry are SWEREF 99 TM
(EPSG:3006), which is metres, so the 15 m rule is a plain distance.
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import lm_trails as cfg
from config import user_geodata as geodata_cfg

logger = logging.getLogger(__name__)


class TrailsUnreadable(Exception):
    """The file is there but its lines could not be read."""


class TrailsNotExpected(Exception):
    """The file is not Topografi 50's kommunikation GeoPackage."""


@dataclass
class TrailLine:
    fid: int
    typ: int                 # objekttypnr, a key of LM_TRAIL_TYPES
    execution: str           # vagutforande
    line: object             # shapely LineString, SWEREF 99 TM


@dataclass
class TrailResult:
    # not_sweden | off | missing | invalid | unreadable | ok
    status: str
    looked_at: Optional[str] = None
    lines: list = field(default_factory=list)       # TrailLine
    total_in_source: Optional[int] = None
    cache_built: bool = False

    def summary(self) -> dict:
        out = {"status": self.status, "used": self.status == "ok"}
        if self.status == "ok":
            out["product"] = cfg.LM_TRAILS_PRODUCT
            out["file"] = Path(self.looked_at).name if self.looked_at else None
            out["lines_on_map"] = len(self.lines)
            if self.total_in_source is not None:
                out["lines_in_file"] = self.total_in_source
        return out


# --- the file and its cache ---------------------------------------------------


def find_source(folder: Path) -> tuple[Optional[Path], str]:
    """``(file, status)``: ``off`` (an empty folder), ``missing`` (no folder,
    or neither name in it), ``found``."""
    if not folder.is_dir():
        return None, "missing"
    try:
        names = {p.name.lower(): p for p in folder.iterdir() if not p.name.startswith(".")}
    except OSError:
        return None, "missing"
    if not names:
        return None, "off"
    for wanted in (cfg.LM_TRAILS_GPKG_NAME, cfg.LM_TRAILS_ZIP_NAME):
        hit = names.get(wanted.lower())
        if hit is not None and hit.is_file():
            return hit, "found"
    return None, "missing"


def _cache_path() -> Path:
    from config import OUTPUT_DIR

    return Path(OUTPUT_DIR) / geodata_cfg.BLOCKIG_CACHE_DIRNAME / cfg.LM_TRAILS_CACHE_NAME


def _stamp(source: Path) -> str:
    st = source.stat()
    types = ",".join(str(t) for t in sorted(cfg.LM_TRAIL_TYPES))
    return f"v{cfg.LM_TRAILS_CACHE_VERSION}|{types}|{source.name}|{st.st_size}|{int(st.st_mtime)}"


def _cache_stamp(cache: Path) -> Optional[str]:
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
    try:
        row = con.execute(
            "SELECT srs_id FROM gpkg_geometry_columns WHERE table_name = ?",
            (cfg.LM_TRAILS_TABLE,),
        ).fetchone()
    except sqlite3.DatabaseError as exc:
        if "no such table" in str(exc):
            raise TrailsNotExpected("no gpkg_geometry_columns") from exc
        raise
    if row is None:
        raise TrailsNotExpected(f"no table {cfg.LM_TRAILS_TABLE}")
    if int(row[0]) != cfg.LM_TRAILS_SRS_ID:
        raise TrailsNotExpected(f"srs {row[0]}, expected {cfg.LM_TRAILS_SRS_ID}")
    columns = {r[1] for r in con.execute(f"PRAGMA table_info({cfg.LM_TRAILS_TABLE})")}
    wanted = {cfg.LM_TRAILS_TYPE_COLUMN, cfg.LM_TRAILS_EXECUTION_COLUMN, "geom"}
    if not wanted <= columns:
        raise TrailsNotExpected("columns missing")


def _build_cache(gpkg: Path, cache: Path, stamp: str) -> int:
    """Copy the trail lines of ``gpkg`` into ``cache``; their count."""
    from services.user_geodata import gpkg_geometry

    try:
        src = sqlite3.connect(f"file:{gpkg.as_posix()}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error as exc:
        raise TrailsUnreadable("cannot open") from exc
    tmp = cache.with_name(cache.name + ".building")
    try:
        try:
            _check_gpkg(src)
        except TrailsNotExpected:
            raise
        except sqlite3.DatabaseError as exc:
            if "not a database" in str(exc):
                raise TrailsNotExpected("not a SQLite file") from exc
            raise TrailsUnreadable("schema unreadable") from exc
        tmp.unlink(missing_ok=True)
        out = sqlite3.connect(tmp.as_posix())
        try:
            out.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            out.execute(
                "CREATE TABLE lines (id INTEGER PRIMARY KEY, typ INTEGER, execution TEXT, "
                "minx REAL, miny REAL, maxx REAL, maxy REAL, wkb BLOB)"
            )
            marks = ",".join("?" for _ in cfg.LM_TRAIL_TYPES)
            rows = src.execute(
                f"SELECT fid, {cfg.LM_TRAILS_TYPE_COLUMN}, {cfg.LM_TRAILS_EXECUTION_COLUMN}, geom "
                f"FROM {cfg.LM_TRAILS_TABLE} WHERE {cfg.LM_TRAILS_TYPE_COLUMN} IN ({marks})",
                tuple(sorted(cfg.LM_TRAIL_TYPES)),
            )
            count = 0
            batch = []
            for fid, typ, execution, blob in rows:
                geom = gpkg_geometry(blob)
                if geom is None or geom.is_empty:
                    continue
                minx, miny, maxx, maxy = geom.bounds
                batch.append((int(fid), int(typ), execution or "", minx, miny, maxx, maxy,
                              zlib.compress(geom.wkb, 1)))
                count += 1
                if len(batch) >= 5000:
                    out.executemany("INSERT INTO lines VALUES (?,?,?,?,?,?,?,?)", batch)
                    batch = []
            if batch:
                out.executemany("INSERT INTO lines VALUES (?,?,?,?,?,?,?,?)", batch)
            out.execute("CREATE INDEX lines_box ON lines (minx, maxx, miny, maxy)")
            out.executemany("INSERT INTO meta VALUES (?, ?)", [
                ("stamp", stamp), ("count", str(count)), ("source", gpkg.name),
                ("built", time.strftime("%Y-%m-%dT%H:%M:%S")),
            ])
            out.commit()
        finally:
            out.close()
    except (TrailsNotExpected, TrailsUnreadable):
        tmp.unlink(missing_ok=True)
        raise
    except (sqlite3.Error, ValueError, OSError, zlib.error) as exc:
        tmp.unlink(missing_ok=True)
        raise TrailsUnreadable("read failed") from exc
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
                raise TrailsNotExpected("no .gpkg in the zip")
            member = next(
                (i for i in members
                 if Path(i.filename).name.lower() == cfg.LM_TRAILS_GPKG_NAME), members[0],
            )
            if shutil.disk_usage(work).free < member.file_size * 1.05:
                raise TrailsUnreadable(
                    f"not enough free space to unpack ({member.file_size} bytes)"
                )
            target = work / "kommunikation_sverige.unpacking.gpkg"
            with z.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
            return target
    except zipfile.BadZipFile as exc:
        raise TrailsNotExpected("not a zip") from exc
    except (TrailsNotExpected, TrailsUnreadable):
        raise
    except (OSError, EOFError, zipfile.LargeZipFile, RuntimeError) as exc:
        raise TrailsUnreadable("unpack failed") from exc


def ensure_cache(source: Path) -> tuple[Path, bool]:
    """``(cache, built)``: the cache for ``source``, built now when it is
    missing or was made from another file."""
    from services.user_geodata import _BUILD_LOCK

    cache = _cache_path()
    cache.parent.mkdir(parents=True, exist_ok=True)
    stamp = _stamp(source)
    if _cache_stamp(cache) == stamp:
        return cache, False
    with _BUILD_LOCK:
        if _cache_stamp(cache) == stamp:
            return cache, False
        t0 = time.monotonic()
        if source.suffix.lower() == ".zip":
            logger.info(f"Lantmäteriet trails: unpacking {source.name} once to build its cache")
            gpkg = _extract_gpkg(source, cache.parent)
            try:
                count = _build_cache(gpkg, cache, stamp)
            finally:
                gpkg.unlink(missing_ok=True)
        else:
            count = _build_cache(source, cache, stamp)
        logger.info(
            f"Lantmäteriet trails: cache built from {source.name}, {count} line(s), "
            f"{time.monotonic() - t0:.0f} s"
        )
        return cache, True


def read_cache(cache: Path, box: tuple[float, float, float, float]) -> tuple[list, int]:
    """``(lines, total)``: the cached lines whose box meets ``box`` (minx,
    miny, maxx, maxy in SWEREF 99 TM) as :class:`TrailLine`, one per line
    part, and how many lines the cache holds."""
    from shapely import wkb

    minx, miny, maxx, maxy = box
    con = sqlite3.connect(f"file:{cache.as_posix()}?mode=ro", uri=True)
    try:
        total = int(con.execute("SELECT value FROM meta WHERE key = 'count'").fetchone()[0])
        rows = con.execute(
            "SELECT id, typ, execution, wkb FROM lines WHERE maxx >= ? AND minx <= ? "
            "AND maxy >= ? AND miny <= ? ORDER BY id",
            (minx, maxx, miny, maxy),
        ).fetchall()
    finally:
        con.close()
    out = []
    for fid, typ, execution, blob in rows:
        geom = wkb.loads(zlib.decompress(blob))
        for part in getattr(geom, "geoms", [geom]):
            if part.geom_type == "LineString" and len(part.coords) >= 2:
                out.append(TrailLine(int(fid), int(typ), execution or "", part))
    return out, total


def sweref_box(bbox: dict, pad_m: float = 50.0) -> tuple[float, float, float, float]:
    """A WGS84 ``bbox`` (west/south/east/north) as a box in SWEREF 99 TM,
    grown by ``pad_m``."""
    from pyproj import Transformer

    t = Transformer.from_crs("EPSG:4326", cfg.LM_TRAILS_CRS, always_xy=True)
    xs, ys = t.transform(
        [bbox["west"], bbox["east"], bbox["west"], bbox["east"]],
        [bbox["south"], bbox["south"], bbox["north"], bbox["north"]],
    )
    return (min(xs) - pad_m, min(ys) - pad_m, max(xs) + pad_m, max(ys) + pad_m)


def _map_frame(bbox: dict):
    """The map's WGS84 box as a polygon in SWEREF 99 TM (its four corners:
    the box is not square to the grid away from the central meridian)."""
    from pyproj import Transformer
    from shapely.geometry import Polygon

    t = Transformer.from_crs("EPSG:4326", cfg.LM_TRAILS_CRS, always_xy=True)
    xs, ys = t.transform(
        [bbox["west"], bbox["east"], bbox["east"], bbox["west"]],
        [bbox["south"], bbox["south"], bbox["north"], bbox["north"]],
    )
    return Polygon(list(zip(xs, ys)))


def load_trails(country_codes, bbox: Optional[dict]) -> TrailResult:
    """The Topografi 50 trail lines around a map (WGS84 ``bbox``), whatever
    the folder holds. Never raises."""
    codes = {str(c).upper() for c in (country_codes or [])}
    if cfg.LM_TRAILS_COUNTRY not in codes:
        return TrailResult("not_sweden")
    folder = geodata_cfg.user_geodata_dir()
    if folder is None:
        return TrailResult("off")
    source, found = find_source(folder)
    if found == "off":
        return TrailResult("off", looked_at=str(folder))
    if source is None:
        return TrailResult(
            "missing",
            looked_at=str(folder / cfg.LM_TRAILS_GPKG_NAME) + " or " + cfg.LM_TRAILS_ZIP_NAME,
        )
    try:
        cache, built = ensure_cache(source)
        lines, total = read_cache(cache, sweref_box(bbox))
    except TrailsNotExpected:
        logger.warning("Lantmäteriet trails: %s is not the expected file", source, exc_info=True)
        return TrailResult("invalid", looked_at=str(source))
    except Exception:  # noqa: BLE001 - a map is always built
        logger.warning("Lantmäteriet trails: %s could not be read", source, exc_info=True)
        return TrailResult("unreadable", looked_at=str(source))
    return TrailResult("ok", looked_at=str(source), lines=lines,
                       total_in_source=total, cache_built=built)


# --- what OSM does not have ---------------------------------------------------


def _osm_lines_tm(road_features: Optional[dict], with_joinable: bool = False):
    """Every OSM road line of ``road_features`` (WGS84) in SWEREF 99 TM.
    With ``with_joinable``, ``(lines, joinable)``: a cut end is not carried
    on to a motorway or trunk road, nor to a way on a bridge or in a tunnel
    (the path passes under or over it there, it does not meet it)."""
    import numpy as np
    import shapely
    from pyproj import Transformer
    from shapely.geometry import LineString

    to_tm = Transformer.from_crs("EPSG:4326", cfg.LM_TRAILS_CRS, always_xy=True)
    out, joinable = [], []
    for feature in (road_features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if geom.get("type") == "LineString":
            parts = [coords]
        elif geom.get("type") == "MultiLineString":
            parts = list(coords)
        else:
            continue
        props = feature.get("properties") or {}
        ok = (
            props.get("highway") not in cfg.LM_TRAILS_NO_JOIN_HIGHWAYS
            and props.get("bridge") in (None, "", "no")
            and props.get("tunnel") in (None, "", "no")
        )
        for part in parts:
            if len(part) < 2:
                continue
            line = LineString([(float(c[0]), float(c[1])) for c in part])
            out.append(shapely.transform(
                line, lambda a: np.column_stack(to_tm.transform(a[:, 0], a[:, 1])),
            ))
            joinable.append(ok)
    return (out, joinable) if with_joinable else out


def _polygons_tm(features: Optional[dict], grow_m: float = 0.0) -> list:
    """The polygons of ``features`` (WGS84) in SWEREF 99 TM, grown by
    ``grow_m``; lines and points are skipped, a broken ring is repaired."""
    import numpy as np
    import shapely
    from pyproj import Transformer
    from shapely.geometry import shape

    to_tm = Transformer.from_crs("EPSG:4326", cfg.LM_TRAILS_CRS, always_xy=True)
    out = []
    for feature in (features or {}).get("features") or []:
        geom = feature.get("geometry") or {}
        if geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            poly = shapely.transform(
                shape(geom), lambda a: np.column_stack(to_tm.transform(a[:, 0], a[:, 1])),
            )
            if not poly.is_valid:
                poly = poly.buffer(0)
            if grow_m:
                poly = poly.buffer(grow_m)
        except Exception:
            continue
        if not poly.is_empty:
            out.append(poly)
    return out


def new_pieces(
    line, near, osm_tree, osm_lines, joinable=None, blocked=None,
) -> list[tuple[list, float, int]]:
    """The parts of ``line`` (SWEREF 99 TM) outside ``near`` (the OSM ways
    grown by LM_TRAILS_NEAR_OSM_M) and outside ``blocked`` (buildings, open
    water), each at least LM_TRAILS_MIN_PIECE_M long, as ``(coords, length_m,
    joined_ends)``. An end that lies where the line came near an OSM way is
    carried on to the nearest point of that way, so the piece joins the
    network instead of stopping short of it (not to a way ``joinable`` says
    no for); ``length_m`` is the piece's own length, without those joints."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    rest = line if near is None else line.difference(near)
    if blocked is not None and not rest.is_empty:
        rest = rest.difference(blocked)
    pieces = []
    for part in getattr(rest, "geoms", [rest]):
        if part.is_empty or part.geom_type != "LineString":
            continue
        if part.length < cfg.LM_TRAILS_MIN_PIECE_M:
            continue
        coords = [(float(x), float(y)) for x, y in part.coords]
        joined = 0
        if osm_tree is not None:
            for at_start in (True, False):
                end = Point(coords[0] if at_start else coords[-1])
                nearest = int(osm_tree.nearest(end))
                way = osm_lines[nearest]
                if way.distance(end) > cfg.LM_TRAILS_JOIN_M:
                    continue
                if joinable is not None and not joinable[nearest]:
                    continue
                onto = nearest_points(way, end)[0]
                joint = (float(onto.x), float(onto.y))
                if at_start:
                    coords.insert(0, joint)
                else:
                    coords.append(joint)
                joined += 1
        pieces.append((coords, float(part.length), joined))
    return pieces


def trail_road_features(
    lines: list, road_features: Optional[dict], bbox: dict,
    buildings: Optional[dict] = None, water: Optional[dict] = None,
) -> tuple[list[dict], dict]:
    """``(features, stats)``: the Lantmäteriet lines OSM does not have, as
    WGS84 road features shaped like ``osm_service``'s, and what was kept and
    dropped per type (metres).

    ``lines`` are :class:`TrailLine` in SWEREF 99 TM; ``road_features`` the
    OSM roads of the map (WGS84), every class. A line is cut to the map's
    box first: outside it there is no OSM to compare with.

    Topografi 50 is drawn for 1:50 000, so a line can clip the corner of a
    house or the edge of a lake that OSM has mapped exactly. A line is cut at
    ``buildings`` (grown by LM_TRAILS_BUILDING_CLEAR_M) and at the polygons
    of ``water`` (a line Lantmäteriet marks as a bridge is not cut at water);
    a stream, which is a line, is not in the way: a path fords it (#628)."""
    import shapely
    from pyproj import Transformer
    from shapely.strtree import STRtree

    stats = {
        "near_osm_m": cfg.LM_TRAILS_NEAR_OSM_M,
        "min_piece_m": cfg.LM_TRAILS_MIN_PIECE_M,
        "pieces": 0, "length_m": 0.0, "joined_ends": 0, "by_type": {},
    }
    if not lines:
        return [], stats
    frame = _map_frame(bbox)
    osm_lines, joinable = _osm_lines_tm(road_features, with_joinable=True)
    osm_tree = STRtree(osm_lines) if osm_lines else None
    houses = _polygons_tm(buildings, cfg.LM_TRAILS_BUILDING_CLEAR_M)
    lakes = _polygons_tm(water)
    no_houses = shapely.union_all(houses) if houses else None
    no_houses_no_water = shapely.union_all(houses + lakes) if houses or lakes else None
    near = (
        shapely.union_all([g.buffer(cfg.LM_TRAILS_NEAR_OSM_M) for g in osm_lines])
        if osm_lines else None
    )
    to_wgs = Transformer.from_crs(cfg.LM_TRAILS_CRS, "EPSG:4326", always_xy=True)
    features: list[dict] = []
    for item in lines:
        name = cfg.LM_TRAIL_TYPES.get(item.typ)
        if name is None:
            continue
        inside = item.line.intersection(frame)
        entry = stats["by_type"].setdefault(
            name, {"in_file_m": 0.0, "added_m": 0.0, "pieces": 0})
        index = 0
        for part in getattr(inside, "geoms", [inside]):
            if part.is_empty or part.geom_type != "LineString":
                continue
            entry["in_file_m"] += part.length
            blocked = (
                no_houses if item.execution in cfg.LM_TRAILS_BRIDGE_VALUES
                else no_houses_no_water
            )
            for coords, inner, joined in new_pieces(
                part, near, osm_tree, osm_lines, joinable, blocked,
            ):
                xs, ys = to_wgs.transform([c[0] for c in coords], [c[1] for c in coords])
                props = {
                    # Negative: no OSM id is, and one line's pieces differ.
                    "osm_id": -(item.fid * 100 + index),
                    "highway": cfg.LM_TRAILS_HIGHWAY,
                    "surface": cfg.LM_TRAILS_SURFACE,
                    "width": "",
                    "name": "",
                    "bridge": "yes" if item.execution in cfg.LM_TRAILS_BRIDGE_VALUES else "no",
                    "tunnel": "yes" if item.execution in cfg.LM_TRAILS_TUNNEL_VALUES else "no",
                    "lanes": "",
                    "footway": "", "tracktype": "", "service": "",
                    "oneway": "", "lit": "", "motorroad": "", "ref": "",
                    "source": cfg.LM_TRAILS_SOURCE,
                    "lm_type": name,
                    "lm_objekttypnr": item.typ,
                }
                features.append({
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[float(x), float(y)] for x, y in zip(xs, ys)],
                    },
                    "properties": props,
                })
                index += 1
                entry["pieces"] += 1
                entry["added_m"] += inner
                stats["pieces"] += 1
                stats["length_m"] += inner
                stats["joined_ends"] += joined
    stats["length_m"] = round(stats["length_m"], 1)
    stats["by_type"] = {k: v for k, v in stats["by_type"].items() if v["in_file_m"] > 0}
    for entry in stats["by_type"].values():
        entry["in_file_m"] = round(entry["in_file_m"], 1)
        entry["added_m"] = round(entry["added_m"], 1)
    return features, stats


def merge_trails(osm_data: dict, result: TrailResult, bbox: dict) -> dict:
    """Add the new Lantmäteriet trails of ``result`` to ``osm_data["roads"]``
    and return the metadata block (``result.summary()`` plus what was added).
    The features added are under ``"features"`` in the block's private key
    ``_features`` for the caller to write out; it is popped before the block
    is stored."""
    block = result.summary()
    if result.status != "ok" or not result.lines:
        return block
    roads = osm_data.get("roads") or {"type": "FeatureCollection", "features": []}
    features, stats = trail_road_features(
        result.lines, roads, bbox,
        buildings=osm_data.get("buildings"), water=osm_data.get("water"),
    )
    block.update(stats)
    if features:
        roads = {**roads, "features": list(roads.get("features") or []) + features}
        osm_data["roads"] = roads
    block["_features"] = features
    return block
