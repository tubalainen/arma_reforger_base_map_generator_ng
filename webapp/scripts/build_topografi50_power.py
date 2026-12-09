"""Build the bundled Swedish power-line file from Lantmäteriet Topografi 50 (#370).

Not part of the app. Run by hand when the source file is refreshed:

    python webapp/scripts/build_topografi50_power.py path/to/ledningar_sverige.gpkg \
        --version 2026.05 --downloaded 2026-12-09 --file-date 2026-10-16         --uttag path/to/uttag.json

Input: ``ledningar_sverige.gpkg`` from "Topografi 50 Nedladdning, vektor"
(Geotorget, CC0), whole of Sweden, any SWEREF 99 CRS. The script reads the
GeoPackage with sqlite3 (no GDAL vector driver needed), keeps layer
``ledningslinje`` objekttypnr 1702 (Kraftledning stam), 1703 (region) and
1704 (fördelning), drops every other attribute, and writes
``webapp/data/topografi50_power_lines.json.gz``:

    {"provenance": {...}, "crs": "EPSG:3006",
     "lines": [[objekttypnr, x0, y0, dx1, dy1, dx2, dy2, ...], ...]}

Coordinates are whole metres in SWEREF 99 TM, the first vertex absolute and
the rest as differences (smaller numbers, smaller file). The output is
deterministic for one input: rows in rowid order, no timestamps but the ones
given on the command line.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import struct
import sys
from pathlib import Path

KEEP = {1702: "Kraftledning stam", 1703: "Kraftledning region", 1704: "Kraftledning fördelning"}
LAYER = "ledningslinje"
OUT = Path(__file__).resolve().parent.parent / "data" / "topografi50_power_lines.json.gz"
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
    if flags & 0x10:
        return None
    return wkb.loads(bytes(blob[8 + env:]))


def find_layer(con) -> tuple[str, str, int]:
    """``(table, geometry column, srs id)`` of the ledningslinje layer."""
    rows = con.execute(
        "SELECT c.table_name, g.column_name, g.srs_id FROM gpkg_contents c "
        "JOIN gpkg_geometry_columns g ON g.table_name = c.table_name "
        "WHERE c.data_type = 'features'").fetchall()
    for table, col, srs in rows:
        if table.lower().endswith(LAYER):
            return table, col, int(srs)
    raise SystemExit(f"no {LAYER} layer; layers: {[r[0] for r in rows]}")


def extract_counts(uttag: Path) -> dict:
    """``{"file": ..., "tables": {name: count}}`` for the ledningar file from
    the order's ``uttag.json``. Only the file name and the counts are read:
    never the order identity."""
    data = json.loads(Path(uttag).read_text(encoding="utf-8"))
    for f in data.get("features") or []:
        p = f.get("properties") or {}
        name = str(p.get("filnamn", ""))
        if name.lower().startswith("ledningar"):
            return {"file": name,
                    "tables": {str(t["tabellnamn"]): int(t["antalObjekt"]) for t in p.get("statistik") or []}}
    raise SystemExit("uttag.json has no ledningar file")


def build(src: Path, version: str, downloaded: str, file_date: str = "", uttag: Path = None) -> dict:
    from pyproj import Transformer

    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    try:
        table, col, srs = find_layer(con)
        to_tm = None if srs == 3006 else Transformer.from_crs(f"EPSG:{srs}", "EPSG:3006", always_xy=True)
        cols = {r[1].lower(): r[1] for r in con.execute(f'PRAGMA table_info("{table}")')}
        if "objekttypnr" not in cols:
            raise SystemExit(f"{table} has no objekttypnr column; columns: {sorted(cols)}")
        rows = con.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        lines, skipped = [], {}
        for blob, nr in con.execute(
                f'SELECT "{col}", "{cols["objekttypnr"]}" FROM "{table}" ORDER BY rowid'):
            nr = int(nr) if nr is not None else -1
            if nr not in KEEP:
                skipped[nr] = skipped.get(nr, 0) + 1
                continue
            g = gpkg_geometry(blob)
            if g is None or g.is_empty:
                continue
            for part in getattr(g, "geoms", [g]):
                pts = [c[:2] for c in part.coords]
                if to_tm is not None:
                    xs, ys = to_tm.transform([p[0] for p in pts], [p[1] for p in pts])
                    pts = list(zip(xs, ys))
                q = [(round(x), round(y)) for x, y in pts]
                q = [p for i, p in enumerate(q) if i == 0 or p != q[i - 1]]
                if len(q) < 2:
                    continue
                row = [nr, q[0][0], q[0][1]]
                for (x0, y0), (x1, y1) in zip(q, q[1:]):
                    row += [x1 - x0, y1 - y0]
                lines.append(row)
    finally:
        con.close()
    extract = None
    if uttag is not None:
        extract = extract_counts(uttag)
        want = extract["tables"].get(LAYER)
        if want != rows:
            raise SystemExit(f"uttag.json says {LAYER} has {want} rows, the GeoPackage has {rows}")
    counts = {}
    for row in lines:
        counts[KEEP[row[0]]] = counts.get(KEEP[row[0]], 0) + 1
    return {
        "provenance": {
            "product": "Topografi 50 Nedladdning, vektor (Lantmäteriet)",
            "theme": "Ledningar", "layer": LAYER,
            "version": version, "downloaded": downloaded, "file_date": file_date,
            "source_rows": rows, "extract": extract,
            "licence": "CC0 1.0",
            "source_file": src.name, "source_srs": f"EPSG:{srs}",
            "kept": {str(k): v for k, v in KEEP.items()},
            "lines": counts, "skipped_objekttypnr": {str(k): v for k, v in sorted(skipped.items())},
            "built_by": "webapp/scripts/build_topografi50_power.py",
        },
        "crs": "EPSG:3006",
        "lines": lines,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("gpkg", type=Path)
    ap.add_argument("--version", required=True, help="product version, e.g. 2026.05")
    ap.add_argument("--downloaded", required=True, help="download date, YYYY-MM-DD")
    ap.add_argument("--file-date", default="", help="the delivered file's own date, YYYY-MM-DD")
    ap.add_argument("--uttag", type=Path, help="the order's uttag.json: checks the row count and "
                    "records the extract's table counts (never its order identity)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    data = build(a.gpkg, a.version, a.downloaded, a.file_date, a.uttag)
    raw = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        # mtime=0: the same input gives the same bytes.
        with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0, filename="") as z:
            z.write(raw)
    print(f"{a.out}: {a.out.stat().st_size / 1e6:.2f} MB, {len(data['lines'])} lines "
          f"{data['provenance']['lines']}; skipped {data['provenance']['skipped_objekttypnr']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
