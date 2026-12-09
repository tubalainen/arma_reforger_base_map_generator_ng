"""Power lines step 3, Sweden (#370): Lantmäteriet Topografi 50, bundled.

``webapp/scripts/build_topografi50_power.py`` reduces the Geotorget GeoPackage to
``webapp/data/topografi50_power_lines.json.gz``; the runtime reads a map's
box from that file. The build tests run on a GeoPackage made here to the
documented schema (layer ledningslinje, objekttypnr, the standard geometry
header). Each assertion of absence has a sibling asserting presence."""

import asyncio
import gzip
import importlib.util
import json
import sqlite3
import struct
from pathlib import Path

import pytest

from services import national_power as npw
from services.lantmateriet import topografi_power as tp

WEBAPP = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_t50", WEBAPP / "scripts" / "build_topografi50_power.py")
build_t50 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_t50)

HALLSBERG = {"west": 15.06, "south": 59.04, "east": 15.16, "north": 59.08}


# ---------------------------------------------------------------------------
# A GeoPackage to the documented schema
# ---------------------------------------------------------------------------

def _blob(geom, srs=3006, envelope=1, z=False):
    from shapely import wkb
    flags = 0x01 | (envelope << 1)
    head = b"GP" + bytes([0, flags]) + struct.pack("<i", srs)
    if envelope:
        minx, miny, maxx, maxy = geom.bounds
        head += struct.pack("<4d", minx, maxx, miny, maxy)
        if envelope == 2:
            head += struct.pack("<2d", 0.0, 0.0)
    return head + wkb.dumps(geom, output_dimension=3 if z else 2)


def _proj(lon, lat, srs):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", f"EPSG:{srs}", always_xy=True).transform(lon, lat)


def _gpkg(path, rows, table="ledningslinje", srs=3006):
    from shapely.geometry import LineString, MultiLineString
    con = sqlite3.connect(path)
    con.executescript(f"""
        CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT, identifier TEXT,
            min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER);
        CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT,
            geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER);
        CREATE TABLE "{table}" (fid INTEGER PRIMARY KEY, geom BLOB, objektidentitet TEXT,
            skapad TEXT, objekttypnr INTEGER, objekttyp TEXT);
    """)
    for i, (nr, coords, kind) in enumerate(rows, start=1):
        pts = [_proj(*c, srs) for c in coords]
        g = MultiLineString([pts[:2], pts[1:]]) if kind == "multi" else LineString(pts)
        con.execute(f'INSERT INTO "{table}" VALUES (?, ?, ?, ?, ?, ?)',
                    (i, _blob(g, srs, envelope=2 if kind == "z" else 1, z=(kind == "z")),
                     f"id-{i}", "2026-01-01", nr, "x"))
    con.execute("INSERT INTO gpkg_contents VALUES (?, 'features', ?, 0, 0, 0, 0, ?)", (table, table, srs))
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'MULTILINESTRING', ?, 0, 0)", (table, srs))
    con.commit()
    con.close()


ROWS = [
    (1702, [(15.07, 59.05), (15.15, 59.07)], "plain"),
    (1703, [(15.08, 59.045), (15.10, 59.06), (15.12, 59.075)], "multi"),
    (1704, [(15.09, 59.05), (15.11, 59.055)], "z"),
    (1707, [(15.09, 59.06), (15.12, 59.06)], "plain"),       # telephone: dropped
    (1703, [(15.50, 59.30), (15.60, 59.35)], "plain"),       # off the map
]


def _built(tmp_path, rows=ROWS, **kw):
    src = tmp_path / "ledningar_sverige.gpkg"
    _gpkg(src, rows, **kw)
    out = tmp_path / "t50.json.gz"
    build_t50.main([str(src), "--version", "2026.05", "--downloaded", "2026-12-09", "--out", str(out)])
    return out


class TestBuild:
    def test_keeps_the_power_lines_and_drops_the_rest(self, tmp_path):
        out = _built(tmp_path)
        data = json.loads(gzip.decompress(out.read_bytes()))
        assert data["crs"] == "EPSG:3006"
        assert sorted(r[0] for r in data["lines"]) == [1702, 1703, 1703, 1703, 1704]
        p = data["provenance"]
        assert p["version"] == "2026.05" and p["downloaded"] == "2026-12-09" and p["licence"] == "CC0 1.0"
        assert p["skipped_objekttypnr"] == {"1707": 1}

    def test_coordinates_survive_the_delta_coding(self, tmp_path):
        out = _built(tmp_path)
        data = json.loads(gzip.decompress(out.read_bytes()))
        nr, pts = tp._decode(next(r for r in data["lines"] if r[0] == 1702))
        x0, y0 = _proj(15.07, 59.05, 3006)
        x1, y1 = _proj(15.15, 59.07, 3006)
        assert abs(pts[0][0] - x0) <= 0.5 and abs(pts[0][1] - y0) <= 0.5
        assert abs(pts[-1][0] - x1) <= 0.5 and abs(pts[-1][1] - y1) <= 0.5

    def test_a_local_sweref_zone_is_reprojected(self, tmp_path):
        a = json.loads(gzip.decompress(_built(tmp_path).read_bytes()))
        (tmp_path / "b").mkdir()
        b = json.loads(gzip.decompress(_built(tmp_path / "b", srs=3010).read_bytes()))
        ra = next(r for r in a["lines"] if r[0] == 1702)
        rb = next(r for r in b["lines"] if r[0] == 1702)
        assert abs(ra[1] - rb[1]) <= 1 and abs(ra[2] - rb[2]) <= 1
        assert b["provenance"]["source_srs"] == "EPSG:3010"

    def test_the_output_is_reproducible(self, tmp_path):
        a = _built(tmp_path).read_bytes()
        (tmp_path / "b").mkdir()
        assert _built(tmp_path / "b").read_bytes() == a
        assert a[4:8] == bytes(4)    # no build time in the gzip header

    def test_a_prefixed_layer_is_found_and_a_missing_one_fails(self, tmp_path):
        _built(tmp_path, table="ledningar_sverige_ledningslinje")
        (tmp_path / "b").mkdir()
        with pytest.raises(SystemExit):
            _built(tmp_path / "b", table="vaglinje")

    def _uttag(self, tmp_path, count):
        u = tmp_path / "uttag.json"
        u.write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"orderidentitet": "SECRET-ORDER-ID", "filnamn": "hojd.zip",
                                               "statistik": [{"tabellnamn": "x", "antalObjekt": 1}]}},
            {"type": "Feature", "properties": {"orderidentitet": "SECRET-ORDER-ID", "filnamn": "ledningar_sverige.zip",
                                               "statistik": [{"tabellnamn": "ledningslinje", "antalObjekt": count},
                                                             {"tabellnamn": "transformatoromrade", "antalObjekt": 7}]}},
        ]}), encoding="utf-8")
        return u

    def test_the_extract_counts_are_recorded_without_the_order(self, tmp_path):
        src = tmp_path / "l.gpkg"
        _gpkg(src, ROWS)
        out = tmp_path / "t50.json.gz"
        build_t50.main([str(src), "--version", "2026.05", "--downloaded", "2026-12-09", "--file-date",
                        "2026-10-16", "--uttag", str(self._uttag(tmp_path, len(ROWS))), "--out", str(out)])
        raw = gzip.decompress(out.read_bytes()).decode("utf-8")
        p = json.loads(raw)["provenance"]
        assert p["extract"] == {"file": "ledningar_sverige.zip",
                                "tables": {"ledningslinje": 5, "transformatoromrade": 7}}
        assert p["file_date"] == "2026-10-16" and p["source_rows"] == 5
        assert "SECRET-ORDER-ID" not in raw and "orderidentitet" not in raw

    def test_a_count_that_does_not_match_the_extract_fails(self, tmp_path):
        src = tmp_path / "l.gpkg"
        _gpkg(src, ROWS)
        with pytest.raises(SystemExit):
            build_t50.main([str(src), "--version", "2026.05", "--downloaded", "2026-12-09",
                            "--uttag", str(self._uttag(tmp_path, 99)), "--out", str(tmp_path / "o.json.gz")])

    def test_header_envelopes(self):
        from shapely.geometry import LineString
        g = LineString([(0, 0), (10, 5)])
        for env in (0, 1, 2):
            assert build_t50.gpkg_geometry(_blob(g, envelope=env)).equals(g)
        with pytest.raises(ValueError):
            build_t50.gpkg_geometry(b"XX" + _blob(g)[2:])


class TestRead:
    def test_reads_the_box(self, tmp_path):
        feats = tp.read_lines(HALLSBERG, _built(tmp_path))
        kinds = sorted(f["properties"]["lm_objekttypnr"] for f in feats)
        assert kinds == [1702, 1703, 1703, 1704]
        volts = {f["properties"]["lm_objekttypnr"]: f["properties"]["voltage"] for f in feats}
        assert volts == {1702: "400000", 1703: "130000", 1704: "20000"}
        f = next(f for f in feats if f["properties"]["lm_objekttypnr"] == 1702)
        assert abs(f["geometry"]["coordinates"][0][0] - 15.07) < 1e-4
        assert all(f["properties"]["national_source"] == "lantmateriet" for f in feats)
        assert all(not any(f["properties"]["supports"]) for f in feats)

    def test_a_box_elsewhere_reads_nothing(self, tmp_path):
        out = _built(tmp_path)
        assert tp.read_lines({"west": 12.0, "south": 57.0, "east": 12.1, "north": 57.05}, out) == []
        assert len(tp.read_lines({"west": 15.45, "south": 59.25, "east": 15.65, "north": 59.4}, out)) == 1

    def test_a_wrong_crs_is_refused(self, tmp_path):
        p = tmp_path / "x.json.gz"
        p.write_bytes(gzip.compress(json.dumps({"crs": "EPSG:4326", "lines": []}).encode()))
        with pytest.raises(RuntimeError):
            tp.load(p)


def _bundle(tmp_path, rows):
    p = tmp_path / "rows.json.gz"
    p.write_bytes(gzip.compress(json.dumps({"crs": "EPSG:3006", "provenance": {}, "lines": rows}).encode()))
    return p


class TestReadGuards:
    def test_a_line_whose_box_covers_the_map_but_misses_it_is_not_read(self, tmp_path):
        x0, y0 = _proj(15.06, 59.04, 3006)
        x1, y1 = _proj(15.16, 59.08, 3006)
        # A diagonal far past the map's south-east corner: its bounding box
        # holds the map, the line itself does not touch it.
        a = (round(x0 - 20000), round(y0 + 30000))
        b = (round(x1 + 30000), round(y1 - 20000))
        hit = (round((x0 + x1) / 2), round((y0 + y1) / 2))
        rows = [[1703, a[0], a[1], b[0] - a[0], b[1] - a[1]],
                [1703, hit[0] - 500, hit[1], 1000, 0]]
        assert len(tp.read_lines(HALLSBERG, _bundle(tmp_path, rows))) == 1

    def test_a_non_power_type_in_the_file_is_ignored(self, tmp_path):
        x, y = _proj(15.1, 59.06, 3006)
        rows = [[1707, round(x), round(y), 1000, 0], [1704, round(x), round(y) + 100, 1000, 0]]
        feats = tp.read_lines(HALLSBERG, _bundle(tmp_path, rows))
        assert [f["properties"]["lm_objekttypnr"] for f in feats] == [1704]


class _Job:
    def __init__(self):
        self.degradations = []
        self.logs = []

    def add_log(self, msg, level="info"):
        self.logs.append(msg)


class TestSource:
    def test_lines_from_the_bundled_file(self, monkeypatch, tmp_path):
        out = _built(tmp_path)
        real = tp.fetch_topografi
        monkeypatch.setattr(tp, "fetch_topografi", lambda bbox: real(bbox, out))
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(HALLSBERG, ["SE"], job))
        assert len(feats) == 4
        assert sources["lantmateriet"] == {"fetched": True, "ways": 4, "version": "2026.05"}
        assert job.degradations == [] and any("Topografi 50" in m for m in job.logs)

    def test_an_unreadable_file_is_degraded(self, monkeypatch, tmp_path):
        real = tp.fetch_topografi
        monkeypatch.setattr(tp, "fetch_topografi", lambda bbox: real(bbox, tmp_path / "missing.json.gz"))
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(HALLSBERG, ["SE"], job))
        assert feats == [] and sources == {"lantmateriet": {"fetched": False, "reason": "bundled file unreadable"}}
        assert [d["key"] for d in job.degradations] == ["power_topografi_unavailable"]

    def test_norway_does_not_read_the_swedish_file(self, monkeypatch):
        async def boom(bbox, *a):
            raise AssertionError("must not be called")
        monkeypatch.setattr(tp, "fetch_topografi", boom)

        async def nve(bbox):
            return [], {"fetched": True, "ways": 0, "masts": 0}
        monkeypatch.setattr(npw, "fetch_nve", nve)
        _, sources = asyncio.run(npw.fetch_national_power(HALLSBERG, ["NO"], _Job()))
        assert list(sources) == ["nve"]

    def test_a_border_map_fails_each_source_on_its_own(self, monkeypatch):
        async def boom(bbox, *a):
            raise RuntimeError("down")
        monkeypatch.setattr(tp, "fetch_topografi", boom)
        monkeypatch.setattr(npw, "fetch_nve", boom)
        job = _Job()
        _, sources = asyncio.run(npw.fetch_national_power(HALLSBERG, ["NO", "SE"], job))
        assert set(sources) == {"nve", "lantmateriet"}
        assert sorted(d["key"] for d in job.degradations) == ["power_nve_unavailable",
                                                             "power_topografi_unavailable"]


class TestClass:
    @pytest.mark.parametrize("nr,family", [(1702, ("ehv_half", 3)), (1703, ("hv", 3)), (1704, ("distribution", 3))])
    def test_each_type_gets_its_class(self, nr, family):
        from config.power_lines import TOPOGRAFI_TYPES
        from services.power_lines import family_for

        t = TOPOGRAFI_TYPES[nr]
        assert family_for({"power": "line", "voltage": str(t["voltage"]), "cables": str(t["cables"])}, None) == family

    def test_telephone_lines_are_not_power(self):
        from config.power_lines import TOPOGRAFI_TYPES

        assert 1707 not in TOPOGRAFI_TYPES and 1703 in TOPOGRAFI_TYPES
        assert 1707 not in build_t50.KEEP and 1703 in build_t50.KEEP

    def test_a_wider_buffer_still_joins_its_cut_end(self):
        # One Topografi line stored as two segments meeting at (1000, 0): the
        # second is cut where it runs within 50 m of the first, and its cut end
        # is carried back to the first's end, 50 m away.
        from services import power_lines as pl

        props = {"power": "line", "voltage": "130000", "national_source": "lantmateriet"}
        a = (props, [(0.0, 0.0), (1000.0, 0.0)], [False, False])
        b = (dict(props), [(1000.0, 0.0), (1600.0, 0.0)], [False, False])
        out = pl._gap_fill([a, b], pl._empty_stats())
        firsts = sorted(tuple(c[0]) for _, c, _ in out)
        assert len(out) == 2 and firsts == [(0.0, 0.0), (1000.0, 0.0)]

    def test_topografi_has_its_own_buffer(self):
        from config.power_lines import NATIONAL_GAP_BUFFER_BY_SOURCE, NATIONAL_GAP_BUFFER_M
        from services import power_lines as pl

        nat = ({"power": "line", "voltage": "130000", "national_source": "lantmateriet"},
               [(0.0, 40.0), (1000.0, 40.0)], [False, False])
        osm = ({"power": "line", "voltage": "130000"}, [(0.0, 0.0), (1000.0, 0.0)], [False, False])
        assert NATIONAL_GAP_BUFFER_BY_SOURCE["lantmateriet"] > 40 > NATIONAL_GAP_BUFFER_M
        out = pl._gap_fill([osm, nat], pl._empty_stats())
        assert [w for w in out if w[0].get("national_source")] == []
        nve = (dict(nat[0], national_source="nve"), nat[1], nat[2])
        out = pl._gap_fill([osm, nve], pl._empty_stats())
        assert len([w for w in out if w[0].get("national_source")]) == 1


# ---------------------------------------------------------------------------
# Real data: a cut of the delivered GeoPackage (original blobs and metadata
# tables, rows around Hallsberg and Funäsdalen plus two telephone lines), and
# the bundled file that ships in the image.
# ---------------------------------------------------------------------------

REAL_CUT = Path(__file__).parent / "fixtures" / "topografi50_ledningar_cut.gpkg"
FUNASDALEN = {"west": 12.50, "south": 62.53, "east": 12.58, "north": 62.57}


class TestRealDelivery:
    def test_the_real_cut_builds(self, tmp_path):
        out = tmp_path / "t50.json.gz"
        build_t50.main([str(REAL_CUT), "--version", "2026.05", "--downloaded", "2026-12-09", "--out", str(out)])
        data = json.loads(gzip.decompress(out.read_bytes()))
        kinds = {r[0] for r in data["lines"]}
        assert kinds == {1702, 1703, 1704}
        assert data["provenance"]["skipped_objekttypnr"] == {"1707": 2}
        assert data["provenance"]["source_srs"] == "EPSG:3006"
        hall = tp.read_lines(HALLSBERG, out)
        assert {f["properties"]["lm_objekttypnr"] for f in hall} == {1703}
        fun = tp.read_lines(FUNASDALEN, out)
        assert 1704 in {f["properties"]["lm_objekttypnr"] for f in fun}

    def test_the_real_cut_reads_like_the_bundle(self, tmp_path):
        out = tmp_path / "t50.json.gz"
        build_t50.main([str(REAL_CUT), "--version", "2026.05", "--downloaded", "2026-12-09", "--out", str(out)])
        key = lambda f: (f["properties"]["lm_objekttypnr"], tuple(map(tuple, f["geometry"]["coordinates"])))
        cut = {key(f) for f in tp.read_lines(FUNASDALEN, out)}
        bundle = {key(f) for f in tp.read_lines(FUNASDALEN)}
        assert len(cut) >= 5 and cut <= bundle


class TestBundle:
    """The file in the image. Not skipped when missing: a missing file is a
    broken build."""

    def test_it_ships_with_its_provenance(self):
        assert tp.DATA.is_file()
        p = tp.load()["provenance"]
        assert p["version"] == "2026.05" and p["licence"] == "CC0 1.0" and p["downloaded"]
        assert p["file_date"] and p["extract"]["tables"]["ledningslinje"] == p["source_rows"]
        assert set(p["lines"]) == {"Kraftledning stam", "Kraftledning region", "Kraftledning fördelning"}
        assert tp.DATA.stat().st_size < 10 * 1024 * 1024

    def test_hallsberg_has_lines(self):
        assert {f["properties"]["lm_objekttypnr"] for f in tp.read_lines(HALLSBERG)} == {1703}

    def test_the_mountains_have_distribution_lines(self):
        kinds = [f["properties"]["lm_objekttypnr"] for f in tp.read_lines(FUNASDALEN)]
        assert kinds.count(1704) >= 5

    def test_the_sea_has_none(self):
        assert tp.read_lines({"west": 19.5, "south": 57.0, "east": 19.6, "north": 57.05}) == []
