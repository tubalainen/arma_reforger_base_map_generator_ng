"""Power lines step 3, Sweden (#370): Lantmäteriet Topografi 50 from the
project's Geotorget order.

The transport tests drive ``ensure_file`` with a fake client whose answers
follow the Geotorget Nedladdning API documentation (order, latest delivery,
file list with sub-folders). Each assertion of absence has a sibling
asserting presence."""

import asyncio
import io
import json
import zipfile

import pytest

from services import national_power as npw
from services.lantmateriet import topografi_power as tp

ORDER = "00000000-test-order"
GPKG = b"SQLite format 3\x00" + b"\x00" * 100


class _Resp:
    def __init__(self, j=None, body=b"", status=200):
        self._j, self.body, self.status = j, body, status

    @property
    def status_code(self):
        return self.status

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self):
        return self._j

    def iter_bytes(self):
        for i in range(0, len(self.body), 7):
            yield self.body[i:i + 7]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Client:
    """The Nedladdning API as documented: ``files`` lists a sub-folder whose
    listing holds the theme files."""

    def __init__(self, status="LYCKAD", delivery="lev-1", body=GPKG, title="ledningar_sverige.gpkg",
                 length=None, fail=None, code=None):
        self.status, self.delivery, self.body, self.title = status, delivery, body, title
        self.length = len(body) if length is None else length
        self.fail = fail
        self.downloads = 0
        self.seen = []
        self.code = code     # (url suffix, HTTP status) to answer instead

    def get(self, url):
        self.seen.append(url)
        if self.code and url.endswith(self.code[0]):
            return _Resp(status=self.code[1])
        if self.fail == "latest" and url.endswith("/leverans/latest"):
            return _Resp(status=503)
        if url.endswith("/leverans/latest"):
            return _Resp({"objektidentitet": self.delivery, "status": self.status, "typ": "BAS",
                          "skapad": "2026-12-09T10:00:00Z"})
        if url.endswith("/leverans/latest/files"):
            return _Resp([{"path": "/leverans/latest/files/root?q=TOKEN", "title": "root",
                           "type": "application/json"}])
        if "/files/root?q=" in url:
            return _Resp([
                {"path": "/leverans/latest/files/root/kommunikation_sverige.gpkg?q=T1",
                 "title": "kommunikation_sverige.gpkg", "type": "application/octet-stream", "length": 9},
                {"path": "/leverans/latest/files/root/" + self.title + "?q=T2",
                 "title": self.title, "type": "application/octet-stream", "length": self.length},
            ])
        raise AssertionError(url)

    def stream(self, method, url):
        self.downloads += 1
        assert self.title in url
        if self.fail == "download":
            return _Resp(status=500)
        return _Resp(body=self.body)


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setenv(tp.ORDER_ENV, ORDER)
    monkeypatch.setattr(tp, "cache_dir", lambda: tmp_path / ".topografi_cache")
    import services.lantmateriet.auth as auth
    monkeypatch.setattr(auth, "get_authenticated_headers",
                        lambda: {"Authorization": "Basic x", "Accept": "application/json"})
    return tmp_path / ".topografi_cache"


class TestTransport:
    def test_downloads_only_the_ledningar_file(self, configured):
        c = _Client()
        path, info = tp.ensure_file(c)
        assert path.read_bytes() == GPKG and info["stale"] is False
        assert c.downloads == 1
        assert all(ORDER in u for u in c.seen)

    def test_a_zip_is_unpacked(self, configured):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("ledningar_sverige.gpkg", GPKG)
            z.writestr("ledningar_sverige.json", "{}")
        path, _ = tp.ensure_file(_Client(body=buf.getvalue(), title="ledningar_sverige.zip"))
        assert path.read_bytes() == GPKG

    def test_the_same_delivery_is_not_downloaded_twice(self, configured):
        c = _Client()
        tp.ensure_file(c)
        tp.ensure_file(c)
        assert c.downloads == 1
        c2 = _Client(delivery="lev-2")
        tp.ensure_file(c2)
        assert c2.downloads == 1

    def test_a_delivery_not_ready_falls_back_on_the_cache(self, configured):
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client(status="PÅGÅENDE"))
        tp.ensure_file(_Client())
        path, info = tp.ensure_file(_Client(status="PÅGÅENDE"))
        assert info["stale"] is True and path.is_file()

    def test_a_failed_request_falls_back_on_the_cache(self, configured):
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client(fail="latest"))
        tp.ensure_file(_Client())
        _, info = tp.ensure_file(_Client(fail="latest"))
        assert info["stale"] is True

    def test_a_failed_download_keeps_no_partial_file(self, configured):
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client(fail="download"))
        assert not (configured / "ledningar.gpkg").exists()
        assert not list(configured.glob("*.part"))

    def test_too_large_is_refused(self, configured, monkeypatch):
        monkeypatch.setattr(tp, "TOPOGRAFI_MAX_BYTES", 10)
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client())
        monkeypatch.setattr(tp, "TOPOGRAFI_MAX_BYTES", 10_000)
        tp.ensure_file(_Client())

    def test_not_a_geopackage_is_refused(self, configured):
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client(body=b"<html>error</html>"))
        assert not (configured / "ledningar.gpkg").exists()

    def test_no_ledningar_file_is_a_failure(self, configured):
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client(title="byggnadsverk_sverige.gpkg"))

    def test_without_an_order_id_it_is_not_configured(self, configured, monkeypatch):
        monkeypatch.delenv(tp.ORDER_ENV)
        with pytest.raises(tp.NotConfigured):
            tp.ensure_file(_Client())

    def test_without_credentials_it_is_not_configured(self, configured, monkeypatch):
        import services.lantmateriet.auth as auth
        monkeypatch.setattr(auth, "get_authenticated_headers", lambda: {"Accept": "application/json"})
        with pytest.raises(tp.NotConfigured):
            tp.ensure_file(_Client())


class TestSetup:
    @pytest.mark.parametrize("code", [401, 403, 404])
    def test_an_account_without_the_order_is_not_set_up(self, configured, code):
        with pytest.raises(tp.NotSetUp):
            tp.ensure_file(_Client(code=("/leverans/latest", code)))

    def test_a_server_error_is_a_failure_not_a_setup(self, configured):
        with pytest.raises(RuntimeError):
            tp.ensure_file(_Client(code=("/leverans/latest", 500)))

    def test_a_not_set_up_account_still_uses_its_cache(self, configured):
        tp.ensure_file(_Client())
        _, info = tp.ensure_file(_Client(code=("/leverans/latest", 403)))
        assert info["stale"] is True

    @pytest.mark.parametrize("status", ["MAKULERAD", "MISSLYCKAD"])
    def test_a_cancelled_delivery_is_gone(self, configured, status):
        with pytest.raises(tp.DeliveryGone):
            tp.ensure_file(_Client(status=status))

    @pytest.mark.parametrize("code", [404, 410])
    def test_an_expired_delivery_is_gone(self, configured, code):
        with pytest.raises(tp.DeliveryGone):
            tp.ensure_file(_Client(code=("/leverans/latest/files", code)))

    def test_the_help_says_what_to_do(self):
        h = tp.DELIVERY_GONE_HELP
        assert "Mitt konto" in h and "14 days" in h and tp.ORDER_ENV in h

    def test_the_cache_records_its_size(self, configured):
        tp.ensure_file(_Client())
        meta = json.loads((configured / "ledningar.json").read_text(encoding="utf-8"))
        assert meta["bytes"] == len(GPKG) and meta["delivery"] == "lev-1"

    def test_progress_is_logged(self, configured):
        msgs = []
        tp.ensure_file(_Client(), progress=msgs.append)
        assert any("downloading" in m for m in msgs)


class _Job:
    def __init__(self):
        self.degradations = []
        self.logs = []

    def add_log(self, msg, level="info"):
        self.logs.append(msg)


BBOX = {"west": 15.06, "south": 59.04, "east": 15.16, "north": 59.08}


class TestSource:
    def test_no_order_is_not_degraded(self, monkeypatch):
        monkeypatch.delenv(tp.ORDER_ENV, raising=False)
        job = _Job()
        assert asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job)) == ([], {})
        assert job.degradations == []

    def test_a_failing_order_is_degraded(self, monkeypatch):
        async def boom(bbox, *a):
            raise RuntimeError("down")
        monkeypatch.setattr(tp, "fetch_topografi", boom)
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert feats == [] and sources == {"lantmateriet": {"fetched": False, "reason": "request failed"}}
        assert [d["key"] for d in job.degradations] == ["power_topografi_unavailable"]

    def test_a_working_order_adds_lines(self, monkeypatch):
        line = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[15.07, 59.05], [15.1, 59.06]]},
                "properties": {"power": "line", "voltage": "130000", "national_source": "lantmateriet"}}

        async def ok(bbox, *a):
            return [line], {"fetched": True, "ways": 1}
        monkeypatch.setattr(tp, "fetch_topografi", ok)
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert feats == [line] and sources["lantmateriet"]["fetched"] is True
        assert job.degradations == [] and any("Topografi 50" in m for m in job.logs)

    def test_not_set_up_is_a_warning_not_degraded(self, monkeypatch):
        async def nope(bbox, *a):
            raise tp.NotSetUp()
        monkeypatch.setattr(tp, "fetch_topografi", nope)
        job = _Job()
        _, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert sources == {"lantmateriet": {"fetched": False, "reason": "not ordered on this account"}}
        assert job.degradations == [] and any("not ordered" in m for m in job.logs)

    def test_an_expired_delivery_tells_the_user_what_to_do(self, monkeypatch):
        async def gone(bbox, *a):
            raise tp.DeliveryGone()
        monkeypatch.setattr(tp, "fetch_topografi", gone)
        job = _Job()
        _, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert sources["lantmateriet"]["reason"] == "delivery expired"
        assert job.degradations == [] and tp.DELIVERY_GONE_HELP in job.logs

    def test_a_slow_source_times_out_softly(self, monkeypatch):
        import time
        monkeypatch.setattr(tp, "TOPOGRAFI_TIMEOUT_S", 0.2)
        monkeypatch.setattr(tp, "ensure_file", lambda progress=None: time.sleep(1.0))
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert feats == [] and sources["lantmateriet"]["fetched"] is False
        assert [d["key"] for d in job.degradations] == ["power_topografi_unavailable"]

    def test_outside_the_order_is_not_degraded(self, monkeypatch):
        async def outside(bbox, *a):
            return [], {"fetched": False, "reason": "outside the order's area"}
        monkeypatch.setattr(tp, "fetch_topografi", outside)
        job = _Job()
        _, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert sources["lantmateriet"]["reason"] == "outside the order's area"
        assert job.degradations == []

    def test_a_border_map_fails_each_source_on_its_own(self, monkeypatch):
        async def boom(bbox, *a):
            raise RuntimeError("down")
        monkeypatch.setattr(tp, "fetch_topografi", boom)
        monkeypatch.setattr(npw, "fetch_nve", boom)
        job = _Job()
        _, sources = asyncio.run(npw.fetch_national_power(BBOX, ["NO", "SE"], job))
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
# The GeoPackage reader. Until the order is reachable this runs on a file
# built here to the documented schema (layer ledningslinje, objekttypnr,
# EPSG:3006, an R*Tree, the standard GeoPackage geometry header); it is
# replaced by a cut of the real delivery once there is one.
# ---------------------------------------------------------------------------

def _blob(geom, srs=3006, envelope=1, z=False):
    import struct
    from shapely import wkb
    flags = 0x01 | (envelope << 1)          # little endian
    head = b"GP" + bytes([0, flags]) + struct.pack("<i", srs)
    if envelope:
        minx, miny, maxx, maxy = geom.bounds
        head += struct.pack("<4d", minx, maxx, miny, maxy)
        if envelope == 2:
            head += struct.pack("<2d", 0.0, 0.0)
    return head + wkb.dumps(geom, output_dimension=3 if z else 2)


def _sweref(lon, lat):
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True).transform(lon, lat)


def _build_gpkg(path, rows, table="ledningslinje", rtree=True, extent=None):
    import sqlite3
    from shapely.geometry import LineString, MultiLineString
    con = sqlite3.connect(path)
    con.executescript(f"""
        CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT, identifier TEXT,
            min_x REAL, min_y REAL, max_x REAL, max_y REAL, srs_id INTEGER);
        CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT,
            geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER);
        CREATE TABLE "{table}" (fid INTEGER PRIMARY KEY, geom BLOB, objektidentitet TEXT,
            objekttypnr INTEGER, objekttyp TEXT);
    """)
    xs, ys = [], []
    for i, (nr, coords, kind) in enumerate(rows, start=1):
        pts = [_sweref(*c) for c in coords]
        xs += [p[0] for p in pts]; ys += [p[1] for p in pts]
        if kind == "multi":
            g = MultiLineString([pts[:2], pts[1:]])
        else:
            g = LineString(pts)
        con.execute(f'INSERT INTO "{table}" VALUES (?, ?, ?, ?, ?)',
                    (i, _blob(g, envelope=2 if kind == "z" else 1, z=(kind == "z")), f"id-{i}", nr, "x"))
    ext = extent or (min(xs), min(ys), max(xs), max(ys))
    con.execute("INSERT INTO gpkg_contents VALUES (?, 'features', ?, ?, ?, ?, ?, 3006)", (table, table, *ext))
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'MULTILINESTRING', 3006, 0, 0)", (table,))
    if rtree:
        con.execute(f'CREATE VIRTUAL TABLE "rtree_{table}_geom" USING rtree(id, minx, maxx, miny, maxy)')
        for fid, blob in con.execute(f'SELECT fid, geom FROM "{table}"').fetchall():
            g = tp.gpkg_geometry(blob)
            b = g.bounds
            con.execute(f'INSERT INTO "rtree_{table}_geom" VALUES (?, ?, ?, ?, ?)', (fid, b[0], b[2], b[1], b[3]))
    con.commit(); con.close()


HALLSBERG = {"west": 15.06, "south": 59.04, "east": 15.16, "north": 59.08}
ROWS = [
    (1702, [(15.07, 59.05), (15.15, 59.07)], "plain"),
    (1703, [(15.08, 59.045), (15.10, 59.06), (15.12, 59.075)], "multi"),
    (1704, [(15.09, 59.05), (15.11, 59.055)], "z"),
    (1707, [(15.09, 59.06), (15.12, 59.06)], "plain"),            # telephone: skipped
    (1703, [(15.50, 59.30), (15.60, 59.35)], "plain"),            # far off the map
]


class TestReader:
    def test_reads_the_power_lines_in_the_box(self, tmp_path):
        p = tmp_path / "l.gpkg"
        _build_gpkg(p, ROWS)
        feats, info = tp.read_lines(p, HALLSBERG)
        assert info["covered"] is True
        kinds = sorted(f["properties"]["lm_objekttypnr"] for f in feats)
        assert kinds == [1702, 1703, 1703, 1704]          # the multi line is two pieces
        volts = {f["properties"]["lm_objekttypnr"]: f["properties"]["voltage"] for f in feats}
        assert volts == {1702: "400000", 1703: "130000", 1704: "20000"}
        f = next(f for f in feats if f["properties"]["lm_objekttypnr"] == 1702)
        (x0, y0), (x1, y1) = f["geometry"]["coordinates"][0], f["geometry"]["coordinates"][-1]
        assert abs(x0 - 15.07) < 1e-6 and abs(y0 - 59.05) < 1e-6 and abs(x1 - 15.15) < 1e-6
        assert all(f["properties"]["national_source"] == "lantmateriet" for f in feats)
        assert all(not any(f["properties"]["supports"]) for f in feats)

    def test_without_an_rtree_it_reads_the_same(self, tmp_path):
        a, b = tmp_path / "a.gpkg", tmp_path / "b.gpkg"
        _build_gpkg(a, ROWS)
        _build_gpkg(b, ROWS, rtree=False)
        assert len(tp.read_lines(a, HALLSBERG)[0]) == len(tp.read_lines(b, HALLSBERG)[0]) == 4

    def test_a_prefixed_layer_name_is_found(self, tmp_path):
        p = tmp_path / "l.gpkg"
        _build_gpkg(p, ROWS, table="ledningar_sverige_ledningslinje")
        assert len(tp.read_lines(p, HALLSBERG)[0]) == 4

    def test_a_file_for_another_lan_does_not_cover_the_map(self, tmp_path):
        p = tmp_path / "l.gpkg"
        _build_gpkg(p, ROWS[-1:])
        feats, info = tp.read_lines(p, HALLSBERG)
        assert feats == [] and info["covered"] is False

    def test_no_ledningslinje_layer_is_a_failure(self, tmp_path):
        p = tmp_path / "l.gpkg"
        _build_gpkg(p, ROWS, table="vaglinje")
        with pytest.raises(RuntimeError):
            tp.read_lines(p, HALLSBERG)

    def test_header_envelopes(self):
        from shapely.geometry import LineString
        g = LineString([(0, 0), (10, 5)])
        for env in (0, 1, 2):
            assert tp.gpkg_geometry(_blob(g, envelope=env)).equals(g)
        with pytest.raises(ValueError):
            tp.gpkg_geometry(b"XX" + _blob(g)[2:])
