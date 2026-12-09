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
                 length=None, fail=None):
        self.status, self.delivery, self.body, self.title = status, delivery, body, title
        self.length = len(body) if length is None else length
        self.fail = fail
        self.downloads = 0
        self.seen = []

    def get(self, url):
        self.seen.append(url)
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
        async def boom(bbox):
            raise RuntimeError("down")
        monkeypatch.setattr(tp, "fetch_topografi", boom)
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert feats == [] and sources == {"lantmateriet": {"fetched": False, "reason": "request failed"}}
        assert [d["key"] for d in job.degradations] == ["power_topografi_unavailable"]

    def test_a_working_order_adds_lines(self, monkeypatch):
        line = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[15.07, 59.05], [15.1, 59.06]]},
                "properties": {"power": "line", "voltage": "130000", "national_source": "lantmateriet"}}

        async def ok(bbox):
            return [line], {"fetched": True, "ways": 1}
        monkeypatch.setattr(tp, "fetch_topografi", ok)
        job = _Job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert feats == [line] and sources["lantmateriet"]["fetched"] is True
        assert job.degradations == [] and any("Topografi 50" in m for m in job.logs)

    def test_outside_the_order_is_not_degraded(self, monkeypatch):
        async def outside(bbox):
            return [], {"fetched": False, "reason": "outside the order's area"}
        monkeypatch.setattr(tp, "fetch_topografi", outside)
        job = _Job()
        _, sources = asyncio.run(npw.fetch_national_power(BBOX, ["SE"], job))
        assert sources["lantmateriet"]["reason"] == "outside the order's area"
        assert job.degradations == []

    def test_a_border_map_fails_each_source_on_its_own(self, monkeypatch):
        async def boom(bbox):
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
