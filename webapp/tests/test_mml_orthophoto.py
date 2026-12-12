"""Finnish orthophoto from the Maanmittauslaitos WMTS (#394, G4a)."""

import asyncio
import io
import logging

import numpy as np
import pytest
from PIL import Image

import services.mml_orthophoto as mo
from config.mml import MML_TILE_PX

# Hämeenlinna, measured live 2026-12-12: EPSG:3067 (359500, 6765500) is level-13 tile
# row 6340, col 3547, and that tile is real imagery.
HML = (24.42, 60.98, 24.50, 61.02)
KEY = "secret-test-key-123"


def _jpeg(rgb=(60, 90, 50), size=MML_TILE_PX, noise=True):
    a = np.full((size, size, 3), rgb, dtype=np.uint8)
    if noise:
        a = (a + np.random.default_rng(1).integers(0, 20, a.shape)).clip(0, 254).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG")
    return buf.getvalue()


def _png_index0():
    buf = io.BytesIO()
    Image.new("P", (MML_TILE_PX, MML_TILE_PX), 0).save(buf, format="PNG")
    return buf.getvalue()


def _white_jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (MML_TILE_PX, MML_TILE_PX), (255, 255, 255)).save(buf, format="JPEG")
    return buf.getvalue()


class _Resp:
    def __init__(self, content, status=200):
        self.content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code} for url ...?api-key={KEY}")


class _Client:
    """``tile(row, col, attempt) -> bytes | Exception``."""

    def __init__(self, tile=None):
        self.tile = tile or (lambda r, c, n: _jpeg())
        self.calls: dict = {}

    async def get(self, url, params=None):
        assert params == {"api-key": KEY}
        parts = url.rsplit("/", 3)
        row, col = int(parts[-2]), int(parts[-1].split(".")[0])
        n = self.calls.get((row, col), 0)
        self.calls[(row, col)] = n + 1
        out = self.tile(row, col, n)
        if isinstance(out, Exception):
            raise out
        return _Resp(out)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("NLS_FINLAND_API_KEY", KEY)


def _run(client, bbox=HML, w=400, h=400, fill=None):
    outcome: dict = {}
    data = asyncio.run(mo.fetch_mml_orthophoto(bbox, w, h, fill_source=fill,
                                               outcome=outcome, client=client))
    return data, outcome


class TestGrid:
    def test_tile_range_matches_the_live_tile(self):
        c0, c1, r0, r1 = mo.tile_range((359500, 6765500, 359500, 6765500), 13)
        assert (c0, r0) == (3547, 6340) and (c1, r1) == (3547, 6340)

    def test_level_follows_the_output_resolution(self):
        b = (350000.0, 6760000.0, 360000.0, 6770000.0)          # 10 km
        assert mo.pick_level(b, 10000, 10000) == 13               # 1 m
        assert mo.pick_level(b, 20000, 20000) == 14               # 0.5 m
        assert mo.pick_level(b, 40000, 40000) == 14               # never finer than 0.5 m
        assert mo.pick_level(b, 2500, 2500) == 11                 # 4 m

    def test_tile_cap_goes_coarser(self, monkeypatch):
        b = (350000.0, 6760000.0, 360000.0, 6770000.0)
        monkeypatch.setattr(mo, "MML_MAX_TILES", 500)
        assert mo.pick_level(b, 20000, 20000) == 12               # 20 x 20 tiles at 2 m


class TestDecode:
    def test_imagery(self):
        a = mo.decode_tile(_jpeg())
        assert a.shape == (MML_TILE_PX, MML_TILE_PX, 3)

    def test_no_imagery_tiles(self):
        assert mo.decode_tile(_png_index0()) is None
        assert mo.decode_tile(_white_jpeg()) is None

    def test_not_a_tile(self):
        with pytest.raises(ValueError):
            mo.decode_tile(b"<html>not found</html>")
        with pytest.raises(ValueError):
            mo.decode_tile(_jpeg(size=128))


class TestWhiteGaps:
    def test_padding_is_a_gap_and_a_bright_roof_is_not(self):
        a = np.full((256, 256, 3), 80, dtype=np.uint8)
        a[:, 150:] = 253                  # the white pad at the edge of the imagery
        a[50:53, 30:33] = 255             # a speck of glare
        a[100:113, 60:73] = 255           # a bright roof, 13 x 13 px as in Hämeenlinna
        g = mo.white_gaps(a)
        assert g[:, 155:].all()
        assert not g[50:53, 30:33].any()
        assert not g[100:113, 60:73].any()
        assert not g[:, :140].any()

    def test_a_large_white_roof_inside_a_tile_is_not_a_gap(self):
        a = np.full((256, 256, 3), 80, dtype=np.uint8)
        a[60:180, 60:180] = 255           # 120 x 120 px, does not reach the tile edge
        assert not mo.white_gaps(a).any()

    def test_no_white(self):
        assert not mo.white_gaps(np.full((50, 50, 3), 90, dtype=np.uint8)).any()


class TestFetch:
    def test_full_coverage(self, key):
        data, outcome = _run(_Client())
        assert outcome == {"coverage": 1.0}
        im = Image.open(io.BytesIO(data))
        assert im.size == (400, 400) and im.format == "PNG"

    def test_retry_sweep_recovers(self, key):
        c = _Client(lambda r, co, n: RuntimeError("flake") if n == 0 and (r + co) % 3 == 0
                    else _jpeg())
        data, outcome = _run(c)
        assert data and outcome.get("failed") is None
        assert max(c.calls.values()) == 2

    def test_tile_failing_twice_fails_the_fetch(self, key):
        data, outcome = _run(_Client(lambda r, co, n: RuntimeError("down") if (r + co) % 5 == 0
                                     else _jpeg()))
        assert data is None and outcome == {"failed": True}

    def test_garbage_is_a_failure(self, key):
        data, outcome = _run(_Client(lambda r, co, n: b"<html>oops</html>"))
        assert data is None and outcome == {"failed": True}

    def test_no_imagery_is_not_covered(self, key):
        data, outcome = _run(_Client(lambda r, co, n: _png_index0()))
        assert data is None and outcome.get("not_covered") and "failed" not in outcome

    def test_gaps_are_filled(self, key):
        col_split = None

        def tile(r, co, n):
            nonlocal col_split
            col_split = col_split if col_split is not None else co + 1
            return _jpeg() if co < col_split else _white_jpeg()

        async def fill(box, w, h):
            buf = io.BytesIO()
            Image.new("RGB", (w, h), (200, 0, 0)).save(buf, format="PNG")
            return buf.getvalue()

        data, outcome = _run(_Client(tile), fill=fill)
        a = np.asarray(Image.open(io.BytesIO(data)))
        assert outcome["filled"] and 0.05 < outcome["coverage"] < 1.0
        red = (a[..., 0] == 200) & (a[..., 1] == 0)
        assert red.any() and not red.all()

    def test_no_key(self, monkeypatch):
        monkeypatch.delenv("NLS_FINLAND_API_KEY", raising=False)
        data, outcome = _run(_Client())
        assert data is None and outcome == {"no_credentials": True}

    def test_key_never_logged(self, key, caplog):
        caplog.set_level(logging.DEBUG)
        _run(_Client(lambda r, co, n: RuntimeError(f"boom ?api-key={KEY}")))
        assert KEY not in caplog.text


class TestDispatch:
    def _job(self):
        class J:
            pass
        j = J()
        j.degradations = []
        j.add_log = lambda *a, **k: None
        return j

    def _sentinel(self, monkeypatch):
        import services.satellite_service as ss

        async def s2(box, w, h):
            return b"S2"
        monkeypatch.setattr(ss, "fetch_sentinel2_cloudless", s2)
        return ss

    def test_failed_orthophoto_is_a_degraded_run(self, monkeypatch):
        ss = self._sentinel(monkeypatch)

        async def failed(*a, outcome=None, **k):
            outcome["failed"] = True
        monkeypatch.setattr(mo, "fetch_mml_orthophoto", failed)
        job = self._job()
        data, src = asyncio.run(ss.fetch_satellite_imagery(HML, 10, 10, ["FI"], job))
        assert data == b"S2" and src.startswith("Sentinel-2")
        assert [d["key"] for d in job.degradations] == ["satellite_fallback_mml"]

    def test_not_covered_is_clean_sentinel(self, monkeypatch):
        ss = self._sentinel(monkeypatch)

        async def nc(*a, outcome=None, **k):
            outcome["not_covered"] = True
        monkeypatch.setattr(mo, "fetch_mml_orthophoto", nc)
        job = self._job()
        data, src = asyncio.run(ss.fetch_satellite_imagery(HML, 10, 10, ["FI"], job))
        assert data == b"S2" and job.degradations == []

    def test_orthophoto_wins(self, monkeypatch):
        ss = self._sentinel(monkeypatch)

        async def ok(*a, outcome=None, **k):
            return b"ORTHO"
        monkeypatch.setattr(mo, "fetch_mml_orthophoto", ok)
        data, src = asyncio.run(ss.fetch_satellite_imagery(HML, 10, 10, ["FI"], self._job()))
        assert data == b"ORTHO" and src.startswith("NLS Finland")

    def test_other_countries_untouched(self, monkeypatch):
        ss = self._sentinel(monkeypatch)

        async def boom(*a, **k):
            raise AssertionError("MML must not be asked")
        monkeypatch.setattr(mo, "fetch_mml_orthophoto", boom)
        data, src = asyncio.run(ss.fetch_satellite_imagery(HML, 10, 10, ["NO"], self._job()))
        assert data == b"S2"
