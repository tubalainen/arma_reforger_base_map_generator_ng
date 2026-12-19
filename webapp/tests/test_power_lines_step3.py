"""Power lines step 3 (#370): national line data fills OSM's gaps.

The real-data tests run on ``fixtures/power_nve_lillehammer.json``: NVE's
overhead lines and masts and OSM's power lines for one Lillehammer box, as the
services answered on 2026-12-09. It has every case a guard is for: NVE lines
OSM also maps (within 1-4 m), lines OSM lacks (0.4-2.7 km away), a line NVE
stores twice, and distribution lines with masts on their vertices. Each
assertion of absence has a sibling asserting presence."""

import asyncio
import json
import math
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

import config.power_lines as cfg
from services import national_power as npw
from services import power_lines as pl
from services.coordinate_transformer import CoordinateTransformer

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "power_nve_lillehammer.json").read_text(encoding="utf-8"))
LAYERS = {int(k): v for k, v in FIXTURE["layers"].items()}


@pytest.fixture(scope="module")
def tr():
    return CoordinateTransformer(bbox=FIXTURE["bbox"], crs="EPSG:25832", terrain_size_m=(4300.0, 3900.0))


def _nve():
    return npw.nve_features(LAYERS, FIXTURE["masts"])


def _real_ways(tr, nve=None):
    fc = {"features": FIXTURE["osm_lines"] + (nve if nve is not None else _nve())}
    return pl._local_ways(fc, tr)


def _nat(pts, sups=None, volts="22000"):
    return ({"power": "line", "voltage": volts, "national_source": "nve"}, list(pts),
            list(sups) if sups is not None else [False] * len(pts))


def _osm(pts, volts="22000"):
    return ({"power": "line", "voltage": volts}, list(pts), [False] * len(pts))


def _fill(ways):
    stats = pl._empty_stats()
    return pl._gap_fill([(dict(p), list(c), list(s)) for p, c, s in ways], stats), stats["national"]


def _national(out):
    return [w for w in out if w[0].get("national_source")]


# ---------------------------------------------------------------------------
# NVE features
# ---------------------------------------------------------------------------

class TestNveFeatures:
    def test_real_lines_become_osm_like_power_lines(self):
        feats = _nve()
        assert len(feats) == 36
        assert all(f["properties"]["power"] == "line" and f["properties"]["national_source"] == "nve"
                   for f in feats)
        volts = sorted({f["properties"]["voltage"] for f in feats})
        assert volts == ["22000", "66000"]

    def test_vertices_on_masts_are_supports(self):
        feats = _nve()
        on = sum(sum(f["properties"]["supports"]) for f in feats)
        assert on == 98
        # The regional lines' vertices carry no mast here: none is a support.
        assert not any(any(f["properties"]["supports"]) for f in feats if f["properties"]["voltage"] == "66000")

    def test_mast_snap_guard(self, monkeypatch):
        monkeypatch.setattr(npw, "NVE_MAST_SNAP_M", 0.0)
        assert sum(sum(f["properties"]["supports"]) for f in _nve()) < 98

    def test_a_line_without_voltage_takes_its_grid_levels(self):
        line = json.loads(json.dumps(LAYERS[1][0]))
        line["properties"]["spenning_kv"] = None
        [f] = npw.nve_features({1: [line]}, [])
        assert f["properties"]["voltage"] == str(cfg.NVE_DEFAULT_V[1])
        [g] = npw.nve_features({1: [LAYERS[1][0]]}, [])
        assert g["properties"]["voltage"] == "66000"

    def test_osm_props_never_mark_a_line_national(self):
        assert not any(pl._is_national(f["properties"]) for f in FIXTURE["osm_lines"])
        assert all(pl._is_national(f["properties"]) for f in _nve())

    def test_class_comes_from_the_voltage(self):
        assert pl.family_for({"power": "line", "voltage": "22000"}, None) == ("distribution", 3)
        assert pl.family_for({"power": "line", "voltage": "66000"}, None) == ("hv", 3)
        assert pl.family_for({"power": "line", "voltage": "300000"}, None)[0] == "ehv"


# ---------------------------------------------------------------------------
# Gap fill on the real data
# ---------------------------------------------------------------------------

class TestRealGapFill:
    def test_osm_wins_and_the_gaps_are_filled(self, tr):
        out, nat = _fill(_real_ways(tr))
        n = nat["nve"]
        assert n["ways"] == 36
        assert n["km_filled"] == pytest.approx(4.88, abs=0.1)
        assert n["km_osm_has"] == pytest.approx(28.2, abs=0.3)
        assert n["km_duplicate"] == pytest.approx(3.35, abs=0.1)
        filled = _national(out)
        assert filled
        osm = unary_union([LineString(c) for p, c, _ in out if not pl._is_national(p)])
        for _, coords, _ in filled:
            line = LineString(coords)
            assert osm.distance(line.interpolate(0.5, normalized=True)) > cfg.NATIONAL_GAP_BUFFER_M

    def test_every_osm_way_is_kept(self, tr):
        ways = _real_ways(tr)
        out, _ = _fill(ways)
        assert sum(1 for w in out if not pl._is_national(w[0])) == len(FIXTURE["osm_lines"])

    def test_the_stored_twice_line_is_placed_once(self, tr):
        out, _ = _fill(_real_ways(tr))
        hv = [LineString(c) for p, c, _ in _national(out) if p["voltage"] == "66000"]
        assert len(hv) == 1 and hv[0].length == pytest.approx(3355, abs=40)

    def test_buffer_guard(self, tr, monkeypatch):
        monkeypatch.setattr(pl, "NATIONAL_GAP_BUFFER_M", 0.01)
        out, nat = _fill(_real_ways(tr))
        assert nat["nve"]["km_filled"] > 20

    def test_supports_survive_the_cut(self, tr):
        out, _ = _fill(_real_ways(tr))
        assert sum(sum(s) for p, _, s in _national(out)) >= 10

    def test_without_national_lines_nothing_changes(self, tr):
        ways = _real_ways(tr, nve=[])
        out, nat = _fill(ways)
        assert len(out) == len(ways) and nat == {}


# ---------------------------------------------------------------------------
# Gap fill rules
# ---------------------------------------------------------------------------

class TestGapFillRules:
    def test_a_national_copy_of_an_osm_line_is_dropped(self):
        out, nat = _fill([_osm([(0, 0), (1000, 0)]), _nat([(0, 5), (1000, 5)])])
        assert _national(out) == []
        assert nat["nve"]["km_osm_has"] == pytest.approx(1.0, abs=0.01)
        out, _ = _fill([_osm([(0, 0), (1000, 0)]), _nat([(0, 200), (1000, 200)])])
        assert len(_national(out)) == 1

    def test_a_crossing_is_not_cut(self):
        out, _ = _fill([_osm([(0, 0), (1000, 0)]), _nat([(500, -400), (500, 400)])])
        [w] = _national(out)
        assert LineString(w[1]).length == pytest.approx(800)

    def test_crossing_guard(self, monkeypatch):
        monkeypatch.setattr(pl, "NATIONAL_CROSS_DEG", 95.0)
        out, _ = _fill([_osm([(0, 0), (1000, 0)]), _nat([(500, -400), (500, 400)])])
        assert len(_national(out)) == 2

    # #674: the HV line of SE_59N_15E as it lies in a 1024 x 1280 m map, and
    # Lantmateriet's copy of it a few metres off. It turns twice.
    BENT = [(275.0, 1280.0), (201.0, 650.0), (734.0, 609.0), (804.0, 229.0), (784.0, 0.0)]

    def test_a_copy_that_follows_the_line_round_two_bends_is_dropped(self):
        """End to end the copy points 64 degrees off the mapped line at its
        middle; it was taken for a crossing and built as a second pole row."""
        copy = [(x + 3.0, z + 3.0) for x, z in self.BENT]
        chord = LineString([copy[0], copy[-1]])
        assert LineString(copy).length == pytest.approx(1785, abs=5)        # presence
        assert abs(chord.coords[1][0] - chord.coords[0][0]) > 400           # it does turn
        out, nat = _fill([_osm(self.BENT), _nat(copy)])
        assert _national(out) == []
        assert nat["nve"]["km_osm_has"] == pytest.approx(1.785, abs=0.01)
        assert nat["nve"]["km_filled"] == 0

    def test_a_corner_at_the_middle_of_the_copy_is_no_crossing(self):
        """The copy turns its corner 12 m before the mapped line does, right
        at its own midpoint: there alone the two point 45 degrees apart."""
        osm = [(0.0, 0.0), (500.0, 0.0), (500.0, 500.0)]
        copy = [(-8.0, 4.0), (488.0, 4.0), (488.0, 500.0)]
        mid = LineString(copy).interpolate(0.5, normalized=True)
        assert (mid.x, mid.y) == pytest.approx((488.0, 4.0))                # presence
        out, nat = _fill([_osm(osm), _nat(copy)])
        assert _national(out) == []
        assert nat["nve"]["km_osm_has"] == pytest.approx(0.992, abs=0.01)

    def test_an_oblique_crossing_of_a_bent_line_is_not_cut(self):
        # 45 degrees across the first leg of the bent line, well clear of its bends.
        cross = [(-60.0, 660.0), (640.0, 1360.0)]
        out, nat = _fill([_osm(self.BENT), _nat(cross)])
        [w] = _national(out)
        assert LineString(w[1]).length == pytest.approx(LineString(cross).length)
        assert nat["nve"]["km_osm_has"] == 0

    def test_a_bent_line_beyond_the_buffer_is_kept(self):
        far = [(x + 60.0, z + 60.0) for x, z in self.BENT]
        gap = LineString(far).distance(LineString(self.BENT))
        assert cfg.NATIONAL_GAP_BUFFER_M < gap < 2 * cfg.NATIONAL_GAP_BUFFER_M   # just outside
        out, nat = _fill([_osm(self.BENT), _nat(far)])
        [w] = _national(out)
        assert LineString(w[1]).length == pytest.approx(LineString(far).length)
        assert nat["nve"]["km_filled"] == pytest.approx(LineString(far).length / 1000, abs=0.01)

    def test_a_cut_end_continues_the_osm_line(self):
        out, _ = _fill([_osm([(0, 0), (500, 0)]), _nat([(0, 3), (1000, 3)])])
        [w] = _national(out)
        assert w[1][0] == (500.0, 0.0) and w[1][-1] == (1000.0, 3.0)
        assert w[2][0] is False

    def test_join_guard(self, monkeypatch):
        monkeypatch.setattr(pl, "NATIONAL_JOIN_M", 0.0)
        out, _ = _fill([_osm([(0, 0), (500, 0)]), _nat([(0, 3), (1000, 3)])])
        [w] = _national(out)
        assert w[1][0] != (500.0, 0.0)

    def test_a_lines_own_end_is_not_moved(self):
        # Starts 40 m past an OSM end, outside the buffer: not a cut end.
        out, _ = _fill([_osm([(0, 0), (500, 0)]), _nat([(540, 0), (1500, 0)])])
        [w] = _national(out)
        assert w[1][0] == (540, 0)

    def test_a_cut_end_far_from_any_end_stays(self):
        # Runs along the middle of an OSM line, then turns away: no end near.
        out, _ = _fill([_osm([(0, 0), (2000, 0)]), _nat([(500, 3), (1000, 3), (1000, 600)])])
        [w] = _national(out)
        assert w[1][0][1] > 20 and w[1][-1] == (1000.0, 600.0)

    def test_short_pieces_are_dropped(self):
        out, _ = _fill([_osm([(0, 0), (1000, 0)]), _nat([(0, 3), (1000 + cfg.NATIONAL_GAP_BUFFER_M + 20, 3)])])
        assert _national(out) == []

    def test_min_length_guard(self, monkeypatch):
        monkeypatch.setattr(pl, "NATIONAL_MIN_M", 1.0)
        out, _ = _fill([_osm([(0, 0), (1000, 0)]), _nat([(0, 3), (1000 + cfg.NATIONAL_GAP_BUFFER_M + 20, 3)])])
        assert len(_national(out)) == 1

    def test_longest_first_keeps_the_long_line(self):
        long = _nat([(0, 0), (2000, 0)])
        short = _nat([(100, 4), (600, 4)])
        out, nat = _fill([short, long])
        [w] = _national(out)
        assert LineString(w[1]).length == pytest.approx(2000)
        assert nat["nve"]["km_duplicate"] == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------------------
# Planning with national lines
# ---------------------------------------------------------------------------

class TestClip:
    def test_only_the_map_counts(self):
        stats = pl._empty_stats()
        out = pl._gap_fill([_nat([(-500, 100), (500, 100)], [True, True])], stats, (1000.0, 1000.0))
        [w] = _national(out)
        assert w[1] == [(0.0, 100.0), (500.0, 100.0)] and w[2] == [False, True]
        assert stats["national"]["nve"]["km"] == pytest.approx(0.5)

    def test_a_line_wholly_off_the_map_is_dropped(self):
        stats = pl._empty_stats()
        out = pl._gap_fill([_osm([(0, 0), (900, 0)]), _nat([(-900, 100), (-100, 100)])], stats, (1000.0, 1000.0))
        assert _national(out) == [] and len(out) == 1
        out = pl._gap_fill([_nat([(-900, 100), (-100, 100)])], pl._empty_stats())
        assert len(_national(out)) == 1


class TestPlan:
    def test_poles_stand_along_the_filled_lines(self, tr):
        import numpy as np
        from services.forest_planter import TerrainHeights

        # Inside the fixture's own box OSM has every NVE line: the gaps lie
        # beyond its north edge, so the ground here reaches 6 km north.
        heights = TerrainHeights(np.full((3001, 2151), 300.0), 2.0)
        fc = {"features": FIXTURE["osm_lines"] + _nve()}
        plan = pl.plan_power(fc, tr, heights, (4300.0, 6000.0))
        st = plan["stats"]
        # Only the part on the map counts: 3.36 km of the 66 kV line and the
        # 376 m distribution line (the rest of the 4.88 km lies off it).
        assert st["national"]["nve"]["km_filled"] == pytest.approx(3.73, abs=0.05)
        alone = pl.plan_power({"features": FIXTURE["osm_lines"]}, tr, heights, (4300.0, 6000.0))
        assert st["placed"] > alone["stats"]["placed"] + 15
        assert st["km"]["transmission"] > alone["stats"]["km"]["transmission"] + 3

    def test_inside_the_box_osm_already_has_every_line(self, tr):
        import numpy as np
        from services.forest_planter import TerrainHeights

        heights = TerrainHeights(np.full((1951, 2151), 300.0), 2.0)
        both = pl.plan_power({"features": FIXTURE["osm_lines"] + _nve()}, tr, heights, (4300.0, 3900.0))
        alone = pl.plan_power({"features": FIXTURE["osm_lines"]}, tr, heights, (4300.0, 3900.0))
        assert both["stats"]["placed"] == alone["stats"]["placed"]


# ---------------------------------------------------------------------------
# Fetching: paging and failure
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, j):
        self._j = j

    def raise_for_status(self):
        pass

    def json(self):
        return self._j


class _Client:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    async def get(self, url, params=None):
        self.calls.append(params)
        return _Resp(self.pages[min(len(self.calls) - 1, len(self.pages) - 1)])


BBOX = FIXTURE["bbox"]


class TestFetch:
    def test_pages_until_the_limit_is_not_exceeded(self):
        m = FIXTURE["masts"]
        c = _Client([{"features": m[:40], "exceededTransferLimit": True},
                     {"features": m[40:], "properties": {"exceededTransferLimit": False}}])
        got = asyncio.run(npw._query_layer(c, 4, BBOX))
        assert len(got) == 80
        assert [p["resultOffset"] for p in c.calls] == ["0", "40"]
        assert all(p["orderByFields"] == "objectid" for p in c.calls)

    def test_endless_paging_raises(self, monkeypatch):
        monkeypatch.setattr(npw, "MAX_PAGES", 3)
        c = _Client([{"features": FIXTURE["masts"][:10], "exceededTransferLimit": True}])
        with pytest.raises(RuntimeError):
            asyncio.run(npw._query_layer(c, 4, BBOX))

    def test_an_arcgis_error_raises(self):
        with pytest.raises(RuntimeError):
            asyncio.run(npw._query_layer(_Client([{"error": {"code": 400}}]), 4, BBOX))

    def _job(self):
        class J:
            pass
        j = J()
        j.degradations = []
        j.logs = []
        j.add_log = lambda msg, level="info": j.logs.append(msg)
        return j

    def test_nve_failure_is_a_warning_and_osm_only(self, monkeypatch):
        async def boom(bbox):
            raise RuntimeError("down")
        monkeypatch.setattr(npw, "fetch_nve", boom)
        job = self._job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["NO"], job))
        assert feats == [] and sources == {"nve": {"fetched": False, "reason": "request failed"}}
        assert [d["key"] for d in job.degradations] == ["power_nve_unavailable"]

    def test_nve_success(self, monkeypatch):
        async def ok(bbox):
            return _nve(), {"fetched": True, "ways": 36, "masts": 80}
        monkeypatch.setattr(npw, "fetch_nve", ok)
        job = self._job()
        feats, sources = asyncio.run(npw.fetch_national_power(BBOX, ["NO"], job))
        assert len(feats) == 36 and sources["nve"]["fetched"] is True
        assert job.degradations == []

    def test_other_countries_ask_nothing(self, monkeypatch):
        async def boom(bbox):
            raise AssertionError("must not be called")
        monkeypatch.setattr(npw, "fetch_nve", boom)
        job = self._job()
        assert asyncio.run(npw.fetch_national_power(BBOX, ["DK"], job)) == ([], {})
        assert job.degradations == []


# ---------------------------------------------------------------------------
# Pipeline step and the manifest block
# ---------------------------------------------------------------------------

class _Job:
    def __init__(self):
        self.options = {}
        self.osm_unfetched = set()
        self.degradations = []
        self.feature_sources = {}
        self.add_log = lambda *a, **k: None


class TestPipeline:
    def test_national_lines_join_the_power_category(self, monkeypatch, tmp_path):
        from services import map_generator as mg

        async def fake(bbox, countries, job=None):
            return _nve(), {"nve": {"fetched": True, "ways": 36, "masts": 80}}
        monkeypatch.setattr(npw, "fetch_national_power", fake)
        job = _Job()
        osm = {"power": {"type": "FeatureCollection", "features": list(FIXTURE["osm_lines"])}}
        asyncio.run(mg.step_fetch_national_power(osm, BBOX, ["NO"], tmp_path, job))
        assert len(osm["power"]["features"]) == 16 + 36
        assert (tmp_path / "national_power.geojson").exists()
        assert job.power_sources["nve"]["fetched"] is True
        assert "NVE" in job.feature_sources["power_national"]

    def test_a_failed_source_leaves_osm_alone(self, monkeypatch, tmp_path):
        from services import map_generator as mg

        async def fake(bbox, countries, job=None):
            return [], {"nve": {"fetched": False, "reason": "request failed"}}
        monkeypatch.setattr(npw, "fetch_national_power", fake)
        job = _Job()
        osm = {"power": {"type": "FeatureCollection", "features": list(FIXTURE["osm_lines"])}}
        asyncio.run(mg.step_fetch_national_power(osm, BBOX, ["NO"], tmp_path, job))
        assert len(osm["power"]["features"]) == 16
        assert not (tmp_path / "national_power.geojson").exists()

    def test_national_lines_alone_make_the_map_detected(self):
        from services.map_generator import powerlines_block

        job = _Job()
        job.options = {"features": {"power_lines": False}}
        job.power_sources = {"nve": {"fetched": True, "ways": 36, "masts": 80}}
        block = powerlines_block({"power": {"features": _nve()}}, job)
        assert block["detected"] is True and block["ways"] == 0
        assert block["sources"] == {"osm": {"fetched": True}, "nve": {"fetched": True, "ways": 36, "masts": 80}}
        empty = powerlines_block({}, job)
        assert empty["detected"] is False

    def test_osm_unfetched_with_nve(self):
        from services.map_generator import powerlines_block

        job = _Job()
        job.osm_unfetched = {"power"}
        job.options = {"features": {"power_lines": False}}
        job.power_sources = {"nve": {"fetched": True, "ways": 36, "masts": 80}}
        block = powerlines_block({"power": {"features": _nve()}}, job)
        assert block["fetched"] is False and block["detected"] is True
        assert block["sources"]["osm"] == {"fetched": False}

    def test_the_block_fits_the_schema(self):
        from tests.test_import_manifest import SCHEMA_PATH, _validate

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        sub = schema["properties"]["powerlines"]
        block = {"detected": True, "fetched": True, "source": "osm",
                 "sources": {"osm": {"fetched": True}, "nve": {"fetched": True, "ways": 36, "masts": 80}},
                 "national": {"nve": {"ways": 36, "km": 36.42, "km_filled": 4.88, "km_osm_has": 28.23,
                                      "km_duplicate": 3.35}},
                 "ways": 16, "option": "off"}
        assert _validate(block, sub, schema) == []
        for name, src in block["sources"].items():
            assert _validate(src, sub["properties"]["sources"]["additionalProperties"], schema) == [], name
        for name, nat in block["national"].items():
            item = sub["properties"]["national"]["additionalProperties"]
            assert set(nat) <= set(item["properties"]), name
        assert _validate({**block, "bogus": 1}, sub, schema)


class TestGuide:
    def test_the_guide_names_nve(self):
        from services.setup_guide_generator import SetupGuideGenerator  # noqa: F401
        import inspect
        import services.setup_guide_generator as sg

        src = inspect.getsource(sg)
        assert "NVE (the Norwegian grid register)" in src and 'if _matches("NVE")' in src
