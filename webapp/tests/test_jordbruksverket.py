"""Jordbruksverket field fetcher (#394, G1). Fixture: the live WFS south of Uppsala, 2026-12-12."""

import asyncio
import copy
import json
from pathlib import Path

import pytest

import services.jordbruksverket as sjv
from config.jordbruksverket import CROP_GROUP_BY_CODE, CROP_GROUPS, SJV_LAYERS

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sjv_fields_uppsala.json")
                     .read_text(encoding="utf-8"))
BBOX = FIXTURE["bbox"]
TYPE_TO_KEY = {v: k for k, v in SJV_LAYERS.items()}


def _raw():
    return {k: copy.deepcopy(FIXTURE[k]["features"]) for k in ("block", "parcel", "meadow")}


class _Resp:
    def __init__(self, j):
        self._j = j

    def raise_for_status(self):
        pass

    def json(self):
        return self._j


class _Client:
    """Answers from the fixture; ``fail`` maps a layer key to how many calls fail first."""

    def __init__(self, fail=None, answers=None):
        self.fail = dict(fail or {})
        self.answers = answers or {k: FIXTURE[k] for k in ("block", "parcel", "meadow")}
        self.calls = []

    async def get(self, url, params=None):
        key = TYPE_TO_KEY[params["typeNames"]]
        self.calls.append((key, params))
        if self.fail.get(key, 0) > 0:
            self.fail[key] -= 1
            raise RuntimeError("down")
        return _Resp(copy.deepcopy(self.answers[key]))


def _job():
    class J:
        pass
    j = J()
    j.degradations = []
    j.logs = []
    j.add_log = lambda msg, level="info": j.logs.append(msg)
    return j


def _keys(job):
    return [d["key"] for d in job.degradations]


class TestCropCodes:
    def test_each_code_has_one_group(self):
        assert sum(len(v) for v in CROP_GROUPS.values()) == len(CROP_GROUP_BY_CODE)

    def test_known_and_unknown(self):
        assert sjv.crop_group(2) == "cereal"      # Vårkorn
        assert sjv.crop_group("50") == "ley"      # Slåtter- & betesvall på åkermark
        assert sjv.crop_group(52) == "pasture"    # Betesmark (ej åker)
        # 74 is not in Bilaga 1; JO0104 2025 names it Grönsaksodling (köksväxter).
        assert sjv.crop_group(74) == "horticulture"
        assert sjv.crop_group(82) == "wetland"    # Våtmark
        assert sjv.crop_group(999) == "unknown"
        assert sjv.crop_group(None) == "unknown"


class TestNormalise:
    def test_fixture(self):
        out = sjv.normalise(_raw())
        assert out["counts"] == {"block": 33, "parcel": 20, "meadow": 7}
        groups = {f["properties"]["crop_group"] for f in out["parcel"]}
        assert groups == {"cereal", "fallow", "energy_wood", "pasture", "ley"}
        lands = [f["properties"]["land_type"] for f in out["block"]]
        assert (lands.count("arable"), lands.count("pasture"),
                lands.count("permanent_crop"), lands.count("permanent_grass")) == (18, 12, 2, 1)
        assert out["unknown_crop_codes"] == {} and out["unknown_land_types"] == {}
        grass = {f["properties"]["crop_code"] for f in out["parcel"] if f["properties"]["grass"]}
        assert grass == {60, 77, 52, 49}
        assert all(f["properties"]["habitat"] for f in out["meadow"])

    def test_unknown_code_is_counted_not_dropped(self):
        raw = _raw()
        raw["parcel"][0]["properties"]["grdkod_mar"] = 999
        out = sjv.normalise(raw)
        assert out["counts"]["parcel"] == 20
        assert out["unknown_crop_codes"] == {"999": 1}

    def test_unknown_land_type_is_counted(self):
        raw = _raw()
        raw["block"][0]["properties"]["agoslag"] = "Något nytt"
        out = sjv.normalise(raw)
        assert out["unknown_land_types"] == {"Något nytt": 1}

    def test_non_polygons_are_skipped(self):
        raw = _raw()
        raw["block"][0]["geometry"] = None
        assert sjv.normalise(raw)["counts"]["block"] == 32


class TestCheckAnswer:
    def test_a_real_answer_passes(self):
        assert len(sjv.check_answer(FIXTURE["parcel"])) == 20

    def test_cut_answer_is_rejected(self):
        j = copy.deepcopy(FIXTURE["parcel"])
        j["features"] = j["features"][:5]
        with pytest.raises(sjv.SjvBadAnswer):
            sjv.check_answer(j)

    def test_answer_without_a_count_is_rejected(self):
        j = copy.deepcopy(FIXTURE["parcel"])
        j.pop("numberMatched")
        j.pop("totalFeatures")
        with pytest.raises(sjv.SjvBadAnswer):
            sjv.check_answer(j)

    @pytest.mark.parametrize("j", [{}, [], {"type": "FeatureCollection"}, {"error": "x"}])
    def test_other_json_is_rejected(self, j):
        with pytest.raises(sjv.SjvBadAnswer):
            sjv.check_answer(j)


class TestParams:
    def test_bbox_is_lon_lat_crs84(self):
        p = sjv._params(SJV_LAYERS["block"], BBOX)
        assert p["bbox"] == "17.62,59.81,17.65,59.83,urn:ogc:def:crs:OGC:1.3:CRS84"
        assert p["srsName"].endswith("CRS84") and p["outputFormat"] == "application/json"


class TestFetch:
    def test_clean_run(self):
        job = _job()
        out = asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=_Client()))
        assert out["counts"] == {"block": 33, "parcel": 20, "meadow": 7}
        assert out["status"] == {"fetched": True, "failed_layers": []}
        assert _keys(job) == [] and "33 field block(s)" in job.logs[-1]

    def test_retry_sweep_recovers_without_degradation(self):
        c = _Client(fail={"parcel": 1})
        job = _job()
        out = asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=c))
        assert out["counts"]["parcel"] == 20 and _keys(job) == []
        assert [k for k, _ in c.calls].count("parcel") == 2

    def test_layer_down_is_partial(self):
        job = _job()
        out = asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=_Client(fail={"meadow": 9})))
        assert out["counts"] == {"block": 33, "parcel": 20, "meadow": 0}
        assert out["status"]["failed_layers"] == ["meadow"]
        assert _keys(job) == ["fields_sjv_partial"]

    def test_all_down_is_none_and_unavailable(self):
        job = _job()
        c = _Client(fail={"block": 9, "parcel": 9, "meadow": 9})
        assert asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=c)) is None
        assert _keys(job) == ["fields_sjv_unavailable"]

    def test_bad_answer_counts_as_a_failure(self):
        bad = {k: FIXTURE[k] for k in ("block", "parcel", "meadow")}
        bad["block"] = {"type": "FeatureCollection", "features": []}   # no count: not the service
        job = _job()
        out = asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=_Client(answers=bad)))
        assert out["status"]["failed_layers"] == ["block"]
        assert _keys(job) == ["fields_sjv_partial"]

    def test_no_farmland_is_a_clean_empty_run(self):
        empty = {"type": "FeatureCollection", "features": [], "numberMatched": 0}
        job = _job()
        c = _Client(answers={k: empty for k in ("block", "parcel", "meadow")})
        out = asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=c))
        assert out["counts"] == {"block": 0, "parcel": 0, "meadow": 0}
        assert _keys(job) == []

    def test_watchdog(self, monkeypatch):
        monkeypatch.setattr(sjv, "SJV_WATCHDOG_S", 0.05)

        class Slow(_Client):
            async def get(self, url, params=None):
                await asyncio.sleep(1)

        job = _job()
        assert asyncio.run(sjv.fetch_sjv_fields(BBOX, job, client=Slow())) is None
        assert _keys(job) == ["fields_sjv_unavailable"]


def test_catalogue_has_the_keys():
    from services.degraded_run import _CATALOGUE
    assert "fields_sjv_unavailable" in _CATALOGUE and "fields_sjv_partial" in _CATALOGUE
