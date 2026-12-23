"""The probe keeps a healthy sidecar (#778); OVERPASS_LOCAL_ONLY keeps every
query off the public mirrors (#779).

Everything runs through the real probe and query code over a mock transport,
which records the host of every request.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from config import overpass_local as cfg
from config.object_packs import SCANDI_OBJECTS, SFP_OBJECTS
from services import map_generator, osm_service

LOCAL_HOST = "sidecar.test"
BBOX = {"west": 17.20, "south": 59.25, "east": 17.21, "north": 59.26}
OK = {"osm3s": {"timestamp_osm_base": "2026-12-20T10:00:00Z"}, "elements": []}
DUPLICATE = ("<html><body><p><strong style=\"color:#FF0000\">Error</strong>: runtime error: open64: 0 Success "
             "/osm3s_osm_base Dispatcher_Client::request_read_and_idx::duplicate_query </p></body></html>")
PACKS = (SCANDI_OBJECTS, SFP_OBJECTS)
_REAL_CLIENT = httpx.AsyncClient


def _ok(_query):
    return httpx.Response(200, json=OK)


def _down(_query):
    raise httpx.ConnectError("refused")


class _Flat:
    def wgs84_to_local(self, lon, lat):
        return lon, lat


@pytest.fixture
def net(monkeypatch, tmp_path):
    """``net["local"]`` answers the sidecar's queries; public mirrors always
    answer. ``net["hosts"]`` is every host asked, ``net["sent"]`` the queries."""
    for var in ("OVERPASS_LOCAL_REGION", "OVERPASS_LOCAL_ONLY", "OVERPASS_PLANET_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OVERPASS_LOCAL_COUNTRIES", "SE")
    monkeypatch.setenv("OVERPASS_LOCAL_URL", f"http://{LOCAL_HOST}/api/interpreter")
    monkeypatch.setenv("OVERPASS_LOCAL_MARKER_PATH", str(tmp_path / "none.txt"))
    state = {"local": _ok, "hosts": [], "sent": []}

    async def handle(request):
        state["hosts"].append(request.url.host)
        if request.method == "GET":
            return httpx.Response(200, text="Rate limit: 2")
        query = dict(httpx.QueryParams(request.content.decode()))["data"]
        state["sent"].append((request.url.host, query))
        return state["local"](query) if request.url.host == LOCAL_HOST else _ok(query)

    def client(*_a, **kwargs):
        return _REAL_CLIENT(transport=httpx.MockTransport(handle), timeout=kwargs.get("timeout", 5))

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(osm_service.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(osm_service.overpass_cache, "load", lambda query: None)
    monkeypatch.setattr(osm_service.overpass_cache, "store", lambda query, payload: None)
    return state


def _healthy(endpoints):
    return {ep["label"] for ep in endpoints if not ep.get("probe_failed")}


# --- #778 -------------------------------------------------------------------

def test_a_sidecar_that_refuses_repeated_queries_stays_healthy(net):
    seen = set()

    def dispatcher(query):
        if query in seen:
            return httpx.Response(200, text=DUPLICATE, headers={"content-type": "text/html"})
        seen.add(query)
        return _ok(query)

    net["local"] = dispatcher
    for _ in range(5):
        assert "Local Overpass" in _healthy(asyncio.run(osm_service.probe_overpass_mirrors(None, "SE")))
    # Presence first: the stub does refuse a repeat.
    assert "duplicate_query" in dispatcher(next(iter(seen))).text


@pytest.mark.parametrize("answer", [
    _down,
    lambda q: httpx.Response(504),
    lambda q: httpx.Response(200, text=DUPLICATE),
    lambda q: httpx.Response(200, json={"osm3s": {"timestamp_osm_base": ""}, "elements": []}),
], ids=["down", "504", "error-page", "empty-database"])
def test_a_sidecar_that_is_down_or_empty_fails_the_probe(net, answer):
    net["local"] = answer
    endpoint = {"url": cfg.local_url(), "label": "Local Overpass", "slots": 8, "local": True}

    async def probe():
        async with httpx.AsyncClient() as client:
            return await osm_service._probe_one_mirror(client, endpoint)

    _, healthy, _ = asyncio.run(probe())
    assert LOCAL_HOST in net["hosts"]
    assert healthy is False


def test_the_probe_names_the_overpass_error(net, caplog):
    caplog.set_level("INFO", logger="services.osm_service")
    net["local"] = lambda q: httpx.Response(200, text=DUPLICATE)
    test_a_sidecar_that_is_down_or_empty_fails_the_probe(net, net["local"])
    assert any("duplicate_query" in r.getMessage() for r in caplog.records)


# --- #779 -------------------------------------------------------------------

def _run_job(tmp_path, monkeypatch):
    """The feature fetch and both late queries of one job, on the OSM path."""
    from config.lantmateriet import LANTMATERIET_CONFIG
    from services import jordbruksverket

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(jordbruksverket, "fetch_sjv_fields", nothing)
    monkeypatch.setattr(type(LANTMATERIET_CONFIG), "has_credentials", lambda _self: False)
    job = map_generator.MapGenerationJob("local-only", [], {}, "session")

    async def run():
        data = await map_generator.step_fetch_features(BBOX, "SE", tmp_path, job)
        await map_generator.step_street_objects(data, BBOX, PACKS, job)
        await map_generator.step_plan_road_signs(BBOX, "SE", PACKS, _Flat(), job)
        return data

    return job, asyncio.run(run())


def _keys(job):
    return [d["key"] for d in job.degradations]


@pytest.mark.parametrize("env", [
    {},
    {"OVERPASS_LOCAL_COUNTRIES": "NO"},
    {"OVERPASS_LOCAL_COUNTRIES": "SE,XX"},
    {"OVERPASS_LOCAL_COUNTRIES": ""},
], ids=["sidecar-down", "country-not-covered", "broken-config", "no-sidecar-configured"])
def test_local_only_never_asks_a_public_mirror(net, monkeypatch, tmp_path, env):
    net["local"] = _down
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # Presence first: without the switch the same job does reach public mirrors.
    _run_job(tmp_path, monkeypatch)
    assert set(net["hosts"]) - {LOCAL_HOST}
    net["hosts"].clear()

    monkeypatch.setenv("OVERPASS_LOCAL_ONLY", "1")
    job, data = _run_job(tmp_path, monkeypatch)

    assert set(net["hosts"]) <= {LOCAL_HOST}, net["hosts"]
    assert data["roads"]["features"] == []                       # the run went on
    assert _keys(job)[0] == "overpass_local_only"                 # named first
    assert "roads_unavailable" in _keys(job)
    assert any("OVERPASS_LOCAL_ONLY" in e["message"] and e["level"] == "error" for e in job.logs)


def test_local_only_with_a_healthy_sidecar_is_a_clean_run(net, monkeypatch, tmp_path):
    monkeypatch.setenv("OVERPASS_LOCAL_ONLY", "1")
    job, _ = _run_job(tmp_path, monkeypatch)
    assert set(net["hosts"]) == {LOCAL_HOST}
    assert job.degradations == []


def test_local_only_tells_when_the_sidecar_dies_before_the_late_queries(net, monkeypatch, tmp_path):
    monkeypatch.setenv("OVERPASS_LOCAL_ONLY", "1")

    def dies(query):
        return _down(query) if '"amenity"="fuel"' in query or "->.signs" in query else _ok(query)

    net["local"] = dies
    job, _ = _run_job(tmp_path, monkeypatch)
    assert any("->.signs" in q for _, q in net["sent"])
    assert set(net["hosts"]) == {LOCAL_HOST}
    assert _keys(job) == ["overpass_local_only"]


@pytest.mark.parametrize("endpoints", [None, [], [{"url": "http://public.test/api/interpreter"}]])
def test_local_only_holds_whatever_list_a_query_gets(net, monkeypatch, endpoints):
    query = "[out:json];node(5);out;"
    if endpoints != []:
        assert asyncio.run(osm_service._run_overpass_query(query, endpoints=endpoints)) == OK
        net["hosts"].clear()
    monkeypatch.setenv("OVERPASS_LOCAL_ONLY", "1")
    assert asyncio.run(osm_service._run_overpass_query(query, endpoints=endpoints)) is None
    assert net["hosts"] == []


@pytest.mark.parametrize("probed, asked", [([], False), (None, True)], ids=["nothing-allowed", "no-probe"])
def test_an_empty_list_is_not_a_missing_one(net, monkeypatch, tmp_path, probed, asked):
    """``[]`` from the probe means no mirror may be used, ``None`` that there
    was no probe. OVERPASS_LOCAL_ONLY is off: its own guard would hide a mix-up."""
    async def probe(job=None, country=None):
        return probed

    monkeypatch.setattr(osm_service, "probe_overpass_mirrors", probe)
    job, _ = _run_job(tmp_path, monkeypatch)
    assert job.overpass_endpoints == probed
    sent = [query for _, query in net["sent"]]
    for part in ('way["highway"', '"amenity"="fuel"', "->.signs"):   # main, street objects, signs
        assert any(part in query for query in sent) is asked, part
    assert bool(net["hosts"]) is asked


def test_the_status_does_not_promise_public_mirrors(net, monkeypatch):
    from services.overpass_local import get_local_status

    net["local"] = _down
    assert "Public mirrors are being used" in asyncio.run(get_local_status())["message"]
    monkeypatch.setenv("OVERPASS_LOCAL_ONLY", "1")
    message = asyncio.run(get_local_status())["message"]
    assert "Public mirrors" not in message and "without OpenStreetMap data" in message


def test_the_notice_fits_the_catalogue():
    from services.degraded_run import entry

    assert "OVERPASS_LOCAL_ONLY" in json.dumps(entry("overpass_local_only"))
