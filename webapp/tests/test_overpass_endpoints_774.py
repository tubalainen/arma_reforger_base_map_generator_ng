"""Every Overpass query of a job uses the mirror order its probe found (#774, #759).

The street-object and road-sign queries came after the main one and were sent
without ``endpoints``: they went to the public mirrors in their configured
order, past a healthy local sidecar, to mirrors the probe had just put last.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
from pathlib import Path

import pytest

from config.object_packs import SCANDI_OBJECTS, SFP_OBJECTS
from services import map_generator, osm_service

SERVICES = Path(map_generator.__file__).parent
BBOX = {"west": 17.20, "south": 59.25, "east": 17.21, "north": 59.26}
PROBED = [
    {"url": "http://sidecar.test/api/interpreter", "label": "Local Overpass", "slots": 8, "local": True},
    {"url": "http://public.test/api/interpreter", "label": "public", "probe_failed": True},
]
LATE_QUERIES = {"street objects", "road sign points"}


class _Flat:
    def wgs84_to_local(self, lon, lat):
        return lon, lat


@pytest.fixture
def network(monkeypatch):
    """No network. ``queries`` holds (query_type, endpoints) of each query,
    ``probes`` the country of each probe; ``answer`` is what a query gets."""
    from services import jordbruksverket
    from services.lantmateriet import byggnader_service, hydrografi_service, marktacke_service

    state = {"queries": [], "probes": [], "answer": {"elements": []}}

    async def probe(job=None, country=None):
        state["probes"].append(country)
        return PROBED

    async def query(query, max_retries=2, job=None, endpoints=None, http_timeout=0,
                    query_type="features"):
        state["queries"].append((query_type, endpoints))
        return state["answer"]

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(osm_service, "probe_overpass_mirrors", probe)
    monkeypatch.setattr(osm_service, "_run_overpass_query", query)
    monkeypatch.setattr(jordbruksverket, "fetch_sjv_fields", nothing)
    # Lantmäteriet down: the Swedish path then sends its OSM fallback queries too.
    monkeypatch.setattr(hydrografi_service, "fetch_lantmateriet_water", nothing)
    monkeypatch.setattr(marktacke_service, "fetch_lantmateriet_land_cover", nothing)
    monkeypatch.setattr(byggnader_service, "fetch_lm_buildings", nothing)
    return state


@pytest.mark.parametrize("answer", [{"elements": []}, None], ids=["answered", "every-query-fails"])
@pytest.mark.parametrize("lantmateriet", [True, False], ids=["swedish-path", "osm-path"])
def test_every_query_of_a_job_gets_the_probed_list(network, monkeypatch, tmp_path, lantmateriet, answer):
    from config.lantmateriet import LANTMATERIET_CONFIG

    monkeypatch.setattr(type(LANTMATERIET_CONFIG), "has_credentials", lambda _self: lantmateriet)
    network["answer"] = answer
    job = map_generator.MapGenerationJob("endpoints-774", [], {}, "session")
    packs = (SCANDI_OBJECTS, SFP_OBJECTS)

    async def run():
        osm_data = await map_generator.step_fetch_features(BBOX, "SE", tmp_path, job)
        await map_generator.step_street_objects(osm_data, BBOX, packs, job)
        await map_generator.step_plan_road_signs(BBOX, "SE", packs, _Flat(), job)

    asyncio.run(run())

    asked = [query_type for query_type, _ in network["queries"]]
    # Presence first: the main query and both late ones were sent.
    assert LATE_QUERIES < set(asked), asked
    if lantmateriet:
        assert "water" in asked and "forests and land use" in asked, asked
    assert [t for t, endpoints in network["queries"] if endpoints is not PROBED] == []
    assert network["probes"] == ["SE"], "the job must probe once"


def test_the_late_queries_work_without_a_probe(network):
    """Called on their own (no job), the steps fall back to the configured pool."""
    packs = (SCANDI_OBJECTS, SFP_OBJECTS)
    asyncio.run(map_generator.step_street_objects({}, BBOX, packs))
    asyncio.run(map_generator.step_plan_road_signs(BBOX, "SE", packs, _Flat()))
    assert network["queries"] == [("street objects", None), ("road sign points", None)]


def test_no_service_call_leaves_the_endpoints_out():
    """For the next query somebody adds: every call in services/ to an
    osm_service function that takes ``endpoints`` hands them over."""
    position = {
        name: list(inspect.signature(fn).parameters).index("endpoints")
        for name, fn in inspect.getmembers(osm_service, inspect.iscoroutinefunction)
        if "endpoints" in inspect.signature(fn).parameters
    }
    assert {"_run_overpass_query", "fetch_categories", "fetch_street_objects",
            "fetch_road_sign_points"} <= set(position)
    seen, missing = set(), []
    for path in SERVICES.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", None))
            if name not in position:
                continue
            seen.add(name)
            if len(node.args) <= position[name] and "endpoints" not in {k.arg for k in node.keywords}:
                missing.append(f"{path.name}:{node.lineno} {name}")
    assert {"fetch_street_objects", "fetch_road_sign_points"} <= seen
    assert missing == []
