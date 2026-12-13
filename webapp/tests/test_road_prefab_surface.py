"""
A road's prefab paints the surface the road was classified as (#266).

``OSM_ROAD_TAGS`` holds one static prefab per highway type, and before #266
that prefab was used whatever surface the road had: on SE_59N_16E 23 of 38
roads got a generator painting a different surface than their spline — gravel
lanes as asphalt with dashed centre lines, dirt tracks as gravel trails.

The invariant is the issue's own: ``PREFAB_SURFACE[prefab] == surface`` for
every emitted road.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.roads import (  # noqa: E402
    KNOWN_ROAD_PREFABS,
    OSM_ROAD_TAGS,
    PREFAB_GUIDS,
    PREFAB_SURFACE,
    ROAD_PREFAB_BY_CLASS,
)
from services.road_processor import process_roads  # noqa: E402

# Explicit OSM surface tags, one per surface the classifier can return, plus
# no tag at all (country rule / urban context decide).
SURFACE_TAGS = (None, "asphalt", "unpaved", "gravel", "dirt", "ground")


def _every_highway_with_every_surface() -> dict:
    features = []
    osm_id = 0
    for i, highway in enumerate(sorted(OSM_ROAD_TAGS)):
        for j, tag in enumerate(SURFACE_TAGS):
            osm_id += 1
            lat = 58.0 + osm_id * 0.001
            props = {"highway": highway, "osm_id": osm_id, "name": f"r{osm_id}"}
            if tag is not None:
                props["surface"] = tag
            features.append({
                "type": "Feature",
                # Disjoint, so the topology pass cannot stitch any two together.
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[15.0, lat], [15.001, lat], [15.002, lat]],
                },
                "properties": props,
            })
    return {"type": "FeatureCollection", "features": features}


@pytest.fixture(scope="module")
def emitted() -> list[dict]:
    return process_roads(_every_highway_with_every_surface(), "SE")["roads"]


def test_fixture_has_roads_whose_surface_contradicts_their_tag_row(emitted):
    """Presence: the case #266 is about must actually be in the fixture."""
    contradicting = [
        r for r in emitted
        if PREFAB_SURFACE[OSM_ROAD_TAGS[r["highway_type"]]["enfusion_prefab"]] != r["surface"]
    ]
    assert len(emitted) == len(OSM_ROAD_TAGS) * len(SURFACE_TAGS)
    # Every highway type is emitted with every surface the classifier returns.
    assert {r["surface"] for r in emitted} == {"asphalt", "gravel", "dirt"}
    assert len(contradicting) > 50


def test_every_prefab_paints_its_roads_surface(emitted):
    wrong = [
        (r["highway_type"], r["surface"], r["width_m"], r["enfusion_prefab"])
        for r in emitted
        if PREFAB_SURFACE.get(r["enfusion_prefab"]) != r["surface"]
    ]
    assert not wrong, f"{len(wrong)} road(s) get a prefab of another surface: {wrong[:8]}"


def test_every_prefab_is_catalogued_with_a_guid(emitted):
    for r in emitted:
        assert r["enfusion_prefab"] in KNOWN_ROAD_PREFABS
        assert r["enfusion_prefab"] in PREFAB_GUIDS


def test_class_choice_survives_when_the_surface_agrees(emitted):
    """The tag row still picks *which* asphalt road: motorway stays E_03."""
    by = {(r["highway_type"], r["surface"]): r["enfusion_prefab"] for r in emitted}
    for highway, row in OSM_ROAD_TAGS.items():
        surface = PREFAB_SURFACE[row["enfusion_prefab"]]
        assert by[(highway, surface)] == row["enfusion_prefab"], highway


@pytest.mark.parametrize("highway, tag, prefab", [
    # The reported roads: 5 m residential and 4 m unclassified gravel lanes
    # ("Almas väg", "Lötviksvägen") were asphalt with dashed centre lines.
    ("residential", "unpaved", "RG_Road_Forest_01"),
    ("unclassified", "unpaved", "RG_Road_Forest_01"),
    # #465: an unpaved service way and a track are roads, not trails.
    ("service", "unpaved", "RG_Road_Forest_01"),
    ("track", "gravel", "RG_Road_Forest_01"),
    # Both directions of the dirt/gravel swap the issue reported.
    ("track", "dirt", "RG_Road_Dirt_01"),
    ("path", "gravel", "RG_TrailGravel_01"),
    ("bridleway", "unpaved", "RG_TrailGravel_01"),
])
def test_reported_roads(emitted, highway, tag, prefab):
    (road,) = [
        r for r in emitted
        if r["highway_type"] == highway and r["name"] in _names(highway, tag)
    ]
    assert road["enfusion_prefab"] == prefab


def _names(highway: str, tag: str) -> set[str]:
    return {
        f["properties"]["name"]
        for f in _every_highway_with_every_surface()["features"]
        if f["properties"]["highway"] == highway and f["properties"].get("surface") == tag
    }


def test_by_class_table_paints_its_own_key():
    for (surface, _width_class), prefab in ROAD_PREFAB_BY_CLASS.items():
        assert PREFAB_SURFACE[prefab] == surface


def test_medium_gravel_is_the_forest_road():
    """Decided on #266: a 4–7 m gravel road is RG_Road_Forest_01 (4.5 m), not a trail."""
    assert ROAD_PREFAB_BY_CLASS[("gravel", "medium")] == "RG_Road_Forest_01"
    assert ROAD_PREFAB_BY_CLASS[("gravel", "narrow")] == "RG_TrailGravel_01"
