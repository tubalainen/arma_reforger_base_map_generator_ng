"""#617: stone pedestrian streets on the base game's cobblestone road.

A ``highway=pedestrian`` or ``living_street`` way tagged ``sett``,
``paving_stones`` or ``cobblestone`` is built on ``RG_Road_Cobblestone_01``
at its own width (``ROAD_KIND_STONE``) instead of the narrow asphalt (#584).
Its surface stays asphalt: paint, bed and lights as before.

The cobblestone road's narrow ``RoadWidth`` is not measured yet (W0 of the
v2.0.0 round), so the feature is off until ``ROAD_STONE_MIN_WIDTH_M`` is set:
the tests below set it to a stand-in value where they need it on.
"""

from __future__ import annotations

import pytest

import config.roads as roads_config
from config.roads import (
    ROAD_KIND_FOOT_CYCLE,
    ROAD_KIND_PROP,
    ROAD_KIND_STONE,
    ROAD_STONE_PREFAB,
    road_width_for,
    road_width_override_m,
)
from services.osm_service import _process_road_elements
from services.road_processor import (
    classify_road_features,
    infer_road_surface,
    infer_road_width,
    road_kind,
    select_road_prefab,
)

STAND_IN_MIN_M = 3.5   # until the W0 probe gives the measured minimum


def _way(osm_id, **tags):
    return {"type": "way", "id": osm_id, "tags": tags,
            "geometry": [{"lon": 18.071, "lat": 59.325}, {"lon": 18.072, "lat": 59.3252}]}


@pytest.fixture
def measured(monkeypatch):
    monkeypatch.setattr(roads_config, "ROAD_STONE_MIN_WIDTH_M", STAND_IN_MIN_M)


def _kind(highway, tag):
    surface = infer_road_surface(highway, tag, "SE", is_in_urban=True)
    return road_kind(highway, surface, osm_surface=tag), surface


class TestUntilMeasured:
    def test_off_until_the_width_is_measured(self):
        """The shipped default: not measured, so no street is built on stone
        (at the prefab's 8 m it would reach into the house walls)."""
        assert roads_config.ROAD_STONE_MIN_WIDTH_M is None
        assert _kind("pedestrian", "sett") == ("", "asphalt")
        width = infer_road_width("pedestrian", "4.5", "", "asphalt")
        assert select_road_prefab("pedestrian", "asphalt", width) == "RG_Road_Asphalt_E_01_Narrow"


class TestWhichStreets:
    @pytest.mark.parametrize("highway, tag, stone", [
        ("pedestrian", "sett", True),
        ("pedestrian", "paving_stones", True),
        ("pedestrian", "cobblestone", True),
        ("pedestrian", "unhewn_cobblestone", True),
        ("living_street", "paving_stones", True),
        ("pedestrian", "asphalt", False),
        ("pedestrian", "", False),           # untagged: asphalt, as #584
        ("residential", "sett", False),      # scope: pedestrian and living streets
        ("tertiary", "cobblestone", False),
    ])
    def test_the_stone_streets(self, measured, highway, tag, stone):
        kind, surface = _kind(highway, tag)
        assert (kind == ROAD_KIND_STONE) is stone
        assert surface == "asphalt"            # painted asphalt either way

    def test_a_footway_of_sett_stays_a_path(self, measured):
        assert _kind("footway", "sett")[0] == ROAD_KIND_FOOT_CYCLE


class TestHowItIsBuilt:
    @pytest.mark.parametrize("width_tag, built, override", [
        ("", 6.0, 6.0),                      # the pedestrian default
        ("4.5", 4.5, 4.5),                   # Gamla stan
        ("15", 8.0, None),                   # never wider than the prefab
        ("2", STAND_IN_MIN_M, STAND_IN_MIN_M),   # never narrower than measured
    ])
    def test_on_the_cobblestone_road_at_its_own_width(self, measured, width_tag, built, override):
        width = infer_road_width("pedestrian", width_tag, "", "asphalt")
        prefab = select_road_prefab("pedestrian", "asphalt", width, ROAD_KIND_STONE)
        assert prefab == ROAD_STONE_PREFAB
        assert road_width_for(prefab, width, ROAD_KIND_STONE) == built
        assert road_width_override_m(prefab, built) == override

    def test_the_classifier_stamps_it(self, measured):
        features = {"type": "FeatureCollection", "features": _process_road_elements([
            _way(1, highway="pedestrian", surface="sett", width="4"),
            _way(2, highway="pedestrian", surface="asphalt", width="4"),
        ])}
        out = classify_road_features(features, None, "SE")["features"]
        props = [f["properties"] for f in out]
        assert [p[ROAD_KIND_PROP] for p in props] == [ROAD_KIND_STONE, ""]
        assert [p["inferred_surface"] for p in props] == ["asphalt", "asphalt"]
        assert [p["built_width_m"] for p in props] == [4.0, 4.0]

    def test_the_spline_gets_the_cobblestone_road(self, measured):
        from services.road_processor import process_roads

        features = {"type": "FeatureCollection", "features": _process_road_elements([
            _way(1, highway="pedestrian", surface="paving_stones", width="5"),
        ])}
        roads = process_roads(classify_road_features(features, None, "SE"), "SE")
        road = roads["roads"][0]
        assert road["enfusion_prefab"] == ROAD_STONE_PREFAB
        assert road["surface"] == "asphalt" and road["built_width_m"] == 5.0
