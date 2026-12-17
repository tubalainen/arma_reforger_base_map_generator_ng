"""#584: pedestrian streets (``highway=pedestrian``) are built as roads.

Before #584 the road query left the value out, so a town's pedestrian
streets were never built, and neither were their bridges: in central
Stockholm (59.30-59.34 N, 18.02-18.10 E) Riksbron, Stallbron and the bridge
at Blekholmstorget, which #570 reported. A pedestrian *square* (the same
value with ``area=yes``) is not a street: built as a spline it would be a
ring road round the square, so it stays out of the roads and its bridge
stays reported.

The ways below are modelled on the Stockholm ones (local Overpass,
2026-12-17).
"""

from __future__ import annotations

import pytest

from config.roads import (
    OSM_ROAD_TAGS,
    ROAD_CLASS_RANK,
    ROAD_LINE_ONLY_CLASSES,
    ROAD_STREET_CLASSES,
    road_width_for,
    road_width_override_m,
)
from services import osm_service
from services.osm_service import (
    _process_road_elements,
    build_overpass_query,
    is_road_way,
    is_unlisted_bridge,
    split_elements_by_category,
)
from services.road_processor import (
    classify_road_features,
    infer_road_surface,
    infer_road_width,
    select_road_prefab,
)

BBOX = {"south": 59.30, "west": 18.02, "north": 59.34, "east": 18.10}


def _way(osm_id, points=((18.065, 59.327), (18.066, 59.328)), **tags):
    return {"type": "way", "id": osm_id, "tags": tags,
            "geometry": [{"lon": lon, "lat": lat} for lon, lat in points]}


RIKSBRON = _way(141844586, highway="pedestrian", bridge="yes", layer="1",
                surface="sett", name="Riksbron")
DROTTNINGGATAN = _way(4250000, highway="pedestrian", surface="paving_stones",
                      name="Drottninggatan")
UNTAGGED = _way(4250001, highway="pedestrian")
_SQUARE_RING = ((18.06, 59.33), (18.061, 59.33), (18.061, 59.331), (18.06, 59.331), (18.06, 59.33))
SQUARE = _way(4250002, _SQUARE_RING, highway="pedestrian", area="yes", surface="sett")
SQUARE_ON_A_BRIDGE = _way(1275345661, _SQUARE_RING, highway="pedestrian", area="yes",
                          bridge="yes", layer="1", surface="sett")
# A closed way without area=yes is a street that runs round in a loop.
LOOP_STREET = _way(4250003, _SQUARE_RING, highway="pedestrian")
STEPS_BRIDGE = _way(35213099, highway="steps", bridge="yes")


class TestTheQuery:
    def test_the_road_query_asks_for_pedestrian_streets_not_squares(self):
        query = build_overpass_query(BBOX, ["roads"])
        assert 'way["highway"="pedestrian"]["area"!="yes"];' in query

    def test_it_rides_in_the_merged_query(self):
        query = build_overpass_query(BBOX, osm_service.ALL_CATEGORIES)
        assert 'way["highway"="pedestrian"]["area"!="yes"];' in query

    def test_the_line_only_classes(self):
        assert ROAD_LINE_ONLY_CLASSES == ("pedestrian",)


class TestTheClassifierMirrorsIt:
    @pytest.mark.parametrize("way, road", [
        (RIKSBRON, True), (DROTTNINGGATAN, True), (UNTAGGED, True), (LOOP_STREET, True),
        (SQUARE, False), (SQUARE_ON_A_BRIDGE, False), (STEPS_BRIDGE, False),
        (_way(1, highway="pedestrian", area="no"), True),
    ])
    def test_is_road_way(self, way, road):
        assert is_road_way(way["tags"]) is road

    def test_the_streets_are_roads_the_squares_are_not(self):
        ways = [RIKSBRON, DROTTNINGGATAN, UNTAGGED, SQUARE, SQUARE_ON_A_BRIDGE, LOOP_STREET]
        roads = split_elements_by_category(ways)["roads"]
        assert [w["id"] for w in roads] == [141844586, 4250000, 4250001, 4250003]

    def test_a_street_bridge_is_built_and_not_reported(self):
        assert not is_unlisted_bridge(RIKSBRON)
        assert is_unlisted_bridge(SQUARE_ON_A_BRIDGE)
        summary = osm_service.unlisted_bridge_summary([RIKSBRON, SQUARE_ON_A_BRIDGE, STEPS_BRIDGE])
        assert summary["by_value"] == {"pedestrian": 1, "steps": 1}
        assert summary["osm_ids"] == {"pedestrian": [1275345661], "steps": [35213099]}

    def test_a_tram_in_a_pedestrian_street_stays_a_road(self):
        tram = _way(7, highway="pedestrian", railway="tram")
        buckets = split_elements_by_category([tram])
        assert [w["id"] for w in buckets["roads"]] == [7]
        assert buckets["railways"] == []


class TestHowItIsBuilt:
    def test_the_row(self):
        row = OSM_ROAD_TAGS["pedestrian"]
        assert row == {"width": 6, "surface": "asphalt",
                       "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"}

    @pytest.mark.parametrize("tag", ["", "sett", "paving_stones", "asphalt", "concrete"])
    @pytest.mark.parametrize("urban", [True, False])
    def test_paved_in_town_and_on_a_bridge(self, tag, urban):
        assert infer_road_surface("pedestrian", tag, "SE", is_in_urban=urban) == "asphalt"

    @pytest.mark.parametrize("width_tag, built, override", [
        ("", 6.0, 6.0),          # no tag: 384 of Stockholm's 413 streets
        ("4.5", 4.5, 4.5),
        ("15", 8.0, None),       # never wider than the prefab
        ("0.75", 3.5, 3.5),      # never narrower than the measured minimum
    ])
    def test_the_width(self, width_tag, built, override):
        width = infer_road_width("pedestrian", width_tag, "", "asphalt")
        prefab = select_road_prefab("pedestrian", "asphalt", width)
        assert prefab == "RG_Road_Asphalt_E_01_Narrow"
        assert road_width_for(prefab, width) == built
        assert road_width_override_m(prefab, built) == override

    def test_it_ranks_with_the_living_street_and_keeps_its_profile(self):
        assert ROAD_CLASS_RANK["pedestrian"] == ROAD_CLASS_RANK["living_street"]
        assert "pedestrian" in ROAD_STREET_CLASSES

    def test_the_classifier_stamps_it(self):
        features = {"type": "FeatureCollection",
                    "features": _process_road_elements([RIKSBRON, UNTAGGED])}
        out = classify_road_features(features, None, "SE")["features"]
        assert [f["properties"]["inferred_surface"] for f in out] == ["asphalt", "asphalt"]
        assert [f["properties"]["built_width_m"] for f in out] == [6.0, 6.0]
        # No ditches: not a rural road class, and Riksbron is a bridge.
        assert not any(f["properties"]["ditch"] for f in out)


class TestTheBridgeGetsADeck:
    def test_riksbron_gets_a_deck(self):
        from services.coordinate_transformer import CoordinateTransformer
        from services.road_bridges import plan_bridges, plan_for_road

        bbox = {"south": 59.325, "west": 18.062, "north": 59.330, "east": 18.070}
        transformer = CoordinateTransformer(bbox=bbox, crs="EPSG:3006",
                                            terrain_size_m=(512.0, 512.0))
        # Riksbron's 52 m across Norrström, south to north, and the streets
        # it carries on to at each bank.
        a, b = (18.0660, 59.3268), (18.0662, 59.3273)
        ways = [
            _way(141844586, (a, b), highway="pedestrian", bridge="yes", layer="1",
                 surface="sett", name="Riksbron"),
            _way(10, ((18.0659, 59.3262), a), highway="pedestrian", name="Riksgatan"),
            _way(11, (b, (18.0663, 59.3279)), highway="pedestrian", name="Riksgatan"),
        ]
        roads = classify_road_features(
            {"type": "FeatureCollection", "features": _process_road_elements(ways)}, None, "SE",
        )
        plans, _ = plan_bridges(roads, transformer)
        plan = plan_for_road(plans, [141844586])
        assert plan is not None
        assert not plan.wide and plan.built_width_m == 6.0
        assert plan.length_m == pytest.approx(56.0, abs=3.0)


SQUARE_RELATION = {"type": "relation", "id": 3862776,
                   "tags": {"highway": "pedestrian", "type": "multipolygon", "name": "Norrmalmstorg",
                            "surface": "paving_stones"},
                   "members": [{"type": "way", "ref": 9, "role": "outer",
                                "geometry": [{"lon": lon, "lat": lat} for lon, lat in _SQUARE_RING]}]}


class TestTheSquaresArePaved:
    def test_the_sites_query_asks_for_them(self):
        query = build_overpass_query(BBOX, ["sites"])
        assert 'way["highway"="pedestrian"]["area"="yes"];' in query
        assert 'relation["highway"="pedestrian"]["type"="multipolygon"];' in query

    def test_the_classifier_mirrors_it(self):
        ways = [RIKSBRON, SQUARE, SQUARE_ON_A_BRIDGE, LOOP_STREET, SQUARE_RELATION,
                {"type": "relation", "id": 5, "tags": {"highway": "pedestrian", "type": "route"}}]
        buckets = split_elements_by_category(ways, ["roads", "sites"])
        assert [e["id"] for e in buckets["sites"]] == [4250002, 1275345661, 3862776]
        assert [e["id"] for e in buckets["roads"]] == [141844586, 4250003]

    def test_a_square_is_a_site_area_painted_by_its_surface(self):
        from services.osm_service import _process_site_elements
        from services.sites import site_surface

        gravel = _way(8, _SQUARE_RING, highway="pedestrian", area="yes", surface="fine_gravel")
        untagged = _way(6, _SQUARE_RING, highway="pedestrian", area="yes")
        features = _process_site_elements([SQUARE, untagged, gravel, SQUARE_RELATION])
        assert [f["properties"]["site"] for f in features] == ["area"] * 4
        assert {f["properties"]["type"] for f in features} == {"pedestrian_area"}
        assert [site_surface(f["properties"]) for f in features] == [
            "asphalt", "asphalt", "gravel", "asphalt"]
        assert all(f["geometry"]["type"] in ("Polygon", "MultiPolygon") for f in features)
