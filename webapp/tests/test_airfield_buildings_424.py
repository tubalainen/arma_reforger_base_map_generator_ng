"""#424: an airfield's hangars, terminal and control tower.

Karlstad Airport (SE_59N_13E, v1.37.0): five OSM hangars became four barns
and a factory hall, the terminal a municipal office, and no tower was
placed. Lantmäteriet registers the hangars as outbuildings and the terminal
as a public building; only OSM says what they are.
"""

from __future__ import annotations

from shapely.geometry import box, mapping

from config import lm_buildings as cfg
from services.aeroways import aerodrome_polygons, mark_airfield_buildings
from services.lantmateriet import byggnader_service as bs
from services.osm_service import _building_properties, _process_landmark_elements


def _f(poly, **props):
    return {"type": "Feature", "geometry": mapping(poly), "properties": props}


def _fc(*feats):
    return {"type": "FeatureCollection", "features": list(feats)}


# --- What OSM says a building is ------------------------------------------

class TestOsmTags:
    def test_hangar_by_building_or_aeroway(self):
        assert _building_properties({"building": "hangar"}, 1, "way")["building_type"] == "hangar"
        assert _building_properties(
            {"building": "yes", "aeroway": "hangar"}, 1, "way")["building_type"] == "hangar"

    def test_terminal_by_aeroway_over_building_transportation(self):
        props = _building_properties(
            {"building": "transportation", "aeroway": "terminal"}, 1, "way")
        assert props["building_type"] == "terminal"

    def test_tower_on_a_building_outline(self):
        assert _building_properties(
            {"building": "yes", "aeroway": "tower"}, 1, "way")["building_type"] == "control_tower"
        assert _building_properties(
            {"building": "yes", "man_made": "tower", "service": "aircraft_control"},
            1, "way")["building_type"] == "control_tower"

    def test_other_buildings_unchanged(self):
        # The guard is tested against a populated case above; here the
        # untouched path keeps its old values.
        assert _building_properties({"building": "transportation"}, 1, "way")["building_type"] == "transportation"
        assert _building_properties({"building": "yes", "amenity": "school"}, 1, "way")["building_type"] == "school"
        assert _building_properties({"building": "yes", "man_made": "tower"}, 1, "way")["building_type"] == "yes"

    def test_tower_point_keeps_its_deciding_tags(self):
        feats = _process_landmark_elements([
            {"type": "node", "id": 5, "lat": 59.0, "lon": 13.0,
             "tags": {"aeroway": "tower", "name": "TWR"}},
        ])
        assert feats[0]["properties"]["aeroway"] == "tower"
        assert feats[0]["properties"]["kind"] == "tower"


# --- Lantmäteriet merge ----------------------------------------------------

def test_lm_outbuilding_under_an_osm_hangar_becomes_a_hangar():
    lm = {"type": "FeatureCollection", "lm_unknown_purposes": {}, "features": [
        _f(box(0, 0, 4, 2), osm_id="h", building_type="outbuilding", name="", height=0,
           lm_purpose="Komplementbyggnad;"),
        _f(box(10, 0, 14, 2), osm_id="t", building_type="public", name="", height=0,
           lm_purpose="Samhällsfunktion;Ospecificerad"),
        _f(box(20, 0, 24, 2), osm_id="o", building_type="outbuilding", name="", height=0,
           lm_purpose="Komplementbyggnad;"),
    ]}
    osm = {"features": [
        _f(box(0, 0, 4, 2), osm_id=1, building_type="hangar"),
        _f(box(10, 0, 14, 2), osm_id=2, building_type="terminal"),
        _f(box(20, 0, 24, 2), osm_id=3, building_type="yes"),
    ]}
    fc, stats = bs.merge_with_osm(lm, osm, None)
    types = {f["properties"]["osm_id"]: f["properties"]["building_type"] for f in fc["features"]}
    assert types == {"h": "hangar", "t": "terminal", "o": "outbuilding"}
    assert stats["airfield_from_osm"] == 2
    assert cfg.OSM_AIRFIELD_TYPES == {"hangar", "terminal", "control_tower"}


# --- One tower per aerodrome -----------------------------------------------

AERODROME = _f(box(0, 0, 100, 100), aeroway="aerodrome")


def _osm(buildings, landmarks=()):
    return {"buildings": _fc(*buildings), "landmarks": _fc(*landmarks)}


class TestAerodrome:
    def test_outline_read_from_the_aeroways(self):
        polys = aerodrome_polygons(_fc(AERODROME, _f(box(0, 0, 1, 1), aeroway="apron")))
        assert len(polys) == 1 and polys[0].area == 10000

    def test_largest_terminal_is_the_tower_the_rest_public(self):
        osm = _osm([
            _f(box(10, 10, 40, 20), osm_id=1, building_type="terminal"),
            _f(box(50, 10, 60, 20), osm_id=2, building_type="terminal"),
            _f(box(70, 70, 80, 80), osm_id=3, building_type="yes"),
            _f(box(200, 200, 210, 210), osm_id=4, building_type="yes"),
        ])
        stats = mark_airfield_buildings(osm, aerodrome_polygons(_fc(AERODROME)))
        props = {f["properties"]["osm_id"]: f["properties"] for f in osm["buildings"]["features"]}
        assert props[1]["building_type"] == "terminal"
        assert props[2]["building_type"] == "public"
        assert props[3].get("in_aerodrome") is True
        assert "in_aerodrome" not in props[4]
        assert stats["terminal_as_tower"] == 1 and stats["in_aerodrome"] == 3

    def test_a_mapped_tower_point_takes_the_place_of_the_terminal(self):
        osm = _osm(
            [_f(box(10, 10, 40, 20), osm_id=1, building_type="terminal")],
            [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [50, 50]},
              "properties": {"aeroway": "tower", "building": ""}}],
        )
        stats = mark_airfield_buildings(osm, aerodrome_polygons(_fc(AERODROME)))
        assert osm["buildings"]["features"][0]["properties"]["building_type"] == "public"
        assert stats["tower_mapped"] == 1

    def test_a_tower_building_takes_the_place_of_the_terminal(self):
        osm = _osm([
            _f(box(10, 10, 40, 20), osm_id=1, building_type="terminal"),
            _f(box(50, 50, 55, 55), osm_id=2, building_type="control_tower"),
        ])
        mark_airfield_buildings(osm, aerodrome_polygons(_fc(AERODROME)))
        types = [f["properties"]["building_type"] for f in osm["buildings"]["features"]]
        assert types == ["public", "control_tower"]

    def test_no_aerodrome_changes_nothing(self):
        osm = _osm([_f(box(10, 10, 40, 20), osm_id=1, building_type="terminal")])
        mark_airfield_buildings(osm, [])
        props = osm["buildings"]["features"][0]["properties"]
        assert props == {"osm_id": 1, "building_type": "terminal"}
