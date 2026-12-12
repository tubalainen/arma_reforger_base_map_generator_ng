"""Buildings drawn as OSM multipolygon relations, and the building types that
are not houses (#388).

Until #388 ``_process_building_elements`` took ways only: a building drawn as
a relation (a block round a courtyard, a school of several wings) was fetched
and thrown away. These tests hold the relation path to populated input first
(the relation IS on the map, with its hole), then the guards (``type=building``
relations and old-style tagging are not drawn twice).
"""

from __future__ import annotations

import math

import pytest

LAT0, LON0 = 59.3, 18.0
M_LAT = 1 / 110540.0
M_LON = 1 / (111320.0 * math.cos(math.radians(LAT0)))


def _pt(x_m, y_m):
    return {"lon": LON0 + x_m * M_LON, "lat": LAT0 + y_m * M_LAT}


def _square(x0, y0, side):
    return [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side), (x0, y0)]


def _local(geometry):
    return [((p["lon"] - LON0) / M_LON, (p["lat"] - LAT0) / M_LAT) for p in geometry]


def _member(ref, role, points):
    return {"type": "way", "ref": ref, "role": role, "geometry": [_pt(x, y) for x, y in points]}


def _building_way(osm_id, points, **tags):
    return {"type": "way", "id": osm_id, "tags": {"building": "yes", **tags},
            "geometry": [_pt(x, y) for x, y in points]}


def _courtyard_block(osm_id=900, **tags):
    """A 40 x 40 m block round a 20 x 20 m yard, its outline in two ways."""
    outer = _square(0, 0, 40)
    return {
        "type": "relation", "id": osm_id,
        "tags": {"type": "multipolygon", "building": "apartments", **tags},
        "members": [
            _member(1001, "outer", outer[:3]),
            _member(1002, "outer", outer[2:]),
            _member(1003, "inner", _square(10, 10, 20)),
        ],
    }


def _two_wings(osm_id=901, **tags):
    """One institution, two separate wings: two outer rings, no hole."""
    return {
        "type": "relation", "id": osm_id,
        "tags": {"type": "multipolygon", "building": "school", **tags},
        "members": [
            _member(1011, "outer", _square(100, 0, 20)),
            _member(1012, "outer", _square(140, 0, 20)),
        ],
    }


def _buildings(elements):
    from services.osm_service import _build_feature_collection
    return _build_feature_collection("buildings", elements)["features"]


class TestRelationBuildingsReachTheFeatures:
    def test_courtyard_block_is_one_polygon_with_its_yard(self):
        feats = _buildings([_courtyard_block()])
        assert len(feats) == 1
        geom = feats[0]["geometry"]
        assert geom["type"] == "Polygon"
        assert len(geom["coordinates"]) == 2            # the block and its yard
        props = feats[0]["properties"]
        assert props["osm_id"] == 900
        assert props["osm_type"] == "relation"
        assert props["building_type"] == "apartments"

    def test_ways_and_relations_both_come_through(self):
        house = _building_way(55, _square(-50, -50, 10))
        feats = _buildings([house, _courtyard_block()])
        assert sorted((f["properties"]["osm_type"], f["properties"]["osm_id"])
                      for f in feats) == [("relation", 900), ("way", 55)]

    def test_two_wings_become_a_multipolygon(self):
        feats = _buildings([_two_wings()])
        assert len(feats) == 1
        assert feats[0]["geometry"]["type"] == "MultiPolygon"
        assert len(feats[0]["geometry"]["coordinates"]) == 2

    def test_type_building_relation_is_not_drawn(self):
        # type=building groups building:part ways and an outline; its members
        # are drawn (or not) on their own. Presence first: the same members
        # as a multipolygon ARE a building.
        assert len(_buildings([_courtyard_block()])) == 1
        rel = _courtyard_block(type="building")
        assert _buildings([rel]) == []

    def test_old_style_relation_over_building_ways_is_not_drawn_twice(self):
        # The outline's ways are buildings themselves: the relation adds
        # nothing, or the block would get two prefabs.
        block = _courtyard_block()
        ways = [
            _building_way(m["ref"], _local(m["geometry"]))
            for m in block["members"] if m["role"] == "outer"
        ]
        feats = _buildings([*ways, block])
        assert all(f["properties"]["osm_type"] == "way" for f in feats)

    def test_a_relation_with_only_some_building_outers_is_drawn(self):
        # One outer way is a building of its own, the other is not: the
        # relation's outline is not on the map yet, so it is kept.
        block = _courtyard_block()
        first = block["members"][0]
        way = _building_way(first["ref"], _local(first["geometry"]) + [(0, 0)])
        feats = _buildings([way, block])
        assert ("relation", 900) in {(f["properties"]["osm_type"], f["properties"]["osm_id"])
                                     for f in feats}

    def test_open_outline_is_left_out_and_reported(self):
        from services.osm_service import _build_feature_collection

        class Job:
            logs: list = []

            def add_log(self, message, level="info"):
                self.logs.append((level, message))

        broken = _courtyard_block(osm_id=902, name="Broken block")
        broken["members"] = broken["members"][:1]           # half an outline
        job = Job()
        fc = _build_feature_collection("buildings", [_courtyard_block(), broken], job)
        assert [f["properties"]["osm_id"] for f in fc["features"]] == [900]
        assert any("Broken block" in m for level, m in job.logs if level == "warning")


class TestBuildingTypeFromAmenity:
    @pytest.mark.parametrize("amenity, expected", [
        ("school", "school"),
        ("kindergarten", "kindergarten"),
        ("university", "university"),
        ("hospital", "hospital"),
        ("townhall", "townhall"),
        ("fire_station", "fire_station"),
        ("place_of_worship", "church"),
    ])
    def test_building_yes_takes_the_amenity_on_its_outline(self, amenity, expected):
        feats = _buildings([_building_way(1, _square(0, 0, 20), amenity=amenity)])
        assert feats[0]["properties"]["building_type"] == expected

    def test_an_explicit_building_tag_wins_over_the_amenity(self):
        way = _building_way(1, _square(0, 0, 20), amenity="school")
        way["tags"]["building"] = "house"
        assert _buildings([way])[0]["properties"]["building_type"] == "house"

    def test_unrelated_amenity_leaves_yes(self):
        feats = _buildings([_building_way(1, _square(0, 0, 20), amenity="bench")])
        assert feats[0]["properties"]["building_type"] == "yes"

    def test_relation_takes_the_amenity_too(self):
        rel = _courtyard_block(amenity="school")
        rel["tags"]["building"] = "yes"
        assert _buildings([rel])[0]["properties"]["building_type"] == "school"


class TestRealRelationsUppsala:
    """Every building relation in a 2.5 x 2.5 km box of central Uppsala, as
    Overpass returned it on 2026-12-12 (fixture), with the one building way
    that is also a relation's outline."""

    @pytest.fixture(scope="class")
    def elements(self):
        import json
        import pathlib
        path = pathlib.Path(__file__).parent / "fixtures" / "buildings_uppsala_relations.json"
        return json.loads(path.read_text(encoding="utf-8"))["elements"]

    def test_fixture_is_populated(self, elements):
        assert sum(e["type"] == "relation" for e in elements) == 30

    def test_every_relation_but_the_old_style_one_is_a_building(self, elements):
        from services.osm_service import _process_building_elements
        dropped: list = []
        feats = _process_building_elements(elements, dropped)
        relations = {f["properties"]["osm_id"] for f in feats
                     if f["properties"]["osm_type"] == "relation"}
        assert len(relations) == 29 and dropped == []
        # Relation 19611736's outline is building way 1430525252 itself.
        assert 19611736 not in relations
        assert any(f["properties"]["osm_type"] == "way" for f in feats)
        # Courtyards are kept as holes: Brf Tripolis is a block round a yard.
        tripolis = next(f for f in feats if f["properties"]["osm_id"] == 94572)
        assert len(tripolis["geometry"]["coordinates"]) == 2
