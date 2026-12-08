"""Tests for services/utils/ shared utility modules."""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# tests for services.utils.geojson
# ---------------------------------------------------------------------------

class TestExtractCoordsFromGeometry:
    """Test extract_coords_from_geometry()."""

    def test_basic_extraction(self):
        from services.utils.geojson import extract_coords_from_geometry
        points = [{"lon": 10.0, "lat": 60.0}, {"lon": 11.0, "lat": 61.0}]
        result = extract_coords_from_geometry(points)
        assert result == [[10.0, 60.0], [11.0, 61.0]]

    def test_empty_input(self):
        from services.utils.geojson import extract_coords_from_geometry
        assert extract_coords_from_geometry([]) == []

    def test_single_point(self):
        from services.utils.geojson import extract_coords_from_geometry
        points = [{"lon": 5.5, "lat": 58.0}]
        assert extract_coords_from_geometry(points) == [[5.5, 58.0]]


class TestCloseRing:
    """Test close_ring()."""

    def test_unclosed_ring(self):
        from services.utils.geojson import close_ring
        ring = [[1, 2], [3, 4], [5, 6]]
        close_ring(ring)
        assert ring[-1] == [1, 2]
        assert len(ring) == 4

    def test_already_closed_ring(self):
        from services.utils.geojson import close_ring
        ring = [[1, 2], [3, 4], [5, 6], [1, 2]]
        close_ring(ring)
        assert len(ring) == 4  # should not double-close

    def test_empty_ring(self):
        from services.utils.geojson import close_ring
        ring = []
        close_ring(ring)
        assert ring == []


class TestMakePolygonOrMulti:
    """Test make_polygon_or_multi()."""

    def test_single_polygon_keeps_its_holes(self):
        from services.utils.geojson import make_polygon_or_multi
        ring = [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]]
        hole = [[1, 1], [2, 1], [2, 2], [1, 1]]
        geom = make_polygon_or_multi([[ring, hole]])
        assert geom["type"] == "Polygon"
        assert geom["coordinates"] == [ring, hole]

    def test_several_polygons_make_a_multipolygon(self):
        from services.utils.geojson import make_polygon_or_multi
        ring1 = [[1, 2], [3, 4], [1, 2]]
        ring2 = [[5, 6], [7, 8], [5, 6]]
        geom = make_polygon_or_multi([[ring1], [ring2]])
        assert geom["type"] == "MultiPolygon"
        assert geom["coordinates"] == [[ring1], [ring2]]


def _way(role, *points):
    return {"type": "way", "role": role,
            "geometry": [{"lon": x, "lat": y} for x, y in points]}


def _rel(*members):
    return {"type": "relation", "id": 1, "members": list(members)}


class TestPolygonsFromRelation:
    """polygons_from_relation(): OSM multipolygon assembly (#318)."""

    # A 10 x 10 square drawn as three open ways, the middle one reversed.
    SPLIT_OUTER = (
        _way("outer", (0, 0), (10, 0), (10, 5)),
        _way("outer", (0, 10), (10, 10), (10, 5)),   # drawn the other way
        _way("outer", (0, 10), (0, 0)),
    )

    def test_outer_ways_are_joined_into_one_ring(self):
        from shapely.geometry import Polygon
        from services.utils.geojson import polygons_from_relation
        polygons, dropped = polygons_from_relation(_rel(*self.SPLIT_OUTER))
        assert dropped == 0
        assert len(polygons) == 1
        poly = Polygon(polygons[0][0])
        assert poly.is_valid
        # The whole square, not three slivers each closed with a chord.
        assert poly.area == pytest.approx(100.0)

    def test_inner_ways_become_a_hole_of_the_outer_that_contains_them(self):
        from shapely.geometry import Polygon
        from services.utils.geojson import polygons_from_relation
        island = (
            _way("inner", (2, 2), (4, 2), (4, 4)),
            _way("inner", (4, 4), (2, 4), (2, 2)),
        )
        polygons, dropped = polygons_from_relation(_rel(*self.SPLIT_OUTER, *island))
        assert dropped == 0
        assert len(polygons) == 1 and len(polygons[0]) == 2
        poly = Polygon(polygons[0][0], polygons[0][1:])
        assert poly.is_valid
        assert poly.area == pytest.approx(96.0)
        assert not poly.contains(Polygon([(2.5, 2.5), (3.5, 2.5), (3.5, 3.5)]).centroid)

    def test_a_hole_goes_to_the_smallest_outer_containing_it(self):
        # A lake (outer) with an island (inner) holding a pond (outer) that
        # has its own islet (inner): the islet belongs to the pond.
        from services.utils.geojson import polygons_from_relation
        rel = _rel(
            _way("outer", (0, 0), (20, 0), (20, 20), (0, 20), (0, 0)),
            _way("inner", (5, 5), (15, 5), (15, 15), (5, 15), (5, 5)),
            _way("outer", (7, 7), (13, 7), (13, 13), (7, 13), (7, 7)),
            _way("inner", (9, 9), (11, 9), (11, 11), (9, 11), (9, 9)),
        )
        polygons, _ = polygons_from_relation(rel)
        assert len(polygons) == 2
        pond = next(p for p in polygons if p[0][0] == [7.0, 7.0])
        lake = next(p for p in polygons if p[0][0] == [0.0, 0.0])
        assert pond[1:] == [[[9.0, 9.0], [11.0, 9.0], [11.0, 11.0], [9.0, 11.0], [9.0, 9.0]]]
        assert lake[1:] == [[[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0], [5.0, 5.0]]]

    def test_empty_role_is_read_as_outer(self):
        from services.utils.geojson import polygons_from_relation
        polygons, _ = polygons_from_relation(
            _rel(_way("", (0, 0), (1, 0), (1, 1), (0, 1), (0, 0))))
        assert len(polygons) == 1

    def test_an_outline_that_does_not_close_is_dropped_not_chorded(self):
        from shapely.geometry import Polygon
        from services.utils.geojson import polygons_from_relation
        gap = (
            _way("outer", (30, 0), (40, 0), (40, 10)),
            _way("outer", (40, 10), (30, 10)),          # ends short of (30, 0)
        )
        polygons, dropped = polygons_from_relation(_rel(*self.SPLIT_OUTER, *gap))
        # Presence first: the outline that does close is kept, whole.
        assert len(polygons) == 1
        assert Polygon(polygons[0][0]).area == pytest.approx(100.0)
        # Then the guard: the open one is reported, not closed into a polygon.
        assert dropped == 1

    def test_inner_members_sharing_an_edge_still_make_a_valid_polygon(self):
        from shapely.geometry import Polygon
        from services.utils.geojson import polygons_from_relation
        rel = _rel(
            _way("outer", (0, 0), (10, 0), (10, 10), (0, 10), (0, 0)),
            _way("inner", (2, 2), (5, 2), (5, 5), (2, 5), (2, 2)),
            _way("inner", (5, 2), (8, 2), (8, 5), (5, 5), (5, 2)),
        )
        polygons, _ = polygons_from_relation(rel)
        assert polygons
        total = sum(Polygon(p[0], p[1:]).area for p in polygons)
        assert all(Polygon(p[0], p[1:]).is_valid for p in polygons)
        assert total == pytest.approx(100.0 - 18.0)

    def test_no_members(self):
        from services.utils.geojson import polygons_from_relation
        assert polygons_from_relation({"type": "relation", "members": []}) == ([], 0)

    def test_short_way_excluded(self):
        from services.utils.geojson import polygons_from_relation
        polygons, dropped = polygons_from_relation(
            _rel(_way("outer", (10.0, 60.0), (11.0, 60.0))))
        assert polygons == [] and dropped == 1


# ---------------------------------------------------------------------------
# tests for services.utils.geo
# ---------------------------------------------------------------------------

class TestBboxToOverpassStr:
    """Test bbox_to_overpass_str()."""

    def test_basic_conversion(self, sample_bbox_dict):
        from services.utils.geo import bbox_to_overpass_str
        result = bbox_to_overpass_str(sample_bbox_dict)
        assert result == "58.1,7.9,58.25,8.1"

    def test_negative_coordinates(self):
        from services.utils.geo import bbox_to_overpass_str
        bbox = {"west": -10.5, "south": 51.0, "east": -6.0, "north": 55.4}
        result = bbox_to_overpass_str(bbox)
        assert result == "51.0,-10.5,55.4,-6.0"


class TestBboxDictToTuple:
    """Test bbox_dict_to_tuple()."""

    def test_conversion(self, sample_bbox_dict):
        from services.utils.geo import bbox_dict_to_tuple
        result = bbox_dict_to_tuple(sample_bbox_dict)
        assert result == (7.90, 58.10, 8.10, 58.25)


class TestEstimateBboxDimensionsM:
    """Test estimate_bbox_dimensions_m()."""

    def test_reasonable_dimensions(self, sample_bbox_dict):
        from services.utils.geo import estimate_bbox_dimensions_m
        w, h = estimate_bbox_dimensions_m(sample_bbox_dict)
        # ~0.2 degrees longitude at 58 degrees latitude ≈ 11.8 km
        assert 10_000 < w < 15_000
        # ~0.15 degrees latitude ≈ 16.7 km
        assert 15_000 < h < 20_000
