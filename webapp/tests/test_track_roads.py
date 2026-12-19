"""#465: a forest track is a gravel road, not a 1.75 m trail.

The owner's E2E of v1.39.0 (SE_59N_13E): a bare ``highway=track`` through a
pine forest was built as RG_TrailGravel_01, a narrow grey strip with no verge.
The owner's rules, 2026-12-13:

* a track is a 4.5 m RG_Road_Forest_01, unless tagged tracktype grade4/5;
* an unpaved service way is one too, unless it is a driveway or a parking
  aisle;
* such a road has the ditches and the #453 grass verge of any road that wide.
"""

import pytest

from config.roads import (
    ROAD_BUILT_WIDTH_PROP, ROAD_DITCH_PROP, ROAD_KIND_PROP, ROAD_KIND_TRACTOR,
)
from services.road_processor import (
    classify_road_features,
    feature_built_width_m,
    infer_road_width,
    select_road_prefab,
    unpaved_road_kind,
)
from services.surface_mask_generator import has_road_verge


def _way(osm_id, highway, **tags):
    props = {"osm_id": osm_id, "highway": highway}
    props.update(tags)
    return {
        "type": "Feature",
        "geometry": {"type": "LineString",
                     "coordinates": [[13.30, 59.43], [13.301, 59.4305]]},
        "properties": props,
    }


def _classified(*ways):
    fc = classify_road_features(
        {"type": "FeatureCollection", "features": list(ways)}, None, "SE",
    )
    return {f["properties"]["osm_id"]: f for f in fc["features"]}


def _prefab(feature):
    p = feature["properties"]
    return select_road_prefab(
        p["highway"], p["inferred_surface"], p["inferred_width_m"], p.get(ROAD_KIND_PROP) or "")


class TestTheOwnersRoad:
    def test_a_bare_track_is_a_gravel_road(self):
        # OSM way 1323655335: highway=track and nothing else.
        f = _classified(_way(1323655335, "track"))[1323655335]
        assert f["properties"]["inferred_surface"] == "gravel"
        assert _prefab(f) == "RG_Road_Forest_01"
        assert feature_built_width_m(f) == 4.5
        assert f["properties"][ROAD_BUILT_WIDTH_PROP] == 4.5

    def test_it_gets_the_verge_and_the_ditches(self):
        f = _classified(_way(1, "track"))[1]
        assert has_road_verge(f)
        assert f["properties"][ROAD_DITCH_PROP] is True


class TestTracktype:
    @pytest.mark.parametrize("grade", ["", "grade1", "grade2", "grade3"])
    def test_road_grades(self, grade):
        f = _classified(_way(1, "track", tracktype=grade))[1]
        assert _prefab(f) == "RG_Road_Forest_01"

    @pytest.mark.parametrize("grade", ["grade4", "grade5", "Grade5"])
    def test_rough_tracks_are_tractor_roads(self, grade):
        # #637 (owner, 2026-12-19): the forest road's generator narrowed to
        # 3 m, where #465 left a 1.75 m gravel trail. Still no verge.
        f = _classified(_way(1, "track", tracktype=grade))[1]
        assert f["properties"][ROAD_KIND_PROP] == ROAD_KIND_TRACTOR
        assert _prefab(f) == "RG_Road_Forest_01"
        assert feature_built_width_m(f) == 3.0
        assert not has_road_verge(f)
        # Guard: the same track without the grade is the 4.5 m road with one.
        road = _classified(_way(1, "track"))[1]
        assert feature_built_width_m(road) == 4.5 and has_road_verge(road)

    def test_a_dirt_track_is_a_dirt_road(self):
        f = _classified(_way(1, "track", surface="dirt"))[1]
        assert _prefab(f) == "RG_Road_Dirt_01"

    def test_a_rough_dirt_track_is_a_tractor_road_too(self):
        # Painted as the prefab paints (#266): gravel, like every Forest_01 road.
        f = _classified(_way(1, "track", surface="dirt", tracktype="grade5"))[1]
        assert _prefab(f) == "RG_Road_Forest_01"
        assert f["properties"]["inferred_surface"] == "gravel"

    def test_a_rough_paved_track_is_no_tractor_road(self):
        f = _classified(_way(1, "track", surface="asphalt", tracktype="grade5"))[1]
        assert f["properties"][ROAD_KIND_PROP] == ""
        assert _prefab(f) == "RG_Road_Asphalt_E_01_Narrow"


class TestService:
    def test_a_rural_gravel_service_way_is_a_road(self):
        f = _classified(_way(1, "service"))[1]
        assert f["properties"]["inferred_surface"] == "gravel"
        assert _prefab(f) == "RG_Road_Forest_01"
        assert has_road_verge(f)

    @pytest.mark.parametrize("kind", ["driveway", "parking_aisle"])
    def test_driveways_and_parking_aisles_stay_trails(self, kind):
        f = _classified(_way(1, "service", service=kind))[1]
        assert _prefab(f) == "RG_TrailGravel_01"

    def test_an_asphalt_service_way_is_unchanged(self):
        assert unpaved_road_kind("service", "asphalt") is None
        assert infer_road_width("service", "", "", "asphalt") == 3.5


class TestWidthTags:
    def test_a_narrow_width_tag_keeps_a_track_a_road(self):
        assert infer_road_width("track", "3", "", "gravel") == 4.0
        assert infer_road_width("track", "", "1", "gravel") == 4.0
        assert select_road_prefab("track", "gravel", 4.0) == "RG_Road_Forest_01"

    def test_a_wide_width_tag_is_kept(self):
        assert infer_road_width("track", "6", "", "gravel") == 6.0

    def test_a_trail_keeps_its_tagged_width(self):
        assert infer_road_width("track", "2", "", "gravel", tracktype="grade4") == 2.0
        assert infer_road_width("service", "", "", "gravel", service="driveway") == 3.5


def test_the_osm_parse_keeps_tracktype_and_service():
    from services.osm_service import _process_road_elements

    elems = [{
        "type": "way", "id": 7,
        "tags": {"highway": "track", "tracktype": "grade4", "service": "x"},
        "geometry": [{"lon": 13.3, "lat": 59.43}, {"lon": 13.31, "lat": 59.44}],
    }]
    props = _process_road_elements(elems)[0]["properties"]
    assert props["tracktype"] == "grade4"
    assert props["service"] == "x"
