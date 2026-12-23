"""#793: a pedestrian street with no width tag is built as wide as the space
between the houses beside it, 3.5 m at least and 6 m at most.

It was 6 m everywhere (#584), and Gamla stan's lanes, 2-4 m between their
walls, ran into the houses and the street beside them.
"""

import math

import pytest

from config.roads import (
    ROAD_BUILT_WIDTH_PROP,
    ROAD_WIDTH_OVERRIDE_MIN_M,
    ROAD_WIDTH_PROP,
)
from services.road_processor import build_network, classify_road_features

LON, LAT = 18.0710, 59.3250
M_LAT = 111_320.0
M_LON = M_LAT * math.cos(math.radians(LAT))


def _at(x, y):
    return [LON + x / M_LON, LAT + y / M_LAT]


def _way(oid, points, **tags):
    tags.setdefault("highway", "pedestrian")
    return {"type": "Feature", "properties": {"osm_id": oid, **tags},
            "geometry": {"type": "LineString", "coordinates": [_at(*p) for p in points]}}


def _house(x0, y0, x1, y1):
    ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    return {"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [[_at(*p) for p in ring]]}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _lane(free, start=0.0, end=100.0):
    """A row of houses on either side of y 0, ``free`` metres between them."""
    return (_house(start, free / 2, end, 20.0), _house(start, -20.0, end, -free / 2))


def _built(way, *houses, buildings=True):
    out = classify_road_features(_fc(way), None, "SE", None, _fc(*houses) if buildings else None)
    props = out["features"][0]["properties"]
    return props[ROAD_WIDTH_PROP], props[ROAD_BUILT_WIDTH_PROP]


LINE = [(0.0, 0.0), (100.0, 0.0)]


@pytest.mark.parametrize("free, wide", [
    (2.0, 3.5), (3.6, 3.5), (4.1, 4.0), (5.3, 5.0), (6.2, 6.0), (20.0, 6.0),
])
@pytest.mark.parametrize("surface", ["", "sett"])
def test_as_wide_as_between_the_houses(free, wide, surface):
    assert _built(_way(1, LINE, surface=surface), *_lane(free)) == (wide, wide)


def test_never_narrower_than_the_prefabs_are_measured_at():
    assert _built(_way(1, LINE), *_lane(0.5))[1] == ROAD_WIDTH_OVERRIDE_MIN_M == 3.5


def test_a_square_and_a_map_without_houses_keep_six_metres():
    assert _built(_way(1, LINE)) == (6, 6.0)
    assert _built(_way(1, LINE), buildings=False) == (6, 6.0)


def test_the_nearer_side_decides():
    """The road is built evenly to both sides of its line."""
    houses = (_house(0.0, 2.1, 100.0, 20.0), _house(0.0, -20.0, 100.0, -8.0))
    assert _built(_way(1, LINE), *houses)[1] == 4.0


def test_one_corner_that_juts_out_does_not_narrow_the_street():
    assert _built(_way(1, LINE), _house(50.0, 1.0, 54.0, 9.0))[1] == 6.0


def test_a_passage_through_a_house_does_not_either():
    assert _built(_way(1, LINE), _house(30.0, -10.0, 60.0, 10.0))[1] == 6.0


@pytest.mark.parametrize("tags, wide", [
    ({"width": "5"}, 5.0), ({"width": "5 m"}, 5.0), ({"lanes": "2"}, 7.0),
    ({"highway": "living_street"}, 4.5),
])
def test_a_tag_and_other_classes_are_left_alone(tags, wide):
    assert _built(_way(1, LINE, **tags), *_lane(3.0))[1] == wide


def test_a_width_that_cannot_be_read_counts_as_none():
    assert _built(_way(1, LINE, width="narrow"), *_lane(4.0))[1] == 4.0


def test_a_lane_and_the_square_it_opens_on_stay_two_roads():
    """Joined, they would be built at one of the two widths."""
    lane = _way(1, LINE)
    square = _way(2, [(100.0, 0.0), (160.0, 0.0)])
    network = build_network(_fc(lane, square), None, "SE", None, _fc(*_lane(4.0, end=90.0)))
    assert sorted(f["properties"][ROAD_BUILT_WIDTH_PROP] for f in network["features"]) == [4.0, 6.0]
