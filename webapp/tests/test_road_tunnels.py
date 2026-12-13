"""#396: a road in a tunnel is neither a spline nor paint.

A heightfield cannot hold a tunnel, so a `tunnel=yes` way written as a road
was draped over the hill above it and painted across the hilltop. The road
now ends at the portals. A `building_passage` (through a building at ground
level) is a road like any other.
"""

from __future__ import annotations

import pytest


def _way(osm_id, r0, r1, col=256, **tags):
    from tests.test_railways import _lat, _lng

    props = {"osm_id": osm_id, "highway": "secondary", "surface": "asphalt"}
    props.update(tags)
    return {"type": "Feature", "properties": props, "geometry": {
        "type": "LineString", "coordinates": [[_lng(col), _lat(r0)], [_lng(col), _lat(r1)]]}}


@pytest.mark.parametrize("value,tunnel", [
    ("yes", True), ("YES", True), ("building_passage", False),
    ("culvert", False), ("no", False), ("", False), (None, False),
])
def test_only_tunnel_yes_is_a_road_tunnel(value, tunnel):
    from services.road_processor import is_road_tunnel
    assert is_road_tunnel({"tunnel": value}) is tunnel


def test_no_spline_runs_through_a_tunnel():
    from services.road_processor import process_roads
    from tests.test_railways import _fc

    fc = _fc(
        _way(1, 60, 200),
        _way(2, 200, 340, tunnel="yes"),
        _way(3, 340, 480),
        _way(4, 60, 200, col=100, tunnel="building_passage"),
    )
    assert any(f["properties"].get("tunnel") == "yes" for f in fc["features"])  # presence
    roads = process_roads(fc, "NO")["roads"]
    ids = sorted(i for r in roads for i in (r.get("osm_ids") or [r["osm_id"]]))
    assert ids == [1, 3, 4]
    assert not any(r["is_tunnel"] for r in roads)


def test_no_road_paint_over_a_tunnel(tmp_path):
    from tests.test_railways import _fc, _masks

    osm = {"roads": _fc(
        _way(1, 60, 200),
        _way(2, 200, 340, tunnel="yes"),
        _way(3, 60, 200, col=100, tunnel="building_passage"),
    ), "forests": _fc(), "water": _fc(), "land_use": _fc(), "buildings": _fc()}
    masks = _masks(tmp_path, osm)
    assert masks["asphalt"][120, 256] == 255                         # presence
    assert masks["asphalt"][120, 100] == 255                         # a passage is road
    assert masks["asphalt"][280, 256] == 0
