"""#623: a river area split where a bridge crosses it: its lines are joined under it.

SE_59N_15E (v1.49.0), T 691 at local (2242, 3398): the river is two area
pieces 17 m apart with no line through the gap; each got its own centre line
and carve, and the bed under the deck was dry. Svartån at road 204, one area
running on under the deck, had water.
"""

from __future__ import annotations

import asyncio
import json
import math

import pytest
from shapely.geometry import LineString, Polygon, box, shape

from config.bridges import BRIDGE_AREA_GAP_MAX_M
from services.heightmap_generator import _flowing_lines
from services.river_area_bridge_gaps import gap_fill, join_area_gaps_under_bridges
from services.river_area_centrelines import add_area_centrelines

LAT0, LON0 = 59.23, 14.90
KX = 111_320.0 * math.cos(math.radians(LAT0))
KY = 110_540.0
BBOX = (LON0 - 1000 / KX, LAT0 - 1000 / KY, LON0 + 1000 / KX, LAT0 + 1000 / KY)


def _deg(x, y):
    return [LON0 + x / KX, LAT0 + y / KY]


def _m(lon, lat):
    return ((lon - LON0) * KX, (lat - LAT0) * KY)


def _area(poly, water_type="river", fid=1, natural="water"):
    return {"type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[_deg(x, y) for x, y in poly.exterior.coords]]},
            "properties": {"osm_id": fid, "water_type": water_type, "name": "Ån",
                           "natural": natural, "waterway": "", "intermittent": "no"}}


def _road(coords, fid=100, **props):
    return {"type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [_deg(x, y) for x, y in coords]},
            "properties": {"osm_id": fid, "highway": "tertiary", **props}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _local(feature):
    g = shape(feature["geometry"])
    return Polygon([_m(x, y) for x, y in g.exterior.coords])


# A river 20 m wide running east, split at x 0..gap (a bridge from south to north at x = gap / 2).
def _split(gap=17.0, south_type="river", north_type="river"):
    west = box(-300.0, -10.0, 0.0, 10.0)
    east = box(gap, -10.0, 300.0, 10.0)
    return _area(west, south_type, 1), _area(east, north_type, 2)


def _bridge(x, fid=100, **props):
    return _road([(x, -20.0), (x, 20.0)], fid, bridge="yes", layer="1", **props)


def _links(water):
    return [f for f in water["features"] if f["properties"].get("bridge_gap_link")]


def _metric_line(feature):
    return LineString([_m(*c) for c in feature["geometry"]["coordinates"]])


def _joined(*features, roads=None):
    """The fetch step's order: the #602 centre lines, then the join."""
    water = _fc(*features)
    add_area_centrelines(water, BBOX)
    stats = join_area_gaps_under_bridges(water, roads, BBOX)
    return water, stats


class TestPiecesSplitAtABridge:

    def test_the_lines_of_two_pieces_are_joined_under_the_bridge(self):
        water, stats = _joined(*_split(17.0), roads=_fc(_bridge(8.5)))
        assert stats["joined"] == 1 and stats["max_gap_m"] == pytest.approx(17.0, abs=0.1)
        link, = _links(water)
        line = _metric_line(link)
        assert line.intersects(LineString([(8.5, -20.0), (8.5, 20.0)]))
        assert line.length == pytest.approx(17.0, abs=1.0)
        assert link["properties"]["water_type"] == "river" and link["properties"]["osm_id"] < 0
        # The areas are left as they were: no area is added or changed.
        areas = [f for f in water["features"] if f["geometry"]["type"] == "Polygon"]
        assert [f["properties"]["osm_id"] for f in areas] == [1, 2]

    def test_then_one_line_runs_through_both_pieces_and_under_the_bridge(self):
        """The point of it: the carve and the water read one line."""
        bridge = LineString([(8.5, -20.0), (8.5, 20.0)])
        apart, _ = _joined(*_split(17.0), roads=None)
        rivers = [c for t, c, _ in _flowing_lines(apart) if t == "river"]
        assert len(rivers) == 2                                   # presence: one per piece
        assert not any(LineString([_m(*p) for p in c]).intersects(bridge) for c in rivers)
        joined, _ = _joined(*_split(17.0), roads=_fc(_bridge(8.5)))
        rivers = [c for t, c, _ in _flowing_lines(joined) if t == "river"]
        assert len(rivers) == 1
        assert LineString([_m(*p) for p in rivers[0]]).intersects(bridge)

    def test_without_a_bridge_the_pieces_stay_apart(self):
        roads = _fc(_road([(8.5, -20.0), (8.5, 20.0)]))           # a road, not a bridge (a ford)
        assert _joined(*_split(17.0), roads=roads)[1]["joined"] == 0
        assert _joined(*_split(17.0), roads=None)[1]["joined"] == 0

    def test_a_bridge_that_misses_the_gap_joins_nothing(self):
        assert _joined(*_split(17.0), roads=_fc(_bridge(-60.0)))[1]["joined"] == 0

    def test_pieces_further_apart_than_the_limit_stay_apart(self):
        gap = BRIDGE_AREA_GAP_MAX_M + 20.0
        assert _joined(*_split(gap), roads=_fc(_bridge(gap / 2.0)))[1]["joined"] == 0
        gap = BRIDGE_AREA_GAP_MAX_M - 1.0
        assert _joined(*_split(gap), roads=_fc(_bridge(gap / 2.0)))[1]["joined"] == 1

    def test_a_lake_and_a_river_are_not_joined(self):
        assert _joined(*_split(17.0, north_type="lake"), roads=_fc(_bridge(8.5)))[1]["joined"] == 0

    def test_an_unbroken_area_is_left_as_it_is(self):
        """Svartan at road 204: one area runs on under the deck."""
        water = _fc(_area(box(-300.0, -10.0, 300.0, 10.0)))
        add_area_centrelines(water, BBOX)
        before = json.dumps(water)
        assert join_area_gaps_under_bridges(water, _fc(_bridge(8.5)), BBOX)["joined"] == 0
        assert json.dumps(water) == before

    def test_a_tunnel_or_a_boardwalk_is_no_bridge_over_the_gap(self):
        for props in ({"tunnel": "yes"}, {"bridge": "boardwalk"}):
            road = _road([(8.5, -20.0), (8.5, 20.0)], **{"bridge": "yes", **props})
            assert _joined(*_split(17.0), roads=_fc(road))[1]["joined"] == 0

    def test_a_path_bridge_counts(self):
        """No deck is laid for a path bridge (#601), but the river runs on
        under it all the same."""
        assert _joined(*_split(17.0), roads=_fc(_bridge(8.5, highway="footway")))[1]["joined"] == 1

    def test_copies_of_the_same_pieces_give_one_link(self):
        """Hydrografi and Marktaecke map the same river: the copies are one."""
        assert _joined(*_split(17.0), *_split(17.0), roads=_fc(_bridge(8.5)))[1]["joined"] == 1

    def test_a_skewed_gap_is_filled_between_the_facing_parts(self):
        west = Polygon([(-300.0, -10.0), (0.0, -10.0), (6.0, 10.0), (-300.0, 10.0)])
        east = Polygon([(20.0, -10.0), (300.0, -10.0), (300.0, 10.0), (26.0, 10.0)])
        assert gap_fill(west, east, LineString([(13.0, -20.0), (13.0, 20.0)])) is not None
        assert gap_fill(west, east, LineString([(-200.0, -20.0), (-200.0, 20.0)])) is None


class _Job:
    def __init__(self):
        self.logs = []

    def add_log(self, msg, *a, **k):
        self.logs.append(msg)


def test_the_fetch_step_joins_after_drawing_the_lines(tmp_path):
    from services.map_generator import _add_river_area_centrelines

    result = {"water": _fc(*_split(17.0)), "roads": _fc(_bridge(8.5))}
    job = _Job()
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, job))
    assert len(_links(result["water"])) == 1
    lines = [f for f in result["water"]["features"] if f["properties"].get("centreline_of_area")]
    assert len(lines) == 2
    written = json.loads((tmp_path / "osm_water.geojson").read_text())
    assert len(_links(written)) == 1
    assert any("split at a bridge" in m for m in job.logs)


def test_the_fetch_step_survives_a_failed_join(tmp_path, monkeypatch):
    import services.river_area_bridge_gaps as mod
    from services.map_generator import _add_river_area_centrelines

    monkeypatch.setattr(mod, "join_area_gaps_under_bridges",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    result = {"water": _fc(*_split(17.0)), "roads": _fc(_bridge(8.5))}
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, None))
    assert _links(result["water"]) == []
    lines = [f for f in result["water"]["features"] if f["properties"].get("centreline_of_area")]
    assert len(lines) == 2
