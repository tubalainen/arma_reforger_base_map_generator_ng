"""#623: a river area split where a bridge crosses it is joined under it.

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


def _fills(water):
    return [f for f in water["features"] if f["properties"].get("bridge_gap_of_area")]


class TestPiecesSplitAtABridge:

    def test_two_pieces_under_a_bridge_become_one(self):
        west, east = _split(17.0)
        water = _fc(west, east)
        stats = join_area_gaps_under_bridges(water, _fc(_bridge(8.5)), BBOX)
        assert stats["joined"] == 1 and stats["max_gap_m"] == pytest.approx(17.0, abs=0.1)
        fill, = _fills(water)
        poly = _local(fill)
        whole = poly.union(_local(west)).union(_local(east))
        assert whole.geom_type == "Polygon"                       # one piece
        # The gap is filled across the river's whole width, and 5 m into each piece.
        assert poly.bounds == pytest.approx((-5.0, -10.0, 22.0, 10.0), abs=0.2)
        assert fill["properties"]["water_type"] == "river"
        assert fill["properties"]["natural"] == "water"
        assert fill["properties"]["osm_id"] < 0

    def test_then_one_centre_line_runs_under_the_bridge(self):
        """The point of it: #602 draws one line through both pieces."""
        apart = _fc(*_split(17.0))
        add_area_centrelines(apart, BBOX)
        lines = [f for f in apart["features"] if f["properties"].get("centreline_of_area")]
        bridge = LineString([(8.5, -20.0), (8.5, 20.0)])
        assert len(lines) == 2                                    # presence: one per piece
        assert not any(LineString([_m(*c) for c in f["geometry"]["coordinates"]]).intersects(bridge)
                       for f in lines)
        joined = _fc(*_split(17.0))
        join_area_gaps_under_bridges(joined, _fc(_bridge(8.5)), BBOX)
        add_area_centrelines(joined, BBOX)
        lines = [f for f in joined["features"] if f["properties"].get("centreline_of_area")]
        assert len(lines) == 1
        assert LineString([_m(*c) for c in lines[0]["geometry"]["coordinates"]]).intersects(bridge)

    def test_without_a_bridge_the_pieces_stay_apart(self):
        water = _fc(*_split(17.0))
        roads = _fc(_road([(8.5, -20.0), (8.5, 20.0)]))           # a road, not a bridge (a ford)
        assert join_area_gaps_under_bridges(water, roads, BBOX)["joined"] == 0
        assert join_area_gaps_under_bridges(water, None, BBOX)["joined"] == 0
        assert len(water["features"]) == 2

    def test_a_bridge_that_misses_the_gap_joins_nothing(self):
        water = _fc(*_split(17.0))
        # Over the west piece, 60 m from the gap.
        assert join_area_gaps_under_bridges(water, _fc(_bridge(-60.0)), BBOX)["joined"] == 0

    def test_pieces_further_apart_than_the_limit_stay_apart(self):
        gap = BRIDGE_AREA_GAP_MAX_M + 20.0
        water = _fc(*_split(gap))
        assert join_area_gaps_under_bridges(water, _fc(_bridge(gap / 2.0)), BBOX)["joined"] == 0
        # ... and just inside it they are joined.
        water = _fc(*_split(BRIDGE_AREA_GAP_MAX_M - 1.0))
        assert join_area_gaps_under_bridges(
            water, _fc(_bridge((BRIDGE_AREA_GAP_MAX_M - 1.0) / 2.0)), BBOX)["joined"] == 1

    def test_a_lake_and_a_river_are_not_joined(self):
        water = _fc(*_split(17.0, north_type="lake"))
        assert join_area_gaps_under_bridges(water, _fc(_bridge(8.5)), BBOX)["joined"] == 0

    def test_an_unbroken_area_is_left_as_it_is(self):
        """Svartån at road 204: one area runs on under the deck."""
        water = _fc(_area(box(-300.0, -10.0, 300.0, 10.0)))
        before = json.dumps(water)
        assert join_area_gaps_under_bridges(water, _fc(_bridge(8.5)), BBOX)["joined"] == 0
        assert json.dumps(water) == before

    def test_a_tunnel_or_a_boardwalk_is_no_bridge_over_the_gap(self):
        for props in ({"tunnel": "yes"}, {"bridge": "boardwalk"}):
            water = _fc(*_split(17.0))
            road = _road([(8.5, -20.0), (8.5, 20.0)], **{"bridge": "yes", **props})
            assert join_area_gaps_under_bridges(water, _fc(road), BBOX)["joined"] == 0

    def test_a_path_bridge_counts(self):
        """No deck is laid for a path bridge (#601), but the river runs on
        under it all the same."""
        water = _fc(*_split(17.0))
        assert join_area_gaps_under_bridges(
            water, _fc(_bridge(8.5, highway="footway")), BBOX)["joined"] == 1

    def test_copies_of_the_same_pieces_give_one_fill(self):
        """Hydrografi and Marktäcke map the same river: the copies are one."""
        west, east = _split(17.0)
        copies = _split(17.0)
        water = _fc(west, east, *copies)
        assert join_area_gaps_under_bridges(water, _fc(_bridge(8.5)), BBOX)["joined"] == 1

    def test_a_skewed_gap_is_filled_between_the_facing_parts(self):
        west = Polygon([(-300.0, -10.0), (0.0, -10.0), (6.0, 10.0), (-300.0, 10.0)])
        east = Polygon([(20.0, -10.0), (300.0, -10.0), (300.0, 10.0), (26.0, 10.0)])
        assert gap_fill(west, east, LineString([(13.0, -20.0), (13.0, 20.0)])) is not None
        assert gap_fill(west, east, LineString([(-200.0, -20.0), (-200.0, 20.0)])) is None


def test_the_fetch_step_joins_before_drawing_the_lines(tmp_path):
    from services.map_generator import _add_river_area_centrelines

    class Job:
        def __init__(self):
            self.logs = []

        def add_log(self, msg, *a, **k):
            self.logs.append(msg)

    result = {"water": _fc(*_split(17.0)), "roads": _fc(_bridge(8.5))}
    job = Job()
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, job))
    assert len(_fills(result["water"])) == 1
    lines = [f for f in result["water"]["features"] if f["properties"].get("centreline_of_area")]
    assert len(lines) == 1
    written = json.loads((tmp_path / "osm_water.geojson").read_text())
    assert len(_fills(written)) == 1
    assert any("split at a bridge" in m for m in job.logs)


def test_the_fetch_step_survives_a_failed_join(tmp_path, monkeypatch):
    import services.river_area_bridge_gaps as mod
    from services.map_generator import _add_river_area_centrelines

    monkeypatch.setattr(mod, "join_area_gaps_under_bridges",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    result = {"water": _fc(*_split(17.0)), "roads": _fc(_bridge(8.5))}
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, None))
    assert _fills(result["water"]) == []
    lines = [f for f in result["water"]["features"] if f["properties"].get("centreline_of_area")]
    assert len(lines) == 2
