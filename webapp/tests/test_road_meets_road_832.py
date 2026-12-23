"""
#832: a road a bridge moved ends level with the road it meets.

The steps of up to 4.6 m had two causes. A bridge OSM splits in two read the
ground under it at the split, so its decks sagged to the river and took the
roads with them. And a ramp too short for 6 % stopped at a more important road
or a roundabout. Decisions 2026-12-23: 12 % for a short approach, one height
for a roundabout; a more important road is not moved (#447), a motorway never.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from config.bridges import BRIDGE_ROAD_MAX_GRADE, BRIDGE_ROAD_STEP_OK_M
from services import road_bridges as rb
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import _join_at_junctions, _pieces
from services.road_processor import classify_road_features

CELL, N, SIZE = 2.0, 257, (512.0, 512.0)
BBOX = {"west": 13.30, "south": 59.42, "east": 13.309, "north": 59.4246}
FLAT = 50.0


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _features(transformer, roads):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "properties": {"osm_id": name, "osm_ids": [name], "highway": highway, "width": "",
                        "bridge": "yes" if name.startswith("deck") else "no", "tunnel": "no"},
         "geometry": {"type": "LineString",
                      "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]}}
        for name, (highway, points) in roads.items()]}


def _pieces_of(transformer, roads, ground):
    laid = classify_road_features(_features(transformer, roads), None, "")
    pieces = _pieces(laid, transformer, ground, None, CELL)
    _join_at_junctions(pieces)
    return pieces, {p.feature["properties"]["osm_id"]: p for p in pieces}


def _carry(transformer, roads, decks, held=()):
    """``decks``: ``road -> (the deck's end on it, its lift)``. ``held``:
    roads that are an abutment from end to end."""
    pieces, by = _pieces_of(transformer, roads, np.full((N, N), FLAT, dtype=np.float32))
    before = [np.array(p.profile, dtype=np.float64) for p in pieces]
    for name in held:
        by[name].abutment = np.ones(len(by[name].s), dtype=bool)
    plans = []
    for name, (at, lift) in decks.items():
        by[name].profile = by[name].profile + lift
        end = rb._node_key(transformer.local_to_wgs84(*at))
        plans.append(SimpleNamespace(under=[], height_a=FLAT + lift, node_a=end, node_b=None,
                                     joint_s=(0.0, 0.0), length_m=0.0, merged_ends=[]))
    rb._carry_ramps_on(plans, pieces, before, CELL)
    return by


def _grade(piece):
    return np.abs(np.diff(piece.profile) / np.diff(piece.s)).max()


MAIN = [(20.0, 200.0), (200.0, 200.0), (480.0, 200.0)]


def test_a_short_approach_lands_at_up_to_12_percent(transformer):
    by = _carry(transformer, {"main": ("primary", MAIN), "side": ("service", [(200.0, 220.0), (200.0, 200.0)])},
                {"side": ((200.0, 220.0), 2.0)})
    assert by["side"].profile[0] == pytest.approx(FLAT + 2.0, abs=1e-6)
    assert by["side"].profile[-1] == pytest.approx(FLAT, abs=1e-6)
    assert _grade(by["side"]) == pytest.approx(0.10, abs=0.01)
    assert np.abs(by["main"].profile - FLAT).max() < 1e-9


def test_the_more_important_road_is_not_moved(transformer):
    """#447 (owner): no ramp onto the other street. What 12 % leaves is left."""
    roads = {"main": ("primary", MAIN), "side": ("service", [(200.0, 210.0), (200.0, 200.0)])}
    by = _carry(transformer, roads, {"side": ((200.0, 210.0), 3.0)})
    assert np.abs(by["main"].profile - FLAT).max() < 1e-9
    assert _grade(by["side"]) == pytest.approx(BRIDGE_ROAD_MAX_GRADE, abs=0.01)


def test_a_motorway_is_never_moved(transformer):
    roads = {"main": ("motorway", MAIN), "side": ("service", [(200.0, 210.0), (200.0, 200.0)])}
    by = _carry(transformer, roads, {"side": ((200.0, 210.0), 3.0)})
    assert np.abs(by["main"].profile - FLAT).max() < 1e-9
    assert _grade(by["side"]) <= BRIDGE_ROAD_MAX_GRADE + 0.01


def _ring(radius=14.0, centre=(250.0, 250.0)):
    angles = np.linspace(0.0, 2.0 * np.pi, 17)
    points = [(centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)) for a in angles]
    points[-1] = points[0]
    return points


def test_a_roundabout_has_one_height_that_all_arms_reach(transformer):
    """One arm raised 3 m, the one across lowered 1 m, two side roads."""
    ring = _ring()
    roads = {"ring": ("secondary", ring), "up": ("secondary", [(290.0, 250.0), ring[0]]),
             "down": ("secondary", [(210.0, 250.0), ring[8]]),
             "trunk": ("trunk", [ring[4], (250.0, 480.0)]), "lane": ("service", [ring[12], (250.0, 20.0)])}
    by = _carry(transformer, roads, {"up": ((290.0, 250.0), 3.0), "down": ((210.0, 250.0), -1.0)})
    heights = by["ring"].profile
    assert np.ptp(heights) < 1e-6
    for name, end in (("up", -1), ("down", -1), ("trunk", 0), ("lane", 0)):
        assert by[name].profile[end] == pytest.approx(heights[0], abs=0.02), name
        assert _grade(by[name]) <= BRIDGE_ROAD_MAX_GRADE + 0.01, name
    assert by["up"].profile[0] == pytest.approx(FLAT + 3.0, abs=1e-6)
    assert by["down"].profile[0] == pytest.approx(FLAT - 1.0, abs=1e-6)


def test_a_roundabout_that_can_not_please_both_splits_the_step(transformer):
    ring = _ring()
    roads = {"ring": ("primary", ring), "up": ("primary", [(268.0, 250.0), ring[0]]),
             "down": ("primary", [(232.0, 250.0), ring[8]])}
    by = _carry(transformer, roads, {"up": ((268.0, 250.0), 4.0), "down": ((232.0, 250.0), -3.0)})
    ring_y = by["ring"].profile[0]
    steps = abs(by["up"].profile[-1] - ring_y), abs(by["down"].profile[-1] - ring_y)
    assert np.ptp(by["ring"].profile) < 1e-6
    assert steps[0] == pytest.approx(steps[1], abs=0.05)
    assert max(steps) > BRIDGE_ROAD_STEP_OK_M


def _seat(transformer, highway, ground, roads):
    plans, _ = rb.plan_bridges(_features(transformer, roads), transformer)
    pieces, by = _pieces_of(transformer, {k: v for k, v in roads.items() if not k.startswith("deck")}, ground)
    before = {k: np.array(p.profile) for k, p in by.items()}
    rb.seat_bridges(plans, pieces, ground, SIZE, "bed", CELL)
    return plans, by, before


def _valley():
    ground = np.full((N, N), FLAT, dtype=np.float32)
    ground[:, 98:160] = FLAT - 9.0            # x 196-318: the river
    return ground


def _split_bridge(highway):
    return {"west": (highway, [(20.0, 256.0), (190.0, 256.0)]),
            "deck1": (highway, [(190.0, 256.0), (270.0, 256.0)]),
            "deck2": (highway, [(270.0, 256.0), (330.0, 256.0)]),
            "east": (highway, [(330.0, 256.0), (490.0, 256.0)])}


@pytest.mark.parametrize("highway", ["trunk", "motorway", "motorway_link"])
def test_a_bridge_split_in_two_does_not_sag_at_the_split(transformer, highway):
    """The E16 at Voss and the E18 at Sandvika (#839): down to the river, or
    the bay, in the middle."""
    plans, by, before = _seat(transformer, highway, _valley(), _split_bridge(highway))
    assert len(plans) == 2
    for plan in plans:
        assert plan.height_a == pytest.approx(FLAT, abs=0.5)
        assert plan.height_b == pytest.approx(FLAT, abs=0.5)
    for name in ("west", "east"):
        assert np.abs(by[name].profile - before[name]).max() < 0.5


def test_a_raised_neighbour_does_not_tear_a_road_from_its_approach(transformer):
    """#839: the E18's one carriageway leaves a higher deck than the other."""
    roads = {"approach": ("service", [(180.0, 200.0), (200.0, 200.0)]),
             "on": ("service", [(200.0, 200.0), (400.0, 200.0)]),
             "beside": ("service", [(180.0, 204.5), (400.0, 204.5)])}
    by = _carry(transformer, roads, {"beside": ((180.0, 204.5), 3.0)}, held=("approach",))
    on = by["on"]
    assert on.profile[0] == pytest.approx(by["approach"].profile[-1], abs=0.02)
    assert np.interp(100.0, on.s, on.profile) > FLAT + 2.5        # it is raised further on
    assert _grade(on) <= 0.061
