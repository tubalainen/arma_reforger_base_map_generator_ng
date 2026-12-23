"""#801: a bus shelter is counted as levelled only when the ground under it is
level. Where a road's ground lies under its box it is moved clear of the road
on its own side; with no room it stays where it was, uncounted."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString, box

from config.railways import RAIL_BED_WIDTH_PROP
from services.landmarks import footprint
from services.prepared_ground import prepare_ground
from tests.test_prepared_ground_766 import (
    CELL, HALF, N, PACKS, ROAD_Z, _Local, _object, _road, _terrain, _under,
)

KEY = ("bus_stop", "node", 1)


def _run(monkeypatch=None, wide_m=3.0, tilt=0.12, extra=(), houses=(), z=206.0, wet=None, rail_z=None):
    """A shelter beside a road whose kept ground reaches ``wide_m`` past its
    edge and falls ``tilt`` along it."""
    ground, _ = _terrain(ditch=0.6)
    x = np.arange(N) * CELL
    away = np.abs((N - 1 - np.arange(N))[:, None] * CELL - ROAD_Z)
    keep = np.broadcast_to(away <= HALF + wide_m, ground.shape).copy()
    ground = np.where(keep, 50.0 - tilt * x, 50.0 - tilt * 200.0)
    rails = None
    if rail_z is not None:                 # a level bed, and kept like the road
        bed = np.broadcast_to(np.abs((N - 1 - np.arange(N))[:, None] * CELL - rail_z) <= 2.5, ground.shape)
        ground, keep = np.where(bed, 50.0 - tilt * 200.0, ground), keep | bed
        rails = {"features": [{"type": "Feature", "properties": {RAIL_BED_WIDTH_PROP: 5.0},
                               "geometry": {"type": "LineString", "coordinates": [[0.0, rail_z], [400.0, rail_z]]}}]}
    natural = ground.copy()
    if houses:
        import services.building_pads as bp
        monkeypatch.setattr(bp, "place_building", lambda b, t: b["placed"])
        import services.building_yards as by
        monkeypatch.setattr(by, "building_box_ring", lambda p, prefab: list(p.exterior.coords))
    out, prepared = prepare_ground(
        ground, {"features": [_object("bus_stop", 200.0, z)]},
        [{"enfusion_prefab": "x", "placed": h} for h in houses], _Local(), CELL,
        {"features": [_road(), *extra]}, PACKS, "SE", keep.copy(), wet, rail_features=rails)
    return natural, out, keep, prepared


def test_it_is_moved_clear_of_the_roads_ground_on_its_own_side():
    natural, out, keep, prepared = _run()
    assert prepared.stats == {"levelled": 1, "too_steep": 0, "moved": 1, "not_level": 0}
    shelter, sign = prepared.groups[KEY]
    shape = footprint(shelter)
    assert np.ptp(_under(out, shape)) <= 0.1
    assert (out[keep] == natural[keep]).all()                       # the road is as it was
    gap = shape.distance(LineString([(0, ROAD_Z), (400, ROAD_Z)])) - HALF
    assert 1.2 < gap <= 1.2 + 4.0 and shape.centroid.y > ROAD_Z     # further out, same side
    assert footprint(sign).distance(box(0, ROAD_Z - HALF, 400, ROAD_Z + HALF)) < 1.5   # at the edge still
    assert prepared.aprons[KEY].contains(shape)


def test_the_other_side_of_the_road_moves_the_other_way():
    _, out, _, prepared = _run(z=194.0)
    shape = footprint(prepared.groups[KEY][0])
    assert prepared.stats["moved"] == 1 and shape.centroid.y < ROAD_Z - HALF - 1.2
    assert np.ptp(_under(out, shape)) <= 0.1


def test_a_level_one_is_not_moved():
    _, _, _, prepared = _run(tilt=0.0)
    assert prepared.stats == {"levelled": 1, "too_steep": 0, "moved": 0, "not_level": 0}


@pytest.mark.parametrize("blocked", ["house", "road", "water"])
def test_with_no_room_it_stays_and_is_not_counted(monkeypatch, blocked):
    # Just behind the shelter, along the whole of its reach.
    kind = {"house": {"houses": (box(150.0, 207.0, 250.0, 215.0),)},
            "road": {"extra": (_road(z=212.0, highway="residential"),)}}.get(blocked, {})
    if blocked == "water":
        z = (N - 1 - np.arange(N))[:, None] * CELL
        kind = {"wet": np.broadcast_to((z > 209.0) & (z < 222.0), (N, N)).copy()}
    _, out, _, prepared = _run(monkeypatch, **kind)
    stay = _run(tilt=0.0)[3].groups[KEY][0]
    if blocked == "water" and KEY not in prepared.groups:
        pytest.fail("the shelter itself is on dry ground")
    shelter = prepared.groups[KEY][0]
    assert (shelter.x, shelter.z) == pytest.approx((stay.x, stay.z))
    assert prepared.stats == {"levelled": 0, "too_steep": 0, "moved": 0, "not_level": 1}


def test_it_is_not_moved_onto_a_railways_bed():
    """The bed is level and kept, so the ground there passes as level."""
    _, _, _, prepared = _run(rail_z=211.0)
    shape = footprint(prepared.groups[KEY][0])
    assert shape.distance(LineString([(0, 211.0), (400, 211.0)])) >= 2.5
    assert prepared.stats["moved"] == 0 and prepared.stats["not_level"] == 1
