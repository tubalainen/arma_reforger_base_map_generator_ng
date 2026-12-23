"""Bergen (21,000 buildings): work per object that read the whole city's data.
Each lookup gives exactly what asking everything gave."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from shapely import STRtree
from shapely.geometry import LineString, box

from config import scandi_landmarks as SL
from services.landmarks import StopRoad, _Taken
from services.prepared_ground import _moved_stops
from tests.test_scandi_landmarks_766 import _spot


def _streets(rng, count):
    """Streets of several classes and widths, crossing each other at random."""
    kinds = ("primary", "residential", "footway", "service")
    out = []
    for _ in range(count):
        x, z, turn, length = *rng.uniform(0.0, 600.0, 2), rng.uniform(0.0, np.pi), rng.uniform(5.0, 200.0)
        line = LineString([(x, z), (x + length * np.cos(turn), z + length * np.sin(turn))])
        out.append(StopRoad(line, float(rng.uniform(1.0, 9.0)), str(rng.choice(kinds)), False, False))
    return out


def test_a_moved_stop_asks_only_the_roads_near_it():
    rng = np.random.default_rng(843)
    roads = _streets(rng, 60)
    others = [box(x, z, x + 12.0, z + 9.0) for x, z in rng.uniform(0.0, 600.0, (60, 2))]
    tree = STRtree([r.line for r in roads])
    places = 0
    for x, z, yaw in np.column_stack([rng.uniform(0.0, 600.0, (40, 2)), rng.uniform(0.0, 360.0, 40)]):
        group = [_spot("bus_stop", x, z, prefab=SL.SHELTER_COUNTRY, shelter=True)]
        group[0] = replace(group[0], yaw=float(yaw))
        everything = list(_moved_stops(group, roads, others))
        assert list(_moved_stops(group, roads, others, tree)) == everything
        places += len(everything)
    assert places > 100


def test_taken_ground_says_the_same_with_its_placed_objects_apart():
    rng = np.random.default_rng(843)
    ground = [(str(rng.choice(["building", "water"])), box(x, z, x + 15.0, z + 10.0))
              for x, z in rng.uniform(0.0, 600.0, (80, 2))]
    roads = _streets(rng, 30)
    taken = _Taken(ground, roads)
    known = ground + [("road", r.line.buffer(r.half)) for r in roads]
    seen = set()
    for x, z in rng.uniform(0.0, 600.0, (600, 2)):
        shape = box(x, z, x + 4.0, z + 3.0)
        first = next((label for label, g in known if g.intersects(shape)), None)
        assert taken.what(shape) == first
        seen.add(first)
        if first is None:
            taken.add(shape)
            known.append(("placed", shape))
    assert seen == {"building", "water", "road", "placed", None}
