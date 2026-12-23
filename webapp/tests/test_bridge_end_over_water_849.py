"""
#849: a bridge end over water that no road meets is not laid down in the water.

OSM ends a bridge over the river, and the few metres of road beyond it are not
among the roads the decks read. The deck took the river's height at that end:
Elvavegen in Bergen went 13 m down, and its road with it (a 6.7 m step at the
next junction). An end on dry ground (a quay, a tunnel's mouth) stays there.
"""

import numpy as np
import pytest

from services import road_bridges as rb
from tests.test_road_meets_road_832 import (  # noqa: F401  (transformer: fixture)
    CELL, FLAT, N, SIZE, _features, _pieces_of, transformer,
)

WEST, EAST = 190.0, 202.0


def _seated(transformer, water, highway="unclassified", beyond=False, low=10.0, flip=False):
    """A 12 m bridge whose east end stands ``low`` metres under its road."""
    ground = np.full((N, N), FLAT, dtype=np.float32)
    ground[:, 98:107] = FLAT - low                      # x 196-212
    deck = [(WEST, 256.0), (EAST, 256.0)]
    roads = {"west": (highway, [(20.0, 256.0), (WEST, 256.0)]), "deck": (highway, deck[::-1] if flip else deck)}
    if beyond:
        roads["east"] = (highway, [(EAST, 256.0), (480.0, 256.0)])
    plans, _ = rb.plan_bridges(_features(transformer, roads), transformer)
    plan, = plans
    plan.wet = [(-4.0, 6.0) if flip else (6.0, 16.0)] if water else []
    pieces, by = _pieces_of(transformer, {k: v for k, v in roads.items() if k != "deck"}, ground)
    before = np.array(by["west"].profile)
    stats = rb.seat_bridges(plans, pieces, ground, SIZE, "bed", CELL)
    return plan, np.abs(by["west"].profile - before).max(), stats["ends_off_the_water"]


@pytest.mark.parametrize("flip", [False, True])
def test_an_open_end_over_water_is_level_with_the_road_s_end(transformer, flip):  # noqa: F811
    plan, moved, count = _seated(transformer, water=True, flip=flip)
    assert plan.height_a == pytest.approx(FLAT, abs=0.1)
    assert plan.height_b == pytest.approx(FLAT, abs=0.1)
    assert moved < 0.1 and count == 1


def test_an_open_end_on_dry_ground_stays_on_it(transformer):  # noqa: F811
    plan, _, count = _seated(transformer, water=False, low=0.6)
    assert plan.height_b == pytest.approx(FLAT - 0.6, abs=0.1) and count == 0


def test_an_open_end_that_is_higher_is_not_lowered(transformer):  # noqa: F811
    plan, _, count = _seated(transformer, water=True, low=-0.6)
    assert plan.height_b == pytest.approx(FLAT + 0.6, abs=0.1) and count == 0


def test_an_end_a_road_meets_keeps_the_road_s_height(transformer):  # noqa: F811
    _, _, count = _seated(transformer, water=True, beyond=True)
    assert count == 0


def test_a_cycle_bridge_is_left_as_it_is(transformer):  # noqa: F811
    _, _, count = _seated(transformer, water=True, highway="cycleway")
    assert count == 0
