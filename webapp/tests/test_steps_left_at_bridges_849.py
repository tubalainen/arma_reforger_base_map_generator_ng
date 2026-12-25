"""
#849: the steps left where roads from a bridge meet other roads (Bergen, 18 km).

Most were not short approaches but decks lifted too high: a deck laid off its
own way, a road counted as passing under the deck it comes onto, a bridge the
elevation model still has in it, and a lift at the end that has no room for it.
"""

import numpy as np
import pytest

from config.bridges import BRIDGE_DECK_DEPTH_M, BRIDGE_ROAD_CLEARANCE_M
from services import road_bridges as rb
from services.coordinate_transformer import CoordinateTransformer
from tests import test_path_meets_street_818 as small
from tests.test_road_meets_road_832 import (  # noqa: F401  (transformer: fixture)
    CELL, FLAT, N, SIZE, _features, _pieces_of, transformer,
)


def _flat():
    return np.full((N, N), FLAT, dtype=np.float32)


def _seat(transformer, roads, ground):  # noqa: F811
    """``name -> (class, points)``, the bridges named ``deck...``."""
    plans, _ = rb.plan_bridges(_features(transformer, roads), transformer)
    pieces, by = _pieces_of(transformer, {k: v for k, v in roads.items() if not k.startswith("deck")}, ground)
    before = {name: np.array(piece.profile) for name, piece in by.items()}
    rb.seat_bridges(plans, pieces, ground, SIZE, "bed", CELL)
    return plans, by, before


def _clear(plan):
    return min(float(plan.deck_y(u["s"])) - u["below_m"] - BRIDGE_DECK_DEPTH_M for u in plan.under if "below_m" in u)


# --- a deck off its own way ---------------------------------------------------

def _arc(degrees, radius=11.0):
    a = np.radians(np.linspace(0.0, degrees, 25))
    return [(200.0 + radius * float(np.sin(t)), 256.0 + radius * (1.0 - float(np.cos(t)))) for t in a]


@pytest.mark.parametrize("degrees, decks", [(330.0, 0), (20.0, 1)])
def test_a_ramp_that_turns_back_on_itself_gets_no_deck(transformer, degrees, decks):  # noqa: F811
    way = _arc(degrees)
    roads = {"in": ("service", [(100.0, 256.0), way[0]]), "deck": ("service", way)}
    plans, stats = rb.plan_bridges(_features(transformer, roads), transformer)
    assert len(plans) == decks and stats["too_curved"] == 1 - decks


# --- the bridge still in the elevation model ----------------------------------

def _under_a_bridge(transformer, ground, extra=None, under="primary"):  # noqa: F811
    roads = {"west": ("tertiary", [(20.0, 256.0), (190.0, 256.0)]), "deck": ("tertiary", [(190.0, 256.0), (214.0, 256.0)]),
             "east": ("tertiary", [(214.0, 256.0), (480.0, 256.0)]),
             "under": (under, [(202.0, 60.0), (202.0, 450.0)]), **(extra or {})}
    return _seat(transformer, roads, ground)


def _cutting(bump, half=4.0):
    """The road under lies 7 m down, and ``bump`` m of bridge stand on it
    within ``half`` m of the deck's middle."""
    x = np.arange(N) * CELL
    z = SIZE[1] - np.arange(N) * CELL
    ground = _flat()
    ground[:, (x > 194.0) & (x < 210.0)] -= 7.0
    here = np.clip(1.0 - (np.abs(z - 256.0) - half) / 4.0, 0.0, 1.0)
    ground += (bump * here[:, None] * ((x > 194.0) & (x < 210.0))[None, :]).astype(np.float32)
    return ground


def test_a_bridge_left_in_the_elevation_model_is_taken_out_of_the_road_under_it(transformer):  # noqa: F811
    (plan,), by, _ = _under_a_bridge(transformer, _cutting(5.0))
    under = by["under"]
    assert under.profile.max() == pytest.approx(FLAT - 7.0, abs=0.3)
    assert plan.lift_m < 0.3                                   # it cleared the road as it was
    assert np.abs(by["west"].profile - FLAT).max() < 0.4
    assert _clear(plan) >= BRIDGE_ROAD_CLEARANCE_M - 1e-6


def test_a_low_or_a_gentle_rise_under_a_bridge_is_the_road_s_own(transformer):  # noqa: F811
    for ground in (_cutting(0.4), _cutting(3.0, half=60.0)):
        _, by, before = _under_a_bridge(transformer, ground)
        assert by["under"].profile == pytest.approx(before["under"], abs=1e-6)


def test_a_road_that_meets_another_on_the_rise_is_left(transformer):  # noqa: F811
    _, by, _ = _under_a_bridge(transformer, _cutting(5.0), {
        "under": ("primary", [(202.0, 60.0), (202.0, 256.0), (202.0, 450.0)]),
        "side": ("primary", [(202.0, 256.0), (208.0, 262.0)])})
    assert by["under"].profile.max() > FLAT - 4.0


# --- the lanes of one road on one deck ----------------------------------------

def test_the_road_to_the_other_lane_comes_onto_the_deck(transformer):  # noqa: F811
    """Ulsmågvegen: a bridge that parts, one deck for the two lanes. The road
    to the other lane ends on that deck, and lifted it 5.6 m."""
    node = (190.0, 256.0)
    roads = {"west": ("secondary", [(20.0, 256.0), node]),
             "deck": ("secondary", [node, (210.0, 256.0)]), "deck2": ("secondary", [node, (208.0, 258.0)]),
             "east": ("secondary", [(210.0, 256.0), (480.0, 250.0)]),
             "lane": ("secondary", [(208.0, 258.0), (204.0, 240.0), (204.0, 60.0)])}
    (plan,), by, _ = _seat(transformer, roads, _flat())
    assert len(plan.shared_ids) == 1 and len(plan.merged_ends) == 2
    assert plan.lift_m == 0.0 and not [u for u in plan.under if "below_m" in u]
    assert np.abs(by["lane"].profile - FLAT).max() < 0.2


def test_a_path_that_meets_the_deck_s_own_path_keeps_its_clearance(transformer):  # noqa: F811
    """Janaveien: a cycleway ends at the footway that rides on the deck, two
    metres under it. It is not held on the deck, so the deck stays over it."""
    roads = {"west": ("tertiary", [(20.0, 256.0), (190.0, 256.0)]), "deck": ("tertiary", [(190.0, 256.0), (214.0, 256.0)]),
             "deck2": ("footway", [(192.0, 259.0), (212.0, 259.0)]),
             "east": ("tertiary", [(214.0, 256.0), (480.0, 256.0)]),
             "path": ("cycleway", [(212.0, 259.0), (206.0, 250.0), (206.0, 60.0)])}
    (plan,), _, _ = _seat(transformer, roads, _flat())
    assert len(plan.shared_ids) == 1
    assert [u for u in plan.under if "below_m" in u] and _clear(plan) >= BRIDGE_ROAD_CLEARANCE_M - 1e-6


# --- lifted where there is room -----------------------------------------------

def _short_approach(transformer, east=250.0):  # noqa: F811
    """A deck over a road 4 m down, 12 m from a more important road."""
    x = np.arange(N) * CELL
    ground = _flat()
    ground[:, (x > 206.0) & (x < 222.0)] -= 4.0
    roads = {"street": ("primary", [(180.0, 60.0), (180.0, 256.0), (180.0, 450.0)]),
             "west": ("service", [(180.0, 256.0), (194.0, 256.0)]), "deck": ("service", [(194.0, 256.0), (220.0, 256.0)]),
             "east": ("service", [(220.0, 256.0), (220.0 + east, 256.0)]),
             "under": ("tertiary", [(213.0, 60.0), (213.0, 450.0)])}
    return _seat(transformer, roads, ground)


def test_a_deck_is_lifted_at_the_end_that_has_room(transformer):  # noqa: F811
    (plan,), by, before = _short_approach(transformer)
    assert plan.height_b > plan.height_a + 0.5
    assert abs(by["west"].profile[0] - by["street"].profile[np.abs(by["street"].s - 196.0).argmin()]) < 0.3
    assert by["street"].profile == pytest.approx(before["street"], abs=1e-6)       # never moved for it (#447)
    assert _clear(plan) >= BRIDGE_ROAD_CLEARANCE_M - 1e-6
    assert rb.deck_slope_deg(plan) <= rb.BRIDGE_MAX_DECK_SLOPE_DEG + 0.05


def test_the_deck_clears_the_road_under_it_when_neither_end_has_room(monkeypatch, transformer):  # noqa: F811
    monkeypatch.setattr(rb, "_room_at_end", lambda *a: (-np.inf, FLAT))
    (plan,), _, _ = _short_approach(transformer)
    assert _clear(plan) >= BRIDGE_ROAD_CLEARANCE_M - 1e-6


def test_an_end_too_low_for_its_short_approach_comes_up(transformer):  # noqa: F811
    """Voss: a side road goes down to its bridge, too short to climb back."""
    x = np.arange(N) * CELL
    ground = _flat()
    ground[:, x > 182.0] -= 3.0
    roads = {"street": ("primary", [(180.0, 60.0), (180.0, 256.0), (180.0, 450.0)]),
             "west": ("service", [(180.0, 256.0), (185.0, 256.0)]), "deck": ("service", [(185.0, 256.0), (203.0, 256.0)]),
             "east": ("service", [(203.0, 256.0), (480.0, 256.0)])}
    _, by, before = _seat(transformer, roads, ground)
    assert by["street"].profile == pytest.approx(before["street"], abs=1e-6)
    assert by["west"].profile[0] == pytest.approx(FLAT, abs=0.1)


# --- equals that meet ----------------------------------------------------------

@pytest.mark.parametrize("highway", ["footway", "service"])
def test_of_two_equal_roads_the_one_moved_furthest_gives_way(monkeypatch, highway):
    """The slip road at Fjøsangerveien, the footways at Danmarksplass."""
    local = CoordinateTransformer(bbox=small.BBOX, crs="EPSG:3006", terrain_size_m=small.SIZE)
    # As when "low" passes under a deck: it is not carried up with "up".
    monkeypatch.setattr(rb, "_ramps_carried", lambda *a, **k: (0, None))
    by = small._run(local, {"up": (highway, [(100.0, 140.0), (100.0, 100.0)]),
                            "low": (highway, [(100.0, 100.0), (240.0, 100.0)])},
                    {"up": 3.0, "low": 0.1}, (100.0, 140.0))
    assert by["up"].profile[0] == pytest.approx(small.FLAT + 3.0, abs=1e-6)        # the deck's end
    assert abs(by["up"].profile[-1] - by["low"].profile[0]) < 0.05
    assert by["low"].profile[0] == pytest.approx(small.FLAT + 0.1, abs=1e-6)


# --- decks that meet -------------------------------------------------------------

@pytest.mark.parametrize("lack, slip_y", [(0.0, 49.9), (0.1, 50.1)])
def test_a_deck_with_no_clearance_to_spare_is_not_set_under_another(lack, slip_y):
    def deck(highway, a, b):
        line = np.array([a, b], dtype=float)
        return rb.BridgePlan(osm_ids=[highway], highway=highway, built_width_m=6.0, wide=False, node_a=a, node_b=b,
                             line=line, length_m=26.0, spans=["narrow_26"], joints=line.copy(),
                             joint_s=np.array([0.0, 26.0]), height_a=50.0, height_b=50.0)
    main, slip = deck("trunk", (0.0, 0.0), (26.0, 0.0)), deck("trunk_link", (10.0, -5.0), (23.0, 17.5))
    rb._layer_meeting_decks([slip, main], lambda plan: lack if plan is slip and slip.height_a < 50.0 else 0.0)
    assert slip.height_a == pytest.approx(slip_y) and slip.height_b == pytest.approx(slip_y)
    assert main.height_a == main.height_b == 50.0              # the main road's deck is not moved for it (#447)
