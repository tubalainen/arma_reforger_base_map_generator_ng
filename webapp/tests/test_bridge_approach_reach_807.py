"""
#807: a road that leaves a bridge is moved only as far as its ramp needs.

The approach was held within a 6 % cone from the deck's end along its whole
length. A road that falls faster than that never came out of the cone: a
footway in Lillehammer ended 9.7 m over the ground 197 m from its bridge, a
road at Voss 40 m, though neither deck was lifted by more than 0.3 m.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from config.bridges import BRIDGE_ABUTMENT_M, BRIDGE_RAMP_GRADE
from config.roads import ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import build_road_bed
from services.road_bridges import BridgePlan, _hold_approach, _ramped, plan_bridges
from services.utils.terrain_surface import sample_surface_local

T = np.arange(0.0, 301.0, 2.0)


def _old(profile, edge, t):
    return np.minimum(np.maximum(profile, edge - BRIDGE_RAMP_GRADE * t), edge + BRIDGE_RAMP_GRADE * t)


def _steepest(y, t=T):
    return np.abs(np.diff(y) / np.diff(t)).max()


@pytest.mark.parametrize("sign", [-1.0, 1.0])       # falling away; climbing away (a cutting)
@pytest.mark.parametrize("grade", [0.08, 0.2])
def test_a_hillside_road_keeps_its_own_ground(sign, grade):
    own = 50.0 + sign * grade * T
    edge = 50.0 - sign * 0.2
    new = _ramped(own, edge, T)
    assert abs(_old(own, edge, T)[-1] - own[-1]) > 5.0                  # presence
    most = 0.2 + (grade - BRIDGE_RAMP_GRADE) * BRIDGE_ABUTMENT_M + 1e-9
    assert np.abs(new - own).max() <= most
    assert _steepest(new) <= grade + 1e-9
    assert new[0] == pytest.approx(edge)


@pytest.mark.parametrize("lift", [3.0, -3.0])
def test_on_a_gentle_road_the_ramp_is_as_it_was(lift):
    own = 50.0 - 0.02 * T
    new = _ramped(own, 50.0 + lift, T)
    assert np.allclose(new, _old(own, 50.0 + lift, T))
    assert np.allclose(new[T > 80.0], own[T > 80.0])


def test_it_does_not_start_again_further_out():
    """The road comes out of the cone and drops under it again at 200 m."""
    own = 50.0 - np.where(T > 200.0, (T - 200.0) * 0.4, 0.0)
    new = _ramped(own, 52.0, T)
    assert (_old(own, 52.0, T) - own)[T > 250.0].max() > 5.0            # presence
    assert np.array_equal(new[T > 40.0], own[T > 40.0])


def test_never_steeper_than_the_ramp_or_its_own_ground():
    rng = np.random.default_rng(7)
    for _ in range(200):
        own = 50.0 + np.cumsum(rng.normal(rng.uniform(-0.3, 0.3), 0.15, len(T)))
        edge = own[0] + rng.uniform(-5.0, 5.0)
        new = _ramped(own, edge, T)
        most = np.maximum(np.abs(np.diff(own)) / 2.0, BRIDGE_RAMP_GRADE)
        assert (np.abs(np.diff(new)) / 2.0 <= most + 1e-9).all()
        assert (np.abs(new - own) <= np.abs(_old(own, edge, T) - own) + 1e-9).all()


@pytest.mark.parametrize("at_start", [True, False])
def test_a_deck_raised_again_holds_its_approach_on_the_same_ramp(at_start):
    """A carriageway levelled with its pair holds its approaches twice: the
    second ramp is not laid on top of the first."""
    def held(heights):
        own = 50.0 - 0.02 * (T if at_start else T[::-1])
        piece = SimpleNamespace(s=T, profile=own.copy(), valid=np.ones(len(T), dtype=bool))
        for y in heights:
            plan = BridgePlan(
                osm_ids=[1], highway="trunk", built_width_m=6.0, wide=False, node_a=(0.0, 0.0), node_b=(26.0, 0.0),
                line=np.array([[0.0, 0.0], [26.0, 0.0]]), length_m=26.0, spans=["narrow_26"],
                joints=np.array([[0.0, 0.0], [26.0, 0.0]]), joint_s=np.array([0.0, 26.0]), height_a=y, height_b=y)
            _hold_approach(plan, piece, at_start, "b", 0.0)
        return piece.profile

    assert np.allclose(held([52.0, 54.0]), held([54.0]))
    assert _steepest(held([52.0, 54.0])) <= BRIDGE_RAMP_GRADE + 1e-9


# --- through the whole bed ---------------------------------------------------

N, CELL, SIZE = 513, 2.0, (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _site(transformer, through):
    """A bridge at x 500-526; the road beyond it goes down a 15 % hillside.
    ``through``: that road runs on past the bridge's end, both ways (the
    bridge joins its middle), instead of starting there."""
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    x, z = cols * CELL, (N - 1 - rows) * CELL
    fall = np.maximum(z - 620.0, 0.0) if through else np.maximum(x - 540.0, 0.0)
    # 6 m up on the near side: the slope cap raises the deck's far end over
    # the road that runs through it.
    ground = (90.0 - 0.15 * fall + np.where(through & (x < 510.0), 6.0, 0.0)).astype(np.float32)

    def way(osm_id, points, **tags):
        return {"type": "Feature", "properties": {
            "osm_id": osm_id, "highway": "unclassified", "bridge": "no", "tunnel": "no",
            ROAD_SURFACE_PROP: "asphalt", ROAD_WIDTH_PROP: 6.0, **tags},
            "geometry": {"type": "LineString", "coordinates": [
                list(transformer.local_to_wgs84(*p)) for p in points]}}

    beyond = ([(526.0, v) for v in (300.0, 512.0, 540.0, 620.0, 760.0, 900.0)] if through
              else [(v, 512.0) for v in (526.0, 540.0, 600.0, 700.0, 800.0)])
    roads = {"type": "FeatureCollection", "features": [
        way(1, [(300.0, 512.0), (400.0, 512.0), (500.0, 512.0)]),
        way(2, [(500.0, 512.0), (526.0, 512.0)], bridge="yes"), way(3, beyond)]}
    return ground, roads, np.array(beyond[1:] if through else beyond)


@pytest.mark.parametrize("through", [False, True])
def test_the_far_end_keeps_its_ground_in_the_finished_bed(transformer, monkeypatch, through):
    from services import road_bridges

    ground, roads, line = _site(transformer, through)

    def far_end():
        found = plan_bridges(roads, transformer)
        plans = found[0] if isinstance(found, tuple) else found
        assert len(plans) == 1
        bedded, _ = build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        at = ([line[-1][0]], [line[-1][1] - 30.0]) if through else ([line[-1][0] - 30.0], [line[-1][1]])
        return float(sample_surface_local(bedded, *at, SIZE)[0] - sample_surface_local(ground, *at, SIZE)[0])

    assert abs(far_end()) < 0.5
    monkeypatch.setattr(road_bridges, "_ramped", _old)
    assert far_end() > 5.0                                              # presence
