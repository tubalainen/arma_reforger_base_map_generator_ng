"""
#811: a bridge's ramp goes on where OSM splits the road, and only as far down
as a ramp does.

``road_bridges._carry_ramps_on`` (#729) carries the ramps on. On real maps it
left three faults: a road beside a raised one kept the whole raise of its
lowest point while its own ground climbed (Lillehammer: a footway 1.6 m over
the bridge's deck), a road that passes under another deck further on kept its
step, and a roundabout was torn open (Sandvika: 3.9 m in the ring).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from config.bridges import BRIDGE_RAMP_GRADE
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import _join_at_junctions, _pieces
from services.road_bridges import _carry_ramps_on
from services.road_processor import classify_road_features

CELL, N, SIZE = 2.0, 129, (256.0, 256.0)
BBOX = {"west": 13.30, "south": 59.42, "east": 13.3045, "north": 59.4223}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _laid(transformer, **lines):
    """Service roads on flat ground at 50 m, by name, and the list of them."""
    feats = [{"type": "Feature",
              "properties": {"osm_id": name, "osm_ids": [name], "highway": "service", "width": "",
                             "bridge": "no", "tunnel": "no"},
              "geometry": {"type": "LineString",
                           "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]}}
             for name, points in lines.items()]
    roads = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "")
    pieces = _pieces(roads, transformer, np.full((N, N), 50.0, dtype=np.float32), None, CELL)
    _join_at_junctions(pieces)
    return {p.feature["properties"]["osm_id"]: p for p in pieces}, pieces


def _carry(pieces, lifts, plans=()):
    """Move the roads of ``lifts`` as a deck would, then carry the ramps on."""
    before = [np.array(p.profile, dtype=np.float64) for p in pieces]
    for piece, by in lifts:
        piece.profile = piece.profile + by
    return _carry_ramps_on(list(plans), pieces, before, CELL)


def test_a_road_beside_the_ramp_is_not_carried_up_its_own_bank(transformer):
    by, pieces = _laid(transformer, ramp=[(20.0, 100.0), (60.0, 100.0)], path=[(40.0, 104.5), (240.0, 104.5)])
    path = by["path"]
    # Both start in a hole 4 m deep; the path climbs out of it in 20 m.
    by["ramp"].profile = by["ramp"].profile - 4.0
    path.profile = 46.0 + np.clip(path.s / 5.0, 0.0, 4.0)
    own = path.profile.copy()
    _carry(pieces, [(by["ramp"], 6.0)])
    assert path.profile[0] > 51.9                                   # it is raised with the ramp
    assert path.profile.max() <= 52.0 + 1e-6                        # and never over it (was 56)
    assert (path.profile >= own - 1e-9).all()
    assert path.profile[-1] == pytest.approx(50.0, abs=1e-6)


@pytest.mark.parametrize("deck_x, carried", [(200.0, True), (75.0, False)])
def test_a_road_under_another_deck_takes_the_ramp_if_it_lands_before_it(transformer, deck_x, carried):
    by, pieces = _laid(transformer, ramp=[(20.0, 100.0), (60.0, 100.0)], on=[(60.0, 100.0), (240.0, 100.0)])
    on = by["on"]
    deck = SimpleNamespace(height_a=None, merged_ends=[], node_a=None, node_b=None, under=[{"piece": on}], joints=np.array([[deck_x, 80.0], [deck_x, 120.0]]),
                           half_width_m=3.0)
    _carry(pieces, [(by["ramp"], 3.0)], [deck])
    assert on.profile[0] == pytest.approx(53.0 if carried else 50.0, abs=0.01)
    under = np.abs(on.x - deck_x) < 5.0
    assert under.any() and np.abs(on.profile[under] - 50.0).max() < 0.03
    assert np.abs(np.diff(on.profile) / np.diff(on.s)).max() <= BRIDGE_RAMP_GRADE + 1e-6


def _ring(transformer, *arms):
    turn = np.linspace(0.0, 2.0 * np.pi, 25)
    ring = [(128.0 + 15.0 * np.cos(a), 128.0 + 15.0 * np.sin(a)) for a in turn]
    ring[-1] = ring[0]
    roads = {"north": [ring[3], (200.0, 200.0)], "east": [ring[0], (220.0, 128.0)]}
    return _laid(transformer, ring=ring, **{k: roads[k] for k in arms})


def test_a_roundabout_is_lifted_whole(transformer):
    """Round its closing point too, where no other road meets it."""
    by, pieces = _ring(transformer, "north")
    _carry(pieces, [(by["north"], 3.0)])
    ring = by["ring"].profile
    assert ring.max() > 52.9
    assert abs(ring[0] - ring[-1]) < 0.05


def test_a_roundabout_drawn_up_and_down_is_left_as_it_was(transformer):
    by, pieces = _ring(transformer, "north", "east")
    _carry(pieces, [(by["north"], 3.0), (by["east"], -3.0)])
    assert np.abs(by["ring"].profile - 50.0).max() < 1e-9
