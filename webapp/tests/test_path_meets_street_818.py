"""
#818: a short path from a footbridge comes down to the street it ends at.

A more important road is never moved for a path (#447), so a path shorter
than its 6 % ramp ended 1.7-2.6 m over the street. Decision 2026-12-23: a
steep path is better than a step, up to ``BRIDGE_PATH_MAX_GRADE``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from config.bridges import BRIDGE_PATH_MAX_GRADE, BRIDGE_RAMP_GRADE
from services import road_bridges
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import _join_at_junctions, _pieces
from services.road_bridges import _carry_ramps_on, _node_key
from services.road_processor import classify_road_features

CELL, N, SIZE = 2.0, 129, (256.0, 256.0)
BBOX = {"west": 13.30, "south": 59.42, "east": 13.3045, "north": 59.4223}
FLAT = 50.0


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _run(transformer, roads, lifts, deck, over=0.0):
    """Lay ``name -> (class, points)`` flat at 50 m, move ``lifts`` as the
    deck ending at ``deck`` (reaching ``over`` past it) would, and carry on."""
    feats = [{"type": "Feature",
              "properties": {"osm_id": name, "osm_ids": [name], "highway": highway, "width": "",
                             "bridge": "no", "tunnel": "no"},
              "geometry": {"type": "LineString",
                           "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]}}
             for name, (highway, points) in roads.items()]
    laid = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "")
    pieces = _pieces(laid, transformer, np.full((N, N), FLAT, dtype=np.float32), None, CELL)
    _join_at_junctions(pieces)
    by = {p.feature["properties"]["osm_id"]: p for p in pieces}
    before = [np.array(p.profile, dtype=np.float64) for p in pieces]
    for name, lift in lifts.items():
        by[name].profile = by[name].profile + lift
    end = _node_key(transformer.local_to_wgs84(*deck))
    plan = SimpleNamespace(under=[], height_a=FLAT, node_a=end, node_b=None,
                           joint_s=(-over, 0.0), length_m=0.0, merged_ends=[])
    _carry_ramps_on([plan], pieces, before, CELL)
    return by


def _grade(piece):
    return np.abs(np.diff(piece.profile) / np.diff(piece.s)).max()


STREET = ("residential", [(20.0, 100.0), (100.0, 100.0), (240.0, 100.0)])


@pytest.mark.parametrize("lift", [2.5, -2.5])
def test_the_path_meets_the_street_over_its_own_length(transformer, monkeypatch, lift):
    """Lillehammer: 12 m of footway, 2.5 m. In the middle of the street's way."""
    roads = {"street": STREET, "path": ("footway", [(100.0, 112.0), (100.0, 100.0)])}
    by = _run(transformer, roads, {"path": lift}, (100.0, 112.0))
    path = by["path"]
    assert path.profile[0] == pytest.approx(FLAT + lift, abs=1e-6)       # the deck's end
    assert path.profile[-1] == pytest.approx(FLAT, abs=1e-6)            # the street
    assert _grade(path) == pytest.approx(2.5 / 12.0, abs=0.01)          # evenly
    assert np.abs(by["street"].profile - FLAT).max() < 1e-9
    monkeypatch.setattr(road_bridges, "_paths_down_to_roads", lambda *a, **k: 0)
    old = _run(transformer, roads, {"path": lift}, (100.0, 112.0))["path"]
    assert abs(old.profile[-1] - FLAT) > 1.7


def test_a_path_too_short_leaves_the_rest_as_a_step(transformer):
    roads = {"street": STREET, "path": ("footway", [(100.0, 104.0), (100.0, 100.0)])}
    path = _run(transformer, roads, {"path": 2.0}, (100.0, 104.0))["path"]
    assert path.profile[0] == pytest.approx(FLAT + 2.0, abs=1e-6)
    assert _grade(path) == pytest.approx(BRIDGE_PATH_MAX_GRADE, abs=0.01)
    assert path.profile[-1] == pytest.approx(FLAT + 2.0 - 4.0 * BRIDGE_PATH_MAX_GRADE, abs=0.02)


def test_only_the_way_to_the_deck_is_steep(transformer):
    """Split in two by OSM, and with another path from the same corner."""
    roads = {"street": STREET, "a": ("footway", [(100.0, 112.0), (100.0, 106.0)]),
             "b": ("footway", [(100.0, 106.0), (100.0, 100.0)]),
             "other": ("cycleway", [(100.0, 100.0), (130.0, 40.0)])}
    by = _run(transformer, roads, {"a": 2.4, "b": 2.4, "other": 2.4}, (100.0, 112.0))
    assert by["a"].profile[-1] == pytest.approx(by["b"].profile[0], abs=0.01)
    assert by["b"].profile[-1] == pytest.approx(FLAT, abs=1e-6)
    assert max(_grade(by["a"]), _grade(by["b"])) <= 0.21
    assert by["other"].profile[0] == pytest.approx(FLAT, abs=1e-6)
    assert _grade(by["other"]) <= BRIDGE_RAMP_GRADE + 1e-6


def test_a_path_between_two_streets_meets_both(transformer):
    """The first raised 2 m by a bridge of its own, the other not."""
    roads = {"high": ("residential", [(20.0, 112.0), (100.0, 112.0), (240.0, 112.0)]), "low": STREET,
             "path": ("footway", [(100.0, 112.0), (100.0, 100.0)])}
    path = _run(transformer, roads, {"high": 2.0, "path": 2.0}, (240.0, 112.0))["path"]
    assert path.profile[0] == pytest.approx(FLAT + 2.0, abs=0.01)
    assert path.profile[-1] == pytest.approx(FLAT, abs=1e-6)


def test_a_path_stays_up_beside_a_raised_road_it_is_not_joined_to(transformer):
    """Drammen: lowered from the start it left a bank along the other one."""
    roads = {"street": ("residential", [(160.0, 20.0), (160.0, 100.0), (160.0, 240.0)]),
             "raised": ("footway", [(60.0, 103.5), (140.0, 103.5)]),
             "path": ("footway", [(80.0, 100.0), (160.0, 100.0)])}
    path = _run(transformer, roads, {"raised": 3.0, "path": 3.0}, (60.0, 103.5))["path"]
    assert path.profile[path.x < 138.0].min() == pytest.approx(FLAT + 3.0, abs=0.05)
    assert path.profile[-1] == pytest.approx(FLAT, abs=1e-6)
    assert _grade(path) <= 0.17


def test_a_path_from_the_stretch_beside_a_raised_road_leaves_at_its_height(transformer):
    """Drammen: the branch came down past the junction, 1 m under the other."""
    roads = {"street": ("residential", [(110.0, 20.0), (110.0, 80.0), (110.0, 90.0), (160.0, 90.0)]),
             "raised": ("footway", [(60.0, 103.5), (170.0, 103.5)]),
             "path": ("footway", [(70.0, 100.0), (110.0, 100.0), (160.0, 100.0)]),
             "branch": ("footway", [(110.0, 100.0), (110.0, 90.0)])}
    by = _run(transformer, roads, {"raised": 3.0, "path": 3.0, "branch": 3.0}, (60.0, 103.5))
    on_path = np.interp(40.0, by["path"].s, by["path"].profile)
    assert by["branch"].profile[0] == pytest.approx(on_path, abs=0.02)
    assert on_path == pytest.approx(FLAT + 3.0, abs=0.05)
    assert by["branch"].profile[-1] == pytest.approx(FLAT, abs=1e-6)


def test_a_street_across_the_path_ends_what_the_next_one_asks(transformer):
    """Voss: a path over a lowered road at its middle. Only the half between
    the two roads takes the slope; the half beyond keeps its height."""
    roads = {"street": STREET,
             "lowered": ("primary", [(20.0, 107.0), (100.0, 107.0), (240.0, 107.0)]),
             "path": ("footway", [(100.0, 100.0), (100.0, 107.0), (100.0, 114.0)])}
    path = _run(transformer, roads, {"lowered": -2.4, "path": -2.4}, (240.0, 107.0))["path"]
    assert path.profile[0] == pytest.approx(FLAT, abs=1e-6)
    assert np.interp(7.0, path.s, path.profile) == pytest.approx(FLAT - 2.4, abs=0.02)
    assert np.abs(path.profile[path.s >= 7.0] - (FLAT - 2.4)).max() < 0.02


def test_a_path_leaves_the_deck_at_its_edge_not_at_the_way_s_end(transformer):
    """Sandvika, Drammen: the deck reaches past the way's end. The slope began
    at the end, and the path lay up to 2.1 m under the deck's edge."""
    roads = {"street": STREET, "path": ("cycleway", [(100.0, 116.0), (100.0, 100.0)])}
    path = _run(transformer, roads, {"path": 2.5}, (100.0, 116.0), over=6.0)["path"]
    assert np.abs(path.profile[path.s <= 6.0] - (FLAT + 2.5)).max() < 1e-6
    assert path.profile[-1] == pytest.approx(FLAT, abs=1e-6)
    assert _grade(path) == pytest.approx(0.25, abs=0.02)


def test_a_path_from_a_junction_under_the_overhang_starts_at_the_deck(transformer):
    """Drammen: the junction 13 m from the way's end lies under the deck."""
    roads = {"street": STREET, "path": ("cycleway", [(100.0, 160.0), (100.0, 152.0), (100.0, 130.0)]),
             "side": ("cycleway", [(100.0, 152.0), (60.0, 152.0), (60.0, 100.0)]),
             "low": ("residential", [(20.0, 130.0), (100.0, 130.0), (160.0, 130.0)])}
    by = _run(transformer, roads, {"path": 3.0, "side": 3.0}, (100.0, 160.0), over=10.0)
    assert np.interp(8.0, by["path"].s, by["path"].profile) == pytest.approx(FLAT + 3.0, abs=1e-6)
    assert by["side"].profile[0] == pytest.approx(FLAT + 3.0, abs=1e-6)
    assert by["path"].profile[-1] == pytest.approx(FLAT, abs=1e-6)
