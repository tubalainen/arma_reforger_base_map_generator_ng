"""
#805: a road crossing with no room for its own plate and ramps: right beside a
railway bridge, or 20-50 m from the next crossing. The later of the two was
dropped and its road crossed bare rails, unsaid. #815: the bore of a tunnel
bends inside the mouth, so the track outside stays on its bed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.rail_track import RAIL_CHAIN_MAX_ERROR_M, RAIL_CROSSING_KEYS
from services import rail_track as rt
from tests.test_rail_track import (  # noqa: F401  (transformer is a fixture)
    SIZE, _fc, _flat, _ground, _plan, _rail, _straight, transformer,
)

Z = 1000.0


def _with_bridge(transformer, b0=980.0, b1=1000.0):
    return [_straight(transformer, x0=100.0, x1=b0), _straight(transformer, x0=b0, x1=b1, bridge="yes"),
            _straight(transformer, x0=b1, x1=1900.0)]


def _at(transformer, *xs):
    return [list(transformer.local_to_wgs84(float(x), Z)) for x in xs]


def _plated(out, x):
    """The road at ``x`` is 1 m or more inside the plates' ends."""
    return any(e["key"] == RAIL_CROSSING_KEYS[1]
               and min(e["start3"][0], e["end3"][0]) <= x <= max(e["start3"][0], e["end3"][0])
               for e in out["entities"])


def _sound(out):
    """One unbroken row of pieces, no joint with a step, none too steep."""
    s = out["summary"]
    assert not s["gaps"] and s["pieces_too_steep"] == 0 and s["pieces_off_ground"] == 0
    row = sorted((e for e in out["entities"] if e["line"] == 0), key=lambda e: e["s"])
    assert max(math.dist(a["end3"], b["start3"]) for a, b in zip(row, row[1:])) < 0.05


class TestBesideABridge:
    @pytest.mark.parametrize("d", [8, 11, 17, 25, 29, 32, 35, 40])
    @pytest.mark.parametrize("side", [-1, 1])
    def test_the_crossing_gets_its_plate_and_the_bridge_its_span(self, transformer, d, side):
        x = 1000.0 + d if side > 0 else 980.0 - d
        out = _plan(transformer, *_with_bridge(transformer), crossings=_at(transformer, x))
        assert out["summary"]["level_crossings"]["laid"] == 1
        assert out["summary"]["level_crossings"]["without_plate"] == 0
        assert _plated(out, x)
        _sound(out)
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert min(e["start3"][0] for e in spans) <= 980.0 and max(e["end3"][0] for e in spans) >= 1000.0

    @pytest.mark.parametrize("side", [-1, 1])
    def test_a_road_at_the_abutment_goes_without_and_the_bridge_does_not(self, transformer, side):
        """Are: a road 2 m before the bridge took its place, and the river
        had plain track over it. No plate fits there; it is counted."""
        x = 1002.0 if side > 0 else 978.0
        out = _plan(transformer, *_with_bridge(transformer), crossings=_at(transformer, x))
        assert out["summary"]["level_crossings"]["without_plate"] == 1
        assert out["summary"]["bridges"]["spans_laid"] == 1
        _sound(out)

    def test_the_span_comes_down_to_the_plates_rails(self, transformer):
        """No ramp fits between them: the span's own end is let down 0.55 m."""
        out = _plan(transformer, *_with_bridge(transformer), crossings=_at(transformer, 1017.0))
        row = sorted(out["entities"], key=lambda e: e["s"])
        k = next(i for i, e in enumerate(row) if e["key"] == RAIL_CROSSING_KEYS[1])
        assert row[k - 1]["key"] == "bridge_40"
        assert row[k]["start3"][1] == pytest.approx(40.0 + rt.RAIL_PIECES[RAIL_CROSSING_KEYS[1]].start[1], abs=0.01)
        assert row[k - 1]["start3"][1] - row[k - 1]["end3"][1] == pytest.approx(0.552, abs=0.03)


class TestCrossingsCloseTogether:
    @pytest.mark.parametrize("apart", [24, 30, 40, 50, 60])
    def test_both_roads_lie_on_plates(self, transformer, apart):
        out = _plan(transformer, _straight(transformer), crossings=_at(transformer, 1000.0, 1000.0 + apart))
        assert out["summary"]["level_crossings"]["without_plate"] == 0
        assert _plated(out, 1000.0) and _plated(out, 1000.0 + apart)
        _sound(out)

    def test_far_apart_each_keeps_its_own(self, transformer):
        out = _plan(transformer, _straight(transformer), crossings=_at(transformer, 700.0, 1000.0))
        assert out["summary"]["level_crossings"] == {"on_main_lines": 2, "laid": 2, "without_plate": 0, "plates": 2}


class TestNeverForAGap:
    def test_where_the_joined_run_does_not_fit_the_first_is_laid_alone(self, transformer, monkeypatch):
        """The line turns between the bridge and the crossing: the stiff run
        over both cannot follow. The crossing goes without, the track goes on,
        and the crossing is counted."""
        pts = [(float(x), Z) for x in np.arange(1000.0, 1021.0, 5.0)]
        a = 0.0
        while pts[-1][0] < 1700.0:
            a += 1.5 if a < 30.0 else 0.0
            pts.append((pts[-1][0] + 5.0 * math.cos(math.radians(a)), pts[-1][1] + 5.0 * math.sin(math.radians(a))))
        feats = [_straight(transformer, x0=100.0, x1=880.0), _straight(transformer, x0=880.0, x1=1000.0, bridge="yes"),
                 _rail(transformer, pts)]
        bend = next(p for p in pts if p[0] > 1035.0)
        crossing = [list(transformer.local_to_wgs84(*bend))]
        joined = rt._joined
        monkeypatch.setattr(rt, "_joined", lambda parts: None)
        alone = _plan(transformer, *feats, crossings=crossing)["summary"]
        monkeypatch.setattr(rt, "_joined", joined)
        monkeypatch.setattr(rt, "_OFF_LINE_COST", 1e12)
        both = rt.track_lines(_fc(*feats), transformer, crossing)[0]
        assert any(x.parts for x in rt._anchors(both))              # they were joined
        now = _plan(transformer, *feats, crossings=crossing)["summary"]
        assert sum(now["gaps"].values()) <= sum(alone["gaps"].values())


class TestCounted:
    def test_a_crossing_without_a_plate_reaches_the_log_and_the_guide(self, transformer, monkeypatch):
        from services.map_generator import rail_track_gap_log
        from services.setup_guide_generator import SetupGuideGenerator
        from tests.test_rail_track import _generator

        monkeypatch.setattr(rt, "_joined", lambda parts: None)
        gen = _generator(transformer, _fc(*_with_bridge(transformer)), crossings=_at(transformer, 1017.0))
        gen._generate_railways_layer()
        block = gen.rail_track_block()
        assert block["level_crossings"]["without_plate"] == 1
        assert "1 level crossing(s) without road plates" in rail_track_gap_log(block)
        note = " ".join(SetupGuideGenerator._rail_track_note(None, block).split())
        assert "1 level crossing(s) have no road plates" in note


class TestTheBore:
    def _bent(self, transformer):
        """Lines that meet the chord of their tunnel at 14 degrees."""
        t = math.tan(math.radians(14.0))
        west = _rail(transformer, [(float(x), Z - t * (900.0 - x)) for x in np.arange(300.0, 901.0, 20.0)])
        tunnel = _rail(transformer, [(900.0, Z), (1000.0, Z + 25.0), (1200.0, Z + 25.0), (1300.0, Z)], tunnel="yes")
        east = _rail(transformer, [(float(x), Z - t * (x - 1300.0)) for x in np.arange(1300.0, 1801.0, 20.0)])
        return west, tunnel, east

    def test_the_line_outside_the_mouths_stays_on_its_bed(self, transformer):
        from shapely.geometry import LineString, Point

        feats = self._bent(transformer)
        tl, = rt.track_lines(_fc(*feats), transformer)
        own = LineString(tl.line.p)
        rt.chain_line_bored(tl)
        assert tl.straight and tl.curved_tunnels == 0
        (t0, t1), = tl.tunnels
        assert t1 - t0 < 415.0
        outside = [*np.arange(0.0, t0, 2.0), *np.arange(t1, tl.line.length, 2.0)]
        assert max(own.distance(Point(tl.line.at(float(s)))) for s in outside) < 0.05

    def test_the_track_follows_it_through(self, transformer):
        hill = _ground(lambda x, z: 40.0 + np.clip(60.0 - np.abs(x - 1100.0) * 0.3, 0.0, None))
        out = _plan(transformer, *self._bent(transformer), ground=hill)
        assert not out["summary"]["gaps"] and out["summary"]["portals"]["placed"] == 2
        assert all(e.get("error_m", 0.0) <= RAIL_CHAIN_MAX_ERROR_M for e in out["entities"])


def test_track_relaid_for_a_turnout_is_still_in_its_tunnel(transformer):
    """Dombas: a turnout takes the place of a straight piece and the stretch
    beside it is laid anew. Those pieces lost their mark, and were seated on
    top of the hill instead of under it."""
    from tests.test_rail_sidings import MAIN_Z, _branch

    hill = _ground(lambda x, z: 40.0 + np.clip(40.0 - np.abs(x - 700.0) * 0.4, 0.0, None))
    feats = [_straight(transformer, z=MAIN_Z, x0=100.0, x1=600.0),
             _straight(transformer, z=MAIN_Z, x0=600.0, x1=800.0, tunnel="yes"),
             _straight(transformer, z=MAIN_Z, x0=800.0, x1=1900.0)]
    relaid = False
    for x0 in (806.0, 812.0, 818.0, 824.0):
        out = _plan(transformer, *feats, _branch(transformer, x0=x0), ground=hill)
        if not out["summary"]["sidings"]["laid"]:
            continue
        relaid = True
        assert out["summary"]["pieces_too_steep"] == 0
        for e in (e for e in out["entities"] if "siding" not in e):
            x = sorted((e["start3"][0], e["end3"][0]))
            if x[0] < 799.0 and x[1] > 601.0:
                assert e.get("tunnel"), e["key"]
    assert relaid


@pytest.mark.parametrize("deck_over_the_rails", [False, True])
def test_the_rails_follow_a_road_its_own_bridge_moved(transformer, deck_over_the_rails):
    """Sunne: a road bridge 20 m from the crossing moves the road after the
    rails were brought to it, and the road lay 0.5 m in the rail bed. Rails
    that also pass under a road deck close by stay as that deck cleared them."""
    from config.roads import ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
    from services.railways import bed_features
    from services.road_bed import build_road_bed
    from services.road_bridges import plan_bridges
    from services.utils.terrain_surface import sample_surface_local
    from tests.test_rail_track import _feature

    ground = np.full((1025, 1025), 40.0, dtype=np.float32)

    def road(z0, z1, x=1000.0, **tags):
        props = {"highway": "secondary", ROAD_WIDTH_PROP: 7.0, ROAD_SURFACE_PROP: "asphalt",
                 "bridge": "no", "tunnel": "no", **tags}
        zs = [*np.arange(z0, z1, 10.0), z1]
        return _feature(transformer, [(x, float(v)) for v in zs], props)

    # The deck is lifted clear of the street under it, and its ramp reaches the crossing.
    under = _feature(transformer, [(float(x), 960.0) for x in range(805, 1200, 10)],
                     {"highway": "residential", ROAD_WIDTH_PROP: 5.0, ROAD_SURFACE_PROP: "asphalt",
                      "bridge": "no", "tunnel": "no"})
    roads = _fc(road(600.0, 940.0), road(940.0, 980.0, bridge="yes"), road(980.0, 1400.0), under)
    if deck_over_the_rails:
        roads["features"] += [road(700.0, 985.0, x=1090.0), road(985.0, 1015.0, x=1090.0, bridge="yes"),
                              road(1015.0, 1300.0, x=1090.0)]
    rail = bed_features(_fc(_straight(transformer)), track=True)
    plans, _ = plan_bridges(roads, transformer)
    assert plans
    both = _fc(*roads["features"], *rail["features"])
    after, stats = build_road_bed(ground, both, transformer, 2.0, bridges=plans)
    assert stats["rail"]["level_crossings_joined"] == 1

    def at(x, zz):
        return float(sample_surface_local(after, [x], [zz], SIZE)[0])

    road_y = at(1000.0, Z)
    assert road_y - 40.0 > 2.0                      # presence: the bridge moved the road
    if deck_over_the_rails:
        assert max(abs(at(x, Z) - 40.0) for x in (1070.0, 1090.0, 1110.0)) < 0.1
        return
    assert abs(at(1012.0, Z) - road_y) < 0.5 and abs(at(988.0, Z) - road_y) < 0.5


@pytest.mark.parametrize("backwards", [False, True])
def test_a_bridge_that_starts_in_the_mouth_is_one_grade_with_the_tunnel(backwards):
    """Ringebu: the bridge's first span starts inside the tunnel and its pier
    joint hangs over the valley. The tunnel's grade ran down to that pier's
    foot, and the portal stood 2.6 m under the hill's edge."""
    ground = _ground(lambda x, z: 40.0 + 30.0 * ((x > 210.0) & (x < 330.0)) - 12.0 * ((x > 345.0) & (x < 415.0)))
    run, x = [], 100.0
    for key, tunnel, anchor in [("straight_25", False, None)] * 4 + [("straight_40", True, None)] * 3 \
            + [("bridge_40", True, "bridge"), ("bridge_40", False, "bridge"), ("bridge_40", False, "bridge")] \
            + [("straight_25", False, None)] * 4:
        length = rt.RAIL_PIECES[key].length_m
        run.append(rt.Placed(key=key, origin=(x, Z), start=(x, Z), end=(x + length, Z), heading=90.0, yaw=90.0,
                             s0=x, s1=x + length, error_m=0.0, anchor=anchor, tunnel=tunnel))
        x += length
    if backwards:
        run = [rt.Placed(key=p.key, origin=p.origin, start=p.end, end=p.start, heading=270.0, yaw=270.0, s0=x - p.s1, s1=x - p.s0,
                         error_m=0.0, anchor=p.anchor, tunnel=p.tunnel) for p in run[::-1]]
    assert float(ground.at(np.array([360.0]), np.array([Z]))[0]) == pytest.approx(28.0)      # the pier's foot
    assert np.allclose(rt._joint_ground(run, ground), 40.0, atol=0.05)
