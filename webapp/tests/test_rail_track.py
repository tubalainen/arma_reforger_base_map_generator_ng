"""
Railways, step 2 of #355: Rail Enfusion Redux track laid by our own chain.

Three promises. The pieces are the mod's own (path, GUID and connection
points pinned to the addon). The chain follows the line, places a level
crossing and a bridge where OSM has them, and seats every piece on the
ground with no step at a joint. And a map gets the mod as a dependency only
when a piece is written: every gate is tested on input that would pass it,
beside the input it stops.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from config.rail_track import (
    RAIL_BRIDGE_MAX_JOINT_DEG,
    RAIL_CHAIN_MAX_ERROR_M,
    RAIL_MAST_DECK_BELOW_RAIL_M,
    RAIL_PIECES,
    RAIL_TRACK_BED_WIDTH_M,
    RER_ADDON_GUID,
)
from services import rail_track as rt
from services.coordinate_transformer import CoordinateTransformer
from services.forest_planter import TerrainHeights
from services.railways import bed_features, drop_buildings_on_bed, rail_kind

SIZE = (2048.0, 2048.0)
CELL = 2.0
N = 1025
BBOX = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _ground(fn):
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    x, z = cols * CELL, (N - 1 - rows) * CELL
    return TerrainHeights(fn(x, z), CELL)


FLAT = None


def _flat():
    global FLAT
    if FLAT is None:
        FLAT = _ground(lambda x, z: np.full_like(x, 40.0))
    return FLAT


def _feature(transformer, points, props):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString",
                     "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]},
        "properties": dict(props),
    }


def _rail(transformer, points, **tags):
    props = {"railway": "rail", "bridge": "no", "tunnel": "no"}
    props.update(tags)
    props["rail_kind"] = rail_kind(props)
    return _feature(transformer, points, props)


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _straight(transformer, z=1000.0, x0=100.0, x1=1900.0, **tags):
    return _rail(transformer, [(float(x), z) for x in np.arange(x0, x1 + 1, 20.0)], **tags)


def _arc(transformer, radius=400.0, centre=(1000.0, 600.0), a0=200.0, a1=340.0, **tags):
    pts = [(centre[0] + radius * math.cos(math.radians(a)), centre[1] + radius * math.sin(math.radians(a)))
           for a in np.arange(a0, a1 + 0.1, 2.0)]
    return _rail(transformer, pts, **tags)


def _plan(transformer, *features, crossings=(), ground=None):
    return rt.plan_track(_fc(*features), transformer, list(crossings), ground or _flat(), SIZE)


# ---------------------------------------------------------------------------
# The pieces are the mod's
# ---------------------------------------------------------------------------

class TestPieces:
    def test_config_matches_the_snapshot(self):
        from tests.rer_pieces import SNAPSHOT_PATH, config_pieces

        assert config_pieces() == json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    @pytest.mark.skipif(not (os.environ.get("RER_DIR") and os.environ.get("RER_UNPACKED_DIR")),
                        reason="needs the addon (RER_DIR) and its unpacked data.pak (RER_UNPACKED_DIR)")
    def test_config_matches_the_addon(self):
        from tests.rer_pieces import addon_pieces, config_pieces

        found = addon_pieces(Path(os.environ["RER_DIR"]), Path(os.environ["RER_UNPACKED_DIR"]))
        assert found == config_pieces()

    def test_step_reproduces_the_mods_own_saved_chain(self):
        """RER's test world (RailTest.ent) saved the child after an L30_20
        piece at (-1.741, 0, 19.897), angleY -10: the same step math."""
        piece = RAIL_PIECES["curve_L30_20"]
        end, heading, origin, yaw = rt.step((0.0, 0.0), 0.0, piece)
        assert yaw == pytest.approx(-5.0)
        # The next L30_20 starts at ``end`` with ``heading``: its origin and yaw.
        _, _, origin2, yaw2 = rt.step(end, heading, piece)
        rel = (origin2[0] - origin[0], origin2[1] - origin[1])
        # In the first piece's frame (it is turned by ``yaw``).
        back = rt._rot(-yaw, *rel)
        assert back == pytest.approx((-1.741, 19.897), abs=0.002)
        assert yaw2 - yaw == pytest.approx(-10.0)

    def test_left_curves_turn_left(self):
        end, heading, _, _ = rt.step((0.0, 0.0), 0.0, RAIL_PIECES["curve_L25_10"])
        assert heading == pytest.approx(-10.0) and end[0] < 0
        end, heading, _, _ = rt.step((0.0, 0.0), 0.0, RAIL_PIECES["curve_R25_10"])
        assert heading == pytest.approx(10.0) and end[0] > 0


# ---------------------------------------------------------------------------
# Which lines get track
# ---------------------------------------------------------------------------

class TestWhichLines:
    def test_a_main_line_does(self):
        assert rt.is_track_way({"railway": "rail", "rail_kind": "line"})
        assert rt.is_track_way({"railway": "rail", "rail_kind": "line", "gauge": "1435"})

    @pytest.mark.parametrize("props", [
        {"railway": "rail", "rail_kind": "yard", "service": "siding"},
        {"railway": "disused", "rail_kind": "line"},
        {"railway": "abandoned", "rail_kind": "bed"},
        {"railway": "narrow_gauge", "rail_kind": "line"},
        {"railway": "light_rail", "rail_kind": "line"},
        {"railway": "rail", "rail_kind": "line", "gauge": "1067"},
    ])
    def test_others_do_not(self, props):
        assert not rt.is_track_way(props)

    def test_a_yard_beside_a_main_line_gets_none(self, transformer):
        yard = _straight(transformer, z=1300.0, service="siding")
        assert _plan(transformer, yard)["entities"] == []
        assert _plan(transformer, yard, _straight(transformer))["entities"]


# ---------------------------------------------------------------------------
# The chain follows the line
# ---------------------------------------------------------------------------

class TestChain:
    def test_a_straight_line_is_straight_track(self, transformer):
        out = _plan(transformer, _straight(transformer))
        keys = {e["key"] for e in out["entities"]}
        assert keys <= {"straight_25", "straight_40"}
        assert out["summary"]["error_m"]["max"] < 0.05
        assert out["summary"]["track_km"] > 1.7

    def test_a_noisy_straight_line_gets_no_curve(self, transformer):
        """#376: OSM digitising noise on a straight line at an odd bearing
        made the beam snake left/right/left with 5 degree curves."""
        rng = np.random.default_rng(376)
        bearing = math.radians(73.3)
        pts = [(150.0 + t * math.sin(bearing) + n * math.cos(bearing),
                500.0 + t * math.cos(bearing) - n * math.sin(bearing))
               for t, n in zip(np.arange(0.0, 1700.0, 15.0), rng.normal(0.0, 0.4, 114))]
        out = _plan(transformer, _rail(transformer, pts))
        keys = [e["key"] for e in out["entities"]]
        assert keys, "nothing laid"
        assert not [k for k in keys if k.startswith("curve_")]
        assert out["summary"]["track_km"] > 1.6
        assert out["summary"]["error_m"]["max"] <= RAIL_CHAIN_MAX_ERROR_M

    def test_a_curve_then_a_straight_does_not_snake(self, transformer):
        """#376: after a curve the heading is a whole number of 5 degree
        steps off the straight that follows; it is trimmed, not corrected
        with a left and a right curve."""
        pts = [(400.0 + 400.0 * math.cos(math.radians(a)), 400.0 + 400.0 * math.sin(math.radians(a)))
               for a in np.arange(180.0, 107.0, -2.0)]
        end = pts[-1]
        h = math.radians(180.0 - 108.0)  # the arc's tangent at its end, as a bearing from +Z
        pts += [(end[0] + t * math.sin(h), end[1] + t * math.cos(h)) for t in np.arange(20.0, 1100.0, 20.0)]
        lines = rt.track_lines(_fc(_rail(transformer, pts)), transformer)
        pieces = rt.chain_line(lines[0]).pieces
        turns = ["L" if "_L" in p.key else "R" for p in pieces if p.key.startswith("curve_")]
        assert turns, "the curve got no curve pieces"
        assert len(set(turns)) == 1, turns
        straight = [p for p in pieces if p.s0 > lines[0].line.length - 1000.0]
        assert straight and not [p for p in straight if p.key.startswith("curve_")]

    def test_a_curve_stays_on_the_line(self, transformer):
        out = _plan(transformer, _arc(transformer))
        assert out["entities"]
        assert any(e["key"].startswith("curve_") for e in out["entities"])
        assert out["summary"]["error_m"]["max"] <= RAIL_CHAIN_MAX_ERROR_M
        assert out["summary"]["error_m"]["p95"] < 1.0

    def test_joints_meet(self, transformer):
        """Every piece starts where the last one ended (strict joints)."""
        lines = rt.track_lines(_fc(_arc(transformer)), transformer)
        pieces = rt.chain_line(lines[0]).pieces
        for a, b in zip(pieces, pieces[1:]):
            assert math.dist(a.end, b.start) < 1e-6

    def test_a_level_crossing_gets_the_plates_on_the_road(self, transformer):
        line = _straight(transformer)
        crossing = list(transformer.local_to_wgs84(1003.0, 1000.0))
        out = _plan(transformer, line, crossings=[crossing])
        keys = [e["key"] for e in out["entities"]]
        i = keys.index("crossing_25")
        assert keys[i - 1] == "ramp_down_25" and keys[i + 1] == "ramp_up_25"
        plate = out["entities"][i]
        piece = RAIL_PIECES["crossing_25"]
        a = rt._local_to_world(piece, plate["yaw"], 0.0, plate["coords"], piece.start)[0]
        b = rt._local_to_world(piece, plate["yaw"], 0.0, plate["coords"], piece.end)[0]
        assert min(a, b) <= 1003.0 - 3.0 and max(a, b) >= 1003.0 + 3.0
        assert out["summary"]["level_crossings"] == {"on_main_lines": 1, "laid": 1, "without_plate": 0, "plates": 1}

    def test_no_crossing_no_plates(self, transformer):
        out = _plan(transformer, _straight(transformer))
        assert "crossing_25" not in {e["key"] for e in out["entities"]}
        # A crossing on a yard track is not the main line's.
        crossing = list(transformer.local_to_wgs84(1000.0, 1300.0))
        out = _plan(transformer, _straight(transformer), crossings=[crossing])
        assert out["summary"]["level_crossings"]["on_main_lines"] == 0

    def test_a_bridge_gets_spans_over_it(self, transformer):
        west = _straight(transformer, x0=100.0, x1=900.0)
        bridge = _straight(transformer, x0=900.0, x1=960.0, bridge="yes")
        east = _straight(transformer, x0=960.0, x1=1900.0)
        out = _plan(transformer, west, bridge, east)
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert spans and all(e["anchor"] == "bridge" for e in spans)
        piece = RAIL_PIECES["bridge_40"]
        xs = [rt._local_to_world(piece, e["yaw"], 0.0, e["coords"], p)[0]
              for e in spans for p in (piece.start, piece.end)]
        assert min(xs) <= 900.0 and max(xs) >= 960.0
        # No other piece stands on the bridge.
        for e in out["entities"]:
            if e["key"] == "bridge_40":
                continue
            p = RAIL_PIECES[e["key"]]
            mid = rt._local_to_world(p, e["yaw"], 0.0, e["coords"], (0.0, 0.0, (p.start[2] + p.end[2]) / 2))
            assert not 905.0 < mid[0] < 955.0

    def test_the_track_runs_through_a_tunnel(self, transformer):
        """#680: until then the track stopped a few metres into each portal."""
        hill = _ground(lambda x, z: 40.0 + np.clip(60.0 - np.abs(x - 1000.0) * 0.6, 0.0, None))
        west = _straight(transformer, x0=100.0, x1=900.0)
        tunnel = _straight(transformer, x0=900.0, x1=1100.0, tunnel="yes")
        east = _straight(transformer, x0=1100.0, x1=1900.0)
        out = _plan(transformer, west, tunnel, east, ground=hill)
        assert out["summary"]["tunnels"] == 1 and "tunnel" not in out["summary"]["gaps"]
        inside = [e for e in out["entities"] if 905.0 < e["coords"][0] < 1095.0]
        assert inside and all(e.get("tunnel") for e in inside)
        # The tunnel pieces cover the tunnel from mouth to mouth with no
        # hole. Not a piece count: the chain may lay 40 m pieces or 25 m
        # ones (numpy 2.5 lays 6 x 40 m where 2.4 lays 25 + 25 + 5 x 40 m,
        # 5 vs 7 piece starts inside).
        spans = sorted((min(e["start3"][0], e["end3"][0]), max(e["start3"][0], e["end3"][0]))
                       for e in out["entities"] if e.get("tunnel"))
        assert spans[0][0] <= 900.0 and spans[-1][1] >= 1100.0
        assert all(b0 - a1 < 0.05 for (_, a1), (b0, _) in zip(spans, spans[1:]))
        # One run of joined track from west to east.
        runs = rt._line_runs(out["entities"], 0)
        assert len(runs) == 1
        assert runs[0][0]["start3"][0] < 200.0 and runs[0][-1]["end3"][0] > 1800.0

    def test_a_tunnel_with_no_hill_keeps_only_the_portal_stubs(self, transformer):
        """A tunnel the ground does not cover (cut-and-cover, or one the
        elevation model misses): the track would lie on the surface through
        whatever stands there, so past the portal stubs it is left out, a
        "tunnel" gap, as before #680."""
        west = _straight(transformer, x0=100.0, x1=900.0)
        tunnel = _straight(transformer, x0=900.0, x1=1100.0, tunnel="yes")
        east = _straight(transformer, x0=1100.0, x1=1900.0)
        out = _plan(transformer, west, tunnel, east)
        assert out["summary"]["gaps"].get("tunnel", 0) > 0
        mids = [(e["start3"][0] + e["end3"][0]) / 2.0 for e in out["entities"]]
        assert not any(900.0 + rt._PORTAL_STUB_M + 13.0 < m < 1100.0 - rt._PORTAL_STUB_M - 13.0 for m in mids)
        assert any(m > 1100.0 for m in mids) and len(out["portals"]) == 2

    def test_under_a_hill_the_tunnel_track_keeps_the_grade(self, transformer):
        """The hill over the tunnel is not the ground the track lies on: the
        pieces inside take the straight grade between the mouths (both at
        40 m here), none is dropped, and the track outside is untouched."""
        hill = _ground(lambda x, z: 40.0 + np.clip(60.0 - np.abs(x - 1000.0) * 0.6, 0.0, None))
        west = _straight(transformer, x0=100.0, x1=900.0)
        tunnel = _straight(transformer, x0=900.0, x1=1100.0, tunnel="yes")
        east = _straight(transformer, x0=1100.0, x1=1900.0)
        out = _plan(transformer, west, tunnel, east, ground=hill)
        # The same line with no tunnel, on flat ground: as many pieces.
        plain = _plan(transformer, west, _straight(transformer, x0=900.0, x1=1100.0), east)
        s = out["summary"]
        assert s["pieces_off_ground"] == 0 and s["pieces_too_steep"] == 0
        assert "tunnel" not in s["gaps"]
        assert s["pieces"] == plain["summary"]["pieces"]
        inside = [e for e in out["entities"] if e.get("tunnel")]
        assert inside
        for e in inside:
            piece = RAIL_PIECES[e["key"]]
            assert abs(e["start3"][1] - (40.0 + piece.start[1])) < 0.05
            assert abs(e["end3"][1] - (40.0 + piece.end[1])) < 0.05
        # Deep inside, the rail is far under the hill.
        mid = min(inside, key=lambda e: abs(e["coords"][0] - 1000.0))
        assert float(hill.at(np.array([mid["coords"][0]]), np.array([mid["coords"][2]]))[0]) - mid["coords"][1] > 40.0
        assert len(rt._line_runs(out["entities"], 0)) == 1

    def test_double_track_lays_one(self, transformer):
        a = _straight(transformer, z=1000.0)
        b = _straight(transformer, z=1004.4)
        out = _plan(transformer, a, b)
        assert out["summary"]["double_track_pieces_dropped"] > 0
        assert out["summary"]["lines"] == 2
        assert all(abs(e["coords"][2] - 1000.0) < 1.0 for e in out["entities"]) or \
            all(abs(e["coords"][2] - 1004.4) < 1.0 for e in out["entities"])
        # Two lines far apart both get track.
        far = _plan(transformer, a, _straight(transformer, z=1100.0))
        assert far["summary"]["double_track_pieces_dropped"] == 0
        assert {round(e["coords"][2], -2) for e in far["entities"]} == {1000.0, 1100.0}

    def test_off_the_terrain_nothing(self, transformer):
        out = _plan(transformer, _straight(transformer, z=3000.0))
        assert out["entities"] == []


# ---------------------------------------------------------------------------
# Seated on the ground
# ---------------------------------------------------------------------------

def _joints(entities):
    """World start and end rail points of each piece."""
    out = []
    for e in entities:
        p = RAIL_PIECES[e["key"]]
        out.append((rt._local_to_world(p, e["yaw"], e["pitch"], e["coords"], p.start),
                    rt._local_to_world(p, e["yaw"], e["pitch"], e["coords"], p.end)))
    return out


class TestLineEnd:
    def test_the_end_of_a_line_is_no_gap(self, transformer):
        """A straight line on flat ground has nothing to leave out, whatever
        its length. A last piece that overshot the line's end was dropped as
        "off_line" for 17 of these 81 lengths (and for the flat control in
        the image, where the beam's ties broke differently)."""
        bad = []
        for x1 in np.arange(1880.0, 1920.5, 0.5):
            line = _rail(transformer, [(100.0, 1000.0), (float(x1), 1000.0)])
            track = rt.chain_line(rt.track_lines(_fc(line), transformer, [])[0])
            if track.gaps:
                bad.append((float(x1), track.gaps))
            last = track.pieces[-1]
            assert last.end[0] <= x1 + 0.5
            assert last.end[0] >= x1 - 45.0          # stops within a piece of the end
        assert bad == []


class TestSeat:
    def test_on_a_slope_the_pieces_climb_and_meet(self, transformer):
        slope = _ground(lambda x, z: 30.0 + 0.01 * x)
        out = _plan(transformer, _straight(transformer), ground=slope)
        ents = out["entities"]
        assert all(e["pitch"] > 0 for e in ents)  # east is uphill
        j = _joints(ents)
        for (_, end), (start, _) in zip(j, j[1:]):
            assert math.dist(end, start) < 1e-4
        # The rail rides 0.752 m over the ground, the base on it.
        for e, (start, _) in zip(ents, j):
            g = float(slope.at(np.array([start[0]]), np.array([start[2]]))[0])
            assert start[1] - g == pytest.approx(0.752, abs=0.01)
        assert out["summary"]["base_vs_ground_p95_m"] < 0.05

    def test_a_crossing_has_its_low_rail(self, transformer):
        crossing = list(transformer.local_to_wgs84(1003.0, 1000.0))
        out = _plan(transformer, _straight(transformer), crossings=[crossing])
        ents = out["entities"]
        i = [e["key"] for e in ents].index("crossing_25")
        start, end = _joints([ents[i]])[0]
        assert start[1] - 40.0 == pytest.approx(0.2, abs=0.01)
        assert end[1] - 40.0 == pytest.approx(0.2, abs=0.01)
        assert ents[i - 1]["pitch"] == pytest.approx(0.0, abs=0.01)

    def test_a_narrow_dip_is_spanned_not_followed(self, transformer):
        # A ditch-wide slot (2 m deep, under 2 m wide past 1 m): the track
        # runs straight over it and every piece stays.
        dip = _ground(lambda x, z: 40.0 - 2.0 * np.exp(-((x - 1001.0) / 1.0) ** 2))
        out = _plan(transformer, _straight(transformer), ground=dip)
        flat = _plan(transformer, _straight(transformer))
        assert max(abs(e["pitch"]) for e in out["entities"]) < 0.5
        assert len(out["entities"]) == len(flat["entities"])
        assert out["summary"]["pieces_off_ground"] == 0
        # Control: the same without the dip has no pitch at all.
        flat = _plan(transformer, _straight(transformer))
        assert max(abs(e["pitch"]) for e in flat["entities"]) < 1e-6

    def test_a_road_notch_under_the_line_gets_a_bridge(self, transformer):
        """Lillehammer's Moavegen: a road under the line with no bridge tag
        keeps its own bed, a 3-6 m notch in the embankment. The track crosses
        it on a bridge span instead of floating over it."""
        notch = _ground(lambda x, z: 40.0 - 6.0 * (np.abs(x - 1001.0) < 4.0))
        out = _plan(transformer, _straight(transformer), ground=notch)
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert out["summary"]["bridges"]["underpasses"] == 1
        assert len(spans) == 1
        (start, end), = _joints(spans)
        assert min(start[0], end[0]) < 1001.0 - 4.0 and max(start[0], end[0]) > 1001.0 + 4.0
        assert start[1] == pytest.approx(40.752, abs=0.05)
        assert out["summary"]["pieces_off_ground"] == 0
        # Control: flat ground has no underpass and no span.
        flat = _plan(transformer, _straight(transformer))
        assert flat["summary"]["bridges"]["underpasses"] == 0
        assert not [e for e in flat["entities"] if e["key"] == "bridge_40"]

    def test_a_piece_far_off_the_ground_is_not_written(self, transformer):
        """The backstop: a pit too wide for a bridge (60 m, 3 m deep) that
        the joint median spans leaves pieces in the air. They are dropped
        and counted as a gap, never written floating."""
        pit = _ground(lambda x, z: 40.0 - 3.0 * (np.abs(x - 1001.0) < 30.0))
        out = _plan(transformer, _straight(transformer), ground=pit)
        flat = _plan(transformer, _straight(transformer))
        assert out["summary"]["pieces_off_ground"] > 0
        assert out["summary"]["gaps"]["off_ground"] == out["summary"]["pieces_off_ground"]
        assert len(out["entities"]) < len(flat["entities"])

    def test_a_dropped_piece_is_in_the_log_and_the_manifest(self, transformer):
        """Never silent: the count reaches the manifest's track block and a
        warning line in the job log."""
        from services.map_generator import rail_track_gap_log

        pit = _ground(lambda x, z: 40.0 - 3.0 * (np.abs(x - 1001.0) < 30.0))
        gen = _generator(transformer, _fc(_straight(transformer)))
        gen.elevation_array = pit._grid.astype(np.float32)
        gen.elevation_array[0, 0] = 0.0
        gen._generate_railways_layer()
        block = gen.rail_track_block()
        n = block["pieces_off_ground"]
        assert n > 0 and block["gaps"]["off_ground"] == n
        assert f"{n} piece(s) dropped: more than 1 m off the ground" in rail_track_gap_log(block)
        # Control: flat ground drops nothing and logs nothing.
        assert rail_track_gap_log(_plan(transformer, _straight(transformer))["summary"]) == ""

    def test_the_deck_runs_straight_over_a_valley(self, transformer):
        valley = _ground(lambda x, z: 40.0 - 12.0 * np.clip(1.0 - np.abs(x - 930.0) / 25.0, 0.0, 1.0))
        west = _straight(transformer, x0=100.0, x1=900.0)
        bridge = _straight(transformer, x0=900.0, x1=960.0, bridge="yes")
        east = _straight(transformer, x0=960.0, x1=1900.0)
        out = _plan(transformer, west, bridge, east, ground=valley)
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        for start, end in _joints(spans):
            assert start[1] == pytest.approx(40.752, abs=0.05)
            assert end[1] == pytest.approx(40.752, abs=0.05)


# ---------------------------------------------------------------------------
# The bed under the track, and the buildings off it
# ---------------------------------------------------------------------------

class TestBed:
    def test_a_main_line_bed_is_wider_with_track(self, transformer):
        line = _straight(transformer)
        yard = _straight(transformer, z=1300.0, service="siding")
        plain = {f["properties"]["rail_kind"]: f["properties"]["rail_bed_width_m"]
                 for f in bed_features(_fc(line, yard))["features"]}
        wide = {f["properties"]["rail_kind"]: f["properties"]["rail_bed_width_m"]
                for f in bed_features(_fc(line, yard), track=True)["features"]}
        assert wide["line"] == RAIL_TRACK_BED_WIDTH_M > plain["line"]
        assert wide["yard"] == plain["yard"]

    def test_a_building_beside_the_narrow_bed_is_on_the_wide_one(self, transformer):
        line = _straight(transformer)
        def house():
            # A house (a point without its footprint) 5 m from the line: clear of the
            # top of the bed of step 1 (3.25 m), on the one track is laid on (6 m).
            return [{"center": list(transformer.local_to_wgs84(1000.0, 1000.0 + 5.0)),
                     "building_type": "house"}]

        kept = house()
        drop_buildings_on_bed(kept, _fc(line), transformer)
        dropped = house()
        drop_buildings_on_bed(dropped, _fc(line), transformer, track=True)
        assert len(kept) == 1 and len(dropped) == 0


# ---------------------------------------------------------------------------
# The layer, the dependency, the manifest and the guide
# ---------------------------------------------------------------------------

def _generator(transformer, features, track=True, crossings=()):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    ground = np.full((N, N), 40.0, dtype=np.float32)
    ground[0, 0] = 0.0  # the 16-bit file needs a range to hold the heights in
    gen = EnfusionProjectGenerator(
        map_name="T",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        },
        transformer=transformer, elevation_array=ground,
        rail_features=features, rail_track=track, rail_crossings=list(crossings),
    )
    return gen


class TestProjectGate:
    def test_track_makes_a_layer_and_the_dependency(self, transformer):
        gen = _generator(transformer, _fc(_straight(transformer)))
        layer = gen._generate_railways_layer()
        assert layer and layer.count("GenericEntity :") == gen.rail_piece_count > 0
        assert "{83A56A2E7E84243E}Prefabs/Structures/Infrastructure/Rail/New/railsN_25_new.et" in layer \
            or "{0A10C4684C6659B1}" in layer
        deps = gen.object_pack_dependencies()
        assert [d["addon_guid"] for d in deps] == [RER_ADDON_GUID]
        assert deps[0]["rail_pieces"] == gen.rail_piece_count
        assert f'"{RER_ADDON_GUID}"' in gen._generate_gproj()

    @pytest.mark.parametrize("case", ["no_rail", "track_off", "yard_only", "off_terrain"])
    def test_no_piece_no_layer_no_dependency(self, transformer, case):
        features = {
            "no_rail": None,
            "track_off": _fc(_straight(transformer)),
            "yard_only": _fc(_straight(transformer, service="siding")),
            "off_terrain": _fc(_straight(transformer, z=3000.0)),
        }[case]
        gen = _generator(transformer, features, track=case != "track_off")
        assert gen._generate_railways_layer() is None
        assert gen.rail_piece_count == 0
        assert gen.object_pack_dependencies() == []
        assert RER_ADDON_GUID not in gen._generate_gproj()

    def test_without_ground_no_track(self, transformer):
        gen = _generator(transformer, _fc(_straight(transformer)))
        gen.elevation_array = None
        assert gen._generate_railways_layer() is None
        assert gen.object_pack_dependencies() == []

    def test_the_layer_writes_pitch_yaw_roll(self, transformer):
        slope = 30.0 + 0.01 * (np.mgrid[0:N, 0:N][1] * CELL)
        gen = _generator(transformer, _fc(_straight(transformer)))
        gen.elevation_array = slope.astype(np.float32)
        gen.elevation_array[0, 0] = 0.0
        layer = gen._generate_railways_layer()
        first = gen.rail_track_result["entities"][0]
        assert f" angles {first['pitch']:.3f} {first['yaw']:.3f} 0" in layer
        assert first["pitch"] > 0
        # #111 / #198: every prefab is its own {GUID}path, never the addon's.
        assert "58D0FB3206B6F859" not in layer
        piece = RAIL_PIECES[first["key"]]
        assert f"{{{piece.guid}}}{piece.path}" in layer


class TestManifestAndGuide:
    def test_track_block_and_required_addon_match_the_schema(self, transformer):
        from services.import_manifest import build_import_manifest
        from services.railways import summary
        from tests.test_import_manifest import SCHEMA_PATH, _metadata, _validate

        line = _straight(transformer)
        gen = _generator(transformer, _fc(line))
        gen._generate_railways_layer()
        metadata = _metadata()
        metadata["railways"] = summary(_fc(line), transformer, crossings=[], bed=None, buildings_dropped=0)
        metadata["railways"]["track"] = gen.rail_track_block()
        metadata["railways"]["option"] = "rer_track"
        metadata["object_pack"] = {"selected": None, "reason": "off",
                                   "dependencies": gen.object_pack_dependencies()}
        manifest = build_import_manifest("TestMap", metadata)
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert not _validate(manifest, schema)
        assert RER_ADDON_GUID in manifest["project"]["depends_on"]
        assert manifest["project"]["required_addons"][0]["rail_pieces"] == gen.rail_piece_count
        chain = manifest["railways"]["track"]["chain"]
        assert len(chain) == gen.rail_piece_count and chain[0]["piece"] in RAIL_PIECES

    def test_the_guide_names_the_mod_first(self, transformer):
        from services.setup_guide_generator import SetupGuideGenerator

        gen = _generator(transformer, _fc(_straight(transformer)))
        gen._generate_railways_layer()
        guide = SetupGuideGenerator("T", {
            "object_pack": {"dependencies": gen.object_pack_dependencies()},
            "railways": {"detected": True, "ways": 1, "km": 1.8, "bed": {"km": 1.8},
                         "track": gen.rail_track_block()},
        })
        banner = guide._required_addons_banner()
        assert "Rail Enfusion Redux" in banner and RER_ADDON_GUID in banner
        assert "railway track piece(s) in this map use it" in banner
        assert "rail_track" in banner and "Regional buildings" not in banner
        section = guide._railways_section()
        assert "Rail Enfusion Redux track on the main lines" in section
        assert "Railway Generator is not used" in section.replace(chr(10), " ")

    def test_track_off_or_none_laid_is_said(self, transformer):
        from services.setup_guide_generator import SetupGuideGenerator

        base = {"detected": True, "ways": 1, "km": 1.8, "bed": {"km": 1.8}}
        off = SetupGuideGenerator("T", {"railways": dict(base, track={"enabled": False, "pieces": 0})})
        assert "switched off" in off._railways_section()
        none = SetupGuideGenerator("T", {"railways": dict(base, track={"enabled": True, "pieces": 0})})
        assert "does not depend on the mod" in none._railways_section().replace(chr(10), " ")
        assert none._required_addons_banner() == ""


# ---------------------------------------------------------------------------
# The sidebar's "Railway track" switch: read by the server (#324's lesson)
# ---------------------------------------------------------------------------

class TestTheSwitch:
    @pytest.mark.parametrize("options, expected", [
        ({}, True),
        (None, True),
        ({"features": {}}, True),
        ({"features": {"rail_track": True}}, True),
        ({"features": {"rail_track": False}}, False),
        ({"rail_track": False}, True),     # not where the client sends it
    ])
    def test_missing_counts_as_on(self, options, expected):
        from services.map_generator import rail_track_requested

        assert rail_track_requested(options) is expected

    def test_the_client_sends_it_and_the_job_keeps_it(self):
        from services.map_generator import MapGenerationJob

        app = (Path(__file__).parent.parent / "static" / "js" / "app.js").read_text(encoding="utf-8")
        assert "rail_track: document.getElementById('opt-rail-track').checked" in app
        page = (Path(__file__).parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        assert 'id="opt-rail-track" checked' in page
        job = MapGenerationJob("j", [[0, 0]], {"features": {"rail_track": False}}, "s")
        assert job.options["features"]["rail_track"] is False

    def test_the_pipeline_passes_it_everywhere(self):
        """Both heightmap calls (national DEM and its fallback), the building
        drop, and the project generator."""
        import inspect

        from services import map_generator

        src = inspect.getsource(map_generator)
        assert src.count("rail_track=rail_track,") == 3
        assert "rail_track_requested(job.options) and road_flatten_requested(job.options)" in src

    @pytest.mark.parametrize("on", [True, False])
    def test_both_states_reach_the_bed_and_the_project(self, transformer, on):
        """On: the main line's bed is the wide one and pieces are written,
        with the dependency. Off: the bed of step 1, no layer, no mod."""
        from services.map_generator import _rail_bed_features, rail_track_requested

        line = _straight(transformer)
        track = rail_track_requested({"features": {"rail_track": on}})
        widths = {f["properties"]["rail_bed_width_m"]
                  for f in _rail_bed_features({"railways": _fc(line)}, track)["features"]}
        gen = _generator(transformer, _fc(line), track=track)
        layer = gen._generate_railways_layer()
        if on:
            assert widths == {RAIL_TRACK_BED_WIDTH_M}
            assert layer and RER_ADDON_GUID in gen._generate_gproj()
        else:
            assert widths == {4.5}
            assert layer is None and RER_ADDON_GUID not in gen._generate_gproj()


# ---------------------------------------------------------------------------
# Phase 3 (#357): tunnel portals and catenary
# ---------------------------------------------------------------------------

def _tunnel_line(transformer, a=900.0, b=1100.0, **tags):
    return (_straight(transformer, x0=100.0, x1=a, **tags),
            _straight(transformer, x0=a, x1=b, tunnel="yes", **tags),
            _straight(transformer, x0=b, x1=1900.0, **tags))


class TestPortals:
    def test_a_portal_at_each_end_facing_into_the_tunnel(self, transformer):
        out = _plan(transformer, *_tunnel_line(transformer))
        portals = sorted(out["portals"], key=lambda p: p["coords"][0])
        assert len(portals) == 2 and out["summary"]["portals"]["placed"] == 2
        west, east = portals
        # Into the tunnel: the west one faces east (+x, bearing 90), the east one west.
        assert abs(west["yaw"] - 90.0) < 3.0 and abs(east["yaw"] - 270.0) < 3.0
        # At the mouth itself (#680: the track runs on through), on the
        # track, at the bed.
        assert abs(west["coords"][0] - 900.0) < 1.0 and abs(east["coords"][0] - 1100.0) < 1.0
        for p in portals:
            assert abs(p["coords"][2] - 1000.0) < RAIL_CHAIN_MAX_ERROR_M
            assert abs(p["coords"][1] - 40.0) < 0.05 and p["ground"] == pytest.approx(40.0, abs=0.01)
        assert out["summary"]["portals"]["on_line"] == 0

    def test_a_curved_tunnel_is_bored_straight_mouth_to_mouth(self, transformer):
        """Owner 2026-12-20 (#680): the track runs straight through the hill
        between the two openings, and each portal faces along that line."""
        hill = _ground(lambda x, z: 40.0 + np.clip(60.0 - np.abs(x - 1000.0) * 0.6, 0.0, None))
        west = _straight(transformer, x0=100.0, x1=900.0)
        # The OSM tunnel bows 60 m north between its mouths (900,1000) and (1100,1000).
        bow = _rail(transformer, [(900.0 + 10.0 * k, 1000.0 + 60.0 * math.sin(math.pi * k / 20.0))
                                  for k in range(21)], tunnel="yes")
        east = _straight(transformer, x0=1100.0, x1=1900.0)
        lines = rt.track_lines(_fc(west, bow, east), transformer)
        rt.chain_line_bored(lines[0])
        (t0, t1), = lines[0].tunnels
        assert lines[0].straight and lines[0].curved_tunnels == 0
        assert t1 - t0 == pytest.approx(200.0, abs=3.0)        # the chord, not the 239 m bow
        out = _plan(transformer, west, bow, east, ground=hill)
        inside = [e for e in out["entities"] if e.get("tunnel") and 930.0 < e["coords"][0] < 1070.0]
        assert inside
        for e in inside:
            assert abs(e["start3"][2] - 1000.0) < RAIL_CHAIN_MAX_ERROR_M
            assert abs(e["end3"][2] - 1000.0) < RAIL_CHAIN_MAX_ERROR_M
        portals = sorted(out["portals"], key=lambda p: p["coords"][0])
        assert len(portals) == 2
        assert abs(portals[0]["yaw"] - 90.0) < 0.5 and abs(portals[1]["yaw"] - 270.0) < 0.5
        assert "tunnel" not in out["summary"]["gaps"] and len(rt._line_runs(out["entities"], 0)) == 1

    def test_straightening_moves_every_station_past_the_tunnel(self):
        """A station keeps its place on the ground: past the tunnel it moves
        back by what the chord saves over the bow."""
        tl = rt.TrackLine(line=rt._Line([(0.0, 0.0), (100.0, 0.0), (150.0, 50.0), (200.0, 0.0), (400.0, 0.0)]))
        bow = 2 * math.hypot(50.0, 50.0)
        shift = bow - 100.0
        tl.tunnels = [(100.0, 100.0 + bow)]
        tl.bridges = [(300.0, 350.0)]                 # x 258.6 .. 308.6 on the ground
        tl.crossings = [50.0, 380.0]
        tl.electrified = [(0.0, tl.line.length)]
        rt._straighten_tunnels(tl)
        assert tl.line.length == pytest.approx(400.0)
        assert tl.tunnels[0] == pytest.approx((100.0, 200.0))
        assert tl.bridges[0] == pytest.approx((300.0 - shift, 350.0 - shift))
        assert tl.line.at(tl.bridges[0][0]) == pytest.approx((300.0 - shift, 0.0))
        assert tl.crossings == pytest.approx([50.0, 380.0 - shift])
        assert tl.electrified[0] == pytest.approx((0.0, 400.0))

    def test_the_portal_stands_on_the_track_not_on_the_osm_line(self, transformer):
        """The mouth's point is read off the laid piece (its arc), so it
        lies on the rail centre line wherever the chain runs."""
        from shapely.geometry import LineString, Point

        out = _plan(transformer, *_tunnel_line(transformer))
        assert len(out["portals"]) == 2
        for p in out["portals"]:
            pt = (p["coords"][0], p["coords"][2])
            dist = min(LineString(rt._centre(run)).distance(Point(*pt))
                       for run in rt._line_runs(out["entities"], 0))
            assert dist < 0.05

    def test_a_tunnel_of_several_ways_is_one_tunnel(self, transformer):
        west, _, east = _tunnel_line(transformer)
        t1 = _straight(transformer, x0=900.0, x1=1000.0, tunnel="yes")
        t2 = _straight(transformer, x0=1000.0, x1=1100.0, tunnel="yes")
        out = _plan(transformer, west, t1, t2, east)
        assert out["summary"]["tunnels"] == 1 and len(out["portals"]) == 2

    def test_a_tunnel_that_leaves_the_terrain_gets_one_portal(self, transformer):
        inside = _straight(transformer, x0=100.0, x1=1800.0)
        tunnel = _straight(transformer, x0=1800.0, x1=2300.0, tunnel="yes")
        out = _plan(transformer, inside, tunnel)
        assert len(out["portals"]) == 1 and abs(out["portals"][0]["yaw"] - 90.0) < 3.0

    def test_no_tunnel_no_portal(self, transformer):
        out = _plan(transformer, _straight(transformer))
        assert out["portals"] == [] and out["summary"]["portals"]["tunnel_ends"] == 0




class TestTunnelMouths:
    """#708, Workbench on Bergensbanen (2026-12-20): of eight portals, two
    stood across the track (the bore's corner is rounded across the mouth),
    three 1.7-3.2 m deep in the hill face, and two had no track in front
    (the piece at the mouth dropped as too steep, or the approach as off
    the ground)."""

    def test_the_portal_faces_the_track_where_the_line_bends_at_the_mouth(self, transformer):
        hill = _ground(lambda x, z: 40.0 + np.clip(60.0 - np.abs(x - 1000.0) * 0.6, 0.0, None))
        c, s = math.cos(math.radians(20.0)), math.sin(math.radians(20.0))
        # The line comes in 20 degrees off the bore and bends at the mouth.
        west = _rail(transformer, [(900.0 - 20.0 * k * c, 1000.0 + 20.0 * k * s) for k in range(40, -1, -1)])
        out = _plan(transformer, west, *_tunnel_line(transformer)[1:], ground=hill)
        from shapely.geometry import LineString, Point

        centre = [LineString(rt._centre(run)) for run in rt._line_runs(out["entities"], 0)]
        assert len(out["portals"]) == 2
        for p in out["portals"]:
            h = math.radians(p["yaw"])
            for t in (0.0, rt._PORTAL_AIM_M, rt._PORTAL_STUB_M):
                q = Point(p["coords"][0] + math.sin(h) * t, p["coords"][2] + math.cos(h) * t)
                # Before: 1.4 m off the portal's axis half way in, 2 m at its end.
                assert min(c_.distance(q) for c_ in centre) < 1.0

    def test_the_portal_stands_at_the_hill_face_not_in_it(self, transformer):
        # A steep face 6 m out of each OSM mouth: 12 m of ground over the
        # rail at the mouth itself.
        hill = _ground(lambda x, z: 40.0 + np.clip((106.0 - np.abs(x - 1000.0)) * 2.0, 0.0, 60.0))
        out = _plan(transformer, *_tunnel_line(transformer), ground=hill)
        portals = sorted(out["portals"], key=lambda p: p["coords"][0])
        assert len(portals) == 2 and out["summary"]["portals"]["on_line"] == 0
        for p in portals:
            assert p["ground"] - p["coords"][1] <= rt._PORTAL_FACE_M + 0.05
        assert 900.0 - rt._PORTAL_SLIDE_M <= portals[0]["coords"][0] < 900.0
        assert 1100.0 < portals[1]["coords"][0] <= 1100.0 + rt._PORTAL_SLIDE_M

    def test_a_steep_grade_through_a_short_tunnel_is_eased_at_its_ends(self, transformer):
        # The ground at the two mouths of an 80 m tunnel 7 m apart: the
        # straight grade between the joints either side is over 3 degrees.
        hill = _ground(lambda x, z: np.where(x < 1000.0, 47.0, 40.0)
                     + np.clip(60.0 - np.abs(x - 1000.0) * 1.5, 0.0, None))
        out = _plan(transformer, *_tunnel_line(transformer, a=960.0, b=1040.0), ground=hill)
        s = out["summary"]
        # Before: every piece in the tunnel left out as too steep.
        assert s["pieces_too_steep"] == 0 and s["pieces_off_ground"] == 0
        inside = [e for e in out["entities"] if e.get("tunnel")]
        assert inside and all(abs(e["pitch"]) <= rt._TUNNEL_GRADE_DEG + 0.05 for e in inside)
        assert len(rt._line_runs(out["entities"], 0)) == 1
        assert s["portals"]["on_line"] == 0 and len(out["portals"]) == 2


def _wire_points(w):
    x, y, z = w["coords"]
    return [((x + a[0], y + a[1], z + a[2]), (x + b[0], y + b[1], z + b[2])) for a, b in w["cables"]]


class TestCatenary:
    def test_masts_beside_and_wires_over_the_track(self, transformer):
        out = _plan(transformer, _straight(transformer, electrified="contact_line"))
        masts, wires = out["masts"], out["wires"]
        assert len(masts) >= 25 and len(wires) == len(masts) - 1
        for m in masts:
            assert abs(abs(m["coords"][2] - 1000.0) - 2.95) < 0.05     # beside the track
        xs = sorted(m["coords"][0] for m in masts)
        assert max(b - a for a, b in zip(xs, xs[1:])) <= 60.0 + 1e-6
        rail_top = 40.0 + RAIL_PIECES["straight_25"].start[1]
        for w in wires:
            (a_up, b_up), (a_lo, b_lo) = _wire_points(w)
            for p in (a_up, b_up, a_lo, b_lo):
                assert abs(p[2] - 1000.0) < 0.05                     # over the centre
            assert a_lo[1] - rail_top == pytest.approx(5.91 - 0.752, abs=0.05)
            assert a_up[1] - a_lo[1] == pytest.approx(1.71, abs=0.01)

    def test_no_contact_line_no_catenary(self, transformer):
        out = _plan(transformer, _straight(transformer))
        assert out["masts"] == [] and out["wires"] == []
        out = _plan(transformer, _straight(transformer, electrified="no"))
        assert out["masts"] == []

    def test_on_a_curve_the_wire_follows_the_track(self, transformer):
        centre, radius = (1000.0, 600.0), 400.0
        out = _plan(transformer, _arc(transformer, radius=radius, centre=centre, electrified="contact_line"))
        assert out["wires"]
        for w in out["wires"]:
            (a, b), _ = _wire_points(w)
            mid = ((a[0] + b[0]) / 2, (a[2] + b[2]) / 2)
            # The track lies up to 1.5 m off the OSM arc, the wire 0.4 m off the track.
            assert abs(math.dist(mid, centre) - radius) < 1.5 + 0.4 + 0.1
            assert math.dist((a[0], a[2]), (b[0], b[2])) <= 60.0 + 1e-6

    def test_masts_on_the_deck_and_none_beside_the_plates(self, transformer):
        """SE_60N_13E (v1.30.0) hung one 240 m wire over a run of six bridge
        spans and a 75 m one over a crossing: no mast stood inside either.
        Now a mast stands on the deck at every span joint, and in the middle
        of each crossing ramp (#357)."""
        west = _straight(transformer, x0=100.0, x1=700.0, electrified="contact_line")
        bridge = _straight(transformer, x0=700.0, x1=900.0, bridge="yes", electrified="contact_line")
        east = _straight(transformer, x0=900.0, x1=1900.0, electrified="contact_line")
        crossing = list(transformer.local_to_wgs84(1503.0, 1000.0))
        valley = _ground(lambda x, z: np.where((x > 690.0) & (x < 910.0), 20.0, 40.0))
        out = _plan(transformer, west, bridge, east, crossings=[crossing], ground=valley)
        spans = [e for e in out["entities"] if e["anchor"] == "bridge"]
        assert len(spans) >= 5
        lo = min(min(e["start3"][0], e["end3"][0]) for e in spans)
        hi = max(max(e["start3"][0], e["end3"][0]) for e in spans)
        on_deck = [m for m in out["masts"] if lo + 0.5 < m["coords"][0] < hi - 0.5]
        assert len(on_deck) >= len(spans) - 1
        for m in on_deck:
            # On the deck, 20 m over the valley floor: not down in it.
            assert m["coords"][1] - m["ground"] > 15.0
            rail = next(e for e in spans if abs(e["start3"][0] - m["coords"][0]) < 0.5)
            assert m["coords"][1] == pytest.approx(rail["start3"][1] - RAIL_MAST_DECK_BELOW_RAIL_M, abs=0.01)
        plate = next(e for e in out["entities"] if e["key"] == "crossing_25")
        p0, p1 = sorted((plate["start3"][0], plate["end3"][0]))
        for m in out["masts"]:
            assert not p0 - 0.5 < m["coords"][0] < p1 + 0.5
        assert out["summary"]["catenary"]["longest_span_m"] <= 60.0 + 1e-6

    def test_no_mast_or_wire_through_a_tunnel(self, transformer):
        """#680: the track runs through, the catenary stops at the portals."""
        out = _plan(transformer, *_tunnel_line(transformer, electrified="contact_line"))
        xs = [m["coords"][0] for m in out["masts"]]
        assert any(x < 900.0 for x in xs) and any(x > 1100.0 for x in xs)
        assert not any(900.0 < x < 1100.0 for x in xs)
        for w in out["wires"]:
            for a, b in _wire_points(w):
                lo, hi = sorted((a[0], b[0]))
                assert hi <= 900.0 + 1.0 or lo >= 1100.0 - 1.0

    def test_only_the_electrified_part_is_wired(self, transformer):
        wired = _straight(transformer, x0=100.0, x1=1000.0, electrified="contact_line")
        bare = _straight(transformer, x0=1000.0, x1=1900.0)
        out = _plan(transformer, wired, bare)
        assert out["masts"] and max(m["coords"][0] for m in out["masts"]) <= 1000.0 + 41.0


class TestPhase3Layer:
    def test_portals_masts_and_wires_are_written_and_need_the_mod(self, transformer):
        gen = _generator(transformer, _fc(*_tunnel_line(transformer, electrified="contact_line")))
        layer = gen._generate_railways_layer()
        res = gen.rail_track_result
        assert res["portals"] and res["masts"] and res["wires"]
        assert layer.count('SCR_DestructibleBuildingEntity : "{25C8430C9EFB0CA9}Prefabs/Structures/Infrastructure/'
                           'Rail/Other/RailwayTunnelPortal/RailwayTunnelPortal.et"') == len(res["portals"])
        assert layer.count('SCR_PowerPole : "{173EC5AC86761994}Prefabs/Structures/Infrastructure/Rail/Other/'
                           'Catenary/Catenary_01_SingleNew.et"') == len(res["masts"])
        # Wires are instances of the base-game Powerline.et prefab, like every
        # vanilla wire, never a bare entity (#365).
        assert layer.count('PowerlineEntity : "{613763D114E7CD1C}Prefabs/WEGenerators/Powerline/'
                           'Powerline.et" {') == len(res["wires"])
        assert "PowerlineEntity {" not in layer
        assert layer.count("{E04805CCCB109E42}Assets/Structures/Infrastructure/Power/Powerlines/data/"
                           "Catenary_01_wire.emat") == len(res["wires"])
        # Portals and masts carry RELATIVE_Y: written at their height above the ground.
        p = res["portals"][0]
        assert f" coords {p['coords'][0]:.3f} {p['coords'][1] - p['ground']:.3f} {p['coords'][2]:.3f}" in layer
        assert f" angleY {p['yaw']:.3f}" in layer
        assert gen.rer_entity_count == (len(res["entities"]) + len(res["portals"])
                                        + len(res["masts"]) + len(res["wires"]))
        assert gen.object_pack_dependencies()[0]["rail_objects"] == gen.rer_entity_count

    def test_the_switch_off_writes_none_of_it(self, transformer):
        gen = _generator(transformer, _fc(*_tunnel_line(transformer, electrified="contact_line")), track=False)
        assert gen._generate_railways_layer() is None
        assert gen.rer_entity_count == 0 and gen.object_pack_dependencies() == []
        assert RER_ADDON_GUID not in gen._generate_gproj()

    def test_the_manifest_logs_and_guide_report_them(self, transformer):
        """Populated input first: a tunnel on an electrified line puts
        portals, masts and wires in the manifest's track block (valid
        against the schema), the success log line and the setup guide."""
        import importlib.util
        import json
        from pathlib import Path

        from services.map_generator import rail_phase3_log, rail_track_gap_log
        from services.setup_guide_generator import SetupGuideGenerator

        gen = _generator(transformer, _fc(*_tunnel_line(transformer, electrified="contact_line")))
        gen._generate_railways_layer()
        block = gen.rail_track_block()
        res = gen.rail_track_result
        assert block["portals"]["placed"] == len(res["portals"]) > 0
        assert block["catenary"]["masts"] == len(res["masts"]) > 0
        assert block["catenary"]["wire_spans"] == len(res["wires"]) > 0
        assert block["rer_objects"] == gen.rer_entity_count

        here = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location("_manifest_tests", here / "test_import_manifest.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        schema = json.loads(mod.SCHEMA_PATH.read_text(encoding="utf-8"))
        track_schema = schema["properties"]["railways"]["properties"]["track"]
        assert mod._validate(block, track_schema, root=schema) == []

        line = rail_phase3_log(block)
        assert f"{block['portals']['placed']} tunnel portal(s)" in line
        assert f"{block['catenary']['masts']} catenary mast(s)" in line
        assert "without a portal" not in rail_track_gap_log(block)
        note = " ".join(SetupGuideGenerator._rail_track_note(None, block).split())
        assert "tunnel portal(s) stand at the mouths" in note and "runs on through" in note and "overhead catenary" in note

        # Control: a plain line logs none of it.
        plain = _generator(transformer, _fc(_straight(transformer)))
        plain._generate_railways_layer()
        pblock = plain.rail_track_block()
        assert rail_phase3_log(pblock) == ""
        assert pblock["portals"]["placed"] == 0 and pblock["catenary"]["masts"] == 0


    def test_no_track_means_no_portal_and_no_dependency(self, transformer):
        """A tunnel on a line where no piece can be laid (all steeper than
        3°): a portal alone must not make the project depend on the mod
        while the log and guide say it does not."""
        from services.setup_guide_generator import SetupGuideGenerator

        steep = _ground(lambda x, z: 0.1 * x)
        gen = _generator(transformer, _fc(*_tunnel_line(transformer)))
        gen.elevation_array = steep._grid.astype(np.float32)
        gen.elevation_array[0, 0] = 0.0
        assert gen._generate_railways_layer() is None
        block = gen.rail_track_block()
        assert block["pieces"] == 0 and block["rer_objects"] == 0
        assert block["portals"]["tunnel_ends"] == 2 and block["portals"]["no_track"] == 2
        assert block["portals"]["placed"] == 0
        assert gen.object_pack_dependencies() == [] and RER_ADDON_GUID not in gen._generate_gproj()
        assert "does not depend on" in " ".join(SetupGuideGenerator._rail_track_note(None, block).split())


class TestDisusedRuins:
    """#357, the owner's choice: disused lines get ruined base-game track,
    laid whether or not the Rail Enfusion Redux track is on."""

    def test_the_default_is_ruin(self):
        from config import rail_track as cfg

        assert cfg.RAIL_DISUSED_TRACK == "ruin"

    @pytest.mark.parametrize("track", [True, False])
    def test_ruins_are_laid_with_the_switch_on_or_off(self, transformer, track):
        from services.setup_guide_generator import SetupGuideGenerator

        disused = _straight(transformer, z=600.0, railway="disused")
        gen = _generator(transformer, _fc(disused), track=track)
        layer = gen._generate_railways_layer()
        assert len(gen.rail_ruins) > 50
        assert layer.count('StaticModelEntity : "{BAE2D44D39BA8DF9}') == len(gen.rail_ruins)
        # Base game: no RER object, so no dependency either way.
        assert gen.rer_entity_count == 0 and gen.object_pack_dependencies() == []
        assert RER_ADDON_GUID not in gen._generate_gproj()
        note = " ".join(SetupGuideGenerator._rail_track_note(None, gen.rail_track_block(), len(gen.rail_ruins)).split())
        assert "disused and abandoned lines keep the bed only" not in note

    def test_the_switch_off_still_lays_ruins_beside_a_main_line(self, transformer):
        gen = _generator(transformer, _fc(*_tunnel_line(transformer, electrified="contact_line"),
                                          _straight(transformer, z=600.0, railway="disused")), track=False)
        layer = gen._generate_railways_layer()
        assert gen.rail_ruins and "RailwayTrackRuin_01_20m" in layer
        assert "SCR_PowerPole" not in layer and "RailwayTunnelPortal" not in layer
        assert "GenericEntity :" not in layer
        assert gen.object_pack_dependencies() == []

    def test_a_choice_other_than_ruin_lays_none(self, transformer, monkeypatch):
        from config import rail_track as cfg

        monkeypatch.setattr(cfg, "RAIL_DISUSED_TRACK", "bed")
        gen = _generator(transformer, _fc(_straight(transformer, z=600.0, railway="disused")), track=False)
        assert gen._generate_railways_layer() is None and gen.rail_ruins == []


class TestBeam:
    def test_a_dead_end_is_a_gap_and_the_track_carries_on(self, transformer):
        """A right-angle corner no piece can turn: the beam dies there with
        no anchor ahead. Until #357 the rest of the line was dropped without
        a gap; now the corner is an off_line gap and the second leg is laid."""
        pts = [(float(x), 1000.0) for x in np.arange(100.0, 1001.0, 20.0)]
        pts += [(1000.0, float(z)) for z in np.arange(980.0, 199.0, -20.0)]
        out = _plan(transformer, _rail(transformer, pts))
        xs = [e["coords"][0] for e in out["entities"]]
        zs = [e["coords"][2] for e in out["entities"]]
        assert max(xs) > 900.0                       # the first leg
        assert min(zs) < 400.0                       # the second leg, past the corner
        assert out["summary"]["gaps"].get("off_line", 0) >= 1
        assert out["summary"]["track_km"] > 1.3

    @pytest.mark.parametrize("x", [1403.0, 1603.0, 1803.0])
    def test_a_crossing_far_down_the_line_is_laid(self, transformer, x):
        """v1.29.0 missed every crossing more than ~1.3 km from the chain's
        start on a straight line: the beam held copies of one state (the
        same pieces in another order) and none reached the plates' window."""
        crossing = list(transformer.local_to_wgs84(x, 1000.0))
        out = _plan(transformer, _straight(transformer), crossings=[crossing])
        assert out["summary"]["level_crossings"] == {"on_main_lines": 1, "laid": 1, "without_plate": 0, "plates": 1}
        assert "crossing_missed" not in out["summary"]["gaps"]


# ---------------------------------------------------------------------------
# The owner's SE_60N_13E map (v1.30.0): a missed bridge, a crossing 12 m off
# ---------------------------------------------------------------------------

def _fixture_line(name):
    data = json.loads((Path(__file__).parent / "fixtures" / name).read_text())
    tl = rt.TrackLine(line=rt._Line(data["coords"]))
    tl.bridges = [tuple(b) for b in data["bridges"]]
    tl.tunnels = [tuple(b) for b in data.get("tunnels", [])]
    tl.crossings = list(data["crossings"])
    tl.electrified = [tuple(e) for e in data["electrified"]]
    return tl


def _se60_line():
    return _fixture_line("rail_se60_line.json")


class TestSE60:
    """Varmlandsbanan on SE_60N_13E. v1.30.0 laid the Arvikavagen crossing at
    a 7 degree wrong heading (4.8 / 8.3 / 11.9 m off the line), could lay
    nothing after it, and dropped 487 m of track with the bridge over
    Inlandsvagen: the beam had filled with states that had driven past the
    crossing's window and could never lay it, and evicted those that had."""

    def test_the_bridge_and_the_track_before_it_are_laid(self):
        tl = _se60_line()
        track = rt.chain_line(tl)
        reasons = [r for _, _, r in track.gaps]
        assert "bridge_missed" not in reasons and "crossing_missed" not in reasons
        for s0, s1 in tl.bridges:
            spans = [p for p in track.pieces if p.anchor == "bridge" and p.s1 > s0 and p.s0 < s1]
            assert spans and min(p.s0 for p in spans) <= s0 and max(p.s1 for p in spans) >= s1
        assert sum(p.s1 - p.s0 for p in track.pieces) > 5200.0        # v1.30.0: 4800

    def test_the_crossing_is_on_the_line_and_carries_all_three_roads(self):
        """Arvikavagen with a cycleway either side: three nodes in 14 m, one
        plate. v1.30.0 kept only the first node as the anchor."""
        tl = _se60_line()
        track = rt.chain_line(tl)
        plates = [p for p in track.pieces if p.key == "crossing_25"]
        assert len(plates) == 1
        assert all(plates[0].s0 <= c <= plates[0].s1 for c in tl.crossings)
        for p in track.pieces:
            if p.anchor:
                assert p.error_m <= 2 * RAIL_CHAIN_MAX_ERROR_M


    def test_the_plate_does_not_hang_on_the_bridges_window(self, monkeypatch):
        """#785: with 9 m for the bridge the joints before the crossing fell
        otherwise, and the plate began 0.6 m past the first cycleway."""
        monkeypatch.setattr(rt, "_BRIDGE_WINDOW_M", 9.0)
        tl = _se60_line()
        plate, = [p for p in rt.chain_line(tl).pieces if p.key == "crossing_25"]
        assert all(plate.s0 <= c <= plate.s1 for c in tl.crossings)


@pytest.mark.parametrize("bend_m, at", [(0.0, 600.0), (0.0, 610.0), (2000.0, 605.0), (900.0, 615.0)])
def test_a_plate_covers_all_of_a_wide_crossing(bend_m, at):
    """#785: a road with a cycleway either side, 16 m between the outer two.
    The plate lay where the row of pieces before it happened to end, up to
    8 m off the middle, and the last cycleway met bare track. 900 m / 615 is
    the one that needs the beam to hold other stations before the crossing."""
    bend = 0.5 / bend_m if bend_m else 0.0
    tl = rt.TrackLine(line=rt._Line([[x, bend * x * x] for x in range(0, 1201, 10)]))
    tl.crossings = [at, at + 8.0, at + 16.0]
    track = rt.chain_line(tl)
    plate, = [p for p in track.pieces if p.key == "crossing_25"]
    assert plate.s0 < tl.crossings[0] and plate.s1 > tl.crossings[-1]


class TestCrossingGroups:
    def test_nodes_that_fit_on_one_plate_are_one_group(self):
        assert rt.crossing_groups([100.0, 106.6, 113.8]) == [[100.0, 106.6, 113.8]]
        assert rt.crossing_groups([100.0, 120.0]) == [[100.0], [120.0]]
        assert rt.crossing_groups([300.0, 100.0]) == [[100.0], [300.0]]

    def test_one_plate_for_a_road_and_its_cycleways(self, transformer):
        nodes = [1000.0, 1006.6, 1013.8]
        crossings = [list(transformer.local_to_wgs84(x, 1000.0)) for x in nodes]
        out = _plan(transformer, _straight(transformer), crossings=crossings)
        assert out["summary"]["level_crossings"] == {"on_main_lines": 3, "laid": 3, "without_plate": 0, "plates": 1}
        plate = next(e for e in out["entities"] if e["key"] == "crossing_25")
        piece = RAIL_PIECES["crossing_25"]
        xs = sorted(rt._local_to_world(piece, plate["yaw"], 0.0, plate["coords"], p)[0]
                    for p in (piece.start, piece.end))
        assert xs[0] <= nodes[0] and xs[1] >= nodes[-1]


class TestBentBridges:
    """The owner's choice for a bridge on a curve: the spans bend at their
    joints (the piers) and follow the line. v1.30.0 laid them straight, and
    Lillehammer had five spans up to 9.95 m off the line."""

    def _curve(self, transformer, radius, a_bridge):
        centre = (1000.0, 1000.0 + radius)
        def pts(a0, a1):
            return [(centre[0] + radius * math.sin(math.radians(a)), centre[1] - radius * math.cos(math.radians(a)))
                    for a in np.linspace(a0, a1, max(2, int(abs(a1 - a0) / 0.5) + 1))]
        span = min(math.degrees(900.0 / radius), 150.0)
        return (_rail(transformer, pts(-span, -a_bridge)),
                _rail(transformer, pts(-a_bridge, a_bridge), bridge="yes"),
                _rail(transformer, pts(a_bridge, span)))

    def test_a_bridge_on_a_curve_bends_and_stays_on_the_line(self, transformer):
        radius = 900.0
        half = math.degrees(100.0 / radius)                 # a 200 m bridge
        out = _plan(transformer, *self._curve(transformer, radius, half))
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert len(spans) >= 5
        assert max(e["error_m"] for e in spans) <= RAIL_CHAIN_MAX_ERROR_M
        kinks = [abs(e["kink_deg"]) for e in spans]
        assert max(kinks) <= RAIL_BRIDGE_MAX_JOINT_DEG + 1e-6 and sum(kinks) > 5.0
        bridges = out["summary"]["bridges"]
        assert bridges["max_joint_deg"] == pytest.approx(max(kinks), abs=0.01)
        assert bridges["max_error_m"] == pytest.approx(max(e["error_m"] for e in spans), abs=0.01)
        assert "bridge_missed" not in out["summary"]["gaps"]

    def test_a_curve_too_tight_for_the_spans_is_a_gap(self, transformer):
        """Fallback: 40 m spans on a 200 m radius need 11 degrees at each
        pier. The run is not laid rather than laid metres off the line."""
        radius = 200.0
        half = math.degrees(60.0 / radius)
        out = _plan(transformer, *self._curve(transformer, radius, half))
        assert not [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert out["summary"]["gaps"].get("bridge_missed", 0) >= 1
        for e in out["entities"]:
            assert e["error_m"] <= 2 * RAIL_CHAIN_MAX_ERROR_M


class TestDeadBeamBeforeAnAnchor:
    def test_a_dead_end_far_before_a_bridge_does_not_skip_to_it(self, transformer):
        """A corner no piece can turn, 600 m before a bridge. v1.30.0 called
        it a missed bridge and dropped everything up to the bridge's far end;
        it is a dead end, and the track carries on to the bridge."""
        pts = [(float(x), 1000.0) for x in np.arange(100.0, 1001.0, 20.0)]
        leg = [(1000.0, float(z)) for z in np.arange(980.0, 199.0, -20.0)]
        before = _rail(transformer, pts + [p for p in leg if p[1] >= 400.0])
        bridge = _rail(transformer, [(1000.0, 400.0), (1000.0, 340.0)], bridge="yes")
        after = _rail(transformer, [(1000.0, 340.0), (1000.0, 200.0)])
        out = _plan(transformer, before, bridge, after)
        spans = [e for e in out["entities"] if e["key"] == "bridge_40"]
        assert spans
        assert "bridge_missed" not in out["summary"]["gaps"]
        zs = [e["coords"][2] for e in out["entities"] if e["key"] != "bridge_40"]
        assert any(450.0 < z < 900.0 for z in zs)            # the leg before the bridge


class TestReferenceLines:
    """The two Norwegian reference lines (#355, #357), chained without the
    built ground (no underpasses). Lillehammer's Dovrebanen had five bridge
    spans up to 9.95 m off the line in v1.30.0, and without the beam keeping
    states for each anchor it still gets an off_line gap and a 1.8 m anchor."""

    @pytest.mark.parametrize("name, km", [("rail_lillehammer_line.json", 7.9),
                                          ("rail_raundalen_line.json", 3.85)])
    def test_no_gap_but_the_tunnels_and_every_anchor_on_the_line(self, name, km):
        tl = _fixture_line(name)
        track = rt.chain_line(tl)
        assert {r for _, _, r in track.gaps} <= {"tunnel"}
        # Bored straight through its tunnels where it can be (#680), the line
        # chains as well. Raundalen: all five tunnels, the first too, with a
        # bridge and a tight curve at its exit, since the bore bends inside
        # the mouth (#815).
        tl = _fixture_line(name)
        n_tunnels = len(tl.tunnels)
        straight = rt.chain_line_bored(tl)
        assert {r for _, _, r in straight.gaps} <= {"tunnel"}
        assert all(p.error_m <= RAIL_CHAIN_MAX_ERROR_M for p in straight.pieces)
        assert len(tl.straight) + tl.curved_tunnels == n_tunnels
        if name == "rail_raundalen_line.json":
            assert len(tl.straight) == 5 and tl.curved_tunnels == 0
        assert sum(p.s1 - p.s0 for p in track.pieces) / 1000.0 > km
        for p in track.pieces:
            assert p.error_m <= RAIL_CHAIN_MAX_ERROR_M
            assert abs(p.kink_deg) <= RAIL_BRIDGE_MAX_JOINT_DEG + 1e-6
        assert sum(p.key == "bridge_40" for p in track.pieces) >= (14 if "lille" in name else 2)

    def test_the_beam_arrives_at_a_bridge_turned_along_it(self):
        """A pier kink costs the beam like error, so it lays the track up to
        a bridge already turned along it: on Lillehammer's 14 spans the mean
        kink is 0.63 degrees (1.22 when kinks cost nothing)."""
        track = rt.chain_line(_fixture_line("rail_lillehammer_line.json"))
        kinks = [abs(p.kink_deg) for p in track.pieces if p.anchor == "bridge"]
        assert len(kinks) >= 14 and sum(kinks) / len(kinks) < 0.9
