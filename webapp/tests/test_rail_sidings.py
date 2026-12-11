"""
Turnouts and sidings (#360). OWNER DECISION 2026-12-11, "Approximate
sidings": Rail Enfusion Redux's 20 degree turnout goes on the main line where
the OSM branch leaves it, the siding is brought back parallel at the nearest
legal spacing and then follows its OSM line as closely as the pieces allow;
each siding's lateral offset from its OSM line is reported.

Populated fixtures first: a main line with a yard branch that leaves at
~5 degrees and runs 4.5 m beside it, as OSM yards do (PR #359's survey).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from config.rail_track import (
    RAIL_PIECES,
    RAIL_SIDING_MAX_OFFSET_M,
    RAIL_TRACK_MIN_SPACING_M,
    RAIL_TURNOUT_DIVERGE,
    RER_ADDON_GUID,
)
from services import rail_track as rt
from tests.test_rail_track import (
    SIZE,
    _fc,
    _flat,
    _generator,
    _plan,
    _rail,
    _straight,
    transformer,  # noqa: F401 - the module fixture
)

MAIN_Z = 1000.0


def _branch(transformer, x0=600.0, side=1.0, length=500.0, gap=4.5, direction=1.0, **tags):
    """A yard track leaving the main line at x0 at ~5 degrees, then ``gap``
    beside it. ``side`` +1 north (left of an eastbound chain), -1 south;
    ``direction`` -1 leaves westwards (against the chain)."""
    lead = gap / math.tan(math.radians(5.0))
    pts = [(x0, MAIN_Z)]
    for t in np.linspace(0.0, 1.0, 12)[1:]:
        pts.append((x0 + direction * lead * t, MAIN_Z + side * gap * t * t * (3 - 2 * t)))
    for x in np.arange(lead + 20.0, length, 20.0):
        pts.append((x0 + direction * x, MAIN_Z + side * gap))
    tags.setdefault("service", "siding")
    return _rail(transformer, [(float(x), float(z)) for x, z in pts], **tags)


def _sidings(out):
    return [e for e in out["entities"] if "siding" in e]


def _turnouts(out):
    return [e for e in out["entities"] if e["key"].startswith("turnout_")]


class TestASidingIsLaid:
    def test_a_yard_branch_gets_a_turnout_and_a_siding(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer))
        # Presence first.
        turnouts, siding = _turnouts(out), _sidings(out)
        assert len(turnouts) == 1
        assert len(siding) >= 5
        s = out["summary"]["sidings"]
        assert s["branches"] == 1 and s["laid"] == 1 and s["turnouts"] == 1
        assert s["not_laid"] == {}
        # North of an eastbound chain is its left: the left-hand turnout.
        t = turnouts[0]
        assert t["key"] == "turnout_L"
        assert t["guid"] == RAIL_PIECES["turnout_L"].guid
        assert abs((t["yaw"] - 90.0 + 180.0) % 360.0 - 180.0) < 3.0
        # The siding is on the north side and runs most of the branch.
        assert all(e["coords"][2] > MAIN_Z for e in siding)
        rec = s["records"][0]
        assert rec["laid_m"] >= 0.8 * rec["osm_length_m"]
        # A stub beside the main line is no passing loop.
        assert rec["far_end_open"] is False and s["far_ends_open"] == 0

    def test_a_passing_loop_is_reported_open_at_its_far_end(self, transformer):
        loop = _branch(transformer, x0=600.0, length=500.0)
        pts = _local(transformer, loop)
        pts.append((pts[-1][0] + 60.0, MAIN_Z))      # back onto the main line
        out = _plan(transformer, _straight(transformer), _rail(transformer, pts, service="siding"))
        s = out["summary"]["sidings"]
        assert s["laid"] == 1 and s["far_ends_open"] == 1 and s["records"][0]["far_end_open"] is True

    def test_the_turnout_stands_where_the_branch_leaves(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer, x0=600.0))
        rec = out["summary"]["sidings"]["records"][0]
        assert rec["switch_slide_m"] <= 25.0
        assert abs(rec["x"] - 600.0) <= 25.0 and abs(rec["z"] - MAIN_Z) < 1.6

    def test_the_siding_starts_on_the_diverging_leg(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer))
        t = _turnouts(out)[0]
        div = RAIL_TURNOUT_DIVERGE["L"]
        end = rt._local_to_world(div, t["yaw"], t["pitch"], t["coords"], div.end)
        first = _sidings(out)[0]
        assert math.dist(end, first["start3"]) < 0.05
        # And it carries on from that heading.
        assert abs(((first["heading0"] - (t["yaw"] + div.end_rot)) + 180.0) % 360.0 - 180.0) < 0.01

    def test_the_main_line_keeps_its_ends_and_length(self, transformer):
        plain = _plan(transformer, _straight(transformer))
        out = _plan(transformer, _straight(transformer), _branch(transformer))
        a = [e for e in plain["entities"] if e["line"] == 0]
        b = [e for e in out["entities"] if e["line"] == 0]
        assert math.dist(a[0]["start3"], b[0]["start3"]) < 1e-6
        assert math.dist(a[-1]["end3"], b[-1]["end3"]) < 1e-3
        length = lambda es: sum(RAIL_PIECES[e["key"]].length_m for e in es)  # noqa: E731
        assert abs(length(a) - length(b)) < 0.01
        # Every main joint meets the next.
        for p, q in zip(b, b[1:]):
            assert math.dist(p["end3"], q["start3"]) < 0.01

    def test_never_on_top_of_the_main_track(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer))
        siding = _sidings(out)
        # Past the lead-out (the turnout leg and the return), every joint
        # is at least the legal spacing from the main track.
        for e in siding:
            assert abs(e["end3"][2] - MAIN_Z) >= RAIL_TRACK_MIN_SPACING_M - 1e-6

    def test_the_offset_is_measured_and_reported(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer, gap=4.5))
        s = out["summary"]["sidings"]
        rec = s["records"][0]
        # 4.5 m from the main track in OSM, at least 7 m when laid.
        assert RAIL_TRACK_MIN_SPACING_M - 4.5 - 0.5 <= rec["offset_median_m"] <= 7.0
        assert rec["offset_median_m"] <= rec["offset_max_m"] <= RAIL_SIDING_MAX_OFFSET_M
        assert s["offset_m"] == {"median": rec["offset_median_m"], "max": rec["offset_max_m"]}
        # The numbers are what the pieces show: re-measure from the entities.
        from shapely.geometry import LineString, Point

        osm = LineString([(x, z) for x, z in _local(transformer, _branch(transformer, gap=4.5))])
        d = [osm.distance(Point(e["end3"][0], e["end3"][2])) for e in _sidings(out)]
        assert max(d) <= rec["offset_max_m"] + 0.01

    def test_a_branch_far_enough_out_lies_on_its_line(self, transformer):
        """A branch that runs out to 12 m needs no push: once there the
        siding follows it closely."""
        out = _plan(transformer, _straight(transformer), _branch(transformer, gap=12.0, length=700.0))
        rec = out["summary"]["sidings"]["records"][0]
        assert rec["offset_median_m"] < 2.0

    def test_a_branch_against_the_chain_gets_a_reversed_turnout(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer, x0=1400.0, direction=-1.0))
        turnouts, siding = _turnouts(out), _sidings(out)
        assert len(turnouts) == 1 and siding
        t = turnouts[0]
        # Facing west; north is then its right.
        assert abs((t["yaw"] - 270.0 + 180.0) % 360.0 - 180.0) < 3.0
        assert t["key"] == "turnout_R"
        assert all(e["coords"][2] > MAIN_Z for e in siding)
        assert all(e["coords"][0] < 1400.0 + 30.0 for e in siding)
        # The turnout's switch point is the chain's later joint of the piece.
        piece = RAIL_PIECES["turnout_R"]
        start = rt._local_to_world(piece, t["yaw"], t["pitch"], t["coords"], piece.start)
        main = [e for e in out["entities"] if e["line"] == 0 and e is not t]
        assert any(math.dist(start, e["start3"]) < 0.01 for e in main)

    def test_both_sides(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer, side=-1.0))
        assert [t["key"] for t in _turnouts(out)] == ["turnout_R"]
        assert all(e["coords"][2] < MAIN_Z for e in _sidings(out))


def _local(transformer, feature):
    return [transformer.wgs84_to_local(lon, lat) for lon, lat in feature["geometry"]["coordinates"]]


class TestTheGroundAndRoads:
    def test_a_siding_ends_before_a_road_across_it(self, transformer):
        """A road crosses the yard track 300 m past the junction: the plain
        pieces carry no road plates, so the siding stops short of it."""
        from shapely.geometry import LineString, Point

        crossing = list(transformer.local_to_wgs84(900.0, MAIN_Z + 4.5))
        free = _plan(transformer, _straight(transformer), _branch(transformer))
        out = _plan(transformer, _straight(transformer), _branch(transformer), crossings=[crossing])
        # Presence first: without the road the siding runs past x 900.
        assert max(max(e["start3"][0], e["end3"][0]) for e in _sidings(free)) > 950.0
        assert free["summary"]["sidings"]["ends_at_road"] == 0
        siding = _sidings(out)
        assert siding and len(_turnouts(out)) == 1
        road = Point(900.0, MAIN_Z + 4.5)
        for e in siding:
            seg = LineString([(e["start3"][0], e["start3"][2]), (e["end3"][0], e["end3"][2])])
            assert seg.distance(road) >= rt._SIDING_ROAD_CLEAR_M - 1e-6
        assert max(max(e["start3"][0], e["end3"][0]) for e in siding) < 900.0
        s = out["summary"]["sidings"]
        assert s["ends_at_road"] == 1 and s["records"][0]["ends_at_road"] is True

    def test_a_road_on_the_lead_out_lays_no_turnout_there(self, transformer):
        crossing = list(transformer.local_to_wgs84(640.0, MAIN_Z + 6.0))
        out = _plan(transformer, _straight(transformer), _branch(transformer), crossings=[crossing])
        assert not _turnouts(out) and not _sidings(out)
        assert sum(out["summary"]["sidings"]["not_laid"].values()) == 1

    def test_a_siding_the_ground_takes_whole_is_a_gap(self, transformer, monkeypatch):
        """When seating drops every siding piece, no turnout is written (the
        placeholder stays a plain straight) and the branch counts as not laid."""
        real = rt.seat

        def no_siding(tracks, heights, bounds, line0=0, start3=None):
            if line0:
                return [], {}
            return real(tracks, heights, bounds, line0=line0, start3=start3)

        monkeypatch.setattr(rt, "seat", no_siding)
        out = _plan(transformer, _straight(transformer), _branch(transformer))
        assert out["entities"]
        assert not _turnouts(out) and not _sidings(out)
        assert not any("switch" in e for e in out["entities"])
        s = out["summary"]["sidings"]
        assert s["laid"] == 0 and s["turnouts"] == 0
        assert s["not_laid"] == {"off_ground": 1}
        assert out["summary"]["gaps"]["siding_off_ground"] == 1

    def test_offsets_are_of_the_pieces_written(self, transformer, monkeypatch):
        """The ground ends a siding early: its offsets are re-measured over
        the pieces that stand, not the planned ones."""
        real = rt.seat

        def short(tracks, heights, bounds, line0=0, start3=None):
            ents, st = real(tracks, heights, bounds, line0=line0, start3=start3)
            return (ents[:3] if line0 else ents), st

        whole = _plan(transformer, _straight(transformer), _branch(transformer))
        monkeypatch.setattr(rt, "seat", short)
        out = _plan(transformer, _straight(transformer), _branch(transformer))
        rec = out["summary"]["sidings"]["records"][0]
        assert rec["pieces"] == 4 and rec["pieces_dropped"] > 0
        from shapely.geometry import LineString, Point

        osm = LineString(_local(transformer, _branch(transformer)))
        ends = [osm.distance(Point(e["end3"][0], e["end3"][2])) for e in _sidings(out)]
        # The lead-out lies further out than the siding beyond it: measured
        # over the written pieces only, the median is the lead-out's.
        assert rec["offset_median_m"] > whole["summary"]["sidings"]["records"][0]["offset_median_m"] + 0.5
        assert min(ends) - 0.05 <= rec["offset_median_m"] <= max(ends) + 0.05


class TestOtherTrack:
    def test_a_siding_stops_short_of_another_line(self, transformer):
        """A second line starts 10 m north of the main line, across the
        yard track: the siding ends before it comes within the spacing."""
        from shapely.geometry import LineString
        from shapely.ops import unary_union

        other = _rail(transformer, [(1000.0, 1010.0), (1000.0, 1610.0)])
        out = _plan(transformer, _straight(transformer), other, _branch(transformer))
        siding, turnouts = _sidings(out), _turnouts(out)
        assert len(turnouts) == 1 and len(siding) >= 5

        def seg(e):
            return LineString([(e["start3"][0], e["start3"][2]), (e["end3"][0], e["end3"][2])])

        parent = turnouts[0]["line"]
        others = [e for e in out["entities"] if "siding" not in e and e["line"] != parent]
        assert others
        far = unary_union([seg(e) for e in others])
        assert min(far.distance(seg(e)) for e in siding) >= RAIL_TRACK_MIN_SPACING_M - 1e-6


class TestNotLaidIsCounted:
    def test_a_short_branch_is_a_gap(self, transformer):
        out = _plan(transformer, _straight(transformer), _branch(transformer, length=40.0))
        assert not _turnouts(out)
        assert out["summary"]["sidings"]["not_laid"] == {"too_short": 1}
        assert out["summary"]["gaps"]["siding_too_short"] == 1

    def test_a_yard_away_from_the_main_line_is_a_gap(self, transformer):
        yard = _straight(transformer, z=1300.0, service="siding")
        out = _plan(transformer, yard, _straight(transformer))
        assert out["entities"] and not _turnouts(out)
        assert out["summary"]["gaps"]["siding_not_off_main_line"] == 1

    def test_a_curved_main_line_has_no_slot(self, transformer):
        """A turnout needs a straight main piece: on a tight curve there is
        none near the branch."""
        from tests.test_rail_track import _arc

        arc = _arc(transformer, radius=300.0)
        pts = _local(transformer, arc)
        x0, z0 = pts[len(pts) // 2]
        spur = _rail(transformer, [(x0, z0), (x0 + 60.0, z0 - 300.0)], service="spur")
        out = _plan(transformer, arc, spur)
        laid = out["summary"]["sidings"]["laid"]
        not_laid = out["summary"]["sidings"]["not_laid"]
        assert laid + sum(not_laid.values()) == out["summary"]["sidings"]["yard_lines"]
        if not laid:
            assert set(not_laid) <= {"no_straight_track", "cannot_follow", "blocked"}

    def test_a_spur_at_a_wide_angle_is_never_laid_far_off(self, transformer):
        """A spur leaving at 45 degrees: the 20 degree turnout cannot follow
        it. Whatever is laid stays within ``RAIL_SIDING_MAX_OFFSET_M`` of the
        OSM line, or the branch is counted as not laid."""
        spur = _rail(transformer, [(800.0, MAIN_Z)] + [(800.0 + d * 0.707, MAIN_Z + d * 0.707)
                                                         for d in range(20, 400, 20)], service="spur")
        out = _plan(transformer, _straight(transformer), spur)
        s = out["summary"]["sidings"]
        assert s["laid"] + sum(s["not_laid"].values()) == 1
        for rec in s["records"]:
            assert rec["offset_max_m"] <= RAIL_SIDING_MAX_OFFSET_M
        if not s["laid"]:
            assert s["not_laid"] == {"cannot_follow": 1}

    def test_two_branches_never_share_the_space(self, transformer):
        """Two yard tracks 4.5 m apart: the second cannot lie within the
        legal spacing of the first. It is laid further out or counted."""
        a = _branch(transformer, x0=600.0, gap=4.5, length=700.0)
        b = _branch(transformer, x0=700.0, gap=9.0, length=700.0)
        out = _plan(transformer, _straight(transformer), a, b)
        s = out["summary"]["sidings"]
        assert s["laid"] + sum(s["not_laid"].values()) == 2
        assert s["laid"] >= 1
        from shapely.geometry import LineString

        by = {}
        for e in _sidings(out):
            by.setdefault(e["siding"], []).append(e)
        lines = [LineString([(e["start3"][0], e["start3"][2]) for e in run] + [(run[-1]["end3"][0], run[-1]["end3"][2])])
                 for run in by.values()]
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                # The lead-outs leave the main track side by side; beyond
                # them the two sidings keep the legal spacing.
                far_i = LineString(list(lines[i].coords)[3:]) if len(lines[i].coords) > 4 else None
                if far_i is not None:
                    assert far_i.distance(lines[j]) >= RAIL_TRACK_MIN_SPACING_M - 0.01

    def test_no_yard_no_change(self, transformer):
        out = _plan(transformer, _straight(transformer))
        assert not _turnouts(out) and not _sidings(out)
        s = out["summary"]["sidings"]
        assert s["laid"] == 0 and s["yard_lines"] == 0 and s["not_laid"] == {}
        assert not any(k.startswith("siding_") for k in out["summary"]["gaps"])

    def test_a_crossover_is_counted_not_laid(self, transformer):
        cross = _rail(transformer, [(800.0, MAIN_Z), (900.0, MAIN_Z + 4.4)], service="crossover")
        out = _plan(transformer, _straight(transformer), cross)
        assert not _turnouts(out)
        assert out["summary"]["sidings"]["crossovers"] == 1


class TestCatenaryBesideATurnout:
    def test_no_mast_on_the_diverging_leg(self, transformer):
        """Masts stand 2.95 m right of the chain; a right-hand turnout's
        diverging leg ends 3.46 m out there. No mast at that joint."""
        out = _plan(transformer, _straight(transformer, electrified="contact_line"),
                    _branch(transformer, side=-1.0))
        t = _turnouts(out)[0]
        assert t["key"] == "turnout_R" and out["masts"]
        for m in out["masts"]:
            assert math.dist((m["coords"][0], m["coords"][2]), (t["end3"][0], t["end3"][2])) > 1.0
        # The joint itself is closed to masts (the greedy spacing may skip
        # it anyway), and only that one.
        run = next(r for r in rt._line_runs(out["entities"], 0) if any(e is t for e in r))
        joints = rt._joints(run)
        at_leg = [j for j in joints if math.dist(j["pt"], t["end3"]) < 0.01]
        assert at_leg and not any(j["mast_ok"] for j in at_leg)
        at_switch = [j for j in joints if math.dist(j["pt"], t["start3"]) < 0.01]
        assert at_switch and all(j["mast_ok"] for j in at_switch)
        # A left-hand turnout leaves the mast side free.
        left = _plan(transformer, _straight(transformer, electrified="contact_line"), _branch(transformer))
        assert left["masts"]


class TestReportedEverywhere:
    def _gen(self, transformer, track=True):
        gen = _generator(transformer, _fc(_straight(transformer), _branch(transformer)), track=track)
        gen._generate_railways_layer()
        return gen

    def test_manifest_log_and_guide(self, transformer):
        from services.map_generator import rail_phase3_log, rail_track_gap_log
        from services.setup_guide_generator import SetupGuideGenerator

        gen = self._gen(transformer)
        block = gen.rail_track_block()
        s = block["sidings"]
        assert s["laid"] == 1 and s["records"]
        assert any(c.get("siding") == 0 for c in block["chain"])
        assert any(c["piece"] == "turnout_L" for c in block["chain"])
        assert block["rer_objects"] == gen.rer_entity_count == block["pieces"]

        here = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location("_manifest_tests", here / "test_import_manifest.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        schema = json.loads(mod.SCHEMA_PATH.read_text(encoding="utf-8"))
        track_schema = schema["properties"]["railways"]["properties"]["track"]
        assert mod._validate(block, track_schema, root=schema) == []

        line = rail_phase3_log(block)
        assert "1 siding(s) on turnouts" in line
        assert f"{s['offset_m']['median']} m median" in line
        note = " ".join(SetupGuideGenerator._rail_track_note(None, block).split())
        assert "siding(s)" in note and "turnouts" in note
        assert f"{s['offset_m']['max']} m from where" in note
        assert "Yards and sidings keep the bed only" not in note

        # A branch left out is named in the gap line and the guide.
        short = _generator(transformer, _fc(_straight(transformer), _branch(transformer, length=40.0)))
        short._generate_railways_layer()
        sblock = short.rail_track_block()
        assert "1 yard branch(es) too short for a turnout" in rail_track_gap_log(sblock)
        snote = " ".join(SetupGuideGenerator._rail_track_note(None, sblock).split())
        assert "1 yard track(s) keep the bed only" in snote

    def test_the_layer_names_the_turnout_and_siding(self, transformer):
        gen = _generator(transformer, _fc(_straight(transformer), _branch(transformer)))
        layer = gen._generate_railways_layer()
        assert layer.count(f'{{{RAIL_PIECES["turnout_L"].guid}}}{RAIL_PIECES["turnout_L"].path}') == 1
        assert "(siding 1)" in layer
        assert gen.object_pack_dependencies() and RER_ADDON_GUID in gen._generate_gproj()

    def test_switch_off_no_turnout_no_dependency(self, transformer):
        gen = self._gen(transformer, track=False)
        assert gen.rer_entity_count == 0
        assert gen.object_pack_dependencies() == [] and RER_ADDON_GUID not in gen._generate_gproj()

    def test_trees_keep_off_the_laid_siding(self, transformer):
        gen = self._gen(transformer)
        sid = [e for e in gen.rail_track_result["entities"] if "siding" in e]
        from shapely.geometry import Point

        mid = sid[len(sid) // 2]
        p = Point(mid["coords"][0], mid["coords"][2])
        assert any(g.contains(p) for g in gen._clear_ground)
