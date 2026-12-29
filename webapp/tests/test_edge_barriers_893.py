"""A solid barrier where a road leaves the map (#893).

Three parts, as the feature has: the road clip says where a road leaves the
map (``edge_exits``), the planner lays runs of pieces there, and the
generator writes them at the height of the ground.

Presence first throughout: a guard over a fixture that happens to be empty
passes for years (#198). And a rectangular terrain where the axes matter.
"""

from __future__ import annotations

import inspect
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, box

from config import edge_barriers as cfg
from config.roads import ROAD_CLIP_MARGIN_M, ROAD_KIND_FOOT_CYCLE, ROAD_KIND_TRACTOR
from services import edge_barriers as eb
from services.coordinate_transformer import CoordinateTransformer
from tests.test_military import _generator, transformer  # noqa: F401

PIECES = cfg.EDGE_BARRIER_PIECES
DEEPEST = max(p.size_z for p in PIECES)
LINE = cfg.EDGE_BARRIER_INSET_M + DEEPEST / 2.0
FLANK = cfg.EDGE_BARRIER_FLANK_M


# ---------------------------------------------------------------------------
# The clip: where a road leaves the map
# ---------------------------------------------------------------------------

TERRAIN_W = 1024.0   # X
TERRAIN_D = 2048.0   # Z, deliberately different


def _box_transformer(box_w, box_d, terrain):
    """A transformer whose drawn box is about ``box_w`` x ``box_d`` metres."""
    lat, lon = 59.3, 15.5
    dlat = box_d / 111_320.0
    dlon = box_w / (111_320.0 * math.cos(math.radians(lat)))
    bbox = {"west": lon - dlon / 2, "south": lat - dlat / 2,
            "east": lon + dlon / 2, "north": lat + dlat / 2}
    return CoordinateTransformer(bbox=bbox, crs="EPSG:3006", terrain_size_m=terrain)


@pytest.fixture(scope="module")
def rect():
    """A rectangular terrain whose drawn box is larger than the terrain, so
    no road end is 'outside the drawn box': only the clip's exits show."""
    return _box_transformer(1400.0, 2400.0, (TERRAIN_W, TERRAIN_D))


@pytest.fixture(scope="module")
def margin():
    """A 2048 m terrain round a drawn box of about 1800 m: a margin of some
    120 m a side, as tile snapping leaves it."""
    return _box_transformer(1800.0, 1800.0, (2048.0, 2048.0))


def _road(transformer, name, local_points, *, highway="tertiary", kind="", width=6.0, **extra):  # noqa: F811
    points = []
    for x, z in local_points:
        lon, lat = transformer.local_to_wgs84(x, z)
        points.append({"x": lon, "y": lat, "z": 0})
    return {
        "osm_id": abs(hash(name)) % 1_000_000, "name": name, "highway_type": highway,
        "surface": "asphalt", "width_m": width, "road_kind": kind,
        "is_bridge": False, "is_tunnel": False, "enfusion_prefab": "RG_Road_Asphalt_E_01",
        "spline_points": points, "point_count": len(points), **extra,
    }


def _clip(transformer, *roads):  # noqa: F811
    from services.road_processor import build_road_stats, clip_roads_to_terrain

    roads = list(roads)
    out = clip_roads_to_terrain({"roads": roads, "stats": build_road_stats(roads)}, transformer)
    return {r["name"]: r for r in out["roads"]}


class TestClipExits:
    def test_a_road_that_crosses_and_returns_has_two_exits(self, rect):
        road = _road(rect, "crosser", [(100, 1000), (200, 2500), (300, 3000), (400, 1500)])
        exits = _clip(rect, road)["crosser"]["edge_exits"]
        assert [e["edge"] for e in exits] == ["N", "N"]
        assert [e["z"] for e in exits] == [TERRAIN_D, TERRAIN_D]
        # On the line from the kept vertex to the dropped one, not at either.
        assert exits[0]["x"] == pytest.approx(100 + 100 * (2048 - 1000) / 1500, abs=0.05)
        assert exits[1]["x"] == pytest.approx(400 - 100 * (2048 - 1500) / 1500, abs=0.05)
        # The bearing of the road going OUT, at both.
        assert exits[0]["heading"] == pytest.approx(math.degrees(math.atan2(100, 1500)), abs=0.2)
        assert exits[1]["heading"] == pytest.approx(360 - math.degrees(math.atan2(100, 1500)), abs=0.2)

    def test_the_axes_are_not_swapped(self, rect):
        # x = 1500 is outside on X only; z = 1500 is inside on Z only.
        road = _road(rect, "axis", [(500, 1500), (1500, 500), (600, 600)])
        exits = _clip(rect, road)["axis"]["edge_exits"]
        assert [e["edge"] for e in exits] == ["E", "E"]
        assert all(e["x"] == TERRAIN_W and 0 < e["z"] < TERRAIN_D for e in exits)

    def test_out_through_a_corner_takes_the_side_reached_first(self, rect):
        road = _road(rect, "corner", [(900, 1900), (1000, 2000), (1100, 2060)])
        (exit_,) = _clip(rect, road)["corner"]["edge_exits"]
        assert exit_["edge"] == "E"
        assert (exit_["x"], exit_["z"]) == (TERRAIN_W, pytest.approx(2000 + 60 * 0.24, abs=0.05))

    @pytest.mark.parametrize("points, edge, at", [
        ([(520, 520), (500, 500), (500, -300)], "S", (500.0, 0.0)),
        ([(520, 520), (500, 500), (-300, 500)], "W", (0.0, 500.0)),
        ([(520, 520), (500, 500), (500, 2500)], "N", (500.0, TERRAIN_D)),
        ([(520, 520), (500, 500), (1500, 500)], "E", (TERRAIN_W, 500.0)),
        ([(500, -300), (500, 500), (600, 600)], "S", (500.0, 0.0)),      # leaves at its start
    ])
    def test_every_side(self, rect, points, edge, at):
        (exit_,) = _clip(rect, _road(rect, "r", points))["r"]["edge_exits"]
        assert exit_["edge"] == edge
        assert (exit_["x"], exit_["z"]) == (pytest.approx(at[0], abs=0.01), pytest.approx(at[1], abs=0.01))

    def test_the_fixture_has_no_margin(self, rect):
        # Otherwise a road's own end near the edge would be an exit as well.
        for corner in ((0, 0), (TERRAIN_W, TERRAIN_D)):
            lon, lat = rect.local_to_wgs84(*corner)
            assert rect.bbox["west"] < lon < rect.bbox["east"] and rect.bbox["south"] < lat < rect.bbox["north"]

    def test_a_kept_vertex_in_the_clip_slack_is_put_on_the_edge(self, rect):
        slack = ROAD_CLIP_MARGIN_M / 2.0
        road = _road(rect, "slack", [(900, 500), (TERRAIN_W + slack, 500), (1200, 500)])
        clipped = _clip(rect, road)["slack"]
        assert len(clipped["spline_points"]) == 2          # the slack vertex was kept
        (exit_,) = clipped["edge_exits"]
        assert (exit_["edge"], exit_["x"]) == ("E", TERRAIN_W)

    def test_a_road_that_stays_inside_has_none(self, rect):
        road = _road(rect, "inside", [(10, 10), (500, 500), (900, 1900)])
        assert "edge_exits" not in _clip(rect, road)["inside"]

    def test_the_input_is_not_changed(self, rect):
        road = _road(rect, "crosser", [(120, 1020), (100, 1000), (200, 2500)])
        _clip(rect, road)
        assert "edge_exits" not in road


class TestRoadEndExits:
    """A road that stops in the margin round the drawn box (#893)."""

    def test_the_fixture_has_a_margin(self, margin):
        box_ = margin.bbox
        sw = margin.wgs84_to_local(box_["west"], box_["south"])
        ne = margin.wgs84_to_local(box_["east"], box_["north"])
        assert 80 < sw[0] < 200 and 80 < sw[1] < 200
        assert 80 < 2048 - ne[0] < 200 and 80 < 2048 - ne[1] < 200

    def test_stops_in_the_margin(self, margin):
        # From well inside the box to 60 m from the south edge, heading south-east.
        road = _road(margin, "stub", [(1000, 600), (1000, 300), (1030, 60)])
        (exit_,) = _clip(margin, road)["stub"]["edge_exits"]
        assert exit_["kind"] == "end" and "edge" not in exit_
        assert (exit_["x"], exit_["z"]) == (pytest.approx(1030, abs=0.01), pytest.approx(60, abs=0.01))
        assert exit_["heading"] == pytest.approx(math.degrees(math.atan2(30, -240)) % 360, abs=0.5)

    def test_running_along_the_edge_counts_too(self, margin):
        # Garphyttan's secondary road: it stops 60 m from the edge, heading east.
        road = _road(margin, "along", [(1000, 600), (1000, 60), (1100, 60)])
        (exit_,) = _clip(margin, road)["along"]["edge_exits"]
        assert exit_["kind"] == "end" and exit_["heading"] == pytest.approx(90, abs=0.5)

    def test_a_junction_is_not_an_end(self, margin):
        stub = _road(margin, "stub", [(1000, 600), (1000, 300), (1000, 60)])
        other = _road(margin, "other", [(1000, 60), (1200, 60), (1400, 300)], highway="track")
        clipped = _clip(margin, stub, other)
        assert "edge_exits" not in clipped["stub"]
        # ... and joining the MIDDLE of another road is a junction as well.
        through = _road(margin, "through", [(800, 60), (1200, 60), (1500, 400), (1500, 700)])
        assert "edge_exits" not in _clip(margin, stub, through)["stub"]

    def test_a_dead_end_inside_the_drawn_box_is_left_alone(self, margin):
        road = _road(margin, "dead_end", [(1000, 900), (1000, 600), (1000, 400)])
        assert "edge_exits" not in _clip(margin, road)["dead_end"]

    def test_a_road_cut_by_the_clip_has_only_that_exit(self, margin):
        # It crosses the margin and the edge: one exit, on the edge.
        road = _road(margin, "through", [(1000, 600), (1000, 60), (1000, -200)])
        (exit_,) = _clip(margin, road)["through"]["edge_exits"]
        assert exit_.get("kind") != "end" and exit_["edge"] == "S"

    def test_without_the_drawn_box_nothing_is_guessed(self, margin):
        class NoBox:
            terrain_size_m = margin.terrain_size_m
            wgs84_to_local = staticmethod(margin.wgs84_to_local)

        road = _road(margin, "stub", [(1000, 600), (1000, 300), (1000, 60)])
        assert "edge_exits" not in _clip(NoBox(), road)["stub"]


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------

BOUNDS = (1024.0, 2048.0)


def _exit_road(x, z, edge, heading, *, highway="tertiary", kind="", width=6.0, osm_id=1, **extra):
    return {"osm_id": osm_id, "highway_type": highway, "road_kind": kind, "width_m": width,
            "edge_exits": [{"x": x, "z": z, "edge": edge, "heading": heading}], **extra}


def _end_road(x, z, heading, *, highway="secondary", width=8.0, osm_id=2):
    return {"osm_id": osm_id, "highway_type": highway, "road_kind": "", "width_m": width,
            "edge_exits": [{"x": x, "z": z, "kind": "end", "heading": heading}]}


def _plan(*roads, bounds=BOUNDS, **kw):
    return eb.plan_edge_barriers(list(roads), bounds, PIECES, **kw)


def _forward(piece):
    """A unit step out of the piece's local -Z side, in terrain metres: the
    side that has to face the map."""
    rad = math.radians(piece.yaw)
    return -math.sin(rad), -math.cos(rad)


def _span(pieces, axis):
    lows = [p.footprint().bounds[0 if axis == "x" else 1] for p in pieces]
    highs = [p.footprint().bounds[2 if axis == "x" else 3] for p in pieces]
    return min(lows), max(highs)


class TestPieces:
    def test_the_measured_table(self):
        assert [p.key for p in PIECES] == ["GraniteCliff_01", "GraniteCliff_02", "GraniteCliff_03"]
        for p in PIECES:
            assert p.cls == "SCR_IndestructibleEnvironmentalEntity" and p.relative_y is False
            assert p.size_x > p.size_z > 8.0 and p.top > 20.0 and p.bottom < -1.0
            assert p.reference == "{" + p.guid + "}" + p.path

    def test_every_prefab_is_checked_against_the_game(self):
        from tests.vanilla_resources import collect_config_references

        refs = collect_config_references()
        assert all(refs.get(p.path) == p.guid for p in PIECES)

    def test_no_wall_family_of_the_generator_is_used(self):
        # They are SCR_DestructibleEntity: a truck goes through (the crash test).
        from config.barriers import FAMILIES

        classes = {piece.cls for family in FAMILIES.values()
                   for group in family.groups for piece in group.pieces}
        assert classes == {"SCR_DestructibleEntity"}
        assert not classes & {p.cls for p in PIECES}


class TestAlongTheEdge:
    @pytest.mark.parametrize("edge, at, heading, axis, inward", [
        ("S", (500.0, 0.0), 180.0, "x", (0, 1)),
        ("N", (500.0, 2048.0), 0.0, "x", (0, -1)),
        ("W", (0.0, 900.0), 270.0, "z", (1, 0)),
        ("E", (1024.0, 900.0), 90.0, "z", (-1, 0)),
    ])
    def test_a_run_inside_each_side_facing_the_map(self, edge, at, heading, axis, inward):
        plan = _plan(_exit_road(*at, edge, heading))
        (run,) = plan.runs
        assert run.kind == "edge" and run.edge == edge and plan.stats["at_edge"] == 1
        assert plan.pieces and len(plan.pieces) == plan.stats["pieces"]
        along = at[0] if axis == "x" else at[1]
        low, high = _span(plan.pieces, axis)
        # The road and the flank on both sides are covered.
        assert low <= along - 3.0 - FLANK + 1e-6 and high >= along + 3.0 + FLANK - 1e-6
        for piece in plan.pieces:
            # Wholly on the terrain, and parallel to the edge on its line.
            assert eb.inside_terrain(piece, BOUNDS)
            across = piece.cz if axis == "x" else piece.cx
            side_len = BOUNDS[1] if axis == "x" else BOUNDS[0]
            assert min(across, side_len - across) == pytest.approx(LINE, abs=1e-6)
            assert _forward(piece) == (pytest.approx(inward[0], abs=1e-9), pytest.approx(inward[1], abs=1e-9))
            # The box is where the plan says it is (the origin offset is right).
            centre = piece.footprint().centroid
            assert (centre.x, centre.y) == (pytest.approx(piece.cx, abs=1e-6), pytest.approx(piece.cz, abs=1e-6))

    def test_the_deepest_piece_ends_one_inset_inside_the_edge(self):
        plan = _plan(*[_exit_road(100.0 + 150 * n, 0.0, "S", 180.0, osm_id=n) for n in range(5)])
        assert {p.prefab.key for p in plan.pieces} == {p.key for p in PIECES}     # all three are used
        lowest = min(p.footprint().bounds[1] for p in plan.pieces)
        assert lowest == pytest.approx(cfg.EDGE_BARRIER_INSET_M, abs=1e-6)

    def test_neighbours_overlap(self):
        plan = _plan(_exit_road(500.0, 0.0, "S", 180.0))
        pieces = sorted(plan.pieces, key=lambda p: p.cx)
        assert len(pieces) >= 2
        for a, b in zip(pieces, pieces[1:]):
            overlap = a.footprint().bounds[2] - b.footprint().bounds[0]
            assert overlap == pytest.approx(cfg.EDGE_BARRIER_OVERLAP_M, abs=1e-6)
        loose = _plan(_exit_road(500.0, 0.0, "S", 180.0), overlap_m=0.0)
        loose_pieces = sorted(loose.pieces, key=lambda p: p.cx)
        assert loose_pieces[0].footprint().bounds[2] == pytest.approx(loose_pieces[1].footprint().bounds[0], abs=1e-6)

    def test_a_road_at_a_flat_angle_is_covered_at_the_line_too(self):
        # Going out south-east at 60 degrees off square: coming in, the road
        # is LINE * tan(60) further west on the barrier's line.
        plan = _plan(_exit_road(500.0, 0.0, "S", 120.0))
        at_line = 500.0 - LINE * math.tan(math.radians(60))
        low, high = _span(plan.pieces, "x")
        assert low <= at_line - 3.0 - FLANK + 1e-6 and high >= 500.0 + 3.0 + FLANK - 1e-6
        square = _plan(_exit_road(500.0, 0.0, "S", 180.0)).runs[0]
        assert plan.runs[0].length_m > square.length_m + 10.0

    def test_the_shift_is_capped(self):
        # 89 degrees off square would shift the run by hundreds of metres.
        run = _plan(_exit_road(500.0, 0.0, "S", 91.0)).runs[0]
        assert run.length_m <= 2 * (3.0 + FLANK) + cfg.EDGE_BARRIER_MAX_SKEW * LINE + 1e-6

    def test_neighbouring_roads_share_a_run(self):
        near = _plan(_exit_road(400.0, 0.0, "S", 180.0, osm_id=1), _exit_road(455.0, 0.0, "S", 180.0, osm_id=2))
        assert len(near.runs) == 1 and len(near.runs[0].exits) == 2 and near.stats["exits"] == 2
        far = _plan(_exit_road(200.0, 0.0, "S", 180.0, osm_id=1), _exit_road(800.0, 0.0, "S", 180.0, osm_id=2))
        assert len(far.runs) == 2
        # The same place on another side is another run.
        other = _plan(_exit_road(400.0, 0.0, "S", 180.0), _exit_road(400.0, 2048.0, "N", 0.0, osm_id=2))
        assert sorted(r.edge for r in other.runs) == ["N", "S"]

    def test_at_a_corner_the_chain_stays_on_the_terrain_and_on_the_road(self):
        plan = _plan(_exit_road(6.0, 0.0, "S", 180.0))
        assert plan.pieces and plan.stats["skipped"] == 0
        assert all(eb.inside_terrain(p, BOUNDS) for p in plan.pieces)
        low, high = _span(plan.pieces, "x")
        assert low == pytest.approx(cfg.EDGE_BARRIER_END_INSET_M, abs=1e-6) and high >= 6.0 + 3.0 + FLANK

    def test_the_same_map_is_laid_the_same_way(self):
        road = _exit_road(500.0, 0.0, "S", 180.0)
        first, again = _plan(road, seed=7), _plan(road, seed=7)
        assert [(p.prefab.key, p.x, p.z) for p in first.pieces] == [(p.prefab.key, p.x, p.z) for p in again.pieces]
        keys = {tuple(p.prefab.key for p in _plan(road, seed=s).pieces) for s in range(12)}
        assert len(keys) > 1


class TestWhichRoads:
    @pytest.mark.parametrize("highway, kind, built", [
        ("motorway", "", True), ("tertiary", "", True), ("unclassified", "", True),
        ("service", "", True), ("track", "", True), ("track", ROAD_KIND_TRACTOR, True),
        # Lantmäteriet's Traktorväg arrives as a path (#635): a road all the same.
        ("path", ROAD_KIND_TRACTOR, True),
        ("path", ROAD_KIND_FOOT_CYCLE, False), ("footway", ROAD_KIND_FOOT_CYCLE, False),
        ("cycleway", ROAD_KIND_FOOT_CYCLE, False), ("path", "", False),
        ("bridleway", "", False), ("steps", "", False),
        # Told by the kind, not the class.
        ("residential", ROAD_KIND_FOOT_CYCLE, False),
    ])
    def test_driven_roads_only(self, highway, kind, built):
        plan = _plan(_exit_road(500.0, 0.0, "S", 180.0, highway=highway, kind=kind))
        assert bool(plan.pieces) is built
        if not built:
            assert plan.stats["skipped_by"] == {"foot_or_cycle_path": 1} and plan.stats["exits"] == 0

    def test_not_on_a_bridge_deck_or_a_painted_stub(self):
        bridge = _plan(_exit_road(500.0, 0.0, "S", 180.0, is_bridge=True))
        assert not bridge.pieces and bridge.stats["skipped_by"] == {"bridge": 1}
        stub = _plan(_exit_road(500.0, 0.0, "S", 180.0, paint_only=True))
        assert not stub.pieces and stub.stats["skipped_by"] == {"painted_only": 1}

    def test_a_road_without_an_exit_gets_nothing(self):
        plan = _plan({"osm_id": 1, "highway_type": "tertiary", "width_m": 6.0})
        assert not plan.runs and not plan.pieces and plan.stats["exits"] == 0

    def test_a_wider_road_gets_a_longer_run(self):
        narrow = _plan(_exit_road(500.0, 0.0, "S", 180.0, width=4.0)).runs[0].length_m
        wide = _plan(_exit_road(500.0, 0.0, "S", 180.0, width=4.0, built_width_m=14.0)).runs[0].length_m
        assert (narrow, wide) == (pytest.approx(4.0 + 2 * FLANK), pytest.approx(14.0 + 2 * FLANK))


class TestAcrossARoadEnd:
    def test_across_the_road_just_past_its_end(self):
        # The road runs east and stops at (500, 900).
        plan = _plan(_end_road(500.0, 900.0, 90.0))
        (run,) = plan.runs
        assert run.kind == "end" and plan.stats["at_road_end"] == 1 and plan.stats["at_edge"] == 0
        low, high = _span(plan.pieces, "z")
        assert low <= 900.0 - 4.0 - FLANK + 1e-6 and high >= 900.0 + 4.0 + FLANK - 1e-6
        for piece in plan.pieces:
            assert _forward(piece) == (pytest.approx(-1.0, abs=1e-9), pytest.approx(0.0, abs=1e-9))  # faces the road
            assert piece.cx == pytest.approx(500.0 + cfg.EDGE_BARRIER_ROAD_END_GAP_M + DEEPEST / 2.0, abs=1e-6)
            # No piece reaches back over the road's last point.
            assert piece.footprint().bounds[0] >= 500.0 + cfg.EDGE_BARRIER_ROAD_END_GAP_M - 1e-6

    def test_turned_with_the_road(self):
        plan = _plan(_end_road(500.0, 900.0, 45.0))
        for piece in plan.pieces:
            fx, fz = _forward(piece)
            assert (fx, fz) == (pytest.approx(-math.sqrt(0.5), abs=1e-9), pytest.approx(-math.sqrt(0.5), abs=1e-9))
        # The road's own line, carried on, goes through the run.
        ahead = Point(500.0 + 10.0 * math.sqrt(0.5), 900.0 + 10.0 * math.sqrt(0.5))
        assert any(p.footprint().contains(ahead) for p in plan.pieces)

    def test_beside_the_edge_the_chain_slides_onto_the_terrain(self):
        # Garphyttan's service road: it stops 21 m from the west edge, heading north.
        plan = _plan(_end_road(21.0, 900.0, 2.8, highway="service", width=4.5))
        assert plan.pieces and plan.stats["skipped"] == 0
        assert all(eb.inside_terrain(p, BOUNDS, cfg.EDGE_BARRIER_INSET_M) for p in plan.pieces)
        low, high = _span(plan.pieces, "x")
        assert low <= 21.0 - 2.25 and high >= 21.0 + 2.25 + FLANK      # the road is still covered

    @pytest.mark.parametrize("at, heading, edge, on_edge", [
        ((500.0, 2044.7), 334.5, "N", (500.0 - 3.3 * math.tan(math.radians(25.5)), 2048.0)),
        ((500.0, 18.0), 180.0, "S", (500.0, 0.0)),
        ((1006.4, 900.0), 110.5, "E", (1024.0, 900.0 - 17.6 / math.tan(math.radians(69.5)))),
        ((12.0, 900.0), 270.0, "W", (0.0, 900.0)),
    ])
    def test_an_end_just_inside_the_edge_is_taken_as_crossing_it(self, at, heading, edge, on_edge):
        """The first real map: a track stopped 3.3 m inside the north edge
        and a service road 17.6 m inside the east one. A run past the end
        has no room there, and every piece was left out as off the terrain."""
        plan = _plan(_end_road(*at, heading))
        (run,) = plan.runs
        assert (run.kind, run.edge) == ("edge", edge)
        (exit_,) = run.exits
        assert (exit_.x, exit_.z) == (pytest.approx(on_edge[0], abs=0.05), pytest.approx(on_edge[1], abs=0.05))
        assert plan.stats["at_edge"] == 1 and plan.stats["at_road_end"] == 0 and plan.stats["skipped"] == 0
        assert len(plan.pieces) >= 2 and all(eb.inside_terrain(p, BOUNDS) for p in plan.pieces)
        # The road's own line, carried on to the edge, goes through the run.
        from shapely.geometry import LineString
        assert any(p.footprint().intersects(LineString([at, on_edge])) for p in plan.pieces)

    def test_only_an_end_that_is_heading_for_a_near_edge(self):
        reach = cfg.EDGE_BARRIER_END_TO_EDGE_M
        far = eb.RoadExit(500.0, reach + 1.0, 180.0, 4.0, kind="end")          # just out of reach
        near = eb.RoadExit(500.0, reach - 1.0, 180.0, 4.0, kind="end")
        away = eb.RoadExit(500.0, 5.0, 0.0, 4.0, kind="end")                   # 5 m inside, heading in
        along = eb.RoadExit(500.0, 5.0, 90.0, 4.0, kind="end")                 # running along the edge
        cut = eb.RoadExit(500.0, 0.0, 180.0, 4.0, kind="edge", edge="S")
        out = eb.ends_at_the_edge([far, near, away, along, cut], BOUNDS)
        assert [(e.kind, e.edge) for e in out] == [
            ("end", ""), ("edge", "S"), ("end", ""), ("end", ""), ("edge", "S")]
        assert out[0] is far and out[4] is cut
        assert (out[1].x, out[1].z, out[1].heading, out[1].half_width) == (500.0, 0.0, 180.0, 4.0)
        # Just out of reach there is room for the run past the end.
        plan = _plan(_end_road(500.0, reach + 1.0, 180.0))
        assert plan.runs[0].kind == "end" and plan.pieces and plan.stats["skipped"] == 0
        assert all(eb.inside_terrain(p, BOUNDS, cfg.EDGE_BARRIER_INSET_M) for p in plan.pieces)

    def test_along_the_edge_and_half_off_it_the_chain_slides_all_the_way_in(self):
        # Running along the south edge 2 m inside it: the run across the road
        # would reach 26 m outside, more than the flank. The ground given up
        # is off the map, so the chain slides until it stands on the terrain.
        plan = _plan(_end_road(500.0, 2.0, 90.0))
        assert plan.runs[0].kind == "end" and plan.stats["skipped"] == 0
        assert plan.pieces and all(eb.inside_terrain(p, BOUNDS, cfg.EDGE_BARRIER_INSET_M) for p in plan.pieces)
        low, high = _span(plan.pieces, "z")
        assert low == pytest.approx(cfg.EDGE_BARRIER_INSET_M, abs=1e-6) and high >= 2.0 + 4.0 + FLANK
        assert any(p.footprint().contains(Point(510.0, 3.0)) for p in plan.pieces)   # the road ahead

    def test_a_piece_that_cannot_stand_on_the_terrain_is_left_out(self):
        # A terrain narrower than the run is long: no slide can fit it.
        plan = _plan(_end_road(500.0, 20.0, 90.0), bounds=(1024.0, 40.0))
        assert plan.runs[0].kind == "end"
        assert plan.stats["skipped_by"].get("off_the_terrain", 0) >= 1
        assert all(eb.inside_terrain(p, (1024.0, 40.0), cfg.EDGE_BARRIER_INSET_M) for p in plan.pieces)


class TestKeepOut:
    @staticmethod
    def _beside_and_on(plan):
        """One piece clear of the road and one on it (the road is at x 500)."""
        strip = box(497.0, 0.0, 503.0, 40.0)
        beside = [p for p in plan.pieces if not p.footprint().intersects(strip)]
        on = [p for p in plan.pieces if p.footprint().intersects(strip)]
        assert beside and on
        return beside[0], on[0]

    def test_a_piece_beside_the_road_on_a_building_is_left_out_and_counted(self):
        free = _plan(_exit_road(500.0, 0.0, "S", 180.0))
        victim, _ = self._beside_and_on(free)
        house = box(victim.cx - 1, victim.cz - 1, victim.cx + 1, victim.cz + 1)
        assert not house.intersects(box(490.0, 0.0, 510.0, 40.0))
        plan = _plan(_exit_road(500.0, 0.0, "S", 180.0), keep_out=[house, None])
        assert len(plan.pieces) == len(free.pieces) - 1
        assert plan.stats["skipped_by"] == {"occupied": 1} and plan.stats["kept_on_the_road"] == 0
        assert not any(p.footprint().intersects(house) for p in plan.pieces)

    def test_a_piece_on_the_road_is_never_left_out(self):
        """The first real map: a stream beside a track took both pieces that
        stood on the track, and the road was open."""
        free = _plan(_exit_road(500.0, 0.0, "S", 180.0))
        beside, on = self._beside_and_on(free)
        stream = box(on.cx - 1, 0.0, on.cx + 1, 40.0)                 # through the piece on the road
        house = box(beside.cx - 1, beside.cz - 1, beside.cx + 1, beside.cz + 1)
        plan = _plan(_exit_road(500.0, 0.0, "S", 180.0), keep_out=[stream, house])
        assert plan.stats["kept_on_the_road"] >= 1
        assert plan.stats["skipped_by"].get("occupied") == 1          # the one beside the road still goes
        road = box(497.0, 0.0, 503.0, 20.0)
        assert any(p.footprint().intersects(road) for p in plan.pieces)
        low, high = _span([p for p in plan.pieces if p.footprint().intersects(road)], "x")
        assert low <= 497.0 and high >= 503.0                          # the whole carriageway

    def test_the_road_strip(self):
        square = eb.road_strip(eb.RoadExit(500.0, 0.0, 180.0, 3.0, edge="S"), PIECES)
        assert square.bounds == (pytest.approx(497.0), pytest.approx(0.0), pytest.approx(503.0),
                                 pytest.approx(cfg.EDGE_BARRIER_INSET_M + DEEPEST))
        flat = eb.road_strip(eb.RoadExit(500.0, 0.0, 120.0, 3.0, edge="S"), PIECES)     # comes in from the west
        assert flat.bounds[0] < 480.0 and flat.bounds[3] >= cfg.EDGE_BARRIER_INSET_M + DEEPEST - 1.0
        ahead = eb.road_strip(eb.RoadExit(500.0, 900.0, 90.0, 4.0, kind="end"), PIECES)
        assert ahead.bounds == (pytest.approx(500.0), pytest.approx(896.0),
                                pytest.approx(500.0 + cfg.EDGE_BARRIER_ROAD_END_GAP_M + DEEPEST), pytest.approx(904.0))

    def test_not_at_a_road_end(self):
        """A road that stops in the margin may be a real dead end, and a house
        or a lake just past it is then what it leads to: no cliff through it."""
        free = _plan(_end_road(500.0, 900.0, 90.0))
        house = box(505.0, 899.0, 507.0, 901.0)                        # just past the road's end
        plan = _plan(_end_road(500.0, 900.0, 90.0), keep_out=[house])
        assert plan.stats["kept_on_the_road"] == 0 and plan.stats["skipped_by"] == {"occupied": 1}
        assert len(plan.pieces) == len(free.pieces) - 1
        assert not any(p.footprint().intersects(house) for p in plan.pieces)

    def test_an_end_taken_as_a_crossing_keeps_its_pieces(self):
        # The real case: the track that stops 3.3 m inside the edge, a stream beside it.
        stream = box(499.0, 2020.0, 501.0, 2048.0)
        plan = _plan(_end_road(500.0, 2044.7, 0.0), keep_out=[stream])
        assert plan.runs[0].kind == "edge" and plan.stats["kept_on_the_road"] >= 1
        assert any(p.footprint().contains(Point(500.0, 2040.0)) for p in plan.pieces)


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

SOUTH = _exit_road(500.0, 0.0, "S", 180.0, osm_id=55)
PIECE_RE = re.compile(r'(\w+) : "\{(\w+)\}([^"]+)" \{ // ([^\n]*)\n coords (\S+) (\S+) (\S+)\n angles 0 (\S+) 0')


def _gen(transformer, *roads, **kw):  # noqa: F811
    gen = _generator(transformer, None)
    gen.road_data = {"roads": list(roads)}
    for key, value in kw.items():
        setattr(gen, key, value)
    return gen


class TestLayer:
    def test_written_as_loose_base_game_prefabs_on_the_ground(self, transformer):  # noqa: F811
        gen = _gen(transformer, SOUTH)
        layer = gen._generate_edge_barriers_layer()
        found = PIECE_RE.findall(layer)
        plan = gen._edge_barriers_for_map()
        assert found and len(found) == len(plan.pieces) == gen.edge_barriers_written
        by_path = {p.path: p for p in PIECES}
        for (cls, guid, path, comment, x, y, z, yaw), piece in zip(found, plan.pieces):
            assert (cls, guid) == (by_path[path].cls, by_path[path].guid)
            assert (float(x), float(z)) == (pytest.approx(piece.x, abs=1e-3), pytest.approx(piece.z, abs=1e-3))
            assert float(y) == pytest.approx(40.0, abs=1e-3)          # the flat ground, not 0
            assert float(yaw) == pytest.approx(180.0)
            assert "edge_barrier | GraniteCliff_0" in comment and "S edge | osm way 55" in comment
        assert "Flags" not in layer and "scale" not in layer

    def test_on_a_slope_no_end_hangs_in_the_air(self, transformer):  # noqa: F811
        gen = _gen(transformer, SOUTH)
        rows, cols = gen.elevation_array.shape
        gen.elevation_array = (40.0 + 0.6 * np.arange(cols, dtype=np.float32))[None, :].repeat(rows, axis=0)
        heights, _ = gen._built_ground()
        layer = gen._generate_edge_barriers_layer()
        found = PIECE_RE.findall(layer)
        assert found
        for (*_, x, y, z, _yaw), piece in zip(found, gen._edge_barriers_for_map().pieces):
            min_x, min_z, max_x, max_z = piece.footprint().bounds
            corners = heights.at(np.array([min_x, max_x, min_x, max_x]), np.array([min_z, min_z, max_z, max_z]))
            assert float(corners.max()) - float(corners.min()) > 3.0          # the slope is there
            assert float(y) <= float(corners.min()) + 1e-3                    # nothing hangs
            assert float(y) >= float(corners.min()) - 1.5                     # and it is not buried
            at_origin = float(heights.at(np.array([piece.x]), np.array([piece.z]))[0])
            assert float(y) < at_origin - 1.0                                 # lower than the origin's ground

    def test_trees_keep_off_every_piece(self, transformer):  # noqa: F811
        gen = _gen(transformer, SOUTH)
        before = len(gen._clear_ground)
        gen._generate_edge_barriers_layer()
        kept = gen._clear_ground[before:]
        pieces = gen._edge_barriers_for_map().pieces
        assert len(kept) == len(pieces)
        assert all(any(g.contains(Point(p.cx, p.cz)) for g in kept) for p in pieces)

    def test_lamps_posts_and_fences_are_told(self, transformer):  # noqa: F811
        gen = _gen(transformer, SOUTH)
        ground = gen._edge_barrier_ground(cfg.EDGE_BARRIER_OBJECT_CLEAR_M)
        assert len(ground) == len(gen._edge_barriers_for_map().pieces) > 0
        from services import enfusion_project_generator as epg

        for name in ("_light_inputs", "_delineator_inputs", "_generate_barriers_layer"):
            assert "_edge_barrier_ground(" in inspect.getsource(getattr(epg.EnfusionProjectGenerator, name))

    def test_not_on_a_building_beside_the_road(self, transformer):  # noqa: F811
        free = _gen(transformer, SOUTH)
        pieces = free._edge_barriers_for_map().pieces
        road = box(497.0, 0.0, 503.0, 40.0)
        victim = next(p for p in pieces if not p.footprint().intersects(road))
        on_road = next(p for p in pieces if p.footprint().intersects(road))
        gen = _gen(transformer, SOUTH)
        gen._barrier_keep_out = lambda: [box(victim.cx - 1, victim.cz - 1, victim.cx + 1, victim.cz + 1),
                                         box(on_road.cx - 1, 0.0, on_road.cx + 1, 30.0)]
        gen._generate_edge_barriers_layer()
        block = gen.edge_barriers_block()
        assert block["left_out"] == {"occupied": 1}
        assert block["kept_on_the_road"] >= 1                      # the stream on the road takes nothing
        assert block["pieces"] == len(pieces) - 1
        assert "kept_on_the_road" not in free.edge_barriers_block()

    def test_nothing_where_no_road_leaves(self, transformer):  # noqa: F811
        gen = _gen(transformer, {"osm_id": 1, "highway_type": "tertiary", "width_m": 6.0})
        assert gen._generate_edge_barriers_layer() is None and gen.edge_barriers_block() is None

    def test_switched_off(self, transformer):  # noqa: F811
        gen = _gen(transformer, SOUTH, edge_barriers=False)
        assert gen._generate_edge_barriers_layer() is None and gen.edge_barriers_block() is None
        assert gen._edge_barrier_ground(1.0) == []

    def test_only_paths_leave_is_reported_without_a_layer(self, transformer):  # noqa: F811
        gen = _gen(transformer, _exit_road(500.0, 0.0, "S", 180.0, highway="path", kind=ROAD_KIND_FOOT_CYCLE))
        assert gen._generate_edge_barriers_layer() is None
        block = gen.edge_barriers_block()
        assert block["detected"] is False and block["left_out"] == {"foot_or_cycle_path": 1}
        assert "layer" not in block

    def test_without_the_ground_nothing_is_written(self, transformer):  # noqa: F811
        gen = _gen(transformer, SOUTH, elevation_array=None)
        assert gen._generate_edge_barriers_layer() is None
        block = gen.edge_barriers_block()
        assert block["pieces"] == 0 and block["left_out"]["no_ground"] > 0

    def test_a_failure_costs_only_the_barriers(self, transformer, monkeypatch):  # noqa: F811
        import services.edge_barriers as mod

        monkeypatch.setattr(mod, "plan_edge_barriers", lambda *a, **k: 1 / 0)
        gen = _gen(transformer, SOUTH)
        assert gen._generate_edge_barriers_layer() is None
        assert gen.edge_barriers_block() == {"detected": False, "failed": True, "pieces": 0}
        assert gen._edge_barrier_ground(1.0) == []

    def test_the_project_holds_the_layer_only_where_a_road_leaves(self, transformer, tmp_path):  # noqa: F811
        gen = _gen(transformer, SOUTH)
        files = gen.generate_all(tmp_path / "with")
        assert "edge_barriers.layer" in files
        written = (tmp_path / "with" / "Worlds" / "T_Layers" / "edge_barriers.layer")
        layers = list((tmp_path / "with").rglob("edge_barriers.layer"))
        assert len(layers) == 1 and layers[0].read_text(encoding="utf-8").count("GraniteCliff_0") >= 4, written
        assert gen.edge_barriers_block()["layer"].endswith(layers[0].parent.name + "/edge_barriers.layer")
        none = _gen(transformer, {"osm_id": 1, "highway_type": "tertiary", "width_m": 6.0})
        assert "edge_barriers.layer" not in none.generate_all(tmp_path / "without")
        assert not list((tmp_path / "without").rglob("edge_barriers.layer"))

    def test_the_layer_is_written_before_the_lamps_and_the_posts(self):
        from services import enfusion_project_generator as epg

        source = inspect.getsource(epg.EnfusionProjectGenerator.generate_all)
        order = [source.index(name) for name in (
            "_generate_buildings_layer", "_generate_edge_barriers_layer",
            "_generate_lights_layer", "_generate_delineators_layer", "_generate_vegetation_layer")
            if name in source]
        assert len(order) >= 4 and order == sorted(order)


class TestPipeline:
    def test_the_switch(self):
        from services.map_generator import edge_barriers_requested

        assert edge_barriers_requested({}) and edge_barriers_requested(None)
        assert edge_barriers_requested({"features": {"roads": True}})
        assert not edge_barriers_requested({"features": {"edge_barriers": False}})
        assert edge_barriers_requested({"features": {"edge_barriers": None}})

    def test_the_pipeline_hands_it_to_the_generator_and_reports_it(self):
        from services import map_generator

        source = inspect.getsource(map_generator._run_pipeline)
        assert "edge_barriers=edge_barriers_requested(job.options)" in source
        assert 'metadata["edge_barriers"] = edge_barriers' in source
        # ... before metadata.json is written.
        assert source.index('metadata["edge_barriers"]') < source.index('metadata["street_lights"]')

    def test_a_real_clip_feeds_the_layer(self, margin):
        """End to end on the generator's own data shapes: a road cut by the
        clip and one that stops in the margin, through to the layer text."""
        through = _road(margin, "through", [(600, 900), (600, 300), (600, -250)])
        stub = _road(margin, "stub", [(1400, 900), (1400, 300), (1400, 70)], highway="secondary", width=8.0)
        path = _road(margin, "path", [(300, 900), (300, 300), (300, -250)],
                     highway="path", kind=ROAD_KIND_FOOT_CYCLE, width=2.5)
        clipped = _clip(margin, through, stub, path)
        gen = _generator(margin, None)
        gen.road_data = {"roads": list(clipped.values())}
        layer = gen._generate_edge_barriers_layer()
        block = gen.edge_barriers_block()
        assert (block["at_edge"], block["at_road_end"], block["roads"]) == (1, 1, 2)
        assert block["left_out"] == {"foot_or_cycle_path": 1}
        assert layer.count("edge_barrier | ") == block["pieces"] >= 4
        assert "S edge" in layer and "road end" in layer


class TestReported:
    BLOCK = {"detected": True, "failed": False, "pieces": 9, "runs": 3, "at_edge": 2, "at_road_end": 1,
             "roads": 3, "length_m": 140.0, "by_class": {"tertiary": 2, "track": 1},
             "by_piece": {"GraniteCliff_01": 4, "GraniteCliff_03": 5},
             "left_out": {"foot_or_cycle_path": 4, "occupied": 2}, "kept_on_the_road": 1,
             "layer": "Worlds/T_Layers/edge_barriers.layer"}

    def test_log_line(self):
        from services.map_generator import edge_barriers_log

        text, level = edge_barriers_log(self.BLOCK)
        assert level == "success" and "9 granite cliff(s) in 3 run(s) across 3 road(s)" in text
        assert "1 at a road that stops short" in text and "foot or cycle path 4" in text
        assert "1 stand in water or against a building, kept because they are on the road" in text
        assert edge_barriers_log(None) is None
        assert edge_barriers_log({"failed": True})[1] == "warning"
        quiet = edge_barriers_log({"pieces": 0, "left_out": {"foot_or_cycle_path": 2}})
        assert quiet[1] == "info" and "none placed" in quiet[0]

    def test_guide_section(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator("T", {"edge_barriers": self.BLOCK})._edge_barriers_section()
        assert "### Step 5.1m" in guide and "**9** granite cliff(s)" in guide and "**3** run(s)" in guide
        assert "1 track, 2 tertiary" in guide or "2 tertiary, 1 track" in guide
        assert "stops short of the edge" in guide and "Foot and cycle paths are left open (4 here)" in guide
        assert '"edge_barriers": false' in guide
        assert "2 piece(s) beside a road were left out" in guide
        assert "1 piece(s) stand in water or against a building" in guide and "crosses the edge" in guide
        assert SetupGuideGenerator("T", {})._edge_barriers_section() == ""
        failed = SetupGuideGenerator("T", {"edge_barriers": {"failed": True}})._edge_barriers_section()
        assert "not placed" in failed

    def test_the_section_is_in_the_guide(self):
        from services import setup_guide_generator

        assert "{self._edge_barriers_section()}" in inspect.getsource(setup_guide_generator)

    def test_manifest_valid_and_only_where_a_road_leaves(self):
        from services.import_manifest import build_import_manifest
        from tests.test_import_manifest import _validate

        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        manifest = build_import_manifest("T", {"edge_barriers": self.BLOCK}, [], [])
        assert manifest["edge_barriers"]["pieces"] == 9
        assert _validate(json.loads(json.dumps(manifest)), schema) == []
        assert "edge_barriers" not in build_import_manifest("T", {}, [], [])
        failed = build_import_manifest("T", {"edge_barriers": {"detected": False, "failed": True, "pieces": 0}}, [], [])
        assert _validate(json.loads(json.dumps(failed)), schema) == []

    def test_the_generators_own_block_is_valid(self, transformer):  # noqa: F811
        from services.import_manifest import build_import_manifest
        from tests.test_import_manifest import _validate

        gen = _gen(transformer, SOUTH, _end_road(1000.0, 1000.0, 90.0))
        gen._generate_edge_barriers_layer()
        block = gen.edge_barriers_block()
        assert block["detected"] and block["pieces"] == sum(block["by_piece"].values())
        assert block["layer"] == "Worlds/T_Layers/edge_barriers.layer"
        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        manifest = build_import_manifest("T", {"edge_barriers": block}, [], [])
        assert _validate(json.loads(json.dumps(manifest)), schema) == []
