"""
Roads on bridges (issue #375): a concrete deck spans each OSM bridge way,
seated on the roads that meet it, lifted over what passes under it, and the
road's spline is held just under the deck's drive surface.

The ways are real: four windows of the owner's SE_60N_13E map
(``fixtures/bridges_se60.json``): the gravel road over the electrified
Värmlandsbanan (986128071, the bug's own picture), a secondary road over a
river (42214777), a secondary road with a cycleway beside it (158305034,
1190026294), and a path over a stream (1190066185). The ground is
synthetic: a plain with a cutting under the railway, the river carved into
it.

Every guard first shows what it guards against: the way is found and is a
bridge, the deck would hit the train's wire without the lift, the road
dips into the cutting without the hold, the stream would get pipes without
the bridge, so no test passes because nothing was ever placed.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import shape

from config.bridges import (
    BRIDGE_END_MARGIN_M,
    BRIDGE_MAX_JOINT_TURN_DEG,
    BRIDGE_PILLAR_CENTRE_X_M,
    BRIDGE_PILLAR_HALF_LENGTH_M,
    BRIDGE_PILLAR_WATER_CLEAR_M,
    BRIDGE_WATER_EDGE_M,
    BRIDGE_WATER_SLIDE_STEP_M,
    BRIDGE_DECK_BASE,
    BRIDGE_DECK_DEPTH_M,
    BRIDGE_DECK_NARROW_13,
    BRIDGE_DECK_NARROW_26,
    BRIDGE_DECK_WIDE_26,
    BRIDGE_DECKS,
    BRIDGE_PILLAR_NARROW,
    BRIDGE_PILLAR_WIDE,
    BRIDGE_RAIL_CLEARANCE_M,
    BRIDGE_RAILING_CLASS,
    BRIDGE_RAILING_GUID,
    BRIDGE_RAILING_LENGTH_M,
    BRIDGE_RAILING_OFFSET_M,
    BRIDGE_RAILING_PATH,
    BRIDGE_RAILING_POST_CLASS,
    BRIDGE_RAILING_POST_GUID,
    BRIDGE_RAILING_POST_PATH,
    BRIDGE_RAILING_Y_M,
    BRIDGE_RAMP_GRADE,
    BRIDGE_ROAD_BELOW_DECK_M,
)
from services.forest_planter import TerrainHeights
from services.railways import bed_features
from services.road_bed import build_road_bed
from services.road_bridges import (
    _dry_layouts,
    _in_step_relay,
    _layout,
    _out_of_step,
    _pair_layouts,
    bridge_summary,
    _lay_spans,
    _pillar_in_water,
    _wet_stretches,
    water_shapes,
    BridgePlan,
    _end_height,
    _layer_meeting_decks,
    _hold_approach,
    _span_keys,
    drop_crossings_under,
    hold_on_decks,
    is_deck_bridge,
    place_bridges,
    plan_bridges,
    plan_for_road,
)
from services.road_processor import classify_road_features
from services.stream_crossings import find_stream_crossings
from services.utils.terrain_surface import sample_surface_local

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "bridges_se60.json").read_text(encoding="utf-8")
)
CELL = 2.0
N = 513
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}
CENTRE = 512.0
PLAIN_M = 60.0
CUTTING_M = 6.0          # how deep the railway runs below the plain
RIVER_M = 2.0            # how deep the river is carved
_LENGTHS = {d.key: d.length_m for d in BRIDGE_DECKS}


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL


def _local(coords):
    return [(CENTRE + x, CENTRE + z) for x, z in coords]


def _wgs(transformer, coords):
    return [list(transformer.local_to_wgs84(x, z)) for x, z in _local(coords)]


def _features(transformer, window, kind, override=None):
    """The window's ``kind`` features in WGS84. ``override`` maps an OSM id
    to properties replaced on that way."""
    out = []
    for f in FIXTURE["windows"][window][kind]:
        props = dict(f["properties"])
        props.update((override or {}).get(props.get("osm_id"), {}))
        geom = f["geometry"]
        if geom["type"] == "LineString":
            g = {"type": "LineString", "coordinates": _wgs(transformer, geom["coordinates"])}
        else:
            g = {"type": "Polygon", "coordinates": [_wgs(transformer, r) for r in geom["coordinates"]]}
        out.append({"type": "Feature", "properties": props, "geometry": g})
    return {"type": "FeatureCollection", "features": out}


def _shapes(window, kind, pred=lambda p: True):
    out = []
    for f in FIXTURE["windows"][window][kind]:
        if not pred(f["properties"]):
            continue
        geom = dict(f["geometry"])
        if geom["type"] == "LineString":
            geom["coordinates"] = _local(geom["coordinates"])
        else:
            geom["coordinates"] = [_local(r) for r in geom["coordinates"]]
        out.append(shape(geom))
    return out


# #601 (owner, 2026-12-17): a path bridge gets no deck. The stream window's
# path (1190066185) is the fixture's small footbridge, so it is read as a
# cycleway, which keeps the deck and the same footbridge rules.
_DECKED = {1190066185: {"highway": "cycleway"}}


def _roads(transformer, window, override=None):
    merged = {k: dict(v) for k, v in _DECKED.items()}
    for k, v in (override or {}).items():
        merged[k] = {**merged.get(k, {}), **v}
    return classify_road_features(_features(transformer, window, "roads", merged), None, "")


def _rail_bed(transformer, window):
    return bed_features(_features(transformer, window, "railways"))


def _with(*collections):
    feats = []
    for c in collections:
        feats.extend(c.get("features") or [])
    return {"type": "FeatureCollection", "features": feats}


def _ground(window):
    """The plain, with a cutting under the railway and the river carved."""
    x, z = _grid()
    ground = np.full(x.shape, PLAIN_M) + 0.004 * x - 0.003 * z
    rails = _shapes(window, "railways")
    if rails:
        d = shapely.distance(shapely.union_all(rails), shapely.points(x.ravel(), z.ravel()))
        d = d.reshape(x.shape)
        # Six metres down within 4 m of the track, the sides at 1:1.5.
        ground -= np.clip(CUTTING_M - np.maximum(d - 4.0, 0.0) / 1.5, 0.0, CUTTING_M)
    water = _water_mask(window)
    ground[water] -= RIVER_M
    return ground


def _water_mask(window):
    x, z = _grid()
    polys = _shapes(window, "water", lambda p: True)
    polys = [p for p in polys if p.geom_type == "Polygon"]
    if not polys:
        return np.zeros(x.shape, dtype=bool)
    return shapely.contains_xy(shapely.union_all(polys), x, z)


def _seated(transformer, window, override=None):
    """``(plans, plan stats, bedded ground, bed stats)`` as the pipeline lays
    them: the plan, then the bed with the decks seated in it."""
    roads = _roads(transformer, window, override)
    plans, plan_stats = plan_bridges(roads, transformer)
    ground = _ground(window)
    water = _water_mask(window)
    bedded, stats = build_road_bed(
        ground, _with(roads, _rail_bed(transformer, window)), transformer, CELL,
        protect_mask=water if water.any() else None, bridges=plans,
    )
    return plans, plan_stats, bedded, stats


def _plan(plans, osm_id):
    plan = plan_for_road(plans, [osm_id])
    assert plan is not None, f"no deck for {osm_id}"
    return plan


# ---------------------------------------------------------------------------
# Which ways get a deck
# ---------------------------------------------------------------------------

class TestWhichWays:
    def test_the_fixture_holds_the_real_bridge_ways(self):
        for window in FIXTURE["windows"].values():
            ids = {f["properties"]["osm_id"]: f["properties"] for f in window["roads"]}
            assert ids[window["bridge"]]["bridge"] == "yes"

    @pytest.mark.parametrize("value, deck", [
        ("yes", True), ("viaduct", True), ("aqueduct", True), ("movable", True),
        ("boardwalk", False), ("low_water_crossing", False), ("no", False), ("", False),
        (None, False),
    ])
    def test_the_predicate(self, value, deck):
        assert is_deck_bridge({"bridge": value}) is deck

    def test_a_bridge_in_a_tunnel_is_not_a_deck(self):
        assert is_deck_bridge({"bridge": "yes"})
        assert not is_deck_bridge({"bridge": "yes", "tunnel": "yes"})

    def test_a_boardwalk_gets_no_deck(self, transformer):
        plans, _ = plan_bridges(_roads(transformer, "rail"), transformer)
        assert plan_for_road(plans, [986128071]) is not None            # presence
        plans, stats = plan_bridges(
            _roads(transformer, "rail", {986128071: {"bridge": "boardwalk"}}), transformer,
        )
        assert plan_for_road(plans, [986128071]) is None and stats["ways"] == 0

    @pytest.mark.parametrize("value", ["yes", "viaduct"])
    def test_the_road_processor_reads_the_same_predicate(self, transformer, value):
        from services.road_processor import process_roads

        roads = _features(transformer, "rail", "roads", {986128071: {"bridge": value}})
        out = process_roads(roads, "SE")["roads"]
        mine = [r for r in out if 986128071 in (r.get("osm_ids") or [r.get("osm_id")])]
        assert mine and all(r["is_bridge"] for r in mine)
        assert not any(r["is_bridge"] for r in out if r not in mine)

    @staticmethod
    def _twin(transformer, offset_m, **props):
        """The river window with a second carriageway ``offset_m`` to the
        side of 42214777, as two-carriageway roads are mapped."""
        roads = _roads(transformer, "river")
        way = next(f for f in roads["features"] if f["properties"]["osm_id"] == 42214777)
        local = np.array([transformer.wgs84_to_local(*c) for c in way["geometry"]["coordinates"]])
        d = local[-1] - local[0]
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        twin = {**way, "properties": {**way["properties"], "osm_id": 7, **props},
                "geometry": {"type": "LineString", "coordinates": [
                    list(transformer.local_to_wgs84(*(p + n * offset_m))) for p in local]}}
        # Its own approaches (#601: a bridge no way meets gets no deck).
        along = d / np.hypot(*d)
        approaches = [
            {"type": "Feature",
             "properties": {k: v for k, v in way["properties"].items() if k != "bridge"} | {"osm_id": 70 + i},
             "geometry": {"type": "LineString", "coordinates": [
                 list(transformer.local_to_wgs84(*(end + n * offset_m))),
                 list(transformer.local_to_wgs84(*(end + n * offset_m + sign * along * 30.0)))]}}
            for i, (end, sign) in enumerate(((local[0], -1.0), (local[-1], 1.0)))
        ]
        return {**roads, "features": roads["features"] + [twin, *approaches]}, local, n

    def test_twins_close_enough_share_one_wide_deck(self, transformer):
        """#641 (owner, 2026-12-18): two carriageways mapped closer than their
        two decks are wide, whose roads fit on one wide deck, get that deck,
        centred between them: no road pushed off its deck, no gap between two."""
        roads, local, n = self._twin(transformer, 4.3)
        plans, stats = plan_bridges(roads, transformer)
        a, b = _plan(plans, 42214777), _plan(plans, 7)
        assert a is b and a.wide and set(a.spans) == {"wide_26"}
        assert stats["twins_merged"] == 1 and stats["twins_parted"] == 0
        assert 7 in a.shared_ids and len(a.merged_ends) == 2
        # Both roads, at their whole built width, lie on the one deck.
        half = a.built_width_m / 2.0
        for offset in (0.0, 4.3):
            for p in local:
                q = p + n * offset
                _, dist = _closest_s(a, {"x": q[0], "z": q[1]})
                assert dist + half <= BRIDGE_DECK_WIDE_26.half_width_m + 1e-6
        # The deck's centre line lies midway between the two roads.
        _, mid = _closest_s(a, {"x": local[1][0] + n[0] * 2.15, "z": local[1][1] + n[1] * 2.15})
        assert mid < 0.5

    def test_twins_too_wide_for_one_deck_are_pushed_apart(self, transformer):
        """Mutation of the test above: 9 m apart, the two 7.5 m roads need
        16.5 m, more than the wide deck: two decks pushed apart, as before."""
        roads, local, n = self._twin(transformer, 9.0)
        plans, stats = plan_bridges(roads, transformer)
        a, b = _plan(plans, 42214777), _plan(plans, 7)
        assert a is not b and stats["twins_parted"] == 1 and stats["twins_merged"] == 0
        la, lb = shapely.LineString(a.joints), shapely.LineString(b.joints)
        gap = la.distance(lb) - a.half_width_m - b.half_width_m
        assert gap == pytest.approx(0.3, abs=0.15)
        # Each road still runs on its own deck.
        for plan, offset in ((a, 0.0), (b, 9.0)):
            for p in local:
                q = p + n * offset
                s, dist = _closest_s(plan, {"x": q[0], "z": q[1]})
                assert dist < plan.half_width_m - 0.5

    def test_a_short_twin_shifted_along_has_its_ends_on_both_sides(self):
        """#641, Lanna: the 6.9 m ramp beside the 8.6 m carriageway lies
        -3.7..+3.2 m along it, both ends in the carriageway's first half. Its
        approaches still leave the deck one each way."""
        from services.road_bridges import _merge_twins

        def plan(osm_id, a, b, built):
            line = np.array([a, b], dtype=float)
            length = float(np.hypot(*(line[1] - line[0])))
            keys, joints, joint_s, turn, _ = _lay_spans(line, length, False, [])
            return BridgePlan(osm_ids=[osm_id], highway="motorway", built_width_m=built, wide=False,
                              node_a=tuple(a), node_b=tuple(b), line=line, length_m=length,
                              spans=keys, joints=joints, joint_s=joint_s, max_joint_deg=turn)

        carriageway = plan(1, (0.0, 0.0), (8.6, 0.0), 8.0)
        ramp = plan(2, (-3.7, -5.0), (3.2, -5.0), 6.0)
        plans = [carriageway, ramp]
        assert _merge_twins(plans, None) == 1 and plans == [carriageway]
        ends = {node: (round(at_s, 1), side) for node, at_s, side in carriageway.merged_ends}
        assert ends == {(-3.7, -5.0): (-3.7, "a"), (3.2, -5.0): (3.2, "b")}
        # Reversed, the ramp's ends swap sides with it.
        carriageway, ramp = plan(1, (0.0, 0.0), (8.6, 0.0), 8.0), plan(2, (3.2, -5.0), (-3.7, -5.0), 6.0)
        _merge_twins([carriageway, ramp], None)
        ends = {node: side for node, _s, side in carriageway.merged_ends}
        assert ends == {(3.2, -5.0): "b", (-3.7, -5.0): "a"}

    def test_a_merged_twins_approaches_are_held_on_the_deck(self, transformer, monkeypatch):
        """#641: the twin's own approaches meet the one deck at its ends."""
        import services.road_bridges as rb

        held = []
        real = rb._hold_approach

        def record(plan, piece, at_start, side, over, at_s=None):
            held.append((piece.feature["properties"].get("osm_id"), at_s))
            return real(plan, piece, at_start, side, over, at_s)

        monkeypatch.setattr(rb, "_hold_approach", record)
        roads, local, n = self._twin(transformer, 4.3)
        plans, _ = plan_bridges(roads, transformer)
        bedded, _ = build_road_bed(_ground("river"), roads, transformer, CELL, bridges=plans)
        deck = _plan(plans, 7)
        # Each of the twin's two approaches (osm ids 70, 71) held where its end lies.
        assert {i for i, at_s in held if at_s is not None} >= {70, 71}
        heights = TerrainHeights(bedded, CELL)
        for (_node, at_s, _side), end in zip(deck.merged_ends, (local[0], local[-1])):
            q = end + n * 4.3
            ground = float(heights.at(np.array([q[0]]), np.array([q[1]]))[0])
            assert abs(ground - float(deck.deck_y(at_s))) < 0.35, (ground, float(deck.deck_y(at_s)))

    @pytest.mark.parametrize("dy, moved", [(0.0, True), (0.06, True), (-0.04, True), (0.4, False)])
    def test_decks_meeting_at_an_angle_do_not_share_a_surface(self, dy, moved):
        """A slip road joining a bridge: the lesser road's deck goes under."""
        def deck(highway, a, b, y):
            line = np.array([a, b], dtype=float)
            return BridgePlan(osm_ids=[highway], highway=highway, built_width_m=6.0, wide=False,
                              node_a=tuple(a), node_b=tuple(b), line=line, length_m=26.0,
                              spans=["narrow_26"], joints=line.copy(), joint_s=np.array([0.0, 26.0]),
                              height_a=y, height_b=y)
        main = deck("trunk", (0.0, 0.0), (26.0, 0.0), 50.0)
        d = np.array([np.cos(np.radians(60)), np.sin(np.radians(60))]) * 26.0
        slip = deck("trunk_link", (10.0, -5.0), tuple(np.array([10.0, -5.0]) + d), 50.0 + dy)
        assert _layer_meeting_decks([slip, main]) == int(moved)
        assert main.height_a == 50.0                                    # the major road stays
        if moved:
            assert slip.height_a == pytest.approx(50.0 - 0.1)
        else:
            assert slip.height_a == 50.0 + dy

    def test_the_same_bridge_mapped_twice_shares_one_deck(self, transformer):
        roads, _, _ = self._twin(transformer, 1.2)
        plans, stats = plan_bridges(roads, transformer)
        assert _plan(plans, 42214777) is _plan(plans, 7) and stats["twins_parted"] == 0
        assert stats["twins_merged"] == 0       # shared as one structure, not merged

    @staticmethod
    def _lone_path_bridge(transformer, approaches, highway="path"):
        """#601 (SE_59N_15E, way 305437861): a 15 m ``highway=path`` bridge
        over a forest stream. ``approaches`` are the local lines joined to
        it; OSM had none."""
        def way(osm_id, coords, **props):
            return {"type": "Feature",
                    "properties": {"osm_id": osm_id, "highway": "path", **props},
                    "geometry": {"type": "LineString", "coordinates": _wgs(transformer, coords)}}
        bridge = way(305437861, [(0.0, 0.0), (13.4, 6.8)], bridge="yes", layer="1", highway=highway)
        others = [way(9000 + i, line, highway=highway) for i, line in enumerate(approaches)]
        # A road elsewhere on the map, met by nothing on the bridge.
        others.append(way(42, [(-200.0, -200.0), (-100.0, -200.0)], highway="tertiary"))
        return classify_road_features(
            {"type": "FeatureCollection", "features": [bridge, *others]}, None, "")

    @pytest.mark.parametrize("highway", ["path", "track"])
    def test_a_bridge_no_way_meets_gets_no_deck(self, transformer, highway):
        plans, stats = plan_bridges(self._lone_path_bridge(transformer, [], highway), transformer)
        assert stats["ways"] == 1                                         # presence
        assert plans == [] and stats["unconnected"] == 1 and stats["decks"] == 0

    @pytest.mark.parametrize("approach", [
        [(-30.0, -2.0), (0.0, 0.0)],             # shares the bridge's end node
        [(40.0, 20.0), (14.0, 7.8)],             # stops 1.2 m short of the far end
    ])
    def test_a_bridge_met_at_one_end_keeps_its_deck(self, transformer, approach):
        plans, stats = plan_bridges(
            self._lone_path_bridge(transformer, [approach], "track"), transformer)
        assert plan_for_road(plans, [305437861]) is not None and stats["unconnected"] == 0

    def test_an_approach_further_off_does_not_count(self, transformer):
        plans, stats = plan_bridges(
            self._lone_path_bridge(transformer, [[(40.0, 20.0), (16.0, 8.0)]], "track"), transformer)
        assert plans == [] and stats["unconnected"] == 1

    @pytest.mark.parametrize("highway, deck", [
        ("path", False), ("footway", False), ("steps", False), ("bridleway", False),
        ("cycleway", True), ("track", True), ("pedestrian", True),
    ])
    def test_path_and_footway_bridges_get_no_deck(self, transformer, highway, deck):
        """#601 (owner, 2026-12-17): a path, footway, steps or bridleway
        bridge joined at both ends still gets no deck; cycleways, tracks and
        pedestrian streets keep Q2's."""
        joined = [[(-30.0, -2.0), (0.0, 0.0)], [(13.4, 6.8), (40.0, 20.0)]]
        plans, stats = plan_bridges(
            self._lone_path_bridge(transformer, joined, highway), transformer)
        assert stats["ways"] == 1 and stats["unconnected"] == 0          # presence
        assert (plan_for_road(plans, [305437861]) is not None) is deck
        assert stats["footpaths"] == int(not deck)

    def test_a_footway_beside_a_road_bridge_still_rides_its_deck(self, transformer):
        roads = _roads(transformer, "alongside", {1190026294: {"highway": "footway"}})
        plans, stats = plan_bridges(roads, transformer)
        host = _plan(plans, 158305034)
        assert plan_for_road(plans, [1190026294]) is host and stats["footpaths"] == 0

    def test_the_real_bridge_ways_are_all_met(self, transformer):
        """Every real bridge way in the fixture windows is joined to its road."""
        for window in FIXTURE["windows"]:
            plans, stats = plan_bridges(_roads(transformer, window), transformer)
            assert stats["ways"] and stats["unconnected"] == 0, window

    def test_a_cycleway_beside_a_road_bridge_shares_its_deck(self, transformer):
        plans, stats = plan_bridges(_roads(transformer, "alongside"), transformer)
        host = _plan(plans, 158305034)
        assert 1190026294 in host.shared_ids and stats["shared"] >= 1
        assert all(1190026294 not in p.osm_ids for p in plans)
        assert plan_for_road(plans, [1190026294]) is host


# ---------------------------------------------------------------------------
# Railings where two decks meet (#385)
# ---------------------------------------------------------------------------

class _FlatGround:
    def __init__(self, y):
        self.y = y

    def at(self, x, z):
        return np.full(np.shape(x), self.y, dtype=np.float64)


def _straight_deck(highway, a, b, y, spans=("narrow_26",)):
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = 26.0 * len(spans)
    u = (b - a) / np.hypot(*(b - a))
    joints = np.array([a + u * 26.0 * i for i in range(len(spans) + 1)])
    return BridgePlan(osm_ids=[highway], highway=highway, built_width_m=6.0, wide=False,
                      node_a=tuple(a), node_b=tuple(joints[-1]), line=joints.copy(),
                      length_m=length, spans=list(spans), joints=joints,
                      joint_s=np.arange(len(spans) + 1) * 26.0, height_a=y, height_b=y)


class TestJunctionRailings:
    """#385: each span's built-in railing ran across the road joining it,
    so a car turning from one deck onto the other drove into it."""

    def _meeting(self, dy=-0.1, angle=60.0):
        main = _straight_deck("trunk", (0.0, 0.0), (52.0, 0.0), 50.0, ("narrow_26", "narrow_26"))
        d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * 26.0
        start = np.array([5.0, -24.0])
        slip = _straight_deck("trunk_link", start, start + d, 50.0 + dy)
        return main, slip

    def test_the_spans_that_meet_lose_their_railing(self):
        main, slip = self._meeting()
        assert shapely.LineString(main.joints).buffer(5, cap_style=2).intersects(
            shapely.LineString(slip.joints).buffer(5, cap_style=2))          # presence
        pieces, stats = place_bridges([main, slip], _FlatGround(0.0))
        spans = [p for p in pieces if p["role"] == "span"]
        base = {p["path"] for p in spans if p["path"].endswith("_Base.et")}
        assert stats["junction_spans"] == 2 and len(base) == 1
        assert BRIDGE_DECK_BASE["narrow_26"].path in base
        # The main deck's far span, which the slip road never reaches,
        # keeps its own railing.
        assert sum(p["path"] == BRIDGE_DECK_NARROW_26.path for p in spans) == 1

    @staticmethod
    def _split(pieces):
        rails = [p for p in pieces if p["role"] == "railing"]
        tubes = [p for p in rails if p["path"] == BRIDGE_RAILING_PATH]
        posts = [p for p in rails if p["path"] == BRIDGE_RAILING_POST_PATH]
        assert len(tubes) + len(posts) == len(rails)
        return tubes, posts

    @staticmethod
    def _lanes(main, slip):
        """Each road's carriageway where it runs onto the other deck."""
        out = []
        for road, other in ((slip, main), (main, slip)):
            lane = shapely.LineString(road.joints).buffer(3.75, cap_style=2).intersection(
                shapely.LineString(other.joints).buffer(other.half_width_m + 1.0, cap_style=2))
            assert lane.area > 1.0
            out.append(lane)
        return out

    def test_the_railing_is_laid_again_except_across_the_joining_road(self):
        main, slip = self._meeting()
        pieces, stats = place_bridges([main, slip], _FlatGround(0.0))
        tubes, posts = self._split(pieces)
        assert tubes and posts and stats["railings"] == len(tubes)        # presence
        assert stats["railings_left_out"] > 0
        assert all(p["cls"] == BRIDGE_RAILING_CLASS and p["guid"] == BRIDGE_RAILING_GUID
                   for p in tubes)
        assert all(p["cls"] == BRIDGE_RAILING_POST_CLASS and p["guid"] == BRIDGE_RAILING_POST_GUID
                   for p in posts)
        # Neither a tube nor a post stands on either road where it runs onto
        # the other deck.
        for lane in self._lanes(main, slip):
            for p in tubes + posts:
                assert not lane.contains(shapely.Point(p["x"], p["z"])), p

    def test_posts_and_tubes_stand_on_the_kerb(self):
        main, slip = self._meeting()
        pieces, _ = place_bridges([main, slip], _FlatGround(0.0))
        tubes, posts = self._split(pieces)
        assert tubes and posts                                             # presence
        off = BRIDGE_RAILING_OFFSET_M["narrow"]
        for p in tubes + posts:
            at = shapely.Point(p["x"], p["z"])
            owner = [q for q in (main, slip)
                     if abs(shapely.LineString(q.joints).distance(at) - off) < 0.05]
            assert owner, p
            assert any(p["y"] - q.height_a == pytest.approx(BRIDGE_RAILING_Y_M, abs=0.01)
                       for q in owner), p

    def test_a_post_closes_each_end_of_every_tube(self):
        main, slip = self._meeting()
        pieces, _ = place_bridges([main, slip], _FlatGround(0.0))
        tubes, posts = self._split(pieces)
        assert tubes and posts                                             # presence
        half = BRIDGE_RAILING_LENGTH_M / 2.0

        def near(a, b):
            return math.hypot(a["x"] - b["x"], a["z"] - b["z"])

        for t in tubes:
            # Two posts, one at each end: about half a tube away, on either side.
            ends = [p for p in posts if abs(near(t, p) - half) < 0.25]
            assert len(ends) == 2, t
            assert near(*ends) == pytest.approx(2 * near(t, ends[0]), abs=0.05)
        # No post stands alone: each closes a tube laid beside it.
        for p in posts:
            assert any(abs(near(t, p) - half) < 0.25 for t in tubes), p

    def test_the_opening_is_closed_by_posts(self):
        """Each run that stops at the joining road ends on a post, not a
        bare tube end, and that post is out of the carriageway."""
        main, slip = self._meeting()
        pieces, stats = place_bridges([main, slip], _FlatGround(0.0))
        tubes, posts = self._split(pieces)
        assert stats["railings_left_out"] > 0                              # presence
        lanes = shapely.unary_union(self._lanes(main, slip))
        # The tube nearest each road's opening ends on a post nearer still.
        for lane in self._lanes(main, slip):
            t = min(tubes, key=lambda p: lane.distance(shapely.Point(p["x"], p["z"])))
            p = min(posts, key=lambda p: lane.distance(shapely.Point(p["x"], p["z"])))
            assert lane.distance(shapely.Point(p["x"], p["z"])) < lane.distance(
                shapely.Point(t["x"], t["z"]))
            assert not lanes.contains(shapely.Point(p["x"], p["z"]))

    def test_a_deck_passing_over_another_keeps_its_railings(self):
        main, slip = self._meeting(dy=-6.0)
        pieces, stats = place_bridges([main, slip], _FlatGround(0.0))
        assert stats["spans"] == 3                                         # presence
        assert stats["junction_spans"] == 0 and stats["railings"] == 0
        assert not any(p["path"].endswith("_Base.et") for p in pieces)

    def test_decks_apart_keep_their_railings(self):
        main = _straight_deck("trunk", (0.0, 0.0), (26.0, 0.0), 50.0)
        other = _straight_deck("trunk", (0.0, 40.0), (26.0, 40.0), 50.0)
        pieces, stats = place_bridges([main, other], _FlatGround(0.0))
        assert stats["spans"] == 2 and stats["junction_spans"] == 0
        assert {p["path"] for p in pieces if p["role"] == "span"} == {BRIDGE_DECK_NARROW_26.path}

    def test_the_base_decks_match_the_railed_ones(self):
        for key, base in BRIDGE_DECK_BASE.items():
            railed = next(d for d in BRIDGE_DECKS if d.key == key)
            assert (base.length_m, base.half_width_m, base.carriageway_m) == (
                railed.length_m, railed.half_width_m, railed.carriageway_m)
            assert base.path.endswith("_Base.et")


# ---------------------------------------------------------------------------
# The spans
# ---------------------------------------------------------------------------

class TestSpans:
    @pytest.mark.parametrize("length, wide, keys", [
        (3.9, False, ["narrow_13"]),
        (13.0, False, ["narrow_13"]),
        (24.5, False, ["narrow_26"]),
        (30.0, False, ["narrow_26", "narrow_13"]),
        (45.0, False, ["narrow_26", "narrow_26"]),
        (97.3, True, ["wide_26"] * 4),
    ])
    def test_the_span_rule(self, length, wide, keys):
        assert _span_keys(length, wide) == keys

    @pytest.mark.parametrize("window, osm_id", [
        ("rail", 986128071), ("river", 42214777), ("alongside", 158305034),
        ("stream", 1190066185),
    ])
    def test_the_deck_spans_the_way(self, transformer, window, osm_id):
        plans, _ = plan_bridges(_roads(transformer, window), transformer)
        plan = _plan(plans, osm_id)
        covered = sum(_LENGTHS[k] for k in plan.spans)
        assert plan.length_m <= covered < plan.length_m + 26.0
        # It starts before the way's first node and ends after its last.
        assert plan.joint_s[0] <= 0.0 and plan.joint_s[-1] >= plan.length_m
        # The joints are a span's length apart.
        for k, key in enumerate(plan.spans):
            chord = float(np.hypot(*(plan.joints[k + 1] - plan.joints[k])))
            assert chord == pytest.approx(_LENGTHS[key], abs=0.05)

    def test_a_wide_road_gets_the_wide_deck(self, transformer):
        plans, _ = plan_bridges(_roads(transformer, "river"), transformer)
        plan = _plan(plans, 42214777)
        expected = {BRIDGE_DECK_WIDE_26.key} if plan.wide else {
            BRIDGE_DECK_NARROW_26.key, BRIDGE_DECK_NARROW_13.key}
        assert set(plan.spans) <= expected
        assert plan.half_width_m >= plan.built_width_m / 2.0

    def test_a_way_bending_too_sharply_gets_no_deck(self, transformer):
        roads = _roads(transformer, "river")
        plans, _ = plan_bridges(roads, transformer)
        assert _plan(plans, 42214777)                                    # presence
        way = next(f for f in roads["features"] if f["properties"]["osm_id"] == 42214777)
        a = np.array(transformer.wgs84_to_local(*way["geometry"]["coordinates"][0]))
        b = np.array(transformer.wgs84_to_local(*way["geometry"]["coordinates"][-1]))
        d = (b - a) / np.hypot(*(b - a))
        n = np.array([-d[1], d[0]])
        # Out 60 m and straight back, 12 m to the side: a hairpin.
        pts = [a, a + d * 60, a + d * 66 + n * 6, a + d * 60 + n * 12, a + n * 12]
        way["geometry"]["coordinates"] = [list(transformer.local_to_wgs84(*p)) for p in pts]
        plans, stats = plan_bridges(roads, transformer)
        assert plan_for_road(plans, [42214777]) is None and stats["too_curved"] == 1

    def test_a_deck_half_off_the_map_is_not_laid(self, transformer):
        roads = _roads(transformer, "rail")
        plans, _ = plan_bridges(roads, transformer)
        assert plan_for_road(plans, [986128071]) is not None             # presence
        far = classify_road_features(
            _features(transformer, "rail", "roads"), None, "",
        )
        for f in far["features"]:
            if f["properties"].get("osm_id") == 986128071:
                lon, lat = f["geometry"]["coordinates"][-1]
                f["geometry"]["coordinates"][-1] = [lon + 0.05, lat]
        plans, stats = plan_bridges(far, transformer)
        assert plan_for_road(plans, [986128071]) is None and stats["off_terrain"] == 1


# ---------------------------------------------------------------------------
# Seated on the approaches, clear of the railway, the water kept
# ---------------------------------------------------------------------------

class TestSeating:
    @pytest.mark.parametrize("window, osm_id", [
        ("rail", 986128071), ("stream", 1190066185), ("river", 42214777),
    ])
    def test_the_deck_meets_its_approaches(self, transformer, window, osm_id):
        plans, _, bedded, stats = _seated(transformer, window)
        plan = _plan(plans, osm_id)
        assert plan.seated_a and plan.seated_b
        assert stats["bridges"]["unseated_ends"] == 0
        # The built ground at each end of the deck is the deck's drive
        # surface: no step up onto it.
        heights = TerrainHeights(bedded, CELL)
        for end, y in ((plan.joints[0], plan.joint_heights()[0]),
                       (plan.joints[-1], plan.joint_heights()[-1])):
            ground = float(heights.at(np.array([end[0]]), np.array([end[1]]))[0])
            assert abs(ground - float(y)) < 0.35, (ground, y)
        _, place_stats = place_bridges(plans, heights)
        assert place_stats["max_end_step_m"] < 0.35

    @pytest.mark.parametrize("short_m", [3.0, 0.5])
    @pytest.mark.parametrize("highway", ["secondary", "cycleway"])
    def test_the_deck_meets_its_approaches_on_a_steep_bank(self, transformer, short_m, highway):
        """Lillehammer: the water reaches the bank at the deck's end and the
        ground falls away into it. The bed fades out round water, so the
        approach's bed must still be laid in full up to the deck. A
        footway's bed is smoothed over less, so near the water it has no
        height at all."""
        own = (42214777, 100321030, 557144671)                  # the bridge, its approaches
        roads = _roads(transformer, "river", {i: {"highway": highway} for i in own})
        roads = {**roads, "features": [f for f in roads["features"] if f["properties"]["osm_id"] in own]}
        plans, _ = plan_bridges(roads, transformer)
        plan = _plan(plans, 42214777)
        x, z = _grid()
        mid = np.array(shapely.LineString(plan.line).interpolate(0.5, normalized=True).coords[0])
        r = np.hypot(x - mid[0], z - mid[1])
        # The water reaches to ``short_m`` short of the nearer end.
        radius = min(np.hypot(*(plan.line[0] - mid)), np.hypot(*(plan.line[-1] - mid))) - short_m
        water = r < radius
        ground = np.full(x.shape, PLAIN_M) - 8.0 * np.clip((radius + 15.0 - r) / 15.0, 0.0, 1.0)
        bedded, stats = build_road_bed(ground, roads, transformer, CELL, protect_mask=water, bridges=plans)
        assert plan.seated_a and plan.seated_b
        heights = TerrainHeights(bedded, CELL)
        for end, y in ((plan.line[0], plan.deck_y(0.0)), (plan.line[-1], plan.deck_y(plan.length_m)),
                       (plan.joints[0], plan.joint_heights()[0]), (plan.joints[-1], plan.joint_heights()[-1])):
            got = float(heights.at(np.array([end[0]]), np.array([end[1]]))[0])
            assert abs(got - float(y)) < 0.35, (got, float(y))
        # The water under the deck is left as it was.
        assert np.array_equal(bedded[water], ground[water])

    def test_an_approach_with_no_height_on_the_bank_is_seated_and_laid_to_the_deck(self, transformer):
        """Near the water a narrow road's bed has no height for its last few
        metres: the deck is seated on its level short of the bank, not on the
        bank, and those stations are given the bed back."""
        from types import SimpleNamespace

        plans, _ = plan_bridges(_roads(transformer, "river"), transformer)
        plan = _plan(plans, 42214777)
        s = np.arange(0.0, 41.0, 1.0)                         # arriving at the bridge's start
        piece = SimpleNamespace(
            s=s, profile=np.full(s.size, 60.0), natural=np.full(s.size, 60.0),
            valid=s < 33.0, abutment=None,                     # the last 8 m on the bank
        )
        assert _end_height(piece, at_start=False) == 60.0       # not the ground on the bank
        plan.height_a = plan.height_b = 60.0
        _hold_approach(plan, piece, at_start=False, side="a", over=-float(plan.joint_s[0]))
        assert piece.valid.all()
        assert piece.abutment[-1] and piece.abutment[s.size - 1 - 10]
        far = SimpleNamespace(**{**vars(piece), "valid": s < 25.0})   # 16 m short: not this road's
        assert _end_height(far, at_start=False) is None

    def test_an_end_with_no_road_gets_no_overhang(self, transformer):
        """With no approach to hold on it, an overhang is deck over the bank."""
        roads = _roads(transformer, "river")
        full, _, _, _ = _seated(transformer, "river")
        assert _plan(full, 42214777).joint_s[0] < -0.5                   # presence: overhangs both ends
        roads = {**roads, "features": [f for f in roads["features"] if f["properties"]["osm_id"] != 557144671]}
        plans, _ = plan_bridges(roads, transformer)
        build_road_bed(_ground("river"), roads, transformer, CELL,
                       protect_mask=_water_mask("river"), bridges=plans)
        plan = _plan(plans, 42214777)
        assert plan.seated_a and not plan.seated_b or plan.seated_b and not plan.seated_a
        bare = 0 if not plan.seated_a else -1
        assert np.hypot(*(plan.joints[bare] - plan.line[bare])) < 0.05
        held = -1 - bare
        assert np.hypot(*(plan.joints[held] - plan.line[held])) > 0.5

    def _cut_plan(self, transformer):
        roads = _roads(transformer, "river")
        plans, _ = plan_bridges(roads, transformer)
        return roads, plans, _plan(plans, 42214777)

    def test_no_ground_stands_up_through_a_deck(self, transformer, monkeypatch):
        """Owner, 2026-12-11: the ground under and round a deck is cut."""
        import services.road_bridges as rb

        roads, plans, plan = self._cut_plan(transformer)
        x, z = _grid()
        mid = np.array(shapely.LineString(plan.line).interpolate(0.5, normalized=True).coords[0])
        r = np.hypot(x - mid[0], z - mid[1])
        water = _water_mask("river")
        # The bank rises through the deck; the river itself is left low.
        ground = _ground("river") + np.where(water, 0.0, 6.0 * np.exp(-(r / 15.0) ** 2))
        bedded, stats = build_road_bed(ground, roads, transformer, CELL, protect_mask=water, bridges=plans)
        cut = stats["bridges"]
        assert cut["cut_cells"] > 0 and cut["max_cut_m"] > 4.0                 # presence
        heights = TerrainHeights(bedded, CELL)
        run = shapely.LineString(plan.joints)
        ends = np.cumsum(np.hypot(*np.diff(plan.joints, axis=0).T))
        worst, where = -np.inf, None
        for t in np.linspace(CELL, run.length - CELL, 60):             # the ends meet the road
            k = min(int(np.searchsorted(ends, t)), len(plan.joints) - 2)
            d = plan.joints[k + 1] - plan.joints[k]
            n = np.array([-d[1], d[0]]) / np.hypot(*d)
            q = np.array(run.interpolate(t).coords[0])
            y = float(plan.deck_y(t + float(plan.joint_s[0])))
            for o in np.linspace(-plan.half_width_m, plan.half_width_m, 9):
                p = q + n * o
                v = float(heights.at(np.array([p[0]]), np.array([p[1]]))[0]) - y
                if v > worst:
                    worst, where = v, (round(t, 1), round(o, 1))
        assert worst <= -0.05, (worst, where)
        # The deck still meets its approaches.
        for end, y in ((plan.joints[0], plan.joint_heights()[0]), (plan.joints[-1], plan.joint_heights()[-1])):
            got = float(heights.at(np.array([end[0]]), np.array([end[1]]))[0])
            assert abs(got - float(y)) < 0.35, (got, float(y))
        # Against the same bed with no cut: the water and the far ground as
        # they were, and nothing raised.
        monkeypatch.setattr(rb, "cut_under_decks", lambda *a, **k: {})
        uncut, _ = build_road_bed(ground, roads, transformer, CELL, protect_mask=water, bridges=plans)
        assert not np.array_equal(bedded, uncut)
        assert (bedded <= uncut + 1e-6).all()
        diff = (uncut - bedded)[water]
        assert np.array_equal(bedded[water], uncut[water]), (int((diff > 0).sum()), float(diff.max()))
        far = r > 60.0
        assert np.array_equal(bedded[far], uncut[far])

    def test_a_bank_road_by_a_deck_keeps_its_ground(self, transformer, monkeypatch):
        """A road along the river bank, under the deck, on high ground: its
        bed fades out by the water, but it is a road all the same, and the
        cut round the deck leaves it at its height."""
        import services.road_bridges as rb

        roads, plans, plan = self._cut_plan(transformer)
        water = _water_mask("river")
        x, z = _grid()
        # A point on the deck's axis on land, 3 m from the water.
        run = shapely.LineString(plan.joints)
        bank = None
        for t in np.arange(0.0, run.length, 0.5):
            q = np.array(run.interpolate(t).coords[0])
            r0, c0 = int(round((N - 1) - q[1] / CELL)), int(round(q[0] / CELL))
            if water[r0, c0]:
                bank = np.array(run.interpolate(max(t - 3.0, 0.0)).coords[0])
                break
        assert bank is not None
        u = plan.joints[-1] - plan.joints[0]
        u = u / np.hypot(*u)
        n = np.array([-u[1], u[0]])
        way = next(f for f in roads["features"] if f["properties"]["osm_id"] == 100321030)
        road = {**way, "properties": {**way["properties"], "osm_id": 8, "highway": "unclassified"},
                "geometry": {"type": "LineString", "coordinates": [
                    list(transformer.local_to_wgs84(*(bank + n * o))) for o in (-60.0, -30.0, 0.0, 30.0, 60.0)]}}
        roads = {**roads, "features": roads["features"] + [road]}
        plans, _ = plan_bridges(roads, transformer)
        r = np.hypot(x - bank[0], z - bank[1])
        ground = _ground("river") + np.where(water, 0.0, 9.0 * np.exp(-(r / 16.0) ** 2))
        bedded, stats = build_road_bed(ground, roads, transformer, CELL, protect_mask=water, bridges=plans)
        assert stats["bridges"]["cut_cells"] > 0                                # presence
        monkeypatch.setattr(rb, "cut_under_decks", lambda *a, **k: {})
        uncut, _ = build_road_bed(ground, roads, transformer, CELL, protect_mask=water, bridges=plans)
        decks = shapely.union_all([shapely.LineString(p.joints).buffer(p.half_width_m + 2.0 * CELL, cap_style=2)
                                   for p in plans if p.height_a is not None])
        cut, kept = TerrainHeights(bedded, CELL), TerrainHeights(uncut, CELL)
        checked, worst = 0, 0.0
        for o in np.arange(-25.0, 25.0, 1.0):
            q = bank + n * o
            if decks.contains(shapely.Point(*q)):
                continue
            checked += 1
            a = float(cut.at(np.array([q[0]]), np.array([q[1]]))[0])
            b = float(kept.at(np.array([q[0]]), np.array([q[1]]))[0])
            worst = max(worst, b - a)
        assert checked > 10 and worst < 0.15, (checked, worst)
        # And round the road the cut did reach (the test is not idle).
        side = bank + n * 10.0 - u * 6.0
        assert float(cut.at(np.array([side[0]]), np.array([side[1]]))[0]) < \
            float(kept.at(np.array([side[0]]), np.array([side[1]]))[0]) - 0.3

    @staticmethod
    def _cut_over_the_whole_box(ground, plans, beds, size, natural=None):
        """``cut_under_decks`` as it was: the floor under the kept beds from
        one grey dilation of the whole box round every cut, and every cell
        of that box raised to it."""
        import math

        from scipy import ndimage

        import services.road_bridges as rb
        from config.bridges import (
            BRIDGE_CUT_END_RISE, BRIDGE_CUT_REACH_M, BRIDGE_CUT_SIDE_SLOPE, BRIDGE_GROUND_UNDER_DECK_M,
        )

        limit = np.full(ground.shape, np.inf, dtype=np.float32)
        foot = np.zeros(ground.shape, dtype=bool)
        for plan, window, s, d, past in rb._deck_cells(plans, ground.shape, size, BRIDGE_CUT_REACH_M):
            cap = (plan.deck_y(s) - BRIDGE_GROUND_UNDER_DECK_M + d / BRIDGE_CUT_SIDE_SLOPE
                   + past * BRIDGE_CUT_END_RISE)
            apply = d <= BRIDGE_CUT_REACH_M
            part = limit[window]
            part[apply] = np.minimum(part[apply], cap[apply])
            foot[window] |= d <= 0.0
            rb._cut_for_what_passes_under(part, plan, window, d <= 0.0, s, ground.shape, size,
                                          None if natural is None else natural[window])
        over = ground > limit
        if over.any():
            cell = size[0] / (ground.shape[1] - 1)
            r = int(math.ceil(BRIDGE_CUT_REACH_M / cell))
            rows, cols = np.nonzero(over)
            r0, r1 = max(rows.min() - r, 0), min(rows.max() + r + 1, ground.shape[0])
            c0, c1 = max(cols.min() - r, 0), min(cols.max() + r + 1, ground.shape[1])
            box = (slice(r0, r1), slice(c0, c1))
            src = np.where(beds[box], ground[box], -np.inf).astype(np.float32)
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            drop = (np.hypot(yy, xx) * cell / BRIDGE_CUT_SIDE_SLOPE).astype(np.float32)
            drop[np.hypot(yy, xx) > r] = np.inf
            floor = ndimage.grey_dilation(src, structure=-drop, mode="constant", cval=-np.inf)
            sub = limit[box]
            keep = ~foot[box]
            sub[keep] = np.maximum(sub[keep], floor[keep])
            over = ground > limit
        if not over.any():
            return {"cut_cells": 0, "max_cut_m": 0.0}
        cut = float(np.max(ground[over] - limit[over]))
        ground[over] = limit[over].astype(ground.dtype)
        return {"cut_cells": int(over.sum()), "max_cut_m": cut}

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_the_floor_at_the_cut_cells_gives_the_whole_box_cut(self, transformer, dtype):
        """The embankment floor under kept beds is read at the cells the cut
        reaches only (services.utils.tiles.grey_dilation_at). The ground
        that comes out is the whole-box filter's, cell for cell."""
        from services.road_bridges import cut_under_decks

        roads, plans, plan = self._cut_plan(transformer)
        build_road_bed(_ground("river"), roads, transformer, CELL, protect_mask=_water_mask("river"), bridges=plans)
        top = float(np.max(plan.joint_heights()))
        rng = np.random.default_rng(7)
        ground = (top + 30.0 + rng.normal(0.0, 3.0, (N, N))).astype(dtype)
        x, z = _grid()
        d = shapely.distance(shapely.LineString(plan.joints),
                             shapely.points(x.ravel(), z.ravel())).reshape(x.shape) - plan.half_width_m
        # Beds beside the deck, under it and scattered: some hold the cut
        # up, some are cut themselves (and are still read as they were).
        beds = ((d > 5.0) & (d < 9.0)) | (rng.random((N, N)) > 0.995) | ((d < -1.0) & (rng.random((N, N)) > 0.7))
        natural = (ground - rng.uniform(0.0, 40.0, (N, N))).astype(dtype)

        for nat in (None, natural):
            got_ground, want_ground = ground.copy(), ground.copy()
            got = cut_under_decks(got_ground, [plan], beds, SIZE, natural=nat)
            want = self._cut_over_the_whole_box(want_ground, [plan], beds, SIZE, natural=nat)
            assert want["cut_cells"] > 1000 and want["max_cut_m"] > 10.0          # presence
            cut = want_ground != ground
            assert (cut & beds).any() and (cut & ~beds).any()
            # The floor under the beds holds some of it up.
            bare = ground.copy()
            assert self._cut_over_the_whole_box(bare, [plan], np.zeros_like(beds), SIZE, natural=nat) != want
            assert got == want and type(got["max_cut_m"]) is type(want["max_cut_m"])
            assert got_ground.dtype == want_ground.dtype
            np.testing.assert_array_equal(got_ground, want_ground)

    def test_nothing_over_a_limit_nothing_cut(self, transformer):
        from services.road_bridges import cut_under_decks

        roads, plans, plan = self._cut_plan(transformer)
        build_road_bed(_ground("river"), roads, transformer, CELL, protect_mask=_water_mask("river"), bridges=plans)
        low = np.full((N, N), float(np.min(plan.joint_heights())) - 50.0, dtype=np.float32)
        ground = low.copy()
        assert cut_under_decks(ground, [plan], np.zeros((N, N), dtype=bool), SIZE) == {"cut_cells": 0, "max_cut_m": 0.0}
        np.testing.assert_array_equal(ground, low)

    def test_the_cut_slopes_out_and_leaves_beds_and_far_ground(self, transformer):
        """The cut itself: 0.1 m under the drive surface under the deck, a
        1:1.5 slope up round it, nothing past the reach, no bed touched."""
        from config.bridges import BRIDGE_CUT_REACH_M, BRIDGE_CUT_SIDE_SLOPE, BRIDGE_GROUND_UNDER_DECK_M
        from services.road_bridges import cut_under_decks

        roads, plans, plan = self._cut_plan(transformer)
        build_road_bed(_ground("river"), roads, transformer, CELL, protect_mask=_water_mask("river"), bridges=plans)
        top = float(np.max(plan.joint_heights()))
        ground = np.full((N, N), top + 30.0, dtype=np.float32)
        beds = np.zeros((N, N), dtype=bool)
        x, z = _grid()
        pts = shapely.points(x.ravel(), z.ravel())
        d = shapely.distance(shapely.LineString(plan.joints), pts).reshape(x.shape) - plan.half_width_m
        u0 = plan.joints[-1] - plan.joints[0]
        left = (u0[0] * (z - plan.joints[0][1]) - u0[1] * (x - plan.joints[0][0])) > 0.0
        beside = (d > 6.0) & (d < 8.0) & left                  # a road on one side
        beds[beside] = True
        out = ground.copy()
        got = cut_under_decks(out, [plan], beds, SIZE)
        assert got["cut_cells"] > 0                                            # presence
        under = shapely.contains_xy(shapely.LineString(plan.joints).buffer(plan.half_width_m - 0.5, cap_style=2),
                                    x, z)
        s_at = shapely.line_locate_point(shapely.LineString(plan.joints), pts).reshape(x.shape)
        surface = plan.deck_y(s_at + float(plan.joint_s[0]))
        assert under.any() and (out[under] <= surface[under] - BRIDGE_GROUND_UNDER_DECK_M + 0.02).all()
        assert np.array_equal(out[beside], ground[beside])                     # beds kept
        past = d > BRIDGE_CUT_REACH_M + 4.0
        assert np.array_equal(out[past], ground[past])                         # reach
        ring = (d > 11.0) & (d < 13.0) & ~left
        assert ring.any()
        rise = out[ring] - (np.min(out[under]))
        # 1:1.5 from the footprint's edge, 1.5 cells out: the ring is at
        # least 10.5-ish m from the footprint, so well under its full height
        # but well above the deck.
        assert (rise > 9.0 / BRIDGE_CUT_SIDE_SLOPE - 1.0).all()
        assert (out[ring] < ground[ring]).all()
        assert (out <= ground).all()
        # Past the deck's end, along the road, the cut stops sooner than
        # beside it: an approach is not left on a ridge.
        end, before = plan.joints[-1], plan.joints[-2]
        u = (end - before) / np.hypot(*(end - before))
        nrm = np.array([-u[1], u[0]])
        if left[int(round((N - 1) - (end + nrm)[1] / CELL)), int(round((end + nrm)[0] / CELL))]:
            nrm = -nrm                                          # the side with no road
        edge = plan.half_width_m + 1.5 * CELL
        ahead = end + u * 6.0 + nrm * 2.0
        aside = end - u * 3.0 + nrm * (edge + 6.0)

        bare = ground.copy()
        cut_under_decks(bare, [plan], np.zeros_like(beds), SIZE)              # no road round it

        def at(p):
            return bare[int(round((N - 1) - p[1] / CELL)), int(round(p[0] / CELL))]

        assert at(ahead) > at(aside) + 3.0, (at(ahead), at(aside))
        # Beside the road the cut keeps, an embankment down from its edge,
        # not a cliff: 2-4 m out from it, no more than 1:1.5 below it.
        outer = (d > 9.5) & (d < 12.0) & left & (d < BRIDGE_CUT_REACH_M)
        assert outer.any()
        from scipy import ndimage

        to_bed = ndimage.distance_transform_edt(~beds) * CELL
        below = top + 30.0 - out[outer]
        assert (below <= to_bed[outer] / BRIDGE_CUT_SIDE_SLOPE + 0.01).all(), float(below.max())
        inner = (d > 2.0) & (d < 4.5) & left
        assert (out[inner] < ground[inner] - 1.0).all()                       # still cut there

    def test_the_plots_keep_off_the_decks(self, transformer):
        """The building plots levelled after the bed leave the cut alone."""
        import inspect

        import services.heightmap_generator as hg
        from services.road_bridges import deck_footprints

        roads, plans, plan = self._cut_plan(transformer)
        build_road_bed(_ground("river"), roads, transformer, CELL, protect_mask=_water_mask("river"), bridges=plans)
        mask = deck_footprints(plans, (N, N), SIZE)
        x, z = _grid()
        inside = shapely.contains_xy(shapely.LineString(plan.joints).buffer(plan.half_width_m, cap_style=2), x, z)
        assert inside.any() and mask[inside].all()                              # presence
        assert not mask[~shapely.contains_xy(
            shapely.LineString(plan.joints).buffer(plan.half_width_m + 2.0 * CELL), x, z)].any()
        src = inspect.getsource(hg)
        assert "deck_footprints(bridges, elevation.shape" in src
        assert "street_bed = decks if street_bed is None else (street_bed | decks)" in src

    def test_a_road_passing_through_the_end_seats_it_and_is_not_under_it(self, transformer):
        """The network snaps a side road's end onto the middle of the road
        it meets: the bridge way then ends on a road that runs on."""
        roads = _roads(transformer, "rail")
        bridge = next(f for f in roads["features"] if f["properties"]["osm_id"] == 986128071)
        b = bridge["geometry"]["coordinates"][-1]
        bx, bz = transformer.wgs84_to_local(*b)
        feats = [f for f in roads["features"] if f["properties"]["osm_id"] != 828544515]
        assert len(feats) == len(roads["features"]) - 1                 # the approach is gone
        through = dict(next(f for f in feats if f["properties"]["osm_id"] == 828544514))
        through = {**through, "properties": {**through["properties"], "osm_id": 1},
                   "geometry": {"type": "LineString", "coordinates": [
                       list(transformer.local_to_wgs84(bx - 60.0, bz + 30.0)), list(b),
                       list(transformer.local_to_wgs84(bx + 60.0, bz - 30.0))]}}
        roads = {**roads, "features": feats + [through]}
        plans, _ = plan_bridges(roads, transformer)
        bedded, _ = build_road_bed(_ground("rail"), _with(roads, _rail_bed(transformer, "rail")),
                                   transformer, CELL, bridges=plans)
        plan = _plan(plans, 986128071)
        assert plan.seated_a and plan.seated_b
        assert [u["kind"] for u in plan.under] == ["rail"]
        # The deck stops on the road running through its end (no overhang
        # out over that road's verge), and meets the ground there.
        assert math.hypot(*(plan.joints[-1] - np.array([bx, bz]))) < 1.0
        assert math.hypot(*(plan.joints[0] - plan.line[0])) > 2.0
        _, place_stats = place_bridges(plans, TerrainHeights(bedded, CELL))
        assert place_stats["max_end_step_m"] < 0.35

    def test_a_short_way_does_not_tilt_its_span(self, transformer):
        # 1190066185 is 3.9 m long under a 13 m span: the heights its roads
        # arrive at are the span's ends, not its nodes'.
        plans, _, _, _ = _seated(transformer, "stream")
        plan = _plan(plans, 1190066185)
        ys = plan.joint_heights()
        assert plan.length_m < 5.0 and plan.spans == [BRIDGE_DECK_NARROW_13.key]
        assert ys[0] == pytest.approx(plan.height_a) and ys[-1] == pytest.approx(plan.height_b)

    def test_the_approaches_climb_at_most_six_percent(self, transformer):
        plans, _, bedded, _ = _seated(transformer, "rail")
        plan = _plan(plans, 986128071)
        assert plan.lift_m > 1.0                                        # presence
        roads = _roads(transformer, "rail")
        plain, _ = build_road_bed(
            _ground("rail"), _with(roads, _rail_bed(transformer, "rail")), transformer, CELL,
        )
        ends = {tuple(np.round(plan.line[0], 1)), tuple(np.round(plan.line[-1], 1))}
        checked = 0
        for line in _shapes("rail", "roads", lambda p: p["bridge"] != "yes"):
            coords = np.asarray(line.coords)
            for end, step in ((coords[0], 1), (coords[-1], -1)):
                if tuple(np.round(end, 1)) not in ends:
                    continue
                path = line if step == 1 else shapely.LineString(coords[::-1])
                t = np.arange(0.0, min(path.length, 160.0), 2.0)
                pts = np.array([path.interpolate(v).coords[0] for v in t])
                held = np.abs(np.diff(sample_surface_local(bedded, pts[:, 0], pts[:, 1], SIZE))) / 2.0
                own = np.abs(np.diff(sample_surface_local(plain, pts[:, 0], pts[:, 1], SIZE))) / 2.0
                # Beyond the deck's overhang the road climbs to it at no
                # more than the ramp's grade, or its own where that is steeper.
                beyond = t[1:] > 10.0
                assert (held[beyond] <= np.maximum(own[beyond], BRIDGE_RAMP_GRADE) + 0.02).all(), (
                    held[beyond].max())
                checked += 1
        assert checked == 2

    def test_the_deck_clears_the_wire_over_the_railway(self, transformer):
        plans, _, bedded, stats = _seated(transformer, "rail")
        plan = _plan(plans, 986128071)
        assert stats["bridges"]["over_rail"] == 1
        under = [u for u in plan.under if u["kind"] == "rail"]
        assert len(under) == 1
        s = under[0]["s"]
        # Where the track is under the deck.
        run = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(plan.joints, axis=0).T))])
        at = s - plan.joint_s[0]
        x = float(np.interp(at, run, plan.joints[:, 0]))
        z = float(np.interp(at, run, plan.joints[:, 1]))
        track = float(sample_surface_local(bedded, [x], [z], SIZE)[0])
        underside = float(plan.deck_y(s)) - BRIDGE_DECK_DEPTH_M
        assert underside - track >= BRIDGE_RAIL_CLEARANCE_M - 0.25, (underside, track)
        # Without the lift the deck would be in the wire: the guard has
        # something to guard.
        assert underside - plan.lift_m - track < BRIDGE_RAIL_CLEARANCE_M

    def test_a_bridge_over_water_keeps_the_water_carved(self, transformer):
        plans, _, bedded, _ = _seated(transformer, "river")
        plan = _plan(plans, 42214777)
        water = _water_mask("river")
        assert water.any()                                              # presence
        # The deck crosses the water.
        x, z = _grid()
        line = shapely.LineString(plan.joints)
        near = shapely.distance(line, shapely.points(x.ravel(), z.ravel())).reshape(x.shape) < 6.0
        assert (near & water).any()
        assert np.array_equal(bedded[water], _ground("river")[water])
        # And the deck is above it.
        assert min(plan.height_a, plan.height_b) > float(bedded[near & water].max())

    def test_pillars_stand_under_the_joints_of_a_long_bridge(self, transformer):
        plans, _, bedded, _ = _seated(transformer, "river")
        plan = _plan(plans, 42214777)
        assert len(plan.spans) >= 3
        pieces, stats = place_bridges(plans, TerrainHeights(bedded, CELL))
        pillars = [p for p in pieces if p["role"] == "pillar"]
        assert stats["pillar_joints"] >= 1 and pillars
        guid = (BRIDGE_PILLAR_WIDE if plan.wide else BRIDGE_PILLAR_NARROW).guid
        assert {p["guid"] for p in pillars if math.hypot(
            p["x"] - plan.joints[1][0], p["z"] - plan.joints[1][1]) < 3.0} <= {guid}
        # None under the joints at the ends.
        for end in (plan.joints[0], plan.joints[-1]):
            assert all(math.hypot(p["x"] - end[0], p["z"] - end[1]) > 3.0 for p in pillars)


# ---------------------------------------------------------------------------
# No pipes under a deck
# ---------------------------------------------------------------------------

class TestNoCulvertUnderADeck:
    def test_the_path_over_the_stream_gets_no_pipes(self, transformer):
        water = _features(transformer, "stream", "water")
        # Without its bridge tag the path crosses the stream on the ground,
        # and gets a pipe chain there.
        plain = _roads(transformer, "stream", {1190066185: {"bridge": "no"}})
        before = find_stream_crossings(plain, water, transformer)
        bridged = _roads(transformer, "stream")
        after = find_stream_crossings(bridged, water, transformer)
        assert len(before) == len(after) + 1
        plans, _ = plan_bridges(bridged, transformer)
        lost = [c for c in before if not any(
            math.hypot(c["x"] - a["x"], c["z"] - a["z"]) < 0.5 for a in after)]
        assert len(lost) == 1
        # And the deck lies over that very spot.
        kept, dropped = drop_crossings_under(lost, plans)
        assert dropped == 1 and kept == []

    def test_a_path_bridge_gets_neither_deck_nor_pipes(self, transformer):
        """#601 (owner, 2026-12-17, "Ingen bro alls"): the stream window's
        path, read as the path it is, gets no deck; nor a pipe chain, as it
        is still a bridge way: it crosses the stream as the ground lies."""
        water = _features(transformer, "stream", "water")
        roads = _roads(transformer, "stream", {1190066185: {"highway": "path"}})
        plans, stats = plan_bridges(roads, transformer)
        assert stats["ways"] >= 1                                        # presence
        assert plan_for_road(plans, [1190066185]) is None and stats["footpaths"] == 1
        decked = find_stream_crossings(_roads(transformer, "stream"), water, transformer)
        assert len(find_stream_crossings(roads, water, transformer)) == len(decked)

    def test_a_crossing_under_a_deck_is_dropped(self, transformer):
        plans, _ = plan_bridges(_roads(transformer, "river"), transformer)
        plan = _plan(plans, 42214777)
        mid = plan.joints[len(plan.joints) // 2]
        under = {"x": float(mid[0]), "z": float(mid[1])}
        away = {"x": float(mid[0]) + 100.0, "z": float(mid[1]) + 100.0}
        kept, dropped = drop_crossings_under([under, away], plans)
        assert dropped == 1 and kept == [away]


    def test_no_pipe_is_written_under_a_deck(self, transformer, monkeypatch):
        import services.culverts as culverts

        plans, _, bedded, _ = _seated(transformer, "river")
        plan = _plan(plans, 42214777)
        mid = plan.joints[len(plan.joints) // 2]
        end = plan.joints[0] - (plan.joints[1] - plan.joints[0]) / 26.0 * 3.0   # 3 m past the end
        pipe = lambda x, z: {"x": float(x), "y": 0.0, "z": float(z), "yaw": 0.0}
        monkeypatch.setattr(culverts, "place_culverts", lambda e, h: (
            [pipe(*mid), pipe(*end)], {"with_pipes": 1, "entrances": 1, "no_ditch": 0, "off_terrain": 0}))
        monkeypatch.setattr(culverts, "place_stream_culverts", lambda c, h: (
            [pipe(*mid)], {"stream_pipes": 1, "crossings": 1}))
        gen = TestRoadsLayer()._generator(transformer, plans, bedded)
        gen.ditch_entrances = [{"x": 0.0, "z": 0.0}]
        lines = gen._generate_culverts()
        assert len(lines) == 1 and f"coords {end[0]:.3f}" in lines[0]


# ---------------------------------------------------------------------------
# The road's spline on the deck
# ---------------------------------------------------------------------------

class TestSplineOnTheDeck:
    def _points(self, plans, bedded, osm_id):
        """The bridge way's centre line with the built ground's heights, as
        the roads layer samples it before the hold."""
        plan = _plan(plans, osm_id)
        xs = np.linspace(plan.line[0][0], plan.line[-1][0], 12)
        zs = np.linspace(plan.line[0][1], plan.line[-1][1], 12)
        ys = sample_surface_local(bedded, xs, zs, SIZE)
        return plan, [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in zip(xs, ys, zs)]

    def test_the_road_is_held_just_under_the_deck(self, transformer):
        plans, _, bedded, _ = _seated(transformer, "rail")
        plan, points = self._points(plans, bedded, 986128071)
        # Draped, the road dives into the cutting.
        mid = points[len(points) // 2]
        assert float(plan.deck_y(plan.length_m / 2)) - mid["y"] > 3.0  # presence
        held, n = hold_on_decks(points, plans, plan)
        assert n >= len(points)
        for p in held:
            s, dist = _closest_s(plan, p)
            assert dist <= plan.half_width_m
            assert p["y"] == pytest.approx(float(plan.deck_y(s)) - BRIDGE_ROAD_BELOW_DECK_M, abs=0.05)

    def test_a_road_under_the_deck_is_not_lifted_onto_it(self, transformer):
        plans, _, bedded, _ = _seated(transformer, "rail")
        plan = _plan(plans, 986128071)
        # A line under the deck, along the cutting, at the ground's height.
        mid = plan.joints.mean(axis=0)
        normal = np.array([-(plan.joints[-1] - plan.joints[0])[1], (plan.joints[-1] - plan.joints[0])[0]])
        normal /= np.hypot(*normal)
        pts = []
        for t in np.linspace(-20, 20, 9):
            x, z = mid + normal * t
            pts.append({"x": float(x), "y": float(sample_surface_local(bedded, [x], [z], SIZE)[0]), "z": float(z)})
        held, n = hold_on_decks(pts, plans, None)
        assert n == 0 and [p["y"] for p in held] == [p["y"] for p in pts]


    def test_no_point_crowds_the_deck_edge(self, transformer):
        """E2E 2026-12-14 (ESOK2, road 61): a point 0.97 m before the deck
        edge, then the edge, then one 0.5 m inside: that spline alone crashed
        Workbench 4 times in 5. No two points closer than the minimum gap."""
        from shapely.geometry import Point

        from services.road_bridges import _MIN_POINT_GAP_M, _footprint

        plans, _, bedded, _ = _seated(transformer, "rail")
        plan = _plan(plans, 986128071)
        a, b = np.asarray(plan.joints[0], float), np.asarray(plan.joints[-1], float)
        u = (b - a) / np.hypot(*(b - a))
        foot = _footprint(plan)
        edge = next(t for t in np.arange(-30.0, 30.0, 0.01) if foot.contains(Point(*(a + u * t))))
        ts = [-120.0, -60.0, edge - 0.97, edge + 0.3, (edge + plan.length_m) / 2]
        pts = []
        for t in ts:
            x, z = a + u * t
            pts.append({"x": float(x), "y": float(sample_surface_local(bedded, [x], [z], SIZE)[0]), "z": float(z)})
        held, n = hold_on_decks(pts, plans, plan)
        assert n >= 2                                                    # presence first
        gaps = [math.hypot(q["x"] - p["x"], q["z"] - p["z"]) for p, q in zip(held, held[1:])]
        assert min(gaps) >= _MIN_POINT_GAP_M - 1e-6, gaps
        assert held[0] == pts[0] and held[-1]["x"] == pytest.approx(pts[-1]["x"])
        # The road still goes under the deck at its end.
        inside = [p for p in held if foot.contains(Point(p["x"], p["z"]))]
        assert inside and all(
            p["y"] == pytest.approx(float(plan.deck_y(_closest_s(plan, p)[0])) - BRIDGE_ROAD_BELOW_DECK_M, abs=0.05)
            for p in inside if foot.buffer(-0.05).contains(Point(p["x"], p["z"])))


def _closest_s(plan, p):
    from services.road_bridges import _run_projection

    return _run_projection(plan, p["x"], p["z"])


# ---------------------------------------------------------------------------
# The roads layer
# ---------------------------------------------------------------------------

class TestRoadsLayer:
    def _generator(self, transformer, plans, bedded, road_data=None):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="BridgeTest",
            metadata={
                "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
                "elevation": {"min_elevation_m": float(bedded.min()), "max_elevation_m": float(bedded.max())},
            },
            road_data=road_data or {"roads": []},
            transformer=transformer,
            elevation_array=bedded,
            road_bridges=plans,
            road_bridge_plan_stats={"ways": len(plans), "shared": 0, "off_terrain": 0},
            road_bridge_seat_stats={},
        )
        gen._reset_naming_state()
        return gen

    def test_the_spans_are_written_with_their_guids(self, transformer):
        plans, _, bedded, _ = _seated(transformer, "river")
        gen = self._generator(transformer, plans, bedded)
        lines = gen._generate_bridges()
        assert lines and not gen.bridges_failed
        spans = sum(len(p.spans) for p in plans)
        decks = [ln for ln in lines if "| bridge span" in ln]
        assert len(decks) == spans
        for deck in BRIDGE_DECKS:
            for ln in lines:
                if deck.path in ln:
                    assert ln.startswith(f'SCR_DestructibleBuildingEntity : "{{{deck.guid}}}{deck.path}"')
        assert all("\n angles " in ln for ln in lines)
        summary = gen.bridge_summary()
        assert summary["spans"] == spans and summary["decks"] == len(plans)

    def test_the_roads_layer_carries_the_decks_and_holds_the_road(self, transformer):
        from services.road_processor import process_roads

        plans, _, bedded, _ = _seated(transformer, "rail")
        plan = _plan(plans, 986128071)
        road_data = process_roads(_features(transformer, "rail", "roads"), "SE")
        gen = self._generator(transformer, plans, bedded, road_data)
        layer = gen._generate_roads_layer()
        deck = BRIDGE_DECK_NARROW_26
        assert f'"{{{deck.guid}}}{deck.path}"' in layer
        assert gen.road_points_on_decks > 0
        # Every point written on the deck, of the spline and of the built
        # RoadEntity alike, is just under its drive surface, not down in
        # the cutting.
        on = 0
        for block in layer.split("SplineShapeEntity ")[1:]:
            ox, oy, oz = (float(v) for v in re.search(r"\n coords (\S+) (\S+) (\S+)", block).groups())
            for px, py, pz in re.findall(r"Position (\S+) (\S+) (\S+)", block):
                p = {"x": ox + float(px), "y": oy + float(py), "z": oz + float(pz)}
                s, dist = _closest_s(plan, p)
                if dist <= plan.half_width_m - 0.5 and plan.joint_s[0] + 0.5 <= s <= plan.joint_s[-1] - 0.5:
                    assert p["y"] == pytest.approx(
                        float(plan.deck_y(s)) - BRIDGE_ROAD_BELOW_DECK_M, abs=0.05), p
                    on += 1
        assert on >= 4

    def test_no_road_flatter_reaches_under_a_deck(self, transformer):
        """#386: Workbench's road flatter fills the cut under a deck back up
        whenever a road is rebuilt: the bridge way's own road (up to 16 m,
        Rust importer, v1.36) and the approach roads beside it whose flatter
        reaches under the deck (up to 9.6 m once the bridge roads were off).
        Every road part whose flatter reaches a deck carries
        AdjustHeightMap 0 and is counted as such. Since #632 every other
        road carries it too (the heightmap has their bed), so the count of
        deck parts is checked against the flatter's reach, not the line."""
        from shapely.geometry import LineString
        from shapely.ops import unary_union

        from config.roads import ROAD_FLATTER_MARGIN_M, ROAD_PREFAB_GEOMETRY
        from services.road_bridges import _footprint
        from services.road_processor import process_roads

        plans, _, bedded, _ = _seated(transformer, "rail")
        fc = _features(transformer, "rail", "roads")
        bridges = {f["properties"]["osm_id"] for f in FIXTURE["windows"]["rail"]["roads"]
                   if f["properties"].get("bridge") not in (None, "no")}
        road_data = process_roads(fc, "SE")
        assert any(r["is_bridge"] for r in road_data["roads"])            # presence
        gen = self._generator(transformer, plans, bedded, road_data)
        layer = gen._generate_roads_layer()
        blocks = {b.split(" ", 1)[0]: b for b in layer.split("SplineShapeEntity ")[1:]}
        decks = unary_union([_footprint(p) for p in plans if p.height_a is not None])
        off = on = beside = 0
        assert gen.road_splines                                           # presence
        for spline in gen.road_splines:
            block = blocks[spline["entity"]]
            ox, oz = (float(v) for v in re.search(r"\n coords (\S+) \S+ (\S+)", block).groups())
            pts = [(ox + float(x), oz + float(z))
                   for x, _, z in re.findall(r"ShapePoint sp_\d+ \{\n\s+Position (\S+) (\S+) (\S+)", block)]
            assert len(pts) >= 2                                          # presence
            geo = ROAD_PREFAB_GEOMETRY[spline["prefab"]]
            width = float(spline["road_width_m"] or geo["width"])
            reach = width / 2 + geo["falloff_start"] + geo["falloff"] + ROAD_FLATTER_MARGIN_M
            reaches = LineString(pts).buffer(reach).intersects(decks)
            # No part whose flatter reaches a deck keeps the flatter.
            assert not (reaches and spline["adjust_height_map"]), spline["entity"]
            if reaches:
                off += 1
                # The approaches 828544515 and 986128070 end where the
                # bridge way does: never on the deck, but under its reach.
                beside += spline["osm_id"] not in bridges
            else:
                on += 1
            if not spline["adjust_height_map"]:
                # Inside the generator, before RoadWidth and the built road,
                # the order Workbench saves them in.
                gen_block = block.split("RoadGeneratorEntity", 1)[1]
                assert len(re.findall(r"\n   AdjustHeightMap 0\n", gen_block)) == 1
                ahm = gen_block.index("AdjustHeightMap")
                for later in ("RoadWidth", "RoadEntity"):
                    if later in gen_block:
                        assert ahm < gen_block.index(later)
            else:
                assert "AdjustHeightMap" not in block
        assert off and on and beside                                      # all three kinds present
        assert gen.roads_near_decks_unflattened == beside
        assert gen.roads_on_decks_unflattened == off
        assert gen.bridge_summary()["roads_unflattened"] == off

    def test_without_decks_no_road_is_counted_beside_a_deck(self, transformer):
        from services.road_processor import process_roads

        _, _, bedded, _ = _seated(transformer, "rail")
        road_data = process_roads(_features(transformer, "rail", "roads"), "SE")
        gen = self._generator(transformer, [], bedded, road_data)
        layer = gen._generate_roads_layer()
        assert gen.road_splines                                          # presence
        assert gen.roads_on_decks_unflattened == 0
        assert gen.roads_near_decks_unflattened == 0
        assert gen.bridge_summary()["roads_unflattened"] == 0
        # #632: a bridge way that got no deck has no bed in the heightmap
        # (the bed step leaves structures out), so it keeps its prefab's
        # flatter; every other road is written with AdjustHeightMap 0.
        blocks = {b.split(" ", 1)[0]: b for b in layer.split("SplineShapeEntity ")[1:]}
        bridge_ways = {r["osm_id"] for r in road_data["roads"] if r["is_bridge"]}
        kept = [s for s in gen.road_splines if s["adjust_height_map"]]
        assert kept and len(kept) < len(gen.road_splines)                # both kinds present
        for spline in gen.road_splines:
            on_bridge = spline["osm_id"] in bridge_ways
            assert spline["adjust_height_map"] is on_bridge, spline["entity"]
            assert ("AdjustHeightMap 0" in blocks[spline["entity"]]) is not on_bridge
        assert gen.roads_flatter_kept == len(kept)
        assert gen.roads_flatter_off == len(gen.road_splines) - len(kept)

    def test_trees_keep_off_the_decks(self, transformer):
        from shapely.geometry import Point

        plans, _, bedded, _ = _seated(transformer, "river")
        plan = _plan(plans, 42214777)
        gen = self._generator(transformer, plans, bedded)
        gen._reset_tree_state()
        assert gen._generate_bridges()                                   # presence
        k = len(plan.joints) // 2
        a, b = plan.joints[k - 1], plan.joints[k]
        d = (b - a) / np.hypot(*(b - a))
        edge = (a + b) / 2 + np.array([-d[1], d[0]]) * (plan.half_width_m + 1.0)
        assert any(g.contains(Point(*edge)) for g in gen._clear_ground)

    def test_an_unseated_deck_is_not_written(self, transformer):
        plans, _ = plan_bridges(_roads(transformer, "rail"), transformer)
        assert plans and plans[0].height_a is None                      # never seated
        gen = self._generator(transformer, plans, _ground("rail"))
        assert gen._generate_bridges() == []
        assert gen.bridge_summary()["unseated"] == len(plans)

    def test_a_failure_costs_the_decks_only(self, transformer, monkeypatch):
        import services.road_bridges as rb

        plans, _, bedded, _ = _seated(transformer, "rail")
        gen = self._generator(transformer, plans, bedded)
        assert gen._generate_bridges()                                  # presence

        def boom(*_a, **_k):
            raise RuntimeError("boom")

        monkeypatch.setattr(rb, "place_bridges", boom)
        assert gen._generate_bridges() == [] and gen.bridges_failed

    def test_the_run_is_flagged_when_they_fail(self):
        from services.map_generator import note_bridges

        class Job:
            def __init__(self):
                self.degradations = []
                self.logs = []

            def add_log(self, text, level="info"):
                self.logs.append(text)

        job, metadata = Job(), {}
        note_bridges(job, metadata, {"bridge_ways": 0, "failed": False})
        assert metadata == {} and job.logs == []
        note_bridges(job, metadata, {
            "bridge_ways": 2, "decks": 1, "spans": 2, "pillars": 1, "shared_ways": 1,
            "lifted": 1, "max_lift_m": 3.2, "off_terrain": 0, "unseated": 0, "failed": False,
        })
        assert metadata["bridges"]["spans"] == 2 and job.degradations == []
        assert "2 span(s)" in job.logs[-1]
        note_bridges(job, metadata, {"bridge_ways": 2, "failed": True})
        assert [d["key"] for d in job.degradations] == ["road_bridges_unavailable"]

    def test_deck_ends_off_the_ground_are_told(self):
        from services.map_generator import note_bridges
        from services.setup_guide_generator import SetupGuideGenerator

        summary = {"bridge_ways": 3, "decks": 3, "spans": 4, "pillars": 1, "shared_ways": 0,
                   "lifted": 0, "off_terrain": 0, "unseated": 0, "ends_off": 2, "failed": False}

        class Job:
            degradations: list = []
            logs: list = []

            def add_log(self, text, level="info"):
                self.logs.append(text)

        job = Job()
        note_bridges(job, {}, summary)
        assert "2 deck end(s) more than 0.35 m off the ground" in job.logs[-1]
        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.bridges = summary
        guide._ditch_note = guide._stream_crossing_note = lambda: ""
        assert "2 deck end(s) lie more than 0.35 m off the ground" in guide._bridge_note()
        guide.bridges = {**summary, "ends_off": 0}
        assert "off the ground" not in guide._bridge_note()

    def test_the_ground_cut_is_told(self):
        from services.import_manifest import _road_bridges
        from services.map_generator import note_bridges
        from services.setup_guide_generator import SetupGuideGenerator

        summary = {"bridge_ways": 3, "decks": 3, "spans": 4, "pillars": 1, "shared_ways": 0,
                   "lifted": 0, "off_terrain": 0, "unseated": 0, "ends_off": 0,
                   "ground_cut_cells": 120, "max_ground_cut_m": 4.5, "failed": False}

        class Job:
            degradations: list = []
            logs: list = []

            def add_log(self, text, level="info"):
                self.logs.append(text)

        job = Job()
        note_bridges(job, {}, summary)
        assert "ground cut under the decks on 120 vertices, up to 4.5 m" in job.logs[-1]
        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.bridges = summary
        guide._ditch_note = guide._stream_crossing_note = lambda: ""
        assert "120 heightmap vertices, up to 4.5 m" in guide._bridge_note()
        block = _road_bridges(summary)
        assert block["detected"] and block["ground_cut_cells"] == 120
        assert _road_bridges(None) == {"detected": False}
        assert _road_bridges({"bridge_ways": 0}) == {"detected": False}


# ---------------------------------------------------------------------------
# The paint
# ---------------------------------------------------------------------------

class TestNoRoadPaintUnderADeck:
    def test_the_ground_under_a_bridge_is_not_painted(self, tmp_path):
        from tests.test_railways import _fc, _lat, _lng, _masks

        def way(r0, r1, **tags):
            props = {"highway": "residential", "surface": "asphalt"}
            props.update(tags)
            return {"type": "Feature", "properties": props, "geometry": {
                "type": "LineString", "coordinates": [[_lng(256), _lat(r0)], [_lng(256), _lat(r1)]]}}

        osm = {"roads": _fc(way(60, 200), way(200, 340, bridge="yes")), "forests": _fc(),
               "water": _fc(), "land_use": _fc(), "buildings": _fc()}
        masks = _masks(tmp_path, osm)
        assert masks["asphalt"][120, 256] == 255                         # presence
        assert masks["asphalt"][280, 256] == 0


# ---------------------------------------------------------------------------
# #631: no grass through the deck
# ---------------------------------------------------------------------------

class TestBareGroundUnderLowDecks:
    """The deck's drive surface lies 0.1 m over the ground at every end on
    land, and the deck hides nothing rooted under it: on SE_59N_15E grass
    stood up through the asphalt on 21 of 52 spans."""

    N, CELL = 101, 2.0
    SIZE = (200.0, 200.0)

    def _grid(self):
        rows, cols = np.mgrid[0:self.N, 0:self.N]
        return cols * self.CELL, (self.N - 1 - rows) * self.CELL

    def _deck(self, y=50.0):
        return _straight_deck("tertiary", (80.0, 100.0), (106.0, 100.0), y)

    def test_ground_just_under_the_deck_is_found_out_to_one_cell_beyond_it(self):
        from services.road_bridges import bare_ground_under_decks

        plan = self._deck()
        x, z = self._grid()
        ground = np.full((self.N, self.N), 49.9, dtype=np.float32)
        mask = bare_ground_under_decks([plan], ground, self.SIZE)
        on_deck = (x >= 80.0) & (x <= 106.0) & (np.abs(z - 100.0) <= plan.half_width_m)
        assert on_deck.sum() >= 60 and mask[on_deck].all()
        # The deck's own width and one cell, not the 1.5 cells of the cut.
        far = (np.abs(z - 100.0) > plan.half_width_m + self.CELL + 0.01) | (x < 78.0 - 0.01) | (x > 108.01)
        assert not mask[far].any()
        assert mask.sum() <= 1.6 * on_deck.sum()

    def test_ground_far_under_the_deck_keeps_its_surface(self):
        from services.road_bridges import bare_ground_under_decks

        plan = self._deck()
        x, _ = self._grid()
        ground = np.where(x < 93.0, 49.9, 44.0).astype(np.float32)    # a valley under the far half
        mask = bare_ground_under_decks([plan], ground, self.SIZE)
        assert mask[(x < 93.0)].any()                                 # presence
        assert not mask[x >= 93.0].any()
        # 2.2 m under the drive surface is the limit.
        near = bare_ground_under_decks([plan], np.full(ground.shape, 47.9, np.float32), self.SIZE)
        deep = bare_ground_under_decks([plan], np.full(ground.shape, 47.7, np.float32), self.SIZE)
        assert near.any() and not deep.any()

    def test_ground_standing_above_the_deck_is_found_too(self):
        from services.road_bridges import bare_ground_under_decks

        mask = bare_ground_under_decks([self._deck()], np.full((self.N, self.N), 50.2, np.float32), self.SIZE)
        assert mask.any()

    def test_the_decks_and_the_ground_are_read_on_one_datum(self):
        """The decks are moved to the terrain's final datum with it
        (shift_datum); the same ground then gives the same cells."""
        from services.road_bridges import bare_ground_under_decks, shift_datum

        ground = np.full((self.N, self.N), 49.9, dtype=np.float32)
        before = bare_ground_under_decks([self._deck()], ground, self.SIZE)
        plan = self._deck()
        shift_datum([plan], 37.5)
        after = bare_ground_under_decks([plan], ground - 37.5, self.SIZE)
        assert before.any() and np.array_equal(before, after)
        # Read against the unshifted ground the deck is 37 m under it: all of it "close".
        assert not np.array_equal(bare_ground_under_decks([plan], ground - 80.0, self.SIZE), before)

    def test_an_unseated_deck_has_no_cells_and_no_ways(self):
        from services.road_bridges import bare_ground_under_decks, decked_way_ids

        seated, loose = self._deck(), self._deck()
        seated.osm_ids, seated.shared_ids = [11], [12]
        loose.osm_ids, loose.height_a = [13], None
        assert decked_way_ids([seated, loose]) == frozenset({11, 12})
        ground = np.full((self.N, self.N), 49.9, dtype=np.float32)
        assert not bare_ground_under_decks([loose], ground, self.SIZE).any()


class TestThePaintUnderADeck:
    @staticmethod
    def _run(tmp_path, osm, **kwargs):
        from PIL import Image

        from services.surface_mask_generator import generate_surface_masks
        from tests.test_railways import BOUNDS, H, W

        tmp_path.mkdir(parents=True, exist_ok=True)
        generate_surface_masks(
            elevation=np.full((H, W), 100.0, dtype=np.float32), osm_data=osm, bounds=BOUNDS,
            cell_size_m=1.0, output_dir=tmp_path, country_code="SE", heightmap_dimensions=(W, H),
            **kwargs,
        )
        out = {}
        for path in sorted(tmp_path.glob("surface_*.png")):
            array = np.asarray(Image.open(path), dtype=np.int32)
            if array.ndim == 2:
                out[path.stem.removeprefix("surface_")] = array
        return out

    @staticmethod
    def _line(a, b, **tags):
        """A residential asphalt road between two (col, row) cells."""
        from tests.test_railways import _lat, _lng

        props = {"highway": "residential", "surface": "asphalt"}
        props.update(tags)
        return {"type": "Feature", "properties": props, "geometry": {
            "type": "LineString", "coordinates": [[_lng(a[0]), _lat(a[1])], [_lng(b[0]), _lat(b[1])]]}}

    def _way(self, r0, r1, **tags):
        return self._line((256, r0), (256, r1), **tags)

    def _osm(self, *roads, water=()):
        from tests.test_railways import _fc

        return {"roads": _fc(*roads), "forests": _fc(), "water": _fc(*water), "land_use": _fc(),
                "buildings": _fc()}

    def test_the_ground_under_a_low_deck_is_bare_gravel(self, tmp_path):
        from tests.test_railways import H, W

        under = np.zeros((H, W), dtype=bool)
        under[200:340, 250:263] = True
        # A road crossing under the deck keeps its asphalt.
        osm = self._osm(self._way(60, 200), self._way(200, 340, bridge="yes", osm_id=7),
                        self._line((150, 300), (360, 300)))
        plain = self._run(tmp_path / "plain", osm, deck_way_ids=frozenset({7}))
        masks = self._run(tmp_path / "deck", osm, deck_bare_mask=under, deck_way_ids=frozenset({7}))
        assert plain.get("gravel") is None or plain["gravel"][250, 256] == 0       # presence: grass before
        assert masks["gravel"][250, 256] == 255 and masks["gravel"][330, 252] == 255
        for name, array in masks.items():
            if name != "gravel":
                assert array[250, 256] == 0, name
        assert masks["gravel"][250, 300] == 0                                    # not beside the deck
        assert masks["asphalt"][300, 256] == 255 and masks["gravel"][300, 256] == 0

    def test_water_under_a_low_deck_is_the_water_bed(self, tmp_path):
        from tests.test_railways import H, W, _lat, _lng

        under = np.zeros((H, W), dtype=bool)
        under[200:340, 250:263] = True
        ring = [[_lng(c), _lat(r)] for c, r in ((200, 280), (320, 280), (320, 330), (200, 330), (200, 280))]
        lake = {"type": "Feature", "properties": {"natural": "water", "water_type": "lake"},
                "geometry": {"type": "Polygon", "coordinates": [ring]}}
        osm = self._osm(self._way(60, 200), self._way(200, 340, bridge="yes", osm_id=7), water=[lake])
        masks = self._run(tmp_path, osm, deck_bare_mask=under, deck_way_ids=frozenset({7}))
        assert masks["gravel"][240, 256] == 255                                  # presence: land under the deck
        # #695: the lake's own bed, gravel, as everywhere under water.
        assert masks["gravel"][305, 256] == 255
        for name, array in masks.items():
            if name != "gravel":
                assert array[305, 256] == 0, name

    @pytest.mark.parametrize("decked, painted", [(frozenset(), 255), (frozenset({7}), 0), (None, 0)])
    def test_a_bridge_way_with_no_deck_is_painted_as_its_road(self, tmp_path, decked, painted):
        """#601 path bridges and lone bridges are built on the ground; with
        no paint, grass grew through them. Unknown decks (None): as before."""
        osm = self._osm(self._way(60, 200), self._way(200, 340, bridge="yes", osm_id=7))
        masks = self._run(tmp_path, osm, deck_way_ids=decked)
        assert masks["asphalt"][120, 256] == 255                                 # presence
        assert masks["asphalt"][280, 256] == painted

    @pytest.mark.parametrize("deck_y, gravel", [(100.1, 255), (110.0, 0)])
    def test_the_pipeline_step_reads_the_decks_against_the_built_ground(self, tmp_path, deck_y, gravel):
        """The step is handed the heightmap step's decks and its elevation
        array (vertices, one datum): a deck 0.1 m over the ground gets its
        gravel, the same deck 10 m up does not."""
        from types import SimpleNamespace

        from PIL import Image

        from services.map_generator import step_generate_surface_masks
        from tests.test_railways import BOUNDS, H, W

        deck = _straight_deck("tertiary", (240.0, 184.0), (266.0, 184.0), deck_y)   # row 200, cols 240-266
        osm = self._osm(self._line((60, 100), (200, 100)))
        step_generate_surface_masks(
            elevation_array=np.full((H + 1, W + 1), 100.0, dtype=np.float32), osm_data=osm,
            bbox={"west": BOUNDS[0], "south": BOUNDS[1], "east": BOUNDS[2], "north": BOUNDS[3]},
            target_resolution=1.0, output_dir=tmp_path, primary_country="SE",
            heightmap_dimensions=(W, H),
            transformer=SimpleNamespace(terrain_size_m=(float(W), float(H))),
            road_bridges=[deck],
        )
        path = tmp_path / "surface_gravel.png"
        got = np.asarray(Image.open(path), dtype=np.int32) if path.exists() else np.zeros((H, W), np.int32)
        assert got[200, 253] == gravel
        assert got[200, 300] == 0 and got[230, 253] == 0

    def test_a_stitched_road_is_known_by_any_of_its_ways(self, tmp_path):
        osm = self._osm(self._way(200, 340, bridge="yes", osm_id=5, osm_ids=[5, 7]), self._way(60, 200))
        masks = self._run(tmp_path, osm, deck_way_ids=frozenset({7}))
        assert masks["asphalt"][120, 256] == 255 and masks["asphalt"][280, 256] == 0


# ---------------------------------------------------------------------------
# #638: an approach is known by the node it ends on, not by its height
# ---------------------------------------------------------------------------

def _short_bridge_deck(y=50.0):
    """A 9 m bridge way under one 26 m span, as E18 westbound over the path
    at Lanna: 8.5 m of overhang at each end."""
    line = np.array([[8.5, 0.0], [17.5, 0.0]])
    joints = np.array([[0.0, 0.0], [26.0, 0.0]])
    return BridgePlan(osm_ids=[1], highway="motorway", built_width_m=6.0, wide=False,
                      node_a=(8.5, 0.0), node_b=(17.5, 0.0), line=line, length_m=9.0,
                      spans=["narrow_26"], joints=joints, joint_s=np.array([-8.5, 17.5]),
                      height_a=y, height_b=y)


class TestAnApproachIsKnownByItsNode:
    """The ground under a deck's overhang can lie metres under it (the strip
    cleared for a path below, a river bank). The approach's points there
    were taken for a road passing under, and the road dived under the deck's
    end (SE_59N_15E: 2.9-6.2 m at 10 spline ends)."""

    @staticmethod
    def _approach(end_x, low=45.0):
        xs = [-40.0, -20.0, -6.0, 2.0, 5.0, end_x]
        return [{"x": x, "y": 50.0 if x < 0.0 else low, "z": 0.0} for x in xs]

    def test_an_approach_ending_on_the_way_node_is_held_under_the_overhang(self):
        plan = _short_bridge_deck()
        pts = self._approach(8.5)
        assert plan.deck_y(4.0) - pts[-1]["y"] == pytest.approx(5.0)     # presence: 5 m under
        held, n = hold_on_decks(pts, [plan], None)
        on_deck = [p for p in held if 0.0 <= p["x"] <= 8.5]
        assert n >= 3 and len(on_deck) >= 3
        for p in on_deck:
            assert p["y"] == pytest.approx(50.0 - BRIDGE_ROAD_BELOW_DECK_M)
        # Before the deck the road keeps its own height (a point within the
        # deck's half width of its end counts as on it, as for any deck),
        # and no point of the spline dips: the edge point is not read
        # towards the ground under the overhang.
        assert [p["y"] for p in held if p["x"] < -5.5] == [50.0, 50.0]
        assert min(p["y"] for p in held) >= 50.0 - BRIDGE_ROAD_BELOW_DECK_M - 1e-9

    def test_the_same_points_are_left_when_the_road_ends_short_of_the_node(self):
        """What holds the approach is the node, not the place: the same low
        points on a road that stops 2 m short are a road under the deck."""
        plan = _short_bridge_deck()
        pts = self._approach(6.5)
        held, n = hold_on_decks(pts, [plan], None)
        assert n == 0 and held == pts

    def test_the_far_end_is_held_too(self):
        plan = _short_bridge_deck()
        pts = [{"x": x, "y": 45.0 if x <= 26.0 else 50.0, "z": 0.0}
               for x in (17.5, 20.0, 24.0, 30.0, 60.0)]
        held, n = hold_on_decks(pts, [plan], None)
        assert n >= 3
        assert all(p["y"] == pytest.approx(49.9) for p in held if p["x"] <= 26.0)

    def test_a_road_passing_under_the_deck_is_not_held(self):
        plan = _short_bridge_deck()
        pts = [{"x": 13.0 + t * 0.7, "y": 45.0, "z": t} for t in (-30.0, -8.0, -2.0, 3.0, 9.0, 30.0)]
        held, n = hold_on_decks(pts, [plan], None)
        assert n == 0 and held == pts

    def test_an_approach_is_not_held_beyond_the_way_node(self):
        """Under the bridge way itself only its own road is on the deck: a
        side road that leaves the node along the deck's far half is not."""
        plan = _short_bridge_deck()
        pts = [{"x": x, "y": 45.0, "z": 0.0} for x in (8.5, 12.0, 15.0)]
        held, n = hold_on_decks(pts, [plan], None)
        assert [p["y"] for p in held if p["x"] > 10.0] == [45.0, 45.0]


class TestTheUnderpassWallStandsUnderTheDeck:
    """#638: a path crossing at an angle under a 9 m bridge. Its cleared
    strip (half width + bed margin, 3.75 m) reached past the bridge way's
    ends, nearer its line than that, and the approaches' last metres lay
    in the trench (E18 at Lanna, 45 degrees, the ends 2.9-4.7 m from the
    path's line: every deck joint 2.7-4.7 m low)."""

    N, CELL = 101, 2.0
    DECK_Y, PATH_Y = 50.0, 44.0

    def _site(self, angle_deg=45.0, way_m=9.0):
        a = np.array([100.0, 100.0])
        b = a + np.array([way_m, 0.0])
        over = (13.0 - way_m) / 2.0
        joints = np.array([a - [over, 0.0], b + [over, 0.0]])
        plan = BridgePlan(osm_ids=[1], highway="motorway", built_width_m=6.0, wide=False,
                          node_a=tuple(a), node_b=tuple(b), line=np.array([a, b]), length_m=way_m,
                          spans=["narrow_13"], joints=joints, joint_s=np.array([-over, way_m + over]),
                          height_a=self.DECK_Y, height_b=self.DECK_Y)
        mid = (a + b) / 2.0
        d = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
        path = np.array([mid - d * 40.0, mid + d * 40.0])
        plan.under = [{"s": way_m / 2.0, "half_m": 1.75, "kind": "road",
                       "line": path, "line_s": np.array([0.0, 80.0]),
                       "profile": np.array([self.PATH_Y, self.PATH_Y])}]
        return plan, path

    def _cut(self, plan):
        from services.road_bridges import cut_under_decks

        size = ((self.N - 1) * self.CELL,) * 2
        ground = np.full((self.N, self.N), self.DECK_Y, dtype=np.float32)
        cut_under_decks(ground, [plan], np.zeros(ground.shape, dtype=bool), size)
        rows, cols = np.mgrid[0:self.N, 0:self.N]
        return ground, cols * self.CELL, (self.N - 1 - rows) * self.CELL, size

    def _fields(self, plan, path, x, z):
        import shapely
        from shapely.geometry import LineString

        pts = shapely.points(x.ravel(), z.ravel())
        deck = LineString(plan.joints).buffer(plan.half_width_m, cap_style=2)
        under = shapely.contains(deck, pts).reshape(x.shape)
        dist = shapely.distance(LineString(path), pts).reshape(x.shape)
        return under, dist

    def test_the_approaches_keep_their_ground_beyond_the_way_ends(self, monkeypatch):
        from shapely.geometry import LineString, Point

        from config.bridges import BRIDGE_GROUND_UNDER_DECK_M
        from services import road_bridges

        plan, path = self._site(angle_deg=30.0)
        reach = LineString(path).distance(Point(*plan.line[0]))
        assert reach == pytest.approx(2.25, abs=0.01)                    # < 3.75, > 1.75
        ground, x, z, size = self._cut(plan)
        under, dist = self._fields(plan, path, x, z)
        beyond = under & (dist >= reach + 0.01)
        assert beyond.sum() >= 6
        assert ground[beyond].min() >= self.DECK_Y - BRIDGE_GROUND_UNDER_DECK_M - 1e-4

        # One cell out along each approach, under the overhang, the road
        # stands on full ground.
        def approach_ground(surface):
            return [float(sample_surface_local(surface, [node[0] + out], [node[1]], size)[0])
                    for node, out in ((plan.line[0], -2.0), (plan.line[-1], 2.0))]

        assert min(approach_ground(ground)) >= self.DECK_Y - 0.2
        # Mutation: with the strip at its full width again the same places
        # are on the path's floor, 6 m down.
        monkeypatch.setattr(road_bridges, "_reach_to_way_ends", lambda *a, **k: None)
        old, *_ = self._cut(plan)
        assert min(approach_ground(old)) <= self.PATH_Y + 0.5
        assert max(approach_ground(old)) <= self.DECK_Y - 2.0

    def test_the_path_keeps_its_own_width_at_its_height(self):
        plan, path = self._site()
        ground, x, z, _ = self._cut(plan)
        under, dist = self._fields(plan, path, x, z)
        built = under & (dist <= 1.75)
        assert built.sum() >= 5
        assert ground[built].max() <= self.PATH_Y + 0.05

    def test_a_way_shorter_than_the_path_is_wide_leaves_the_path_whole(self):
        """Never narrower than the road built under it: a 2 m way over a
        3.5 m path keeps the path's own width clear."""
        plan, path = self._site(angle_deg=90.0, way_m=2.0)
        ground, x, z, _ = self._cut(plan)
        under, dist = self._fields(plan, path, x, z)
        built = under & (dist <= 1.75)
        assert built.sum() >= 5 and ground[built].max() <= self.PATH_Y + 0.05

    def test_a_square_crossing_under_a_long_way_is_cut_as_before(self, monkeypatch):
        from services import road_bridges

        plan, path = self._site(angle_deg=90.0, way_m=9.0)
        new, *_ = self._cut(plan)
        monkeypatch.setattr(road_bridges, "_reach_to_way_ends", lambda *a, **k: None)
        old, *_ = self._cut(plan)
        assert float(new.min()) == pytest.approx(self.PATH_Y)       # presence: it is cut
        assert np.array_equal(new, old)


# ---------------------------------------------------------------------------
# #393: the deck lookups the roads layer makes per point and per pipe
# ---------------------------------------------------------------------------

class TestDeckLookupsNearAndCached:
    """#393: ``hold_on_decks`` asks only the decks near a spline and
    ``under_a_deck`` builds each footprint once. Both must answer as an
    uncached lookup over every deck would, also after a deck's joints are
    replaced (twins parted, spans offset)."""

    def test_a_far_deck_is_skipped_and_a_near_one_still_holds(self):
        far = _straight_deck("trunk", (5000.0, 5000.0), (5026.0, 5000.0), 50.0)
        near = _straight_deck("trunk", (0.0, 0.0), (26.0, 0.0), 50.0)
        pts = [{"x": x, "y": 50.0, "z": 0.0} for x in (-10.0, 5.0, 13.0, 21.0, 36.0)]
        held, n = hold_on_decks(pts, [far, near], None)
        assert n > 0                                              # presence
        assert held == hold_on_decks(pts, [near], None)[0]
        # A spline nowhere near either deck is left as it is.
        away = [{"x": x, "y": 50.0, "z": 900.0} for x in (0.0, 10.0)]
        assert hold_on_decks(away, [far, near], None) == (away, 0)

    def test_the_lookups_follow_a_deck_whose_joints_are_replaced(self):
        from services.road_bridges import under_a_deck

        plan = _straight_deck("trunk", (0.0, 0.0), (26.0, 0.0), 50.0)
        pts = [{"x": x, "y": 50.0, "z": 0.0} for x in (5.0, 13.0, 21.0)]
        assert under_a_deck([plan], 13.0, 0.0)                    # presence
        assert hold_on_decks(pts, [plan], None)[1] == 3
        plan.joints = plan.joints + np.array([0.0, 100.0])       # as _part_twins does
        assert not under_a_deck([plan], 13.0, 0.0)
        assert under_a_deck([plan], 13.0, 100.0)
        assert hold_on_decks(pts, [plan], None)[1] == 0
        moved = [dict(p, z=100.0) for p in pts]
        assert hold_on_decks(moved, [plan], None)[1] == 3


class TestProjectMany:
    """#418: ``_project_many`` replaced ~300 000 single-point ``_project``
    calls in the bridge planner; it must give the very same numbers."""

    def test_same_values_as_project_point_by_point(self):
        from services.road_bridges import _project, _project_many

        rng = np.random.default_rng(418)
        for n_joints in (2, 3, 5, 9, 17):
            line = np.cumsum(rng.normal(0, 20, size=(n_joints, 2)), axis=0)
            # A repeated joint gives a zero-length segment (the 1e-12 floor).
            if n_joints > 3:
                line[2] = line[1]
            xs = rng.uniform(line[:, 0].min() - 30, line[:, 0].max() + 30, 200)
            zs = rng.uniform(line[:, 1].min() - 30, line[:, 1].max() + 30, 200)
            s_many, d_many = _project_many(line, xs, zs)
            for i, (x, z) in enumerate(zip(xs, zs)):
                s, d = _project(line, float(x), float(z))
                assert s_many[i] == s and d_many[i] == d


# ---------------------------------------------------------------------------
# #625: the pillars keep out of the water
# ---------------------------------------------------------------------------

# A stream's water as the pillars see it, to each side of its line: half its
# nominal 3 m and the carve's edge.
_STREAM_HALF = 1.5 + BRIDGE_WATER_EDGE_M


def _way(transformer, osm_id, coords, **props):
    return {"type": "Feature",
            "properties": {"osm_id": osm_id, "highway": "tertiary", **props},
            "geometry": {"type": "LineString", "coordinates": _wgs(transformer, coords)}}


def _bridge_road(transformer, length, z=0.0, osm_id=1, approaches=(True, True), reverse=False):
    """A straight bridge way from x = 0 to ``length`` with a 40 m approach
    at each end (or at one)."""
    line = [(0.0, z), (length, z)]
    ways = [_way(transformer, osm_id, line[::-1] if reverse else line, bridge="yes", layer="1")]
    if approaches[0]:
        ways.append(_way(transformer, osm_id * 10 + 1, [(-40.0, z), (0.0, z)]))
    if approaches[1]:
        ways.append(_way(transformer, osm_id * 10 + 2, [(length, z), (length + 40.0, z)]))
    return ways


def _classified(*ways):
    return classify_road_features(
        {"type": "FeatureCollection", "features": [w for group in ways for w in group]}, None, "")


def _stream(transformer, x, z0=-60.0, z1=60.0, **props):
    return {"type": "Feature", "properties": {"water_type": "stream", "osm_id": 900, **props},
            "geometry": {"type": "LineString", "coordinates": _wgs(transformer, [(x, z0), (x, z1)])}}


def _river(transformer, x0, x1, water_type="river", **props):
    ring = [(x0, -60.0), (x1, -60.0), (x1, 60.0), (x0, 60.0), (x0, -60.0)]
    return {"type": "Feature",
            "properties": {"water_type": water_type, "natural": "water", "osm_id": 901, **props},
            "geometry": {"type": "Polygon", "coordinates": [_wgs(transformer, ring)]}}


def _water(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _pillars_in_water(plan):
    return [float(s) for s in plan.joint_s[1:-1] if _pillar_in_water(float(s), plan.wet)]


class TestTheWaterUnderABridge:
    """What counts as water for the pillars, and where it lies along the way."""

    def test_a_stream_is_wet_at_its_width_and_the_carved_edge(self, transformer):
        water = water_shapes(_water(_stream(transformer, 22.0)), transformer)
        line = np.array(_local([(0.0, 0.0), (30.0, 0.0)]))
        (s0, s1), = _wet_stretches(line, 5.0, water)
        assert s0 == pytest.approx(22.0 - _STREAM_HALF, abs=0.05)
        assert s1 == pytest.approx(22.0 + _STREAM_HALF, abs=0.05)

    def test_a_stream_crossing_askew_is_wet_for_the_pillars_whole_width(self, transformer):
        """The pillar is as wide as the deck: a stream at 45 degrees is
        under it over a longer stretch than under the centre line."""
        feature = {"type": "Feature", "properties": {"water_type": "stream"},
                   "geometry": {"type": "LineString",
                                "coordinates": _wgs(transformer, [(-38.0, -60.0), (82.0, 60.0)])}}
        water = water_shapes(_water(feature), transformer)
        line = np.array(_local([(0.0, 0.0), (60.0, 0.0)]))
        (s0, s1), = _wet_stretches(line, 5.0, water)
        on_the_line = 2.0 * _STREAM_HALF * math.sqrt(2.0)
        assert (s0 + s1) / 2.0 == pytest.approx(22.0, abs=0.1)
        assert s1 - s0 == pytest.approx(on_the_line + 2.0 * 5.0, abs=0.2)

    def test_a_river_area_and_a_lake_count_and_a_wetland_does_not(self, transformer):
        line = np.array(_local([(0.0, 0.0), (60.0, 0.0)]))
        for water_type, wet in (("river", True), ("lake", True), ("wetland", False)):
            feature = _river(transformer, 20.0, 40.0, water_type=water_type)
            if not wet:
                feature["properties"].pop("natural")
            water = water_shapes(_water(feature), transformer)
            found = _wet_stretches(line, 5.0, water)
            if wet:
                assert found == [pytest.approx((20.0 - BRIDGE_WATER_EDGE_M, 40.0 + BRIDGE_WATER_EDGE_M), abs=0.05)]
            else:
                assert found == []

    def test_a_stream_under_ground_is_not_water(self, transformer):
        piped = _stream(transformer, 22.0, tunnel="culvert")
        assert water_shapes(_water(piped), transformer) is None

    def test_water_beyond_the_ways_end_is_read_too(self, transformer):
        """A joint of a long overhang lies beyond the way's node."""
        water = water_shapes(_water(_stream(transformer, -10.0)), transformer)
        line = np.array(_local([(0.0, 0.0), (30.0, 0.0)]))
        (s0, s1), = _wet_stretches(line, 5.0, water)
        assert s0 < -10.0 < s1 < 0.0

    def test_two_waters_that_overlap_are_one_stretch(self, transformer):
        water = water_shapes(
            _water(_stream(transformer, 20.0), _stream(transformer, 24.0)), transformer)
        line = np.array(_local([(0.0, 0.0), (60.0, 0.0)]))
        assert len(_wet_stretches(line, 5.0, water)) == 1


class TestThePillarsKeepOutOfTheWater:
    """#625 (SE_59N_15E, v1.49.0): the span chain was centred on the way
    and its joints fell where the arithmetic put them: the one pillar of the
    26 + 13 m deck at (1842, 2096) stood in the stream, both pillars of road
    204's deck in Svartan."""

    def test_the_short_span_goes_to_the_other_end(self, transformer):
        roads = _classified(_bridge_road(transformer, 30.0))
        before, _ = plan_bridges(roads, transformer)
        water = _water(_stream(transformer, 22.0))
        after, stats = plan_bridges(roads, transformer, water)
        was, now = before[0], after[0]
        # Presence: as it was laid, the joint's pillar stands in the stream.
        assert was.spans == ["narrow_26", "narrow_13"]
        assert float(was.joint_s[1]) == pytest.approx(21.5)
        assert _pillar_in_water(21.5, now.wet)
        assert now.spans == ["narrow_13", "narrow_26"]
        assert float(now.joint_s[1]) == pytest.approx(8.5)
        assert _pillars_in_water(now) == []
        assert now.relaid_for_water and stats["relaid_for_water"] == 1 and stats["over_water"] == 1
        # The deck still covers the way and its margins, and the pillar is laid.
        assert now.joint_s[0] == pytest.approx(-4.5) and now.joint_s[-1] == pytest.approx(34.5)
        now.height_a = now.height_b = 50.0
        pieces, placed = place_bridges([now], _FlatGround(40.0))
        assert placed["pillar_joints"] == 1 and placed["pillars_in_water"] == 0
        pillar = next(p for p in pieces if p["role"] == "pillar")
        assert pillar["x"] - CENTRE == pytest.approx(8.5 - BRIDGE_PILLAR_CENTRE_X_M, abs=0.05)

    def test_without_the_water_every_deck_is_laid_as_before(self, transformer):
        roads = _classified(_bridge_road(transformer, 30.0))
        base, base_stats = plan_bridges(roads, transformer)
        for water in (None, _water(), _water(_stream(transformer, 300.0))):
            plans, stats = plan_bridges(roads, transformer, water)
            assert plans[0].spans == base[0].spans
            assert np.array_equal(plans[0].joints, base[0].joints)
            assert np.array_equal(plans[0].joint_s, base[0].joint_s)
            assert not plans[0].relaid_for_water and stats["relaid_for_water"] == 0
            assert {k: v for k, v in stats.items() if k != "over_water"} == {
                k: v for k, v in base_stats.items() if k != "over_water"}

    def test_water_clear_of_the_pillar_changes_nothing(self, transformer):
        """Under the middle of a span: the deck is laid as before."""
        roads = _classified(_bridge_road(transformer, 30.0))
        base, _ = plan_bridges(roads, transformer)
        plans, stats = plan_bridges(roads, transformer, _water(_stream(transformer, 8.0)))
        assert plans[0].wet and stats["over_water"] == 1
        assert plans[0].spans == base[0].spans and np.array_equal(plans[0].joints, base[0].joints)

    def test_the_clearance_alone_moves_no_deck(self, transformer):
        """Owner, D5: about 1 m from the water is a rule of thumb. A pillar
        whose face is dry but nearer than that stays where it is."""
        edge = 21.5 - BRIDGE_PILLAR_HALF_LENGTH_M - 0.4          # 0.4 m from the pillar's face
        assert 0.4 < BRIDGE_PILLAR_WATER_CLEAR_M
        roads = _classified(_bridge_road(transformer, 30.0))
        base, _ = plan_bridges(roads, transformer)
        plans, _ = plan_bridges(roads, transformer, _water(_stream(transformer, edge - _STREAM_HALF)))
        assert plans[0].wet[0][1] == pytest.approx(edge, abs=0.05)
        assert plans[0].spans == base[0].spans and np.array_equal(plans[0].joints, base[0].joints)
        # ... and 0.5 m nearer its box meets the water: the deck is laid afresh.
        plans, _ = plan_bridges(roads, transformer, _water(_stream(transformer, edge - _STREAM_HALF + 0.9)))
        assert plans[0].relaid_for_water and _pillars_in_water(plans[0]) == []

    def test_a_layout_is_taken_with_the_clearance_where_one_has_it(self):
        """Among the layouts that keep the pillar dry, the one that also
        keeps its face BRIDGE_PILLAR_WATER_CLEAR_M off the water."""
        wet = [(18.0, 24.0)]
        keys = ["narrow_26", "narrow_26"]                 # a 44 m way: joint at 22, slack 2
        cost, in_water, order, over = _dry_layouts(44.0, False, wet, keys)[0]
        joint = 26.0 - over if order == keys else None
        assert in_water == 0
        clear = BRIDGE_PILLAR_HALF_LENGTH_M + BRIDGE_PILLAR_WATER_CLEAR_M
        assert all(s <= 18.0 - clear + 1e-9 or s >= 24.0 + clear - 1e-9
                   for s in np.cumsum([_LENGTHS[k] for k in order])[:-1] - over), (order, over, joint)

    def test_a_wide_deck_slides_and_then_takes_one_more_span(self):
        """The Wide deck has no 13 m span."""
        line = np.array([[0.0, 0.0], [44.0, 0.0]])
        # Two spans, 52 m: 4 m over each end, so the chain can slide 2 m.
        keys, joints, joint_s, _turn, relaid = _lay_spans(line, 44.0, True, [(23.5, 27.0)])
        assert relaid and keys == ["wide_26", "wide_26"]
        assert float(joint_s[1]) <= 23.5 - BRIDGE_PILLAR_HALF_LENGTH_M
        assert float(joint_s[0]) <= -BRIDGE_END_MARGIN_M and float(joint_s[-1]) >= 44.0 + BRIDGE_END_MARGIN_M
        # Water the slide cannot clear: one more span, the way still covered.
        keys, joints, joint_s, _turn, relaid = _lay_spans(line, 44.0, True, [(17.0, 27.0)])
        assert relaid and keys == ["wide_26"] * 3
        assert not any(_pillar_in_water(float(s), [(17.0, 27.0)]) for s in joint_s[1:-1])
        assert float(joint_s[0]) <= -BRIDGE_END_MARGIN_M and float(joint_s[-1]) >= 44.0 + BRIDGE_END_MARGIN_M

    def test_a_river_wider_than_a_span_keeps_one_pillar_about_mid_river(self, transformer):
        """Owner, D4. Road 204 over Svartan: 33 m of water, 26 m spans."""
        roads = _classified(_bridge_road(transformer, 54.0))
        before, _ = plan_bridges(roads, transformer)
        water = _water(_river(transformer, 12.0, 45.0))
        after, _ = plan_bridges(roads, transformer, water)
        was, now = before[0], after[0]
        (s0, s1), = now.wet
        assert len([s for s in was.joint_s[1:-1] if _pillar_in_water(float(s), now.wet)]) == 2
        wet = _pillars_in_water(now)
        assert len(wet) == 1
        assert abs(wet[0] - (s0 + s1) / 2.0) <= 6.5
        # The joints on the banks are clear of the water by the rule of thumb.
        for s in now.joint_s[1:-1]:
            if float(s) not in wet:
                assert min(abs(float(s) - s0), abs(float(s) - s1)) >= (
                    BRIDGE_PILLAR_HALF_LENGTH_M + BRIDGE_PILLAR_WATER_CLEAR_M - 1e-6)
        now.height_a = now.height_b = 50.0
        _pieces, placed = place_bridges([now], _FlatGround(40.0))
        assert placed["pillars_in_water"] == 1

    def test_no_more_deck_is_laid_than_it_takes(self):
        """More deck only to get a pillar out of the water, and no more
        than BRIDGE_WATER_EXTRA_M of it."""
        # The order and the slide clear this water: the same two spans.
        found = _dry_layouts(30.0, False, [(18.5, 25.5)], ["narrow_26", "narrow_13"])
        assert sorted(found[0][2]) == ["narrow_13", "narrow_26"]
        # Water under the whole way: nothing clears it, and no layout longer
        # than the way plus the allowance is offered.
        found = _dry_layouts(30.0, False, [(-30.0, 60.0)], ["narrow_26", "narrow_13"])
        assert all(sum(_LENGTHS[k] for k in order) <= 39.0 + 26.0 for _c, _n, order, _o in found)

    def test_a_layout_the_ways_bends_do_not_allow_is_not_taken(self):
        """A way bending in its first part: with the 13 m span first, the
        joint would turn more than straight spans can follow."""
        line = np.array([[0.0, 0.0], [12.0, 0.0], [26.0, 12.0], [30.0, 15.5]])
        length = float(np.hypot(*np.diff(line, axis=0).T).sum())
        base = _layout_of(line, length)
        laid = _lay_spans(line, length, False, [(float(base[2][1]) - 1.0, float(base[2][1]) + 1.0)])
        assert laid[3] <= max(BRIDGE_MAX_JOINT_TURN_DEG, base[3])

    def test_carriageways_side_by_side_keep_their_pillars_in_step(self, transformer):
        """A deck laid afresh beside one already planned takes that one's
        joints where they keep its own pillars dry. The stream runs askew, so
        each deck alone would be laid to suit its own crossing."""
        roads = _classified(
            _bridge_road(transformer, 60.0, z=0.0, osm_id=1),
            _bridge_road(transformer, 60.0, z=14.0, osm_id=2))
        askew = {"type": "Feature", "properties": {"water_type": "stream"},
                 "geometry": {"type": "LineString", "coordinates": _wgs(
                     transformer, [(24.0 - 9.0, -60.0), (24.0 + 9.0, 60.0)])}}
        water = _water(askew)
        plans, stats = plan_bridges(roads, transformer, water)
        a, b = _plan(plans, 1), _plan(plans, 2)
        assert a is not b and stats["relaid_for_water"] == 2
        assert _pillars_in_water(a) == [] and _pillars_in_water(b) == []
        xa = sorted(float(j[0]) for j in a.joints[1:-1])
        xb = sorted(float(j[0]) for j in b.joints[1:-1])
        assert len(xa) == len(xb)
        assert np.allclose(xa, xb, atol=BRIDGE_WATER_SLIDE_STEP_M + 1e-6)

    def test_the_joints_of_the_deck_beside_it_decide_between_dry_layouts(self):
        """Mutation of the test above: the same deck, the same water, with
        and without a neighbour's joints."""
        keys = ["narrow_26", "narrow_26", "narrow_13"]            # a 57 m way: joints at 22 and 48
        wet = [(44.0, 50.0)]
        alone = _dry_layouts(57.0, False, wet, keys)[0]
        assert alone[1] == 0 and alone[2] == ["narrow_13", "narrow_26", "narrow_26"]
        beside = _dry_layouts(57.0, False, wet, keys, in_step=(22.0, 35.0))[0]
        assert beside[1] == 0 and beside[2] == ["narrow_26", "narrow_13", "narrow_26"]
        assert np.allclose(np.cumsum([_LENGTHS[k] for k in beside[2]])[:-1] - beside[3], [22.0, 35.0])
        # A neighbour's joint over this deck's water is not followed into it.
        wet_one = _dry_layouts(57.0, False, wet, keys, in_step=(22.0, 48.0))[0]
        assert wet_one[1] == 0

    def test_a_deck_held_at_one_end_only_keeps_its_pillars_dry(self, transformer):
        """``seat_bridges`` lays such a deck again from the end no approach
        is held at, the whole overhang at the other: a joint that was dry as
        planned can land in the water then. It is laid with the water in
        mind, and the same every time the bed is laid."""
        ways = _bridge_road(transformer, 30.0, approaches=(False, True))
        # A road through the A end: it seats the deck there, but is no approach.
        ways.append(_way(transformer, 77, [(0.0, -30.0), (0.0, 30.0)], highway="secondary"))
        roads = _classified(ways)
        plans, _ = plan_bridges(roads, transformer, _water(_stream(transformer, 28.0)))
        plan = _plan(plans, 1)
        # Presence: centred, the joint at 21.5 m is dry and the deck is as
        # before; from A, the same spans put it at 26 m, in the stream.
        assert plan.spans == ["narrow_26", "narrow_13"] and not plan.relaid_for_water
        assert _pillars_in_water(plan) == [] and _pillar_in_water(26.0, plan.wet)
        x, _z = _grid()
        ground = np.full(x.shape, PLAIN_M)
        seen = []
        for _ in range(2):
            build_road_bed(ground, roads, transformer, CELL, bridges=plans)
            seen.append((list(plan.spans), plan.joint_s.copy()))
        assert seen[0][0] == seen[1][0] and np.array_equal(seen[0][1], seen[1][1])
        assert plan.spans == ["narrow_13", "narrow_26"]
        assert np.allclose(plan.joint_s, [0.0, 13.0, 39.0])
        assert _pillars_in_water(plan) == []

    def test_the_summary_tells_what_was_done(self, transformer):
        roads = _classified(_bridge_road(transformer, 54.0))
        plans, plan_stats = plan_bridges(roads, transformer, _water(_river(transformer, 12.0, 45.0)))
        plans[0].height_a = plans[0].height_b = 50.0
        _pieces, placed = place_bridges(plans, _FlatGround(40.0))
        summary = bridge_summary(plans, plan_stats, {}, placed)
        assert summary["decks_over_water"] == 1
        assert summary["relaid_for_water"] == 1
        assert summary["pillars_in_water"] == 1
        # SETUP_GUIDE says it by those counts, and nothing on a map without.
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.bridges = summary
        guide._ditch_note = guide._stream_crossing_note = lambda: ""
        note = guide._bridge_note()
        assert "On 1 deck(s) the spans were laid so that no pillar stands in the water" in note
        assert "1 pillar(s) still stand in water" in note
        guide.bridges = {**summary, "relaid_for_water": 0, "pillars_in_water": 0}
        assert "in the water" not in guide._bridge_note() and "in water" not in guide._bridge_note()


def _layout_of(line, length):
    from services.road_bridges import _layout

    return _layout(line, length, False)

def test_the_heightmap_step_hands_the_water_to_the_bridge_plan(transformer, monkeypatch):
    """#625: the water the heightmap step has reaches plan_bridges."""
    import services.road_bridges as road_bridges
    from services.heightmap_generator import _plan_bridges_step

    seen = []
    monkeypatch.setattr(road_bridges, "plan_bridges",
                        lambda roads, tr, water=None: (seen.append(water) or ([], {})))
    water = _water(_stream(transformer, 22.0))
    road = _way(transformer, 1, [(0.0, 0.0), (30.0, 0.0)], bridge="yes", layer="1")
    _plan_bridges_step({"type": "FeatureCollection", "features": [road]}, transformer, None, water)
    assert seen == [water]


# ---------------------------------------------------------------------------
# #643: two decks side by side over the same water choose their layouts together
# ---------------------------------------------------------------------------

def _straight_plan(z, wet, length=57.0, osm_id=1):
    """A straight motorway deck along x at ``z``, laid on its own against ``wet``."""
    line = np.array([[0.0, z], [length, z]])
    keys, joints, joint_s, turn, relaid = _lay_spans(line, length, False, wet)
    return BridgePlan(osm_ids=[osm_id], highway="motorway", built_width_m=8.0, wide=False,
                      node_a=(0.0, z), node_b=(length, z), line=line, length_m=length,
                      spans=keys, joints=joints, joint_s=joint_s, max_joint_deg=turn,
                      wet=wet, relaid_for_water=relaid)


def _dry(plan):
    return not any(_pillar_in_water(float(s), plan.wet) for s in plan.joint_s[1:-1])


class TestPairsInStep:
    """The owner's rule (2026-12-18): 1. no pillar in the water where the spans
    can avoid it; 2. among the dry layouts the pair's joints side by side;
    3. with none in step, each deck its own; 4. never in step at the cost of a
    wet pillar."""

    def test_a_pair_with_a_dry_in_step_layout_gets_it(self):
        """Alone, each deck keeps its own water's pillars out of its way:
        joints at 9/35 and 22/48. Together both give way to 22/35."""
        a = _straight_plan(0.0, [(44.0, 50.0)])
        b = _straight_plan(14.0, [(5.0, 12.0)], osm_id=2)
        assert _out_of_step(a.joint_s[1:-1], b.joint_s[1:-1]) is None
        assert _pair_layouts([a, b]) == 1
        assert _dry(a) and _dry(b)
        assert _out_of_step(a.joint_s[1:-1], b.joint_s[1:-1]) is not None
        assert np.allclose(a.joint_s[1:-1], [22.0, 35.0]) and np.allclose(b.joint_s[1:-1], [22.0, 35.0])
        # The joints in plan follow, on the deck's own line.
        assert np.allclose(a.joints[1:-1, 0], [22.0, 35.0]) and np.allclose(b.joints[1:-1, 1], 14.0)

    def test_a_pair_with_no_dry_layout_in_step_keeps_its_own(self):
        a = _straight_plan(0.0, [(0.0, 14.0)])
        b = _straight_plan(14.0, [(12.0, 26.0)], osm_id=2)
        before = (list(a.spans), a.joint_s.copy(), list(b.spans), b.joint_s.copy())
        assert _out_of_step(a.joint_s[1:-1], b.joint_s[1:-1]) is None
        assert _pair_layouts([a, b]) == 0
        assert (a.spans, b.spans) == (before[0], before[2])
        assert np.array_equal(a.joint_s, before[1]) and np.array_equal(b.joint_s, before[3])
        assert _dry(a) and _dry(b)

    def test_never_in_step_at_the_cost_of_a_wet_pillar(self, monkeypatch):
        """Mutation test of rule 4: the same pair as above, with the guard
        (only the layouts with the fewest pillars in water) taken out of
        ``_candidates``, does get a layout in step, with a pillar in the water."""
        import services.road_bridges as rb

        def every(plan, keys=None, over=None):
            if keys is None:
                keys = _span_keys(plan.length_m + 2.0 * rb.BRIDGE_END_MARGIN_M, plan.wide)
            out = []
            for cost, n, order, start in rb._all_layouts(plan.length_m, plan.wide, plan.wet, keys, over):
                laid = _layout(plan.line, plan.length_m, plan.wide, order, start)
                out.append(rb._Laid(cost, n, laid[0], laid[1], laid[2], laid[3]))
            return out

        a = _straight_plan(0.0, [(0.0, 14.0)])
        b = _straight_plan(14.0, [(12.0, 26.0)], osm_id=2)
        monkeypatch.setattr(rb, "_candidates", every)
        assert _pair_layouts([a, b]) == 1
        assert not (_dry(a) and _dry(b))

    def test_a_single_deck_is_unchanged(self):
        a = _straight_plan(0.0, [(44.0, 50.0)])
        before = (list(a.spans), a.joint_s.copy())
        far = _straight_plan(60.0, [(5.0, 12.0)], osm_id=2)       # beyond BRIDGE_PAIR_MAX_GAP_M
        assert _pair_layouts([a]) == 0 and _pair_layouts([a, far]) == 0
        assert a.spans == before[0] and np.array_equal(a.joint_s, before[1])

    def test_a_deck_laid_again_from_a_held_end_steps_with_its_neighbour(self):
        """``seat_bridges`` lays a deck held at one end only again, the whole
        overhang at the other: it takes the order in step with the deck beside
        it where that one is dry (alone it would put the 13 m span first)."""
        a = _straight_plan(0.0, [])
        a.spans, a.joints, a.joint_s, _ = _layout(
            a.line, 57.0, False, ["narrow_26", "narrow_13", "narrow_26"], 8.0)
        b = _straight_plan(14.0, [], osm_id=2)
        b.wet = [(42.0, 46.0)]
        keys = list(b.spans)
        b.spans, b.joints, b.joint_s, _, _ = _lay_spans(b.line, 57.0, False, b.wet, keys=keys, over=8.0)
        assert b.spans == ["narrow_13", "narrow_26", "narrow_26"]          # its own
        stepped = _in_step_relay(b, [a, b], keys, 8.0)
        assert stepped is not None and stepped.keys == ["narrow_26", "narrow_13", "narrow_26"]
        assert np.allclose(stepped.joint_s[1:-1], a.joint_s[1:-1])
        # Already in step: left as it is.
        b.joint_s = stepped.joint_s
        assert _in_step_relay(b, [a, b], keys, 8.0) is None


class TestOnlyTheRoadsNearADeckAreAsked:
    """A deck asked every road of the map whether it crosses or passes it.
    The roads' boxes sort out those that cannot; what is seated is the same."""

    @staticmethod
    def _told(plans):
        return [
            (plan.height_a, plan.height_b, plan.seated_a, plan.seated_b, plan.lift_m,
             tuple(plan.spans), np.asarray(plan.joints).tolist(),
             [(u["s"], u["half_m"], u["kind"], u.get("below_m"), u.get("lifts")) for u in plan.under])
            for plan in plans
        ]

    @pytest.mark.parametrize("window", ["rail", "stream", "river"])
    def test_the_boxes_change_nothing(self, transformer, window, monkeypatch):
        from services import road_bridges as rb

        plans, _, bedded, stats = _seated(transformer, window)
        asked = []
        real = rb._boxes_near

        def spy(boxes, *box, **kw):
            hit = real(boxes, *box, **kw)
            asked.append((len(hit), len(boxes)))
            return hit

        monkeypatch.setattr(rb, "_boxes_near", spy)
        again, _, bedded_again, _ = _seated(transformer, window)
        # Populated control: the boxes are asked, and (the stream window has
        # three roads, all at its one bridge) they sort roads out.
        assert asked
        if window != "stream":
            assert sum(n for n, _ in asked) < 0.5 * sum(m for _, m in asked)
        # Every road asked, as before.
        monkeypatch.setattr(rb, "_boxes_near", lambda boxes, *box, **kw: np.arange(len(boxes)))
        plain, _, bedded_plain, plain_stats = _seated(transformer, window)
        assert self._told(plans) == self._told(again) == self._told(plain)
        np.testing.assert_array_equal(bedded, bedded_plain)
        assert stats["bridges"] == plain_stats["bridges"]

    def test_a_touching_box_is_kept_and_a_far_one_dropped(self):
        from services import road_bridges as rb

        class Piece:
            def __init__(self, x, z):
                self.x, self.z = np.array(x, float), np.array(z, float)

        pieces = [Piece([0, 10], [0, 0]), Piece([10, 20], [5, 5]), Piece([40, 50], [0, 9]),
                  Piece([np.nan, 1], [0, 1]), Piece([], [])]
        boxes = rb._piece_boxes(pieces)
        assert rb._boxes_near(boxes, 10.0, 0.0, 12.0, 5.0).tolist() == [0, 1, 3, 4]
        assert rb._boxes_near(boxes, 30.0, 0.0, 31.0, 1.0).tolist() == [3, 4]
        assert rb._boxes_near(boxes, 30.0, 0.0, 31.0, 1.0, reach=9.0).tolist() == [2, 3, 4]
        assert rb._boxes_near(boxes, 30.0, 0.0, 31.0, 1.0, reach=8.9).tolist() == [3, 4]


class TestTheGeometryUnderADeckIsKept:
    """A ground cut again under the same decks (the road bed laid again
    round the buildings) is handed where the cells under each deck lie
    against what passes under it. The cut is the one worked out afresh."""

    N, CELL = 101, 2.0

    def _site(self, angle_deg=30.0, shift=0.0, way_m=9.0, path_y=44.0, deck_y=50.0):
        site = TestTheUnderpassWallStandsUnderTheDeck()
        plan, path = site._site(angle_deg=angle_deg, way_m=way_m)
        plan.joints = plan.joints + shift
        plan.height_a = plan.height_b = deck_y
        plan.under[0]["profile"] = np.array([path_y, path_y + 1.5])
        return plan

    def _cut(self, plan, geometry=None):
        from services.road_bridges import cut_under_decks

        size = ((self.N - 1) * self.CELL,) * 2
        rng = np.random.default_rng(3)
        ground = (50.0 + rng.normal(0.0, 0.5, (self.N, self.N))).astype(np.float32)
        natural = (ground - 3.0).astype(np.float32)
        stats = cut_under_decks(ground, [plan], np.zeros(ground.shape, dtype=bool), size,
                                natural=natural, geometry=geometry)
        return ground, stats

    def test_the_same_cut_with_the_geometry_kept(self, monkeypatch):
        from services import road_bridges

        fresh, stats = self._cut(self._site())
        assert stats["cut_cells"] > 20 and stats["max_cut_m"] > 4.0              # the path's trench
        kept: dict = {}
        first, first_stats = self._cut(self._site(), kept)
        assert len(kept) == 1
        dist, along, reach = next(iter(kept.values()))
        assert reach is not None and len(dist) > 10 and not dist.flags.writeable

        def never(*args, **kwargs):
            raise AssertionError("worked out again")

        monkeypatch.setattr(road_bridges, "_reach_to_way_ends", never)
        again, again_stats = self._cut(self._site(), kept)
        assert len(kept) == 1
        for ground, got in ((first, first_stats), (again, again_stats)):
            assert got == stats
            np.testing.assert_array_equal(ground, fresh)

    def test_the_heights_are_read_every_time(self):
        kept: dict = {}
        self._cut(self._site(), kept)
        lower = self._site(path_y=41.0, deck_y=49.0)
        got, _ = self._cut(lower, kept)
        want, _ = self._cut(self._site(path_y=41.0, deck_y=49.0))
        assert len(kept) == 1
        np.testing.assert_array_equal(got, want)
        assert not np.array_equal(want, self._cut(self._site())[0])              # the control

    @pytest.mark.parametrize("other", [
        {"shift": 2.0},                    # the deck laid two metres on: other cells
        {"angle_deg": 55.0},               # another line under it
        {"way_m": 7.0},                    # the bridge way's ends elsewhere
    ])
    def test_another_deck_line_or_way_is_worked_out_afresh(self, other):
        kept: dict = {}
        before, _ = self._cut(self._site(), kept)
        got, _ = self._cut(self._site(**other), kept)
        want, _ = self._cut(self._site(**other))
        assert len(kept) == 2
        np.testing.assert_array_equal(got, want)
        assert not np.array_equal(want, before)                                  # the control

    def test_only_the_way_s_ends_moved(self):
        """The same cells and the same line under them, the bridge way's
        ends alone elsewhere: the wall of the opening stands elsewhere."""
        kept: dict = {}
        plan = self._site()
        before, _ = self._cut(plan, kept)
        moved = self._site()
        moved.line = moved.line + np.array([[1.5, 0.0], [-1.5, 0.0]])
        got, _ = self._cut(moved, kept)
        fresh = self._site()
        fresh.line = fresh.line + np.array([[1.5, 0.0], [-1.5, 0.0]])
        want, _ = self._cut(fresh)
        assert len(kept) == 2
        np.testing.assert_array_equal(got, want)
        assert not np.array_equal(want, before)                                  # the control
