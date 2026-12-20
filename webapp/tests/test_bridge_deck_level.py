"""
Bridge decks lie level, a crossing's carriageways at one height, and the road
under them keeps its bed (issue #427).

The fixture is real: road 61 north of Karlstad (the owner's SE_59N_13E map),
two crossings where the road's two one-way carriageways each cross a road on
a deck of their own (``fixtures/bridges_karlstad.json``). The roads are the
OSM ways as the pipeline's network gives them (with #426's widths); the ground is the pipeline's
own elevation raster round each crossing (Lantmäteriet's 1 m model on the
2 m grid), with the bridge taken out of it: its hole reaches 4-5 m past one
end of every bridge way, which is what tilted the decks 4.6-8.1 degrees in
v1.37.0.

Every guard first shows it guards something: with the part under test
switched off, the same fixture gives the defect.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString

import services.road_bridges as road_bridges
from config.bridges import (
    BRIDGE_MAX_DECK_SLOPE_DEG,
    BRIDGE_PAIR_LEVEL_OK_M,
)
from config.roads import ROAD_BED_MARGIN_M
from services.road_bed import build_road_bed
from services.road_bridges import (
    bridge_summary,
    carriageway_pairs,
    deck_slope_deg,
    pair_step_m,
    plan_bridges,
)

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "bridges_karlstad.json").read_text(encoding="utf-8")
)
WINDOWS = ("south", "north")
SIZE = (128.0, 128.0)
CELL = 2.0
BBOX = {"west": 13.30, "south": 59.42, "east": 13.3025, "north": 59.4212}


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _roads(transformer, window):
    feats = []
    for road in FIXTURE["windows"][window]["roads"]:
        coords = [list(transformer.local_to_wgs84(x, z)) for x, z in road["coordinates"]]
        feats.append({"type": "Feature", "properties": dict(road["properties"]),
                      "geometry": {"type": "LineString", "coordinates": coords}})
    return {"type": "FeatureCollection", "features": feats}


def _ground(window):
    return np.asarray(FIXTURE["windows"][window]["ground"], dtype=np.float32)


def _seat(transformer, window):
    """``(plans, bedded, bridge stats)`` as the pipeline lays them."""
    roads = _roads(transformer, window)
    plans, _ = plan_bridges(roads, transformer)
    bedded, stats = build_road_bed(_ground(window), roads, transformer, CELL, bridges=plans)
    return plans, bedded, stats["bridges"]


def _run(plan):
    return float(np.hypot(*np.diff(plan.joints, axis=0).T).sum())


def _end_slope_deg(plan):
    return math.degrees(math.atan2(abs(plan.height_b - plan.height_a), _run(plan)))


@pytest.fixture(autouse=True)
def two_decks(monkeypatch, request):
    """#641: the south crossing's carriageways (two 5 m roads 7.1 m apart)
    now fit on one wide deck and get it. The pairing of two decks (#427) is
    what this module tests, and it still holds for twins too wide for one
    deck: here the two are kept apart, as before #641, unless a test asks
    for the merge (its name starts ``test_twins_that_fit``)."""
    if not request.node.name.startswith("test_twins_that_fit"):
        monkeypatch.setattr(road_bridges, "_merge_twins", lambda plans, water: 0)


@pytest.mark.parametrize("window, decks", [("south", 1), ("north", 2)])
def test_twins_that_fit_get_one_wide_deck(transformer, window, decks):
    """#641: the south crossing's carriageways get one wide deck carrying
    both; the north's (8 m and 5 m, too wide for one) a deck each."""
    from services.forest_planter import TerrainHeights

    plans, bedded, stats = _seat(transformer, window)
    assert len(plans) == decks
    _, placed = road_bridges.place_bridges(plans, TerrainHeights(bedded, CELL))
    assert placed["decks_too_steep"] == 0 and placed["max_slope_deg"] <= BRIDGE_MAX_DECK_SLOPE_DEG + 1e-6
    assert placed["max_end_step_m"] < 0.35
    if decks == 1:
        deck = plans[0]
        assert deck.wide and len(deck.shared_ids) == 1 and stats["carriageway_pairs"] == 0
        # The twin's approaches meet the deck where it ends, beside the
        # host's: the ground on the twin's line at the deck's end stations.
        heights = TerrainHeights(bedded, CELL)
        assert sorted(side for _, _, side in deck.merged_ends) == ["a", "b"]
        u = (deck.line[-1] - deck.line[0]) / np.hypot(*(deck.line[-1] - deck.line[0]))
        for node, at_s, side in deck.merged_ends:
            end_s = float(deck.joint_s[0] if side == "a" else deck.joint_s[-1])
            p = np.asarray(transformer.wgs84_to_local(*node)) + u * (end_s - at_s)
            ground = float(heights.at(np.array([p[0]]), np.array([p[1]]))[0])
            assert abs(ground - float(deck.deck_y(end_s))) < 0.35, (side, ground, float(deck.deck_y(end_s)))


@pytest.fixture
def no_gap_read(monkeypatch):
    monkeypatch.setattr(road_bridges, "_beyond_the_gap", lambda *a, **k: None)


@pytest.fixture
def no_cap(monkeypatch):
    monkeypatch.setattr(road_bridges, "_cap_slope", lambda *a, **k: False)


@pytest.fixture
def no_pairing(monkeypatch):
    monkeypatch.setattr(road_bridges, "_level_pair", lambda group: None)


class TestTheFixture:
    @pytest.mark.parametrize("window", WINDOWS)
    def test_two_carriageways_cross_a_road_on_a_deck_each(self, transformer, window):
        plans, _, stats = _seat(transformer, window)
        assert len(plans) == 2
        assert all(p.highway == "primary" for p in plans)
        assert all(any("below_m" in u for u in p.under) for p in plans)
        assert stats["over_road"] >= 2
        assert stats["carriageway_pairs"] == 1

    @pytest.mark.parametrize("window", WINDOWS)
    def test_the_ground_has_the_bridge_taken_out(self, transformer, window, no_gap_read, no_cap):
        """Without the read past the gap (and the cap), the decks tilt as in
        v1.37.0: the defect is in the fixture."""
        plans, _, _ = _seat(transformer, window)
        assert max(_end_slope_deg(p) for p in plans) > BRIDGE_MAX_DECK_SLOPE_DEG


class TestDeckSlope:
    @pytest.mark.parametrize("window", WINDOWS)
    def test_every_deck_is_within_the_cap(self, transformer, window):
        plans, _, stats = _seat(transformer, window)
        for plan in plans:
            assert deck_slope_deg(plan) <= BRIDGE_MAX_DECK_SLOPE_DEG + 1e-6, plan.osm_ids
        assert stats["max_deck_slope_deg"] <= BRIDGE_MAX_DECK_SLOPE_DEG + 1e-6
        assert stats["decks_too_steep"] == 0

    @pytest.mark.parametrize("window", WINDOWS)
    def test_the_ends_are_read_past_the_gap(self, transformer, window, no_cap):
        """The cause, not the cap: with the cap off the decks are near level,
        seated on the embankment either side, not in the hole."""
        plans, _, stats = _seat(transformer, window)
        assert stats["slope_capped"] == 0
        for plan in plans:
            assert _end_slope_deg(plan) < 1.0, plan.osm_ids

    @pytest.mark.parametrize("window", WINDOWS)
    def test_the_cap_alone_holds_a_deck_to_four_degrees(self, transformer, window, no_gap_read):
        plans, _, stats = _seat(transformer, window)
        assert stats["slope_capped"] >= 1
        for plan in plans:
            assert deck_slope_deg(plan) <= BRIDGE_MAX_DECK_SLOPE_DEG + 1e-6, plan.osm_ids

    def test_the_cap_raises_the_lower_end_only(self):
        plan = road_bridges.BridgePlan(
            osm_ids=[1], highway="primary", built_width_m=3.5, wide=False,
            node_a=(0, 0), node_b=(1, 1), line=np.array([[0.0, 0.0], [22.0, 0.0]]),
            length_m=22.0, spans=["narrow_26"], joints=np.array([[-2.0, 0.0], [24.0, 0.0]]),
            joint_s=np.array([-2.0, 24.0]), height_a=70.0, height_b=74.0,
        )
        assert road_bridges._cap_slope(plan)
        assert plan.height_b == 74.0
        assert plan.height_a == pytest.approx(74.0 - math.tan(math.radians(BRIDGE_MAX_DECK_SLOPE_DEG)) * 26.0)
        assert deck_slope_deg(plan) == pytest.approx(BRIDGE_MAX_DECK_SLOPE_DEG)
        assert not road_bridges._cap_slope(plan)

    @pytest.mark.parametrize("highway", ["footway", "path", "cycleway", "steps"])
    def test_a_footbridge_keeps_its_slope_and_is_counted_apart(self, transformer, highway):
        """Owner, 2026-12-13: the cap is for vehicle roads. A hillside
        footbridge keeps its path's slope (capped, Lillehammer's 51 m
        footway was raised 10.4 m at its lower end); it is counted, not
        flagged."""
        from services.forest_planter import TerrainHeights

        plans, bedded, _ = _seat(transformer, "south")
        foot, road = plans
        foot.highway = highway
        for plan in plans:
            plan.height_a, plan.height_b = 70.0, 74.0
        assert not road_bridges._cap_slope(foot)
        assert road_bridges._cap_slope(road)
        assert deck_slope_deg(foot) > BRIDGE_MAX_DECK_SLOPE_DEG + 1.0
        _, stats = road_bridges.place_bridges(plans, TerrainHeights(bedded, CELL))
        assert stats["path_decks_over_cap"] == 1
        assert stats["decks_too_steep"] == 0
        assert stats["max_slope_deg"] <= BRIDGE_MAX_DECK_SLOPE_DEG + 1e-6


class TestCarriagewaysLevel:
    @pytest.mark.parametrize("window", WINDOWS)
    def test_the_two_decks_of_a_crossing_sit_at_one_height(self, transformer, window):
        plans, _, stats = _seat(transformer, window)
        groups = carriageway_pairs(plans)
        assert len(groups) == 1 and len(groups[0]) == 2
        # Drawn in opposite directions: A of one lies beside B of the other.
        assert groups[0][1][1] is True
        assert pair_step_m(groups[0]) <= BRIDGE_PAIR_LEVEL_OK_M
        assert stats["pairs_unlevel"] == 0
        # Both clear the road under them at the shared height.
        from config.bridges import BRIDGE_DECK_DEPTH_M, BRIDGE_ROAD_CLEARANCE_M
        for plan, _ in groups[0]:
            for u in plan.under:
                if "below_m" in u:
                    assert (float(plan.deck_y(u["s"])) - BRIDGE_DECK_DEPTH_M - u["below_m"]
                            >= BRIDGE_ROAD_CLEARANCE_M - 1e-6)

    @pytest.mark.parametrize("window", WINDOWS)
    def test_level_even_on_the_ends_v1_37_read(self, transformer, window, no_gap_read, no_cap):
        """The ends read in the hole, as v1.37.0 did: the pairing alone
        still sets both carriageways at one height."""
        plans, _, stats = _seat(transformer, window)
        assert stats["pairs_unlevel"] == 0
        assert pair_step_m(carriageway_pairs(plans)[0]) <= BRIDGE_PAIR_LEVEL_OK_M

    @pytest.mark.parametrize("window", WINDOWS)
    def test_unpaired_they_differ(self, transformer, window, no_gap_read, no_cap, no_pairing):
        """The same with the pairing off: the carriageways split (by 1.4 m
        in the north window)."""
        plans, _, stats = _seat(transformer, window)
        assert stats["pairs_unlevel"] == 1
        assert stats["max_pair_step_m"] > BRIDGE_PAIR_LEVEL_OK_M

    def test_unpaired_they_differ_as_shipped(self, transformer, no_pairing):
        """The pairing off and nothing else: the south crossing's ends still
        differ (by 0.12 m)."""
        plans, _, stats = _seat(transformer, "south")
        assert stats["pairs_unlevel"] == 1

    def test_an_end_no_road_meets_is_not_raised(self):
        """Raising an end no road meets would leave it in the air: the
        higher end, which a road meets, comes down instead; with neither
        end met the deck keeps its slope (and is counted)."""
        from types import SimpleNamespace

        def deck():
            return SimpleNamespace(highway="service", height_a=10.0, height_b=12.0,
                                   joints=np.array([[0.0, 0.0], [10.0, 0.0]]))   # 11.3 deg

        rise = math.tan(math.radians(BRIDGE_MAX_DECK_SLOPE_DEG)) * 10.0
        plan = deck()
        assert road_bridges._cap_slope(plan, True, True)
        assert (plan.height_a, plan.height_b) == (pytest.approx(12.0 - rise), 12.0)
        plan = deck()
        assert road_bridges._cap_slope(plan, False, True)
        assert (plan.height_a, plan.height_b) == (10.0, pytest.approx(10.0 + rise))
        plan = deck()
        assert not road_bridges._cap_slope(plan, False, False)
        assert (plan.height_a, plan.height_b) == (10.0, 12.0)

    def test_a_shorter_twin_is_capped_too(self):
        """The longer deck's rise copied onto a twin of half its run would
        be twice as steep: capped again, then levelled."""
        from types import SimpleNamespace

        def deck(run, a, b):
            return SimpleNamespace(highway="primary", height_a=a, height_b=b,
                                   joints=np.array([[0.0, 0.0], [run, 0.0]]))

        long_, short = deck(40.0, 10.0, 12.5), deck(20.0, 10.6, 11.9)   # 3.6 deg, 3.7 deg
        group = [(long_, False), (short, False)]
        road_bridges._level_capped(group, {})
        for plan, _ in group:
            slope = math.degrees(math.atan2(abs(plan.height_b - plan.height_a),
                                            float(plan.joints[-1][0])))
            assert slope <= BRIDGE_MAX_DECK_SLOPE_DEG + 1e-6
        assert pair_step_m(group) <= 1e-9
        # Unguarded, the copy alone leaves the short deck too steep.
        long_, short = deck(40.0, 10.0, 12.5), deck(20.0, 10.6, 11.9)
        road_bridges._level_pair([(long_, False), (short, False)])
        assert math.degrees(math.atan2(short.height_b - short.height_a, 20.0)) > BRIDGE_MAX_DECK_SLOPE_DEG

    def test_crossing_decks_are_not_paired(self, transformer):
        plans, _, _ = _seat(transformer, "south")
        a, b = plans
        b.joints = np.array([[b.joints[0][0], b.joints[0][1]], [b.joints[0][0] + 26.0, b.joints[0][1]]])
        assert carriageway_pairs([a, b]) == []


class TestTheRoadUnder:
    def _excess(self, plans, bedded):
        """How far the ground stands above the road passing under a deck,
        on its bed's level part (built half width + ROAD_BED_MARGIN_M),
        under the deck. Returns ``(worst excess, cells checked)``."""
        rows, cols = bedded.shape
        rr, cc = np.mgrid[0:rows, 0:cols]
        x = cc * CELL
        z = (rows - 1 - rr) * CELL
        points = shapely.points(x.ravel(), z.ravel())
        worst, checked = -np.inf, 0
        for plan in plans:
            deck = LineString(plan.joints).buffer(plan.half_width_m, cap_style=2)
            for u in plan.under:
                if "line" not in u:
                    continue
                line = LineString(u["line"])
                level = u["half_m"] + ROAD_BED_MARGIN_M
                inside = shapely.contains(deck, points) & (shapely.distance(line, points) <= level)
                if not inside.any():
                    continue
                along = shapely.line_locate_point(line, points[inside])
                height = np.interp(along, u["line_s"], u["profile"])
                excess = bedded.ravel()[inside] - height
                worst = max(worst, float(excess.max()))
                checked += int(inside.sum())
        return worst, checked

    @pytest.mark.parametrize("window", WINDOWS)
    def test_it_keeps_its_bed_across_the_deck(self, transformer, window):
        plans, bedded, _ = _seat(transformer, window)
        worst, checked = self._excess(plans, bedded)
        assert checked >= 20
        assert worst <= 0.05

    @pytest.mark.parametrize("window", WINDOWS)
    def test_without_the_cut_it_runs_through_a_notch(self, transformer, window, monkeypatch):
        monkeypatch.setattr(road_bridges, "_cut_for_what_passes_under", lambda *a, **k: None)
        plans, bedded, _ = _seat(transformer, window)
        worst, _ = self._excess(plans, bedded)
        assert worst > 1.0

    @pytest.mark.parametrize("window", WINDOWS)
    def test_the_deck_ends_still_meet_their_approaches(self, transformer, window):
        """The cut keeps off the abutments: under the deck's overhang the
        ground stays at its underside, where the approaches are held."""
        from services.utils.terrain_surface import sample_surface_local

        plans, bedded, _ = _seat(transformer, window)
        for plan in plans:
            for end, y in ((plan.joints[0], plan.height_a), (plan.joints[-1], plan.height_b)):
                g = float(sample_surface_local(bedded, [end[0]], [end[1]], SIZE)[0])
                assert abs(g - y) < 0.5, (plan.osm_ids, g, y)


class TestTold:
    def test_the_summary_carries_slope_and_pairing(self, transformer):
        plans, _, stats = _seat(transformer, "south")
        summary = bridge_summary(plans, {"ways": 2}, stats, {})
        for key in ("max_deck_slope_deg", "decks_too_steep", "slope_capped",
                    "carriageway_pairs", "max_pair_step_m", "pairs_unlevel"):
            assert key in summary
        assert summary["carriageway_pairs"] == 1

    def test_place_counts_a_steep_deck(self, transformer):
        from services.forest_planter import TerrainHeights

        plans, bedded, _ = _seat(transformer, "south")
        _, ok = road_bridges.place_bridges(plans, TerrainHeights(bedded, CELL))
        assert ok["decks_too_steep"] == 0 and ok["max_slope_deg"] <= BRIDGE_MAX_DECK_SLOPE_DEG
        plans[0].height_a += 5.0
        _, bad = road_bridges.place_bridges(plans, TerrainHeights(bedded, CELL))
        assert bad["decks_too_steep"] == 1
        assert bad["max_slope_deg"] > BRIDGE_MAX_DECK_SLOPE_DEG

    def test_a_steep_deck_and_an_unlevel_pair_are_warned(self):
        from services.map_generator import note_bridges
        from services.setup_guide_generator import SetupGuideGenerator

        summary = {"bridge_ways": 4, "decks": 4, "spans": 4, "pillars": 0, "shared_ways": 0,
                   "lifted": 0, "off_terrain": 0, "unseated": 0, "ends_off": 0, "failed": False,
                   "max_deck_slope_deg": 8.1, "decks_too_steep": 1, "carriageway_pairs": 2,
                   "max_pair_step_m": 3.5, "pairs_unlevel": 1, "slope_capped": 0}

        class Job:
            def __init__(self):
                self.degradations = []
                self.logs = []

            def add_log(self, text, level="info"):
                self.logs.append((level, text))

        job = Job()
        note_bridges(job, {}, summary)
        warnings = [t for level, t in job.logs if level == "warning"]
        assert any("1 road deck(s) steeper than 4 degrees" in t and "8.1" in t for t in warnings)
        assert any("1 crossing(s) whose carriageways' decks differ" in t for t in warnings)
        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.bridges = summary
        guide._ditch_note = guide._stream_crossing_note = lambda: ""
        assert "steeper than 4 degrees" in guide._bridge_note()

        job = Job()
        note_bridges(job, {}, {**summary, "decks_too_steep": 0, "pairs_unlevel": 0})
        assert not [t for level, t in job.logs if level == "warning"]


class TestLaidAgain:
    @pytest.mark.parametrize("window", WINDOWS)
    def test_a_second_bed_on_the_same_plans_seats_them_the_same(self, transformer, window):
        """The pipeline lays the bed again round the buildings it would
        harm, on the same plans: the decks come out at the same heights."""
        roads = _roads(transformer, window)
        plans, _ = plan_bridges(roads, transformer)
        build_road_bed(_ground(window), roads, transformer, CELL, bridges=plans)
        first = [(p.height_a, p.height_b, p.lift_m) for p in plans]
        build_road_bed(_ground(window), roads, transformer, CELL, bridges=plans)
        again = [(p.height_a, p.height_b, p.lift_m) for p in plans]
        for x, y in zip(again, first):
            assert x == pytest.approx(y, abs=1e-6)
