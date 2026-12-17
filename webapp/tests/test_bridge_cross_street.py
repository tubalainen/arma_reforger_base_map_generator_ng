"""#447: a deck whose approach meets a cross street before it can ramp down.

Lillehammer (NO) has short service bridges whose approach is a stub of a
few metres to a residential street on a lower terrace: the deck was seated
on the stub's own ground at the bank, the street's bed (laid after the
stub's, over it) took the ground under the deck's end, and the end stood a
metre and more above it. The owner's choice (option 2): an end counts as
held only if its approach has room to ramp down before that street; if not,
the deck comes down at that end, within the 4 degree cap of a road deck.
No ramp onto the street, no ground raised. A footbridge keeps its seat.

The map here is drawn to the same shape: the street runs north-south on a
terrace 1.5 m under the bank, a service stub of ``stub`` metres leaves it
east to an 8 m bridge over a dip, and a long service road runs on east.
"""

import numpy as np
import pytest

import services.road_bridges as road_bridges
from config.bridges import BRIDGE_END_STEP_OK_M, BRIDGE_MAX_DECK_SLOPE_DEG
from services.forest_planter import TerrainHeights
from services.road_bed import build_road_bed
from services.road_bridges import bridge_summary, deck_slope_deg, mark_ends_on_water, place_bridges, plan_bridges
from services.road_processor import classify_road_features

SIZE = (128.0, 128.0)
CELL = 2.0
N = 65
BBOX = {"west": 13.30, "south": 59.42, "east": 13.3025, "north": 59.4212}
BANK_X, DECK_A_X, DECK_B_X = 60.0, 60.0, 68.0
TOP, TERRACE, DIP = 100.0, 98.5, 96.0


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _road(transformer, oid, highway, points, bridge=False):
    props = {"osm_id": oid, "osm_ids": [oid], "highway": highway, "width": "",
             "bridge": "yes" if bridge else "no", "tunnel": "no", "ditch": False,
             "inferred_width_m": 5.0 if highway == "residential" else 3.5}
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": coords}}


def _map(transformer, stub, deck_class="service", under=False, steep=False, turn=False,
         far_road=True):
    """``(roads, ground)``. ``under``: a track in the dip, under the deck.
    ``steep``: no terrace; the stub climbs the whole way at 10 %. ``turn``:
    the approach leaves the bridge's end northwards, away from the street
    ``stub`` metres west, which the deck's overhang runs on to.
    ``far_road``: the service road on east of the bridge."""
    street = DECK_A_X - stub
    approach = ([(DECK_A_X, 64.0), (DECK_A_X + 4.0, 90.0), (DECK_A_X + 4.0, 118.0)] if turn
                else [(street, 64.0), (DECK_A_X, 64.0)])
    feats = [
        _road(transformer, 1, "residential", [(street, 10.0), (street, 64.0), (street, 118.0)]),
        _road(transformer, 2, deck_class, approach),
        _road(transformer, 3, deck_class, [(DECK_A_X, 64.0), (DECK_B_X, 64.0)], bridge=True),
    ]
    if far_road:
        feats.append(_road(transformer, 4, "service", [(DECK_B_X, 64.0), (118.0, 64.0)]))
    if under:
        feats.append(_road(transformer, 5, "track", [(64.0, 10.0), (64.0, 118.0)]))
    x = np.tile(np.arange(N) * CELL, (N, 1))
    ground = np.full((N, N), TOP, dtype=np.float32)
    if steep:
        rise = x < BANK_X
        ground[rise] = TOP - 0.10 * (BANK_X - x[rise])
    else:
        ground[x <= street + 2.0] = TERRACE
        bank = (x > street + 2.0) & (x < BANK_X)
        ground[bank] = TERRACE + (x[bank] - street - 2.0) / (BANK_X - street - 2.0) * (TOP - TERRACE)
    ground[(x > DECK_A_X + 1.0) & (x < DECK_B_X - 1.0)] = DIP
    roads = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "")
    return roads, ground


def _two_bridges(transformer, lifted=False, street=54.0):
    """Two 8 m bridges 12 m apart on one service road, the street crossing
    the road between them at ``street`` (x): ``(roads, ground)``.
    ``lifted``: a track under the first, which lifts it."""
    feats = [
        _road(transformer, 1, "residential", [(street, 10.0), (street, 118.0)]),
        _road(transformer, 7, "service", [(10.0, 64.0), (40.0, 64.0)]),
        _road(transformer, 6, "service", [(40.0, 64.0), (48.0, 64.0)], bridge=True),
        _road(transformer, 2, "service", [(48.0, 64.0), (60.0, 64.0)]),
        _road(transformer, 3, "service", [(60.0, 64.0), (68.0, 64.0)], bridge=True),
        _road(transformer, 4, "service", [(68.0, 64.0), (118.0, 64.0)]),
    ]
    if lifted:
        feats.append(_road(transformer, 5, "track", [(44.0, 10.0), (44.0, 118.0)]))
    x = np.tile(np.arange(N) * CELL, (N, 1))
    ground = np.full((N, N), TOP, dtype=np.float32)
    ground[(x > max(street - 5.0, 49.0)) & (x < min(street + 5.0, 59.0))] = TERRACE
    for a, b in ((40.0, 48.0), (60.0, 68.0)):
        ground[(x > a + 1.0) & (x < b - 1.0)] = DIP
    roads = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "")
    return roads, ground


def _steps(plans, bedded):
    heights = TerrainHeights(bedded, CELL)
    out = {}
    for p in plans:
        ys = p.joint_heights()
        out[p.osm_ids[0]] = [
            float(np.asarray(heights.at(np.array([e[0]]), np.array([e[1]])))[0]) - float(y)
            for e, y in ((p.joints[0], ys[0]), (p.joints[-1], ys[-1]))
        ]
    return out


def _seat(transformer, **kw):
    """``(deck, steps at its ends, bed stats, place stats)``."""
    roads, ground = _map(transformer, **kw)
    plans, _ = plan_bridges(roads, transformer)
    bedded, stats = build_road_bed(ground, roads, transformer, CELL, bridges=plans)
    heights = TerrainHeights(bedded, CELL)
    _, placed = place_bridges(plans, heights)
    (deck,) = [p for p in plans if 3 in p.osm_ids]
    ys = deck.joint_heights()
    steps = [
        float(np.asarray(heights.at(np.array([end[0]]), np.array([end[1]])))[0]) - float(y)
        for end, y in ((deck.joints[0], ys[0]), (deck.joints[-1], ys[-1]))
    ]
    return deck, steps, stats["bridges"], placed


@pytest.fixture
def no_rule(monkeypatch):
    """v1.38.0: an end is held wherever an approach arrives."""
    monkeypatch.setattr(road_bridges, "_ramp_limit", lambda *a, **k: None)
    monkeypatch.setattr(road_bridges, "_overhang_limit", lambda *a, **k: None)


class TestCrossStreet:
    def test_as_shipped_the_end_stands_above_the_street(self, transformer, no_rule):
        """The defect is in the map: a 3 m stub, the end a metre up."""
        deck, steps, _, placed = _seat(transformer, stub=3.0)
        assert steps[0] < -0.5
        assert placed["ends_off"] >= 1

    @pytest.mark.parametrize("stub", [3.0, 5.0])
    def test_the_deck_comes_down_to_the_street(self, transformer, stub):
        deck, steps, stats, placed = _seat(transformer, stub=stub)
        assert abs(steps[0]) <= BRIDGE_END_STEP_OK_M
        assert abs(steps[1]) <= BRIDGE_END_STEP_OK_M
        assert placed["ends_off"] == 0
        assert stats["ends_to_junction"] == 1
        # Within the cap: the far end came down with it.
        assert deck_slope_deg(deck) <= BRIDGE_MAX_DECK_SLOPE_DEG + 0.05
        assert deck.height_a < TOP - 1.0

    @pytest.mark.parametrize("stub", [3.0, 5.0, 8.0])
    def test_no_end_is_worse_for_it(self, transformer, monkeypatch, stub):
        """With room or without, neither end lies further off the ground
        than as shipped."""
        _, steps, _, _ = _seat(transformer, stub=stub)
        with monkeypatch.context() as m:
            m.setattr(road_bridges, "_ramp_limit", lambda *a, **k: None)
            m.setattr(road_bridges, "_overhang_limit", lambda *a, **k: None)
            _, shipped, _, _ = _seat(transformer, stub=stub)
        for new, old in zip(steps, shipped):
            assert abs(new) <= abs(old) + 0.05

    def test_a_long_steep_approach_keeps_the_seat(self, transformer):
        """A road steeper than the ramp by itself, a long way to its street
        (v1.38.0 Lillehammer, a residential deck): it is no junction to
        come down to."""
        deck, steps, stats, _ = _seat(transformer, stub=45.0, steep=True)
        assert stats["ends_to_junction"] == 0
        assert deck.height_a == pytest.approx(TOP, abs=1e-6)
        assert max(abs(s) for s in steps) <= BRIDGE_END_STEP_OK_M

    def test_an_overhang_on_the_street_comes_down_to_it(self, transformer, monkeypatch):
        """The approach turns away at the bridge's end; the deck's overhang
        runs on to the street (v1.38.0 Lillehammer 1158646322)."""
        with monkeypatch.context() as m:
            m.setattr(road_bridges, "_overhang_limit", lambda *a, **k: None)
            _, shipped, _, _ = _seat(transformer, stub=3.0, turn=True)
        deck, steps, stats, _ = _seat(transformer, stub=3.0, turn=True)
        assert shipped[0] < -0.5
        assert abs(steps[0]) <= BRIDGE_END_STEP_OK_M
        assert stats["ends_to_junction"] == 1

    def test_a_street_by_the_node_but_clear_of_the_end_asks_nothing(self, transformer):
        """A street ends 5 m north of the bridge's end, on lower ground, clear
        of the deck's end past the overhang (v1.38.0 Lillehammer 230913420,
        flush, would have come down 1.6 m)."""
        feats = [
            _road(transformer, 1, "residential", [(62.0, 69.0), (62.0, 118.0)]),
            _road(transformer, 2, "service", [(10.0, 64.0), (DECK_A_X, 64.0)]),
            _road(transformer, 3, "service", [(DECK_A_X, 64.0), (DECK_B_X, 64.0)], bridge=True),
            _road(transformer, 4, "service", [(DECK_B_X, 64.0), (118.0, 64.0)]),
        ]
        x = np.tile(np.arange(N) * CELL, (N, 1))
        z = ((N - 1) - np.tile(np.arange(N)[:, None], (1, N))) * CELL
        ground = np.full((N, N), TOP, dtype=np.float32)
        ground[(np.abs(x - 62.0) <= 4.0) & (z >= 67.0)] = TERRACE
        ground[(x > DECK_A_X + 1.0) & (x < DECK_B_X - 1.0) & (z < 67.0)] = DIP
        roads = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "")
        plans, _ = plan_bridges(roads, transformer)
        _, stats = build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        assert stats["bridges"]["ends_to_junction"] == 0
        assert plans[0].height_a == pytest.approx(TOP, abs=0.05)

    def test_a_footbridge_keeps_its_seat(self, transformer):
        deck, _, stats, _ = _seat(transformer, stub=3.0, deck_class="cycleway")
        assert stats["ends_to_junction"] == 0
        assert deck.height_a > TOP - 0.5

    def test_a_deck_lifted_over_a_road_is_not_let_down(self, transformer):
        """Lifted to clear the track under it, the deck would only be lifted
        further at the far end: it keeps its seat."""
        deck, _, stats, _ = _seat(transformer, stub=3.0, under=True)
        assert deck.lift_m > 0.0
        assert stats["ends_to_junction"] == 0


class TestGuards:
    def test_a_deck_one_end_of_which_no_road_meets_keeps_its_seat(self, transformer, monkeypatch):
        roads, ground = _map(transformer, stub=3.0, far_road=False)
        plans, _ = plan_bridges(roads, transformer)
        build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        seat = (plans[0].height_a, plans[0].height_b)
        with monkeypatch.context() as m:
            m.setattr(road_bridges, "_ramp_limit", lambda *a, **k: None)
            m.setattr(road_bridges, "_overhang_limit", lambda *a, **k: None)
            shipped, _ = plan_bridges(roads, transformer)
            build_road_bed(ground, roads, transformer, CELL, bridges=shipped)
        assert seat == pytest.approx((shipped[0].height_a, shipped[0].height_b), abs=1e-6)

    @pytest.mark.parametrize("lifted,street", [(False, 54.0), (True, 54.0), (True, 58.0)])
    def test_a_road_between_two_bridges_is_not_pulled_from_under_the_first(
            self, transformer, monkeypatch, lifted, street):
        """The street crosses the short road between two bridges. The first
        deck comes down to it, or (``lifted`` over a track) keeps its seat;
        the second, whose end that road is too, does not pull it down from
        under the first's end (v1.38.0 Lillehammer, 3.9 m)."""
        roads, ground = _two_bridges(transformer, lifted, street)
        plans, _ = plan_bridges(roads, transformer)
        bedded, _ = build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        steps = _steps(plans, bedded)
        with monkeypatch.context() as m:
            m.setattr(road_bridges, "_ramp_limit", lambda *a, **k: None)
            m.setattr(road_bridges, "_overhang_limit", lambda *a, **k: None)
            shipped_plans, _ = plan_bridges(roads, transformer)
            shipped_bed, _ = build_road_bed(ground, roads, transformer, CELL, bridges=shipped_plans)
        shipped = _steps(shipped_plans, shipped_bed)
        for key in steps:
            for new, old in zip(steps[key], shipped[key]):
                assert abs(new) <= abs(old) + 0.05, (key, steps, shipped)

    def test_laid_again_it_comes_down_the_same(self, transformer):
        roads, ground = _map(transformer, stub=3.0)
        plans, _ = plan_bridges(roads, transformer)
        build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        first = (plans[0].height_a, plans[0].height_b, plans[0].lift_m)
        build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        assert (plans[0].height_a, plans[0].height_b, plans[0].lift_m) == pytest.approx(first, abs=1e-6)
        assert first[0] < TOP - 1.0


class TestCounted:
    def test_an_end_no_road_meets_is_marked(self, transformer):
        roads, ground = _map(transformer, stub=3.0)
        roads["features"] = [f for f in roads["features"] if f["properties"]["osm_id"] != 4]
        plans, _ = plan_bridges(roads, transformer)
        build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        (deck,) = plans
        assert deck.end_roads == (True, False)

    def test_an_end_over_water_is_marked(self, transformer):
        roads, ground = _map(transformer, stub=8.0)
        plans, _ = plan_bridges(roads, transformer)
        build_road_bed(ground, roads, transformer, CELL, bridges=plans)
        (deck,) = plans
        water = np.zeros((N, N), dtype=bool)
        x, z = deck.joints[-1]
        water[int(round((N - 1) - z / CELL)), int(round(x / CELL))] = True
        mark_ends_on_water(plans, water, SIZE)
        assert deck.end_water == (False, True)

    def test_the_summary_carries_the_counts(self):
        summary = bridge_summary([], {}, {"ends_to_junction": 2},
                                 {"ends_off": 5, "ends_off_water": 2, "ends_off_no_road": 1})
        assert (summary["ends_off_water"], summary["ends_off_no_road"], summary["ends_to_junction"]) == (2, 1, 2)
