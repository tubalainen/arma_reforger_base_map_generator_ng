"""#784: a pole the generator adds between mapped towers does not stand on a
sports pitch; lamps, fences and mapped poles keep off the football goals
(#736)."""

import math

import pytest
from shapely.geometry import LineString, Point, Polygon, box

import config.land_use_sites as cfg
import tests.test_forest_planter as T
from config.power_lines import FAMILIES
from services.football_pitches import goal_zone, plan_football_pitch
from services.land_use_sites import FOOTBALL
from tests.test_power_lines import _line, _plan, flat, transformer  # noqa: F401 - fixtures

EHV = FAMILIES["ehv_half"]
EHV_TAGS = {"voltage": "400000", "cables": "3"}


def _xz(result):
    return sorted((p["coords"][0], p["coords"][2]) for p in result["poles"])


def _mapped(result):
    return sorted(round(p["coords"][0], 1) for p in result["poles"] if p["mapped"])


class TestAddedPoles:
    # Floda: two towers 420 m apart, the line over a pitch between them. The
    # two added poles stand at 540 and 680.
    TOWERS = [(400.0, 1000.0), (820.0, 1000.0)]
    PITCH = box(630, 950, 730, 1050)

    def _run(self, transformer, flat, *ground, towers=TOWERS, **kw):  # noqa: F811
        return _plan(transformer, flat, _line(transformer, towers, **EHV_TAGS),
                     keep_out=list(ground), **kw)

    def test_the_pole_leaves_the_pitch_and_the_line_hangs_together(self, transformer, flat):  # noqa: F811
        before, r = self._run(transformer, flat), self._run(transformer, flat, self.PITCH)
        assert any(self.PITCH.contains(Point(p)) for p in _xz(before)), "a pole would stand there"
        poles = _xz(r)
        assert len(poles) == len(_xz(before)) == 4
        assert not any(self.PITCH.intersects(Point(p)) for p in poles)
        assert all(math.dist(a, b) <= EHV.max_span_m + 1e-6 for a, b in zip(poles, poles[1:]))
        assert r["stats"]["spans"] == 3 and r["stats"]["blocked_kept"] == 0
        assert r["stats"]["moved"] == 1

    def test_the_mapped_towers_stay(self, transformer, flat):  # noqa: F811
        assert _mapped(self._run(transformer, flat, self.PITCH)) == [400.0, 820.0]

    def test_a_pole_that_need_not_move_does_not(self, transformer, flat):  # noqa: F811
        before, r = self._run(transformer, flat), self._run(transformer, flat, self.PITCH)
        assert _xz(r)[1] == pytest.approx(_xz(before)[1], abs=0.01)

    def test_neighbours_give_way_when_one_move_is_not_enough(self, transformer, flat):  # noqa: F811
        # 560 from the first tower; its neighbour at 540 must follow so that
        # no span passes the cap.
        wide = box(590, 950, 760, 1050)
        poles = _xz(self._run(transformer, flat, wide))
        assert not any(wide.intersects(Point(p)) for p in poles)
        assert all(math.dist(a, b) <= EHV.max_span_m + 1e-6 for a, b in zip(poles, poles[1:]))

    def test_one_more_pole_where_the_spans_have_no_slack(self, transformer, flat):  # noqa: F811
        # 390 m, one pole in the middle, both spans at the cap: two are needed.
        towers = [(400.0, 1000.0), (790.0, 1000.0)]
        pitch = box(560, 950, 640, 1050)
        assert len(_xz(self._run(transformer, flat, towers=towers))) == 3
        r = self._run(transformer, flat, pitch, towers=towers)
        poles = _xz(r)
        assert len(poles) == 4 and not any(pitch.intersects(Point(p)) for p in poles)
        assert all(math.dist(a, b) <= EHV.max_span_m + 1e-6 for a, b in zip(poles, poles[1:]))

    def test_ground_wider_than_the_cap_keeps_the_pole_and_counts_it(self, transformer, flat):  # noqa: F811
        r = self._run(transformer, flat, box(500, 950, 720, 1050))
        assert r["stats"]["blocked_kept"] >= 1 and r["stats"]["spans"] >= 3

    def test_a_mapped_pole_on_a_pitch_is_not_respaced(self, transformer, flat):  # noqa: F811
        towers = [(400.0, 1000.0), (580.0, 1000.0), (760.0, 1000.0)]
        r = self._run(transformer, flat, box(530, 950, 630, 1050), towers=towers)
        assert _mapped(r) == [400.0, 580.0, 760.0]


# ---------------------------------------------------------------------------
# What stands on or in front of a goal
# ---------------------------------------------------------------------------

PITCH = box(0, 0, 105, 65)


def _goals(**kw):
    return plan_football_pitch("football_pitch 1", PITCH, **kw).objects


class TestTheGoalGivesWay:
    def test_the_zone_is_the_goal_and_the_ground_before_it(self):
        goal = min(_goals(), key=lambda g: g.x)
        zone = goal_zone(goal)
        assert zone.contains(goal.footprint().buffer(-0.01))
        assert zone.contains(Point(goal.x + cfg.GOAL_FRONT_M - 0.1, goal.z))
        assert not zone.contains(Point(goal.x + cfg.GOAL_FRONT_M + 0.1, goal.z))

    def test_to_a_mapped_pole_behind_it(self):
        pole = Point(-1.0, 32.5)
        goal = min(_goals(poles=[pole]), key=lambda g: g.x)
        assert goal_zone(goal).distance(pole) >= cfg.GOAL_POLE_CLEARANCE_M - 1e-6
        assert goal.x > min(_goals(), key=lambda g: g.x).x

    @pytest.mark.parametrize("kw", [
        {"poles": [Point(5.0, 32.5)]},
        {"existing": LineString([(6.0, 0), (6.0, 65)])},
        {"boxes": [box(6, 30, 8, 35)]},
    ], ids=["pole", "fence", "building"])
    def test_nothing_mapped_stands_in_front_of_a_goal(self, kw):
        assert len(_goals()) == 2 and _goals(**kw) == []

    def test_what_stands_by_the_road_has_room(self):
        """A lamp and a sign stand 1 m off a road's edge."""
        from config.road_signs import SIGN_EDGE_CLEARANCE_M, SIGN_PREFAB_WIDTH_M
        from config.street_lights import LAMP_EDGE_OFFSET_M

        assert cfg.GOAL_ROAD_CLEARANCE_M >= LAMP_EDGE_OFFSET_M + 1.0
        assert cfg.GOAL_ROAD_CLEARANCE_M >= SIGN_EDGE_CLEARANCE_M + max(SIGN_PREFAB_WIDTH_M.values()) + 0.5


@pytest.fixture(scope="module")
def generator(tmp_path_factory):
    land = T._collection(T._poly(T._ring(0.70, 1.02, 0.80, 1.08), type="pitch", sport="soccer", osm_id=12))
    gen, _ = T._generate(tmp_path_factory.mktemp("poles784"), forest=[], land_use=land)
    return gen


class TestTheOtherLayersKeepOff:
    def _zones(self, gen):
        zones = gen._goal_zones()
        assert len(zones) == 2
        return zones

    def test_no_lamp_on_the_pitch(self, generator):
        (plan,) = [p for p in generator._land_use_site_plans() if p.kind == FOOTBALL]
        keep_out = generator._light_inputs()[3]
        assert any(g.contains(plan.area.buffer(-0.01)) for g in keep_out)

    def test_a_mapped_tower_in_front_of_a_goal(self, generator, monkeypatch):
        """The planner hears of the map's own towers; with the power lines
        off none is placed, so none is in the way."""
        front = self._zones(generator)[0].centroid
        lon, lat = front.x / 1000.0, front.y / 1000.0       # the fixture's degrees
        monkeypatch.setattr(generator.transformer, "wgs84_to_local_arrays",
                            lambda lons, lats: (lons * 1000.0, lats * 1000.0), raising=False)
        line = {"type": "Feature", "properties": {"supports": [True, False]},
                "geometry": {"type": "LineString", "coordinates": [[lon, lat], [lon + 0.001, lat]]}}
        monkeypatch.setattr(generator, "power_features", {"features": [line]})
        for on, goals in ((True, 0), (False, 2)):
            monkeypatch.setattr(generator, "power_lines", on)
            monkeypatch.setattr(generator, "_site_plans", None)
            assert len(generator._goal_zones()) == goals
        monkeypatch.setattr(generator, "_site_plans", None)

    def test_no_generated_fence_through_a_goal(self, generator, monkeypatch):
        """A garden's or a works' fence drawn straight through both goals."""
        import services.land_use_sites as lus
        from config.barriers import FAMILIES as WALLS

        zones = self._zones(generator)
        a, b = (z.centroid for z in zones)
        through = LineString([(a.x, a.y), (b.x, b.y)])
        monkeypatch.setattr(lus, "fence_lines", lambda plans: [
            (through, "garden_fence", WALLS["wooden_fence_01"], "garden 1")])
        assert generator._generate_barriers_layer()
        laid = [LineString([(p[0], p[2]) for p in run.points]) for run in generator.barrier_result["runs"]]
        assert laid, "the fence must be laid beside the goals"
        inside = max(line.intersection(z).length for line in laid for z in zones)
        assert inside < 0.01, f"{inside:.2f} m of fence inside a goal's zone"

    def test_a_pole_keeps_its_arms_off_a_goal(self, generator, monkeypatch):
        import services.power_lines as pl

        seen = {}

        def fake(*a, keep_out=(), **k):
            seen["keep_out"] = list(keep_out)
            return {"poles": [], "wires": [], "corridors": [], "stats": {}}

        monkeypatch.setattr(pl, "plan_power", fake)
        monkeypatch.setattr(generator, "power_features", {"features": [{}]})
        monkeypatch.setattr(generator, "power_lines", True)
        generator._generate_powerlines_layer()
        for zone in self._zones(generator):
            beside = zone.buffer(cfg.GOAL_POLE_CLEARANCE_M - 0.1)
            assert any(g.buffer(1e-6).contains(beside) for g in seen["keep_out"])
