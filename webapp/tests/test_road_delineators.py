"""#590: white edge posts along the motorways, trunk and primary roads, as
Everon lines its main road (``config.road_delineators``)."""

import math
import re

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

import config.road_delineators as cfg
from services.road_delineators import (
    DelineatorRoad,
    plan_delineators,
    stations,
    wants_posts,
)

BOUNDS = (2048.0, 2048.0)
HALF = 4.0
REACH = HALF + cfg.DELINEATOR_EDGE_OFFSET_M


def _road(coords=((500.0, 1000.0), (1500.0, 1000.0)), highway="primary", oneway="",
          osm_id=1, half=HALF, tunnel=False, bridge=False, **kw):
    return DelineatorRoad(LineString(coords), half, highway, "", oneway, osm_id, tunnel,
                          bridge=bridge, **kw)


def _arc(cx, cz, r, a0, a1, n=400):
    return [(cx + r * math.cos(a0 + (a1 - a0) * k / n), cz + r * math.sin(a0 + (a1 - a0) * k / n))
            for k in range(n + 1)]


def _side_rows(posts, road):
    """``{side: [station, ...]}`` sorted along ``road``."""
    out = {}
    for p in posts:
        out.setdefault(p.side, []).append(road.line.project(Point(p.x, p.z)))
    return {k: sorted(v) for k, v in out.items()}


def _z_axis(post):
    a = math.radians(post.yaw)
    return math.sin(a), math.cos(a)


# ---------------------------------------------------------------------------
# The prefab
# ---------------------------------------------------------------------------

class TestPrefab:
    def test_is_the_measured_base_game_post(self):
        p = cfg.DELINEATOR_PREFAB
        assert p.path == "Prefabs/Structures/Signs/Traffic/VergePost/PlasticVergePost_01.et"
        assert p.guid == "91F76899E60C7F41"
        assert p.cls == "SCR_DestructibleEntity"
        assert p.relative_y is False
        assert p.reference == "{91F76899E60C7F41}" + p.path

    def test_is_checked_against_the_game(self):
        from tests.vanilla_resources import collect_config_references

        refs = collect_config_references()
        assert refs[cfg.DELINEATOR_PREFAB.path] == cfg.DELINEATOR_PREFAB.guid


# ---------------------------------------------------------------------------
# Which roads
# ---------------------------------------------------------------------------

class TestClasses:
    @pytest.mark.parametrize("highway", ["motorway", "trunk", "primary"])
    def test_major_roads_get_posts(self, highway):
        result = plan_delineators([_road(highway=highway)], bounds=BOUNDS)
        assert result["stats"]["posts"] >= 33
        assert result["stats"]["by_class"] == {highway: result["stats"]["posts"]}

    @pytest.mark.parametrize("highway", ["secondary", "tertiary", "residential", "track",
                                         "motorway_link", "trunk_link", "primary_link"])
    def test_other_roads_get_none(self, highway):
        assert plan_delineators([_road(highway=highway)], bounds=BOUNDS)["posts"] == []

    def test_classes_are_config(self):
        assert cfg.DELINEATOR_CLASSES == frozenset({"motorway", "trunk", "primary"})

    def test_motorroad_and_ref_are_counted(self):
        road = _road(highway="trunk", motorroad="yes", ref="E18")
        stats = plan_delineators([road], bounds=BOUNDS)["stats"]
        assert stats["motorroads"] == 1 and stats["refs"] == ["E18"]


# ---------------------------------------------------------------------------
# Spacing, sides, offset, yaw
# ---------------------------------------------------------------------------

class TestLayout:
    def test_stations_keep_vanilla_spacing(self):
        s = stations(1000.0)
        assert len(s) == 33
        assert np.allclose(np.diff(s), 1000.0 / 33)
        assert s[0] == pytest.approx(1000.0 - s[-1])
        assert stations(10.0) == [5.0] and stations(0.0) == []

    def test_ways_meeting_end_to_end_keep_the_spacing_across_the_joint(self):
        for a, b in ((140.0, 95.0), (1000.0, 61.0), (44.0, 44.0)):
            sa, sb = stations(a), stations(b)
            assert abs((a - sa[-1]) + sb[0] - cfg.DELINEATOR_SPACING_M) <= 0.5 * cfg.DELINEATOR_SPACING_M

    def test_straight_road_pairs_at_vanilla_spacing(self):
        road = _road()
        posts = plan_delineators([road], bounds=BOUNDS)["posts"]
        rows = _side_rows(posts, road)
        assert set(rows) == {1, -1}
        for side, s in rows.items():
            assert len(s) == 33
            gaps = np.diff(s)
            assert np.all(np.abs(gaps - cfg.DELINEATOR_SPACING_M) <= 1.0)
        # In pairs: each left post has a right one at its station.
        assert np.allclose(rows[1], rows[-1], atol=0.01)

    def test_side_offset_from_the_built_edge(self):
        road = _road()
        for p in plan_delineators([road], bounds=BOUNDS)["posts"]:
            assert abs(p.z - 1000.0) == pytest.approx(REACH, abs=0.05)
            assert (p.z > 1000.0) == (p.side > 0)

    def test_yaw_turns_local_z_at_the_road(self):
        road = _road()
        for p in plan_delineators([road], bounds=BOUNDS)["posts"]:
            dx, dz = _z_axis(p)
            assert dx == pytest.approx(0.0, abs=1e-6)
            assert dz == pytest.approx(-1.0 if p.side > 0 else 1.0, abs=1e-6)

    def test_curve_keeps_the_spacing_and_the_offset(self):
        # R = 150 m: vanilla sets them no closer in a curve.
        road = _road(_arc(1000.0, 1000.0, 150.0, 0.0, math.pi))
        posts = plan_delineators([road], bounds=BOUNDS)["posts"]
        rows = _side_rows(posts, road)
        for side, s in rows.items():
            gaps = np.diff(s)
            assert np.all(np.abs(gaps - cfg.DELINEATOR_SPACING_M) <= 1.0)
        for p in posts:
            r = math.hypot(p.x - 1000.0, p.z - 1000.0)
            assert abs(r - 150.0) == pytest.approx(REACH, abs=0.1)

    def test_straight_into_curve_leaves_no_gap(self):
        coords = [(400.0, 850.0), (1000.0, 850.0)] + _arc(1000.0, 1000.0, 150.0, -math.pi / 2, 0.0)[1:]
        road = _road(coords)
        posts = plan_delineators([road], bounds=BOUNDS)["posts"]
        for side, s in _side_rows(posts, road).items():
            assert np.max(np.diff(s)) <= cfg.DELINEATOR_SPACING_M + 1.0

    def test_one_way_carriageway_gets_its_right_edge_only(self):
        road = _road(oneway="yes")
        posts = plan_delineators([road], bounds=BOUNDS)["posts"]
        assert posts and all(p.side == -1 and p.z < 1000.0 for p in posts)
        back = _road(oneway="-1")
        posts = plan_delineators([back], bounds=BOUNDS)["posts"]
        assert posts and all(p.side == 1 and p.z > 1000.0 for p in posts)

    def test_a_motorway_is_one_way_unless_tagged_otherwise(self):
        posts = plan_delineators([_road(highway="motorway")], bounds=BOUNDS)["posts"]
        assert posts and all(p.side == -1 for p in posts)
        posts = plan_delineators([_road(highway="motorway", oneway="no")], bounds=BOUNDS)["posts"]
        assert {p.side for p in posts} == {1, -1}


# ---------------------------------------------------------------------------
# Where not
# ---------------------------------------------------------------------------

class TestExceptions:
    def test_no_post_at_a_junction(self):
        main = _road()
        side = _road(((1000.0, 1000.0 + HALF), (1000.0, 1300.0)), highway="tertiary",
                     osm_id=2, half=3.0)
        posts = plan_delineators([main, side], bounds=BOUNDS)["posts"]
        assert posts
        for p in posts:
            assert side.line.distance(Point(p.x, p.z)) >= 3.0 + cfg.DELINEATOR_JUNCTION_CLEAR_M - 1e-6

    def test_a_footway_beside_blocks_nothing(self):
        main = _road()
        alone = plan_delineators([main], bounds=BOUNDS)["posts"]
        walk = _road(((500.0, 1000.0 + REACH + 2.0), (1500.0, 1000.0 + REACH + 2.0)),
                     highway="footway", osm_id=3, half=1.0)
        with_walk = plan_delineators([main, walk], bounds=BOUNDS)["posts"]
        assert len(with_walk) == len(alone)

    def test_none_on_a_bridge_or_in_a_tunnel(self):
        assert plan_delineators([_road(bridge=True)], bounds=BOUNDS)["posts"] == []
        assert plan_delineators([_road(tunnel=True)], bounds=BOUNDS)["posts"] == []
        assert not wants_posts(_road(bridge=True)) and not wants_posts(_road(tunnel=True))

    def test_none_by_a_deck_or_a_tunnel_mouth(self):
        # The generator grows the deck and the mouth by their clear distance.
        deck = box(950.0, 990.0, 1050.0, 1010.0).buffer(cfg.DELINEATOR_DECK_CLEAR_M)
        mouth = Point(700.0, 1000.0).buffer(HALF + cfg.DELINEATOR_TUNNEL_CLEAR_M)
        posts = plan_delineators([_road()], keep_out=[deck, mouth], bounds=BOUNDS)["posts"]
        assert posts
        for p in posts:
            assert not (940.0 - 1e-6 < p.x < 1060.0 + 1e-6)
            assert Point(p.x, p.z).distance(Point(700.0, 1000.0)) >= HALF + cfg.DELINEATOR_TUNNEL_CLEAR_M - 1e-6

    def test_none_along_a_guard_rail(self):
        from config.barriers import GUARD_RAIL_EDGE_M

        # Where the barriers lay a guard rail: GUARD_RAIL_EDGE_M outside the edge.
        rail = LineString([(800.0, 1000.0 + HALF + GUARD_RAIL_EDGE_M),
                           (1200.0, 1000.0 + HALF + GUARD_RAIL_EDGE_M)])
        posts = plan_delineators([_road()], keep_out=[rail.buffer(cfg.DELINEATOR_RAIL_CLEAR_M)],
                                 bounds=BOUNDS)["posts"]
        north = [p for p in posts if p.side > 0]
        assert north and all(not (800.0 <= p.x <= 1200.0) for p in north)
        # The other side keeps its posts.
        assert any(800.0 <= p.x <= 1200.0 for p in posts if p.side < 0)

    def test_none_by_a_lamp(self):
        lamp = Point(1000.0, 1000.0 + REACH)
        posts = plan_delineators([_road()], keep_out=[lamp.buffer(cfg.DELINEATOR_LAMP_CLEAR_M)],
                                 bounds=BOUNDS)["posts"]
        assert all(Point(p.x, p.z).distance(lamp) >= cfg.DELINEATOR_LAMP_CLEAR_M for p in posts)

    def test_a_blocked_post_slides_but_never_changes_side(self):
        road = _road()
        s0 = stations(road.line.length)[16]
        x0 = 500.0 + s0
        block = box(x0 - 2.0, 1000.0, x0 + 2.0, 1010.0)       # the north post's spot only
        posts = plan_delineators([road], keep_out=[block], bounds=BOUNDS)["posts"]
        north = sorted(p.x for p in posts if p.side > 0)
        south = sorted(p.x for p in posts if p.side < 0)
        assert len(north) == len(south) == 33
        slid = min(north, key=lambda x: abs(x - x0))
        assert 2.0 <= abs(slid - x0) <= cfg.DELINEATOR_SLIDE_SHARE * cfg.DELINEATOR_SPACING_M
        assert any(abs(x - x0) < 0.01 for x in south)

    def test_left_out_when_there_is_no_room(self):
        road = _road()
        wall = box(500.0, 1000.0 + HALF, 1500.0, 1010.0)
        result = plan_delineators([road], keep_out=[wall], bounds=BOUNDS)
        assert all(p.side < 0 for p in result["posts"])
        assert result["stats"]["skipped"] == 33

    def test_kept_inside_the_terrain(self):
        road = _road(((0.0, 1000.0), (300.0, 1000.0)))
        for p in plan_delineators([road], bounds=BOUNDS)["posts"]:
            assert p.x >= 2.0

    def test_a_broken_road_costs_only_itself(self, monkeypatch):
        import services.road_delineators as mod

        real = mod._line_road

        def flaky(road, ground, spots):
            if road.osm_id == 1:
                raise ValueError("bad geometry")
            return real(road, ground, spots)

        monkeypatch.setattr(mod, "_line_road", flaky)
        good = _road(((500.0, 1500.0), (1500.0, 1500.0)), osm_id=2)
        result = plan_delineators([_road(), good], bounds=BOUNDS)
        assert result["posts"] and all(p.osm_id == 2 for p in result["posts"])


# ---------------------------------------------------------------------------
# Against vanilla: Everon's main road
# ---------------------------------------------------------------------------

class TestAgainstVanilla:
    # Everon, RG_Road_Asphalt_E_01_DashedLine (12 m): rows 29.9 m apart in
    # curves and on the straight, 0.28 m outside the built edge (census
    # 2026-12-17, config.road_delineators).
    VANILLA_SPACING_M = 29.9
    VANILLA_OFFSET_M = 0.28

    @pytest.mark.parametrize("coords", [
        ((300.0, 1000.0), (1700.0, 1000.0)),
        tuple(_arc(1000.0, 1000.0, 200.0, 0.0, 1.5 * math.pi)),
    ])
    def test_spacing_and_offset_match_everon(self, coords):
        road = _road(coords, half=6.0)
        posts = plan_delineators([road], bounds=BOUNDS)["posts"]
        gaps = np.concatenate([np.diff(s) for s in _side_rows(posts, road).values()])
        assert np.median(gaps) == pytest.approx(self.VANILLA_SPACING_M, rel=0.1)
        offsets = [road.line.distance(Point(p.x, p.z)) - 6.0 for p in posts]
        assert np.median(offsets) == pytest.approx(self.VANILLA_OFFSET_M, rel=0.1)


# ---------------------------------------------------------------------------
# The layer, the blocks, the log and the guide
# ---------------------------------------------------------------------------

from tests.test_barriers import BBOX, CELL, N, SIZE  # noqa: E402


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:25833", terrain_size_m=SIZE)


def _generator(transformer, road_tags=None):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    g = np.full((N, N), 40.0, dtype=np.float32)
    g[0, 0] = 0.0
    return EnfusionProjectGenerator(
        map_name="T",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        },
        transformer=transformer, elevation_array=g, road_tags=road_tags,
        building_data={"buildings": []},
    )


_POST = re.compile(r'^(\w+) : "\{([0-9A-F]{16})\}([^"]+)" \{[^\n]*\n coords ([-\d.]+) ([-\d.]+) ([-\d.]+)\n'
                   r' angleY ([-\d.]+)\n\}', re.M)


class TestLayer:
    def _gen(self, transformer, highway="primary", tags=None, **road):
        gen = _generator(transformer, tags)
        gen._road_lines_written = [({"osm_id": 7, "highway_type": highway, "width_m": 8.0, **road},
                                    [(400.0, 500.0), (800.0, 500.0)])]
        gen._reset_tree_state()
        return gen

    def test_layer_writes_absolute_y_posts(self, transformer):
        gen = self._gen(transformer)
        layer = gen._generate_delineators_layer()
        assert layer
        found = _POST.findall(layer)
        assert len(found) == gen.delineators_block()["posts"] > 20
        ground = gen._built_ground()[0]
        for cls, guid, path, x, y, z, yaw in found:
            assert (cls, guid, path) == (cfg.DELINEATOR_PREFAB.cls, cfg.DELINEATOR_PREFAB.guid,
                                         cfg.DELINEATOR_PREFAB.path)
            want = float(ground.at(np.array([float(x)]), np.array([float(z)]))[0])
            assert float(y) == pytest.approx(want, abs=0.01) and float(y) > 1.0
            assert abs(abs(float(z) - 500.0) - REACH) < 0.01
        # Trees keep off the posts.
        x0, z0 = float(found[0][3]), float(found[0][5])
        assert any(g.contains(Point(x0, z0)) for g in gen._clear_ground)

    def test_no_post_no_layer(self, transformer):
        gen = self._gen(transformer, highway="secondary")
        assert gen._generate_delineators_layer() is None
        assert gen.delineators_block() == {"failed": False, "posts": 0, "stats": {}}

    def test_none_on_a_bridge_road(self, transformer):
        gen = self._gen(transformer, is_bridge=True)
        assert gen._generate_delineators_layer() is None

    def test_one_way_tag_reaches_the_plan(self, transformer):
        gen = self._gen(transformer, tags={7: {"oneway": "yes", "motorroad": "yes", "ref": "E4"}})
        gen._generate_delineators_layer()
        posts = gen.delineator_result["posts"]
        assert posts and all(p.side == -1 for p in posts)
        assert gen.delineators_block()["stats"]["refs"] == ["E4"]

    def test_lamps_and_rails_are_kept_off(self, transformer):
        from services.street_lights import Lamp

        import config.street_lights as lights

        gen = self._gen(transformer)
        lamp_at = (600.0, 500.0 + REACH)
        gen.light_result = {"lamps": [Lamp(lights.LAMP_MAIN, *lamp_at, 0.0, "street", 7)]}
        _, keep_out = gen._delineator_inputs()
        assert any(g.contains(Point(*lamp_at)) for g in keep_out)

    def test_failure_costs_nothing(self, transformer, monkeypatch):
        import services.road_delineators as mod

        monkeypatch.setattr(mod, "plan_delineators", lambda *a, **k: 1 / 0)
        gen = self._gen(transformer)
        assert gen._generate_delineators_layer() is None
        assert gen.delineators_block()["failed"] is True


class TestBlocksAndGuide:
    def test_osm_service_keeps_motorroad_and_ref(self):
        from services.osm_service import _process_road_elements

        elem = {"type": "way", "id": 5,
                "tags": {"highway": "trunk", "motorroad": "yes", "ref": "E18"},
                "geometry": [{"lat": 59.0, "lon": 13.0}, {"lat": 59.001, "lon": 13.0}]}
        props = _process_road_elements([elem])[0]["properties"]
        assert props["motorroad"] == "yes" and props["ref"] == "E18"

    def test_road_tags_by_way_carries_them(self):
        from services.map_generator import road_tags_by_way

        fc = {"features": [{"properties": {"osm_id": 1, "motorroad": "yes", "ref": "E18"}}]}
        assert road_tags_by_way(fc) == {1: {"motorroad": "yes", "ref": "E18"}}

    def test_log(self):
        from services.map_generator import delineators_log

        assert delineators_log({"posts": 0}) is None
        assert delineators_log({"failed": True})[1] == "warning"
        msg, level = delineators_log({"posts": 66, "stats": {"roads": 1, "lined_m": 1000.0,
                                                             "skipped": 2}})
        assert level == "success" and "66" in msg and "66 per km" in msg

    def test_manifest(self):
        from services.import_manifest import _road_delineators

        assert _road_delineators(None)["detected"] is False
        block = _road_delineators({"posts": 5, "failed": False, "stats": {}})
        assert block["detected"] is True and block["addon"] is None

    def test_guide_section(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.metadata = {"road_delineators": {"posts": 12, "stats": {
            "roads": 2, "lined_m": 400.0, "skipped": 1, "by_class": {"trunk": 12}}}}
        text = guide._delineators_section()
        assert "delineators.layer" in text and "**12**" in text and "PlasticVergePost_01" in text
        guide.metadata = {}
        assert guide._delineators_section() == ""
