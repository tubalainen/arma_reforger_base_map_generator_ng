"""#466: gardens round houses: the plot, its fence or hedge with a gate
towards the road, and what grows in it."""

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point

import config.gardens as cfg
import services.gardens as gd
import tests.test_forest_planter as T
from services.forest_planter import TerrainHeights
from services.gardens import garden_plots, has_garden, plan_gardens, plant_garden, plot_edges


def _houses(types=None, at=None, size=(12.0, 9.0)):
    """Houses measured by the real extractor (``size`` m footprints), as in
    test_forest_planter; ``types`` sets each one's building type."""
    from services.feature_extractor import extract_building_features

    at = at or T.BUILDINGS_AT
    types = types or ["house"] * len(at)
    features = []
    for idx, ((lon, lat), kind) in enumerate(zip(at, types)):
        m_lon = 111320.0 * math.cos(math.radians(lat))
        dx, dy = size[0] / 2 / m_lon, size[1] / 2 / 110540.0
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy],
                [lon - dx, lat + dy], [lon - dx, lat - dy],
            ]]},
            "properties": {"osm_id": 900 + idx, "building_type": kind, "height": 0, "name": ""},
        })
    return extract_building_features(T._collection(*features), "SE")["buildings"]


ROAD = LineString([(700.0, T.ROAD_Z), (1300.0, T.ROAD_Z)])


@pytest.fixture(scope="module")
def plots():
    return garden_plots(_houses(), T._Transformer(), [(ROAD, 3.0)])


# Three houses in a row, 20 m apart: 7.5 m between the walls, so their
# lawns and plot edges overlap.
CLOSE_AT = [(1.10, 1.15), (1.12, 1.15), (1.14, 1.15)]


@pytest.fixture(scope="module")
def close():
    return garden_plots(_houses(at=CLOSE_AT), T._Transformer(), [(ROAD, 3.0)])


class TestWhichHouses:
    @pytest.mark.parametrize("kind", ["house", "detached", "farm", "residential"])
    def test_houses_and_farmhouses_have_one(self, kind):
        assert has_garden(_houses([kind])[0])

    @pytest.mark.parametrize("kind", ["apartments", "industrial", "garage", "barn"])
    def test_flats_industry_and_outbuildings_do_not(self, kind):
        assert not has_garden(_houses([kind])[0])

    @pytest.mark.parametrize("kind", ["retail", "commercial"])
    def test_a_shop_has_one_only_when_drawn_as_a_house(self, kind):
        # #479, owner 2026-12-14: a small shop the ladder draws as a house
        # is a house on the map and gets a garden; one drawn as a shop does not.
        shop = _houses([kind])[0]
        assert has_garden(shop)
        assert not has_garden(dict(shop, enfusion_prefab="Prefabs/Structures/Commercial/Shop_E_01.et"))

    def test_a_house_with_a_paved_yard_has_none(self, monkeypatch):
        import services.building_yards as by

        monkeypatch.setattr(by, "yard_of", lambda b: ("asphalt", 10.0))
        assert not has_garden(_houses()[0])

    def test_an_unplaced_building_has_none(self):
        house = dict(_houses()[0], enfusion_prefab=None)
        assert not has_garden(house)


class TestPlots:
    def test_every_house_has_a_plot_in_key_order(self, plots):
        assert [p.key for p in plots] == sorted(f"id:{900 + i}" for i in range(5))

    def test_the_plot_is_the_lawn(self, plots):
        from services.building_yards import lawn_reach_m

        houses = {f"id:{h['osm_id']}": h for h in _houses()}
        for p in plots:
            assert p.reach == pytest.approx(lawn_reach_m(houses[p.key]))
            assert p.whole_edge.contains(p.box)

    def test_neighbours_do_not_share_ground(self, close):
        # Overlapping lawns: each piece of ground belongs to one plot.
        assert any(a.whole_edge.intersects(b.whole_edge) for a in close for b in close if a is not b)
        for i, a in enumerate(close):
            for b in close[i + 1:]:
                assert a.lawn.intersection(b.lawn).area < 1e-6
                assert a.edge.intersection(b.edge).area < 1e-6

    def test_the_way_in_faces_the_nearest_road(self, plots):
        near = [p for p in plots if p.road_point is not None]
        assert near
        for p in near:
            assert p.gate is not None
            assert p.gate.centroid.distance(ROAD) < p.box.centroid.distance(ROAD)
            assert p.way_in.intersects(p.gate)

    def test_a_house_far_from_any_road_has_no_gate(self, plots):
        # The back row is more than 150 m from the road.
        far = [p for p in plots if p.box.centroid.distance(ROAD) > cfg.GARDEN_ROAD_REACH_M]
        assert far
        assert all(p.gate is None and p.way_in is None for p in far)

    def test_the_plan_is_the_same_every_time(self):
        a = plan_gardens(_houses(), T._Transformer(), [(ROAD, 3.0)])
        b = plan_gardens(_houses()[::-1], T._Transformer(), [(ROAD, 3.0)])
        assert [p.key for p in a.plots] == [p.key for p in b.plots]
        assert [(e.key, e.kind, e.family, e.line.wkt) for e in a.edges] == \
               [(e.key, e.kind, e.family, e.line.wkt) for e in b.edges]


class TestEdges:
    def test_a_shared_edge_is_drawn_once(self, close):
        edges = plot_edges(close)
        lines = [e.line for e in edges]
        total = sum(line.length for line in lines)
        assert shapely.union_all(lines).length == pytest.approx(total, rel=1e-6)
        # ... and none runs through a neighbour's share of the ground: the
        # earlier plot's edge is the border between them.
        for e in edges:
            for p in close:
                if p.key != e.key:
                    assert e.line.intersection(p.edge.buffer(-0.05)).length < 1e-6

    def test_plants_stay_in_their_share_of_a_shared_lawn(self, close):
        for p in close:
            for planting in plant_garden(p, None, 3):
                pts = _xz([planting])
                for q in close:
                    if q.key != p.key:
                        assert not shapely.contains_xy(q.lawn, pts[:, 0], pts[:, 1]).any()

    def test_the_edge_runs_round_the_plot_but_for_the_gate(self, plots):
        edges = plot_edges(plots)
        for p in plots:
            mine = [e.line for e in edges if e.key == p.key]
            assert mine
            if p.gate is not None:
                assert not any(line.intersects(p.gate.buffer(-0.05)) for line in mine)
        first = plots[0]
        drawn = sum(e.line.length for e in edges if e.key == first.key)
        gate = cfg.GARDEN_GATE_WIDTH_M if first.gate is not None else 0.0
        assert drawn == pytest.approx(first.whole_edge.exterior.length - gate, abs=0.5)

    def test_cut_ground_and_mapped_barriers_are_left_open(self, plots):
        first = plots[0]
        x0, z0, x1, z1 = first.whole_edge.bounds
        road = LineString([(x0 - 5, (z0 + z1) / 2), (x1 + 5, (z0 + z1) / 2)]).buffer(3.0)
        fence = LineString([(x0, z0 - 1), (x0, z1 + 1)])
        edges = plot_edges(plots[:1], cut=road, existing=fence)
        for e in edges:
            assert e.line.intersection(road.buffer(-0.01)).length < 1e-6
            assert e.line.distance(fence) >= cfg.GARDEN_EDGE_OSM_BARRIER_M - 1e-6

    def test_mostly_fence_some_hedge(self):
        kinds = [gd.edge_kind(f"id:{i}") for i in range(4000)]
        hedge = sum(k == "hedge" for k, _ in kinds) / len(kinds)
        assert hedge == pytest.approx(cfg.GARDEN_HEDGE_SHARE, abs=0.03)
        families = {f for k, f in kinds if k == "fence"}
        assert families == set(cfg.GARDEN_FENCE_FAMILIES)


def _plants(plot, blocked=None, seed=1):
    out = {}
    for planting in plant_garden(plot, blocked, seed):
        out.setdefault(planting.group, []).append(planting)
    return out


def _xz(plantings):
    return np.array([(x, z) for p in plantings for x, z in zip(p.x, p.z)]).reshape(-1, 2)


class TestPlanting:
    def test_every_plant_stands_in_its_own_plot(self, plots):
        for p in plots:
            inside = p.lawn.intersection(p.edge.buffer(-cfg.GARDEN_EDGE_CLEARANCE_M + 1e-6))
            for seed in range(5):
                for group in _plants(p, seed=seed).values():
                    pts = _xz(group)
                    assert shapely.contains_xy(inside, pts[:, 0], pts[:, 1]).all()

    def test_woody_plants_keep_off_the_walls_and_the_way_in(self, plots):
        for p in plots:
            for seed in range(8):
                plants = _plants(p, seed=seed)
                for group, wall in (("fruit_trees", cfg.GARDEN_FRUIT_WALL_M),
                                    ("yard_trees", cfg.GARDEN_YARD_TREE_WALL_M),
                                    ("bushes", cfg.GARDEN_WALL_CLEARANCE_M)):
                    pts = _xz(plants.get(group, []))
                    if not len(pts):
                        continue
                    d = shapely.distance(p.box, shapely.points(pts))
                    assert d.min() >= wall - 1e-6, group
                    if p.way_in is not None:
                        assert not shapely.contains_xy(p.way_in, pts[:, 0], pts[:, 1]).any()

    def test_nettles_grow_by_the_walls(self, plots):
        lo, hi = cfg.GARDEN_NETTLE_WALL_M
        got = 0
        for p in plots:
            for seed in range(5):
                pts = _xz(_plants(p, seed=seed).get("nettles", []))
                if len(pts):
                    d = shapely.distance(p.box, shapely.points(pts))
                    assert ((d >= lo - 1e-6) & (d <= hi * math.sqrt(2) + 1e-6)).all()
                    got += len(pts)
        assert got > 0

    def test_blocked_ground_stays_bare(self, plots):
        p = plots[0]
        blocked = p.lawn.centroid.buffer(1000.0)
        assert plant_garden(p, blocked, 1) == []
        half = shapely.box(*p.lawn.bounds).intersection(
            shapely.box(p.box.centroid.x, -1e6, 1e6, 1e6))
        for seed in range(5):
            for group in _plants(p, half, seed).values():
                pts = _xz(group)
                assert not shapely.contains_xy(half, pts[:, 0], pts[:, 1]).any()

    def test_the_plants_vary_by_house_and_repeat_by_seed(self, plots):
        a = [(g, len(v)) for g, v in sorted(_plants(plots[0], seed=7).items())]
        b = [(g, len(v)) for g, v in sorted(_plants(plots[0], seed=7).items())]
        assert a == b
        assert len({str(_xz(sum(_plants(p, seed=3).values(), [])).round(2).tolist()) for p in plots}) == len(plots)

    def test_a_smaller_plot_grows_less(self, plots):
        p = plots[0]
        small = gd.Plot(p.key, p.box, p.reach, p.box.buffer(4.0, quad_segs=4),
                        p.edge, p.whole_edge, p.road_point, p.front, p.way_in, p.gate)
        def woody(plot):
            n = 0
            for seed in range(60):
                plants = _plants(plot, seed=seed)
                n += sum(len(x) for g in ("fruit_trees", "bushes", "yard_trees") for x in plants.get(g, []))
            return n
        assert woody(small) < woody(p) / 2

    @staticmethod
    def _woody_means(monkeypatch, density):
        monkeypatch.setattr(gd, "GARDEN_WOODY_DENSITY", density)
        house = dict(_houses()[0])
        plot = garden_plots([house], T._Transformer(), [])[0]
        plot = gd.Plot(plot.key, plot.box, 12.0, plot.box.buffer(12.0, quad_segs=4),
                       plot.box.buffer(11.5, join_style="mitre"), plot.box.buffer(11.5, join_style="mitre"))
        out = {"fruit_trees": [], "bushes": [], "yard_trees": [], "nettles": []}
        for seed in range(800):
            plants = _plants(plot, seed=seed)
            for group in out:
                out[group].append(sum(len(x) for x in plants.get(group, [])))
        return {g: np.array(v) for g, v in out.items()}

    def test_at_density_one_the_counts_match_vanilla(self, monkeypatch):
        # One house alone, a 12 m lawn, no road: the counts measured round
        # Everon's and Arland's houses (fruit ~1.1, bushes median 6).
        got = self._woody_means(monkeypatch, 1.0)
        assert 0.8 < got["fruit_trees"].mean() < 1.4
        assert 4 <= np.median(got["bushes"]) <= 8
        assert 0.3 < got["yard_trees"].mean() < 0.6

    def test_the_owner_asked_for_twice_the_woody_plants(self, monkeypatch):
        assert cfg.GARDEN_WOODY_DENSITY == 2.0
        one = self._woody_means(monkeypatch, 1.0)
        two = self._woody_means(monkeypatch, 2.0)
        for group in ("fruit_trees", "bushes", "yard_trees"):
            assert 1.7 < two[group].mean() / one[group].mean() < 2.3, group
        # Nettles are not scaled.
        assert abs(two["nettles"].mean() - one["nettles"].mean()) < 0.5

    def test_potato_rows_run_along_the_bed(self, plots, monkeypatch):
        monkeypatch.setattr(gd, "GARDEN_KITCHEN_SHARE", 1.0)
        monkeypatch.setattr(gd, "GARDEN_VEGETABLES", (cfg.GARDEN_VEGETABLES[0],))
        assert cfg.GARDEN_VEGETABLES[0].along_z
        beds = 0
        for p in plots:
            for planting in _plants(p, seed=2).get("vegetables", []):
                beds += 1
                pts = _xz([planting])
                yaw = np.array(planting.yaw)
                assert np.isfinite(yaw).all()
                # The row's own direction, from its first two plants.
                d = pts[1] - pts[0]
                bearing = math.degrees(math.atan2(d[0], d[1]))
                diff = (yaw - bearing + 90.0) % 180.0 - 90.0
                assert np.abs(diff).max() <= 5.0 + 1e-6
        assert beds > 0

    def test_a_kitchen_garden_sits_behind_the_house(self, plots, monkeypatch):
        monkeypatch.setattr(gd, "GARDEN_KITCHEN_SHARE", 1.0)
        for p in plots:
            if p.front is None:
                continue
            for planting in _plants(p, seed=4).get("vegetables", []):
                centre = _xz([planting]).mean(axis=0)
                assert Point(centre).distance(ROAD) > p.box.centroid.distance(ROAD)


class TestStanding:
    def test_on_the_ground_with_a_scale_in_range(self, plots):
        heights = TerrainHeights(np.full((1025, 1025), 40.0), 2.0)
        rng = np.random.default_rng(0)
        for planting in plant_garden(plots[0], None, 5):
            stood = gd.stand_planting(planting, heights, rng)
            assert len(stood) == len(planting)
            assert np.allclose(stood.y, 40.0)
            lo = np.array([planting.species[k].scale_min for k in stood.kind])
            hi = np.array([planting.species[k].scale_max for k in stood.kind])
            assert ((stood.scale >= lo) & (stood.scale <= hi)).all()


class TestOnAMap:
    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory):
        # Houses and a road, no forest, no OSM tree or barrier features: the
        # gardens must not wait for any of them.
        tmp = tmp_path_factory.mktemp("gardens")
        return T._generate(tmp, forest=[], gardens=True)

    def test_a_map_of_houses_alone_gets_gardens_and_fences(self, generated):
        gen, layers = generated
        counts = gen.garden_counts
        assert counts["plots"] == 5
        assert counts["fenced_plots"] + counts["hedged_plots"] == 5
        assert counts["fruit_trees"] + counts["bushes"] + counts["nettles"] > 0
        assert "Gardens round houses (#466)" in layers["vegetation"]
        by_kind = gen.barrier_result["stats"]["by_kind"]
        assert by_kind["garden_fence"]["pieces"] > 0
        assert "GardenFence" in layers["barriers"]
        assert "// garden id:9" in layers["barriers"] and "osm way garden" not in layers["barriers"]

    @pytest.mark.parametrize("outbuilding", ["barn", "shed"])
    def test_nothing_grows_on_an_outbuilding_in_the_lawn(self, tmp_path, monkeypatch, outbuilding):
        # A barn (dirt yard) or a shed (no yard) 16 m east of a house,
        # inside its lawn.
        from shapely.geometry import Polygon

        from services.building_pads import place_building
        from services.building_yards import building_box_ring
        from services.enfusion_project_generator import EnfusionProjectGenerator

        got = {}
        original = EnfusionProjectGenerator._plant_gardens

        def spy(self, *a, **kw):
            got["out"] = original(self, *a, **kw)
            return got["out"]

        monkeypatch.setattr(EnfusionProjectGenerator, "_plant_gardens", spy)
        buildings = _houses(["house", outbuilding], at=[(1.10, 1.15), (1.116, 1.15)])
        gen = EnfusionProjectGenerator(
            map_name="T", metadata=T._metadata(), road_data={"roads": [T._road()]},
            transformer=T._Transformer(), elevation_array=T._plane(2049, 2049),
            forest_features=T._collection(), water_features=T._collection(),
            building_data={"buildings": buildings},
        )
        gen.generate_all(tmp_path / "p")
        barn = buildings[1]
        ring = building_box_ring(place_building(barn, T._Transformer()), barn["enfusion_prefab"])
        keep_off = Polygon(ring).buffer(cfg.GARDEN_WALL_CLEARANCE_M - 1e-6, join_style="mitre")
        plants = [p for _, p, _ in got["out"]["plants"]]
        assert plants and gen.garden_counts["plots"] == 1
        assert gen.garden_counts["nettles"] > 0        # the house's own walls are not kept clear
        for p in plants:
            assert not shapely.contains_xy(keep_off, p.x, p.z).any()

    def test_the_metadata_and_the_guide_say_so(self, generated):
        from services.map_generator import barriers_block
        from services.setup_guide_generator import SetupGuideGenerator

        gen, _ = generated
        block = barriers_block({}, gen)          # no OSM barrier at all
        assert block["detected"] and block["ways"] == 0 and block["pieces"] > 0
        assert "garden_fence" in block["stats"]["by_kind"]
        guide = SetupGuideGenerator("T", {"forest_trees": gen.tree_summary()})
        sentence = guide._garden_sentence()
        assert sentence.startswith("\n\n5 houses have a garden")
        assert SetupGuideGenerator("T", {"forest_trees": {}})._garden_sentence() == ""

    def test_counted_in_the_tree_total_and_the_summary(self, generated):
        gen, _ = generated
        planted = sum(v for k, v in gen.garden_counts.items()
                      if k in ("hedge_bushes", "fruit_trees", "bushes", "yard_trees", "nettles", "vegetables"))
        assert gen.tree_count == planted
        assert gen.tree_summary()["gardens"] == gen.garden_counts

    def test_switched_off_there_is_nothing(self, tmp_path):
        gen, layers = T._generate(tmp_path, forest=[], gardens=False)
        assert gen.garden_counts == {}
        assert "Gardens round houses" not in layers.get("vegetation", "")
        assert not layers.get("barriers")

    def test_houses_in_a_forest_get_gardens_counted_once(self, tmp_path):
        # A forest round the houses: it keeps off their lawns, and the
        # gardens are planted in them.
        forest = [T._poly(T._ring(1.00, 1.05, 1.30, 1.30), leaf_type="needleleaved")]
        gen, _ = T._generate(tmp_path, forest=forest, gardens=True)
        assert gen.garden_counts["plots"] == 5
        forest_count = sum(int(f.get("tree_count") or 0) for f in gen.forest_splines)
        assert forest_count > 0
        written = gen.tree_count - forest_count - gen.edge_shrub_count
        assert written == sum(v for k, v in gen.garden_counts.items()
                              if k in ("hedge_bushes", "fruit_trees", "bushes", "yard_trees", "nettles", "vegetables"))
        assert gen.garden_counts["fruit_trees"] + gen.garden_counts["bushes"] > 0

    def test_a_garden_plant_too_close_to_a_forest_tree_is_dropped(self, plots):
        from config.forest_trees import TREE_MIN_SPACING_M
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="T", metadata=T._metadata(), transformer=T._Transformer(),
            elevation_array=T._plane(2049, 2049),
        )
        gen._garden_plan = gd.GardenPlan(plots[:1], [])
        planting = gd.Planting(cfg.GARDEN_BUSH_SPECIES, "bushes")
        planting.add(100.0, 100.0, 0)
        planting.add(200.0, 200.0, 0)
        stood = gd.stand_planting(planting, None, np.random.default_rng(0))
        stand = np.array([[100.0 + TREE_MIN_SPACING_M / 2.0, 100.0]])
        n = gen._write_gardens(
            {"plants": [(planting.species, stood, "bushes")], "hedge_blocks": [], "hedge_count": 0},
            [stand],
        )
        assert n == 1 and gen.garden_counts["bushes"] == 1
        assert " coords 200.000 0.000 200.000" in gen._extras_text
        assert " coords 100.000" not in gen._extras_text


class TestAtTheTerrainEdge:
    """#745: a house plot that reaches past the terrain's edge. Its hedge
    points had no ground there and were written with a NaN height, which
    Workbench reads as ``Unknown keyword 'an'``."""

    # Houses 4 m from the west edge and 4 m from the south edge: their
    # plots reach well past both.
    EDGE_AT = [(0.004, 1.15), (0.004, 1.18), (1.10, 0.004)]

    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory):
        mp = pytest.MonkeyPatch()
        mp.setattr(T, "BUILDINGS_AT", self.EDGE_AT)
        mp.setattr(gd, "GARDEN_HEDGE_SHARE", 1.0)   # every plot edge a hedge
        try:
            yield T._generate(tmp_path_factory.mktemp("edge"), forest=[], gardens=True)
        finally:
            mp.undo()

    def test_the_edge_houses_get_hedges(self, generated):
        gen, layers = generated
        assert gen.garden_counts["hedged_plots"] >= 2
        assert "GardenHedge" in layers["vegetation"]

    def test_no_layer_holds_a_nan_or_an_infinity(self, generated):
        import re

        _gen, layers = generated
        assert layers, "no layers written"
        bad = re.compile(r"(?<![\w.])-?(nan|inf)(?![\w])", re.IGNORECASE)
        for name, text in layers.items():
            hits = [ln for ln in text.splitlines() if bad.search(ln) and not ln.lstrip().startswith("//")]
            assert not hits, f"{name}: {hits[:3]}"

    def test_every_hedge_point_stays_on_the_terrain(self, generated):
        import re

        _gen, layers = generated
        text = layers["vegetation"]
        blocks = re.findall(r"PolylineShapeEntity GardenHedge\w* \{\n coords (\S+) (\S+) (\S+)\n Points \{\n(.*?)\n \}",
                            text, re.S)
        assert blocks
        for ox, _oy, oz, points in blocks:
            for px, _py, pz in re.findall(r"Position (\S+) (\S+) (\S+)", points):
                x, z = float(ox) + float(px), float(oz) + float(pz)
                assert x >= 0.0 and z >= 0.0, (x, z)
