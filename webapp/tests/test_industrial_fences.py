"""#562: no net fence with barbed wire round houses; a fence or a wall
round some industrial sites."""

import pytest
import shapely
from shapely.geometry import LineString, Polygon

import config.gardens as garden_cfg
import config.industrial_fences as cfg
import services.industrial_fences as ifx
import tests.test_forest_planter as T
from config.barriers import FAMILIES
from services.gardens import edge_kind, garden_plots, plot_edges
from services.industrial_fences import (
    industrial_sites,
    is_works,
    plan_industrial_fences,
    site_enclosure,
    site_fences,
)
from tests.test_gardens import ROAD, _houses

FACTORY_HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"
HOUSE_PREFAB = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
# One hall alone, 150 m north of the road; and a pair 42 m apart (25 m
# between their walls: 7 m between the lines each would get alone).
ALONE = [(1.10, 1.15)]
PAIR = [(1.10, 1.15), (1.142, 1.15)]
FAR_APART = [(1.10, 1.15), (1.30, 1.15)]


def _works(at=ALONE, kinds=None):
    # The size of the office they are drawn as: a smaller works is a garage (#880).
    return _houses(kinds or ["industrial"] * len(at), at=at, size=(17.0, 15.0))


@pytest.fixture
def every_site(monkeypatch):
    """Every site enclosed: the share is its own test."""
    monkeypatch.setattr(ifx, "INDUSTRIAL_FENCE_SHARE", 1.0)


class TestHousesHaveNoBarbedWire:
    def test_the_net_fence_is_not_a_garden_fence(self):
        assert "net_fence_03" not in garden_cfg.GARDEN_FENCE_FAMILIES
        assert set(garden_cfg.GARDEN_FENCE_FAMILIES) <= set(FAMILIES)

    def test_no_plot_draws_it(self):
        kinds = [edge_kind(f"id:{n}") for n in range(2000)]
        fenced = [family for kind, family in kinds if kind == "fence"]
        assert len(fenced) > 1000, "control: most plots are fenced"
        assert set(fenced) == set(garden_cfg.GARDEN_FENCE_FAMILIES)
        assert "net_fence_03" not in fenced

    def test_no_garden_fence_on_a_map_is_one(self, tmp_path):
        gen, layers = T._generate(tmp_path, forest=[], gardens=True)
        runs = [r for r in gen.barrier_result["runs"] if r.kind == "garden_fence"]
        assert runs, "control: the houses are fenced"
        assert all(r.family.key != "net_fence_03" for r in runs)
        assert "NetFence_03" not in layers["barriers"]


class TestWhichBuildings:
    @pytest.mark.parametrize("kind", ["industrial", "warehouse"])
    def test_a_works_is_one(self, kind):
        assert is_works(_works(kinds=[kind])[0])

    def test_a_small_works_is_one_and_no_farm(self):
        # #880: 12 x 9 m is a garage, not the outbuildings' barn.
        (small,) = _houses(["industrial"], at=ALONE)
        assert small["enfusion_prefab"].endswith("HouseAddon_Garage_E_01.et")
        assert is_works(small)

    @pytest.mark.parametrize("kind", ["house", "farm", "barn", "retail", "apartments"])
    def test_other_buildings_are_not(self, kind):
        assert not is_works(_works(kinds=[kind])[0])

    def test_a_works_drawn_as_a_farm_building_is_not(self):
        cowshed = "Prefabs/Structures/Agriculture/CowShed_E_01/CowShed_E_01_short.et"
        assert not is_works(dict(_works()[0], enfusion_prefab=cowshed))

    @pytest.mark.parametrize("kind", ["barn", "shed", "sports_hall", "retail"])
    def test_a_building_only_drawn_as_a_factory_hall_is_not(self, kind):
        # A big Lantmäteriet outbuilding, sports hall or shop takes the
        # generic ladder and stands as a factory hall: the planting of #479
        # treats it as a works, the fence does not (a farm's barn with
        # barbed wire round it is the complaint).
        from services.yard_planting import yard_class

        hall = dict(_works(kinds=[kind])[0], enfusion_prefab=FACTORY_HALL)
        if kind != "barn":                      # a barn is a farm building whatever it is drawn as
            assert yard_class(hall) == "industrial", "control: it is drawn as a works"
        assert not is_works(hall)
        assert industrial_sites([hall], T._Transformer()) == []

    def test_a_works_drawn_as_a_house_is_not(self):
        # A small Lantmäteriet works takes the generic ladder: a cottage on
        # the map. It keeps its asphalt, and gets no barbed wire.
        works = _works()[0]
        assert is_works(works)
        assert not is_works(dict(works, enfusion_prefab=HOUSE_PREFAB))

    def test_an_unplaced_building_is_not(self):
        assert not is_works(dict(_works()[0], enfusion_prefab=None))


class TestSites:
    def test_the_ground_is_the_asphalt_and_a_little_more(self):
        from config.surfaces import YARD_SURFACES

        site, = industrial_sites(_works(), T._Transformer())
        reach = YARD_SURFACES["Building_Industrial"][1]
        assert site.ground.contains(site.boxes.buffer(reach))
        assert not site.ground.contains(site.boxes.buffer(reach + cfg.INDUSTRIAL_FENCE_OUTSIDE_YARD_M + 0.5))

    def test_halls_close_together_are_one_site(self):
        alone = [industrial_sites([b], T._Transformer())[0].ground for b in _works(PAIR)]
        assert alone[0].distance(alone[1]) > 5.0, "control: their own lines do not meet"
        sites = industrial_sites(_works(PAIR), T._Transformer())
        assert len(sites) == 1 and sites[0].members == ("id:900", "id:901")
        # One line round both: no alley between them.
        assert len(sites[0].ground.interiors) == 0
        assert sites[0].ground.contains(sites[0].boxes.convex_hull)

    def test_halls_far_apart_are_two(self):
        sites = industrial_sites(_works(FAR_APART), T._Transformer())
        assert [s.members for s in sites] == [("id:900",), ("id:901",)]

    def test_houses_are_in_no_site(self):
        sites = industrial_sites(_houses(), T._Transformer())
        assert sites == []


class TestSome:
    def test_some_are_enclosed_and_some_are_not(self):
        got = [site_enclosure(f"id:{n}") for n in range(4000)]
        share = sum(g is not None for g in got) / len(got)
        assert abs(share - cfg.INDUSTRIAL_FENCE_SHARE) < 0.03
        assert 0.0 < cfg.INDUSTRIAL_FENCE_SHARE < 1.0

    def test_the_mix_is_fences_and_walls_the_generator_can_lay(self):
        assert set(cfg.INDUSTRIAL_FENCE_FAMILIES) <= set(FAMILIES)
        got = [g for g in (site_enclosure(f"id:{n}") for n in range(4000)) if g]
        assert set(got) == set(cfg.INDUSTRIAL_FENCE_FAMILIES)
        # The owner's fence, a net with barbed wire, is the usual one; the
        # rest are walls.
        assert max(set(got), key=got.count) == "net_fence_03"
        assert any("wall" in g for g in got)

    def test_a_hut_gets_the_net_fence_never_a_wall(self, monkeypatch):
        # A pump house or a transformer hut tagged industrial: 85 m of
        # brick wall round 2 x 2 m is not a works.
        import services.building_yards as by

        monkeypatch.setattr(ifx, "INDUSTRIAL_FENCE_SHARE", 1.0)
        monkeypatch.setattr(ifx, "site_enclosure", lambda key: "brick_wall_02")
        hall, = industrial_sites(_works(), T._Transformer())
        assert hall.boxes.area >= cfg.INDUSTRIAL_WALL_MIN_HALL_M2 and hall.family == "brick_wall_02"
        monkeypatch.setattr(by, "building_box_ring", lambda placed, prefab: [
            (placed.centre_x + dx, placed.centre_z + dz) for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        hut, = industrial_sites(_works(), T._Transformer())
        assert hut.boxes.area == pytest.approx(4.0)
        assert hut.family == cfg.INDUSTRIAL_FENCE_SMALL_FAMILY == "net_fence_03"

    def test_the_same_site_every_time(self):
        a = plan_industrial_fences(_works(PAIR), T._Transformer(), [(ROAD, 3.0)])
        b = plan_industrial_fences(_works(PAIR)[::-1], T._Transformer(), [(ROAD, 3.0)])
        assert [(s.key, s.family) for s in a.sites] == [(s.key, s.family) for s in b.sites]
        assert [(f.key, f.family, f.line.wkt) for f in a.fences] == \
               [(f.key, f.family, f.line.wkt) for f in b.fences]

    def test_a_site_left_open_has_no_line(self, monkeypatch):
        monkeypatch.setattr(ifx, "INDUSTRIAL_FENCE_SHARE", 0.0)
        plan = plan_industrial_fences(_works(), T._Transformer(), [(ROAD, 3.0)])
        assert len(plan.sites) == 1 and plan.fences == []
        assert plan.counts() == {"sites": 1, "chosen": 0, "already_fenced": 0, "fenced": 0, "families": {}}


@pytest.mark.usefixtures("every_site")
class TestTheLine:
    def test_it_stands_outside_the_asphalt(self):
        from config.surfaces import YARD_SURFACES

        plan = plan_industrial_fences(_works(), T._Transformer(), [(ROAD, 3.0)])
        assert plan.fences
        site = plan.sites[0]
        for fence in plan.fences:
            assert fence.family == site.family
            assert fence.line.distance(site.boxes) >= YARD_SURFACES["Building_Industrial"][1]

    def test_a_gate_towards_the_nearest_road(self):
        plan = plan_industrial_fences(_works(), T._Transformer(), [(ROAD, 3.0)])
        site = plan.sites[0]
        outline = site.ground.exterior
        assert site.gate is not None
        assert site.gate.centroid.distance(ROAD) < site.boxes.centroid.distance(ROAD)
        laid = sum(f.line.length for f in plan.fences)
        assert laid == pytest.approx(outline.length - cfg.INDUSTRIAL_FENCE_GATE_WIDTH_M, abs=0.2)
        # One line round the site, open at the gate only.
        assert len(plan.fences) == 1
        assert not any(f.line.intersects(site.gate.buffer(-0.01)) for f in plan.fences)

    def test_a_gate_with_no_road_at_all(self):
        plan = plan_industrial_fences(_works(), T._Transformer())
        site = plan.sites[0]
        assert site.gate is not None
        assert sum(f.line.length for f in plan.fences) < site.ground.exterior.length - 7.0

    def test_a_road_into_the_site_is_the_way_in(self):
        site, = industrial_sites(_works(), T._Transformer())
        c = site.boxes.centroid
        drive = LineString([(c.x, c.y - 200.0), (c.x, c.y - 5.0)])      # ends at the hall
        fences = site_fences([site], [(drive, 2.0)])
        assert site.gate is None and fences
        road = drive.buffer(2.0 + cfg.INDUSTRIAL_FENCE_ROAD_CLEARANCE_M - 0.01)
        assert not any(f.line.intersects(road) for f in fences)
        assert sum(f.line.length for f in fences) == pytest.approx(
            site.ground.exterior.length - 2 * (2.0 + cfg.INDUSTRIAL_FENCE_ROAD_CLEARANCE_M), abs=0.2)

    def test_a_road_along_the_site_is_fenced_off_with_a_gate_in_it(self):
        # A road passing through the ground is not a way in: the fence
        # runs along its edge on the hall's side, with the gate in it.
        site, = industrial_sites(_works(), T._Transformer())
        minx, miny, maxx, maxy = site.ground.bounds
        c = site.boxes.centroid
        x = minx + 4.0                          # 4 m inside the fenced ground
        road = LineString([(x, c.y - 300.0), (x, c.y + 300.0)])
        edge = x + 1.5 + cfg.INDUSTRIAL_FENCE_ROAD_CLEARANCE_M
        fences = site_fences([site], [(road, 1.5)])
        assert fences
        assert all(f.line.bounds[0] >= edge for f in fences), "a stub stands on or beyond the road"
        # The whole of the hall's side is enclosed, less the gate.
        own = 2 * (maxx - edge) + 2 * (maxy - miny)
        laid = sum(f.line.length for f in fences)
        assert laid == pytest.approx(own - cfg.INDUSTRIAL_FENCE_GATE_WIDTH_M, abs=1.0)
        frontage = LineString([(edge + 0.05, miny), (edge + 0.05, maxy)]).buffer(0.2)
        along = sum(f.line.intersection(frontage).length for f in fences)
        assert along == pytest.approx((maxy - miny) - cfg.INDUSTRIAL_FENCE_GATE_WIDTH_M, abs=1.0)
        assert site.gate is not None and site.gate.centroid.distance(frontage) < 0.5
        # In the middle of the frontage, not at a corner of the site.
        assert abs(site.gate.centroid.y - (miny + maxy) / 2.0) < 0.5

    def test_a_road_clipping_a_corner_leaves_no_open_side(self):
        site, = industrial_sites(_works(), T._Transformer())
        minx, miny, maxx, maxy = site.ground.bounds
        road = LineString([(minx - 20.0, miny + 25.0), (minx + 25.0, miny - 20.0)])   # across the SW corner
        assert road.intersects(site.ground), "control: the road crosses the ground"
        fences = site_fences([site], [(road, 2.0)])
        laid = sum(f.line.length for f in fences)
        left = site.ground.difference(road.buffer(2.0 + cfg.INDUSTRIAL_FENCE_ROAD_CLEARANCE_M))
        own = max(left.geoms, key=lambda g: g.area).exterior.length     # the hall's side
        assert laid == pytest.approx(own - cfg.INDUSTRIAL_FENCE_GATE_WIDTH_M, abs=1.5)
        assert not any(f.line.intersects(road.buffer(2.0 + 0.5)) for f in fences)

    def test_a_road_between_two_halls_leaves_each_its_own_fence(self):
        sites = industrial_sites(_works(PAIR), T._Transformer())
        assert len(sites) == 1
        minx, miny, maxx, maxy = sites[0].ground.bounds
        x = (minx + maxx) / 2.0
        road = LineString([(x, miny - 300.0), (x, maxy + 300.0)])
        fences = site_fences(sites, [(road, 2.0)])
        west = [f for f in fences if f.line.bounds[2] < x]
        east = [f for f in fences if f.line.bounds[0] > x]
        assert west and east and len(west) + len(east) == len(fences)
        assert not any(f.line.intersects(road.buffer(2.0 + 0.5)) for f in fences)

    def test_nothing_on_other_buildings_or_house_plots(self):
        houses = _houses(["industrial", "house"], at=[(1.10, 1.15), (1.125, 1.15)])
        plots = garden_plots(houses, T._Transformer(), [(ROAD, 3.0)])
        assert len(plots) == 1
        plot = plots[0].whole_edge
        sites = industrial_sites(houses, T._Transformer())
        assert len(sites) == 1
        assert sites[0].ground.exterior.intersects(plot), "control: the line would cross the plot"
        fences = site_fences(sites, [(ROAD, 3.0)], cut=plots[0].box.buffer(1.5), plots=plot)
        assert fences
        for fence in fences:
            assert not fence.line.intersects(plot)
        # The house's own fence is still drawn (its side of the story).
        assert plot_edges(plots)

    def test_no_stub_between_two_cuts(self, monkeypatch):
        site, = industrial_sites(_works(), T._Transformer())
        outline = site.ground.exterior
        # Two neighbours' corners 5 m apart on the line: 3 m of it between them.
        cut = shapely.union_all([outline.interpolate(s).buffer(1.0) for s in (20.0, 25.0)])
        monkeypatch.setattr(ifx, "INDUSTRIAL_FENCE_MIN_RUN_M", 0.0)
        with_stub = site_fences([site], cut=cut)
        assert min(f.line.length for f in with_stub) == pytest.approx(3.0, abs=0.1), "control"
        monkeypatch.undo()
        monkeypatch.setattr(ifx, "INDUSTRIAL_FENCE_SHARE", 1.0)
        fences = site_fences([site], cut=cut)
        assert fences and len(fences) == len(with_stub) - 1
        assert min(f.line.length for f in fences) >= cfg.INDUSTRIAL_FENCE_MIN_RUN_M

    def test_a_mapped_fence_about_the_site_encloses_it_already(self):
        site, = industrial_sites(_works(), T._Transformer())
        minx, miny, maxx, maxy = site.ground.bounds
        # The property's own fence, mapped 20 m outside our line.
        mapped = LineString([(minx - 20, miny - 20), (maxx + 20, miny - 20)])
        assert site_fences([site], [(ROAD, 3.0)], mapped=mapped) == []
        assert site.mapped
        plan = ifx.SitePlan([site], [])
        assert plan.counts()["already_fenced"] == 1 and plan.counts()["fenced"] == 0

    def test_a_short_or_distant_mapped_fence_does_not(self):
        site, = industrial_sites(_works(), T._Transformer())
        minx, miny, maxx, _ = site.ground.bounds
        short = LineString([(minx - 20, miny - 20), (minx - 10, miny - 20)])
        distant = LineString([(minx, miny - 200), (maxx, miny - 200)])
        assert site_fences([site], [(ROAD, 3.0)], mapped=shapely.union_all([short, distant]))
        assert not site.mapped

    def test_not_along_a_mapped_hedge(self):
        site, = industrial_sites(_works(), T._Transformer())
        minx, miny, maxx, _ = site.ground.bounds
        hedge = LineString([(minx, miny), (maxx, miny)])                # on its south side
        fences = site_fences([site], existing=hedge)
        assert fences
        near = hedge.buffer(cfg.INDUSTRIAL_FENCE_OSM_BARRIER_M - 0.01)
        assert not any(f.line.intersects(near) for f in fences)


def _map(tmp_path, buildings, **options):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="T", metadata=T._metadata(), road_data={"roads": [T._road()]},
        transformer=T._Transformer(), elevation_array=T._plane(2049, 2049),
        forest_features=T._collection(), water_features=T._collection(),
        building_data={"buildings": buildings},
    )
    for key, value in options.items():
        setattr(gen, key, value)
    out = tmp_path / "p"
    gen.generate_all(out)
    return gen, {p.stem: p.read_text(encoding="utf-8") for p in out.rglob("*.layer")}


@pytest.mark.usefixtures("every_site")
class TestOnAMap:
    def test_a_works_gets_its_fence_in_the_barriers_layer(self, tmp_path):
        gen, layers = _map(tmp_path, _works(PAIR))
        by_kind = gen.barrier_result["stats"]["by_kind"]
        assert by_kind["industrial_fence"]["pieces"] > 0
        assert "IndustrialFence" in layers["barriers"]
        assert "// works id:900 | industrial_fence" in layers["barriers"]
        assert "osm way works" not in layers["barriers"]
        runs = [r for r in gen.barrier_result["runs"] if r.kind == "industrial_fence"]
        site = gen._industrial_plan.sites[0]
        assert {r.family.key for r in runs} == {site.family}
        # Every piece outside the asphalt, none in a hall.
        for run in runs:
            for piece in run.pieces:
                x, z = run.points[0][0] + piece.x, run.points[0][2] + piece.z
                assert shapely.Point(x, z).distance(site.boxes) > 7.0

    def test_without_gardens_too(self, tmp_path):
        gen, layers = _map(tmp_path, _works(), plant_gardens=False)
        assert gen.barrier_result["stats"]["by_kind"]["industrial_fence"]["runs"] >= 1

    def test_the_metadata_and_the_guide_say_so(self, tmp_path):
        from services.map_generator import barriers_block
        from services.setup_guide_generator import SetupGuideGenerator

        gen, _ = _map(tmp_path, _works(PAIR))
        block = barriers_block({}, gen)                  # no OSM barrier at all
        assert block["detected"] and block["ways"] == 0
        assert block["industrial_sites"] == {
            "sites": 1, "chosen": 1, "already_fenced": 0, "fenced": 1,
            "families": {gen._industrial_plan.sites[0].family: 1},
        }
        section = SetupGuideGenerator("T", {"barriers": block})._barriers_section()
        assert "| industrial fence |" in section
        assert "1 of the map's 1 industrial site(s) have a fence" in section

    def test_a_site_is_counted_fenced_only_when_a_line_was_laid(self, tmp_path):
        gen, _ = _map(tmp_path, _works(PAIR))
        assert gen._industrial_plan.counts()["fenced"] == 1
        assert gen._industrial_sites_block([])["fenced"] == 0
        assert gen._industrial_sites_block([])["chosen"] == 1

    def test_the_guide_says_nothing_on_a_map_without(self, tmp_path):
        from services.map_generator import barriers_block
        from services.setup_guide_generator import SetupGuideGenerator

        gen, _ = T._generate(tmp_path, forest=[], gardens=True)
        block = barriers_block({}, gen)
        assert block["industrial_sites"]["sites"] == 0
        assert "industrial site" not in SetupGuideGenerator("T", {"barriers": block})._barriers_section()

    def test_switched_off_there_is_none(self, tmp_path):
        gen, layers = _map(tmp_path, _works(), industrial_fences=False)
        assert gen.barrier_result is None or "industrial_fence" not in (
            gen.barrier_result["stats"].get("by_kind") or {})
        assert "IndustrialFence" not in layers.get("barriers", "")

    def test_a_works_drawn_as_a_house_gets_none(self, tmp_path):
        works = [dict(b, enfusion_prefab=HOUSE_PREFAB) for b in _works()]
        gen, layers = _map(tmp_path, works)
        assert "IndustrialFence" not in layers.get("barriers", "")

    def test_a_failure_costs_only_the_fences(self, tmp_path, monkeypatch):
        def boom(*a, **kw):
            raise RuntimeError("no sites today")

        monkeypatch.setattr(ifx, "industrial_sites", boom)
        gen, layers = _map(tmp_path, _houses(["industrial", "house"], at=[(1.10, 1.15), (1.30, 1.15)]))
        assert gen._industrial_plan is None
        assert "GardenFence" in layers["barriers"] or gen.garden_counts["hedged_plots"] == 1
