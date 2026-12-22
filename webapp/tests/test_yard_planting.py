"""#479: planting round farm buildings and works, and a garden for every
building drawn as a house."""

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString

import config.yard_planting as cfg
import services.yard_planting as yp
import tests.test_forest_planter as T
from services.building_yards import DWELLING_PREFABS, drawn_as_house, yard_of
from services.gardens import has_garden
from services.yard_planting import plant_yard, yard_class, yard_sites

ROAD = LineString([(700.0, T.ROAD_Z), (1300.0, T.ROAD_Z)])


def _buildings(types, at=None, size=(24.0, 12.0)):
    """Buildings measured by the real extractor (``size`` metres), one per
    ``types`` entry, on the Swedish ladder (the object pack's houses)."""
    from services.feature_extractor import extract_building_features

    at = at or T.BUILDINGS_AT
    features = []
    for idx, ((lon, lat), kind) in enumerate(zip(at, types)):
        m_lon = 111320.0 * math.cos(math.radians(lat))
        dx, dy = size[0] / 2.0 / m_lon, size[1] / 2.0 / 110540.0
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy],
                [lon - dx, lat + dy], [lon - dx, lat - dy],
            ]]},
            "properties": {"osm_id": 700 + idx, "building_type": kind, "height": 0, "name": ""},
        })
    return extract_building_features(T._collection(*features), "SE")["buildings"]


def _drawn_as_houses(types, size=(12.0, 9.0)):
    return _buildings(types, size=size)


# --- Part 2: every building drawn as a house gets a garden ------------------

class TestEveryHouseHasAGarden:
    TYPES = ["detached", "residential", "public", "civic", "yes"]

    def test_the_fixture_is_drawn_as_houses(self):
        # Presence first: the guard below is only as good as its input.
        houses = _drawn_as_houses(self.TYPES)
        assert len(houses) == len(self.TYPES)
        assert all(drawn_as_house(b) for b in houses), [b["enfusion_prefab"] for b in houses]

    def test_none_is_skipped(self):
        # Before #479 the public and civic houses (Lantmäteriet's
        # Samhällsfunktion: the red cottage of the owner's screenshot 7)
        # had neither a lawn nor a garden: 2 of 5 skipped. Now none.
        houses = _drawn_as_houses(self.TYPES)
        skipped = [b["building_type"] for b in houses if not has_garden(b)]
        assert skipped == []
        assert all(yard_of(b)[0] == "lawn" for b in houses)

    def test_a_shop_drawn_as_a_house_gets_a_garden_a_works_its_planting(self):
        # On a Lantmäteriet map a small shop or works takes the generic
        # ladder (#397) and is drawn as the pack's cottage. Owner 2026-12-14:
        # a shop drawn as a house gets the house's lawn and garden; a works
        # keeps its asphalt (#428) and gets the works' planting instead.
        cottage = "Prefabs/Structures/Houses/BIS_Retex/SFP_Retex_House_Wooden_E_1I01.et"
        shop, works = (dict(b, enfusion_prefab=cottage)
                       for b in _drawn_as_houses(["commercial", "industrial"]))
        assert drawn_as_house(shop) and drawn_as_house(works)
        assert yard_of(shop)[0] == "lawn" and has_garden(shop)
        assert yard_class(shop) is None
        assert yard_of(works)[0] == "asphalt" and not has_garden(works)
        assert yard_class(works) == "industrial"

    def test_a_shop_drawn_as_a_shop_keeps_its_paved_yard(self):
        shop = dict(_drawn_as_houses(["commercial"])[0],
                    enfusion_prefab="Prefabs/Structures/Commercial/Shop_E_01.et")
        assert not drawn_as_house(shop)
        assert yard_of(shop)[0] == "asphalt" and not has_garden(shop)

    def test_flats_are_still_left_out(self):
        assert not has_garden(_drawn_as_houses(["apartments"])[0])

    def test_the_dwelling_prefabs_are_houses(self):
        assert DWELLING_PREFABS
        for path in DWELLING_PREFABS:
            assert "/Houses/" in path and "Shed" not in path and "Garage" not in path

    def test_a_church_or_a_shed_is_not_a_house(self):
        b = _drawn_as_houses(["outbuilding"], size=(4.0, 3.0))[0]
        assert not drawn_as_house(b)
        assert not has_garden(b)


# --- Part 1: planting round farms and works ---------------------------------

FARM_AT = [(1.10, 1.15), (1.13, 1.15), (1.16, 1.15), (1.10, 1.18), (1.13, 1.18)]


@pytest.fixture(scope="module")
def farm():
    # A barn (dirt yard), two outbuildings drawn as barns, an industrial
    # hall (asphalt yard) and a house.
    b = _buildings(["barn", "outbuilding", "industrial", "outbuilding", "house"],
                   at=FARM_AT, size=(24.0, 12.0))
    return b


@pytest.fixture(scope="module")
def sites(farm):
    return yard_sites(farm, T._Transformer(), [(ROAD, 3.0)])


class TestWhichBuildings:
    def test_the_fixture_has_farm_buildings_and_works(self, farm):
        classes = [yard_class(b) for b in farm]
        assert classes.count("farm") >= 2 and "industrial" in classes, \
            [(b["building_type"], b["enfusion_prefab"]) for b in farm]
        # The house has a garden, not yard planting.
        assert classes[-1] is None and has_garden(farm[-1])

    @pytest.mark.parametrize("kind", ["garage", "retail", "apartments", "church"])
    def test_others_get_none(self, kind):
        assert yard_class(_buildings([kind])[0]) is None

    def test_an_unplaced_building_gets_none(self, farm):
        assert yard_class(dict(farm[0], enfusion_prefab=None)) is None


class TestSites:
    def test_one_ring_per_building_in_key_order(self, farm, sites):
        want = sorted(f"id:{b['osm_id']}" for b in farm if yard_class(b))
        assert [s.key for s in sites] == want

    def test_the_ring_starts_past_the_yard(self, farm, sites):
        by_key = {f"id:{b['osm_id']}": b for b in farm}
        for s in sites:
            yard = yard_of(by_key[s.key])
            if yard is not None and yard[0] != "lawn":
                assert s.inner >= yard[1] + cfg.YARD_PAVED_CLEARANCE_M - 1e-9
            assert s.outer >= cfg.YARD_REFERENCE_REACH_M
            assert s.zone.distance(s.box) >= s.inner - 1e-6

    def test_overlapping_rings_share_no_ground(self):
        close = _buildings(["barn", "barn", "barn"], at=[(1.10, 1.15), (1.104, 1.15), (1.108, 1.15)])
        ss = yard_sites(close, T._Transformer(), [])
        assert any(a.gross.intersects(b.gross) for a in ss for b in ss if a is not b)
        for i, a in enumerate(ss):
            for b in ss[i + 1:]:
                assert a.zone.intersection(b.zone).area < 1e-6

    def test_the_side_facing_the_road_stays_open(self, sites):
        near = [s for s in sites if s.way_in is not None]
        assert near
        for s in near:
            assert s.way_in.centroid.distance(ROAD) < s.box.centroid.distance(ROAD)


def _xz(plantings):
    return np.array([(x, z) for p in plantings for x, z in zip(p.x, p.z)]).reshape(-1, 2)


class TestPlanting:
    def test_something_grows_round_every_site(self, sites):
        for s in sites:
            got = sum(len(p) for seed in range(3) for p in plant_yard(s, None, seed))
            assert got > 0, s.key

    def test_every_object_stands_in_its_ring_off_the_walls_and_the_way_in(self, sites):
        wall = {"trees": cfg.YARD_TREE_WALL_M, "fruit_trees": cfg.YARD_FRUIT_WALL_M,
                "bushes": cfg.YARD_BUSH_WALL_M}
        for s in sites:
            for seed in range(5):
                for p in plant_yard(s, None, seed):
                    pts = _xz([p])
                    assert shapely.contains_xy(s.zone.buffer(1e-6), pts[:, 0], pts[:, 1]).all() or \
                        p.group == "plants"
                    if s.way_in is not None:
                        assert not shapely.contains_xy(s.way_in, pts[:, 0], pts[:, 1]).any(), p.group
                    d = shapely.distance(s.box, shapely.points(pts))
                    assert d.min() >= max(wall.get(p.group, 0.0), s.inner if p.group != "plants" else 0) - 1e-6

    def test_nettles_on_a_paved_yard_stand_at_its_edge(self, sites):
        works = [s for s in sites if s.cls == "industrial"]
        assert works
        for s in works:
            for seed in range(5):
                for p in plant_yard(s, None, seed):
                    d = shapely.distance(s.box, shapely.points(_xz([p])))
                    assert d.min() >= s.inner - 1e-6, p.group

    def test_blocked_ground_stays_bare(self, sites):
        s = sites[0]
        assert plant_yard(s, s.box.centroid.buffer(1000.0), 1) == []
        half = shapely.box(s.box.centroid.x, -1e6, 1e6, 1e6)
        for seed in range(5):
            for p in plant_yard(s, half, seed):
                pts = _xz([p])
                assert not shapely.contains_xy(half, pts[:, 0], pts[:, 1]).any()

    def test_the_same_seed_gives_the_same_planting(self, sites):
        a = [(p.group, p.x, p.z) for p in plant_yard(sites[0], None, 9)]
        b = [(p.group, p.x, p.z) for p in plant_yard(sites[0], None, 9)]
        assert a == b

    @pytest.mark.parametrize("cls", ["farm", "industrial"])
    def test_the_counts_match_the_vanilla_density(self, cls, monkeypatch):
        # One building alone, no road, nothing blocked, no yard: on average
        # the density measured round Everon's farms and works, per hectare
        # of the 15 m ring round the walls.
        b = _buildings(["barn"], at=[(1.10, 1.15)])[0]
        site = yard_sites([b], T._Transformer(), [])[0]
        site.cls = cls
        site.inner = cfg.YARD_WALL_CLEARANCE_M
        ring = site.box.buffer(site.outer, quad_segs=4).difference(
            site.box.buffer(site.inner, join_style="mitre"))
        site.zone = site.gross = ring
        # Nothing lost to the wall clearance: the share is of the planted ring.
        monkeypatch.setattr(yp, "YARD_TREE_WALL_M", site.inner)
        monkeypatch.setattr(yp, "YARD_FRUIT_WALL_M", site.inner)
        ha = site.reference_area / 1e4
        tree, bush, fruit, plant = cfg.YARD_DENSITY_PER_HA[cls]
        share = ring.area / (site.box.buffer(site.outer, quad_segs=4).area
                             - site.box.buffer(site.inner, join_style="mitre").area)
        got = {"trees": [], "bushes": [], "fruit_trees": [], "plants": []}
        for seed in range(300):
            n = {k: 0 for k in got}
            for p in plant_yard(site, None, seed):
                n[p.group] += len(p)
            for k in got:
                got[k].append(n[k])
        for k, d in (("trees", tree), ("bushes", bush), ("fruit_trees", fruit), ("plants", plant)):
            want = d * ha * share
            assert np.mean(got[k]) == pytest.approx(want, rel=0.15, abs=0.3), k

    def test_woody_objects_stand_alone_or_in_small_clumps(self):
        # Vanilla: 63 % of farm clumps (4 m link) are one object, p90 5.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        b = _buildings(["barn"], at=[(1.10, 1.15)])[0]
        site = yard_sites([b], T._Transformer(), [])[0]
        sizes = []
        for seed in range(200):
            pts = _xz([p for p in plant_yard(site, None, seed) if p.group != "plants"])
            if len(pts) < 1:
                continue
            pairs = cKDTree(pts).query_pairs(4.0, output_type="ndarray")
            if len(pairs):
                a = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2)
                lab = connected_components(a, directed=False)[1]
            else:
                lab = np.arange(len(pts))
            sizes.extend(np.bincount(lab))
        sizes = np.array(sizes)
        assert 0.5 < np.mean(sizes == 1) < 0.75
        assert np.percentile(sizes, 90) <= 8

    def test_about_half_the_ring_is_left_open(self):
        b = _buildings(["barn"], at=[(1.10, 1.15)])[0]
        site = yard_sites([b], T._Transformer(), [])[0]
        c = site.box.centroid
        empty = []
        for seed in range(200):
            pts = _xz([p for p in plant_yard(site, None, seed) if p.group != "plants"])
            sec = np.zeros(8, bool)
            if len(pts):
                ang = np.degrees(np.arctan2(pts[:, 1] - c.y, pts[:, 0] - c.x)) % 360
                sec[(ang // 45).astype(int)] = True
            empty.append(8 - sec.sum())
        # Vanilla farms: 4.4 of 8 sectors empty on average.
        assert 3.5 < np.mean(empty) < 5.5


class TestOnAMap:
    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory, farm):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        tmp = tmp_path_factory.mktemp("yards")
        gen = EnfusionProjectGenerator(
            map_name="T", metadata=T._metadata(), road_data={"roads": [T._road()]},
            transformer=T._Transformer(), elevation_array=T._plane(2049, 2049),
            forest_features=T._collection(), water_features=T._collection(),
            building_data={"buildings": farm},
        )
        gen.plant_gardens = False
        gen.plant_shrub_lines = False  # #480: these tests count the yards alone
        gen.generate_all(tmp / "p")
        layers = {p.stem: p.read_text(encoding="utf-8") for p in (tmp / "p").rglob("*.layer")}
        return gen, layers

    def test_the_farm_and_the_works_are_planted(self, generated, farm):
        gen, layers = generated
        c = gen.yard_planting_counts
        assert c["farm_buildings"] == sum(yard_class(b) == "farm" for b in farm)
        assert c["works"] == 1
        assert c["trees"] + c["bushes"] + c["fruit_trees"] > 0
        assert "Planting round farm buildings and works (#479)" in layers["vegetation"]
        assert "{3042375F6C45AF68}Prefabs/Vegetation/Plant/p_urtica_dioica_0s.et" in layers["vegetation"]

    def test_counted_in_the_tree_total_and_the_summary(self, generated):
        gen, _ = generated
        planted = sum(gen.yard_planting_counts[k] for k in ("trees", "bushes", "fruit_trees", "plants"))
        assert gen.tree_count == planted
        assert gen.tree_summary()["yard_planting"] == gen.yard_planting_counts

    def test_nothing_on_the_road_or_in_a_building(self, generated, farm):
        from shapely.geometry import Polygon

        from services.building_pads import place_building
        from services.building_yards import building_box_ring

        gen, layers = generated
        text = layers["vegetation"].split("Planting round farm buildings")[1]
        pts = np.array([(float(x), float(z)) for x, _, z in
                        (m.groups() for m in map(T._TOP_COORDS.match, text.splitlines()) if m)])
        assert len(pts)
        road = ROAD.buffer(T.ROAD_WIDTH / 2.0)
        assert not shapely.contains_xy(road, pts[:, 0], pts[:, 1]).any()
        for b in farm:
            box = Polygon(building_box_ring(place_building(b, T._Transformer()), b["enfusion_prefab"]))
            assert not shapely.contains_xy(box, pts[:, 0], pts[:, 1]).any()

    def test_switched_off_there_is_nothing(self, tmp_path, farm):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="T", metadata=T._metadata(), road_data={"roads": [T._road()]},
            transformer=T._Transformer(), elevation_array=T._plane(2049, 2049),
            forest_features=T._collection(), water_features=T._collection(),
            building_data={"buildings": farm},
        )
        gen.plant_gardens = False
        gen.plant_shrub_lines = False  # #480: these tests count the yards alone
        gen.plant_yards = False
        gen.generate_all(tmp_path / "p")
        assert gen.yard_planting_counts == {}
        veg = tmp_path / "p" / "Worlds"
        assert not any("Planting round farm" in p.read_text(encoding="utf-8") for p in veg.rglob("*.layer"))


def test_rings_match_the_whole_map_unions():
    """#739: each ring is cut by the boxes and earlier rings it meets; it
    keeps what the unions of every box and every earlier ring left it."""
    at = [(1.10 + 0.0003 * i, 1.15 + 0.0003 * j) for i in range(5) for j in range(3)]
    farm = _buildings(["barn"] * len(at), at=at)
    ss = yard_sites(farm, T._Transformer(), [])
    assert len(ss) == len(at)
    boxes = shapely.union_all([s.box for s in ss])
    taken = None
    cut = 0
    for s in ss:
        ring = s.box.buffer(s.outer, quad_segs=4).difference(
            s.box.buffer(s.inner, join_style="mitre")).difference(boxes)
        zone = ring if taken is None else ring.difference(taken)
        cut += zone.area < ring.area - 1e-6
        assert ring.symmetric_difference(s.gross).area < 1e-6
        assert zone.symmetric_difference(s.zone).area < 1e-6
        taken = ring if taken is None else taken.union(ring)
    assert cut >= 5


class TestOnlyWhatReachesTheYardIsJoined:
    """A road's box covers many yards its outline never comes near. Leaving
    out what does not reach a site's planted ground plants the same."""

    def test_the_same_planting(self, sites):
        from shapely.geometry import box

        rng = np.random.default_rng(4)
        x0, z0, x1, z1 = shapely.union_all([s.zone for s in sites]).bounds
        span = max(x1 - x0, z1 - z0)
        shapes = []
        for _ in range(30):               # long diagonals: boxes far larger than the roads
            a = np.array([rng.uniform(x0 - span, x1 + span), z0 - span])
            b = np.array([rng.uniform(x0 - span, x1 + span), z1 + span])
            shapes.append(LineString([a, (a + b) / 2 + rng.normal(0, 20, 2), b]).buffer(3.0))
        shapes += [box(x, z, x + 6, z + 5) for x, z in zip(rng.uniform(x0, x1, 40), rng.uniform(z0, z1, 40))]
        tree = shapely.STRtree(shapes)
        dropped = planted = cut = 0
        for site in sites:
            hits = [shapes[i] for i in tree.query(site.zone)]
            ground = yp.planted_ground(site)
            reaching = [g for g in hits if g.intersects(ground)]
            dropped += len(hits) - len(reaching)
            whole = shapely.union_all(hits) if hits else None
            less = shapely.union_all(reaching) if reaching else None
            for seed in range(3):
                old = plant_yard(site, whole, seed)
                new = plant_yard(site, less, seed)
                assert [(p.group, p.species, len(p)) for p in old] == [(p.group, p.species, len(p)) for p in new]
                for a, b in zip(old, new):
                    np.testing.assert_allclose(a.x, b.x, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(a.z, b.z, rtol=0, atol=1e-9)
                planted += sum(len(p) for p in new)
                cut += sum(len(p) for p in plant_yard(site, None, seed)) != sum(len(p) for p in new)
        assert dropped > 10, "populated control: boxes that reach where the outline does not"
        assert planted > 20 and cut > 0, "and what does reach changes the planting"
