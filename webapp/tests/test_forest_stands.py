"""
Forest stands (config.forest_stands): a forest is planted at the level of
Bohemia's own maps, in stands that differ, with its bushes towards the edge.

The measured figures these tests hold the planting to (Arland and Everon,
per whole hectare inside forest): 239-261 live trees per hectare on average,
a variation between hectares of 0.24-0.25, the 10th to 90th percentile
181-348.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon, box

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.forest_decor import CONIFEROUS, MIXED  # noqa: E402
from config.forest_stands import (  # noqa: E402
    BUSH_DEPTH_WEIGHTS,
    CLEARCUT,
    CLEARCUT_STUMPS_PER_HA,
    FOREST_LIVE_TREES_PER_HA,
    MATURE,
    ROCK,
    STAND_CLASSES,
    STAND_GRAIN_M,
    SWAMP,
    THINNING,
    YOUNG,
)
from config.forest_trees import FOREST_RECIPES  # noqa: E402
from services.forest_planter import TerrainHeights, plant_forest  # noqa: E402
from services.forest_stands import (  # noqa: E402
    ForestStands,
    class_weights,
    growth_stage,
    level_objects_per_ha,
    live_trees_per_ha,
    mean_relative_density,
    stand_draw,
)
from tests.test_forest_planter import (  # noqa: E402
    _all_trees,
    _guide,
    _guide_metadata,
    _collection,
    _generate,
    _poly,
    _ring,
)

RECIPE = FOREST_RECIPES[CONIFEROUS]
ORIGIN = (512_345.0, 6_543_210.0)
# 6 x 4 km: 2400 ha, some 600 stands.
BIG = box(0.0, 0.0, 6000.0, 4000.0)
BIG_HA = 2400.0


def _stage_of(recipe):
    return np.array([-1 if growth_stage(k) is None else growth_stage(k) for k in recipe.species])


@pytest.fixture(scope="module")
def big():
    stands = ForestStands(RECIPE, BIG_HA, origin=ORIGIN)
    trees = plant_forest(BIG, RECIPE, None, 7, stands=stands)
    return {"stands": stands, "trees": trees, "cls": stands.classes(trees.x, trees.z),
            "stage": _stage_of(RECIPE)[trees.kind]}


class TestTheLevel:
    def test_a_growth_stage_is_read_from_a_tree_prefabs_name(self):
        stages = {k.path.rsplit("/", 1)[-1]: growth_stage(k) for k in RECIPE.species}
        assert stages["t_picea_abies_0sw.et"] == 0
        assert stages["t_pinus_sylvestris_3f.et"] == 3
        assert stages["t_piceaabies_3f.et"] == 3
        assert stages["t_betula_pendula_0.et"] == 0
        # A bush has a number in its name too, and a stump is no tree.
        assert stages["b_corylus_avellana_1.et"] is None
        assert stages["t_picea_abies_stump_01_forest.et"] is None

    @pytest.mark.parametrize("generator", [CONIFEROUS, MIXED])
    def test_a_forest_generator_is_brought_to_the_level_as_a_whole(self, generator):
        recipe = FOREST_RECIPES[generator]
        assert live_trees_per_ha(recipe) > FOREST_LIVE_TREES_PER_HA, "control: it plants more"
        level = level_objects_per_ha(recipe)
        assert level < recipe.objects_per_ha
        share = live_trees_per_ha(recipe) / recipe.objects_per_ha
        assert level * share == pytest.approx(FOREST_LIVE_TREES_PER_HA)

    def test_a_recipe_under_the_level_is_left_alone(self):
        # The birch forest too: 276 live trees per hectare as the generator builds it.
        for name in ("FG_Brushland_Sparse.et", "FG_Brushland_JuniperusPinusWeathered_2.et",
                     "FG_Forest_Birch.et"):
            recipe = next(r for path, r in FOREST_RECIPES.items() if path.endswith(name))
            assert live_trees_per_ha(recipe) < FOREST_LIVE_TREES_PER_HA
            assert level_objects_per_ha(recipe) == recipe.objects_per_ha

    def test_the_coniferous_forest_is_thinner_than_the_generators_build(self):
        # About a quarter fewer objects: the saplings under the canopy. The
        # canopy itself is held by TestThePlantedForest.
        assert 0.65 <= level_objects_per_ha(RECIPE) / RECIPE.objects_per_ha <= 0.80


class TestTheMosaic:
    def test_a_stand_is_one_draw_and_the_draws_are_even(self):
        x, z = np.meshgrid(np.arange(5.0, 6000.0, 10.0), np.arange(5.0, 4000.0, 10.0))
        draw = stand_draw(x + ORIGIN[0], z + ORIGIN[1])
        assert 400 < np.unique(draw).size < 800, "about one stand per 4 ha"
        assert np.histogram(draw, bins=10, range=(0, 1))[0].min() > 0.07 * draw.size

    def test_the_classes_cover_the_ground_in_their_shares(self, big):
        x, z = np.meshgrid(np.arange(5.0, 6000.0, 10.0), np.arange(5.0, 4000.0, 10.0))
        cls = big["stands"].classes(x, z)
        total = sum(c.share for c in STAND_CLASSES)
        for index in (MATURE, THINNING, YOUNG, CLEARCUT):
            want = STAND_CLASSES[index].share / total
            assert (cls == index).mean() == pytest.approx(want, abs=0.04), STAND_CLASSES[index].name
        assert not np.isin(cls, (ROCK, SWAMP)).any(), "only mapped ground gives those"

    def test_the_same_ground_is_the_same_stand_on_any_map(self):
        """The mosaic hangs on the projected coordinates: a map cut 700 m
        further east and 1300 m further north has the same stands on the
        ground the two share."""
        a = ForestStands(RECIPE, BIG_HA, origin=ORIGIN)
        b = ForestStands(RECIPE, BIG_HA, origin=(ORIGIN[0] + 700.0, ORIGIN[1] + 1300.0))
        rng = np.random.default_rng(3)
        x, z = rng.uniform(1000, 5000, 5000), rng.uniform(1500, 3500, 5000)
        rel_a, cls_a = a.at(x, z)
        rel_b, cls_b = b.at(x - 700.0, z - 1300.0)
        assert np.unique(cls_a).size >= 4, "control: several classes"
        assert np.array_equal(cls_a, cls_b)
        assert np.allclose(rel_a, rel_b, rtol=0, atol=1e-9)

    def test_it_is_the_same_on_every_run(self, big):
        again = plant_forest(BIG, RECIPE, None, 7, stands=ForestStands(RECIPE, BIG_HA, origin=ORIGIN))
        assert np.array_equal(again.x, big["trees"].x) and np.array_equal(again.kind, big["trees"].kind)


class TestThePlantedForest:
    def test_it_holds_the_level_on_average(self, big):
        live = big["stage"] >= 0
        assert live.sum() / BIG_HA == pytest.approx(FOREST_LIVE_TREES_PER_HA, rel=0.05)
        assert len(big["trees"]) / BIG_HA == pytest.approx(
            level_objects_per_ha(RECIPE) * big["stands"].mean, rel=0.05)

    def test_it_varies_between_hectares_as_bohemias_forests_do(self, big):
        live = big["stage"] >= 0
        per_ha, _, _ = np.histogram2d(big["trees"].x[live], big["trees"].z[live], bins=[60, 40],
                                      range=[[0, 6000], [0, 4000]])
        cv = per_ha.std() / per_ha.mean()
        assert 0.18 <= cv <= 0.28, cv
        assert 240 <= np.percentile(per_ha, 10) <= 295
        assert 410 <= np.percentile(per_ha, 90) <= 470
        # The uniform forest it replaces: no variation to speak of.
        plain = plant_forest(box(0, 0, 2000, 2000), RECIPE, None, 7)
        flat, _, _ = np.histogram2d(plain.x, plain.z, bins=[20, 20])
        assert flat.std() / flat.mean() < 0.06

    def test_no_two_objects_stand_closer_than_the_spacing(self, big):
        from scipy.spatial import cKDTree

        from config.forest_trees import TREE_MIN_SPACING_M

        pts = np.column_stack([big["trees"].x, big["trees"].z])
        assert not cKDTree(pts).query_pairs(TREE_MIN_SPACING_M - 1e-9)

    def test_each_stand_class_has_its_density_and_its_trees(self, big):
        x, z = np.meshgrid(np.arange(5.0, 6000.0, 10.0), np.arange(5.0, 4000.0, 10.0))
        ground = big["stands"].classes(x, z)
        per_ha, stage3, small = {}, {}, {}
        for index in (MATURE, THINNING, YOUNG, CLEARCUT):
            here = big["cls"] == index
            assert here.sum() > 500, f"control: {STAND_CLASSES[index].name} has trees"
            per_ha[index] = here.sum() / ((ground == index).mean() * BIG_HA)
            trees = big["stage"][here]
            trees = trees[trees >= 0]
            stage3[index] = (trees == 3).mean()
            small[index] = (trees <= 1).mean()
        # A young thicket the densest, a clear-felled stand next to empty.
        assert per_ha[YOUNG] > 1.2 * per_ha[THINNING] > 1.2 * per_ha[MATURE] > 4 * per_ha[CLEARCUT]
        assert per_ha[CLEARCUT] < 0.2 * per_ha[MATURE]
        # The canopy of a grown stand on Everon: about 200 medium and grown
        # trees per hectare in the mature and the thinning stand (#763).
        for index in (MATURE, THINNING):
            here = (big["cls"] == index) & (big["stage"] >= 2)
            assert 180 <= here.sum() / ((ground == index).mean() * BIG_HA) <= 270, STAND_CLASSES[index].name
        # A mature stand is grown trees, a young one has none.
        assert stage3[MATURE] > 0.5 and stage3[YOUNG] == 0.0
        assert small[YOUNG] > 0.4 and small[MATURE] < 0.4
        # What stands on a clear-felled stand: seed trees and what came up.
        assert stage3[CLEARCUT] > 0.3 and small[CLEARCUT] > 0.4

    def test_a_class_moves_the_trees_between_stages_not_the_bushes(self):
        weights = class_weights(RECIPE.species)
        base = np.array([k.weight for k in RECIPE.species])
        base = base / base.sum()
        tree = _stage_of(RECIPE) >= 0
        assert (~tree).sum() >= 3, "control: the recipe has bushes and a stump"
        for row in weights:
            assert row.sum() == pytest.approx(1.0)
            assert np.allclose(row[~tree], base[~tree])
            assert row[tree].sum() == pytest.approx(base[tree].sum())

    def test_a_class_that_leaves_no_tree_keeps_the_recipes_mix(self):
        """Brushland has no stage 3 and little else: a class must never
        leave a recipe with nothing to plant."""
        only_grown = tuple(k for k in RECIPE.species if growth_stage(k) == 3)
        weights = class_weights(only_grown)                  # young: stage 3 times 0
        assert np.isfinite(weights).all() and np.allclose(weights.sum(axis=1), 1.0)
        assert weights[YOUNG].min() > 0


class TestASmallWood:
    def test_it_has_no_clear_felled_and_no_young_stand(self):
        """A wood of under 3 ha between fields is a wood: a clear-felled
        lattice cell would empty it."""
        found = set()
        for n in range(60):                       # sixty small woods, spread out
            x0, z0 = 137.0 * n, 911.0 * n
            wood = box(x0, z0, x0 + 150.0, z0 + 150.0)            # 2.25 ha
            stands = ForestStands(RECIPE, 2.25, origin=ORIGIN)
            assert stands.small
            trees = plant_forest(wood, RECIPE, None, n, stands=stands)
            assert len(trees) > 300, "it is planted"
            found |= set(np.unique(stands.classes(trees.x, trees.z)).tolist())
        assert found == {MATURE, THINNING}
        # The same ground in a large forest does have them.
        large = ForestStands(RECIPE, 500.0, origin=ORIGIN)
        xs = np.concatenate([137.0 * np.arange(60) + 75.0])
        zs = np.concatenate([911.0 * np.arange(60) + 75.0])
        assert {YOUNG, CLEARCUT} & set(large.classes(xs, zs).tolist())

    def test_its_expected_density_is_what_the_budget_is_told(self):
        assert mean_relative_density(False) == pytest.approx(1.0)
        # No clear-felled stand (more trees), no young thicket (fewer).
        assert 0.9 < mean_relative_density(True) < 1.1


class TestMappedGround:
    WEST = box(0, 0, 1000, 2000)

    def _planted(self, **ground):
        area = box(0, 0, 2000, 2000)
        stands = ForestStands(RECIPE, 400.0, origin=ORIGIN, **ground)
        trees = plant_forest(area, RECIPE, None, 5, stands=stands)
        return stands, trees, _stage_of(RECIPE)[trees.kind]

    @pytest.mark.parametrize("which, index, genus", [("rock", ROCK, "pinus"), ("swamp", SWAMP, "betula")])
    def test_rock_and_wooded_wetland_are_thin_and_their_own_trees(self, which, index, genus):
        stands, trees, _ = self._planted(**{which: self.WEST})
        cls = stands.classes(trees.x, trees.z)
        west = trees.x < 1000
        assert (cls[west] == index).all() and not (cls[~west] == index).any()
        assert west.sum() > 5000, "control: it is planted"
        relative = STAND_CLASSES[index].density
        assert west.sum() / (~west).sum() == pytest.approx(relative, rel=0.15)
        named = np.array([genus in k.path for k in RECIPE.species])
        assert named.any() and not named.all()
        assert named[trees.kind[west]].mean() > 1.5 * named[trees.kind[~west]].mean()

    def test_rock_wins_over_wetland_and_both_over_the_mosaic(self):
        stands = ForestStands(RECIPE, 400.0, origin=ORIGIN, rock=box(0, 0, 500, 2000), swamp=self.WEST)
        x = np.array([250.0, 750.0, 1500.0])
        cls = stands.classes(x, np.full(3, 1000.0))
        assert cls[0] == ROCK and cls[1] == SWAMP and cls[2] not in (ROCK, SWAMP)


class TestTheDecoration:
    """The bushes towards the edge, and a clear-felled stand's stumps."""

    FOREST = box(0, 0, 1500, 1500)      # 225 ha, flat

    @pytest.fixture(scope="class")
    def decorated(self):
        from config.forest_trees import ForestRecipe
        from services.forest_decor import decorate_forest

        heights = TerrainHeights(np.zeros((801, 801)), 2.0)
        stands = ForestStands(RECIPE, 225.0, origin=ORIGIN)
        recipe = ForestRecipe(stands.objects_per_ha, RECIPE.species)
        trees = plant_forest(self.FOREST, recipe, heights, 3, stands=stands)
        out = decorate_forest(trees, recipe, CONIFEROUS, self.FOREST, self.FOREST, heights, 3,
                              stands=stands)
        n = len(trees)
        what = np.array(out.added_what)
        added = slice(len(out.trees) - what.size, len(out.trees))
        return {"stands": stands, "what": what, "x": out.trees.x[added], "z": out.trees.z[added],
                "planted": n}

    def test_the_hazel_keeps_its_number_and_stands_towards_the_edge(self, decorated):
        from config.forest_decor import BUSHES_PER_HA, RASPBERRY_SHARE

        from config.forest_trees import ForestRecipe
        from services.forest_decor import _is_bush, _per_ha

        # The decoration brings the forest's bushes up to BUSHES_PER_HA: what
        # the recipe does not plant itself, at the density it is planted at.
        recipe = ForestRecipe(decorated["stands"].objects_per_ha, RECIPE.species)
        missing = BUSHES_PER_HA[CONIFEROUS] - _per_ha(recipe, _is_bush)
        assert missing > 20, "control: the decoration has hazel to add"
        hazel = decorated["what"] == "hazel"
        assert hazel.sum() == pytest.approx(missing * (1 - RASPBERRY_SHARE) * 225.0, rel=0.08)
        x, z = decorated["x"][hazel], decorated["z"][hazel]
        depth = np.minimum.reduce([x, z, 1500 - x, 1500 - z])
        per_ha = []
        lo = 0.0
        for hi, _ in BUSH_DEPTH_WEIGHTS:
            hi = min(hi, 750.0)
            ring_ha = ((1500 - 2 * lo) ** 2 - (1500 - 2 * hi) ** 2) / 1e4
            per_ha.append(((depth >= lo) & (depth < hi)).sum() / ring_ha)
            lo = hi
        weights = [w for _, w in BUSH_DEPTH_WEIGHTS]
        assert per_ha[0] > per_ha[1] > per_ha[2] > per_ha[3] > 0
        assert per_ha[0] / per_ha[3] == pytest.approx(weights[0] / weights[3], rel=0.25)

    def test_a_clear_felled_stand_gets_its_stumps_and_raspberry(self, decorated):
        stands = decorated["stands"]
        gx, gz = np.meshgrid(np.arange(5.0, 1500.0, 10.0), np.arange(5.0, 1500.0, 10.0))
        felled_ha = (stands.classes(gx, gz) == CLEARCUT).mean() * 225.0
        assert felled_ha > 3.0, "control: the forest has clear-felled ground"
        for what, per_ha in (("clearcut_stumps", CLEARCUT_STUMPS_PER_HA),):
            here = decorated["what"] == what
            assert here.sum() == pytest.approx(per_ha * felled_ha, rel=0.2)
            assert (stands.classes(decorated["x"][here], decorated["z"][here]) == CLEARCUT).all()
        assert (decorated["what"] == "clearcut_raspberry").sum() > 50

    def test_without_stands_no_clear_felled_decoration(self):
        from services.forest_decor import decorate_forest

        heights = TerrainHeights(np.zeros((201, 201)), 2.0)
        wood = box(0, 0, 400, 400)
        trees = plant_forest(wood, RECIPE, heights, 3)
        out = decorate_forest(trees, RECIPE, CONIFEROUS, wood, wood, heights, 3)
        assert "hazel" in out.added_what, "control: it is decorated"
        assert not {"clearcut_stumps", "clearcut_raspberry"} & set(out.added_what)


# A 1.6 x 1.6 km forest (256 ha) in terrain-local kilometres.
WIDE = _ring(0.4, 0.4, 2.0, 2.0)


class TestTheProjectGenerator:
    @pytest.fixture(scope="class")
    def both(self, tmp_path_factory):
        import services.forest_stand_planting as stand_planting

        tmp = tmp_path_factory.mktemp("stands")
        forest = [_poly(WIDE, leaf_type="needleleaved")]
        out = {}
        before = stand_planting.FOREST_STANDS
        try:
            for name, on in (("stands", True), ("uniform", False)):
                stand_planting.FOREST_STANDS = on
                gen, layers = _generate(tmp, obstacles=False, forest=forest, name=name)
                out[name] = {"gen": gen, "trees": _all_trees(layers["vegetation"])}
        finally:
            stand_planting.FOREST_STANDS = before
        return out

    def test_the_forest_is_planted_in_stands_at_the_level(self, both):
        stands, uniform = both["stands"], both["uniform"]
        assert uniform["gen"].tree_summary()["forests_in_stands"] == 0
        assert stands["gen"].tree_summary()["forests_in_stands"] == 1
        assert len(uniform["trees"]) / 256.0 == pytest.approx(RECIPE.objects_per_ha, rel=0.03)
        assert len(stands["trees"]) / 256.0 == pytest.approx(level_objects_per_ha(RECIPE), rel=0.12)
        assert stands["gen"].tree_summary()["density_factor"] == 1.0

    def test_its_hectares_differ(self, both):
        def cv(trees):
            per_ha, _, _ = np.histogram2d(trees[:, 0], trees[:, 2], bins=[16, 16],
                                          range=[[400, 2000], [400, 2000]])
            return per_ha.std() / per_ha.mean()

        assert cv(both["uniform"]["trees"]) < 0.06
        assert cv(both["stands"]["trees"]) > 0.18

    def test_the_budget_counts_what_the_stands_plant(self, tmp_path, monkeypatch):
        """Thinned to a budget, the map holds the budget: the forests' wish
        is counted at the level and the stands' mean, not at the recipe."""
        import services.enfusion_project_generator as epg

        monkeypatch.setattr(epg, "TREE_MAX_OBJECTS", 30_000)
        gen, layers = _generate(tmp_path, obstacles=False,
                                forest=[_poly(WIDE, leaf_type="needleleaved")])
        factor = gen.tree_summary()["density_factor"]
        assert 0.3 < factor < 0.6
        total = len(_all_trees(layers["vegetation"])) + gen.edge_shrub_count
        assert 0.9 * 30_000 <= total <= 1.03 * 30_000

    def test_a_wooded_wetland_in_the_forest_is_a_swamp_stand(self, tmp_path):
        """#316 keeps an open mire clear and plants a wooded wetland: now as
        the thin stand it is. The west half of the forest is swamp."""
        swamp = _poly(_ring(0.4, 0.4, 1.2, 2.0), water_type="wetland", natural="wetland",
                      wetland="swamp")
        gen, layers = _generate(tmp_path, obstacles=False, water=_collection(swamp),
                                forest=[_poly(WIDE, leaf_type="needleleaved")])
        assert len(gen._wooded_wetland) == 1
        trees = _all_trees(layers["vegetation"])
        west = trees[:, 0] < 1200.0
        assert west.sum() > 5000, "control: the swamp is planted"
        assert west.sum() / (~west).sum() == pytest.approx(STAND_CLASSES[SWAMP].density, rel=0.2)

    @pytest.mark.parametrize("kind", ["scrub", "heath"])
    def test_brushland_and_heath_are_left_as_they_are(self, tmp_path, kind):
        gen, layers = _generate(tmp_path, obstacles=False, forest=[_poly(WIDE, type=kind)])
        assert len(_all_trees(layers["vegetation"])) > 256 * 150, "control: it is planted"
        assert gen.tree_summary()["forests_in_stands"] == 0


class TestTheGuide:
    SUMMARY = {"enabled": True, "tree_count": 20_000, "forests_planted": 2,
               "density_factor": 1.0, "max_objects": 8_000_000}

    def test_it_says_how_the_forests_were_planted(self, tmp_path):
        guide = _guide(_guide_metadata(forest_trees={**self.SUMMARY, "forests_in_stands": 2}), tmp_path)
        assert "**Stands.**" in guide and "on Everon" in guide
        # The generators' own build, and what the stands are planted at.
        assert "coniferous 495" in guide
        assert f"coniferous {level_objects_per_ha(RECIPE):.0f}" in guide
        assert "clear-felled" in guide and "made up, not read from data" in guide
        # #769: and what ground they stand on.
        assert "clear-felled stands stand on grass" in guide

    def test_and_says_nothing_of_stands_when_none_was_planted(self, tmp_path):
        guide = _guide(_guide_metadata(forest_trees=dict(self.SUMMARY)), tmp_path)
        assert "coniferous 495" in guide
        assert "**Stands.**" not in guide
