"""
#749: inside one forest outline, pine, spruce, mixed and broadleaf forest
stand where Naturvårdsverket's land cover has them: the trees, their number,
the decoration and the forest floor.

The fake service is test_forest_stages_750's. Each absence is checked against
a control that has the thing.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import forest_stands as cfg  # noqa: E402
from config.forest_decor import (  # noqa: E402
    CONIFEROUS, DECIDUOUS, FALLEN_TREES_PER_HA, MIXED, STUMP_SPECIES,
)
from config.forest_trees import FOREST_RECIPES  # noqa: E402
from config.forest_types import (  # noqa: E402
    BROADLEAF, CONIFER_MIX, FOREST_TYPES, MIXED_WOOD, NMD_GROWN_FOREST_TYPES, NO_TYPE, PINE, SPRUCE,
)
from services import forest_stage_source as src  # noqa: E402
from services.forest_decor import decor_objects_per_ha, decorate_forest  # noqa: E402
from services.forest_planter import plant_forest  # noqa: E402
from services.forest_stage_source import (  # noqa: E402
    NMD_OPEN_FOREST, NMD_OTHER, NMD_TYPED, NMD_WHITE, STAGE_CLEARCUT, STAGE_YOUNG, StageGrid,
    fetch_forest_ground, read_nmd,
)
from services.forest_stands import ForestStands, growth_stage, live_trees_per_ha  # noqa: E402
from services.forest_types import TypeGrid, build_types  # noqa: E402
from tests.test_forest_stages_750 import (  # noqa: E402
    COLOURS, FORESTS, OPEN_I, YEAR, _Client, _Job, _Terrain, _tiff,
)

NORTH = 1000.0
BOX = (0, 0, 1000, 1000)


def _grid(codes) -> TypeGrid:
    """100 x 100 cells, the map's south-west corner at (0, 0)."""
    return TypeGrid(codes=np.asarray(codes, dtype=np.uint8), west=0.0, north=NORTH)


def _halves(west, east) -> TypeGrid:
    codes = np.full((100, 100), west)
    codes[:, 50:] = east
    return _grid(codes)


def _square():
    from shapely.geometry import box

    return box(0, 0, 1000, 1000)


def _plant(types, generator=CONIFEROUS, stages=None, seed=7):
    area = _square()
    stands = ForestStands(FOREST_RECIPES[generator], area.area / 1e4, stages=stages, area=area,
                          types=types, generator=generator)
    from config.forest_trees import ForestRecipe

    recipe = ForestRecipe(stands.objects_per_ha, stands.mix.species if stands.mix
                          else FOREST_RECIPES[generator].species)
    return plant_forest(area, recipe, None, seed, stands=stands), recipe, stands


def _genera(trees, recipe, where=None) -> dict:
    """The share of the live trees by genus."""
    kinds = trees.kind if where is None else trees.kind[where]
    out = {"pinus": 0, "picea": 0, "betula": 0}
    for i, n in zip(*np.unique(kinds, return_counts=True)):
        k = recipe.species[int(i)]
        if growth_stage(k) is not None:
            for g in out:
                out[g] += int(n) * (g in k.path.rsplit("/", 1)[-1].lower())
    total = sum(out.values())
    return {g: n / total for g, n in out.items()}


def _live(trees, recipe, where) -> int:
    live = np.array([growth_stage(k) is not None for k in recipe.species])
    return int(live[trees.kind[where]].sum())


class _Flat:
    def at(self, x, z):
        return np.zeros(np.size(x))


class TestReadingTheKinds:
    def test_every_grown_colour_has_its_kind(self):
        index = np.arange(14).reshape(2, 7)
        firm, wet = (read_nmd(_tiff(index), 7, 2) - NMD_TYPED).tolist()
        assert firm == wet == [PINE, SPRUCE, CONIFER_MIX, MIXED_WOOD, BROADLEAF, BROADLEAF, BROADLEAF]
        assert len(NMD_GROWN_FOREST_TYPES) == len(cfg.NMD_GROWN_FOREST_COLOURS)

    def test_single_cells_are_smoothed_away_and_stands_are_not(self):
        nmd = np.full((60, 60), NMD_TYPED + SPRUCE, dtype=np.uint8)
        nmd[10, 10] = NMD_TYPED + BROADLEAF
        nmd[30:40, 30:40] = NMD_TYPED + PINE
        codes = build_types(nmd, nmd, (0, 0, 600, 600)).codes
        assert codes[10, 10] == SPRUCE
        assert (codes[31:39, 31:39] == PINE).all()

    def test_the_older_raster_knows_felled_ground_and_the_mountains(self):
        old = np.full((60, 60), NMD_TYPED + PINE, dtype=np.uint8)
        nmd = np.full((60, 60), NMD_TYPED + SPRUCE, dtype=np.uint8)
        nmd[:20] = NMD_OPEN_FOREST
        nmd[40:] = NMD_WHITE
        codes = build_types(nmd, old, (0, 0, 600, 600)).codes
        assert (codes[:17] == PINE).all() and (codes[43:] == PINE).all()
        assert (codes[23:37] == SPRUCE).all()

    def test_ground_without_a_kind_takes_the_nearest_within_reach(self):
        nmd = np.full((60, 60), NMD_OTHER, dtype=np.uint8)
        nmd[:, :10] = NMD_TYPED + PINE
        codes = build_types(nmd, nmd, (0, 0, 600, 600)).codes
        assert (codes[:, 25] == PINE).all()         # 160 m away
        assert (codes[:, 40] == NO_TYPE).all()      # 310 m away
        nothing = np.full((60, 60), NMD_OTHER, dtype=np.uint8)
        assert not build_types(nothing, nothing, (0, 0, 600, 600)).codes.any()


class TestTheFetch:
    def _fetch(self, client, **kw):
        job = _Job()
        stages, types = asyncio.run(fetch_forest_ground(
            _Terrain(), kw.get("country", "SE"), FORESTS, None, job, client=client, year=YEAR))
        return stages, types, job

    def test_one_fetch_gives_both(self):
        client = _Client()
        stages, types, job = self._fetch(client)
        assert stages is not None and (types.codes == SPRUCE).all()
        assert sorted(k for k, _ in client.calls) == ["count", "nmd", "nmd18"]
        assert "Naturvårdsverket" in job.feature_sources["forest_types"]
        assert job.degradations == []

    def test_the_kinds_stay_when_only_the_fellings_fail(self):
        stages, types, job = self._fetch(_Client(fail={"count": 2}))
        assert stages is None and types is not None
        assert [d["key"] for d in job.degradations] == ["forest_stages_unavailable"]

    def test_without_the_raster_the_outlines_decide_and_the_run_says_so(self):
        for client in (_Client(fail={"nmd": 2}), _Client(colours=[(1, 2, 3)] + COLOURS[1:])):
            _, types, job = self._fetch(client)
            assert types is None
            assert "forest_types_unavailable" in [d["key"] for d in job.degradations]
            assert "forest_types" not in job.feature_sources

    def test_switched_off_and_abroad(self, monkeypatch):
        assert self._fetch(_Client(), country="NO")[1] is None
        monkeypatch.setattr(src, "FOREST_REAL_TYPES", False)
        stages, types, job = self._fetch(_Client())
        assert stages is not None and types is None and job.degradations == []


class TestTheTrees:
    @pytest.mark.parametrize("kind, genus, least, most", [
        (PINE, "pinus", 0.80, 0.95), (SPRUCE, "picea", 0.83, 0.95),
        (CONIFER_MIX, "pinus", 0.36, 0.52), (CONIFER_MIX, "picea", 0.42, 0.60),
        (MIXED_WOOD, "betula", 0.60, 0.80), (BROADLEAF, "betula", 0.99, 1.0),
    ])
    def test_a_kind_is_planted_with_its_own_species(self, kind, genus, least, most):
        trees, recipe, _ = _plant(_grid(np.full((100, 100), kind)))
        assert least <= _genera(trees, recipe)[genus] <= most
        # The control: the conifer outline's own mix is none of these.
        trees, recipe, stands = _plant(None)
        assert stands.mix is None
        assert not least <= _genera(trees, recipe)[genus] <= most

    def test_the_line_between_two_kinds_is_inside_the_outline(self):
        trees, recipe, _ = _plant(_halves(PINE, BROADLEAF))
        west = trees.x < 500
        assert _genera(trees, recipe, west)["pinus"] > 0.8
        assert _genera(trees, recipe, ~west)["betula"] > 0.99

    def test_the_outline_decides_where_there_is_no_kind(self):
        trees, recipe, _ = _plant(_halves(NO_TYPE, PINE), generator=DECIDUOUS)
        west = trees.x < 500
        assert _genera(trees, recipe, west)["betula"] > 0.99
        assert _genera(trees, recipe, ~west)["pinus"] > 0.8

    def test_the_density_is_each_recipes_own_level(self):
        """350 live trees per hectare for the conifers, whatever the shift,
        and the birch recipe's own 276."""
        plain, recipe, _ = _plant(None)
        everywhere = np.ones(len(plain), dtype=bool)
        whole = _live(plain, recipe, everywhere)
        for kind in (PINE, SPRUCE, CONIFER_MIX, MIXED_WOOD):
            trees, r, _ = _plant(_grid(np.full((100, 100), kind)))
            assert _live(trees, r, np.ones(len(trees), dtype=bool)) == pytest.approx(whole, rel=0.04)
        trees, r, _ = _plant(_halves(PINE, BROADLEAF))
        west = trees.x < 500
        plain_w = _live(plain, recipe, plain.x < 500)
        plain_e = _live(plain, recipe, plain.x >= 500)
        birch = live_trees_per_ha(FOREST_RECIPES[DECIDUOUS]) / cfg.FOREST_LIVE_TREES_PER_HA
        assert _live(trees, r, west) / plain_w == pytest.approx(1.0, abs=0.06)
        assert _live(trees, r, ~west) / plain_e == pytest.approx(birch, abs=0.06)

    def test_the_budget_figure_matches_what_is_planted(self):
        for types in (_halves(PINE, BROADLEAF), _halves(BROADLEAF, SPRUCE), None):
            trees, _, stands = _plant(types)
            assert len(trees) == pytest.approx(stands.objects_per_ha * stands.mean * 100, rel=0.08)

    def test_a_felled_and_a_young_area_keep_their_stage(self):
        codes = np.full((100, 100), 1, dtype=np.uint8)
        codes[:40] = STAGE_CLEARCUT
        codes[60:] = STAGE_YOUNG
        stages = StageGrid(codes=codes, west=0.0, north=NORTH)
        trees, recipe, _ = _plant(_grid(np.full((100, 100), PINE)), stages=stages)
        plain, plain_recipe, _ = _plant(None, stages=stages)
        for where in (lambda t: t.z > 600, lambda t: t.z < 400):
            assert where(trees).sum() == pytest.approx(where(plain).sum(), rel=0.08)
        # No grown tree in the young stand, and the pines are young pines.
        stage = np.array([-1 if growth_stage(k) is None else growth_stage(k) for k in recipe.species])
        young = trees.z < 400
        assert not (stage[trees.kind[young]] == 3).any()
        assert (stage[trees.kind[~young]] == 3).any()
        assert _genera(trees, recipe, young)["pinus"] > 0.8

    def test_a_forest_only_holds_the_species_of_its_kinds(self):
        _, recipe, stands = _plant(_grid(np.full((100, 100), PINE)))
        assert len(recipe.species) == len(FOREST_RECIPES[CONIFEROUS].species)
        assert [f.generator for f in stands.mix.families] == [CONIFEROUS]
        _, recipe, stands = _plant(_halves(MIXED_WOOD, BROADLEAF))
        assert [f.generator for f in stands.mix.families] == [CONIFEROUS, MIXED, DECIDUOUS]
        assert sum(k.weight for k in recipe.species) == pytest.approx(100.0)


class TestTheDecoration:
    def _decorate(self, types):
        trees, recipe, stands = _plant(types)
        area = _square()
        return decorate_forest(trees, recipe, CONIFEROUS, area, area, _Flat(), 3, stands=stands), stands

    def _added(self, done, word):
        start = len(done.trees) - len(done.added_what)
        hit = np.array([word in w for w in done.added_what])
        rows = np.arange(start, len(done.trees))[hit]
        paths = [done.recipe.species[int(k)].path.lower() for k in done.trees.kind[rows]]
        return done.trees.x[rows], paths

    def test_each_kind_gets_its_own(self):
        done, _ = self._decorate(_halves(SPRUCE, BROADLEAF))
        x, paths = self._added(done, "hazel")
        assert (x < 500).sum() > 300 and (x >= 500).sum() == 0    # birch has its own bushes
        x, paths = self._added(done, "standing_dead")
        birch = np.array(["betula" in p for p in paths])
        assert birch[x >= 500].all() and not birch[x < 500].any() and birch.any()

    def test_there_is_as_much_of_it_as_in_a_forest_of_one_kind(self):
        one, _ = self._decorate(None)
        same, _ = self._decorate(_grid(np.full((100, 100), CONIFER_MIX)))
        half, _ = self._decorate(_halves(SPRUCE, MIXED_WOOD))
        for word in ("hazel", "scattered_stumps", "standing_dead"):
            n = len(self._added(one, word)[0])
            assert len(self._added(same, word)[0]) == pytest.approx(n, rel=0.25)
        n = len(self._added(one, "hazel")[0])
        assert len(self._added(half, "hazel")[0]) == pytest.approx(n, rel=0.25)

    def test_the_stumps_of_a_clearing_follow_the_kind(self):
        from config.forest_decor import _PINE_STUMP

        pine = {g: next(k.weight for k in s if k.guid == _PINE_STUMP.guid) / sum(k.weight for k in s)
                for g, s in STUMP_SPECIES.items()}
        assert pine[CONIFEROUS] > pine[MIXED] + 0.3     # or the test shows nothing
        stages = StageGrid(codes=np.full((100, 100), STAGE_CLEARCUT), west=0.0, north=NORTH)
        area = _square()
        trees, recipe, stands = _plant(_halves(SPRUCE, MIXED_WOOD), stages=stages)
        done = decorate_forest(trees, recipe, CONIFEROUS, area, area, _Flat(), 3, stands=stands)
        x, paths = self._added(done, "clearcut_stumps")
        is_pine = np.array(["pinus" in p for p in paths])
        assert is_pine[x < 500].mean() == pytest.approx(pine[CONIFEROUS], abs=0.03)
        assert is_pine[x >= 500].mean() == pytest.approx(pine[MIXED], abs=0.03)

    def test_a_small_part_gets_its_share_of_fallen_trees(self):
        codes = np.full((100, 100), BROADLEAF)
        codes[:, 40:60] = SPRUCE
        area = _square()
        trees, recipe, stands = _plant(_grid(codes))
        x = np.concatenate([self._added(
            decorate_forest(trees, recipe, CONIFEROUS, area, area, _Flat(), seed, stands=stands),
            "fallen_trees")[0] for seed in range(30)])
        # A fifth of the forest; the birch around it has none.
        assert len(x) == pytest.approx(0.2 * 30 * FALLEN_TREES_PER_HA * 100, rel=0.35)
        assert ((x >= 390) & (x <= 610)).all()

    def test_dead_trees_are_swapped_in_their_own_part_only(self, monkeypatch):
        from config.forest_decor import DEAD_SWAP

        dead_ref, (live, _) = next(iter(DEAD_SWAP[CONIFEROUS].items()))
        shared = next((g for g in (MIXED, DECIDUOUS)
                       if any(k.reference == dead_ref for k in FOREST_RECIPES[g].species)), None)
        done, _ = self._decorate(_halves(SPRUCE, MIXED_WOOD if shared == MIXED else BROADLEAF))
        n = len(done.trees) - len(done.added_what)
        refs = np.array([k.reference for k in done.recipe.species])[done.trees.kind[:n]]
        west = done.trees.x[:n] < 500
        assert not (refs[west] == dead_ref).any()
        assert (refs[west] == live.reference).any()
        if shared:
            assert (refs[~west] == dead_ref).any()

    def test_the_budget_counts_the_parts(self):
        from services.forest_decor_planting import ForestDecorPlanting

        _, _, stands = _plant(_halves(SPRUCE, BROADLEAF))
        got = ForestDecorPlanting()._decor_trees_per_ha(
            {"generator": CONIFEROUS, "recipe": None, "stands": stands})
        want = sum(0.5 * decor_objects_per_ha(f.generator, f.recipe) for f in stands.mix.families)
        assert got == pytest.approx(want, rel=0.03)


class TestTheFloor:
    BOUNDS = (0.0, 0.0, 1000.0, 1000.0)

    def _forests(self, leaf="needleleaved", kind="forest"):
        ring = [[100, 100], [900, 100], [900, 900], [100, 900], [100, 100]]
        return {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"type": kind, "leaf_type": leaf},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}

    def _masks(self, types, forests=None, tmp_path=None, stages=None):
        from services.surface_mask_generator import generate_surface_masks
        from PIL import Image

        out = generate_surface_masks(
            elevation=np.full((500, 500), 10.0, dtype=np.float32),
            osm_data={"forests": forests or self._forests()}, bounds=self.BOUNDS, cell_size_m=2.0,
            output_dir=tmp_path, country_code="SE", grass_variety=False, forest_types=types,
            forest_stages=StageGrid(
                codes=np.full((100, 100), 1, dtype=np.uint8) if stages is None else stages,
                west=0.0, north=NORTH))
        assert out
        found = {n: next(tmp_path.rglob(f"surface_{n}.png"), None)
                 for n in ("pine_floor", "forest_floor")}
        assert any(found.values())
        # A surface nowhere on the map has no file.
        return {n: np.zeros((500, 500)) if f is None else np.asarray(Image.open(f)).astype(float)
                for n, f in found.items()}

    def test_needles_under_the_conifers_only(self, tmp_path):
        m = self._masks(_halves(SPRUCE, BROADLEAF), tmp_path=tmp_path)
        pine, leaf = m["pine_floor"], m["forest_floor"]
        assert pine[250, 150] > 200 and leaf[250, 150] == 0
        assert leaf[250, 350] > 200 and pine[250, 350] == 0

    def test_north_is_up(self, tmp_path):
        codes = np.full((100, 100), BROADLEAF)
        codes[:30] = PINE                   # the northern 300 m
        m = self._masks(_grid(codes), tmp_path=tmp_path)
        assert m["pine_floor"][100, 250] > 200 and m["pine_floor"][300, 250] == 0
        assert m["forest_floor"][300, 250] > 200 and m["forest_floor"][100, 250] == 0

    def test_a_clearing_has_neither_floor(self, tmp_path):
        (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
        stages = np.full((100, 100), 1, dtype=np.uint8)
        stages[40:60, 30:70] = STAGE_CLEARCUT   # across the line between the kinds
        typed = self._masks(_halves(SPRUCE, BROADLEAF), None, tmp_path / "a", stages)
        plain = self._masks(None, None, tmp_path / "b", stages)
        assert plain["pine_floor"][250, 250] == 0 and plain["pine_floor"][250, 80] > 200
        both = typed["pine_floor"] + typed["forest_floor"]
        assert np.abs(both - plain["pine_floor"] - plain["forest_floor"]).max() <= 2

    def test_a_full_block_gives_up_a_floor_and_nothing_else(self):
        from services.surface_mask_generator import one_floor_in_full_blocks

        names = ("grass", "gravel", "dirt", "heath", "pine_floor", "forest_floor")
        masks = {n: np.zeros((32, 64), dtype=np.uint8) for n in names}
        for i, n in enumerate(names):
            masks[n][i, :] = 255
        masks["pine_floor"][10:20, :] = 255
        masks["dirt"][:, 32:] = 0               # the eastern block has room
        before = {n: m.copy() for n, m in masks.items()}
        assert one_floor_in_full_blocks(masks) == 1
        assert not masks["forest_floor"][:, :32].any()
        assert (masks["pine_floor"][5, :32] == 255).all()
        for n in names[:4]:
            assert (masks[n] == before[n]).all()
        for n in names:
            assert (masks[n][:, 32:] == before[n][:, 32:]).all()

    def _full(self, width):
        names = ("grass", "gravel", "dirt", "heath", "pine_floor", "forest_floor")
        masks = {n: np.zeros((32, width), dtype=np.uint8) for n in names}
        for i, n in enumerate(names):
            masks[n][i, :] = 255
        return masks

    def test_a_full_block_of_the_import_keeps_one_floor(self):
        from services.surface_mask_generator import one_floor_where_the_import_counts

        masks = self._full(96)
        masks["pine_floor"][10:20, :] = 255
        masks["dirt"][:, 31:] = 0               # the eastern blocks have room
        before = {n: m.copy() for n, m in masks.items()}
        assert one_floor_where_the_import_counts(masks) == 1
        assert not masks["forest_floor"][:, :33].any()
        assert (masks["pine_floor"][5, :33] == 255).all()
        for n in ("grass", "gravel", "dirt", "heath"):
            assert (masks[n] == before[n]).all()
        for n in masks:
            assert (masks[n][:, 33:] == before[n][:, 33:]).all()

    def test_a_trace_of_a_floor_takes_a_place_too(self):
        """The import counts any weight, and drops the least paint: the road."""
        from services.surface_mask_generator import one_floor_where_the_import_counts

        masks = self._full(32)
        masks["forest_floor"][:] = 0
        masks["forest_floor"][8:30] = 2         # below the merge's 10 of 255
        masks["pine_floor"][10:20] = 253
        masks["heath"] //= 100                  # any surface's trace counts
        assert one_floor_where_the_import_counts(masks) == 1
        assert not masks["forest_floor"].any()

    @pytest.mark.parametrize("side", ["west", "east", "north", "south"])
    def test_a_floor_just_over_the_edge_counts(self, side):
        from services.surface_mask_generator import one_floor_where_the_import_counts

        def turned(mask):                       # the full block lies west as built
            turns = {"west": 0, "south": 1, "east": 2, "north": 3}[side]
            return np.rot90(mask, turns)

        masks = self._full(64)
        masks["pine_floor"][10:20, :] = 255
        masks["forest_floor"][:, :32] = 0       # only the neighbour has leaves
        masks["dirt"][:, 31:] = masks["heath"][:, 31:] = 0
        masks = {n: turned(m).copy() for n, m in masks.items()}
        assert one_floor_where_the_import_counts(masks) == 1
        back = {"west": 0, "south": -1, "east": -2, "north": -3}[side]
        leaf = np.rot90(masks["forest_floor"], back)
        assert not leaf[:, 32].any()
        assert leaf[5, 33:].all()

    def test_the_block_with_the_smallest_road_gets_the_edge(self):
        from services.surface_mask_generator import one_floor_where_the_import_counts

        for small, kind in ((0, "pine_floor"), (1, "forest_floor")):
            masks = self._full(64)
            masks["pine_floor"][10:30, :32] = 255
            masks["forest_floor"][10:30, 32:] = 255
            at = slice(small * 32 + 2, small * 32 + 30)
            masks["gravel"][:, at] = 0
            masks["heath"] //= 100              # full for the import, not for our merge
            one_floor_where_the_import_counts(masks)
            other = "forest_floor" if kind == "pine_floor" else "pine_floor"
            assert not masks[other][:, 31:33].any(), kind
            assert masks[kind][15, 31:33].all()

    def test_our_own_limit_holds_after_it(self):
        from services.surface_mask_generator import (
            check_block_saturation, one_floor_where_the_import_counts)

        masks = self._full(64)
        masks["pine_floor"][:] = masks["forest_floor"][:] = 0
        masks["pine_floor"][10:30, :32] = 255   # four others and one floor each
        masks["forest_floor"][10:30, 32:] = 255
        masks["gravel"][:, 2:30] = 0            # the west has the smallest road
        assert check_block_saturation(masks)["violations"] == 0
        one_floor_where_the_import_counts(masks)
        assert check_block_saturation(masks)["violations"] == 0

    def test_the_power_corridors_keep_the_outlines_kind(self):
        import inspect

        from services import surface_mask_generator
        from services.forest_stand_ground import type_the_floor

        outline = np.zeros((500, 500), dtype=np.uint8)
        outline[50:450, 50:450] = 1
        moved = outline.copy()
        share = type_the_floor(_grid(np.full((100, 100), BROADLEAF)), self._forests(), self.BOUNDS,
                               moved, outline)
        assert not moved.any()
        assert (share.conifer_outline() == (outline > 0)).all()
        assert "needles.conifer_outline()" in inspect.getsource(
            surface_mask_generator._generate_surface_masks)

    def test_no_strip_of_grass_between_the_two(self, tmp_path):
        m = self._masks(_halves(SPRUCE, BROADLEAF), tmp_path=tmp_path)
        floor = m["pine_floor"] + m["forest_floor"]
        inside = floor[200:300, 100:400]
        assert inside.min() >= 0.9 * inside.max()

    def test_the_outline_decides_without_kinds(self, tmp_path):
        m = self._masks(None, tmp_path=tmp_path)
        assert m["pine_floor"][250, 350] > 200 and m["forest_floor"].max() == 0

    def test_scrub_has_no_kind(self, tmp_path):
        (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
        scrub = self._forests(leaf="", kind="scrub")
        # A strip of real forest beside it, or there is nothing to move.
        wood = self._forests()["features"][0]
        wood["geometry"]["coordinates"] = [[[0, 0], [1000, 0], [1000, 60], [0, 60], [0, 0]]]
        scrub["features"].append(wood)
        typed = self._masks(_grid(np.full((100, 100), PINE)), scrub, tmp_path / "a")
        plain = self._masks(None, scrub, tmp_path / "b")
        assert plain["forest_floor"][250, 250] > 200
        for name in typed:
            assert (typed[name][:450] == plain[name][:450]).all()


class TestTheReport:
    def test_the_guide_says_what_the_forests_are_made_of(self):
        from services.setup_guide_generator import SetupGuideGenerator

        g = SetupGuideGenerator.__new__(SetupGuideGenerator)
        g.forest_trees = {"forests_in_stands": 1}
        assert "Kinds of forest" not in g._forest_stands_text()
        g.forest_trees["real_types"] = {"pine_ha": 60.0, "spruce_ha": 20.0, "conifer_mix_ha": 0.0,
                                        "mixed_ha": 10.0, "broadleaf_ha": 10.0, "by_outline_ha": 0.0}
        text = g._forest_stands_text()
        assert "Kinds of forest" in text and "pine 60%" in text

    def test_the_summary_adds_up(self):
        from services.forest_stand_planting import ForestStandPlanting

        p = ForestStandPlanting()
        p._reset_forest_stands()
        assert p._real_type_summary() is None
        p._type_ha = {NO_TYPE: 1.0, PINE: 2.0, BROADLEAF: 3.0}
        got = p._real_type_summary()
        assert got["pine_ha"] == 2.0 and got["by_outline_ha"] == 1.0
        assert len(got) == len(FOREST_TYPES) + 1 and sum(got.values()) == 6.0


def test_the_fake_raster_is_the_one_the_stages_use():
    assert OPEN_I == len(cfg.NMD_GROWN_FOREST_COLOURS)


def test_the_pipeline_hands_the_kinds_to_the_planter_and_the_masks():
    import inspect

    from services import map_generator

    from services import surface_mask_generator

    masks_step = inspect.getsource(surface_mask_generator._generate_surface_masks)
    before = masks_step.index("one_floor_in_full_blocks(mask_arrays)")
    filled = masks_step.index("leave_out_what_does_not_ship(mask_arrays)")
    after = masks_step.index("one_floor_where_the_import_counts(mask_arrays)")
    assert before < masks_step.index("auto_merge_violations(") < filled < after
    assert inspect.getsource(map_generator._run_pipeline).count("forest_types=forest_types") == 2
    for step in (map_generator.step_generate_surface_masks,):
        assert "forest_types=forest_types" in inspect.getsource(step)


def test_two_floors_take_the_room_of_one_from_the_optional_grass():
    from types import SimpleNamespace

    from services.surface_mask_generator import _SHARING, _present_in_blocks, _room_in_blocks

    empty = np.zeros((32, 32), dtype=np.float32)
    tile = SimpleNamespace(water=np.zeros((32, 32), dtype=bool), one_floor=True,
                           **{name: empty.copy() for name in _SHARING})
    for i, name in enumerate(("pine", "forest", "gravel", "rock")):
        getattr(tile, name)[i] = 1.0        # with the grass: five, or four
    patch = np.ones((32, 32), dtype=np.float32)
    assert _room_in_blocks(_present_in_blocks(tile), [(patch, tile.meadow)])[0].all()
    tile.one_floor = False                  # two outlines' floors, as before #749
    assert not _room_in_blocks(_present_in_blocks(tile), [(patch, tile.meadow)])[0].any()


def test_a_faint_floor_split_in_two_still_counts():
    from types import SimpleNamespace

    from services.surface_mask_generator import _SHARING, _present_in_blocks

    tile = SimpleNamespace(water=np.zeros((32, 32), dtype=bool), one_floor=True,
                           **{name: np.zeros((32, 32), dtype=np.float32) for name in _SHARING})
    tile.pine[:], tile.forest[:] = 0.03, 0.03       # each under the merge's 10 of 255
    assert _present_in_blocks(tile)[-2].max() == pytest.approx(0.06)


@pytest.mark.parametrize("typed", [True, False])
def test_the_whole_step_counts_one_floor_only_with_kinds(monkeypatch, tmp_path, typed):
    import sys

    from services import surface_mask_generator as smg

    seen, real = {}, smg._present_in_blocks

    def spy(tile):
        seen.setdefault(sys._getframe(1).f_code.co_name, set()).add(bool(tile.one_floor))
        return real(tile)

    monkeypatch.setattr(smg, "_present_in_blocks", spy)

    def polygons(ring, **props):
        return {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}

    forest = [[100, 100], [900, 100], [900, 900], [100, 900], [100, 100]]
    corridor = [[100, 480], [900, 480], [900, 520], [100, 520], [100, 480]]
    smg.generate_surface_masks(
        elevation=np.full((500, 500), 10.0, dtype=np.float32),
        osm_data={"forests": polygons(forest, type="forest", leaf_type="needleleaved"),
                  "power_corridors": polygons(corridor)},
        bounds=TestTheFloor.BOUNDS,
        cell_size_m=2.0, output_dir=tmp_path, country_code="SE", grass_variety=True,
        forest_types=_halves(SPRUCE, BROADLEAF) if typed else None,
        forest_stages=StageGrid(codes=np.full((100, 100), 1, dtype=np.uint8), west=0.0, north=NORTH))
    assert seen == {"_power_corridor_floor": {typed}, "_varieties_take_their_room": {typed}}
