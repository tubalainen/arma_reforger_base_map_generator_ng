"""Brown ground on fresh clear-cuts (#750)."""

import numpy as np
import pytest

import config.forest_stands as cfg
from config.enfusion import BLOCK_FACE_SIZE, MAX_SURFACES_PER_BLOCK
from services.forest_stage_source import (
    NMD_OPEN_FOREST, NMD_OTHER, STAGE_CLEARCUT, STAGE_GROWN, StageGrid, build_stages)
from services.forest_stand_ground import bare_clearing_ground
from services.surface_mask_generator import brown_the_bare_clearings, generate_surface_masks

YEAR = 2026
BOX = (0, 0, 1000, 1000)


def _square(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def _felling(year, *square):
    import datetime as dt

    stamp = dt.datetime(year, 7, 1, tzinfo=dt.timezone.utc).timestamp() * 1000
    return {"properties": {"Avvdatum": stamp}, "geometry": _square(*square)}


def _stages(*fellings, nmd=NMD_OTHER):
    cover = np.full((100, 100), nmd, dtype=np.uint8)
    return build_stages(cover, cover, list(fellings), BOX, YEAR)


class TestTheAge:
    def test_the_limit(self):
        assert cfg.FELLED_BARE_MAX_YEARS == 3 < cfg.FELLED_CLEARCUT_MAX_YEARS
        for age, brown in ((0, True), (3, True), (4, False), (7, False), (8, False)):
            s = _stages(_felling(YEAR - age, 200, 200, 500, 500))
            assert (s.bare is not None) == brown, age
            if brown:
                assert (s.bare == (s.codes == STAGE_CLEARCUT)).all()

    def test_the_last_felling_decides(self):
        s = _stages(_felling(YEAR - 1, 200, 200, 400, 400), _felling(YEAR - 6, 200, 200, 600, 400))
        assert s.bare[70, 30] and not s.bare[70, 50]
        assert s.codes[70, 50] == STAGE_CLEARCUT

    def test_the_rim_is_as_brown_as_its_clearing(self):
        s = _stages(_felling(YEAR, 200, 200, 400, 400), nmd=NMD_OPEN_FOREST)
        assert s.codes[70, 41] == STAGE_CLEARCUT and s.bare[70, 41]

    def test_a_clearing_too_small_is_forest(self):
        s = _stages(_felling(YEAR, 200, 200, 240, 240))
        assert (s.codes == STAGE_GROWN).all() and s.bare is None


def test_the_ground_lies_where_the_felling_is():
    bare = np.zeros((100, 100), dtype=bool)
    bare[10:20, 30:50] = True                       # 100-200 m from the north edge
    s = StageGrid(codes=np.where(bare, STAGE_CLEARCUT, STAGE_GROWN).astype(np.uint8),
                  west=0.0, north=1000.0, bare=bare)
    forest = np.ones((500, 500), dtype=bool)
    forest[:, 200:] = False
    ground = bare_clearing_ground(s, forest, (0.0, 0.0, 1000.0, 1000.0))
    want = np.zeros((500, 500), dtype=bool)
    want[50:100, 150:200] = True
    assert (ground == want).all()
    assert bare_clearing_ground(None, forest, (0, 0, 1000, 1000)) is None
    assert bare_clearing_ground(StageGrid(codes=s.codes, west=0.0, north=1000.0), forest,
                                (0, 0, 1000, 1000)) is None


N = BLOCK_FACE_SIZE


class TestTheRoom:
    def _masks(self, others):
        """Three blocks by three: grass, and ``others`` rows of other
        surfaces in the middle block."""
        names = ("rock", "gravel", "dirt", "sand", "heath")[:others]
        masks = {n: np.zeros((3 * N, 3 * N), dtype=np.uint8) for n in ("grass", "meadow", *names)}
        masks["grass"][:] = 255
        for i, n in enumerate(names):
            masks[n][N + 5 + i, N + 5:2 * N - 5] = 255
            masks["grass"][N + 5 + i, N + 5:2 * N - 5] = 0
        return masks

    def _count(self, masks, r, c):
        at = (slice(max(r * N - 1, 0), (r + 1) * N + 1), slice(max(c * N - 1, 0), (c + 1) * N + 1))
        return sum(bool(m[at].any()) for m in masks.values())

    def test_only_grass_is_taken_and_the_sum_holds(self):
        masks = self._masks(2)
        masks["meadow"][:N], masks["grass"][:N] = 55, 200
        before = {n: m.copy() for n, m in masks.items()}
        ground = np.ones((3 * N, 3 * N), dtype=bool)
        ground[:, :10] = False
        assert brown_the_bare_clearings(masks, ground)
        assert (sum(m.astype(int) for m in masks.values()) == 255).all()
        for n in ("rock", "gravel"):
            assert (masks[n] == before[n]).all()
        assert not masks["grass"][:, 10:].any() and not masks["meadow"][:, 10:].any()
        assert (masks["grass"][:, :10] == before["grass"][:, :10]).all()
        assert (masks["clearing"][2 * N + 2, 10:] == 255).all()

    def _full(self, **more):
        """The middle block with four surfaces beside its grass: one more and
        the import has to drop one. ``more``: name -> value on its last rows."""
        masks = self._masks(4)
        for i, (name, value) in enumerate(more.items()):
            at = (slice(2 * N - 9 + 2 * i, 2 * N - 7 + 2 * i), slice(N + 4, 2 * N - 4))
            masks.setdefault(name, np.zeros((3 * N, 3 * N), dtype=np.uint8))[at] = value
            masks["grass"][at] = 255 - value
        return masks

    def _middle(self, share):
        ground = np.zeros((3 * N, 3 * N), dtype=bool)
        ground[N:N + int(N * share), N:2 * N] = True
        return ground

    def test_a_full_block_keeps_its_grass_if_most_of_it_stays_grass(self):
        masks = self._full()
        before = {n: m.copy() for n, m in masks.items()}
        ground = self._middle(0.4)
        ground[:N - 1] = True                       # the row above has room
        assert brown_the_bare_clearings(masks, ground)
        assert not masks["clearing"][N - 1:].any() and (masks["clearing"][:N - 1] == 255).all()
        for n, was in before.items():
            assert (masks[n][N - 1:] == was[N - 1:]).all(), n

    def test_a_full_block_does_not_hold_its_neighbour_back(self):
        masks = self._full()
        for i, name in enumerate(("rock", "gravel", "dirt", "sand")):   # more than the edge
            at = (slice(N + 9 + 3 * i, N + 12 + 3 * i), slice(N + 5, 2 * N - 5))
            masks[name][at], masks["grass"][at] = 255, 0
        ground = self._middle(0)
        ground[:N] = True                           # its last row is the full block's edge
        assert brown_the_bare_clearings(masks, ground)
        assert (masks["clearing"][:N] == 255).all() and not masks["clearing"][N:].any()

    def test_else_the_grass_beside_it_goes_too(self):
        masks = self._full()
        assert brown_the_bare_clearings(masks, self._middle(0.8))
        middle = (slice(N, 2 * N), slice(N, 2 * N))
        assert masks["clearing"][middle].any() and not masks["grass"][middle].any()
        assert self._count(masks, 1, 1) == MAX_SURFACES_PER_BLOCK

    @pytest.mark.parametrize("more, gone", [
        ({"meadow": 255}, "meadow"), ({"fell": 255}, "fell"), ({"crop": 9}, "crop")])
    def test_it_makes_room_with_ground_nobody_misses(self, more, gone):
        masks = self._full(**more)
        solid = {n: masks[n].copy() for n in ("rock", "gravel", "dirt", "sand")}
        ground = self._middle(0.7)
        assert brown_the_bare_clearings(masks, ground)
        assert (masks["clearing"][N + 1:N + 5, N:2 * N] == 255).all()
        assert not masks[gone].any()
        for n, was in solid.items():
            assert (masks[n] == was).all(), n
        assert (sum(m.astype(int) for m in masks.values()) == 255).all()

    def test_the_merge_s_limit_holds_too(self):
        """Tall grass too thin for the merge to count becomes brown ground it
        does count, while the import drops the same speck of crop as before."""
        masks = self._masks(3)
        ground = self._middle(0.4)
        masks["meadow"][ground], masks["grass"][ground] = 6, masks["grass"][ground] - 6
        for name in ("rock", "gravel", "dirt"):
            masks["grass"][masks[name] > 0], masks["meadow"][masks[name] > 0] = 0, 0
        masks["crop"] = np.zeros((3 * N, 3 * N), dtype=np.uint8)
        masks["crop"][2 * N - 6, N + 9:N + 11] = 255
        masks["grass"][masks["crop"] > 0] = 0
        ground[:N - 1] = True
        assert brown_the_bare_clearings(masks, ground)
        inside = (slice(N, 2 * N), slice(N, 2 * N))
        assert sum(bool((m[inside] > 10).any()) for m in masks.values()) == MAX_SURFACES_PER_BLOCK

    def test_a_trace_makes_room_where_nothing_else_can(self):
        masks = self._masks(3)
        masks["crop"] = np.zeros((3 * N, 3 * N), dtype=np.uint8)
        masks["crop"][2 * N - 6, N + 9:N + 11] = 9
        masks["grass"][masks["crop"] > 0] = 246
        assert brown_the_bare_clearings(masks, self._middle(0.4))
        assert not masks["crop"].any() and (masks["clearing"][N + 1, N:2 * N] == 255).all()

    def test_of_two_floors_the_smaller_gives_way(self):
        masks = self._masks(2)
        for name, rows in (("pine_floor", 4), ("forest_floor", 2)):
            at = (slice(2 * N - 10 + rows, 2 * N - 10 + 2 * rows), slice(N + 4, 2 * N - 4))
            masks[name] = np.zeros((3 * N, 3 * N), dtype=np.uint8)
            masks[name][at], masks["grass"][at] = 255, 0
        both = masks["pine_floor"] + masks["forest_floor"]
        assert brown_the_bare_clearings(masks, self._middle(0.4))
        assert (masks["pine_floor"] == both).all() and not masks["forest_floor"].any()
        assert masks["clearing"][N:2 * N, N:2 * N].any()

    @pytest.mark.parametrize("seed", range(6))
    def test_no_block_is_worse_off(self, seed):
        rng = np.random.default_rng(seed)
        names = ["grass", "meadow", "fell", "pine_floor", "forest_floor", "rock", "gravel", "sand", "crop"]
        size, cell = 8 * N, 8
        of = rng.choice(len(names), p=[.45, .1, .05, .1, .1, .05, .05, .05, .05], size=(size // cell,) * 2)
        of = np.repeat(np.repeat(of, cell, 0), cell, 1)
        faint = rng.choice([0, 0, 0, 6], size=(size, size)).astype(np.uint8)
        masks = {n: np.where(of == k, 255 - faint, 0).astype(np.uint8) for k, n in enumerate(names)}
        masks["rock"] += faint * (rng.random((size, size)) < .01)
        masks["grass"] += (255 - sum(m.astype(int) for m in masks.values())).astype(np.uint8)
        ground = np.repeat(np.repeat(rng.random((size // 32,) * 2) < .5, 32, 0), 32, 1)
        ground = np.roll(ground, 11, (0, 1))
        before = {n: m.copy() for n, m in masks.items()}

        def seen(at, r, c):
            place = (slice(max(r * N - 1, 0), (r + 1) * N + 1), slice(max(c * N - 1, 0), (c + 1) * N + 1))
            paint = {n: int(m[place].sum()) for n, m in at.items() if m[place].any()}
            merged = {n for n, m in at.items() if (m[r * N:(r + 1) * N, c * N:(c + 1) * N] > 10).any()}
            return merged, set(sorted(paint, key=lambda n: -paint[n])[MAX_SURFACES_PER_BLOCK:])

        assert brown_the_bare_clearings(masks, ground)
        assert (sum(m.astype(int) for m in masks.values()) == 255).all()
        for r in range(8):
            for c in range(8):
                merged, dropped = seen(before, r, c)
                now_merged, now_dropped = seen(masks, r, c)
                assert len(now_merged) <= max(len(merged), MAX_SURFACES_PER_BLOCK)
                # New among the dropped: only the edge of grass or clearing next door.
                new = now_dropped - dropped
                assert new <= {"clearing", "grass", "meadow", "fell"} and not new & now_merged
        for n in ("rock", "gravel", "sand", "crop"):        # what is solid stays
            assert (masks[n][before[n] > 10] >= before[n][before[n] > 10]).all(), n

    def test_a_scrap_too_small_to_ship_stays_grass(self):
        masks = self._masks(0)
        ground = np.zeros((3 * N, 3 * N), dtype=bool)
        ground[5, 5] = True
        assert brown_the_bare_clearings(masks, ground) == 0
        assert "clearing" not in masks and (masks["grass"] == 255).all()

    def test_nothing_without_a_fresh_clearing(self):
        masks = self._masks(1)
        assert brown_the_bare_clearings(masks, None) == 0 and "clearing" not in masks


def test_ground_taken_from_a_surface_that_then_does_not_ship_is_painted():
    """The clearing can shrink a surface under what step 7 writes."""
    from services.surface_mask_generator import leave_out_what_does_not_ship

    masks = {n: np.zeros((4 * N, 4 * N), dtype=np.uint8) for n in ("grass", "meadow", "rock")}
    masks["meadow"][:, :10] = 255
    masks["rock"][60:100, 60:100] = 255
    masks["grass"][:] = 255 - masks["meadow"] - masks["rock"]
    ground = np.zeros((4 * N, 4 * N), dtype=bool)
    ground[1:] = True
    assert brown_the_bare_clearings(masks, ground)
    assert 0 < np.count_nonzero(masks["meadow"]) == 10
    leave_out_what_does_not_ship(masks)
    assert not masks["meadow"].any()
    assert (sum(m.astype(int) for m in masks.values()) == 255).all()


class TestTheWholeStep:
    def _run(self, tmp_path, bare):
        from PIL import Image

        codes = np.full((100, 100), STAGE_GROWN, dtype=np.uint8)
        codes[30:70, 30:70] = STAGE_CLEARCUT
        out = generate_surface_masks(
            elevation=np.full((500, 500), 10.0, dtype=np.float32),
            osm_data={"forests": {"type": "FeatureCollection", "features": [{
                "type": "Feature", "properties": {"type": "forest", "leaf_type": "needleleaved"},
                "geometry": _square(100, 100, 900, 900)}]}},
            bounds=(0.0, 0.0, 1000.0, 1000.0), cell_size_m=2.0, output_dir=tmp_path,
            country_code="SE",
            forest_stages=StageGrid(codes=codes, west=0.0, north=1000.0,
                                    bare=(codes == STAGE_CLEARCUT) if bare else None))
        assert out
        return {f.stem[8:]: np.asarray(Image.open(f)).astype(int)
                for f in tmp_path.rglob("surface_*.png") if "preview" not in f.name}

    def test_brown_inside_and_everything_else_as_before(self, monkeypatch, tmp_path):
        from services import surface_mask_generator as smg

        step = smg.brown_the_bare_clearings

        def and_leave_a_scrap(masks, ground):
            """The step, and a surface it left too little of to ship."""
            changed = step(masks, ground)
            if changed:
                scrap = (400, slice(300, 305))
                masks["heath"][scrap], masks["pine_floor"][scrap] = masks["pine_floor"][scrap], 0
                assert masks["heath"].any()
            return changed

        monkeypatch.setattr(smg, "brown_the_bare_clearings", and_leave_a_scrap)
        (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
        brown, green = self._run(tmp_path / "a", True), self._run(tmp_path / "b", False)
        assert "clearing" not in green
        assert (brown["clearing"][200:300, 200:300] > 250).all()
        assert not brown["clearing"][:140].any() and not brown["clearing"][360:].any()
        assert (brown["pine_floor"] == green["pine_floor"]).all()
        assert (sum(brown.values()) == sum(green.values())).all()


def test_the_preview_shows_it_brown():
    from services.surface_mask_generator import PREVIEW_MASKS, _preview_part

    masks = {n: np.zeros((2, 2), dtype=np.uint8) for n in (*PREVIEW_MASKS, "clearing")}
    masks["clearing"][:] = 255
    red, green, blue = _preview_part(masks, np.zeros((2, 2), dtype=bool))[0, 0]
    assert red > green > blue


def test_the_material_is_the_game_s():
    from config.enfusion import SURFACE_IMPORT_ORDER, SURFACE_MATERIAL_MAP, surface_colour, surface_material_resource

    material = SURFACE_MATERIAL_MAP["clearing"]
    assert surface_material_resource(material) == (
        "{B94AC985924177F3}Terrains/Common/Surfaces/ForestClearing_Coniferous_01.emat")
    assert surface_colour(material) and "clearing" in SURFACE_IMPORT_ORDER
