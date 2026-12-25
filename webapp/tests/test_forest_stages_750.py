"""
#750: Sweden's clear-cuts and young forest are where they really are.

The stages come from two services: a land cover raster (NMD) and polygons of
fellings with a date. A fake client serves both here, the raster as the
palette GeoTIFF the real one sends. Each absence is checked against a control
that has the thing.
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
from config.forest_decor import CONIFEROUS  # noqa: E402
from config.forest_stands import CLEARCUT, MATURE, THINNING, YOUNG  # noqa: E402
from config.forest_trees import FOREST_RECIPES  # noqa: E402
from services import forest_stage_source as src  # noqa: E402
from services.forest_planter import plant_forest  # noqa: E402
from services.forest_stage_source import (  # noqa: E402
    NMD_OPEN_FOREST, NMD_OTHER, NMD_WHITE, STAGE_CLEARCUT, STAGE_GROWN, STAGE_YOUNG, UNKNOWN,
    StageBadAnswer, StageGrid, build_stages, fetch_forest_ground, grid_box, read_nmd,
)
from services.forest_stand_ground import grass_stand_ground  # noqa: E402
from services.forest_stands import ForestStands, growth_stage, mosaic_classes  # noqa: E402

YEAR = 2026
SPRUCE_CELL = src.NMD_TYPED + 2      # what GROWN_I is read as
BOUNDS = (503503.0, 6594001.0, 505551.0, 6596049.0)         # 2 048 m a side
BOX = grid_box(BOUNDS)
COLS, ROWS = (BOX[2] - BOX[0]) // 10, (BOX[3] - BOX[1]) // 10
RECIPE = FOREST_RECIPES[CONIFEROUS]

COLOURS = list(cfg.NMD_GROWN_FOREST_COLOURS) + list(cfg.NMD_OPEN_FOREST_COLOURS) + [
    cfg.NMD_NO_DATA_COLOUR, (25, 25, 25)]
GROWN_I, OPEN_I, WHITE_I, ROAD_I = 1, len(cfg.NMD_GROWN_FOREST_COLOURS), len(COLOURS) - 2, len(COLOURS) - 1


def _tiff(index, colours=COLOURS) -> bytes:
    import rasterio

    with rasterio.MemoryFile() as mem:
        with mem.open(driver="GTiff", width=index.shape[1], height=index.shape[0], count=1,
                      dtype="uint8", photometric="palette") as dst:
            dst.write(index.astype(np.uint8), 1)
            dst.write_colormap(1, {i: (*c, 255) for i, c in enumerate(colours)})
        return mem.read()


def _felling(x0, y0, x1, y1, year, oid=1) -> dict:
    stamp = int(np.datetime64(f"{year}-06-15", "ms").astype(np.int64))
    ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    return {"type": "Feature", "id": oid, "properties": {"OBJECTID": oid, "Avvdatum": stamp},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _at(col, row):
    """Projected centre of a cell."""
    return BOX[0] + col * 10 + 5.0, BOX[3] - row * 10 - 5.0


def _rect(c0, r0, c1, r1):
    """x0, y0, x1, y1 of the cells [c0, c1) x [r0, r1)."""
    return BOX[0] + c0 * 10, BOX[3] - r1 * 10, BOX[0] + c1 * 10, BOX[3] - r0 * 10


class _Resp:
    def __init__(self, content=b"", j=None):
        self.content, self._j = content, j

    def raise_for_status(self):
        pass

    def json(self):
        return self._j


class _Client:
    """``fail``: how many calls to a service fail first, by "nmd" / "nmd18" /
    "count" / "page"."""

    def __init__(self, nmd=None, nmd18=None, fellings=(), fail=None, count=None, short=0,
                 colours=COLOURS):
        grown = np.full((ROWS, COLS), GROWN_I)
        self.nmd = _tiff(grown if nmd is None else nmd, colours)
        self.nmd18 = _tiff(grown if nmd18 is None else nmd18)
        self.fellings, self.fail = list(fellings), dict(fail or {})
        self.count, self.short, self.calls = count, short, []

    async def get(self, url, params=None):
        if url == cfg.NMD_WMS_URL:
            key = "nmd" if params["layers"] == cfg.NMD_LAYER else "nmd18"
        else:
            key = "count" if params.get("returnCountOnly") else "page"
        self.calls.append((key, params))
        if self.fail.get(key, 0) > 0:
            self.fail[key] -= 1
            raise RuntimeError("down")
        if key in ("nmd", "nmd18"):
            return _Resp(content=getattr(self, key))
        if key == "count":
            return _Resp(j={"count": len(self.fellings) if self.count is None else self.count})
        o = params["resultOffset"]
        page = self.fellings[o:o + min(params["resultRecordCount"], 2000) - self.short]
        return _Resp(j={"type": "FeatureCollection", "features": page})


class _Terrain:
    _use_pyproj = True
    crs = "EPSG:3006"
    terrain_bounds_projected = BOUNDS

    class _transformer_to_local:
        @staticmethod
        def transform(x, y):
            return x, y


FORESTS = {"type": "FeatureCollection", "features": [{"properties": {}, "geometry": None}]}


class _Job:
    def __init__(self):
        self.degradations, self.feature_sources = [], {}

    def add_log(self, *a, **k):
        pass


def _fetch(client, country="SE", forests=FORESTS, buildings=None, terrain=None):
    job = _Job()
    grid, _ = asyncio.run(fetch_forest_ground(
        terrain or _Terrain(), country, forests, buildings, job, client=client, year=YEAR))
    return grid, job


def _full(value) -> np.ndarray:
    return np.full((ROWS, COLS), value, dtype=np.uint8)


class TestTheConfig:
    def test_the_proposed_figures(self):
        assert cfg.FELLED_CLEARCUT_MAX_YEARS == 7
        assert cfg.FELLED_YOUNG_MAX_YEARS == 20
        assert cfg.REAL_STAGE_MIN_PATCH_HA == 0.5
        assert cfg.YOUNG_BUILDING_CLEAR_M == 50.0


class TestReadingTheRaster:
    def test_classes_are_read_by_colour(self):
        index = np.array([[GROWN_I, OPEN_I], [WHITE_I, ROAD_I]])
        assert read_nmd(_tiff(index), 2, 2).tolist() == [[SPRUCE_CELL, NMD_OPEN_FOREST],
                                                         [NMD_WHITE, NMD_OTHER]]
        # The same colours in another order, as NMD2018 has them.
        turned = COLOURS[::-1]
        index = np.array([[turned.index(COLOURS[i]) for i in row] for row in index.tolist()])
        assert read_nmd(_tiff(index, turned), 2, 2).tolist() == [[SPRUCE_CELL, NMD_OPEN_FOREST],
                                                                 [NMD_WHITE, NMD_OTHER]]

    def test_a_changed_palette_is_refused(self):
        changed = list(COLOURS)
        changed[OPEN_I] = (1, 2, 3)
        with pytest.raises(StageBadAnswer, match="1 forest colour"):
            read_nmd(_tiff(np.zeros((2, 2)), changed), 2, 2)

    def test_an_error_message_or_another_size_is_refused(self):
        with pytest.raises(StageBadAnswer):
            read_nmd(b"<ServiceExceptionReport/>", 2, 2)
        with pytest.raises(StageBadAnswer, match="asked 3x3"):
            read_nmd(_tiff(np.zeros((2, 2))), 3, 3)

    def test_the_box_is_on_the_rasters_own_cells_and_holds_the_map(self):
        assert all(v % 10 == 0 for v in BOX)
        assert BOX[0] <= BOUNDS[0] - 200 and BOX[3] >= BOUNDS[3] + 200


class TestTheStages:
    def _codes(self, nmd=None, nmd18=None, fellings=(), buildings=()):
        return build_stages(_full(NMD_OTHER) if nmd is None else nmd,
                            _full(NMD_OTHER) if nmd18 is None else nmd18,
                            list(fellings), BOX, YEAR, buildings)

    @pytest.mark.parametrize("age, stage", [
        (0, STAGE_CLEARCUT), (7, STAGE_CLEARCUT), (8, STAGE_YOUNG), (20, STAGE_YOUNG),
        (21, STAGE_GROWN)])
    def test_by_the_age_of_the_felling(self, age, stage):
        grid = self._codes(fellings=[_felling(*_rect(50, 50, 70, 70), YEAR - age)])
        assert grid.at(*_at(60, 60)) == stage
        assert grid.at(*_at(100, 100)) == STAGE_GROWN

    def test_the_last_felling_decides(self):
        rect = _rect(50, 50, 70, 70)
        for order in ((2, 15), (15, 2)):
            grid = self._codes(fellings=[_felling(*rect, YEAR - a, a) for a in order])
            assert grid.at(*_at(60, 60)) == STAGE_CLEARCUT

    def test_open_forest_ground_is_young_and_a_fresh_felling_overrules_it(self):
        nmd = _full(NMD_OTHER)
        nmd[50:70, 50:90] = NMD_OPEN_FOREST
        grid = self._codes(nmd, fellings=[_felling(*_rect(50, 50, 70, 70), YEAR - 1)])
        assert grid.at(*_at(60, 60)) == STAGE_CLEARCUT
        assert grid.at(*_at(80, 60)) == STAGE_YOUNG

    def test_the_rim_of_a_fresh_felling_is_not_a_strip_of_young_forest(self):
        nmd = _full(NMD_OTHER)
        nmd[48:72, 48:72] = NMD_OPEN_FOREST
        rect = _rect(50, 50, 70, 70)
        codes = self._codes(nmd, fellings=[_felling(*rect, YEAR - 1)]).codes
        assert not (codes == STAGE_YOUNG)[50:70, :].any()
        assert (codes[60, 48:72] == STAGE_CLEARCUT).all()
        assert codes[60, 47] == STAGE_GROWN
        # Control: round an old felling it is young like the felling itself.
        assert (self._codes(nmd, fellings=[_felling(*rect, YEAR - 12)]).codes[60, 48:72] == STAGE_YOUNG).all()

    def test_the_older_raster_fills_the_hole_and_white_in_both_is_unknown(self):
        nmd, nmd18 = _full(NMD_WHITE), _full(NMD_WHITE)
        nmd18[:, :100] = NMD_OTHER
        nmd18[50:70, 50:70] = NMD_OPEN_FOREST
        grid = self._codes(nmd, nmd18)
        assert grid.at(*_at(60, 60)) == STAGE_YOUNG
        assert grid.at(*_at(20, 20)) == STAGE_GROWN
        assert grid.at(*_at(150, 60)) == UNKNOWN

    def test_patches_under_half_a_hectare_stay_grown(self):
        nmd = _full(NMD_OTHER)
        nmd[10:17, 10:17] = NMD_OPEN_FOREST            # 49 cells
        nmd[50:55, 50:60] = NMD_OPEN_FOREST            # 50 cells
        # Clear-felled and young ground side by side is one opening.
        nmd[98:107, 97:105] = NMD_OPEN_FOREST
        grid = self._codes(nmd, fellings=[_felling(*_rect(105, 100, 110, 105), YEAR - 1)])
        assert grid.at(*_at(12, 12)) == STAGE_GROWN
        assert grid.at(*_at(52, 52)) == STAGE_YOUNG
        assert grid.at(*_at(99, 102)) == STAGE_YOUNG
        assert grid.at(*_at(107, 102)) == STAGE_CLEARCUT

    def test_no_young_stand_within_50_m_of_a_building_but_a_clear_cut(self):
        from shapely.geometry import box

        nmd = _full(NMD_OTHER)
        nmd[40:80, 40:80] = NMD_OPEN_FOREST
        house = box(*_rect(60, 60, 61, 61))
        assert self._codes(nmd).at(*_at(60, 57)) == STAGE_YOUNG
        grid = self._codes(nmd, buildings=[house])
        assert grid.at(*_at(60, 57)) == STAGE_GROWN
        assert grid.at(*_at(60, 50)) == STAGE_YOUNG
        cut = self._codes(fellings=[_felling(*_rect(40, 40, 80, 80), YEAR - 1)], buildings=[house])
        assert cut.at(*_at(60, 57)) == STAGE_CLEARCUT

    def test_bad_features_are_passed_over(self):
        bad = _felling(*_rect(50, 50, 70, 70), YEAR)
        bad["properties"]["Avvdatum"] = None
        empty = {"properties": {"Avvdatum": 1.7e12}, "geometry": None}
        assert (self._codes(fellings=[bad, empty]).codes == STAGE_GROWN).all()

    def test_outside_the_grid_is_unknown(self):
        grid = self._codes()
        assert grid.at([BOX[0] - 1.0, BOX[2] + 1.0], [BOX[1] + 5.0] * 2).tolist() == [UNKNOWN] * 2

    def test_shares_of_an_area(self):
        from shapely.geometry import box

        grid = self._codes(fellings=[_felling(*_rect(50, 50, 70, 70), YEAR)])
        x0, y0, x1, y1 = _rect(50, 50, 90, 70)
        # Half the area is felled; drawn a little inside, off the outline's cells.
        local = box(x0 - BOUNDS[0] + 1, y0 - BOUNDS[1] + 1, x1 - BOUNDS[0] - 1, y1 - BOUNDS[1] - 1)
        share = grid.shares(local, BOUNDS[:2])
        assert share[STAGE_CLEARCUT] == pytest.approx(0.5)
        assert share[STAGE_GROWN] == pytest.approx(0.5)
        assert grid.shares(box(-9000, -9000, -8000, -8000), BOUNDS[:2])[UNKNOWN] == 1.0


class TestTheFetch:
    def test_a_good_answer(self):
        nmd = np.full((ROWS, COLS), GROWN_I)
        nmd[50:70, 50:70] = OPEN_I
        client = _Client(nmd, fellings=[_felling(*_rect(100, 100, 120, 120), YEAR - 2)])
        grid, job = _fetch(client)
        assert grid.at(*_at(60, 60)) == STAGE_YOUNG
        assert grid.at(*_at(110, 110)) == STAGE_CLEARCUT
        assert job.degradations == []
        assert "Skogsstyrelsen" in job.feature_sources["forest_stages"]
        where = next(p["where"] for k, p in client.calls if k == "count")
        assert "Föryngringsavverkning" in where and "2006-01-01" in where

    def test_every_page_is_read(self):
        """5 000 fellings, one 20 x 20 cell felling on each page."""
        many = [_felling(*_rect(0, 0, 1, 1), YEAR - 1, i) for i in range(5000)]
        for i, col in ((10, 20), (2500, 80), (4999, 140)):
            many[i] = _felling(*_rect(col, 50, col + 20, 70), YEAR - 1, i)
        client = _Client(fellings=many)
        grid, job = _fetch(client)
        assert sorted(p["resultOffset"] for k, p in client.calls if k == "page") == [0, 2000, 4000]
        assert all(p["orderByFields"] == "OBJECTID" for k, p in client.calls if k == "page")
        assert [int(grid.at(*_at(c + 5, 60))) for c in (20, 80, 140)] == [STAGE_CLEARCUT] * 3
        assert job.degradations == []

    def test_a_cut_page_is_not_the_whole(self):
        many = [_felling(*_rect(0, 0, 1, 1), YEAR - 1, i) for i in range(5000)]
        grid, job = _fetch(_Client(fellings=many, short=1))
        assert grid is None
        assert [d["key"] for d in job.degradations] == ["forest_stages_unavailable"]

    @pytest.mark.parametrize("what", ["nmd", "nmd18", "count", "page"])
    def test_one_failure_is_tried_again_and_two_give_the_mosaic(self, what):
        cut = [_felling(*_rect(50, 50, 70, 70), YEAR)]
        grid, job = _fetch(_Client(fellings=cut, fail={what: 1}))
        assert grid is not None and job.degradations == []
        grid, job = _fetch(_Client(fellings=cut, fail={what: 2}))
        assert grid is None
        # Without the raster the kinds of forest are gone too (#749).
        assert [d["key"] for d in job.degradations] == ["forest_stages_unavailable"] + (
            ["forest_types_unavailable"] if what.startswith("nmd") else [])
        assert "forest_stages" not in job.feature_sources

    def test_an_error_with_200_ok_is_a_failure(self):
        class Refuses(_Client):
            async def get(self, url, params=None):
                if url == cfg.FELLINGS_URL:
                    return _Resp(j={"error": {"code": 400}})
                return await super().get(url, params)

        assert _fetch(Refuses())[0] is None

    def test_a_changed_palette_is_a_failure(self):
        changed = list(COLOURS)
        changed[OPEN_I] = (1, 2, 3)
        grid, job = _fetch(_Client(colours=changed))
        assert grid is None and job.degradations

    def test_a_hang_is_cut(self, monkeypatch):
        class Hangs(_Client):
            async def get(self, url, params=None):
                await asyncio.sleep(30)

        monkeypatch.setattr(src, "STAGE_WATCHDOG_S", 0.05)
        grid, job = _fetch(Hangs())
        assert grid is None and job.degradations

    @pytest.mark.parametrize("how", ["abroad", "no forest", "another projection", "off"])
    def test_no_request_and_no_warning_where_it_does_not_apply(self, how, monkeypatch):
        client, kw = _Client(), {}
        if how == "abroad":
            kw["country"] = "NO"
        elif how == "no forest":
            kw["forests"] = {"features": []}
        elif how == "off":
            monkeypatch.setattr(src, "FOREST_REAL_STAGES", False)
            monkeypatch.setattr(src, "FOREST_REAL_TYPES", False)
        else:
            kw["terrain"] = _Terrain()
            kw["terrain"].crs = "EPSG:25833"
        grid, job = _fetch(client, **kw)
        assert grid is None and client.calls == [] and job.degradations == []

    def test_buildings_reach_the_rule(self):
        nmd = np.full((ROWS, COLS), GROWN_I)
        nmd[40:80, 40:80] = OPEN_I
        x0, y0, x1, y1 = _rect(60, 60, 61, 61)
        house = {"features": [{"geometry": {"type": "Polygon", "coordinates": [
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}]}
        assert _fetch(_Client(nmd))[0].at(*_at(60, 57)) == STAGE_YOUNG
        assert _fetch(_Client(nmd), buildings=house)[0].at(*_at(60, 57)) == STAGE_GROWN


def _grid(**rects) -> StageGrid:
    codes = _full(STAGE_GROWN)
    for name, (c0, r0, c1, r1) in rects.items():
        codes[r0:r1, c0:c1] = {"young": STAGE_YOUNG, "cut": STAGE_CLEARCUT, "none": UNKNOWN}[name]
    return StageGrid(codes=codes, west=float(BOX[0]), north=float(BOX[3]))


class TestTheMosaicReadsThem:
    def test_real_ground_overrules_and_the_rest_is_grown(self):
        rng = np.random.default_rng(1)
        x, y = rng.uniform(BOUNDS[0], BOUNDS[2], 20000), rng.uniform(BOUNDS[1], BOUNDS[3], 20000)
        grid = _grid(young=(30, 30, 120, 90), cut=(130, 30, 200, 90))
        dealt, real = mosaic_classes(x, y), mosaic_classes(x, y, stages=grid)
        code = grid.at(x, y)
        assert {YOUNG, CLEARCUT} <= set(dealt[code == STAGE_GROWN].tolist())    # control
        assert set(real[code == STAGE_GROWN].tolist()) == {MATURE, THINNING}
        assert set(real[code == STAGE_YOUNG].tolist()) == {YOUNG}
        assert set(real[code == STAGE_CLEARCUT].tolist()) == {CLEARCUT}
        # A small wood too.
        small = mosaic_classes(x, y, small=True, stages=grid)
        assert (small == real).all()

    def test_no_data_is_the_mosaic_as_it_was(self):
        rng = np.random.default_rng(2)
        x, y = rng.uniform(BOUNDS[0], BOUNDS[2], 5000), rng.uniform(BOUNDS[1], BOUNDS[3], 5000)
        empty = StageGrid(codes=_full(UNKNOWN), west=float(BOX[0]), north=float(BOX[3]))
        for small in (False, True):
            assert (mosaic_classes(x, y, small, stages=empty) == mosaic_classes(x, y, small)).all()


class TestTheForest:
    def _planted(self, grid):
        from shapely.geometry import box

        area = box(100, 100, 1948, 1948)
        stands = ForestStands(RECIPE, area.area / 1e4, origin=BOUNDS[:2], stages=grid, area=area)
        return stands, plant_forest(area, RECIPE, None, 7, stands=stands), area

    def test_a_real_clearing_has_few_trees_and_the_forest_the_others(self):
        grid = _grid(cut=(60, 60, 140, 140), young=(150, 60, 200, 140))
        stands, planted, area = self._planted(grid)
        code = grid.at(planted.x + BOUNDS[0], planted.z + BOUNDS[1])
        ha = grid.shares(area, BOUNDS[:2]) * area.area / 1e4
        per_ha = [np.sum(code == c) / ha[c] for c in (STAGE_GROWN, STAGE_YOUNG, STAGE_CLEARCUT)]
        assert per_ha[1] > 1.2 * per_ha[0] > 6 * per_ha[2]
        stage = np.array([-1 if (s := growth_stage(k)) is None else s for k in RECIPE.species])[planted.kind]
        young = code == STAGE_YOUNG
        assert young.sum() > 500 and (stage[young] == 3).sum() == 0
        assert (stage[~young] == 3).sum() > 500                                  # control

    def test_the_budget_figure_matches_what_is_planted(self):
        for grid in (_grid(cut=(20, 20, 200, 150)), _grid(young=(20, 20, 200, 150)), _grid()):
            stands, planted, area = self._planted(grid)
            assert len(planted) == pytest.approx(
                stands.objects_per_ha * stands.mean * area.area / 1e4, rel=0.06)

    def test_the_clear_felled_share_is_the_real_one(self):
        assert self._planted(_grid())[0].clearcut_share == 0.0
        stands, _, area = self._planted(_grid(cut=(60, 60, 140, 140)))
        assert stands.clearcut_share == pytest.approx(64 / (area.area / 1e4), rel=0.03)
        assert self._planted(None)[0].clearcut_share == pytest.approx(0.03)

    def test_a_small_wood_can_be_felled(self):
        from shapely.geometry import box

        x0, y0, _, _ = _rect(100, 100, 110, 110)
        lx, lz = x0 - BOUNDS[0], y0 - BOUNDS[1]
        wood = box(lx, lz, lx + 100, lz + 100)
        stands = ForestStands(RECIPE, 1.0, origin=BOUNDS[:2], stages=_grid(cut=(95, 95, 115, 115)), area=wood)
        assert stands.small and stands.clearcut_share == pytest.approx(1.0)
        assert (stands.classes([lx + 50], [lz + 50]) == CLEARCUT).all()


class TestTheGround:
    def _forest(self, c0, r0, c1, r1):
        x0, y0, x1, y1 = _rect(c0, r0, c1, r1)
        return {"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": {"type": "forest", "leaf_type": "needleleaved"},
            "geometry": {"type": "Polygon", "coordinates": [
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}]}

    def test_the_grass_is_where_the_planter_has_open_stands(self):
        grid = _grid(cut=(60, 60, 100, 100), young=(120, 60, 160, 100))
        grass = grass_stand_ground(self._forest(30, 30, 200, 200), BOUNDS, 1024, 1024, grid)
        rows, cols = np.mgrid[4:1024:8, 4:1024:8]
        x, y = BOUNDS[0] + cols * 2.0, BOUNDS[3] - rows * 2.0
        inside = (x > _rect(30, 30, 200, 200)[0] + 20) & (x < _rect(30, 30, 200, 200)[2] - 20) & (
            y > _rect(30, 30, 200, 200)[1] + 20) & (y < _rect(30, 30, 200, 200)[3] - 20)
        want = np.isin(mosaic_classes(x[inside], y[inside], stages=grid), (YOUNG, CLEARCUT))
        assert 0.05 < want.mean() < 0.5
        assert (grass[rows[inside], cols[inside]] == want).mean() > 0.999

    def test_a_small_wood_gets_grass_where_it_is_really_felled_only(self):
        wood = self._forest(100, 100, 110, 110)                                  # 1 ha
        assert grass_stand_ground(wood, BOUNDS, 1024, 1024, _grid()) is None
        assert grass_stand_ground(wood, BOUNDS, 1024, 1024, _grid(none=(90, 90, 120, 120))) is None
        felled = grass_stand_ground(wood, BOUNDS, 1024, 1024, _grid(cut=(90, 90, 120, 120)))
        assert felled.sum() * 4 == pytest.approx(10_000, rel=0.3)   # 8 m cells


class TestTheGuide:
    def _text(self, trees):
        from services.setup_guide_generator import SetupGuideGenerator

        g = SetupGuideGenerator.__new__(SetupGuideGenerator)
        g.forest_trees = trees
        return g._forest_stands_text()

    def test_it_says_which_stands_are_real(self):
        made_up = self._text({"forests_in_stands": 3})
        assert "The stands are made up" in made_up and "under 3 ha" in made_up
        real = self._text({"forests_in_stands": 3, "real_stages": {
            "clear_felled_ha": 14.0, "young_ha": 12.0, "grown_ha": 74.0, "no_data_ha": 0.0}})
        assert "14% is clear-felled" in real and "12% young" in real
        assert "The stands are made up" not in real
