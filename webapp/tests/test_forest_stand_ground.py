"""
The ground follows the forest's stands (#769).

v2.5.0 dealt a forest into stands, and every stand stood on the forest
floor. A clear-felled stand was then a brown field with stumps and a young
stand a thicket on brown needles, where Everon's glades of young spruce
stand on grass. The surface masks now read the same mosaic as the planter
and leave the forest floor out of a young and a clear-felled stand.

The mask is checked against the planter's own stands, point by point, and
every absence against a control that has the forest floor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.forest_decor import CONIFEROUS  # noqa: E402
from config.forest_stands import (  # noqa: E402
    CLEARCUT,
    MATURE,
    STAND_CLASSES,
    STAND_GRASS_CLASSES,
    STAND_GROUND_GRID_M,
    STAND_SMALL_FOREST_HA,
    THINNING,
    YOUNG,
)
from config.forest_trees import FOREST_RECIPES  # noqa: E402
from services import forest_stand_ground  # noqa: E402
from services.forest_stand_ground import (  # noqa: E402
    grass_stand_grid,
    grass_stand_ground,
    take_grass_stands,
)
from services.forest_stands import ForestStands, mosaic_classes  # noqa: E402
from services.surface_mask_generator import generate_surface_masks  # noqa: E402

# A terrain rectangle in projected metres (SWEREF 99 TM, south of Nora).
ORIGIN = (512345.0, 6543210.0)
CELL = 2.0
N = 1024                                    # 2 048 m a side
BOUNDS = (ORIGIN[0], ORIGIN[1], ORIGIN[0] + N * CELL, ORIGIN[1] + N * CELL)
FOREST = (100.0, 100.0, 1948.0, 1948.0)     # local metres: 341 ha


def _polygon(x0, z0, x1, z1, **props) -> dict:
    ring = [[ORIGIN[0] + x, ORIGIN[1] + z] for x, z in
            ((x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0))]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


def _fc(*features) -> dict:
    return {"type": "FeatureCollection", "features": list(features)}


PINE = _polygon(*FOREST, type="forest", leaf_type="needleleaved")


def _cell(x, z):
    """(row, col) of the mask cell a local point lies in; row 0 is north."""
    return ((N * CELL - np.asarray(z)) / CELL).astype(int), (np.asarray(x) / CELL).astype(int)


class TestTheMosaicOnTheMaskGrid:
    def test_it_is_the_planters_own_stands(self):
        ground = grass_stand_ground(_fc(PINE), BOUNDS, N, N)
        stands = ForestStands(FOREST_RECIPES[CONIFEROUS], 341.0, origin=ORIGIN)
        rng = np.random.default_rng(7)
        x = rng.uniform(FOREST[0] + 4, FOREST[2] - 4, 100_000)
        z = rng.uniform(FOREST[1] + 4, FOREST[3] - 4, 100_000)
        on_grass = np.isin(stands.classes(x, z), STAND_GRASS_CLASSES)
        assert 0.08 < on_grass.mean() < 0.30, "control: the forest has such stands"
        # The masks read the mosaic on a coarser grid: only points within
        # that grid's cell of a stand's edge may differ.
        assert (ground[_cell(x, z)] == on_grass).mean() > 0.985
        far = np.ones(x.size, dtype=bool)
        for dx in (-STAND_GROUND_GRID_M, STAND_GROUND_GRID_M):
            for dz in (-STAND_GROUND_GRID_M, STAND_GROUND_GRID_M):
                far &= np.isin(stands.classes(x + dx, z + dz), STAND_GRASS_CLASSES) == on_grass
        assert far.mean() > 0.9, "control: most points are away from an edge"
        assert np.array_equal(ground[_cell(x[far], z[far])], on_grass[far])

    def test_the_classes_are_the_mosaics_and_no_other(self):
        assert set(STAND_GRASS_CLASSES) == {YOUNG, CLEARCUT}
        x, y = np.meshgrid(np.arange(0.0, 4000.0, 20.0) + ORIGIN[0],
                           np.arange(0.0, 4000.0, 20.0) + ORIGIN[1])
        cls = mosaic_classes(x, y)
        assert set(np.unique(cls)) == {MATURE, THINNING, YOUNG, CLEARCUT}
        share = np.isin(cls, STAND_GRASS_CLASSES).mean()
        want = sum(STAND_CLASSES[c].share for c in STAND_GRASS_CLASSES)
        assert share == pytest.approx(want, abs=0.04)
        # A small wood has neither.
        assert not np.isin(mosaic_classes(x, y, small=True), STAND_GRASS_CLASSES).any()

    def test_nothing_outside_the_forest(self):
        ground = grass_stand_ground(_fc(PINE), BOUNDS, N, N)
        inside = np.zeros((N, N), dtype=bool)
        r1, c0 = _cell(FOREST[0], FOREST[1])
        r0, c1 = _cell(FOREST[2], FOREST[3])
        inside[r0:r1 + 1, c0:c1 + 1] = True
        # The coarse grid's cells reach over the outline by a part of one;
        # the mask step takes the grass from the forest's own cells only.
        reach = int(STAND_GROUND_GRID_M / CELL)
        near = np.zeros((N, N), dtype=bool)
        near[r0 - reach:r1 + 1 + reach, c0 - reach:c1 + 1 + reach] = True
        assert ground.any() and not ground[~near].any()
        floor = inside.copy()
        assert take_grass_stands(grass_stand_grid(_fc(PINE), BOUNDS, N, N), inside, floor) > 0
        assert not floor[~inside].any() and floor[inside].any() and not floor[inside].all()

    @pytest.fixture(scope="class")
    def young(self):
        """The south-west corner (local metres) of the 140 m square with the
        most grass-stand ground in it: whether a wood laid over it gets
        grass is then a matter of its size and kind."""
        ground = grass_stand_ground(_fc(PINE), BOUNDS, N, N).astype(np.int64)
        side = int(140 / CELL)
        total = np.pad(ground, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        inside = (total[side:, side:] - total[:-side, side:] - total[side:, :-side]
                  + total[:-side, :-side])[100:700, 100:700]
        r, c = np.unravel_index(int(inside.argmax()), inside.shape)
        assert inside[r, c] > 0.9 * side * side, "control: a stand that large"
        return (c + 100) * CELL, N * CELL - (r + 100 + side) * CELL

    def _wood(self, young, side: float, dx: float = 0.0, **props) -> dict:
        x0, z0 = young
        props = props or {"type": "forest", "leaf_type": "needleleaved"}
        return _polygon(x0 + dx, z0, x0 + dx + side, z0 + side, **props)

    def test_a_small_wood_keeps_its_floor(self, young):
        limit = (STAND_SMALL_FOREST_HA * 1e4) ** 0.5            # 173 m a side
        assert grass_stand_ground(_fc(self._wood(young, limit - 20)), BOUNDS, N, N) is None
        large = grass_stand_ground(_fc(self._wood(young, limit + 20)), BOUNDS, N, N)
        assert large is not None and large.sum() * CELL * CELL > 140 * 140 * 0.85, \
            "control: one a little larger, in the same place, has the grass"

    def test_a_hole_counts_against_the_size(self, young):
        limit = (STAND_SMALL_FOREST_HA * 1e4) ** 0.5
        wood = self._wood(young, limit + 20)
        assert grass_stand_ground(_fc(wood), BOUNDS, N, N) is not None
        x0, z0 = young
        wood["geometry"]["coordinates"].append(
            [[ORIGIN[0] + x0 + x, ORIGIN[1] + z0 + z] for x, z in
             ((40, 40), (140, 40), (140, 140), (40, 140), (40, 40))])
        assert grass_stand_ground(_fc(wood), BOUNDS, N, N) is None

    def test_woods_of_one_type_that_touch_are_one_forest(self, young):
        # As the planter merges them (#398). Two of 1.9 ha side by side.
        a = self._wood(young, 138)
        b = self._wood(young, 138, dx=138)
        assert grass_stand_ground(_fc(a), BOUNDS, N, N) is None
        assert grass_stand_ground(_fc(b), BOUNDS, N, N) is None
        both = grass_stand_ground(_fc(a, b), BOUNDS, N, N)
        assert both is not None and both.any()
        # Apart, or of two types, they are two small woods.
        apart = self._wood(young, 138, dx=138 + 40)
        if apart["geometry"]["coordinates"][0][1][0] - ORIGIN[0] < N * CELL:
            assert grass_stand_ground(_fc(a, apart), BOUNDS, N, N) is None
        birch = self._wood(young, 138, dx=138, type="forest", leaf_type="broadleaved")
        assert grass_stand_ground(_fc(a, birch), BOUNDS, N, N) is None

    def test_a_forest_is_measured_on_the_map(self):
        # 100 ha of forest, of which a strip of 2.5 ha lies on the terrain.
        strip = _polygon(-5000, 400, 50, 900, type="forest", leaf_type="needleleaved")
        assert grass_stand_ground(_fc(strip), BOUNDS, N, N) is None

    def test_scrub_and_heath_are_not_planted_in_stands(self):
        for kind in ("scrub", "heath"):
            assert grass_stand_ground(_fc(_polygon(*FOREST, type=kind)), BOUNDS, N, N) is None
        # Every forest type the generators plant in stands is.
        for props in ({"leaf_type": "needleleaved"}, {"leaf_type": "broadleaved"},
                      {"leaf_type": "mixed"}, {"type": "forest"}):
            assert grass_stand_ground(_fc(_polygon(*FOREST, **props)), BOUNDS, N, N).any(), props

    def test_the_types_are_the_planters(self):
        from config.forest_decor import DECOR_FOREST_GENERATORS
        from config.forests import KNOWN_FOREST_PREFABS

        assert {KNOWN_FOREST_PREFABS[t] for t in forest_stand_ground.STAND_FOREST_TYPES} \
            == set(DECOR_FOREST_GENERATORS)

    def test_a_strip_at_a_time_gives_the_same(self, monkeypatch):
        found = grass_stand_grid(_fc(PINE), BOUNDS, N, N)
        whole = grass_stand_ground(_fc(PINE), BOUNDS, N, N)
        forest = np.zeros((N, N), dtype=bool)
        forest[:, 100:900] = True
        monkeypatch.setattr(forest_stand_ground, "_STRIP_ROWS", 7)
        pine, birch = forest.copy(), forest.copy()
        taken = take_grass_stands(found, forest, pine, birch)
        assert taken == (whole & forest).sum() > 0
        assert np.array_equal(pine, forest & ~whole) and np.array_equal(birch, pine)
        assert np.array_equal(grass_stand_ground(_fc(PINE), BOUNDS, N, N), whole)
        assert take_grass_stands(None, forest, pine) == 0

    def test_a_map_of_odd_size(self):
        # Not a multiple of the coarse grid: the last cells are covered.
        odd = grass_stand_ground(_fc(PINE), (BOUNDS[0], BOUNDS[1], BOUNDS[0] + 1001 * CELL,
                                             BOUNDS[1] + 999 * CELL), 1001, 999)
        assert odd.shape == (999, 1001) and odd.any()

    def test_no_projection_no_mosaic(self):
        degrees = (15.0, 58.0, 15.03, 58.02)
        ring = [[15.001, 58.001], [15.029, 58.001], [15.029, 58.019], [15.001, 58.019], [15.001, 58.001]]
        forest = {"type": "Feature", "properties": {"type": "forest"},
                  "geometry": {"type": "Polygon", "coordinates": [ring]}}
        assert grass_stand_ground(_fc(forest), degrees, N, N) is None

    def test_off_with_the_stands(self, monkeypatch):
        monkeypatch.setattr(forest_stand_ground, "FOREST_STANDS", False)
        assert grass_stand_ground(_fc(PINE), BOUNDS, N, N) is None

    def test_the_same_ground_on_another_map(self):
        # A map shifted 300 m east and 500 m north, of another size.
        ox, oy = ORIGIN[0] + 300.0, ORIGIN[1] + 500.0
        other = grass_stand_ground(_fc(PINE), (ox, oy, ox + 768 * CELL, oy + 768 * CELL), 768, 768)
        here = grass_stand_ground(_fc(PINE), BOUNDS, N, N)
        # Cell (r, c) of the other map is cell (r + N - 768 - 250, c + 150) here.
        shared = here[N - 768 - 250: N - 250, 150: 150 + 768]
        assert shared.shape == other.shape and other.any()
        # The coarse grid is laid from each map's own corner: 300 and 500 m
        # are no multiple of it by accident, so compare away from the edges.
        assert (shared == other).mean() > 0.985


def _masks(out: Path, forests: dict, stands: bool, monkeypatch) -> dict:
    monkeypatch.setattr(forest_stand_ground, "FOREST_STANDS", stands)
    generate_surface_masks(
        elevation=np.full((N, N), 100.0, dtype=np.float32),
        osm_data={"roads": _fc(), "forests": forests, "land_use": _fc(), "water": _fc(),
                  "buildings": _fc()},
        bounds=BOUNDS, cell_size_m=CELL, output_dir=out, country_code="SE",
        heightmap_dimensions=(N, N), centre_lat=59.05,
    )
    loaded = {}
    for name in ("grass", "pine_floor", "forest_floor", "meadow"):
        path = out / f"surface_{name}.png"
        loaded[name] = (np.asarray(Image.open(path), dtype=np.int32) if path.exists()
                        else np.zeros((N, N), dtype=np.int32))
    return loaded


class TestTheMasks:
    @pytest.fixture(scope="class")
    def maps(self, tmp_path_factory):
        with pytest.MonkeyPatch.context() as patch:
            now = _masks(tmp_path_factory.mktemp("stands"), _fc(PINE), True, patch)
            control = _masks(tmp_path_factory.mktemp("control"), _fc(PINE), False, patch)
        return now, control

    @pytest.fixture(scope="class")
    def where(self):
        """Cells well inside a grass stand, and well inside a floor stand."""
        from scipy import ndimage

        ground = grass_stand_ground(_fc(PINE), BOUNDS, N, N)
        forest = np.zeros((N, N), dtype=bool)
        r1, c0 = _cell(FOREST[0], FOREST[1])
        r0, c1 = _cell(FOREST[2], FOREST[3])
        forest[r0:r1 + 1, c0:c1 + 1] = True
        deep = ndimage.binary_erosion(forest, iterations=30)
        grass = ndimage.binary_erosion(ground, iterations=15) & deep
        floor = ndimage.binary_erosion(forest & ~ground, iterations=15) & deep
        assert grass.sum() > 2000 and floor.sum() > 20000, "control: both kinds of ground"
        return grass, floor

    def test_a_young_and_a_clear_felled_stand_stand_on_grass(self, maps, where):
        now, control = maps
        grass, _ = where
        assert (control["pine_floor"][grass] > 250).all(), "control: it was pine floor"
        assert (now["pine_floor"][grass] == 0).all()
        assert ((now["grass"] + now["meadow"])[grass] > 250).all()

    def test_the_grown_stands_keep_the_forest_floor(self, maps, where):
        now, control = maps
        _, floor = where
        assert (now["pine_floor"][floor] > 250).all()
        assert np.array_equal(now["pine_floor"][floor], control["pine_floor"][floor])

    def test_the_floor_goes_where_the_stands_are_and_nowhere_else(self, maps):
        now, control = maps
        ground = grass_stand_ground(_fc(PINE), BOUNDS, N, N)
        was = control["pine_floor"] > 127
        lost = was & (now["pine_floor"] <= 127)
        # This forest's own share of such stands (a few dozen stands: not the
        # mosaic's share to the per cent), plus the floor's soft edge towards them.
        share = (ground & was).sum() / was.sum()
        assert 0.08 < share < 0.30
        assert share <= lost.sum() / was.sum() < share + 0.08
        # Nowhere else: beyond the soft edge no cell's floor moves by more
        # than the rounding at the forest's own edge (the grass there is cut
        # into patches over all the open grass of the map, which is more now).
        from scipy import ndimage

        away = ndimage.distance_transform_edt(~ground) > 12
        assert was[away].sum() > 100_000, "control: most of the forest"
        assert np.abs(now["pine_floor"] - control["pine_floor"])[away].max() <= 2

    def test_every_cell_still_sums_to_full(self, maps):
        now, _ = maps
        total = now["grass"] + now["pine_floor"] + now["forest_floor"] + now["meadow"]
        assert (total[100:-100, 100:-100] >= 250).all()
