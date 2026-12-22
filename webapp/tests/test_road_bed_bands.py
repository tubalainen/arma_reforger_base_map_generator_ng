"""The road bed draws each road class a band of rows at a time.

The band's cells are the whole image's (road_bed._draw), and the terrain
that comes out is the same whatever the band height.
"""

from __future__ import annotations

import numpy as np
import pytest

from services import road_bed as rb
from services.road_bed import build_road_bed
from tests.test_road_bed import (
    CELL, N, _collection, _hillside, _house, _north_south, _road, transformer,  # noqa: F401
)


def _random_lines(rng, shape, count):
    rows, cols = shape
    lines = []
    for _ in range(count):
        runs = []
        for _ in range(int(rng.integers(1, 4))):
            n = int(rng.integers(2, 9))
            # The first run starts on the raster, so there is always
            # something drawn; the others may start off it.
            start = (rng.uniform(0.2, 0.8, 2) * [cols, rows] if not lines and not runs
                     else rng.uniform(-40, [cols + 40, rows + 40], 2))
            pts = start + np.cumsum(rng.normal(0, 55, (n, 2)), axis=0)
            if rng.random() < 0.3:
                pts = np.rint(pts)                   # whole-number vertices too
            runs.append([(float(x), float(y)) for x, y in pts])
        lines.append(({"id": len(lines)}, runs))
    return lines


class TestBandDrawing:
    @pytest.mark.parametrize("seed", range(12))
    @pytest.mark.parametrize("width", [1, 2, 3, 5, 9, 15, 23])
    def test_a_band_holds_the_whole_images_cells(self, seed, width):
        rng = np.random.default_rng(seed * 100 + width)
        shape = (int(rng.integers(300, 700)), int(rng.integers(300, 800)))
        lines = _random_lines(rng, shape, int(rng.integers(1, 7)))
        whole = rb._draw(shape, lines, lambda f: width)
        assert whole.any()
        drawing = rb._BandDrawing(shape[1], lines, width)
        step = int(rng.choice([37, 64, 128, 1000]))
        narrower = 0
        for top in range(0, shape[0], step):
            bottom = min(top + step, shape[0])
            band = drawing.window(top, bottom)
            if band is None:
                assert not whole[top:bottom].any()
                continue
            cells, left = band
            assert cells.dtype == bool and cells.shape[0] == bottom - top
            assert 0 <= left and left + cells.shape[1] <= shape[1]
            narrower += cells.shape[1] < shape[1]
            # The window's cells where they are, and nothing outside it.
            full = np.zeros((bottom - top, shape[1]), dtype=bool)
            full[:, left:left + cells.shape[1]] = cells
            np.testing.assert_array_equal(full, whole[top:bottom])
        if step < 200 and len(lines) <= 2:
            assert narrower, "a band of a few lines is cut to their columns"

    def test_rows_far_from_every_line_cost_no_image(self):
        lines = [({"id": 0}, [[(10.0, 20.0), (300.0, 30.0)]])]
        drawing = rb._BandDrawing(400, lines, 7)
        assert drawing.window(0, 64) is not None
        assert drawing.window(64, 128) is None
        assert drawing.window(500, 564) is None

    def test_a_line_just_above_a_band_still_reaches_into_it(self):
        """A 9-cell-wide line on row 63 colours rows 64-67 too."""
        lines = [({"id": 0}, [[(10.0, 63.0), (300.0, 63.0)]])]
        whole = rb._draw((200, 400), lines, lambda f: 9)
        cells, left = rb._BandDrawing(400, lines, 9).window(64, 128)
        assert cells.any() and left == 0 and cells.shape[1] < 400
        np.testing.assert_array_equal(cells, whole[64:128, :cells.shape[1]])
        assert not whole[64:128, cells.shape[1]:].any()

    def test_only_the_columns_the_lines_reach(self):
        """Two short roads far apart in a wide band: the window spans them
        and holds the whole image's cells there."""
        lines = [
            ({"id": 0}, [[(3000.0, 10.0), (3040.0, 50.0)]]),
            ({"id": 1}, [[(3300.5, 5.2), (3310.7, 60.9), (3290.1, 90.0)]]),
        ]
        whole = rb._draw((128, 8193), lines, lambda f: 15)
        assert whole.any()
        cells, left = rb._BandDrawing(8193, lines, 15).window(0, 128)
        assert 2900 < left < 3000 and cells.shape[1] < 500
        np.testing.assert_array_equal(cells, whole[:, left:left + cells.shape[1]])
        assert not whole[:, :left].any() and not whole[:, left + cells.shape[1]:].any()

    def test_a_line_off_the_raster_s_side_reaches_no_column(self):
        lines = [({"id": 0}, [[(-500.0, 10.0), (-300.0, 40.0)]])]
        assert not rb._draw((64, 200), lines, lambda f: 9).any()
        assert rb._BandDrawing(200, lines, 9).window(0, 64) is None

    def test_no_lines_no_cells(self):
        assert rb._BandDrawing(100, [], 5).window(0, 50) is None


class TestCells:
    """``_cells`` is ``np.nonzero`` of a boolean raster: the same rows and
    columns, in the same order, of the same type."""

    @pytest.mark.parametrize("share", [0.0, 0.001, 0.05, 0.6, 1.0])
    def test_the_same_cells_as_nonzero(self, share):
        rng = np.random.default_rng(int(share * 1000))
        mask = rng.random((157, 263)) < share
        assert mask.any() == (share > 0.0)
        rr, cc = rb._cells(mask)
        want_r, want_c = np.nonzero(mask)
        assert rr.dtype == want_r.dtype and cc.dtype == want_c.dtype
        np.testing.assert_array_equal(rr, want_r)
        np.testing.assert_array_equal(cc, want_c)

    def test_a_band_cut_from_a_raster(self):
        rng = np.random.default_rng(5)
        mask = rng.random((90, 70)) < 0.1
        for view in (mask[20:50], mask[:, 10:40], mask[::2]):
            rr, cc = rb._cells(view)
            want_r, want_c = np.nonzero(view)
            assert len(want_r) > 10
            np.testing.assert_array_equal(rr, want_r)
            np.testing.assert_array_equal(cc, want_c)
        rr += 5                                    # the callers move the rows in place
        assert rr.flags.writeable


class TestBandRows:
    def test_a_band_stays_under_the_file_backed_threshold(self):
        from services import big_alloc

        for cols in (2049, 4097, 8193, 16385):
            rows = rb._band_rows(cols)
            assert 64 <= rows <= rb._BAND_ROWS
            assert rows * cols < big_alloc.THRESHOLD_BYTES
        assert rb._band_rows(4097) == rb._BAND_ROWS


class TestTheBedDoesNotDependOnTheBands:
    def _scene(self, transformer):
        roads = _collection(
            _north_south(transformer, x=500.0, highway="residential", width=8.0),
            _north_south(transformer, x=300.0, highway="track", surface="gravel", width=4.0),
            _road(transformer, [(120.0 + 9.0 * i, 180.0 + 7.0 * i) for i in range(80)],
                  highway="primary", width=11.0),
            _road(transformer, [(100.0 + 10.0 * i, 620.0) for i in range(82)],
                  highway="service", width=5.0),
        )
        house = _house(transformer, 512.0, 500.0)
        from services.building_pads import building_ground_masks

        masks = building_ground_masks([house], transformer, (N, N), CELL)
        return roads, masks

    def _lay(self, transformer, roads, masks):
        return build_road_bed(_hillside(), roads, transformer, CELL, building_masks=masks)

    def test_any_band_height_gives_the_same_terrain(self, transformer, monkeypatch):
        roads, masks = self._scene(transformer)
        base, base_stats = self._lay(transformer, roads, masks)
        assert base_stats["flat"].sum() > 5000                     # populated control
        for rows in (64, 100, 513, 4096):
            monkeypatch.setattr(rb, "_band_rows", lambda cols, rows=rows: rows)
            again, stats = self._lay(transformer, roads, masks)
            np.testing.assert_array_equal(again, base)
            np.testing.assert_array_equal(stats["flat"], base_stats["flat"])
            np.testing.assert_array_equal(stats["street_flat"], base_stats["street_flat"])

    def test_the_terrain_is_the_whole_image_drawings(self, transformer, monkeypatch):
        """Each band cut from one whole-map image, as the bed was laid before."""
        roads, masks = self._scene(transformer)
        banded, banded_stats = self._lay(transformer, roads, masks)

        drawn = []

        class Whole:
            def __init__(self, cols, lines, width):
                self.image = rb._draw((N, cols), lines, lambda f: width)
                drawn.append(int(self.image.sum()))

            def window(self, top, bottom):
                return self.image[top:bottom].copy(), 0

        monkeypatch.setattr(rb, "_BandDrawing", Whole)
        whole, whole_stats = self._lay(transformer, roads, masks)
        assert len(drawn) >= 3 and min(drawn) > 0, "one drawing per road class"
        np.testing.assert_array_equal(banded, whole)
        np.testing.assert_array_equal(banded_stats["flat"], whole_stats["flat"])


class TestTheFadeMasksInTiles:
    """The ditch allowance and the bed's fade at water, worked out tile by
    tile, are the whole-map morphology's."""

    @staticmethod
    def _mask(seed, shape=(260, 310)):
        from scipy import ndimage

        rng = np.random.default_rng(seed)
        mask = ndimage.gaussian_filter(rng.random(shape), 5) > 0.53
        mask[:3, :40] = True
        return mask

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("cell", [2.0, 1.0])
    def test_the_ditch_allowance(self, seed, cell, monkeypatch):
        import math

        from scipy import ndimage

        from config.roads import ROAD_DITCH_FADE_M
        from services.utils import tiles

        mask = self._mask(seed)
        grown = mask.copy()
        want = np.where(grown, np.float32(0.0), np.float32(1.0))
        steps = max(1, math.ceil(ROAD_DITCH_FADE_M / cell))
        for step in range(1, steps):
            wider = ndimage.binary_dilation(grown)
            want[wider & ~grown] = step / float(steps)
            grown = wider
        monkeypatch.setattr(tiles, "EDT_TILE", 48)
        got = rb._ditch_allowance(mask, mask.shape, cell)
        assert got.dtype == np.float32 and len(np.unique(want)) >= min(steps, 2) + 1
        np.testing.assert_array_equal(got, want)
        assert rb._ditch_allowance(np.zeros_like(mask), mask.shape, cell) is None

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("cell", [2.0, 1.0])
    def test_the_fade_at_water(self, seed, cell, monkeypatch):
        import math

        from scipy import ndimage

        from config.roads import ROAD_BED_WATER_FEATHER_M
        from services.utils import tiles

        mask = self._mask(seed + 10)
        feather_px = max(1, math.ceil(ROAD_BED_WATER_FEATHER_M / cell))
        grown = ndimage.binary_dilation(mask, iterations=feather_px)
        want = np.where(grown, np.float32(0.0), np.float32(1.0))
        for step in (1, 2):
            wider = ndimage.binary_dilation(grown)
            want[wider & ~grown] = step / 3.0
            grown = wider
        monkeypatch.setattr(tiles, "EDT_TILE", 48)
        got = rb._keep_off(mask.astype(np.uint8), cell)
        assert got.dtype == np.float32 and len(np.unique(want)) == 4
        np.testing.assert_array_equal(got, want)
        assert rb._keep_off(np.zeros_like(mask), cell) is None


class TestTheAbutmentsOpenedBlockByBlock:
    """``_open_abutments`` grows the held stations in windows of their own.
    The raster that comes out is the one of growing the whole map."""

    @staticmethod
    def _whole_map(lay, protect_mask, pieces, shape, size, cell_size_m):
        """``_open_abutments`` as it was."""
        import math

        from scipy import ndimage

        from config.roads import ROAD_BED_MARGIN_M, ROAD_BED_SHOULDER_M

        if lay is None:
            return lay
        held = [p for p in pieces if p.abutment is not None and p.abutment.any()]
        if not held:
            return lay
        rows, cols = shape
        width_m, depth_m = size
        seeds = {}
        for piece in held:
            reach = piece.width / 2.0 + ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M
            r_px = int(math.ceil(reach / cell_size_m))
            col = np.rint(piece.x[piece.abutment] / width_m * (cols - 1)).astype(np.intp)
            row = np.rint((rows - 1) - piece.z[piece.abutment] / depth_m * (rows - 1)).astype(np.intp)
            ok = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
            seed = seeds.setdefault(r_px, np.zeros(shape, dtype=bool))
            seed[row[ok], col[ok]] = True
        mark = np.zeros(shape, dtype=bool)
        for r_px, seed in seeds.items():
            mark |= ndimage.binary_dilation(seed, iterations=r_px) if r_px else seed
        if protect_mask is not None:
            mark &= ~protect_mask.astype(bool)
        opened = lay.copy()
        opened[mark] = 1.0
        return opened

    @staticmethod
    def _pieces(rng, size, count):
        from types import SimpleNamespace

        pieces = []
        for k in range(count):
            n = int(rng.integers(5, 60))
            # Some start off the terrain, some run along its edge.
            start = rng.uniform(-20.0, [size[0] + 20.0, size[1] + 20.0], 2)
            if k % 5 == 0:
                start[k % 2] = (0.0, size[k % 2])[k % 3 == 0]
            heading = rng.uniform(0.0, 2.0 * np.pi)
            along = np.arange(n) * 1.0
            x, z = start[0] + np.cos(heading) * along, start[1] + np.sin(heading) * along
            abutment = np.zeros(n, dtype=bool)
            if k % 4 != 3:
                abutment[:int(rng.integers(1, 9))] = True
            elif k % 8 == 3:
                abutment = None
            pieces.append(SimpleNamespace(
                x=x, z=z, width=float(rng.choice([2.0, 4.0, 6.5, 11.0, 30.0])), abutment=abutment,
            ))
        return pieces

    @pytest.mark.parametrize("seed", range(6))
    @pytest.mark.parametrize("cell", [2.0, 1.0])
    def test_the_whole_maps_raster(self, seed, cell, monkeypatch):
        rng = np.random.default_rng(seed)
        shape = (int(rng.integers(300, 420)), int(rng.integers(300, 420)))
        size = ((shape[1] - 1) * cell, (shape[0] - 1) * cell)
        pieces = self._pieces(rng, size, 40)
        lay = rng.choice(np.array([0.0, 1 / 3, 2 / 3, 1.0], dtype=np.float32), size=shape, p=[0.6, 0.1, 0.1, 0.2])
        water = (rng.random(shape) < 0.3).astype(np.uint8)
        monkeypatch.setattr(rb, "_ABUTMENT_BLOCK", int(rng.choice([8, 32, 128])))
        for protect in (water, None):
            want = self._whole_map(lay, protect, pieces, shape, size, cell)
            got = rb._open_abutments(lay, protect, pieces, shape, size, cell)
            opened = want != lay
            assert opened.sum() > 500                                          # presence
            assert opened[0].any() or opened[-1].any() or opened[:, 0].any() or opened[:, -1].any()
            if protect is not None:
                assert (want[water > 0] == lay[water > 0]).all() and (lay[water > 0] < 1.0).any()
            assert got.dtype == want.dtype and got is not lay
            np.testing.assert_array_equal(got, want)

    def test_no_held_station_no_new_raster(self):
        from types import SimpleNamespace

        lay = np.zeros((10, 10), dtype=np.float32)
        free = SimpleNamespace(x=np.arange(3.0), z=np.arange(3.0), width=4.0, abutment=np.zeros(3, dtype=bool))
        assert rb._open_abutments(lay, None, [free], lay.shape, (18.0, 18.0), 2.0) is lay
        assert rb._open_abutments(None, None, [free], lay.shape, (18.0, 18.0), 2.0) is None
