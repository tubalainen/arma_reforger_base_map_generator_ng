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
        seen_none = 0
        for top in range(0, shape[0], step):
            bottom = min(top + step, shape[0])
            band = drawing.rows(top, bottom)
            if band is None:
                seen_none += 1
                assert not whole[top:bottom].any()
            else:
                assert band.dtype == bool and band.shape == (bottom - top, shape[1])
                np.testing.assert_array_equal(band, whole[top:bottom])

    def test_rows_far_from_every_line_cost_no_image(self):
        lines = [({"id": 0}, [[(10.0, 20.0), (300.0, 30.0)]])]
        drawing = rb._BandDrawing(400, lines, 7)
        assert drawing.rows(0, 64) is not None
        assert drawing.rows(64, 128) is None
        assert drawing.rows(500, 564) is None

    def test_a_line_just_above_a_band_still_reaches_into_it(self):
        """A 9-cell-wide line on row 63 colours rows 64-67 too."""
        lines = [({"id": 0}, [[(10.0, 63.0), (300.0, 63.0)]])]
        whole = rb._draw((200, 400), lines, lambda f: 9)
        band = rb._BandDrawing(400, lines, 9).rows(64, 128)
        assert band is not None and band.any()
        np.testing.assert_array_equal(band, whole[64:128])

    def test_no_lines_no_cells(self):
        assert rb._BandDrawing(100, [], 5).rows(0, 50) is None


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

            def rows(self, top, bottom):
                return self.image[top:bottom].copy()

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
