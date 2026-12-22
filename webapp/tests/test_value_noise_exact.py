"""``value_noise`` hashes the lattice once: same numbers, to the last bit.

The reference below is the cell-by-cell evaluation the function did before
(four hashes and three blends per cell, over whole-raster arrays).
"""

from __future__ import annotations

import numpy as np
import pytest

from services import grass_variety as gv


def _reference(xs, ys, wavelength_m, seed):
    seed_i = gv._seed_int(seed)
    gx, gy = xs / wavelength_m, ys / wavelength_m
    x0, y0 = np.floor(gx), np.floor(gy)
    tx, ty = gx - x0, gy - y0
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    X0, Y0 = np.meshgrid(x0, y0)
    TX, TY = np.meshgrid(tx, ty)
    v00 = gv._lattice_values(X0, Y0, seed_i)
    v10 = gv._lattice_values(X0 + 1, Y0, seed_i)
    v01 = gv._lattice_values(X0, Y0 + 1, seed_i)
    v11 = gv._lattice_values(X0 + 1, Y0 + 1, seed_i)
    top = v00 + (v10 - v00) * TX
    bottom = v01 + (v11 - v01) * TX
    return (top + (bottom - top) * TY).astype(np.float32)


CASES = [
    # (west, north, width, height, cell, wavelength): projected SWEREF-like
    # coordinates, the fallback from the raster's corner, a wavelength finer
    # than a cell, one far coarser than the raster, negative coordinates.
    (512345.0, 6591234.0, 700, 530, 2.0, 35.0),
    (512345.0, 6591234.0, 700, 530, 2.0, 14.0),
    (0.0, 1060.0, 300, 530, 2.0, 35.0),
    (398000.5, 6800000.25, 257, 129, 2.0, 1.5),
    (398000.5, 6800000.25, 257, 129, 2.0, 5000.0),
    (-9000.0, 4000.0, 400, 400, 1.0, 22.0),
    (-300.0, 150.0, 333, 211, 2.0, 35.0),
]


@pytest.mark.parametrize("west,north,width,height,cell,wavelength", CASES)
@pytest.mark.parametrize("seed", ["grass-patches-449", "grass-patches-449/detail", "x"])
def test_bit_identical_to_the_cell_by_cell_evaluation(west, north, width, height, cell, wavelength, seed):
    xs = west + (np.arange(width) + 0.5) * cell
    ys = north - (np.arange(height) + 0.5) * cell
    got = gv.value_noise(xs, ys, wavelength, seed)
    want = _reference(xs, ys, wavelength, seed)
    assert got.dtype == np.float32 and got.shape == (height, width)
    np.testing.assert_array_equal(got, want)


def test_the_strip_size_does_not_change_a_value(monkeypatch):
    xs = 512345.0 + (np.arange(900) + 0.5) * 2.0
    ys = 6591234.0 - (np.arange(700) + 0.5) * 2.0
    whole = gv.value_noise(xs, ys, 35.0, "s")
    for rows in (8, 13, 64, 700, 5000):
        monkeypatch.setattr(gv, "_strip_rows", lambda width, rows=rows: rows)
        np.testing.assert_array_equal(gv.value_noise(xs, ys, 35.0, "s"), whole)


def test_ascending_rows_work_too():
    """colour_map and the stream carving pass their own axes."""
    xs = np.linspace(-50.0, 900.0, 311)
    ys = np.linspace(-20.0, 640.0, 207)
    np.testing.assert_array_equal(gv.value_noise(xs, ys, 30.0, "k"), _reference(xs, ys, 30.0, "k"))


def test_a_strip_stays_under_the_file_backed_threshold():
    """A 32 km map is 16385 cells wide; no float64 temporary of a strip may
    reach the 16 MiB from which big_alloc keeps an array in a file."""
    from services import big_alloc

    for width in (2049, 4097, 8193, 16385):
        rows = gv._strip_rows(width)
        assert rows >= 8
        assert rows * width * 8 < big_alloc.THRESHOLD_BYTES
    assert gv._strip_rows(100) == gv._NOISE_STRIP_ROWS


def test_values_stay_in_range_and_vary():
    xs = (np.arange(500) + 0.5) * 2.0
    ys = 1000.0 - (np.arange(500) + 0.5) * 2.0
    noise = gv.value_noise(xs, ys, 35.0, "range")
    assert 0.0 <= float(noise.min()) and float(noise.max()) <= 1.0
    assert float(noise.std()) > 0.1


def test_empty_axes():
    assert gv.value_noise(np.zeros(0), np.arange(5.0), 10.0, "e").shape == (5, 0)
    assert gv.value_noise(np.arange(5.0), np.zeros(0), 10.0, "e").shape == (0, 5)
