"""
A sea at exactly 0 m must come through the warp at 0 m.

``_fill_edge_nodata`` took every exact 0 for a cell past the DEM and gave it
the height of the nearest shore. Most national models and Copernicus write the
open sea as exactly 0 m, so the sea round Kihnu (EE) came out as 0.1-0.7 m
plateaus with straight edges, was not recognised as sea, and was painted grass.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

pytest.importorskip("rasterio")

CRS = "EPSG:3301"
X0, Y0, SIDE = 495000.0, 6438000.0, 1024.0
N = 513


class _Terrain:
    crs = CRS
    terrain_bounds_projected = (X0, Y0, X0 + SIDE, Y0 + SIDE)


def _island_dem(west_gap_m: float = 0.0):
    """A 1 m model: an island with a 0.6 m shore in a sea of exactly 0 m.
    ``west_gap_m``: how far inside the terrain's west edge the model starts."""
    from rasterio.transform import from_bounds

    pad = 20.0
    left = X0 + west_gap_m if west_gap_m else X0 - pad
    bounds = (left, Y0 - pad, X0 + SIDE + pad, Y0 + SIDE + pad)
    w, h = int(bounds[2] - bounds[0]), int(bounds[3] - bounds[1])
    x = bounds[0] + np.arange(w) + 0.5
    y = bounds[3] - np.arange(h) - 0.5
    r = np.hypot(x[None, :] - (X0 + SIDE / 2), y[:, None] - (Y0 + SIDE / 2))
    z = np.where(r < 200.0, 0.6 + (200.0 - r) * 0.05, 0.0).astype("float32")
    meta = {"crs": CRS, "bounds": bounds, "transform": from_bounds(*bounds, w, h)}
    return z, meta


def _radius():
    g = np.arange(N) * SIDE / (N - 1) - SIDE / 2
    return np.hypot(g[None, :], g[:, None])


def test_the_sea_stays_at_zero():
    from services.heightmap_generator import warp_dem_to_terrain

    dem, meta = _island_dem()
    assert (dem == 0).mean() > 0.5, "no sea in the fixture"
    out, _ = warp_dem_to_terrain(dem, meta, _Terrain(), (N, N))
    r = _radius()
    assert np.abs(out[r > 210.0]).max() == 0.0
    assert out[r < 190.0].min() > 0.6, "the island is gone"


def test_cells_past_the_model_still_get_the_nearest_height():
    from services.heightmap_generator import warp_dem_to_terrain

    dem, meta = _island_dem(west_gap_m=100.0)
    dem = dem + 50.0
    out, _ = warp_dem_to_terrain(dem, meta, _Terrain(), (N, N))
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, :48], 50.0, atol=1e-3)


def test_a_sea_past_the_model_is_sea():
    from services.heightmap_generator import warp_dem_to_terrain

    dem, meta = _island_dem(west_gap_m=100.0)
    out, _ = warp_dem_to_terrain(dem, meta, _Terrain(), (N, N))
    assert np.abs(out[:, :48]).max() == 0.0
