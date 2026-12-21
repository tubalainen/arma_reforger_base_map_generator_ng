"""
The heightmap margin must carry real DEM data, not a nearest-fill of the DEM's
edge (#274).

The terrain grid rounds up to a whole tile, so the terrain rectangle is larger
than the drawn area: a centred margin of up to ~127 m per side, plus the
sheared corners of a lat/lon box once projected. The DEM used to be fetched
over the drawn bbox only, so the warp had no source data in the margin and
``_fill_edge_nodata`` copied the DEM's last row and column outwards. That left
smeared strips 120-150 m wide along the borders of every map, which the
terrain normal map then renders as hard parallel ridges.

The fix fetches over ``wgs84_envelope_of_terrain()``. These tests check
**presence first**: that the margin exists on the reference map, and that its
cells hold the DEM's real values. A test that only checked for "no zeros"
passes on the old code too, so the last test runs the old fetch box as a
control and requires it to fail the same check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

pytest.importorskip("pyproj")
pytest.importorskip("rasterio")

import numpy as np  # noqa: E402

# The Hammarö selection used by the #203 geometry tests.
BBOX = {
    "west": 13.490100958192622, "south": 59.250892869538426,
    "east": 13.589137933408944, "north": 59.30838478473785,
}
CRS = "EPSG:3006"


def _sized_transformer():
    from config.terrain import DEFAULT_GRID_CELL_SIZE
    from services.coordinate_transformer import CoordinateTransformer
    from services.map_generator import derive_terrain_grid_projected

    t = CoordinateTransformer(bbox=BBOX, crs=CRS)
    fx, fz = derive_terrain_grid_projected(t, DEFAULT_GRID_CELL_SIZE)
    t.set_terrain_size((fx * DEFAULT_GRID_CELL_SIZE, fz * DEFAULT_GRID_CELL_SIZE))
    return t, fx, fz


def _corners(bounds):
    x0, y0, x1, y1 = bounds
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _inside(env, lon, lat, eps=1e-9):
    w, s, e, n = env
    return w - eps <= lon <= e + eps and s - eps <= lat <= n + eps


class TestTerrainEnvelope:
    def test_the_reference_map_has_a_margin(self):
        """Presence first: without a margin the rest of this file proves nothing."""
        t, _, _ = _sized_transformer()
        x0, y0, x1, y1 = t.terrain_bounds_projected
        mx = ((x1 - x0) - t.projected_width) / 2
        mz = ((y1 - y0) - t.projected_depth) / 2
        assert mx > 10 and mz > 10, f"margin only {mx:.1f} / {mz:.1f} m"

    def test_the_envelope_contains_the_whole_terrain_rectangle(self):
        from pyproj import Transformer

        t, _, _ = _sized_transformer()
        env = t.wgs84_envelope_of_terrain()
        to_wgs84 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
        for px, py in _corners(t.terrain_bounds_projected):
            lon, lat = to_wgs84.transform(px, py)
            assert _inside(env, lon, lat), f"terrain corner {lon}, {lat} outside {env}"

    def test_the_drawn_extent_envelope_does_not(self):
        """The helper the fetches used before #274 misses the margin corners."""
        from pyproj import Transformer

        t, _, _ = _sized_transformer()
        old = t.wgs84_envelope_of_projected_extent()
        to_wgs84 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
        outside = [
            (px, py) for px, py in _corners(t.terrain_bounds_projected)
            if not _inside(old, *to_wgs84.transform(px, py))
        ]
        assert outside, "the old envelope already covered the margin"

    def test_the_envelope_contains_the_drawn_bbox(self):
        t, _, _ = _sized_transformer()
        w, s, e, n = t.wgs84_envelope_of_terrain()
        assert w <= BBOX["west"] and s <= BBOX["south"]
        assert e >= BBOX["east"] and n >= BBOX["north"]

    def test_padding_grows_the_envelope_by_about_that_much(self):
        t, _, _ = _sized_transformer()
        w0, s0, e0, n0 = t.wgs84_envelope_of_terrain()
        w1, s1, e1, n1 = t.wgs84_envelope_of_terrain(pad_m=100.0)
        dlat_m = (n1 - n0) * 110_540
        assert 90 < dlat_m < 110, f"100 m pad grew the north edge by {dlat_m:.1f} m"
        assert w1 < w0 and s1 < s0 and e1 > e0

    def test_equirectangular_envelope_contains_the_terrain(self):
        from services.coordinate_transformer import CoordinateTransformer

        t = CoordinateTransformer(bbox=BBOX, crs="EPSG:4326")
        assert not t._use_pyproj
        t.set_terrain_size((t.projected_width + 256, t.projected_depth + 256))
        w, s, e, n = t.wgs84_envelope_of_terrain()
        for lx, lz in ((0, 0), (t.terrain_size_m[0], t.terrain_size_m[1])):
            lon, lat = t.local_to_wgs84(lx, lz)
            assert _inside((w, s, e, n), lon, lat, eps=1e-7)
        assert w < BBOX["west"] and n > BBOX["north"]


def _plane(lon, lat):
    """A tilted plane in lon/lat: no two margin cells share a height, so a
    nearest-fill copy of the edge cannot pass for it."""
    return 100.0 + 4000.0 * (lon - BBOX["west"]) + 8000.0 * (lat - BBOX["south"])


def _warp_plane(fetch_env):
    from pyproj import Transformer
    from rasterio.transform import from_bounds

    from services.heightmap_generator import warp_dem_to_terrain

    t, fx, fz = _sized_transformer()
    w, s, e, n = fetch_env
    W = H = 900
    lons = w + (np.arange(W) + 0.5) * (e - w) / W
    lats = n - (np.arange(H) + 0.5) * (n - s) / H
    LON, LAT = np.meshgrid(lons, lats)
    dem = _plane(LON, LAT).astype("float32")
    meta = {"crs": "EPSG:4326", "bounds": (w, s, e, n),
            "transform": from_bounds(w, s, e, n, W, H)}
    out, _ = warp_dem_to_terrain(dem, meta, t, (fx + 1, fz + 1))

    # Expected height at every vertex (#684: vertex c is c cells from the
    # terrain's edge), and which lie outside the drawn bbox (the cells that
    # used to have no DEM).
    x0, y0, x1, y1 = t.terrain_bounds_projected
    sx, sz = out.shape[1], out.shape[0]
    xs = x0 + np.arange(sx) * (x1 - x0) / (sx - 1)
    ys = y1 - np.arange(sz) * (y1 - y0) / (sz - 1)
    PX, PY = np.meshgrid(xs, ys)
    lon, lat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(PX, PY)
    margin = ((lon < BBOX["west"]) | (lon > BBOX["east"])
              | (lat < BBOX["south"]) | (lat > BBOX["north"]))
    return out, _plane(lon, lat), margin


class TestTheMarginHoldsRealHeights:
    def test_margin_cells_match_the_dem(self):
        from config.elevation import ELEVATION_FETCH_PAD_M

        t, _, _ = _sized_transformer()
        out, want, margin = _warp_plane(
            t.wgs84_envelope_of_terrain(pad_m=ELEVATION_FETCH_PAD_M)
        )
        assert margin.mean() > 0.01, "no margin cells to check"
        err = np.abs(out - want)
        assert err[margin].max() < 0.1, f"margin off by up to {err[margin].max():.2f} m"
        assert err[~margin].max() < 0.1, f"interior off by up to {err[~margin].max():.2f} m"

    def test_control_the_old_fetch_box_fails_the_same_check(self):
        """Mutation check: fetching over the drawn bbox (the pre-#274 code)
        must fail, or the test above has no teeth."""
        old = (BBOX["west"], BBOX["south"], BBOX["east"], BBOX["north"])
        out, want, margin = _warp_plane(old)
        err = np.abs(out - want)
        assert err[margin].max() > 2.0, (
            f"the old fetch box was only {err[margin].max():.2f} m off in the margin"
        )
