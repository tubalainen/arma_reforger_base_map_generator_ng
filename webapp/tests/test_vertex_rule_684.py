"""#684: one coordinate rule for every raster, the vertex rule.

The heightmap's ``cols`` vertices span the terrain's ``cols - 1`` cells:
column ``c`` is the ground at ``west + c * width / (cols - 1)``, as Enfusion
reads it and as every spline is laid (``CoordinateTransformer``,
``road_bed``). Each raster path is fed a marker at a known place near the
map's far edges, where the old pixel-centre rule was half a cell off, and
read back by that rule. The surface masks are a face grid (one pixel per
face, ``N - 1`` a side), where the old rule is the right one: unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from services.utils.rasterize import (
    rasterize_features_to_mask,
    rasterize_lines_coverage,
    rasterize_lines_per_feature_width,
    vertex_px,
)

N = 101           # vertices per side
CELL = 2.0
W = (N - 1) * CELL  # 200 m
BOUNDS = (1000.0, 5000.0, 1000.0 + W, 5000.0 + W)   # west, south, east, north


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _line(coords, **props):
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": coords}}


def _col(x):
    return (x - BOUNDS[0]) / CELL


def _row(y):
    return (BOUNDS[3] - y) / CELL


def test_vertex_px_maps_the_corners_onto_the_corner_vertices():
    west, south, east, north = BOUNDS
    assert vertex_px(west, north, west, north, W, W, N, N) == (0.0, 0.0)
    assert vertex_px(east, south, west, north, W, W, N, N) == (N - 1.0, N - 1.0)
    assert vertex_px(west + 37 * CELL, north - 5 * CELL, west, north, W, W, N, N) == (37.0, 5.0)


def test_a_polygon_marker_lands_on_its_vertices_at_the_far_edge():
    """A 2-cell square near the south-east corner, its corners 0.4 cell past
    a vertex, covers the vertices nearest its corners and those between (the
    old rule floored it onto the next column and row)."""
    west, south, east, north = BOUNDS
    x0, x1 = east - 5.6 * CELL, east - 3.6 * CELL
    y0, y1 = south + 4.4 * CELL, south + 6.4 * CELL
    sq = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
        [x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}
    mask = rasterize_features_to_mask(_fc(sq), N, N, BOUNDS, vertices=True)
    rr, cc = np.nonzero(mask)
    assert set(cc.tolist()) == {94, 95, 96}
    assert set(rr.tolist()) == {94, 95, 96}


@pytest.mark.parametrize("x_off_cells", [3, 50, 97])
def test_a_one_pixel_line_lies_on_its_column(x_off_cells):
    """A north-south line on vertex column k is drawn in column k anywhere
    across the map (the clipped lines were up to a whole cell off)."""
    west, south, east, north = BOUNDS
    x = west + x_off_cells * CELL
    feat = _line([[x, south + 10.0], [x, north - 10.0]])
    for mask in (
        rasterize_features_to_mask(_fc(feat), N, N, BOUNDS, vertices=True),
        rasterize_lines_per_feature_width(_fc(feat), N, N, BOUNDS, lambda f: 0, vertices=True),
    ):
        cols = set(np.nonzero(mask)[1].tolist())
        assert cols == {x_off_cells}


def test_coverage_is_full_on_the_line_and_symmetric_about_it():
    """``rasterize_lines_coverage`` measures from each vertex: the vertex on
    the line gets full weight and its two neighbours the same weight."""
    west, south, east, north = BOUNDS
    k = 96
    x = west + k * CELL
    feat = _line([[x, south + 10.0], [x, north - 10.0]])
    out = rasterize_lines_coverage(_fc(feat), N, N, BOUNDS, lambda f: 1.0, vertices=True)
    row = out[N // 2]
    assert row[k] == pytest.approx(1.0)
    assert row[k - 1] == pytest.approx(row[k + 1])
    assert row[k - 2] == pytest.approx(row[k + 2])


def test_the_carve_cuts_its_line_on_the_vertices():
    """``carve_flowing_water`` maps a line by the vertex rule: its samples
    lie on the line's own column (they were ``- 0.5`` off it)."""
    from services.heightmap_generator import carve_flowing_water

    west, south, east, north = BOUNDS
    k = 95
    x = west + k * CELL
    terrain = np.full((N, N), 50.0) + np.linspace(0.0, 5.0, N)[::-1][:, None]
    feat = _line([[x, north - 4.0], [x, south + 4.0]], water_type="stream")
    profiles: list = []
    carved, _ = carve_flowing_water(terrain, _fc(feat), BOUNDS, CELL, profiles_out=profiles)
    (prof,) = profiles
    assert np.allclose(prof["px"][:, 0], k)
    deepest = np.argmin(carved[N // 2])
    assert deepest == k


class _Transformer:
    def __init__(self, bounds, crs):
        self.terrain_bounds_projected = bounds
        self.crs = crs


def test_the_warp_puts_vertex_c_at_c_cells():
    """A DEM that is a plane ``z = x - west + 2 * (y - south)`` reads back
    that plane at every vertex ``(west + c * cell, north - r * cell)``: the
    old warp spread the pixels over the rectangle, half a cell off at every
    edge."""
    from rasterio.transform import from_bounds

    from services.heightmap_generator import warp_dem_to_terrain

    west, south, east, north = BOUNDS
    pad = 40.0
    src_n = 241   # 1 m pixels over the padded box
    sw, ss, se, sn = west - pad, south - pad, east + pad, north + pad
    px = (se - sw) / src_n
    xs = sw + (np.arange(src_n) + 0.5) * px
    ys = sn - (np.arange(src_n) + 0.5) * px
    dem = (xs[None, :] - west) + 2.0 * (ys[:, None] - south)
    meta = {"crs": "EPSG:3006", "bounds": (sw, ss, se, sn),
            "transform": from_bounds(sw, ss, se, sn, src_n, src_n)}
    out, meta2 = warp_dem_to_terrain(dem, meta, _Transformer(BOUNDS, "EPSG:3006"), (N, N))
    c = np.arange(N)
    want = (c[None, :] * CELL) + 2.0 * (W - c[:, None] * CELL)
    assert meta2["bounds"] == BOUNDS
    inner = slice(2, N - 2)
    assert np.abs(out[inner, inner] - want[inner, inner]).max() < 0.15
    # The corners too: the far one was a cell's half off on both axes (1.5 m here).
    assert out[N - 1, N - 1] == pytest.approx(want[N - 1, N - 1], abs=0.15)
    assert out[0, 0] == pytest.approx(want[0, 0], abs=0.15)


def test_a_face_grid_is_drawn_as_before():
    """The default is the surface masks' face grid: face ``c`` covers
    ``[c, c + 1)`` cells, so a square on faces 95..96 fills those faces."""
    west, south, east, north = BOUNDS
    faces = N - 1
    x0, x1 = west + 95.2 * CELL, west + 96.8 * CELL
    y0, y1 = north - 96.8 * CELL, north - 95.2 * CELL
    sq = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
        [x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}
    mask = rasterize_features_to_mask(_fc(sq), faces, faces, BOUNDS)
    rr, cc = np.nonzero(mask)
    assert set(cc.tolist()) == {95, 96} and set(rr.tolist()) == {95, 96}
