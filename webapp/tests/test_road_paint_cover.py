"""#464: road paint by exact cover, its 50 % edge straight at ROAD_PAINT_MARGIN_M
outside the built edge, at any angle."""
import math

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from services.road_bed import half_width_px
from services.surface_mask_generator import ROAD_PAINT_MARGIN_M, road_paint_mask
from services.utils.rasterize import (
    rasterize_lines_coverage, rasterize_lines_per_feature_width,
)

N = 400
CELL = 2.0
SIZE = N * CELL
BBOX = (0.0, 0.0, SIZE, SIZE)   # lng/lat in metres: a linear map like the real one


def _road(deg, segments=40):
    a = math.radians(deg)
    c = np.array([SIZE / 2, SIZE / 2])
    d = np.array([math.cos(a), math.sin(a)])
    pts = c[None] + np.linspace(-300, 300, segments + 1)[:, None] * d[None]
    return pts, {"type": "Feature", "properties": {},
                 "geometry": {"type": "LineString", "coordinates": pts.tolist()}}


def _edges(weights, pts):
    """The >= 50 % extent across the road every metre, sampled like the
    importer (bilinear on cell centres), 0.1 m apart."""
    a = pts[3]
    b = pts[-4]
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    s = np.arange(0, np.linalg.norm(b - a), 1.0)
    t = np.arange(-10, 10.05, 0.1)
    P = a[None, None] + s[:, None, None] * u + t[None, :, None] * n
    rr = (SIZE - P[..., 1]) / CELL - 0.5
    cc = P[..., 0] / CELL - 0.5
    w = map_coordinates(weights.astype(float), [rr.ravel(), cc.ravel()], order=1).reshape(rr.shape)
    hi = w >= 0.5
    left = t[hi.argmax(1)]
    right = t[len(t) - 1 - hi[:, ::-1].argmax(1)]
    return left, right, w


def _cover(feature, width_m):
    return rasterize_lines_coverage(
        {"features": [feature]}, N, N, BBOX, lambda f: width_m / 2 / CELL,
        margin_px=ROAD_PAINT_MARGIN_M / CELL,
    )


@pytest.mark.parametrize("deg", [0, 17, 31, 45])
@pytest.mark.parametrize("width_m", [4.0, 6.0, 9.0])
def test_the_painted_width_is_the_built_width_and_margin_at_any_angle(deg, width_m):
    pts, road = _road(deg)
    left, right, w = _edges(_cover(road, width_m), pts)
    want = width_m + 2 * ROAD_PAINT_MARGIN_M
    assert np.abs((right - left) - want).max() <= 0.5
    # Straight: each edge within 0.2 m of its mean line (the cell grid moves
    # the bilinear 50 % point by up to ~0.3 m, the same all along the road).
    for e in (left, right):
        assert np.abs(e - e.mean()).max() <= 0.2
    t = np.arange(-10, 10.05, 0.1)
    # Full weight on the road but its outer 2 m (a cell of ramp, sampled
    # bilinearly): no crack across it...
    assert w[:, np.abs(t) <= max(0.0, width_m / 2 - 2.0) + 0.051].min() >= 0.97
    # ...and most of it at the mesh edge, as the line paint had there.
    assert w[:, np.abs(np.abs(t) - width_m / 2) < 0.05].min() >= 0.6


def test_the_line_paint_width_depended_on_the_angle():
    """The control: the line paint's width for one 6 m road moves by more
    than a metre with its angle; the cover paint's by under 0.6 m."""
    def spread(paint):
        widths = []
        for deg in (0, 17, 31, 45):
            pts, road = _road(deg)
            left, right, _ = _edges(paint(road), pts)
            widths.append(np.median(right - left))
        return max(widths) - min(widths)

    def line(road):
        return road_paint_mask(rasterize_lines_per_feature_width(
            {"features": [road]}, N, N, BBOX, lambda f: half_width_px(6.0, CELL)))

    assert spread(line) > 1.0
    assert spread(lambda road: _cover(road, 6.0)) < 0.6


def test_overlapping_roads_take_the_strongest():
    _, a = _road(0)
    _, b = _road(90)
    both = rasterize_lines_coverage({"features": [a, b]}, N, N, BBOX, lambda f: 1.5)
    assert both.max() == 1.0 and both[N // 2, N // 2] == 1.0
    assert both[N // 2, 60] == 1.0 and both[60, N // 2] == 1.0


def test_nothing_drawn_for_no_roads():
    assert not rasterize_lines_coverage({"features": []}, 10, 10, BBOX, lambda f: 2).any()


@pytest.mark.parametrize("highway,tags,surface", [
    ("primary", {}, "asphalt"), ("track", {"surface": "gravel"}, "gravel"),
    ("track", {"surface": "dirt"}, "dirt"),
])
def test_the_mask_generator_paints_roads_by_cover(tmp_path, highway, tags, surface):
    """Wired in (#464): a diagonal road's mask ramps over many weights at its
    edge, where the line paint had only full, half and nothing."""
    from tests.test_surface_mask_generator import _empty_collection, _run_and_load

    road = {"type": "Feature", "properties": {"highway": highway, **tags},
            "geometry": {"type": "LineString",
                         "coordinates": [[15.0005, 58.0005], [15.0045, 58.0025]]}}
    osm = {"roads": {"type": "FeatureCollection", "features": [road]},
           "water": _empty_collection(), "forests": _empty_collection(),
           "buildings": _empty_collection(), "land_use": _empty_collection()}
    mask = _run_and_load(osm, tmp_path, surface)
    assert int((mask == 255).sum()) > 100
    edge = mask[(mask > 0) & (mask < 255)]
    assert len(np.unique(edge)) > 10
