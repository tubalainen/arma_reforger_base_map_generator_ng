"""#477: no grass between the two one-way ways of a dual carriageway.

Rv 61 at Karlstad is a 2+1 road drawn in OSM as two one-way ways, built 8 m
and 5 m wide with centre lines ~7 m apart. Each way's paint fades over its
last half metre and overlapping roads take the strongest weight, so the seam
kept ~15 % grass (39/255 on the owner's v1.40.0 masks) and the importer grew
grass blades down the middle of the road. A plant grows where a plant
surface's weight is above 16/255 (contract §11.53, the importer's GCTD rule).
"""
import math

import numpy as np
import pytest

from services.surface_mask_generator import (
    CARRIAGEWAY_MEDIAN_MAX_GAP_M, ROAD_PAINT_MARGIN_M, ROAD_PAINT_MIN_EDGE_CELLS,
    carriageway_median_cover, is_one_way_road,
)
from services.utils.rasterize import rasterize_lines_coverage

N = 300
CELL = 2.0
SIZE = N * CELL
BBOX = (0.0, 0.0, SIZE, SIZE)   # a linear map in metres, like the real one
PLANT_THRESHOLD = 16 / 255      # importer: a weight above this grows plants

WIDE, NARROW = 8.0, 5.0         # Rv 61: 2 lanes and 1 lane, built


def _way(deg, offset_m, width_m, oneway="yes"):
    a = math.radians(deg)
    u = np.array([math.cos(a), math.sin(a)])
    n = np.array([-u[1], u[0]])
    c = np.array([SIZE / 2, SIZE / 2]) + offset_m * n
    pts = c[None] + np.linspace(-250, 250, 41)[:, None] * u[None]
    return {"type": "Feature",
            "properties": {"highway": "primary", "oneway": oneway, "width_m": width_m},
            "geometry": {"type": "LineString", "coordinates": pts.tolist()}}


def _pair(deg, gap_m):
    """The two ways, their built edges ``gap_m`` apart."""
    sep = WIDE / 2 + NARROW / 2 + gap_m
    return [_way(deg, 0.0, WIDE), _way(deg, sep, NARROW)]


def _half(f):
    return f["properties"]["width_m"] / 2 / CELL


def _asphalt(features, fill=True):
    """The asphalt weight as the mask generator makes it: each road by cover,
    and with ``fill`` the median."""
    roads = {"features": features}
    cover = rasterize_lines_coverage(
        roads, N, N, BBOX, _half, margin_px=ROAD_PAINT_MARGIN_M / CELL,
        min_edge_px=ROAD_PAINT_MIN_EDGE_CELLS,
    )
    if fill:
        cover = np.maximum(cover, carriageway_median_cover(
            roads, N, N, BBOX, _half, CARRIAGEWAY_MEDIAN_MAX_GAP_M / CELL,
            margin_px=ROAD_PAINT_MARGIN_M / CELL, filter_fn=is_one_way_road,
        ))
    return cover


def _cells_between(deg, gap_m, pad_m=0.0, along_max=200.0):
    """Cells whose centres lie between the two ways' built edges (out to
    ``pad_m`` into each road), away from the ends."""
    a = math.radians(deg)
    u = np.array([math.cos(a), math.sin(a)])
    n = np.array([-u[1], u[0]])
    c = np.array([SIZE / 2, SIZE / 2])
    rows, cols = np.mgrid[0:N, 0:N]
    x = (cols + 0.5) * CELL - c[0]
    y = (SIZE - (rows + 0.5) * CELL) - c[1]
    along = x * u[0] + y * u[1]
    across = x * n[0] + y * n[1]
    lo = WIDE / 2 - pad_m
    hi = WIDE / 2 + gap_m + pad_m
    return (np.abs(along) < along_max) & (across >= lo) & (across <= hi)


# Rv 61's built edges overlap by up to a metre or lie up to 3 m apart.
@pytest.mark.parametrize("deg", [0, 17, 30, 45])
@pytest.mark.parametrize("gap_m", [-0.5, 0.0, 0.5, 2.0, 2.9])
def test_no_plants_between_the_carriageways(deg, gap_m):
    feats = _pair(deg, gap_m)
    asphalt = _asphalt(feats)
    # Presence first: both roads are painted at full weight.
    assert int((asphalt == 1.0).sum()) > 1000
    between = _cells_between(deg, gap_m, pad_m=1.0)
    assert between.sum() > 50
    grass = 1.0 - asphalt
    assert grass[between].max() <= PLANT_THRESHOLD, (deg, gap_m, grass[between].max())


@pytest.mark.parametrize("deg", [17, 30, 45])
@pytest.mark.parametrize("gap_m", [0.0, 0.5, 2.0])
def test_without_the_fill_the_seam_grows_grass(deg, gap_m):
    """The control: with the paint alone (v1.40.0) the seam keeps more grass
    than the importer's plant threshold, touching ways included."""
    feats = _pair(deg, gap_m)
    grass = 1.0 - _asphalt(feats, fill=False)
    assert grass[_cells_between(deg, gap_m, pad_m=1.0)].max() > PLANT_THRESHOLD


@pytest.mark.parametrize("deg", [0, 17, 45])
def test_the_outer_edges_are_the_paints_own(deg):
    """The fill adds no weight outside the pair: beyond the strip between
    them the asphalt is exactly what each road's own paint gives."""
    feats = _pair(deg, 1.0)
    with_fill = _asphalt(feats)
    without = _asphalt(feats, fill=False)
    outside = ~_cells_between(deg, 1.0, pad_m=WIDE / 2, along_max=1e9)
    assert (with_fill != without).any()
    assert np.array_equal(with_fill[outside], without[outside])


@pytest.mark.parametrize("deg", [0, 30])
def test_a_wide_median_stays_grass(deg):
    gap = CARRIAGEWAY_MEDIAN_MAX_GAP_M + 3.0
    feats = _pair(deg, gap)
    asphalt = _asphalt(feats)
    assert int((asphalt == 1.0).sum()) > 1000
    # The middle of the median: more than a cell from both roads' paint.
    middle = _cells_between(deg, gap, pad_m=-2.5)
    assert middle.sum() > 50
    assert asphalt[middle].max() == 0.0


def test_two_way_roads_side_by_side_are_left_alone():
    """Only a dual carriageway's ways are joined: two-way roads (a street and
    a parallel one) keep the grass between them."""
    feats = [dict(f, properties=dict(f["properties"], oneway="")) for f in _pair(0, 1.0)]
    assert not carriageway_median_cover(
        {"features": feats}, N, N, BBOX, _half, CARRIAGEWAY_MEDIAN_MAX_GAP_M / CELL,
        margin_px=ROAD_PAINT_MARGIN_M / CELL, filter_fn=is_one_way_road,
    ).any()


@pytest.mark.parametrize("props,want", [
    ({"highway": "primary", "oneway": "yes"}, True),
    ({"highway": "primary", "oneway": "-1"}, True),
    ({"highway": "primary_link", "oneway": "yes"}, True),
    ({"highway": "motorway"}, True),
    ({"highway": "primary"}, False),
    ({"highway": "primary", "oneway": "no"}, False),
])
def test_is_one_way_road(props, want):
    assert is_one_way_road({"properties": props}) is want


def _seam_grass(tmp_path, oneway):
    """Two primaries through generate_surface_masks on 2 m cells, built 8 m
    and 5 m (lanes 2 and 1), centre lines 7 m apart at 17 degrees: the most
    grass on any cell between their centre lines."""
    from services.surface_mask_generator import generate_surface_masks
    from tests.test_surface_mask_generator import _empty_collection

    n, cell = 300, 2.0
    size = n * cell
    bbox = (0.0, 0.0, size, size)     # a linear map in metres
    a = math.radians(17)
    u = np.array([math.cos(a), math.sin(a)])
    nrm = np.array([-u[1], u[0]])
    c = np.array([size / 2, size / 2])

    def way(lanes, off):
        props = {"highway": "primary", "lanes": lanes, "surface": "asphalt"}
        if oneway:
            props["oneway"] = "yes"
        pts = c + off * nrm + np.array([-200.0, 200.0])[:, None] * u
        return {"type": "Feature", "properties": props,
                "geometry": {"type": "LineString", "coordinates": pts.tolist()}}

    osm = {"roads": {"type": "FeatureCollection",
                     "features": [way("2", 0.0), way("1", 7.0)]},
           "water": _empty_collection(), "forests": _empty_collection(),
           "buildings": _empty_collection(), "land_use": _empty_collection()}
    result = generate_surface_masks(
        elevation=np.full((n, n), 100.0, dtype=np.float32), osm_data=osm,
        bounds=bbox, cell_size_m=cell, output_dir=tmp_path, country_code="SE",
        heightmap_dimensions=(n, n),
    )
    assert result is not None
    from PIL import Image

    asphalt = np.array(Image.open(tmp_path / "surface_asphalt.png").convert("L"))
    grass = np.array(Image.open(tmp_path / "surface_grass.png").convert("L"))
    assert int((asphalt == 255).sum()) > 500     # both roads are there
    rows, cols = np.mgrid[0:n, 0:n]
    p = np.stack([(cols + 0.5) * cell, size - (rows + 0.5) * cell], -1) - c
    along, across = p @ u, p @ nrm
    between = (np.abs(along) < 150) & (across >= 0) & (across <= 7.0)
    assert asphalt[between].min() > 0
    return int(grass[between].max())


def test_the_mask_generator_paves_the_seam(tmp_path):
    """Wired in: a one-way pair through generate_surface_masks has no plant
    weight anywhere between its two centre lines."""
    assert _seam_grass(tmp_path, oneway=True) <= 16


def test_the_mask_generator_left_the_seam_grass_for_two_way_roads(tmp_path):
    """Control for the test above through the same path: the same two ways
    without ``oneway`` are not joined, and their seam grows grass, as Rv 61's
    did in v1.40.0."""
    assert _seam_grass(tmp_path, oneway=False) > 16
