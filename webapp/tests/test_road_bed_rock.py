"""
The road bed's own earthworks are not painted as slope rock (#434).

The bed step (#317) levels a strip under every road and cuts a ditch beside
a rural one (#332). The ditch's walls and the shoulder's fills read 25 degrees
and more at a 2 m cell, so the slope-rock rule painted strips of cliff rock
along rural roads: on Söderslätt the bed step added 14176 rock px to the
heightmap, 78 % of them on the ditch band. The fixture cuts a real ditch with
``build_road_bed`` and has a natural bank of the same steepness, untouched by
the bed, as the control. The first test shows the rock is there without the
fix.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from config.roads import ROAD_DITCH_PROP, ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import build_road_bed, reshaped_ground
from services.road_processor import classify_road_features
from services.surface_mask_generator import generate_surface_masks

CELL = 2.0
N = 257
SIZE = ((N - 1) * CELL, (N - 1) * CELL)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.01, "north": 59.005}
X = 160.0          # the north-south road, local metres from the west edge
BANK_COLS = slice(200, 230)   # the control bank, in face columns


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _road(transformer) -> dict:
    coords = [list(transformer.local_to_wgs84(X, z)) for z in range(40, 480, 8)]
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"highway": "unclassified", ROAD_SURFACE_PROP: "asphalt",
                           ROAD_WIDTH_PROP: 6.0, ROAD_DITCH_PROP: True}}


@pytest.fixture(scope="module")
def fixture(transformer):
    """A field falling 10 % to the east (a rural road along a hillside: the
    ditch on the uphill side and the fill on the downhill side are both
    steeper there, 36 degrees), a rural road with ditches cut by the real bed
    step, and a natural 45-degree bank far from the road."""
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    ground = 80.0 - 0.10 * cols * CELL
    # The control: 2 m of rise per 2 m cell over 10 cells, on the east side.
    ground += np.clip(cols - 205, 0, 10) * CELL
    roads = classify_road_features(
        {"type": "FeatureCollection", "features": [_road(transformer)]}, None, "SE",
    )
    bedded, stats = build_road_bed(ground, roads, transformer, CELL)
    assert stats is not None
    moved = reshaped_ground(ground, bedded)
    # The ditch was cut: ground beside the road went down by about a metre.
    road_col = int(round(X / CELL))
    assert (bedded - ground)[N // 2, road_col - 12:road_col + 13].min() < -0.8
    assert not moved[:, 200:].any(), "the control bank must be untouched by the bed"
    return bedded, moved, road_col


def _masks(tmp_path, elevation, moved):
    empty = {"type": "FeatureCollection", "features": []}
    generate_surface_masks(
        elevation=elevation,
        osm_data={k: empty for k in ("roads", "water", "forests", "buildings", "land_use")},
        bounds=(0.0, 0.0, SIZE[0], SIZE[1]),
        centre_lat=59.0,
        cell_size_m=CELL,
        output_dir=tmp_path,
        country_code="SE",
        heightmap_dimensions=(N - 1, N - 1),
        road_bed_reshaped=moved,
    )
    p = tmp_path / "surface_rock.png"
    assert p.exists(), "the control bank must write the rock mask"
    return np.array(Image.open(p).convert("L"))


def _beside_road(road_col: int) -> np.ndarray:
    band = np.zeros((N - 1, N - 1), dtype=bool)
    band[30:220, road_col - 14:road_col + 15] = True
    return band


def test_without_the_fix_the_ditch_is_rock(fixture, tmp_path):
    """No reshaped mask, as before #434: the ditch walls paint rock."""
    elevation, _, road_col = fixture
    rock = _masks(tmp_path, elevation, None)
    assert (rock[_beside_road(road_col)] > 10).sum() > 100


def test_ditch_and_bed_are_not_rock(fixture, tmp_path):
    elevation, moved, road_col = fixture
    rock = _masks(tmp_path, elevation, moved)
    assert (rock[_beside_road(road_col)] > 10).sum() == 0


def test_natural_bank_untouched_by_the_bed_is_still_rock(fixture, tmp_path):
    elevation, moved, _ = fixture
    rock = _masks(tmp_path, elevation, moved)
    assert (rock[30:220, 206:214] > 128).mean() > 0.5


def test_reshaped_ground_threshold():
    before = np.zeros((4, 4))
    after = before.copy()
    after[0, 0] = -1.0
    after[1, 1] = 0.01   # below ROAD_BED_RESHAPED_MIN_M: not moved
    after[2, 2] = 0.2
    moved = reshaped_ground(before, after)
    assert moved[0, 0] and moved[2, 2] and not moved[1, 1]
    assert moved.sum() == 2


def test_vertex_mask_reaches_every_face_it_touches():
    from services.surface_mask_generator import _vertices_to_faces

    m = np.zeros((5, 5), dtype=bool)
    m[2, 2] = True
    faces = _vertices_to_faces(m, (4, 4), min_corners=1)
    assert faces.sum() == 4 and faces[1:3, 1:3].all()
    assert not _vertices_to_faces(m, (4, 4), min_corners=2).any()
