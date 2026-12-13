"""
The banks the water levelling carves are not painted as slope rock (#411).

``flatten_water_in_heightmap`` lowers a pond into a bowl at 0.5 m/m and
blends three pixels of land beyond it toward the water surface. On flat
farmland that wall is 25-58 degrees, so the slope-rock rule painted a ring of
cliff rock round every farm pond (Söderslätt: 1425 rock px within 16 m of a
pond). The fixture carves a pond with the real levelling and has a real steep
bank far from it as a control; each test first shows the rock is there
without the fix.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.lakes import LAKE_SHORE_BLEND_PX, LAKE_SHORE_SLOPE_M_PER_M  # noqa: E402
from services import surface_mask_generator as smg  # noqa: E402
from services.heightmap_generator import (  # noqa: E402
    STANDING_WATER_TAGS,
    flatten_water_in_heightmap,
)
from services.utils.rasterize import rasterize_features_to_mask  # noqa: E402

W, H = 256, 256
CELL_M = 2.0
BBOX = (13.0, 55.0, 13.008, 55.0046)


def _lng(col: float) -> float:
    return BBOX[0] + col / W * (BBOX[2] - BBOX[0])


def _lat(row: float) -> float:
    return BBOX[3] - row / H * (BBOX[3] - BBOX[1])


def _rect(c0, r0, c1, r1, props) -> dict:
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _line(c0, r, c1, props) -> dict:
    return {"type": "Feature", "geometry": {"type": "LineString",
            "coordinates": [[_lng(c0), _lat(r)], [_lng(c1), _lat(r)]]},
            "properties": props}


def _fc(features) -> dict:
    return {"type": "FeatureCollection", "features": features}


POND = _rect(60, 60, 90, 90, {"natural": "water", "water_type": "pond"})


def _fixture():
    """Flat field at 50 m, a 60 x 60 m farm pond whose water (as lidar sees
    it) lies 1.5 m below the field, carved by the real levelling, and a
    natural 45-degree bank (a terrace edge) in the far corner."""
    elevation = np.full((H, W), 50.0, dtype=np.float64)
    # The control: ground rising 2 m per 2 m pixel over 20 columns, far from
    # any water. That is real terrain and stays rock.
    cols = np.arange(W)
    ramp = np.clip(cols - 190, 0, 20) * CELL_M
    elevation[150:240, :] += ramp[None, :]
    water = _fc([POND])
    pond_mask = rasterize_features_to_mask(
        water, W, H, BBOX, filter_tags=STANDING_WATER_TAGS,
    ).astype(bool)
    assert pond_mask.sum() > 800, "the pond must be in the fixture"
    elevation[pond_mask] = 48.5
    elevation = flatten_water_in_heightmap(
        elevation, pond_mask,
        transition_px=LAKE_SHORE_BLEND_PX,
        pixel_size_m=CELL_M,
        max_depth_m=15.0,
        shore_slope_m_per_m=LAKE_SHORE_SLOPE_M_PER_M,
    )
    osm = {"roads": _fc([]), "water": water, "forests": _fc([]),
           "buildings": _fc([]), "land_use": _fc([])}
    return elevation, osm, pond_mask


def _rock(tmp_path: Path, elevation, osm) -> dict[str, np.ndarray]:
    smg.generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BBOX, cell_size_m=CELL_M,
        output_dir=tmp_path, country_code="SE",
    )
    out = {}
    for name in ("rock", "sand", "water_edge", "grass"):
        p = tmp_path / f"surface_{name}.png"
        out[name] = (np.array(Image.open(p).convert("L")) if p.exists()
                     else np.zeros((H, W), dtype=np.uint8))
    return out


def _bank_ring(pond_mask: np.ndarray, px: int = 12) -> np.ndarray:
    return ndimage.binary_dilation(pond_mask, iterations=px) & ~pond_mask


@pytest.fixture(scope="module")
def fixture():
    return _fixture()


def test_without_the_fix_the_pond_bank_is_rock(fixture, tmp_path, monkeypatch):
    """The fixture reproduces #411: with the bank zone emptied (the code as it
    was), the carved wall paints rock round the pond."""
    elevation, osm, pond_mask = fixture
    monkeypatch.setattr(
        smg, "carved_water_banks",
        lambda water, bounds, w, h, cell: np.zeros((h, w), dtype=bool),
    )
    masks = _rock(tmp_path, elevation, osm)
    ring = _bank_ring(pond_mask)
    assert (masks["rock"][ring] > 10).sum() > 200, int((masks["rock"][ring] > 10).sum())


def test_carved_pond_bank_is_not_rock(fixture, tmp_path):
    elevation, osm, pond_mask = fixture
    masks = _rock(tmp_path, elevation, osm)
    ring = _bank_ring(pond_mask)
    assert (masks["rock"][ring] > 10).sum() == 0, int((masks["rock"][ring] > 10).sum())
    # The bank is painted as the shore: the sand ring at the waterline.
    edge = ndimage.binary_dilation(pond_mask, iterations=2) & ~pond_mask
    assert masks["sand"][edge].mean() > 64


def test_real_steep_ground_away_from_water_is_still_rock(fixture, tmp_path):
    elevation, osm, _ = fixture
    masks = _rock(tmp_path, elevation, osm)
    assert (masks["rock"][150:240, 192:210] > 128).mean() > 0.5


def test_carved_stream_bank_is_in_the_zone():
    """Streams are cut with a bank too; the zone covers their band."""
    water = _fc([_line(10, 30, 240, {"water_type": "stream"})])
    zone = smg.carved_water_banks(water, BBOX, W, H, CELL_M)
    assert zone[30, 100] and zone[26, 100] and zone[34, 100]
    assert not zone[60, 100]


def test_no_water_no_zone():
    zone = smg.carved_water_banks(_fc([]), BBOX, W, H, CELL_M)
    assert zone.shape == (H, W) and not zone.any()
    assert not smg.carved_water_banks(None, BBOX, W, H, CELL_M).any()
