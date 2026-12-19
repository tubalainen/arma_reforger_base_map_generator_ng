"""
A road wins its own footprint against every land cover (#271).

Before #271 the land-cover masks were never reduced under a road, and gravel
was scaled by 0.8, so normalisation split a forest road's centreline 0.44
gravel / 0.56 pine floor: on SE_59N_13E another surface outweighed gravel on
86% of the gravel spline vertices. Crop, rock and sand competed the same way.

One gravel road runs west to east across pine forest, farmland, a steep slope
and a lakeshore, then open ground. The test first checks that each land cover
really is strong right beside the road, then that the road is the strongest
mask on every centreline pixel.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.surface_mask_generator import generate_surface_masks  # noqa: E402

BOUNDS = (15.0, 58.0, 15.005, 58.003)
W, H = 512, 384
ROAD_ROW = 200
ROAD_COLS = (20, 490)
SURFACES = ("grass", "forest_floor", "pine_floor", "asphalt", "gravel", "crop",
            "dirt", "rock", "sand", "water_edge")
# Column spans of the land covers the road crosses.
PINE = (40, 120)
CROP = (160, 240)
ROCK = (280, 340)
SHORE = (380, 440)
OPEN = (460, 485)


def _lng(col: float) -> float:
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row: float) -> float:
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _rect(c0, r0, c1, r1, props: dict) -> dict:
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


@pytest.fixture(scope="module")
def masks(tmp_path_factory) -> dict[str, np.ndarray]:
    elevation = np.full((H, W), 100.0, dtype=np.float32)
    # A 56° ramp across the ROCK span, flat on either side.
    cols = np.arange(W, dtype=np.float32)
    ramp = np.clip(cols - ROCK[0], 0, ROCK[1] - ROCK[0]) * 1.5
    elevation += ramp[np.newaxis, :]

    road = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            [_lng(ROAD_COLS[0]), _lat(ROAD_ROW)],
            [_lng((ROAD_COLS[0] + ROAD_COLS[1]) / 2), _lat(ROAD_ROW)],
            [_lng(ROAD_COLS[1]), _lat(ROAD_ROW)],
        ]},
        # A trail (#465: a gravel driveway; a rough track is a 3 m tractor
        # road since #637), so no verge covers the land covers.
        "properties": {"highway": "service", "service": "driveway", "osm_id": 1},
    }
    osm = {
        "roads": _fc([road]),
        "forests": _fc([_rect(PINE[0], 140, PINE[1], 260, {"leaf_type": "needleleaved"})]),
        "land_use": _fc([_rect(CROP[0], 140, CROP[1], 260, {"type": "farmland"})]),
        # The lake stops 5 px north of the road, so the shoreline sand ring
        # (10 px) covers the road.
        "water": _fc([_rect(SHORE[0], 120, SHORE[1], ROAD_ROW - 5, {"water_type": "lake"})]),
        "buildings": _fc([]),
    }
    out = tmp_path_factory.mktemp("masks")
    generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BOUNDS, cell_size_m=1.0,
        output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
    )
    loaded = {}
    for s in SURFACES:
        p = out / f"surface_{s}.png"
        loaded[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                     else np.zeros((H, W), dtype=np.int32))
    return loaded


def _centre_row(masks, col: int) -> int:
    """The road's centre pixel in this column: where its own mask peaks."""
    window = masks["gravel"][ROAD_ROW - 3:ROAD_ROW + 4, col]
    return ROAD_ROW - 3 + int(np.argmax(window))


@pytest.mark.parametrize("cover, span", [
    ("pine_floor", PINE), ("crop", CROP), ("rock", ROCK), ("sand", SHORE),
])
def test_fixture_puts_the_road_inside_the_cover(masks, cover, span):
    """Presence: just off the road, the cover really is the dominant surface."""
    c0, c1 = span[0] + 15, span[1] - 15
    beside = masks[cover][ROAD_ROW - 8:ROAD_ROW - 5, c0:c1]
    floor = 100
    if cover == "sand":
        # The shoreline ring is only 10 px wide and soft on both sides, so it
        # peaks near 0.3 — at the lake side of the road.
        beside = masks[cover][ROAD_ROW - 3:ROAD_ROW - 2, c0:c1]
        floor = 40
    if cover == "crop":
        # #430: a field stops short of the road (bed, ditch and a 2 m strip:
        # ~13 m from this track's centre line), so the crop is checked past it.
        beside = masks[cover][ROAD_ROW - 30:ROAD_ROW - 26, c0:c1]
    assert beside.size and beside.min() > floor, (cover, int(beside.min()))
    assert masks["gravel"][ROAD_ROW - 3:ROAD_ROW + 4, c0:c1].max() > 0


@pytest.mark.parametrize("cover, span", [
    ("pine_floor", PINE), ("crop", CROP), ("rock", ROCK), ("sand", SHORE),
    ("grass", OPEN),
])
def test_road_is_strongest_on_its_centreline(masks, cover, span):
    losing = []
    for col in range(span[0] + 15, span[1] - 15):
        row = _centre_row(masks, col)
        here = {s: int(masks[s][row, col]) for s in SURFACES}
        others = max(v for s, v in here.items() if s != "gravel")
        if not here["gravel"] > others:
            losing.append((col, here["gravel"], cover, here[cover]))
    assert not losing, f"gravel loses its centreline to {cover} at {losing[:5]}"


@pytest.mark.parametrize("span", [PINE, CROP, ROCK, SHORE, OPEN])
def test_road_owns_its_centreline_outright(masks, span):
    """Decided on #271: 1.0 on the footprint — no land cover or grass under it."""
    for col in range(span[0] + 15, span[1] - 15):
        row = _centre_row(masks, col)
        assert masks["gravel"][row, col] == 255, (col, int(masks["gravel"][row, col]))


def test_road_keeps_its_soft_edge_pixels_too(masks):
    """
    A road edge pixel is shared with whatever the road clears there, by the
    road's cover of it (#464; an exact 0.5/0.5 split before). Rounded to
    uint8 a tie gives one of the two 128 and the other 127 (#270); it has to
    be the road, or the road loses its edge pixels to grass by one count.
    """
    c0, c1 = OPEN[0] + 2, OPEN[1] - 2
    gravel = masks["gravel"][:, c0:c1].astype(int)
    grass = masks["grass"][:, c0:c1].astype(int)
    edge = (gravel > 0) & (gravel < 255)
    # Presence: the open-ground stretch has soft-edge pixels shared with grass.
    assert edge.sum() >= 2 * (c1 - c0)
    assert (grass[edge] > 0).all()
    assert (gravel[edge] + grass[edge] == 255).all()
    assert not ((grass[edge] - gravel[edge]) == 1).any(), "the road lost a tie to grass"