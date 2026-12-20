"""
#671: golf fairways, greens, bunkers and rough from the orthophoto.

OSM maps few parts of a course (Lanna Lodge: one hole of 18). Inside a
``leisure=golf_course`` outline, where no part is mapped, the orthophoto is
classified (services.golf_ortho): even green turf stays the lawn, a greener,
very even patch is a green (its #630 colour), a bright neutral patch in the
grass is a bunker (sand) and the rest is rough (fell, like a tagged
golf=rough). A photo that is no orthophoto, or one that does not hold up,
leaves the #606 even lawn; so does any failure.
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

from config.enfusion import SURFACE_MATERIAL_MAP  # noqa: E402
from config.sites import GOLF_COLOUR_SRGB  # noqa: E402
from services.colour_overlay import COLOUR_OVERLAY_FILE  # noqa: E402
from services.golf_ortho import (  # noqa: E402
    classify_golf_from_photo,
    photo_is_usable,
)
from services.surface_mask_generator import generate_surface_masks  # noqa: E402

BOUNDS = (15.0, 58.0, 15.01, 58.005)
W, H = 320, 160          # 2 m cells: 640 x 320 m
CELL = 2.0
PX = 3                   # photo pixels per cell (0.67 m/px)

# (col0, row0, col1, row1) in cells.
COURSE = (10, 10, 200, 150)
FAIRWAYS = [(30, 40, 180, 75), (30, 100, 180, 135)]
GREEN = (150, 48, 166, 64)         # in the first fairway, 32 x 32 m
BUNKER = (60, 52, 66, 58)          # in the first fairway, 12 x 12 m
ROUGH_AT = (88, 100)               # (row, col): between the fairways
TAGGED_FAIRWAY = (185, 85, 198, 95)  # mapped, where the photo shows rough

ROUGH_RGB = (85, 90, 72)
TURF_RGB = (74, 96, 64)
GREEN_RGB = (78, 108, 70)
BUNKER_RGB = (190, 188, 178)
OUTSIDE_RGB = (112, 102, 80)


def _photo(path: Path, course_rgb=None, seed=1):
    """A synthetic orthophoto over the whole grid, row 0 north."""
    rng = np.random.default_rng(seed)
    img = np.empty((H * PX, W * PX, 3), dtype=np.float32)
    img[:] = OUTSIDE_RGB
    img += rng.normal(0, 12, img.shape)

    def paint(cell, rgb, sd):
        c0, r0, c1, r1 = cell
        block = img[r0 * PX:r1 * PX, c0 * PX:c1 * PX]
        block[:] = rgb
        block += rng.normal(0, sd, block.shape)

    if course_rgb is not None:      # a course that is one colour (brown)
        paint(COURSE, course_rgb, 4)
    else:
        paint(COURSE, ROUGH_RGB, 18)
        for fairway in FAIRWAYS:
            paint(fairway, TURF_RGB, 3)
        paint(GREEN, GREEN_RGB, 1)
        paint(BUNKER, BUNKER_RGB, 3)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    return path


def _area(cell=COURSE):
    c0, r0, c1, r1 = cell
    a = np.zeros((H, W), dtype=bool)
    a[r0:r1, c0:c1] = True
    return a


def _centre(cell):
    c0, r0, c1, r1 = cell
    return (r0 + r1) // 2, (c0 + c1) // 2


# --- Which photos ------------------------------------------------------------

@pytest.mark.parametrize("source, m_per_px, ok", [
    ("Lantmäteriet STAC Bild (most recent orthophoto)", 0.72, True),
    ("Lantmäteriet historical orthophoto", 0.5, True),
    ("Sentinel-2 Cloudless (EOX)", 0.72, False),      # upsampled 10 m mosaic
    ("Lantmäteriet STAC Bild (most recent orthophoto)", 2.0, False),
    (None, 0.5, False),
    ("Lantmäteriet STAC Bild", None, False),
])
def test_only_a_fine_orthophoto_is_read(source, m_per_px, ok):
    assert photo_is_usable(source, m_per_px)[0] is ok


# --- The classification --------------------------------------------------------

@pytest.fixture(scope="module")
def photo(tmp_path_factory):
    return _photo(tmp_path_factory.mktemp("golf671") / "satellite_map.png")


def test_turf_green_bunker_and_rough_are_found(photo):
    found, stats = classify_golf_from_photo(photo, _area(), CELL)
    assert found is not None, stats
    # the parts painted in the photo come back where they were painted
    assert found.green[_centre(GREEN)]
    assert found.bunker[_centre(BUNKER)]
    assert found.turf[_centre(FAIRWAYS[1])]
    assert found.rough[ROUGH_AT]
    # each a region, not photo noise: most of each fairway is turf
    c0, r0, c1, r1 = FAIRWAYS[1]
    assert (found.turf | found.green)[r0 + 3:r1 - 3, c0 + 3:c1 - 3].mean() > 0.9
    c0, r0, c1, r1 = GREEN
    assert found.green[r0 + 2:r1 - 2, c0 + 2:c1 - 2].mean() > 0.9
    # nothing outside the area, and the classes do not overlap
    every = found.turf | found.green | found.bunker | found.rough
    assert not (every & ~_area()).any()
    assert (found.turf.astype(int) + found.green + found.bunker + found.rough).max() == 1
    assert stats["classified"] == 1


def test_a_brown_course_stays_even_lawn(tmp_path):
    """A spring photo with no green to split: no classification at all."""
    path = _photo(tmp_path / "brown.png", course_rgb=(120, 108, 84))
    found, stats = classify_golf_from_photo(path, _area(), CELL)
    assert found is None
    assert "green" in stats["reason"]


def test_no_photo_no_classification(tmp_path):
    found, stats = classify_golf_from_photo(tmp_path / "missing.png", _area(), CELL)
    assert found is None and stats["reason"] == "no photo"


# --- In the masks --------------------------------------------------------------

def _rect(c0, r0, c1, r1, props):
    def lng(col):
        return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])

    def lat(row):
        return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])

    ring = [[lng(c0), lat(r0)], [lng(c1), lat(r0)], [lng(c1), lat(r1)],
            [lng(c0), lat(r1)], [lng(c0), lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def _run(out: Path, photo_path):
    result = generate_surface_masks(
        elevation=np.full((H + 1, W + 1), 50.0, dtype=np.float32),
        osm_data={
            "roads": _fc([]), "water": _fc([]), "buildings": _fc([]), "forests": _fc([]),
            "land_use": _fc([
                _rect(*COURSE, {"type": "golf_course"}),
                _rect(*TAGGED_FAIRWAY, {"type": "golf_fairway"}),
            ]),
        },
        bounds=BOUNDS, cell_size_m=CELL, output_dir=out, country_code="SE",
        heightmap_dimensions=(W, H), grass_variety=False, golf_photo_path=photo_path,
    )
    masks = {
        name: np.asarray(Image.open(out / f"surface_{name}.png"))
        for name in SURFACE_MATERIAL_MAP if (out / f"surface_{name}.png").exists()
    }
    overlay = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
    return result, masks, overlay


def _weight(masks, name, at):
    return int(masks[name][at]) if name in masks else 0


def test_masks_paint_what_the_photo_shows(tmp_path, photo):
    result, masks, overlay = _run(tmp_path, photo)
    assert result["golf_photo"]["classified"] == 1
    assert _weight(masks, "fell", ROUGH_AT) >= 250          # rough: tall grass
    assert _weight(masks, "lawn", _centre(FAIRWAYS[1])) >= 250
    assert _weight(masks, "lawn", _centre(GREEN)) >= 250
    assert _weight(masks, "sand", _centre(BUNKER)) >= 250
    # the #630 colours follow: a green's colour on the green, sand's on the
    # bunker, the fairway's on the turf, none on the rough
    assert tuple(overlay[_centre(GREEN)][:3]) == GOLF_COLOUR_SRGB["golf_green"]
    assert tuple(overlay[_centre(BUNKER)][:3]) == GOLF_COLOUR_SRGB["golf_bunker"]
    assert tuple(overlay[_centre(FAIRWAYS[1])][:3]) == GOLF_COLOUR_SRGB["golf_course"]
    assert overlay[ROUGH_AT][3] == 0
    # a mapped part keeps its own surface where the photo shows rough
    assert _weight(masks, "lawn", _centre(TAGGED_FAIRWAY)) >= 250
    assert _weight(masks, "fell", _centre(TAGGED_FAIRWAY)) == 0


def test_without_a_photo_the_course_stays_even_lawn(tmp_path):
    result, masks, _ = _run(tmp_path, None)
    assert result["golf_photo"]["reason"] == "no orthophoto"
    assert _weight(masks, "lawn", ROUGH_AT) >= 250
    assert _weight(masks, "fell", ROUGH_AT) == 0


def test_a_broken_photo_is_not_fatal(tmp_path):
    broken = tmp_path / "satellite_map.png"
    broken.write_bytes(b"not a png")
    out = tmp_path / "out"
    out.mkdir()
    result, masks, _ = _run(out, broken)
    assert result["golf_photo"]["reason"].startswith("failed")
    assert _weight(masks, "lawn", ROUGH_AT) >= 250
    assert _weight(masks, "fell", ROUGH_AT) == 0
