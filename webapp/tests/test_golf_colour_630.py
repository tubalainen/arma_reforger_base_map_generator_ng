"""
#630: a golf course has its own colour in the terrain's colour map.

The owner's Game Master view of Lanna Lodge (v1.49.0): the course was one
even grass area with no edge. Its lawn is Grass_01, which the base game draws
with the base grass's ground texture, and the colour map gave both the same
colour ((59, 65, 40) against (57, 65, 39)). A surface has one colour, so the
course's colour is an overlay on the colour map (services.colour_overlay):

* the fairway and the unmapped rest of the outline are a brighter, more
  saturated green with little variation; green and tee are clearly lighter
  and more yellow than the fairway;
* a bunker is sand-coloured;
* the rough, a grass pitch, a garden's lawn and a beach-volleyball court are
  what they were: the overlay does not touch them.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.enfusion import (  # noqa: E402
    SURFACE_COLOUR_SRGB,
    SURFACE_MATERIAL_MAP,
    surface_colour,
)
from config.sites import (  # noqa: E402
    GOLF_AREA_TYPES,
    GOLF_COLOUR_NOISE_SCALE,
    GOLF_COLOUR_PRIORITY,
    GOLF_COLOUR_SRGB,
    GOLF_COURSE_TYPE,
)
from services.colour_map import COLOUR_MAP_FILE, paint_colour_map, variation  # noqa: E402
from services.colour_overlay import (  # noqa: E402
    BLEED_PX,
    COLOUR_OVERLAY_FILE,
    build_colour_overlay,
)
from services.surface_mask_generator import generate_surface_masks  # noqa: E402

BOUNDS = (15.0, 58.0, 15.01, 58.005)
W, H = 320, 160          # 2 m cells: 640 x 320 m
CELL = 2.0

# (col0, row0, col1, row1). The course and its parts, a wood on it, and
# outside it a grass pitch, a house's lawn and a beach-volleyball court.
COURSE = (10, 10, 200, 150)
ROUGH = (20, 100, 100, 140)
FAIRWAY = (40, 50, 160, 80)
BUNKER = (100, 60, 106, 65)            # in the fairway
GREEN = (165, 40, 180, 55)
TEE = (25, 60, 33, 65)
WOOD = (150, 100, 195, 145)
PITCH = (220, 60, 275, 95)
HOUSE_LAWN = (230, 20, 245, 32)
BEACH_VOLLEY = (220, 110, 232, 118)
BED = (110, 20, 118, 28)               # a building's gravel bed on the course
FILL_AT = (30, 100)                    # (row, col): course, no part mapped
GRASS_AT = (140, 290)                  # nothing mapped


def _lng(col):
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row):
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _rect(c0, r0, c1, r1, props):
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def _centre(cell):
    c0, r0, c1, r1 = cell
    return (r0 + r1) // 2, (c0 + c1) // 2


def _inner(cell, margin=2):
    c0, r0, c1, r1 = cell
    return slice(r0 + margin, r1 - margin), slice(c0 + margin, c1 - margin)


OUTSIDE = [
    _rect(*PITCH, {"type": "pitch", "sport": "soccer", "surface": "grass"}),
    _rect(*BEACH_VOLLEY, {"type": "pitch", "sport": "beachvolleyball"}),
]
GOLF = [
    _rect(*COURSE, {"type": "golf_course"}),
    _rect(*ROUGH, {"type": "golf_rough"}),
    _rect(*FAIRWAY, {"type": "golf_fairway"}),
    _rect(*BUNKER, {"type": "golf_bunker"}),
    _rect(*GREEN, {"type": "golf_green"}),
    _rect(*TEE, {"type": "golf_tee"}),
]


def _run(out, land_use):
    result = generate_surface_masks(
        elevation=np.full((H + 1, W + 1), 50.0, dtype=np.float32),
        osm_data={
            "roads": _fc([]), "water": _fc([]), "buildings": _fc([]),
            "forests": _fc([_rect(*WOOD, {"type": "forest", "leaf_type": "broadleaved"})]),
            "land_use": _fc(land_use),
            "yards": {"lawn": _fc([_rect(*HOUSE_LAWN, {})]), "bed": _fc([_rect(*BED, {})])},
        },
        bounds=BOUNDS, cell_size_m=CELL, output_dir=out, country_code="SE",
        heightmap_dimensions=(W, H), grass_variety=False,
    )
    masks = {
        name: np.asarray(Image.open(out / f"surface_{name}.png"))
        for name in SURFACE_MATERIAL_MAP if (out / f"surface_{name}.png").exists()
    }
    rgb = np.asarray(Image.open(out / COLOUR_MAP_FILE).convert("RGB")).astype(float)
    return result, masks, rgb


@pytest.fixture(scope="module")
def course(tmp_path_factory):
    out = tmp_path_factory.mktemp("golf")
    return (out, *_run(out, GOLF + OUTSIDE))


@pytest.fixture(scope="module")
def no_course(tmp_path_factory):
    """The same map with no golf course on it: what every pixel was before."""
    out = tmp_path_factory.mktemp("nogolf")
    return (out, *_run(out, OUTSIDE))


def _plain(masks, result):
    """The colour map of the surfaces alone, as before #630."""
    return paint_colour_map(masks, result["coverage"]["recommended_default"], CELL).astype(float)


# --- the colours ---------------------------------------------------------------

class TestColours:
    def test_every_painted_golf_part_has_a_colour_and_the_rough_has_none(self):
        assert set(GOLF_COLOUR_SRGB) == (set(GOLF_AREA_TYPES.values()) - {"golf_rough"}) | {GOLF_COURSE_TYPE}
        assert set(GOLF_COLOUR_PRIORITY) == set(GOLF_COLOUR_SRGB)
        assert GOLF_COLOUR_PRIORITY[0] == "golf_bunker" and GOLF_COLOUR_PRIORITY[-1] == GOLF_COURSE_TYPE

    def test_turf_is_greener_and_brighter_than_the_grass_but_not_artificial(self):
        grass = np.array(SURFACE_COLOUR_SRGB["Grass_02"])
        lawn = np.array(SURFACE_COLOUR_SRGB["Grass_01"])
        assert np.abs(lawn - grass).max() <= 2, "the reason for #630: the surfaces' colours do not differ"
        for kind in ("golf_fairway", "golf_tee", "golf_course", "golf_green"):
            r, g, b = GOLF_COLOUR_SRGB[kind]
            short = kind in ("golf_tee", "golf_green")
            # Brighter, and above all a purer green: less red and blue for its green.
            # (55, 76, 37) had too weak an edge from the air (same day).
            assert g >= grass[1] * 1.2, kind
            # Green and tee are more yellow, so they keep more red.
            assert g / r > grass[1] / grass[0] * (1.1 if short else 1.2), kind
            assert g / b > grass[1] / grass[2] * 1.2, kind
            # Not artificial turf: the game shows the colour far stronger than
            # the file, and (50, 86, 34), green (56, 98, 38), was neon in
            # Workbench (owner, 2026-12-19). A fairway no more than 1.3 times
            # the grass's green, a green or tee 1.45, and red and blue no lower
            # than near the lawn's own.
            assert g <= grass[1] * (1.45 if short else 1.3), kind
            assert r >= lawn[0] - 5 and b >= lawn[2] - 5, kind

    @pytest.mark.parametrize("kind", ["golf_green", "golf_tee"])
    def test_green_and_tee_stand_out_from_the_fairway(self, kind):
        """(58, 87, 39) on (54, 79, 36) could not be told apart in an imported
        course (2026-12-23)."""
        fairway, short = GOLF_COLOUR_SRGB["golf_fairway"], GOLF_COLOUR_SRGB[kind]
        assert GOLF_COLOUR_SRGB["golf_course"] == fairway
        step = np.subtract(short, fairway)
        assert (step > 0).all() and step.max() >= 15, "lighter, and by enough to see"
        # More yellow, not a purer green: (56, 98, 38) was artificial turf.
        assert short[1] / short[0] < fairway[1] / fairway[0] * 0.95
        # Still grass: green leads, clear of the bunker's tan.
        assert short[1] >= short[0] * 1.2

    def test_the_bunker_is_sand_not_grass(self):
        r, g, b = GOLF_COLOUR_SRGB["golf_bunker"]
        beach = SURFACE_COLOUR_SRGB["BeachGrass_01"]
        assert r > g > b and r >= beach[0] * 1.25
        # A yellow tan, not the pale near-neutral (126, 120, 92) that bleached
        # the beach grass's blades to cream in Workbench (owner, 2026-12-19).
        assert r <= beach[0] * 1.4 and r / b >= 1.6

    def test_the_surface_table_is_untouched(self):
        """The importer keeps the same table (colour.rs): #630 adds nothing to it."""
        assert SURFACE_COLOUR_SRGB["Grass_01"] == (59, 65, 40)
        assert SURFACE_COLOUR_SRGB["BeachGrass_01"] == (79, 76, 58)
        assert not any("golf" in stem.lower() for stem in SURFACE_COLOUR_SRGB)


# --- the overlay's arithmetic ----------------------------------------------------

class TestOverlay:
    def test_first_part_wins_and_alpha_is_the_surface_weight(self):
        fairway = np.zeros((6, 8), bool); fairway[1:5, 1:7] = True
        bunker = np.zeros((6, 8), bool); bunker[2:4, 3:5] = True
        lawn = np.full((6, 8), 255, np.uint8); lawn[2:4, 3:5] = 0; lawn[1, 1] = 100; lawn[4, 6] = 0
        sand = np.zeros((6, 8), np.uint8); sand[2:4, 3:5] = 255
        rgba = build_colour_overlay([(bunker, (9, 8, 7), sand), (fairway, (1, 2, 3), lawn)])
        assert tuple(rgba[2, 3]) == (9, 8, 7, 255)
        assert tuple(rgba[1, 2]) == (1, 2, 3, 255)
        assert tuple(rgba[1, 1]) == (1, 2, 3, 100)
        assert rgba[4, 6, 3] == 0, "no lawn there: not painted"
        assert rgba[0, 0, 3] == 0 and (rgba[..., 3] > 0).sum() == 4 * 6 - 1

    def test_the_colour_reaches_past_the_edge_at_alpha_0(self):
        """A bilinear read of RGBA at the edge must not blend toward black."""
        where = np.zeros((12, 12), bool); where[5:7, 5:7] = True
        rgba = build_colour_overlay([(where, (50, 80, 30), np.full((12, 12), 255, np.uint8))])
        assert tuple(rgba[5 - BLEED_PX, 5]) == (50, 80, 30, 0)
        assert tuple(rgba[6, 6 + BLEED_PX]) == (50, 80, 30, 0)
        assert tuple(rgba[0, 0]) == (0, 0, 0, 0)

    def test_nothing_painted_is_no_overlay(self):
        where = np.ones((4, 4), bool)
        assert build_colour_overlay([]) is None
        assert build_colour_overlay([(where, (1, 2, 3), np.zeros((4, 4), np.uint8))]) is None

    def test_blend_and_the_variation_left(self):
        grass = np.full((300, 400), 255, np.uint8)
        g = np.array(surface_colour(SURFACE_MATERIAL_MAP["grass"]), float)
        overlay = np.zeros((300, 400, 4), np.uint8)
        overlay[:, 100:200] = (54, 79, 36, 255)
        overlay[:, 200:300] = (54, 79, 36, 51)
        flat = paint_colour_map({"grass": grass}, "grass", None, overlay, 0.3)
        assert (flat[0, 50] == g).all()
        assert tuple(flat[0, 150]) == (54, 79, 36)
        assert (flat[0, 250] == np.rint(0.8 * g + 0.2 * np.array([54, 79, 36]))).all()

        f = variation((300, 400), 2.0)
        rgb = paint_colour_map({"grass": grass}, "grass", 2.0, overlay, 0.3).astype(float)
        assert np.abs(rgb[:, :100] - g * f[:, :100]).max() <= 0.5 + 1e-6, "outside: as before"
        want = np.array([54, 79, 36]) * (1 + 0.3 * (f[:, 100:200] - 1))
        assert np.abs(rgb[:, 100:200] - want).max() <= 0.5 + 1e-6
        # Presence: the variation is there to be reduced.
        assert np.abs(f[:, 100:200] - 1).max() > 0.05
        full = paint_colour_map({"grass": grass}, "grass", 2.0, overlay, 1.0).astype(float)
        assert np.abs(full[:, 100:200] - want).max() > 2, "noise_scale is used"

    def test_no_overlay_is_the_old_picture(self):
        grass = np.full((50, 50), 200, np.uint8)
        a = paint_colour_map({"grass": grass}, "forest_floor", 2.0)
        b = paint_colour_map({"grass": grass}, "forest_floor", 2.0, np.zeros((50, 50, 4), np.uint8), 0.3)
        assert (a == b).all()


# --- one map through the real mask step ----------------------------------------

class TestCourse:
    def test_fixture_paints_what_the_tests_are_about(self, course):
        _, _, masks, _ = course
        lawn, sand = masks["lawn"], masks["sand"]
        for cell in (FAIRWAY, GREEN, TEE, PITCH, HOUSE_LAWN):
            row, col = _centre(cell)
            if cell == FAIRWAY:
                col = FAIRWAY[0] + 20          # the centre is the bunker
            assert lawn[row, col] == 255, cell
        assert lawn[FILL_AT] == 255
        for cell in (BUNKER, BEACH_VOLLEY):
            assert sand[_centre(cell)] == 255, cell
        assert masks["fell"][_centre(ROUGH)] == 255
        assert masks["forest_floor"][_centre(WOOD)] == 255
        assert masks["grass"][GRASS_AT] == 255
        assert masks["gravel"][_centre(BED)] == 255 and lawn[_centre(BED)] == 0

    def test_the_overlay_is_written_and_reported(self, course):
        out, result, _, _ = course
        info = result["colour_overlay"]
        assert info["file"] == COLOUR_OVERLAY_FILE and info["dimensions"] == {"x": W, "z": H}
        assert info["noise_scale"] == GOLF_COLOUR_NOISE_SCALE
        img = Image.open(out / COLOUR_OVERLAY_FILE)
        assert img.mode == "RGBA" and img.size == (W, H)
        assert info["painted_px"] == int((np.asarray(img)[..., 3] > 0).sum()) > 10_000

    @pytest.mark.parametrize("cell, kind", [
        (FAIRWAY, "golf_fairway"), (GREEN, "golf_green"), (TEE, "golf_tee"),
        (BUNKER, "golf_bunker"),
    ])
    def test_each_part_has_its_colour(self, course, cell, kind):
        out, _, _, rgb = course
        rgba = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
        at = _inner(cell, 1)
        if cell == FAIRWAY:
            at = (slice(FAIRWAY[1] + 2, FAIRWAY[3] - 2), slice(FAIRWAY[0] + 2, BUNKER[0] - 2))
        assert (rgba[at][..., 3] == 255).all()
        assert (rgba[at][..., :3] == GOLF_COLOUR_SRGB[kind]).all()
        f = 1 + GOLF_COLOUR_NOISE_SCALE * (variation((H, W), CELL)[at] - 1)
        assert np.abs(rgb[at] - np.array(GOLF_COLOUR_SRGB[kind]) * f).max() <= 0.5 + 1e-6

    def test_the_unmapped_rest_of_the_course_has_the_fairways_colour(self, course):
        out, _, _, _ = course
        rgba = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
        assert tuple(rgba[FILL_AT]) == (*GOLF_COLOUR_SRGB[GOLF_COURSE_TYPE], 255)

    def test_the_course_stands_out_from_the_grass_round_it(self, course, no_course):
        """What #630 is about: mean colour on the course against the grass."""
        _, _, masks, rgb = course
        rows, cols = _inner(FAIRWAY)
        cols = slice(cols.start, BUNKER[0] - 2)
        fairway = rgb[rows, cols].mean(axis=(0, 1))
        grass = rgb[130:158, 230:310][masks["grass"][130:158, 230:310] == 255].mean(axis=0)
        assert fairway[1] - grass[1] > 3 and fairway[0] < grass[0] - 3, (fairway, grass)
        assert fairway[1] / fairway[0] > grass[1] / grass[0] * 1.15, (fairway, grass)
        # Before: the same place differed from the grass by a code value or two.
        _, _, _, before = no_course
        assert np.abs(before[rows, cols].mean(axis=(0, 1)) - grass).max() < 12

    @pytest.mark.parametrize("cell", [PITCH, HOUSE_LAWN, BEACH_VOLLEY, ROUGH, WOOD])
    def test_other_ground_is_not_painted(self, course, cell):
        """A pitch and a garden are lawn too, a court sand too: not golf. The
        rough and a wood on the course keep their surface's colour."""
        out, result, masks, rgb = course
        rgba = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
        at = _inner(cell, 0)
        assert (rgba[at][..., 3] == 0).all()
        assert (rgb[at] == _plain(masks, result)[at]).all()

    def test_ground_on_the_course_that_is_not_lawn_keeps_its_colour(self, course):
        """The colour's weight is the lawn's: a gravel bed inside the outline
        is gravel-coloured, not green."""
        out, result, masks, rgb = course
        rgba = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
        at = _inner(BED, 1)
        assert (rgba[at][..., 3] == 0).all()
        assert (rgb[at] == _plain(masks, result)[at]).all()
        gravel = np.array(surface_colour(SURFACE_MATERIAL_MAP["gravel"]))
        assert np.abs(rgb[at] - gravel).max() < 0.2 * gravel.max()

    def test_nothing_outside_the_overlay_changed(self, course):
        out, result, masks, rgb = course
        rgba = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
        untouched = rgba[..., 3] == 0
        plain = _plain(masks, result)
        assert untouched.sum() > 10_000 and (~untouched).sum() > 10_000
        assert (rgb[untouched] == plain[untouched]).all()
        assert np.abs(rgb[~untouched] - plain[~untouched]).max() > 10

    def test_the_colour_map_is_the_surfaces_plus_the_overlay(self, course):
        """The contract an importer copies: nothing else goes into the picture."""
        out, result, masks, rgb = course
        rgba = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))
        want = paint_colour_map(masks, result["coverage"]["recommended_default"], CELL,
                                rgba, result["colour_overlay"]["noise_scale"])
        assert (rgb == want).all()

    def test_only_the_course_is_painted(self, course):
        out, _, _, _ = course
        alpha = np.asarray(Image.open(out / COLOUR_OVERLAY_FILE))[..., 3]
        c0, r0, c1, r1 = COURSE
        outside = np.ones((H, W), bool)
        outside[r0 - 1:r1 + 1, c0 - 1:c1 + 1] = False
        assert alpha[outside].max() == 0

    def test_the_masks_are_what_they_were(self, course, tmp_path):
        """A colour only: no surface is added or moved for it."""
        _, result, masks, _ = course
        assert set(masks) <= set(SURFACE_MATERIAL_MAP)
        assert result["block_saturation"]["violations"] == 0
        assert (sum(m.astype(int) for m in masks.values()) == 255).all()


class TestNoCourse:
    def test_no_golf_no_overlay(self, no_course):
        out, result, masks, rgb = no_course
        assert masks["lawn"][_centre(PITCH)] == 255 and masks["sand"][_centre(BEACH_VOLLEY)] == 255
        assert result["colour_overlay"] is None
        assert not (out / COLOUR_OVERLAY_FILE).exists()
        assert (rgb == _plain(masks, result)).all()

    def test_a_pitch_and_a_lawn_look_as_they_did_beside_a_course(self, course, no_course):
        _, _, _, with_course = course
        _, _, _, without = no_course
        for cell in (PITCH, HOUSE_LAWN, BEACH_VOLLEY):
            at = _inner(cell, 0)
            assert (with_course[at] == without[at]).all(), cell


# --- the package -----------------------------------------------------------------

class TestPackage:
    META = {"surface_masks": {"colour_overlay": {
        "file": COLOUR_OVERLAY_FILE, "dimensions": {"x": 320, "z": 160},
        "noise_scale": 0.3, "painted_px": 5,
    }}}

    def test_the_manifest_names_the_overlay_only_when_there_is_one(self):
        from services.import_manifest import build_import_manifest

        block = build_import_manifest("M", self.META)["colour_overlay"]
        assert block["file"] == "Sourcefiles/colour_overlay.png"
        assert block["dimensions"] == {"x": 320, "z": 160} and block["row_0"] == "north"
        assert block["noise_scale"] == 0.3 and "straight alpha" in block["format"]
        assert build_import_manifest("M", {})["colour_overlay"] is None
        assert build_import_manifest("M", {"surface_masks": {"colour_overlay": None}})["colour_overlay"] is None

    def test_the_block_matches_the_schema(self):
        from services.import_manifest import build_import_manifest
        from tests.test_import_manifest import SCHEMA_PATH, _validate

        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        sub = {"$defs": schema["$defs"], **schema["properties"]["colour_overlay"]}
        block = build_import_manifest("M", self.META)["colour_overlay"]
        assert not _validate(block, sub)
        assert not _validate(None, sub)
        assert _validate({**block, "noise_scale": -0.5}, sub)
        assert _validate({k: v for k, v in block.items() if k != "file"}, sub)

    def test_the_export_moves_it_to_sourcefiles(self):
        import inspect

        from services import export_service
        assert '"colour_overlay.png"' in inspect.getsource(export_service)

    def test_the_run_hands_it_to_the_manifest(self):
        import inspect

        from services import map_generator
        assert '"colour_overlay": surface_result.get("colour_overlay")' in inspect.getsource(map_generator)
