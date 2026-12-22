"""
The colour map the satellite-map import takes is painted from the surfaces (#448).

The owner's E2E (v1.38.0 + importer v0.4.6): grass and wheat rendered almost
white, forest-floor plants blue-grey, and lawn edges followed shapes from the
photo. Enfusion tints the surfaces' plants and the distant ground with the
terrain's colour map; the vanilla maps paint it as one muted colour per
surface, and we imported the satellite photo there (ESOK's grass under the
photo: 122, 119, 115; Everon's grass: 56-67, 64-68, 38-44).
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

from config.enfusion import (  # noqa: E402
    SURFACE_COLOUR_SRGB,
    SURFACE_MATERIAL_MAP,
    surface_colour,
)
from services.colour_map import (  # noqa: E402
    COLOUR_MAP_FILE,
    paint_colour_map,
    value_noise,
    variation,
)
from services.surface_mask_generator import generate_surface_masks  # noqa: E402


def test_every_surface_the_generator_paints_has_a_colour():
    for name, material in SURFACE_MATERIAL_MAP.items():
        assert len(surface_colour(material)) == 3, name


def test_an_unknown_surface_is_an_error_not_a_guess():
    with pytest.raises(KeyError):
        surface_colour("ArmaReforger/Terrains/Common/Surfaces/Nope_01.emat")


def test_grass_is_dark_olive_not_photo_grey():
    for stem in ("Grass_01", "Grass_02", "Grass_03"):
        r, g, b = SURFACE_COLOUR_SRGB[stem]
        assert g >= r and g > b + 15 and g < 80, stem


def test_pixels_blend_by_mask_weight_and_the_rest_is_the_default():
    grass = np.array([[255, 0, 51, 0]], dtype=np.uint8)
    crop = np.array([[0, 255, 204, 0]], dtype=np.uint8)
    rgb = paint_colour_map({"grass": grass, "crop": crop}, default_surface="forest_floor")
    g = np.array(surface_colour(SURFACE_MATERIAL_MAP["grass"]))
    c = np.array(surface_colour(SURFACE_MATERIAL_MAP["crop"]))
    f = np.array(surface_colour(SURFACE_MATERIAL_MAP["forest_floor"]))
    assert rgb.shape == (1, 4, 3) and rgb.dtype == np.uint8
    assert (rgb[0, 0] == g).all()
    assert (rgb[0, 1] == c).all()
    assert (rgb[0, 2] == np.rint(0.2 * g + 0.8 * c)).all()
    assert (rgb[0, 3] == f).all(), "unpainted weight is the default surface's"


def test_noise_matches_the_importers():
    # mapimport core/src/terrain/colour.rs noise_matches_the_generators_colour_map.
    for x, z, cell, seed, want in [
        (0.5, 0.5, 160.0, 1, 0.6902789201495458),
        (1234.5, -77.25, 45.0, 2, -0.14638351478655315),
        (5000.0, 300.0, 300.0, 9, 0.7698147042670421),
    ]:
        got = value_noise(np.array([x]), np.array([z]), cell, seed)[0]
        assert abs(got - want) < 1e-12


def test_variation_is_soft_and_bounded_and_has_no_photo_in_it():
    f = variation((600, 600), 2.0)
    assert f.min() > 0.80 and f.max() < 1.20
    g = f[..., 1]
    assert g.max() - g.min() > 0.05, "it varies"
    assert np.abs(np.diff(g, axis=1)).max() < 0.01, "soft: no step between pixels"
    assert abs(g.mean() - 1.0) < 0.05


# One map through the real mask step: a crop field and a forest on grass.
BOUNDS = (15.0, 58.0, 15.003, 58.002)
W, H = 256, 192
FIELD = (40, 40, 120, 150)
FOREST = (150, 30, 230, 160)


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
def painted(tmp_path_factory):
    out = tmp_path_factory.mktemp("colour")
    result = generate_surface_masks(
        elevation=np.full((H, W), 100.0, dtype=np.float32),
        osm_data={
            "roads": _fc([]),
            "forests": _fc([_rect(*FOREST, {"type": "forest", "leaf_type": "broadleaved"})]),
            # A standing field (#450 cuts about 3 in 10, by id).
            "land_use": _fc([_rect(*FIELD, {"type": "farmland", "osm_id": "1"})]),
            "water": _fc([]),
            "buildings": _fc([]),
        },
        bounds=BOUNDS, cell_size_m=1.0, output_dir=out, country_code="SE",
        heightmap_dimensions=(W, H),
    )
    return out, result


def test_the_mask_step_writes_the_colour_map(painted):
    out, result = painted
    assert result["colour_map"] == str(out / COLOUR_MAP_FILE)
    rgb = np.asarray(Image.open(out / COLOUR_MAP_FILE).convert("RGB"))
    assert rgb.shape == (H, W, 3)


def test_every_pixel_is_its_masks_colours(painted):
    out, result = painted
    rgb = np.asarray(Image.open(out / COLOUR_MAP_FILE).convert("RGB")).astype(float)
    want = np.zeros((H, W, 3))
    total = np.zeros((H, W))
    painted_any = set()
    for path in out.glob("surface_*.png"):
        s = path.stem.removeprefix("surface_")
        if s == "preview":
            continue
        mask = np.asarray(Image.open(path), dtype=float)
        painted_any.add(s)
        want += mask[..., None] * surface_colour(SURFACE_MATERIAL_MAP[s])
        total += mask
    assert {"grass", "crop", "forest_floor"} <= painted_any
    default = surface_colour(SURFACE_MATERIAL_MAP[result["coverage"]["recommended_default"]])
    want = (want + (255 - total)[..., None] * default) / 255
    want *= variation((H, W), 1.0)
    assert np.abs(rgb - want).max() <= 1


def test_the_field_is_browner_and_the_forest_darker_than_the_grass(painted):
    out, _ = painted
    rgb = np.asarray(Image.open(out / COLOUR_MAP_FILE).convert("RGB")).astype(int)
    grass, field, forest = rgb[175, 20], rgb[95, 80], rgb[95, 190]
    assert field[0] > grass[0] + 10, (field, grass)
    assert forest.sum() < grass.sum() - 20, (forest, grass)


class TestPaintedInStripsSideBySide:
    """The colour map is painted in small strips, in threads; every pixel is
    what one pass over the whole raster paints."""

    @staticmethod
    def _masks(seed, shape=(190, 260)):
        from config.enfusion import SURFACE_MATERIAL_MAP

        rng = np.random.default_rng(seed)
        names = list(SURFACE_MATERIAL_MAP)[:6]
        weights = rng.random((len(names),) + shape)
        weights[rng.random(weights.shape) < 0.5] = 0
        weights /= np.maximum(weights.sum(axis=0), 1e-9)
        weights *= rng.random(shape)[None] * 0.4 + 0.6        # leaves some to the default
        masks = {n: np.floor(weights[i] * 255).astype(np.uint8) for i, n in enumerate(names)}
        overlay = (rng.random(shape + (4,)) * 255).astype(np.uint8)
        overlay[rng.random(shape) < 0.7, 3] = 0
        return masks, names[0], overlay

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("with_overlay", [False, True])
    def test_any_strip_gives_the_same_picture(self, seed, with_overlay, monkeypatch):
        from services import colour_map
        from services.utils import tiles

        masks, default, overlay = self._masks(seed)
        overlay = overlay if with_overlay else None
        shape = next(iter(masks.values())).shape
        whole = colour_map._paint_rows(masks, default, 2.0, overlay, 0.5, shape, 0, shape[0])
        assert len(np.unique(whole.reshape(-1, 3), axis=0)) > 500      # a real picture
        for temp_bytes in (20_000, 300_000, 12 * 1024 * 1024):
            monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", temp_bytes)
            got = colour_map.paint_colour_map(masks, default, 2.0, overlay, 0.5)
            np.testing.assert_array_equal(got, whole)
