"""
Surface masks sum to exactly 255 on every land pixel (#270).

``to_uint8()`` used to truncate each mask on its own, so a pixel shared by k
surfaces lost up to k-1 counts: on SE_59N_16E 47% of land pixels summed to
247-254. Enfusion fills any shortfall with the project's default surface.

Every test asserts first that its fixture has pixels shared by several
surfaces with fractional weights — the only pixels truncation can get wrong.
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

from services.surface_mask_generator import (  # noqa: E402
    generate_surface_masks,
    quantize_masks_to_uint8,
)

SURFACES = ("grass", "forest_floor", "pine_floor", "asphalt", "gravel", "crop",
            "dirt", "rock", "sand", "water_edge",
            # #391
            "wetland", "heath", "fell",
            # (No meadow: since #543 only #449's tall-grass patches paint it,
            # and this fixture turns them off. A mapped meadow paints fell.)
            # #394 C2
            "row_crop",
            # #428
            "lawn",
            # #425
            "concrete")


def _random_weights(shape, n, seed, zero_share=0.5):
    """n weight layers summing to 1 per pixel, many of them exactly 0."""
    rng = np.random.default_rng(seed)
    raw = rng.random((*shape, n))
    raw[rng.random((*shape, n)) < zero_share] = 0.0
    raw[..., 0] += 1e-3  # never an all-zero pixel
    weights = (raw / raw.sum(axis=-1, keepdims=True)).astype(np.float32)
    return [weights[..., i] for i in range(n)]


class TestQuantizer:
    def test_fixture_has_shared_fractional_pixels(self):
        weights = np.stack(_random_weights((200, 300), 10, seed=1), axis=-1)
        shared = ((weights > 0).sum(axis=-1) >= 3).mean()
        assert shared > 0.5
        # Truncation really would lose counts here.
        truncated = np.floor(weights * 255).sum(axis=-1)
        assert (truncated < 255).mean() > 0.9

    def test_land_pixels_sum_to_255(self):
        weights = _random_weights((200, 300), 10, seed=2)
        out = np.stack(quantize_masks_to_uint8(weights), axis=-1).astype(np.int32)
        assert out.shape == (200, 300, 10)
        assert (out.sum(axis=-1) == 255).all()

    def test_each_value_is_the_floor_or_the_ceiling(self):
        weights = _random_weights((120, 90), 10, seed=3)
        out = np.stack(quantize_masks_to_uint8(weights), axis=-1).astype(np.float64)
        scaled = np.stack(weights, axis=-1).astype(np.float64) * 255
        assert (out >= np.floor(scaled)).all()
        assert (out <= np.ceil(scaled)).all()

    def test_ceilings_go_to_the_largest_remainders(self):
        # 255 * (0.4, 0.35, 0.25) = 102.0, 89.25, 63.75 -> 102, 89, 64
        weights = [np.full((2, 2), v, dtype=np.float64) for v in (0.4, 0.35, 0.25)]
        out = [int(a[0, 0]) for a in quantize_masks_to_uint8(weights)]
        assert out == [102, 89, 64]

    def test_a_zero_weight_never_gets_a_count(self):
        weights = _random_weights((150, 150), 10, seed=4, zero_share=0.7)
        out = quantize_masks_to_uint8(weights)
        for w, o in zip(weights, out):
            assert (o[w == 0] == 0).all()

    def test_water_stays_zero(self):
        weights = _random_weights((64, 64), 10, seed=5)
        for w in weights:
            w[:20] = 0.0
        out = np.stack(quantize_masks_to_uint8(weights), axis=-1).astype(np.int32)
        assert (out[:20] == 0).all()
        assert (out[20:].sum(axis=-1) == 255).all()

    @pytest.mark.parametrize("chunk_pixels", [1, 41 * 7, 1000, 10**6])
    def test_chunking_does_not_change_the_result(self, chunk_pixels):
        weights = _random_weights((97, 41), 10, seed=6)
        ref = quantize_masks_to_uint8(weights, chunk_pixels=97 * 41)
        got = quantize_masks_to_uint8(weights, chunk_pixels=chunk_pixels)
        for a, b in zip(ref, got):
            assert np.array_equal(a, b)


# --- the real generator -----------------------------------------------------

BOUNDS = (15.0, 58.0, 15.005, 58.003)
W, H = 512, 384


def _lng(col):
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row):
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _rect(c0, r0, c1, r1, props):
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _road(row, highway):
    return {"type": "Feature", "properties": {"highway": highway},
            "geometry": {"type": "LineString", "coordinates": [
                [_lng(10), _lat(row)], [_lng(250), _lat(row)], [_lng(500), _lat(row)]]}}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Every surface present, with soft edges everywhere."""
    elevation = np.full((H, W), 100.0, dtype=np.float32)
    cols = np.arange(W, dtype=np.float32)
    elevation += (np.clip(cols - 340, 0, 60) * 1.5)[np.newaxis, :]  # rock ramp
    osm = {
        "forests": _fc([
            _rect(20, 20, 110, 360, {"leaf_type": "broadleaved"}),
            _rect(130, 20, 220, 360, {"leaf_type": "needleleaved"}),
            _rect(240, 362, 320, 384, {"type": "heath"}),
        ]),
        "land_use": _fc([
            # #450: osm_id 1 is a standing field (crop_stage.is_cut).
            _rect(240, 20, 320, 360, {"type": "farmland", "osm_id": "1"}),
            # #391: the land cover with a mask of its own, away from the roads.
            _rect(420, 165, 500, 235, {"type": "fell"}),
            _rect(20, 362, 110, 384, {"type": "meadow"}),
        ]),
        "water": _fc([
            _rect(420, 20, 500, 150, {"water_type": "lake"}),
            _rect(130, 362, 220, 384, {"water_type": "wetland", "wetland": "bog"}),
        ]),
        "roads": _fc([_road(250, "primary"), _road(300, "track"), _road(340, "path"),
                      # #425: a taxiway across the field, painted concrete.
                      {"type": "Feature",
                       "properties": {"highway": "taxiway", "aeroway": "taxiway"},
                       "geometry": {"type": "LineString", "coordinates": [
                           [_lng(240), _lat(180)], [_lng(320), _lat(180)]]}}]),
        "buildings": _fc([]),
        # #394 C2: a Jordbruksverket potato parcel in the top of the field.
        "fields": _fc([_rect(240, 20, 320, 120, {"type": "sjv_parcel_row_crop"})]),
        # #428: a lawn, as step_generate_surface_masks hands it over.
        "yards": {"lawn": _fc([_rect(326, 270, 400, 330, {"surface": "lawn"})])},
    }
    out = tmp_path_factory.mktemp("sum255")
    result = generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BOUNDS, cell_size_m=1.0,
        output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
        # #449's patches would add a surface to some blocks and the merge
        # would take a share; this fixture is about the rounding.
        grass_variety=False,
    )
    stack = np.stack([
        np.asarray(Image.open(out / f"surface_{s}.png"), dtype=np.int32)
        for s in SURFACES
    ], axis=-1)
    return result, stack


def test_fixture_writes_every_mask_and_merges_nothing(generated):
    """Presence: no skipped mask and no block merge can take a share away."""
    result, stack = generated
    # Only the meadow surface is empty: #449's patches are off here and since
    # #543 nothing else paints it.
    assert result["skipped_surfaces"] == ["meadow"]
    assert result["block_saturation"]["violations"] == 0
    land = stack.sum(axis=-1) > 0
    shared = (stack > 0).sum(axis=-1) >= 2
    assert land.mean() > 0.9
    assert (shared & land).sum() > 20_000


def test_every_land_pixel_sums_to_255(generated):
    _, stack = generated
    total = stack.sum(axis=-1)
    land = total > 0
    off = total[land] != 255
    assert not off.any(), (
        f"{int(off.sum())} of {int(land.sum())} land pixels do not sum to 255 "
        f"(min {int(total[land].min())}, max {int(total[land].max())})"
    )
