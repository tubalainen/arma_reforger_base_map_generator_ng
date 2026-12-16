"""#449: the open grass varied by place.

Owner, 2026-12-13: tall-grass patches (the meadow surface, Grass_03) over
about 30 % of the open base grass, sized like vanilla's (Everon's and
Arland's Grass_02 patches are 0.2-2.3 ha, area-weighted p25-p75); meadow and
ley parcels tall (the fell surface since #543); pasture short; dry south-facing hillsides from 12 degrees
the fell surface (MountainGrass_01). Built-up land, parks, pasture and
airfields keep the base grass.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from config.enfusion import SURFACE_MATERIAL_MAP
from config.surfaces import DRY_SLOPE_DEG, GRASS_PATCH_SHARE
from services.grass_variety import (
    dry_slope_weight,
    raster_axes_m,
    value_noise,
)
from services.surface_mask_generator import generate_surface_masks

CELL = 2.0
# ~0.0001 deg is ~11 m north-south; a 2 km x 2 km raster near 58 N.
W = H = 1000
BOUNDS = (15.0, 58.0, 15.0 + 2000 / (111320 * math.cos(math.radians(58.0))), 58.0 + 2000 / 111320)


def _lng(c):
    return BOUNDS[0] + c / W * (BOUNDS[2] - BOUNDS[0])


def _lat(r):
    return BOUNDS[3] - r / H * (BOUNDS[3] - BOUNDS[1])


def _rect(c0, r0, c1, r1, props):
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


RESIDENTIAL = (100, 100, 300, 300)
PARK = (700, 100, 850, 250)
PASTURE = (100, 700, 300, 900)
AIRFIELD = (650, 650, 950, 950)
LEY = (450, 450, 550, 550)
LAKE = (400, 120, 520, 220)


def _osm(**extra):
    data = {
        "roads": _fc([]), "water": _fc([]), "forests": _fc([]), "buildings": _fc([]),
        "land_use": _fc([]), "fields": _fc([]), "aeroways": _fc([]),
    }
    data.update(extra)
    return data


def _scene():
    return _osm(
        land_use=_fc([_rect(*RESIDENTIAL, {"type": "residential"}),
                      _rect(*PARK, {"type": "park"})]),
        fields=_fc([_rect(*PASTURE, {"type": "sjv_parcel_grass", "crop_group": "pasture"}),
                    _rect(*LEY, {"type": "sjv_parcel_grass", "crop_group": "ley"})]),
        aeroways=_fc([_rect(*AIRFIELD, {"aeroway": "aerodrome"})]),
        water=_fc([_rect(*LAKE, {"water_type": "lake"})]),
    )


def _run(tmp_path, osm, elevation=None, **kw):
    if elevation is None:
        elevation = np.full((H + 1, W + 1), 100.0, dtype=np.float32)
    result = generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BOUNDS, cell_size_m=CELL,
        output_dir=tmp_path, country_code="SE", heightmap_dimensions=(W, H), **kw,
    )
    masks = {}
    for s in ("grass", "meadow", "fell", "lawn", "rock", "crop", "wetland"):
        p = tmp_path / f"surface_{s}.png"
        masks[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                    else np.zeros((H, W), dtype=np.int32))
    return result, masks


def _box(mask, box, inset=12):
    c0, r0, c1, r1 = box
    return mask[r0 + inset:r1 - inset, c0 + inset:c1 - inset]


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("scene"), _scene())


# --- the materials -------------------------------------------------------------------

def test_tall_grass_and_dry_slopes_are_vanilla_grasses():
    assert SURFACE_MATERIAL_MAP["meadow"].endswith("/Grass_03.emat")
    assert SURFACE_MATERIAL_MAP["fell"].endswith("/MountainGrass_01.emat")
    assert SURFACE_MATERIAL_MAP["grass"].endswith("/Grass_02.emat")


# --- the patches ---------------------------------------------------------------------

def test_patches_take_about_the_share_of_the_open_grass(scene):
    result, m = scene
    open_ = np.ones((H, W), bool)
    for box in (RESIDENTIAL, PARK, PASTURE, AIRFIELD, LEY, LAKE):
        c0, r0, c1, r1 = box
        open_[r0 - 4:r1 + 4, c0 - 4:c1 + 4] = False
    tall = (m["meadow"][open_] > 128).mean()
    # Presence first, then the size.
    assert result["grass_variety"]["patch_px"] > 0
    assert GRASS_PATCH_SHARE - 0.04 < tall < GRASS_PATCH_SHARE + 0.05
    # The rest of the open land is the base grass.
    assert (m["grass"][open_] > 128).mean() > 1 - GRASS_PATCH_SHARE - 0.08


def test_patches_are_the_size_of_vanilla_patches(scene):
    _, m = scene
    lab, n = ndimage.label(m["meadow"] > 128)
    sizes = np.bincount(lab.ravel())[1:] * CELL * CELL
    s = np.sort(sizes)
    c = np.cumsum(s)
    median_ha = s[np.searchsorted(c, c[-1] / 2)] / 1e4
    # Everon and Arland: area-weighted median 0.6-1.0 ha, p25-p75 0.2-2.3 ha.
    assert n >= 10
    assert 0.3 < median_ha < 2.0, median_ha


def test_the_masks_still_sum_to_255_on_land(scene, tmp_path_factory):
    result, _ = scene
    total = sum(np.asarray(Image.open(p), dtype=np.int32) for p in result["masks"].values()
                if p.endswith(".png") and "/surface_" in p.replace("\\", "/")
                and not p.endswith("preview.png"))
    c0, r0, c1, r1 = LAKE
    land = np.ones((H, W), bool)
    land[r0 - 2:r1 + 2, c0 - 2:c1 + 2] = False
    assert (total[land] == 255).all()


@pytest.mark.parametrize("box", [RESIDENTIAL, PARK, PASTURE, AIRFIELD],
                         ids=["residential", "park", "pasture", "airfield"])
def test_no_patch_on_grass_kept_short(scene, box):
    _, m = scene
    assert _box(m["meadow"], box).max() == 0
    assert _box(m["grass"], box).min() == 255


def test_no_patch_on_water(scene):
    _, m = scene
    assert _box(m["meadow"], LAKE, inset=2).max() == 0


def test_a_ley_parcel_is_tall_grass(scene):
    """#543: the tallest base-game grass, MountainGrass_01 (the fell
    surface, 0.7 m), not Grass_03 (0.1-0.6 m), which next to the base grass
    (0.05-0.45 m) could not be told apart."""
    _, m = scene
    assert _box(m["fell"], LEY).min() == 255
    assert _box(m["meadow"], LEY).max() == 0


def test_a_pasture_parcel_is_not(scene):
    """The control beside the ley parcel: same source, grazed."""
    _, m = scene
    assert _box(m["grass"], PASTURE).min() == 255


def test_the_same_input_gives_the_same_map(scene, tmp_path):
    _, m = scene
    _, again = _run(tmp_path, _scene())
    assert np.array_equal(m["meadow"], again["meadow"])


def test_turned_off_there_are_no_patches(tmp_path):
    result, m = _run(tmp_path, _scene(), grass_variety=False)
    assert result["grass_variety"]["patch_px"] == 0
    # The ley parcel is tall grass by its source, not by the noise.
    assert _box(m["fell"], LEY).min() == 255
    assert m["meadow"].max() == 0


def test_the_noise_is_anchored_to_the_ground():
    """A patch stays where it is when the raster is cut differently: the noise
    is a function of the projected metres, not of the pixel."""
    bounds = (500_000.0, 6_400_000.0, 502_000.0, 6_402_000.0)
    xs, ys = raster_axes_m(bounds, 1000, 1000, 2.0)
    whole = value_noise(xs, ys, 140.0, "t")
    inner_bounds = (500_400.0, 6_400_000.0, 501_400.0, 6_401_600.0)
    xi, yi = raster_axes_m(inner_bounds, 500, 800, 2.0)
    part = value_noise(xi, yi, 140.0, "t")
    np.testing.assert_allclose(part, whole[200:1000, 200:700], atol=1e-6)
    # And it is not constant.
    assert whole.std() > 0.1


# --- the dry slopes ------------------------------------------------------------------

def _tilted(deg, facing):
    """A plane sloping ``deg`` with its downhill side to ``facing``."""
    rise = math.tan(math.radians(deg)) * CELL
    rows, cols = np.mgrid[0:H + 1, 0:W + 1].astype(np.float32)
    # Row 0 is the north edge, so the ground falls to the south when it drops
    # with the row.
    along = {"south": -rows, "north": rows, "east": -cols, "west": cols}[facing]
    return (500.0 + along * rise).astype(np.float32)


@pytest.mark.parametrize("deg,facing,dry", [
    (18, "south", True),
    (18, "north", False),   # the mirrored control
    (18, "east", False),
    (8, "south", False),
    (0, "south", False),
])
def test_dry_grass_on_sunny_slopes_only(tmp_path, deg, facing, dry):
    result, m = _run(tmp_path, _osm(), elevation=_tilted(deg, facing))
    mid = m["fell"][100:-100, 100:-100]
    if dry:
        assert result["grass_variety"]["dry_slope_px"] > 0
        assert mid.min() == 255
    else:
        assert mid.max() == 0


def test_dry_slope_weight_starts_at_the_threshold():
    below = dry_slope_weight(_tilted(DRY_SLOPE_DEG - 1, "south")[:200, :200], CELL)
    above = dry_slope_weight(_tilted(DRY_SLOPE_DEG + 3, "south")[:200, :200], CELL)
    assert below[50:-50, 50:-50].max() == 0
    assert above[50:-50, 50:-50].min() == 1


def test_no_dry_grass_on_the_road_bed_earthworks(tmp_path):
    """#434: an embankment the road bed built is not a hillside."""
    bed = np.zeros((H + 1, W + 1), bool)
    bed[400:600, :] = True
    _, m = _run(tmp_path, _osm(), elevation=_tilted(18, "south"), road_bed_reshaped=bed)
    assert m["fell"][420:580, 100:-100].max() == 0
    assert m["fell"][100:300, 100:-100].min() == 255


def test_no_dry_grass_on_grass_kept_short(tmp_path):
    osm = _osm(land_use=_fc([_rect(*RESIDENTIAL, {"type": "residential"})]))
    _, m = _run(tmp_path, osm, elevation=_tilted(18, "south"))
    assert _box(m["fell"], RESIDENTIAL).max() == 0
    assert _box(m["grass"], RESIDENTIAL).min() == 255


# --- the block limit -----------------------------------------------------------------

def test_an_optional_grass_gives_way_in_a_full_block():
    """Five surfaces in the left block already: a patch may not add a sixth
    there, but it may go where its surface already is (the middle block) and
    where there is room (the right block)."""
    from services.surface_mask_generator import _room_in_blocks

    b = 32
    one = np.zeros((b, 3 * b), np.float32)

    def block(i):
        m = one.copy()
        m[:, i * b:(i + 1) * b] = 1.0
        return m

    present = [block(0) for _ in range(5)] + [block(1) for _ in range(5)]
    meadow = block(1)
    patch = np.ones_like(one)
    (room,) = _room_in_blocks(present, [(patch, meadow)])
    assert not room[:, :b].any()
    assert room[:, b:].all()
    # A second addition counts the first one's room as taken.
    (first, second) = _room_in_blocks(present[:4], [(block(0), one), (block(0), one)])
    assert first[:, :b].all() and not second[:, :b].any()


@pytest.mark.parametrize("fourth", ["heath", "fell"])
def test_patches_add_no_block_over_the_limit(tmp_path, fourth):
    """A band of blocks already holding five surfaces (four land covers in
    thin strips, and the grass between them) across the whole map: the
    patches stay out of it, so the block merge has nothing more to do. With
    a fell strip the band holds a surface the dry slopes paint, which counts
    like any other."""
    r0 = 19 * 32  # one row of blocks
    strips = [_rect(0, r0 + 2 + 7 * i, W, r0 + 6 + 7 * i, {"type": t})
              for i, t in enumerate(("farmland", "bare_rock", "beach", fourth))]
    osm = _osm(land_use=_fc(strips))
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    on, m = _run(tmp_path / "on", osm)
    off, _ = _run(tmp_path / "off", osm, grass_variety=False)
    # Presence: the patches are on the map, and the band is full.
    assert on["grass_variety"]["patch_px"] > 0
    assert off["block_saturation"]["violations_before_merge"] == 0
    assert m["meadow"][r0:r0 + 32].max() == 0
    assert on["block_saturation"]["violations_before_merge"] == 0


def test_a_ley_parcel_gives_way_in_a_full_block(tmp_path):
    """A ley parcel is tall grass, but it is grass: where it crosses a band of
    blocks already holding five surfaces it stays the base there, and is
    tall above and below the band."""
    r0 = 19 * 32
    strips = [_rect(0, r0 + 2 + 7 * i, W, r0 + 6 + 7 * i, {"type": t})
              for i, t in enumerate(("bare_rock", "beach", "heath"))]
    bog = _rect(0, r0 + 23, W, r0 + 27, {"water_type": "wetland", "wetland": "bog"})
    # (No farmland strip: a parcel claims the field under it. No fell strip:
    # since #543 the ley parcel paints the fell surface, so a fell strip
    # would make room for it. No forest strip: a parcel clears the forest
    # under it, which makes room too. A bog stays under the parcel.)
    ley = _rect(450, r0 - 150, 560, r0 + 180, {"type": "sjv_parcel_grass", "crop_group": "ley"})
    osm = _osm(land_use=_fc(strips), water=_fc([bog]), fields=_fc([ley]))
    result, m = _run(tmp_path, osm, grass_variety=False)
    # Presence: the band holds the bog under the parcel too.
    assert m["wetland"][r0 + 24, 470:540].min() > 0
    assert m["fell"][r0 - 130:r0 - 20, 470:540].min() == 255
    assert m["fell"][r0 + 60:r0 + 160, 470:540].min() == 255
    assert m["fell"][r0:r0 + 32].max() == 0
    assert result["block_saturation"]["violations_before_merge"] == 0


def test_the_road_zone_stays_short_grass(tmp_path):
    """#453 paints the road zone (the road, its bed and the grass strip) as a
    mown Grass_02 verge. Neither a tall-grass patch nor a ley parcel reaches
    into it: the road runs right across the map and through the ley parcel."""
    from services.road_processor import classify_road_features
    from services.surface_mask_generator import road_margin_width_m
    row = 500
    road = {"type": "Feature", "properties": {"highway": "tertiary", "osm_id": 7},
            "geometry": {"type": "LineString",
                         "coordinates": [[_lng(0), _lat(row)], [_lng(W), _lat(row)]]}}
    roads = classify_road_features(_fc([road]), None, "SE", None)
    road = roads["features"][0]
    osm = _scene()
    osm["roads"] = roads
    result, m = _run(tmp_path, osm)
    half = int(road_margin_width_m(road) / 2 / CELL)
    assert half >= 3
    zone = slice(row - half + 1, row + half)
    assert m["meadow"][zone].max() == 0
    assert m["fell"][zone].max() == 0
    # The control: the ley parcel is tall just beyond the zone, and patches
    # still cover open grass elsewhere along the road.
    assert m["fell"][row + half + 10, 470:530].min() == 255
    assert (m["meadow"][row - 60:row - 20] > 128).any()
    assert result["grass_variety"]["patch_px"] > 0
