"""
Unpainted ground (#688, #695).

The importer fills every pixel the masks leave short of 255 with the
default layer, the map's most common surface. On SE_632P0 that was
Crop_Field_01: standing wheat in a forest stream where the block merge had
taken the stream's gravel out of one 32-cell block (#688), and under every
lake, river area and the sea, which were left unpainted on purpose (#695).

Every test first shows the fixture has what the guard is about (the short
pixels, the gravel the merge would take, the water).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import surface_mask_generator as smg  # noqa: E402


def _blank(n=64):
    return np.zeros((n, n), dtype=np.uint8)


class TestFillUnpainted:
    def test_a_hole_takes_the_strongest_surface_of_its_block(self):
        pine, crop, gravel = _blank(), _blank(), _blank()
        pine[:32, :32] = 255
        pine[10:14, 10:14] = 0          # the merged-out stream bed: nothing
        crop[32:, :] = 255              # the map's default, in other blocks
        crop[:32, 32:] = 255
        masks = {"pine_floor": pine, "crop": crop, "gravel": gravel}
        total = sum(m.astype(int) for m in masks.values())
        assert (total[10:14, 10:14] == 0).all()                    # presence
        filled = smg.fill_unpainted(masks)
        assert filled == 16
        assert (pine[10:14, 10:14] == 255).all()
        assert (crop[:32, :32] == 0).all()

    def test_a_short_pixel_tops_up_its_strongest_counted_surface(self):
        grass, meadow, rock = _blank(), _blank(), _blank()
        grass[:32, :32] = 255
        meadow[:32, :32] = 0
        grass[5, 5], meadow[5, 5], rock[5, 5] = 50, 150, 0
        meadow[20, 20], grass[20, 20] = 255, 0                     # meadow counted
        masks = {"grass": grass, "meadow": meadow, "rock": rock}
        smg.fill_unpainted(masks)
        assert int(grass[5, 5]) + int(meadow[5, 5]) == 255
        assert meadow[5, 5] == 205 and grass[5, 5] == 50

    def test_no_block_gains_a_surface(self):
        rng = np.random.default_rng(4)
        masks = {n: rng.integers(0, 60, (64, 64), dtype=np.uint8)
                 for n in ("grass", "pine_floor", "rock", "dirt")}
        before = smg.check_block_saturation(masks)["block_max"] > smg.BLOCK_SURFACE_THRESHOLD
        assert smg.fill_unpainted(masks) > 0                       # presence: short pixels
        after = smg.check_block_saturation(masks)["block_max"] > smg.BLOCK_SURFACE_THRESHOLD
        assert (after <= before).all()
        assert (sum(m.astype(int) for m in masks.values()) == 255).all()


class TestMergeKeepsTheWetBed:
    def _block(self):
        """One block with six surfaces; the gravel (a stream bed) is the
        weakest by its maximum, so the merge would take it. No rock: it
        gives way to a bed (#878)."""
        names = ("grass", "pine_floor", "sand", "dirt", "meadow", "gravel")
        masks = {n: _blank(32) for n in names}
        for i, n in enumerate(names[:-1]):
            masks[n][i, :] = 255
        masks["gravel"][10:12, :] = 120
        wet = np.zeros((32, 32), dtype=bool)
        wet[10:12, :] = True
        return masks, wet

    def test_without_the_rule_the_gravel_goes(self):
        masks, _ = self._block()
        smg.auto_merge_violations(masks, default_surface="grass", bed=masks["gravel"] > 0)
        assert masks["gravel"].max() == 0                          # presence: #688 as it was

    def test_the_wet_bed_keeps_its_gravel(self):
        masks, wet = self._block()
        smg.auto_merge_violations(
            masks, default_surface="grass", bed=np.zeros_like(wet), wet_bed=wet,
        )
        assert masks["gravel"].max() == 120
        assert smg.check_block_saturation(masks)["violations"] == 0

    def test_a_road_beside_the_wet_bed_keeps_its_paint(self):
        masks, wet = self._block()
        masks["dirt"][3, :] = 30                       # a faint road: the weakest
        masks["meadow"][4, :] = 200
        smg.auto_merge_violations(
            masks, default_surface="grass", bed=np.zeros_like(wet), wet_bed=wet,
        )
        assert masks["dirt"].max() == 30
        assert masks["gravel"].max() == 120
        assert masks["meadow"].max() == 0              # a land cover went instead


W = H = 128
SBOX = (13.0, 55.0, 13.004, 55.0023)


def _lng(col):
    return SBOX[0] + col / W * (SBOX[2] - SBOX[0])


def _lat(row):
    return SBOX[3] - row / H * (SBOX[3] - SBOX[1])


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _rect(c0, r0, c1, r1, **props):
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _generate(tmp_path, water, land_use, forests=()):
    osm = {"roads": _fc(), "water": _fc(*water), "forests": _fc(*forests),
           "buildings": _fc(), "land_use": _fc(*land_use)}
    result = smg.generate_surface_masks(
        elevation=np.full((H, W), 50.0), osm_data=osm, bounds=SBOX,
        cell_size_m=2.0, output_dir=tmp_path, country_code="SE", grass_variety=False,
    )
    masks = {}
    for p in tmp_path.glob("surface_*.png"):
        if p.stem != "surface_preview":
            masks[p.stem.removeprefix("surface_")] = np.array(Image.open(p).convert("L"))
    return result, masks


class TestUnderWater:
    def test_the_lake_bed_is_gravel_and_no_crop_grows_there(self, tmp_path):
        lake = _rect(70, 20, 120, 110, natural="water", water_type="lake")
        field = _rect(0, 0, 60, 128, type="farmland")
        result, masks = _generate(tmp_path, [lake], [field])
        assert masks["crop"][64, 20] == 255                        # presence: the field
        assert result["coverage"]["recommended_default"] == "crop"  # presence: wheat default
        assert masks["gravel"][64, 95] == 255
        for name, array in masks.items():
            if name != "gravel":
                assert array[64, 95] == 0, name
        total = sum(a.astype(int) for a in masks.values())
        assert (total == 255).all(), "every pixel, land and water, sums to 255"

    def test_a_big_lake_does_not_make_gravel_the_default(self, tmp_path):
        lake = _rect(0, 0, 128, 90, natural="water", water_type="lake")
        field = _rect(0, 90, 128, 128, type="farmland")
        result, masks = _generate(tmp_path, [lake], [field])
        assert (masks["gravel"] > 128).mean() > 0.5                # presence: mostly bed
        assert result["coverage"]["recommended_default"] != "gravel"

    def test_no_forest_floor_grows_in_a_lake_on_a_forest_map(self, tmp_path):
        # #695: on the owner's maps the default layer was pine_floor and
        # 97-99.8 % of the lake water was that floor, whose clutter set
        # (spruce saplings, coppice, ferns, blueberry) stood in the water.
        lake = _rect(70, 20, 120, 110, natural="water", water_type="lake")
        pines = _rect(0, 0, 128, 128, natural="wood", leaf_type="needleleaved")
        result, masks = _generate(tmp_path, [lake], [], forests=[pines])
        assert masks["pine_floor"][64, 20] == 255                       # presence: the forest
        assert result["coverage"]["recommended_default"] == "pine_floor"
        inside = np.zeros((H, W), bool)
        inside[22:108, 72:118] = True
        assert (masks["gravel"][inside] == 255).all()
        assert (masks["pine_floor"][inside] == 0).all()
        total = sum(a.astype(int) for a in masks.values())
        assert (total == 255).all(), "nothing is left to the default layer"
