"""#450: the crop varied between fields.

The base game has two crop plants, standing wheat (Crop_Field_01) and cut
stubble (Crop_Field_02). Owner, 2026-12-13: each grain field is one or the
other, about 30 % cut, chosen per field so the same input gives the same map;
row crops stay stubble; the crop code only decides crop against row crop.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from config.enfusion import SURFACE_MATERIAL_MAP
from config.surfaces import CROP_CUT_SHARE, CROP_EDGE_PX
from services.crop_stage import field_key, is_cut, stage, staged
from services.surface_mask_generator import generate_surface_masks

CELL = 2.0
W = H = 480
SIZE_M = W * CELL
BOUNDS = (15.0, 58.0, 15.0 + SIZE_M / (111320 * math.cos(math.radians(58.0))), 58.0 + SIZE_M / 111320)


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


# A 6 x 6 grid of fields, 76 px (152 m) apart, each 44 px (88 m) across.
GRID = [(20 + 76 * i, 20 + 76 * j) for j in range(6) for i in range(6)]


def _cell(c, r, inset=10):
    return slice(r + inset, r + 44 - inset), slice(c + inset, c + 44 - inset)


def _run(tmp_path, land_use=(), fields=()):
    osm = {"roads": _fc([]), "water": _fc([]), "forests": _fc([]), "buildings": _fc([]),
           "land_use": _fc(list(land_use)), "fields": _fc(list(fields))}
    result = generate_surface_masks(
        elevation=np.full((H + 1, W + 1), 50.0, dtype=np.float32), osm_data=osm,
        bounds=BOUNDS, cell_size_m=CELL, output_dir=tmp_path, country_code="SE",
        heightmap_dimensions=(W, H), grass_variety=False,
    )
    masks = {}
    for s in ("crop", "row_crop", "grass"):
        p = tmp_path / f"surface_{s}.png"
        masks[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                    else np.zeros((H, W), dtype=np.int32))
    return result, masks


def _farmland(i, c, r, kind="farmland"):
    return _rect(c, r, c + 44, r + 44, {"type": kind, "osm_id": str(1000 + i)})


def test_the_two_vanilla_crop_plants():
    assert SURFACE_MATERIAL_MAP["crop"].endswith("/Crop_Field_01.emat")
    assert SURFACE_MATERIAL_MAP["row_crop"].endswith("/Crop_Field_02.emat")


def test_about_the_share_of_fields_are_cut():
    cut = [is_cut({"properties": {"osm_id": str(i)}}) for i in range(4000)]
    assert CROP_CUT_SHARE - 0.03 < np.mean(cut) < CROP_CUT_SHARE + 0.03


def test_the_key_is_the_id_else_the_outline():
    a = _farmland(1, 20, 20)
    assert field_key(a) == "osm_id:1001"
    parcel = _rect(20, 20, 64, 64, {"type": "sjv_parcel_crop", "crop_group": "cereal"})
    moved = _rect(100, 20, 144, 64, {"type": "sjv_parcel_crop", "crop_group": "cereal"})
    assert field_key(parcel).startswith("at:")
    assert field_key(parcel) == field_key(_rect(20, 20, 64, 64, {"type": "sjv_parcel_crop"}))
    assert field_key(parcel) != field_key(moved)


@pytest.fixture(scope="module")
def farmland_grid(tmp_path_factory):
    land = [_farmland(i, c, r) for i, (c, r) in enumerate(GRID)]
    return land, _run(tmp_path_factory.mktemp("grid"), land_use=land)


def test_each_field_is_standing_or_cut_whole(farmland_grid):
    land, (result, m) = farmland_grid
    kinds = []
    for f, (c, r) in zip(land, GRID):
        cell = _cell(c, r)
        if is_cut(f):
            assert m["row_crop"][cell].min() > 100 and m["crop"][cell].max() == 0
            kinds.append("cut")
        else:
            assert m["crop"][cell].min() > 100 and m["row_crop"][cell].max() == 0
            kinds.append("standing")
    # Presence: the grid holds both, so neighbours differ somewhere.
    assert "cut" in kinds and "standing" in kinds
    st = result["crop_stage"]
    assert st["cut"] == kinds.count("cut") and st["tall"] == kinds.count("standing")


def test_the_same_input_gives_the_same_map(farmland_grid, tmp_path):
    land, (_, m) = farmland_grid
    _, again = _run(tmp_path, land_use=land)
    assert np.array_equal(m["row_crop"], again["row_crop"])


@pytest.mark.parametrize("kind", ["farmyard", "orchard", "allotments"])
def test_only_fields_are_staged(tmp_path, kind):
    """A farmyard, an orchard or allotments paint as before, whatever their id."""
    land = [_farmland(i, c, r, kind=kind) for i, (c, r) in enumerate(GRID)]
    assert any(is_cut(f) for f in land)
    result, m = _run(tmp_path, land_use=land)
    assert m["row_crop"].max() == 0
    assert result["crop_stage"] == {"tall": 0, "cut": 0}


def test_jordbruksverket_crop_parcels_are_staged_by_their_outline(tmp_path):
    parcels = [_rect(c, r, c + 44, r + 44, {"type": "sjv_parcel_crop", "crop_group": "cereal"})
               for c, r in GRID]
    cut = [is_cut(p) for p in parcels]
    assert any(cut) and not all(cut)
    result, m = _run(tmp_path, fields=parcels)
    for p, (c, r) in zip(parcels, GRID):
        stage = "row_crop" if is_cut(p) else "crop"
        assert m[stage][_cell(c, r)].min() > 100
    assert result["crop_stage"]["cut"] == sum(cut)


def test_a_row_crop_parcel_stays_stubble(tmp_path):
    parcels = [_rect(c, r, c + 44, r + 44, {"type": "sjv_parcel_row_crop", "crop_group": "row_crop"})
               for c, r in GRID]
    _, m = _run(tmp_path, fields=parcels)
    for c, r in GRID:
        assert m["row_crop"][_cell(c, r)].min() > 100
    assert m["crop"].max() == 0


def test_a_parcel_decides_over_cut_farmland(tmp_path):
    """Farmland that drew "cut", under a standing crop parcel: the parcel says
    what the ground is (#394 C2's precedence holds)."""
    land = [f for f in (_farmland(i, 0, 0) for i in range(200)) if is_cut(f)][:1]
    land = [_rect(20, 20, 64, 64, land[0]["properties"])]
    parcel = next(p for p in (
        _rect(20, 20, 64, 64, {"type": "sjv_parcel_crop", "crop_group": "cereal", "osm_id": str(i)})
        for i in range(200)) if not is_cut(p))
    _, m = _run(tmp_path, land_use=land, fields=[parcel])
    assert m["crop"][_cell(20, 20)].min() > 100
    assert m["row_crop"][_cell(20, 20)].max() == 0


def test_the_features_keep_their_types():
    """Only the copies the masks rasterise are retyped: the forest edges,
    the stones and the setup guide read the features as fetched."""
    land = _fc([_farmland(i, c, r) for i, (c, r) in enumerate(GRID)])
    before = [f["properties"]["type"] for f in land["features"]]
    copy, counts = staged(land, {"farmland": "farmland_cut"})
    assert [f["properties"]["type"] for f in land["features"]] == before
    assert sum(f["properties"]["type"] == "farmland_cut" for f in copy["features"]) == counts["cut"] > 0
    assert counts["tall"] > 0
    # A standing field's copy is the feature as it was: nothing tags it.
    assert all(c == f for c, f in zip(copy["features"], land["features"])
               if c["properties"]["type"] == "farmland")
    assert sum(counts.values()) == len(GRID)


# ---------------------------------------------------------------------------
# #481/#543: tall or cut, per field. #543 (owner, 2026-12-16) dropped #481's
# medium stage: every standing field is tall, at full weight; 30 % stay cut,
# the same fields #450 chose. One draw per field.
# ---------------------------------------------------------------------------
def test_the_shares_of_tall_and_cut():
    stages = [stage({"properties": {"osm_id": str(i)}}) for i in range(6000)]
    assert set(stages) == {"tall", "cut"}
    share = stages.count("cut") / len(stages)
    assert abs(share - CROP_CUT_SHARE) < 0.03


def test_the_cut_fields_are_still_the_ones_450_chose():
    for i in range(2000):
        f = {"properties": {"osm_id": str(i)}}
        assert (stage(f) == "cut") == is_cut(f)


def test_a_field_keeps_its_stage_whatever_else_is_on_the_map():
    f = {"properties": {"osm_id": "4711"}}
    assert {stage(f) for _ in range(5)} == {stage({"properties": {"osm_id": "4711"}})}


def test_every_standing_field_is_full_weight_cut_fields_stubble(farmland_grid):
    land, (result, m) = farmland_grid
    seen = set()
    for f, (c, r) in zip(land, GRID):
        cell, s = _cell(c, r), stage(f)
        seen.add(s)
        if s == "tall":
            assert m["crop"][cell].min() == 255
        else:
            assert m["row_crop"][cell].min() == 255
    # Presence: the grid holds both, so the guards above were exercised.
    assert seen == {"tall", "cut"}
    st = result["crop_stage"]
    assert st == {k: sum(stage(f) == k for f in land) for k in ("tall", "cut")}


def test_jordbruksverket_standing_parcels_are_full_weight(tmp_path):
    parcels = [_rect(c, r, c + 44, r + 44, {"type": "sjv_parcel_crop", "crop_group": "cereal"})
               for c, r in GRID]
    stages = [stage(p) for p in parcels]
    assert "tall" in stages
    _, m = _run(tmp_path, fields=parcels)
    for s, (c, r) in zip(stages, GRID):
        if s == "tall":
            assert m["crop"][_cell(c, r)].min() == 255


def test_a_field_is_full_weight_close_to_its_edge(farmland_grid):
    """#543: the edge fades over CROP_EDGE_PX, not a 16 m strip. Everon's
    wheat is at full weight on 97 % of its texels."""
    land, (_, m) = farmland_grid
    assert CROP_EDGE_PX <= 3
    checked = 0
    for f, (c, r) in zip(land, GRID):
        if stage(f) != "tall":
            continue
        # 4 px (8 m) in from the outline, whatever the constant says: the old
        # 8 px fade left 158/255 there.
        assert m["crop"][_cell(c, r, inset=4)].min() == 255
        checked += 1
    assert checked
