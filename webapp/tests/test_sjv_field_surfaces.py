"""
Jordbruksverket's fields paint the crop surfaces of a Swedish map (#394 C2).

Owner, 2026-12-12: two field materials and grass. Crop_Field_01 (``crop``) for
cereal, oilseed and pulses, Crop_Field_02 (``row_crop``) for row crops,
vegetables, orchards and energy wood, the base grass for ley, fallow, pasture
and meadow. SJV adds fields where Marktäcke/OSM has none and reclassifies the
farmland they did map: a crop parcel decides over its field block, a block
over the mapped farmland. An unknown crop code paints the generic field.

Every override test first asserts what the cell is without the fields.
"""

from __future__ import annotations

import asyncio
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
    SURFACE_IMPORT_ORDER,
    SURFACE_MATERIAL_ALTERNATIVES,
    SURFACE_MATERIAL_MAP,
    surface_material_resource,
)
from config.jordbruksverket import FIELD_TYPES  # noqa: E402
from config.surfaces import LAND_COVER_GRASS, LAND_COVER_SURFACES  # noqa: E402
from services.jordbruksverket import (  # noqa: E402
    field_features,
    fields_summary,
    normalise,
)
from services.surface_mask_generator import (  # noqa: E402
    field_surfaces,
    generate_surface_masks,
)

FIXTURE = WEBAPP_DIR / "tests" / "fixtures" / "sjv_fields_uppsala.json"


# --- the owner's mapping ------------------------------------------------------

def test_row_crop_is_crop_field_02():
    assert SURFACE_MATERIAL_MAP["crop"].endswith("/Crop_Field_01.emat")
    assert SURFACE_MATERIAL_MAP["row_crop"].endswith("/Crop_Field_02.emat")
    assert surface_material_resource(SURFACE_MATERIAL_MAP["row_crop"]) == (
        "{59140E36E609115B}Terrains/Common/Surfaces/Crop_Field_02.emat"
    )
    # The import order keeps the two fields together, among the dirt types.
    i = SURFACE_IMPORT_ORDER.index("crop")
    assert SURFACE_IMPORT_ORDER[i + 1] == "row_crop"
    # Crop_Field_02 is no longer offered as crop's swap: it is its own surface.
    assert not any("Crop_Field_02" in a for a in SURFACE_MATERIAL_ALTERNATIVES["crop"])


def test_every_field_type_is_painted_or_grass():
    for t in FIELD_TYPES:
        assert (t in LAND_COVER_SURFACES) != (t in LAND_COVER_GRASS), t
    assert LAND_COVER_SURFACES["sjv_parcel_crop"] == "crop"
    assert LAND_COVER_SURFACES["sjv_parcel_row_crop"] == "row_crop"
    assert "sjv_parcel_grass" in LAND_COVER_GRASS


def _parcel(code, group):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
            "properties": {"crop_code": code, "crop_group": group, "grass": False,
                           "sjv": {"grdkod_mar": code, "secret": 1}}}


def _block(land):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
            "properties": {"land_type": land, "sjv": {"agoslag": "x"}}}


@pytest.mark.parametrize("code, group, expected", [
    (4, "cereal", "sjv_parcel_crop"),
    (85, "oilseed", "sjv_parcel_crop"),
    (30, "pulse", "sjv_parcel_crop"),
    (46, "row_crop", "sjv_parcel_row_crop"),      # sugar beet
    (737, "horticulture", "sjv_parcel_row_crop"),
    (700, "orchard", "sjv_parcel_row_crop"),
    (65, "energy_wood", "sjv_parcel_row_crop"),   # Salix
    (49, "ley", "sjv_parcel_grass"),
    (60, "fallow", "sjv_parcel_grass"),
    (52, "pasture", "sjv_parcel_grass"),
    (53, "meadow", "sjv_parcel_grass"),
    (999, "unknown", "sjv_parcel_crop"),          # not in the list: the generic field
])
def test_parcel_type_by_crop_group(code, group, expected):
    fc = field_features({"parcel": [_parcel(code, group)]})
    assert fc["features"][0]["properties"]["type"] == expected


@pytest.mark.parametrize("land, expected", [
    ("arable", "sjv_block_crop"),
    ("permanent_crop", "sjv_block_row_crop"),
    ("pasture", "sjv_block_grass"),
    ("permanent_grass", "sjv_block_grass"),
])
def test_block_type_by_land_type(land, expected):
    fc = field_features({"block": [_block(land)]})
    assert fc["features"][0]["properties"]["type"] == expected


@pytest.mark.parametrize("land", ["wetland", "unknown"])
def test_wetland_and_unknown_blocks_claim_nothing(land):
    """Söderslätt had 10 "Våtmark" and one "Okänt" block; painting them
    as crop put fields on wetland."""
    assert field_features({"block": [_block(land), _block("arable")]})["features"][0][
        "properties"]["land_type"] == "arable"
    assert len(field_features({"block": [_block(land)]})["features"]) == 0


def test_vatmark_is_a_known_land_type():
    sjv = normalise({"block": [{"type": "Feature", "geometry": _block("x")["geometry"],
                                "properties": {"agoslag": "Våtmark"}}]})
    assert sjv["block"][0]["properties"]["land_type"] == "wetland"
    assert sjv["unknown_land_types"] == {}


def test_meadow_inventory_is_grass_block():
    fc = field_features({"meadow": [{"type": "Feature", "geometry": _block("x")["geometry"],
                                     "properties": {"habitat": "Fuktäng"}}]})
    assert fc["features"][0]["properties"]["type"] == "sjv_block_grass"


def test_raw_sjv_properties_are_dropped():
    props = field_features({"parcel": [_parcel(4, "cereal")]})["features"][0]["properties"]
    assert "sjv" not in props
    assert props["crop_code"] == 4 and props["source"] == "Jordbruksverket"


def test_live_fixture_types_and_summary():
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    sjv = normalise({k: raw[k]["features"] for k in ("block", "parcel", "meadow")})
    sjv["status"] = {"fetched": True, "failed_layers": []}
    fc = field_features(sjv)
    assert len(fc["features"]) == 20 + 33 + 7
    assert {f["properties"]["type"] for f in fc["features"]} <= FIELD_TYPES
    summary = fields_summary(sjv)
    assert summary["counts"] == {"block": 33, "parcel": 20, "meadow": 7}
    assert sum(summary["by_type"].values()) == 60
    assert summary["unknown_crop_codes"] == {}


def test_soderslatt_codes_74_and_82_are_known():
    """74 Grönsaksodling (JO0104 2025) and 82 Våtmark (Bilaga 1) came out as
    unknown on the Söderslätt run."""
    from services.jordbruksverket import crop_group

    assert crop_group(74) == "horticulture"
    assert crop_group(82) == "wetland"
    sjv = normalise({"parcel": [
        {"type": "Feature", "geometry": _parcel(1, "x")["geometry"], "properties": {"grdkod_mar": c}}
        for c in (74, 82)
    ]})
    assert sjv["unknown_crop_codes"] == {}
    fc = field_features(sjv)
    # The vegetable parcel is row_crop; the wetland parcel claims nothing.
    assert [f["properties"]["type"] for f in fc["features"]] == ["sjv_parcel_row_crop"]


def test_unknown_codes_are_counted_in_the_summary():
    sjv = normalise({"parcel": [
        {"type": "Feature", "geometry": _parcel(1, "x")["geometry"], "properties": {"grdkod_mar": 999}},
        {"type": "Feature", "geometry": _parcel(1, "x")["geometry"], "properties": {"grdkod_mar": 999}},
    ]})
    summary = fields_summary(sjv)
    assert summary["unknown_crop_codes"] == {"999": 2}
    assert summary["by_type"] == {"sjv_parcel_crop": 2}


def test_no_fields_no_summary():
    assert fields_summary(None) is None


# --- precedence on the raster -------------------------------------------------

BOUNDS = (15.0, 58.0, 15.01, 58.005)
W, H = 320, 160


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


def _farmland(c0, r0, c1, r1):
    m = np.zeros((H, W), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


def test_without_fields_the_farmland_is_unchanged():
    farm = _farmland(10, 10, 100, 100)
    for fields in (None, _fc([])):
        crop, row = field_surfaces(farm, fields, BOUNDS, W, H)
        assert np.array_equal(crop, farm)
        assert not row.any()


def test_a_ley_parcel_takes_mapped_farmland_back_to_grass():
    farm = _farmland(10, 10, 100, 100)
    assert farm[50, 50]  # presence: crop without the fields
    crop, _ = field_surfaces(farm, _fc([_rect(30, 30, 70, 70, {"type": "sjv_parcel_grass"})]),
                             BOUNDS, W, H)
    assert not crop[50, 50]
    assert crop[15, 15]  # the rest of the mapped field stays


def test_a_parcel_beats_its_block_both_ways():
    # Ley in an arable block, and cereal in a pasture block.
    fields = _fc([
        _rect(10, 10, 100, 100, {"type": "sjv_block_crop"}),
        _rect(30, 30, 70, 70, {"type": "sjv_parcel_grass"}),
        _rect(150, 10, 240, 100, {"type": "sjv_block_grass"}),
        _rect(170, 30, 210, 70, {"type": "sjv_parcel_crop"}),
    ])
    no_farm = np.zeros((H, W), dtype=bool)
    crop, _ = field_surfaces(no_farm, fields, BOUNDS, W, H)
    assert crop[15, 15] and not crop[50, 50]
    assert crop[50, 190] and not crop[15, 155]


def test_a_pasture_block_takes_mapped_farmland_away():
    farm = _farmland(150, 10, 240, 100)
    crop, _ = field_surfaces(farm, _fc([_rect(150, 10, 240, 100, {"type": "sjv_block_grass"})]),
                             BOUNDS, W, H)
    assert farm[50, 190] and not crop[50, 190]


def test_a_block_nobody_mapped_adds_a_field():
    no_farm = np.zeros((H, W), dtype=bool)
    crop, row = field_surfaces(no_farm, _fc([
        _rect(10, 10, 100, 100, {"type": "sjv_block_crop"}),
        _rect(150, 10, 240, 100, {"type": "sjv_block_row_crop"}),
    ]), BOUNDS, W, H)
    assert crop[50, 50] and not row[50, 50]
    assert row[50, 190] and not crop[50, 190]


def test_a_row_crop_parcel_in_an_arable_block_is_row_crop():
    crop, row = field_surfaces(np.zeros((H, W), dtype=bool), _fc([
        _rect(10, 10, 100, 100, {"type": "sjv_block_crop"}),
        _rect(30, 30, 70, 70, {"type": "sjv_parcel_row_crop"}),
    ]), BOUNDS, W, H)
    assert row[50, 50] and not crop[50, 50]
    assert crop[15, 15] and not row[15, 15]


def test_farmland_outside_every_field_stays():
    farm = _farmland(250, 10, 310, 100)
    crop, _ = field_surfaces(farm, _fc([_rect(10, 10, 100, 100, {"type": "sjv_block_grass"})]),
                             BOUNDS, W, H)
    assert crop[50, 280]


# --- the generator --------------------------------------------------------------

def _run(tmp_path, fields=None, forests=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = {"roads": _fc([]), "water": _fc([]), "forests": _fc(list(forests)),
            "land_use": _fc([_rect(10, 10, 300, 150, {"type": "farmland"})]),
            "buildings": _fc([])}
    if fields is not None:
        data["fields"] = fields
    result = generate_surface_masks(
        elevation=np.full((H + 1, W + 1), 50.0, dtype=np.float32), osm_data=data,
        bounds=BOUNDS, cell_size_m=2.0, output_dir=tmp_path, country_code="SE",
        heightmap_dimensions=(W, H),
    )
    masks = {
        n: np.asarray(Image.open(tmp_path / f"surface_{n}.png"), dtype=np.int32)
        if (tmp_path / f"surface_{n}.png").exists() else np.zeros((H, W), dtype=np.int32)
        for n in SURFACE_MATERIAL_MAP
    }
    return result, masks


def test_generator_without_fields_matches_empty_fields(tmp_path):
    _, a = _run(tmp_path / "a")
    _, b = _run(tmp_path / "b", fields=_fc([]))
    for n in a:
        assert np.array_equal(a[n], b[n]), n


def test_generator_paints_row_crop_and_grass(tmp_path):
    _, before = _run(tmp_path / "before")
    assert before["crop"][80, 60] > 128 and before["crop"][80, 220] > 128  # presence
    _, after = _run(tmp_path / "after", fields=_fc([
        _rect(20, 20, 120, 140, {"type": "sjv_parcel_row_crop"}),
        _rect(180, 20, 280, 140, {"type": "sjv_parcel_grass"}),
    ]))
    assert after["row_crop"][80, 60] > 128 and after["crop"][80, 60] == 0
    assert after["grass"][80, 230] == 255 and after["crop"][80, 230] == 0
    total = sum(after.values())
    assert (total[total > 0] == 255).all()


def test_sjv_grass_leaves_a_forest_alone(tmp_path):
    forest = _rect(180, 20, 280, 140, {"type": "forest", "leaf_type": "broadleaved"})
    _, before = _run(tmp_path / "before", forests=[forest])
    _, after = _run(tmp_path / "after", forests=[forest],
                    fields=_fc([_rect(180, 20, 280, 140, {"type": "sjv_block_grass"})]))
    assert before["forest_floor"][80, 230] > 0
    assert after["forest_floor"][80, 230] >= before["forest_floor"][80, 230]


# --- the pipeline -----------------------------------------------------------------

class _Job:
    def __init__(self):
        self.feature_sources = {}
        self.fields_summary = None
        self.logs = []
        self.degradations = []

    def add_log(self, msg, level="info"):
        self.logs.append(msg)


def _sjv():
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    out = normalise({k: raw[k]["features"] for k in ("block", "parcel", "meadow")})
    out["status"] = {"fetched": True, "failed_layers": []}
    return out


def test_attach_fields(tmp_path):
    from services.map_generator import _attach_fields

    job, result = _Job(), {}
    _attach_fields(result, _sjv(), tmp_path, job)
    assert len(result["fields"]["features"]) == 60
    assert "summary" not in result["fields"]
    assert (tmp_path / "osm_fields.geojson").exists()
    assert job.feature_sources["fields"] == "Jordbruksverket"
    assert job.fields_summary["counts"]["parcel"] == 20


def test_attach_nothing_when_the_fetch_failed(tmp_path):
    from services.map_generator import _attach_fields

    job, result = _Job(), {}
    _attach_fields(result, None, tmp_path, job)
    assert "fields" not in result and job.fields_summary is None
    assert not (tmp_path / "osm_fields.geojson").exists()


@pytest.mark.parametrize("country, lantmateriet, fetched", [
    ("SE", True, True), ("SE", False, True), ("NO", False, False),
])
def test_every_swedish_map_fetches_the_fields(monkeypatch, tmp_path, country, lantmateriet, fetched):
    import services.jordbruksverket as sjv_mod
    import services.map_generator as mg
    from config.lantmateriet import LANTMATERIET_CONFIG

    calls = []

    async def fake_sjv(bbox, job=None, client=None):
        calls.append(bbox)
        return _sjv()

    async def fake_path(*a, **k):
        return {"land_use": _fc([])}

    monkeypatch.setattr(sjv_mod, "fetch_sjv_fields", fake_sjv)
    monkeypatch.setattr(mg, "_fetch_features_sweden", fake_path)
    monkeypatch.setattr(mg, "step_fetch_osm", fake_path)
    monkeypatch.setattr(LANTMATERIET_CONFIG, "has_credentials", lambda: lantmateriet)
    bbox = {"west": 17.62, "south": 59.81, "east": 17.65, "north": 59.83}
    job = _Job()
    out = asyncio.run(mg.step_fetch_features(bbox, country, tmp_path, job))
    assert bool(calls) == fetched
    assert ("fields" in out) == fetched
