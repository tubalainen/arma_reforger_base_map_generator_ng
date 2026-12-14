"""#481: a field is cut in the masks exactly where the hay bales see it cut.

The masks are drawn from features projected into the terrain's CRS; the
project generator, which places the hay bales on the cut fields, reads the
lon/lat features. A Jordbruksverket parcel has no id, so its key is where its
outline lies: projected, that is another number, another draw and another
stage. Found on the owner's map: all 240 bales stood in standing wheat. The
key is stamped before the projection (crop_stage.with_field_keys).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.crop_stage import CUT, field_key, stage, with_field_keys  # noqa: E402
from services.heightmap_generator import project_features_to_terrain  # noqa: E402

LAT0, LON0 = 59.43, 13.31            # south-west corner, the owner's map's area
M_PER_DEG_LAT = 111320.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))
CELL = 2.0
N = 512                               # faces a side: 1024 m
BBOX = {"south": LAT0, "north": LAT0 + N * CELL / M_PER_DEG_LAT,
        "west": LON0, "east": LON0 + N * CELL / M_PER_DEG_LON}
SIDE = 200.0                          # a parcel's side; 4 x 4 of them
STEP = 240.0


def _ll(x, y):
    return [LON0 + x / M_PER_DEG_LON, LAT0 + y / M_PER_DEG_LAT]


def _parcels():
    out = []
    for i in range(4):
        for j in range(4):
            x0, y0 = 40.0 + i * STEP, 40.0 + j * STEP
            ring = [_ll(x0, y0), _ll(x0 + SIDE, y0), _ll(x0 + SIDE, y0 + SIDE),
                    _ll(x0, y0 + SIDE), _ll(x0, y0)]
            # Jordbruksverket's parcels carry no id: the key is the outline.
            out.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                        "properties": {"type": "sjv_parcel_crop", "source": "Jordbruksverket",
                                       "crop_group": "cereal"},
                        "centre": (x0 + SIDE / 2, y0 + SIDE / 2)})
    return out


def _transformer():
    tr = CoordinateTransformer(bbox=BBOX, crs="EPSG:3006")
    tr.set_terrain_size((N * CELL, N * CELL))
    return tr


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    from services.map_generator import step_generate_surface_masks

    parcels = _parcels()
    fields = {"type": "FeatureCollection",
              "features": [{k: v for k, v in p.items() if k != "centre"} for p in parcels]}
    track = {"type": "Feature", "properties": {"highway": "track", "surface": "dirt"},
             "geometry": {"type": "LineString", "coordinates": [_ll(10.0, 20.0), _ll(1010.0, 20.0)]}}
    empty = {"type": "FeatureCollection", "features": []}
    osm = {"fields": fields, "roads": {"type": "FeatureCollection", "features": [track]},
           "land_use": empty, "forests": empty, "water": empty, "buildings": empty}
    tr = _transformer()
    out = tmp_path_factory.mktemp("stage_proj")
    result = step_generate_surface_masks(
        elevation_array=np.full((N + 1, N + 1), 50.0, dtype=np.float32),
        osm_data=osm, bbox=BBOX, target_resolution=CELL, output_dir=out,
        primary_country="SE", heightmap_dimensions=(N, N), transformer=tr,
        building_features={"buildings": []},
    )
    masks = {name: np.asarray(Image.open(path), dtype=np.int32)
             for name, path in result["masks"].items() if name in ("crop", "row_crop")}
    return {"parcels": parcels, "fields": fields, "masks": masks, "tr": tr}


def _pixel(tr, masks, centre):
    lon, lat = _ll(*centre)
    x, y = tr._transformer_to_local.transform(lon, lat)
    minx, miny, maxx, maxy = tr.terrain_bounds_projected
    h, w = masks["crop"].shape
    return int((maxy - y) / (maxy - miny) * h), int((x - minx) / (maxx - minx) * w)


def test_a_projected_outline_has_another_key_unless_stamped(scene):
    """Why the stamp is needed, and that it works: the outline's mean moves
    with the projection; the stamped key does not."""
    tr, fields = scene["tr"], scene["fields"]
    plain = project_features_to_terrain(fields, tr)["features"]
    stamped = project_features_to_terrain(with_field_keys(fields), tr)["features"]
    for orig, p, s in zip(fields["features"], plain, stamped):
        assert field_key(p) != field_key(orig)
        assert field_key(s) == field_key(orig)
    assert "field_key" not in fields["features"][0]["properties"]   # the input is untouched


def test_the_masks_cut_the_fields_the_bales_see_cut(scene):
    """Each parcel's interior is stubble (row_crop) exactly when its lon/lat
    stage, the one the project generator places bales by, is cut."""
    masks, tr = scene["masks"], scene["tr"]
    stages = [stage(p) for p in scene["parcels"]]
    assert CUT in stages and any(s != CUT for s in stages)            # both occur
    for p, s in zip(scene["parcels"], stages):
        r, c = _pixel(tr, masks, p["centre"])
        row, crop = masks["row_crop"][r, c], masks["crop"][r, c]
        if s == CUT:
            assert row >= 250 and crop == 0, (field_key(p), row, crop)
        else:
            assert crop >= 200 and row == 0, (field_key(p), s, row, crop)
