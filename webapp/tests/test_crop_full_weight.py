"""#481: a field is painted at full weight, so its wheat stands tall.

The engine draws a surface's procedural plants (cp_wheat_01 on Crop_Field_01)
in proportion to the surface's layer weight. Fields used to be painted at 0.7
with grass in the other 0.3, and the wheat stood short and sparse; Everon's
fields are at full weight. Captured A/B on a copy of the owner's map
(SE_59N_13E): weight 178 short and sparse, weight 255 tall like Everon.

Each field is still one surface or the other, standing wheat (crop) or cut
stubble (row_crop), chosen per field (#450).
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

from config.surfaces import CROP_MEDIUM_WEIGHT  # noqa: E402
from services.crop_stage import stage  # noqa: E402
from services.surface_mask_generator import generate_surface_masks  # noqa: E402

BOUNDS = (15.0, 58.0, 15.008, 58.004)
W, H = 512, 448
# Eight fields, 50 x 50 px, in two rows; a track runs through the last one.
FIELDS = [(30 + 60 * k, 40, 80 + 60 * k, 90) for k in range(4)] + \
         [(30 + 60 * k, 200, 80 + 60 * k, 250) for k in range(4)]
TRACK_ROW = 225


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


def _osm() -> dict:
    c0, _, c1, _ = FIELDS[-1]
    track = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            [_lng(c0 - 10), _lat(TRACK_ROW)], [_lng(c1 + 10), _lat(TRACK_ROW)],
        ]},
        "properties": {"highway": "track", "osm_id": 9},
    }
    fields = [_rect(*f, {"type": "farmland", "osm_id": 1000 + i}) for i, f in enumerate(FIELDS)]
    return {
        "roads": _fc([track]), "forests": _fc([]), "land_use": _fc(fields),
        "water": _fc([]), "buildings": _fc([]),
    }


def _masks(out: Path) -> dict:
    generate_surface_masks(
        elevation=np.full((H, W), 100.0, dtype=np.float32), osm_data=_osm(), bounds=BOUNDS,
        cell_size_m=1.0, output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
        grass_variety=False,
    )
    loaded = {}
    for s in ("grass", "meadow", "crop", "row_crop", "gravel", "dirt"):
        p = out / f"surface_{s}.png"
        loaded[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                     else np.zeros((H, W), dtype=np.int32))
    return loaded


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return _masks(tmp_path_factory.mktemp("a")), _masks(tmp_path_factory.mktemp("b"))


def _inner(f, pad=12):
    c0, r0, c1, r1 = f
    return slice(r0 + pad, r1 - pad), slice(c0 + pad, c1 - pad)


def _stage(i):
    return stage({"properties": {"type": "farmland", "osm_id": 1000 + i}})


def test_every_tall_or_cut_field_interior_is_full_weight(runs):
    m, _ = runs
    full = [f for i, f in enumerate(FIELDS[:-1]) if _stage(i) != "medium"]
    assert len(full) >= 4
    for f in full:
        win = _inner(f)
        field = m["crop"][win] + m["row_crop"][win]
        # Presence first: the field is there at all.
        assert field.size and field.min() > 0
        assert field.min() == 255, f"field {f}: {field.min()} (0.7 would be 178)"
        assert (m["grass"][win] + m["meadow"][win]).max() == 0


def test_a_medium_field_is_at_the_medium_weight_not_the_old_one(runs):
    m, _ = runs
    medium = [f for i, f in enumerate(FIELDS[:-1]) if _stage(i) == "medium"]
    assert medium, "the fixture needs a medium field"
    for f in medium:
        field = m["crop"][_inner(f)]
        assert abs(int(field.min()) - round(255 * CROP_MEDIUM_WEIGHT)) <= 1


def test_each_field_is_one_surface_and_both_occur(runs):
    m, _ = runs
    kinds = []
    for f in FIELDS[:-1]:
        win = _inner(f)
        standing, cut = m["crop"][win].min() > 200, m["row_crop"][win].min() == 255
        assert standing != cut, f"field {f} is split"
        kinds.append(standing)
    assert any(kinds) and not all(kinds), "with seven fields both stages should occur"


def test_the_per_field_choice_is_deterministic(runs):
    a, b = runs
    assert np.array_equal(a["crop"], b["crop"])
    assert np.array_equal(a["row_crop"], b["row_crop"])


def test_a_track_still_wins_its_footprint_through_a_full_weight_field(runs):
    m, _ = runs
    c0, _, c1, _ = FIELDS[-1]
    road = m["gravel"] + m["dirt"]
    line = road[TRACK_ROW - 1:TRACK_ROW + 2, c0 + 10:c1 - 10]
    assert line.size and line.max() > 200
    # And the field beside it, past its soft edge, still reaches full weight.
    beside = (m["crop"] + m["row_crop"])[FIELDS[-1][1] + 8:TRACK_ROW - 1, c0 + 12:c1 - 12]
    assert beside.size and beside.max() == 255
