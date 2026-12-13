"""
A crop field stops short of the forest and the road (#430).

Owner, 2026-12-12: a field never runs all the way to a forest edge or a road
edge; there is always a strip of grass between. Numbers (owner, 2026-12-13):
4 m from the forest outline; along a road, no crop on the road's bed and
ditch and 2 m of grass beyond them; the strip is the base grass; every crop
field, but a field that would lose more than half its area keeps its outline.

One map, 1 m cells, on a Swedish map (roads get ditches): a crop field with a
forest along its west side and a track along its south side, a second field
far from both, and a narrow field against the forest. Every absence is
checked against the control map, the same fields with no forest and no
road, where the crop is there.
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

from config.roads import (  # noqa: E402
    ROAD_BED_MARGIN_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_OUTER_M,
    ROAD_DITCH_PROP,
)
from config.surfaces import (  # noqa: E402
    FIELD_MARGIN_FOREST_M,
    FIELD_MARGIN_MAX_LOSS,
    FIELD_MARGIN_ROAD_M,
)
from services.surface_mask_generator import (  # noqa: E402
    field_margin,
    generate_surface_masks,
    road_margin_width_m,
)

BOUNDS = (15.0, 58.0, 15.005, 58.003)
W, H = 512, 384
# The field next to the forest and the road: columns 100..300, rows 100..250.
FIELD = (100, 100, 300, 250)
FOREST = (40, 60, 100, 300)          # west of the field, touching it
ROAD_ROW = 250                       # along the field's south edge
FAR = (380, 40, 480, 140)            # far from forest and road
NARROW = (40, 320, 140, 326)         # 6 m wide, its long side on a forest
NARROW_FOREST = (40, 326, 140, 360)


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


def _osm(with_neighbours: bool) -> dict:
    road = {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            [_lng(60), _lat(ROAD_ROW)], [_lng(340), _lat(ROAD_ROW)],
        ]},
        "properties": {"highway": "track", "osm_id": 1},
    }
    fields = [_rect(*FIELD, {"type": "farmland"}), _rect(*FAR, {"type": "farmland"}),
              _rect(*NARROW, {"type": "farmland"})]
    forests = [_rect(*FOREST, {"type": "forest", "leaf_type": "needleleaved"}),
               _rect(*NARROW_FOREST, {"type": "forest", "leaf_type": "needleleaved"})]
    return {
        "roads": _fc([road] if with_neighbours else []),
        "forests": _fc(forests if with_neighbours else []),
        "land_use": _fc(fields),
        "water": _fc([]),
        "buildings": _fc([]),
    }


def _masks(out: Path, with_neighbours: bool) -> tuple[dict, dict]:
    elevation = np.full((H, W), 100.0, dtype=np.float32)
    result = generate_surface_masks(
        elevation=elevation, osm_data=_osm(with_neighbours), bounds=BOUNDS,
        cell_size_m=1.0, output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
        grass_variety=False,  # #449: the strip is the base grass here
    )
    loaded = {}
    for s in ("grass", "crop", "row_crop", "pine_floor", "gravel", "dirt"):
        p = out / f"surface_{s}.png"
        loaded[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                     else np.zeros((H, W), dtype=np.int32))
    # #450: a field stands or is cut (the row_crop surface); the margin is
    # the same for both, so "crop" here is the field, whichever it is.
    loaded["crop"] = loaded["crop"] + loaded.pop("row_crop")
    return loaded, result


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    margin = _masks(tmp_path_factory.mktemp("margin"), True)
    control = _masks(tmp_path_factory.mktemp("control"), False)
    return margin, control


def _road_reach_px() -> int:
    """Centre line to the far side of the road strip for this track."""
    from services.road_processor import classify_road_features, feature_built_width_m

    road = classify_road_features(_osm(True)["roads"], None, "SE", None)["features"][0]
    assert road["properties"].get(ROAD_DITCH_PROP)       # a Swedish track has a ditch
    side = (feature_built_width_m(road) / 2 + ROAD_BED_MARGIN_M + ROAD_DITCH_INNER_M
            + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M + FIELD_MARGIN_ROAD_M)
    return int(np.floor(side))


# --- the numbers -----------------------------------------------------------------

def test_the_owners_numbers():
    assert FIELD_MARGIN_FOREST_M == 4.0
    assert FIELD_MARGIN_ROAD_M == 2.0
    assert FIELD_MARGIN_MAX_LOSS == 0.5


def test_road_width_counts_bed_ditch_and_strip():
    from services.road_processor import classify_road_features, feature_built_width_m

    road = classify_road_features(_osm(True)["roads"], None, "SE", None)["features"][0]
    built = feature_built_width_m(road)
    ditch = ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M
    assert road_margin_width_m(road) == pytest.approx(
        built + 2 * (ROAD_BED_MARGIN_M + ditch + FIELD_MARGIN_ROAD_M))
    no_ditch = {**road, "properties": {**road["properties"], ROAD_DITCH_PROP: False}}
    assert road_margin_width_m(no_ditch) == pytest.approx(
        built + 2 * (ROAD_BED_MARGIN_M + FIELD_MARGIN_ROAD_M))


# --- on the map --------------------------------------------------------------------

def test_control_has_crop_in_the_strips(maps):
    """Presence: without the forest and the road the field's own edge strips
    hold crop, so their absence below is the margin's doing."""
    (_, _), (control, _) = maps
    c0, r0, c1, r1 = FIELD
    west = control["crop"][r0 + 20:r1 - 20, c0 + 1:c0 + int(FIELD_MARGIN_FOREST_M)]
    south = control["crop"][ROAD_ROW - _road_reach_px():ROAD_ROW - 1, c0 + 30:c1 - 30]
    assert west.size and (west > 0).mean() > 0.95
    assert south.size and (south > 0).mean() > 0.95
    # And the margin map still has the field.
    (margin, _), _ = maps
    assert margin["crop"][r0 + 40:r1 - 40, c0 + 40:c1 - 40].min() > 100


def test_no_crop_within_4_m_of_the_forest(maps):
    (margin, _), _ = maps
    c0, r0, c1, r1 = FIELD
    strip = margin["crop"][r0 + 20:r1 - 40, c0:c0 + int(FIELD_MARGIN_FOREST_M)]
    assert strip.size and strip.max() == 0
    # It is grass, the base surface, not left empty.
    assert margin["grass"][r0 + 20:r1 - 40, c0 + 1:c0 + int(FIELD_MARGIN_FOREST_M)].min() > 200


def test_no_crop_on_the_road_bed_ditch_and_strip(maps):
    (margin, _), _ = maps
    c0, _, c1, _ = FIELD
    reach = _road_reach_px()
    strip = margin["crop"][ROAD_ROW - reach:ROAD_ROW, c0 + 30:c1 - 30]
    assert strip.size and strip.max() == 0
    # Beyond the strip the field comes back.
    assert margin["crop"][ROAD_ROW - reach - 15, c0 + 30:c1 - 30].min() > 0
    # The road keeps its own footprint (#271).
    road = margin["gravel"] + margin["dirt"]
    assert road[ROAD_ROW - 1:ROAD_ROW + 2, c0 + 30:c1 - 30].max() > 200


def test_a_field_far_from_both_is_unchanged(maps):
    (margin, _), (control, _) = maps
    c0, r0, c1, r1 = FAR
    window = (slice(r0 - 2, r1 + 2), slice(c0 - 2, c1 + 2))
    assert control["crop"][window].max() > 100
    assert np.array_equal(margin["crop"][window], control["crop"][window])


def test_a_narrow_field_is_not_wiped_out(maps):
    """6 m wide along a forest: the 4 m strip would take two thirds of it,
    so it keeps its outline."""
    (margin, result), (control, _) = maps
    c0, r0, c1, r1 = NARROW
    window = (slice(r0, r1), slice(c0 + 5, c1 - 5))
    assert control["crop"][window].max() > 0
    assert np.array_equal(margin["crop"][window] > 0, control["crop"][window] > 0)
    assert result["field_margin"]["fields_kept_whole"] >= 1


def test_the_lost_area_is_reported(maps):
    (_, result), (_, control_result) = maps
    stats = result["field_margin"]
    assert stats["crop_px_before"] > stats["crop_px_after"] > 0
    assert stats["area_lost_m2"] == pytest.approx(
        stats["crop_px_before"] - stats["crop_px_after"])     # 1 m cells
    assert stats["forest_m"] == FIELD_MARGIN_FOREST_M and stats["road_m"] == FIELD_MARGIN_ROAD_M
    assert control_result["field_margin"]["area_lost_m2"] == 0


# --- the function alone --------------------------------------------------------

def test_field_margin_takes_row_crop_too_and_only_the_strip():
    crop = np.zeros((40, 40), bool)
    row_crop = np.zeros((40, 40), bool)
    row_crop[5:35, 10:35] = True
    forest = np.zeros((40, 40), bool)
    forest[5:35, 0:10] = True
    road = np.zeros((40, 40), bool)
    c, rc, stats = field_margin(crop, row_crop, forest, road, cell_size_m=1.0)
    assert not c.any()
    assert rc[5:35, 14:35].all()                 # past 4 m: kept
    assert not rc[:, 10:14].any()                # within 4 m: taken
    assert stats["area_lost_m2"] == 30 * 4


def test_field_margin_with_nothing_beside_changes_nothing():
    crop = np.zeros((20, 20), bool)
    crop[2:18, 2:18] = True
    c, rc, stats = field_margin(crop, np.zeros_like(crop), np.zeros_like(crop),
                                np.zeros_like(crop), cell_size_m=2.0)
    assert np.array_equal(c, crop) and stats["area_lost_m2"] == 0


def test_a_speck_of_crop_in_the_strip_is_not_a_field():
    """Rasterising leaves specks of crop between outlines; one in the strip
    is grass like the rest of the strip, not a small field kept whole. The
    control: a field just as narrow but big enough is kept."""
    from config.surfaces import FIELD_MARGIN_MIN_FIELD_M2

    forest = np.zeros((60, 200), bool)
    forest[:, 0:10] = True
    speck = np.zeros_like(forest)
    speck[20:23, 10:13] = True                   # 9 m2, all inside the 4 m strip
    c, _, stats = field_margin(speck, np.zeros_like(speck), forest,
                               np.zeros_like(speck), cell_size_m=1.0)
    assert not c.any() and stats["fields_kept_whole"] == 0
    narrow = np.zeros_like(forest)
    narrow[0:60, 10:13] = True                   # 6 m wide at 2 m cells: would lose 2/3
    assert narrow.sum() * 4.0 >= FIELD_MARGIN_MIN_FIELD_M2
    c, _, stats = field_margin(narrow, np.zeros_like(narrow), forest,
                               np.zeros_like(narrow), cell_size_m=2.0)
    assert np.array_equal(c, narrow) and stats["fields_kept_whole"] == 1
