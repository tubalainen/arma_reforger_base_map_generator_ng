"""
A road through a forest has a grass verge (#453).

Owner's E2E on ESOK (2026-12-13): the pine floor ran right up to the road,
and with the trees kept off the road it showed as a wide band of pale orange
dirt beside every forest road. The median between two carriageways looked
like a trench. Owner's choice, 2026-12-13: the zone a crop field keeps off
(#430: built road, level bed, ditch, 2 m strip) is grass in a forest too.
A trail (a road built narrower than ROAD_VERGE_MIN_BUILT_WIDTH_M) keeps the
forest floor beside it.

One map, 1 m cells, Swedish (roads get ditches), all pine forest. It holds a
track across it, a footway across it and a dual carriageway along it. Every
absence is checked against the control: the same forest with no roads,
where the pine floor is there.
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

from config.roads import ROAD_DITCH_PROP  # noqa: E402
from config.surfaces import ROAD_VERGE_MIN_BUILT_WIDTH_M  # noqa: E402
from services.road_processor import (  # noqa: E402
    classify_road_features,
    feature_built_width_m,
)
from services.surface_mask_generator import (  # noqa: E402
    generate_surface_masks,
    has_road_verge,
    road_margin_width_m,
    road_verge_keep,
)

BOUNDS = (15.0, 58.0, 15.006, 58.004)
W, H = 512, 448
TRACK_ROW = 120                  # a gravel road running west-east
FOOTWAY_ROW = 330                # a footway running west-east
CARRIAGEWAY_COLS = (380, 390)    # two one-way carriageways running north-south
COLS = (40, 330)                 # the stretch of the west-east roads
ROWS = (180, 300)                # the stretch of the carriageways checked


def _lng(col: float) -> float:
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row: float) -> float:
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _line(points, props: dict) -> dict:
    return {"type": "Feature", "properties": props, "geometry": {
        "type": "LineString", "coordinates": [[_lng(c), _lat(r)] for c, r in points]}}


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def _roads() -> list[dict]:
    return [
        _line([(0, TRACK_ROW), (W, TRACK_ROW)], {"highway": "unclassified", "surface": "gravel", "osm_id": 1}),
        _line([(0, FOOTWAY_ROW), (W, FOOTWAY_ROW)], {"highway": "footway", "osm_id": 2}),
        _line([(CARRIAGEWAY_COLS[0], 0), (CARRIAGEWAY_COLS[0], H)],
              {"highway": "primary", "oneway": "yes", "osm_id": 3}),
        _line([(CARRIAGEWAY_COLS[1], H), (CARRIAGEWAY_COLS[1], 0)],
              {"highway": "primary", "oneway": "yes", "osm_id": 4}),
    ]


def _osm(with_roads: bool) -> dict:
    ring = [[_lng(0), _lat(0)], [_lng(W), _lat(0)], [_lng(W), _lat(H)],
            [_lng(0), _lat(H)], [_lng(0), _lat(0)]]
    forest = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
              "properties": {"type": "forest", "leaf_type": "needleleaved"}}
    return {
        "roads": _fc(_roads() if with_roads else []),
        "forests": _fc([forest]),
        "land_use": _fc([]),
        "water": _fc([]),
        "buildings": _fc([]),
    }


def _masks(out: Path, with_roads: bool) -> tuple[dict, dict]:
    elevation = np.full((H, W), 100.0, dtype=np.float32)
    result = generate_surface_masks(
        elevation=elevation, osm_data=_osm(with_roads), bounds=BOUNDS,
        cell_size_m=1.0, output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
    )
    loaded = {}
    for s in ("grass", "pine_floor", "asphalt", "gravel", "dirt"):
        p = out / f"surface_{s}.png"
        loaded[s] = (np.asarray(Image.open(p), dtype=np.int32) if p.exists()
                     else np.zeros((H, W), dtype=np.int32))
    return loaded, result


@pytest.fixture(scope="module")
def maps(tmp_path_factory):
    return (_masks(tmp_path_factory.mktemp("verge"), True),
            _masks(tmp_path_factory.mktemp("control"), False))


def _classified(index: int) -> dict:
    return classify_road_features(_fc(_roads()), None, "SE", None)["features"][index]


def _reach_px(index: int) -> int:
    """Centre line to the far edge of the verge, in whole cells."""
    return int(np.floor(road_margin_width_m(_classified(index)) / 2))


# --- which roads ---------------------------------------------------------------------

def test_a_road_has_a_verge_and_a_trail_does_not():
    track, footway = _classified(0), _classified(1)
    assert feature_built_width_m(track) >= ROAD_VERGE_MIN_BUILT_WIDTH_M
    assert has_road_verge(track)
    # #637: a footway is 2.5 m now, wider than the old "trail" limit, and
    # still runs through the forest floor: the rule is the kind, not the width.
    assert feature_built_width_m(footway) >= ROAD_VERGE_MIN_BUILT_WIDTH_M
    assert not has_road_verge(footway)


def test_verge_keep_takes_the_zone_and_fades_one_cell():
    zone = np.zeros((5, 9), dtype=bool)
    zone[:, 3:6] = True
    keep = road_verge_keep(zone)
    assert keep[:, 3:6].max() == 0.0
    assert keep[:, 2].tolist() == [0.5] * 5 and keep[:, 6].tolist() == [0.5] * 5
    assert keep[:, :2].min() == 1.0 and keep[:, 7:].min() == 1.0
    assert road_verge_keep(np.zeros((3, 3), dtype=bool)).min() == 1.0


# --- on the map ------------------------------------------------------------------------

def test_control_has_pine_floor_where_the_verges_go(maps):
    """Presence: with no roads the forest floor fills the strips."""
    _, (control, _) = maps
    c0, c1 = COLS
    reach = _reach_px(0)
    assert control["pine_floor"][TRACK_ROW - reach:TRACK_ROW + reach, c0:c1].min() > 200
    assert control["pine_floor"][FOOTWAY_ROW - 4:FOOTWAY_ROW + 4, c0:c1].min() > 200
    r0, r1 = ROWS
    assert control["pine_floor"][r0:r1, CARRIAGEWAY_COLS[0]:CARRIAGEWAY_COLS[1]].min() > 200


def test_a_gravel_road_through_the_forest_has_a_grass_verge(maps):
    (verge, _), _ = maps
    assert _classified(0)["properties"].get(ROAD_DITCH_PROP)   # a rural Swedish road has a ditch
    c0, c1 = COLS
    reach = _reach_px(0)
    built_half = int(np.ceil(feature_built_width_m(_classified(0)) / 2))
    for side in (slice(TRACK_ROW - reach + 1, TRACK_ROW - built_half - 1),
                 slice(TRACK_ROW + built_half + 2, TRACK_ROW + reach)):
        assert verge["pine_floor"][side, c0:c1].max() == 0
        assert verge["grass"][side, c0:c1].min() > 200
    # Beyond the verge the forest comes back.
    assert verge["pine_floor"][TRACK_ROW - reach - 4, c0:c1].min() > 200
    assert verge["pine_floor"][TRACK_ROW + reach + 4, c0:c1].min() > 200
    # The road keeps its own surface (#271).
    road = verge["gravel"] + verge["dirt"] + verge["asphalt"]
    assert road[TRACK_ROW - 1:TRACK_ROW + 2, c0:c1].min() > 200


def test_a_footway_keeps_the_forest_floor_beside_it(maps):
    (verge, _), _ = maps
    c0, c1 = COLS
    for row in (FOOTWAY_ROW - 4, FOOTWAY_ROW + 4):
        assert verge["pine_floor"][row, c0:c1].min() > 200


def test_the_median_between_two_carriageways_is_grass(maps):
    (verge, _), _ = maps
    r0, r1 = ROWS
    between = slice(CARRIAGEWAY_COLS[0] + 1, CARRIAGEWAY_COLS[1])
    assert verge["pine_floor"][r0:r1, between].max() == 0
    road_or_grass = verge["asphalt"] + verge["grass"]
    assert road_or_grass[r0:r1, between].min() > 200


def test_the_verge_is_reported(maps):
    (_, result), (_, control_result) = maps
    assert result["road_verge"]["forest_floor_to_grass_m2"] > 0
    assert result["road_verge"]["min_built_width_m"] == ROAD_VERGE_MIN_BUILT_WIDTH_M
    assert control_result["road_verge"]["forest_floor_to_grass_m2"] == 0


def test_the_colour_map_paints_the_verge_as_grass(maps):
    """#448's colour map is drawn from the final masks, so the verge takes the
    grass colour there and the trail keeps the pine floor's."""
    from config.enfusion import SURFACE_COLOUR_SRGB

    (_, result), _ = maps
    colour = np.asarray(Image.open(result["colour_map"]), dtype=np.float64)[..., :3]
    sy, sx = colour.shape[0] / H, colour.shape[1] / W
    c0, c1 = COLS

    def mean_at(row: int) -> np.ndarray:
        return colour[int(row * sy), int(c0 * sx):int(c1 * sx)].mean(0)

    grass = np.array(SURFACE_COLOUR_SRGB["Grass_02"])
    pine = np.array(SURFACE_COLOUR_SRGB["ForestPine_01_Base"])
    verge = mean_at(TRACK_ROW - 8)
    trail = mean_at(FOOTWAY_ROW - 4)
    assert np.abs(verge - grass).max() < np.abs(verge - pine).max()
    assert np.abs(trail - pine).max() < np.abs(trail - grass).max()
