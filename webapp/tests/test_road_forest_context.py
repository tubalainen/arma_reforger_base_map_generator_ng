"""
An untagged track through forest takes the country's forest surface (#297).

``ROAD_DEFAULT_SURFACE[*]["forest_road_surface"]`` was dead: the shared road
classifier (#265) passed ``is_in_forest=False`` for every road, so in EE and
LV, where the forest value is ``dirt``, an untagged track through forest got
the open-ground ``gravel``.

The forest test has the same shape as the urban one: a road is in forest when
its middle vertex lies inside one of the job's ``forests`` polygons, the same
collection the masks paint as forest and pine floor. Every consumer that can
classify a road itself (the pipeline step, the masks and the splines) has to
be given the forests, so each is tested on unclassified input on its own.
Every test asserts first that the fixture has a track inside the forest and
one outside it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, shape

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.roads import ROAD_DEFAULT_SURFACE, ROAD_SURFACE_PROP  # noqa: E402
from services.map_generator import (  # noqa: E402
    step_classify_roads,
    step_generate_surface_masks,
    step_process_roads,
)
from services.road_processor import classify_road_features, process_roads  # noqa: E402

BBOX = {"west": 25.0, "south": 58.0, "east": 25.005, "north": 58.003}
W, H = 512, 384
ROAD_SURFACES = ("asphalt", "gravel", "dirt")

# Forest over the western half of the box. The inside track's middle vertex
# (lng 25.0015) is in it; the outside track's (lng 25.0040) is not.
FOREST_EAST = 25.0025
INSIDE_LAT, OUTSIDE_LAT = 58.0010, 58.0020


def _fc(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


def _line(coords: list, **props) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": props,
    }


def _forest() -> dict:
    return {
        "type": "Feature",
        "geometry": {
            "type": "Polygon",
            "coordinates": [[
                [25.0, 58.0], [FOREST_EAST, 58.0], [FOREST_EAST, 58.003],
                [25.0, 58.003], [25.0, 58.0],
            ]],
        },
        "properties": {"type": "forest"},
    }


def _roads(**extra) -> list[dict]:
    # Three vertices each; the middle one decides. Each track also has an end
    # on the other side of the forest edge, so a test that read the first or
    # last vertex, or any vertex, would get one of them wrong.
    return [
        _line([[25.0005, INSIDE_LAT], [25.0015, INSIDE_LAT], [25.0035, INSIDE_LAT]],
              highway="track", osm_id=1, name="inside", **extra),
        _line([[25.0020, OUTSIDE_LAT], [25.0040, OUTSIDE_LAT], [25.0048, OUTSIDE_LAT]],
              highway="track", osm_id=2, name="outside", **extra),
    ]


def _osm(roads: list[dict], forests: list[dict]) -> dict:
    return {
        "roads": _fc(roads),
        "water": _fc([]),
        "forests": _fc(forests),
        "buildings": _fc([]),
        "land_use": _fc([]),
    }


def _assert_fixture_has_both_cases(roads: list[dict], forests: list[dict]) -> None:
    """Presence: one track's middle vertex is in the forest, the other's is not."""
    (forest,) = [shape(f["geometry"]) for f in forests]
    coords = {r["properties"]["name"]: r["geometry"]["coordinates"] for r in roads}
    assert forest.contains(Point(coords["inside"][1]))
    assert not forest.contains(Point(coords["outside"][1]))
    # ...and each crosses the edge, so only the middle vertex separates them.
    assert not forest.contains(Point(coords["inside"][-1]))
    assert forest.contains(Point(coords["outside"][0]))


def _by_name(features: list[dict]) -> dict[str, str]:
    return {f["properties"]["name"]: f["properties"][ROAD_SURFACE_PROP] for f in features}


def test_the_forest_rule_differs_from_open_ground_in_ee_and_lv():
    """Presence of the case: without this the tests below prove nothing."""
    for country in ("EE", "LV"):
        rules = ROAD_DEFAULT_SURFACE[country]
        assert rules["forest_road_surface"] == "dirt"
        assert rules["track_surface_default"] == "gravel"


@pytest.mark.parametrize("country", ["EE", "LV"])
def test_untagged_track_in_forest_is_dirt(country):
    roads, forests = _roads(), [_forest()]
    _assert_fixture_has_both_cases(roads, forests)
    stamped = classify_road_features(_fc(roads), None, country, _fc(forests))
    assert _by_name(stamped["features"]) == {"inside": "dirt", "outside": "gravel"}


def test_without_forests_every_track_is_open_ground():
    stamped = classify_road_features(_fc(_roads()), None, "EE")
    assert _by_name(stamped["features"]) == {"inside": "gravel", "outside": "gravel"}


def test_sweden_is_gravel_either_way():
    """SE's forest rule equals its open-ground rule, so Swedish maps don't change."""
    roads, forests = _roads(), [_forest()]
    _assert_fixture_has_both_cases(roads, forests)
    stamped = classify_road_features(_fc(roads), None, "SE", _fc(forests))
    assert _by_name(stamped["features"]) == {"inside": "gravel", "outside": "gravel"}


def test_a_surface_tag_still_wins_in_forest():
    roads, forests = _roads(surface="gravel"), [_forest()]
    _assert_fixture_has_both_cases(roads, forests)
    stamped = classify_road_features(_fc(roads), None, "EE", _fc(forests))
    assert _by_name(stamped["features"]) == {"inside": "gravel", "outside": "gravel"}


def test_only_tracks_take_the_forest_rule():
    roads = [
        _line(r["geometry"]["coordinates"], highway="unclassified",
              osm_id=r["properties"]["osm_id"], name=r["properties"]["name"])
        for r in _roads()
    ]
    stamped = classify_road_features(_fc(roads), None, "EE", _fc([_forest()]))
    assert _by_name(stamped["features"]) == {"inside": "gravel", "outside": "gravel"}


# -- each consumer, given unclassified roads, is given the forests ------------

def test_pipeline_step_passes_the_forests():
    roads, forests = _roads(), [_forest()]
    _assert_fixture_has_both_cases(roads, forests)
    stamped = step_classify_roads(_osm(roads, forests), "EE")
    assert _by_name(stamped["roads"]["features"]) == {"inside": "dirt", "outside": "gravel"}


def test_splines_get_the_forest_surface_and_a_dirt_prefab(tmp_path):
    roads, forests = _roads(), [_forest()]
    _assert_fixture_has_both_cases(roads, forests)
    emitted = step_process_roads(_osm(roads, forests), "EE", tmp_path)["roads"]
    by_name = {r["name"]: r for r in emitted}
    assert by_name["inside"]["surface"] == "dirt"
    # #465: a forest track is a road (a dirt one here), not a trail.
    assert by_name["inside"]["enfusion_prefab"] == "RG_Road_Dirt_01"
    assert by_name["outside"]["surface"] == "gravel"


def test_process_roads_takes_forests_directly():
    roads, forests = _roads(), [_forest()]
    emitted = process_roads(_fc(roads), "EE", forests=_fc(forests))["roads"]
    assert {r["name"]: r["surface"] for r in emitted} == {"inside": "dirt", "outside": "gravel"}


def _mask_at(masks_dir: Path, surface: str, lng: float, lat: float) -> int:
    p = masks_dir / f"surface_{surface}.png"
    if not p.exists():
        return 0
    m = np.asarray(Image.open(p), dtype=np.int32)
    col = int((lng - BBOX["west"]) / (BBOX["east"] - BBOX["west"]) * W)
    row = int((BBOX["north"] - lat) / (BBOX["north"] - BBOX["south"]) * H)
    return int(m[max(0, row - 1):row + 2, max(0, col - 1):col + 2].max())


def test_masks_paint_the_forest_surface(tmp_path):
    """The masks classify unstamped roads themselves, with the same forests."""
    roads, forests = _roads(), [_forest()]
    _assert_fixture_has_both_cases(roads, forests)
    step_generate_surface_masks(
        elevation_array=np.full((H, W), 100.0, dtype=np.float32),
        osm_data=_osm(roads, forests),
        bbox=BBOX,
        target_resolution=1.0,
        output_dir=tmp_path,
        primary_country="EE",
        heightmap_dimensions=(W, H),
    )
    inside = {s: _mask_at(tmp_path, s, 25.0015, INSIDE_LAT) for s in ROAD_SURFACES}
    outside = {s: _mask_at(tmp_path, s, 25.0040, OUTSIDE_LAT) for s in ROAD_SURFACES}
    # Presence: both roads are painted at all.
    assert max(inside.values()) > 0 and max(outside.values()) > 0
    assert max(inside, key=inside.get) == "dirt", inside
    assert max(outside, key=outside.get) == "gravel", outside
