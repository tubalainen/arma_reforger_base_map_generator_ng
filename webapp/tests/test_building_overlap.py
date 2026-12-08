"""Issue #310: attached and close-set buildings each got a whole prefab and
stood inside each other.

Measured as the issue measured it: the real extractor picks the prefabs, the
real emitter writes ``buildings.layer``, and every prefab's measured box is
rebuilt from the layer's own ``coords`` and ``angles`` and intersected with
the others. Every test that asserts the absence of overlap first asserts that
the same input, without the pass, has it.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from shapely.geometry import Polygon  # noqa: E402

from config.buildings import (  # noqa: E402
    BUILDING_OVERLAP_MAX_SHARE,
    BUILDING_PREFAB_CENTRE_M,
    BUILDING_PREFAB_FOOTPRINT_M,
    local_to_world,
)
from services.building_overlap import resolve_building_overlaps  # noqa: E402
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.feature_extractor import extract_building_features  # noqa: E402
from services.map_generator import step_resolve_building_overlaps  # noqa: E402

LAT0, LON0 = 61.110, 10.452          # south-west corner of the test terrain
BBOX = {"south": LAT0, "north": LAT0 + 0.009, "west": LON0, "east": LON0 + 0.018}
M_PER_DEG_LAT = 110540.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))


def _transformer() -> CoordinateTransformer:
    tr = CoordinateTransformer(bbox=BBOX, crs="EPSG:25833")
    tr.set_terrain_size((1024.0, 1024.0))
    return tr


def _rect(x: float, y: float, w: float, d: float) -> list[list[float]]:
    """A w (east) x d (north) rectangle with its south-west corner x, y metres
    from the terrain's corner, as a lon/lat ring."""
    def ll(px, py):
        return [LON0 + px / M_PER_DEG_LON, LAT0 + py / M_PER_DEG_LAT]
    return [ll(x, y), ll(x + w, y), ll(x + w, y + d), ll(x, y + d), ll(x, y)]


def _feature(ring, osm_id, building_type="yes", name=""):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"osm_id": osm_id, "building_type": building_type,
                       "height": 0, "name": name},
    }


def _terrace(n=8, width=5.5, depth=10.0, x=200.0, y=200.0, first_id=1000):
    """n units of a terrace, each its own OSM building, sharing walls."""
    return [_feature(_rect(x + i * width, y, width, depth), first_id + i) for i in range(n)]


def _detached(n=6, spacing=40.0, x=200.0, y=500.0, first_id=2000):
    return [_feature(_rect(x + i * spacing, y, 9.0, 12.0), first_id + i,
                     building_type="house") for i in range(n)]


def _extract(features, pack=None) -> dict:
    return extract_building_features(
        {"type": "FeatureCollection", "features": features}, "NO", object_pack=pack,
    )


_BLOCK_RE = re.compile(
    r'^\w+ : "\{[0-9A-F]{16}\}(?P<path>[^"]+)" \{[^\n]*\n'
    r' coords (?P<x>-?[\d.]+) (?P<y>-?[\d.]+) (?P<z>-?[\d.]+)\n'
    r'(?: angles 0 (?P<yaw>-?[\d.]+) 0\n)?',
    re.MULTILINE,
)


def _layer_boxes(buildings: list[dict]) -> list[Polygon]:
    """The prefab boxes the real emitter writes, rebuilt from the text."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "513x513", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": BBOX},
        },
        road_data={"roads": []},
        transformer=_transformer(),
        building_data={"buildings": buildings},
    )
    gen._reset_naming_state()
    boxes = []
    for m in _BLOCK_RE.finditer(gen._generate_buildings_layer()):
        path = m.group("path")
        w, d = BUILDING_PREFAB_FOOTPRINT_M[path]
        cx, cz = BUILDING_PREFAB_CENTRE_M[path]
        ox, oz, yaw = float(m.group("x")), float(m.group("z")), float(m.group("yaw") or 0)
        corners = []
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            e, n = local_to_world(cx + sx * w / 2, cz + sz * d / 2, yaw)
            corners.append((ox + e, oz + n))
        boxes.append(Polygon(corners))
    return boxes


def _worst_shares(boxes: list[Polygon]) -> list[float]:
    """Per box: the largest part of the smaller box it shares with another."""
    out = []
    for i, a in enumerate(boxes):
        worst = 0.0
        for j, b in enumerate(boxes):
            if i != j and a.intersects(b):
                worst = max(worst, a.intersection(b).area / min(a.area, b.area))
        out.append(worst)
    return out


def test_a_terrace_mapped_unit_by_unit_overlaps_without_the_pass():
    """The control: what #310 reported, reproduced through the layer."""
    buildings = _extract(_terrace())["buildings"]
    boxes = _layer_boxes(buildings)
    assert len(boxes) == 8
    assert sum(share > 0.25 for share in _worst_shares(boxes)) >= 6


@pytest.mark.parametrize("pack", [None, "sfp_objects"])
def test_after_the_pass_no_two_layer_boxes_share_more_than_the_threshold(pack):
    result = _extract(_terrace() + _detached(), pack)
    before = _worst_shares(_layer_boxes(result["buildings"]))
    assert max(before) > BUILDING_OVERLAP_MAX_SHARE          # presence first

    stats = resolve_building_overlaps(result["buildings"], _transformer())
    boxes = _layer_boxes(result["buildings"])
    assert stats["dropped"] > 0
    assert len(boxes) == 14 - stats["dropped"]
    assert max(_worst_shares(boxes)) <= BUILDING_OVERLAP_MAX_SHARE + 1e-9
    # A terrace is thinned, not removed.
    assert sum(1 for b in result["buildings"] if b["osm_id"] < 2000) >= 2


def test_detached_houses_are_left_alone():
    buildings = _extract(_detached())["buildings"]
    before = [dict(b) for b in buildings]
    stats = resolve_building_overlaps(buildings, _transformer())
    assert stats["dropped"] == 0
    assert buildings == before


def test_the_kept_buildings_are_not_changed():
    """Kept buildings keep prefab, place and yaw: the plot levelling of #309
    works on them exactly as before."""
    buildings = _extract(_terrace())["buildings"]
    snapshot = {b["osm_id"]: dict(b) for b in buildings}
    resolve_building_overlaps(buildings, _transformer())
    assert 0 < len(buildings) < len(snapshot)
    for b in buildings:
        assert b == snapshot[b["osm_id"]]


def test_a_tagged_or_named_building_wins_over_a_larger_untyped_one():
    big_yes = _feature(_rect(300.0, 300.0, 14.0, 11.0), 1, "yes")
    house = _feature(_rect(306.0, 302.0, 9.0, 7.0), 2, "house")
    named = _feature(_rect(300.0, 340.0, 9.0, 7.0), 3, "yes", name="Posten")
    big_yes2 = _feature(_rect(304.0, 340.0, 14.0, 11.0), 4, "yes")
    buildings = _extract([big_yes, house, named, big_yes2])["buildings"]
    assert len(_layer_boxes(buildings)) == 4
    resolve_building_overlaps(buildings, _transformer())
    assert sorted(b["osm_id"] for b in buildings) == [2, 3]


def test_the_threshold_is_the_one_applied():
    """Mutation guard: with the threshold at 100 % nothing may be skipped,
    and with it at 0 % fewer are kept than at the configured value."""
    tr = _transformer()
    everything = _extract(_terrace())["buildings"]
    resolve_building_overlaps(everything, tr, max_share=1.0)
    assert len(everything) == 8
    configured = _extract(_terrace())["buildings"]
    resolve_building_overlaps(configured, tr)
    strict = _extract(_terrace())["buildings"]
    resolve_building_overlaps(strict, tr, max_share=0.0)
    assert len(strict) <= len(configured) < 8


def test_the_result_is_the_same_every_run():
    a = _extract(_terrace())["buildings"]
    b = _extract(list(reversed(_terrace())))["buildings"]
    resolve_building_overlaps(a, _transformer())
    resolve_building_overlaps(b, _transformer())
    assert sorted(x["osm_id"] for x in a) == sorted(x["osm_id"] for x in b)


def test_the_pipeline_step_records_the_counts():
    features = _extract(_terrace())
    total = len(features["buildings"])
    stats = step_resolve_building_overlaps(features, _transformer())
    assert stats["dropped"] > 0
    assert features["stats"]["overlaps"] is stats
    assert features["stats"]["total"] == total - stats["dropped"] == len(features["buildings"])
    assert sum(features["stats"]["by_type"].values()) == len(features["buildings"])


def test_a_pack_house_is_checked_with_the_box_its_fallback_would_have():
    """The levelling may replace a pack house by the base game's building
    for its footprint (#309), whose box can be larger. The pass runs before
    the levelling, so it checks the union of both boxes."""
    from services.building_pads import _fall_back_to_base

    def pair():
        # Two 7.5 m wide houses 8 m apart: the pack's 7.1 m cottage fits,
        # the base game's 9.9 m village house does not.
        return _extract(
            [_feature(_rect(400.0, 400.0, 7.5, 13.0), 1, "house"),
             _feature(_rect(408.0, 400.0, 7.5, 13.0), 2, "house")],
            pack="sfp_objects",
        )["buildings"]

    control = pair()
    assert max(_worst_shares(_layer_boxes(control))) == 0.0
    assert all(_fall_back_to_base(b) for b in control)
    assert max(_worst_shares(_layer_boxes(control))) > BUILDING_OVERLAP_MAX_SHARE

    buildings = pair()
    stats = resolve_building_overlaps(buildings, _transformer())
    assert stats["dropped"] == 1 and len(buildings) == 1


def test_a_base_game_map_is_not_checked_with_pack_boxes():
    """Same pair without the pack: the base game's village houses overlap
    and one goes, as it should, but nothing is unioned in."""
    from services.building_pads import base_fallback

    buildings = _extract(
        [_feature(_rect(400.0, 400.0, 7.5, 13.0), 1, "house"),
         _feature(_rect(440.0, 400.0, 7.5, 13.0), 2, "house")],
    )["buildings"]
    assert all(base_fallback(b) is None for b in buildings)
    assert resolve_building_overlaps(buildings, _transformer())["dropped"] == 0


def test_the_guide_says_how_many_were_skipped():
    from services.setup_guide_generator import SetupGuideGenerator

    gen = SetupGuideGenerator.__new__(SetupGuideGenerator)
    gen.features = {"building_overlaps": {"dropped": 7, "max_share": 0.1}}
    note = gen._building_overlaps_note()
    assert "7 building(s) were skipped" in note and "10%" in note
    gen.features = {"building_overlaps": {"dropped": 0, "max_share": 0.1}}
    assert gen._building_overlaps_note() == ""
    gen.features = {}
    assert gen._building_overlaps_note() == ""


def test_a_shed_against_a_house_box_is_measured_against_the_shed():
    """The share is of the smaller box: a shed whose box reaches into a
    house's by 0.8 m² has 8 % of itself inside the house, though that is
    under 1 % of the house."""
    house = _feature(_rect(600.0, 600.0, 9.0, 12.0), 1, "house")
    shed = _feature(_rect(609.5, 604.0, 3.0, 2.5), 2, "shed")
    buildings = _extract([house, shed])["buildings"]
    boxes = _layer_boxes(buildings)
    assert len(boxes) == 2
    small, large = sorted(boxes, key=lambda b: b.area)
    shared = small.intersection(large).area
    assert shared / small.area > BUILDING_OVERLAP_MAX_SHARE >= shared / large.area
    resolve_building_overlaps(buildings, _transformer())
    assert [b["osm_id"] for b in buildings] == [1]
