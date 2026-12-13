"""Issue #425: runway markings and lights, laid as the base game's runways carry them.

Presence first on every check: the runway must yield furniture before its
placement is judged. The layout rules are config.runway_furniture's, read off
Everon's and Arland's runways by a census (2026-12-13).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import runway_furniture as cfg  # noqa: E402
from services.runway_furniture import (  # noqa: E402
    bearing_deg, designator, furniture_entities, plan_runway_furniture,
)

BOUNDS = (4000.0, 4000.0)


def _runway(bearing, length=1200.0, start=(1000.0, 1000.0)):
    t = math.radians(bearing)
    ux, uz = math.sin(t), math.cos(t)
    return [start, (start[0] + ux * length, start[1] + uz * length)]


def _by_kind(items, kind):
    return [i for i in items if i.kind == kind]


# --- the designator ----------------------------------------------------------

@pytest.mark.parametrize("heading,number", [
    (75.0, "08"), (255.0, "26"),                                 # Arland 08/26
    (180.0, "18"), (0.0, "36"), (359.0, "36"), (4.0, "36"), (5.0, "01"),
])
def test_designator_is_the_landing_heading_in_tens(heading, number):
    assert designator(heading) == number


@pytest.mark.parametrize("heading,ref,number", [
    (145.0, "14/32", "14"), (325.0, "14/32", "32"),  # Arland: on the half, ref decides
    (75.0, "08/26", "08"), (255.0, "08/26", "26"),
    (213.0, "03L/21R", "21"), (33.0, "03L/21R", "03"),
    (75.0, "27", "08"),                     # a ref that disagrees is not painted
    (75.0, "", "08"), (75.0, None, "08"), (75.0, "RWY", "08"),
])
def test_the_ref_decides_when_it_agrees_with_the_heading(heading, ref, number):
    from services.runway_furniture import end_number
    assert end_number(heading, ref) == number


def test_both_ends_get_their_own_number_read_along_the_landing():
    items, stats = plan_runway_furniture([(_runway(75.0), 40.0)], BOUNDS)
    digits = _by_kind(items, "digit")
    assert stats["threshold"] == 2 and len(digits) == 4
    names = sorted(Path(d.path).stem[-1] for d in digits)
    assert names == ["0", "2", "6", "8"]
    start = [d for d in digits if math.hypot(d.x - 1000.0, d.z - 1000.0) < 100.0]
    assert {round(d.yaw) for d in start} == {75}


def test_tens_on_the_pilots_left_units_on_the_right():
    # Landing north at the south end: west is left.
    items, _ = plan_runway_furniture([(_runway(0.0), 40.0)], BOUNDS)
    south = [d for d in _by_kind(items, "digit") if d.z < 1100.0]
    assert len(south) == 2
    left = min(south, key=lambda d: d.x)
    right = max(south, key=lambda d: d.x)
    assert left.path.endswith("Runway_Num3.et") and right.path.endswith("Runway_Num6.et")
    assert left.x == pytest.approx(1000.0 - cfg.RUNWAY_DIGIT_ACROSS_M)
    assert left.z == pytest.approx(1000.0 + cfg.RUNWAY_DIGITS_AT_M)


# --- the layout ----------------------------------------------------------------

def test_a_40m_runway_carries_everything_once_per_end():
    items, stats = plan_runway_furniture([(_runway(30.0), 40.0)], BOUNDS)
    assert items
    assert len(_by_kind(items, "keys")) == 4           # a pair per end
    assert len(_by_kind(items, "digit")) == 4
    dashes = _by_kind(items, "dash")
    assert len(dashes) == int((1200 - 2 * cfg.RUNWAY_DASH_FROM_M) // cfg.RUNWAY_DASH_PITCH_M) + 1
    # Dashes lie on the centre line, long side (local X) along it.
    for d in dashes:
        assert (d.yaw + 90.0) % 360.0 == pytest.approx(30.0, abs=1e-6)
    edge = _by_kind(items, "edge_light")
    assert len(edge) % 2 == 0 and len(edge) >= 2 * 1200 / cfg.RUNWAY_EDGE_LIGHT_PITCH_M
    assert len(_by_kind(items, "threshold_light")) >= 2 * 14


def test_edge_lights_stand_just_outside_the_built_width():
    width = 45.0
    items, _ = plan_runway_furniture([(_runway(90.0), width)], BOUNDS)
    edge = _by_kind(items, "edge_light")
    assert edge
    offsets = {round(abs(i.z - 1000.0), 3) for i in edge}
    assert offsets == {width / 2 + cfg.RUNWAY_EDGE_LIGHT_OUTSIDE_M}


def test_keys_stay_on_the_runway():
    for width, expected in ((40.0, 2), (60.0, 2), (30.0, 1), (20.0, 0)):
        items, _ = plan_runway_furniture([(_runway(90.0), width)], BOUNDS)
        keys = _by_kind(items, "keys")
        assert len(keys) == 2 * expected, width
        half_keys = cfg.RUNWAY_FURNITURE["keys"].size_z / 2
        for k in keys:
            assert abs(k.z - 1000.0) + half_keys <= width / 2 + 2.0 + 1e-6


def test_a_short_strip_gets_edge_lights_only():
    items, stats = plan_runway_furniture([(_runway(90.0, length=250.0), 20.0)], BOUNDS)
    assert _by_kind(items, "edge_light")
    assert stats.get("short") == 1
    assert not [i for i in items if i.kind != "edge_light"]


def test_an_end_cut_by_the_map_edge_gets_no_threshold():
    line = [(1.0, 2000.0), (1501.0, 2000.0)]
    items, stats = plan_runway_furniture([(line, 40.0)], BOUNDS)
    assert stats["threshold"] == 1 and stats["cut_end"] == 1
    digits = _by_kind(items, "digit")
    assert len(digits) == 2 and all(d.x > 1000.0 for d in digits)


def test_a_runway_in_two_ways_gets_no_threshold_where_they_join():
    a = [(1000.0, 1000.0), (1600.0, 1000.0)]
    b = [(1600.0, 1000.0), (2400.0, 1000.0)]
    items, stats = plan_runway_furniture([(a, 40.0), (b, 40.0)], BOUNDS)
    assert stats["threshold"] == 2 and stats["joined_end"] == 2
    digits = _by_kind(items, "digit")
    assert {round(d.x) for d in digits} == {
        round(1000.0 + cfg.RUNWAY_DIGITS_AT_M), round(2400.0 - cfg.RUNWAY_DIGITS_AT_M)}


def test_bearing_is_clockwise_from_north():
    assert bearing_deg(0.0, 1.0) == pytest.approx(0.0)
    assert bearing_deg(1.0, 0.0) == pytest.approx(90.0)
    assert bearing_deg(0.0, -1.0) == pytest.approx(180.0)


# --- heights ---------------------------------------------------------------------

class _Flat:
    def __init__(self, y):
        self.y = y

    def at(self, x, z):
        import numpy as np
        return np.full(len(x), self.y)


def test_decals_lie_a_centimetre_up_lights_on_the_ground():
    items, _ = plan_runway_furniture([(_runway(90.0), 40.0)], BOUNDS)
    ents = furniture_entities(items, _Flat(57.0))
    assert len(ents) == len(items)
    for ent in ents:
        y = ent["coords"][1]
        if ent["item"].cls == "StaticModelEntity":
            assert y == pytest.approx(57.0)
        else:
            assert y == pytest.approx(57.01)


def test_nothing_without_the_ground():
    items, _ = plan_runway_furniture([(_runway(90.0), 40.0)], BOUNDS)
    assert items and furniture_entities(items, None) == []


# --- the measured rows -------------------------------------------------------------

FIXTURE = Path(__file__).parent / "fixtures" / "runway_furniture_425_measured.jsonl"
ROWS = {}
for _line in FIXTURE.read_text(encoding="utf-8").splitlines():
    _row = json.loads(_line)
    ROWS[_row["ref"][18:]] = (_row["ref"][1:17], _row)
ALL = list(cfg.RUNWAY_FURNITURE.values()) + list(cfg.RUNWAY_DIGITS)


def test_fixture_has_every_prefab_and_the_control():
    assert len(ROWS) == len(ALL) + 1
    assert any("House_Village_E_1I01" in p for p in ROWS)


@pytest.mark.parametrize("prefab", ALL, ids=lambda p: Path(p.path).stem)
def test_every_row_is_the_measurement(prefab):
    guid, row = ROWS[prefab.path]
    assert row["created"] is True
    assert prefab.guid == guid
    assert prefab.cls == row["class"]
    assert row["relative_y"] == 0              # coords Y is an altitude
    mn, mx = row["mins"], row["maxs"]
    assert prefab.size_x == pytest.approx(mx[0] - mn[0], abs=0.01)
    assert prefab.size_z == pytest.approx(mx[2] - mn[2], abs=0.01)


def test_every_guid_is_in_the_game_database():
    from tests.vanilla_resources import load_snapshot
    resources = load_snapshot()["resources"]
    for prefab in ALL:
        assert resources.get(prefab.path) == prefab.guid, prefab.path


# --- end to end: OSM way -> roads.layer -> airfield.layer ---------------------------

def test_a_mapped_runway_gets_its_furniture_layer_with_the_ref_painted():
    import numpy as np

    from services.aeroways import aeroway_road_features
    from services.coordinate_transformer import CoordinateTransformer
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from services.road_processor import classify_road_features, process_roads

    size, cell = (2048.0, 2048.0), 2.0
    bbox = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}
    tr = CoordinateTransformer(bbox=bbox, crs="EPSG:3006", terrain_size_m=size)
    # Bearing 145.5: the heading alone says 15/33; the ref "14/32" decides.
    t = math.radians(145.5)
    a = (700.0, 1500.0)
    b = (a[0] + math.sin(t) * 1100.0, a[1] + math.cos(t) * 1100.0)
    coords = [list(tr.local_to_wgs84(x, z)) for x, z in (a, b)]
    feats, _ = aeroway_road_features({"type": "FeatureCollection", "features": [{
        "type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {"osm_id": 7, "aeroway": "runway", "surface": "asphalt",
                       "width": "45", "ref": "14/32"},
    }]})
    classified = classify_road_features({"type": "FeatureCollection", "features": feats}, None, "SE")
    roads = process_roads(classified, "SE")
    assert roads["roads"] and roads["roads"][0]["runway_ref"] == "14/32"
    assert roads["roads"][0]["built_width_m"] == 45.0

    n = int(size[0] / cell) + 1
    gen = EnfusionProjectGenerator(
        map_name="RunwayTest",
        metadata={"heightmap": {"dimensions": f"{n}x{n}", "grid_cell_size_m": cell},
                  "elevation": {"min_elevation_m": 50, "max_elevation_m": 60}},
        road_data=roads, transformer=tr, elevation_array=np.full((n, n), 55.0),
    )
    gen._reset_naming_state()
    roads_layer = gen._generate_roads_layer()
    assert "RoadWidth 45" in roads_layer
    text = gen._generate_airfield_layer()
    assert text is not None
    assert gen.airfield_counts["threshold"] == 2
    assert "Runway_Num1.et" in text and "Runway_Num4.et" in text
    assert "Runway_Num3.et" in text and "Runway_Num2.et" in text
    assert "Runway_Num5.et" not in text
    for prefab in (cfg.RUNWAY_FURNITURE["keys"], cfg.RUNWAY_FURNITURE["edge_light"]):
        assert f'{prefab.cls} : "{{{prefab.guid}}}{prefab.path}"' in text
