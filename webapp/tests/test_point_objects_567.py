"""#567: bus stops, water towers, lighthouses, chimneys, silos and tanks,
wayside crosses and wells through the landmark chain.

The config rows are checked against the Workbench probe's own rows
(fixtures/point_objects_567_measured.jsonl); every placement rule is tested
on populated input, presence first, then the rule that leaves one out."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box, shape

from config.landmarks import (
    BUS_SHED_EDGE_GAP_M,
    BUS_SHEDS,
    BUS_SIGN,
    BUS_SIGN_EDGE_GAP_M,
    LANDMARK_CROSSES,
    LANDMARK_HEIGHT_DEFAULT,
    LANDMARK_HEIGHT_LADDERS,
    LANDMARK_PREFABS,
    LANDMARK_SHRINES,
    LANDMARK_SILO_02_COLOURS,
    LANDMARK_WELL_01_SINK_M,
    LANDMARK_WELLS,
)
from services.coordinate_transformer import CoordinateTransformer
from services.landmarks import (
    LandmarkSpot,
    StopRoad,
    claim_buildings,
    footprint,
    landmark_entities,
    landmark_kind,
    landmark_prefab,
    place_by_roads,
    plan_landmarks,
    wants_shelter,
)
from services.osm_service import (
    CATEGORY_SELECTORS, _matches_category, _process_landmark_elements,
    split_elements_by_category,
)

CELL = 2.0
N = 513
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}

FIXTURE = Path(__file__).parent / "fixtures" / "point_objects_567_measured.jsonl"
ROWS = {}
for _line in FIXTURE.read_text(encoding="utf-8").splitlines():
    _row = json.loads(_line)
    ROWS[_row["ref"][18:-3].rsplit("/", 1)[1]] = _row
NEW_PREFABS = sorted(ROWS)


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _point(transformer, x, z, osm_id=1, **props):
    lon, lat = transformer.local_to_wgs84(x, z)
    base = {"osm_id": osm_id, "osm_type": "node", "man_made": "", "natural": "",
            "tower_type": "", "height": "", "building": "", "name": "",
            "highway": "", "historic": "", "shelter": "", "diameter_m": ""}
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {**base, **props}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# ---------------------------------------------------------------------------
# The config is the measurement
# ---------------------------------------------------------------------------

def test_fixture_is_populated():
    assert len(ROWS) == 24
    assert all(row["created"] for row in ROWS.values())


@pytest.mark.parametrize("name", NEW_PREFABS)
def test_every_row_is_the_measurement(name):
    row, p = ROWS[name], LANDMARK_PREFABS[name]
    assert p.guid == row["ref"][1:17]
    assert p.path == row["ref"][18:]
    assert p.cls == row["class"]
    assert p.relative_y is bool(row["relative_y"])
    mn, mx = row["mins"], row["maxs"]
    assert p.size_x == pytest.approx(mx[0] - mn[0], abs=0.002)
    assert p.size_z == pytest.approx(mx[2] - mn[2], abs=0.002)
    assert p.height == pytest.approx(mx[1], abs=0.002)
    assert p.centre_x == pytest.approx((mx[0] + mn[0]) / 2, abs=0.002)
    assert p.centre_z == pytest.approx((mx[2] + mn[2]) / 2, abs=0.002)


def test_relative_y_matches_where_the_probe_put_it():
    # Spawned 10 m up: a RELATIVE_Y prefab came back 10 m above the terrain,
    # an absolute one at y 10.
    for name, row in ROWS.items():
        if row["relative_y"]:
            assert row["origin_y"] - row["terrain_y"] == pytest.approx(10.0, abs=0.01), name
        else:
            assert row["origin_y"] == pytest.approx(10.0, abs=0.01), name


def test_every_choice_names_a_measured_prefab():
    from config import landmarks as L

    names = set(BUS_SHEDS) | {BUS_SIGN} | set(LANDMARK_CROSSES) | set(LANDMARK_SHRINES)
    names |= set(LANDMARK_WELLS) | set(LANDMARK_SILO_02_COLOURS) | {L.LANDMARK_TANK_DEFAULT}
    names |= {p for _, p in L.LANDMARK_TANK_BY_DIAMETER_M}
    names |= {p for _, p in L.LANDMARK_SILO_BY_DIAMETER_M if p != "Silo_02"}
    for ladder in LANDMARK_HEIGHT_LADDERS.values():
        names |= set(ladder)
        assert [LANDMARK_PREFABS[p].height for p in ladder] == sorted(
            LANDMARK_PREFABS[p].height for p in ladder)
    names |= set(LANDMARK_HEIGHT_DEFAULT.values())
    assert names <= set(ROWS)


# ---------------------------------------------------------------------------
# Fetched, and the classifier mirrors the selectors
# ---------------------------------------------------------------------------

def _node(osm_id, **tags):
    return {"type": "node", "id": osm_id, "lon": 16.01, "lat": 59.005, "tags": tags}


def _way(osm_id, ring, **tags):
    return {"type": "way", "id": osm_id, "tags": tags,
            "geometry": [{"lon": lon, "lat": lat} for lon, lat in ring]}


NEW_TAGS = [
    {"highway": "bus_stop"},
    {"man_made": "water_tower"}, {"man_made": "lighthouse"}, {"man_made": "chimney"},
    {"man_made": "silo"}, {"man_made": "storage_tank"}, {"man_made": "water_well"},
    {"historic": "wayside_cross"}, {"historic": "wayside_shrine"},
]


@pytest.mark.parametrize("tags", NEW_TAGS)
def test_each_new_tag_has_a_selector_and_a_classifier_row(tags):
    (key, value), = tags.items()
    text = " ".join(CATEGORY_SELECTORS["landmarks"])
    assert f'node["{key}"' in text and value in text
    assert _matches_category("landmarks", "node", tags)


def test_a_bus_stop_is_a_node_only_in_both():
    text = " ".join(CATEGORY_SELECTORS["landmarks"])
    assert 'way["highway"' not in text
    assert not _matches_category("landmarks", "way", {"highway": "bus_stop"})
    for tags in NEW_TAGS[1:]:
        assert _matches_category("landmarks", "way", tags)


def test_split_takes_the_new_tags_and_nothing_near_them():
    elements = [_node(i + 1, **t) for i, t in enumerate(NEW_TAGS)]
    elements += [_node(100, highway="street_lamp"), _node(101, historic="memorial"),
                 _node(102, man_made="windmill")]
    split = split_elements_by_category(elements, categories=("landmarks",))
    assert sorted(e["id"] for e in split["landmarks"]) == list(range(1, len(NEW_TAGS) + 1))


def test_a_way_keeps_its_size_and_the_stop_its_tags():
    # 0.0002 deg of longitude at 59 N is 11.5 m, of latitude 22.1 m.
    ring = [(16.0, 59.0), (16.0002, 59.0), (16.0002, 59.0002), (16.0, 59.0002), (16.0, 59.0)]
    silo, stop = _process_landmark_elements([
        _way(7, ring, man_made="silo"),
        _node(8, highway="bus_stop", shelter="yes", name="Torget"),
    ])
    assert silo["properties"]["diameter_m"] == pytest.approx(math.hypot(11.47, 22.11), abs=0.2)
    assert silo["properties"]["kind"] == "silo"
    assert stop["properties"]["highway"] == "bus_stop"
    assert stop["properties"]["shelter"] == "yes"
    assert stop["properties"]["diameter_m"] == ""


# ---------------------------------------------------------------------------
# Which kind, which prefab
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("props, kind", [
    ({"highway": "bus_stop"}, "bus_stop"),
    ({"highway": "bus_stop", "osm_type": "way"}, None),
    ({"man_made": "water_tower", "building": "yes"}, "water_tower"),
    ({"man_made": "lighthouse"}, "lighthouse"),
    ({"man_made": "chimney"}, "chimney"),
    ({"man_made": "chimney", "inside_building": True}, None),
    ({"man_made": "silo"}, "silo"),
    ({"man_made": "storage_tank"}, "storage_tank"),
    ({"man_made": "water_well"}, "well"),
    ({"historic": "wayside_cross"}, "cross"),
    ({"historic": "wayside_shrine"}, "cross"),
    # The masts keep their old rule: a building is the buildings layer's.
    ({"man_made": "mast", "building": "yes"}, None),
])
def test_kind(props, kind):
    assert landmark_kind(props)[0] == kind


@pytest.mark.parametrize("kind, height, prefab", [
    ("water_tower", "", "WaterTower_01"),
    ("water_tower", "8", "WaterTower_USSR_02_short"),
    ("water_tower", "20 m", "WaterTower_USSR_02_tall"),
    ("water_tower", "30", "WaterTower_01"),
    ("water_tower", "60", "WaterTower_01"),
    ("lighthouse", "", "LighthouseSmall_01"),
    ("lighthouse", "6", "LightBeacon_01"),
    ("lighthouse", "28", "Lighthouse_04"),
    ("lighthouse", "35", "LighthouseMedium_01"),
    ("chimney", "", "SmokestackBrick_E_01"),
    ("chimney", "30", "SmokestackBrick_E_01"),
    ("chimney", "45", "SmokestackMetal_E_01"),
    ("chimney", "120", "SmokestackMetal_E_01"),
])
def test_by_height(kind, height, prefab):
    assert landmark_prefab(kind, {"height": height}, 1) == prefab


@pytest.mark.parametrize("kind, props, prefab", [
    ("silo", {"diameter_m": 3.0}, "Silo_01"),
    ("silo", {"diameter_m": 6.0}, "Silo_02"),
    ("silo", {"height": "8"}, "Silo_01"),
    ("silo", {}, "Silo_02"),
    ("storage_tank", {"diameter_m": 6.0}, "FuelTank_01_grey"),
    ("storage_tank", {"diameter_m": 12.4}, "FuelTank_01_grey"),
    ("storage_tank", {"diameter_m": 17.2}, "FuelTank_03_grey"),
    ("storage_tank", {"diameter_m": 25.0}, "FuelTank_03_grey"),
    ("storage_tank", {}, "FuelTank_01_grey"),
])
def test_by_diameter(kind, props, prefab):
    got = landmark_prefab(kind, props, 4)
    if prefab == "Silo_02":
        assert got in LANDMARK_SILO_02_COLOURS
    else:
        assert got == prefab


def test_crosses_shrines_and_wells():
    assert landmark_prefab("cross", {"historic": "wayside_cross"}, 3) in LANDMARK_CROSSES
    assert landmark_prefab("cross", {"historic": "wayside_shrine"}, 3) in LANDMARK_SHRINES
    assert {landmark_prefab("well", {}, i) for i in range(4)} == set(LANDMARK_WELLS)


def test_shelter_tag_and_the_untagged_share():
    assert wants_shelter({"shelter": "yes"}, 1) is True
    assert wants_shelter({"shelter": "separate"}, 1) is True
    assert wants_shelter({"shelter": "no"}, 1) is False
    # Owner decision 2026-12-16: untagged stops get the sign, not a shed.
    assert not any(wants_shelter({}, i) for i in range(1, 5001))
    assert not wants_shelter({"shelter": ""}, 7) and not wants_shelter({"shelter": "unknown"}, 7)
    assert landmark_prefab("bus_stop", {}, 5) == BUS_SIGN
    assert landmark_prefab("bus_stop", {"shelter": "no"}, 5) == BUS_SIGN
    assert landmark_prefab("bus_stop", {"shelter": "yes"}, 5) in BUS_SHEDS


# ---------------------------------------------------------------------------
# A building that is the object
# ---------------------------------------------------------------------------

def _square(lon, lat, side_m):
    dlon = side_m / (111320.0 * math.cos(math.radians(lat))) / 2
    dlat = side_m / 110540.0 / 2
    return {"type": "Feature", "properties": {"building": "yes"},
            "geometry": box(lon - dlon, lat - dlat, lon + dlon, lat + dlat).__geo_interface__}


def _lm(lon, lat, **props):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"osm_id": 1, "osm_type": "node", **props}}


def test_a_small_outline_is_the_object():
    tower = _lm(16.01, 59.005, man_made="water_tower")
    house = _square(16.015, 59.005, 10)
    outline = _square(16.01, 59.005, 12)
    blds = _fc(outline, house)
    kept, stats = claim_buildings(_fc(tower), blds)
    assert stats == {"claimed": 1, "inside_building": 0}
    # The building stays (levelled and de-overlapped as any other); the
    # generator holds it back for the tower and places it if the tower has
    # no room.
    assert kept is blds
    ring = tower["properties"]["claimed_outline"]
    assert Polygon(ring).equals(shape(outline["geometry"]))
    assert tower["properties"]["diameter_m"] == pytest.approx(2 * math.sqrt(144 / math.pi), rel=0.02)
    assert landmark_kind(tower["properties"])[0] == "water_tower"


def test_a_chimney_on_a_factory_is_left_out_and_the_factory_kept():
    chimney = _lm(16.01, 59.005, man_made="chimney")
    factory = _square(16.01, 59.005, 60)
    kept, stats = claim_buildings(_fc(chimney), _fc(factory))
    assert stats == {"claimed": 0, "inside_building": 1}
    assert kept["features"] == [factory]
    assert landmark_kind(chimney["properties"]) == (None, "inside_building")


def test_wells_masts_and_stops_claim_nothing():
    blds = _fc(_square(16.01, 59.005, 8))
    feats = _fc(_lm(16.01, 59.005, man_made="water_well"), _lm(16.01, 59.005, man_made="mast"),
                _lm(16.01, 59.005, highway="bus_stop"))
    kept, stats = claim_buildings(feats, blds)
    assert kept is blds and stats == {"claimed": 0, "inside_building": 0}


def test_no_landmarks_no_change():
    blds = _fc(_square(16.01, 59.005, 8))
    assert claim_buildings(None, blds) == (blds, {"claimed": 0, "inside_building": 0})


# ---------------------------------------------------------------------------
# Beside the road
# ---------------------------------------------------------------------------

ROAD = StopRoad(LineString([(0.0, 500.0), (1000.0, 500.0)]), 3.0, "secondary")


def _stop(x, z, prefab, osm_id=1):
    return LandmarkSpot(kind="bus_stop", prefab=prefab, osm_id=osm_id, osm_type="node",
                        x=x, z=z, yaw=0.0, shelter=prefab in BUS_SHEDS)


def _place(spots, roads=(ROAD,), ground=(), heights=None, notes=None):
    stats: dict = {}
    return place_by_roads(list(spots), list(roads), list(ground), heights, stats, notes), stats


def test_a_shed_stands_outside_the_edge_on_the_nodes_side_facing_the_road():
    notes: dict = {}
    (shed, sign), stats = _place([_stop(300, 508, "BusShed_E_01_blue")], notes=notes)
    assert shed.prefab == "BusShed_E_01_blue" and sign.prefab == BUS_SIGN
    p = LANDMARK_PREFABS["BusShed_E_01_blue"]
    assert shed.z == pytest.approx(500 + 3.0 + BUS_SHED_EDGE_GAP_M + p.centre_z + p.size_z / 2,
                                   abs=0.01)
    assert shed.x == pytest.approx(300, abs=0.01)
    # +Z points at the road: due south.
    assert shed.yaw == pytest.approx(180.0, abs=0.01)
    # Its box keeps the gap to the built edge.
    assert footprint(shed).bounds[1] == pytest.approx(500 + 3.0 + BUS_SHED_EDGE_GAP_M, abs=0.01)
    assert sign.z == pytest.approx(500 + 3.0 + BUS_SIGN_EDGE_GAP_M, abs=0.01)
    assert abs(sign.x - shed.x) == pytest.approx(3.5, abs=0.01)
    assert sign.yaw == pytest.approx(0.0, abs=0.01)     # +Z away from the road
    # Placed is not left out: the setup guide prints stats as "Left out".
    assert stats == {} and notes == {"bus_shed": 1, "bus_sign": 1}


def test_the_other_side_and_the_centre_line():
    (shed, _), _ = _place([_stop(300, 492, "BusShed_E_01_green")])
    assert shed.z < 500 - 3.0 and shed.yaw == pytest.approx(0.0, abs=0.01)
    # On the centre line: the right of the way (it runs east, so south).
    (shed, _), _ = _place([_stop(300, 500.2, "BusShed_E_01_green")])
    assert shed.z < 500


def test_shelter_no_is_the_sign_alone():
    (sign,), stats = _place([_stop(300, 508, BUS_SIGN)])
    assert sign.prefab == BUS_SIGN and stats == {}


def test_a_shed_with_no_room_gives_way_to_the_sign():
    house = box(296, 505.5, 304, 515)     # where the shed would stand, not the sign
    (sign,), stats = _place([_stop(300, 508, "BusShed_E_01_blue")], ground=[house])
    assert sign.prefab == BUS_SIGN
    assert stats["bus_shed_no_room"] == 1


def test_a_shed_on_a_ditch_gives_way_to_the_sign():
    class Ditch:
        def at(self, xs, zs):
            zs = np.asarray(zs, dtype=float)
            return np.where(zs > 505.0, 99.0, 100.0)

    (sign,), stats = _place([_stop(300, 508, "BusShed_E_01_blue")], heights=Ditch())
    assert sign.prefab == BUS_SIGN and stats["bus_shed_on_slope"] == 1


def test_no_road_no_stop():
    assert _place([_stop(300, 560, BUS_SIGN)]) == ([], {"bus_stop_no_road": 1})
    path = StopRoad(LineString([(0.0, 500.0), (1000.0, 500.0)]), 1.0, "footway")
    assert _place([_stop(300, 503, BUS_SIGN)], roads=[path]) == ([], {"bus_stop_no_road": 1})
    deck = StopRoad(ROAD.line, 3.0, "secondary", bridge=True)
    assert _place([_stop(300, 508, BUS_SIGN)], roads=[deck]) == ([], {"bus_stop_on_bridge": 1})


def test_a_stop_stands_on_its_sidewalk_and_platform_not_a_cycleway():
    def way(highway, z):
        return StopRoad(LineString([(0.0, z), (1000.0, z)]), 1.0, highway)

    # A sidewalk 1 m outside the edge, where shed and sign stand.
    for highway in ("footway", "platform", "pedestrian", "path"):
        notes: dict = {}
        placed, stats = _place([_stop(300, 508, "BusShed_E_01_blue")],
                               roads=[ROAD, way(highway, 505.0)], notes=notes)
        assert notes == {"bus_shed": 1, "bus_sign": 1}, highway
    placed, stats = _place([_stop(300, 508, "BusShed_E_01_blue")],
                           roads=[ROAD, way("cycleway", 505.0)])
    assert placed == [] and stats == {"bus_shed_no_room": 1, "bus_stop_no_room": 1}


def test_a_sign_is_a_pole_with_no_margin():
    # A fence 0.4 m behind the sign's box: room for the pole, not a shed.
    fence = box(0, 500 + 3.0 + BUS_SIGN_EDGE_GAP_M + 0.6 + 0.4, 1000, 520)
    (sign,), stats = _place([_stop(300, 508, "BusShed_E_01_blue")], ground=[fence])
    assert sign.prefab == BUS_SIGN and stats == {"bus_shed_no_room": 1}


def test_no_room_at_all_no_stop():
    wall = box(0, 503.5, 1000, 520)
    assert _place([_stop(300, 508, "BusShed_E_01_blue")], ground=[wall])[0] == []


def test_a_cross_faces_the_road_and_a_far_one_keeps_its_yaw():
    near = LandmarkSpot(kind="cross", prefab="CalvarySmall_01", osm_id=2, osm_type="node",
                        x=200, z=490, yaw=33.0)
    far = LandmarkSpot(kind="cross", prefab="CalvarySmall_01", osm_id=3, osm_type="node",
                       x=200, z=400, yaw=33.0)
    notes: dict = {}
    kept, stats = _place([near, far], notes=notes)
    assert [s.osm_id for s in kept] == [2, 3]
    assert near.yaw == pytest.approx(0.0, abs=0.01)     # north, to the road
    assert far.yaw == 33.0
    assert stats == {} and notes == {"cross_facing_road": 1}


def test_new_kinds_keep_off_the_built_road_but_not_its_verge():
    def well(x, z):
        return LandmarkSpot(kind="well", prefab="Well_01", osm_id=4, osm_type="node", x=x, z=z, yaw=0.0)

    beside = well(100, 505.0)       # 2 m from the edge
    on = well(200, 502.0)
    verge = LineString([(0.0, 500.0), (1000.0, 500.0)]).buffer(3.0 + 5.0)
    # The trees' verge is not passed in as ground: only the road as built.
    kept, stats = _place([beside, on])
    assert kept == [beside] and stats == {"on_road": 1}
    kept, _ = _place([well(100, 505.0)], ground=[verge])
    assert kept == []


def test_the_left_out_count_names_what_was_reached():
    def well(x, z, i):
        return LandmarkSpot(kind="well", prefab="Well_01", osm_id=i, osm_type="node", x=x, z=z, yaw=0.0)

    house, pond = box(95, 595, 105, 605), box(195, 595, 205, 605)
    kept, stats = _place([well(100, 600, 1), well(200, 600, 2), well(300, 600, 3), well(300.5, 600, 4)],
                         ground=[("building", house), pond])
    assert [s.osm_id for s in kept] == [3]
    assert stats == {"on_building": 1, "on_taken_ground": 1, "on_placed": 1}


def test_old_kinds_pass_through():
    mast = LandmarkSpot(kind="tower", prefab="TransmitterTower_01", osm_id=5, osm_type="node",
                        x=300, z=500, yaw=0.0)
    assert _place([mast]) == ([mast], {})


# ---------------------------------------------------------------------------
# On the ground
# ---------------------------------------------------------------------------

def test_well_01_is_sunk_and_the_sign_stands_on_the_ground():
    from services.forest_planter import TerrainHeights

    heights = TerrainHeights(np.full((N, N), 120.0), CELL)
    spots = [LandmarkSpot(kind="well", prefab="Well_01", osm_id=1, osm_type="node", x=10, z=10, yaw=0),
             LandmarkSpot(kind="well", prefab="Well_02_green", osm_id=2, osm_type="node", x=20, z=10, yaw=0),
             LandmarkSpot(kind="bus_stop", prefab=BUS_SIGN, osm_id=3, osm_type="node", x=30, z=10, yaw=0),
             LandmarkSpot(kind="water_tower", prefab="WaterTower_01", osm_id=4, osm_type="node",
                          x=100, z=100, yaw=0)]
    ys = [e["coords"][1] for e in landmark_entities(spots, heights)]
    assert ys == [pytest.approx(-LANDMARK_WELL_01_SINK_M), 0.0, pytest.approx(120.0), 0.0]


# ---------------------------------------------------------------------------
# The layer, on a populated map
# ---------------------------------------------------------------------------

def _generator(transformer, landmarks, water_bed=None):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="PointObjects567",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 100, "max_elevation_m": 305},
        },
        road_data={"roads": []},
        transformer=transformer,
        elevation_array=np.full((N, N), 100.0),
        landmark_features=landmarks,
    )
    gen._reset_naming_state()
    gen.water_bed_mask = water_bed
    road = {"highway_type": "secondary", "width_m": 6.0, "osm_id": 77}
    gen._road_lines_written = [(road, [(0.0, 500.0), (1000.0, 500.0)])]
    # The trees' verge of that road, as the roads layer records it.
    first = len(gen._clear_ground)
    gen._keep_clear(LineString([(0.0, 500.0), (1000.0, 500.0)]).buffer(3.0 + 1.5))
    gen._road_ground_ids.update(id(g) for g in gen._clear_ground[first:])
    return gen


def test_layer_writes_every_new_kind(transformer):
    gen = _generator(transformer, _fc(
        _point(transformer, 300, 508, osm_id=11, highway="bus_stop", shelter="yes"),
        _point(transformer, 600, 492, osm_id=12, highway="bus_stop", shelter="no"),
        _point(transformer, 200, 700, osm_id=13, man_made="water_tower", height="30"),
        _point(transformer, 400, 700, osm_id=14, man_made="lighthouse"),
        _point(transformer, 600, 700, osm_id=15, man_made="chimney", height="45"),
        _point(transformer, 800, 700, osm_id=16, man_made="silo", diameter_m=3.0),
        _point(transformer, 200, 300, osm_id=17, man_made="storage_tank", diameter_m=20.0),
        _point(transformer, 450, 496, osm_id=18, historic="wayside_cross"),
        _point(transformer, 800, 300, osm_id=19, man_made="water_well"),
    ))
    text = gen._generate_landmarks_layer()
    assert text is not None
    counts = gen.landmark_counts
    shed = BUS_SHEDS[11 % len(BUS_SHEDS)]
    assert counts[shed] == 1 and counts[BUS_SIGN] == 2
    for name in ("WaterTower_01", "LighthouseSmall_01", "SmokestackMetal_E_01", "Silo_01",
                 "FuelTank_03_grey", LANDMARK_CROSSES[18 % 2], LANDMARK_WELLS[19 % 2]):
        assert counts[name] == 1, name
    for name in counts:
        p = LANDMARK_PREFABS[name]
        assert f'{p.cls} : "{{{p.guid}}}{p.path}"' in text
    # Nothing was left out: every stat is a reason something was.
    assert gen.landmark_stats == {}
    # The street lights keep off the shed and the signs.
    assert len(gen._landmark_roadside) == sum(counts.values())


def test_layer_leaves_out_by_the_rules(transformer):
    bed = np.zeros((N, N), dtype=bool)
    bed[: N // 4, :] = True          # the north quarter is sea (rows grow south)
    gen = _generator(transformer, _fc(
        _point(transformer, 300, 508, osm_id=21, highway="bus_stop", shelter="yes"),
        _point(transformer, 500, 950, osm_id=22, man_made="lighthouse"),
        _point(transformer, 300, 501, osm_id=23, man_made="water_well"),
        _point(transformer, 600, 700, osm_id=24, man_made="chimney", inside_building=True),
        _point(transformer, 500, 100, osm_id=25, highway="bus_stop"),
    ), water_bed=bed)
    # A house where the shed would stand.
    gen._building_boxes.append([(296, 505.5), (304, 505.5), (304, 515), (296, 515)])
    gen._generate_landmarks_layer()
    assert BUS_SIGN in gen.landmark_counts
    assert not set(gen.landmark_counts) & set(BUS_SHEDS)
    stats = gen.landmark_stats
    assert stats["bus_shed_no_room"] == 1
    assert stats["lighthouse_in_water"] == 1
    assert stats["on_road"] == 1                  # the well on the road
    assert stats["skipped_inside_building"] == 1
    assert stats["bus_stop_no_road"] == 1


def test_a_map_without_them_is_unchanged(transformer):
    from services.landmarks import plan_landmarks as plan

    mast = _point(transformer, 200, 300, osm_id=11, man_made="mast")
    gen = _generator(transformer, _fc(mast))
    text = gen._generate_landmarks_layer()
    assert gen.landmark_counts == {"TransmitterTower_01_small": 1}
    assert gen._landmark_roadside == []
    assert "BusShed" not in text and "SignBusStop" not in text
    spots, stats = plan(_fc(mast), transformer, SIZE)
    assert [s.kind for s in spots] == ["tower"] and stats == {}


# ---------------------------------------------------------------------------
# A claimed outline: kept, its smaller prefab, the garden fences off it
# ---------------------------------------------------------------------------

def test_the_claim_keeps_the_outline():
    tank = _lm(16.01, 59.005, man_made="storage_tank")
    claim_buildings(_fc(tank), _fc(_square(16.01, 59.005, 12)))
    ring = tank["properties"]["claimed_outline"]
    assert len(ring) == 5 and ring[0] == ring[-1]
    assert min(x for x, _ in ring) < 16.01 < max(x for x, _ in ring)


def test_a_big_tank_with_no_room_is_the_small_one():
    def tank(i):
        return LandmarkSpot(kind="storage_tank", prefab="FuelTank_03_grey", osm_id=i,
                            osm_type="way", x=300, z=700, yaw=0.0)

    shed = box(305, 690, 312, 710)        # 5 m east: room for 5 m, not 16 m
    notes: dict = {}
    (kept,), stats = _place([tank(1)], ground=[("building", shed)], notes=notes)
    assert kept.prefab == "FuelTank_01_grey" and stats == {} and notes == {"smaller_prefab": 1}
    wall = box(301, 690, 312, 710)
    kept, stats = _place([tank(2)], ground=[("building", wall)])
    assert kept == [] and stats == {"on_building": 1}


def test_garden_fences_keep_off_a_claimed_outline(tmp_path):
    import tests.test_forest_planter as T
    from tests.test_gardens import _houses
    from services.enfusion_project_generator import EnfusionProjectGenerator

    def plan(name, landmarks=None):
        gen = EnfusionProjectGenerator(
            map_name="T", metadata=T._metadata(), road_data={"roads": [T._road()]},
            transformer=T._Transformer(), elevation_array=T._plane(2049, 2049),
            forest_features=T._collection(), water_features=T._collection(),
            building_data={"buildings": _houses(["house"], at=[(1.10, 1.15)])},
            landmark_features=landmarks,
        )
        gen.generate_all(tmp_path / name)
        return gen._garden_plan

    before = plan("a")
    assert before is not None and before.edges
    mid = before.edges[0].line.interpolate(0.5, normalized=True)
    square = box(mid.x - 3, mid.y - 3, mid.x + 3, mid.y + 3)
    assert any(e.line.intersects(square) for e in before.edges)
    ring = [[x / 1000.0, z / 1000.0] for x, z in square.exterior.coords]
    tank = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [mid.x / 1000.0, mid.y / 1000.0]},
            "properties": {"osm_id": 5, "osm_type": "node", "man_made": "storage_tank",
                           "claimed_building_m2": 36.0, "diameter_m": 6.8, "claimed_outline": ring}}
    after = plan("b", _fc(tank))
    assert after is not None and after.edges
    assert not any(e.line.intersects(square.buffer(1.4)) for e in after.edges)


# ---------------------------------------------------------------------------
# The setup guide
# ---------------------------------------------------------------------------

def test_the_point_object_set_is_the_measured_rows():
    from config.landmarks import POINT_OBJECT_PREFABS

    assert POINT_OBJECT_PREFABS == set(ROWS)


def test_the_guide_speaks_of_bus_stops_only_where_there_are_some(tmp_path):
    from tests.test_landmarks import TestReported

    guide = TestReported()._guide
    masts = guide(tmp_path, {"aeroways": {}, "placed": {"TransmitterTower_01_small": 4}, "left_out": {}})
    assert "4 `TransmitterTower_01_small`" in masts
    assert "Bus stops (`highway=bus_stop`" not in masts
    stops = guide(tmp_path, {"aeroways": {}, "left_out": {"bus_shed_no_room": 1},
                             "placed": {"BusShed_E_01_blue": 2, "SignBusStop_01": 3}})
    assert "2 `BusShed_E_01_blue`, 3 `SignBusStop_01`" in stops
    assert "Bus stops (`highway=bus_stop`" in stops and "1 (bus shed no room)" in stops


# ---------------------------------------------------------------------------
# Stops mapped only as a platform (public_transport=platform + bus=yes)
# ---------------------------------------------------------------------------

PLATFORM = {"public_transport": "platform", "bus": "yes"}


def test_a_bus_platform_node_has_a_selector_and_a_classifier_row():
    text = " ".join(CATEGORY_SELECTORS["landmarks"])
    assert 'node["public_transport"="platform"]["bus"="yes"]' in text
    assert 'way["public_transport"' not in text
    assert _matches_category("landmarks", "node", PLATFORM)
    assert not _matches_category("landmarks", "way", PLATFORM)
    assert not _matches_category("landmarks", "node", {"public_transport": "platform"})
    assert not _matches_category("landmarks", "node", {"public_transport": "platform", "tram": "yes"})
    assert not _matches_category("landmarks", "node", {"public_transport": "stop_position", "bus": "yes"})


def test_a_bus_platform_keeps_its_tags_and_is_a_stop():
    stop, = _process_landmark_elements([_node(9, **PLATFORM, shelter="yes")])
    p = stop["properties"]
    assert (p["public_transport"], p["bus"], p["shelter"], p["kind"]) == ("platform", "yes", "yes", "platform")
    assert landmark_kind({**p, "osm_type": "node"})[0] == "bus_stop"
    assert landmark_kind({**p, "osm_type": "way"})[0] is None
    assert landmark_kind({"public_transport": "platform", "osm_type": "node"})[0] is None


def test_a_platform_beside_a_bus_stop_node_is_the_same_stop(transformer):
    spots, stats = plan_landmarks(_fc(
        _point(transformer, 300, 500, osm_id=1, highway="bus_stop"),
        # The same stop drawn twice: a platform 12 m away.
        _point(transformer, 312, 500, osm_id=2, **PLATFORM),
        # A node tagged both is one stop.
        _point(transformer, 600, 500, osm_id=3, highway="bus_stop", **PLATFORM),
        # A stop mapped only as a platform, with a shelter.
        _point(transformer, 300, 800, osm_id=4, **PLATFORM, shelter="yes"),
        # Untagged platform: the sign.
        _point(transformer, 800, 800, osm_id=5, **PLATFORM),
    ), transformer, SIZE)
    stops = {s.osm_id: s for s in spots if s.kind == "bus_stop"}
    assert sorted(stops) == [1, 3, 4, 5]
    assert stops[4].prefab in BUS_SHEDS and stops[4].shelter
    assert stops[5].prefab == BUS_SIGN and stops[1].prefab == BUS_SIGN
    assert stats == {}


# ---------------------------------------------------------------------------
# A claimed outline whose object is left out keeps its building
# ---------------------------------------------------------------------------

def _extracted(feature, osm_id):
    return {"osm_id": osm_id, "geometry": feature["geometry"],
            "center": list(shape(feature["geometry"]).centroid.coords[0])}


def test_the_claimed_building_is_held_for_its_landmark_and_no_other():
    from services.landmarks import hold_claimed_buildings

    tower = _lm(16.01, 59.005, man_made="water_tower")
    outline, house = _square(16.01, 59.005, 12), _square(16.015, 59.005, 10)
    claim_buildings(_fc(tower), _fc(outline, house))
    a, b = _extracted(outline, 1), _extracted(house, 2)
    held, kept = hold_claimed_buildings([tower], [a, b])
    assert held == {("node", 1): [a]} and kept == [b]
    # A house beside the outline, overlapping only its corner, is not it.
    corner = _square(16.01009, 59.00505, 12)
    held, kept = hold_claimed_buildings([tower], [_extracted(corner, 3)])
    assert held == {} and len(kept) == 1
    assert hold_claimed_buildings([], [a]) == ({}, [a])


def _tower_by_the_road(tmp_path, name, z_km, landmarks=True):
    """A generated map with one house whose outline is a water tower, its
    centre ``z_km`` (lat, x 1000 = metres) north of a 6 m road at z 1000 m."""
    import tests.test_forest_planter as T
    from tests.test_gardens import _houses
    from services.enfusion_project_generator import EnfusionProjectGenerator

    house = _houses(["house"], at=[(1.10, z_km)])
    ring = [[x / 1000.0, z / 1000.0] for x, z in
            box(1095.0, z_km * 1000 - 5, 1105.0, z_km * 1000 + 5).exterior.coords]
    tower = {"type": "Feature", "geometry": {"type": "Point", "coordinates": [1.10, z_km]},
             "properties": {"osm_id": 77, "osm_type": "way", "man_made": "water_tower",
                            "claimed_building_m2": 100.0, "diameter_m": 11.3,
                            "claimed_outline": ring}}
    class Transformer(T._Transformer):
        def wgs84_to_local(self, lon, lat):
            return float(lon) * 1000.0, float(lat) * 1000.0

        def wgs84_to_local_arrays(self, lons, lats):
            return np.asarray(lons) * 1000.0, np.asarray(lats) * 1000.0

    gen = EnfusionProjectGenerator(
        map_name="T", metadata=T._metadata(), road_data={"roads": [T._road()]},
        transformer=Transformer(), elevation_array=T._plane(2049, 2049),
        forest_features=T._collection(), water_features=T._collection(),
        building_data={"buildings": house},
        landmark_features=_fc(tower) if landmarks else None,
    )
    gen.generate_all(tmp_path / name)
    layers = tmp_path / name / "Worlds" / "T_Layers"
    houses = (layers / "buildings.layer").read_text(encoding="utf-8").count(" coords ")
    lm = layers / "landmarks.layer"
    towers = lm.read_text(encoding="utf-8").count("WaterTower_01.et\"") if lm.exists() else 0
    return gen, houses, towers


def test_a_tower_with_room_stands_in_its_outline_instead_of_the_house(tmp_path):
    _, houses, _ = _tower_by_the_road(tmp_path, "plain", 1.15, landmarks=False)
    assert houses == 1
    gen, houses, towers = _tower_by_the_road(tmp_path, "tower", 1.15)
    assert towers == 1 and houses == 0
    assert gen.landmark_counts == {"WaterTower_01": 1}


def test_a_tagged_tower_outline_with_no_room_still_yields_its_building(tmp_path):
    # The house's centre 7 m from the road's centre line: clear of the
    # road (L12 keeps it), but the 7.8 m tower would stand on the road.
    gen, houses, towers = _tower_by_the_road(tmp_path, "road", 1.007)
    assert gen.landmark_stats == {"on_road": 1}
    assert towers == 0
    assert houses == 1
    # The later layers know the house is there.
    assert len(gen.building_data["buildings"]) == 1
