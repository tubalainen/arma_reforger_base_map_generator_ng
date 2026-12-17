"""Masts, communication towers and boulders (#390): fetched, chosen, kept off
taken ground, stood on the terrain and written to landmarks.layer."""

from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from config.landmarks import (
    LANDMARK_PREFABS,
    LANDMARK_STONES,
    LANDMARK_TOWER_DEFAULT,
    LANDMARK_TOWER_LADDER,
)
from services.coordinate_transformer import CoordinateTransformer
from services.landmarks import (
    LandmarkSpot,
    footprint,
    keep_off_taken_ground,
    landmark_entities,
    landmark_kind,
    plan_landmarks,
    tower_prefab,
)
from services.osm_service import (
    CATEGORY_SELECTORS, _process_landmark_elements, split_elements_by_category,
)

CELL = 2.0
N = 513                      # a 1024 m terrain
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _node(osm_id, lon, lat, **tags):
    return {"type": "node", "id": osm_id, "lon": lon, "lat": lat, "tags": tags}


def _point(transformer, x, z, osm_id=1, **props):
    lon, lat = transformer.local_to_wgs84(x, z)
    base = {"osm_id": osm_id, "osm_type": "node", "man_made": "", "natural": "",
            "tower_type": "", "height": "", "building": "", "name": ""}
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {**base, **props}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# ---------------------------------------------------------------------------
# The prefabs are what the probe measured
# ---------------------------------------------------------------------------

class TestPrefabs:
    def test_ladder_and_stones_name_measured_prefabs(self):
        assert LANDMARK_TOWER_LADDER and LANDMARK_STONES
        for name in (*LANDMARK_TOWER_LADDER, LANDMARK_TOWER_DEFAULT, *LANDMARK_STONES):
            assert name in LANDMARK_PREFABS

    def test_ladder_climbs(self):
        heights = [LANDMARK_PREFABS[p].height for p in LANDMARK_TOWER_LADDER]
        assert heights == sorted(heights) and len(set(heights)) == len(heights)

    def test_towers_are_absolute_and_boulders_relative(self):
        # The probe: the transmitter towers lack RELATIVE_Y, the rocks have it.
        for name in LANDMARK_TOWER_LADDER:
            assert not LANDMARK_PREFABS[name].relative_y
        for name in LANDMARK_STONES:
            assert LANDMARK_PREFABS[name].relative_y

    def test_paths_and_guids(self):
        for p in LANDMARK_PREFABS.values():
            assert p.path.startswith("Prefabs/") and p.path.endswith(".et")
            assert len(p.guid) == 16 and int(p.guid, 16) >= 0


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

class TestFetch:
    def test_selectors_ask_for_masts_towers_and_stones(self):
        text = " ".join(CATEGORY_SELECTORS["landmarks"])
        assert "mast" in text and "tower" in text and "stone" in text

    def test_split_takes_landmarks_only(self):
        elements = [
            _node(1, 16.01, 59.005, man_made="mast"),
            _node(2, 16.01, 59.005, natural="stone"),
            _node(3, 16.01, 59.005, natural="tree"),
            _node(4, 16.01, 59.005, man_made="pier"),
        ]
        split = split_elements_by_category(elements, categories=("landmarks",))
        assert sorted(e["id"] for e in split["landmarks"]) == [1, 2]

    def test_a_way_is_placed_at_its_middle(self):
        ring = [(16.0, 59.0), (16.002, 59.0), (16.002, 59.002), (16.0, 59.002), (16.0, 59.0)]
        way = {"type": "way", "id": 9, "tags": {"man_made": "tower",
                                                "tower:type": "communication",
                                                "height": "30"},
               "geometry": [{"lon": lon, "lat": lat} for lon, lat in ring]}
        (feature,) = _process_landmark_elements([way])
        assert feature["geometry"]["coordinates"] == pytest.approx([16.001, 59.001])
        props = feature["properties"]
        assert props["tower_type"] == "communication" and props["height"] == "30"
        assert props["osm_type"] == "way"


# ---------------------------------------------------------------------------
# Which are placed, and as what
# ---------------------------------------------------------------------------

class TestKind:
    @pytest.mark.parametrize("props, kind", [
        ({"man_made": "mast"}, "tower"),
        ({"man_made": "tower", "tower_type": "communication"}, "tower"),
        ({"man_made": "tower", "tower_type": "observation"}, None),
        ({"man_made": "tower"}, None),
        ({"man_made": "mast", "building": "yes"}, None),
        ({"natural": "stone"}, "stone"),
        ({"natural": "stone", "building": "yes"}, None),
        ({"man_made": "pier"}, None),
    ])
    def test_kind(self, props, kind):
        assert landmark_kind(props)[0] == kind

    @pytest.mark.parametrize("tag, prefab", [
        ("10", "TransmitterTower_01_small"),
        ("23 m", "TransmitterTower_01_small"),
        ("30", "TransmitterTower_01"),
        ("42,5m", "TransmitterTower_01"),
        ("150", "TransmitterTower_01"),
        ("", LANDMARK_TOWER_DEFAULT),
        ("tall", LANDMARK_TOWER_DEFAULT),
        ("-5", LANDMARK_TOWER_DEFAULT),
    ])
    def test_tower_by_height(self, tag, prefab):
        assert tower_prefab(tag) == prefab


class TestPlan:
    def test_placed_skipped_and_off_terrain_counted(self, transformer):
        collection = _fc(
            _point(transformer, 200, 300, osm_id=11, man_made="mast", height="60"),
            _point(transformer, 400, 500, osm_id=12, natural="stone"),
            _point(transformer, 600, 500, osm_id=13, natural="stone"),
            _point(transformer, 500, 500, osm_id=14, man_made="tower", tower_type="bell_tower"),
            _point(transformer, -50, 500, osm_id=15, man_made="mast"),
        )
        spots, stats = plan_landmarks(collection, transformer, SIZE)
        assert [s.osm_id for s in spots] == [11, 12, 13]
        assert spots[0].prefab == "TransmitterTower_01"
        assert spots[0].x == pytest.approx(200, abs=0.5)
        assert spots[0].z == pytest.approx(300, abs=0.5)
        assert {spots[1].prefab, spots[2].prefab} == set(LANDMARK_STONES)
        assert stats == {"skipped_tower_type": 1, "off_terrain": 1}

    def test_the_same_map_every_run(self, transformer):
        collection = _fc(_point(transformer, 200, 300, osm_id=77, natural="stone"))
        one, _ = plan_landmarks(collection, transformer, SIZE)
        two, _ = plan_landmarks(collection, transformer, SIZE)
        assert one == two and 0 <= one[0].yaw < 360


def _spot(prefab, x, z, yaw=0.0, osm_id=1):
    kind = "stone" if prefab in LANDMARK_STONES else "tower"
    return LandmarkSpot(kind=kind, prefab=prefab, osm_id=osm_id, osm_type="node",
                        x=x, z=z, yaw=yaw)


class TestFootprint:
    def test_box_is_the_measured_size(self):
        shape = footprint(_spot("TransmitterTower_01", 100, 100))
        minx, minz, maxx, maxz = shape.bounds
        assert maxx - minx == pytest.approx(7.078) and maxz - minz == pytest.approx(7.078)

    def test_turned_by_its_yaw(self):
        # The small tower is offset towards -Z; at yaw 90 (+Z points east)
        # that offset points west.
        straight = footprint(_spot("TransmitterTower_01_small", 0, 0)).centroid
        turned = footprint(_spot("TransmitterTower_01_small", 0, 0, yaw=90)).centroid
        assert straight.y < 0 and abs(straight.x) < 0.1 + abs(straight.y)
        assert turned.x == pytest.approx(straight.y, abs=1e-6)

    def test_left_out_where_the_ground_is_taken(self):
        spots = [_spot("TransmitterTower_01", 100, 100, osm_id=1),
                 _spot("TransmitterTower_01", 300, 300, osm_id=2)]
        house = box(103.0, 95.0, 110.0, 105.0)   # 0.3 m from the tower's box
        stats: dict = {}
        kept = keep_off_taken_ground(spots, [house], stats)
        assert [s.osm_id for s in kept] == [2]
        assert stats == {"on_taken_ground": 1}

    def test_kept_when_the_ground_is_clear(self):
        spots = [_spot("TransmitterTower_01", 100, 100)]
        stats: dict = {}
        kept = keep_off_taken_ground(spots, [box(110.0, 95.0, 120.0, 105.0)], stats)
        assert kept == spots and stats == {}


def _slope():
    """Ground rising 0.2 m per metre towards the east."""
    xs = np.arange(N) * CELL
    return np.tile(100.0 + 0.2 * xs, (N, 1))


class TestHeights:
    def test_tower_stands_on_the_lowest_ground_under_it(self):
        from services.forest_planter import TerrainHeights

        heights = TerrainHeights(_slope(), CELL)
        (ent,) = landmark_entities([_spot("TransmitterTower_01", 500, 500)], heights)
        x, y, z = ent["coords"]
        centre = 100.0 + 0.2 * 500
        # The west edge is 3.54 m from the centre: 0.71 m lower.
        assert y == pytest.approx(centre - 0.2 * 3.539, abs=0.02)
        assert (x, z) == (500, 500)

    def test_boulder_is_relative(self):
        from services.forest_planter import TerrainHeights

        heights = TerrainHeights(_slope(), CELL)
        (ent,) = landmark_entities([_spot("Granite_Boulder_01", 500, 500)], heights)
        assert ent["coords"][1] == 0.0

    def test_no_ground_no_tower(self):
        spots = [_spot("TransmitterTower_01", 500, 500), _spot("Granite_Boulder_02", 10, 10)]
        ents = landmark_entities(spots, None)
        assert [e["spot"].prefab for e in ents] == ["Granite_Boulder_02"]


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

def _generator(transformer, landmarks):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="LandmarkTest",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 100, "max_elevation_m": 305},
        },
        road_data={"roads": []},
        transformer=transformer,
        elevation_array=_slope(),
        landmark_features=landmarks,
    )
    gen._reset_naming_state()
    return gen


class TestLayer:
    def test_written_with_real_prefabs(self, transformer):
        gen = _generator(transformer, _fc(
            _point(transformer, 200, 300, osm_id=11, man_made="mast"),
            _point(transformer, 400, 500, osm_id=12, natural="stone"),
            _point(transformer, 600, 600, osm_id=13, man_made="tower", tower_type="communication",
                   height="40"),
        ))
        text = gen._generate_landmarks_layer()
        assert text is not None
        assert gen.landmark_counts == {
            "TransmitterTower_01_small": 1,
            "TransmitterTower_01": 1,
            LANDMARK_STONES[12 % len(LANDMARK_STONES)]: 1,
        }
        for name in gen.landmark_counts:
            p = LANDMARK_PREFABS[name]
            assert f'{p.cls} : "{{{p.guid}}}{p.path}"' in text
        assert text.count(" angles 0 ") == 3
        assert gen.landmark_stats == {}

    def test_trees_keep_off_what_was_placed(self, transformer):
        gen = _generator(transformer, _fc(_point(transformer, 200, 300, osm_id=11, man_made="mast")))
        before = len(gen._clear_ground)
        gen._generate_landmarks_layer()
        (added,) = gen._clear_ground[before:]
        p = LANDMARK_PREFABS[LANDMARK_TOWER_DEFAULT]
        assert added.area == pytest.approx(p.size_x * p.size_z, rel=1e-6)

    def test_no_layer_without_landmarks(self, transformer):
        gen = _generator(transformer, _fc(
            _point(transformer, 500, 500, osm_id=14, man_made="tower", tower_type="observation")))
        assert gen._generate_landmarks_layer() is None
        assert gen.landmark_stats == {"skipped_tower_type": 1}
        assert _generator(transformer, None)._generate_landmarks_layer() is None


# ---------------------------------------------------------------------------
# What the user is told
# ---------------------------------------------------------------------------

class TestReported:
    def _guide(self, tmp_path, landmarks):
        from services.setup_guide_generator import SetupGuideGenerator

        metadata = {
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            "degraded_run": [],
            "roads": {"total_segments": 3, "by_surface": {"concrete": 3}},
        }
        if landmarks is not None:
            metadata["landmarks"] = landmarks
        return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")

    def test_guide_names_what_was_placed(self, tmp_path):
        text = self._guide(tmp_path, {
            "aeroways": {"runway": 1, "taxiway": 35, "unpaved": 2},
            "placed": {"TransmitterTower_01_small": 4, "Granite_Boulder_02": 1},
            "left_out": {"skipped_tower_type": 3},
        })
        assert "Airfields, masts, bus stops and other landmarks" in text
        assert "**1** runway and **35** taxiway" in text
        assert "4 `TransmitterTower_01_small`" in text
        assert "3 (skipped tower type)" in text

    def test_guide_is_unchanged_without_them(self, tmp_path):
        assert "Airfields, masts, bus stops and other landmarks" not in self._guide(tmp_path, None)
        assert "Airfields, masts, bus stops and other landmarks" not in self._guide(
            tmp_path, {"aeroways": {}, "placed": {}, "left_out": {"off_terrain": 2}})

    def test_block_and_log_line(self):
        from types import SimpleNamespace

        from services.map_generator import landmarks_block, landmarks_log

        block = landmarks_block(
            SimpleNamespace(aeroway_stats={"runway": 1}),
            SimpleNamespace(landmark_counts={"Granite_Boulder_01": 2},
                            landmark_stats={"on_taken_ground": 1}),
        )
        assert block == {"aeroways": {"runway": 1}, "placed": {"Granite_Boulder_01": 2},
                         "left_out": {"on_taken_ground": 1}}
        assert landmarks_log(block) == (
            "Masts, towers, bus stops and other landmarks: 2 placed (Granite_Boulder_01: 2); 1 left out")
        assert landmarks_log({"placed": {}}) is None

    def test_manifest_block(self):
        from services.import_manifest import _landmarks

        assert _landmarks(None) == {"detected": False}
        assert _landmarks({"aeroways": {"runway": 0, "taxiway": 2}})["detected"] is True
        assert _landmarks({"placed": {"Granite_Boulder_01": 1}})["detected"] is True
        assert _landmarks({"aeroways": {"unpaved": 3}, "placed": {}})["detected"] is False
