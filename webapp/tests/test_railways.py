"""
Railways, step 1 of #355: the track bed, its ballast and the ground kept
clear on it, base game only.

Two promises are tested. A map without rail is made exactly as before: every
rail branch is behind a gate, and each gate is tested on input that would
have gone through it (a positive control beside every excluded way). A map
with rail gets a bed: level across, smooth along, sloped back to the ground,
met by the road at a level crossing at one height.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config.railways import (
    RAIL_BED_SIDE_SLOPE,
    RAIL_BED_WIDTH_M,
    RAIL_BED_WIDTH_PROP,
    RAIL_CLEARANCE_LINE_M,
    RAIL_CLEARANCE_YARD_M,
)
from config.roads import ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
from services.coordinate_transformer import CoordinateTransformer
from services.osm_service import (
    ALL_CATEGORIES,
    _matches_category,
    _process_rail_elements,
    build_overpass_query,
    split_elements_by_category,
)
from services.railways import (
    ballast_features,
    bed_features,
    crossing_points,
    drop_buildings_on_bed,
    keep_clear_lines,
    on_terrain,
    rail_kind,
    summary,
)
from services.road_bed import build_road_bed
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 513                       # vertices per side: a 1024 m terrain
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL        # x east, z north


def _valley():
    """An east-west line at z = 500 crosses a valley 8 m deep at x = 500,
    on ground that rises 5 % to the north."""
    x, z = _grid()
    return (50.0 - 8.0 * np.exp(-((x - 500.0) / 120.0) ** 2) + 0.05 * (z - 500.0)).astype(np.float32)


def _feature(transformer, points, props):
    return {
        "type": "Feature",
        "geometry": {
            "type": "LineString",
            "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points],
        },
        "properties": dict(props),
    }


def _rail(transformer, points, **tags):
    props = {"railway": "rail", "bridge": "no", "tunnel": "no"}
    props.update(tags)
    props["rail_kind"] = rail_kind(props)
    return _feature(transformer, points, props)


def _road(transformer, points, **extra):
    props = {"highway": "residential", ROAD_SURFACE_PROP: "asphalt", ROAD_WIDTH_PROP: 6.0}
    props.update(extra)
    return _feature(transformer, points, props)


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _line_east_west(transformer, z=500.0, **tags):
    return _rail(transformer, [(x, z) for x in range(60, 961, 40)], **tags)


def _crossing_road(transformer, rail, x=500.0, z_rail=500.0):
    """A north-south road through ``rail``'s vertex at (x, z_rail), sharing
    that point exactly, as OSM shares the level-crossing node."""
    points = [(x, float(zz)) for zz in range(300, 721, 8)]
    road = _road(transformer, points)
    rail_points = [
        tuple(np.round(transformer.wgs84_to_local(*c[:2]), 3))
        for c in rail["geometry"]["coordinates"]
    ]
    shared = min(range(len(rail_points)), key=lambda k: abs(rail_points[k][0] - x))
    mine = points.index((x, z_rail))
    road["geometry"]["coordinates"][mine] = list(rail["geometry"]["coordinates"][shared])
    return road


def _at(terrain, x, z):
    return float(sample_surface_local(terrain, np.array([float(x)]), np.array([float(z)]), SIZE)[0])


# ---------------------------------------------------------------------------
# Detection: what counts as a railway
# ---------------------------------------------------------------------------

class TestDetection:
    @pytest.mark.parametrize("tags, kind", [
        ({"railway": "rail"}, "line"),
        ({"railway": "light_rail"}, "line"),
        ({"railway": "narrow_gauge"}, "line"),
        ({"railway": "disused"}, "line"),
        ({"railway": "rail", "service": "siding"}, "yard"),
        ({"railway": "rail", "service": "yard"}, "yard"),
        ({"railway": "abandoned"}, "bed"),
    ])
    def test_kinds(self, tags, kind):
        assert rail_kind(tags) == kind

    @pytest.mark.parametrize("value", [
        "razed", "proposed", "construction", "platform", "turntable", "tram", "subway",
    ])
    def test_not_there_or_not_track(self, value):
        assert rail_kind({"railway": value}) is None
        assert not _matches_category("railways", "way", {"railway": value})
        # The control: the same way as rail is a railway.
        assert _matches_category("railways", "way", {"railway": "rail"})

    def test_the_query_asks_for_railways_and_not_razed_ones(self):
        query = build_overpass_query(BBOX, ALL_CATEGORIES)
        assert '"railway"~"^(rail|light_rail|narrow_gauge|disused|abandoned)$"' in query
        assert "razed" not in query and "proposed" not in query

    def test_a_rail_trail_stays_a_road(self):
        """An old line turned cycleway is built and painted as a road; as a
        railway it would get a second bed and a second paint."""
        trail = {"type": "way", "id": 1, "tags": {"railway": "abandoned", "highway": "cycleway"},
                 "geometry": [{"lon": 16.0, "lat": 59.0}, {"lon": 16.01, "lat": 59.0}]}
        line = {"type": "way", "id": 2, "tags": {"railway": "abandoned"},
                "geometry": [{"lon": 16.0, "lat": 59.001}, {"lon": 16.01, "lat": 59.001}]}
        buckets = split_elements_by_category([trail, line], ALL_CATEGORIES)
        assert [e["id"] for e in buckets["railways"]] == [2]
        assert [e["id"] for e in buckets["roads"]] == [1]

    def test_elements_become_lines_with_their_kind(self):
        elements = [
            {"type": "way", "id": 7, "tags": {"railway": "rail", "usage": "main", "bridge": "yes"},
             "geometry": [{"lon": 16.0, "lat": 59.0}, {"lon": 16.01, "lat": 59.0}]},
            {"type": "way", "id": 8, "tags": {"railway": "razed"},
             "geometry": [{"lon": 16.0, "lat": 59.0}, {"lon": 16.01, "lat": 59.0}]},
        ]
        features = _process_rail_elements(elements)
        assert len(features) == 1
        props = features[0]["properties"]
        assert props["rail_kind"] == "line" and props["bridge"] == "yes" and props["usage"] == "main"

    def test_only_ways_on_the_terrain_count(self, transformer):
        inside = _line_east_west(transformer)
        outside = _rail(transformer, [(1200.0, 500.0), (1400.0, 500.0)])
        kept = on_terrain(_fc(inside, outside), transformer)
        assert kept["features"] == [inside]


# ---------------------------------------------------------------------------
# The pieces that get a bed
# ---------------------------------------------------------------------------

class TestBedPieces:
    def test_bridges_and_tunnels_get_no_bed(self, transformer):
        ground = _rail(transformer, [(100.0, 300.0), (300.0, 300.0)])
        bridge = _rail(transformer, [(100.0, 400.0), (300.0, 400.0)], bridge="yes")
        tunnel = _rail(transformer, [(100.0, 600.0), (300.0, 600.0)], tunnel="yes")
        pieces = bed_features(_fc(ground, bridge, tunnel))["features"]
        assert len(pieces) == 1                           # the control is there
        assert pieces[0]["geometry"]["coordinates"] == ground["geometry"]["coordinates"]

    def test_ways_are_chained_but_not_across_a_switch(self, transformer):
        a = _rail(transformer, [(100.0, 500.0), (300.0, 500.0)])
        b = _rail(transformer, [(300.0, 500.0), (500.0, 500.0)])
        assert len(bed_features(_fc(a, b))["features"]) == 1
        # A third way from the same point is a switch: three pieces.
        c = _rail(transformer, [(300.0, 500.0), (500.0, 560.0)])
        assert len(bed_features(_fc(a, b, c))["features"]) == 3

    def test_pieces_carry_their_width(self, transformer):
        standard = _rail(transformer, [(100.0, 300.0), (300.0, 300.0)])
        narrow = _rail(transformer, [(100.0, 600.0), (300.0, 600.0)], railway="narrow_gauge")
        widths = sorted(
            f["properties"][RAIL_BED_WIDTH_PROP]
            for f in bed_features(_fc(standard, narrow))["features"]
        )
        assert widths[1] == RAIL_BED_WIDTH_M and widths[0] < RAIL_BED_WIDTH_M


# ---------------------------------------------------------------------------
# The bed in the heightmap
# ---------------------------------------------------------------------------

class TestBed:
    @pytest.fixture(scope="class")
    def bedded(self, transformer):
        rail = _line_east_west(transformer)
        road = _crossing_road(transformer, rail)
        before = _valley()
        after, stats = build_road_bed(
            before, _fc(road, *bed_features(_fc(rail))["features"]), transformer, CELL,
        )
        return before, after, stats

    def test_the_fixture_has_ground_to_level(self):
        # Presence: across the line the ground falls 5 %, along it 8 m.
        v = _valley()
        assert _at(v, 300, 505) - _at(v, 300, 495) > 0.4
        assert _at(v, 200, 500) - _at(v, 500, 500) > 7.0

    def test_level_across_the_top(self, bedded):
        _, after, _ = bedded
        for x in range(150, 851, 50):
            if abs(x - 500) < 20:
                continue                                  # the road crosses here
            centre = _at(after, x, 500)
            for off in (-2.0, -1.0, 1.0, 2.0):
                assert abs(_at(after, x, 500 + off) - centre) < 0.05, (x, off)

    def test_smooth_along_the_line(self, bedded):
        before, after, stats = bedded
        rail = stats["rail"]
        assert rail["pieces"] == 1
        assert rail["cells_changed"] > 0
        # The natural line falls 8 m into the valley within ~150 m (> 5 %).
        xs = np.arange(150.0, 851.0, 2.0)
        natural = sample_surface_local(before, xs, np.full_like(xs, 500.0), SIZE)
        assert np.abs(np.diff(natural) / 2.0).max() > 0.05
        assert rail["max_grade"] < 0.05

    def test_side_slopes_are_one_in_one_and_a_half(self, bedded):
        _, after, _ = bedded
        # x = 300: a cutting on the uphill (north) side.
        centre = _at(after, 300, 500)
        assert _at(before := _valley(), 300, 520) - centre > 1.0   # it is a cutting
        for out in (4.0, 6.0, 8.0):
            rise = _at(after, 300, 500 + 2.75 + out) - centre
            assert rise <= out / RAIL_BED_SIDE_SLOPE + 0.35, (out, rise)
        assert before is not None

    def test_road_meets_the_track_at_one_height(self, bedded):
        before, after, stats = bedded
        assert stats["rail"]["level_crossings_joined"] == 1
        assert stats["junctions_joined"] >= 1
        # On the crossing the road and the track are at one height, which is
        # the road's own: the track came down to it.
        assert abs(_at(after, 500, 500) - _at(before, 500, 500)) < 0.25
        for z in (480, 490, 510, 520):
            assert abs(_at(after, 500, z) - _at(before, 500, z)) < 0.25, z

    def test_without_the_shared_point_the_track_keeps_its_own_height(self, transformer):
        """The control for the crossing: a road that passes the line without
        sharing a point with it (a bridge left untagged) does not pull the
        track down to it."""
        rail = _line_east_west(transformer)
        # x = 520 lies between two of the line's points: nothing is shared.
        road = _road(transformer, [(520.0, float(z)) for z in range(300, 721, 8)])
        before = _valley()
        after, stats = build_road_bed(
            before, _fc(road, *bed_features(_fc(rail))["features"]), transformer, CELL,
        )
        assert stats["rail"]["level_crossings_joined"] == 0
        assert _at(after, 500, 500) - _at(before, 500, 500) > 1.0

    def test_road_numbers_count_the_roads_only(self, bedded):
        _, _, stats = bedded
        assert stats["roads"] == 1

    def test_without_rail_the_bed_is_bit_for_bit_the_roads_alone(self, transformer):
        road = _road(transformer, [(500.0, float(z)) for z in range(300, 721, 8)])
        before = _valley()
        alone, stats_alone = build_road_bed(before, _fc(road), transformer, CELL)
        empty_rail = bed_features(_fc())["features"]
        again, stats_again = build_road_bed(before, _fc(road, *empty_rail), transformer, CELL)
        assert np.array_equal(alone, again)
        assert "rail" not in stats_alone and set(stats_alone) == set(stats_again)


# ---------------------------------------------------------------------------
# Level crossings, ballast, clearance, buildings
# ---------------------------------------------------------------------------

class TestCrossingsAndClearance:
    def test_crossing_points(self, transformer):
        rail = _line_east_west(transformer)
        road = _crossing_road(transformer, rail)
        bridge = _crossing_road(transformer, rail, x=740.0)
        bridge["properties"]["bridge"] = "yes"
        found = crossing_points(_fc(rail), _fc(road, bridge))
        assert len(found) == 1                             # the ground road only

    def test_clearance_by_kind(self, transformer):
        line = _line_east_west(transformer)
        yard = _line_east_west(transformer, z=300.0, service="siding")
        old = _line_east_west(transformer, z=700.0, railway="abandoned")
        bridge = _line_east_west(transformer, z=900.0, bridge="yes")
        reaches = sorted(r for _, r in keep_clear_lines(_fc(line, yard, old, bridge), transformer))
        assert reaches == [RAIL_CLEARANCE_YARD_M, RAIL_CLEARANCE_LINE_M]

    def test_ballast_only_on_the_ground_and_not_on_an_old_bed(self, transformer):
        line = _line_east_west(transformer)
        old = _line_east_west(transformer, z=700.0, railway="abandoned")
        bridge = _line_east_west(transformer, z=900.0, bridge="yes")
        assert ballast_features(_fc(line, old, bridge))["features"] == [line]

    def test_a_building_on_the_track_is_dropped_and_one_beside_it_kept(self, transformer):
        line = _line_east_west(transformer)
        on = {"center": list(transformer.local_to_wgs84(400.0, 501.0)), "building_type": "house"}
        beside = {"center": list(transformer.local_to_wgs84(400.0, 530.0)), "building_type": "house"}
        buildings = [on, beside]
        stats = drop_buildings_on_bed(buildings, _fc(line), transformer)
        assert stats["dropped"] == 1 and buildings == [beside]

    def test_a_building_waiting_to_come_back_is_dropped_too(self, transformer):
        """#622: the overlap pass's list of whom it dropped and for whom. One
        on the track must not come back later; one beside it may."""
        from services.map_generator import step_prepare_railways

        def at(z):
            return {"center": list(transformer.local_to_wgs84(400.0, z)), "building_type": "house"}

        kept, on, beside = at(560.0), at(501.0), at(530.0)
        features = {
            "buildings": [kept], "stats": {},
            "overlap_evicted": [(on, kept), (beside, kept)],
        }
        step_prepare_railways({"railways": _fc(_line_east_west(transformer))}, features, transformer)
        assert features["buildings"] == [kept]
        assert features["overlap_evicted"] == [(beside, kept)]

    def test_an_old_bed_keeps_what_was_built_on_it(self, transformer):
        old = _line_east_west(transformer, railway="abandoned")
        on = {"center": list(transformer.local_to_wgs84(400.0, 501.0)), "building_type": "house"}
        buildings = [on]
        assert drop_buildings_on_bed(buildings, _fc(old), transformer)["dropped"] == 0
        assert buildings == [on]

    def test_the_trees_keep_off_the_line(self, transformer):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        line = _line_east_west(transformer)
        gen = EnfusionProjectGenerator(
            map_name="T", metadata={}, transformer=transformer, rail_features=_fc(line),
        )
        assert gen._clear_ground == []
        gen._keep_clear_railways()
        assert len(gen._clear_ground) == 1
        from shapely.geometry import Point
        assert gen._clear_ground[0].contains(Point(400.0, 507.0))
        assert not gen._clear_ground[0].contains(Point(400.0, 510.0))
        # And none without rail.
        bare = EnfusionProjectGenerator(map_name="T", metadata={}, transformer=transformer)
        bare._keep_clear_railways()
        assert bare._clear_ground == []


# ---------------------------------------------------------------------------
# The surface masks
# ---------------------------------------------------------------------------

BOUNDS = (15.0, 58.0, 15.005, 58.003)
W, H = 512, 384
ROW = 200


def _lng(col):
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row):
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _masks(tmp_path, osm):
    from services.surface_mask_generator import generate_surface_masks

    elevation = np.full((H, W), 100.0, dtype=np.float32)
    generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BOUNDS, cell_size_m=1.0,
        output_dir=tmp_path, country_code="SE", heightmap_dimensions=(W, H),
    )
    out = {}
    for p in sorted(tmp_path.glob("surface_*.png")):
        array = np.asarray(Image.open(p), dtype=np.int32)
        if array.ndim == 2:                                # not the default layer's
            out[p.stem.removeprefix("surface_")] = array
    return out


def _osm(rail_features=None):
    road = {"type": "Feature", "properties": {"highway": "residential", "surface": "asphalt"},
            "geometry": {"type": "LineString",
                         "coordinates": [[_lng(256), _lat(60)], [_lng(256), _lat(340)]]}}
    osm = {"roads": _fc(road), "forests": _fc(), "water": _fc(), "land_use": _fc(),
           "buildings": _fc()}
    if rail_features is not None:
        osm["railways"] = _fc(*rail_features)
    return osm


def _mask_rail(**tags):
    props = {"railway": "rail", "bridge": "no", "tunnel": "no"}
    props.update(tags)
    props["rail_kind"] = rail_kind(props)
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString",
                         "coordinates": [[_lng(20), _lat(ROW)], [_lng(490), _lat(ROW)]]}}


class TestBallast:
    def test_ballast_is_painted_and_the_road_keeps_its_crossing(self, tmp_path):
        masks = _masks(tmp_path, _osm([_mask_rail()]))
        assert masks["gravel"][ROW, 100] == 255                 # the track
        assert masks["asphalt"][ROW, 256] > masks["gravel"][ROW, 256]   # the crossing
        total = sum(m for m in masks.values())
        assert total[ROW, 100] == 255

    def test_no_ballast_on_a_bridge(self, tmp_path):
        masks = _masks(tmp_path, _osm([_mask_rail(bridge="yes")]))
        assert masks.get("gravel", np.zeros((H, W)))[ROW, 100] == 0

    def test_without_rail_the_masks_are_unchanged(self, tmp_path):
        bare = _masks(tmp_path / "bare", _osm()) if (tmp_path / "bare").mkdir() is None else None
        empty = _masks(tmp_path / "empty", _osm([])) if (tmp_path / "empty").mkdir() is None else None
        assert set(bare) == set(empty)
        for name in bare:
            assert np.array_equal(bare[name], empty[name]), name


# ---------------------------------------------------------------------------
# The manifest, the metadata, the pipeline gate
# ---------------------------------------------------------------------------

class TestManifestAndGate:
    def test_no_rail_is_stated(self):
        from tests.test_import_manifest import _metadata
        from services.import_manifest import build_import_manifest

        manifest = build_import_manifest("TestMap", _metadata())
        assert manifest["railways"] == {"detected": False}

    def test_the_block_matches_the_schema(self, transformer):
        from tests.test_import_manifest import SCHEMA_PATH, _metadata, _validate
        from services.import_manifest import build_import_manifest

        rail = _line_east_west(transformer)
        bridge = _line_east_west(transformer, z=900.0, bridge="yes")
        metadata = _metadata()
        metadata["railways"] = summary(
            _fc(rail, bridge), transformer, crossings=[[16.0, 59.0]],
            bed={"km": 0.9, "max_grade": 0.02}, buildings_dropped=2,
        )
        manifest = build_import_manifest("TestMap", metadata)
        block = manifest["railways"]
        assert block["detected"] and block["ways"] == 2 and block["bridges"] == 1
        assert block["level_crossings"] == 1 and block["buildings_dropped"] == 2
        assert 0.8 < block["by_kind"]["line"]["km"] < 1.9
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert not _validate(manifest, schema)

    def test_an_empty_category_is_dropped_and_a_full_one_kept(self):
        from services.map_generator import _drop_empty_railways

        assert "railways" not in _drop_empty_railways({"roads": _fc(), "railways": _fc()})
        full = {"railways": _fc({"type": "Feature"})}
        assert "railways" in _drop_empty_railways(full)

    def test_rail_off_the_terrain_leaves_no_trace(self, tmp_path, transformer):
        from services.map_generator import step_prepare_railways

        (tmp_path / "osm_railways.geojson").write_text("{}")
        osm = {"railways": _fc(_rail(transformer, [(1200.0, 500.0), (1400.0, 500.0)]))}
        assert step_prepare_railways(osm, None, transformer, tmp_path) is None
        assert "railways" not in osm
        assert not (tmp_path / "osm_railways.geojson").exists()
        # The control: a line on the terrain is kept.
        osm = {"railways": _fc(_line_east_west(transformer))}
        assert step_prepare_railways(osm, None, transformer, tmp_path) is not None
        assert osm["railways"]["features"]

    def test_metadata_has_no_railways_key_without_rail(self):
        from services.map_generator import _railways_block

        assert _railways_block({"roads": _fc()}, None, None, {}) is None

    def test_the_guide_says_nothing_without_rail(self):
        from services.setup_guide_generator import SetupGuideGenerator

        bare = SetupGuideGenerator("T", {})
        assert bare._railways_section() == ""
        with_rail = SetupGuideGenerator("T", {"railways": {
            "detected": True, "ways": 3, "km": 1.2, "bridges": 1, "level_crossings": 2,
            "bed": {"km": 1.1, "max_cut_m": 1.0, "max_fill_m": 2.0, "max_grade": 0.02},
        }})
        text = with_rail._railways_section()
        assert "Railways" in text and "2 on this map" in text and "bridge" in text
