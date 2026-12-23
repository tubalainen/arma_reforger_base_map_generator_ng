"""#826: a stream drawn along a road gives way to it.

Modelled on B3's forest road beside a stream: the lines lie 2 m apart for
100 m, so the stream's channel was cut through the carriageway, the bed kept
off the water, and half the road lay under it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

import services.streams_beside_roads as sbr
from config.rivers import (
    STREAM_BESIDE_ROAD_CLEAR_M,
    STREAM_BESIDE_ROAD_CROSSING_M,
    STREAM_BESIDE_ROAD_EASE,
    STREAM_BESIDE_ROAD_MAX_M,
)
from config.roads import ROAD_SURFACE_PROP, ROAD_WIDTH_PROP
from services.coordinate_transformer import CoordinateTransformer
from services.road_processor import feature_built_width_m
from services.streams_beside_roads import move_streams_off_roads, streams_beside_roads_step
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 257
SIZE = (512.0, 512.0)
ROAD_Z = 250.0
APART = 2.0


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(
        bbox={"west": 16.00, "south": 59.00, "east": 16.01, "north": 59.005},
        crs="EPSG:3006", terrain_size_m=SIZE)


def _line(transformer, points, **props):
    return {
        "type": "Feature", "properties": props,
        "geometry": {"type": "LineString", "coordinates": [
            list(transformer.local_to_wgs84(float(x), float(z))) for x, z in points]},
    }


def _road(transformer, points, highway="unclassified", width=4.0, **props):
    return _line(transformer, points, highway=highway, osm_id=1, osm_ids=[1],
                 **{ROAD_SURFACE_PROP: "gravel", ROAD_WIDTH_PROP: width}, **props)


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _local(transformer, feature):
    c = np.asarray(feature["geometry"]["coordinates"], dtype=float)
    return np.column_stack(transformer.wgs84_to_local_arrays(c[:, 0], c[:, 1]))


ROAD = [(20.0, ROAD_Z), (490.0, ROAD_Z)]
# Beside the road from x = 200 to 300, away from it at both ends.
STREAM = [(60.0, 170.0), (170.0, 225.0), (200.0, ROAD_Z - APART), (300.0, ROAD_Z - APART),
          (330.0, 225.0), (440.0, 170.0)]


def _need(road):
    return feature_built_width_m(road) / 2.0 + STREAM_BESIDE_ROAD_CLEAR_M


def _least(pts, x0=200.0, x1=300.0, z=ROAD_Z):
    """The least distance from the road of the line between two x."""
    line = shapely.LineString(pts)
    at = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length, 0.5)))
    at = at[(at[:, 0] >= x0) & (at[:, 0] <= x1)]
    assert len(at) > 20
    return float(np.abs(at[:, 1] - z).min())


def _built(transformer, water, roads):
    """The carve, the road's bed and the water, on a gentle slope."""
    from services.heightmap_generator import (
        _rasterize_river_mask, carve_flowing_water, project_features_to_terrain,
    )
    from services.river_water import plan_river_water
    from services.road_bed import build_road_bed

    rows, cols = np.mgrid[0:N, 0:N].astype(float)
    ground = (20.0 - 0.004 * cols * CELL).astype(np.float32)
    bounds = transformer.terrain_bounds_projected
    flowing = project_features_to_terrain(water, transformer)
    profiles: list = []
    carved, _ = carve_flowing_water(ground, flowing, bounds, CELL, profiles_out=profiles)
    mask = _rasterize_river_mask(flowing, N, N, bounds, CELL, vertices=True).astype(bool)
    bed, _ = build_road_bed(carved.astype(np.float32), roads, transformer, CELL, protect_mask=mask)
    stretches, _ = plan_river_water(profiles, bed, SIZE)
    return bed, stretches


def _across(bed, half):
    x = np.arange(205.0, 296.0, 2.0)
    return np.array([
        sample_surface_local(bed, x, np.full_like(x, ROAD_Z + off), SIZE)
        for off in np.linspace(-half, half, 5)])


def _water(stretches):
    from services.river_water import stretch_ribbon

    level = np.vstack([np.asarray(st.points) for st in stretches])
    return shapely.union_all([stretch_ribbon(st) for st in stretches]), level


class TestOnTheGround:
    def test_the_road_is_level_and_above_the_water(self, transformer):
        road = _road(transformer, ROAD)
        water, roads = _fc(_line(transformer, STREAM, water_type="stream")), _fc(road)
        half = feature_built_width_m(road) / 2.0

        # As the map has it: the case #826 was filed for.
        bed, stretches = _built(transformer, water, roads)
        across = _across(bed, half)
        ribbon, level = _water(stretches)
        assert np.ptp(across, axis=0).max() > 0.5
        assert across.min() < level[:, 1].max()
        strip = shapely.box(205.0, ROAD_Z - half, 295.0, ROAD_Z + half)
        assert ribbon.intersection(strip).area > 50.0

        moved, stats = move_streams_off_roads(water, roads, transformer)
        assert stats["streams_moved"] == 1 and stats["no_room_m"] == 0
        bed, stretches = _built(transformer, moved, roads)
        across = _across(bed, half)
        ribbon, level = _water(stretches)
        assert np.ptp(across, axis=0).max() < 0.15
        beside = level[(level[:, 0] > 195) & (level[:, 0] < 305)]
        assert len(beside)                       # the stream still holds water there
        order = np.argsort(beside[:, 0])
        here = np.interp(np.arange(205.0, 296.0, 2.0), beside[order, 0], beside[order, 1])
        assert (across.min(axis=0) > here + 0.05).all()      # flat ground: the bank is low
        assert ribbon.intersection(strip).area == 0.0
        # Water beside the road all the way, not a dry gap.
        covered = [ribbon.intersects(shapely.LineString([(x, ROAD_Z - 20), (x, ROAD_Z)]))
                   for x in range(205, 296, 5)]
        assert all(covered)


class TestTheLine:
    def _move(self, transformer, stream=STREAM, road=None, *more_water, roads=(), **kw):
        road = road or _road(transformer, ROAD)
        water = _fc(_line(transformer, stream, water_type="stream"), *more_water)
        out, stats = move_streams_off_roads(water, _fc(road, *roads), transformer, **kw)
        return water, out, stats

    def test_moved_just_far_enough_and_on_its_own_side(self, transformer):
        water, out, stats = self._move(transformer)
        pts = _local(transformer, out["features"][0])
        need = _need(_road(transformer, ROAD))
        assert need - 0.3 <= _least(pts) <= need + 0.5
        assert (pts[:, 1] < ROAD_Z).all()
        # The input is untouched, the far ends keep their own points.
        assert np.allclose(_local(transformer, water["features"][0]), STREAM, atol=0.01)
        assert out["features"][0]["geometry"]["coordinates"][0] == pytest.approx(
            water["features"][0]["geometry"]["coordinates"][0], abs=1e-7)
        assert stats["max_move_m"] <= STREAM_BESIDE_ROAD_MAX_M

    def test_the_line_eases_off_without_a_kink(self, transformer):
        _, out, _ = self._move(transformer)
        pts = _local(transformer, out["features"][0])
        d = np.diff(pts, axis=0)
        turn = np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))))
        own = np.degrees(math.atan2(23.0, 30.0))
        assert turn.max() < own + math.degrees(math.atan(STREAM_BESIDE_ROAD_EASE))

    def test_a_stream_far_enough_away_is_left(self, transformer):
        stream = [(60.0, 238.0), (440.0, 238.0)]
        water, out, stats = self._move(transformer, stream)
        assert out is water and stats is None

    def test_a_wiggle_over_the_centre_line_ends_on_one_side(self, transformer):
        stream = [(60.0, 170.0), (170.0, 225.0), (200.0, 247.0), (230.0, 251.0), (260.0, 247.0),
                  (300.0, 248.0), (330.0, 225.0), (440.0, 170.0)]
        _, out, stats = self._move(transformer, stream)
        pts = _local(transformer, out["features"][0])
        assert stats["streams_moved"] == 1
        assert (pts[:, 1] < ROAD_Z - 5.0).all()

    def test_nothing_moves_near_a_crossing(self, transformer):
        # A side road crosses the stream at x = 250.
        side = _road(transformer, [(250.0, ROAD_Z), (250.0, 200.0)], "service", 3.0)
        water, out, _ = self._move(transformer, roads=(side,))
        line = shapely.LineString(_local(transformer, out["features"][0]))
        was = shapely.LineString(STREAM)
        cross = was.intersection(shapely.LineString([(250.0, ROAD_Z), (250.0, 200.0)]))
        at = was.project(cross)
        for s in np.arange(at - STREAM_BESIDE_ROAD_CROSSING_M + 1, at + STREAM_BESIDE_ROAD_CROSSING_M, 2.0):
            assert line.distance(was.interpolate(s)) < 0.05
        # ... and it does move further out, or the case shows nothing.
        assert line.distance(shapely.Point(202.0, ROAD_Z - APART)) > 2.0

    def test_a_bridge_is_a_crossing_too(self, transformer):
        bridge = _road(transformer, [(250.0, 260.0), (250.0, 200.0)], "tertiary", 6.0, bridge="yes")
        _, out, _ = self._move(transformer, roads=(bridge,))
        line = shapely.LineString(_local(transformer, out["features"][0]))
        assert line.distance(shapely.Point(250.0, ROAD_Z - APART)) < 0.05

    def test_nor_beside_a_stretch_under_the_road(self, transformer):
        # The stream goes under a side road as a way of its own, and comes out
        # beside the road: the pipes reach past that way's ends (Lillehammer).
        piped = _line(transformer, [(250.0, 236.0), (250.0, ROAD_Z - APART)],
                      water_type="stream", tunnel="culvert")
        side = _road(transformer, [(240.0, 242.0), (260.0, 242.0)], "service", 3.0)
        water = _fc(_line(transformer, [(250.0, ROAD_Z - APART)] + STREAM[3:], water_type="stream"), piped)
        out, _ = move_streams_off_roads(water, _fc(_road(transformer, ROAD), side), transformer)
        line = shapely.LineString(_local(transformer, out["features"][0]))
        for x in range(250, 278, 3):
            assert line.distance(shapely.Point(x, ROAD_Z - APART)) < 0.05
        assert line.distance(shapely.Point(298.0, ROAD_Z - APART)) > 2.0

    def test_a_split_stream_stays_joined_and_its_tributary_follows(self, transformer):
        first = _line(transformer, STREAM[:3] + [(250.0, ROAD_Z - APART)], water_type="stream")
        second = _line(transformer, [(250.0, ROAD_Z - APART)] + STREAM[3:], water_type="stream")
        ditch = _line(transformer, [(300.0, 170.0), (300.0, ROAD_Z - APART)], water_type="ditch")
        water = _fc(first, second, ditch)
        out, stats = move_streams_off_roads(water, _fc(_road(transformer, ROAD)), transformer)
        a, b, c = (_local(transformer, f) for f in out["features"])
        assert np.allclose(a[-1], b[0], atol=0.01)
        assert _least(np.vstack([a, b[1:]])) > _need(_road(transformer, ROAD)) - 0.3
        assert shapely.LineString(b).distance(shapely.Point(c[-1])) < 0.11
        assert abs(c[-1][1] - (ROAD_Z - APART)) > 2.0
        assert np.allclose(c[0], (300.0, 170.0), atol=0.01)

    def test_not_into_a_building(self, transformer):
        def house(z0, z1):
            ring = [(150.0, z0), (350.0, z0), (350.0, z1), (150.0, z1), (150.0, z0)]
            return {"geometry": {"type": "Polygon", "coordinates": [
                [list(transformer.local_to_wgs84(x, z)) for x, z in ring]]}}

        # Nothing on the near side of the road: the building is 3 m from the
        # stream, and the road lies on the other side.
        water, out, stats = self._move(
            transformer, buildings={"buildings": [house(230.0, ROAD_Z - APART - 3.0), house(256.0, 270.0)]})
        assert stats["no_room_m"] > 80
        pts = _local(transformer, out["features"][0])
        assert abs(_least(pts, 210, 290) - APART) < 0.3

    def test_nor_by_the_way_it_eases_back(self, transformer):
        # The road ends at x = 300; the shed stands where the stream, straight
        # on, would come back to its own line.
        road = _road(transformer, [(20.0, ROAD_Z), (300.0, ROAD_Z)])
        stream = STREAM[:3] + [(440.0, ROAD_Z - APART)]
        ring = [(311.0, 230.0), (317.0, 230.0), (317.0, 243.8), (311.0, 243.8), (311.0, 230.0)]
        shed = shapely.Polygon(ring)
        house = {"geometry": {"type": "Polygon", "coordinates": [
            [list(transformer.local_to_wgs84(x, z)) for x, z in ring]]}}
        _, free, _ = self._move(transformer, stream, road)
        assert shapely.LineString(_local(transformer, free["features"][0])).distance(shed) < 3.5
        _, out, stats = self._move(transformer, stream, road, buildings={"buildings": [house]})
        assert shapely.LineString(_local(transformer, out["features"][0])).distance(shed) > 3.85

    @pytest.mark.parametrize("props", [
        {"water_type": "stream", "tunnel": "culvert"},
        {"water_type": "stream", "intermittent": "yes"},
        {"water_type": "ditch"},
        {"water_type": "river"},
    ])
    def test_only_a_stream_with_water_moves(self, transformer, props):
        water = _fc(_line(transformer, STREAM, **props))
        out, _ = move_streams_off_roads(water, _fc(_road(transformer, ROAD)), transformer)
        assert out is water

    def test_not_for_a_path(self, transformer):
        water, out, _ = self._move(transformer, road=_road(transformer, ROAD, "path", 2.0))
        assert out is water

    def test_a_failure_leaves_the_streams(self, transformer, monkeypatch):
        def broken(*_a, **_k):
            raise RuntimeError("no")

        monkeypatch.setattr(sbr, "move_streams_off_roads", broken)
        water = _fc(_line(transformer, STREAM, water_type="stream"))
        assert streams_beside_roads_step(water, _fc(), transformer) == (water, None)
