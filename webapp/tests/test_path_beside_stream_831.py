"""#831: a path drawn along a stream gives way to it.

Modelled on Lillehammer's paths by the brooks: the lines lie 1.5 m apart for
100 m, so the path lay in the stream's channel, under its water. The brook
keeps its line.
"""

from __future__ import annotations

import numpy as np
import pytest
import shapely

import services.paths_beside_streams as pbs
from config.rivers import (
    PATH_BESIDE_STREAM_CLEAR_M,
    PATH_BESIDE_STREAM_CROSSING_M,
    PATH_BESIDE_STREAM_MAX_M,
)
from services.paths_beside_streams import move_paths_off_streams, paths_beside_streams_step
from services.road_processor import feature_built_width_m
from tests.test_stream_beside_road_826 import (  # noqa: F401 - the fixture
    SIZE, _built, _fc, _line, _local, _road, transformer,
)

Z = 250.0
APART = 1.5
STREAM = [(20.0, Z), (490.0, Z)]
# Beside the stream from x = 200 to 300, away from it at both ends.
PATH = [(60.0, 170.0), (170.0, 225.0), (200.0, Z - APART), (300.0, Z - APART),
        (330.0, 225.0), (440.0, 170.0)]


def _path(transformer, points=PATH, highway="path", **props):
    return _road(transformer, points, highway, 1.5, **props)


def _stream(transformer, points=STREAM, **props):
    return _line(transformer, points, **{"water_type": "stream", **props})


def _polygon(transformer, x0, z0, x1, z1, **props):
    ring = [(x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0)]
    return {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [
        [list(transformer.local_to_wgs84(x, z)) for x, z in ring]]}}


def _shape(transformer, feature):
    return shapely.LineString(_local(transformer, feature))


def _need(feature):
    return feature_built_width_m(feature) / 2.0 + PATH_BESIDE_STREAM_CLEAR_M


def _under_water(transformer, water, roads):
    """Metres of the path between x 205 and 295 with an edge under the water,
    and the most its two edges differ in height."""
    from scipy.spatial import cKDTree

    from services.utils.terrain_surface import sample_surface_local

    bed, stretches = _built(transformer, water, roads)
    path = roads["features"][0]
    line, half = _shape(transformer, path), feature_built_width_m(path) / 2.0
    at = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(0, line.length, 1.0)))
    t = np.gradient(at, axis=0)
    t /= np.hypot(*t.T)[:, None]
    level = np.vstack([np.asarray(st.points) for st in stretches])
    along = np.arange(level[:, 0].min(), level[:, 0].max(), 1.0)
    order = np.argsort(level[:, 0])
    surface = np.interp(along, level[order, 0], level[order, 1])
    here = (at[:, 0] > 205) & (at[:, 0] < 295)
    edges = np.array([
        sample_surface_local(bed, at[:, 0] - t[:, 1] * o, at[:, 1] + t[:, 0] * o, SIZE)
        for o in (-half, 0.0, half)])
    _, i = cKDTree(along[:, None]).query(at[:, :1])
    return int(((edges.min(axis=0) < surface[i]) & here).sum()), float(
        np.abs(edges[0] - edges[2])[here].max())


def test_the_path_is_dry_and_level(transformer):
    water, roads = _fc(_stream(transformer)), _fc(_path(transformer))
    wet, tilt = _under_water(transformer, water, roads)
    assert wet > 50                               # the case #831 was filed for
    moved, stats = move_paths_off_streams(roads, water, transformer)
    assert stats["paths_moved"] == 1 and stats["no_room_m"] == 0
    wet, tilt_after = _under_water(transformer, water, moved)
    assert wet == 0
    assert tilt_after < 0.15 < tilt


class TestTheLine:
    def _move(self, transformer, path=None, *more, water=None, **around):
        roads = _fc(path or _path(transformer), *more)
        return roads, *move_paths_off_streams(
            roads, water or _fc(_stream(transformer)), transformer, **around)

    def test_just_far_enough_and_eased_back(self, transformer):
        roads, out, stats = self._move(transformer)
        path = out["features"][0]
        line, stream = _shape(transformer, path), shapely.LineString(STREAM)
        need = _need(path)
        assert need - 0.3 <= line.distance(stream) <= need + 0.5
        assert stats["max_move_m"] <= PATH_BESIDE_STREAM_MAX_M
        # The rest of the way, and the input, are where they were.
        was = roads["features"][0]["geometry"]["coordinates"]
        now = path["geometry"]["coordinates"]
        assert now[0] == pytest.approx(was[0], abs=1e-7)
        assert now[-1] == pytest.approx(was[-1], abs=1e-7)
        assert np.allclose(_local(transformer, roads["features"][0]), PATH, atol=0.01)
        assert line.distance(shapely.Point(115.0, 197.5)) < 0.05
        assert path["properties"] == roads["features"][0]["properties"]

    def test_nothing_moves_near_a_ford(self, transformer):
        # The path crosses the stream at x = 250 and runs along it on both sides.
        points = [(60.0, 170.0), (200.0, Z - APART), (246.0, Z - APART), (254.0, Z + APART),
                  (300.0, Z + APART), (440.0, 330.0)]
        _, out, stats = self._move(transformer, _path(transformer, points))
        line = _shape(transformer, out["features"][0])
        was = shapely.LineString(points)
        for d in np.arange(-PATH_BESIDE_STREAM_CROSSING_M + 1, PATH_BESIDE_STREAM_CROSSING_M, 1.0):
            assert line.distance(was.interpolate(was.project(shapely.Point(250.0, Z)) + d)) < 0.05
        assert stats["paths_moved"] == 1          # ... but it does further out
        assert line.distance(shapely.Point(215.0, Z - APART)) > 1.5
        assert line.distance(shapely.Point(285.0, Z + APART)) > 1.5

    def test_nor_at_a_culvert_of_another_way(self, transformer):
        road = _road(transformer, [(250.0, Z + 40.0), (250.0, Z - 40.0)], "service", 4.0)
        _, out, _ = self._move(transformer, None, road)
        line = _shape(transformer, out["features"][0])
        for x in range(240, 261, 2):
            assert line.distance(shapely.Point(x, Z - APART)) < 0.05
        assert line.distance(shapely.Point(215.0, Z - APART)) > 1.5
        assert np.allclose(_local(transformer, out["features"][1])[0], (250.0, Z + 40.0), atol=0.01)

    def test_a_junction_stays_joined(self, transformer):
        side = _path(transformer, [(250.0, Z - APART), (250.0, 180.0)], "footway")
        points = PATH[:3] + [(250.0, Z - APART)] + PATH[3:]
        _, out, stats = self._move(transformer, _path(transformer, points), side)
        line = _shape(transformer, out["features"][0])
        end = shapely.Point(_local(transformer, out["features"][1])[0])
        assert line.distance(end) < 0.05
        assert stats["paths_moved"] == 1
        assert line.distance(shapely.Point(215.0, Z - APART)) > 1.5

    @pytest.mark.parametrize("what", ["house", "fence", "road"])
    def test_no_room_keeps_the_line_and_is_counted(self, transformer, what):
        # 1 m from the path's edge, along the middle of the stretch.
        path = _path(transformer)
        z = Z - APART - feature_built_width_m(path) / 2.0 - 1.0
        more, around = (), {}
        if what == "house":
            around["buildings"] = _fc(_polygon(transformer, 230.0, z - 10.0, 270.0, z))
        elif what == "fence":
            around["barriers"] = _fc(_line(transformer, [(230.0, z), (270.0, z)], barrier="fence"))
        else:
            road = _road(transformer, [(230.0, z - 2.0), (270.0, z - 2.0)], "service", 4.0)
            more = (road,)
        _, out, stats = self._move(transformer, path, *more, **around)
        line = _shape(transformer, out["features"][0])
        half = feature_built_width_m(path) / 2.0
        edge = shapely.LineString([(230.0, z), (270.0, z)])
        assert line.distance(edge) - half > 0.35
        assert stats["no_room_m"] >= 35
        # The rest of the stretch still gets up on the bank.
        assert line.distance(shapely.Point(205.0, Z - APART)) > 1.5

    @pytest.mark.parametrize("props", [
        {"tunnel": "culvert"}, {"intermittent": "yes"}, {"water_type": "ditch"}, {"water_type": "river"},
    ])
    def test_only_beside_a_stream_with_water(self, transformer, props):
        roads, out, stats = self._move(transformer, water=_fc(_stream(transformer, **props)))
        assert out is roads and stats is None

    @pytest.mark.parametrize("highway,props", [
        ("service", {}), ("cycleway", {}), ("path", {"bridge": "yes"}),
    ])
    def test_only_a_path_on_the_ground(self, transformer, highway, props):
        roads, out, stats = self._move(transformer, _path(transformer, highway=highway, **props))
        assert out is roads and stats is None

    def test_a_path_already_on_the_bank_is_left(self, transformer):
        roads, out, stats = self._move(transformer, _path(transformer, [(60.0, 240.0), (440.0, 240.0)]))
        assert out is roads and stats is None


class TestTheStep:
    def test_the_log_says_what_had_no_room(self, transformer):
        class Job:
            lines: list = []

            def add_log(self, text, *_a):
                self.lines.append(text)

        path = _path(transformer)
        z = Z - APART - feature_built_width_m(path) / 2.0 - 1.0
        paths_beside_streams_step(
            _fc(path), _fc(_stream(transformer)), transformer, Job(),
            buildings=_fc(_polygon(transformer, 230.0, z - 10.0, 270.0, z)))
        assert any("no room" in text for text in Job.lines)
        assert any("1 path(s)" in text for text in Job.lines)

    def test_a_failure_leaves_the_paths(self, transformer, monkeypatch):
        def broken(*_a, **_k):
            raise RuntimeError("no")

        monkeypatch.setattr(pbs, "move_paths_off_streams", broken)
        roads = _fc(_path(transformer))
        assert paths_beside_streams_step(roads, _fc(_stream(transformer)), transformer) == (roads, None)
