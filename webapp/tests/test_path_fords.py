"""
Fords: a path through a small stream (issue #668).

A path over a stream gets no pipe (#628) and no bridge deck (#601). Before
#668 nothing shaped the ground for it: a way tagged as a bridge had no bed at
all (and kept its prefab's road flatter, which filled the stream cut), and
the path was draped over the V of the carve on a spline with a point every
8 m. Every guard here asserts first that the thing it guards is present: the
stream is carved, the ground falls across the path, the bank is steeper than
the ramp.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from config.roads import (
    PATH_FORD_MAX_RAMP_M,
    PATH_FORD_POINT_SPACING_M,
    PATH_FORD_SLOPE,
    ROAD_BED_MARGIN_M,
    ROAD_SURFACE_PROP,
    ROAD_WIDTH_PROP,
)
from services.coordinate_transformer import CoordinateTransformer
from services.path_fords import (
    densify_at_fords,
    find_path_fords,
    near_a_ford,
    on_the_ground,
)
from services.road_bed import build_road_bed
from services.utils.terrain_surface import sample_surface_local

CELL = 2.0
N = 513
SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}
PATH_X = 500.0
STREAM_Z = 500.0
PATH_WIDTH = 1.75
DEPTH = 1.2                    # the carve under the banks
BANK_M = 3.0                   # each bank's run: 40 %, steeper than the ramp


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _grid():
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    return cols * CELL, (N - 1 - rows) * CELL        # x east, z north


def _valley(depth=DEPTH, bank_m=BANK_M, cross=0.15):
    """Ground rising ``cross`` to the east (so it falls across a north-south
    path), with a stream carved east-west along ``STREAM_Z``: a bed 2 m wide,
    ``depth`` under the banks, each bank ``bank_m`` long. Returns the ground
    and the water mask (the carve)."""
    x, z = _grid()
    away = np.abs(z - STREAM_Z)
    cut = depth * np.clip(1.0 - (away - 1.0) / bank_m, 0.0, 1.0)
    ground = 20.0 + cross * (x - PATH_X) - cut
    return ground.astype(np.float32), away <= 1.0 + bank_m


def _way(transformer, zs, highway="path", osm_id=1, x=PATH_X, **extra):
    coords = [list(transformer.local_to_wgs84(x, z)) for z in zs]
    props = {
        "highway": highway, "osm_id": osm_id, "osm_ids": [osm_id],
        ROAD_SURFACE_PROP: "dirt", ROAD_WIDTH_PROP: PATH_WIDTH,
    }
    props.update(extra)
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": props,
    }


def _path(transformer, **kw):
    """One path across the stream, a point every 8 m."""
    return _way(transformer, range(380, 621, 8), **kw)


def _path_with_bridge(transformer):
    """The same line as three ways: the middle one tagged as a bridge."""
    return [
        _way(transformer, range(380, 493, 8), osm_id=1),
        _way(transformer, (492, 500, 508), osm_id=2, bridge="yes"),
        _way(transformer, range(508, 621, 8), osm_id=3),
    ]


def _stream(transformer, water_type="stream", **extra):
    coords = [list(transformer.local_to_wgs84(x, STREAM_Z)) for x in (300.0, 500.0, 700.0)]
    return {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {"water_type": water_type, **extra},
        }],
    }


def _roads(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _along(terrain, offset=0.0, z_from=470.0, z_to=530.0):
    zs = np.arange(z_from, z_to + 0.01, 0.5)
    return zs, sample_surface_local(terrain, np.full_like(zs, PATH_X + offset), zs, SIZE)


def _bedded(transformer, roads, fords="find", ground=None, water=None, plans=None):
    if ground is None:
        ground, water = _valley()
    features = _roads(*roads)
    if fords == "find":
        fords = find_path_fords(features, _stream(transformer), transformer, plans)
    bedded, stats = build_road_bed(
        ground, features, transformer, CELL, protect_mask=water, bridges=plans, fords=fords,
    )
    return ground, water, bedded, stats


# ---------------------------------------------------------------------------
# Which crossings are fords
# ---------------------------------------------------------------------------

class TestFindingFords:
    def test_a_path_over_a_stream_is_a_ford(self, transformer):
        fords = find_path_fords(_roads(_path(transformer)), _stream(transformer), transformer)
        assert len(fords) == 1
        assert fords[0]["x"] == pytest.approx(PATH_X, abs=0.2)
        assert fords[0]["z"] == pytest.approx(STREAM_Z, abs=0.2)
        assert fords[0]["bridge"] is False

    @pytest.mark.parametrize("highway", ["path", "footway", "bridleway", "steps"])
    def test_every_class_that_gets_no_pipe(self, transformer, highway):
        roads = _roads(_path(transformer, highway=highway))
        assert len(find_path_fords(roads, _stream(transformer), transformer)) == 1

    @pytest.mark.parametrize("highway", ["track", "cycleway", "service", "residential"])
    def test_a_road_that_gets_a_pipe_is_no_ford(self, transformer, highway):
        roads = _roads(_path(transformer, highway=highway))
        assert find_path_fords(roads, _stream(transformer), transformer) == []

    def test_a_river_is_no_ford(self, transformer):
        roads = _roads(_path(transformer))
        assert find_path_fords(roads, _stream(transformer, "river"), transformer) == []

    def test_a_stream_under_ground_is_no_ford(self, transformer):
        roads = _roads(_path(transformer))
        assert find_path_fords(roads, _stream(transformer, tunnel="culvert"), transformer) == []

    def test_blocked_water_is_no_ford(self, transformer):
        roads = _roads(_path(transformer))
        _, water = _valley()
        assert water.any()
        assert find_path_fords(roads, _stream(transformer), transformer, blocked=water) == []
        assert len(find_path_fords(roads, _stream(transformer), transformer,
                                   blocked=np.zeros_like(water))) == 1

    def test_a_path_bridge_is_a_ford_on_a_way_tagged_as_a_bridge(self, transformer):
        roads = _roads(*_path_with_bridge(transformer))
        fords = find_path_fords(roads, _stream(transformer), transformer, plans=[])
        assert len(fords) == 1 and fords[0]["bridge"] is True

    def test_a_path_bridge_on_a_road_bridges_deck_is_no_ford(self, transformer):
        """A path beside a road bridge rides on its deck (#601)."""
        roads = _roads(*_path_with_bridge(transformer))
        deck = SimpleNamespace(osm_ids=[99], shared_ids=[2])
        assert find_path_fords(roads, _stream(transformer), transformer, plans=[deck]) == []

    def test_a_path_in_a_tunnel_is_no_ford(self, transformer):
        roads = _roads(_path(transformer, tunnel="yes"))
        assert find_path_fords(roads, _stream(transformer), transformer) == []


class TestOnTheGround:
    @pytest.mark.parametrize("highway", ["path", "footway", "bridleway", "steps"])
    def test_a_bridge_of_a_class_with_no_deck(self, highway):
        assert on_the_ground({"highway": highway, "bridge": "yes", "osm_id": 5}, [])

    def test_also_by_the_road_datas_highway_type(self):
        assert on_the_ground({"highway_type": "path", "bridge": "yes", "osm_id": 5}, None)

    @pytest.mark.parametrize("props", [
        {"highway": "path", "osm_id": 5},                                  # no bridge
        {"highway": "path", "bridge": "no", "osm_id": 5},
        {"highway": "path", "bridge": "boardwalk", "osm_id": 5},           # not a deck bridge
        {"highway": "track", "bridge": "yes", "osm_id": 5},                # gets a deck
        {"highway": "path", "bridge": "yes", "tunnel": "yes", "osm_id": 5},
    ])
    def test_not_these(self, props):
        assert not on_the_ground(props, [])

    def test_not_a_path_that_shares_a_deck(self):
        deck = SimpleNamespace(osm_ids=[1], shared_ids=[5])
        props = {"highway": "path", "bridge": "yes", "osm_ids": [5]}
        assert not on_the_ground(props, [deck])
        assert on_the_ground(props, [SimpleNamespace(osm_ids=[1], shared_ids=[6])])


# ---------------------------------------------------------------------------
# The ground through a ford
# ---------------------------------------------------------------------------

class TestTheFordInTheHeightmap:
    def test_the_fixture_has_a_stream_a_fall_across_the_path_and_steep_banks(self):
        ground, water = _valley()
        zs, centre = _along(ground)
        assert centre.max() - centre.min() == pytest.approx(DEPTH, abs=0.02)
        assert DEPTH / BANK_M > PATH_FORD_SLOPE + 0.1
        _, side = _along(ground, PATH_WIDTH / 2.0)
        assert np.abs(side - centre).min() > 0.1
        row = (N - 1) - int(STREAM_Z / CELL)
        assert water[row - 1: row + 2].all() and not water[0].any()

    @pytest.mark.parametrize("bridge", [False, True])
    def test_the_ground_is_level_across_the_path_down_the_banks(self, transformer, bridge):
        """The banks cut to the path's width: before, the ground stood
        0.13 m over the path along one edge all the way through. After it,
        no edge stands over the path, and outside the carve the ground is
        level across it. In the carve the low edge stays low: a carved cell
        is only ever cut."""
        roads = _path_with_bridge(transformer) if bridge else [_path(transformer)]
        ground, water, bedded, stats = _bedded(transformer, roads)
        assert stats["fords"]["shaped"] == 1
        assert stats["fords"]["bridge_ways"] == int(bridge)
        zs, centre = _along(bedded)
        for offset in (-PATH_WIDTH / 2.0, PATH_WIDTH / 2.0):
            _, before = _along(ground, offset)
            assert np.abs(before - _along(ground)[1]).min() > 0.1
            _, side = _along(bedded, offset)
            assert (side - centre).max() <= 0.03
            dry = np.abs(zs - STREAM_Z) > 1.0 + BANK_M + CELL
            assert np.abs(side - centre)[dry].max() <= 0.03
        high = _along(ground, PATH_WIDTH / 2.0)[1] - _along(ground)[1]
        assert high.min() > 0.1                          # presence: it stood over

    def test_the_path_lies_on_the_carved_bed(self, transformer):
        ground, water, bedded, _ = _bedded(transformer, [_path(transformer)])
        bed_before = _along(ground, 0.0, 499.0, 501.0)[1]
        bed_after = _along(bedded, 0.0, 499.0, 501.0)[1]
        assert bed_after == pytest.approx(bed_before, abs=0.01)

    def test_no_carved_cell_is_raised(self, transformer):
        """The stream is never filled: its carve is only ever cut."""
        for roads in ([_path(transformer)], _path_with_bridge(transformer)):
            ground, water, bedded, stats = _bedded(transformer, roads)
            moved = (bedded - ground)[water]
            assert stats["fords"]["shaped"] == 1
            assert (moved < -0.05).any()                 # presence: the banks were cut
            assert moved.max() <= 1e-4

    def test_the_stream_bed_runs_on_through_the_ford(self, transformer):
        ground, water, bedded, _ = _bedded(transformer, [_path(transformer)])
        xs = np.arange(PATH_X - 12.0, PATH_X + 12.01, 0.5)
        before = sample_surface_local(ground, xs, np.full_like(xs, STREAM_Z), SIZE)
        after = sample_surface_local(bedded, xs, np.full_like(xs, STREAM_Z), SIZE)
        assert (after <= before + 1e-4).all()
        # No sill: going down the stream the bed never steps up.
        assert np.diff(after[::-1]).max() <= 1e-4

    def test_the_ramps_are_no_steeper_than_the_cap(self, transformer):
        ground, water, bedded, stats = _bedded(transformer, [_path(transformer)])
        zs, before = _along(ground)
        zs, after = _along(bedded)
        assert np.abs(np.gradient(before, zs)).max() > PATH_FORD_SLOPE + 0.1   # presence
        assert np.abs(np.gradient(after, zs)).max() <= PATH_FORD_SLOPE + 0.02
        assert 0.0 < stats["fords"]["max_ramp_m"] <= PATH_FORD_MAX_RAMP_M
        assert stats["fords"]["max_cut_m"] > 0.1

    def test_the_ground_outside_the_paths_bed_is_left_alone_near_the_water(self, transformer):
        """No shoulder near the water: the cut is the path's width and the
        bed's margin."""
        ground, water, bedded, _ = _bedded(transformer, [_path(transformer)])
        x, z = _grid()
        beyond = (np.abs(x - PATH_X) > PATH_WIDTH / 2.0 + ROAD_BED_MARGIN_M + CELL) & water
        assert beyond.any()
        assert np.abs(bedded - ground)[beyond].max() <= 1e-4

    def test_a_way_tagged_as_a_bridge_gets_a_bed_only_with_the_fords(self, transformer):
        roads = _path_with_bridge(transformer)
        ground, water, bedded, stats = _bedded(transformer, roads, fords=None)
        assert stats["structures_skipped"] == 1 and "fords" not in stats
        x, z = _grid()
        under = (np.abs(x - PATH_X) <= 2.0) & (np.abs(z - STREAM_Z) <= 6.0)
        assert np.abs(bedded - ground)[under].max() <= 1e-4
        ground, water, bedded, stats = _bedded(transformer, roads, fords=[], plans=[])
        assert stats["structures_skipped"] == 0
        assert stats["fords"]["crossings"] == 0 and stats["fords"]["shaped"] == 0

    def test_a_path_bridge_on_a_deck_stays_a_structure(self, transformer):
        roads = _path_with_bridge(transformer)
        deck = SimpleNamespace(osm_ids=[99], shared_ids=[2], height_a=None)
        ground, water = _valley()
        bedded, stats = build_road_bed(
            ground, _roads(*roads), transformer, CELL, protect_mask=water, fords=[],
        )
        assert stats["structures_skipped"] == 0
        from services.path_fords import on_the_ground as real

        assert not real(roads[1]["properties"], [deck])

    def test_a_ravine_is_no_ford(self, transformer):
        """Banks that need a ramp longer than the limit: left as the ground
        is near the water, and counted."""
        ground, water = _valley(depth=12.0, bank_m=16.0)
        assert 12.0 / PATH_FORD_SLOPE > PATH_FORD_MAX_RAMP_M
        _, _, bedded, stats = _bedded(
            transformer, [_path(transformer)], ground=ground, water=water,
        )
        assert stats["fords"]["over_limit"] == 1 and stats["fords"]["shaped"] == 0
        assert np.abs(bedded - ground)[water].max() <= 1e-4

    def test_no_carve_no_ford(self, transformer):
        x, z = _grid()
        ground = (20.0 + 0.15 * (x - PATH_X)).astype(np.float32)
        water = np.zeros(ground.shape, dtype=bool)
        water[0, 0] = True                     # some water, none at the crossing
        _, _, bedded, stats = _bedded(
            transformer, [_path(transformer)], ground=ground, water=water,
        )
        assert stats["fords"]["no_channel"] == 1 and stats["fords"]["shaped"] == 0

    def test_the_records_say_where_the_spline_needs_points(self, transformer):
        _, _, _, stats = _bedded(transformer, [_path(transformer)])
        records = stats["fords"]["records"]
        assert len(records) == 1
        assert records[0]["x"] == pytest.approx(PATH_X, abs=0.2)
        assert records[0]["z"] == pytest.approx(STREAM_Z, abs=0.2)
        # Past the banks and the ground the fading bed leaves beside them.
        assert 1.0 + BANK_M < records[0]["reach_m"] <= 24.0

    def test_without_fords_the_bed_is_as_before(self, transformer):
        """``fords=None`` (a caller that passes none): bit for bit the bed
        of before #668."""
        ground, water, bedded, stats = _bedded(transformer, [_path(transformer)], fords=None)
        assert "fords" not in stats
        assert np.abs(bedded - ground)[water].max() <= 1e-4


# ---------------------------------------------------------------------------
# The spline through a ford
# ---------------------------------------------------------------------------

def _spline_points(terrain, zs):
    ys = sample_surface_local(terrain, np.full(len(zs), PATH_X), np.asarray(zs, float), SIZE)
    return [{"x": PATH_X, "y": float(y), "z": float(z)} for y, z in zip(ys, zs)]


def _worst_gap(points, terrain):
    """How far the straight line between consecutive points leaves the
    ground on the centre line."""
    zs = np.arange(points[0]["z"], points[-1]["z"], 0.25)
    line = np.interp(zs, [p["z"] for p in points], [p["y"] for p in points])
    return float(np.abs(line - sample_surface_local(terrain, np.full_like(zs, PATH_X), zs, SIZE)).max())


class TestSplinePointsThroughAFord:
    def test_points_every_two_metres_inside_the_reach_only(self, transformer):
        _, _, bedded, stats = _bedded(transformer, [_path(transformer)])
        fords = stats["fords"]["records"]
        sparse = _spline_points(bedded, range(380, 621, 8))
        dense, added = densify_at_fords(sparse, fords, bedded, SIZE, CELL)
        assert added > 4 and len(dense) == len(sparse) + added
        zs = np.array([p["z"] for p in dense])
        inside = np.abs(zs - STREAM_Z) <= fords[0]["reach_m"] - 8.0
        assert inside.sum() > 3
        assert np.diff(zs[inside]).max() <= max(PATH_FORD_POINT_SPACING_M, CELL) + 1e-6
        # Every point the road had is still there, in order.
        assert [p for p in dense if p in sparse] == sparse
        assert (np.diff(zs) > 0).all()
        # Outside the reach nothing was added.
        far = [p for p in dense if abs(p["z"] - STREAM_Z) > fords[0]["reach_m"] + 8.0]
        assert far and all(p in sparse for p in far)

    def test_the_new_points_stand_on_the_finished_ground(self, transformer):
        _, _, bedded, stats = _bedded(transformer, [_path(transformer)])
        sparse = _spline_points(bedded, range(380, 621, 8))
        dense, _ = densify_at_fords(sparse, stats["fords"]["records"], bedded, SIZE, CELL)
        new = [p for p in dense if p not in sparse]
        ground = sample_surface_local(bedded, [p["x"] for p in new], [p["z"] for p in new], SIZE)
        assert [p["y"] for p in new] == pytest.approx(list(ground), abs=0.001)

    def test_the_path_follows_its_ford(self, transformer):
        """The measure of #668: the path's line against its ground. Points
        8 m apart hang over the bed; through the ford they follow it."""
        _, _, bedded, stats = _bedded(transformer, [_path(transformer)])
        sparse = _spline_points(bedded, range(380, 621, 8))
        assert _worst_gap(sparse, bedded) > 0.25                       # presence
        dense, _ = densify_at_fords(sparse, stats["fords"]["records"], bedded, SIZE, CELL)
        assert _worst_gap(dense, bedded) <= 0.05

    def test_nothing_to_do_without_a_ford_or_a_terrain(self, transformer):
        ground, _ = _valley()
        sparse = _spline_points(ground, range(380, 621, 8))
        assert densify_at_fords(sparse, [], ground, SIZE) == (sparse, 0)
        ford = [{"x": PATH_X, "z": STREAM_Z, "reach_m": 12.0}]
        assert densify_at_fords(sparse, ford, None, SIZE) == (sparse, 0)
        assert densify_at_fords(sparse, ford, ground, None) == (sparse, 0)

    def test_near_a_ford(self):
        ford = [{"x": 0.0, "z": 0.0, "reach_m": 10.0}]
        points = [{"x": 0.0, "z": 9.9}, {"x": 0.0, "z": 10.1}, {"x": 8.0, "z": 8.0}]
        assert near_a_ford(points, ford) == [True, False, False]
        assert near_a_ford(points, None) == [False, False, False]


# ---------------------------------------------------------------------------
# The heightmap step
# ---------------------------------------------------------------------------

class TestTheHeightmapStep:
    def test_the_step_shapes_the_ford_and_returns_its_record(self, transformer):
        from services.heightmap_generator import _road_bed_step

        ground, water = _valley()
        out: dict = {}
        bedded, stats, *_ = _road_bed_step(
            ground, _roads(*_path_with_bridge(transformer)), transformer, CELL, water, None,
            bridges=[], field_out=out, water_features_wgs84=_stream(transformer),
        )
        assert stats["fords"]["shaped"] == 1 and stats["fords"]["bridge_ways"] == 1
        assert "records" not in stats["fords"]           # popped: not for the metadata
        assert len(out["fords"]) == 1
        assert (bedded - ground)[water].max() <= 1e-4

    def test_without_water_features_the_bed_is_as_before(self, transformer):
        from services.heightmap_generator import _road_bed_step

        ground, water = _valley()
        out: dict = {}
        _, stats, *_ = _road_bed_step(
            ground, _roads(*_path_with_bridge(transformer)), transformer, CELL, water, None,
            bridges=[], field_out=out,
        )
        assert "fords" not in stats and "fords" not in out
        assert stats["structures_skipped"] == 1

    def test_a_failure_costs_the_fords_only_and_is_flagged(self, transformer, monkeypatch):
        import services.path_fords as path_fords
        from services.heightmap_generator import _road_bed_step

        def boom(*args, **kwargs):
            raise RuntimeError("no fords today")

        monkeypatch.setattr(path_fords, "find_path_fords", boom)
        job = SimpleNamespace(degradations=[], add_log=lambda *a, **k: None)
        ground, water = _valley()
        out: dict = {}
        bedded, stats, *_ = _road_bed_step(
            ground, _roads(*_path_with_bridge(transformer)), transformer, CELL, water, job,
            bridges=[], field_out=out, water_features_wgs84=_stream(transformer),
        )
        assert stats is not None and stats["roads"] == 2          # the bed is laid
        assert "fords" not in stats and "fords" not in out
        assert [d["key"] for d in job.degradations] == ["path_fords_unavailable"]
