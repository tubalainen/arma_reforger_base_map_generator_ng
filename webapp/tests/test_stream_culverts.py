"""
Roads over small streams (issue #336): the road runs on over the stream on
an embankment, and a pipe takes the water under it.

Every guard first shows what it guards against on the same ground: the
crossing is found, the road dips into the stream without the fix, and the
pipes are there, so no test can pass because nothing was ever placed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.buildings import local_to_world
from config.roads import (
    ROAD_BED_SHOULDER_M,
    ROAD_CULVERT_CENTRE_X_M,
    ROAD_CULVERT_COVER_M,
    ROAD_CULVERT_DIAMETER_M,
    ROAD_CULVERT_LENGTH_M,
    ROAD_CULVERT_MOUTH_OUT_M,
)
from services.culverts import place_stream_culverts
from services.forest_planter import TerrainHeights
from services.road_bed import build_road_bed
from services.stream_crossings import (
    crossing_open_mask,
    find_stream_crossings,
    is_covered,
)
from services.utils.terrain_surface import sample_surface_local
from tests.test_road_ditches import CELL, N, SIZE, X, _collection, _grid, _road

Z = 500.0              # the east-west stream
CHANNEL_M = 0.6        # how deep it is carved
HALF_PX = 2            # its half width in cells (the water mask)


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer
    from tests.test_road_ditches import BBOX

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _plain():
    x, z = _grid()
    return 60.0 - 0.01 * x + 0.02 * z


def _water_mask():
    _, z = _grid()
    return np.abs(z - Z) <= HALF_PX * CELL


def _carved():
    """The plain with the stream's channel cut into it, as #304 leaves it."""
    return np.where(_water_mask(), _plain() - CHANNEL_M, _plain())


def _water(transformer, water_type="stream", angle_deg=90.0, **extra):
    """A straight stream through (X, Z) at ``angle_deg`` to the road."""
    a = math.radians(angle_deg)
    dx, dz = math.sin(a), math.cos(a)
    pts = [(X + dx * t, Z + dz * t) for t in range(-400, 401, 20)]
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in pts]
    props = {"water_type": water_type}
    props.update(extra)
    return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
            "properties": props}


def _main(transformer, **kw):
    return _road(transformer, [(X, z) for z in range(100, 925, 8)], ditch=False, **kw)


def _crossings(transformer, *waters, road=None, blocked=None):
    road = _main(transformer) if road is None else road
    return find_stream_crossings(
        _collection(road), _collection(*waters), transformer, blocked=blocked,
    )


def _bed(transformer, crossings, road=None):
    road = _main(transformer) if road is None else road
    water = _water_mask()
    open_mask = crossing_open_mask(crossings, (N, N), transformer, water)
    out, stats = build_road_bed(
        _carved(), _collection(road), transformer, CELL,
        protect_mask=water, open_mask=open_mask,
    )
    assert stats is not None
    return out


def _dip(out):
    """How far the road's centre line sinks below the plain across the
    stream (the deepest point within 10 m of it)."""
    zs = np.arange(Z - 10.0, Z + 10.0, 0.5)
    road = sample_surface_local(out, np.full_like(zs, X), zs, SIZE)
    plain = sample_surface_local(_plain(), np.full_like(zs, X), zs, SIZE)
    return float(np.max(plain - road))


class TestWhichCrossings:
    def test_a_road_over_a_stream_is_one(self, transformer):
        (c,) = _crossings(transformer, _water(transformer))
        assert abs(c["x"] - X) < 0.5 and abs(c["z"] - Z) < 0.5
        assert c["water_type"] == "stream"
        assert c["angle_deg"] == pytest.approx(90.0, abs=1.0)
        assert not c["covered"]
        assert c["road_half_m"] > 2.0

    @pytest.mark.parametrize("water_type", ["ditch", "drain", "stream"])
    def test_every_small_water(self, transformer, water_type):
        assert len(_crossings(transformer, _water(transformer, water_type))) == 1

    @pytest.mark.parametrize("water_type", ["river", "canal"])
    def test_not_a_river(self, transformer, water_type):
        assert len(_crossings(transformer, _water(transformer))) == 1
        assert _crossings(transformer, _water(transformer, water_type)) == []

    @pytest.mark.parametrize("tag", [{"bridge": "yes"}, {"tunnel": "yes"}, {"ford": "yes"}])
    def test_not_a_road_off_the_ground_or_a_ford(self, transformer, tag):
        assert len(_crossings(transformer, _water(transformer))) == 1
        road = _main(transformer, **tag)
        assert _crossings(transformer, _water(transformer), road=road) == []

    def test_not_a_road_along_the_stream(self, transformer):
        assert len(_crossings(transformer, _water(transformer, angle_deg=30.0))) == 1
        assert _crossings(transformer, _water(transformer, angle_deg=10.0)) == []

    def test_not_inside_a_lake(self, transformer):
        assert len(_crossings(transformer, _water(transformer))) == 1
        lake = np.zeros((N, N), dtype=bool)
        lake[200:300, 200:300] = True               # the crossing is at row/col 256/250
        assert _crossings(transformer, _water(transformer), blocked=lake) == []

    def test_a_brook_drawn_as_an_area_takes_a_pipe_a_river_does_not(self, transformer):
        from services.stream_crossings import wide_parts

        _, z = _grid()
        for width_m, kept in ((4.0, True), (30.0, False)):
            area = np.abs(z - Z) <= width_m / 2.0
            blocked = wide_parts(area, CELL)
            got = _crossings(transformer, _water(transformer), blocked=blocked)
            assert (len(got) == 1) is kept, width_m

    def test_two_roads_at_one_crossing_keep_the_wider(self, transformer):
        path = _road(transformer, [(X + 2.0, z) for z in range(100, 925, 8)],
                     highway="path", ditch=False, width=1.5)
        main = _main(transformer, highway="primary", width=10.0)
        alone = _crossings(transformer, _water(transformer), road=path)[0]["road_half_m"]
        both = find_stream_crossings(
            _collection(path, main), _collection(_water(transformer)), transformer,
        )
        assert len(both) == 1 and both[0]["road_half_m"] > alone

    def test_a_stretch_tagged_under_ground_is_kept_and_marked(self, transformer):
        (c,) = _crossings(transformer, _water(transformer, tunnel="culvert"))
        assert c["covered"]

    def test_a_stream_split_at_the_road_is_one_crossing(self, transformer):
        whole = _water(transformer)
        coords = whole["geometry"]["coordinates"]
        half = len(coords) // 2
        a = dict(whole, geometry={"type": "LineString", "coordinates": coords[:half + 1]})
        b = dict(whole, geometry={"type": "LineString", "coordinates": coords[half:]})
        assert len(_crossings(transformer, a, b)) == 1


class TestCovered:
    @pytest.mark.parametrize("value,covered", [
        ("culvert", True), ("yes", True), ("no", False), ("", False), (None, False),
    ])
    def test_the_tag(self, value, covered):
        assert is_covered({"tunnel": value}) is covered

    def test_no_bed_and_no_band_under_ground(self, transformer):
        from services.heightmap_generator import _flowing_lines, _rasterize_river_mask
        from tests.test_road_ditches import BBOX

        bbox = (BBOX["west"], BBOX["south"], BBOX["east"], BBOX["north"])
        for tunnel, present in (("", True), ("culvert", False)):
            water = _collection(_water(transformer, tunnel=tunnel))
            mask = _rasterize_river_mask(water, N, N, bbox, CELL)
            assert bool(mask.any()) is present
            assert bool(_flowing_lines(water)) is present


class TestTheRoadRunsOn:
    def test_without_the_crossing_the_road_dips_into_the_stream(self, transformer):
        assert _dip(_bed(transformer, [])) > CHANNEL_M * 0.8

    def test_with_it_the_road_runs_on_over_the_stream(self, transformer):
        crossings = _crossings(transformer, _water(transformer))
        assert len(crossings) == 1
        assert _dip(_bed(transformer, crossings)) < 0.1

    def test_the_stream_beside_the_road_keeps_its_channel(self, transformer):
        out = _bed(transformer, _crossings(transformer, _water(transformer)))
        for x in (X - 60.0, X + 60.0):
            ground = sample_surface_local(out, np.array([x]), np.array([Z]), SIZE)[0]
            plain = sample_surface_local(_plain(), np.array([x]), np.array([Z]), SIZE)[0]
            assert plain - ground == pytest.approx(CHANNEL_M, abs=0.05)

    def test_a_lake_is_never_opened(self, transformer):
        crossings = _crossings(transformer, _water(transformer))
        water = _water_mask()
        assert crossing_open_mask(crossings, (N, N), transformer, water) is not None
        assert crossing_open_mask(crossings, (N, N), transformer, water, blocked=water) is None


class TestThePipes:
    def _setup(self, transformer, angle_deg=90.0):
        crossings = _crossings(transformer, _water(transformer, angle_deg=angle_deg))
        out = _bed(transformer, crossings)
        heights = TerrainHeights(out, CELL)
        pipes, counts = place_stream_culverts(crossings, heights)
        return crossings, heights, pipes, counts

    @staticmethod
    def _ends(pipe):
        ax, az = local_to_world(1.0, 0.0, pipe["yaw"])
        cx = pipe["x"] + ax * ROAD_CULVERT_CENTRE_X_M
        cz = pipe["z"] + az * ROAD_CULVERT_CENTRE_X_M
        half = ROAD_CULVERT_LENGTH_M / 2.0
        return (cx - ax * half, cz - az * half), (cx + ax * half, cz + az * half), (ax, az)

    def test_every_crossing_gets_a_run_under_the_whole_embankment(self, transformer):
        (c,), _, pipes, counts = self._setup(transformer)
        assert counts["crossings"] == 1 and counts["stream_pipes"] == len(pipes) >= 1
        # They lie along the stream, end to end, across the road.
        xs = sorted(self._ends(p)[0][0] for p in pipes)
        for a, b in zip(xs, xs[1:]):
            assert b - a == pytest.approx(ROAD_CULVERT_LENGTH_M, abs=0.01)
        for p in pipes:
            ax, az = self._ends(p)[2]
            assert abs(ax) == pytest.approx(1.0, abs=1e-6) and abs(az) < 1e-6
            assert self._ends(p)[0][1] == pytest.approx(Z, abs=0.01)
        first = min(min(e[0][0], e[1][0]) for e in map(self._ends, pipes))
        last = max(max(e[0][0], e[1][0]) for e in map(self._ends, pipes))
        toe = c["road_half_m"] + ROAD_BED_SHOULDER_M
        assert X - first >= toe + ROAD_CULVERT_MOUTH_OUT_M - 1e-6
        assert last - X >= toe + ROAD_CULVERT_MOUTH_OUT_M - 1e-6

    def test_a_skew_crossing_gets_a_longer_run(self, transformer):
        straight = self._setup(transformer)[2]
        skew = self._setup(transformer, angle_deg=40.0)[2]
        assert len(skew) > len(straight)

    def test_the_road_covers_them(self, transformer):
        _, heights, pipes, _ = self._setup(transformer)
        for p in pipes:
            a, b, _ = self._ends(p)
            for x, z in (a, b, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)):
                ground = float(heights.at(np.array([x]), np.array([z]))[0])
                if abs(x - X) < 6.0:            # under the road
                    assert p["y"] + ROAD_CULVERT_DIAMETER_M + ROAD_CULVERT_COVER_M <= ground + 1e-6

    def test_their_mouths_are_open(self, transformer):
        _, heights, pipes, _ = self._setup(transformer)
        for p in pipes:
            a, b, _ = self._ends(p)
            for x, z in (a, b):
                if abs(x - X) < 12.0:
                    continue                    # not a mouth
                ground = float(heights.at(np.array([x]), np.array([z]))[0])
                assert p["y"] >= ground - ROAD_CULVERT_DIAMETER_M / 2.0 - 1e-6

    def test_no_crossings_no_pipes(self):
        heights = TerrainHeights(_plain(), CELL)
        assert place_stream_culverts([], heights) == ([], {"crossings": 0, "stream_pipes": 0, "covered": 0})


class TestTheRecord:
    def test_a_map_with_crossings_only_is_recorded(self):
        from services.map_generator import note_culverts

        metadata: dict = {}
        note_culverts(None, metadata, {"pipes": 0, "failed": False, "entrances": 0, "crossings": 0})
        assert "culverts" not in metadata
        note_culverts(None, metadata, {
            "pipes": 8, "failed": False, "entrances": 0, "crossings": 2, "stream_pipes": 8,
        })
        assert metadata["culverts"]["crossings"] == 2


class TestTheGuide:
    def _guide(self, tmp_path, culverts):
        from services.setup_guide_generator import SetupGuideGenerator

        metadata = {
            "heightmap": {"dimensions": "513x513", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            "degraded_run": [],
            "roads": {"total_segments": 3, "by_surface": {"gravel": 3}},
            "culverts": culverts,
        }
        return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")

    def test_it_counts_the_crossings_and_their_pipes(self, tmp_path):
        guide = self._guide(tmp_path, {
            "entrances": 7, "with_pipes": 5, "pipes": 18, "stream_pipes": 8,
            "crossings": 2, "failed": False,
        })
        assert "10 concrete pipes" in guide          # the entrances' own
        assert "(2 on this\n   map)" in guide and "8 concrete pipes" in guide
        assert "6. Where a road crosses a ditch" in guide

    def test_without_ditches_it_is_note_five(self, tmp_path):
        guide = self._guide(tmp_path, {
            "entrances": 0, "pipes": 4, "stream_pipes": 4, "crossings": 1, "failed": False,
        })
        assert "5. Where a road crosses a ditch" in guide
        assert "Rural roads have a ditch" not in guide

    def test_none_without_crossings(self, tmp_path):
        guide = self._guide(tmp_path, {"entrances": 7, "with_pipes": 5, "pipes": 10, "failed": False})
        assert "Rural roads have a ditch" in guide               # presence
        assert "Where a road crosses a ditch" not in guide
