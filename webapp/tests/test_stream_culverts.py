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

    @pytest.mark.parametrize("highway", ["path", "footway", "bridleway", "steps"])
    def test_a_path_fords_the_stream(self, transformer, highway):
        # #628: no embankment and no pipe under a path.
        road = _main(transformer, highway=highway)
        assert _crossings(transformer, _water(transformer), road=road) == []

    @pytest.mark.parametrize("highway", ["cycleway", "track", "service", "unclassified"])
    def test_a_track_and_a_cycleway_keep_the_pipe(self, transformer, highway):
        road = _main(transformer, highway=highway)
        assert len(_crossings(transformer, _water(transformer), road=road)) == 1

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
                     highway="cycleway", ditch=False, width=1.5)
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

    def test_every_crossing_gets_a_chain_under_the_whole_embankment(self, transformer):
        (c,), _, pipes, counts = self._setup(transformer)
        assert counts["crossings"] == counts["crossings_with_pipes"] == 1
        assert len(pipes) == counts["stream_pipes"] >= 3
        # Along the stream, on its line, end to end.
        for p in pipes:
            a, b, (ax, az) = self._ends(p)
            assert abs(ax) == pytest.approx(1.0, abs=1e-6) and abs(az) < 1e-6
            assert a[1] == pytest.approx(Z, abs=0.01)
        starts = sorted(min(self._ends(p)[0][0], self._ends(p)[1][0]) for p in pipes)
        for a, b in zip(starts, starts[1:]):
            assert b - a == pytest.approx(ROAD_CULVERT_LENGTH_M, abs=0.01)
        # Its ends past the toe of the embankment, both sides.
        toe = c["road_half_m"] + ROAD_BED_SHOULDER_M
        xs = [x for p in pipes for x in (self._ends(p)[0][0], self._ends(p)[1][0])]
        assert X - min(xs) >= toe + ROAD_CULVERT_MOUTH_OUT_M - 1e-6
        assert max(xs) - X >= toe + ROAD_CULVERT_MOUTH_OUT_M - 1e-6

    def test_the_chain_ends_where_stream_chain_ends_says(self, transformer):
        """#628: the stream's water ends at the two mouths, so the place is
        told by one function, to the pipes and to the water alike."""
        from services.culverts import stream_chain_ends

        (c,), _, pipes, _ = self._setup(transformer)
        back, ahead, n, too_far = stream_chain_ends(c)
        assert n == len(pipes) and too_far == 0
        along = [
            (x - X) * c["water_dir"][0] + (z - Z) * c["water_dir"][1]
            for p in pipes for (x, z) in self._ends(p)[:2]
        ]
        assert -min(along) == pytest.approx(back, abs=0.01)
        assert max(along) == pytest.approx(ahead, abs=0.01)
        # A stretch under ground reaches further on that side only.
        b2, a2, _, _ = stream_chain_ends(dict(c, covered_m=(14.0, 0.0)))
        assert b2 > back + 2.0 and a2 < b2

    def test_a_skew_crossing_gets_a_longer_chain(self, transformer):
        (c,), heights, straight, _ = self._setup(transformer)
        # The same channel, crossed at 40 degrees.
        skew, _ = place_stream_culverts([dict(c, angle_deg=40.0)], heights)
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
        pipes, counts = place_stream_culverts([], heights)
        assert pipes == [] and counts["crossings"] == counts["stream_pipes"] == 0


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

    def test_a_joined_chain_counts_every_road_over_it(self, tmp_path):
        """#725: two carriageways over one chain are two roads."""
        guide = self._guide(tmp_path, {
            "stream_pipes": 13, "pipes": 13, "crossings": 2, "failed": False,
            "large_pipes": 13, "large_chains": 1, "large_joined": 1,
        })
        assert "Under 2 real roads over a stream they are 13 of the 2 m" in guide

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


class TestThePipesOnTheGround:
    """Where the mouths stand, on ground shaped as the pipeline leaves it."""

    def _place(self, transformer, crossings, terrain):
        heights = TerrainHeights(terrain, CELL)
        return place_stream_culverts(crossings, heights)

    def test_in_a_channel_both_mouths_are_open(self, transformer):
        crossings = _crossings(transformer, _water(transformer))
        _, counts = self._place(transformer, crossings, _bed(transformer, crossings))
        assert counts["open_mouths"] == 2 and counts["buried_ends"] == 0

    def test_on_level_ground_the_chain_is_buried(self, transformer):
        """A short stretch under ground, not carved: no channel at either
        end, so the whole chain lies under the ground. The same crossing in
        a channel has both mouths open."""
        (c,) = _crossings(transformer, _water(transformer, tunnel="culvert"))
        assert c["covered"]
        c = dict(c, covered_m=(8.0, 8.0))
        _, counts = self._place(transformer, [c], _carved())
        assert counts["open_mouths"] == 2                           # presence
        heights = TerrainHeights(_plain(), CELL)
        pipes, counts = place_stream_culverts([c], heights)
        assert pipes and counts["buried_ends"] == 2 and counts["open_mouths"] == 0
        for p in pipes:
            a, b, _ = TestThePipes._ends(p)
            for x, z in (a, b):
                ground = float(heights.at(np.array([x]), np.array([z]))[0])
                assert p["y"] + ROAD_CULVERT_DIAMETER_M <= ground + 1e-6

    def test_it_reaches_the_ends_of_the_stretch_under_ground(self, transformer):
        (c,) = _crossings(transformer, _water(transformer, tunnel="culvert"))
        short, _ = self._place(transformer, [dict(c, covered_m=(0.0, 0.0))], _carved())
        long, _ = self._place(transformer, [dict(c, covered_m=(14.0, 18.0))], _carved())
        assert len(long) > len(short)
        xs = [TestThePipes._ends(p)[k][0] for p in long for k in (0, 1)]
        assert X - min(xs) >= 14.0 - 1e-6 and max(xs) - X >= 18.0 - 1e-6
        assert max(xs) - min(xs) < 14.0 + 18.0 + ROAD_CULVERT_LENGTH_M

    def test_no_further_than_its_reach(self, transformer):
        """A stream piped on under a town: the chain stops, buried, at its
        reach."""
        from services.culverts import STREAM_CULVERT_MAX_REACH_M

        (c,) = _crossings(transformer, _water(transformer, tunnel="culvert"))
        far = dict(c, covered_m=(0.0, 300.0))
        pipes, counts = self._place(transformer, [far], _carved())
        assert counts["too_far"] == 1
        xs = [TestThePipes._ends(p)[k][0] for p in pipes for k in (0, 1)]
        assert max(xs) - X < STREAM_CULVERT_MAX_REACH_M + ROAD_CULVERT_LENGTH_M

    def test_two_crossings_of_one_stream_share_their_pipes(self, transformer):
        (c,) = _crossings(transformer, _water(transformer))
        terrain = _bed(transformer, [c])
        one, _ = self._place(transformer, [c], terrain)
        # The same stream crossed again 6 m on, along its own line.
        both, counts = self._place(
            transformer, [c, dict(c, x=c["x"] + 6.0, water_at_m=c["water_at_m"] + 6.0)], terrain,
        )
        assert counts["shared_pipes"] > 0 and counts["crossings_with_pipes"] == 2
        centres = [(p["x"], p["z"]) for p in both]
        for i, a in enumerate(centres):
            for b in centres[i + 1:]:
                assert math.hypot(a[0] - b[0], a[1] - b[1]) >= 3.0 - 1e-6
        assert len(one) < len(both)


MARGIN_DEG = 0.004
RIVER_Z = 520.0
DRIVEWAY_GAP_M = 11.0


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, transformer):
    """``step_generate_heightmap`` over a plane falling east: a road north
    over a stream, with a river 20 m on, and a bridge over the stream."""
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    from services.map_generator import step_generate_heightmap
    from tests.test_road_ditches import BBOX

    west, north = BBOX["west"] - MARGIN_DEG, BBOX["north"] + MARGIN_DEG
    east, south = BBOX["east"] + MARGIN_DEG, BBOX["south"] - MARGIN_DEG
    step = 0.00005
    w, h = int(round((east - west) / step)), int(round((north - south) / step))
    lon = west + (np.arange(w) + 0.5) * step
    lat = north - (np.arange(h) + 0.5) * step
    arr = (200.0 - (lon[None, :] - west) * 57_000.0 * 0.01
           + (lat[:, None] - south) * 111_000.0 * 0.01).astype(np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=h, width=w, count=1, dtype="float32",
            transform=from_origin(west, north, step, step), crs="EPSG:4326",
        ) as ds:
            ds.write(arr, 1)
        dem = mem.read()

    def river(z):
        coords = [list(transformer.local_to_wgs84(x, z)) for x in range(100, 925, 20)]
        return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"water_type": "river"}}

    bridge = _road(transformer, [(X + 200.0, z) for z in range(400, 625, 8)],
                   ditch=False, bridge="yes")
    roads = _collection(_main(transformer), bridge)
    out = {}
    # #628: the same road as a path, which fords the stream.
    path = _collection(_main(transformer, highway="path"))
    # #621: farmland on both sides of the stream east of the path (WGS84,
    # as the land use reaches the step).
    ring = [list(transformer.local_to_wgs84(x, z)) for x, z in (
        (X + 60.0, Z - 120.0), (X + 320.0, Z - 120.0), (X + 320.0, Z + 120.0),
        (X + 60.0, Z + 120.0), (X + 60.0, Z - 120.0))]
    farmland = _collection({
        "type": "Feature", "properties": {"type": "farmland"},
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    })
    # #627 (D4): two driveways 11 m apart over the stream, as at the owner's
    # shot 2 (a stream in a road's ditch line, SE_59N_15E).
    driveways = _collection(*[
        _road(transformer, [(X + dx, z) for z in range(400, 625, 8)],
              highway="service", ditch=False, width=4.5)
        for dx in (0.0, DRIVEWAY_GAP_M)
    ])
    for name, water, roads, land_use in (
        ("bare", None, roads, None),
        ("driveways", _collection(_water(transformer)), driveways, None),
        ("water", _collection(_water(transformer), river(RIVER_Z)), roads, None),
        ("ford", _collection(_water(transformer)), path, farmland),
    ):
        out[name] = step_generate_heightmap(
            dem_bytes=dem, osm_data={"roads": roads, "water": water, "land_use": land_use},
            target_size=N, target_resolution=SIZE[0] / (N - 1),
            output_dir=tmp_path_factory.mktemp(name), transformer=transformer,
            road_flatten=True,
        )
    return out


def _change(pipeline, x, z):
    """How much the water lowered the ground at (x, z), against 20 m back
    along the road, clear of both (the datum moves between runs)."""
    def at(result, zz):
        g = result["_elevation_array"]
        return float(sample_surface_local(g, np.array([x]), np.array([zz]), SIZE)[0])

    water, bare = pipeline["water"], pipeline["bare"]
    return (at(bare, z) - at(water, z)) - (at(bare, Z - 20.0) - at(water, Z - 20.0))


class TestThePipeline:
    def test_it_returns_the_crossings(self, pipeline):
        crossings = pipeline["water"]["_stream_crossings"]
        assert len(crossings) == 1                     # the road, not the bridge
        assert abs(crossings[0]["x"] - X) < 1.0 and abs(crossings[0]["z"] - Z) < 1.0
        assert pipeline["bare"]["_stream_crossings"] == []

    def test_the_stream_is_carved_beside_the_road(self, pipeline):
        assert _change(pipeline, X - 60.0, Z) > 0.3         # presence

    def test_the_road_runs_on_over_the_stream(self, pipeline):
        assert abs(_change(pipeline, X, Z)) < 0.1

    def test_but_dips_into_the_river_beside_it(self, pipeline):
        """A river is a bridge or a ford: the stream's opening, 20 m off,
        does not reach into it."""
        assert _change(pipeline, X, RIVER_Z) > 0.5

    def test_the_bridge_is_left_alone(self, pipeline):
        assert _change(pipeline, X + 200.0, Z) > 0.3        # the stream, carved under it


class TestAFailure:
    def test_costs_the_crossings_only(self, transformer, monkeypatch):
        import services.stream_crossings as sc
        from services.heightmap_generator import _stream_crossings_step

        class Job:
            def __init__(self):
                self.degradations, self.logs = [], []

            def add_log(self, *a, **k):
                self.logs.append(a)

        road = _collection(_main(transformer))
        water = _collection(_water(transformer))
        args = (road, water, transformer, (N, N), CELL, _water_mask(), None)
        crossings, mask = _stream_crossings_step(*args, Job())
        assert crossings and mask is not None                      # presence

        def boom(*_a, **_k):
            raise RuntimeError("boom")

        monkeypatch.setattr(sc, "find_stream_crossings", boom)
        job = Job()
        assert _stream_crossings_step(*args, job) == ([], None)
        assert any("stream_culverts_unavailable" in str(d) for d in job.degradations)


class TestWhatIsNeverOpened:
    def test_rivers_and_canals_but_not_the_streams(self, transformer):
        from services.heightmap_generator import _crossing_blocked
        from tests.test_road_ditches import BBOX

        bbox = (BBOX["west"], BBOX["south"], BBOX["east"], BBOX["north"])
        none = np.zeros((N, N), dtype=bool)
        row = int(round((N - 1) - Z / CELL))
        for water_type, blocked in (("river", True), ("canal", True), ("stream", False), ("ditch", False)):
            water = _collection(_water(transformer, water_type))
            got = _crossing_blocked(water, bbox, CELL, none, none, none, none)
            assert bool(got[row, int(X / CELL)]) is blocked, water_type


class TestTheLayer:
    def _generator(self, transformer, elevation, crossings=None, entrances=None, water=None):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="StreamCulvertTest",
            metadata={
                "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
                "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            },
            road_data={"roads": []},
            transformer=transformer,
            elevation_array=elevation,
            ditch_entrances=entrances,
            stream_crossings=crossings,
            water_features=water,
        )
        gen._reset_naming_state()
        return gen

    def test_the_stream_pipes_are_written_beside_the_entrance_pipes(self, transformer):
        from config.roads import ROAD_CULVERT_PREFAB, ROAD_CULVERT_PREFAB_GUID

        crossings = _crossings(transformer, _water(transformer))
        out = _bed(transformer, crossings)
        gen = self._generator(transformer, out, crossings=crossings)
        lines = gen._generate_culverts()
        head = f'GenericEntity : "{{{ROAD_CULVERT_PREFAB_GUID}}}{ROAD_CULVERT_PREFAB}"'
        assert len(lines) >= 3 and all(line.startswith(head) for line in lines)
        assert all("pipe under a road over a stream" in line for line in lines)
        summary = gen.culvert_summary()
        assert summary["stream_pipes"] == summary["pipes"] == len(lines)
        assert summary["crossings"] == summary["crossings_with_pipes"] == 1

    def test_the_entrances_keep_their_own_counts(self, transformer, monkeypatch):
        import services.road_bed as road_bed
        from tests.test_road_ditches import _bed as _ditch_bed, _main as _ditch_main, _terrain

        # The drawn entrances (#334) are off since #627: switched on here.
        monkeypatch.setattr(road_bed, "ROAD_DITCH_CROSSING_EVERY_M", (80.0, 250.0))
        out, stats = _ditch_bed(_terrain(), transformer, _ditch_main(transformer))
        alone = self._generator(transformer, out, entrances=stats["entrances"])
        alone._generate_culverts()
        crossings = _crossings(transformer, _water(transformer))
        both = self._generator(transformer, out, crossings=crossings, entrances=stats["entrances"])
        both._generate_culverts()
        a, b = alone.culvert_summary(), both.culvert_summary()
        assert a["with_pipes"] > 0 and b["with_pipes"] == a["with_pipes"]
        # #627 (D4): no ditch pair beside a stream's pipe.
        beside = b.get("beside_stream_pipes", 0)
        assert b["pipes"] == a["pipes"] - beside + b["stream_pipes"] and b["stream_pipes"] > 0

    def test_a_failure_costs_the_pipes_only(self, transformer, monkeypatch):
        import services.culverts as culverts

        crossings = _crossings(transformer, _water(transformer))
        gen = self._generator(transformer, _bed(transformer, crossings), crossings=crossings)
        assert gen._generate_culverts()                                 # presence

        def boom(*_a, **_k):
            raise RuntimeError("boom")

        monkeypatch.setattr(culverts, "place_stream_culverts", boom)
        assert gen._generate_culverts() == [] and gen.culverts_failed

    def test_no_river_spline_for_a_stretch_under_ground(self, transformer):
        for tunnel, drawn in (("", True), ("culvert", False)):
            water = _collection(_water(transformer, tunnel=tunnel))
            gen = self._generator(transformer, _plain(), water=water)
            assert ("SplineShapeEntity" in gen._generate_river_splines()) is drawn, tunnel


class TestTheWaterOnThePipeline:
    """#569: the stream's water, planned from the real heightmap step: on the
    terrain's datum (an inland map is shifted so its lowest land is Y=0),
    broken at the culvert, carried on under the bridge."""

    @pytest.fixture(scope="class")
    def plan(self, pipeline):
        from services.river_water import plan_river_water

        result = pipeline["water"]
        stretches, stats = plan_river_water(
            result["_river_profiles"], result["_elevation_array"], SIZE,
            lake_level=result.get("_lake_level"),
            river_area_level=result.get("_river_area_level"),
            sea_mask=result.get("_sea_mask"),
            stream_crossings=result["_stream_crossings"],
        )
        return result, stretches, stats

    def test_the_stream_holds_water(self, plan):
        _, stretches, stats = plan
        assert stretches and stats["wet_km"] > 0.5
        # A metre or so at the culvert's edge, where the embankment's toe
        # lifts the channel.
        assert stats["dry_km"]["spill"] + stats["dry_km"]["shallow"] < 0.01

    def test_the_water_is_on_the_terrains_datum(self, plan):
        result, stretches, _ = plan
        g = result["_elevation_array"]
        assert {st.water_type for st in stretches} == {"stream", "river"}
        for st in stretches:
            # Both run east-west: the banks are north and south, beyond the
            # channel and its bank ramp.
            # (The type's width: a stream's written width follows its
            # channel, #620, and its ends taper into the bed.)
            reach = {"stream": 3.0, "river": 15.0}[st.water_type] / 2.0 + 8.0
            pts = np.array(st.points)
            along = np.concatenate(
                ([0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 2])))))
            pts = pts[(along > 16.0) & (along < along[-1] - 16.0)]
            assert len(pts) > 3
            bed = sample_surface_local(g, pts[:, 0], pts[:, 2], SIZE)
            banks = np.minimum(
                sample_surface_local(g, pts[:, 0], pts[:, 2] - reach, SIZE),
                sample_surface_local(g, pts[:, 0], pts[:, 2] + reach, SIZE),
            )
            # Within the planner's own tolerance: under the bridge the ground
            # is cut to the water (#375).
            from config.rivers import RIVER_SPILL_TOLERANCE_M
            bad = ~((pts[:, 1] > bed) & (pts[:, 1] < banks + RIVER_SPILL_TOLERANCE_M))
            assert not bad.any(), (st.water_type, pts[bad].round(2).tolist(),
                                   bed[bad].round(2).tolist(), banks[bad].round(2).tolist())

    def test_the_culvert_breaks_it_and_the_bridge_does_not(self, plan):
        result, stretches, stats = plan
        (c,) = result["_stream_crossings"]
        assert stats["dry_km"]["crossing"] > 0
        pts = np.array([p for st in stretches for p in st.points])
        on_stream = np.abs(pts[:, 2] - Z) < 4.0
        assert np.all(np.abs(pts[on_stream, 0] - c["x"]) > c["road_half_m"])
        # Under the bridge, 200 m on, the water runs through.
        under_bridge = [
            st for st in stretches
            if min(p[0] for p in st.points) < X + 190.0 < X + 210.0 < max(p[0] for p in st.points)
        ]
        assert under_bridge


class TestTheWaterEndsAtThePipesMouths:
    """#628: the water was dry within a circle round the crossing (the road
    and 5 m), so it stopped 5-10 m short of the pipe or ran on past its
    mouth; it ends where the chain of pipes does (``stream_chain_ends``)."""

    def test_on_the_pipeline_a_path_fords_the_stream(self, pipeline):
        """Decision 2: no pipe and no break; the path's bed is not laid
        over the channel, so the water runs through, deep enough to see."""
        from services.river_water import plan_river_water

        result = pipeline["ford"]
        assert not result["_stream_crossings"]
        g = result["_elevation_array"]
        stretches, stats = plan_river_water(
            result["_river_profiles"], g, SIZE,
            lake_level=result.get("_lake_level"), sea_mask=result.get("_sea_mask"),
            stream_crossings=result["_stream_crossings"],
        )
        assert stats["dry_km"]["crossing"] == 0.0
        over = [st for st in stretches
                if min(p[0] for p in st.points) < X - 30.0 and max(p[0] for p in st.points) > X + 30.0]
        assert len(over) == 1
        pts = np.array(over[0].points)
        xs = np.linspace(X - 8.0, X + 8.0, 33)
        water = np.interp(xs, pts[:, 0], pts[:, 1]) if pts[0, 0] < pts[-1, 0] else np.interp(
            xs, pts[::-1, 0], pts[::-1, 1])
        depth = water - sample_surface_local(g, xs, np.full_like(xs, Z), SIZE)
        assert depth.min() > 0.3
        # Presence: with a road there, the same place is under its bed.
        road_g = pipeline["water"]["_elevation_array"]
        assert (sample_surface_local(road_g, xs, np.full_like(xs, Z), SIZE)
                - sample_surface_local(g, xs, np.full_like(xs, Z), SIZE)).max() > 0.5

    def test_on_the_pipeline_a_field_watercourse_is_told(self, pipeline):
        """#621: the fields reach the step in WGS84 and the carve's raster
        is the terrain's: between the fields the stream is the dug
        watercourse, outside them it is not."""
        result = pipeline["ford"]
        (prof,) = [p for p in result["_river_profiles"] if p["water_type"] == "stream"]
        g = result["_elevation_array"]
        x = prof["px"][:, 0] * SIZE[0] / (g.shape[1] - 1)
        field = prof["field"]
        assert field[(x > X + 100.0) & (x < X + 280.0)].all()
        assert not field[(x < X + 40.0) | (x > X + 340.0)].any()
        assert not any(p["field"].any() for p in pipeline["water"]["_river_profiles"])

    def test_on_the_pipeline_the_water_ends_at_the_mouths(self, pipeline, transformer):
        """At the small pipe's mouths (the road at its banks' level, D6);
        into a large pipe's, see the next test."""
        from services.culverts import stream_chain_ends, stream_water_ends
        from services.river_water import plan_river_water

        result = pipeline["water"]
        stretches, _ = plan_river_water(
            result["_river_profiles"], result["_elevation_array"], SIZE,
            lake_level=result.get("_lake_level"), river_area_level=result.get("_river_area_level"),
            sea_mask=result.get("_sea_mask"), stream_crossings=result["_stream_crossings"],
        )
        (c,) = result["_stream_crossings"]
        back, ahead, _, _ = stream_chain_ends(c)
        g = np.asarray(result["_elevation_array"], dtype=np.float64)
        assert stream_water_ends(c, TerrainHeights(g, SIZE[0] / (g.shape[1] - 1))) == (back, ahead)
        wx, wz = c["water_dir"]
        ends = np.array([p for st in stretches if st.water_type == "stream"
                         for p in (st.points[0], st.points[-1])])
        along = (ends[:, 0] - c["x"]) * wx + (ends[:, 2] - c["z"]) * wz
        up = along[along < 0].max()
        down = along[along > 0].min()
        assert -back - 1.5 <= up <= -back + 0.01
        assert ahead - 0.01 <= down <= ahead + 1.5

    def test_on_the_pipeline_the_water_runs_into_a_large_pipes_mouths(self, pipeline):
        """#634 (pass 1b, NE_127): the water ended at the 2 m pipe's mouth,
        a straight cut of 0.7 m deep water in front of a dry mouth; it runs
        on STREAM_CULVERT_LARGE_WATER_IN_M into each open mouth, its end
        then in the bore, its surface between the invert and the crown."""
        from config.roads import ROAD_CULVERT_LARGE_DIAMETER_M
        from services.culverts import (
            STREAM_CULVERT_LARGE_WATER_IN_M,
            place_stream_culverts,
            stream_chain_ends,
            stream_large_mouths,
            stream_water_ends,
        )
        from services.river_water import plan_river_water

        result = pipeline["water"]
        (c,) = result["_stream_crossings"]
        g = np.array(result["_elevation_array"], dtype=np.float64)
        cell = SIZE[0] / (g.shape[1] - 1)
        # The road 1 m over its banks, as a tertiary road on a bank.
        cols = np.arange(g.shape[1]) * cell
        g[:, np.abs(cols - c["x"]) <= c["road_half_m"]] += 1.0
        heights = TerrainHeights(g, cell)
        pipes, counts = place_stream_culverts([c], heights)
        assert counts["large_chains"] == 1
        # #664: the chain's own mouths, no further out than the road's width
        # put them.
        far_back, far_ahead, _, _ = stream_chain_ends(c)
        back, ahead = stream_large_mouths(c, heights)
        assert c["road_half_m"] <= back <= far_back and c["road_half_m"] <= ahead <= far_ahead
        w_back, w_ahead = stream_water_ends(c, heights)
        assert w_back == pytest.approx(back - STREAM_CULVERT_LARGE_WATER_IN_M)
        assert w_ahead == pytest.approx(ahead - STREAM_CULVERT_LARGE_WATER_IN_M)
        stretches, _ = plan_river_water(
            result["_river_profiles"], g, SIZE,
            lake_level=result.get("_lake_level"), river_area_level=result.get("_river_area_level"),
            sea_mask=result.get("_sea_mask"), stream_crossings=[c],
        )
        wx, wz = c["water_dir"]
        ends = np.array([p for st in stretches if st.water_type == "stream"
                         for p in (st.points[0], st.points[-1])])
        along = (ends[:, 0] - c["x"]) * wx + (ends[:, 2] - c["z"]) * wz
        up = int(np.flatnonzero(along < 0)[np.argmax(along[along < 0])])
        down = int(np.flatnonzero(along > 0)[np.argmin(along[along > 0])])
        # Inside the bore at both mouths: past the mouth, within the run-in
        # (and the plan's own 1.5 m sampling).
        assert -back < along[up] <= -back + STREAM_CULVERT_LARGE_WATER_IN_M + 0.01
        assert ahead - STREAM_CULVERT_LARGE_WATER_IN_M - 0.01 <= along[down] < ahead
        for k in (up, down):
            ex, level, ez = ends[k]
            near = min(pipes, key=lambda p: np.hypot(p["x"] - ex, p["z"] - ez))
            invert = near["y"] + 0.205
            assert invert < level < near["y"] + ROAD_CULVERT_LARGE_DIAMETER_M - 0.205
        # No water above the ground beside the mouths.
        for s in (-back, ahead):
            mx, mz = c["x"] + wx * s, c["z"] + wz * s
            px, pz = -wz, wx
            banks = heights.at(np.array([mx - 8 * px, mx + 8 * px]), np.array([mz - 8 * pz, mz + 8 * pz]))
            pts = np.array([p for st in stretches if st.water_type == "stream" for p in st.points])
            k = int(np.argmin(np.hypot(pts[:, 0] - mx, pts[:, 2] - mz)))
            assert pts[k, 1] < float(banks.min()), s

    @pytest.mark.parametrize("side", ["west", "east"])
    def test_where_the_streams_line_ends_at_the_road_too(self, pipeline, side):
        """#627: the water is dried along the stream's own line, run on
        straight past its ends as the chain is: a stream split at the road
        has its line end there, and its water still ends at the mouth."""
        from services.culverts import stream_chain_ends
        from services.river_water import plan_river_water

        result = pipeline["water"]
        (c,) = result["_stream_crossings"]
        line = np.asarray(c["water_line"])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        keep = s >= c["water_at_m"] - 0.01 if side == "east" else s <= c["water_at_m"] + 0.01
        split = dict(c, water_line=[(float(x), float(z)) for x, z in line[keep]],
                     water_at_m=0.0 if side == "east" else c["water_at_m"])
        assert len(split["water_line"]) >= 2
        stretches, _ = plan_river_water(
            result["_river_profiles"], result["_elevation_array"], SIZE,
            lake_level=result.get("_lake_level"), river_area_level=result.get("_river_area_level"),
            sea_mask=result.get("_sea_mask"), stream_crossings=[split],
        )
        back, ahead, _, _ = stream_chain_ends(split)
        wx, wz = c["water_dir"]
        ends = np.array([p for st in stretches if st.water_type == "stream"
                         for p in (st.points[0], st.points[-1])])
        along = (ends[:, 0] - c["x"]) * wx + (ends[:, 2] - c["z"]) * wz
        assert -back - 1.5 <= along[along < 0].max() <= -back + 0.01
        assert ahead - 0.01 <= along[along > 0].min() <= ahead + 1.5


# #634 (owner, D5 and D6): the 2 m pipe under a real road over a stream,
# where the road leaves room for it; the small pipe everywhere else.
DEEP_M = 1.0           # cluster A's stream channel (#628)


def _embanked(raise_m, half_m):
    """The plain with a 1 m channel, and the road on a bank ``raise_m`` over
    the plain within ``half_m`` of its centre line, over the channel too."""
    x, _ = _grid()
    ground = np.where(_water_mask(), _plain() - DEEP_M, _plain())
    return np.where(np.abs(x - X) <= half_m, _plain() + raise_m, ground)


class TestTheSize:
    def _place(self, transformer, raise_m, **change):
        from services.culverts import stream_chain_ends

        (c,) = _crossings(transformer, _water(transformer))
        c = dict(c, **change)
        heights = TerrainHeights(_embanked(raise_m, c["road_half_m"]), CELL)
        pipes, counts = place_stream_culverts([c], heights)
        return c, heights, pipes, counts, stream_chain_ends(c)

    @staticmethod
    def _large_ends(pipe):
        from config.roads import ROAD_CULVERT_LARGE_CENTRE_X_M, ROAD_CULVERT_LARGE_LENGTH_M

        ax, az = local_to_world(1.0, 0.0, pipe["yaw"])
        cx = pipe["x"] + ax * ROAD_CULVERT_LARGE_CENTRE_X_M
        cz = pipe["z"] + az * ROAD_CULVERT_LARGE_CENTRE_X_M
        half = ROAD_CULVERT_LARGE_LENGTH_M / 2.0
        return (cx - ax * half, cz - az * half), (cx + ax * half, cz + az * half)

    def test_a_real_road_on_a_bank_gets_the_large_pipe(self, transformer):
        from config.roads import (
            ROAD_CULVERT_LARGE_COVER_M,
            ROAD_CULVERT_LARGE_DIAMETER_M,
            ROAD_CULVERT_LARGE_MAX_SINK_M,
            ROAD_CULVERT_LARGE_PITCH_M,
            ROAD_CULVERT_LARGE_SINK_M,
        )

        c, heights, pipes, counts, (back, ahead, _n, _far) = self._place(transformer, 1.0)
        assert counts["large_chains"] == 1 and counts["large_no_room"] == 0
        assert pipes and all(p.get("size") == "large" for p in pipes)
        assert counts["large_pipes"] == len(pipes)
        # Under the whole road, and no further than stream_chain_ends puts
        # the ends (#664: at the foot of the bank's slope).
        xs = sorted(x for p in pipes for (x, _z) in self._large_ends(p))
        assert c["road_half_m"] - 1e-6 <= X - xs[0] <= back + 0.01
        assert c["road_half_m"] - 1e-6 <= xs[-1] - X <= ahead + 0.01
        # No gap: joined as measured, from each mouth inwards; one joint
        # under the road overlaps more.
        centres = sorted(p["x"] for p in pipes)
        gaps = [b - a for a, b in zip(centres, centres[1:])]
        assert max(gaps) <= ROAD_CULVERT_LARGE_PITCH_M + 1e-6
        assert sum(abs(g - ROAD_CULVERT_LARGE_PITCH_M) > 1e-6 for g in gaps) <= 1
        # In the bed at the mouths, never deeper than the deepest sink (the
        # plain falls to the east: from one mouth's bed to the other's).
        bed = heights.at(np.array([X - back, X + ahead]), np.array([Z, Z]))
        for p in pipes:
            assert float(bed.min()) - ROAD_CULVERT_LARGE_MAX_SINK_M - 1e-6 <= p["y"]
            assert p["y"] <= float(bed.max()) - ROAD_CULVERT_LARGE_SINK_M + 1e-6
        # And under the road's surface, with the cover over it.
        road = float(heights.at(np.array([X]), np.array([Z]))[0])
        assert max(p["y"] for p in pipes) + ROAD_CULVERT_LARGE_DIAMETER_M + ROAD_CULVERT_LARGE_COVER_M <= road + 1e-6

    def test_a_lower_bank_sinks_it_deeper(self, transformer):
        """Where the road over it leaves less room, the pipe goes deeper into
        the bed (down to ROAD_CULVERT_LARGE_MAX_SINK_M) to keep its cover."""
        *_, high, high_counts, _ = self._place(transformer, 1.0)
        *_, low, counts, _ = self._place(transformer, 0.7)
        assert counts["large_chains"] == high_counts["large_chains"] == 1
        assert max(p["y"] for p in low) < max(p["y"] for p in high) - 0.05

    def test_a_road_at_the_banks_level_gets_the_small_pipe(self, transformer):
        """D6: no room for the 2 m pipe and its cover without drowning its
        mouth; the small one, and the crossing counted."""
        _c, _h, pipes, counts, (_b, _a, n, _f) = self._place(transformer, 0.0)
        assert counts["large_no_room"] == 1 and counts["large_chains"] == 0
        assert len(pipes) == n and not any(p.get("size") for p in pipes)

    @pytest.mark.parametrize("change", [
        {"water_type": "ditch"}, {"water_type": "drain"},
        {"highway": "track"}, {"highway": "service"}, {"highway": "cycleway"},
        {"covered": True},
    ])
    def test_the_small_pipe_elsewhere(self, transformer, change):
        _c, _h, pipes, counts, _ = self._place(transformer, 1.0, **change)
        assert pipes and not any(p.get("size") for p in pipes)
        assert counts["large_chains"] == counts["large_no_room"] == 0

    def test_no_small_pipe_inside_a_large_one(self, transformer):
        """A track over the same stream 8 m on: its chain overlaps the
        road's; no small piece is laid along the large pipes."""
        from config.roads import ROAD_CULVERT_LARGE_LENGTH_M

        (c,) = _crossings(transformer, _water(transformer))
        track = dict(c, x=c["x"] + 8.0, water_at_m=c["water_at_m"] + 8.0, highway="track",
                     road_half_m=3.0)
        heights = TerrainHeights(_embanked(1.0, c["road_half_m"]), CELL)
        # The small one first in the list: the large is laid first all the same.
        pipes, counts = place_stream_culverts([track, c], heights)
        large = [p["x"] for p in pipes if p.get("size") == "large"]
        small = [p["x"] + ROAD_CULVERT_CENTRE_X_M for p in pipes if not p.get("size")]
        assert large and small and counts["shared_pipes"] > 0
        # And the large chain whole, as without the track.
        alone, _ = place_stream_culverts([c], heights)
        assert sorted(large) == pytest.approx(sorted(p["x"] for p in alone))
        reach = ROAD_CULVERT_LARGE_LENGTH_M / 2.0 + ROAD_CULVERT_LENGTH_M / 2.0
        for x in small:
            assert min(abs(x - lx) for lx in large) >= reach - 1e-6

    def test_it_is_written_as_the_large_prefab(self, transformer):
        from config.roads import (
            ROAD_CULVERT_LARGE_PREFAB,
            ROAD_CULVERT_LARGE_PREFAB_CLASS,
            ROAD_CULVERT_LARGE_PREFAB_GUID,
        )

        (c,) = _crossings(transformer, _water(transformer))
        gen = TestTheLayer()._generator(
            transformer, _embanked(1.0, c["road_half_m"]), crossings=[c],
        )
        lines = gen._generate_culverts()
        head = (f'{ROAD_CULVERT_LARGE_PREFAB_CLASS} : '
                f'"{{{ROAD_CULVERT_LARGE_PREFAB_GUID}}}{ROAD_CULVERT_LARGE_PREFAB}"')
        assert lines and all(line.startswith(head) for line in lines)
        summary = gen.culvert_summary()
        assert summary["large_pipes"] == summary["pipes"] == len(lines)


class TestTheChainFollowsTheStream:
    """#627: the chain lay along the stream's direction at the crossing, so
    past a bend it ran off the stream into the bank."""

    BEND_DEG = 35.0

    def _bent(self, transformer):
        """A stream east-west through (X, Z) that bends north 4 m east of the road."""
        a = math.radians(self.BEND_DEG)
        pts = [(X + t, Z) for t in range(-200, 5, 4)]
        pts += [(X + 4.0 + math.cos(a) * t, Z + math.sin(a) * t) for t in range(4, 200, 4)]
        coords = [list(transformer.local_to_wgs84(x, z)) for x, z in pts]
        return {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"water_type": "stream"}}, pts

    def _off(self, pipes, pts):
        from shapely.geometry import LineString, Point

        line = LineString(pts)
        out = []
        for p in pipes:
            a, b, _ = TestThePipes._ends(p)
            for x, z in (a, b, ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)):
                out.append(line.distance(Point(x, z)))
        return max(out)

    def test_the_record_carries_the_streams_line(self, transformer):
        water, _ = self._bent(transformer)
        (c,) = _crossings(transformer, water)
        assert len(c["water_line"]) > 2
        assert c["water_line"][0][0] < X - 30.0 and c["water_line"][-1][1] > Z + 10.0
        s, pts = _cum(c["water_line"])
        x = np.interp(c["water_at_m"], s, pts[:, 0])
        z = np.interp(c["water_at_m"], s, pts[:, 1])
        assert (x, z) == pytest.approx((X, Z), abs=0.05)

    def test_every_pipe_lies_on_the_stream(self, transformer):
        water, pts = self._bent(transformer)
        (c,) = _crossings(transformer, water)
        heights = TerrainHeights(_plain(), CELL)
        pipes, _ = place_stream_culverts([c], heights)
        assert self._off(pipes, pts) < 0.5
        # Presence: the chain straight on would leave it.
        straight, _ = place_stream_culverts([dict(c, water_line=None)], heights)
        assert self._off(straight, pts) > 1.5


def _cum(line):
    """Arc length along ``line`` at each of its points, and the points."""
    pts = np.asarray(line, dtype=np.float64)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return s, pts


class TestADrivewayOverAStream:
    """#627 (owner, D4): the pipe under a driveway as long as its bed, both
    mouths open in the channel, no piece standing above the bed; on the
    heightmap step itself."""

    @staticmethod
    def _ground(result, x, z):
        g = result["_elevation_array"]
        return sample_surface_local(g, np.atleast_1d(np.asarray(x, float)),
                                    np.atleast_1d(np.asarray(z, float)), SIZE)

    def _placed(self, pipeline):
        result = pipeline["driveways"]
        crossings = result["_stream_crossings"]
        g = result["_elevation_array"]
        heights = TerrainHeights(g, SIZE[0] / (g.shape[1] - 1))
        return result, crossings, place_stream_culverts(crossings, heights)

    def test_each_gets_a_short_chain_with_open_mouths(self, pipeline):
        from services.culverts import stream_chain_ends

        result, crossings, (pipes, counts) = self._placed(pipeline)
        assert len(crossings) == 2 and {c["highway"] for c in crossings} == {"service"}
        for c in crossings:
            back, ahead, n, _ = stream_chain_ends(c)
            # As long as the bed (4.5 m and its margins), one pipe more at most.
            assert back + ahead <= 2 * c["road_half_m"] + 2 * 2.0 + ROAD_CULVERT_LENGTH_M
            # Both mouths in the open channel, under the plain beside it (the
            # gap between two fills 11 m apart is one cell: not full depth).
            for s in (-back, ahead):
                x = c["x"] + c["water_dir"][0] * s
                z = c["z"] + c["water_dir"][1] * s
                bank = self._ground(result, [x, x], [z - 8.0, z + 8.0]).mean()
                assert self._ground(result, x, z)[0] < bank - 0.3, (c["x"], s)
        assert counts["open_mouths"] == 4 and counts["buried_ends"] == 0

    def test_no_piece_stands_above_the_bed(self, pipeline):
        result, _crossings, (pipes, _) = self._placed(pipeline)
        assert pipes
        for p in pipes:
            a, b, _ = TestThePipes._ends(p)
            mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
            top = p["y"] + ROAD_CULVERT_DIAMETER_M
            # Never above the plain beside the channel (v1.49.x: 0.35 m at
            # SW_055, SW_063).
            for x, z in (a, mid, b):
                bank = self._ground(result, [x, x], [z - 8.0, z + 8.0]).min()
                assert top <= bank + 0.05, (p, x)

    def test_the_channel_stays_open_between_them(self, pipeline):
        """The owner's shot 2: two driveway fills with their shoulders
        filled the whole channel between them."""
        result = pipeline["driveways"]
        x = X + DRIVEWAY_GAP_M / 2.0
        bank = self._ground(result, [x, x], [Z - 8.0, Z + 8.0]).mean()
        assert self._ground(result, x, Z)[0] < bank - 0.3
        # Presence: the driveway's bed is laid over the stream, with no dip.
        assert self._ground(result, X, Z)[0] > bank - 0.2


# #664: a large chain ends at the foot of the embankment's slope, and the
# stream narrows to its mouth.
SLOPE = 1.5            # the embankment's side: metres out per metre down


def _sloped(raise_m, half_m, east_channel=True):
    """``_embanked`` with a side slope: the road ``raise_m`` over the plain
    within ``half_m`` of its centre line, its sides falling 1 in ``SLOPE``
    to the plain and, in the channel, on down to the bed."""
    x, _ = _grid()
    water = _water_mask() if east_channel else _water_mask() & (x < X)
    ground = np.where(water, _plain() - DEEP_M, _plain())
    bank = _plain() + raise_m - np.maximum(np.abs(x - X) - half_m, 0.0) / SLOPE
    return np.maximum(ground, bank)


class TestTheLargeChainEndsAtTheFootOfTheSlope:
    """#664: the chain's length came from the road's width alone and ran
    1.9 m (median) past the foot of the slope at each end."""

    RAISE = 1.5

    def _place(self, transformer, ground=None, **change):
        from services.culverts import stream_chain_ends

        (c,) = _crossings(transformer, _water(transformer))
        c = dict(c, **change)
        if ground is None:
            ground = _sloped(self.RAISE, c["road_half_m"])
        heights = TerrainHeights(ground, CELL)
        pipes, counts = place_stream_culverts([c], heights)
        assert counts["large_chains"] == 1 and all(p.get("size") == "large" for p in pipes)
        xs = sorted(x for p in pipes for (x, _z) in TestTheSize._large_ends(p))
        return c, heights, pipes, (X - xs[0], xs[-1] - X), stream_chain_ends(c)

    @staticmethod
    def _bed(x):
        return float(60.0 - 0.01 * x + 0.02 * Z - DEEP_M)

    @staticmethod
    def _bed_v(x):
        return 60.0 - 0.01 * np.asarray(x, dtype=np.float64) + 0.02 * Z - DEEP_M

    def test_both_ends_lie_where_the_ground_rises_from_the_bed(self, transformer):
        from services.culverts import STREAM_CULVERT_LARGE_TOE_RISE_M

        c, heights, pipes, ends, (back, ahead, _n, _far) = self._place(transformer)
        # Presence: the slope's foot lies well inside the end the road's
        # width gives, and outside the road itself.
        foot = c["road_half_m"] + SLOPE * (self.RAISE + DEEP_M)
        assert foot < min(back, ahead) - 1.0
        for sign, end, old in ((-1.0, ends[0], back), (1.0, ends[1], ahead)):
            assert c["road_half_m"] < end < old - 1.0
            assert end < foot
            x = X + sign * end
            rise = float(heights.at(np.array([x]), np.array([Z]))[0]) - self._bed(x)
            # At the mouth the ground stands the rise over the bed; 0.3 m
            # further out it does not yet.
            assert rise >= STREAM_CULVERT_LARGE_TOE_RISE_M - 0.02
            before = float(heights.at(np.array([x + sign * 0.3]), np.array([Z]))[0])
            assert before - self._bed(x + sign * 0.3) < STREAM_CULVERT_LARGE_TOE_RISE_M

    def test_a_higher_rise_ends_it_further_up_the_slope(self, transformer, monkeypatch):
        """The rule's own measure: twice the rise, a shorter chain."""
        from services import culverts

        *_, ends, _geo = self._place(transformer)
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_TOE_RISE_M", 0.6)
        *_, higher, _geo = self._place(transformer)
        for a, b in zip(ends, higher):
            assert b == pytest.approx(a - 0.3 * SLOPE, abs=0.15)

    def test_the_mouth_stays_open_in_the_bed(self, transformer):
        from config.roads import (
            ROAD_CULVERT_LARGE_DIAMETER_M,
            ROAD_CULVERT_LARGE_MAX_SINK_M,
            ROAD_CULVERT_LARGE_SINK_M,
        )

        c, heights, pipes, ends, _geo = self._place(transformer)
        by_x = sorted(pipes, key=lambda p: p["x"])
        for pipe, sign, end in ((by_x[0], -1.0, ends[0]), (by_x[-1], 1.0, ends[1])):
            bed = self._bed(X + sign * end)
            # The bottom the sink into the bed, not into the slope's ground
            # at the mouth (0.3 m higher).
            assert bed - ROAD_CULVERT_LARGE_MAX_SINK_M - 0.02 <= pipe["y"]
            assert pipe["y"] <= bed - ROAD_CULVERT_LARGE_SINK_M + 0.05
            # And the crown well over the ground at the mouth.
            at_mouth = float(heights.at(np.array([X + sign * end]), np.array([Z]))[0])
            assert pipe["y"] + ROAD_CULVERT_LARGE_DIAMETER_M > at_mouth + 0.8

    def test_no_gap_in_the_shorter_chain(self, transformer):
        from config.roads import ROAD_CULVERT_LARGE_PITCH_M

        _c, _h, pipes, _ends, _geo = self._place(transformer)
        centres = sorted(p["x"] for p in pipes)
        gaps = [b - a for a, b in zip(centres, centres[1:])]
        assert len(pipes) >= 3 and max(gaps) <= ROAD_CULVERT_LARGE_PITCH_M + 1e-6
        assert sum(abs(g - ROAD_CULVERT_LARGE_PITCH_M) > 1e-6 for g in gaps) <= 1

    @pytest.mark.parametrize("inset_m", [None, 4.0])
    def test_never_inside_the_roads_own_width(self, transformer, inset_m):
        """No slope outside the road (no bank at all, or one whose foot lies
        inside the road's edge): the chain is as long as the road is wide."""
        from services.culverts import _large_ends, chain_path, stream_chain_ends

        (c,) = _crossings(transformer, _water(transformer))
        half = c["road_half_m"]
        ground = (
            np.where(_water_mask(), _plain() - DEEP_M, _plain()) if inset_m is None
            else _sloped(self.RAISE, half - inset_m)
        )
        back, ahead, _n, _far = stream_chain_ends(c)
        assert min(back, ahead) > half + 1.0
        ends, _bed, is_open = _large_ends(c, TerrainHeights(ground, CELL), *chain_path(c))
        assert is_open.all()
        assert ends.tolist() == pytest.approx([-half, half])

    def test_a_buried_end_stays(self, transformer):
        """No channel east of the road: that end is buried where the road's
        width puts it; the open one still moves to the foot."""
        (c,) = _crossings(transformer, _water(transformer))
        ground = _sloped(self.RAISE, c["road_half_m"], east_channel=False)
        _c, _h, pipes, ends, (back, ahead, _n, _far) = self._place(transformer, ground=ground)
        assert ends[1] == pytest.approx(ahead, abs=0.01)
        assert ends[0] < back - 1.0

    def test_a_side_osm_puts_under_ground_stays(self, transformer):
        c, _h, _pipes, ends, (back, ahead, _n, _far) = self._place(
            transformer, covered_m=(14.0, 0.0))
        assert back >= 14.0 and ends[0] == pytest.approx(back, abs=0.01)
        assert ends[1] < ahead - 1.0

    def test_recorded_ends_are_taken_as_they_are(self, transformer):
        """``narrow_large_mouths`` reads the ends before it narrows the bed
        and records them; the pipes then lie between those."""
        from config.roads import ROAD_CULVERT_LARGE_SINK_M

        bed = self._bed(X) - 0.2
        _c, _h, pipes, ends, _geo = self._place(transformer, large_mouths={
            "ends_m": (9.25, 8.5), "bed_y": (bed, bed), "open": (True, True)})
        assert ends == pytest.approx((9.25, 8.5), abs=0.01)
        assert max(p["y"] for p in pipes) == pytest.approx(bed - ROAD_CULVERT_LARGE_SINK_M, abs=0.01)

    def test_the_water_ends_in_the_moved_mouth(self, transformer):
        from services.culverts import (
            STREAM_CULVERT_LARGE_WATER_IN_M,
            stream_large_mouths,
            stream_water_ends,
        )

        c, heights, _pipes, ends, (back, ahead, _n, _far) = self._place(transformer)
        assert stream_large_mouths(c, heights) == pytest.approx(ends, abs=0.01)
        water = stream_water_ends(c, heights)
        assert water == pytest.approx(
            [e - STREAM_CULVERT_LARGE_WATER_IN_M for e in ends], abs=0.01)
        # A small pipe has no such mouth, and its water ends at the chain's.
        track = dict(c, highway="track")
        assert stream_large_mouths(track, heights) == (None, None)
        assert stream_water_ends(track, heights) == stream_chain_ends_of(track)


class TestTheMouthMovesOutToTheFoot:
    """#686: an embankment wider than the road's width and shoulder give.
    The chain's end lay up its slope (Culvert_SE_048, 2.5 m up), the ground
    in front of the mouth stood over the water, and the stream's water
    tapered out short of it."""

    RAISE = 1.5
    WIDER_M = 6.0        # the slope starts this far outside the road's own half
    CUT_M = 0.5          # the channel as carved into the slope
    DEPTH_M = 0.6        # the water's level over the bed

    def _ground(self, half_m):
        x, _ = _grid()
        bank = _plain() + self.RAISE - np.maximum(np.abs(x - X) - half_m, 0.0) / SLOPE
        water = _water_mask()
        bed = _plain() - DEEP_M
        # The channel runs on into the slope, CUT_M under it, as the carve
        # leaves it at the embankment's toe.
        return np.where(water, np.maximum(bed, bank - self.CUT_M), np.maximum(_plain(), bank))

    def _level_at(self, xz):
        xz = np.asarray(xz, dtype=np.float64)
        return TestTheLargeChainEndsAtTheFootOfTheSlope._bed_v(xz[..., 0]) + self.DEPTH_M

    def _ends(self, transformer, half_m=None, level=True):
        from services.culverts import _large_chain, _large_ends, chain_path, stream_chain_ends

        (c,) = _crossings(transformer, _water(transformer))
        half = c["road_half_m"] + self.WIDER_M if half_m is None else half_m
        heights = TerrainHeights(self._ground(half), CELL)
        point_at, dir_at = chain_path(c)
        ends, bed, is_open = _large_ends(
            c, heights, point_at, dir_at, self._level_at if level else None)
        chain = _large_chain(c, heights, point_at, ends, bed, is_open)
        return c, heights, ends, bed, is_open, chain, stream_chain_ends(c)

    def test_the_end_moves_out_to_the_foot_with_water_over_its_bed(self, transformer):
        from services.culverts import STREAM_CULVERT_LARGE_TOE_RISE_M

        c, heights, ends, bed, is_open, chain, (back, ahead, _n, _far) = self._ends(transformer)
        assert is_open.all() and chain
        half = c["road_half_m"] + self.WIDER_M
        foot = half + SLOPE * (self.RAISE + DEEP_M - self.CUT_M)
        # Presence: the end the road gives lies up the slope.
        assert max(back, ahead) < foot - 2.0
        for sign, end in ((-1.0, -ends[0]), (1.0, ends[1])):
            # At the foot (on the 2 m mesh the slope meets the bed a cell
            # further out), never past the bed's first metre.
            assert foot - 1.0 < end <= foot + 1.0
            x = X + sign * end
            rise = float(heights.at(np.array([x]), np.array([Z]))[0]) - float(self._level_at(np.array([x, Z])))
            assert rise < STREAM_CULVERT_LARGE_TOE_RISE_M - self.DEPTH_M
            # Water over the bed at the mouth and in front of it.
            for out in (0.0, 0.5, 1.0, 2.0):
                x = X + sign * (end + out)
                ground = float(heights.at(np.array([x]), np.array([Z]))[0])
                level = float(self._level_at(np.array([x, Z])))
                assert level - ground > self.DEPTH_M - STREAM_CULVERT_LARGE_TOE_RISE_M - 0.05
        # The bed under the mouth is the bed out there, not the slope.
        for k in (0, 1):
            assert bed[k] < TestTheLargeChainEndsAtTheFootOfTheSlope._bed(X + ends[k]) + 0.1

    def test_more_pipes_to_reach_it(self, transformer):
        from config.roads import ROAD_CULVERT_LARGE_LENGTH_M, ROAD_CULVERT_LARGE_PITCH_M

        *_, chain, (back, ahead, _n, _far) = self._ends(transformer)
        before = math.ceil((back + ahead - ROAD_CULVERT_LARGE_LENGTH_M) / ROAD_CULVERT_LARGE_PITCH_M - 1e-9) + 1
        assert len(chain) > before

    def test_without_the_waters_level_it_stays_as_it_was(self, transformer):
        """``place_stream_culverts`` and ``stream_water_ends`` read the ends
        ``narrow_large_mouths`` recorded; on their own they keep #664's."""
        _c, _h, ends, *_rest, (back, ahead, _n, _far) = self._ends(transformer, level=False)
        assert ends.tolist() == pytest.approx([-back, ahead])

    def test_a_normal_chain_is_unchanged(self, transformer, monkeypatch):
        """An embankment as wide as the road gives: the ends walk in to the
        foot as before (#664), whether or not the foot rule could run."""
        from services import culverts

        c, *_ = self._ends(transformer)
        half = c["road_half_m"]
        _c, _h, ends, bed, *_rest = self._ends(transformer, half_m=half)
        monkeypatch.setattr(culverts, "_slope_foot", lambda *a, **k: None)
        _c, _h, before, bed_before, *_rest = self._ends(transformer, half_m=half)
        assert ends.tolist() == pytest.approx(before.tolist())
        assert bed.tolist() == pytest.approx(bed_before.tolist())

    def test_never_past_the_reach(self, transformer, monkeypatch):
        from services import culverts

        monkeypatch.setattr(culverts, "STREAM_CULVERT_MAX_REACH_M", 13.0)
        _c, _h, ends, *_rest = self._ends(transformer)
        assert 12.0 < max(-ends[0], ends[1]) <= 13.0 + 1e-6


def stream_chain_ends_of(crossing):
    from services.culverts import stream_chain_ends

    return stream_chain_ends(crossing)[:2]


class TestTheStreamNarrowsToALargeMouth:
    """#664: a 6 m bed with 7 m of water met the 2 m pipe, cut straight
    across. Bed and water are STREAM_CULVERT_LARGE_MOUTH_WIDTH_M wide at the
    mouth and RIVER_WIDTH_RAMP_SHARE wider for every metre away from it."""

    RAISE = 1.5
    ROW = int(round((N - 1) - Z / CELL))

    @staticmethod
    def _profile():
        """The carve's line along the stream: the level it cut the channel
        under is the plain's."""
        cols = np.arange(0.0, N, 0.5)
        return {
            "water_type": "stream",
            "px": np.column_stack((cols, np.full_like(cols, (N - 1) - Z / CELL))),
            "surface_level": 60.0 - 0.01 * cols * CELL + 0.02 * Z,
        }

    def _narrowed(self, transformer, keep=None, **change):
        from services.culverts import narrow_large_mouths

        (c,) = _crossings(transformer, _water(transformer))
        c = dict(c, **change)
        before = _sloped(self.RAISE, c["road_half_m"])
        ground = before.copy()
        stats = narrow_large_mouths(ground, [c], [self._profile()], SIZE, keep=keep)
        return c, before, ground, stats

    @staticmethod
    def _wet_width(ground, x):
        """How wide the ground lies under the water's level across the
        stream at ``x``."""
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M

        zs = np.arange(Z - 10.0, Z + 10.0 + 1e-9, 0.05)
        level = 60.0 - 0.01 * x + 0.02 * Z - RIVER_SURFACE_BELOW_LEVEL_M
        under = sample_surface_local(ground, np.full_like(zs, x), zs, SIZE) < level
        # The stretch under water that holds the stream's line (the plain
        # falls south, below the level 8 m on).
        mid = len(zs) // 2
        if not under[mid]:
            return 0.0
        dry = np.flatnonzero(~under)
        lo = dry[dry < mid].max() if (dry < mid).any() else -1
        hi = dry[dry > mid].min() if (dry > mid).any() else len(zs)
        return float((hi - lo - 1) * 0.05)

    def test_the_bed_narrows_to_the_mouth(self, transformer):
        from config.rivers import RIVER_WIDTH_RAMP_SHARE
        from services.culverts import STREAM_CULVERT_LARGE_MOUTH_WIDTH_M, large_mouth_width_m

        c, before, ground, stats = self._narrowed(transformer)
        assert stats["chains"] == 1 and stats["mouths"] == 2 and stats["raised_cells"] > 0
        back, ahead = c["large_mouths"]["ends_m"]
        for sign, end in ((-1.0, back), (1.0, ahead)):
            mouth = X + sign * end
            # Presence: the bed was 8 m and more across here.
            assert self._wet_width(before, mouth + sign * 1.0) > 8.0
            for out in (0.5, 1.0, 2.0, 4.0, 8.0):
                rule = float(large_mouth_width_m(out, CELL))
                assert rule >= STREAM_CULVERT_LARGE_MOUTH_WIDTH_M + RIVER_WIDTH_RAMP_SHARE * out
                got = self._wet_width(ground, mouth + sign * out)
                assert got <= rule + 0.75, (out, got)
                assert got >= min(rule, 2.0) - 0.75, (out, got)
            assert self._wet_width(ground, mouth + sign * 1.0) < 4.0
            # Wider away from the mouth, and as carved beyond the taper.
            assert self._wet_width(ground, mouth + sign * 8.0) > self._wet_width(
                ground, mouth + sign * 1.0) + 2.0
            assert self._wet_width(ground, mouth + sign * 30.0) == self._wet_width(
                before, mouth + sign * 30.0)

    def test_only_raised_and_never_the_bed_itself(self, transformer):
        c, before, ground, stats = self._narrowed(transformer)
        assert (ground >= before).all() and (ground > before).any()
        # The row of vertices on the stream's line is the bed's middle here.
        assert np.array_equal(ground[self.ROW], before[self.ROW])
        assert stats["max_raise_m"] <= 1.6
        # Nothing far from the mouths.
        x, z = _grid()
        far = (np.abs(x - X) > max(c["large_mouths"]["ends_m"]) + 25.0) | (np.abs(z - Z) > 10.0)
        assert np.array_equal(ground[far], before[far])

    def test_the_pipes_lie_as_before_the_bed_was_narrowed(self, transformer):
        """The ends are read before the ground is moved and recorded; the
        pipes laid on the narrowed ground end at the same mouths, as deep."""
        from services.culverts import _large_ends, chain_path

        c, before, ground, _stats = self._narrowed(transformer)
        plain = {k: v for k, v in c.items() if k != "large_mouths"}
        ends, _bed, is_open = _large_ends(plain, TerrainHeights(before, CELL), *chain_path(plain))
        assert is_open.all()
        # (Read against the water's level there, #667: the plain's own fall
        # of 1 in 100 moves the foot by 0.1 m at most.)
        assert c["large_mouths"]["ends_m"] == pytest.approx((-ends[0], ends[1]), abs=0.11)
        was, _ = place_stream_culverts([plain], TerrainHeights(before, CELL))
        now, counts = place_stream_culverts([c], TerrainHeights(ground, CELL))
        assert counts["large_chains"] == 1 and counts["open_mouths"] == 2
        for pick in (min, max):
            a, b = (pick(pipes, key=lambda p: p["x"]) for pipes in (now, was))
            assert (a["x"], a["y"]) == pytest.approx((b["x"], b["y"]), abs=0.11)
        # Taken as recorded: the same pipes on the ground before and after.
        same, _ = place_stream_culverts([c], TerrainHeights(before, CELL))
        # (Flat lists: the image's pytest has no approx over nested tuples.)
        assert len(now) == len(same)
        for key in ("x", "y"):
            assert [p[key] for p in now] == pytest.approx([p[key] for p in same])

    def test_ground_far_below_the_water_is_not_the_streams(self, transformer):
        """A hillside falling away beside the mouth, or another cut, lies
        deeper under the water's level than any bed: left as it is."""
        from services.culverts import narrow_large_mouths

        c, before, ground, _stats = self._narrowed(transformer)
        back, _ahead = c["large_mouths"]["ends_m"]
        # Two vertices 4 m beside the line, 2 to 4 m outside the mouth.
        row = int(round((N - 1) - (Z + 4.0) / CELL))
        cols = [int((X - back - 2.0) / CELL) - k for k in (0, 1)]
        # Presence: here the narrowing raises the bank.
        assert (ground[row, cols] > before[row, cols] + 0.1).all()
        pit = before.copy()
        pit[row, cols] -= 3.0
        held = pit.copy()
        (again,) = _crossings(transformer, _water(transformer))
        stats = narrow_large_mouths(held, [again], [self._profile()], SIZE)
        assert stats["mouths"] == 2
        assert np.array_equal(held[row, cols], pit[row, cols])

    def test_a_wider_mouth_leaves_a_wider_bed(self, transformer, monkeypatch):
        """The rule's own measure."""
        from services import culverts

        c, _before, ground, _stats = self._narrowed(transformer)
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_MOUTH_WIDTH_M", 6.5)
        c2, _b, wide, _s = self._narrowed(transformer)
        mouth = X + c["large_mouths"]["ends_m"][1]
        assert self._wet_width(wide, mouth + 1.0) > self._wet_width(ground, mouth + 1.0) + 2.0

    def test_kept_cells_and_small_pipes_are_left_alone(self, transformer):
        c, before, ground, stats = self._narrowed(transformer, keep=np.ones((N, N), dtype=bool))
        assert np.array_equal(ground, before) and "large_mouths" in c
        c, before, ground, stats = self._narrowed(transformer, highway="track")
        assert np.array_equal(ground, before) and "large_mouths" not in c
        assert stats["chains"] == 0

    @pytest.fixture(scope="class")
    def planned(self, pipeline):
        """The pipeline's road over the stream on a bank, the bed narrowed
        to its large pipe, and the water planned on that ground."""
        from services.culverts import narrow_large_mouths
        from services.river_water import plan_river_water

        result = pipeline["water"]
        (c,) = result["_stream_crossings"]
        c = dict(c)
        g = np.array(result["_elevation_array"], dtype=np.float64)
        x, _ = _grid()
        # The road 1.5 m over its banks, its sides falling 1 in SLOPE.
        g = g + np.clip(
            self.RAISE - np.maximum(np.abs(x - c["x"]) - c["road_half_m"], 0.0) / SLOPE, 0.0, None)
        wide = g.copy()
        stats = narrow_large_mouths(g, [c], result["_river_profiles"], SIZE)
        assert stats["mouths"] == 2

        def plan(ground, crossing):
            stretches, _ = plan_river_water(
                result["_river_profiles"], ground, SIZE,
                lake_level=result.get("_lake_level"),
                river_area_level=result.get("_river_area_level"),
                sea_mask=result.get("_sea_mask"), stream_crossings=[crossing],
            )
            return [st for st in stretches if st.water_type == "stream"]

        return c, g, plan(g, c), wide, plan

    @staticmethod
    def _ribbon(c, stretches):
        """The stream's water every 0.25 m along its splines: metres outside
        the nearer mouth (negative inside it), x, level, z and width (the
        width runs straight between two points of a spline)."""
        back, ahead = c["large_mouths"]["ends_m"]
        rows = []
        for st in stretches:
            assert st.widths is not None
            p = np.column_stack((np.array(st.points), st.widths))
            cum = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2])))))
            at = np.unique(np.concatenate((np.arange(0.0, cum[-1], 0.25), cum)))
            q = np.column_stack([np.interp(at, cum, p[:, k]) for k in range(4)])
            along = q[:, 0] - c["x"]
            out = np.where(along < 0, -along - back, along - ahead)
            rows.append(np.column_stack((out, q)))
        return np.vstack(rows)

    def test_the_water_is_as_narrow_as_the_bed(self, planned):
        from config.rivers import RIVER_AREA_EDGE_OVERLAP_M, RIVER_WIDTH_RAMP_SHARE
        from services.culverts import (
            STREAM_CULVERT_LARGE_MOUTH_WIDTH_M,
            STREAM_CULVERT_LARGE_WATER_IN_M,
        )

        c, g, stretches, _wide, _plan = planned
        water = self._ribbon(c, stretches)
        # The bed's width and the water's usual reach into each bank. (#667:
        # the bed is no narrower than the 2 m mesh holds water in, 3.4 m.)
        from services.culverts import large_mouth_width_m

        at_mouth_m = float(large_mouth_width_m(0.0, CELL)) + 2.0 * RIVER_AREA_EDGE_OVERLAP_M
        assert at_mouth_m == pytest.approx(math.sqrt(2.0) * CELL + 0.6 + 1.0)
        # Presence: away from the road the stream is wider than at the mouth
        # (about 6 m since 2026-12-20, 7-8 m before).
        assert np.median(water[water[:, 0] > 40.0, 4]) > at_mouth_m
        near = water[water[:, 0] < 12.0]
        assert len(near) > 80
        rule = at_mouth_m + RIVER_WIDTH_RAMP_SHARE * near[:, 0]
        assert (near[:, 4] <= rule + 0.05).all(), near[near[:, 4] > rule + 0.05][:, [0, 4]].round(2).tolist()
        for side in (-1.0, 1.0):
            here = near[(np.sign(near[:, 1] - c["x"]) == side)]
            at_mouth = here[np.argmin(np.abs(here[:, 0]))]
            assert abs(at_mouth[0]) < 0.25
            assert STREAM_CULVERT_LARGE_MOUTH_WIDTH_M <= at_mouth[4] <= (
                at_mouth_m + RIVER_WIDTH_RAMP_SHARE * abs(at_mouth[0]) + 0.05)
            # It ends inside the mouth, narrower still.
            end = here[np.argmin(here[:, 0])]
            assert -STREAM_CULVERT_LARGE_WATER_IN_M - 0.01 <= end[0] < -0.2
            assert end[4] == pytest.approx(at_mouth_m + RIVER_WIDTH_RAMP_SHARE * end[0], abs=0.02)

    def test_a_wider_mouth_leaves_wider_water(self, planned, monkeypatch):
        """The rule's own measure, on the same ground."""
        from services import culverts

        c, g, stretches, _wide, plan = planned
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_MOUTH_WIDTH_M", 5.5)
        was = self._ribbon(c, stretches)
        now = self._ribbon(c, plan(g, c))
        for water in (was, now):
            assert (np.abs(water[:, 0]) < 0.25).any()
        at = lambda w: float(w[np.argmin(np.abs(w[:, 0])), 4])
        assert at(now) > at(was) + 1.0

    PAST_M = 6.0        # how far past the mouth the embankment lifts the level
    LIFT_M = 0.45       # Trännebäcken's, SE_59N_15E at (822, 3637)

    @pytest.fixture()
    def lifted(self, pipeline, planned):
        """#789: the plan with the stream's level lifted over the road's
        embankment and on past the pipe's downstream mouth."""
        from services.river_water import plan_river_water

        result = pipeline["water"]
        c, g, _stretches, _wide, _plan = planned
        end = c["x"] + c["large_mouths"]["ends_m"][1] + self.PAST_M
        profiles = []
        for prof in result["_river_profiles"]:
            x = np.asarray(prof["px"])[:, 0] * CELL
            over = (x >= c["x"]) & (x <= end) & (prof["water_type"] == "stream")
            profiles.append(dict(
                prof, level=prof["level"] + self.LIFT_M * over,
                surface_level=prof["surface_level"] + self.LIFT_M * over,
            ))

        def plan(crossing):
            stretches, stats = plan_river_water(
                profiles, g, SIZE, lake_level=result.get("_lake_level"),
                river_area_level=result.get("_river_area_level"),
                sea_mask=result.get("_sea_mask"), stream_crossings=[crossing],
            )
            assert any(b["rise_m"] == pytest.approx(self.LIFT_M, abs=0.1) for b in stats["barriers"])
            water = self._ribbon(crossing, [st for st in stretches if st.water_type == "stream"])
            return water[water[:, 1] > crossing["x"]], water[water[:, 1] < crossing["x"]]

        return c, g, plan

    def test_presence_an_embankments_level_dried_the_mouth(self, lifted, monkeypatch):
        """#789: without the rule the stream starts 6 m outside the mouth."""
        from services import river_water

        monkeypatch.setattr(river_water, "_past_the_chain", lambda *a: [])
        c, _g, plan = lifted
        below, _above = plan(c)
        assert below[:, 0].min() > self.PAST_M - 1.5

    def test_the_water_runs_into_a_mouth_behind_an_embankment(self, lifted):
        c, g, plan = lifted
        below, above = plan(c)
        assert below[:, 0].min() < -0.5
        # Not at the embankment's level: no higher than the water above it.
        assert below[:, 2].max() <= above[:, 2].min() + 1e-6
        # Water over the bed all the way to the mouth.
        near = below[(below[:, 0] >= 0.5) & (below[:, 0] <= self.PAST_M + 2.0)]
        assert len(near) > 20
        assert (near[:, 2] - sample_surface_local(g, near[:, 1], near[:, 3], SIZE)).min() > 0.0
        # And its edges in the banks.
        for sign in (1.0, -1.0):
            edge = near[:, 3] + sign * near[:, 4] / 2.0
            assert (near[:, 2] - sample_surface_local(g, near[:, 1], edge, SIZE)).max() < 0.1

    def test_the_other_mouth_and_a_small_pipe_are_as_they_were(self, lifted, monkeypatch):
        from services import river_water

        c, _g, plan = lifted
        small = dict(c, highway="track")
        (_, above), (small_below, _) = plan(c), plan(small)
        monkeypatch.setattr(river_water, "_past_the_chain", lambda *a: [])
        (_, was), (small_was, _) = plan(c), plan(small)
        assert np.array_equal(above, was)
        assert np.array_equal(small_below, small_was)

    def test_its_edges_lie_on_the_ground(self, planned):
        """No edge in the air: at the water's edge the ground is at the
        water's level or above, outside the mouth as far as the taper."""
        c, g, stretches, wide, plan = planned
        water = self._ribbon(c, stretches)
        near = water[(water[:, 0] >= 0.0) & (water[:, 0] < 12.0)]
        assert len(near) > 80

        def air(ground, rows):
            lo = sample_surface_local(ground, rows[:, 1], rows[:, 3] - rows[:, 4] / 2.0, SIZE)
            hi = sample_surface_local(ground, rows[:, 1], rows[:, 3] + rows[:, 4] / 2.0, SIZE)
            return float(np.max(rows[:, 2] - np.minimum(lo, hi)))

        assert air(g, near) < 0.1
        # Presence: the narrowing did raise the bed's sides here. (Over the
        # bed as carved the water no longer hangs in the air at its edges:
        # since 2026-12-20 a stream's channel is about as narrow as the
        # mouth's water, 6 m against 4.4 m.)
        assert (g > wide + 0.05).any()

    @pytest.mark.parametrize("off_m", [0.0, 0.5, 0.9, 1.5])
    def test_a_line_between_two_rows_of_vertices(self, transformer, off_m):
        """The carve cuts the row of vertices nearest the stream's line, up
        to half a cell from it, and a pipe's axis can lie further off still.
        #667: in front of the mouth the bed is the pipe's axis whichever row
        was cut, its sides sloped, so the water lies in front of the bore
        with its edges on the ground; the bed is shallower where no vertex
        lies near the axis, and never dry."""
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M
        from services.culverts import narrow_large_mouths
        from services.river_water import plan_river_water

        (c,) = _crossings(transformer, _water(transformer))
        c = dict(c, z=c["z"] + off_m, water_line=[(x, z + off_m) for x, z in c["water_line"]])
        x, z = _grid()
        rows = np.abs(np.rint((z - Z) / CELL))
        cut = np.select([rows == 0, rows == 1, rows == 2, rows == 3], [1.0, 0.5, 0.25, 0.1], 0.0)
        bank = _plain() + self.RAISE - np.maximum(np.abs(x - X) - c["road_half_m"], 0.0) / SLOPE
        carved = np.maximum(_plain() - cut, bank)
        cols = np.arange(0.0, N, 0.5)
        level = 60.0 - 0.01 * cols * CELL + 0.02 * Z
        prof = {
            "water_type": "stream", "name": "", "half_width_px": 1, "source": False,
            "intermittent": np.zeros(len(cols), dtype=bool), "field": np.zeros(len(cols), dtype=bool),
            "px": np.column_stack((cols, np.full_like(cols, (N - 1) - (Z + off_m) / CELL))),
            "level": level, "surface_level": level,
        }
        ground = carved.copy()
        stats = narrow_large_mouths(ground, [c], [prof], SIZE)
        assert stats["mouths"] == 2 and (ground >= carved).all()
        stretches, _ = plan_river_water([prof], ground, SIZE, stream_crossings=[c])
        water = self._ribbon(c, stretches)
        near = water[(water[:, 0] >= 0.0) & (water[:, 0] < 12.0)]
        assert len(near) > 80

        def air(g, rows):
            lo = sample_surface_local(g, rows[:, 1], rows[:, 3] - rows[:, 4] / 2.0, SIZE)
            hi = sample_surface_local(g, rows[:, 1], rows[:, 3] + rows[:, 4] / 2.0, SIZE)
            return float(np.max(rows[:, 2] - np.minimum(lo, hi)))

        # (The carve never leaves the bed further than half a cell from the
        # line. A line further off, 1.5 m here, is a pipe's axis beside the
        # bed: past the mouth's own metres the water follows the bed.)
        if off_m <= CELL / 2.0:
            assert air(ground, near) < 0.1
        assert air(ground, near[near[:, 0] < 2.0]) < 0.1
        assert air(carved, near) > 0.3
        # The water's end lies on the pipe's axis.
        ends = water[water[:, 0] < 0.0]
        assert len(ends) and np.abs(ends[:, 3] - (Z + off_m)).max() < 0.1
        # Under the water's level the bed is about the mouth's width across,
        # about the axis, and holds water.
        back, ahead = c["large_mouths"]["ends_m"]
        for mouth_x in (X - back - 1.0, X + ahead + 1.0):
            zs = np.arange(Z + off_m - 6.0, Z + off_m + 6.0 + 1e-9, 0.05)
            surface = 60.0 - 0.01 * mouth_x + 0.02 * Z - RIVER_SURFACE_BELOW_LEVEL_M
            depth = surface - sample_surface_local(ground, np.full_like(zs, mouth_x), zs, SIZE)
            wet = zs[depth > 0]
            assert 2.0 <= float(len(wet) * 0.05) <= 4.3
            assert abs(float(wet.mean()) - (Z + off_m)) < 0.5
            assert depth.max() >= 0.15

    def test_the_width_changes_no_faster_than_a_rivers_may(self, planned):
        from config.rivers import RIVER_WIDTH_RAMP_SHARE

        from config.rivers import STREAM_END_WIDTH_M, STREAM_SOURCE_TAPER_M

        c, _g, stretches, _wide, _plan = planned
        checked = 0
        for st in stretches:
            p = np.array(st.points)
            step = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2]))
            change = np.abs(np.diff(st.widths))
            # #690: a tapered end (narrowed to STREAM_END_WIDTH_M) keeps its
            # round head, which the ramp would draw as a wedge.
            along = np.concatenate(([0.0], np.cumsum(step)))
            free = np.ones(len(step), dtype=bool)
            if st.widths[0] == pytest.approx(STREAM_END_WIDTH_M):
                free &= along[1:] > STREAM_SOURCE_TAPER_M
            if st.widths[-1] == pytest.approx(STREAM_END_WIDTH_M):
                free &= along[:-1] < along[-1] - STREAM_SOURCE_TAPER_M
            checked += int(free.sum())
            assert (change[free] <= RIVER_WIDTH_RAMP_SHARE * step[free] + 0.02).all()
        assert checked > 10                                   # presence


class TestTheMouthOverTheGrid:
    """#667: at some large mouths the water's edge stood in the air above
    the bank, its end lay beside the pipe, and one chain ended 1.5 m outside
    the foot of its slope. One sloped section about the pipe's axis for the
    bed, the water on that axis, and the foot read against the water's
    level; for a stream in any direction over the 2 m grid."""

    RAISE = 1.5
    LEVEL = 60.0
    ANGLES = [90.0, 80.0, 70.0, 60.0, 50.0, 45.0]
    SHIFTS = [0.0, 0.7]

    @classmethod
    def _stream(cls, transformer, angle_deg, shift_m=0.0, fall=0.0, raise_m=None,
                at=None):
        """A stream through (X, Z + shift) at ``angle_deg`` to the road,
        carved as the heightmap step carves it (the cells nearest its line
        at full depth, their neighbours at half), under a road on a bank
        with sloped sides. ``fall``: how steeply it falls eastwards. ``at``:
        the crossing elsewhere on the map, under a road of its own. Returns ``(crossing, ground, profile)``."""
        from scipy import ndimage

        from config.rivers import STREAM_DEPTH_M

        a = math.radians(angle_deg)
        ux, uz = math.sin(a), math.cos(a)
        cx, cz = (X, Z) if at is None else at
        if at is None:
            (c,) = _crossings(transformer, _water(transformer, angle_deg=angle_deg))
        else:
            ends = [(cx + ux * t, cz + uz * t) for t in range(-400, 401, 20)]
            ends = [(x, z) for x, z in ends if 1.0 < x < SIZE[0] - 1.0 and 1.0 < z < SIZE[1] - 1.0]
            water = {
                "type": "Feature", "properties": {"water_type": "stream"},
                "geometry": {"type": "LineString", "coordinates": [
                    list(transformer.local_to_wgs84(x, z)) for x, z in ends]},
            }
            lo, hi = int(max(4.0, cz - 300.0)), int(min(SIZE[1] - 4.0, cz + 300.0))
            road = _road(transformer, [(cx, z) for z in range(lo, hi, 8)], ditch=False)
            (c,) = _crossings(transformer, water, road=road)
        c = dict(c, z=c["z"] + shift_m, water_line=[(x, z + shift_m) for x, z in c["water_line"]])
        t = np.arange(-420.0, 420.0, 0.5)
        lx, lz = cx + ux * t, cz + shift_m + uz * t
        inside = (lx > 2) & (lx < SIZE[0] - 2) & (lz > 2) & (lz < SIZE[1] - 2)
        lx, lz, t = lx[inside], lz[inside], t[inside]
        px = np.column_stack((lx / CELL, (N - 1) - lz / CELL))
        level = cls.LEVEL - fall * (lx - cx)
        centre = np.zeros((N, N), dtype=bool)
        rr, cc = np.rint(px[:, 1]).astype(int), np.rint(px[:, 0]).astype(int)
        centre[rr, cc] = True
        level_img = np.full((N, N), np.inf)
        np.minimum.at(level_img, (rr, cc), level)
        dist, (ir, ic) = ndimage.distance_transform_edt(~centre, return_indices=True)
        x, _z = _grid()
        plain = cls.LEVEL - fall * (x - cx) + 0.3 * np.clip(dist - 2.0, 0.0, 6.0)
        cut = level_img[ir, ic] - STREAM_DEPTH_M * np.clip(1.0 - dist / 2.0, 0.0, 1.0)
        carved = np.where(dist <= 1.0, np.minimum(plain, cut), plain)
        bank = cls.LEVEL + (cls.RAISE if raise_m is None else raise_m) - np.maximum(
            np.abs(x - cx) - c["road_half_m"], 0.0) / SLOPE
        prof = {
            "water_type": "stream", "name": "", "half_width_px": 1, "source": False,
            "intermittent": np.zeros(len(px), dtype=bool), "field": np.zeros(len(px), dtype=bool),
            "px": px, "level": level, "surface_level": level,
        }
        return c, np.maximum(carved, bank), prof

    @staticmethod
    def _water_rows(c, stretches):
        """The stream's water every 0.25 m: metres outside the nearer mouth
        along the chain, metres beside the chain's line, level, and the
        ground's coordinates of its two edges (x, z, x, z), and metres along
        the stream from the crossing."""
        back, ahead = c["large_mouths"]["ends_m"]
        wx, wz = c["water_dir"]
        rows = []
        for st in stretches:
            p = np.column_stack((np.array(st.points), st.widths))
            seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2]))
            cum = np.concatenate(([0.0], np.cumsum(seg)))
            at = np.unique(np.concatenate((np.arange(0.0, cum[-1], 0.25), cum)))
            q = np.column_stack([np.interp(at, cum, p[:, k]) for k in range(4)])
            i = np.clip(np.searchsorted(cum, at, side="right") - 1, 0, len(seg) - 1)
            tx, tz = (np.diff(p[:, 0]) / seg)[i], (np.diff(p[:, 2]) / seg)[i]
            along = (q[:, 0] - c["x"]) * wx + (q[:, 2] - c["z"]) * wz
            beside = (q[:, 0] - c["x"]) * wz - (q[:, 2] - c["z"]) * wx
            out = np.where(along < 0, -along - back, along - ahead)
            half = q[:, 3] / 2.0
            rows.append(np.column_stack((
                out, beside, q[:, 1],
                q[:, 0] - tz * half, q[:, 2] + tx * half, q[:, 0] + tz * half, q[:, 2] - tx * half,
                along,
            )))
        return np.vstack(rows)

    @classmethod
    def _made(cls, transformer, angle_deg, shift_m=0.0, fall=0.0, raise_m=None):
        from services.culverts import narrow_large_mouths
        from services.river_water import plan_river_water

        c, carved, prof = cls._stream(transformer, angle_deg, shift_m, fall, raise_m)
        ground = carved.copy()
        stats = narrow_large_mouths(ground, [c], [prof], SIZE)
        assert stats["chains"] == 1 and stats["mouths"] == 2
        stretches, _ = plan_river_water([prof], ground, SIZE, stream_crossings=[c])
        stretches = [st for st in stretches if st.water_type == "stream"]
        assert len(stretches) == 2 and all(st.widths is not None for st in stretches)
        return c, carved, ground, cls._water_rows(c, stretches), prof

    @staticmethod
    def _air(ground, rows):
        """How far the water's edge stands over the ground, at the worst."""
        lo = sample_surface_local(ground, rows[:, 3], rows[:, 4], SIZE)
        hi = sample_surface_local(ground, rows[:, 5], rows[:, 6], SIZE)
        return float(np.max(rows[:, 2] - np.minimum(lo, hi)))

    @pytest.mark.parametrize("angle_deg", ANGLES)
    def test_the_waters_edge_lies_on_the_ground(self, transformer, angle_deg):
        was = []
        for shift_m in self.SHIFTS:
            c, carved, ground, water, _prof = self._made(transformer, angle_deg, shift_m)
            near = water[(water[:, 0] >= 0.0) & (water[:, 0] < 4.0)]
            assert len(near) > 25 and (near[:, 0] < 0.5).any()
            assert self._air(ground, near) <= 0.1, shift_m
            was.append(self._air(carved, near))
            # Further out the bed is as wide as the rule or narrower, and
            # the water its own width; it was no better there.
            far = water[(water[:, 0] >= 4.0) & (water[:, 0] < 12.0)]
            assert len(far) > 50
            assert self._air(ground, far) <= max(0.1, self._air(carved, far) + 0.05), shift_m
        # Presence: over the bed as it was carved the same water's edge
        # hangs in the air.
        assert max(was) > 0.3

    def test_a_bed_cut_square_to_its_edge_leaves_the_edge_in_the_air(self, transformer, monkeypatch):
        """The rule's own measure: with sides as good as upright (the bed at
        its full depth right up to the rule's width, as it was) the edge
        stands in the air again."""
        from services import culverts

        def worst():
            return max(
                self._air(g, w[(w[:, 0] >= 0.0) & (w[:, 0] < 4.0)])
                for _c, _b, g, w, _p in (
                    self._made(transformer, a, s) for a in self.ANGLES for s in self.SHIFTS)
            )

        sloped = worst()
        # (The least width is the same bed in both.)
        least = float(culverts.large_mouth_width_m(0.0, CELL))
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_SIDE_SLOPE", 50.0)
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_MIN_DEPTH_M", 0.15 * 50.0 / 0.5)
        assert float(culverts.large_mouth_width_m(0.0, CELL)) == pytest.approx(least)
        square = worst()
        assert sloped <= 0.1
        assert square > 0.25

    @pytest.mark.parametrize("shift_m", SHIFTS)
    @pytest.mark.parametrize("angle_deg", ANGLES + [120.0, 135.0])
    def test_the_bed_is_the_rules_width_and_holds_water(self, transformer, angle_deg, shift_m):
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M
        from services.culverts import (
            STREAM_CULVERT_LARGE_MIN_DEPTH_M,
            chain_path,
            large_mouth_width_m,
        )

        c, carved, ground, _water, _prof = self._made(transformer, angle_deg, shift_m)
        assert (ground >= carved).all()
        point_at, dir_at = chain_path(c)
        level = self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M
        offs = np.arange(-8.0, 8.0 + 1e-9, 0.05)
        for sign, end in zip((-1.0, 1.0), c["large_mouths"]["ends_m"]):
            for out in (0.5, 1.0, 2.0, 3.0):
                s = np.array([sign * (end + out)])
                (px, pz), (dx, dz) = point_at(s)[0], dir_at(s)[0]
                depth = level - sample_surface_local(ground, px - dz * offs, pz + dx * offs, SIZE)
                wet = offs[depth > 0]
                # One stretch of water, about the pipe's axis.
                assert len(wet) and np.diff(wet).max() < 0.06
                rule = float(large_mouth_width_m(out, CELL))
                assert rule - 0.8 <= wet[-1] - wet[0] <= rule + 1.0, (out, wet[0], wet[-1])
                assert abs(wet.mean()) < 0.45
            # No bar across the bed: water over its middle all the way from
            # a metre outside the mouth (at the mouth the slope's foot lies
            # in it, by the rise that defines the mouth).
            mid = point_at(sign * (end + np.arange(1.0, 8.0, 0.1)))
            over = level - sample_surface_local(ground, mid[:, 0], mid[:, 1], SIZE)
            assert over.min() >= STREAM_CULVERT_LARGE_MIN_DEPTH_M - 0.05, over.min()

    def test_a_narrower_bed_than_the_mesh_holds_is_a_dam(self, transformer, monkeypatch):
        """The rule's own measure: at the rule's 2.5 m a stream askew to the
        mesh has a bar of ground across its bed in front of some mouths (the
        cells are split on their NW-SE diagonal, and the two vertices on it
        lie outside so narrow a bed). Where the bar lies depends on where
        the mouth falls among the vertices, so several are tried."""
        from config.rivers import RIVER_SURFACE_BELOW_LEVEL_M
        from services import culverts
        from services.culverts import chain_path

        def least_water():
            least = []
            for angle_deg in (45.0, 60.0):
                for raise_m in (1.5, 2.4):
                    c, _carved, ground, _water, _prof = self._made(transformer, angle_deg, 0.5, raise_m=raise_m)
                    point_at, _ = chain_path(c)
                    for sign, end in zip((-1.0, 1.0), c["large_mouths"]["ends_m"]):
                        mid = point_at(sign * (end + np.arange(0.0, 2.0, 0.05)))
                        least.append(float((self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M - sample_surface_local(
                            ground, mid[:, 0], mid[:, 1], SIZE)).min()))
            assert len(least) == 8
            return min(least)

        assert least_water() >= 0.1
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_MIN_DEPTH_M", -10.0)
        assert float(culverts.large_mouth_width_m(0.0, CELL)) == culverts.STREAM_CULVERT_LARGE_MOUTH_WIDTH_M
        assert least_water() < 0.05

    @pytest.mark.parametrize("angle_deg", [90.0, 60.0, 45.0])
    def test_the_waters_end_lies_on_the_pipes_axis(self, transformer, angle_deg, monkeypatch):
        """The carved row lies 0.7 m beside the stream's line here. Bed and
        water lie about the line all the same, in front of the bore."""
        from services import culverts
        from services.river_water import plan_river_water

        c, carved, ground, water, prof = self._made(transformer, angle_deg, 0.7)

        def ends(rows):
            """How far beside the line the water lies where it ends in each
            mouth, and at the worst from there to the mouth."""
            out = []
            for side in (-1.0, 1.0):
                here = rows[np.sign(rows[:, 7]) == side]
                inside = here[here[:, 0] <= 0.0]
                assert len(inside) >= 2
                out.append((abs(float(here[np.argmin(here[:, 0]), 1])), float(np.abs(inside[:, 1]).max())))
            return np.array(out)

        got = ends(water)
        assert got[:, 0].max() < 0.05 and got[:, 1].max() < 0.25
        assert np.abs(water[water[:, 0] <= 6.0][:, 1]).max() < 0.5

        def planned_on(ground):
            stretches, _ = plan_river_water([prof], ground, SIZE, stream_crossings=[c])
            return ends(self._water_rows(c, [st for st in stretches if st.water_type == "stream"]))

        # The water's own part of it, on the bed as it was carved (its
        # middle 0.7 m beside the line): held on the line at the mouth, and
        # beside it without the rule.
        held = planned_on(carved)
        assert held[:, 0].max() < 0.05 and held[:, 1].max() < 0.25
        monkeypatch.setattr(culverts, "STREAM_CULVERT_LARGE_ON_AXIS_M", -100.0)
        assert planned_on(carved)[:, 0].max() > 0.3

    def test_a_carved_cell_of_another_line_is_left(self, transformer):
        """The stream's own row of cells is set on the section like any
        other vertex; another line's (a tributary at the mouth) is not."""
        from services.culverts import narrow_large_mouths

        c, carved, prof = self._stream(transformer, 60.0, 0.7)
        ground = carved.copy()
        narrow_large_mouths(ground, [c], [prof], SIZE)
        own = np.zeros((N, N), dtype=bool)
        own[np.rint(prof["px"][:, 1]).astype(int), np.rint(prof["px"][:, 0]).astype(int)] = True
        raised = own & (ground > carved + 0.05)
        assert raised.sum() >= 2                      # presence: its own cells are raised
        r, q = np.argwhere(raised)[0]
        other = {**prof, "px": np.array([[q - 0.2, r + 0.2], [q, r], [q + 0.2, r - 0.2]], dtype=float),
                 "level": prof["level"][:3], "surface_level": prof["surface_level"][:3],
                 "intermittent": np.zeros(3, dtype=bool), "field": np.zeros(3, dtype=bool)}
        again = carved.copy()
        (c2,) = [dict(c)]
        c2.pop("large_mouths")
        # (The other line is listed last, so the shared cell is its own.)
        narrow_large_mouths(again, [c2], [prof, other], SIZE)
        assert again[r, q] == carved[r, q]
        assert (again > carved).sum() > 20

    def test_a_steep_stream_still_ends_at_the_foot(self, transformer):
        """A stream falling 1 in 10 rises the foot's 0.3 m along its own bed
        within 3 m. Read against the bed's height in front of the old end,
        the lower mouth lay outside the foot (the pipe free on the bank,
        ``Culvert_SW_057``) and the upper one inside it, on the slope."""
        from config.rivers import STREAM_DEPTH_M
        from services.culverts import _large_ends, chain_path, narrow_large_mouths

        c, carved, prof = self._stream(transformer, 90.0, fall=0.1)
        heights = TerrainHeights(carved, CELL)
        plain = {k: v for k, v in c.items() if k != "large_mouths"}
        by_height, _bed, is_open = _large_ends(plain, heights, *chain_path(plain))
        assert is_open.all()
        ground = carved.copy()
        narrow_large_mouths(ground, [c], [prof], SIZE)
        back, ahead = c["large_mouths"]["ends_m"]
        # The lower (east) mouth lay further out by the bed's height, the
        # upper one over a metre further in.
        assert by_height[1] > ahead + 0.2
        assert -by_height[0] < back - 1.0
        # At the mouth found, the ground on the axis stands the foot's rise
        # over the bed under the water there, and 0.5 m outside not yet.
        level = lambda x: self.LEVEL - 0.1 * (x - X)

        def over_bed(x):
            return float(heights.at(np.array([x]), np.array([Z]))[0]) - (level(x) - STREAM_DEPTH_M)

        for sign, end in ((-1.0, back), (1.0, ahead)):
            # (Less the deepest of the bed in front of the old end, and the
            # level is the nearest sample's, 0.05 m off at this fall.)
            assert over_bed(X + sign * end) >= 0.15
            assert over_bed(X + sign * (end + 0.5)) < 0.3
            assert end > c["road_half_m"]
        # The chain is laid, and each end pipe's bottom lies in the bed in
        # front of its own mouth.
        pipes, counts = place_stream_culverts([c], TerrainHeights(ground, CELL))
        assert counts["large_chains"] == 1
        for sign, end in ((-1.0, back), (1.0, ahead)):
            pipe = max(pipes, key=lambda p: sign * p["x"])
            bed = level(X + sign * (end + 1.0)) - 1.0
            assert bed - 0.9 <= pipe["y"] <= bed - 0.3, (sign, pipe["y"], bed)


class TestTheCrossingOnTheLineAsCarved:
    """#667/#684: the carve cut a line where its coordinates fell as pixel
    centres while the roads and the pipes lie on the grid's vertices, up to
    a cell's half apart at the map's edges, and #667 moved each crossing into
    the carve's frame. Since #684 the carve maps by the vertex rule too, so
    the record lies on its carved line where it was drawn."""

    # Near the map's south-east corner, where the two rules were 0.88 m east
    # and 0.84 m south apart.
    AT = (960.0, 80.0)

    def test_the_carved_line_is_on_the_record(self):
        """The real carve's line against the crossing records, on a stream
        beside the east edge and one beside the south edge of a 400 m map."""
        import shapely

        from services.heightmap_generator import carve_flowing_water

        n, cell = 201, 2.0
        size = ((n - 1) * cell, (n - 1) * cell)
        col = np.arange(n) * cell
        terrain = 40.0 - 0.02 * col[None, :] + 0.02 * col[::-1][:, None]
        lines = [[[380.0, 390.0], [380.0, 60.0]], [[20.0, 16.0], [300.0, 16.0]]]
        features = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"water_type": "stream"},
             "geometry": {"type": "LineString", "coordinates": line}}
            for line in lines
        ]}
        profiles: list = []
        carve_flowing_water(terrain, features, (0.0, 0.0, *size), cell, profiles_out=profiles)
        assert len(profiles) == 2
        carved = [
            shapely.linestrings(np.column_stack((p["px"][:, 0] * cell, (n - 1 - p["px"][:, 1]) * cell)))
            for p in profiles
        ]
        for x, z in ((380.0, 200.0), (150.0, 16.0), (380.0, 70.0), (290.0, 16.0)):
            assert min(shapely.distance(shapely.points(x, z), carved)) < 0.02

    @pytest.mark.parametrize("angle_deg", [90.0, 60.0])
    def test_pipes_bed_and_water_on_one_line(self, transformer, angle_deg):
        from services.culverts import chain_path, narrow_large_mouths
        from services.river_water import plan_river_water

        mouth = TestTheMouthOverTheGrid
        c, carved, prof = mouth._stream(transformer, angle_deg, at=self.AT)
        drawn = (c["x"], c["z"])
        ground = carved.copy()
        stats = narrow_large_mouths(ground, [c], [prof], SIZE)
        assert stats["chains"] == 1 and stats["mouths"] == 2
        assert stats["no_own_line"] == 0
        assert (c["x"], c["z"]) == drawn
        stretches, _ = plan_river_water([prof], ground, SIZE, stream_crossings=[c])
        stretches = [st for st in stretches if st.water_type == "stream"]
        assert len(stretches) == 2
        pipes, counts = place_stream_culverts([c], TerrainHeights(ground, CELL))
        assert counts["large_chains"] == 1
        here = chain_path(c)[0](np.array([0.0]))[0]
        assert math.hypot(here[0] - c["x"], here[1] - c["z"]) < 0.02
        # How far beside the water's ends the nearest pipe's middle line lies.
        beside = []
        for st in stretches:
            pts = np.array(st.points)[:, [0, 2]]
            end = pts[np.argmin(np.hypot(pts[:, 0] - c["x"], pts[:, 1] - c["z"]))]
            pipe = min(pipes, key=lambda p: math.hypot(p["x"] - end[0], p["z"] - end[1]))
            yaw = math.radians(pipe["yaw"] + 90.0)
            beside.append(abs(
                (end[0] - pipe["x"]) * math.cos(yaw) - (end[1] - pipe["z"]) * math.sin(yaw)))
        assert max(beside) < 0.15
        rows = mouth._water_rows(c, stretches)
        near = rows[(rows[:, 0] >= 0.0) & (rows[:, 0] < 4.0)]
        assert len(near) > 25
        assert mouth._air(ground, near) <= 0.1


class TestAStreamDrawnAsSeveralLines:
    """#667: a stream is drawn as several lines, cut where another joins
    it. A chain that reaches past such a joint follows the line the stream
    goes on as, not its own line's last direction."""

    JOINT = (X + 6.0, Z)

    def _lines(self, transformer):
        def feature(points):
            return {
                "type": "Feature", "properties": {"water_type": "stream"},
                "geometry": {"type": "LineString", "coordinates": [
                    list(transformer.local_to_wgs84(x, z)) for x, z in points]},
            }

        jx, jz = self.JOINT
        on = math.radians(30.0)      # the stream goes on 30 degrees off
        side = math.radians(-80.0)   # and a side stream joins it
        own = feature([(jx, jz), (X - 100.0, Z), (X - 300.0, Z)])
        onward = feature([(jx + 200.0 * math.cos(on), jz + 200.0 * math.sin(on)), (jx, jz)])
        joining = feature([(jx, jz), (jx + 60.0 * math.cos(side), jz + 60.0 * math.sin(side))])
        return own, onward, joining

    def _beside_onward(self, transformer):
        """How far beside the onward line the chain's path lies 20 m east
        of the crossing, and the crossing on its own path."""
        from services.culverts import chain_path

        (c,) = _crossings(transformer, *self._lines(transformer))
        point_at, _ = chain_path(c)
        here = point_at(np.array([0.0]))[0]
        assert math.hypot(here[0] - X, here[1] - Z) < 0.05
        east = max(point_at(np.array([-20.0, 20.0])), key=lambda p: p[0])
        jx, jz = self.JOINT
        on = math.radians(30.0)
        return abs((east[0] - jx) * math.sin(on) - (east[1] - jz) * math.cos(on)), east, c

    def test_the_line_runs_on_over_the_joint(self, transformer):
        beside, east, c = self._beside_onward(transformer)
        assert east[0] > self.JOINT[0] + 10.0
        assert beside < 0.05
        # Its own line's 50 m either side, the onward line's share of it.
        xs = [x for x, _z in c["water_line"]]
        assert min(xs) == pytest.approx(X - 50.0, abs=0.1)
        assert max(xs) == pytest.approx(self.JOINT[0] + 44.0 * math.cos(math.radians(30.0)), abs=0.1)

    def test_a_sharper_turn_is_another_stream(self, transformer, monkeypatch):
        from services import stream_crossings

        monkeypatch.setattr(stream_crossings, "_JOINT_MAX_TURN_DEG", 20.0)
        beside, _east, c = self._beside_onward(transformer)
        assert max(x for x, _z in c["water_line"]) == pytest.approx(self.JOINT[0], abs=0.05)
        # Straight on from the joint, 14 m past it: 7 m beside the stream.
        assert beside > 6.0



class TestTheCoverWinsOverAnOpenMouth:
    """#648: the small pipe's open end was raised to at most half its mouth
    below the bed even under the way, so where a way lies less than about
    0.73 m over the bed the pipe showed through its surface. Under the way
    (within 2 m of its centre line, or its carriageway) the cover wins: the
    pipe lies deeper and its mouth half drowns, and the crossing is
    counted."""

    BED = 50.0

    def _ground(self, c, room_m):
        """Land a metre over a level channel along the stream at BED, and
        the way's surface ``room_m`` over the bed within the way's half
        width of its line."""
        x, z = _grid()
        across = np.abs((x - c["x"]) * c["road_dir"][1] - (z - c["z"]) * c["road_dir"][0])
        ground = np.where(_water_mask(), self.BED, self.BED + 1.0)
        return np.where(across <= c["road_half_m"], self.BED + room_m, ground)

    def _pipes(self, transformer, room_m):
        track = _road(transformer, [(X, z) for z in range(100, 925, 8)],
                      highway="track", ditch=False, width=3.0)
        (c,) = _crossings(transformer, _water(transformer), road=track)
        heights = TerrainHeights(self._ground(c, room_m), CELL)
        pipes, counts = place_stream_culverts([c], heights)
        return c, heights, pipes, counts

    def _cover_left(self, c, heights, pipes):
        """The least cover over any pipe within 2 m of the way's line."""
        least = np.inf
        rx, rz = c["road_dir"]
        for p in pipes:
            a, b, _ = TestThePipes._ends(p)
            for t in np.linspace(0.0, 1.0, 17):
                x, z = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                if abs((x - c["x"]) * rz - (z - c["z"]) * rx) <= 2.0:
                    top = float(heights.at(np.array([x]), np.array([z]))[0])
                    least = min(least, top - (p["y"] + ROAD_CULVERT_DIAMETER_M))
        return least

    def test_a_thin_way_covers_its_pipes(self, transformer):
        c, heights, pipes, counts = self._pipes(transformer, room_m=0.3)
        assert pipes
        assert self._cover_left(c, heights, pipes) >= ROAD_CULVERT_COVER_M - 1e-6
        assert counts["cover_over_mouth"] == 1

    def test_room_enough_keeps_the_mouth(self, transformer):
        c, heights, pipes, counts = self._pipes(transformer, room_m=1.5)
        assert counts["cover_over_mouth"] == 0
        # The mouths (the outermost pieces) sit no more than half under the
        # bed, as before.
        far = sorted(pipes, key=lambda p: math.hypot(p["x"] - c["x"], p["z"] - c["z"]))[-2:]
        assert all(p["y"] >= self.BED - ROAD_CULVERT_DIAMETER_M / 2.0 - 1e-6 for p in far)

    def test_without_the_rule_the_pipe_shows_through(self, transformer, monkeypatch):
        """Presence: on the thin way the old rule leaves less than the cover."""
        from services import culverts

        monkeypatch.setattr(culverts, "_road_over_pieces", lambda h, a, b, c: np.full(len(a), np.inf))
        c, heights, pipes, counts = self._pipes(transformer, room_m=0.3)
        assert self._cover_left(c, heights, pipes) < ROAD_CULVERT_COVER_M - 0.05


class TestTwoCarriagewaysGetOneChain:
    """#725: a motorway's two carriageways cross a stream 8 m apart. The
    chain at each ended under the other's embankment, buried right under the
    road's surface there, and the two met with a step of more than 2 m
    (SE_59N_15E at (893, 4133) and (257, 4011))."""

    GAP = 8.0
    RAISES = (3.0, 2.5)     # the two embankments, over the plain
    MAX_FALL_M = 0.1        # from one piece to the next, on this ground

    def _pair(self, transformer, gap=GAP, turned=False):
        (c,) = _crossings(transformer, _water(transformer))
        other = dict(c, x=c["x"] + gap, water_at_m=c["water_at_m"] + gap)
        if turned:
            # The same line, drawn the other way.
            line = [tuple(p) for p in other["water_line"]][::-1]
            length = sum(math.dist(a, b) for a, b in zip(line, line[1:]))
            other.update(
                water_line=line, water_at_m=length - other["water_at_m"],
                water_dir=tuple(-v for v in other["water_dir"]),
            )
        return c, other

    def _ground(self, half_m, gap=GAP, raises=RAISES):
        x, _ = _grid()
        ground = np.where(_water_mask(), _plain() - DEEP_M, _plain())
        for at, raise_m in zip((X, X + gap), raises):
            bank = _plain() + raise_m - np.maximum(np.abs(x - at) - half_m, 0.0) / SLOPE
            ground = np.maximum(ground, bank)
        return ground

    def _run(self, transformer, crossings, ground, narrow=True):
        """The ground, the pipes and the counts, in the pipeline's order."""
        from services.culverts import narrow_large_mouths

        ground = ground.copy()
        stats = narrow_large_mouths(
            ground, crossings, [TestTheStreamNarrowsToALargeMouth._profile()], SIZE,
        ) if narrow else None
        heights = TerrainHeights(ground, CELL)
        pipes, counts = place_stream_culverts(crossings, heights)
        return heights, sorted(pipes, key=lambda p: p["x"]), counts, stats

    def _one_bore(self, pipes):
        from config.roads import ROAD_CULVERT_LARGE_PITCH_M

        assert len(pipes) > 5 and all(p.get("size") == "large" for p in pipes)
        steps = [b["y"] - a["y"] for a, b in zip(pipes, pipes[1:])]
        joints = [b["x"] - a["x"] for a, b in zip(pipes, pipes[1:])]
        assert max(abs(s) for s in steps) <= self.MAX_FALL_M
        assert max(joints) <= ROAD_CULVERT_LARGE_PITCH_M + 1e-6
        assert sum(j < ROAD_CULVERT_LARGE_PITCH_M - 1e-6 for j in joints) <= 1
        return steps

    def test_presence_each_alone_is_buried_under_the_other(self, transformer, monkeypatch):
        """Not joined, the two leave a step, as before."""
        from services import culverts

        monkeypatch.setattr(culverts, "_join_large_chains", lambda chains, heights: 0)
        pair = self._pair(transformer)
        _h, pipes, counts, _s = self._run(transformer, pair, self._ground(pair[0]["road_half_m"]))
        assert [c["large_mouths"]["open"] for c in pair] == [(True, False), (False, True)]
        assert counts["large_chains"] == 2 and counts["shared_pipes"] > 0
        assert max(abs(b["y"] - a["y"]) for a, b in zip(pipes, pipes[1:])) > 1.0

    @pytest.mark.parametrize("narrow", [True, False])
    @pytest.mark.parametrize("turned", [False, True])
    @pytest.mark.parametrize("swapped", [False, True])
    def test_one_chain_on_one_grade(self, transformer, narrow, turned, swapped):
        pair = self._pair(transformer, turned=turned)
        crossings = pair[::-1] if swapped else pair
        _h, pipes, counts, stats = self._run(
            transformer, crossings, self._ground(pair[0]["road_half_m"]), narrow=narrow)
        steps = self._one_bore(pipes)
        assert max(steps) - min(steps) < 0.05
        assert counts["large_chains"] == 1 and counts["large_joined"] == 1
        assert counts["crossings_with_pipes"] == 2 and counts["shared_pipes"] == 0
        assert counts["open_mouths"] == 2 and counts["buried_ends"] == 0
        if narrow:
            assert (stats["chains"], stats["joined"], stats["mouths"]) == (1, 1, 2)

    @pytest.mark.parametrize("raises", [(3.0, 1.2), (1.2, 3.0)])
    def test_the_lower_road_covers_it_too(self, transformer, raises):
        from config.roads import (
            ROAD_BED_MARGIN_M,
            ROAD_CULVERT_LARGE_COVER_M,
            ROAD_CULVERT_LARGE_DIAMETER_M,
        )

        pair = self._pair(transformer)
        heights, pipes, counts, _s = self._run(
            transformer, pair, self._ground(pair[0]["road_half_m"], raises=raises))
        assert counts["large_chains"] == 1
        self._one_bore(pipes)
        for c in pair:
            reach = c["road_half_m"] - ROAD_BED_MARGIN_M
            road = heights.at(c["x"] + np.array([-reach, 0.0, reach]), np.full(3, Z)).min()
            over = [p for p in pipes if abs(p["x"] - c["x"]) <= reach]
            assert over
            assert max(p["y"] for p in over) + ROAD_CULVERT_LARGE_DIAMETER_M \
                + ROAD_CULVERT_LARGE_COVER_M <= road + 1e-6

    @pytest.mark.parametrize("turned", [False, True])
    def test_every_crossing_tells_the_same_chain(self, transformer, turned):
        """The water ends in the chain's two mouths, whichever crossing it
        is read at."""
        from services.culverts import (
            STREAM_CULVERT_LARGE_WATER_IN_M,
            stream_large_mouths,
            stream_water_ends,
        )

        pair = self._pair(transformer, turned=turned)
        heights, pipes, _c, _s = self._run(transformer, pair, self._ground(pair[0]["road_half_m"]))
        tips = sorted(x for p in pipes for (x, _z) in TestTheSize._large_ends(p))
        for c in pair:
            way = c["water_dir"][0]
            mouths = stream_large_mouths(c, heights)
            water = stream_water_ends(c, heights)
            for sign, mouth, wet in zip((-1.0, 1.0), mouths, water):
                x = c["x"] + way * sign * mouth
                assert min(abs(x - tips[0]), abs(x - tips[-1])) < 0.02
                assert wet == pytest.approx(mouth - STREAM_CULVERT_LARGE_WATER_IN_M)

    def test_with_open_stream_between_them_they_stay_two(self, transformer):
        pair = self._pair(transformer, gap=40.0)
        _h, pipes, counts, stats = self._run(
            transformer, pair, self._ground(pair[0]["road_half_m"], gap=40.0))
        assert counts["large_chains"] == 2 and counts["large_joined"] == 0
        assert counts["open_mouths"] == 4
        assert (stats["joined"], stats["mouths"]) == (0, 4)
        assert not any("shared" in c["large_mouths"] for c in pair)

    def test_another_stream_beside_it_stays_its_own(self, transformer):
        """Two streams 6 m apart under one road are two chains."""
        c, _other = self._pair(transformer)
        beside = dict(c, z=c["z"] + 6.0, water_line=[(x, z + 6.0) for x, z in c["water_line"]])
        _h, _p, counts, _s = self._run(
            transformer, (c, beside), self._ground(c["road_half_m"]))
        assert counts["large_chains"] == 2 and counts["large_joined"] == 0

    def test_three_roads_are_one_chain(self, transformer):
        """The first and the last do not meet; the one between joins them."""
        a, b = self._pair(transformer, gap=14.0)
        last = dict(a, x=a["x"] + 28.0, water_at_m=a["water_at_m"] + 28.0)
        half = a["road_half_m"]
        ground = np.maximum(
            self._ground(half, gap=14.0), self._ground(half, gap=28.0, raises=(3.0, 2.8)))
        _h, pipes, counts, _s = self._run(transformer, (a, last, b), ground)
        assert counts["large_chains"] == 1 and counts["large_joined"] == 2
        self._one_bore(pipes)

    def test_with_no_room_as_one_they_stay_as_they_were(self, transformer, monkeypatch):
        from services import culverts

        real = culverts._large_chain
        monkeypatch.setattr(
            culverts, "_large_chain",
            lambda c, *a: None if (c.get("large_mouths") or {}).get("roads_m") else real(c, *a),
        )
        pair = self._pair(transformer)
        _h, pipes, counts, stats = self._run(
            transformer, pair, self._ground(pair[0]["road_half_m"]))
        assert pipes and stats["joined"] == 0
        assert counts["large_chains"] == 2 and counts["large_joined"] == 0


class TestPastTheChain:
    """#789: which parts of a barrier the pipes under it take the water past."""

    @staticmethod
    def _parts(level, chain, start=2, stop=8):
        from services.river_water import _past_the_chain

        inside = np.zeros(len(level), dtype=bool)
        inside[slice(*chain)] = True
        return _past_the_chain(np.array(level, dtype=np.float64), start, stop, inside)

    def test_below_the_chain_the_level_behind_the_barrier(self):
        assert self._parts([5, 5, 6, 6, 6, 6, 5.5, 5.5, 4, 4], (0, 5)) == [(5, 8, 4.0)]

    def test_above_it_the_level_before_the_barrier(self):
        assert self._parts([5, 5, 5.5, 6, 6, 6, 6, 6, 4, 4], (4, 9)) == [(2, 4, 5.0)]

    def test_no_chain_no_part(self):
        assert self._parts([5, 5, 6, 6, 6, 6, 6, 6, 4, 4], (0, 1)) == []

    def test_a_crest_outside_the_chain_is_still_a_barrier(self):
        assert self._parts([5, 5, 6, 6, 6, 6, 7, 6, 4, 4], (0, 4)) == []
        assert self._parts([5, 5, 6, 7, 6, 6, 6, 6, 4, 4], (5, 9)) == []

    def test_a_line_that_ends_on_the_barrier_stays_dry(self):
        assert self._parts([5, 5, 6, 6, 6, 6, 6, 6], (0, 4)) == []
