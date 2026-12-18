"""
Culverts under the ditch entrances (issue #334).

Every guard first shows the pipes it guards against: the same road on the
same ground is shown to get them, so a test cannot pass because nothing was
ever placed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.buildings import local_to_world
from config.roads import (
    ROAD_CULVERT_CENTRE_X_M,
    ROAD_CULVERT_COVER_M,
    ROAD_CULVERT_DIAMETER_M,
    ROAD_CULVERT_LENGTH_M,
    ROAD_CULVERT_PREFAB,
    ROAD_CULVERT_PREFAB_GUID,
    ROAD_CULVERT_SINK_M,
    ROAD_DITCH_CROSSING_RAMP_M,
    ROAD_DITCH_CROSSING_WIDTH_M,
)
from services.culverts import culvert_yaw_deg, place_culverts
from services.forest_planter import TerrainHeights
from tests.test_road_ditches import CELL, X, _bed, _main, _terrain, _grid


def _pipes(transformer, terrain=None, **kw):
    terrain = _terrain() if terrain is None else terrain
    out, stats = _bed(terrain, transformer, _main(transformer), **kw)
    heights = TerrainHeights(out, CELL)
    pipes, counts = place_culverts(stats["entrances"], heights)
    return out, stats, heights, pipes, counts


def _at(pipes, entrance):
    """The pipes of one entrance: on its side of the road, within 10 m."""
    return [
        p for p in pipes
        if abs(p["z"] - entrance["z"]) < 10.0 and np.sign(p["x"] - X) == -entrance["side"]
    ]


def _axis(pipe):
    """The pipe's own +X axis, as (east, north)."""
    return local_to_world(1.0, 0.0, pipe["yaw"])


def _ends(pipe):
    """Both ends of the pipe, on its axis, in (east, north)."""
    ax, az = _axis(pipe)
    cx = pipe["x"] + ax * ROAD_CULVERT_CENTRE_X_M
    cz = pipe["z"] + az * ROAD_CULVERT_CENTRE_X_M
    half = ROAD_CULVERT_LENGTH_M / 2.0
    return (cx - ax * half, cz - az * half), (cx + ax * half, cz + az * half)


@pytest.fixture(autouse=True)
def _drawn_entrances(request, monkeypatch):
    """The drawn field and forest entrances of #334 are off since #627; the
    pipes under them are still tested here, with the draw switched on. The
    way crossings (``TestWay*``) run as the generator does, without it."""
    import services.road_bed as road_bed
    name = request.node.cls.__name__ if request.node.cls is not None else ""
    monkeypatch.setattr(
        road_bed, "ROAD_DITCH_CROSSING_EVERY_M",
        None if name.startswith("TestWay") else (80.0, 250.0),
    )


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer
    from tests.test_road_ditches import BBOX, SIZE

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


class TestTheYaw:
    @pytest.mark.parametrize("bearing", [0.0, 30.0, 90.0, 145.0, 200.0, 315.0])
    def test_the_pipe_lies_along_the_direction(self, bearing):
        east, north = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
        ax, az = local_to_world(1.0, 0.0, culvert_yaw_deg(east, north))
        assert abs(ax - east) < 1e-9 and abs(az - north) < 1e-9


class TestWhereTheyGo:
    def test_two_pipes_under_every_entrance_with_a_ditch(self, transformer):
        """Away from the road's ends (where the ditch fades out) every
        entrance gets its two pipes."""
        _, stats, _, pipes, counts = _pipes(transformer)
        inside = [e for e in stats["entrances"] if 150.0 < e["z"] < 850.0]
        assert counts["entrances"] == len(stats["entrances"]) and len(inside) > 4   # presence
        for entrance in inside:
            assert len(_at(pipes, entrance)) == 2, entrance
        assert len(pipes) == 2 * counts["with_pipes"]

    def test_each_lies_along_the_ditch_on_its_bottom(self, transformer):
        """The road runs north; the pipe lies north-south, in the ditch."""
        _, stats, heights, pipes, _ = _pipes(transformer)
        bottom = stats["entrances"][0]["bottom_m"]
        for pipe in pipes:
            ax, az = _axis(pipe)
            assert abs(ax) < 1e-6 and abs(abs(az) - 1.0) < 1e-6
            assert abs(abs(pipe["x"] - X) - bottom) < 0.05
        # On the entrance's own side: left of a northbound road is west.
        for entrance in stats["entrances"]:
            for pipe in _at(pipes, entrance):
                assert np.sign(pipe["x"] - X) == -entrance["side"]

    @pytest.mark.parametrize("cross", [0.0, 0.04])
    def test_its_mouth_is_open_and_its_other_end_buried(self, transformer, cross):
        """On flat ground and across a slope, uphill and downhill."""
        _, _, heights, pipes, _ = _pipes(transformer, _terrain(cross=cross))
        assert len(pipes) > 8                                           # presence
        for pipe in pipes:
            a, b = _ends(pipe)
            top = pipe["y"] + ROAD_CULVERT_DIAMETER_M
            ground = heights.at(np.array([a[0], b[0]]), np.array([a[1], b[1]]))
            road = float(heights.at(X, (a[1] + b[1]) / 2.0))
            mouth, buried = ground.min(), ground.max()
            # One end stands in the open ditch: at least half the mouth is
            # above its bottom.
            assert mouth < road - 0.4
            assert mouth <= pipe["y"] + ROAD_CULVERT_DIAMETER_M / 2.0 + 1e-6
            # The other is under the fill, which covers the pipe there.
            assert buried >= top + ROAD_CULVERT_COVER_M - 1e-6

    @pytest.mark.parametrize("cross", [0.0, 0.04])
    def test_it_sits_into_the_ditch_bottom(self, transformer, cross, monkeypatch):
        """Its bottom is the ground at the mouth less ROAD_CULVERT_SINK_M, or
        lower where the fill would not cover its far end, but never more
        than half the mouth below the ditch bottom. On a shallow ditch (0.6 m,
        as v1.24.0 cut them, and as a hollow-less crest still may), where the
        cover rule is what sinks the pipe."""
        import services.road_bed as road_bed
        monkeypatch.setattr(road_bed, "ROAD_DITCH_DEPTH_M", 0.6)
        monkeypatch.setattr(road_bed, "ROAD_DITCH_DEPTH_RANGE_M", (0.5, 1.6))
        monkeypatch.setattr(road_bed, "ROAD_DITCH_WOBBLE_M", 0.0)
        _, _, heights, pipes, _ = _pipes(transformer, _terrain(cross=cross))
        assert pipes                                                    # presence
        sunk = 0
        for pipe in pipes:
            a, b = _ends(pipe)
            ground = heights.at(np.array([a[0], b[0]]), np.array([a[1], b[1]]))
            mouth, buried = float(ground.min()), float(ground.max())
            want = min(mouth - ROAD_CULVERT_SINK_M, buried - ROAD_CULVERT_DIAMETER_M - ROAD_CULVERT_COVER_M)
            want = max(want, mouth - ROAD_CULVERT_DIAMETER_M / 2.0)
            assert abs(pipe["y"] - want) < 1e-6
            assert mouth - pipe["y"] >= ROAD_CULVERT_SINK_M - 1e-6
            sunk += pipe["y"] < mouth - ROAD_CULVERT_SINK_M - 1e-6
        assert sunk > 0                    # the cover rule is what sank some

    def test_the_same_road_gets_the_same_pipes(self, transformer):
        assert _pipes(transformer)[3] == _pipes(transformer)[3]


class TestWhereNot:
    def test_no_pipe_where_no_ditch_is_cut(self, transformer):
        _, _, _, pipes, _ = _pipes(transformer)
        assert pipes                                                    # presence
        x, z = _grid()
        town = z > 0.0
        _, _, _, pipes, counts = _pipes(transformer, no_ditch_mask=town)
        assert pipes == []
        assert counts["no_ditch"] == counts["entrances"] > 0

    def test_no_pipe_where_the_ditch_stops_on_one_side(self, transformer):
        """An entrance with town beyond one end has nothing to drain."""
        _, stats, _, pipes, _ = _pipes(transformer)
        entrance = next(e for e in stats["entrances"] if 300 < e["z"] < 700)
        x, z = _grid()
        beyond = z > entrance["z"] + ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M + 0.5
        beyond &= z < entrance["z"] + 40.0
        assert len(_at(pipes, entrance)) == 2                            # presence
        _, _, _, pipes, _ = _pipes(transformer, no_ditch_mask=beyond)
        assert _at(pipes, entrance) == []

    def test_none_off_the_terrain(self, transformer):
        _, stats, heights, _, _ = _pipes(transformer)
        far = [dict(e, x=e["x"] + 5000.0) for e in stats["entrances"]]
        pipes, counts = place_culverts(far, heights)
        # Not on this map at all: neither a pipe nor an entrance to count.
        assert pipes == [] and counts["entrances"] == 0 and counts["off_terrain"] == 0

    def test_none_where_a_pipe_end_leaves_the_terrain(self, transformer):
        _, stats, heights, _, _ = _pipes(transformer)
        entrance = dict(stats["entrances"][0])
        ax, az = entrance["along"]
        # Walk along the road to the last point on the map, then put the
        # entrance 2 m inside it: its centre is on the terrain, one pipe not.
        x, z = entrance["x"], entrance["z"]
        while np.isfinite(heights.at(np.array([x + ax]), np.array([z + az]))).all():
            x, z = x + ax, z + az
        entrance.update(x=x - ax * 2.0, z=z - az * 2.0)
        pipes, counts = place_culverts([entrance], heights)
        assert pipes == [] and counts["entrances"] == 1 and counts["off_terrain"] == 1
        assert sum(counts.values()) == 2

    def test_a_road_without_ditches_gets_none(self, transformer):
        out, stats = _bed(_terrain(), transformer, _main(transformer, ditch=False))
        assert stats["entrances"] == []


class TestTheLayer:
    def _generator(self, transformer, entrances, elevation, road_data=None):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="CulvertTest",
            metadata={
                "heightmap": {"dimensions": "513x513", "grid_cell_size_m": CELL},
                "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            },
            road_data=road_data or {"roads": []},
            transformer=transformer,
            elevation_array=elevation,
            ditch_entrances=entrances,
        )
        gen._reset_naming_state()
        return gen

    def test_the_pipes_are_prefab_instances(self, transformer):
        out, stats = _bed(_terrain(), transformer, _main(transformer))
        gen = self._generator(transformer, stats["entrances"], out)
        lines = gen._generate_culverts()
        head = f'GenericEntity : "{{{ROAD_CULVERT_PREFAB_GUID}}}{ROAD_CULVERT_PREFAB}"'
        assert len(lines) == gen.culvert_count > 0
        assert all(line.startswith(head) and "\n angles 0 " in line for line in lines)
        assert gen.culvert_summary()["pipes"] == gen.culvert_count
        assert not gen.culverts_failed

    def test_the_roads_layer_carries_them(self, transformer, monkeypatch):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        class _Identity:
            def transform_points(self, points, elevation_array=None):
                return [{"x": p["x"] * 100, "y": 0.0, "z": p["y"] * 100} for p in points]

        road = {
            "osm_id": 1, "name": "Byvägen", "highway_type": "unclassified",
            "surface": "asphalt", "width_m": 5.0, "is_bridge": False, "is_tunnel": False,
            "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow",
            "spline_points": [{"x": 1.0, "y": 1.0, "z": 0}, {"x": 2.0, "y": 2.0, "z": 0}],
            "point_count": 2,
        }
        gen = self._generator(_Identity(), [], None, {"roads": [road]})
        monkeypatch.setattr(EnfusionProjectGenerator, "_generate_culverts", lambda self: ["// PIPES"])
        assert "// PIPES" in gen._generate_roads_layer()

    def test_a_failure_costs_the_pipes_only(self, transformer, monkeypatch):
        import services.culverts as culverts

        out, stats = _bed(_terrain(), transformer, _main(transformer))
        gen = self._generator(transformer, stats["entrances"], out)
        assert gen._generate_culverts()                                 # presence

        def boom(*_a, **_k):
            raise RuntimeError("boom")

        monkeypatch.setattr(culverts, "place_culverts", boom)
        assert gen._generate_culverts() == []
        assert gen.culverts_failed and gen.culvert_count == 0

    def test_no_entrances_no_pipes(self, transformer):
        out, _ = _bed(_terrain(), transformer, _main(transformer, ditch=False))
        gen = self._generator(transformer, [], out)
        assert gen._generate_culverts() == [] and not gen.culverts_failed

    def test_the_run_is_flagged_when_they_fail(self):
        from services.map_generator import note_culverts

        class Job:
            degradations: list = []

        job, metadata = Job(), {}
        job.degradations = []
        note_culverts(job, metadata, {"pipes": 4, "failed": False, "entrances": 2})
        assert metadata["culverts"]["pipes"] == 4 and job.degradations == []
        note_culverts(job, metadata, {"pipes": 0, "failed": True})
        assert any("culverts_unavailable" in str(d) for d in job.degradations)

    def test_no_ditch_no_entry(self):
        from services.map_generator import note_culverts

        metadata = {}
        note_culverts(None, metadata, {"pipes": 0, "failed": False, "entrances": 0})
        assert "culverts" not in metadata


class TestTheGuide:
    """SETUP_GUIDE.md says what was laid, and says nothing on a map without
    ditch entrances."""

    def _guide(self, tmp_path, culverts=None):
        from services.setup_guide_generator import SetupGuideGenerator

        metadata = {
            "heightmap": {"dimensions": "513x513", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            "degraded_run": [],
        }
        metadata["roads"] = {"total_segments": 3, "by_surface": {"gravel": 3}}
        if culverts is not None:
            metadata["culverts"] = culverts
        return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")

    def test_it_counts_the_pipes(self, tmp_path):
        guide = self._guide(tmp_path, {"entrances": 7, "with_pipes": 5, "pipes": 10, "failed": False})
        assert "10 concrete pipes (`ConcretePipe_01_Long`, in the roads layer) lie under 5 of the 7 entrances" in guide
        assert "{self._ditch_note()}" not in guide

    def test_it_counts_the_way_crossings(self, tmp_path):
        """#627: with the drawn entrances off, the guide says where the
        ditches are crossed instead."""
        guide = self._guide(tmp_path, {
            "entrances": 7, "way_crossings": 7, "with_pipes": 5, "pipes": 10, "failed": False,
        })
        assert "lie under 5 of the 7 places where a way crosses a ditch" in guide
        assert "crossed only where a mapped way" in guide
        assert "80-250 m" not in guide

    def test_it_says_when_they_failed(self, tmp_path):
        guide = self._guide(tmp_path, {"pipes": 0, "failed": True})
        assert "Laying pipes under the entrances failed on this run" in guide

    def test_nothing_without_entrances(self, tmp_path):
        guide = self._guide(tmp_path)
        assert "ditch on each side" not in guide and "concrete pipes" not in guide
        assert "{self._ditch_note()}" not in guide


class TestOnHandMadeGround:
    """``place_culverts`` alone, on ground drawn by hand: a road running
    north-east on level ground at 10 m, an entrance on its right, and the
    ditch beside it shaped per test."""

    FINE = 0.25
    ROAD = (200.0, 200.0)
    BOTTOM = 10.0                       # centre line to the ditch bottom
    ALONG = (math.sqrt(0.5), math.sqrt(0.5))

    def _entrance(self):
        return {"x": self.ROAD[0], "z": self.ROAD[1], "along": self.ALONG, "side": -1,
                "bottom_m": self.BOTTOM, "at_m": 0.0}

    def _ground(self, ditch_from, ditch_to, fill=10.0, bottom=9.3):
        """Level ground at 10 m; the fill of the entrance at ``fill``; the
        ditch at ``bottom`` from ``ditch_from`` to ``ditch_to`` metres along
        the road from the entrance, at both ends."""
        n = int(400 / self.FINE) + 1
        rows, cols = np.mgrid[0:n, 0:n].astype(float)
        x, z = cols * self.FINE, (n - 1 - rows) * self.FINE
        ax, az = self.ALONG
        rx, rz = x - self.ROAD[0], z - self.ROAD[1]
        along = rx * ax + rz * az
        across = -(rx * -az + rz * ax)              # metres to the right
        grid = np.full(x.shape, 10.0)
        in_ditch = np.abs(across - self.BOTTOM) < 1.5
        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        grid[in_ditch & (np.abs(along) < toe)] = fill
        grid[in_ditch & (np.abs(along) >= ditch_from) & (np.abs(along) < ditch_to)] = bottom
        return TerrainHeights(grid, self.FINE)

    def test_two_pipes_where_the_ditch_runs_on(self):
        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        pipes, counts = place_culverts([self._entrance()], self._ground(toe, 60.0))
        assert len(pipes) == 2 and counts["with_pipes"] == 1

    def test_none_where_the_ditch_stops_just_past_the_mouth(self):
        from config.roads import ROAD_CULVERT_MOUTH_OUT_M

        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        mouth = toe + ROAD_CULVERT_MOUTH_OUT_M
        assert place_culverts([self._entrance()], self._ground(toe, 60.0))[0]   # presence
        pipes, counts = place_culverts([self._entrance()], self._ground(toe, mouth + 0.75))
        assert pipes == [] and counts["no_ditch"] == 1

    def test_never_more_than_half_the_mouth_buried(self):
        """A fill hardly higher than the ditch cannot cover the pipe; it is
        sunk to half its mouth and no further."""
        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        pipes, _ = place_culverts([self._entrance()], self._ground(toe, 60.0, fill=9.65))
        assert len(pipes) == 2
        for pipe in pipes:
            assert abs(pipe["y"] - (9.3 - ROAD_CULVERT_DIAMETER_M / 2.0)) < 1e-9

    def test_none_that_would_stand_out_of_the_fill(self):
        """#627: sunk to half its mouth, a pipe under a fill 0.31 m over the
        ditch still stands out of it: no pipes rather than a proud one."""
        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        assert place_culverts([self._entrance()], self._ground(toe, 60.0, fill=9.65))[0]  # presence
        pipes, counts = place_culverts([self._entrance()], self._ground(toe, 60.0, fill=9.61))
        assert pipes == [] and counts["exposed"] == 1

    def test_none_without_a_fill(self):
        """#627: two pipes lying in a ditch with nothing over them."""
        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        assert place_culverts([self._entrance()], self._ground(toe, 60.0))[0]   # presence
        pipes, counts = place_culverts([self._entrance()], self._ground(toe, 60.0, fill=9.3))
        assert pipes == [] and counts["no_fill"] == 1

    def test_none_beside_a_road_on_a_bank(self):
        """#627 (the owner's shots 1 and 4): below the road is not a ditch.
        The road on a bank over flat land, the land beside it 0.7 m down and
        level out to the field: no outer bank, no pipes."""
        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        assert place_culverts([self._entrance()], self._ground(toe, 60.0))[0]   # presence
        n = int(400 / self.FINE) + 1
        rows, cols = np.mgrid[0:n, 0:n].astype(float)
        x, z = cols * self.FINE, (n - 1 - rows) * self.FINE
        ax, az = self.ALONG
        rx, rz = x - self.ROAD[0], z - self.ROAD[1]
        along = rx * ax + rz * az
        across = -(rx * -az + rz * ax)
        ground = np.full(x.shape, 10.0)
        ground[across > self.BOTTOM - 1.5] = 9.3
        ground[(np.abs(across - self.BOTTOM) < 1.5) & (np.abs(along) < toe)] = 10.0
        pipes, counts = place_culverts([self._entrance()], TerrainHeights(ground, self.FINE))
        assert pipes == [] and counts["no_bank"] == 1

    def test_the_box_centre_is_half_a_pipe_inside_the_mouth(self):
        from config.roads import ROAD_CULVERT_MOUTH_OUT_M

        toe = ROAD_DITCH_CROSSING_WIDTH_M / 2.0 + ROAD_DITCH_CROSSING_RAMP_M
        pipes, _ = place_culverts([self._entrance()], self._ground(toe, 60.0))
        ax, az = self.ALONG
        # Right of the road: the way along it turned clockwise.
        px, pz = self.ROAD[0] + az * self.BOTTOM, self.ROAD[1] - ax * self.BOTTOM
        reach = toe + ROAD_CULVERT_MOUTH_OUT_M - ROAD_CULVERT_LENGTH_M / 2.0
        want = sorted([(px + ax * reach, pz + az * reach), (px - ax * reach, pz - az * reach)])
        got = []
        for pipe in pipes:
            ex, ez = _axis(pipe)
            got.append((pipe["x"] + ex * ROAD_CULVERT_CENTRE_X_M, pipe["z"] + ez * ROAD_CULVERT_CENTRE_X_M))
        for (gx, gz), (wx, wz) in zip(sorted(got), want):
            assert abs(gx - wx) < 1e-9 and abs(gz - wz) < 1e-9

# ---------------------------------------------------------------------------
# #627: pipes where a mapped way crosses a road's ditch
# ---------------------------------------------------------------------------

def _way(transformer, points, highway="service", width=4.5, ditch=False):
    from tests.test_road_ditches import _road

    return _road(transformer, points, highway=highway, ditch=ditch, width=width)


def _way_pipes(transformer, *ways, cross=0.04):
    from tests.test_road_ditches import _bed as _ditch_bed

    out, stats = _ditch_bed(_terrain(cross=cross), transformer, _main(transformer), *ways)
    heights = TerrainHeights(out, CELL)
    pipes, counts = place_culverts(stats["entrances"], heights)
    return out, stats, heights, pipes, counts


class TestWayPipesBesideAStream:
    """#627 (owner, D4): a stream in a road's ditch line keeps its own pipe
    under the way over it; the ditch's pair is not laid beside it."""

    def test_no_pair_within_reach_of_a_stream_pipe(self, transformer):
        from config.roads import ROAD_CULVERT_STREAM_CLEAR_M

        drive = _way(transformer, [(X, 500), (X + 60, 500)])
        out, stats, _, pipes, _ = _way_pipes(transformer, drive)
        assert len(pipes) == 2                                           # presence
        gen = TestTheLayer()._generator(transformer, stats["entrances"], out)
        assert len(gen._generate_culverts()) == 2
        gen.stream_crossings = [{"x": pipes[0]["x"], "z": 500.0}]

        import services.culverts as culverts

        stream = [{"x": pipes[0]["x"], "y": pipes[0]["y"], "z": 500.0, "yaw": 0.0}]
        real = culverts.place_stream_culverts
        try:
            culverts.place_stream_culverts = lambda c, h: (
                (stream, {"crossings": 1, "crossings_with_pipes": 1, "stream_pipes": 1}) if c and "x" in c[0]
                else ([], {"crossings": 0, "crossings_with_pipes": 0, "stream_pipes": 0})
            )
            lines = gen._generate_culverts()
        finally:
            culverts.place_stream_culverts = real
        assert all(abs(p["z"] - 500.0) < ROAD_CULVERT_STREAM_CLEAR_M for p in pipes)
        assert len(lines) == 1 and "over a stream" in lines[0]
        assert gen.culvert_summary()["beside_stream_pipes"] == 2


class TestWayCrossings:
    """Since #627 the pipes lie where a way's bed fills the ditch, and
    nowhere else: no entrance is drawn at random."""

    def test_a_ditch_road_alone_gets_no_pipe(self, transformer):
        _, stats, _, pipes, counts = _way_pipes(transformer)
        assert stats["ditch_cells"] > 0                                  # presence: a ditch
        assert stats["entrances"] == [] and pipes == []

    @pytest.mark.parametrize("cross", [0.0, 0.04])
    def test_a_driveway_gets_a_pipe_each_side_of_its_bed(self, transformer, cross):
        """A driveway leaving to the east (the road's right): one record, two
        pipes in the east ditch, one north and one south of the driveway's
        bed, each lying along the ditch with its mouth open and its inner end
        under the fill."""
        from config.roads import ROAD_BED_MARGIN_M, ROAD_BED_SHOULDER_M

        drive = _way(transformer, [(X, 500), (X + 60, 500)])
        _, stats, heights, pipes, counts = _way_pipes(transformer, drive, cross=cross)
        assert [e["kind"] for e in stats["entrances"]] == ["way"]
        assert counts["way_crossings"] == counts["with_pipes"] == 1 and len(pipes) == 2
        half_bed = 4.5 / 2.0 + ROAD_BED_MARGIN_M
        north, south = sorted(pipes, key=lambda p: -p["z"])
        for pipe, sign in ((north, 1), (south, -1)):
            assert pipe["x"] > X                                         # east ditch
            ax, az = _axis(pipe)
            assert abs(ax) < 1e-6                                        # along the road
            a, b = _ends(pipe)
            inner, mouth = sorted((a, b), key=lambda e: abs(e[1] - 500.0))
            # Clear of the driveway's level bed, its mouth past the shoulder.
            assert abs(inner[1] - 500.0) >= half_bed - 1e-6
            assert abs(mouth[1] - 500.0) >= half_bed + ROAD_BED_SHOULDER_M - 1e-6
            top = pipe["y"] + ROAD_CULVERT_DIAMETER_M
            g_inner, g_mouth = heights.at(np.array([inner[0], mouth[0]]), np.array([inner[1], mouth[1]]))
            assert g_inner >= top - 1e-6                                 # covered
            assert g_mouth <= pipe["y"] + ROAD_CULVERT_DIAMETER_M / 2.0 + 1e-6   # open

    def test_a_way_crossing_the_road_fills_both_ditches(self, transformer):
        track = _way(transformer, [(X - 60, 400), (X + 60, 400)], highway="track")
        _, stats, _, pipes, counts = _way_pipes(transformer, track)
        assert sorted(e["side"] for e in stats["entrances"]) == [-1, 1]
        assert counts["with_pipes"] == 2 and len(pipes) == 4
        assert {np.sign(p["x"] - X) for p in pipes} == {-1.0, 1.0}

    def test_a_slanted_way_has_its_mouths_further_out(self, transformer):
        straight = _way_pipes(transformer, _way(transformer, [(X, 600), (X + 60, 600)]))[1]
        slanted = _way_pipes(transformer, _way(transformer, [(X, 600), (X + 60, 650)]))[1]
        a, b = straight["entrances"][0]["mouth_m"], slanted["entrances"][0]["mouth_m"]
        assert b > a * 1.2

    @pytest.mark.parametrize("points", [
        [(X + 7, 200), (X + 7, 800)],         # beside it, in its ditch line
        [(X + 4, 300), (X + 30, 400)],        # drifting across the ditch at 15 degrees
    ])
    def test_a_way_along_the_road_is_no_crossing(self, transformer, points):
        """A cycleway along the road (#627, pipes 830/831) crosses no ditch."""
        assert _way_pipes(transformer, _way(transformer, [(X, 300), (X + 60, 300)]))[3]  # presence
        along = _way(transformer, points, highway="cycleway", width=3.0)
        _, stats, _, pipes, _ = _way_pipes(transformer, along)
        assert stats["entrances"] == [] and pipes == []

    def test_no_pipe_in_the_bed_of_another_way(self, transformer):
        """A driveway with a cycleway running beside the road just past the
        ditch: the pipes would lie across the cycleway (#627, pipes
        1422/1423)."""
        drive = _way(transformer, [(X, 500), (X + 60, 500)])
        alone = _way_pipes(transformer, drive)
        assert alone[4]["with_pipes"] == 1                               # presence
        beside = _way(transformer, [(X + 12, 460), (X + 12, 540)], highway="cycleway", width=3.0)
        _, stats, _, pipes, counts = _way_pipes(transformer, drive, beside)
        record = next(e for e in stats["entrances"] if abs(e["z"] - 500.0) < 3.0)
        assert record["in_bed"] and counts["in_bed"] >= 1
        assert not [p for p in pipes if abs(p["z"] - 500.0) < 12.0]

    def test_none_where_no_ditch_is_cut(self, transformer):
        """Town beside the road: the driveway's record stays, without pipes."""
        drive = _way(transformer, [(X, 500), (X + 60, 500)])
        assert _way_pipes(transformer, drive)[3]                         # presence
        from tests.test_road_ditches import _bed as _ditch_bed

        x, z = _grid()
        out, stats = _ditch_bed(_terrain(), transformer, _main(transformer), drive, no_ditch_mask=z > 0.0)
        pipes, counts = place_culverts(stats["entrances"], TerrainHeights(out, CELL))
        assert pipes == [] and counts["way_crossings"] == 1 and counts["no_ditch"] + counts["no_bank"] == 1

    def test_the_same_ways_get_the_same_pipes(self, transformer):
        drive = _way(transformer, [(X, 500), (X + 60, 500)])
        assert _way_pipes(transformer, drive)[3] == _way_pipes(transformer, drive)[3]
