"""#569: water in streams, rivers and canals.

The heightmap step carves every flowing line and hands out its water levels
(``_river_profiles``); ``services.river_water`` turns them into the stretches
that hold water; the project generator writes each as a spline at the water
surface with an ``R_RiverMedium_01`` RiverEntity child.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.lakes import LAKE_SURFACE_BELOW_LEVEL_M, lake_ring_buffer_m  # noqa: E402
from config.rivers import (  # noqa: E402
    RIVER_GAP_FILL_M,
    RIVER_GENERATOR_PATH,
    RIVER_MIN_STRETCH_M,
    RIVER_PREFAB_GUIDS,
    STREAM_END_WIDTH_M,
    STREAM_MAX_HALF_WIDTH_M,
    STREAM_SOURCE_TAPER_M,
)
from services.heightmap_generator import (  # noqa: E402
    _flowing_lines,
    carve_flowing_water,
)
from services.river_water import (  # noqa: E402
    RiverStretch,
    plan_river_water,
    simplify_indices,
    simplify_stretch,
    stretch_polygons_projected,
)
from services.utils.terrain_surface import sample_surface_local  # noqa: E402

CELL = 2.0
H, W = 121, 161                      # not square: rows and columns differ
SIZE = ((W - 1) * CELL, (H - 1) * CELL)   # terrain metres, x by z
BBOX = (0.0, 0.0, SIZE[0], SIZE[1])
STREAM_X = 161.4                     # off the cell grid on purpose (#684: 0.7 cell past a vertex, not on a tie)


def _slope() -> np.ndarray:
    """Ground falling 0.05 m/m to the south, with a gentle side slope."""
    rows = np.arange(H)[:, None]
    cols = np.arange(W)[None, :]
    north_m = (H - 1 - rows) * CELL
    return 20.0 + 0.05 * north_m + 0.002 * cols * CELL


def _line(water_type, coords, **props):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": {"water_type": water_type, **props},
    }


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# Drawn uphill (south to north), so the carve must turn it round.
STREAM_UP = _line("stream", [[STREAM_X, 12.0], [STREAM_X, 228.0]])


def _inner(stretch, margin_m=STREAM_SOURCE_TAPER_M + 1.0):
    """The points of ``stretch`` more than ``margin_m`` along it from both
    its ends: past the tapered ends of a stream (#620)."""
    pts = np.array(stretch.points)
    along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 2])))))
    return pts[(along > margin_m) & (along < along[-1] - margin_m)]


def _carve(features, terrain=None):
    terrain = _slope() if terrain is None else terrain
    profiles: list = []
    carved, _ = carve_flowing_water(terrain, features, BBOX, CELL, profiles_out=profiles)
    return carved, profiles


class TestProfiles:
    def test_carve_hands_out_one_profile_per_line_downstream(self):
        _, profiles = _carve(_fc(STREAM_UP))
        assert len(profiles) == 1
        prof = profiles[0]
        assert prof["water_type"] == "stream"
        assert len(prof["px"]) == len(prof["level"]) > 10
        # Downstream: the stream was drawn uphill and the levels still fall
        # along the samples, which now run north to south (row grows).
        assert np.all(np.diff(prof["level"]) <= 1e-9)
        assert prof["px"][-1, 1] > prof["px"][0, 1]

    def test_profiles_do_not_change_the_carve(self):
        terrain = _slope()
        a, _ = carve_flowing_water(terrain, _fc(STREAM_UP), BBOX, CELL)
        b, _ = carve_flowing_water(terrain, _fc(STREAM_UP), BBOX, CELL, profiles_out=[])
        assert np.array_equal(a, b)

    def test_intermittent_and_names_do_not_change_the_merge(self):
        # One stream as two ways, one of them intermittent and named: still
        # merged into one line, and carved exactly as before (#304).
        north = _line("stream", [[STREAM_X, 228.0], [STREAM_X, 120.0]],
                      intermittent="yes", name="Lillbacken")
        south = _line("stream", [[STREAM_X, 120.0], [STREAM_X, 12.0]])
        plain = _fc(
            _line("stream", [[STREAM_X, 228.0], [STREAM_X, 120.0]]),
            _line("stream", [[STREAM_X, 120.0], [STREAM_X, 12.0]]),
        )
        assert len(_flowing_lines(_fc(north, south))) == 1
        tagged, profiles = _carve(_fc(north, south))
        untagged, _ = _carve(plain)
        assert np.array_equal(tagged, untagged)
        flags = profiles[0]["intermittent"]
        assert flags.any() and not flags.all()
        # The intermittent way is the northern, upstream one.
        assert flags[0] and not flags[-1]
        assert profiles[0]["name"] == "Lillbacken"


class TestPlan:
    def test_no_profiles_is_no_plan(self):
        stretches, stats = plan_river_water(None, _slope(), SIZE)
        assert stretches is None
        assert stats["stretches"] == 0

    def test_a_carved_stream_holds_water(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        stretches, stats = plan_river_water(profiles, carved, SIZE)
        assert stats["lines_wet"] == 1
        assert stretches and stats["wet_km"] > 0.18
        assert stats["dry_km"]["spill"] == 0.0

    def test_water_lies_in_the_carved_channel(self):
        # Registration: each written point is the lowest ground across the
        # channel, and the water stands over the bed and under the banks.
        carved, profiles = _carve(_fc(STREAM_UP))
        stretches, _ = plan_river_water(profiles, carved, SIZE)
        pts = np.concatenate([_inner(st) for st in stretches])
        assert len(pts) > 10
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        centre = sample_surface_local(carved, x, z, SIZE)
        for dx in (-CELL, CELL):
            beside = sample_surface_local(carved, x + dx, z, SIZE)
            # 2 cm: the side slope where the channel ends at the line's
            # first sample.
            assert np.all(centre <= beside + 0.02)
        assert np.all(y > centre)
        bank = np.minimum(
            sample_surface_local(carved, x - 4 * CELL, z, SIZE),
            sample_surface_local(carved, x + 4 * CELL, z, SIZE),
        )
        assert np.all(y < bank)
        assert np.abs(x - STREAM_X).max() <= CELL

    def test_the_water_falls_downstream(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        stretches, _ = plan_river_water(profiles, carved, SIZE)
        for st in stretches:
            ys = [p[1] for p in st.points]
            assert all(b <= a + 1e-9 for a, b in zip(ys, ys[1:]))

    def test_a_culvert_breaks_the_water(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        crossing = {"x": STREAM_X, "z": 120.0, "road_half_m": 3.0}
        stretches, stats = plan_river_water(
            profiles, carved, SIZE, stream_crossings=[crossing],
        )
        assert len(stretches) == 2
        assert stats["dry_km"]["crossing"] > 0
        for st in stretches:
            for x, _y, z in st.points:
                assert np.hypot(x - crossing["x"], z - crossing["z"]) > 3.0

    def test_no_water_in_or_next_to_a_lake(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        lake = np.full(carved.shape, np.nan)
        lake[: H // 3, :] = 5.0           # the northern third is a lake
        stretches, stats = plan_river_water(profiles, carved, SIZE, lake_level=lake)
        lake_south_z = (H - 1 - (H // 3 - 1)) * CELL
        assert stats["dry_km"]["standing_water"] > 0
        for st in stretches:
            for _x, _y, z in st.points:
                assert z < lake_south_z - lake_ring_buffer_m(CELL) + CELL

    def test_a_flat_river_area_takes_the_water(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        area = np.full(carved.shape, np.nan)
        area[:, : W // 2 + 10] = 8.0
        stretches, stats = plan_river_water(
            profiles, carved, SIZE, river_area_level=area,
        )
        assert not stretches
        assert stats["dry_km"]["standing_water"] > 0.18

    def test_water_standing_above_its_banks_is_dry(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        # The ground beside the southern half sinks a metre below the water
        # after the carve (a wetland levelled, a shore blend).
        sunk = carved.copy()
        rows = slice(H // 2, H)
        col = int(round(STREAM_X / CELL))
        for c in list(range(col - 8, col - 1)) + list(range(col + 2, col + 9)):
            sunk[rows, c] = carved[rows, col] - 1.0
        stretches, stats = plan_river_water(profiles, sunk, SIZE)
        assert stats["dry_km"]["spill"] > 0.05
        assert stretches
        for st in stretches:
            assert max(p[2] for p in st.points) > 0
            assert min(p[2] for p in st.points) > (H - 1 - H // 2) * CELL - 4 * CELL

    def test_ditches_and_intermittent_streams_stay_dry(self):
        ditch = _line("ditch", [[STREAM_X, 12.0], [STREAM_X, 228.0]])
        intermittent = _line("stream", [[60.0, 12.0], [60.0, 228.0]], intermittent="yes")
        carved, profiles = _carve(_fc(ditch, intermittent))
        stretches, stats = plan_river_water(profiles, carved, SIZE)
        assert stretches == []
        assert stats["lines_dry_type"] == 1
        assert stats["lines_intermittent"] == 1

    def test_puddles_are_not_written(self):
        short = _line("stream", [[STREAM_X, 120.0], [STREAM_X, 120.0 + RIVER_MIN_STRETCH_M / 2]])
        carved, profiles = _carve(_fc(short))
        stretches, stats = plan_river_water(profiles, carved, SIZE)
        assert stretches == []
        assert stats["short_stretches_dropped"] == 1


class TestTheWaterIsCutItsChannel:
    """#628: along a level tread above a drop the written water fell in a
    straight line to the foot of the drop while the bed stayed level, so it
    ran out before the lip and started again below it."""

    @staticmethod
    def _tread():
        rows = np.arange(H)[:, None]
        north_m = (H - 1 - rows) * CELL
        ground = 20.0 + np.where(north_m >= 100.0, 0.6, 0.0) + np.zeros((H, W))
        return ground

    def test_one_stretch_over_a_tread_and_its_drop(self):
        stream = _line("stream", [[STREAM_X, 20.0], [STREAM_X, 200.0]])
        carved, profiles = _carve(_fc(stream), self._tread())
        level = profiles[0]["level"]
        assert np.ptp(level) == pytest.approx(0.6, abs=0.01)   # presence: a step
        stretches, stats = plan_river_water(profiles, carved, SIZE)
        assert len(stretches) == 1
        assert stats["dry_km"]["shallow"] == 0.0 and stats["dry_km"]["spill"] == 0.0
        pts = _inner(stretches[0])
        assert pts[:, 2].min() < 90.0 and pts[:, 2].max() > 110.0   # both sides of the lip
        ground = sample_surface_local(carved, pts[:, 0], pts[:, 2], SIZE)
        assert (pts[:, 1] - ground).min() >= 0.25
        # Never above the level the banks were cut to.
        assert pts[:, 1].max() <= level.max() + 1e-9

    def test_a_profile_without_a_surface_is_eased_as_before(self):
        stream = _line("stream", [[STREAM_X, 20.0], [STREAM_X, 200.0]])
        carved, profiles = _carve(_fc(stream), self._tread())
        bare = [{k: v for k, v in profiles[0].items() if k != "surface_level"}]
        a, _ = plan_river_water(profiles, carved, SIZE)
        b, _ = plan_river_water(bare, carved, SIZE)
        assert np.allclose(np.array(a[0].points), np.array(b[0].points))


class TestWaterDoesNotClimbABarrier:
    """#628: a barrier in the ground higher than the carve's cap (an old
    mill dam no data knows) lifts the level; the water was written over it,
    2.4 m up and down again on Bergsån."""

    @staticmethod
    def _plan():
        terrain = _slope()
        rows = np.arange(H)[:, None]
        north_m = (H - 1 - rows) * CELL
        terrain = terrain + np.where(np.abs(north_m - 120.0) <= 6.0, 6.0, 0.0)
        carved, profiles = _carve(_fc(STREAM_UP), terrain)
        return profiles, plan_river_water(profiles, carved, SIZE)

    def test_the_fixture_lifts_the_level(self):
        profiles, _ = self._plan()
        assert np.diff(profiles[0]["level"]).max() > 1.0

    def test_dry_over_the_barrier_and_wet_on_both_sides(self):
        _, (stretches, stats) = self._plan()
        assert stats["dry_km"]["barrier"] > 0.005
        assert len(stretches) == 2
        for st in stretches:
            y = _inner(st, 6.0)[:, 1]
            # Written mouth-agnostic here: downstream order, so it only falls
            # (between its tapered ends, #620).
            assert len(y) > 5 and np.all(np.diff(y) <= 1e-6)
        zs = sorted((min(p[2] for p in st.points), max(p[2] for p in st.points)) for st in stretches)
        assert zs[0][1] <= 115.0 and zs[1][0] >= 125.0

    def test_the_place_is_listed(self):
        _, (_, stats) = self._plan()
        assert len(stats["barriers"]) == 1
        b = stats["barriers"][0]
        assert b["x"] == pytest.approx(STREAM_X, abs=2.0)
        assert b["z"] == pytest.approx(120.0, abs=10.0)
        assert b["rise_m"] > 1.0

    def test_a_stream_without_one_lists_nothing(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        _, stats = plan_river_water(profiles, carved, SIZE)
        assert stats["barriers"] == [] and stats["dry_km"]["barrier"] == 0.0


class TestSimplify:
    def test_points_are_spaced_and_ends_kept(self):
        z = np.linspace(0.0, 200.0, 401)
        xyz = np.column_stack((np.full_like(z, 10.0), 50.0 - 0.01 * z, z))
        pts = simplify_stretch(xyz)
        assert pts[0] == tuple(xyz[0]) and pts[-1] == tuple(xyz[-1])
        gaps = np.diff([p[2] for p in pts])
        assert gaps.max() <= 12.0 + 0.5 + 1e-9
        assert len(pts) < len(xyz) / 5

    def test_a_step_in_the_water_is_kept(self):
        z = np.linspace(0.0, 40.0, 81)
        y = np.where(z < 20.0, 10.0, 9.0)
        xyz = np.column_stack((np.zeros_like(z), y, z))
        pts = simplify_stretch(xyz)
        ys = sorted({round(p[1], 3) for p in pts})
        assert ys == [9.0, 10.0]


class TestBedPolygons:
    def test_the_bed_is_the_water_plus_margin_in_projected_metres(self):
        st = RiverStretch("stream", "", 3.0, [(0.0, 1.0, 0.0), (0.0, 1.0, 100.0)])
        fc = stretch_polygons_projected([st], (1000.0, 2000.0))
        from shapely.geometry import shape
        poly = shape(fc["features"][0]["geometry"])
        minx, miny, maxx, maxy = poly.bounds
        assert (minx, maxx) == pytest.approx((998.0, 1002.0))
        assert (miny, maxy) == pytest.approx((2000.0, 2100.0))


# ---------------------------------------------------------------------------
# The water layer
# ---------------------------------------------------------------------------

from tests.test_enfusion_vegetation_water_layers import (  # noqa: E402
    _IdentityTransformer,
    _metadata_for_4km_terrain,
    _polygon_feature,
)


def _gen(water_features=None, **kwargs):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata=_metadata_for_4km_terrain(),
        transformer=_IdentityTransformer(),
        elevation_array=None,
        water_features=water_features,
        **kwargs,
    )
    gen._reset_naming_state()
    return gen


WATER = _fc(
    _line("stream", [[1.0, 1.0], [1.0, 2.0]]),
    _line("ditch", [[2.0, 1.0], [2.0, 2.0]]),
    _line("stream", [[3.0, 1.0], [3.0, 2.0]], intermittent="yes"),
)

STRETCHES = [
    RiverStretch("stream", "Lillbacken", 3.0,
                 [(1000.0, 30.0, 2000.0), (1000.0, 29.5, 1500.0), (1000.0, 29.0, 1000.0)]),
    RiverStretch("river", "", 15.0, [(500.0, 12.0, 500.0), (600.0, 11.9, 500.0)]),
]


class TestWaterLayer:
    def test_wet_stretches_carry_a_river_generator(self):
        gen = _gen(WATER, river_stretches=STRETCHES, river_plan_stats={"wet_km": 1.1})
        out = gen._generate_water_layer()
        guid = RIVER_PREFAB_GUIDS[RIVER_GENERATOR_PATH]
        assert out.count(f'RiverEntity : "{{{guid}}}{RIVER_GENERATOR_PATH}"') == 2
        assert "Width 3\n" in out and "Width 15\n" in out
        assert out.count("SplineOffsetUp 0\n") == 2
        guids = re.findall(r'GUID "([0-9A-F]{16})"', out)
        assert len(guids) == 2 and len(set(guids)) == 2
        # Written at the water surface, mouth first (#599): the spline's
        # origin is the stretch's last point, its other points relative to it.
        assert "coords 1000.000 29.000 1000.000" in out
        assert "Position 0.000 1.000 1000.000" in out
        assert gen.rivers_block()["with_water"] == 2
        assert gen.generator_children["RiverEntity"] == 2

    def test_the_guids_are_stable(self):
        a = _gen(WATER, river_stretches=STRETCHES)._generate_water_layer()
        b = _gen(WATER, river_stretches=STRETCHES)._generate_water_layer()
        assert re.findall(r'GUID "(\w+)"', a) == re.findall(r'GUID "(\w+)"', b)

    def test_only_dry_lines_stay_bare_splines(self):
        out = _gen(WATER, river_stretches=STRETCHES)._generate_water_layer()
        bare = re.findall(r"SplineShapeEntity (River_\w+) \{ // ([^\n]*)", out)
        kinds = sorted(c.split()[0] for _n, c in bare if "| water |" not in c)
        assert kinds == ["ditch", "stream"]          # the intermittent one

    def test_without_a_plan_every_line_is_a_bare_spline(self):
        out = _gen(WATER)._generate_water_layer()
        assert "RiverEntity :" not in out
        assert out.count("SplineShapeEntity River_") == 3
        assert _gen(WATER).rivers_block()["planned"] is False


def _river_splines(layer):
    """(coords, [(x, y, z) relative], [FixedWidth]) of every spline with a
    RiverEntity child, in the order the layer writes its points."""
    out = []
    for m in re.finditer(r"SplineShapeEntity \S+ \{[^\n]*\n(.*?)\n\}", layer, re.S):
        body = m.group(1)
        if "RiverEntity :" not in body:
            continue
        c = tuple(map(float, re.search(r"coords (\S+) (\S+) (\S+)", body).groups()))
        pts = [tuple(map(float, p)) for p in re.findall(r"Position (\S+) (\S+) (\S+)", body)]
        widths = [float(w) for w in re.findall(r"FixedWidth (\S+)", body)]
        out.append((c, pts, widths))
    return out


class TestFlowDirection:
    """#599: a RiverEntity's water flows from the spline's last point to its
    first (Workbench-saved GRAD Zuhak and GITFur set ReverseFlow 1 on every
    spline drawn source first, and leave the default on those drawn mouth
    first). The stretches run downstream, so the layer writes them mouth
    first: the water flows from the source to the mouth."""

    STRETCH = RiverStretch(
        "river", "Bergsan", 20.0,
        [(0.0, 40.0, 0.0), (0.0, 38.0, 50.0), (0.0, 35.0, 100.0), (0.0, 34.0, 150.0)],
        widths=[10.0, 20.0, 30.0, 40.0],
    )

    def test_the_spline_starts_at_the_mouth(self):
        layer = _gen(river_stretches=[self.STRETCH])._generate_water_layer()
        splines = _river_splines(layer)
        assert len(splines) == 1
        coords, pts, widths = splines[0]
        # The origin is the stretch's lowest end, the mouth.
        assert coords == (0.0, 34.0, 150.0)
        assert pts[0] == (0.0, 0.0, 0.0)
        # Every later point is no lower: the spline climbs to the source.
        ys = [coords[1] + p[1] for p in pts]
        assert ys == sorted(ys) and ys[-1] == 40.0
        assert coords[2] + pts[-1][2] == 0.0
        # The widths follow their points.
        assert widths == [40.0, 30.0, 20.0, 10.0]
        # No ReverseFlow: the default already runs last point to first.
        assert "ReverseFlow" not in layer

    def test_the_stretch_itself_stays_in_downstream_order(self):
        _gen(river_stretches=[self.STRETCH])._generate_water_layer()
        assert self.STRETCH.points[0] == (0.0, 40.0, 0.0)
        assert self.STRETCH.widths[0] == 10.0


def _area_level(value_box, shape=(2049, 2049)):
    level = np.full(shape, np.nan)
    (r0, r1, c0, c1, v) = value_box
    level[r0:r1, c0:c1] = v
    return level


# A river area 1000 m square, x 1000..2000, z 1000..2000: rows 1024..1536.
AREA_RING = [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0], [1.0, 1.0]]
AREA = _fc(_polygon_feature([AREA_RING], water_type="river"))


class TestRiverAreas:
    def test_a_flat_river_area_gets_a_lake_generator_below_its_level(self):
        level = _area_level((1024, 1537, 500, 1001, 7.25))
        gen = _gen(AREA, river_area_level=level)
        out = gen._generate_water_layer()
        assert out.count("LakeGeneratorEntity") == 1
        # #633: the ring is the area's own outline plus a cell and a metre
        # (the cells the carve cut), not the lakes' five.
        # #903: the water lies LAKE_SURFACE_BELOW_LEVEL_M under the level.
        assert "coords %.3f %.3f %.3f" % (
            1000.0 - 1.0 - gen.cell_size, 7.25 - LAKE_SURFACE_BELOW_LEVEL_M,
            2000.0 + 1.0 + gen.cell_size,
        ) in out
        block = gen.rivers_block()
        assert block["areas_with_generator"] == 1
        # Counted apart from the lakes.
        assert gen.lakes_block()["with_generator"] == 0

    def test_a_sloping_river_area_is_not_written(self):
        gen = _gen(AREA, river_area_level=np.full((2049, 2049), np.nan))
        out = gen._generate_water_layer()
        assert "LakeGeneratorEntity" not in out
        assert "SplineShapeEntity" not in out
        assert gen.rivers_block()["areas_without_level"] == 1

    @staticmethod
    def _ground(level_m, low_share):
        """Ground 0.2 m over the level everywhere, but ``low_share`` of the
        raster's width lies 0.5 m under it, in a band from north to south."""
        ground = np.full((2049, 2049), level_m + 0.2)
        cols = slice(600, 600 + int(1000 * low_share))
        ground[:, cols] = level_m - 0.5
        return ground

    def test_water_its_shore_does_not_hold_gets_no_generator(self):
        # #633: the ground along the ring lies half a metre under the level
        # along about 40 % of it.
        level = _area_level((1024, 1537, 500, 1001, 7.25))
        gen = _gen(AREA, river_area_level=level)
        gen.elevation_array = self._ground(7.25, 0.42)
        out = gen._generate_water_layer()
        assert "LakeGeneratorEntity" not in out
        block = gen.rivers_block()
        assert block["areas_not_contained"] == 1 and block["areas_with_generator"] == 0

    def test_an_inlet_through_the_ring_does_not_drop_the_generator(self):
        level = _area_level((1024, 1537, 500, 1001, 7.25))
        gen = _gen(AREA, river_area_level=level)
        gen.elevation_array = self._ground(7.25, 0.12)
        out = gen._generate_water_layer()
        assert out.count("LakeGeneratorEntity") == 1
        assert gen.rivers_block()["areas_not_contained"] == 0

    def test_a_lake_next_door_does_not_lend_its_level(self):
        # Only a sliver along the ring's edge has a level: under the floor.
        level = _area_level((1024, 1537, 498, 503, 7.25))
        gen = _gen(AREA, river_area_level=level)
        assert "LakeGeneratorEntity" not in gen._generate_water_layer()


class TestManifest:
    def test_rivers_block_is_in_the_manifest(self):
        from services.import_manifest import _rivers

        assert _rivers(None) == {"detected": False}
        block = _gen(WATER, river_stretches=STRETCHES).rivers_block()
        assert _rivers({**block, "with_water": 2})["detected"] is True


class TestSlopingRiverAreas:
    """Step 2: a wide river drawn as an area down a slope. Its floor is
    carved across the whole area, so the water spans it: a width per point
    from bank to bank, centred between them."""

    HALF = 30.0
    AREA = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[
            [STREAM_X - 30, 0.0], [STREAM_X + 30, 0.0], [STREAM_X + 30, SIZE[1]],
            [STREAM_X - 30, SIZE[1]], [STREAM_X - 30, 0.0],
        ]]},
        "properties": {"water_type": "river"},
    }

    @classmethod
    def _plan(cls, line_x=STREAM_X, area=None):
        from services.heightmap_generator import _rasterize_flowing_area_mask

        area = area or cls.AREA
        line = _line("river", [[line_x, 12.0], [line_x, 228.0]])
        profiles: list = []
        flat = np.full((H, W), np.nan)
        carved, stats = carve_flowing_water(
            _slope(), _fc(line, area), BBOX, CELL,
            profiles_out=profiles, flat_area_level_out=flat,
        )
        assert stats["areas"] == 1 and stats["areas_flat"] == 0    # presence
        sloping = _rasterize_flowing_area_mask(_fc(area), W, H, BBOX)
        stretches, plan = plan_river_water(
            profiles, carved, SIZE, river_area_level=flat, sloping_area_mask=sloping,
        )
        return carved, stretches, plan

    def test_the_water_spans_the_area(self):
        carved, stretches, plan = self._plan()
        assert stretches and plan["dry_km"]["spill"] == 0.0
        assert sum(s.length_m for s in stretches) > 150.0
        for st in stretches:
            assert st.widths is not None and len(st.widths) == len(st.points)
            # 60 m area: the water reaches its shore (and the carved bank
            # just past it), never far past.
            assert 2 * self.HALF - 2 <= np.median(st.widths) <= 2 * self.HALF + 10
        assert plan["area_km"] > 0.15 and plan["area_max_width_m"] <= 100.0

    # The area starts 60 m down the line: the line enters it from a channel.
    LOWER = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[
            [STREAM_X - 30, 0.0], [STREAM_X + 30, 0.0], [STREAM_X + 30, 180.0],
            [STREAM_X - 30, 180.0], [STREAM_X - 30, 0.0],
        ]]},
        "properties": {"water_type": "river"},
    }

    @pytest.mark.parametrize("line_x, lower", [
        (STREAM_X, False), (STREAM_X - 18.0, False), (STREAM_X - 18.0, True),
    ])
    def test_the_water_does_not_float_past_its_banks(self, line_x, lower):
        """No water hangs over land: walking out from each written point to
        the water's edge, once the ground has risen to the water surface (the
        bank, under which the edge is tucked) it never drops below it again.
        For a line down the middle, one off to a side, and one entering the
        area off to a side (where the centre is still easing over)."""
        from services.utils.terrain_surface import sample_surface

        carved, stretches, _ = self._plan(line_x, self.LOWER if lower else None)
        assert stretches
        hh = H - 1
        checked = 0
        for st in stretches:
            p = np.array(st.points)
            wd = np.asarray(st.widths)
            across = wd > 15.0 + 1.0            # the points across the area
            t = np.gradient(p[:, [0, 2]], axis=0)
            t /= np.hypot(t[:, 0], t[:, 1])[:, None]
            nvec = np.column_stack((-t[:, 1], t[:, 0]))
            for sign in (1.0, -1.0):
                banked = np.zeros(len(p), dtype=bool)
                floats = np.zeros(len(p), dtype=bool)
                for d in np.arange(0.5, wd.max() / 2.0 + 0.01, 0.5):
                    inside = d <= wd / 2.0
                    ex = p[:, 0] + sign * nvec[:, 0] * d
                    ez = p[:, 2] + sign * nvec[:, 1] * d
                    ground = sample_surface(carved, ex / CELL, hh - ez / CELL)
                    floats |= inside & banked & (ground < p[:, 1] - 0.05)
                    banked |= inside & (ground >= p[:, 1])
                assert not floats[across].any()
                checked += int(across.sum())
            mid = sample_surface(carved, p[:, 0] / CELL, hh - p[:, 2] / CELL)
            assert (mid < p[:, 1]).all()
        assert checked > 20

    def test_the_water_reaches_both_banks_where_it_is_centred(self):
        """Down the middle of the area, the water's edge is tucked under the
        bank on both sides: no dry strip of floor along the shore."""
        from services.utils.terrain_surface import sample_surface

        carved, stretches, _ = self._plan()
        p = np.array(stretches[0].points)
        wd = np.asarray(stretches[0].widths)
        mid = slice(len(p) // 4, 3 * len(p) // 4)
        for sign in (1.0, -1.0):
            ex = p[mid, 0] + sign * wd[mid] / 2.0
            ground = sample_surface(carved, ex / CELL, (H - 1) - p[mid, 2] / CELL)
            assert (ground >= p[mid, 1] - 0.05).all()

    def test_an_off_centre_line_is_moved_to_the_middle(self):
        """OSM's centre line is rarely in the middle of the area: the water
        is centred between the banks, eased in at the ends."""
        _, stretches, _ = self._plan(line_x=STREAM_X - 18.0)
        xs = np.concatenate([np.array(st.points)[:, 0] for st in stretches])
        mid = xs[len(xs) // 4: 3 * len(xs) // 4]
        assert np.all(np.abs(mid - STREAM_X) < 3.0)

    def test_no_sideways_jump_where_the_line_enters_the_area(self):
        _, stretches, _ = self._plan(STREAM_X - 18.0, self.LOWER)
        pts = np.concatenate([np.array(st.points) for st in stretches])
        assert np.abs(pts[:, 0] - STREAM_X).min() < 3.0      # it does get centred
        dx = np.abs(np.diff(pts[:, 0]))
        dz = np.abs(np.diff(pts[:, 2]))
        assert (dx / np.maximum(dz, 1e-6) < 0.8).all()        # no sideways jump

    def test_a_bank_too_low_to_hold_the_water_is_dry(self):
        """Ground outside the area below the water (a floodplain the carve
        never cut): no bank on that side, so no water, rather than a sheet
        hanging over the land."""
        from services.heightmap_generator import _rasterize_flowing_area_mask

        area = self.AREA
        line = _line("river", [[STREAM_X, 12.0], [STREAM_X, 228.0]])
        profiles: list = []
        flat = np.full((H, W), np.nan)
        ground = _slope()
        carved, _ = carve_flowing_water(
            ground, _fc(line, area), BBOX, CELL,
            profiles_out=profiles, flat_area_level_out=flat,
        )
        cols = np.arange(W) * CELL
        carved = carved.copy()
        carved[:, cols > STREAM_X + self.HALF + 2] -= 5.0      # the east bank falls away
        sloping = _rasterize_flowing_area_mask(_fc(area), W, H, BBOX)
        stretches, plan = plan_river_water(
            profiles, carved, SIZE, river_area_level=flat, sloping_area_mask=sloping,
        )
        assert stretches == []
        assert plan["dry_km"]["unbanked"] > 0.15

    def test_a_tributary_is_not_spread_across_the_main_river(self):
        """A stream that ends at the main line inside the area: the area's
        water is the main line's; the stream's part inside is dry
        (joins_river), not a second sheet as wide as the river."""
        from services.heightmap_generator import _rasterize_flowing_area_mask

        main = _line("river", [[STREAM_X, 12.0], [STREAM_X, 228.0]])
        trib = _line("stream", [[STREAM_X + 120.0, 150.0], [STREAM_X, 120.0]])
        profiles: list = []
        flat = np.full((H, W), np.nan)
        carved, _ = carve_flowing_water(
            _slope(), _fc(main, trib, self.AREA), BBOX, CELL,
            profiles_out=profiles, flat_area_level_out=flat,
        )
        sloping = _rasterize_flowing_area_mask(_fc(self.AREA), W, H, BBOX)
        stretches, plan = plan_river_water(
            profiles, carved, SIZE, river_area_level=flat, sloping_area_mask=sloping,
        )
        assert any(st.water_type == "river" and st.widths for st in stretches)
        for st in stretches:
            if st.water_type == "stream":
                # Its own channel's width (#620), not the river's.
                assert max(st.widths) <= 2.0 * STREAM_MAX_HALF_WIDTH_M
                assert max(st.widths) < 0.5 * max(
                    max(o.widths) for o in stretches if o.water_type == "river" and o.widths
                )
                assert max(p[0] for p in st.points) > STREAM_X + self.HALF
        assert plan["dry_km"]["joins_river"] > 0.02

    def test_a_line_that_continues_another_keeps_its_water(self):
        """End to end (a stream that becomes a river inside the area)
        is no tributary: the river keeps its water across the area."""
        from services.heightmap_generator import _rasterize_flowing_area_mask

        up = _line("stream", [[STREAM_X, 236.0], [STREAM_X, 150.0]])
        down = _line("river", [[STREAM_X, 150.0], [STREAM_X, 12.0]])
        profiles: list = []
        flat = np.full((H, W), np.nan)
        carved, _ = carve_flowing_water(
            _slope(), _fc(up, down, self.LOWER), BBOX, CELL,
            profiles_out=profiles, flat_area_level_out=flat,
        )
        sloping = _rasterize_flowing_area_mask(_fc(self.LOWER), W, H, BBOX)
        stretches, plan = plan_river_water(
            profiles, carved, SIZE, river_area_level=flat, sloping_area_mask=sloping,
        )
        assert plan["dry_km"]["joins_river"] == 0.0
        assert any(st.water_type == "river" and st.widths for st in stretches)

    def test_two_lines_in_one_area_share_it(self):
        """A canal in its own polygon touching the river's (one area once
        they are joined) with its end on the river: each line's water spans
        its own part, the two sheets do not lie on each other, and the
        canal's water stops where the river's begins."""
        from services.heightmap_generator import _rasterize_flowing_area_mask
        from services.river_water import stretch_ribbon

        x = STREAM_X
        canal_area = {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [x + 30, 0.0], [x + 70, 0.0], [x + 70, SIZE[1]], [x + 30, SIZE[1]], [x + 30, 0.0],
            ]]},
            "properties": {"water_type": "canal"},
        }
        main = _line("river", [[x, 12.0], [x, 228.0]])
        canal = _line("canal", [[x + 50, 228.0], [x + 50, 60.0], [x, 40.0]])
        profiles: list = []
        flat = np.full((H, W), np.nan)
        carved, _ = carve_flowing_water(
            _slope(), _fc(main, canal, self.AREA, canal_area), BBOX, CELL,
            profiles_out=profiles, flat_area_level_out=flat,
        )
        sloping = _rasterize_flowing_area_mask(_fc(self.AREA, canal_area), W, H, BBOX)
        stretches, plan = plan_river_water(
            profiles, carved, SIZE, river_area_level=flat, sloping_area_mask=sloping,
        )
        river = [st for st in stretches if st.water_type == "river"]
        canals = [st for st in stretches if st.water_type == "canal"]
        assert river and canals
        assert sum(st.length_m for st in canals) > 120.0
        assert plan["dry_km"]["too_wide"] + plan["dry_km"]["unbanked"] < 0.05
        overlap = sum(
            stretch_ribbon(a).intersection(stretch_ribbon(b)).area
            for a in river for b in canals
        )
        assert overlap < 0.05 * sum(stretch_ribbon(a).area for a in river)

    def test_the_layer_carries_a_width_on_every_point(self):
        _, stretches, _ = self._plan()
        gen = _gen(river_stretches=stretches)
        layer = gen._generate_water_layer()
        n_points = sum(len(st.points) for st in stretches)
        assert layer.count("WidthOverride Fixed") == n_points
        assert layer.count('RiverPointData "{0000000031BA958C}" {') == n_points
        assert layer.count("FixedWidth ") == n_points
        assert gen.rivers_block()["across_areas"] == len(stretches)

    def test_a_narrow_stream_carries_no_point_data(self):
        gen = _gen(river_stretches=[RiverStretch("stream", "", 3.0, [(0, 1, 0), (0, 1, 30)])])
        assert "RiverPointData" not in gen._generate_water_layer()

    def test_sloping_areas_are_counted_without_a_level(self):
        gen = _gen(AREA, river_area_level=None)
        assert "LakeGeneratorEntity" not in gen._generate_water_layer()
        assert gen.rivers_block()["areas_without_level"] == 1

    def test_the_bed_ribbon_follows_the_width(self):
        from services.river_water import stretch_ribbon

        st = RiverStretch("river", "", 40.0, [(0, 1, 0), (0, 1, 50), (0, 1, 100)],
                          widths=[20.0, 60.0, 20.0])
        poly = stretch_ribbon(st)
        assert poly.is_valid
        assert abs(poly.bounds[2] - poly.bounds[0] - 60.0) < 0.5
        assert abs(poly.area - 0.5 * (20 + 60) * 50 * 2) < 50


class TestWaterRunsOverAFall:
    """#628 (owner, 2026-12-18): a fall of 2.5-5 m in a stream has water
    over it. At the lip the ground at the written point is a blend of the
    lip and the foot, and the land drops away to one side as well: both
    read as "no channel here" and left a dry gap at every fall."""

    LIP_Z = 120.0

    @classmethod
    def _terrain(cls):
        """The slope with a 3 m fall across the stream at LIP_Z, and the
        land east of the stream 1 m lower just above the lip."""
        rows = np.arange(H)[:, None]
        cols = np.arange(W)[None, :]
        z = (H - 1 - rows) * CELL
        x = cols * CELL
        terrain = _slope() - np.where(z < cls.LIP_Z, 3.0, 0.0)
        ledge = (z >= cls.LIP_Z) & (z < cls.LIP_Z + 10.0) & (x > STREAM_X + 1.0)
        return terrain, np.where(ledge, 1.0, 0.0)

    def _plan(self):
        # The land east of the stream drops after the carve, as a later step
        # (a wetland, a lake's shore) lowers it: a stream's bank is a cell
        # from its line since 2026-12-20, and land lower before the carve
        # lowers the level the channel is read at with it.
        terrain, drop = self._terrain()
        carved, profiles = _carve(_fc(STREAM_UP), terrain)
        return plan_river_water(profiles, carved - drop, SIZE)

    def test_one_stretch_down_the_fall(self):
        stretches, plan = self._plan()
        assert len(stretches) == 1
        zs = [p[2] for p in stretches[0].points]
        assert min(zs) < self.LIP_Z - 40.0 and max(zs) > self.LIP_Z + 40.0
        # The water does fall there: more than 1.5 m within 12 m of the lip.
        ys = np.interp(
            [self.LIP_Z + 6.0, self.LIP_Z - 6.0], zs[::-1] if zs[0] > zs[-1] else zs,
            [p[1] for p in (stretches[0].points[::-1] if zs[0] > zs[-1] else stretches[0].points)],
        )
        assert ys[0] - ys[1] > 1.5

    def test_without_the_rule_the_fall_is_a_gap(self, monkeypatch):
        """Presence: the fixture does trip the depth or the bank test."""
        import services.river_water as rw

        monkeypatch.setattr(rw, "RIVER_FALL_STEP_M", 99.0)
        stretches, plan = self._plan()
        assert len(stretches) == 2
        assert plan["dry_km"]["shallow"] + plan["dry_km"]["spill"] > 0.004

    def test_a_line_shorter_than_the_fall_reach_is_planned(self, monkeypatch):
        """#739: on a line with fewer samples than the reach's window,
        np.convolve's "same" gave the window's length, the mask did not
        broadcast, and the whole water plan was skipped ("Buildings not
        checked against water" on a 32 km map)."""
        import services.river_water as rw

        monkeypatch.setattr(rw, "RIVER_FALL_REACH_M", 10_000.0)
        stretches, plan = self._plan()
        assert len(stretches) == 1

    def test_a_low_bank_away_from_a_fall_is_still_dry(self):
        """The rule reaches RIVER_FALL_REACH_M from a fall, no further."""
        rows = np.arange(H)[:, None]
        cols = np.arange(W)[None, :]
        z = (H - 1 - rows) * CELL
        x = cols * CELL
        ledge = (z >= 150.0) & (z < 190.0) & (x > STREAM_X + 1.0)
        terrain, drop = self._terrain()
        carved, profiles = _carve(_fc(STREAM_UP), terrain)
        _, plan = plan_river_water(profiles, carved - drop - np.where(ledge, 1.5, 0.0), SIZE)
        assert plan["dry_km"]["spill"] > 0.02


class TestATributaryMeetsTheMainWater:
    """#626: where a stream ends on a river, the two waters meet: no dry
    strip between them, no step, no second sheet across the river, and the
    river's water does not narrow at the node."""

    X = STREAM_X
    MAIN = _line("river", [[STREAM_X, 12.0], [STREAM_X, 228.0]])
    AREA = TestSlopingRiverAreas.AREA
    # The river area with a side arm 40 m long to the east, as Hydrografi
    # draws a mouth; the stream ends at the arm's head, 70 m from the line.
    ARM = {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[
            [X - 30, 0.0], [X + 30, 0.0], [X + 30, 110.0], [X + 70, 118.0], [X + 70, 130.0],
            [X + 30, 126.0], [X + 30, SIZE[1]], [X - 30, SIZE[1]], [X - 30, 0.0],
        ]]},
        "properties": {"water_type": "river"},
    }

    @classmethod
    def _valley(cls):
        """The slope with a valley along the arm and the stream above it."""
        rows = np.arange(H)[:, None]
        cols = np.arange(W)[None, :]
        z = (H - 1 - rows) * CELL
        x = cols * CELL
        axis = np.where(
            x <= cls.X + 70, 124.0 - (6.0 / 70.0) * (cls.X + 70 - x),
            124.0 + (16.0 / 80.0) * (x - (cls.X + 70)),
        )
        return _slope() + np.where(x > cls.X + 30, 0.15 * np.minimum(np.abs(z - axis), 20.0), 0.0)

    @staticmethod
    def _plan(features, areas, terrain=None):
        from services.heightmap_generator import _rasterize_flowing_area_mask

        profiles: list = []
        flat = np.full((H, W), np.nan)
        carved, stats = carve_flowing_water(
            _slope() if terrain is None else terrain, _fc(*features, *areas), BBOX, CELL,
            profiles_out=profiles, flat_area_level_out=flat,
        )
        sloping = _rasterize_flowing_area_mask(_fc(*areas), W, H, BBOX) if areas else None
        stretches, plan = plan_river_water(
            profiles, carved, SIZE, river_area_level=flat, sloping_area_mask=sloping,
        )
        return stretches, plan, stats

    @staticmethod
    def _meeting(stretches):
        """(gap between the two waters, overlap in m2, step in the water
        level where they meet, the river's narrowest width)."""
        from shapely.ops import unary_union

        from services.river_water import stretch_ribbon

        river = [st for st in stretches if st.water_type == "river"]
        stream = [st for st in stretches if st.water_type == "stream"]
        assert river and stream                                   # presence
        rw = unary_union([stretch_ribbon(st) for st in river])
        sw = unary_union([stretch_ribbon(st) for st in stream])
        # The stream's point nearest the river, and the river's surface
        # abreast of it (the river runs north-south).
        end = min(
            (p for st in stream for p in (st.points[0], st.points[-1])),
            key=lambda p: abs(p[0] - STREAM_X),
        )
        pts = sorted((p for st in river for p in st.points), key=lambda p: p[2])
        abreast = float(np.interp(end[2], [p[2] for p in pts], [p[1] for p in pts]))
        widths = [w for st in river for w in (st.widths or [st.width_m])]
        return rw.distance(sw), rw.intersection(sw).area, end[1] - abreast, min(widths)

    def test_a_tributary_at_a_node_of_the_rivers_line(self):
        trib = _line("stream", [[self.X + 120.0, 150.0], [self.X, 120.0]])
        stretches, plan, stats = self._plan([self.MAIN, trib], [self.AREA])
        gap, overlap, step, narrowest = self._meeting(stretches)
        assert stats["mouths_tied"] == 1
        assert gap == 0.0
        assert overlap < 10.0
        # 0.05 m until v2.0.0. The stream's water ends where its one-cell
        # core (#718) leaves the area, so its end level is read up to a cell
        # from where #626's join meets the river: with both on the vertex
        # rule (#684) the step is 0.051 m at STREAM_X 161.0, 0.063 m at 161.4
        # and 0.075 m at 161.2 (main: 0.022 / 0.046; #684 alone: 0.039).
        assert abs(step) <= 0.08
        # The river's water does not narrow at the node (60 m area).
        assert narrowest >= 2 * TestSlopingRiverAreas.HALF - 2
        assert plan["dry_km"]["joins_river"] > 0.02

    def test_without_the_node_the_mouth_is_dry(self):
        """The fixture as Hydrografi draws it (the stream ends at the
        area's outline): this is the gap the join closes."""
        trib = _line("stream", [[self.X + 120.0, 150.0], [self.X + 30.0, 127.5]])
        stretches, _, stats = self._plan([self.MAIN, trib], [self.AREA])
        assert stats["mouths_tied"] == 0
        assert self._meeting(stretches)[0] > 5.0

    def test_a_side_arm_holds_the_tributarys_water(self):
        """The stream carried through a side arm to the river's line: its
        water fills the arm until it meets the river's."""
        trib = _line("stream", [
            [self.X + 150.0, 140.0], [self.X + 70.0, 124.0], [self.X, 118.0],
        ])
        stretches, plan, _ = self._plan([self.MAIN, trib], [self.ARM], self._valley())
        gap, overlap, step, narrowest = self._meeting(stretches)
        assert gap == 0.0 and overlap < 10.0 and abs(step) <= 0.05
        assert narrowest >= 2 * TestSlopingRiverAreas.HALF - 2
        # In the arm (x 195..225) the stream's water is as wide as the arm.
        in_arm = [
            w for st in stretches if st.water_type == "stream" and st.widths
            for p, w in zip(st.points, st.widths) if self.X + 34 < p[0] < self.X + 64
        ]
        assert in_arm and min(in_arm) > 5.0
        assert plan["dry_km"]["unbanked"] + plan["dry_km"]["too_wide"] < 0.01

    def test_two_lines_without_an_area(self):
        """A stream into a river that is only a line: the stream's water
        runs into the river's, with no spill gap at the mouth."""
        trib = _line("stream", [[self.X + 120.0, 150.0], [self.X, 120.0]])
        stretches, plan, stats = self._plan([self.MAIN, trib], [])
        gap, overlap, step, _ = self._meeting(stretches)
        assert stats["mouths_tied"] == 1
        assert gap == 0.0 and overlap < 10.0 and abs(step) <= 0.05
        assert plan["dry_km"]["spill"] == 0.0

    def test_the_stretches_stay_in_the_lines_order(self):
        """Main lines are planned first; the list is still in profile order."""
        trib = _line("stream", [[self.X + 120.0, 150.0], [self.X, 120.0]])
        a, _, _ = self._plan([self.MAIN, trib], [self.AREA])
        b, _, _ = self._plan([trib, self.MAIN], [self.AREA])
        assert sorted(st.water_type for st in a) == sorted(st.water_type for st in b)

    def test_a_tied_mouth_never_raises_or_lifts_the_level(self):
        trib = _line("stream", [[self.X + 120.0, 150.0], [self.X, 120.0]])
        _, profiles = _carve(_fc(self.MAIN, trib))
        _, alone = _carve(_fc(trib))
        tied = next(p for p in profiles if p["water_type"] == "stream")
        assert len(tied["level"]) == len(alone[0]["level"])
        assert np.all(tied["level"] <= alone[0]["level"] + 1e-9)
        assert np.all(np.diff(tied["level"]) <= 1e-9)
        assert tied["level"][-1] < alone[0]["level"][-1] - 0.05


class TestAStreamIntoAFlatRiverArea:
    """#626 with #633: a flat river area's ring lies a cell and 1 m outside
    it, so the stream's water runs up to that, not 5 m short of the area."""

    def test_the_water_reaches_the_area(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        area = _area_level((70, 121, 60, 101, 20.0), shape=(H, W))
        stretches, plan = plan_river_water(profiles, carved, SIZE, river_area_level=area)
        # Rows 70.. are z <= 100 m: the area's north edge.
        low = min(p[2] for st in stretches for p in st.points)
        assert 96.0 <= low <= 100.0 + CELL + 1.0
        assert plan["dry_km"]["standing_water"] > 0.05

    def test_a_lake_keeps_its_rings_reach(self):
        """#622: the stream's water ends where the lake's ring does (a cell
        and LAKE_RING_BUFFER_M out), not 5 m off: the ring was 5 m and the
        clearance a second 5.0 beside it."""
        carved, profiles = _carve(_fc(STREAM_UP))
        lake = _area_level((70, 121, 60, 101, 20.0), shape=(H, W))
        stretches, _ = plan_river_water(profiles, carved, SIZE, lake_level=lake)
        low = min(p[2] for st in stretches for p in st.points)
        assert 100.0 + lake_ring_buffer_m(CELL) - CELL <= low < 100.0 + 5.0


class TestTheWetBedIsGravel:
    """The wet channel is painted as the gravel bed (Pebbles_01, no clutter):
    grass stood up through the water when it was land cover."""

    @staticmethod
    def _run(out, stretches):
        from PIL import Image

        from services.map_generator import step_generate_surface_masks
        from tests import test_building_yards as yards

        osm, _ = yards._scene(with_buildings=False)
        result = step_generate_surface_masks(
            elevation_array=np.full((yards.N + 1, yards.N + 1), 50.0, dtype=np.float32),
            osm_data=osm, bbox=yards.BBOX, target_resolution=yards.CELL, output_dir=out,
            primary_country="SE", heightmap_dimensions=(yards.N, yards.N),
            transformer=yards._transformer(), building_features={"buildings": []},
            river_stretches=stretches,
        )
        gravel = result["masks"].get("gravel")
        mask = (np.asarray(Image.open(gravel), dtype=np.int32) if gravel
                else np.zeros((yards.N, yards.N), dtype=np.int32))
        return mask, yards

    def test_the_channel_is_gravel(self, tmp_path):
        z = 800.0
        stretch = RiverStretch("stream", "", 3.0, [(300.0, 40.0, z), (700.0, 39.0, z)])
        (tmp_path / "wet").mkdir()
        (tmp_path / "dry").mkdir()
        wet, yards = self._run(tmp_path / "wet", [stretch])
        dry, _ = self._run(tmp_path / "dry", None)
        row = int(yards.N - z / yards.CELL)          # the face row holding z
        cols = slice(int(320 / yards.CELL), int(680 / yards.CELL))
        assert (dry[row, cols] == 0).all()           # control: no gravel there
        assert (wet[row, cols] == 255).all()
        # #677: a 3 m stream gets no fringe past its channel (water and its
        # margin, 3 m + 2 x 0.5 m on 2 m cells): the fringe and fade scale
        # with the water's width (RIVER_BED_FULL_WIDTH_M).
        for side in (-1, 1):
            assert not wet[row + 2 * side, cols].any()

    def test_wide_water_keeps_the_irregular_fringe(self, tmp_path):
        from config.river_banks import RIVER_BED_FULL_WIDTH_M

        z = 800.0
        stretch = RiverStretch(
            "river", "", RIVER_BED_FULL_WIDTH_M, [(300.0, 40.0, z), (700.0, 39.0, z)])
        wet, yards = self._run(tmp_path, [stretch])
        row = int(yards.N - z / yards.CELL)
        cols = slice(int(320 / yards.CELL), int(680 / yards.CELL))
        assert (wet[row, cols] == 255).all()
        # #600: past the channel the gravel thins out over an irregular
        # fringe: part of the ground one and two cells out, varying along
        # the bank, none three out.
        for side in (-1, 1):
            k = 1
            while (wet[row + k * side, cols] == 255).all():
                k += 1
            beside, second = wet[row + k * side, cols], wet[row + (k + 1) * side, cols]
            assert beside.max() > 0 and beside.min() < 255 and np.unique(beside).size > 5
            assert second.max() <= 128
            assert not wet[row + (k + 2) * side, cols].any()


class TestTheLevelHasNoSteps:
    """Workbench reported degenerate triangles (red quads across the river)
    where the carve's stepped level put point pairs a metre apart with a
    drop between them: the surface is eased through the foot of each step,
    and no two points are closer than RIVER_MIN_POINT_SPACING_M."""

    def test_the_surface_never_rises_above_the_level_and_has_no_steps(self):
        from services.river_water import _ease_steps

        level = np.repeat(np.arange(10.0, 0.0, -0.15), 10)      # 0.15 m steps every 10 m
        along = np.arange(len(level), dtype=float)
        eased = _ease_steps(level, along)
        assert (eased <= level + 1e-9).all()
        assert (level - eased).max() <= 0.15 + 1e-9
        assert np.abs(np.diff(eased)).max() < 0.02           # no 0.15 m jump left
        rising = _ease_steps(level[::-1], along)
        assert np.allclose(rising, eased[::-1])

    def test_a_level_that_rises_is_eased_on_each_side_of_the_rise(self):
        from services.river_water import _ease_steps

        level = np.array([5.0, 5.0, 5.0, 4.0, 4.5, 4.5, 4.5, 3.0])
        eased = _ease_steps(level, np.arange(8.0))
        assert (eased <= level + 1e-9).all()
        assert eased[3] == 4.0 and eased[4] == 4.5          # the rise itself stays
        assert eased[1] < 5.0 and eased[5] < 4.5            # both treads are eased

    def test_no_two_written_points_are_closer_than_the_spacing(self):
        from config.rivers import RIVER_MIN_POINT_SPACING_M

        carved, profiles = _carve(_fc(STREAM_UP))
        stretches, _ = plan_river_water(profiles, carved, SIZE)
        assert stretches
        for st in stretches:
            p = np.array(st.points)
            seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2]))
            assert seg.min() >= RIVER_MIN_POINT_SPACING_M - 1e-6
            assert (np.abs(np.diff(p[:, 1])) / seg).max() < 0.2

    @pytest.mark.parametrize("widths", [False, True])
    def test_samples_that_zigzag_keep_the_spacing_in_a_straight_line(self, widths):
        """Bugfix round 1: the samples are moved sideways onto the channel's
        centre, so 3 m along them can be 2.5 m straight across. Workbench
        reported "Degenerated triangles" at 28 such river points."""
        from config.rivers import RIVER_MIN_POINT_SPACING_M

        n = 400
        x = np.arange(n) * 0.45                          # along the line
        z = 100.0 + np.where(np.arange(n) % 2, 0.6, -0.6)  # the shifted centre wobbles
        xyz = np.column_stack((x, np.full(n, 10.0) - x * 0.01, z))
        w = np.full(n, 7.5) if widths else None
        idx = simplify_indices(xyz, w)
        p = xyz[idx]
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 2]))
        assert seg.min() >= RIVER_MIN_POINT_SPACING_M - 1e-9
        assert idx[0] == 0 and idx[-1] == n - 1        # the ends stay


@pytest.mark.parametrize("narrow_to", [None, 1.5])
def test_a_corner_turns_no_tighter_than_half_its_width(narrow_to):
    """Bugfix round 1: Workbench smooths the line, so a 90 deg corner between
    4 m segments folds an 8 m water's inner edge although each end cut
    (4 m) fits in its segment: the cut may take half the shorter one, at
    the widest of the corner and its neighbours (Workbench blends the width
    along the curve)."""
    from config.rivers import RIVER_CORNER_CUT_SHARE

    leg = np.arange(0.0, 40.0, 0.5)
    xz = np.vstack([np.column_stack((leg, np.zeros_like(leg))),
                    np.column_stack((np.full_like(leg, 40.0), leg))])
    xyz = np.column_stack((xz[:, 0], np.full(len(xz), 5.0), xz[:, 1]))
    widths = np.full(len(xz), 8.0)
    idx = simplify_indices(xyz, widths, narrow_to=narrow_to)
    q = xz[idx]
    seg = np.hypot(*np.diff(q, axis=0).T)
    u = np.diff(q, axis=0) / seg[:, None]
    turn = np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0))
    w = widths[idx]
    wide = np.maximum(np.maximum(w[:-2], w[1:-1]), w[2:])   # the corner and its neighbours
    cut = wide / 2.0 * np.tan(turn / 2.0)
    assert (cut <= RIVER_CORNER_CUT_SHARE * np.minimum(seg[:-1], seg[1:]) + 1e-6).all()


def test_a_corner_narrows_with_its_neighbours():
    """Bugfix round 1 (SE_59N_15E_RF): Workbench blends the width along the
    curve, so a corner narrowed alone still folded beside it, where its
    neighbours were full width: the neighbours narrow with it."""
    from services.river_water import _unfold_indices

    xz = np.array([[0, 0], [4, 0], [8, 0], [12, 0], [12, 4], [12, 8], [12, 12]], float)
    widths = np.full(len(xz), 8.0)
    kept = _unfold_indices(xz, widths, list(range(len(xz))), narrow_to=1.5)
    assert 3 in kept                                          # the corner stays
    assert widths[2] < 8.0 and widths[4] < 8.0                # and so do its neighbours, narrower
    assert widths[0] > widths[3] and widths[-1] > widths[3]   # the water widens again away from it


def test_the_width_ramps_back_after_a_narrowed_corner():
    """Bugfix round 1: after the corner rule one fold was left where a
    narrowed corner widened again within one segment (2.95 m to 6.80 m over
    5.6 m on Garphyttean): the width changes by at most
    RIVER_WIDTH_RAMP_SHARE metres a metre."""
    from config.rivers import RIVER_WIDTH_RAMP_SHARE
    from services.river_water import _unfold_indices

    xz = np.array([[0, 0], [5, 0], [10, 0], [10, 5], [6, 9], [2, 13], [-2, 17], [-6, 21]], float)
    widths = np.full(len(xz), 8.0)
    kept = _unfold_indices(xz, widths, list(range(len(xz))), narrow_to=1.5)
    w = widths[kept]
    steps = np.hypot(*np.diff(xz[kept], axis=0).T)
    assert w.min() < 8.0                                      # presence: a corner narrowed
    assert (np.abs(np.diff(w)) <= RIVER_WIDTH_RAMP_SHARE * steps + 1e-9).all()


def _folds(xz, widths):
    """Segments whose inner offset edge folds: the end cuts h*tan(turn/2)
    of a segment exceed its length."""
    seg = np.diff(xz, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    unit = seg / seg_len[:, None]
    turn = np.zeros(len(xz))
    turn[1:-1] = np.arccos(np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1.0, 1.0))
    cut = np.asarray(widths) / 2.0 * np.tan(np.minimum(turn, np.radians(179.0)) / 2.0)
    return int(np.sum(cut[:-1] + cut[1:] > seg_len)), float(np.degrees(turn.max()))


class TestWideWaterDoesNotFold:
    """Isar E2E, 2026-12-17: Workbench reported degenerate triangles where a
    river spread across its area bent tighter than half its width, or the
    line doubled back. The kept points must give an edge that never folds."""

    def _line(self, xz, width):
        xyz = np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1]))
        widths = np.full(len(xz), float(width))
        idx = simplify_indices(xyz, widths)
        return idx, xz[idx], widths[idx]

    def test_a_tight_bend_in_wide_water_keeps_no_fold(self):
        # 40 m wide, a quarter turn round a 12 m radius, 1 m samples.
        a = np.linspace(0.0, np.pi / 2, 20)
        bend = np.column_stack((12.0 * np.sin(a), 12.0 - 12.0 * np.cos(a)))
        lead = np.column_stack((np.linspace(-60.0, -1.0, 60), np.zeros(60)))
        tail = np.column_stack((np.full(60, 12.0), np.linspace(13.0, 72.0, 60)))
        xz = np.vstack((lead, bend, tail))
        idx, kept, w = self._line(xz, 40.0)
        assert idx[0] == 0 and idx[-1] == len(xz) - 1
        assert _folds(kept, w)[0] == 0

    def test_a_double_back_is_dropped(self):
        # the line runs east, jumps 3 m back west, then on east (170 deg twice)
        xz = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [23.0, 0.5], [20.5, 0.6],
                       [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]])
        xz = np.vstack([np.linspace(xz[i], xz[i + 1], 4, endpoint=False) for i in range(len(xz) - 1)] + [xz[-1:]])
        idx, kept, w = self._line(xz, 34.0)
        folds, worst = _folds(kept, w)
        assert folds == 0

    def test_a_gentle_bend_keeps_its_points(self):
        # 60 m wide round a 300 m radius: nothing folds, nothing is dropped.
        a = np.linspace(0.0, 0.6, 181)
        xz = np.column_stack((300.0 * np.sin(a), 300.0 - 300.0 * np.cos(a)))
        xyz = np.column_stack((xz[:, 0], np.zeros(len(xz)), xz[:, 1]))
        before = simplify_indices(xyz, None)
        idx, kept, w = self._line(xz, 60.0)
        assert _folds(kept, w)[0] == 0
        assert len(idx) >= len(before)

    def test_the_pass_evens_out_a_long_segment_beside_short_ones(self):
        from services.river_water import _unfold_indices

        # straight, wide, points 3 m apart with one 17 m gap: no fold, but the
        # 3 m segments beside the gap must go until no pair is over 3 to 1.
        x = np.concatenate((np.arange(0.0, 31.0, 3.0), np.arange(47.0, 90.0, 3.0)))
        xz = np.column_stack((x, 0.02 * x))
        keep = _unfold_indices(xz, np.full(len(xz), 30.0), list(range(len(xz))))
        seg = np.diff(x[keep])
        ratio = np.maximum(seg[1:-2], seg[2:-1]) / np.minimum(seg[1:-2], seg[2:-1])
        assert keep[0] == 0 and keep[-1] == len(xz) - 1
        assert ratio.max() <= 3.0 + 1e-9


class TestAStreamIsAsWideAsItsChannel:
    """#620: a stream's water was 3 m wide whatever its channel was; it is
    as wide as the channel at the water's level, and where the stretch ends
    in nothing it narrows to a point and sinks into the bed."""

    @staticmethod
    def _plan():
        carved, profiles = _carve(_fc(STREAM_UP))
        stretches, stats = plan_river_water(profiles, carved, SIZE)
        (st,) = stretches
        return carved, st, stats

    def test_the_width_is_the_channels_at_the_waters_level(self):
        carved, st, _ = self._plan()
        pts = np.array(st.points)
        widths = np.array(st.widths)
        along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 2])))))
        inner = (along > STREAM_SOURCE_TAPER_M + 1.0) & (along < along[-1] - STREAM_SOURCE_TAPER_M - 1.0)
        assert inner.sum() > 5
        across = np.arange(-12.0, 12.0, 0.25)
        for (x, y, z), w in zip(pts[inner], widths[inner]):
            under = sample_surface_local(carved, x + across, np.full_like(across, z), SIZE) < y
            span = under.sum() * 0.25
            # The channel's span and the overlap into each bank.
            assert span - 0.5 <= w <= span + 2.0, (w, span)
        assert widths[inner].min() > 4.0          # presence: far from the old 3 m

    def test_an_end_in_nothing_narrows_and_sinks_into_the_bed(self):
        carved, st, stats = self._plan()
        assert stats["tapered_ends"] == 2
        pts = np.array(st.points)
        for end in (0, -1):
            assert st.widths[end] == pytest.approx(STREAM_END_WIDTH_M)
            bed = sample_surface_local(carved, pts[[end], 0], pts[[end], 2], SIZE)[0]
            assert pts[end, 1] < bed
        mid = len(pts) // 2
        bed = sample_surface_local(carved, pts[[mid], 0], pts[[mid], 2], SIZE)[0]
        assert pts[mid, 1] > bed + 0.5

    def test_a_tapered_head_is_round_not_a_wedge(self):
        """#690: the head grew linearly from STREAM_END_WIDTH_M over the
        taper: with points 4-7 m apart, a triangle with straight edges. It
        follows a quarter ellipse: wide within the first metres, so the
        widths of the kept points lie above the straight line from the tip
        to the full width."""
        _, st, stats = self._plan()
        assert stats["tapered_ends"] == 2                     # presence: a head to shape
        pts = np.array(st.points)
        widths = np.array(st.widths)
        along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 2])))))
        head = (along > 0.0) & (along < 0.8 * STREAM_SOURCE_TAPER_M)
        assert head.sum() >= 1                                # presence: a point inside it
        full = float(np.median(widths[along > STREAM_SOURCE_TAPER_M + 1.0]))
        straight = STREAM_END_WIDTH_M + (full - STREAM_END_WIDTH_M) * along[head] / STREAM_SOURCE_TAPER_M
        assert (widths[head] > straight + 0.5).all(), (widths[head], straight)

    def test_an_end_at_a_lake_keeps_its_width_and_level(self):
        carved, profiles = _carve(_fc(STREAM_UP))
        rows = np.arange(H)[:, None] + np.zeros((1, W), dtype=int)
        lake = np.where((H - 1 - rows) * CELL < 60.0, 1.0, np.nan)   # the south of the map
        stretches, stats = plan_river_water(profiles, carved, SIZE, lake_level=lake)
        (st,) = stretches
        assert stats["dry_km"]["standing_water"] > 0.03     # presence
        low = int(np.argmin([p[1] for p in st.points]))
        assert low in (0, len(st.points) - 1)
        assert st.widths[low] > 4.0
        assert stats["tapered_ends"] == 1                    # the source only

    @pytest.mark.parametrize("bad_rows, reaches", [((89,), True), (range(83, 90), False)])
    def test_a_short_dry_gap_before_a_lake_is_closed(self, bad_rows, reaches):
        """#622 (picture of a river mouth): the last metres before a lake's
        reach were dry for a soft reason (there: no bank where the river
        area opens onto the lake), and the 3 m ring no longer covered them:
        a strip of bare bed between the two waters. A gap no longer than
        RIVER_GAP_FILL_M between the line's water and standing water is
        filled, as one between two stretches is."""
        carved, profiles = _carve(_fc(STREAM_UP))
        rows = np.arange(H)[:, None] + np.zeros((1, W), dtype=int)
        lake = np.where((H - 1 - rows) * CELL < 60.0, 1.0, np.nan)   # the south of the map
        (clean,), _ = plan_river_water(profiles, carved, SIZE, lake_level=lake)
        reach_z = min(p[2] for p in clean.points)
        assert 60.0 < reach_z < 60.0 + lake_ring_buffer_m(CELL) + CELL   # presence

        # The bed filled in across the channel: too shallow to hold water.
        filled = carved.copy()
        for r in bad_rows:
            filled[r, 76:86] = _slope()[r, 76:86] + 1.0
        stretches, stats = plan_river_water(profiles, filled, SIZE, lake_level=lake)
        (st,) = stretches
        end_z = min(p[2] for p in st.points)
        north_of_fill = (H - 1 - min(bad_rows)) * CELL
        if reaches:
            assert end_z == pytest.approx(reach_z)
        else:
            # Guard: a gap longer than the fill stays dry.
            assert len(bad_rows) * CELL > RIVER_GAP_FILL_M
            assert end_z > north_of_fill - CELL
        assert stats["dry_km"]["standing_water"] > 0.03

    def test_a_tight_loop_is_narrowed_before_it_is_cut(self):
        from services.river_water import _unfold_indices

        # A hairpin 6 m across in a line of 4 m steps.
        xz = np.array([[0, 0], [4, 0], [8, 0], [12, 0], [14, 3], [12, 6], [8, 6], [4, 6], [0, 6]], float)
        idx = list(range(len(xz)))
        # A river area's line may not narrow (its floor is its width): the apex goes.
        fixed = _unfold_indices(xz, np.full(len(xz), 8.0), idx, narrow_to=np.full(len(xz), 8.0))
        assert 4 not in fixed                                 # presence: the apex went
        # Any other river narrows to RIVER_CORNER_MIN_WIDTH_SHARE first.
        from config.rivers import RIVER_CORNER_MIN_WIDTH_SHARE
        river = np.full(len(xz), 8.0)
        _unfold_indices(xz, river, idx)
        assert river.min() >= 8.0 * RIVER_CORNER_MIN_WIDTH_SHARE - 1e-9
        widths = np.full(len(xz), 8.0)
        kept = _unfold_indices(xz, widths, idx, narrow_to=1.5)
        assert kept == idx
        assert widths[4] < 8.0 and widths.min() >= 1.5
        assert widths[0] == widths[-1] == 8.0


class TestAFieldWatercoursesWater:
    """#621: narrower between the fields, and one water with the stream on
    both sides of them: no new end, no step in its level."""

    @staticmethod
    def _plan(with_fields: bool):
        rows = np.arange(H)[:, None] + np.zeros((1, W), dtype=int)
        north = (H - 1 - rows) * CELL
        mask = (north >= 60.0) & (north <= 180.0) if with_fields else None
        profiles: list = []
        carved, _ = carve_flowing_water(
            _slope(), _fc(STREAM_UP), BBOX, CELL, profiles_out=profiles, field_mask=mask,
        )
        stretches, stats = plan_river_water(profiles, carved, SIZE)
        return stretches, stats

    def test_one_stretch_narrower_in_the_field(self):
        from config.rivers import FIELD_STREAM_MAX_HALF_WIDTH_M

        (st,), stats = self._plan(True)
        (plain,), plain_stats = self._plan(False)
        assert plain.in_field is None
        assert stats["tapered_ends"] == plain_stats["tapered_ends"] == 2
        assert stats["field_stream_km"] == pytest.approx(0.12, abs=0.03)
        flag = np.array(st.in_field)
        widths = np.array(st.widths)
        z = np.array([p[2] for p in st.points])
        assert flag.sum() > 5 and (~flag).sum() > 5
        assert widths[flag].max() <= 2.0 * FIELD_STREAM_MAX_HALF_WIDTH_M + 1.0 + 1e-6
        wild = ~flag & (z > 30.0) & (z < 210.0)
        assert np.median(widths[flag]) < np.median(widths[wild]) - 1.0

    def test_no_step_in_the_waters_level(self):
        (st,), _ = self._plan(True)
        y = _inner(st, 6.0)[:, 1]
        assert np.all(np.diff(y) <= 1e-6)
        assert np.abs(np.diff(y)).max() < 0.75         # the slope's own fall per point, no more
