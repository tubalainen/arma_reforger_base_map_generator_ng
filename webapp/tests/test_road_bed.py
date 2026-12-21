"""
The road bed, the spline heights read from it, the built road width and the
road paint (issue #317).

The measure the issue was filed on is the first one tested here: the ground
beside a road must not stand above the road's edge. Every guard asserts that
the thing it guards is present before it asserts anything about it - a tilted
fixture is shown to be tilted, a road is shown to have stations - because a
test over an empty fixture passes for the wrong reason.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.roads import (
    KNOWN_ROAD_PREFABS,
    OSM_ROAD_TAGS,
    PREFAB_SURFACE,
    ROAD_ASPHALT_MAIN_MIN_WIDTH_M,
    ROAD_BED_MARGIN_M,
    ROAD_BED_SHOULDER_M,
    ROAD_PREFAB_GEOMETRY,
    ROAD_SURFACE_PROP,
    ROAD_VERTICAL_TOLERANCE_M,
    ROAD_WIDTH_PROP,
    road_built_width_m,
)
from services.coordinate_transformer import CoordinateTransformer
from services.road_bed import _built_width_m as _built_width, build_road_bed, half_width_px
from services.road_processor import (
    ROAD_NETWORK_FLAG,
    build_network,
    feature_built_width_m,
    process_roads,
    select_road_prefab,
)
from services.surface_mask_generator import road_paint_mask
from services.utils.terrain_surface import sample_surface, sample_surface_local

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


def _hillside():
    """A slope of 20 % to the east and 5 % to the north, with a ripple: a
    north-south road here has a strong fall across it."""
    x, z = _grid()
    return 50.0 + 0.20 * x + 0.05 * z + 0.3 * np.sin(x / 7.0)


def _road(transformer, points_xz, highway="residential", surface="asphalt",
          width=8.0, **extra):
    coords = [list(transformer.local_to_wgs84(x, z)) for x, z in points_xz]
    props = {"highway": highway, ROAD_SURFACE_PROP: surface, ROAD_WIDTH_PROP: width}
    props.update(extra)
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": props,
    }


def _north_south(transformer, x=500.0, **kw):
    return _road(transformer, [(x, z) for z in range(100, 925, 8)], **kw)


def _collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _cross_section(terrain, x, offset, z_from=140, z_to=880):
    """Terrain at ``offset`` metres east of a north-south line at ``x``, minus
    the terrain on the line, at every metre along it."""
    zs = np.arange(z_from, z_to, 1.0)
    centre = sample_surface_local(terrain, np.full_like(zs, x), zs, SIZE)
    side = sample_surface_local(terrain, np.full_like(zs, x + offset), zs, SIZE)
    return side - centre


# ---------------------------------------------------------------------------
# The bed
# ---------------------------------------------------------------------------

class TestGroundIsLevelUnderTheRoad:
    def test_the_fixture_is_tilted_across_the_road(self):
        # Presence first: without a fall across the road the tests below
        # would pass on a bed that does nothing.
        natural = _cross_section(_hillside(), 500.0, 4.0)
        assert natural.size > 500
        assert natural.mean() > 0.6

    def test_ground_does_not_stand_above_the_road_edge(self, transformer):
        """The measure of #317: terrain above the road's higher edge by more
        than 5 cm. 100 % of this road before, none of it after."""
        road = _north_south(transformer)
        half = feature_built_width_m(road) / 2.0
        assert half == 4.0                       # an 8 m road is built here

        before = _hillside()
        above_before = np.maximum(
            _cross_section(before, 500.0, half), _cross_section(before, 500.0, -half),
        )
        assert (above_before > 0.05).mean() == 1.0

        after, stats = build_road_bed(before, _collection(road), transformer, CELL)
        assert stats is not None and stats["roads"] == 1
        above_after = np.maximum(
            _cross_section(after, 500.0, half), _cross_section(after, 500.0, -half),
        )
        assert above_after.size > 500
        assert (above_after > 0.05).sum() == 0
        assert np.abs(above_after).max() < 0.03   # one height step

    def test_level_across_the_whole_built_width(self, transformer):
        after, _ = build_road_bed(
            _hillside(), _collection(_north_south(transformer)), transformer, CELL,
        )
        for offset in (-4.0, -3.0, -1.5, 1.5, 3.0, 4.0):
            assert np.abs(_cross_section(after, 500.0, offset)).max() < 0.03, offset
        # ...and across the margin beyond it. This is what tells the built
        # width (8 m) from the OSM width (5 m): a bed made for 5 m ends here.
        for offset in (-(4.0 + ROAD_BED_MARGIN_M), 4.0 + ROAD_BED_MARGIN_M):
            assert np.abs(_cross_section(after, 500.0, offset)).max() < 0.03, offset

    def test_natural_ground_beyond_the_shoulder(self, transformer):
        before = _hillside()
        after, stats = build_road_bed(
            before, _collection(_north_south(transformer)), transformer, CELL,
        )
        reach = 4.0 + ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M + 2 * CELL
        x, _ = _grid()
        far = np.abs(x - 500.0) > reach
        assert far.sum() > 100_000
        assert np.array_equal(after[far], before[far])
        # ...and the bed did move ground inside that distance.
        assert stats["cells_changed"] > 1000
        assert stats["max_cut_m"] > 0.5 and stats["max_fill_m"] > 0.5

    def test_the_road_keeps_the_grade_along_it(self, transformer):
        """The bed follows the ground along the road; it is not a terrace."""
        before = _hillside()
        after, _ = build_road_bed(
            before, _collection(_north_south(transformer)), transformer, CELL,
        )
        zs = np.arange(140.0, 880.0, 1.0)
        line = np.full_like(zs, 500.0)
        drift = (
            sample_surface_local(after, line, zs, SIZE)
            - sample_surface_local(before, line, zs, SIZE)
        )
        assert np.abs(drift).max() < 0.02

    def test_a_diagonal_trail_is_level_under_its_mesh(self, transformer):
        """Not only axis-aligned lines: a 1.75 m trail climbing the slope."""
        points = [(200.0 + d, 200.0 + 0.6 * d) for d in range(0, 500, 8)]
        trail = _road(transformer, points, highway="path", surface="dirt", width=1.5)
        assert feature_built_width_m(trail) == 1.75
        after, stats = build_road_bed(_hillside(), _collection(trail), transformer, CELL)
        assert stats is not None

        d = np.arange(20.0, 470.0, 1.0)
        tx, tz = 200.0 + d, 200.0 + 0.6 * d
        nx, nz = -0.6 / np.hypot(1, 0.6), 1.0 / np.hypot(1, 0.6)
        centre = sample_surface_local(after, tx, tz, SIZE)
        for side in (0.875, -0.875):
            edge = sample_surface_local(after, tx + side * nx, tz + side * nz, SIZE)
            assert np.abs(edge - centre).max() < 0.05

    def test_returns_the_input_when_there_is_no_road(self, transformer):
        terrain = _hillside()
        for roads in (None, _collection()):
            out, stats = build_road_bed(terrain, roads, transformer, CELL)
            assert out is terrain and stats is None

    def test_an_unclassified_feature_gets_no_bed(self, transformer):
        raw = _north_south(transformer)
        del raw["properties"][ROAD_SURFACE_PROP]
        terrain = _hillside()
        out, stats = build_road_bed(terrain, _collection(raw), transformer, CELL)
        assert out is terrain and stats is None


class TestJunctions:
    def _both(self, transformer):
        street = _north_south(transformer)
        track = _road(
            transformer,
            [(200.0 + d, 200.0 + 0.6 * d) for d in range(0, 500, 8)],
            highway="track", surface="gravel", width=3.0,
        )
        return street, track

    def test_the_track_crosses_the_street(self):
        # x = 500 at d = 300, z = 380: inside the stretch that is measured.
        assert 140 < 200.0 + 0.6 * 300 < 880

    def test_the_more_important_road_keeps_its_cross_section(self, transformer):
        """A track that climbs the slope must not lift one edge of the street
        it crosses. With equal weights it does, by 0.36 m at 4 m."""
        street, track = self._both(transformer)
        after, stats = build_road_bed(
            _hillside(), _collection(street, track), transformer, CELL,
        )
        assert stats["roads"] == 2
        for offset in (-4.0, 4.0):
            assert np.abs(_cross_section(after, 500.0, offset)).max() < 0.03

    def test_the_lesser_road_is_graded_onto_it(self, transformer):
        street, track = self._both(transformer)
        before = _hillside()
        after, _ = build_road_bed(before, _collection(street, track), transformer, CELL)
        # Where the two cross, the track has the street's height...
        at = lambda terrain, x: float(
            sample_surface_local(terrain, x, 200.0 + 0.6 * (x - 200.0), SIZE)
        )
        street = lambda x: float(          # the street's height abreast of the track at x
            sample_surface_local(after, 500.0, 200.0 + 0.6 * (x - 200.0), SIZE)
        )
        assert abs(at(after, 500.0) - street(500.0)) < 0.01
        # ...4 m either side it is still on the street's bed, not on its own
        # natural ground 0.8 m higher or lower...
        assert abs(at(before, 504.0) - at(before, 500.0)) > 0.6
        assert abs(at(after, 504.0) - street(504.0)) < 0.05
        assert abs(at(after, 496.0) - street(496.0)) < 0.05
        # ...and 40 m away it is back on its own ground.
        assert abs(at(after, 540.0) - at(before, 540.0)) < 0.1

    def test_street_flat_holds_the_street_only(self, transformer):
        street, track = self._both(transformer)
        _, stats = build_road_bed(
            _hillside(), _collection(street, track), transformer, CELL,
        )
        flat, street_flat = stats["flat"], stats["street_flat"]
        assert street_flat.any() and flat.sum() > street_flat.sum()
        assert not (street_flat & ~flat).any()
        x, _ = _grid()
        assert np.abs(x[street_flat] - 500.0).max() <= 4.0 + ROAD_BED_MARGIN_M + CELL


def _steep():
    """30 % up to the east: 3.6 m between two lines 12 m apart."""
    x, _ = _grid()
    return 50.0 + 0.30 * x


class TestSteepGround:
    """Roads that are near each other on the map and far apart in height.

    The first version took a road's height from every centre line within
    20 m in plan, weighted by class. On a town on a hillside that moved
    centre lines by up to 10 m: a driveway below a main road was lifted to
    it, the two legs of a switchback were pulled together. A road's height
    is its own; it shares one only where it shares a point of the network.
    """

    def _along(self, terrain, x, z_from=240, z_to=560):
        zs = np.arange(z_from, z_to, 1.0)
        return sample_surface_local(terrain, np.full_like(zs, x), zs, SIZE)

    def test_the_two_legs_of_a_switchback_keep_their_own_heights(self, transformer):
        up = [(500.0, float(z)) for z in range(200, 601, 8)]
        turn = [(503.0, 605.0), (506.0, 607.0), (509.0, 605.0)]
        down = [(512.0, float(z)) for z in range(600, 199, -8)]
        road = _road(transformer, up + turn + down)
        before = _steep()
        assert abs((self._along(before, 512.0) - self._along(before, 500.0)).mean() - 3.6) < 0.01
        after, stats = build_road_bed(before, _collection(road), transformer, CELL)
        for x in (500.0, 512.0):
            assert np.abs(self._along(after, x) - self._along(before, x)).max() < 0.05
        # The turn itself climbs 3.6 m in 17 m of road and is rounded off.
        assert stats["centreline_max_change_m"] < 0.5
        # Each leg is level across what is built of it on its outer side. The
        # inner sides are 4 m from one centre line and 8 m from the other:
        # two 8 m roads 12 m apart share that ground.
        assert np.abs(self._along(after, 496.0) - self._along(after, 500.0)).max() < 0.03
        assert np.abs(self._along(after, 516.0) - self._along(after, 512.0)).max() < 0.03

    def test_a_driveway_beside_a_main_road_is_not_lifted_to_it(self, transformer):
        """Unconnected, 14 m apart, 4.2 m apart in height, five classes apart."""
        main = _north_south(transformer, x=500.0, highway="primary")
        drive = _north_south(transformer, x=514.0, highway="service", width=3.5)
        # #323: the driveway is built at its own 3.5 m, not the prefab's 8 m.
        assert feature_built_width_m(main) == 8.0 and feature_built_width_m(drive) == 3.5
        before = _steep()
        after, stats = build_road_bed(before, _collection(main, drive), transformer, CELL)
        assert stats["roads"] == 2
        for x in (500.0, 514.0):
            assert np.abs(self._along(after, x) - self._along(before, x)).max() < 0.05
        assert stats["centreline_max_change_m"] < 0.05
        # Both are level across their built width.
        for x, half in ((500.0, 4.0), (514.0, 1.75)):
            for offset in (-half, half):
                assert np.abs(_cross_section(after, x, offset, 240, 560)).max() < 0.03

    def test_a_bend_on_a_grade_is_level_across(self, transformer):
        """A cell beside a bend takes the height of the nearest point of the
        centre line, not an average of the road before and after the bend."""
        angle = np.radians(np.arange(0, 91, 3))
        arc = [(500.0 + 60.0 * np.cos(a), 400.0 + 60.0 * np.sin(a)) for a in angle]
        approach = [(560.0, float(z)) for z in range(200, 400, 8)]
        road = _road(transformer, approach + arc)
        x, z = _grid()
        before = 50.0 + 0.10 * x + 0.10 * z          # 10 to 14 % along the bend
        after, _ = build_road_bed(before, _collection(road), transformer, CELL)
        for a in np.radians(np.arange(6, 85, 2)):
            centre = sample_surface_local(
                after, 500.0 + 60.0 * np.cos(a), 400.0 + 60.0 * np.sin(a), SIZE)
            for radius in (56.0, 64.0):
                edge = sample_surface_local(
                    after, 500.0 + radius * np.cos(a), 400.0 + radius * np.sin(a), SIZE)
                # 6 mm here; the averaging first version left 5 cm.
                assert abs(float(edge) - float(centre)) < 0.02

    def test_roads_that_share_a_point_share_a_height_there(self, transformer):
        """A side road ends on a vertex of the street, on a bump the street's
        own smoothing rounds off. The side road starts from the street's
        height, not from the top of the bump."""
        from services.road_bed import _join_at_junctions, _pieces

        street = _north_south(transformer)
        side = _road(
            transformer, [(500.0 - d, 380.0) for d in range(0, 200, 8)],
            highway="service", width=3.5,
        )
        x, z = _grid()
        before = 50.0 + 1.5 * np.exp(-((x - 500.0) ** 2 + (z - 380.0) ** 2) / (2 * 4.0 ** 2))
        pieces = _pieces(_collection(street, side), transformer, before, None, CELL)
        assert len(pieces) == 2
        at = lambda piece, s: float(np.interp(s, piece.s, piece.profile))
        assert at(pieces[1], 0.0) - at(pieces[0], 280.0) > 0.4      # apart before
        street_before = at(pieces[0], 280.0)
        _join_at_junctions(pieces)
        assert abs(at(pieces[1], 0.0) - at(pieces[0], 280.0)) < 0.01
        assert at(pieces[0], 280.0) == pytest.approx(street_before)   # the street's
        # ...and 15 m on the side road is back on its own profile.
        assert abs(at(pieces[1], 40.0) - 50.0) < 0.01

    def test_the_ground_shows_the_shared_height(self, transformer):
        """The same junction through ``build_road_bed``. The side road keeps
        the street's height (50.93) across the street's level bed (6 m,
        #662) and comes down from there: 10 m up the side road the ground is
        the eased profile's (50.48), under the street's height and with no
        step down to the bump's own flank (50.29 without the join)."""
        from services.road_bed import _join_at_junctions, _pieces

        street = _north_south(transformer)
        side = _road(
            transformer, [(500.0 - d, 380.0) for d in range(0, 200, 8)],
            highway="service", width=3.5,
        )
        x, z = _grid()
        before = 50.0 + 1.5 * np.exp(-((x - 500.0) ** 2 + (z - 380.0) ** 2) / (2 * 4.0 ** 2))
        after, _ = build_road_bed(before, _collection(street, side), transformer, CELL)
        pieces = _pieces(_collection(street, side), transformer, before, None, CELL)
        _join_at_junctions(pieces)
        shared = float(np.interp(280.0, pieces[0].s, pieces[0].profile))
        ground = lambda d: float(sample_surface_local(after, 500.0 - d, 380.0, SIZE))
        assert abs(ground(0.0) - shared) < 0.01
        assert abs(ground(5.0) - shared) < 0.01                    # on the street's bed
        eased = float(np.interp(10.0, pieces[1].s, pieces[1].profile))
        assert abs(ground(10.0) - eased) < 0.03
        assert 0.3 < shared - ground(10.0) < 0.6
        # ...and no steeper than 17 % anywhere on the way down (the bump is
        # 1.5 m high): node-eased, the shoulder's 4 m fell 0.75 m.
        along = np.array([ground(d) for d in np.arange(0.0, 30.0, 1.0)])
        assert ((along[:-4] - along[4:]) / 4.0).max() < 0.17

    def test_the_bed_says_how_many_junctions_it_joined_and_what_it_left_out(self, transformer):
        """Both were silent: a network that delivers no shared points, or no
        bridge tags, would give a bed that looks the same in the log."""
        street = _road(transformer, [(500.0, float(z)) for z in range(200, 601, 8)])
        side = _road(transformer, [(500.0 + d, 400.0) for d in range(0, 201, 8)], highway="service")
        apart = _road(transformer, [(300.0 + d, 700.0) for d in range(0, 101, 8)], highway="service")
        bridge = _road(transformer, [(700.0, float(z)) for z in range(600, 701, 8)], bridge="yes")
        _, stats = build_road_bed(_steep(), _collection(street, side, apart, bridge), transformer, CELL)
        assert stats["roads"] == 3
        assert stats["junctions_joined"] == 1
        assert stats["structures_skipped"] == 1
        _, stats = build_road_bed(_steep(), _collection(street, apart), transformer, CELL)
        assert stats["junctions_joined"] == 0 and stats["structures_skipped"] == 0

    def test_two_streets_of_one_class_meet_in_the_middle(self, transformer):
        from services.road_bed import _join_at_junctions, _pieces

        street = _north_south(transformer)
        other = _road(transformer, [(500.0 - d, 380.0) for d in range(0, 200, 8)])
        x, z = _grid()
        before = 50.0 + 1.5 * np.exp(-((x - 500.0) ** 2 + (z - 380.0) ** 2) / (2 * 4.0 ** 2))
        pieces = _pieces(_collection(street, other), transformer, before, None, CELL)
        at = lambda piece, s: float(np.interp(s, piece.s, piece.profile))
        a, b = at(pieces[0], 280.0), at(pieces[1], 0.0)
        _join_at_junctions(pieces)
        assert abs(at(pieces[0], 280.0) - at(pieces[1], 0.0)) < 0.01
        assert min(a, b) < at(pieces[0], 280.0) < max(a, b)


PACK_HOUSE = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"     # 0.15 m of foundation
DEEP_HOUSE = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01.et"     # 4.9 m
GARAGE = "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et"   # 2.6 m


def _house(transformer, x, z, prefab=PACK_HOUSE):
    lon, lat = transformer.local_to_wgs84(x, z)
    return {"center": [lon, lat], "enfusion_prefab": prefab, "rotation_deg": 0.0,
            "building_type": "house", "name": "", "osm_id": 1}


class TestBuildingsKeepTheirGround:
    """The bed is cut before the plots are levelled (#309). A house the bed
    would undermine, or whose plot has to be levelled, keeps its ground."""

    def _masks(self, transformer, *houses):
        from services.building_pads import building_ground_masks

        masks = building_ground_masks(list(houses), transformer, (N, N), CELL)
        assert masks is not None
        under, apron = masks
        assert under.any() and apron.sum() > under.sum() and not (under & ~apron).any()
        return under, apron

    def test_a_driveway_is_level_over_its_carriageway_on_the_plot(self, transformer):
        """Its box is 5.4 m wide to each side, the apron 3 m more: the bed of
        a driveway 12 m away reaches 10 m and would cut into both. The house
        keeps the ground it stands on; on the apron the driveway is level
        across its whole bed, as a street is (#722: since #712 no pad levels
        a built road, so a driveway left off the apron stayed on natural
        ground beside the plot), and its shoulder stops there."""
        # Built 8 m wide, as that driveway was before #323: the bed has to
        # reach across the garage for the rounds to matter.
        drive = _north_south(transformer, x=500.0, highway="service", width=8.0)
        house = _house(transformer, 512.0, 500.0)
        under, apron = self._masks(transformer, house)
        before = _hillside()
        free, _ = build_road_bed(before, _collection(drive), transformer, CELL)
        assert not np.array_equal(free[apron], before[apron])        # the control
        after, stats = build_road_bed(
            before, _collection(drive), transformer, CELL, building_masks=(under, apron),
        )
        x, z = _grid()
        assert np.array_equal(after[under], before[under])
        reach = 8.0 / 2.0 + ROAD_BED_MARGIN_M
        carriageway = apron & ~under & (np.abs(x - 500.0) <= reach - 1e-6)
        assert carriageway.any() and stats["flat"][carriageway].all()
        assert np.allclose(after[carriageway], free[carriageway])
        beyond = apron & ~under & (np.abs(x - 500.0) > reach + 1e-6)
        assert np.array_equal(after[beyond], before[beyond])
        assert not (stats["flat"] & (under | beyond)).any()
        assert not stats["street_flat"].any()
        # Away from the house the bed is what it was.
        elsewhere = np.abs(z - 500.0) > 40.0
        assert np.array_equal(after[elsewhere], free[elsewhere])

    @staticmethod
    def _road_x_722(z):
        return 480.7 + 0.03 * (z - 100.0)

    @staticmethod
    def _house_722(transformer):
        return _house(transformer, TestBuildingsKeepTheirGround._road_x_722(500.0) + 2.25 + 3.4 + 5.4, 500.0)

    @staticmethod
    def _oblique_edges(transformer, building_masks=None):
        """#722 (SW_016 on SE_59N_15E): a 4.5 m service way across the
        hillside, off the vertex grid and at an angle, with a pack house
        whose apron reaches over the way's east edge (its box 3.4 m from
        it). The ground at both edges minus the ground on the centre line,
        at every metre beside the house, and whether the house kept the
        ground it stands on."""
        road_x = TestBuildingsKeepTheirGround._road_x_722
        drive = _road(transformer, [(road_x(z), z) for z in range(100, 925, 8)],
                      highway="service", surface="gravel", width=4.5)
        assert abs(_built_width(drive) - 4.5) < 1e-9
        house = TestBuildingsKeepTheirGround._house_722(transformer)
        masks = TestBuildingsKeepTheirGround._masks(None, transformer, house)
        before = _hillside()
        after, _ = build_road_bed(before, _collection(drive), transformer, CELL,
                                  building_masks=masks if building_masks is None else building_masks)
        under, apron = masks
        zs = np.arange(470.0, 531.0, 1.0)
        xs = road_x(zs)
        # The way's normal: (1, -0.03) / |.|, east.
        n = np.array([1.0, -0.03]) / math.hypot(1.0, 0.03)
        centre = sample_surface_local(after, xs, zs, SIZE)
        tilt = []
        for side in (-1.0, 1.0):
            ex, ez = xs + side * 2.25 * n[0], zs + side * 2.25 * n[1]
            tilt.append(sample_surface_local(after, ex, ez, SIZE) - centre)
        # Beside the house: the east edge's next vertex east is on its apron
        # (not under its box: a road edge within a cell of a wall cannot be
        # level on a 2 m grid, and the house keeps that ground).
        col = np.ceil((xs + 2.25 * n[0]) / CELL).astype(int)
        row = (N - 1) - np.round((zs + 2.25 * n[1]) / CELL).astype(int)
        beside = apron[row, col] & ~under[row, col] & ~under[row - 1, col] & ~under[row + 1, col]
        assert beside.sum() >= 10
        return np.array(tilt)[:, beside], np.array_equal(after[under], before[under])

    def test_a_driveway_beside_a_plot_is_level_to_its_edges_722(self, transformer):
        """#722: the driveway is level across its built width beside the
        house too (the ground at each edge within 5 cm of the centre line),
        and the house keeps its ground."""
        tilt, kept = self._oblique_edges(transformer)
        assert kept
        assert np.abs(tilt).max() < 0.05, np.abs(tilt).max()

    def test_the_driveway_control_722(self, transformer):
        """The control: a driveway kept off the whole apron, as before
        #722, meets the hillside at its east edge, a step of more than
        0.3 m (0.87 m on the map)."""
        from services.building_pads import building_ground_masks

        house = self._house_722(transformer)
        under, apron = building_ground_masks([house], transformer, (N, N), CELL)
        # The whole apron kept: what a driveway saw before #722.
        tilt, kept = self._oblique_edges(transformer, (apron, apron))
        assert kept
        assert tilt[1].max() > 0.3, tilt[1].max()

    def test_a_street_is_level_up_to_the_wall(self, transformer):
        """A street keeps its whole bed, 6 m to each side, on the apron; it
        stops at the building, and its shoulder stops at the apron."""
        street = _north_south(transformer, x=500.0)
        house = _house(transformer, 510.0, 500.0)        # box from x = 504.6
        under, apron = self._masks(transformer, house)
        before = _hillside()
        after, stats = build_road_bed(
            before, _collection(street), transformer, CELL, building_masks=(under, apron),
        )
        x, _ = _grid()
        assert np.array_equal(after[under], before[under])
        # (The vertex column at exactly 6 m is on the limit: left out.)
        bed_on_apron = apron & ~under & (np.abs(x - 500.0) < 5.0)
        assert bed_on_apron.any() and stats["street_flat"][bed_on_apron].all()
        assert not np.array_equal(after[bed_on_apron], before[bed_on_apron])
        shoulder_on_apron = apron & ~under & (np.abs(x - 500.0) > 7.0)
        assert shoulder_on_apron.any()
        assert np.array_equal(after[shoulder_on_apron], before[shoulder_on_apron])
        assert not (stats["street_flat"] & under).any()

    def test_which_buildings_need_their_ground(self, transformer):
        from services.building_pads import buildings_needing_their_ground

        x, z = _grid()
        level = np.full((N, N), 50.0)
        pack, deep = _house(transformer, 300.0, 300.0), _house(transformer, 600.0, 600.0, DEEP_HOUSE)
        # Seated on level ground with a road nowhere near: neither.
        assert buildings_needing_their_ground(level, level, [pack, deep], transformer, CELL) == []
        # A cut of 1 m through both boxes: the pack house is undermined, the
        # villa has 4.9 m of foundation and is not. (The villa's cut stays
        # clear of the vertices its origin is read from: see below.)
        cut = level.copy()
        cut[(np.abs(x - 303.0) < 2.5) | (np.abs(x - 605.0) < 2.5)] -= 1.0
        assert buildings_needing_their_ground(level, cut, [pack, deep], transformer, CELL) == [pack]
        # #540: a cut under the villa's origin sinks the whole villa with it,
        # and the uncut ground in its box comes up through its floor.
        sunk = level.copy()
        sunk[np.abs(x - 603.0) < 2.5] -= 1.0
        assert buildings_needing_their_ground(level, sunk, [deep], transformer, CELL) == [deep]
        # A plot that has to be levelled anyway keeps its ground too, whatever
        # the bed does to it. (The slope rises into the villa's floor too, but
        # the bed does not make that worse: its pad comes after the bed, #540.)
        slope = 50.0 + 0.10 * x
        assert buildings_needing_their_ground(slope, slope, [pack, deep], transformer, CELL) == [pack]
        # Nothing to place, nothing to keep.
        assert buildings_needing_their_ground(level, cut, [], transformer, CELL) == []

    def test_the_step_lays_the_bed_around_the_houses_that_need_it(self, transformer):
        from services import heightmap_generator as hg
        from services.building_pads import building_ground_masks

        class _Job:
            degradations: list = []

            def add_log(self, *args, **kwargs):
                pass

        drive = _north_south(transformer, x=500.0, highway="service", width=3.5)
        pack, deep = _house(transformer, 512.0, 500.0), _house(transformer, 514.0, 700.0, DEEP_HOUSE)
        terrain = _hillside()
        out, stats, _, _, _, _ = hg._road_bed_step(
            terrain, _collection(drive), transformer, CELL, None, _Job(),
            buildings=[pack, deep],
        )
        assert stats["buildings_kept_their_ground"] == 1
        _, pack_apron = building_ground_masks([pack], transformer, (N, N), CELL)
        deep_under, _ = building_ground_masks([deep], transformer, (N, N), CELL)
        assert np.array_equal(out[pack_apron], terrain[pack_apron])
        assert not np.array_equal(out[deep_under], terrain[deep_under])

    def test_a_pack_house_keeps_the_ground_of_its_base_game_replacement(
        self, transformer, monkeypatch,
    ):
        """A pack house whose plot cannot be levelled ships as the base game
        building for the same footprint, and that box is another size
        (Lillehammer: two such houses ended with more open ground)."""
        from services import building_pads

        pack = _house(transformer, 500.0, 500.0)
        pack.update(prefab_category="Building_Residential", footprint_bbox_m2=200.0,
                    footprint_box_m=[16.0, 12.5], footprint_bearing_deg=0.0)
        swapped = dict(pack)
        assert building_pads._fall_back_to_base(swapped)
        assert swapped["enfusion_prefab"] != pack["enfusion_prefab"]
        under = lambda house: building_pads.building_ground_masks(
            [house], transformer, (N, N), CELL,
        )[0]
        both, its_own = under(pack), under(swapped)
        monkeypatch.setattr(building_pads, "_fall_back_to_base", lambda building: False)
        pack_only = under(pack)
        assert (its_own & ~pack_only).any()            # the control: the boxes differ
        assert np.array_equal(both, its_own | pack_only)
        assert "object_pack_fallback" not in pack      # asking does not swap it

    def test_the_bed_is_laid_again_until_it_harms_no_building(self, transformer, monkeypatch):
        """Lillehammer, a garage with 2.6 m of foundation: on its own the bed
        raised all of its ground together and did no harm. Once the house
        beside it kept its ground, the bed stopped half way across the garage
        and lifted it off the other half."""
        from services import heightmap_generator as hg
        from services.building_pads import building_ground_masks, buildings_needing_their_ground

        class _Job:
            degradations: list = []

            def add_log(self, *args, **kwargs):
                pass

        x, _ = _grid()
        terrain = 50.0 + 0.45 * x                      # the garage is on the fill side
        # Built 8 m wide, as that driveway was before #323: the bed has to
        # reach across the garage for the rounds to matter.
        drive = _north_south(transformer, x=500.0, highway="service", width=8.0)
        house = _house(transformer, 486.0, 500.0)      # its apron reaches x = 494
        garage = _house(transformer, 496.0, 500.0, GARAGE)
        houses = [house, garage]
        garage_under, _ = building_ground_masks([garage], transformer, (N, N), CELL)

        def step():
            out, stats, _, _, _, _ = hg._road_bed_step(
                terrain, _collection(drive), transformer, CELL, None, _Job(), buildings=houses,
            )
            return out, stats

        # The control: one round keeps the house's ground only, and the
        # garage is worse off than on the natural terrain.
        monkeypatch.setattr(hg, "_ROAD_BED_BUILDING_ROUNDS", 1)
        out, stats = step()
        assert stats["buildings_kept_their_ground"] == 1
        assert garage in buildings_needing_their_ground(terrain, out, [garage], transformer, CELL)

        monkeypatch.undo()
        assert hg._ROAD_BED_BUILDING_ROUNDS > 1
        out, stats = step()
        assert stats["buildings_kept_their_ground"] == 2
        assert np.array_equal(out[garage_under], terrain[garage_under])
        assert buildings_needing_their_ground(terrain, out, [garage], transformer, CELL) == []
        # The garage alone needs nothing kept: the bed moves its ground as one.
        houses = [garage]
        _, stats = step()
        assert stats["buildings_kept_their_ground"] == 0


class TestWhatIsLeftAlone:
    def test_water_keeps_its_height(self, transformer):
        """A carved stream across the road: the bed must not dam it."""
        before = _hillside()
        _, z = _grid()
        stream = np.abs(z - 500.0) <= 4.0
        before = before.copy()
        before[stream] -= 2.0
        after, stats = build_road_bed(
            before, _collection(_north_south(transformer)), transformer, CELL,
            protect_mask=stream,
        )
        assert stats is not None
        assert stream.sum() > 1000
        assert np.array_equal(after[stream], before[stream])
        banks = np.abs(z - 500.0) <= 4.0 + 6.0
        assert np.array_equal(after[banks], before[banks])
        assert not stats["flat"][banks].any()
        # Away from the stream the bed is there as usual.
        assert np.abs(_cross_section(after, 500.0, 4.0, 140, 440)).max() < 0.03
        # Between the two it comes in over two cells: a third, then two
        # thirds of the way from the natural cross fall to level.
        fall = lambda terrain, at_z: float(
            sample_surface_local(terrain, 504.0, at_z, SIZE)
            - sample_surface_local(terrain, 496.0, at_z, SIZE)
        )
        assert fall(before, 512.0) > 1.0
        assert fall(after, 512.0) == pytest.approx(fall(before, 512.0) * 2 / 3, abs=0.05)
        assert fall(after, 514.0) == pytest.approx(fall(before, 514.0) * 1 / 3, abs=0.05)
        assert abs(fall(after, 516.0)) < 0.03

    @pytest.mark.parametrize("tag", ["bridge", "tunnel"])
    def test_a_bridge_or_tunnel_gets_no_bed(self, transformer, tag):
        terrain = _hillside()
        structure = _north_south(transformer, **{tag: "yes"})
        out, stats = build_road_bed(terrain, _collection(structure), transformer, CELL)
        assert out is terrain and stats is None
        # "no" is not a structure.
        ground = _north_south(transformer, **{tag: "no"})
        _, stats = build_road_bed(terrain, _collection(ground), transformer, CELL)
        assert stats is not None and stats["roads"] == 1


class TestHeightmapStep:
    def _step(self, transformer, roads, monkeypatch=None, fail=False):
        from services import heightmap_generator as hg

        logs = []

        class _Job:
            degradations: list = []

            def add_log(self, message, level="info"):
                logs.append((level, message))

        job = _Job()
        job.degradations = []
        if fail:
            import services.road_bed as road_bed

            def _boom(*args, **kwargs):
                raise RuntimeError("boom")

            monkeypatch.setattr(road_bed, "build_road_bed", _boom)
        terrain = _hillside()
        return terrain, hg._road_bed_step(terrain, roads, transformer, CELL, None, job), logs, job

    def test_step_returns_bed_masks_and_plain_stats(self, transformer):
        terrain, (out, stats, flat, street_flat, _, _), logs, _ = self._step(
            transformer, _collection(_north_south(transformer)),
        )
        assert out is not terrain
        assert flat.dtype == bool and flat.any() and street_flat.any()
        assert "flat" not in stats and "street_flat" not in stats
        import json
        json.dumps(stats)                      # goes into metadata.json
        assert any("Levelled the ground under 1 roads" in m for _, m in logs)

    def test_raw_osm_roads_are_classified_on_the_way_in(self, transformer):
        raw = _north_south(transformer)
        del raw["properties"][ROAD_SURFACE_PROP]
        del raw["properties"][ROAD_WIDTH_PROP]
        _, (_, stats, flat, _, _, _), _, _ = self._step(transformer, _collection(raw))
        assert stats is not None and flat.any()

    def test_a_failure_leaves_the_terrain_and_flags_the_run(self, transformer, monkeypatch):
        terrain, (out, stats, flat, street_flat, _, _), logs, job = self._step(
            transformer, _collection(_north_south(transformer)), monkeypatch, fail=True,
        )
        assert out is terrain and stats is None and flat is None and street_flat is None
        assert any(level == "warning" for level, _ in logs)
        from services.degraded_run import _CATALOGUE
        assert "road_bed_unavailable" in _CATALOGUE


# ---------------------------------------------------------------------------
# The surface the engine draws, and the heights read from it
# ---------------------------------------------------------------------------

class TestSampleSurface:
    def test_exact_on_a_plane(self):
        rows, cols = np.mgrid[0:9, 0:9].astype(np.float64)
        plane = 3.0 + 0.7 * cols - 0.4 * rows
        col = np.array([0.0, 0.25, 3.5, 7.99, 8.0])
        row = np.array([0.0, 0.75, 2.1, 6.5, 8.0])
        assert np.allclose(sample_surface(plane, col, row), 3.0 + 0.7 * col - 0.4 * row)

    def test_cells_split_on_the_nw_se_diagonal(self):
        # One cell, only its south-east corner raised. Its centre lies on the
        # NW-SE diagonal, half way up: 0.5. Bilinear says 0.25, the other
        # diagonal 0.
        cell = np.array([[0.0, 0.0], [0.0, 1.0]])
        assert sample_surface(cell, 0.5, 0.5) == pytest.approx(0.5)
        # North-east triangle (NW, NE, SE) and south-west triangle (NW, SW, SE).
        assert sample_surface(cell, 0.75, 0.25) == pytest.approx(0.25)
        assert sample_surface(cell, 0.25, 0.75) == pytest.approx(0.25)
        # And the mirror case, the north-east corner raised: flat 0 along the
        # diagonal, where the other split would give 0.5.
        other = np.array([[0.0, 1.0], [0.0, 0.0]])
        assert sample_surface(other, 0.5, 0.5) == pytest.approx(0.0)

    def test_clamped_outside_the_raster(self):
        plane = np.arange(9.0).reshape(3, 3)
        assert sample_surface(plane, -5.0, -5.0) == plane[0, 0]
        assert sample_surface(plane, 50.0, 50.0) == plane[2, 2]


class TestSplineHeights:
    def test_height_is_read_at_the_point_not_at_a_vertex(self, transformer):
        """A point a metre from the vertices on a 20 % slope. Reading the
        south-west vertex, as before #317, is 0.25 m off here."""
        x, z = _grid()
        slope = 10.0 + 0.20 * x + 0.05 * z
        lon, lat = transformer.local_to_wgs84(501.0, 301.0)
        point = transformer.transform_points(
            [{"x": lon, "y": lat, "z": 0}], elevation_array=slope,
        )[0]
        assert point["x"] == pytest.approx(501.0, abs=0.01)
        assert point["z"] == pytest.approx(301.0, abs=0.01)
        assert point["y"] == pytest.approx(10.0 + 0.20 * 501.0 + 0.05 * 301.0, abs=0.005)
        vertex = 10.0 + 0.20 * 500.0 + 0.05 * 300.0
        assert abs(point["y"] - vertex) > 0.2

    def test_no_elevation_array_still_gives_zero(self, transformer):
        lon, lat = transformer.local_to_wgs84(10.0, 10.0)
        assert transformer.transform_points([{"x": lon, "y": lat, "z": 0}])[0]["y"] == 0.0

    def test_array_conversion_matches_the_scalar_one(self, transformer):
        lons = np.array([16.001, 16.01, 16.019])
        lats = np.array([59.001, 59.005, 59.009])
        xs, zs = transformer.wgs84_to_local_arrays(lons, lats)
        for lon, lat, x, z in zip(lons, lats, xs, zs):
            assert transformer.wgs84_to_local(lon, lat) == pytest.approx((x, z), abs=1e-6)

    def test_the_spline_lies_in_its_bed(self, transformer):
        """The whole chain: bed, then spline heights read from the same
        raster. The ground at the road's edge is where the spline is."""
        road = _north_south(transformer)
        after, _ = build_road_bed(_hillside(), _collection(road), transformer, CELL)
        points = transformer.transform_points(
            [{"x": c[0], "y": c[1], "z": 0} for c in road["geometry"]["coordinates"]],
            elevation_array=after,
        )
        inner = [p for p in points if 140 < p["z"] < 880]
        assert len(inner) > 50
        for p in inner:
            for side in (-4.0, 4.0):
                ground = float(sample_surface_local(after, p["x"] + side, p["z"], SIZE))
                assert abs(ground - p["y"]) < 0.03

    def test_vertical_tolerance_is_near_the_height_step(self):
        assert ROAD_VERTICAL_TOLERANCE_M <= 0.05


# ---------------------------------------------------------------------------
# The road that is built
# ---------------------------------------------------------------------------

class TestBuiltWidth:
    def test_every_known_prefab_has_a_measured_width(self):
        assert KNOWN_ROAD_PREFABS
        assert set(ROAD_PREFAB_GEOMETRY) >= set(KNOWN_ROAD_PREFABS)
        for name in KNOWN_ROAD_PREFABS:
            if name.startswith("RG_Runway_"):
                continue
            assert 1.0 < road_built_width_m(name) <= 12.0

    def test_runways_read_from_the_game(self):
        # #390: RoadWidth of Prefabs/WEGenerators/Roads/Concrete/RG_Runway_*.et.
        runways = {n for n in KNOWN_ROAD_PREFABS if n.startswith("RG_Runway_")}
        assert runways == {"RG_Runway_20m", "RG_Runway_40m", "RG_Runway_60m"}
        for name in runways:
            assert road_built_width_m(name) == float(name[len("RG_Runway_"):-1])

    def test_values_read_from_the_game(self):
        # RoadWidth in data007.pak, game 1.9.0.37.
        assert road_built_width_m("RG_Road_Asphalt_E_01_DashedLine") == 12.0
        assert road_built_width_m("RG_Road_Asphalt_E_01_Narrow") == 8.0
        assert road_built_width_m("RG_Road_Asphalt_E_03") == 8.0
        assert road_built_width_m("RG_Road_Forest_01") == 4.5
        assert road_built_width_m("RG_TrailDirt_01") == 1.75

    def test_asphalt_defaults_get_the_12_m_road_only_when_wide(self):
        asphalt = {
            highway: row for highway, row in OSM_ROAD_TAGS.items()
            if row["surface"] == "asphalt"
        }
        assert len(asphalt) >= 15
        wide = 0
        for highway, row in asphalt.items():
            prefab = select_road_prefab(highway, "asphalt", row["width"])
            assert prefab == row["enfusion_prefab"], highway   # the table is already right
            built = road_built_width_m(prefab)
            if row["width"] >= ROAD_ASPHALT_MAIN_MIN_WIDTH_M:
                assert built == 12.0, highway
                wide += 1
            else:
                assert built == 8.0, highway
        assert wide >= 2                          # motorway and trunk

    def test_a_residential_street_is_not_built_12_m_wide(self):
        # Before #317: RG_Road_Asphalt_E_01_DashedLine, 12 m.
        assert road_built_width_m(select_road_prefab("residential", "asphalt", 5.0)) == 8.0
        assert road_built_width_m(select_road_prefab("unclassified", "asphalt", 4.0)) == 8.0
        # ...and a motorway is not built 8 m wide.
        assert road_built_width_m(select_road_prefab("motorway", "asphalt", 14.0)) == 12.0

    def test_a_width_tag_moves_the_road_between_the_two(self):
        assert road_built_width_m(select_road_prefab("residential", "asphalt", 12.0)) == 12.0
        assert road_built_width_m(select_road_prefab("motorway", "asphalt", 6.0)) == 8.0
        assert road_built_width_m(select_road_prefab("primary", "asphalt", 10.5)) == 12.0

    def test_other_surfaces_keep_their_prefab(self):
        # The choices of #266 are not touched by the asphalt rule.
        assert select_road_prefab("residential", "gravel", 5.0) == "RG_Road_Forest_01"
        assert select_road_prefab("track", "gravel", 3.0) == "RG_TrailGravel_01"
        assert select_road_prefab("path", "dirt", 1.5) == "RG_TrailDirt_01"
        for prefab in ("RG_Road_Forest_01", "RG_TrailGravel_01", "RG_TrailDirt_01"):
            assert PREFAB_SURFACE[prefab] != "asphalt"

    def test_half_width_in_cells(self):
        # A line 2 n + 1 cells wide reaches n + 0.5 cells.
        assert half_width_px(1.75, 2.0) == 0
        assert half_width_px(4.5, 2.0) == 1
        assert half_width_px(8.0, 2.0) == 2
        assert half_width_px(12.0, 2.0) == 3
        assert half_width_px(8.0, 2.0, extra_m=2.0) == 3
        for width in (1.75, 4.0, 4.5, 8.0, 12.0):
            assert (half_width_px(width, 2.0) + 0.5) * 2.0 >= width / 2.0


class TestOneNetworkForBedPaintAndSpline:
    def _osm(self, transformer):
        def way(points, osm_id, highway):
            return {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points],
                },
                "properties": {"osm_id": osm_id, "highway": highway, "name": "Storgatan"},
            }
        return _collection(
            way([(100.0, 500.0), (300.0, 500.0)], 1, "residential"),
            way([(300.0, 500.0), (600.0, 500.0)], 2, "residential"),
        )

    def test_build_network_stitches_classifies_and_flags(self, transformer):
        network = build_network(self._osm(transformer), None, "SE")
        assert network[ROAD_NETWORK_FLAG] is True
        assert len(network["features"]) == 1               # two ways, one road
        props = network["features"][0]["properties"]
        assert props[ROAD_SURFACE_PROP] == "asphalt" and props[ROAD_WIDTH_PROP] == 5
        assert len(network["features"][0]["geometry"]["coordinates"]) > 40   # densified

    def test_process_roads_uses_the_network_as_it_is(self, transformer):
        network = build_network(self._osm(transformer), None, "SE")
        result = process_roads(network, "SE")
        assert len(result["roads"]) == 1
        road = result["roads"][0]
        coords = network["features"][0]["geometry"]["coordinates"]
        assert [(p["x"], p["y"]) for p in road["spline_points"]] == [
            (c[0], c[1]) for c in coords
        ]
        assert road["width_m"] == 5
        assert road["enfusion_prefab"] == "RG_Road_Asphalt_E_01_Narrow"
        # #323: built at its own 5 m, which is what the bed and paint read.
        assert road["built_width_m"] == 5.0
        assert road["built_width_m"] == feature_built_width_m(network["features"][0])

    def test_same_result_as_processing_the_raw_ways(self, transformer):
        via_network = process_roads(build_network(self._osm(transformer), None, "SE"), "SE")
        direct = process_roads(self._osm(transformer), "SE")
        assert via_network["roads"] == direct["roads"]


# ---------------------------------------------------------------------------
# Road paint
# ---------------------------------------------------------------------------

class TestRoadPaint:
    def test_full_weight_on_the_road_and_a_fade_outside(self):
        mask = np.zeros((9, 20), dtype=bool)
        mask[3:6, :] = True                        # a road three cells wide
        paint = road_paint_mask(mask)
        assert paint.dtype == np.float32
        assert np.all(paint[3:6, :] == 1.0)        # every cell of the road
        assert np.all(paint[2, :] == 0.5) and np.all(paint[6, :] == 0.5)
        assert np.all(paint[:2, :] == 0.0) and np.all(paint[7:, :] == 0.0)

    def test_empty_mask(self):
        assert not road_paint_mask(np.zeros((4, 4), dtype=bool)).any()

    def test_a_street_reaches_full_weight_across_what_is_built(self, tmp_path):
        """End to end through the mask generator, on its 1 m test grid: a
        5 m residential street, built 5 m wide (#323; 8 m before), is 255
        across its 5 cells (#464: 6 where the 0.5 m margin reaches a cell
        centre) and fades over one cell to each side. On a 2 m grid it
        used to peak at 188."""
        from tests.test_surface_mask_generator import (
            _empty_collection, _road_feature, _run_and_load,
        )

        osm = {
            "roads": {
                "type": "FeatureCollection",
                "features": [_road_feature(15.001, 58.0015, 15.004, "residential")],
            },
            "water": _empty_collection(),
            "forests": _empty_collection(),
            "buildings": _empty_collection(),
            "land_use": _empty_collection(),
        }
        asphalt = _run_and_load(osm, tmp_path, "asphalt")
        assert asphalt.max() == 255
        column = asphalt[:, asphalt.shape[1] // 2]
        # #464: painted by cover, its 50 % edge ROAD_PAINT_MARGIN_M outside
        # the built edge: full weight across the 5 m built, then a cell of ramp.
        assert int((column == 255).sum()) in (5, 6)
        assert int((column > 0).sum()) <= 8


class TestThroughRoadIsSmoothedThroughItsJunctions:
    """#591: the network splits a through road at every junction a side road
    joins it at. Each half used to end on the raw ground of the junction, so
    a dip in the ground there came back in the bed as a pothole."""

    NODE = (500.0, 500.0)

    def _ground(self, depth):
        x, z = _grid()
        nx, nz = self.NODE
        return 50.0 - depth * np.exp(-((x - nx) ** 2 + (z - nz) ** 2) / (2 * 3.0 ** 2))

    def _roads(self, transformer, split, flip_south=False, flip_north=False):
        nx, nz = self.NODE
        south = [(nx, float(z)) for z in range(100, int(nz) + 1, 8)]
        north = [(nx, float(z)) for z in range(int(nz), 925, 8)]
        if split:
            # OSM ways point either way: each half may end or start here.
            south = south[::-1] if flip_south else south
            north = north[::-1] if flip_north else north
        if split:
            main = [
                _road(transformer, south, highway="tertiary"),
                _road(transformer, north, highway="tertiary"),
            ]
        else:
            main = [_road(transformer, south + north[1:], highway="tertiary")]
        side = _road(
            transformer, [(nx + d, nz) for d in range(0, 201, 8)],
            highway="residential", width=3.5,
        )
        return main + [side]

    def _dip(self, terrain):
        """The main road's centre height at the junction minus the mean of
        its heights 10 m either side."""
        nx, nz = self.NODE
        at = lambda z: float(sample_surface_local(terrain, nx, z, SIZE))
        return at(nz) - (at(nz - 10.0) + at(nz + 10.0)) / 2.0

    def test_the_fixture_has_a_dip_at_the_junction(self):
        assert self._dip(self._ground(0.6)) < -0.55

    @pytest.mark.parametrize("flip_south, flip_north", [
        (False, False), (True, False), (False, True), (True, True),
    ])
    def test_a_split_through_road_gets_no_pothole(self, transformer, flip_south, flip_north):
        before = self._ground(0.6)
        whole, _ = build_road_bed(before, _collection(*self._roads(transformer, False)), transformer, CELL)
        split, _ = build_road_bed(
            before, _collection(*self._roads(transformer, True, flip_south, flip_north)),
            transformer, CELL,
        )
        # Split the same as whole, within a centimetre, all along the road.
        zs = np.arange(300.0, 700.0, 1.0)
        xs = np.full_like(zs, self.NODE[0])
        assert np.abs(
            sample_surface_local(split, xs, zs, SIZE) - sample_surface_local(whole, xs, zs, SIZE)
        ).max() < 0.01
        # Before #591 the split road kept -0.52 m of the 0.6 m dip; whole or
        # split it now keeps -0.235 m.
        assert self._dip(split) > -0.3

    def test_the_side_road_starts_on_the_main_roads_height(self, transformer):
        from services.road_bed import _join_at_junctions, _pieces

        pieces = _pieces(_collection(*self._roads(transformer, True)), transformer,
                         self._ground(0.6), None, CELL)
        assert len(pieces) == 3
        south, north, side = pieces
        at = lambda piece, s: float(np.interp(s, piece.s, piece.profile))
        main_here = at(south, float(south.s[-1]))
        assert main_here == pytest.approx(at(north, 0.0), abs=1e-6)
        assert main_here > 50.0 - 0.4          # smoothed, not the raw 49.4
        _join_at_junctions(pieces)
        assert at(south, float(south.s[-1])) == pytest.approx(main_here)
        assert abs(at(side, 0.0) - main_here) < 0.01

    def test_a_dead_end_still_ends_on_its_own_ground(self, transformer):
        """Point reflection at a real end stays: a road that ends in the dip
        ends on the bottom of it."""
        from services.road_bed import _pieces

        nx, nz = self.NODE
        road = _road(transformer, [(nx, float(z)) for z in range(int(nz), 925, 8)],
                     highway="tertiary")
        pieces = _pieces(_collection(road), transformer, self._ground(0.6), None, CELL)
        assert float(pieces[0].profile[0]) == pytest.approx(50.0 - 0.6, abs=0.02)
