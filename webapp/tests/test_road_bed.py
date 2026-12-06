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
from services.road_bed import build_road_bed, half_width_px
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
          width=5.0, **extra):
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
        terrain, (out, stats, flat, street_flat), logs, _ = self._step(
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
        _, (_, stats, flat, _), _, _ = self._step(transformer, _collection(raw))
        assert stats is not None and flat.any()

    def test_a_failure_leaves_the_terrain_and_flags_the_run(self, transformer, monkeypatch):
        terrain, (out, stats, flat, street_flat), logs, job = self._step(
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
            assert 1.0 < road_built_width_m(name) <= 12.0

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
        assert road["built_width_m"] == 8.0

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
        5 m residential street, built 8 m wide, is 255 across 9 cells with
        one cell of fade to each side. On a 2 m grid it used to peak at 188."""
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
        assert int((column == 255).sum()) == 9
        assert int((column > 0).sum()) == 11
