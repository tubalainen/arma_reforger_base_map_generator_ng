"""
Tests for ``clip_roads_to_terrain`` and the clipped ``Reference/`` exports (#268).

``roads.layer`` has always dropped road spline vertices that fall outside the
terrain, but the four ``Reference/`` road exports were written from the
pre-clip ``process_roads`` output. On ``SE_59N_16E`` that shipped 99 of 1475
vertices (6.7%) outside a 1792 m terrain, reaching 390 m past the north edge.

Two things these tests deliberately do, because the project has been bitten by
the absence of both:

* **Presence first.** Every clipping assertion is preceded by an assertion that
  the fixture actually *has* out-of-bounds vertices. A guard test over a fixture
  that happens to be empty passes vacuously and hides the bug for years (#198).
* **A rectangular terrain.** The fixture is 1024 m on X and 2048 m on Z, and one
  vertex is out of bounds on X only while another is in bounds on Z only. A
  square terrain cannot catch an axis swap, and non-square terrain is
  first-class here (#197/#203).
"""

from __future__ import annotations

import pytest

TERRAIN_W = 1024.0   # X
TERRAIN_D = 2048.0   # Z — deliberately different from TERRAIN_W


@pytest.fixture
def transformer():
    """A real transformer over a rectangular terrain."""
    from services.coordinate_transformer import CoordinateTransformer
    # A small Swedish bbox; the CRS only has to be metric and self-consistent.
    bbox = {
        "west": 15.55447,
        "south": 59.31468,
        "east": 15.58151,
        "north": 59.32847,
    }
    return CoordinateTransformer(
        bbox=bbox,
        crs="EPSG:3006",
        terrain_size_m=(TERRAIN_W, TERRAIN_D),
    )


def _road(transformer, name, local_points, *, surface="gravel",
          highway_type="track"):
    """Build a processed-road dict whose vertices sit at given local metres."""
    spline_points = []
    for local_x, local_z in local_points:
        lon, lat = transformer.local_to_wgs84(local_x, local_z)
        spline_points.append({"x": lon, "y": lat, "z": 0})
    return {
        "osm_id": abs(hash(name)) % 1_000_000,
        "name": name,
        "highway_type": highway_type,
        "surface": surface,
        "width_m": 3.0,
        "is_bridge": False,
        "is_tunnel": False,
        "enfusion_prefab": "RG_TrailGravel_01",
        "spline_points": spline_points,
        "point_count": len(spline_points),
    }


@pytest.fixture
def road_result(transformer):
    """
    Roads with a known mix of in- and out-of-bounds vertices.

    * ``inside``       — wholly inside; must survive untouched.
    * ``crosser``      — leaves the terrain to the north (z > 2048) and returns.
    * ``axis_probe``   — one vertex outside on X only (x=1500 > 1024) and one
                         inside on Z only (z=1500 < 2048). Swap the axes and
                         exactly one of those two assertions flips.
    * ``outside``      — wholly outside; must be dropped entirely.
    """
    from services.road_processor import build_road_stats
    roads = [
        _road(transformer, "inside", [(10, 10), (500, 500), (900, 1900)]),
        _road(transformer, "crosser", [(100, 1000), (200, 2500), (300, 3000),
                                       (400, 1500)]),
        _road(transformer, "axis_probe", [(500, 1500), (1500, 500), (600, 600)],
              surface="dirt", highway_type="path"),
        _road(transformer, "outside", [(5000, 5000), (6000, 6000)],
              surface="asphalt", highway_type="service"),
    ]
    return {"roads": roads, "stats": build_road_stats(roads)}


def _local_coords(transformer, road):
    return [transformer.wgs84_to_local(p["x"], p["y"])
            for p in road["spline_points"]]


def _out_of_bounds(x, z, margin):
    return not (-margin <= x <= TERRAIN_W + margin
                and -margin <= z <= TERRAIN_D + margin)


class TestFixtureIsPopulated:
    """Preconditions. Without these the clipping tests can pass vacuously."""

    def test_fixture_has_out_of_bounds_vertices(self, transformer, road_result):
        from config.roads import ROAD_CLIP_MARGIN_M
        bad = [
            (r["name"], x, z)
            for r in road_result["roads"]
            for x, z in _local_coords(transformer, r)
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
        ]
        assert len(bad) >= 4, f"fixture must carry out-of-bounds vertices, got {bad}"

    def test_fixture_has_a_wholly_outside_road(self, transformer, road_result):
        from config.roads import ROAD_CLIP_MARGIN_M
        outside = next(r for r in road_result["roads"] if r["name"] == "outside")
        assert all(
            _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
            for x, z in _local_coords(transformer, outside)
        )

    def test_fixture_has_a_wholly_inside_road(self, transformer, road_result):
        from config.roads import ROAD_CLIP_MARGIN_M
        inside = next(r for r in road_result["roads"] if r["name"] == "inside")
        assert not any(
            _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
            for x, z in _local_coords(transformer, inside)
        )

    def test_terrain_is_not_square(self):
        assert TERRAIN_W != TERRAIN_D


class TestClipRoadsToTerrain:

    def test_every_surviving_vertex_is_in_bounds_per_axis(
            self, transformer, road_result):
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        offenders = [
            (r["name"], x, z)
            for r in clipped["roads"]
            for x, z in _local_coords(transformer, r)
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
        ]
        assert offenders == []

    def test_wholly_outside_road_is_dropped(self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        assert "outside" not in {r["name"] for r in clipped["roads"]}

    def test_wholly_inside_road_keeps_every_vertex(self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        inside = next(r for r in clipped["roads"] if r["name"] == "inside")
        assert inside["point_count"] == 3

    def test_crossing_road_keeps_only_its_in_bounds_vertices(
            self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        crosser = next(r for r in clipped["roads"] if r["name"] == "crosser")
        # (100,1000) and (400,1500) are in; (200,2500) and (300,3000) are not.
        assert crosser["point_count"] == 2

    def test_x_out_of_bounds_vertex_is_dropped_not_measured_against_z(
            self, transformer, road_result):
        """x=1500 exceeds TERRAIN_W (1024) but not TERRAIN_D (2048)."""
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        probe = next(r for r in clipped["roads"] if r["name"] == "axis_probe")
        xs = [round(x) for x, _ in _local_coords(transformer, probe)]
        assert 1500 not in xs

    def test_z_in_bounds_vertex_is_kept_not_measured_against_x(
            self, transformer, road_result):
        """z=1500 is inside TERRAIN_D (2048) though it exceeds TERRAIN_W."""
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        probe = next(r for r in clipped["roads"] if r["name"] == "axis_probe")
        zs = [round(z) for _, z in _local_coords(transformer, probe)]
        assert 1500 in zs

    def test_point_count_matches_the_clipped_geometry(
            self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        clipped = clip_roads_to_terrain(road_result, transformer)
        for road in clipped["roads"]:
            assert road["point_count"] == len(road["spline_points"])

    def test_stats_describe_what_survived(self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        assert road_result["stats"]["total"] == 4
        assert road_result["stats"]["by_surface"]["asphalt"] == 1
        clipped = clip_roads_to_terrain(road_result, transformer)
        assert clipped["stats"]["total"] == len(clipped["roads"]) == 3
        # the only asphalt road was the wholly-outside one
        assert "asphalt" not in clipped["stats"]["by_surface"]
        assert "service" not in clipped["stats"]["by_type"]

    def test_source_result_is_not_mutated(self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        before_roads = len(road_result["roads"])
        before_vertices = sum(r["point_count"] for r in road_result["roads"])
        clip_roads_to_terrain(road_result, transformer)
        assert len(road_result["roads"]) == before_roads
        assert sum(r["point_count"] for r in road_result["roads"]) == before_vertices

    def test_margin_tolerance_is_the_shared_constant(self, transformer):
        """
        The criterion is [0, size] with ROAD_CLIP_MARGIN_M of slack — the same
        slack roads.layer applies, so the two cannot disagree.
        """
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.road_processor import build_road_stats, clip_roads_to_terrain
        # A quarter/double of the margin, not half — half is a rounding tie, and
        # the projection round trip can land either side of it on a different
        # pyproj than this host's.
        just_in = TERRAIN_W + ROAD_CLIP_MARGIN_M * 0.25
        just_out = TERRAIN_W + ROAD_CLIP_MARGIN_M * 2
        roads = [
            _road(transformer, "edge", [(10, 10), (just_in, 10), (just_out, 10)]),
        ]
        result = {"roads": roads, "stats": build_road_stats(roads)}
        clipped = clip_roads_to_terrain(result, transformer)
        # the in-bounds vertex and the one inside the margin survive; the one
        # beyond the margin does not
        assert clipped["roads"][0]["point_count"] == 2
        xs = [x for x, _ in _local_coords(transformer, clipped["roads"][0])]
        assert max(xs) == pytest.approx(just_in, abs=0.01)

    def test_no_terrain_size_is_a_no_op(self, road_result):
        from services.coordinate_transformer import CoordinateTransformer
        from services.road_processor import clip_roads_to_terrain
        bare = CoordinateTransformer(
            bbox={"west": 15.55447, "south": 59.31468,
                  "east": 15.58151, "north": 59.32847},
            crs="EPSG:3006",
        )
        assert clip_roads_to_terrain(road_result, bare) is road_result

    def test_no_transformer_is_a_no_op(self, road_result):
        from services.road_processor import clip_roads_to_terrain
        assert clip_roads_to_terrain(road_result, None) is road_result


class TestClippedReferenceExports:
    """The four Reference/ files must all describe the clipped geometry."""

    @pytest.fixture
    def clipped(self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        return clip_roads_to_terrain(road_result, transformer)

    def test_local_geojson_has_no_vertex_outside_the_terrain(
            self, transformer, clipped):
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.road_processor import export_roads_geojson_local
        fc = export_roads_geojson_local(clipped, transformer)
        assert fc["features"], "export must not be empty, or this passes vacuously"
        offenders = [
            (x, z)
            for f in fc["features"]
            for x, z in f["geometry"]["coordinates"]
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
        ]
        assert offenders == []

    def test_spline_csv_has_no_row_outside_the_terrain(
            self, transformer, clipped):
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.road_processor import export_roads_spline_csv
        csv = export_roads_spline_csv(clipped, transformer=transformer)
        rows = csv.splitlines()[1:]
        assert rows, "export must not be empty, or this passes vacuously"
        offenders = []
        for row in rows:
            cols = row.split(",")
            x, z = float(cols[6]), float(cols[7])
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M):
                offenders.append((x, z))
        assert offenders == []

    def test_wgs84_geojson_matches_the_local_geojson_vertex_for_vertex(
            self, transformer, clipped):
        from services.road_processor import (
            export_roads_geojson, export_roads_geojson_local,
        )
        wgs = export_roads_geojson(clipped)
        local = export_roads_geojson_local(clipped, transformer)
        assert [len(f["geometry"]["coordinates"]) for f in wgs["features"]] == \
               [len(f["geometry"]["coordinates"]) for f in local["features"]]

    def test_reference_csv_point_count_matches_the_geometry(
            self, transformer, clipped):
        from services.road_processor import (
            export_roads_geojson_local, export_roads_reference_csv,
        )
        csv_rows = export_roads_reference_csv(clipped).splitlines()[1:]
        assert csv_rows
        counts = [int(r.rsplit(",", 1)[1]) for r in csv_rows]
        geom = [len(f["geometry"]["coordinates"])
                for f in export_roads_geojson_local(clipped, transformer)["features"]]
        assert counts == geom

    def test_reference_csv_lists_only_surviving_roads(self, clipped):
        from services.road_processor import export_roads_reference_csv
        csv = export_roads_reference_csv(clipped)
        assert "outside" not in csv
        assert "inside" in csv


class TestStepProcessRoadsWritesClippedFiles:
    """
    The pipeline step itself, reading the files off disk.

    ``TestClippedReferenceExports`` calls the exporters directly, so it would
    still pass if the clip call were removed from ``step_process_roads``. This
    class measures what #268 measured: the bytes in ``Reference/``.
    """

    @pytest.fixture
    def osm_roads(self, transformer):
        """An OSM FeatureCollection whose ways leave the terrain."""
        def line(local_points, **props):
            coords = [list(transformer.local_to_wgs84(x, z))
                      for x, z in local_points]
            return {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": props,
            }
        return {
            "type": "FeatureCollection",
            "features": [
                line([(10, 10), (500, 500), (900, 1900)],
                     osm_id=1, highway="track", surface="gravel", name="inside"),
                line([(100, 1000), (200, 2500), (300, 3000), (400, 1500)],
                     osm_id=2, highway="track", surface="gravel", name="crosser"),
                line([(5000, 5000), (6000, 6000)],
                     osm_id=3, highway="service", surface="asphalt",
                     name="outside"),
            ],
        }

    def test_unclipped_output_would_be_out_of_bounds(self, transformer, osm_roads):
        """Precondition: without the clip these ways do leave the terrain."""
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.road_processor import process_roads
        raw = process_roads(road_features=osm_roads, country_code="SE")
        bad = [
            (x, z)
            for r in raw["roads"]
            for x, z in _local_coords(transformer, r)
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
        ]
        assert len(bad) >= 4, f"fixture must leave the terrain, got {bad}"

    def test_written_local_geojson_is_clipped(self, tmp_path, transformer,
                                              osm_roads):
        import json
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.map_generator import step_process_roads
        step_process_roads(
            osm_data={"roads": osm_roads},
            primary_country="SE",
            output_dir=tmp_path,
            transformer=transformer,
        )
        fc = json.loads((tmp_path / "roads_enfusion_local.geojson").read_text())
        assert fc["features"], "nothing written — the assertion below is vacuous"
        offenders = [
            (x, z)
            for f in fc["features"]
            for x, z in f["geometry"]["coordinates"]
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M)
        ]
        assert offenders == []

    def test_written_spline_csv_is_clipped(self, tmp_path, transformer,
                                           osm_roads):
        from config.roads import ROAD_CLIP_MARGIN_M
        from services.map_generator import step_process_roads
        step_process_roads(
            osm_data={"roads": osm_roads},
            primary_country="SE",
            output_dir=tmp_path,
            transformer=transformer,
        )
        rows = (tmp_path / "roads_splines.csv").read_text().splitlines()[1:]
        assert rows, "nothing written — the assertion below is vacuous"
        offenders = []
        for row in rows:
            cols = row.split(",")
            x, z = float(cols[6]), float(cols[7])
            if _out_of_bounds(x, z, ROAD_CLIP_MARGIN_M):
                offenders.append((x, z))
        assert offenders == []

    def test_written_reference_csv_matches_written_geometry(
            self, tmp_path, transformer, osm_roads):
        import json
        from services.map_generator import step_process_roads
        step_process_roads(
            osm_data={"roads": osm_roads},
            primary_country="SE",
            output_dir=tmp_path,
            transformer=transformer,
        )
        rows = (tmp_path / "roads_reference.csv").read_text().splitlines()[1:]
        counts = [int(r.rsplit(",", 1)[1]) for r in rows]
        fc = json.loads((tmp_path / "roads_enfusion_local.geojson").read_text())
        assert counts == [len(f["geometry"]["coordinates"])
                          for f in fc["features"]]

    def test_returned_stats_describe_the_written_roads(self, tmp_path,
                                                       transformer, osm_roads):
        import json
        from services.map_generator import step_process_roads
        result = step_process_roads(
            osm_data={"roads": osm_roads},
            primary_country="SE",
            output_dir=tmp_path,
            transformer=transformer,
        )
        fc = json.loads((tmp_path / "roads_enfusion_local.geojson").read_text())
        assert result["stats"]["total"] == len(fc["features"])


class TestRoadsLayerUnchangedByTheUpstreamClip:
    """
    The clip must not change shipped Enfusion output.

    ``_generate_roads_layer`` already dropped the same vertices, so moving the
    clip upstream should leave ``roads.layer`` byte-identical. Entity names come
    from the namer's position-based sequence, so a road dropped upstream that
    the layer would have dropped anyway must not renumber anything either.
    """

    @staticmethod
    def _metadata():
        # 512 x 1024 faces at 2 m = the fixture's 1024 x 2048 m terrain.
        return {
            "heightmap": {"dimensions": "513x1025", "grid_cell_size_m": 2.0},
            "elevation": {
                "min_elevation_m": 0,
                "max_elevation_m": 100,
                "height_scale": 0.03125,
                "height_offset": 0,
            },
            "input": {"bbox": {"south": 59.31468, "north": 59.32847,
                               "west": 15.55447, "east": 15.58151}},
        }

    def _layer(self, transformer, road_data):
        from services.enfusion_project_generator import EnfusionProjectGenerator
        gen = EnfusionProjectGenerator(
            map_name="TestMap",
            metadata=self._metadata(),
            road_data=road_data,
            transformer=transformer,
            elevation_array=None,
        )
        gen._reset_naming_state()
        return gen._generate_roads_layer()

    def test_terrain_dimensions_match_the_fixture(self, transformer):
        """Precondition: otherwise the two layers differ for the wrong reason."""
        from services.enfusion_project_generator import EnfusionProjectGenerator
        gen = EnfusionProjectGenerator(
            map_name="TestMap", metadata=self._metadata(),
            road_data=None, transformer=transformer,
        )
        assert (gen.terrain_width, gen.terrain_depth) == (TERRAIN_W, TERRAIN_D)

    def test_layer_is_identical_whether_or_not_roads_were_pre_clipped(
            self, transformer, road_result):
        from services.road_processor import clip_roads_to_terrain
        unclipped = self._layer(transformer, road_result)
        clipped = self._layer(
            transformer, clip_roads_to_terrain(road_result, transformer))
        # presence first: an empty layer would make the equality vacuous
        assert "SplineShapeEntity" in clipped
        assert clipped == unclipped


class TestBuildRoadStats:

    def test_counts_by_surface_and_type(self):
        from services.road_processor import build_road_stats
        roads = [
            {"surface": "gravel", "highway_type": "track"},
            {"surface": "gravel", "highway_type": "service"},
            {"surface": "dirt", "highway_type": "path"},
        ]
        stats = build_road_stats(roads)
        assert stats["total"] == 3
        assert stats["by_surface"] == {"gravel": 2, "dirt": 1}
        assert stats["by_type"] == {"track": 1, "service": 1, "path": 1}

    def test_empty_list(self):
        from services.road_processor import build_road_stats
        assert build_road_stats([]) == {"total": 0, "by_surface": {}, "by_type": {}}
