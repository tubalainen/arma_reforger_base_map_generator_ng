"""
The sidebar's "Flatten terrain along roads" switch (issue #324).

It was sent and never read. Now ``features.road_flatten: false`` makes the
heightmap without the road bed (#317), and so without ditches (#332) and
without the entrances the culverts go under (#334). The retired "Level water
bodies" switch is still accepted from an old client, and dropped.

Every "off" test first shows, on the same ground and the same road, that the
bed is laid with the switch on: a test cannot pass because no bed was ever
made.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_road_ditches import BBOX, SIZE, _collection, _main

N = 513
MARGIN_DEG = 0.004


@pytest.fixture(scope="module")
def transformer():
    from services.coordinate_transformer import CoordinateTransformer

    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


@pytest.fixture(scope="module")
def dem_bytes():
    """A WGS84 DEM over the terrain and a margin: a plane falling to the east,
    so a road running north crosses a slope and its bed moves ground."""
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    west, north = BBOX["west"] - MARGIN_DEG, BBOX["north"] + MARGIN_DEG
    east, south = BBOX["east"] + MARGIN_DEG, BBOX["south"] - MARGIN_DEG
    step = 0.00005
    w, h = int(round((east - west) / step)), int(round((north - south) / step))
    lon = west + (np.arange(w) + 0.5) * step
    # About 0.05 m per metre of easting (1 deg lon ~ 57 km at 59 N).
    arr = np.tile(200.0 - (lon - west) * 57_000.0 * 0.05, (h, 1)).astype(np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=h, width=w, count=1, dtype="float32",
            transform=from_origin(west, north, step, step), crs="EPSG:4326",
        ) as ds:
            ds.write(arr, 1)
        return mem.read()


def _run(tmp_path, dem_bytes, transformer, roads, road_flatten):
    from services.map_generator import step_generate_heightmap

    return step_generate_heightmap(
        dem_bytes=dem_bytes,
        osm_data={"roads": roads, "water": None, "land_use": None},
        target_size=N,
        target_resolution=SIZE[0] / (N - 1),
        output_dir=tmp_path,
        transformer=transformer,
        road_flatten=road_flatten,
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory, dem_bytes, transformer):
    """The same road on the same ground: switch on, switch off, no roads."""
    import services.road_bed as road_bed

    roads = _collection(_main(transformer))
    # The drawn entrances (#334) are off since #627; this road has no way
    # crossing its ditch, so they are switched on to show the switch reaches them.
    drawn = road_bed.ROAD_DITCH_CROSSING_EVERY_M
    road_bed.ROAD_DITCH_CROSSING_EVERY_M = (80.0, 250.0)
    try:
        return {
            name: _run(tmp_path_factory.mktemp(name), dem_bytes, transformer, r, flat)
            for name, r, flat in (
                ("on", roads, True),
                ("off", roads, False),
                ("no_roads", None, True),
            )
        }
    finally:
        road_bed.ROAD_DITCH_CROSSING_EVERY_M = drawn


class TestTheSwitchReachesTheHeightmap:
    def test_on_the_bed_is_laid_and_ditches_cut(self, runs):
        """Presence first: with the switch on this road gets its bed, its
        ditches and its entrances, and the heightmap differs from the ground
        without roads."""
        on, bare = runs["on"], runs["no_roads"]
        assert on["road_bed"] is not None
        assert on["road_bed"]["cells_changed"] > 0
        assert on["_ditch_mask"] is not None and on["_ditch_mask"].any()
        assert len(on["_ditch_entrances"]) > 0
        assert not np.array_equal(on["_elevation_array"], bare["_elevation_array"])

    def test_off_the_ground_is_left_as_it_is(self, runs):
        off, bare = runs["off"], runs["no_roads"]
        assert off.get("road_bed") is None
        assert off["_ditch_mask"] is None
        assert off["_ditch_entrances"] == []
        np.testing.assert_array_equal(off["_elevation_array"], bare["_elevation_array"])

    def test_off_is_not_the_old_flatten_either(self, runs):
        """The fallback that ran before #317 is off too: the off heightmap
        is the roadless one (above), not a smoothed corridor."""
        off, on = runs["off"], runs["on"]
        assert not np.array_equal(off["_elevation_array"], on["_elevation_array"])


class TestReadingTheSwitch:
    @pytest.mark.parametrize("options, expected", [
        ({}, True),
        (None, True),
        ({"features": {}}, True),
        ({"features": {"road_flatten": True}}, True),
        ({"features": {"road_flatten": False}}, False),
        # The issue's spelling, top level, was never what the client sent.
        ({"road_flatten": False}, True),
    ])
    def test_missing_counts_as_on(self, options, expected):
        from services.map_generator import road_flatten_requested

        assert road_flatten_requested(options) is expected

    def test_the_pipeline_passes_it_to_both_heightmap_calls(self):
        """The national DEM and its Copernicus fallback both get the switch."""
        import inspect

        from services import map_generator

        src = inspect.getsource(map_generator)
        assert src.count("                step_generate_heightmap,\n") == 2
        assert src.count("road_flatten=road_flatten,") == 2

    def test_the_metadata_says_so(self):
        import inspect

        from services import map_generator

        src = inspect.getsource(map_generator.build_metadata)
        assert '"road_flatten": road_flatten_requested(options)' in src


class TestTheRetiredWaterSwitch:
    def test_an_old_client_is_accepted_and_the_switch_dropped(self):
        from services.map_generator import MapGenerationJob

        options = {"features": {"roads": True, "road_flatten": False, "water_level": False}}
        job = MapGenerationJob("j", [[0, 0]], options, "s")
        assert job.options == {"features": {"roads": True, "road_flatten": False}}
        assert options["features"]["water_level"] is False      # the caller's dict untouched

    def test_the_request_model_takes_it(self):
        from main import GenerateRequest

        body = GenerateRequest(
            polygon=[[16.0, 59.0], [16.02, 59.0], [16.02, 59.01], [16.0, 59.01]],
            options={"features": {"water_level": True, "road_flatten": True}},
        )
        assert body.options["features"]["water_level"] is True

    def test_the_sidebar_has_no_water_switch(self):
        from pathlib import Path

        static = Path(__file__).resolve().parents[1] / "static"
        html = (static / "index.html").read_text(encoding="utf-8")
        js = (static / "js" / "app.js").read_text(encoding="utf-8")
        assert 'id="opt-road-flatten"' in html                       # presence
        assert "opt-water-level" not in html and "opt-water-level" not in js
        assert "water_level" not in js
        assert "road_flatten: document.getElementById('opt-road-flatten').checked" in js


class TestTheGuide:
    def _guide(self, road_flatten):
        from services.setup_guide_generator import SetupGuideGenerator

        gen = SetupGuideGenerator.__new__(SetupGuideGenerator)
        gen.elev = {} if road_flatten is None else {"road_flatten": road_flatten}
        return gen._road_flatten_off_note()

    def test_a_note_only_when_off(self):
        assert "Flatten terrain along roads was off" in self._guide(False)
        assert self._guide(True) == ""
        assert self._guide(None) == ""      # metadata from before #324
