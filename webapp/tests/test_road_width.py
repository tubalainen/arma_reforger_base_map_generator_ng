"""
Narrow asphalt is built at its own width (#323).

The base game's narrowest asphalt generators build 8 m. A ``RoadWidth`` line
on the ``RoadGeneratorEntity`` overrides that, and Workbench builds the road
at that width (ENFUSION_CONTRACT 11.37: 219 roads on a French test map, 3.5
to 7 m, built Width equal to the line on every one).

One width per road is decided (``config.roads.road_width_for``) and read
everywhere: the heightmap's bed, the paint, the manifest and the layer. These
tests pin that the four agree on a populated network.
"""

from __future__ import annotations

import math
import re

import pytest

from config.roads import (
    ROAD_WIDTH_OVERRIDE_MIN_M,
    ROAD_WIDTH_OVERRIDE_PREFABS,
    road_built_width_m,
    road_width_for,
    road_width_override_m,
)
from services.coordinate_transformer import CoordinateTransformer
from services.road_processor import build_network, feature_built_width_m, process_roads

SIZE = (1024.0, 1024.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.02, "north": 59.01}


class TestTheWidth:
    def test_a_narrow_asphalt_road_keeps_its_own_width(self):
        for prefab in ROAD_WIDTH_OVERRIDE_PREFABS:
            assert road_built_width_m(prefab) == 8.0
            for width in (3.5, 4.0, 5.0, 6.0, 7.0):
                assert road_width_for(prefab, width) == width

    def test_never_wider_than_the_prefab(self):
        assert road_width_for("RG_Road_Asphalt_E_01_Narrow", 9.5) == 8.0
        assert road_width_for("RG_Road_Asphalt_E_02", 8.0) == 8.0

    def test_never_narrower_than_the_narrowest_measured(self):
        assert ROAD_WIDTH_OVERRIDE_MIN_M == 3.5
        assert road_width_for("RG_Road_Asphalt_E_01_Narrow", 2.0) == 3.5
        assert road_width_for("RG_Road_Asphalt_E_01_Narrow", 0.0) == 3.5

    @pytest.mark.parametrize("prefab, width, built", [
        ("RG_Road_Asphalt_E_01_DashedLine", 10.0, 12.0),
        ("RG_Road_Asphalt_E_01", 10.0, 12.0),
        ("RG_Road_Asphalt_E_03", 5.0, 8.0),
        ("RG_Road_Cobblestone_01", 5.0, 8.0),
        ("RG_Road_Dirt_01", 3.0, 4.0),
        ("RG_Road_Forest_01", 3.0, 4.5),
        ("RG_TrailDirt_01", 1.5, 1.75),
    ])
    def test_unmeasured_prefabs_build_their_own_width(self, prefab, width, built):
        assert prefab not in ROAD_WIDTH_OVERRIDE_PREFABS
        assert road_width_for(prefab, width) == built
        assert road_width_override_m(prefab, road_width_for(prefab, width)) is None

    def test_an_unreadable_width_builds_the_prefab(self):
        for bad in (None, "", "wide", math.nan):
            assert road_width_for("RG_Road_Asphalt_E_01_Narrow", bad) == 8.0

    def test_the_override_is_written_only_below_the_prefab(self):
        assert road_width_override_m("RG_Road_Asphalt_E_01_Narrow", 5.0) == 5.0
        assert road_width_override_m("RG_Road_Asphalt_E_01_Narrow", 8.0) is None


# ---------------------------------------------------------------------------
# Bed, paint, manifest and layer agree
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _osm(transformer):
    """Five unconnected ways, one of each kind of width."""
    def way(osm_id, z, highway, **tags):
        return {
            "type": "Feature",
            "geometry": {
                "type": "LineString",
                "coordinates": [list(transformer.local_to_wgs84(x, z))
                                for x in (100.0, 400.0, 700.0)],
            },
            "properties": {"osm_id": osm_id, "highway": highway,
                           "name": f"Road {osm_id}", **tags},
        }
    return {"type": "FeatureCollection", "features": [
        way(1, 150.0, "residential", surface="asphalt", width="5"),     # 5 m
        way(2, 300.0, "service", surface="asphalt"),                    # 3.5 m
        way(3, 450.0, "cycleway", surface="asphalt", width="2"),        # 3.5 m, floor
        way(4, 600.0, "primary", surface="asphalt", width="14"),        # 12 m prefab
        way(5, 750.0, "track", surface="gravel"),                       # trail, no override
    ]}


def _metadata() -> dict:
    return {
        "heightmap": {"dimensions": "513x513", "grid_cell_size_m": 2.0},
        "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                      "height_scale": 0.03125, "height_offset": 0},
        "input": {"bbox": dict(BBOX)},
    }


def _generator_blocks(layer: str) -> dict[str, str]:
    """Each SplineShapeEntity's text, by entity name."""
    blocks = {}
    for m in re.finditer(r"^SplineShapeEntity (\S+) \{(.*?)^\}", layer, re.M | re.S):
        blocks[m.group(1)] = m.group(2)
    return blocks


class TestOneWidthEverywhere:
    @pytest.fixture(scope="class")
    def built(self, transformer):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        network = build_network(_osm(transformer), None, "SE")
        roads = process_roads(network, "SE")["roads"]
        gen = EnfusionProjectGenerator(
            map_name="TestMap", metadata=_metadata(), road_data={"roads": roads},
            transformer=transformer, elevation_array=None,
        )
        gen._reset_naming_state()
        layer = gen._generate_roads_layer()
        return network, roads, gen, layer

    def test_the_layer_writes_roadwidth_on_the_narrow_roads(self, built):
        _, _, gen, layer = built
        # Presence first: three of the five roads carry the line.
        widths = sorted(float(w) for w in re.findall(r"^   RoadWidth (\S+)$", layer, re.M))
        assert widths == [3.5, 3.5, 5.0]
        blocks = _generator_blocks(layer)
        assert len(blocks) == 5
        # In the form Workbench saved: right after the generator's coords.
        for block in blocks.values():
            if "RoadWidth" in block:
                assert re.search(
                    r'RoadGeneratorEntity : "\{[0-9A-F]{16}\}[^"]+\.et" \{\n'
                    r"   coords 0\.000 0\.000 0\.000\n"
                    r"   RoadWidth [0-9.]+\n"
                    r"  \}\n",
                    block,
                ), block

    def test_wide_roads_and_trails_carry_no_override(self, built):
        _, _, gen, layer = built
        by_prefab = {s["prefab"]: s for s in gen.road_splines}
        blocks = _generator_blocks(layer)
        for prefab in ("RG_Road_Asphalt_E_01_DashedLine",):
            spline = by_prefab[prefab]
            assert spline["road_width_m"] is None
            assert "RoadWidth" not in blocks[spline["entity"]]
        trail = [s for s in gen.road_splines if s["prefab"].startswith("RG_Trail")]
        assert trail and all(s["road_width_m"] is None for s in trail)

    def test_layer_manifest_bed_and_paint_agree(self, built):
        network, roads, gen, layer = built
        bed = {
            f["properties"]["osm_id"]: feature_built_width_m(f)
            for f in network["features"]
        }
        assert sorted(bed.values()) == [1.75, 3.5, 3.5, 5.0, 12.0]
        blocks = _generator_blocks(layer)
        assert len(gen.road_splines) == 5
        for spline in gen.road_splines:
            # The manifest's width is the bed's and the paint's.
            assert spline["built_width_m"] == bed[spline["osm_id"]], spline
            written = re.search(r"RoadWidth (\S+)", blocks[spline["entity"]])
            if spline["road_width_m"] is None:
                assert written is None
                assert spline["built_width_m"] == road_built_width_m(spline["prefab"])
            else:
                # ...and what the layer tells the generator to build.
                assert float(written.group(1)) == spline["road_width_m"]
                assert spline["road_width_m"] == spline["built_width_m"]
                assert spline["road_width_m"] < road_built_width_m(spline["prefab"])
