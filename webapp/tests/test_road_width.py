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
from config.roads import ROAD_WIDTH_PROP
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
        # #637: a cycleway is 3 m whatever its width tag says.
        way(3, 450.0, "cycleway", surface="asphalt", width="2"),        # 3 m
        way(4, 600.0, "primary", surface="asphalt", width="14"),        # 12 m prefab
        # #637: a rough track is a tractor road, the forest road at 3 m.
        way(5, 750.0, "track", surface="gravel", tracktype="grade5"),   # 3 m
        way(6, 850.0, "bridleway"),                                     # trail, no override
        # #637: an unpaved footway is the dirt trail WIDENED to 2.5 m.
        way(7, 950.0, "footway", surface="compacted"),                  # 2.5 m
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
        # Presence first: five of the seven roads carry the line.
        widths = sorted(float(w) for w in re.findall(r"^   RoadWidth (\S+)$", layer, re.M))
        assert widths == [2.5, 3.0, 3.0, 3.5, 5.0]
        blocks = _generator_blocks(layer)
        assert len(blocks) == 7
        # In the form Workbench saved: after the generator's coords and its
        # AdjustHeightMap (#632), the order it saves them in.
        for block in blocks.values():
            if "RoadWidth" in block:
                assert re.search(
                    r'RoadGeneratorEntity : "\{[0-9A-F]{16}\}[^"]+\.et" \{\n'
                    r"   coords 0\.000 0\.000 0\.000\n"
                    r"   AdjustHeightMap 0\n"
                    r"   RoadWidth [0-9.]+\n"
                    r"   \{\n"
                    r"    RoadEntity \{\n",
                    block,
                ), block
                # #353: the road written under it is built that wide.
                assert re.search(r"RoadWidth (\S+)", block).group(1) == re.search(
                    r"\n     Width (\S+)\n", block,
                ).group(1), block

    def test_wide_roads_and_trails_carry_no_override(self, built):
        _, _, gen, layer = built
        by_prefab = {s["prefab"]: s for s in gen.road_splines}
        blocks = _generator_blocks(layer)
        for prefab in ("RG_Road_Asphalt_E_01_DashedLine",):
            spline = by_prefab[prefab]
            assert spline["road_width_m"] is None
            assert "RoadWidth" not in blocks[spline["entity"]]
        trail = [s for s in gen.road_splines if s["osm_id"] == 6]
        assert trail and all(s["road_width_m"] is None for s in trail)
        assert all(s["prefab"] == "RG_TrailDirt_01" for s in trail)

    def test_layer_manifest_bed_and_paint_agree(self, built):
        network, roads, gen, layer = built
        bed = {
            f["properties"]["osm_id"]: feature_built_width_m(f)
            for f in network["features"]
        }
        assert sorted(bed.values()) == [1.75, 2.5, 3.0, 3.0, 3.5, 5.0, 12.0]
        blocks = _generator_blocks(layer)
        assert len(gen.road_splines) == 7
        by_id = {s["osm_id"]: s for s in gen.road_splines}
        # #637: the dirt trail built wider than its own 1.75 m, the forest
        # road narrower than its 4.5 m, asphalt under the old 3.5 m floor.
        assert (by_id[7]["prefab"], by_id[7]["road_width_m"]) == ("RG_TrailDirt_01", 2.5)
        assert (by_id[5]["prefab"], by_id[5]["road_width_m"]) == ("RG_Road_Forest_01", 3.0)
        assert (by_id[3]["prefab"], by_id[3]["road_width_m"]) == ("RG_Road_Asphalt_E_01_Narrow", 3.0)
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
                assert spline["road_width_m"] != road_built_width_m(spline["prefab"])

    def test_signs_read_the_same_widths(self, built):
        """#323: a sign stands off the road as built, looked up by OSM way."""
        network, _, gen, _ = built
        bed = {
            f["properties"]["osm_id"]: feature_built_width_m(f)
            for f in network["features"]
        }
        assert gen._road_built_widths() == bed


# ---------------------------------------------------------------------------
# Sidewalks mapped as their own ways (the owner's rule, #323)
# ---------------------------------------------------------------------------

def _square(transformer, x0, z0, x1, z1, kind="residential"):
    ring = [list(transformer.local_to_wgs84(x, z))
            for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0))]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"type": kind}}


class TestSidewalks:
    def _osm(self, transformer):
        def way(osm_id, x, **tags):
            return {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [
                    list(transformer.local_to_wgs84(x, z)) for z in (100.0, 250.0, 400.0)
                ]},
                "properties": {"osm_id": osm_id, **tags},
            }
        return {"type": "FeatureCollection", "features": [
            # In the town (x 100..500): kept, at its own width.
            way(1, 200.0, highway="footway", footway="sidewalk",
                surface="paving_stones", width="4"),
            way(2, 300.0, highway="footway", footway="sidewalk"),
            # Out of town: left out; the street's shoulder stands in for it.
            way(3, 800.0, highway="footway", footway="sidewalk",
                surface="asphalt", width="2"),
            # A footway that is not a sidewalk stays wherever it is.
            way(4, 900.0, highway="footway"),
            # Between a town's land-use polygons, a house 40 m away: built-up.
            way(5, 650.0, highway="footway", footway="sidewalk"),
        ]}

    def _buildings(self, transformer):
        # A house 40 m east of sidewalk 5, at the middle of its line.
        return {"type": "FeatureCollection", "features": [
            _square(transformer, 690.0, 240.0, 700.0, 260.0, kind="house"),
        ]}

    def _land_use(self, transformer):
        return {"type": "FeatureCollection",
                "features": [_square(transformer, 100.0, 50.0, 500.0, 450.0)]}

    def test_kept_in_a_built_up_area_dropped_outside(self, transformer):
        network = build_network(
            self._osm(transformer), self._land_use(transformer), "SE",
            buildings=self._buildings(transformer),
        )
        kept = {f["properties"]["osm_id"]: f for f in network["features"]}
        # Presence first: the three town sidewalks and the plain footway.
        assert set(kept) == {1, 2, 4, 5}
        assert network["sidewalk_stats"] == {
            "kept_in_built_up": 3, "dropped_outside_built_up": 1,
        }
        # #637: at a footway's width, whatever its width tag says: a paved
        # sidewalk is 2.5 m of asphalt...
        assert kept[1]["properties"][ROAD_WIDTH_PROP] == 2.5
        assert feature_built_width_m(kept[1]) == 2.5
        roads = {r["osm_id"]: r for r in process_roads(network, "SE")["roads"]}
        assert roads[1]["enfusion_prefab"] == "RG_Road_Asphalt_E_01_Narrow"
        assert roads[1]["built_width_m"] == 2.5
        # ...and so is an untagged one in town (in land use, or by a house);
        # outside one an untagged footway is the stone-dust strip.
        assert roads[2]["enfusion_prefab"] == "RG_Road_Asphalt_E_01_Narrow"
        assert roads[5]["enfusion_prefab"] == "RG_Road_Asphalt_E_01_Narrow"
        assert roads[4]["enfusion_prefab"] == "RG_TrailDirt_01"
        assert roads[4]["built_width_m"] == 2.5
        assert 3 not in roads

    def test_no_built_up_area_means_no_sidewalk(self, transformer):
        network = build_network(self._osm(transformer), None, "SE")
        assert {f["properties"]["osm_id"] for f in network["features"]} == {4}
        assert network["sidewalk_stats"]["dropped_outside_built_up"] == 4

    def test_a_house_further_than_a_tettsted_gap_is_not_town(self, transformer):
        from config.roads import ROAD_SIDEWALK_BUILT_UP_BUILDING_M

        assert ROAD_SIDEWALK_BUILT_UP_BUILDING_M == 50.0
        far = {"type": "FeatureCollection", "features": [
            _square(transformer, 705.0, 240.0, 715.0, 260.0, kind="house"),  # 55 m off
        ]}
        network = build_network(self._osm(transformer), None, "SE", buildings=far)
        assert 5 not in {f["properties"]["osm_id"] for f in network["features"]}


class TestSignsStandOffTheBuiltRoad:
    def test_half_width_is_the_built_width(self):
        from services.road_signs import road_half_width_m

        assert road_half_width_m("residential", 5.0) == 2.5
        assert road_half_width_m("primary", 12.0) == 6.0

    def test_without_a_road_the_type_default_is_built_narrow(self):
        from services.road_signs import road_half_width_m

        # residential 5 m and service 3.5 m are built at their own width
        # now, not the prefab's 8 m; a primary road keeps its prefab's 8 m.
        assert road_half_width_m("residential") == 2.5
        assert road_half_width_m("service") == 1.75
        assert road_half_width_m("primary") == 4.0

    def test_the_pole_follows_the_road_it_stands_by(self):
        from services.road_signs import SignSpot, sign_position

        spot = SignSpot("stop", None, 0.0, 0.0, 0.0, "residential", 7, 70)
        prefab = "x"
        import config.road_signs as rs

        width = {prefab: 0.0}
        orig = rs.SIGN_PREFAB_WIDTH_M
        rs.SIGN_PREFAB_WIDTH_M = width
        try:
            narrow = sign_position(spot, prefab, 3.5)[0]
            wide = sign_position(spot, prefab, 8.0)[0]
        finally:
            rs.SIGN_PREFAB_WIDTH_M = orig
        assert wide - narrow == pytest.approx(2.25)
