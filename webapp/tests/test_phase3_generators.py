"""
Tests for Phase 3 features:
  A3 — ForestGeneratorEntity child auto-attached to forest splines
  A4 — LakeGeneratorEntity child auto-attached to lake splines
  A5 — River/stream LineStrings emitted as open splines in water.layer
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))


# ---------------------------------------------------------------------------
# Shared helpers (duplicate-free: same identity transformer as existing tests)
# ---------------------------------------------------------------------------

class _IdentityTransformer:
    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def _metadata():
    return {
        "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
        "elevation": {
            "min_elevation_m": 0,
            "max_elevation_m": 100,
            "height_scale": 0.03125,
            "height_offset": 0,
        },
        "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
    }


def _poly_feature(coords, **props):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": coords},
        "properties": props,
    }


def _line_feature(coords, **props):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": coords},
        "properties": props,
    }


def _make_gen(**kwargs):
    from services.enfusion_project_generator import EnfusionProjectGenerator
    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata=_metadata(),
        transformer=_IdentityTransformer(),
        elevation_array=None,
        **kwargs,
    )
    gen._reset_naming_state()
    return gen


_RING = [[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5], [0.5, 0.5]]
_RIVER_LINE = [[0.5, 0.5], [1.0, 0.5], [1.5, 0.5], [2.0, 0.5]]
_ARMA_GUID = "58D0FB3206B6F859"


# ---------------------------------------------------------------------------
# A3 — Forest generator child
# ---------------------------------------------------------------------------

class TestForestGeneratorChild:
    """A forest polygon carries the generator for its type, in the form
    Workbench saves (#308). A generator is not a forest: nothing may say the
    map has trees."""

    @staticmethod
    def _layer(*features):
        gen = _make_gen(forest_features={
            "type": "FeatureCollection", "features": list(features),
        })
        return gen, gen._generate_vegetation_layer()

    def test_a_forest_gets_its_generator_in_the_saved_form(self):
        from config.forests import FOREST_PREFAB_GUIDS, KNOWN_FOREST_PREFABS

        gen, out = self._layer(_poly_feature([_RING], leaf_type="needleleaved"))
        path = KNOWN_FOREST_PREFABS["coniferous"]
        guid = FOREST_PREFAB_GUIDS[path]
        # Presence first, and the whole block: an anonymous child block of the
        # spline, typed inheritance with the FILE's GUID, coords only.
        expected = (
            " }\n"
            " {\n"
            f'  ForestGeneratorEntity : "{{{guid}}}{path}" {{\n'
            "   coords 0.000 0.000 0.000\n"
            "  }\n"
            " }\n"
            "}"
        )
        assert expected in out, out
        assert out.count("ForestGeneratorEntity") == 1
        assert out.count("SplineShapeEntity Forest_Pine_") == 1
        assert gen.generator_children == {"ForestGeneratorEntity": 1}
        # Never the addon GUID, never the `$` reference form (#198).
        assert _ARMA_GUID not in out
        assert "${" not in out

    def test_each_forest_type_gets_its_own_generator(self):
        from config.forests import KNOWN_FOREST_PREFABS

        far = [[2.0, 2.0], [2.5, 2.0], [2.5, 2.5], [2.0, 2.5], [2.0, 2.0]]
        other = [[3.0, 3.0], [3.5, 3.0], [3.5, 3.5], [3.0, 3.5], [3.0, 3.0]]
        gen, out = self._layer(
            _poly_feature([_RING], leaf_type="needleleaved"),
            _poly_feature([far], leaf_type="broadleaved"),
            _poly_feature([other]),                      # no leaf_type: mixed
        )
        assert len({KNOWN_FOREST_PREFABS[k] for k in ("coniferous", "deciduous", "mixed")}) == 3
        for key in ("coniferous", "deciduous", "mixed"):
            assert out.count(KNOWN_FOREST_PREFABS[key]) == 1, key
        assert gen.generator_children == {"ForestGeneratorEntity": 3}

    def test_scrub_and_heath_get_the_brushland_generators(self):
        """#316: owner's choice 2026-12-08 (they were outlines before)."""
        from config.forests import KNOWN_FOREST_PREFABS

        gen, out = self._layer(
            _poly_feature([_RING], type="scrub"),
            _poly_feature(
                [[[2.0, 2.0], [2.5, 2.0], [2.5, 2.5], [2.0, 2.5], [2.0, 2.0]]],
                type="heath",
            ),
        )
        assert out.count("SplineShapeEntity ") == 2
        assert "FG_Brushland_Sparse.et" in KNOWN_FOREST_PREFABS["scrub"]
        assert "FG_Brushland_JuniperusPinusWeathered_2.et" in KNOWN_FOREST_PREFABS["heath"]
        for key in ("scrub", "heath"):
            assert out.count(KNOWN_FOREST_PREFABS[key]) == 1, key
        assert gen.generator_children == {"ForestGeneratorEntity": 2}

    def test_every_catalogued_type_has_a_generator_with_a_guid(self):
        from config.forests import (
            FOREST_PREFAB_GUIDS, KNOWN_FOREST_PREFABS, generator_child_reference,
        )

        assert set(KNOWN_FOREST_PREFABS) == {
            "coniferous", "deciduous", "mixed", "scrub", "heath",
        }
        for path in KNOWN_FOREST_PREFABS.values():
            assert generator_child_reference(path) == (
                "ForestGeneratorEntity", FOREST_PREFAB_GUIDS[path],
            )
        for guid in FOREST_PREFAB_GUIDS.values():
            assert len(guid) == 16 and guid == guid.upper()
            assert guid != _ARMA_GUID
        assert generator_child_reference("Prefabs/WEGenerators/Forest/FG_Nope.et") is None
        assert generator_child_reference(None) is None

    def test_a_catalogue_entry_without_a_guid_is_refused_loudly(self, caplog):
        """issue #198: a reference with any other GUID than the file's own
        does not resolve; Workbench creates no entity and logs nothing. A
        catalogue entry nobody measured a GUID for must not be written."""
        import logging

        fake_prefab = "Prefabs/WEGenerators/Forest/FG_PineForest_01.et"
        with patch("config.forests.KNOWN_FOREST_PREFABS", {"coniferous": fake_prefab}):
            with caplog.at_level(logging.ERROR):
                gen, out = self._layer(_poly_feature([_RING], leaf_type="needleleaved"))

        assert "SplineShapeEntity Forest_Pine_" in out      # the outline is kept
        assert fake_prefab not in out
        assert "GeneratorEntity" not in out
        assert gen.generator_children == {}
        assert any(
            "#198" in r.message or "resource GUID" in r.message
            for r in caplog.records
        ), f"expected an error explaining the omission, got {caplog.records!r}"

    def test_the_layer_header_does_not_promise_trees(self):
        _, out = self._layer(_poly_feature([_RING], leaf_type="needleleaved"))
        header = out[:out.index("SplineShapeEntity")]
        assert "THE TREES ARE NOT IN THIS FILE" in header
        assert "Tree :" not in out
        assert "Catalog ships empty" not in header

    def test_validate_forest_prefab(self):
        from config.forests import KNOWN_FOREST_PREFABS, validate_forest_prefab

        assert validate_forest_prefab("coniferous") == KNOWN_FOREST_PREFABS["coniferous"]
        assert validate_forest_prefab("scrub") == KNOWN_FOREST_PREFABS["scrub"]
        assert validate_forest_prefab("wetland") is None
        assert validate_forest_prefab(None) is None


# ---------------------------------------------------------------------------
# A4 — Lake generator child
# ---------------------------------------------------------------------------

def _lake_levels(level=12.5, nan=False):
    """A level raster for _metadata()'s terrain (2049 vertices, 4096 m):
    `level` over the box round _RING (local 500-1500 m), NaN elsewhere."""
    import numpy as np
    arr = np.full((2049, 2049), np.nan)
    if not nan:
        arr[1200:1900, 200:800] = level
    return arr


class TestLakeGeneratorChild:
    """#492: every standing-water spline gets LG_Lake_01, flat at the level
    the heightmap carved the lake below."""

    _FQ = '"{1F2254A7C9C8AA57}Prefabs/WEGenerators/Water/Lake/LG_Lake_01.et"'

    def _water(self, *features, **kwargs):
        gen = _make_gen(water_features={
            "type": "FeatureCollection", "features": list(features),
        }, **kwargs)
        return gen, gen._generate_water_layer()

    def test_lake_with_a_level_gets_the_generator(self):
        gen, out = self._water(
            _poly_feature([_RING], water_type="lake"), lake_level=_lake_levels(),
        )
        assert f"LakeGeneratorEntity : {self._FQ}" in out
        assert gen.lake_stats["with_generator"] == 1 and gen.lake_stats["no_level"] == 0
        assert gen.generator_children.get("LakeGeneratorEntity") == 1
        assert f"${{{_ARMA_GUID}}}" not in out

    def test_lake_spline_is_flat_below_the_level(self):
        # #903: LAKE_SURFACE_BELOW_LEVEL_M under the level the shore holds.
        import re
        from config.lakes import LAKE_SURFACE_BELOW_LEVEL_M
        _, out = self._water(
            _poly_feature([_RING], water_type="lake"), lake_level=_lake_levels(12.5),
        )
        block = out[out.index("SplineShapeEntity Lake_"):]
        coords = re.search(r" coords (\S+) (\S+) (\S+)", block)
        assert LAKE_SURFACE_BELOW_LEVEL_M > 0
        assert float(coords.group(2)) == pytest.approx(12.5 - LAKE_SURFACE_BELOW_LEVEL_M)
        ys = [float(m.group(1)) for m in re.finditer(r"Position \S+ (\S+) \S+", block)]
        assert len(ys) >= 4
        assert all(y == 0.0 for y in ys)

    def test_the_level_is_read_inside_the_ring(self):
        """A different level outside the ring does not leak in."""
        import numpy as np
        levels = _lake_levels(12.5)
        levels[:, 900:] = 99.0
        gen, out = self._water(
            _poly_feature([_RING], water_type="lake"), lake_level=levels,
        )
        assert gen._lake_level_for_ring(
            [{"x": 600.0, "y": 0, "z": 600.0}, {"x": 1400.0, "y": 0, "z": 600.0},
             {"x": 1400.0, "y": 0, "z": 1400.0}, {"x": 600.0, "y": 0, "z": 1400.0}]
        ) == pytest.approx(12.5)
        assert np.isnan(levels[0, 0])

    def test_no_level_means_outline_only(self):
        """Without a levelled ground the water would float: no generator."""
        gen, out = self._water(
            _poly_feature([_RING], water_type="lake"), lake_level=_lake_levels(nan=True),
        )
        assert "SplineShapeEntity Lake_" in out
        assert "LakeGeneratorEntity" not in out
        assert gen.lake_stats == {"with_generator": 0, "no_level": 1}

    def test_no_level_raster_means_outline_only(self):
        gen, out = self._water(_poly_feature([_RING], water_type="lake"))
        assert "LakeGeneratorEntity" not in out
        assert gen.lake_stats["no_level"] == 1

    def test_pond_and_reservoir_get_it_too(self):
        pond_ring = [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9], [0.6, 0.6]]
        res_ring = [[1.1, 1.1], [1.4, 1.1], [1.4, 1.4], [1.1, 1.4], [1.1, 1.1]]
        gen, out = self._water(
            _poly_feature([pond_ring], water_type="pond"),
            _poly_feature([res_ring], water_type="reservoir"),
            lake_level=_lake_levels(),
        )
        assert out.count(f"LakeGeneratorEntity : {self._FQ}") == 2
        assert gen.lake_stats["with_generator"] == 2

    def test_catalog_entry_without_a_real_guid_is_still_refused(self):
        """issue #198: a path with no measured GUID is never written."""
        fake_prefab = "Prefabs/WEGenerators/Water/Lake/LG_Lake_Small_01.et"
        with patch("config.lakes.KNOWN_LAKE_PREFABS", {"lake": fake_prefab}):
            _, out = self._water(
                _poly_feature([_RING], water_type="lake"), lake_level=_lake_levels(),
            )
        assert "SplineShapeEntity Lake_" in out
        assert fake_prefab not in out
        assert f"${{{_ARMA_GUID}}}" not in out

    def test_lakes_block(self):
        gen, _ = self._water(
            _poly_feature([_RING], water_type="lake"), lake_level=_lake_levels(),
        )
        block = gen.lakes_block()
        assert block["with_generator"] == 1
        assert block["generator_fq"] == "{1F2254A7C9C8AA57}Prefabs/WEGenerators/Water/Lake/LG_Lake_01.et"
        assert block["layer"] == "Worlds/TestMap_Layers/water.layer"

    def test_every_standing_water_type_is_catalogued(self):
        from config.lakes import KNOWN_LAKE_PREFABS, LAKE_PREFAB_GUIDS, validate_lake_prefab
        for kind in ("lake", "pond", "reservoir", "water"):
            assert validate_lake_prefab(kind) in LAKE_PREFAB_GUIDS
        assert validate_lake_prefab("river") is None
        assert validate_lake_prefab(None) is None
        assert set(KNOWN_LAKE_PREFABS) == {"lake", "pond", "reservoir", "water"}

    def test_river_polygon_still_filtered_out(self):
        """water_type=river polygon must not get a lake generator child."""
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_poly_feature([_RING], water_type="river")],
        })
        out = gen._generate_water_layer()
        assert "SplineShapeEntity" not in out.split("// River")[0]


# ---------------------------------------------------------------------------
# A5 — River / stream open splines
# ---------------------------------------------------------------------------

class TestRiverSplines:
    def test_river_linestring_emits_open_spline(self):
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature(_RIVER_LINE, water_type="river", name="Test River")],
        })
        out = gen._generate_water_layer()
        # v1.4.0 — named river uses the OSM name as the descriptor.
        assert "SplineShapeEntity River_TestRiver" in out
        assert "Test River" in out
        assert "~15m" in out  # river default width

    def test_stream_uses_3m_width_estimate(self):
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature(_RIVER_LINE, water_type="stream")],
        })
        out = gen._generate_water_layer()
        assert "~3m" in out

    def test_canal_uses_8m_width_estimate(self):
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature(_RIVER_LINE, water_type="canal")],
        })
        out = gen._generate_water_layer()
        assert "~8m" in out

    def test_river_spline_has_no_closing_repeat(self):
        """Open spline: first and last ShapePoint positions must differ."""
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature(_RIVER_LINE, water_type="river")],
        })
        out = gen._generate_water_layer()
        # The first point is always Position 0 0 0. If the spline were closed,
        # there would be at least 2 occurrences of "Position 0.000 0.000 0.000".
        # For an open spline with a moving river, the last point differs → only 1.
        assert out.count("Position 0.000 0.000 0.000") == 1

    def test_river_and_lake_coexist_in_water_layer(self):
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [
                _poly_feature([_RING], water_type="lake"),
                _line_feature(_RIVER_LINE, water_type="river", name="Ör River"),
            ],
        })
        out = gen._generate_water_layer()
        # v1.4.0 — anonymous lake → Lake_<quadrant>_NNN, named river → River_OrRiver.
        assert "SplineShapeEntity Lake_" in out
        assert "SplineShapeEntity River_OrRiver" in out
        assert "Ör River" in out

    def test_non_water_linestring_not_emitted(self):
        """Only river/stream/canal LineStrings are emitted."""
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature(_RIVER_LINE, water_type="coastline")],
        })
        out = gen._generate_water_layer()
        assert "SplineShapeEntity River_" not in out

    def test_river_out_of_bounds_is_skipped(self):
        far_line = [[10.0, 10.0], [11.0, 10.0], [12.0, 10.0]]
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature(far_line, water_type="river")],
        })
        out = gen._generate_water_layer()
        assert "SplineShapeEntity River_" not in out

    def test_degenerate_single_point_river_skipped(self):
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_line_feature([[1.0, 1.0]], water_type="river")],
        })
        out = gen._generate_water_layer()
        assert "SplineShapeEntity River_" not in out

    def test_no_water_features_river_section_absent(self):
        gen = _make_gen(water_features=None)
        out = gen._generate_water_layer()
        assert "River_" not in out
        assert "// River / stream" not in out


# ---------------------------------------------------------------------------
# Setup guide — §6.1 / §6.2 updated text
# ---------------------------------------------------------------------------

class TestSetupGuidePhase3:
    def _make_guide(self):
        from services.setup_guide_generator import SetupGuideGenerator
        metadata = {
            **_metadata(),
            "surface_masks": {"coverage": {"per_surface": {}}},
            "roads": {},
            "features": {"lakes": 3, "rivers": 2, "forest_areas": 5, "buildings": 10},
            "satellite": {},
            "coordinate_transform": {},
            "enfusion_import": {"recommended_settings": {}},
        }
        return SetupGuideGenerator("TestMap", metadata)

    def test_forest_auto_attach_instructions_present(self):
        guide = self._make_guide()
        out = guide._phase_vegetation_water()
        assert "KNOWN_FOREST_PREFABS" in out
        assert "config/forests.py" in out

    def test_the_guide_names_the_generators_the_layer_uses(self):
        from config.forests import FOREST_GENERATOR_MEASURED, KNOWN_FOREST_PREFABS

        out = self._make_guide()._phase_vegetation_water()
        assert len(KNOWN_FOREST_PREFABS) == 5
        for forest_type, path in KNOWN_FOREST_PREFABS.items():
            name = path.rsplit("/", 1)[-1].removesuffix(".et")
            per_ha, mix = FOREST_GENERATOR_MEASURED[path]
            assert f"| {forest_type} | `{name}` | {per_ha} | {mix} |" in out

    def test_the_guide_does_not_say_the_map_has_trees(self):
        """#308: a generator in a layer loads empty. The old text said
        the area 'fills with trees ... on world load'; it does not."""
        out = self._make_guide()._phase_vegetation_water()
        assert "**The trees are not in the project yet.**" in out
        assert "loads empty" in out
        assert "on\nworld load" not in out and "on world load" not in out
        assert "No further wiring needed" not in out
        # No editor click path is given for building: none was walked through.
        step = out[out.index("### Step 6.1"):out.index("### Step 6.2")]
        assert "Enable **" not in step
        assert "Drag " not in step

    def test_lake_generator_described(self):
        """#492: lakes come with their generator, not a manual drag."""
        guide = self._make_guide()
        out = guide._phase_vegetation_water()
        assert "LG_Lake_01" in out
        assert "LakeGeneratorEntity" in out
        assert "Drag a Lake Generator" not in out

    def test_ingame_map_phase(self):
        guide = self._make_guide()
        out = guide._phase_ingame_map()
        assert "Export Map data" in out
        assert "Map Geometry Data" in out
        assert "Satellite background image" in out

    def test_ingame_map_phase_sound_map_step(self):
        """The sound map comes from the BASE world (its SoundWorld), not the GM_ scenario,
        and is wired through the Soundmap property on that entity."""
        guide = self._make_guide()
        out = guide._phase_ingame_map()
        step = out[out.index("### Step 10.3"):]
        assert "SOUNDMAP" in step
        assert f"Worlds/{guide.map_name}.ent" in step
        assert "GM_" not in step
        assert f"Worlds/{guide.map_name}.smap" in step
        assert "`Soundmap`" in step

    def test_river_open_splines_mentioned(self):
        guide = self._make_guide()
        out = guide._phase_vegetation_water()
        assert "open" in out.lower()
        assert "river" in out.lower()

    def test_feature_counts_interpolated(self):
        guide = self._make_guide()
        out = guide._phase_vegetation_water()
        assert "**5** forest" in out
        assert "**3** lake" in out
        assert "**2** river" in out
