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

class TestLakeGeneratorChild:
    def test_empty_catalog_emits_spline_only(self):
        gen = _make_gen(water_features={
            "type": "FeatureCollection",
            "features": [_poly_feature([_RING], water_type="lake")],
        })
        out = gen._generate_water_layer()
        # v1.4.0 — anonymous lake → Lake_<quadrant>_NNN.
        assert "SplineShapeEntity Lake_" in out
        assert f"${{{_ARMA_GUID}}}" not in out

    def test_populated_catalog_omits_child_prefab_without_a_real_guid(self):
        """Same as the forest case — issue #198. See
        TestForestGeneratorChild for the full reasoning."""
        fake_prefab = "Prefabs/WEGenerators/Water/Lake/LG_Lake_01.et"
        with patch("config.lakes.KNOWN_LAKE_PREFABS", {"lake": fake_prefab}):
            gen = _make_gen(water_features={
                "type": "FeatureCollection",
                "features": [_poly_feature([_RING], water_type="lake")],
            })
            out = gen._generate_water_layer()

        assert "SplineShapeEntity Lake_" in out
        assert f"${{{_ARMA_GUID}}}" not in out
        assert fake_prefab not in out

    def test_pond_and_reservoir_get_no_child_without_a_real_guid(self):
        lake_pf = "Prefabs/WEGenerators/Water/Lake/LG_Lake_01.et"
        pond_pf = "Prefabs/WEGenerators/Water/Lake/LG_Lake_Small_01.et"
        catalog = {"lake": lake_pf, "pond": pond_pf}
        pond_ring = [[2.0, 2.0], [2.5, 2.0], [2.5, 2.5], [2.0, 2.5], [2.0, 2.0]]
        with patch("config.lakes.KNOWN_LAKE_PREFABS", catalog):
            gen = _make_gen(water_features={
                "type": "FeatureCollection",
                "features": [
                    _poly_feature([_RING], water_type="lake"),
                    _poly_feature([pond_ring], water_type="pond"),
                ],
            })
            out = gen._generate_water_layer()

        # issue #198: neither gets an unresolvable addon-GUID child block.
        # Both footprint splines are still written.
        assert f"${{{_ARMA_GUID}}}" not in out
        assert lake_pf not in out
        assert pond_pf not in out
        assert out.count("SplineShapeEntity Lake_") == 2

    def test_validate_lake_prefab_none_for_empty_catalog(self):
        from config.lakes import validate_lake_prefab
        assert validate_lake_prefab("lake") is None

    def test_validate_lake_prefab_returns_path_when_configured(self):
        fake = "Prefabs/WEGenerators/Water/Lake/LG_Lake_01.et"
        with patch("config.lakes.KNOWN_LAKE_PREFABS", {"lake": fake}):
            from config.lakes import validate_lake_prefab
            assert validate_lake_prefab("lake") == fake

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

    def test_lake_auto_attach_instructions_present(self):
        guide = self._make_guide()
        out = guide._phase_vegetation_water()
        assert "KNOWN_LAKE_PREFABS" in out
        assert "config/lakes.py" in out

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
