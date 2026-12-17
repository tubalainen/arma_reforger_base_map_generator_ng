"""
Tests for the SetupGuideGenerator (Phase 1 / task G1 + G6 corrections).

G1: surfaces with 0% coverage must not produce setup-guide steps. Walking
    the user through importing an empty mask wastes time and breeds
    distrust of the rest of the guide.

G6: §5 (Roads) must reflect the new auto-attached RoadGeneratorEntity
    behavior — not the old "right-click each spline" workflow.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))


def _metadata(surfaces_present, coverage_per_surface, road_count=0) -> dict:
    return {
        "heightmap": {
            "dimensions": "2049x2049",
            "grid_cell_size_m": 2.0,
            "terrain_size_m": 4096,
        },
        "elevation": {
            "min_elevation_m": 0,
            "max_elevation_m": 100,
            "height_scale": 0.03125,
            "height_offset": 0,
        },
        "surface_masks": {
            "count": len(surfaces_present),
            "surfaces": surfaces_present,
            "surfaces_present": surfaces_present,
            "coverage": {
                "per_surface": coverage_per_surface,
                "recommended_default": "grass",
                "recommended_default_material": "Grass_01.emat",
            },
            "block_saturation": {"violations": 0, "total_blocks": 0},
        },
        "roads": {
            "total_segments": road_count,
            "by_surface": {"asphalt": road_count} if road_count else {},
            "by_type": {"primary": road_count} if road_count else {},
        },
        "features": {},
        "satellite": {},
        "input": {"bbox": {"south": 0, "north": 1, "west": 0, "east": 1}},
        "enfusion_import": {"recommended_settings": {}},
        "coordinate_transform": {},
    }


class TestSurfaceCoverageFiltering:
    """Which surfaces the surface-painting phase walks the user through.

    G1 used to skip any surface at 0.0% dominant coverage. #267 reversed
    that: `surfaces_present` is the writer's record of the PNGs it wrote, and
    a written mask at 0.0% is a thin linear surface (a shoreline, a short
    road) that ships in the ZIP. Skipping it left a file nobody imported. A
    surface the writer dropped is simply not in `surfaces_present`.
    """

    def test_unwritten_surface_is_skipped(self, tmp_path):
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _metadata(
            surfaces_present=["grass", "asphalt"],
            coverage_per_surface={
                "grass": {"percentage": 75.0},
                "asphalt": {"percentage": 25.0},
                "rock": {"percentage": 0.0},
            },
        )
        gen = SetupGuideGenerator("TestMap", meta)
        guide = gen._phase_surface_painting()

        # The written asphalt surface is walked through.
        assert "Import Asphalt" in guide
        # Rock has a coverage entry but no PNG: no import step.
        assert "Import Rock" not in guide
        assert "surface_rock.png" not in guide

    def test_all_surfaces_present_when_all_have_coverage(self, tmp_path):
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _metadata(
            surfaces_present=["grass", "asphalt", "rock"],
            coverage_per_surface={
                "grass": {"percentage": 60.0},
                "asphalt": {"percentage": 30.0},
                "rock": {"percentage": 10.0},
            },
        )
        gen = SetupGuideGenerator("TestMap", meta)
        guide = gen._phase_surface_painting()

        assert "Import Asphalt" in guide
        assert "Import Rock" in guide

    def test_written_surface_at_zero_percent_is_imported(self, tmp_path):
        """#267: a written linear mask must get its import step."""
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _metadata(
            surfaces_present=["grass", "asphalt", "water_edge"],
            coverage_per_surface={
                "grass": {"percentage": 80.0},
                "asphalt": {"percentage": 20.0},
                "water_edge": {"percentage": 0.0, "any_coverage_pct": 1.4},
            },
        )
        gen = SetupGuideGenerator("TestMap", meta)
        guide = gen._phase_surface_painting()

        assert "Import Water Edge (thin linear mask, painted on 1.4% of the terrain)" in guide
        assert "surface_water_edge.png" in guide

    def test_written_surface_without_coverage_data_is_still_imported(self, tmp_path):
        """Coverage bookkeeping missing is not a reason to skip a shipped file."""
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _metadata(
            surfaces_present=["grass", "asphalt", "sand"],
            coverage_per_surface={
                "grass": {"percentage": 80.0},
                "asphalt": {"percentage": 20.0},
                # sand intentionally absent
            },
        )
        gen = SetupGuideGenerator("TestMap", meta)
        guide = gen._phase_surface_painting()

        assert "Import Sand" in guide


class TestHeightmapImportStep:
    """Issue #120 + #130 — the Import Height Map dialog has labels
    ``Invert in X axis``, ``Invert in Z axis``, ``Disable blocks under
    height``, ``Resample heights``, ``Lowest source height is`` and
    ``Highest source height is``. ``Resample heights`` is UNCHECKED by
    default; the two source-height fields are disabled while it is off.
    The original failure mode (#120) was a user enabling Resample and
    accepting Lowest=0 / Highest=1, which silently flattens every
    imported heightmap into a 0–1 m strip — their heightmap.asc ranged
    from -1.98 m to +23.29 m but HeightMap.desc came out as
    ``ResampleMinHeight 0 / ResampleMaxHeight 1``. v1.5.11 also fixed
    issue #130: the guide previously named the dialog fields with
    invented labels (``Invert X Axis``, ``Min Height``, ``Max Height``,
    ``Resample to specified range``) that don't exist in Workbench,
    leaving users unable to find them."""

    def test_heightmap_phase_uses_real_workbench_field_labels(self):
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _metadata(["grass"], {"grass": {"percentage": 100.0}})
        meta["elevation"]["min_elevation_m"] = -1.981
        meta["elevation"]["max_elevation_m"] = 23.289

        guide = SetupGuideGenerator("TestMap", meta)._phase_terrain_creation()

        # The exact field labels Workbench shows the user (issue #130).
        assert "**Invert in X axis**" in guide
        assert "**Invert in Z axis**" in guide
        assert "**Disable blocks under height**" in guide
        assert "**Resample heights**" in guide
        assert "**Lowest source height is**" in guide
        assert "**Highest source height is**" in guide
        # The project's actual elevation range — not 0/1.
        assert "-1.981" in guide
        assert "23.289" in guide
        # The load-bearing instruction: keep Resample unchecked.
        assert "UNCHECKED" in guide

    def test_import_confirmation_and_normal_map_dialog_1_9(self):
        """#322: on Tools 1.9.0.42 the import asks "Nonundoable action"
        (Yes/No) before it runs, and the Generate Normal/Vegetation Map
        dialog opens by itself afterwards. Labels read by UI Automation."""
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator(
            "TestMap", _metadata(["grass"], {"grass": {"percentage": 100.0}})
        )._phase_terrain_creation()
        step22 = guide[guide.index("### Step 2.2"):guide.index("### Step 2.3")]
        step23 = guide[guide.index("### Step 2.3"):guide.index("### Step 2.4")]

        assert "**Import height map...**" in step22
        assert "**Import heightmap** file dialog" in step22
        assert "Click **OK**" in step22
        assert "Click **Import**" not in step22, "the dialog's button is OK"
        assert "**Nonundoable action**" in step22
        assert "Click **Yes**" in step22
        assert step22.index("Click **OK**") < step22.index("**Nonundoable action**")
        assert "**Importing height map**" in step22

        assert "opens by itself" in step23
        assert "**Generate Normal/Vegetation Map**" in step23
        assert "do **not** need to click" in step23
        assert "**Generate normal/vegetation map...**" in step23
        assert "Set normal map options" not in guide
        assert "Tools 1.9.0.42" in step23

    def test_disable_blocks_under_height_matches_workbench_1_9(self):
        """#349: on Tools 1.9.0.42 the field shows 0 on a new project (read
        by UI Automation), not -1e+06; 0, -1000 and 30 saved byte-identical
        terrain for an .asc import with Resample off. The confirmation
        dialog does not always appear, so the guide makes it conditional."""
        from services.setup_guide_generator import SetupGuideGenerator

        gen = SetupGuideGenerator(
            "TestMap", _metadata(["grass"], {"grass": {"percentage": 100.0}})
        )
        guide = gen._phase_terrain_creation()
        step22 = guide[guide.index("### Step 2.2"):guide.index("### Step 2.3")]

        assert "1e+06" not in guide
        assert "| **Disable blocks under height** | `0` (shown on a new project" in step22
        assert "byte-identical" in step22
        assert "HeightMap.desc" in step22
        assert "If a dialog titled **Nonundoable action**" in step22

    def test_heightmap_phase_does_not_use_invented_labels(self):
        """Issue #130 regression — the previous wording invented labels
        (Min Height / Max Height / Resample to specified range / Invert X
        Axis) that don't exist in the Workbench dialog. If anyone
        reintroduces them, this test catches it."""
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator(
            "TestMap", _metadata(["grass"], {"grass": {"percentage": 100.0}})
        )._phase_terrain_creation()

        assert "Min Height" not in guide
        assert "Max Height" not in guide
        assert "Resample to specified range" not in guide
        assert "Invert X Axis" not in guide
        assert "Invert Z Axis" not in guide

    def test_heightmap_phase_warns_about_dialog_defaults(self):
        from services.setup_guide_generator import SetupGuideGenerator

        meta = _metadata(["grass"], {"grass": {"percentage": 100.0}})
        guide = SetupGuideGenerator("TestMap", meta)._phase_terrain_creation()

        # The narrative that explains *why* enabling Resample is wrong
        # for .asc imports — without this, future-us will silently delete
        # the table thinking the explicit values are redundant.
        assert "#120" in guide
        assert "Resample heights" in guide


class TestRoadsPhaseGuide:
    """#314: every road spline carries its RoadGeneratorEntity, and the guide
    says so from the count the roads layer wrote. A generator loads empty;
    the guide must never say the roads are built."""

    def test_no_roads_skipped_message(self):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = _metadata(["grass"], {"grass": {"percentage": 100.0}}, road_count=0)
        guide = SetupGuideGenerator("TestMap", meta)._phase_roads()
        # v1.4.0 — bootstrap-entities phase was inserted, so Roads is now Phase 6.
        assert "Phase 6: Roads (Skipped)" in guide

    @staticmethod
    def _guide(generators, splines=12, built=None):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = _metadata(["grass"], {"grass": {"percentage": 100.0}}, road_count=12)
        meta["road_generators"] = {"splines": splines, "generators": generators}
        if built is not None:
            meta["road_generators"]["roads_built"] = built
        return SetupGuideGenerator("TestMap", meta)

    def test_roads_written_built_are_called_built(self):
        """#353: every generator carries its road, so nothing is to build."""
        gen = self._guide(12, built=12)
        phase = gen._phase_roads()
        assert "**The roads are built in the layer.**" in phase
        assert "## Phase 6: Roads (generators and roads in place)" in phase
        assert "### Step 5.2: Check the Roads" in phase
        assert "with the road built under it" in gen._roads_overview_line()
        assert "Nothing to build: the roads are already in `roads.layer`." in phase
        assert '     ID "556C6556FAB8EA7A"' in phase
        assert "A generator loads empty" not in phase
        assert "A script that asks every generator to rebuild" not in phase
        quick = gen._road_generator_quick_line()
        assert "**with the road already built**" in quick
        assert "loads empty" not in quick

    def test_some_roads_written_built_name_the_rest(self):
        gen = self._guide(12, built=9)
        phase = gen._phase_roads()
        assert "**9 of the 12 roads are built in the layer.**" in phase
        assert "The other 3 generators were written without one" in phase
        # The rest still need the rebuild, so its measurements stay.
        assert "A script that asks every generator to rebuild" in phase
        assert "The other 3 load empty" in gen._road_generator_quick_line()

    def test_generators_in_layer_are_counted_and_not_called_built(self):
        gen = self._guide(12)
        phase = gen._phase_roads()
        assert "12 of 12 road splines carry their `RoadGeneratorEntity`" in phase
        assert "A generator loads empty" in phase
        assert "### Step 5.2: Build the Roads" in phase
        assert "OnShapeChanged" in phase
        assert "## Phase 6: Roads (generators in place, built in Workbench)" in phase
        # The old manual-attach procedure is gone, and so is the 4 % story.
        assert "Add Child Entity" not in phase
        assert "4%" not in phase
        assert "12 of 12 splines carry" in gen._road_generator_quick_line()

    def test_splines_without_a_generator_are_named(self):
        phase = self._guide(10)._phase_roads()
        assert "10 of 12 road splines" in phase
        assert "The other 2 spline(s) have no known prefab GUID" in phase

    def test_no_generators_written_asks_for_the_attach(self):
        gen = self._guide(0)
        phase = gen._phase_roads()
        assert "No road generator is written" in phase
        assert "carry their `RoadGeneratorEntity`" not in phase
        assert "No `RoadGeneratorEntity` is written" in gen._road_generator_quick_line()


class TestDataSourcesAppendix:
    """Issue #75 — every generated SETUP_GUIDE.md must include a per-generation
    record of which APIs/datasets supplied the data, plus attribution."""

    def _meta_with_sources(
        self,
        elevation_source: str,
        elevation_res_m,
        satellite_source: str | None,
        feature_sources: dict | None,
        countries=("SE",),
    ) -> dict:
        m = _metadata(["grass"], {"grass": {"percentage": 100.0}})
        m["elevation"]["source"] = elevation_source
        m["elevation"]["resolution_m"] = elevation_res_m
        m["input"]["countries"] = list(countries)
        m["input"]["primary_country"] = countries[0]
        if satellite_source is not None:
            m["satellite"] = {"source": satellite_source, "dimensions": "8192x8192"}
        if feature_sources is not None:
            m["feature_sources"] = feature_sources
        return m

    def test_sweden_with_lantmateriet_lists_actual_providers(self):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = self._meta_with_sources(
            elevation_source="Lantmäteriet STAC Höjd (1 m)",
            elevation_res_m=1,
            satellite_source="Lantmäteriet STAC Bild (most recent orthophoto)",
            feature_sources={
                "roads": "OpenStreetMap (Overpass)",
                "buildings": "OpenStreetMap (Overpass)",
                "water": "Lantmäteriet Hydrografi + Marktäcke",
                "forests": "Lantmäteriet Marktäcke",
                "land_use": "Lantmäteriet Marktäcke",
            },
            countries=("SE",),
        )

        guide = SetupGuideGenerator("TestMap", meta)._appendix_data_sources()

        assert "Appendix D: Data Sources" in guide
        assert "Lantmäteriet STAC Höjd (1 m)" in guide
        assert "1 m resolution" in guide
        assert "Lantmäteriet STAC Bild" in guide
        assert "Lantmäteriet Hydrografi + Marktäcke" in guide
        assert "Lantmäteriet Marktäcke" in guide
        assert "OpenStreetMap (Overpass)" in guide
        # Attribution lines must fire for OSM AND Lantmäteriet.
        assert "Open Database License" in guide  # OSM ODbL
        assert "CC0" in guide  # Lantmäteriet
        # Sentinel-2 attribution must NOT appear when we used Lantmäteriet imagery.
        assert "Sentinel-2 Cloudless" not in guide
        # Natural Earth attribution is always present.
        assert "Natural Earth" in guide

    def test_global_osm_only_path_lists_osm_for_every_category(self):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = self._meta_with_sources(
            elevation_source="Copernicus DEM GLO-30 (AWS Open Data)",
            elevation_res_m=30,
            satellite_source="Sentinel-2 Cloudless (EOX)",
            feature_sources={
                "roads": "OpenStreetMap (Overpass)",
                "buildings": "OpenStreetMap (Overpass)",
                "water": "OpenStreetMap (Overpass)",
                "forests": "OpenStreetMap (Overpass)",
                "land_use": "OpenStreetMap (Overpass)",
            },
            countries=("US",),
        )

        guide = SetupGuideGenerator("TestMap", meta)._appendix_data_sources()

        assert "Copernicus DEM GLO-30" in guide
        assert "30 m resolution" in guide
        assert "Sentinel-2 Cloudless" in guide
        # All five feature categories report OSM.
        assert guide.count("OpenStreetMap (Overpass)") >= 5
        # Lantmäteriet attribution must NOT appear when nothing came from there.
        assert "Lantmäteriet" not in guide
        # Sentinel-2 + Copernicus + OSM attribution all present.
        assert "Sentinel data 2024" in guide
        assert "Copernicus Data License" in guide
        assert "Open Database License" in guide

    def test_appendix_renders_without_feature_sources_metadata(self):
        """Backwards compatibility: older metadata.json without `feature_sources`
        must still produce a valid appendix (just without the per-category table
        contents)."""
        from services.setup_guide_generator import SetupGuideGenerator
        meta = self._meta_with_sources(
            elevation_source="AWS COP30",
            elevation_res_m=30,
            satellite_source="Sentinel-2 Cloudless (EOX)",
            feature_sources=None,
        )

        guide = SetupGuideGenerator("TestMap", meta)._appendix_data_sources()
        assert "Appendix D: Data Sources" in guide
        assert "(no per-category source info recorded)" in guide

    def test_next_steps_renumbered_to_appendix_e(self):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = _metadata(["grass"], {"grass": {"percentage": 100.0}})
        gen = SetupGuideGenerator("TestMap", meta)
        assert "Appendix E: Next Steps" in gen._appendix_next_steps()

    def test_full_generate_includes_data_sources_section(self, tmp_path):
        """End-to-end: the new appendix must appear in the actual file written
        by `.generate()`, not just be callable in isolation."""
        from services.setup_guide_generator import SetupGuideGenerator
        meta = self._meta_with_sources(
            elevation_source="Lantmäteriet STAC Höjd (1 m)",
            elevation_res_m=1,
            satellite_source="Lantmäteriet STAC Bild (most recent orthophoto)",
            feature_sources={
                "roads": "OpenStreetMap (Overpass)",
                "buildings": "OpenStreetMap (Overpass)",
                "water": "Lantmäteriet Hydrografi",
                "forests": "Lantmäteriet Marktäcke",
                "land_use": "Lantmäteriet Marktäcke",
            },
            countries=("SE",),
        )
        meta["map_name"] = "TestMap"

        gen = SetupGuideGenerator("TestMap", meta)
        path = gen.generate(tmp_path)
        body = path.read_text(encoding="utf-8")

        assert "Appendix D: Data Sources" in body
        assert "Appendix E: Next Steps" in body
        # Data sources section appears before Next Steps in the rendered file.
        assert body.index("Appendix D: Data Sources") < body.index("Appendix E: Next Steps")


class TestBuildMetadataFeatureSources:
    """Issue #75 — build_metadata must propagate feature_sources into metadata.json."""

    def _minimal_results(self) -> dict:
        return {
            "polygon_coords": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "options": {},
            "country_info": {
                "bbox": {"south": 0, "north": 1, "west": 0, "east": 1},
                "countries": ["SE"],
                "primary_country": "SE",
                "crs": "EPSG:3006",
            },
            "elevation_result": {"source": "Lantmäteriet STAC Höjd (1 m)", "resolution_m": 1},
            "heightmap_result": {
                "dimensions": "2049x2049",
                "terrain_grid_size": "2048x2048",
                "terrain_size_m": 4096,
                "grid_cell_size_m": 2.0,
                "min_elevation": 0,
                "max_elevation": 100,
                "height_scale": 0.03125,
                "dialog_height_scale": 0.03125,
                "height_offset": 0,
            },
            "surface_result": {"mask_count": 1, "surfaces": ["grass"]},
            "road_result": {"stats": {"total": 0, "by_surface": {}, "by_type": {}}},
            "features": {"summary": {}},
        }

    def test_feature_sources_round_trip(self):
        from services.map_generator import build_metadata
        sources = {
            "roads": "OpenStreetMap (Overpass)",
            "water": "Lantmäteriet Hydrografi",
            "forests": "Lantmäteriet Marktäcke",
        }
        meta = build_metadata(**self._minimal_results(), feature_sources=sources)
        assert meta["feature_sources"] == sources

    def test_no_feature_sources_omits_the_key(self):
        from services.map_generator import build_metadata
        meta = build_metadata(**self._minimal_results())
        assert "feature_sources" not in meta


class TestTroubleshootingAppendix:
    """Appendix C must walk users through the post-import reopen crash
    (issue #120). The chain is: maps generated before v1.5.7 lack the
    `GenericWorldEntity world {…}` block (env materials missing), and
    NVTT's cubemap baker null-derefs on the next world reload. The fix is
    to regenerate against v1.5.7+. The troubleshooting text must say so
    explicitly so a user hitting the crash on an old bundle knows which
    version banner to look for."""

    def _gen(self):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = _metadata(
            surfaces_present=["grass"],
            coverage_per_surface={"grass": {"percentage": 100.0}},
        )
        return SetupGuideGenerator("TestMap", meta)

    def test_issue_120_section_is_present(self):
        guide = self._gen()._appendix_troubleshooting()
        assert (
            "### Workbench crashes on world reopen after heightmap import "
            "(issue #120)"
        ) in guide

    def test_issue_120_section_cites_nvtt_signature_and_v157_fix(self):
        """The crash signature and the version cutoff are the two facts a
        user actually needs to triage their old bundle. Both must appear in
        the same section."""
        guide = self._gen()._appendix_troubleshooting()
        section_start = guide.index("(issue #120)")
        # Next H3 heading bounds the #120 section.
        next_heading = guide.find("\n### ", section_start + 1)
        section = guide[section_start:next_heading] if next_heading != -1 else guide[section_start:]
        assert "nvtt::CubeSurface::toGamma" in section, (
            "crash signature missing — users won't recognise their crash.log"
        )
        assert "v1.5.6 or earlier" in section, (
            "version cutoff missing — users won't know which banner to look for"
        )
        assert "v1.5.7" in section, (
            "v1.5.7 fix version missing — users won't know what to regenerate against"
        )
        assert "default.layer" in section, (
            "file pointer missing — users need to know where the banner lives"
        )

    def test_no_sky_section_reflects_v157_restoration(self):
        """The 'No sky/atmosphere' entry used to claim Workbench rebuilds the
        env block on save (v1.5.0-1.5.6). v1.5.7 emits it directly. The
        guide must not perpetuate the old 'Workbench rebuilds it' story."""
        guide = self._gen()._appendix_troubleshooting()
        assert "Workbench rebuilds it on first" not in guide


class TestForExpertsSection:
    """Issue #156 — the SETUP_GUIDE must open with an information-only
    section for experts so they can take the addon through Workbench
    without reading the step-by-step phases. The full step-by-step guide
    must still be present below."""

    def _gen(self, **overrides):
        from services.setup_guide_generator import SetupGuideGenerator
        meta = _metadata(
            surfaces_present=["grass", "asphalt", "rock"],
            coverage_per_surface={
                "grass": {"percentage": 70.0},
                "asphalt": {"percentage": 20.0},
                "rock": {"percentage": 10.0},
            },
            road_count=42,
        )
        meta["input"]["countries"] = ["SE"]
        meta["input"]["crs"] = "EPSG:3006"
        meta["features"] = {"lakes": 3, "rivers": 1, "forest_areas": 7, "buildings": 91}
        meta["satellite"] = {"file": "satellite_map.png", "source": "Sentinel-2"}
        for k, v in overrides.items():
            meta[k] = v
        return SetupGuideGenerator("TestMap", meta)

    def test_for_experts_section_is_first_after_header(self, tmp_path):
        body = self._gen().generate(tmp_path).read_text(encoding="utf-8")
        first_h2 = body.index("\n## ")
        # The very first H2 must be the For Experts section.
        assert body[first_h2 : first_h2 + 20].startswith("\n## For Experts"), (
            "For Experts must be the first ## section after the title (issue #156)"
        )

    def test_for_experts_precedes_step_by_step(self, tmp_path):
        body = self._gen().generate(tmp_path).read_text(encoding="utf-8")
        assert body.index("## For Experts") < body.index("## Phase 1"), (
            "For Experts must appear before the step-by-step phases (issue #156)"
        )

    def test_step_by_step_guide_is_preserved(self, tmp_path):
        """The issue text is explicit: 'Keep the step by step guide as is.'
        All eight phases must still be present in the rendered output."""
        body = self._gen().generate(tmp_path).read_text(encoding="utf-8")
        for phase in (
            "## Phase 1:",
            "## Phase 2:",
            "## Phase 3:",
            "## Phase 4:",
            "## Phase 5:",
            "## Phase 6:",
            "## Phase 7:",
            "## Phase 8:",
        ):
            assert phase in body, f"step-by-step phase missing: {phase}"

    def test_for_experts_carries_facts_not_steps(self):
        """Experts get values and gotchas — not numbered steps."""
        section = self._gen()._for_experts()
        # Hard facts the section must surface.
        assert "Terrain grid size" in section
        assert "Grid cell size" in section
        assert "Height scale" in section
        assert "Invert in Z axis" in section
        assert "Resample heights" in section
        assert "Linear Color Space" in section
        assert "surface_assignments.json" in section
        assert "RoadGeneratorEntity" in section
        # Must NOT regress into step-by-step prose.
        assert "Step 1." not in section
        assert "Step 2." not in section
        assert "click **Create**" not in section.lower()


class TestRoadSplineNote:
    """#589: both road paths (roads written built, roads to build in Workbench)
    say the splines carry their own tangents, and give the manifest's count."""

    @pytest.mark.parametrize("built", [12, None])
    def test_both_road_paths_carry_the_note_once(self, built):
        phase = TestRoadsPhaseGuide._guide(12, built=built)._phase_roads()
        assert phase.count("**Every road spline carries its own tangents**") == 1
        assert "road_spline_check" in phase
        assert "none on this map." in phase
        # #478's note is gone: there are no red fans left to explain.
        assert "Red fans, quads and diamonds" not in phase
        assert "Some roads log" not in phase
        # The note is a bullet of the list, not a paragraph glued to the one before.
        assert "\n- **Every road spline" in phase

    def test_a_map_with_splines_left_says_how_many(self):
        guide = TestRoadsPhaseGuide._guide(12, built=12)
        guide.metadata["road_spline_check"] = {
            "splines_checked": 12, "splines_expected_invalid": 2, "roads_split": 3}
        phase = guide._phase_roads()
        assert "2 on this map, listed there" in phase
        assert "**3 road(s) bend too sharply" in phase
