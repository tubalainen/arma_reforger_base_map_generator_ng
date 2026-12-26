"""
Tests for EnfusionProjectGenerator — GUID uniqueness (issue #61).

Before the fix, world.ent.meta and mission.conf.meta both used project_guid,
causing a "duplicate GUID" registration error in Workbench.
"""

from __future__ import annotations

import sys
from pathlib import Path

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))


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


def _make_gen(**kwargs):
    from services.enfusion_project_generator import EnfusionProjectGenerator
    return EnfusionProjectGenerator(
        map_name="TestMap",
        metadata=_metadata(),
        transformer=_IdentityTransformer(),
        elevation_array=None,
        **kwargs,
    )


class TestGuidUniqueness:
    def test_three_guids_are_all_different(self):
        gen = _make_gen()
        assert gen.project_guid != gen.world_ent_guid, (
            "project_guid and world_ent_guid must differ"
        )
        assert gen.project_guid != gen.mission_conf_guid, (
            "project_guid and mission_conf_guid must differ"
        )
        assert gen.world_ent_guid != gen.mission_conf_guid, (
            "world_ent_guid and mission_conf_guid must differ — "
            "duplicate GUID causes Workbench registration errors (issue #61)"
        )

    def test_world_ent_meta_uses_world_ent_guid(self):
        gen = _make_gen()
        meta = gen._generate_meta("ent", "Worlds/TestMap.ent", gen.world_ent_guid)
        assert gen.world_ent_guid in meta
        assert gen.project_guid not in meta, (
            "world.ent.meta must use world_ent_guid, not project_guid"
        )

    def test_mission_conf_meta_uses_mission_conf_guid(self):
        gen = _make_gen()
        meta = gen._generate_meta("conf", "Missions/TestMap.conf", gen.mission_conf_guid)
        assert gen.mission_conf_guid in meta
        assert gen.project_guid not in meta, (
            "mission.conf.meta must use mission_conf_guid, not project_guid"
        )

    def test_mission_conf_world_reference_uses_scenario_ent_guid(self):
        """The header names the Game Master scenario, not the base world
        (#319): vanilla GM headers and Bohemia's Game Mode Setup plugin do."""
        gen = _make_gen()
        conf = gen._generate_mission_conf()
        assert f'World "{{{gen.scenario_ent_guid}}}Worlds/GM_TestMap.ent"' in conf, (
            "mission.conf World field must reference the scenario world"
        )
        assert gen.world_ent_guid not in conf, (
            "mission.conf must not name the base world: it has no game mode"
        )
        assert gen.project_guid not in conf, (
            "mission.conf must not use project_guid as a resource reference"
        )

    def test_mission_conf_loads_the_game_master_systems(self):
        """Without this line the scenario has no SCR_PersistenceSystem, and a
        server cannot save what a Game Master places. Same place and form as
        the vanilla 21_GM_Eden.conf."""
        conf = _make_gen()._generate_mission_conf()
        assert conf.count("SystemsConfig") == 1
        assert conf.splitlines()[2] == (
            ' SystemsConfig "{8DDC2A311929D52F}'
            'Configs/Systems/GameMasterSystems.conf"'
        )
        # A header that sets m_eSaveTypes to 0 turns persistence off again.
        assert "m_eSaveTypes" not in conf

    def test_guids_are_deterministic(self):
        gen1 = _make_gen()
        gen2 = _make_gen()
        assert gen1.project_guid == gen2.project_guid
        assert gen1.world_ent_guid == gen2.world_ent_guid
        assert gen1.mission_conf_guid == gen2.mission_conf_guid

    def test_guids_differ_across_map_names(self):
        from services.enfusion_project_generator import EnfusionProjectGenerator
        gen_a = EnfusionProjectGenerator(
            map_name="MapA", metadata=_metadata(),
            transformer=_IdentityTransformer(), elevation_array=None,
        )
        gen_b = EnfusionProjectGenerator(
            map_name="MapB", metadata=_metadata(),
            transformer=_IdentityTransformer(), elevation_array=None,
        )
        assert gen_a.world_ent_guid != gen_b.world_ent_guid
        assert gen_a.mission_conf_guid != gen_b.mission_conf_guid


# ---------------------------------------------------------------------------
# v1.4.7: no duplicate method definitions in EnfusionProjectGenerator
# (preventing recurrence of the silent-override bug found while fixing #85)
# ---------------------------------------------------------------------------


class TestNoDuplicateMethods:
    def test_class_has_no_duplicate_method_definitions(self):
        """Three methods (_generate_buildings_layer, _build_road_exclusion_zone,
        _building_exterior_ring) were each defined twice in the same class —
        Python silently used the second copy, so the first ~270 lines were
        unreachable dead code. Pin against recurrence."""
        import ast
        from pathlib import Path

        src_path = WEBAPP_DIR / "services" / "enfusion_project_generator.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        cls = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "EnfusionProjectGenerator"
        )
        method_names = [
            n.name for n in cls.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        counts = {}
        for name in method_names:
            counts[name] = counts.get(name, 0) + 1
        duplicates = {n: c for n, c in counts.items() if c > 1}
        assert not duplicates, (
            f"Duplicate method definitions in EnfusionProjectGenerator "
            f"(Python silently uses the second copy, first is dead code): "
            f"{duplicates}"
        )


# ---------------------------------------------------------------------------
# v1.4.7: the world files carry a version banner (issue #99); addon.gproj
# does not, because the Workshop rejects it (issue #649)
# ---------------------------------------------------------------------------


class TestGeneratorBanner:
    def test_layer_files_carry_version_banner(self, tmp_path):
        from config.enfusion import APP_VERSION
        gen = _make_gen()
        files = gen.generate_all(tmp_path)
        for key in ("default.layer", "managers.layer", "buildings.layer",
                    "roads.layer", "vegetation.layer", "water.layer", "props.layer",
                    "world.ent", "scenario.ent", "scenario.default.layer"):
            content = Path(files[key]).read_text(encoding="utf-8")
            assert content.startswith(
                f"// Generated by Arma Reforger Base Map Generator v{APP_VERSION}\n"
            ), f"{key} missing version banner"

    def test_gproj_starts_with_gameproject(self, tmp_path):
        """#649: the Workshop's upload check wants `GameProject {` as the
        first bytes of addon.gproj, as in the game's own .gproj files. A
        leading `//` banner (or a BOM) gets the upload refused with
        `uploadInvalidFileProvided`, though Workbench reads the file."""
        gen = _make_gen()
        files = gen.generate_all(tmp_path)
        raw = Path(files["addon.gproj"]).read_bytes()
        assert raw.startswith(b"GameProject {\n"), raw[:80]
        assert b"//" not in raw, "addon.gproj must hold no // comment"
        assert b"\r" not in raw and b"\t" not in raw
        raw.decode("ascii")

    def test_gproj_is_byte_for_byte_the_published_form(self, tmp_path):
        """#649: the whole file in the form Workbench writes and the
        Workshop accepted. Kvarntorp, a map of ours, as downloaded from
        the Workshop (v1.0.0, 374 bytes), reads exactly like this with its
        own ID, GUID and a second dependency; so do the published addons
        that carry the six platform configs (surveyed: 173 addon.gproj
        files, none with a comment). No newline after the last brace."""
        from config.enfusion import ARMA_REFORGER_GUID
        gen = _make_gen()
        files = gen.generate_all(tmp_path)
        raw = Path(files["addon.gproj"]).read_bytes()
        expected = (
            "GameProject {\n"
            f' ID "{gen.map_name}"\n'
            f' GUID "{gen.project_guid}"\n'
            f' TITLE "{gen.map_name} - Generated Terrain"\n'
            " Dependencies {\n"
            f'  "{ARMA_REFORGER_GUID}"\n'
            " }\n"
            " Configurations {\n"
            "  GameProjectConfig PC {\n  }\n"
            "  GameProjectConfig XBOX_ONE {\n  }\n"
            "  GameProjectConfig XBOX_SERIES {\n  }\n"
            "  GameProjectConfig PS4 {\n  }\n"
            "  GameProjectConfig PS5 {\n  }\n"
            "  GameProjectConfig HEADLESS {\n  }\n"
            " }\n"
            "}"
        ).encode("ascii")
        assert raw == expected

    def test_generator_version_is_still_in_the_package(self, tmp_path):
        """With no banner in addon.gproj, the release that made a map is
        read from the world file's banner (and from import_manifest.json,
        see test_import_manifest.py)."""
        from config.enfusion import APP_VERSION
        gen = _make_gen()
        files = gen.generate_all(tmp_path)
        first = Path(files["world.ent"]).read_text(encoding="utf-8").splitlines()[0]
        assert first.endswith(f"v{APP_VERSION}")

    def test_meta_and_conf_files_skip_banner(self, tmp_path):
        """`.meta` and `.conf` are passed through unstamped — we haven't
        verified Enfusion's parser tolerates leading // comments there.
        If someone confirms it does, this test can flip to assert presence."""
        gen = _make_gen()
        files = gen.generate_all(tmp_path)
        for key in ("world.ent.meta", "scenario.ent.meta", "mission.conf.meta", "mission.conf"):
            content = Path(files[key]).read_text(encoding="utf-8")
            assert not content.startswith("// Generated by"), (
                f"{key} unexpectedly carries the banner — confirm Enfusion "
                f"parses it correctly before flipping this test."
            )
