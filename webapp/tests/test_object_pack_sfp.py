"""Issue #309: SFP Objects, the object pack that is the default on Scandinavian maps.

The generator's rule is "depend on the base game only". An object pack is the
one decided exception, and it is held to the same standard as a base-game
prefab: every GUID, class, flag and dimension is a measurement, pinned here to
``fixtures/object_pack_sfp_objects.json`` (a Workbench probe of addon version
0.0.17 on Tools 1.9.0.42).

Three things can go wrong silently, and each has a test that states it
directly, with a control that proves the test can fail:

* a pack prefab with a wrong GUID or class loads as nothing, without an error
  (the #198 failure): the rows are compared with the measurement;
* a dependency written "just in case" stops the project opening for everyone
  who does not have the addon, and one that is missing stops it for everyone:
  the dependency list is derived from the layer text and compared with it;
* a pack leaking onto a map it was not chosen for: a French map must come out
  byte for byte as it did before the pack existed.

Live check (opt-in): set ``SFP_OBJECTS_DIR`` to the downloaded addon folder
and the paths and GUIDs are compared with its own ``resourceDatabase.rdb``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import buildings as B  # noqa: E402
from config.enfusion import ARMA_REFORGER_GUID  # noqa: E402
from config.object_packs import (  # noqa: E402
    OBJECT_PACKS, SCANDI_OBJECTS, SFP_OBJECTS, resolve_object_packs,
)

PACK = SFP_OBJECTS.key
FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "object_pack_sfp_objects.json").read_text(
        encoding="utf-8"
    )
)
PACK_PATHS = sorted(p for p, key in B.BUILDING_PREFAB_ADDON.items() if key == PACK)
BASE_PATHS = sorted(p for p in B.BUILDING_PREFAB_GUIDS if p not in B.BUILDING_PREFAB_ADDON)
# Catalogued with the box of the house and its children (porch and steps).
WITH_CHILDREN = {p for p in PACK_PATHS if p.endswith("_Front.et")}

VILLA_RED = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"
HOUSE04 = "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et"
COTTAGE = "Prefabs/Structures/Houses/BIS_Retex/SFP_Retex_House_Wooden_E_1I01.et"
RED_BARN = "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Hayloft_E_01_wood_red.et"
VILLAGE_HOUSE = (
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
)


# --- the measured rows -------------------------------------------------------

def test_the_fixture_is_the_pack_this_config_names():
    assert FIXTURE["addon"]["guid"] == SFP_OBJECTS.addon_guid == "5D54C511D0AF8D9B"
    assert FIXTURE["addon"]["id"] == SFP_OBJECTS.addon_id
    assert FIXTURE["addon"]["version"] == SFP_OBJECTS.measured_version
    assert SFP_OBJECTS.addon_guid != ARMA_REFORGER_GUID


def test_every_pack_row_is_in_the_measurement_and_nothing_else_is():
    assert len(PACK_PATHS) == 10
    assert set(FIXTURE["prefabs"]) == set(PACK_PATHS)
    # 12 base rows, 9 for #388, 2 halls for #413, 2 for #424, 10 for #564, 19 for #572,
    # 18 for #578.
    assert len(BASE_PATHS) == 72


@pytest.mark.parametrize("path", PACK_PATHS)
def test_a_pack_row_matches_its_measurement(path):
    measured = FIXTURE["prefabs"][path]
    assert B.BUILDING_PREFAB_GUIDS[path] == measured["guid"]
    assert re.fullmatch(r"[0-9A-F]{16}", measured["guid"])
    assert B.BUILDING_PREFAB_CLASS[path] == measured["class"]
    assert B.BUILDING_PREFAB_RELATIVE_Y[path] is measured["relative_y"]

    lo, hi = (
        (measured["tree_mins"], measured["tree_maxs"]) if path in WITH_CHILDREN
        else (measured["mins"], measured["maxs"])
    )
    width, depth = B.BUILDING_PREFAB_FOOTPRINT_M[path]
    assert width == pytest.approx(hi[0] - lo[0], abs=0.06)
    assert depth == pytest.approx(hi[2] - lo[2], abs=0.06)
    cx, cz = B.BUILDING_PREFAB_CENTRE_M[path]
    assert cx == pytest.approx((lo[0] + hi[0]) / 2, abs=0.011)
    assert cz == pytest.approx((lo[2] + hi[2]) / 2, abs=0.011)
    assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-lo[1], abs=0.011)


def test_the_porch_rows_are_the_only_ones_whose_children_change_the_box():
    """Why two rows use the box with children: for them it differs from the
    entity's own box by the porch (3 m), and for the villas not at all."""
    for path in WITH_CHILDREN:
        m = FIXTURE["prefabs"][path]
        assert (m["tree_maxs"][2] - m["tree_mins"][2]) - (m["maxs"][2] - m["mins"][2]) > 2.5
    for path in PACK_PATHS:
        if "sfp_house_01" in path:
            m = FIXTURE["prefabs"][path]
            assert m["tree_mins"][:1] + m["tree_mins"][2:] == pytest.approx(
                m["mins"][:1] + m["mins"][2:], abs=0.01)


def test_the_class_has_no_default():
    """A pack can hold buildings of another class (SFP's pole barns are
    GenericEntity). An unmeasured path must not get a class by assumption."""
    with pytest.raises(KeyError):
        B.BUILDING_PREFAB_GUIDS["Prefabs/X/New.et"] = "0123456789ABCDEF"
        try:
            B.building_prefab_reference("Prefabs/X/New.et")
        finally:
            del B.BUILDING_PREFAB_GUIDS["Prefabs/X/New.et"]


@pytest.mark.skipif(
    not os.environ.get("SFP_OBJECTS_DIR"),
    reason="SFP_OBJECTS_DIR not set; live addon database check skipped",
)
def test_live_the_addon_database_has_every_path_with_this_guid():
    from tests import vanilla_resources as vr

    database = vr.parse_rdb_entries(
        Path(os.environ["SFP_OBJECTS_DIR"]) / "resourceDatabase.rdb")
    assert len(database) > 500              # the reader understood the file
    for path in PACK_PATHS:
        assert database.get(path) == B.BUILDING_PREFAB_GUIDS[path], path
    # The control: a base-game building is not in the addon, so a match
    # above is not the reader echoing whatever it is asked for.
    assert not any(path in database for path in BASE_PATHS)


# --- which maps get the pack ---------------------------------------------------

def _sfp(option, code):
    """Whether SFP Objects is on, with the other pack's switch off (#766;
    both together are in test_object_pack_scandi.py)."""
    packs = resolve_object_packs({"object_pack": option, "scandi_objects": "none"}, code)
    assert set(packs) <= {SFP_OBJECTS}
    return bool(packs)


def test_scandinavia_gets_the_pack_by_default_and_nobody_else():
    for code in ("SE", "NO", "DK", "se"):
        assert _sfp(None, code) and _sfp("auto", code)
    for code in ("FI", "FR", "DE", "EE", "PL", "UNKNOWN", "", None):
        assert not _sfp(None, code) and not _sfp("auto", code)


def test_the_off_switch_and_the_forced_pack():
    assert not _sfp("none", "SE")
    assert _sfp("sfp_objects", "FR")
    assert _sfp("SFP_Objects ", "FR")


@pytest.mark.parametrize("option", ["sfp", "yes", "true", 1, True, ["sfp_objects"], {}])
def test_an_unknown_option_never_adds_a_dependency(option):
    assert not _sfp(option, "SE")
    assert resolve_object_packs({"object_pack": option}, "SE") == ()


def test_select_object_packs_reports_why(caplog):
    from services.map_generator import select_object_packs

    both = (SCANDI_OBJECTS, SFP_OBJECTS)
    assert select_object_packs({}, "SE") == (both, "default")
    assert select_object_packs({"object_pack": "auto"}, "NO") == (both, "default")
    assert select_object_packs({"object_pack": "sfp_objects"}, "FR") == ((SFP_OBJECTS,), "requested")
    assert select_object_packs({"object_pack": "none"}, "SE") == ((), "off")
    assert select_object_packs({}, "FR") == ((), "off")
    with caplog.at_level("WARNING"):
        assert select_object_packs({"object_pack": "sfp"}, "SE") == ((), "off")
    assert "Unknown object_pack option 'sfp'" in caplog.text


# --- the catalogue --------------------------------------------------------------

CATEGORIES = sorted(B.KNOWN_BUILDING_PREFABS)
SIZES = [0, 5, 20, 40, 90, 130, 165, 200, 280, 400, 700, 1200, 2500]


def test_without_a_pack_no_selection_ever_returns_a_pack_prefab():
    """The control: the base catalogue is what it was. Also for a pack key
    that has no catalogue, and with a variant key supplied."""
    for pack in (None, "", "no_such_pack"):
        for category in CATEGORIES:
            for size in SIZES:
                side = max(size, 1) ** 0.5
                chosen = B.select_building_prefab(
                    category, size, (side * 1.5, side / 1.5),
                    pack=pack, variant_key=12345,
                )
                assert chosen in BASE_PATHS, (pack, category, size, chosen)
                assert chosen == B.select_building_prefab(
                    category, size, (side * 1.5, side / 1.5))


def test_the_pack_changes_houses_and_barns_and_nothing_else():
    changed, same = set(), set()
    for category in CATEGORIES:
        for size in SIZES:
            base = B.select_building_prefab(category, size)
            packed = B.select_building_prefab(category, size, pack=PACK)
            (changed if packed != base else same).add(category)
            if packed != base:
                assert packed in PACK_PATHS
    assert changed == {"Building_House", "Building_Residential",
                       "Building_Generic", "Building_Barn",
                       "Building_Farmhouse",                 # #388
                       "Building_Outbuilding"}               # #397: red barn on top
    # A church, a shop, an office, a garage, a shed, an apartment block:
    # Everon's on every map, with or without the pack.
    assert same - changed == set(CATEGORIES) - changed
    # #388 adds the school, the civic building and the fire station; #413
    # the hall; #424 the hangar, the terminal and the control tower; #564
    # the technical building (transformer kiosk) and the police villa; plan
    # 5 C (#572) the military buildings and the bunkers; #578 the shop house,
    # the pub, the restaurant, the hotel and the kiosk; #766 the carport, the
    # hut, the outhouse, the station and the boathouse, which only the other
    # pack asks for.
    assert len(same - changed) == 27


def test_the_generic_ladder_runs_shed_cottage_house_villa_barn():
    def pick(m2):
        return B.select_building_prefab("Building_Generic", m2, pack=PACK)

    assert pick(12).endswith("Shed_01.et")              # still the base shed
    assert pick(80) == COTTAGE
    assert pick(140) == HOUSE04
    assert pick(200) == VILLA_RED
    assert pick(450) == RED_BARN
    assert pick(0) == HOUSE04                           # unknown size: the default


def test_a_farm_building_is_a_small_barn_or_the_red_one():
    assert B.select_building_prefab("Building_Barn", 120, pack=PACK).endswith(
        "Barn_E_03_closed.et")
    assert B.select_building_prefab("Building_Barn", 400, pack=PACK) == RED_BARN
    # #880: a base game barn of that size is a cowshed, a small one the barn.
    assert B.select_building_prefab("Building_Barn", 300).endswith("Barn_E_03_closed.et")
    assert B.select_building_prefab("Building_Barn", 400).endswith("CowShed_E_01_short.et")


def test_colours_are_stable_and_all_of_them_appear():
    picks = [
        B.select_building_prefab("Building_Residential", 200, pack=PACK, variant_key=osm_id)
        for osm_id in range(4000)
    ]
    again = [
        B.select_building_prefab("Building_Residential", 200, pack=PACK, variant_key=osm_id)
        for osm_id in range(4000)
    ]
    assert picks == again                                # the same map every run
    counts = Counter(p.rsplit("_", 1)[-1].removesuffix(".et") for p in picks)
    assert set(counts) == {"Red", "White", "Yellow", "Gray", "Blue", "Pink"}
    assert counts.most_common(1)[0][0] == "Red"
    assert counts["Red"] > counts["White"] > counts["Blue"]
    # No key: the catalogued member itself, so tables and guides can name it.
    assert B.select_building_prefab("Building_Residential", 200, pack=PACK) == VILLA_RED
    # An int id and the same id as text are one building.
    assert B.building_variant(VILLA_RED, 77) == B.building_variant(VILLA_RED, "77")


def test_a_variant_is_the_same_size_as_the_model_it_stands_for():
    assert B.BUILDING_PREFAB_VARIANTS
    for rep, variants in B.BUILDING_PREFAB_VARIANTS.items():
        assert rep in variants
        if B.BUILDING_PREFAB_ADDON.get(rep) == "scandi_objects":
            continue      # within a metre: test_object_pack_scandi.py (#766)
        for path in variants:
            assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == B.BUILDING_PREFAB_FOOTPRINT_M[rep]
            assert B.BUILDING_PREFAB_CENTRE_M[path] == B.BUILDING_PREFAB_CENTRE_M[rep]
            assert B.BUILDING_PREFAB_FOUNDATION_M[path] == B.BUILDING_PREFAB_FOUNDATION_M[rep]


# --- extraction ---------------------------------------------------------------

def _square(lon, lat, side_m):
    dlat = side_m / 110540.0 / 2
    dlon = side_m * 1.6 / (111320.0 * 0.5) / 2          # ~60 N, 1.6 : 1 box
    return {"type": "Polygon", "coordinates": [[
        [lon - dlon, lat - dlat], [lon + dlon, lat - dlat],
        [lon + dlon, lat + dlat], [lon - dlon, lat + dlat], [lon - dlon, lat - dlat],
    ]]}


def _osm_buildings():
    features = []
    kinds = ["yes", "house", "residential", "barn", "church", "retail", "garage"]
    for i in range(140):
        kind = kinds[i % len(kinds)]
        side = [3.0, 7.0, 9.5, 11.0, 14.0][i % 5]
        features.append({
            "type": "Feature",
            "geometry": _square(15.0 + 0.001 * (i % 12), 60.0 + 0.001 * (i // 12), side),
            "properties": {"building_type": kind, "osm_id": 900000 + i},
        })
    return {"type": "FeatureCollection", "features": features}


def test_extraction_uses_the_pack_only_when_told_to():
    from services.feature_extractor import extract_building_features

    data = _osm_buildings()
    base = extract_building_features(data, "SE")["buildings"]
    packed = extract_building_features(data, "SE", object_pack=PACK)["buildings"]
    assert len(base) == len(packed) == 140

    # Control first: without the pack, a Swedish map is all base game.
    assert all(b["enfusion_prefab"] in BASE_PATHS for b in base)

    from_pack = [b for b in packed if b["enfusion_prefab"] in PACK_PATHS]
    assert len(from_pack) > 40
    assert len({b["enfusion_prefab"] for b in from_pack}) >= 6       # colours too
    # A church stays a church, a shop a shop, a garage a garage.
    for before, after in zip(base, packed):
        if before["prefab_category"] in ("Building_Church", "Building_Commercial",
                                         "Building_Garage"):
            assert after["enfusion_prefab"] == before["enfusion_prefab"]
    # The yaw is computed for the prefab that was actually chosen.
    for b in from_pack:
        assert b["rotation_deg"] == B.building_yaw_deg(
            b["enfusion_prefab"], b["footprint_bearing_deg"])


# --- the layer and the dependency list ------------------------------------------

_BLOCK_RE = re.compile(
    r'^(?P<cls>\w+) : "\{(?P<guid>[0-9A-F]{16})\}(?P<path>[^"]+)" \{', re.MULTILINE,
)
_DEPENDENCIES_RE = re.compile(r' Dependencies \{\n((?:  "[0-9A-F]{16}"\n)+) \}\n')


class _Flat:
    def transform_points(self, points, elevation_array=None):
        return [{"x": round(p["x"] * 1000, 3), "y": 12.5, "z": round(p["y"] * 1000, 3)}
                for p in points]


def _generator(paths):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    buildings = [
        {"center": [0.3 + 0.06 * (i % 20), 0.3 + 0.06 * (i // 20)],
         "enfusion_prefab": path, "rotation_deg": 10.0 + i, "building_type": "yes",
         "name": "", "osm_id": 400000 + i}
        for i, path in enumerate(paths)
    ]
    return EnfusionProjectGenerator(
        map_name="PackMap",
        metadata={
            "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
        },
        road_data={"roads": []},
        transformer=_Flat(),
        elevation_array=None,
        building_data={"buildings": buildings},
    )


def _dependencies(gproj: str) -> list[str]:
    match = _DEPENDENCIES_RE.search(gproj)
    assert match, gproj
    return re.findall(r'"([0-9A-F]{16})"', match.group(1))


def test_pack_prefabs_are_written_with_their_own_guid_and_class():
    gen = _generator(PACK_PATHS + BASE_PATHS)
    gen._reset_naming_state()
    layer = gen._generate_buildings_layer()
    blocks = {m["path"]: m for m in _BLOCK_RE.finditer(layer)}
    assert set(blocks) == set(PACK_PATHS + BASE_PATHS)        # presence first
    for path in PACK_PATHS:
        assert blocks[path]["guid"] == FIXTURE["prefabs"][path]["guid"]
        assert blocks[path]["cls"] == FIXTURE["prefabs"][path]["class"]
        # Never the addon's GUID in front of a path: that form resolves to
        # nothing (#198).
        assert blocks[path]["guid"] != SFP_OBJECTS.addon_guid
    # RELATIVE_Y rows stand on the ground: layer Y is the height above the
    # terrain at 12.5 m, 0 unless the floor is lifted clear of it (#540) or
    # a stepless door is set down to a step (#541, the villa).
    from config.buildings import building_floor_lift_m, building_sink_m
    sunk = 0
    for path in PACK_PATHS:
        coords = re.search(
            re.escape(path) + r'" \{[^\n]*\n coords \S+ (\S+) \S+\n', layer)
        expected = building_floor_lift_m(path) - building_sink_m(path)
        sunk += expected < 0
        assert float(coords.group(1)) == pytest.approx(expected, abs=1e-3)
    assert sunk                                                 # presence first


def test_the_project_depends_on_the_addon_exactly_when_the_layer_uses_it(tmp_path):
    gen = _generator(PACK_PATHS + BASE_PATHS)
    files = gen.generate_all(tmp_path)
    layer = Path(files["buildings.layer"]).read_text(encoding="utf-8")
    gproj = Path(files["addon.gproj"]).read_text(encoding="utf-8")

    used = sum(1 for m in _BLOCK_RE.finditer(layer) if m["path"] in PACK_PATHS)
    assert used == len(PACK_PATHS) > 0
    assert gen.object_pack_dependencies() == [{
        "key": PACK, "name": "SFP Objects", "addon_id": "SFPObjects",
        "addon_guid": "5D54C511D0AF8D9B", "measured_version": "0.0.17",
        "buildings": used,
    }]
    assert _dependencies(gproj) == [ARMA_REFORGER_GUID, "5D54C511D0AF8D9B"]
    assert list(files)[0] == "addon.gproj"          # the dict keeps its order


def test_a_map_without_pack_prefabs_depends_on_the_base_game_alone(tmp_path):
    """The control, and the regression guard for every non-Scandinavian
    map: the project file is what it has always been."""
    gen = _generator(BASE_PATHS)
    files = gen.generate_all(tmp_path)
    gproj = Path(files["addon.gproj"]).read_text(encoding="utf-8")
    assert gen.object_pack_dependencies() == []
    assert _dependencies(gproj) == [ARMA_REFORGER_GUID]
    assert gproj.startswith(
        'GameProject {\n ID "PackMap"\n GUID "' + gen.project_guid + '"\n'
        ' TITLE "PackMap - Generated Terrain"\n Dependencies {\n'
        '  "' + ARMA_REFORGER_GUID + '"\n }\n Configurations {\n'
    ) and gproj.endswith("  GameProjectConfig HEADLESS {\n  }\n }\n}")
    assert SFP_OBJECTS.addon_guid not in "".join(
        Path(p).read_text(encoding="utf-8") for p in files.values())


def test_a_pack_building_dropped_from_the_layer_is_not_a_dependency(tmp_path):
    """Selected is not used: a pack house that lands off the terrain is not
    written, so the addon is not required."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = _generator([VILLA_RED])
    gen.building_data["buildings"][0]["center"] = [99.0, 99.0]      # 99 km out
    files = gen.generate_all(tmp_path)
    layer = Path(files["buildings.layer"]).read_text(encoding="utf-8")
    assert "sfp_house_01" not in layer
    assert _dependencies(Path(files["addon.gproj"]).read_text(encoding="utf-8")) == [
        ARMA_REFORGER_GUID]
    assert isinstance(gen, EnfusionProjectGenerator)


def test_a_reused_generator_does_not_carry_a_dependency_forward(tmp_path):
    gen = _generator([VILLA_RED])
    gen.generate_all(tmp_path / "a")
    assert gen.object_pack_dependencies()
    gen.building_data = {"buildings": [dict(gen.building_data["buildings"][0],
                                            enfusion_prefab=VILLAGE_HOUSE)]}
    files = gen.generate_all(tmp_path / "b")
    assert gen.object_pack_dependencies() == []
    assert _dependencies(Path(files["addon.gproj"]).read_text(encoding="utf-8")) == [
        ARMA_REFORGER_GUID]


# --- the manifest and the guide ---------------------------------------------------

_DEP = {"key": PACK, "name": "SFP Objects", "addon_id": "SFPObjects",
        "addon_guid": "5D54C511D0AF8D9B", "measured_version": "0.0.17", "buildings": 37}


def test_the_manifest_lists_the_addon_an_importer_must_have():
    from services.import_manifest import build_import_manifest

    with_pack = build_import_manifest("M", {"object_pack": {
        "selected": PACK, "reason": "default", "dependencies": [_DEP]}})
    assert with_pack["project"]["depends_on"] == [ARMA_REFORGER_GUID, "5D54C511D0AF8D9B"]
    assert with_pack["project"]["required_addons"] == [{
        "name": "SFP Objects", "addon_id": "SFPObjects",
        "addon_guid": "5D54C511D0AF8D9B", "measured_version": "0.0.17", "buildings": 37,
    }]

    for metadata in ({}, {"object_pack": None},
                     {"object_pack": {"selected": PACK, "reason": "default", "dependencies": []}}):
        plain = build_import_manifest("M", metadata)
        assert plain["project"]["depends_on"] == [ARMA_REFORGER_GUID]
        assert plain["project"]["required_addons"] == []


def _guide(metadata: dict) -> str:
    from services.setup_guide_generator import SetupGuideGenerator

    gen = SetupGuideGenerator("PackMap", metadata)
    return "\n\n".join(s for s in (
        gen._header(), gen._required_addons_banner(), gen._prerequisites(),
        gen._phase_vegetation_water(),
    ) if s)


def test_the_guide_names_the_addon_before_anything_else():
    text = _guide({"object_pack": {"selected": PACK, "reason": "default",
                                   "dependencies": [_DEP]}})
    banner = text.index("This project needs a Workshop addon")
    assert banner < text.index("## Prerequisites")
    assert "**SFP Objects**" in text and "`5D54C511D0AF8D9B`" in text
    assert "37 building(s)" in text
    assert "does not open" in text
    assert "dependency '<ID>' can't be added" in text
    assert '"object_pack": "none"' in text
    # The table names the pack's houses, cottage first.
    row = next(l for l in text.splitlines() if l.startswith("| `yes`"))
    order = [row.index(n) for n in ("`Shed_01`", "`SFP_Retex_House_Wooden_E_1I01`",
                                    "`House_House04_Front`", "`sfp_house_01_Red`")]
    assert order == sorted(order)
    barn = next(l for l in text.splitlines() if l.startswith("| `barn`"))
    assert "`Barn_E_03_closed` under ~" in barn and "`Hayloft_E_01_wood_red` from ~" in barn
    assert "Object pack: SFP Objects" in text and "the default for this map's country" in text


def test_the_guide_of_a_map_without_the_pack_does_not_mention_it():
    for metadata in ({}, {"object_pack": {"selected": None, "reason": "off",
                                          "dependencies": []}}):
        text = _guide(metadata)
        assert "Workshop addon" not in text
        assert "SFP" not in text and "sfp_house" not in text
        barn = next(l for l in text.splitlines() if l.startswith("| `barn`"))
        # #880: the base game's barn, and its cowsheds for the large ones.
        assert "`Barn_E_03_closed` under ~" in barn and "`CowShed_E_01_long` from ~" in barn


def test_a_selected_pack_that_placed_nothing_asks_for_no_addon():
    text = _guide({"object_pack": {"selected": PACK, "reason": "default",
                                   "dependencies": []}})
    assert "This project needs a Workshop addon" not in text
    assert "0 building(s)" in text          # the table still describes the pack


def test_the_guide_says_how_much_ground_was_moved():
    text = _guide({"elevation": {"building_pads": {
        "considered": 400, "levelled": 61, "too_steep": 2, "fell_back": 7,
        "still_open": 3, "max_cut_m": 1.84, "max_fill_m": 2.31}}})
    assert "levelled under 61 building(s)" in text
    assert "largest cut 1.8 m" in text and "2.3 m" in text
    assert "7 plot(s) could not be levelled" in text
    assert "3 building(s) still stand over ground lower" in text
    quiet = _guide({"elevation": {"building_pads": {
        "considered": 400, "levelled": 61, "fell_back": 0, "still_open": 0,
        "max_cut_m": 1.0, "max_fill_m": 1.0}}})
    assert "could not be levelled" not in quiet and "still stand over" not in quiet
    assert "levelled under" not in _guide({"elevation": {"building_pads": {
        "considered": 400, "levelled": 0}}})
    assert "levelled under" not in _guide({})


# --- the ground under the Swedish houses -------------------------------------------

def test_the_villa_is_levelled_on_a_slope_the_village_house_shrugs_off():
    """Real table values, no patching: 3 % of slope, falling away from the
    villa's origin (its origin is 2.8 m off the middle of its box, so the far
    end hangs 10 m out). The villa has 0.15 m of foundation, House04 0.77 m,
    the base game's village house 4.37 m. House04's floor is only 0.23 m up,
    so the uphill side of the slope rises into it and it is levelled too
    (#540); the village house's box is short enough to keep its ground."""
    from services.building_pads import level_building_pads, place_building
    from tests.test_building_pads import (
        CELL, _Transformer, _building, _gap_under, _slope,
    )

    ground = _slope(-0.03)
    for prefab, expect_pad in ((VILLA_RED, True), (HOUSE04, True), (VILLAGE_HOUSE, False)):
        building = _building(prefab, 300, 300, rotation=20.0)
        placed = place_building(building, _Transformer())
        before = _gap_under(ground, prefab, *placed.origin, placed.yaw_deg)
        out, stats = level_building_pads(ground, [building], _Transformer(), CELL)
        assert (stats["levelled"] == 1) is expect_pad, prefab
        if expect_pad:
            assert before > 0.05 or stats["floor_breached"] == 1
            assert _gap_under(out, prefab, *placed.origin, placed.yaw_deg) <= 1e-6
            assert stats["floor_still_breached"] == 0
        else:
            assert before <= 0.0 and np.array_equal(out, ground)


# --- the page ---------------------------------------------------------------------

def test_the_page_has_the_switch_and_sends_the_option():
    static = WEBAPP_DIR / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "js" / "app.js").read_text(encoding="utf-8")
    assert re.search(r'<input[^>]+id="opt-object-pack"[^>]+checked', html)
    assert "object_pack: document.getElementById('opt-object-pack').checked ? 'auto' : 'none'" in script
    assert set(OBJECT_PACKS) == {"scandi_objects", "sfp_objects"}
