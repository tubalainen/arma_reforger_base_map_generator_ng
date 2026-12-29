"""Issue #883: "Ruins only" writes every building as the ruin the game leaves of it.

Three things are held here:

* the tables of ``config.building_ruins`` against the two fixtures they came
  from: what the game's prefab texts say (building -> ruin, GUID, addon) and
  what a Workbench probe measured (class, RELATIVE_Y, box);
* the rules that follow from the measurement: a ruin's layer Y is an
  altitude, a ruin is not set into the ground, a ruin lies where its building
  does, and a stand-in is placed by its own box;
* the switch: off unless asked for, and a map without it is the map it was.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import building_ruins as br  # noqa: E402
from config.buildings import (  # noqa: E402
    BUILDING_PREFAB_ADDON,
    BUILDING_PREFAB_CLASS,
    BUILDING_PREFAB_FOOTPRINT_M,
    BUILDING_PREFAB_GUIDS,
    BUILDING_PREFAB_RELATIVE_Y,
    BUILDING_PREFAB_SINK_M,
    building_layer_y,
    local_to_world,
)

FIXTURES = Path(__file__).parent / "fixtures"
GAMEDATA = json.loads((FIXTURES / "building_ruins_gamedata.json").read_text(encoding="utf-8"))
MEASURED = [
    json.loads(line)
    for line in (FIXTURES / "building_ruins_measured.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
MEASURED_BY_PATH = {row["ref"].split("}", 1)[1]: row for row in MEASURED}

VILLAGE_HOUSE = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
VILLAGE_RUIN = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/Dst/House_Village_E_1I01_ruin.et"
VILLA = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01.et"
TOWN_HOUSE = "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et"
VILLA_RUIN = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Dst/Villa_E_2I01_Ruin.et"
HALL = "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"
COWSHED_LONG = "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et"
BUNKER = "Prefabs/Structures/Military/Bunkers/Bunker_01/Bunker_01_1fp.et"
SFP_VILLA = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_Red.et"
SFP_HOUSE04 = "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et"
SO_VILLA = "Prefabs/Structures/Houses/Nordic/Villa60/SO_Villa60_PanelGul.et"
SO_CARPORT = "Prefabs/Structures/Houses/Nordic/Smahus/SO_Carport_01.et"


# --- the tables against the game's prefab texts ------------------------------

def test_the_fixture_covers_the_whole_catalogue():
    """Populated first: every guard below would pass on an empty fixture."""
    assert len(GAMEDATA["ruins"]) == 102 and len(GAMEDATA["no_ruin"]) == 10
    assert set(GAMEDATA["ruins"]) | set(GAMEDATA["no_ruin"]) == set(BUILDING_PREFAB_GUIDS)
    assert not set(GAMEDATA["ruins"]) & set(GAMEDATA["no_ruin"])


def test_every_building_names_the_ruin_the_game_data_names():
    assert br.BUILDING_OWN_RUIN == {
        building: row["ruin"] for building, row in GAMEDATA["ruins"].items()
    }


def test_every_ruin_has_the_guid_and_addon_the_game_data_gives():
    seen = {}
    for row in GAMEDATA["ruins"].values():
        seen[row["ruin"]] = (row["guid"], row["addon"])
    assert len(seen) == 67
    assert br.BUILDING_RUIN_GUIDS == {path: guid for path, (guid, _addon) in seen.items()}
    assert br.BUILDING_RUIN_ADDON == {path: addon for path, (_guid, addon) in seen.items() if addon}
    assert set(br.BUILDING_RUIN_ADDON.values()) == {"scandi_objects"}


def test_no_guid_is_shared_and_none_is_a_buildings():
    guids = list(br.BUILDING_RUIN_GUIDS.values())
    assert len(set(guids)) == len(guids)
    assert all(re.fullmatch(r"[0-9A-F]{16}", guid) for guid in guids)
    assert not set(guids) & set(BUILDING_PREFAB_GUIDS.values())
    assert not set(br.BUILDING_RUIN_GUIDS) & set(BUILDING_PREFAB_GUIDS)


def test_a_base_game_buildings_ruin_is_the_base_games():
    """A base-game building may never pull in an addon by being ruined."""
    for building, ruin in br.BUILDING_OWN_RUIN.items():
        if building not in BUILDING_PREFAB_ADDON:
            assert ruin not in br.BUILDING_RUIN_ADDON, building


# --- the tables against the Workbench probe ----------------------------------

def test_the_probe_measured_every_ruin_and_its_controls():
    assert len(MEASURED) == 70 and all(row["created"] and row["entity"] for row in MEASURED)
    assert set(MEASURED_BY_PATH) - set(br.BUILDING_RUIN_GUIDS) == {VILLAGE_HOUSE, VILLA, HALL}
    assert set(br.BUILDING_RUIN_GUIDS) <= set(MEASURED_BY_PATH)


def test_the_controls_came_back_as_the_catalogue_has_them():
    """The run is only evidence for the ruins if it tells a RELATIVE_Y
    building from an absolute one: created at layer Y 10 on ground at 50.6 m."""
    for path in (VILLAGE_HOUSE, VILLA, HALL):
        row = MEASURED_BY_PATH[path]
        assert row["class"] == BUILDING_PREFAB_CLASS[path]
        assert bool(row["relative_y"]) is BUILDING_PREFAB_RELATIVE_Y[path]
        expected = row["terrain_y"] + 10.0 if BUILDING_PREFAB_RELATIVE_Y[path] else 10.0
        assert row["origin_y"] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("path", sorted(br.BUILDING_RUIN_GUIDS))
def test_a_ruin_matches_its_measurement(path):
    row = MEASURED_BY_PATH[path]
    assert row["ref"] == "{%s}%s" % (br.BUILDING_RUIN_GUIDS[path], path)
    assert row["class"] == br.BUILDING_RUIN_CLASS[path] == "StaticModelEntity"
    assert bool(row["relative_y"]) is br.BUILDING_RUIN_RELATIVE_Y[path] is False
    assert row["origin_y"] == pytest.approx(10.0, abs=0.01)     # an altitude, not terrain + 10
    mins, maxs = row["mins"], row["maxs"]
    (w, d), (cx, cz) = br.BUILDING_RUIN_BOX_M[path]
    assert (w, d) == pytest.approx((maxs[0] - mins[0], maxs[2] - mins[2]), abs=0.011)
    assert (cx, cz) == pytest.approx(((maxs[0] + mins[0]) / 2, (maxs[2] + mins[2]) / 2), abs=0.011)


def test_a_ruin_lies_where_its_building_does():
    """The game spawns a ruin at its building's transform. Its box then lies
    on the building's, but for the one ruin of another model."""
    wrong_model = {SFP_HOUSE04, SFP_HOUSE04.replace("04_Front", "04_Yellow_Front")}
    over = {b: br.ruin_overhang_m(b, r) for b, r in br.BUILDING_OWN_RUIN.items()}
    assert {b for b, m in over.items() if m > br.BUILDING_RUIN_MAX_OVERHANG_M} == wrong_model
    assert max(m for b, m in over.items() if b not in wrong_model) == pytest.approx(1.93, abs=0.02)
    assert over[SFP_HOUSE04] == pytest.approx(8.78, abs=0.02)
    # ...and each of those is overruled by a stand-in.
    assert wrong_model <= set(br.BUILDING_RUIN_STAND_IN)


# --- which ruin a building gets ----------------------------------------------

def test_every_catalogued_building_is_ruined_or_knowingly_kept():
    kept = {p for p in BUILDING_PREFAB_GUIDS if br.building_ruin(p) is None}
    assert kept == br.BUILDING_RUIN_KEPT == {BUNKER}
    assert br.building_ruin(None) is None and br.building_ruin("Prefabs/Nope.et") is None


def test_a_buildings_own_ruin():
    ruin = br.building_ruin(VILLAGE_HOUSE)
    assert ruin == br.BuildingRuin(
        path=VILLAGE_RUIN, guid="4F6DFCD4A15BEAFD", entity_class="StaticModelEntity",
        relative_y=False, addon=None, model=VILLAGE_HOUSE, stand_in=False)


def test_the_stand_ins_are_the_buildings_without_a_ruin_and_the_wrong_one():
    assert set(br.BUILDING_RUIN_STAND_IN) == (
        (set(GAMEDATA["no_ruin"]) - {BUNKER})
        | {b for b, r in br.BUILDING_OWN_RUIN.items()
           if br.ruin_overhang_m(b, r) > br.BUILDING_RUIN_MAX_OVERHANG_M})
    assert len(br.BUILDING_RUIN_STAND_IN) == 11
    for building, lenders in br.BUILDING_RUIN_STAND_IN.items():
        assert lenders and len(set(lenders)) == len(lenders)
        for pick, lender in enumerate(lenders):
            ruin = br.building_ruin(building, pick)
            assert ruin.stand_in and ruin.model == lender
            assert ruin.path == br.BUILDING_OWN_RUIN[lender]
            # no new dependency: the base game's, or the building's own pack's
            assert ruin.addon in (None, BUILDING_PREFAB_ADDON.get(building))


def test_the_sfp_houses_borrow_base_game_ruins_two_each():
    """A street of one house model is not a street of one ruin."""
    for building, second in ((SFP_VILLA, TOWN_HOUSE), (SFP_HOUSE04, VILLAGE_HOUSE)):
        first = br.building_ruin(building)
        assert (first.path, first.addon, first.model, first.stand_in) == (VILLA_RUIN, None, VILLA, True)
        other = br.building_ruin(building, 1)
        assert (other.model, other.addon, other.stand_in) == (second, None, True)
        assert other.path == br.BUILDING_OWN_RUIN[second] != first.path
        # any integer picks: a hash of the place is passed in
        assert br.building_ruin(building, 2) == first and br.building_ruin(building, 4294967295) == other


def test_pick_changes_nothing_for_a_building_with_its_own_ruin():
    assert br.building_ruin(VILLAGE_HOUSE, 1) == br.building_ruin(VILLAGE_HOUSE)
    assert br.building_ruin(BUNKER, 1) is None


def test_a_stand_in_fits_the_building_it_stands_for():
    """Centred and turned as it is placed, a stand-in reaches no further
    past the building's box than a ruin of the game's own may, and is not
    a pile much smaller than the house."""
    for building, lenders in br.BUILDING_RUIN_STAND_IN.items():
        for pick in range(len(lenders)):
            ruin = br.building_ruin(building, pick)
            long_b, short_b = sorted(BUILDING_PREFAB_FOOTPRINT_M[building], reverse=True)
            long_r, short_r = sorted(br.BUILDING_RUIN_BOX_M[ruin.path][0], reverse=True)
            sides = ((long_r - long_b) / 2.0, (short_r - short_b) / 2.0)
            assert max(sides) <= br.BUILDING_RUIN_MAX_OVERHANG_M, (building, ruin.path, sides)
            assert min(sides) >= -2.0, (building, ruin.path, sides)


# --- where it is written -----------------------------------------------------

def test_an_own_ruin_takes_the_buildings_origin_and_yaw():
    ruin = br.building_ruin(COWSHED_LONG)
    assert br.ruin_placement(ruin, COWSHED_LONG, 37.5, (10.0, 20.0), (15.0, 28.0)) == (
        37.5, (10.0, 20.0))


@pytest.mark.parametrize("building, pick", [
    (SFP_VILLA, 0), (SFP_VILLA, 1), (SFP_HOUSE04, 0), (SFP_HOUSE04, 1), (SO_CARPORT, 0)])
@pytest.mark.parametrize("yaw", [0.0, 30.0, -120.0, 175.0])
def test_a_stand_in_is_placed_by_its_own_box(building, pick, yaw):
    ruin = br.building_ruin(building, pick)
    centre = (500.0, 700.0)
    out_yaw, (x, z) = br.ruin_placement(ruin, building, yaw, (1.0, 2.0), centre)
    (rw, rd), (rcx, rcz) = br.BUILDING_RUIN_BOX_M[ruin.path]
    east, north = local_to_world(rcx, rcz, out_yaw)
    assert (x + east, z + north) == pytest.approx(centre, abs=1e-6)     # box centre on box centre
    # long side along long side: the two long axes are parallel
    w, d = BUILDING_PREFAB_FOOTPRINT_M[building]
    axis_b = local_to_world(1.0, 0.0, yaw) if w >= d else local_to_world(0.0, 1.0, yaw)
    axis_r = local_to_world(1.0, 0.0, out_yaw) if rw >= rd else local_to_world(0.0, 1.0, out_yaw)
    assert abs(axis_b[0] * axis_r[0] + axis_b[1] * axis_r[1]) == pytest.approx(1.0, abs=1e-3)
    assert -180.0 <= out_yaw <= 180.0


def test_a_ruins_y_is_the_altitude_its_building_would_stand_at():
    """A RELATIVE_Y building's layer Y is its height above the ground; its
    ruin is absolute and gets the ground's altitude plus that same height."""
    assert br.ruin_layer_y(br.building_ruin(VILLAGE_HOUSE), 42.0) == 42.0
    assert building_layer_y(VILLAGE_HOUSE, 42.0) == 0.0
    lifted = br.building_ruin(COWSHED_LONG)
    assert building_layer_y(COWSHED_LONG, 42.0) == 0.3              # the cowshed's floor lift
    assert br.ruin_layer_y(lifted, 42.0) == pytest.approx(42.3)
    # the absolute building and its ruin get the same number
    assert br.ruin_layer_y(br.building_ruin(HALL), 42.0) == building_layer_y(HALL, 42.0)


def test_no_ruin_is_set_into_the_ground():
    """The sunk building (the SFP villa, 1.25 m) has no ruin of its own, and
    its stand-in is not sunk with it: the rubble is lower than the sink."""
    assert set(BUILDING_PREFAB_SINK_M) == set(GAMEDATA["no_ruin"]) & set(BUILDING_PREFAB_SINK_M)
    assert BUILDING_PREFAB_SINK_M[SFP_VILLA] == 1.25
    assert building_layer_y(SFP_VILLA, 42.0) < -1.0
    stand_in = br.building_ruin(SFP_VILLA)
    assert br.ruin_layer_y(stand_in, 42.0) == pytest.approx(42.05)     # the base villa's lift
    assert MEASURED_BY_PATH[VILLA_RUIN]["maxs"][1] - BUILDING_PREFAB_SINK_M[SFP_VILLA] < 0.1


# --- the switch --------------------------------------------------------------

@pytest.mark.parametrize("options, expected", [
    ({}, False),
    (None, False),
    ({"features": {}}, False),
    ({"features": {"buildings": True}}, False),
    ({"features": {"ruins_only": False}}, False),
    ({"features": {"ruins_only": "true"}}, False),
    ({"features": {"ruins_only": 1}}, False),
    ({"ruins_only": True}, False),
    ({"features": {"ruins_only": True}}, True),
])
def test_ruins_only_is_off_unless_asked_for(options, expected):
    from services.map_generator import ruins_only_requested

    assert ruins_only_requested(options) is expected


def test_the_page_has_the_switch_and_it_is_off():
    html = (WEBAPP_DIR / "static" / "index.html").read_text(encoding="utf-8")
    tag = re.search(r'<input[^>]*id="opt-ruins-only"[^>]*>', html)
    assert tag and "checked" not in tag.group(0)
    assert 'for="opt-ruins-only"' in html
    js = (WEBAPP_DIR / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "ruins_only: document.getElementById('opt-ruins-only').checked" in js


def test_the_generator_is_off_by_default():
    import inspect

    from services.enfusion_project_generator import EnfusionProjectGenerator

    assert inspect.signature(EnfusionProjectGenerator.__init__).parameters["ruins_only"].default is False


# --- the layer ---------------------------------------------------------------

class _Transformer:
    """lon/lat x 1000 -> local metres, on ground at 37 m."""

    def transform_points(self, points, elevation_array=None):
        return [{"x": round(p["x"] * 1000, 3), "y": 37.0, "z": round(p["y"] * 1000, 3)}
                for p in points]


def _building(idx, lon, lat, prefab, rotation_deg=0.0):
    d = 0.0001
    return {
        "osm_id": 9000 + idx, "name": "", "building_type": "house", "height_m": 6,
        "center": [lon, lat], "rotation_deg": rotation_deg, "footprint_area_m2": 100,
        "prefab_category": "Building_House", "enfusion_prefab": prefab,
        "geometry": {"type": "Polygon", "coordinates": [[
            [lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d],
            [lon - d, lat - d]]]},
    }


def _generator(buildings, ruins_only, elevation=None):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    gen = EnfusionProjectGenerator(
        map_name="TestMap",
        metadata={
            "heightmap": {"dimensions": "2049x2049", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100,
                          "height_scale": 0.03125, "height_offset": 0},
            "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
        },
        road_data={"roads": []},
        transformer=_Transformer(),
        elevation_array=elevation,
        building_data={"buildings": list(buildings)},
        ruins_only=ruins_only,
    )
    gen._reset_naming_state()
    return gen


_ENTITY = re.compile(
    r'^(\w+) : "\{([0-9A-F]{16})\}([^"]+)" \{[^\n]*\n((?: [^\n]*\n)*?)\}', re.MULTILINE)


def _entities(layer):
    out = []
    for cls, guid, path, body in _ENTITY.findall(layer):
        coords = re.search(r"coords (\S+) (\S+) (\S+)", body)
        angles = re.search(r"angles 0 (\S+) 0", body)
        out.append({
            "class": cls, "guid": guid, "path": path,
            "coords": tuple(float(v) for v in coords.groups()),
            "yaw": float(angles.group(1)) if angles else 0.0,
        })
    return out


MIXED = [
    _building(0, 1.000, 1.000, VILLAGE_HOUSE, rotation_deg=25.0),
    _building(1, 1.100, 1.000, VILLA),
    _building(2, 1.200, 1.000, COWSHED_LONG, rotation_deg=-40.0),
    _building(3, 1.300, 1.000, HALL),
    _building(4, 1.400, 1.000, BUNKER),
]


def test_a_map_without_the_switch_is_the_map_it_was():
    layer = _generator(MIXED, ruins_only=False)._generate_buildings_layer()
    written = _entities(layer)
    assert [e["path"] for e in written] == [b["enfusion_prefab"] for b in MIXED]
    assert {e["class"] for e in written} == {"SCR_DestructibleBuildingEntity"}
    assert "ruin" not in layer.lower()


def test_with_the_switch_every_building_is_its_ruin_on_the_same_spot():
    standing = _entities(_generator(MIXED, ruins_only=False)._generate_buildings_layer())
    gen = _generator(MIXED, ruins_only=True)
    ruined = _entities(gen._generate_buildings_layer())
    assert len(standing) == len(ruined) == 5
    for building, was, now in zip(MIXED[:4], standing, ruined):
        ruin = br.building_ruin(building["enfusion_prefab"])
        assert (now["class"], now["guid"], now["path"]) == ("StaticModelEntity", ruin.guid, ruin.path)
        assert (now["coords"][0], now["coords"][2]) == (was["coords"][0], was["coords"][2])
        assert now["yaw"] == was["yaw"]
        # the building's Y was a height above the terrain (but the hall's);
        # the ruin's is the ground's altitude plus that height
        lift = building_layer_y(building["enfusion_prefab"], 0.0)
        assert now["coords"][1] == pytest.approx(37.0 + lift, abs=0.006)
    assert standing[0]["coords"][1] == 0.0 and standing[2]["coords"][1] == 0.3
    assert standing[3]["coords"][1] == ruined[3]["coords"][1]       # the hall was absolute already
    # the bunker stands
    assert ruined[4] == standing[4]
    assert gen.building_ruins_summary() == {
        "enabled": True, "ruins": 4, "stand_ins": 0, "kept": 1,
        "by_prefab": {"CowShed_E_01_ruin_long": 1, "FactoryHall_E_01_Ruin": 1,
                      "House_Village_E_1I01_ruin": 1, "Villa_E_2I01_Ruin": 1},
    }


def test_a_ruin_takes_the_ground_under_its_own_origin():
    """An absolute Y is read where the entity's origin is. The long cowshed's
    origin is 10 m from its box centre: on a slope that is not the height at
    the footprint's centre."""
    cell = 2.0
    rows = np.arange(2049, dtype=np.float32)[::-1, None]            # row 0 is the north edge
    elevation = np.broadcast_to(rows * cell * 0.1, (2049, 2049)).copy()   # 0.1 m up per metre north
    building = _building(0, 1.000, 1.000, COWSHED_LONG)
    standing = _entities(_generator([building], False, elevation)._generate_buildings_layer())[0]
    ruined = _entities(_generator([building], True, elevation)._generate_buildings_layer())[0]
    assert ruined["coords"][2] == standing["coords"][2] != 1000.0   # the origin, not the centre
    assert abs(ruined["coords"][2] - 1000.0) > 9.0
    assert ruined["coords"][1] == pytest.approx(0.1 * ruined["coords"][2] + 0.3, abs=0.02)
    assert ruined["coords"][1] != pytest.approx(37.0, abs=0.5)     # not the centre's height


def test_a_stand_in_is_written_centred_on_the_footprint():
    """A row of the same SFP villa: each is one of its two stand-ins, box
    centre on the footprint centre, and the row is not all one ruin."""
    row = [_building(i, 2.000 + 0.05 * i, 2.000, SFP_VILLA, rotation_deg=10.0) for i in range(12)]
    gen = _generator(row, ruins_only=True)
    layer = gen._generate_buildings_layer()
    written = _entities(layer)
    town_ruin = br.BUILDING_OWN_RUIN[TOWN_HOUSE]
    assert {w["path"] for w in written} == {VILLA_RUIN, town_ruin}
    for i, w in enumerate(written):
        assert w["class"] == "StaticModelEntity"
        (rw, rd), (rcx, rcz) = br.BUILDING_RUIN_BOX_M[w["path"]]
        east, north = local_to_world(rcx, rcz, w["yaw"])
        assert (w["coords"][0] + east, w["coords"][2] + north) == pytest.approx(
            (2000.0 + 50.0 * i, 2000.0), abs=0.01)
        # the SFP villa is long in Z: a ruin long in X is turned a quarter
        assert w["yaw"] == (100.0 if rw >= rd else 10.0)
    assert layer.count("| ruin of another model") == 12
    assert gen.building_ruins_summary()["stand_ins"] == 12
    # the same houses give the same ruins on the next run
    assert _entities(_generator(row, ruins_only=True)._generate_buildings_layer()) == written


def test_the_dependency_follows_what_is_written():
    """A pack's house written as a base-game ruin asks for no addon; one
    written as the pack's own ruin still does."""
    houses = [_building(0, 2.0, 2.0, SFP_VILLA), _building(1, 2.2, 2.0, SO_VILLA)]
    standing = _generator(houses, ruins_only=False)
    standing._generate_buildings_layer()
    assert standing.object_pack_usage == {"sfp_objects": 1, "scandi_objects": 1}
    ruined = _generator(houses, ruins_only=True)
    layer = ruined._generate_buildings_layer()
    assert ruined.object_pack_usage == {"scandi_objects": 1}
    assert "SO_Villa60_PanelGul_Ruin.et" in layer and "sfp_house_01" not in layer
    assert layer.count("| ruin of another model") == 1 and layer.count("| ruin\n") == 1


def test_the_header_says_so_only_when_it_is_on():
    assert "RUINS ONLY (#883)" in _generator(MIXED, True)._generate_buildings_layer()
    assert "RUINS ONLY" not in _generator(MIXED, False)._generate_buildings_layer()


def test_the_summary_of_a_map_without_the_switch():
    gen = _generator(MIXED, ruins_only=False)
    gen._generate_buildings_layer()
    assert gen.building_ruins_summary() == {"enabled": False}


# --- what the user is told ---------------------------------------------------

def test_the_activity_log_line():
    from services.map_generator import building_ruins_log

    assert building_ruins_log({"enabled": False}) == ""
    assert building_ruins_log({}) == ""
    assert building_ruins_log({"enabled": True, "ruins": 12, "stand_ins": 0, "kept": 0}) == (
        "Ruins only: 12 building(s) written as ruins")
    line = building_ruins_log({"enabled": True, "ruins": 12, "stand_ins": 3, "kept": 1})
    assert "3 of them the ruin of another model" in line and "1 left standing" in line


def test_the_manifest_block_validates_against_the_schema():
    from services.import_manifest import _building_ruins
    from tests.test_import_manifest import _validate

    schema = json.loads((WEBAPP_DIR / "schemas" / "import_manifest.schema.json").read_text(
        encoding="utf-8"))
    sub = schema["properties"]["building_ruins"]
    gen = _generator(MIXED, ruins_only=True)
    gen._generate_buildings_layer()
    block = _building_ruins(gen.building_ruins_summary())
    assert block["detected"] is True and block["ruins"] == 4
    assert _validate(json.loads(json.dumps(block)), sub, root=schema) == []
    off = _building_ruins({"enabled": False})
    assert off == {"detected": False, "enabled": False}
    assert _validate(off, sub, root=schema) == []
    assert _validate(_building_ruins(None), sub, root=schema) == []
    assert _validate({**block, "bogus": 1}, sub, root=schema) != []    # the schema does bite


def test_the_guide_says_what_happened_only_on_a_ruins_map():
    from services.setup_guide_generator import SetupGuideGenerator

    assert SetupGuideGenerator("T", {})._building_ruins_note() == ""
    assert SetupGuideGenerator("T", {"building_ruins": {"enabled": False}})._building_ruins_note() == ""
    note = SetupGuideGenerator("T", {"building_ruins": {
        "enabled": True, "ruins": 40, "stand_ins": 0, "kept": 0}})._building_ruins_note()
    assert "Ruins only: 40 building(s) are written as ruins" in note
    assert "another model" not in note and "left standing" not in note
    note = SetupGuideGenerator("T", {"building_ruins": {
        "enabled": True, "ruins": 40, "stand_ins": 6, "kept": 2}})._building_ruins_note()
    assert "6 of the ruins are another model's" in note and "2 building(s) are left standing" in note
