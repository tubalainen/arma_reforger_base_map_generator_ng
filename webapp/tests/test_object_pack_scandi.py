"""Issue #766: Arma Scandinavian Objects, the second object pack.

Every catalogued row is held to the addon's own object list
(``fixtures/object_pack_scandi_objects.json``, addon version 1.0.6). The rest
is what the pack changes: it leads and SFP Objects fills in, each has its own
switch, the Swedish road signs stay, and a map without it is as it was.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import config.buildings as B  # noqa: E402
from config import scandi_objects as SO  # noqa: E402
from config.object_packs import (  # noqa: E402
    OBJECT_PACKS, SCANDI_OBJECTS, SFP_OBJECTS, resolve_object_packs,
)

SCANDI, SFP = SCANDI_OBJECTS.key, SFP_OBJECTS.key
BOTH = (SCANDI, SFP)
FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "object_pack_scandi_objects.json").read_text(
        encoding="utf-8"))
PATHS = sorted(p for p, key in B.BUILDING_PREFAB_ADDON.items() if key == SCANDI)

LAT0, LON0 = 59.86, 17.64
M_LAT = 1 / 110540.0
M_LON = 1 / (111320.0 * math.cos(math.radians(LAT0)))


def _feature(building, along, across, bearing=0.0, east=0.0, north=0.0, osm_id=1, **tags):
    """An outline ``along`` m in compass direction ``bearing``, ``across`` m wide."""
    t = math.radians(bearing)
    ux, uy = math.sin(t), math.cos(t)
    ring = []
    for sa, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = east + sa * along / 2 * ux + sc * across / 2 * uy
        n = north + sa * along / 2 * uy - sc * across / 2 * ux
        ring.append([LON0 + e * M_LON, LAT0 + n * M_LAT])
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"osm_id": osm_id, "building_type": building, **tags}}


def _road(east, highway="residential"):
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"highway": highway},
        "geometry": {"type": "LineString", "coordinates": [
            [LON0 + east * M_LON, LAT0 - 200 * M_LAT], [LON0 + east * M_LON, LAT0 + 200 * M_LAT]]},
    }]}


def _extract(*features, pack=BOTH):
    from services.feature_extractor import extract_building_features

    return extract_building_features(
        {"type": "FeatureCollection", "features": list(features)}, "SE", object_pack=pack)


def _one(*args, pack=BOTH, **kwargs):
    placed = _extract(_feature(*args, **kwargs), pack=pack)["buildings"]
    assert len(placed) == 1
    return placed[0]["enfusion_prefab"]


# --- the measured rows ----------------------------------------------------------

def test_the_fixture_is_the_pack_this_config_names():
    addon = FIXTURE["addon"]
    assert addon["guid"] == SCANDI_OBJECTS.addon_guid == "4011137F1A614505"
    assert addon["id"] == SCANDI_OBJECTS.addon_id
    assert addon["name"] == SCANDI_OBJECTS.name
    assert addon["version"] == SCANDI_OBJECTS.measured_version
    assert SO.SCANDI_PACK_KEY == SCANDI
    assert len(PATHS) == 30 and set(PATHS) == set(FIXTURE["prefabs"])


@pytest.mark.parametrize("path", PATHS)
def test_a_row_matches_its_measurement(path):
    m = FIXTURE["prefabs"][path]
    assert re.fullmatch(r"[0-9A-F]{16}", m["guid"])
    assert B.building_prefab_reference(path) == (m["class"], m["guid"])
    assert B.BUILDING_PREFAB_RELATIVE_Y[path] is m["relative_y"]
    lo, hi = m["mins"], m["maxs"]
    for axis, size, centre in zip(
            (0, 2), B.BUILDING_PREFAB_FOOTPRINT_M[path], B.BUILDING_PREFAB_CENTRE_M[path]):
        assert size == pytest.approx(hi[axis] - lo[axis], abs=0.06)
        assert centre == pytest.approx((lo[axis] + hi[axis]) / 2, abs=0.011)
    assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-lo[1], abs=0.011)
    assert B.BUILDING_PREFAB_FLOOR_M[path] == m["floor"]
    if path == SO.CHURCH:                      # turned by its tower
        assert path not in B.BUILDING_PREFAB_ENTRANCE
        assert B.CHURCH_TOWER_LOCAL_BEARING[path] == m["front"]
    else:
        assert SO.FRONTS[path] == (m["front"], m["steps"])


def test_every_front_is_where_the_editors_arrow_points_but_for_those_not_turned():
    """Addon version 1.0.6 has the front on local +Z."""
    other = {path: front for path, (front, _steps) in SO.FRONTS.items() if front != 0.0}
    assert other == {SO.VILLA_BRICK: 180.0, SO.VILLA_BROWN: 180.0, SO.VILLA_YELLOW: 180.0,
                     SO.WOOD_SHED: 180.0, SO.SHED: 270.0}
    assert {o["front"] for o in FIXTURE["objects"].values()} <= {0, None}


def test_no_building_is_set_into_the_ground_and_no_door_is_out_of_reach():
    """#541: only a door known to have no steps is sunk, and none of those
    stands more than a step up."""
    for path, (_front, steps) in SO.FRONTS.items():
        assert B.building_sink_m(path) == 0.0
        if steps is False:
            assert B.BUILDING_PREFAB_ENTRANCE[path][1] <= B.BUILDING_DOOR_STEP_M


def test_a_variant_is_within_a_metre_of_the_model_it_stands_for():
    models = [p for p in PATHS if p in B.BUILDING_PREFAB_VARIANTS]
    assert len(models) == 5
    for model in models:
        for path in B.BUILDING_PREFAB_VARIANTS[model]:
            assert path in PATHS
            assert B.prefab_long_axis(path) == B.prefab_long_axis(model)
            for a, b in zip(B.BUILDING_PREFAB_FOOTPRINT_M[path], B.BUILDING_PREFAB_FOOTPRINT_M[model]):
                assert abs(a - b) <= 1.0 + 1e-6


def test_every_building_of_the_pack_can_be_chosen():
    known, ladders, large = B.building_catalogue(SCANDI)
    named = set(known.values())
    for table in (ladders, large):
        named |= {p for group in table.values() for p in group}
    named |= {row[1] for row in B.PACK_SHOP_PREFABS[SCANDI].values()}
    named.add(B.PACK_TERRACE_ROW[SCANDI][0])
    named |= {v for p in list(named) for v in B.BUILDING_PREFAB_VARIANTS.get(p, ())}
    assert set(PATHS) <= named


# --- which packs a map gets -----------------------------------------------------

@pytest.mark.parametrize("options, country, expected", [
    ({}, "SE", BOTH), ({}, "no", BOTH), ({}, "DK", BOTH),
    ({}, "FI", ()), ({}, "FR", ()), ({}, None, ()),
    # The page: one switch each.
    ({"object_pack": "auto", "scandi_objects": "auto"}, "SE", BOTH),
    ({"object_pack": "auto", "scandi_objects": "none"}, "SE", (SFP,)),
    ({"object_pack": "none", "scandi_objects": "auto"}, "SE", (SCANDI,)),
    ({"object_pack": "none", "scandi_objects": "none"}, "SE", ()),
    ({"object_pack": "auto", "scandi_objects": "auto"}, "FR", ()),
    # Requests from before there were two.
    ({"object_pack": "auto"}, "SE", BOTH),
    ({"object_pack": "none"}, "SE", ()),
    ({"object_pack": "sfp_objects"}, "SE", (SFP,)),
    ({"object_pack": "sfp_objects"}, "FR", (SFP,)),
    # Forced, and typos.
    ({"scandi_objects": "scandi_objects"}, "FR", (SCANDI,)),
    ({"object_pack": "scandi_objects"}, "SE", (SCANDI,)),
    ({"object_pack": "scandi"}, "SE", ()),
    ({"scandi_objects": "yes"}, "SE", (SFP,)),
    ({"scandi_objects": True}, "FR", ()),
    ({"scandi_objects": ["scandi_objects"]}, "FR", ()),
])
def test_the_packs_of_a_map(options, country, expected):
    assert tuple(p.key for p in resolve_object_packs(options, country)) == expected


def test_the_page_has_a_switch_for_each_pack():
    static = WEBAPP_DIR / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "js" / "app.js").read_text(encoding="utf-8")
    for option, element in (("scandi_objects", "opt-scandi-objects"),
                            ("object_pack", "opt-object-pack")):
        assert re.search(rf'<input[^>]+id="{element}"[^>]+checked', html)
        assert f"{option}: document.getElementById('{element}').checked ? 'auto' : 'none'" in script


# --- the catalogue --------------------------------------------------------------

def test_the_first_pack_leads_and_the_second_fills_in():
    _, ladders, large = B.building_catalogue(BOTH)
    house04 = B.PACK_BUILDING_PREFABS[SFP]["Building_House"]
    villa = B.PACK_BUILDING_PREFABS[SFP]["Building_Residential"]
    assert ladders["Building_House"] == (SO.COTTAGE, house04, villa, SO.VILLA_BRICK)
    # Its red barn gives way to the pack's own cowshed, 15 % smaller.
    red_barn = B.PACK_BUILDING_LARGE_STOCK[SFP]["Building_Generic"][0]
    assert red_barn not in ladders["Building_Barn"] + large["Building_Generic"]
    assert B.building_catalogue((SFP, SCANDI))[1]["Building_Barn"][1] == red_barn


def test_a_catalogue_of_one_pack_is_its_own_tables_over_the_base():
    assert B.building_catalogue(None)[0] is B.KNOWN_BUILDING_PREFABS
    assert B.building_catalogue("no_such_pack")[0] is B.KNOWN_BUILDING_PREFABS
    for form in (SFP, (SFP,), [SFP]):
        known, ladders, large = B.building_catalogue(form)
        assert known == {**B.KNOWN_BUILDING_PREFABS, **B.PACK_BUILDING_PREFABS[SFP]}
        assert ladders == {**B.BUILDING_SIZE_CLASSES, **B.PACK_BUILDING_SIZE_CLASSES[SFP]}
        assert large == {**B.BUILDING_LARGE_STOCK, **B.PACK_BUILDING_LARGE_STOCK[SFP]}


@pytest.mark.parametrize("building, along, across, expected", [
    ("house", 13, 7, {SO.COTTAGE}),
    ("detached", 21, 11, set(B.BUILDING_PREFAB_VARIANTS[SO.VILLA_BRICK])),
    ("farm", 21, 16, {SO.FARMHOUSE}),
    ("apartments", 30, 13, {SO.FLATS}),
    ("garage", 7, 5, {SO.GARAGE_WHITE, SO.GARAGE_YELLOW}),
    ("shed", 3.5, 2.5, {SO.SHED, SO.SHED_SMALL}),
    ("shed", 4.5, 3.5, {SO.CABIN}),
    ("shed", 7, 4, {SO.WOOD_SHED}),
    ("hut", 4, 4, {SO.CABIN}),
    ("hut", 12, 8, {SO.COTTAGE}),
    ("outbuilding", 28, 14, {SO.COWSHED}),
    ("barn", 28, 14, {SO.COWSHED}),
    ("cowshed", 28, 14, {SO.COWSHED}),
    ("farm_auxiliary", 41, 19, {SO.HALL_RED}),
    ("industrial", 41, 19, {SO.HALL_GREY}),
    ("warehouse", 39, 26, {SO.FACTORY}),
    ("factory", 39, 26, {SO.FACTORY}),
    ("church", 22, 15, {SO.CHURCH}),
    ("school", 54, 18, {SO.SCHOOL}),
    ("train_station", 40, 16, {SO.STATION, SO.STATION_RED}),
    ("toilets", 2.4, 2, {SO.OUTHOUSE}),
    ("carport", 6.5, 4, {SO.CARPORT}),
    ("supermarket", 25, 20, {SO.GROCERY}),
    ("kiosk", 6, 4, {SO.KIOSK}),
])
def test_what_an_outline_becomes(building, along, across, expected):
    assert {_one(building, along, across, osm_id=i) for i in range(1, 30)} == expected


def test_the_base_game_stays_where_the_pack_has_nothing_of_the_size():
    assert "Chapel_01" in _one("chapel", 5, 4)
    assert "/Church_01_" in _one("church", 34, 20)
    assert "MunicipalOffice_E_01_school" in _one("school", 24, 18)
    assert "MunicipalOffice_E_01" in _one("train_station", 24, 18)
    assert "Office_E_01" in _one("industrial", 17, 15)
    assert "FireStation_E_01" in _one("fire_station", 16, 16)


def test_a_large_swedish_works_is_no_barn():
    """#397 sends a large LM industry to the generic large stock; the pack
    has halls of its own for it."""
    for along, across, expected in ((41, 19, SO.HALL_GREY), (39, 26, SO.FACTORY)):
        assert _one("industrial", along, across, source="lantmateriet") == expected
        assert "Hayloft" in _one("industrial", 26, 20, source="lantmateriet", pack=SFP)


# --- roofs on posts, outhouses -----------------------------------------------------

def test_a_carport_is_skipped_unless_a_pack_has_one_of_its_size():
    for pack in (None, SFP):
        out = _extract(_feature("carport", 6.5, 4), pack=pack)
        assert out["buildings"] == [] and out["stats"]["skipped_open_roofs"] == 1
    row = _extract(_feature("carport", 40, 6), _feature("roof", 6, 4))
    assert row["buildings"] == [] and row["stats"]["skipped_open_roofs"] == 2


def test_a_public_toilet_block_is_no_outhouse():
    out = _extract(_feature("toilets", 8, 5), _feature("toilets", 2.4, 2, osm_id=2))["buildings"]
    assert [b["prefab_category"] for b in out] == ["Building_Generic", "Building_Toilet"]


# --- shops ------------------------------------------------------------------------

def test_a_food_shop_is_the_grocery_from_its_size():
    assert _one("retail", 23, 19, shop="convenience") == SO.GROCERY
    assert _one("retail", 23, 19, shop="convenience", pack=SFP) != SO.GROCERY
    assert _one("retail", 23, 19, shop="clothes") != SO.GROCERY
    # A supermarket point names its building, a greengrocer in a corner not.
    node = {"shop_from_node": True}
    assert _one("yes", 23, 19, shop_group="supermarket", **node) == SO.GROCERY
    assert _one("yes", 23, 19, shop_group="food", **node) != SO.GROCERY


def test_a_free_standing_kiosk_is_the_packs_with_its_counter_to_the_road():
    from services.map_generator import step_extract_buildings

    for pack, prefab in ((BOTH, SO.KIOSK), ((SFP,), None)):
        data = {
            "buildings": {"type": "FeatureCollection", "features": [
                _feature("house", 13, 7, east=-80)]},
            "shops": {"features": [{
                "geometry": {"type": "Point", "coordinates": [LON0, LAT0]},
                "properties": {"osm_id": 9, "group": "snack"}}]},
            "roads": _road(10.0),
        }
        out = step_extract_buildings(data, "SE", None, pack)["buildings"]
        booth = next(b for b in out if b["osm_id"] == 9)
        if prefab is None:
            assert "NewspaperBooth" in booth["enfusion_prefab"]
            continue
        assert booth["enfusion_prefab"] == prefab
        assert booth["footprint_box_m"] == pytest.approx([6.0, 4.2], abs=0.05)
        front = booth["rotation_deg"] + B.BUILDING_PREFAB_ENTRANCE[prefab][0]
        assert front % 360 == pytest.approx(90.0, abs=1.0)        # the road is east


# --- terraces ----------------------------------------------------------------------

def test_a_terrace_is_a_row_of_the_packs():
    placed = _extract(_feature("terrace", 60, 10, bearing=90))["buildings"]
    assert [b["enfusion_prefab"] for b in placed] == [SO.TERRACE] * 2
    assert B.pack_terrace_row("terrace", 60, SFP) is None
    m = FIXTURE["prefabs"][SO.TERRACE]
    assert B.PACK_TERRACE_ROW[SCANDI][1] >= m["homes"] * m["home_pitch"]


def test_four_merged_units_are_one_of_the_packs_terraces():
    units = [_feature("terrace", 6.6, 12, bearing=90, east=6.6 * i, osm_id=i + 1)
             for i in range(4)]
    placed = _extract(*units)["buildings"]
    assert [b["enfusion_prefab"] for b in placed] == [SO.TERRACE]
    # Two units are too short for it: the base game's row house.
    placed = _extract(*units[:2])["buildings"]
    assert [b["enfusion_prefab"] in B.TERRACE_ROW_PREFABS for b in placed] == [True]


def test_no_house_of_the_row_is_dropped_as_standing_in_the_next():
    from services.building_overlap import resolve_building_overlaps
    from tests.test_building_pads import _Transformer

    class _Local(_Transformer):
        def transform_points(self, points, elevation_array=None):
            return super().transform_points(
                [{"x": ((p["x"] - LON0) / M_LON + 500) / 1000,
                  "y": ((p["y"] - LAT0) / M_LAT + 500) / 1000} for p in points],
                elevation_array)

    placed = _extract(_feature("terrace", 85, 10, bearing=90))["buildings"]
    assert len(placed) == 3
    stats = resolve_building_overlaps(placed, _Local())
    assert stats["considered"] == 3 and stats["dropped"] == 0


def test_a_whole_row_turns_its_front_the_same_way():
    """Each end has another road nearest, on opposite sides; the middle
    house's decides for the row."""
    from services.building_fronts import face_buildings_to_roads

    placed = _extract(_feature("terrace", 85, 10, bearing=90))["buildings"]

    def line(north, e0, e1):
        return {"type": "Feature", "properties": {"highway": "residential"},
                "geometry": {"type": "LineString", "coordinates": [
                    [LON0 + e0 * M_LON, LAT0 + north * M_LAT],
                    [LON0 + e1 * M_LON, LAT0 + north * M_LAT]]}}

    roads = {"features": [line(20, -60, 10), line(-15, 20, 60)]}
    face_buildings_to_roads(placed, roads)
    assert len(placed) == 3
    assert len({b["rotation_deg"] for b in placed}) == 1
    front = placed[0]["rotation_deg"] + B.BUILDING_PREFAB_ENTRANCE[SO.TERRACE][0]
    assert front % 360 == pytest.approx(0.0, abs=1.0)              # north, the middle's


# --- a plot too steep ----------------------------------------------------------------

def test_a_cowshed_on_a_steep_plot_becomes_the_barn_not_a_hall_twice_its_length():
    from services.building_pads import base_fallback

    building = _extract(_feature("outbuilding", 28, 14))["buildings"][0]
    assert building["enfusion_prefab"] == SO.COWSHED
    prefab, _yaw = base_fallback(building)
    assert "Barn_E_03" in prefab
    cabin = _extract(_feature("hut", 4, 4))["buildings"][0]
    assert cabin["enfusion_prefab"] == SO.CABIN and base_fallback(cabin) is None
    long_side = max(B.BUILDING_PREFAB_FOOTPRINT_M[SO.COWSHED])
    assert max(B.BUILDING_PREFAB_FOOTPRINT_M[prefab]) <= long_side


# --- the written project ---------------------------------------------------------------

def test_the_layer_and_the_dependencies_hold_both_packs(tmp_path):
    from tests.test_object_pack_sfp import (
        _BLOCK_RE, PACK_PATHS as SFP_PATHS, _dependencies, _generator,
    )
    from config.enfusion import ARMA_REFORGER_GUID

    for used, addons in ((PATHS + SFP_PATHS, [SCANDI_OBJECTS, SFP_OBJECTS]),
                         (PATHS, [SCANDI_OBJECTS]), (SFP_PATHS, [SFP_OBJECTS])):
        gen = _generator(used)
        files = gen.generate_all(tmp_path / str(len(used)))
        layer = Path(files["buildings.layer"]).read_text(encoding="utf-8")
        blocks = {m["path"]: m for m in _BLOCK_RE.finditer(layer)}
        assert set(blocks) == set(used)
        for path in set(used) & set(PATHS):
            assert blocks[path]["guid"] == FIXTURE["prefabs"][path]["guid"]
            coords = re.search(
                re.escape(path) + r'" \{[^\n]*\n coords \S+ (\S+) \S+\n', layer)
            # On the ground; the factory at the terrain's altitude, 12.5 m.
            ground = 0.0 if FIXTURE["prefabs"][path]["relative_y"] else 12.5
            assert float(coords.group(1)) == pytest.approx(
                ground + B.building_floor_lift_m(path), abs=1e-3)
        gproj = Path(files["addon.gproj"]).read_text(encoding="utf-8")
        assert _dependencies(gproj) == [ARMA_REFORGER_GUID] + [a.addon_guid for a in addons]


def test_the_swedish_road_signs_stay_with_both_packs(monkeypatch):
    import asyncio

    from services import map_generator, osm_service
    from tests.test_road_signs import _Flat, _node, _way

    async def fake_fetch(bbox, job=None, endpoints=None):
        return {"nodes": [_node(11, 500, 500, railway="level_crossing")],
                "ways": [_way(1, [10, 11, 12], [(0, 500), (500, 500), (1000, 500)])]}

    monkeypatch.setattr(osm_service, "fetch_road_sign_points", fake_fetch)

    def signs(options):
        packs, _reason = map_generator.select_object_packs(options, "SE")
        return asyncio.run(map_generator.step_plan_road_signs({}, "SE", packs, _Flat()))

    assert len(signs({})) == 2
    assert len(signs({"scandi_objects": "none"})) == 2
    assert signs({"object_pack": "none", "scandi_objects": "auto"}) == []


def test_the_guide_names_both_addons_and_how_to_turn_each_off():
    from services.setup_guide_generator import SetupGuideGenerator

    deps = [{"key": p.key, "name": p.name, "addon_id": p.addon_id, "addon_guid": p.addon_guid,
             "measured_version": p.measured_version, "buildings": n}
            for p, n in ((SCANDI_OBJECTS, 12), (SFP_OBJECTS, 5))]
    gen = SetupGuideGenerator("PackMap", {"object_pack": {
        "selected": SCANDI, "packs": list(BOTH), "reason": "default", "dependencies": deps}})
    banner = gen._required_addons_banner()
    for pack in (SCANDI_OBJECTS, SFP_OBJECTS):
        assert f"**{pack.name}**" in banner and pack.addon_guid in banner
        assert f"version {pack.measured_version}" in banner
    assert '"scandi_objects": "none"' in banner and '"none"`)' in banner
    text = gen._phase_vegetation_water()
    assert "Object pack: Arma Scandinavian Objects" in text and "Object pack: SFP Objects" in text
    row = next(l for l in text.splitlines() if l.startswith("| `apartments`"))
    assert "`SO_Lamellhus_3van` from ~" in row
    assert "`SO_Garage_Vit`" in next(l for l in text.splitlines() if l.startswith("| `garage`"))


def test_the_packs_of_the_config_are_in_order_of_choice():
    assert tuple(OBJECT_PACKS) == BOTH
