"""Issue #564: more building types, the church ladder and terrace rows.

Every type below fell to Building_Generic, where a big building becomes a
cowshed or the factory hall and a small one a shed. The new prefabs' numbers
are held to the Workbench probe's raw rows
(fixtures/buildings_564_measured.jsonl, Tools and game 1.9.0.42; the first row
is the control House_Village_E_1I01). Presence is asserted before absence:
every footprint below must come out of the extractor before its prefab is
judged.
"""

from __future__ import annotations

import json
import math
import pathlib

import pytest

import config.buildings as B
from config.lm_buildings import LM_ANDAMAL_BUILDING_TYPE

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "buildings_564_measured.jsonl"
PACK = "sfp_objects"

SHED = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
LARGE_STOCK = {p for group in B.BUILDING_LARGE_STOCK.values() for p in group}
LARGE_STOCK |= {p for cat in B.PACK_BUILDING_LARGE_STOCK.values() for g in cat.values() for p in g}

LAT0, LON0 = 59.86, 17.64            # Uppsala
M_LAT = 1 / 110540.0
M_LON = 1 / (111320.0 * math.cos(math.radians(LAT0)))


def _box(long_m, short_m, bearing=31.0, x0=0.0, y0=0.0):
    """A long_m x short_m rectangle whose long side has compass bearing
    ``bearing``, centred at (x0, y0) metres from the origin."""
    t = math.radians(bearing)
    ex, ny = math.sin(t), math.cos(t)
    px, py = ny, -ex
    ring = []
    for sl, ss in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        e = x0 + sl * long_m / 2 * ex + ss * short_m / 2 * px
        n = y0 + sl * long_m / 2 * ny + ss * short_m / 2 * py
        ring.append([LON0 + e * M_LON, LAT0 + n * M_LAT])
    return ring


def _feature(btype, ring, osm_id=1, source="osm"):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"osm_id": osm_id, "building_type": btype, "source": source}}


def _extract(*features, pack=None):
    from services.feature_extractor import extract_building_features
    fc = {"type": "FeatureCollection", "features": list(features)}
    return extract_building_features(fc, "SE", object_pack=pack)


def _model(path):
    return path.rsplit("/", 1)[-1].removesuffix(".et") if path else None


# --- the type table ---------------------------------------------------------------

@pytest.mark.parametrize("btype, category", [
    ("cathedral", "Building_Church"),
    ("terrace", "Building_House"),
    ("semidetached_house", "Building_House"),
    ("bungalow", "Building_House"),
    ("cabin", "Building_House"),
    ("hut", "Building_House"),
    ("allotment_house", "Building_House"),
    ("cowshed", "Building_Outbuilding"),
    ("stable", "Building_Outbuilding"),
    ("sty", "Building_Outbuilding"),
    ("supermarket", "Building_Commercial"),
    ("kiosk", "Building_Commercial"),
    ("hotel", "Building_Commercial"),
    ("train_station", "Building_Civic"),
    ("boathouse", "Building_Shed"),
])
def test_every_new_type_has_its_row(btype, category):
    assert B.BUILDING_TYPE_CATEGORY[btype] == category


@pytest.mark.parametrize("purpose, btype", [
    ("Bostad;Småhus radhus", "terrace"),
    ("Bostad;Småhus kedjehus", "terrace"),
    ("Samhällsfunktion;Järnvägsstation", "train_station"),
])
def test_lantmateriet_purposes(purpose, btype):
    assert LM_ANDAMAL_BUILDING_TYPE[purpose] == btype


@pytest.mark.parametrize("btype", sorted(B.BUILDING_SKIP_TYPES))
def test_open_roofs_are_skipped_and_counted(btype):
    out = _extract(_feature("house", _box(12, 9), osm_id=1),
                   _feature(btype, _box(6, 5, x0=40), osm_id=2))
    ids = [b["osm_id"] for b in out["buildings"]]
    assert ids == [1]                                    # the house is placed
    assert out["stats"]["skipped_open_roofs"] == 1


def test_a_map_without_open_roofs_has_its_old_stats():
    out = _extract(_feature("house", _box(12, 9)))
    assert len(out["buildings"]) == 1
    assert "skipped_open_roofs" not in out["stats"]


# --- never a shed, never the large stock --------------------------------------

SIZES = [(4, 3), (5, 5), (7, 4), (9, 7), (12, 9), (18, 10), (25, 14), (40, 18),
         (60, 25), (80, 30), (120, 40)]


@pytest.mark.parametrize("pack", [None, PACK])
@pytest.mark.parametrize("source", ["osm", "lantmateriet"])
@pytest.mark.parametrize("btype", ["cathedral", "terrace", "semidetached_house",
                                   "cabin", "hut", "bungalow", "allotment_house"])
def test_no_cathedral_terrace_or_cabin_is_a_shed_or_large_stock(btype, source, pack):
    feats = [_feature(btype, _box(lo, sh, x0=200 * i), osm_id=i + 1, source=source)
             for i, (lo, sh) in enumerate(SIZES)]
    placed = _extract(*feats, pack=pack)["buildings"]
    assert {b["osm_id"] for b in placed} == set(range(1, len(SIZES) + 1))   # presence
    for b in placed:
        assert b["enfusion_prefab"], b
        assert b["enfusion_prefab"] != SHED, (btype, b["footprint_box_m"])
        assert b["enfusion_prefab"] not in LARGE_STOCK, (btype, b["footprint_box_m"])
        assert "CowShed" not in b["enfusion_prefab"] and "Factory" not in b["enfusion_prefab"]


@pytest.mark.parametrize("btype", ["cowshed", "stable", "sty"])
def test_animal_houses_climb_the_outbuilding_ladder(btype):
    feats = [_feature(btype, _box(lo, sh, x0=200 * i), osm_id=i + 1)
             for i, (lo, sh) in enumerate([(4, 3), (9, 7), (16, 9), (70, 20)])]
    placed = _extract(*feats)["buildings"]
    assert len(placed) == 4
    models = [_model(b["enfusion_prefab"]) for b in sorted(placed, key=lambda b: b["osm_id"])]
    assert models[0] == "Shed_01"
    assert "Barn_E_03_closed" in models
    assert not any(m.startswith(("House_", "Villa")) for m in models)   # never a dwelling


# --- the measured rows --------------------------------------------------------------

FIXTURES = pathlib.Path(__file__).parent / "fixtures"
CONTROLS = ("House_Village_E_1I01", "House_Town_E_2I01.et", "ChurchSmall_E_01", "Villa_E_2I01.et")


def _jsonl(name):
    out = {}
    for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["ref"][18:]] = row
    return out


ROWS = _jsonl("buildings_564_measured.jsonl")
NEW = [p for p in ROWS if not any(c in p for c in CONTROLS)]


def test_fixture_is_populated_and_the_controls_are_their_catalogued_rows():
    assert len(NEW) == 10
    controls = [p for p in ROWS if p not in NEW]
    assert len(controls) == 4
    for path in controls:
        # Measured before #564; the probe gives back exactly their rows.
        row = ROWS[path]
        mn, mx = row["mins"], row["maxs"]
        assert B.BUILDING_PREFAB_GUIDS[path] == row["ref"][1:17]
        assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == (
            round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
        assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)


@pytest.mark.parametrize("path", NEW)
def test_every_new_row_is_the_measurement(path):
    row = ROWS[path]
    assert row["created"] is True
    assert B.BUILDING_PREFAB_GUIDS[path] == row["ref"][1:17]
    assert B.BUILDING_PREFAB_CLASS[path] == row["class"]
    assert B.BUILDING_PREFAB_RELATIVE_Y[path] is bool(row["relative_y"])
    # RELATIVE_Y really measured: created at layer Y 10, stood at terrain + 10.
    assert row["origin_y"] - row["terrain_y"] == pytest.approx(10.0, abs=0.01)
    mn, mx = row["mins"], row["maxs"]
    assert B.BUILDING_PREFAB_FOOTPRINT_M[path] == (
        round(mx[0] - mn[0], 1), round(mx[2] - mn[2], 1))
    assert B.BUILDING_PREFAB_CENTRE_M[path] == pytest.approx(
        ((mn[0] + mx[0]) / 2, (mn[2] + mx[2]) / 2), abs=0.01)
    assert B.BUILDING_PREFAB_FOUNDATION_M[path] == pytest.approx(-mn[1], abs=0.01)
    assert path not in B.BUILDING_PREFAB_ADDON              # base game


def _floor_m(row):
    """The #540 floor: per grid point the lowest first hit below 1.5 m from
    the three start heights, a hit at a start height or at the box bottom
    being no floor; the median over the points."""
    import numpy as np
    cols = []
    for key, top in (("h06", 0.6), ("h14", 1.4), ("h22", 2.2)):
        a = np.array([np.nan if v == "n" else float(v) for v in row[key].split(",")])
        a[(np.abs(a - top) < 0.015) | (a < row["mins"][1] + 0.05)] = np.nan
        cols.append(a)
    grid = np.vstack(cols)
    grid[grid > 1.5] = np.nan
    lowest = np.nanmin(np.where(np.isnan(grid), np.inf, grid), axis=0)
    hits = lowest[np.isfinite(lowest)]
    assert len(hits) > 0.4 * len(lowest)                    # a floor was found
    return float(np.median(hits))


@pytest.mark.parametrize("path", list(_jsonl("buildings_564_floors.jsonl")))
def test_every_floor_is_the_measurement(path):
    # The controls first: the same rule gives their #540 values back.
    row = _jsonl("buildings_564_floors.jsonl")[path]
    assert B.BUILDING_PREFAB_FLOOR_M[path] == pytest.approx(_floor_m(row), abs=0.01)


def test_the_church_towers_stand_at_local_plus_z():
    roofs = _jsonl("buildings_564_roof.jsonl")
    assert len(roofs) == 2
    for path, row in roofs.items():
        heights = [(None if v == "n" else float(v)) for v in row["h"].split(",")]
        nx = row["nx"]
        top = max(range(len(heights)), key=lambda i: heights[i] or -1e9)
        z_top = row["z0"] + row["step"] * (top // nx)
        mn, mx = ROWS[path]["mins"], ROWS[path]["maxs"]
        # The highest point (the spire) is in the +Z end of the box.
        assert z_top > (mn[2] + mx[2]) / 2 + 0.25 * (mx[2] - mn[2]), path
        assert B.CHURCH_TOWER_LOCAL_BEARING[path] == 0.0


def _gable_openings(rows, model):
    mn = mx = None
    out = []
    for row in rows:
        if model not in row["ref"]:
            continue
        if row["depth"] == 0:
            mn, mx = row["wmin"], row["wmax"]
        elif row["class"] == "Building" and abs(abs(row["angles"][1]) - 90) < 1:
            out.append(row["origin"])
    return [o for o in out if o[0] - mn[0] < 1.5 or mx[0] - o[0] < 1.5]


def test_the_row_house_has_bare_gables():
    rows = [json.loads(line) for line in (FIXTURES / "buildings_564_children.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    # Presence first: the probe does see gable windows, in House_Town_E_2I03.
    assert len(_gable_openings(rows, "House_Town_E_2I03.et")) >= 4
    # The row house has none: its +-X gables are party walls.
    assert any("House_Town_E_2I01.et" in r["ref"] for r in rows)
    assert _gable_openings(rows, "House_Town_E_2I01.et") == []
    assert B.TERRACE_ROW_PREFABS[0].endswith("House_Town_E_2I01.et")
    assert B.prefab_long_axis(B.TERRACE_ROW_PREFABS[0]) == "Z"   # so the row runs along X


# --- the church ladder --------------------------------------------------------------

@pytest.mark.parametrize("btype", ["church", "chapel", "cathedral"])
@pytest.mark.parametrize("size, model", [
    ((4, 3), "Chapel_01"), ((7, 6), "Chapel_01"), ((12, 8), "ChurchSmall_E_01"),
    ((22, 15), "ChurchSmall_E_01"), ((35, 20), "Church_01"), ((60, 30), "Church_01"),
])
def test_church_ladder(btype, size, model):
    for pack in (None, PACK):
        [b] = _extract(_feature(btype, _box(*size)), pack=pack)["buildings"]
        assert b["prefab_category"] == "Building_Church"
        assert b["enfusion_prefab"].split("/")[-2] == model, (size, pack)


def test_church_colours_vary_white_leading():
    placed = _extract(*[_feature("church", _box(35, 20, x0=100 * i), osm_id=i)
                        for i in range(60)])["buildings"]
    assert len(placed) == 60
    colours = [_model(b["enfusion_prefab"]).rsplit("_", 1)[-1] for b in placed]
    assert set(colours) == {"white", "red", "yellow", "blue"}
    assert colours.count("white") > colours.count("red")


@pytest.mark.parametrize("bearing", [0.0, 31.0, 75.0, 90.0, 120.0, 165.0])
def test_church_tower_turns_west(bearing):
    for size in ((35, 20), (22, 15)):            # Church_01, ChurchSmall_E_01
        [b] = _extract(_feature("church", _box(*size, bearing=bearing)))["buildings"]
        yaw = b["rotation_deg"]
        # Still along the footprint: the yaw is the bearing or its half turn.
        assert (yaw - bearing) % 180.0 == pytest.approx(0.0, abs=0.01)
        east, north = B.local_to_world(0.0, 1.0, yaw)       # the tower's way
        if abs(math.sin(math.radians(bearing))) > 0.01:
            assert east < 0, (bearing, yaw)                 # tower to the west
        else:
            assert yaw == pytest.approx(bearing % 180.0)    # north-south: as before


def test_chapel_and_other_prefabs_keep_their_yaw():
    [b] = _extract(_feature("chapel", _box(6, 5, bearing=75.0)))["buildings"]
    assert _model(b["enfusion_prefab"]).startswith("Chapel_01")
    assert b["rotation_deg"] == B.building_yaw_deg(b["enfusion_prefab"], b["footprint_bearing_deg"])
    [h] = _extract(_feature("house", _box(12, 9, bearing=75.0)))["buildings"]
    assert h["rotation_deg"] == B.building_yaw_deg(h["enfusion_prefab"], h["footprint_bearing_deg"])


# --- terrace rows ------------------------------------------------------------------

def test_a_long_terrace_is_a_row_of_houses_wall_to_wall():
    bearing = 31.0
    [*units] = _extract(_feature("terrace", _box(52, 10, bearing=bearing), osm_id=77))["buildings"]
    width = B.terrace_row_width_m()
    assert len(units) == math.floor(52 / width) == 4               # presence
    assert [u["row_index"] for u in units] == [0, 1, 2, 3]
    assert all(u["osm_id"] == 77 and u["row_count"] == 4 for u in units)
    # Alternating colours.
    models = [_model(u["enfusion_prefab"]) for u in units]
    assert models[0] != models[1] and models[0] == models[2] and models[1] == models[3]
    assert set(models) == {"House_Town_E_2I01", "House_Town_E_2I01_orange"}
    # Local X (the party walls' axis) along the row.
    for u in units:
        assert u["rotation_deg"] == pytest.approx((bearing - 90.0) % 180.0)
        east, north = B.local_to_world(1.0, 0.0, u["rotation_deg"])
        assert abs(east * math.sin(math.radians(bearing))
                   + north * math.cos(math.radians(bearing))) == pytest.approx(1.0)
    # One prefab width apart, centred on the box.
    pts = [((u["center"][0] - LON0) / M_LON, (u["center"][1] - LAT0) / M_LAT) for u in units]
    for a, b in zip(pts, pts[1:]):
        assert math.dist(a, b) == pytest.approx(width, abs=0.05)
    mid = (sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4)
    assert math.dist(mid, (0.0, 0.0)) < 0.05


@pytest.mark.parametrize("btype, long_m, n", [
    ("terrace", 20.0, 0), ("terrace", 24.0, 0), ("terrace", 26.0, 2), ("terrace", 40.0, 3),
    ("semidetached_house", 22.0, 0), ("semidetached_house", 26.0, 2),
    ("house", 60.0, 0), ("apartments", 60.0, 0), ("yes", 60.0, 0),
])
def test_only_terraces_longer_than_two_houses_become_rows(btype, long_m, n):
    placed = _extract(_feature(btype, _box(long_m, 10.0)))["buildings"]
    assert len(placed) == max(n, 1)                               # presence
    assert all(("row_index" in b) == bool(n) for b in placed)


def test_lantmateriet_radhus_becomes_a_row():
    from config.lm_buildings import LM_ANDAMAL_BUILDING_TYPE
    btype = LM_ANDAMAL_BUILDING_TYPE["Bostad;Småhus radhus"]
    placed = _extract(_feature(btype, _box(45, 9), source="lantmateriet"))["buildings"]
    assert len(placed) == 3
    assert all(b["source"] == "lantmateriet" and b["prefab_category"] == "Building_House"
               for b in placed)


def test_a_terrace_row_survives_the_overlap_pass():
    from services.building_overlap import resolve_building_overlaps
    from services.coordinate_transformer import CoordinateTransformer
    bbox = {"south": LAT0 - 0.004, "north": LAT0 + 0.004,
            "west": LON0 - 0.008, "east": LON0 + 0.008}
    tr = CoordinateTransformer(bbox=bbox, crs="EPSG:3006")
    tr.set_terrain_size((900.0, 900.0))
    rows = [_feature("terrace", _box(64, 10, bearing=b, x0=x, y0=y), osm_id=i)
            for i, (b, x, y) in enumerate([(31.0, -200, 0), (90.0, 0, 0), (0.0, 200, 0),
                                           (137.0, 0, 200)], start=1)]
    placed = _extract(*rows)["buildings"]
    assert len(placed) == 4 * 5                                   # presence
    stats = resolve_building_overlaps(placed, tr)
    assert stats["considered"] == 20
    assert stats["dropped"] == 0
    assert len(placed) == 20


def test_a_terrace_row_on_a_pack_map_is_still_the_base_game_row():
    placed = _extract(_feature("terrace", _box(40, 10)), pack=PACK)["buildings"]
    assert len(placed) == 3
    assert all(b["enfusion_prefab"] in B.TERRACE_ROW_PREFABS for b in placed)


# --- technical buildings ---------------------------------------------------------------

@pytest.mark.parametrize("btype", ["service", "transformer_tower"])
def test_a_small_service_building_is_the_transformer_kiosk(btype):
    feats = [_feature(btype, _box(lo, sh, x0=200 * i), osm_id=i + 1)
             for i, (lo, sh) in enumerate([(3, 2.5), (5, 4), (9, 7), (14, 9), (70, 20)])]
    placed = sorted(_extract(*feats)["buildings"], key=lambda b: b["osm_id"])
    assert len(placed) == 5
    models = [_model(b["enfusion_prefab"]) for b in placed]
    assert models[:2] == ["TransformerSubstation_01"] * 2
    assert models[2] == "HouseAddon_Garage_E_01"
    assert "Barn_E_03_closed" in models
    assert not any(m.startswith(("House_", "Villa")) for m in models)   # never a dwelling


def test_every_size_class_category_is_named_in_the_setup_guide():
    from services.setup_guide_generator import BUILDING_SIZE_CLASS_TAGS
    assert {"Building_Church", "Building_Service"} <= set(BUILDING_SIZE_CLASS_TAGS)


def test_new_town_types_light_a_street_and_cabins_do_not():
    from config.street_lights import DWELLING_TYPES, LIT_BUILDING_TYPES
    assert {"cathedral", "supermarket", "kiosk", "train_station", "hotel"} <= LIT_BUILDING_TYPES
    assert {"terrace", "semidetached_house", "bungalow"} <= DWELLING_TYPES
    assert not {"cabin", "hut", "allotment_house"} & LIT_BUILDING_TYPES


def test_terrace_and_cabin_get_a_house_lawn():
    from services.building_yards import yard_of
    for btype in ("terrace", "cabin"):
        [b, *_] = _extract(_feature(btype, _box(40 if btype == "terrace" else 6, 5)))["buildings"]
        assert yard_of(b)[0] == "lawn"
    [k] = _extract(_feature("service", _box(3, 2.5)))["buildings"]
    assert _model(k["enfusion_prefab"]) == "TransformerSubstation_01"
    assert yard_of(k) is None


# --- public services (owner, 2026-12-16) -------------------------------------------

CIVIC_AMENITIES = ["prison", "courthouse", "library", "community_centre", "post_office",
                   "clinic", "doctors"]


def _way_feature(tags, ring, osm_id):
    """An Overpass way through the real tag reader (osm_service)."""
    from services.osm_service import _process_building_elements
    nodes = [{"lat": lat, "lon": lon} for lon, lat in ring]
    [f] = _process_building_elements([{"type": "way", "id": osm_id, "tags": tags,
                                        "geometry": nodes}])
    return f


@pytest.mark.parametrize("amenity", CIVIC_AMENITIES)
def test_a_public_service_on_building_yes_is_a_civic_building(amenity):
    big = _way_feature({"building": "yes", "amenity": amenity}, _box(24, 18), 1)
    hut = _way_feature({"building": "yes", "amenity": amenity}, _box(5, 4, x0=200), 2)
    plain = _way_feature({"building": "yes"}, _box(24, 18, x0=400), 3)
    spelt = _way_feature({"building": amenity}, _box(24, 18, x0=600), 4)
    placed = {b["osm_id"]: b for b in _extract(big, hut, plain, spelt)["buildings"]}
    assert set(placed) == {1, 2, 3, 4}                                   # presence
    for i in (1, 4):
        assert placed[i]["building_type"] == amenity
        assert placed[i]["prefab_category"] == "Building_Civic"
        assert _model(placed[i]["enfusion_prefab"]).startswith("MunicipalOffice_E_01")
    # The #388 small-building rule still holds: a 20 m² hut is no office.
    assert placed[2]["prefab_category"] == "Building_Generic"
    # Control: the same box with no amenity stays generic.
    assert placed[3]["building_type"] == "yes"
    assert placed[3]["prefab_category"] == "Building_Generic"


def test_clinics_go_where_hospitals_go():
    for kind in ("clinic", "doctors"):
        assert B.BUILDING_TYPE_CATEGORY[kind] == B.BUILDING_TYPE_CATEGORY["hospital"]


def test_military_buildings_are_left_to_their_own_track():
    # #564 does not map them; plan 5 C (#572) does, to its own categories,
    # never to a #564 civic, church or service category.
    for kind in ("military", "barracks", "bunker"):
        assert B.BUILDING_TYPE_CATEGORY.get(kind) in ("Building_Military", "Building_Bunker")


# --- large Swedish business buildings -------------------------------------------

@pytest.mark.parametrize("pack", [None, PACK])
def test_a_large_lm_business_building_is_a_hall_never_a_barn(pack):
    sizes = [(35, 30), (60, 20), (80, 40), (120, 30), (50, 50)]          # all > 966 m²
    feats = [_feature("commercial", _box(lo, sh, x0=300 * i), osm_id=i + 1, source="lantmateriet")
             for i, (lo, sh) in enumerate(sizes)]
    for f in feats:
        f["properties"]["lm_purpose"] = "Verksamhet;"
    placed = _extract(*feats, pack=pack)["buildings"]
    assert len(placed) == len(sizes)                                     # presence
    for b in placed:
        assert b["prefab_category"] == "Building_Hall", b["footprint_box_m"]
        assert b["enfusion_prefab"] in B.BUILDING_HALL_STOCK
        assert "Barn" not in b["enfusion_prefab"] and "Hayloft" not in b["enfusion_prefab"]
        assert "CowShed" not in b["enfusion_prefab"]
    # Control: a large LM industrial building keeps the large stock (unchanged).
    [ind] = _extract(_feature("industrial", _box(60, 20), source="lantmateriet"))["buildings"]
    assert ind["prefab_category"] == "Building_Generic"


@pytest.mark.parametrize("pack", [None, PACK])
@pytest.mark.parametrize("tags", [{"building": "retail"}, {"building": "commercial"},
                                  {"building": "supermarket"},
                                  {"building": "yes", "shop": "supermarket"}])
def test_a_large_osm_shop_is_a_hall_a_normal_one_the_shop(tags, pack):
    big = _way_feature(tags, _box(45, 30), 1)                          # 1350 m² > 966
    mid = _way_feature(tags, _box(25, 20, x0=300), 2)                  # 500 m²
    placed = {b["osm_id"]: b for b in _extract(big, mid, pack=pack)["buildings"]}
    assert set(placed) == {1, 2}                                       # presence
    assert placed[1]["prefab_category"] == "Building_Hall"
    assert placed[1]["enfusion_prefab"] in B.BUILDING_HALL_STOCK       # base game halls
    assert placed[1]["enfusion_prefab"] not in B.BUILDING_PREFAB_ADDON
    assert placed[2]["prefab_category"] == "Building_Commercial"
    assert _model(placed[2]["enfusion_prefab"]) == "ShopModern_E_01"   # the pack keeps it too


@pytest.mark.parametrize("btype", ["office", "hotel", "kiosk"])
def test_a_large_office_or_hotel_is_not_a_hall(btype):
    [b] = _extract(_feature(btype, _box(45, 30)))["buildings"]
    assert b["prefab_category"] == "Building_Commercial"


# --- police (owner, 2026-12-16: "Alltid polisvillan") --------------------------------

@pytest.mark.parametrize("pack", [None, PACK])
def test_a_police_station_is_always_the_police_villa(pack):
    from config.lm_buildings import LM_ANDAMAL_BUILDING_TYPE
    assert LM_ANDAMAL_BUILDING_TYPE["Samhällsfunktion;Polisstation"] == "police"
    feats = [
        _way_feature({"building": "yes", "amenity": "police"}, _box(5, 4), 1),        # 20 m²
        _way_feature({"building": "yes", "amenity": "police"}, _box(16, 13, x0=200), 2),
        _way_feature({"building": "police"}, _box(60, 40, x0=400), 3),             # 2400 m²
        _feature("police", _box(12, 9, x0=600), osm_id=4, source="lantmateriet"),
        _way_feature({"building": "yes"}, _box(16, 13, x0=800), 5),                  # control
    ]
    placed = {b["osm_id"]: b for b in _extract(*feats, pack=pack)["buildings"]}
    assert set(placed) == {1, 2, 3, 4, 5}                                         # presence
    for i in (1, 2, 3, 4):
        assert placed[i]["building_type"] == "police"
        assert placed[i]["prefab_category"] == "Building_Police"
        assert _model(placed[i]["enfusion_prefab"]) == "Villa_E_2I01_Police"
    assert placed[5]["prefab_category"] == "Building_Generic"
    assert "Building_Police" not in B.BUILDING_SMALL_PUBLIC_CATEGORIES


@pytest.mark.parametrize("kind", ["police", "courthouse", "library", "community_centre",
                                  "post_office", "clinic", "doctors"])
def test_town_public_services_light_a_street(kind):
    from config.street_lights import LIT_BUILDING_TYPES
    assert kind in LIT_BUILDING_TYPES


def test_a_prison_lights_no_street():
    from config.street_lights import LIT_BUILDING_TYPES
    assert "prison" not in LIT_BUILDING_TYPES
