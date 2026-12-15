"""Place names on the in-game map and in Game Master (#490): read from OSM
and the national gazetteers, put on the terrain at vanilla's density, and
written as base-game location prefabs with the name set."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from config.place_names import (
    LOCATION_PREFABS,
    PLACE_DENSITY_PER_KM2,
    PLACE_MIN_PER_KIND,
    PLACE_MIN_SPACING_M,
    PLACE_NAME_MAX_LEN,
)
from services.coordinate_transformer import CoordinateTransformer
from services.place_names import (
    PlacedName,
    PlaceName,
    clean_name,
    display_name,
    kind_caps,
    location_entity_text,
    osm_place_kind,
    places_from_osm,
    plan_place_names,
)

FIXTURES = Path(__file__).parent / "fixtures"
TOPO_CUT = FIXTURES / "topografi50_text_cut.gpkg"

SIZE = (2048.0, 2048.0)
BBOX = {"west": 16.00, "south": 59.00, "east": 16.04, "north": 59.02}
# The owner's SE_59N_13E map: the cut GeoPackage covers its box.
SE_BBOX = {"west": 13.3035750173698, "south": 59.426568722069064,
           "east": 13.394060633264965, "north": 59.472562254228606}
SE_SIZE = (5376.0, 5376.0)


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


@pytest.fixture(scope="module")
def se_transformer():
    # Built as the pipeline builds it: the terrain size is attached after.
    t = CoordinateTransformer(bbox=SE_BBOX, crs="EPSG:3006")
    t.set_terrain_size(SE_SIZE)
    return t


def _at(transformer, x, z, name, kind, rank=0.0, source="osm", ref=""):
    lon, lat = transformer.local_to_wgs84(x, z)
    return PlaceName(name, kind, lon, lat, rank, source, ref)


def _osm_point(lon, lat, name, area=None, osm_id=1, **tags):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"osm_id": osm_id, "osm_type": "node", "name": name,
                           "area_m2": area, "tags": tags}}


# ---------------------------------------------------------------------------
# The prefabs and the density table
# ---------------------------------------------------------------------------

class TestConfig:
    def test_every_kind_has_a_location_prefab(self):
        assert set(PLACE_DENSITY_PER_KM2) == set(LOCATION_PREFABS)
        for p in LOCATION_PREFABS.values():
            assert p.path.startswith("Prefabs/World/Locations/") and p.path.endswith(".et")
            assert len(p.guid) == 16

    def test_ridge_is_the_major_prefab_with_the_ridge_type(self):
        # Eden's ridges: LocationNaturalMajor with MainType "Name Ridge" (70).
        assert LOCATION_PREFABS["ridge"].guid == LOCATION_PREFABS["major"].guid
        assert LOCATION_PREFABS["ridge"].main_type_override == "Name Ridge"
        assert all(not p.main_type_override for k, p in LOCATION_PREFABS.items() if k != "ridge")

    def test_caps_follow_the_area(self):
        small = kind_caps(1000, 1000)
        big = kind_caps(10_000, 10_000)
        assert all(v >= PLACE_MIN_PER_KIND for v in small.values())
        assert big["local"] == round(PLACE_DENSITY_PER_KM2["local"] * 100)
        assert big["farm"] > small["farm"]


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

class TestCleanName:
    @pytest.mark.parametrize("raw, clean", [
        ("Åmål", "Åmål"),
        ("Ærø  Øst", "Ærø Øst"),
        ("Inari / Anár", "Inari / Anár"),
        ('Big "Lake"', "Big Lake"),
        ("a\\b{c}", "abc"),
        ("#AR-MapLocation_Morton", "AR-MapLocation_Morton"),
        ("tab\there\nnew", "tab here new"),
        ("zero​width", "zerowidth"),
        (None, ""),
        ("   ", ""),
    ])
    def test_clean(self, raw, clean):
        assert clean_name(raw) == clean

    def test_decomposed_letters_are_composed(self):
        assert clean_name("Åmål") == "Åmål"

    def test_long_names_are_cut_at_a_word(self):
        out = clean_name("Norra " + "Långsjöns " * 8 + "naturreservat")
        assert len(out) <= PLACE_NAME_MAX_LEN
        assert not out.endswith(" ") and out.endswith("Långsjöns")


# ---------------------------------------------------------------------------
# OpenStreetMap
# ---------------------------------------------------------------------------

class TestOsmKind:
    @pytest.mark.parametrize("tags, area, kind", [
        ({"place": "village"}, None, "village"),
        ({"place": "village", "population": "2500"}, None, "town"),
        ({"place": "town", "population": "60 000"}, None, "city"),
        ({"place": "hamlet"}, None, "settlement"),
        ({"place": "isolated_dwelling"}, None, "farm"),
        ({"place": "island"}, None, "island"),
        ({"natural": "peak"}, None, "hill"),
        ({"natural": "ridge"}, None, "ridge"),
        ({"natural": "bay"}, None, "sea"),
        ({"natural": "water"}, 20_000.0, "lake"),
        ({"natural": "water"}, 6e6, "lake_major"),
        ({"natural": "water", "water": "river"}, 6e6, None),
        ({"natural": "water", "water": "bog"}, 40_000.0, "local"),
        ({"natural": "water", "water": "lagoon"}, 40_000.0, "sea"),
        ({"natural": "wood"}, 1e6, "local"),
        ({"landuse": "forest"}, 1e6, "local"),
        ({"natural": "tree"}, None, None),
        ({"amenity": "school"}, None, None),
    ])
    def test_kind(self, tags, area, kind):
        assert osm_place_kind(tags, area) == kind

    def test_records_from_the_collection(self):
        fc = {"type": "FeatureCollection", "features": [
            _osm_point(16.01, 59.01, "Övre Byn", osm_id=5, place="village"),
            _osm_point(16.02, 59.01, "", place="village"),                    # no name
            _osm_point(16.02, 59.01, "Ån", natural="water", water="river"),   # a river
            _osm_point(16.02, 59.01, "Pölen", area=5.0, natural="water"),     # under the floor
            _osm_point(16.02, 59.01, "N0013_Saint_Loup", area=5e4, natural="water"),  # a code
            {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
             "properties": {"name": "Linje", "tags": {"place": "village"}}},
        ]}
        (place,) = places_from_osm(fc)
        assert (place.name, place.kind, place.source) == ("Övre Byn", "village", "osm")
        assert place.ref == "osm node 5"
        assert places_from_osm(None) == []


class TestOsmFetch:
    def test_selectors_and_split(self):
        from services.osm_service import CATEGORY_SELECTORS, split_elements_by_category

        text = " ".join(CATEGORY_SELECTORS["places"])
        assert '["name"]' in text and "place" in text and "natural" in text
        elements = [
            {"type": "node", "id": 1, "lon": 16.0, "lat": 59.0, "tags": {"place": "hamlet", "name": "By"}},
            {"type": "node", "id": 2, "lon": 16.0, "lat": 59.0, "tags": {"place": "hamlet"}},
            {"type": "node", "id": 3, "lon": 16.0, "lat": 59.0, "tags": {"natural": "peak", "name": "Topp"}},
            {"type": "node", "id": 4, "lon": 16.0, "lat": 59.0, "tags": {"amenity": "cafe", "name": "Kafé"}},
            {"type": "way", "id": 5, "tags": {"natural": "water", "name": "Sjön"}, "geometry": []},
            {"type": "way", "id": 6, "tags": {"highway": "residential", "name": "Gatan"}, "geometry": []},
        ]
        split = split_elements_by_category(elements, categories=("places",))
        assert sorted(e["id"] for e in split["places"]) == [1, 3, 5]

    def test_a_lake_is_labelled_inside_it_with_its_area(self):
        from services.osm_service import _process_place_elements

        # An L-shaped lake: its centroid would fall outside the water.
        ring = [(16.0, 59.0), (16.02, 59.0), (16.02, 59.002), (16.002, 59.002),
                (16.002, 59.01), (16.0, 59.01), (16.0, 59.0)]
        way = {"type": "way", "id": 9, "tags": {"natural": "water", "name": "Kroksjön"},
               "geometry": [{"lon": lon, "lat": lat} for lon, lat in ring]}
        node = {"type": "node", "id": 10, "lon": 16.5, "lat": 59.5,
                "tags": {"place": "village", "name": "Byn", "population": "300"}}
        lake, village = _process_place_elements([way, node])
        from shapely.geometry import Point, Polygon

        assert Polygon(ring).contains(Point(lake["geometry"]["coordinates"]))
        assert lake["properties"]["area_m2"] == pytest.approx(3.5e5, rel=0.05)
        assert lake["properties"]["osm_type"] == "way"
        assert village["geometry"]["coordinates"] == [16.5, 59.5]
        assert village["properties"]["tags"] == {"place": "village", "population": "300"}


# ---------------------------------------------------------------------------
# On the terrain
# ---------------------------------------------------------------------------

class TestPlan:
    def test_placed_with_local_coordinates(self, transformer):
        plan = plan_place_names([_at(transformer, 500, 700, "Byn", "village")],
                                transformer, SIZE)
        (placed,) = plan.placed
        assert (placed.x, placed.z) == pytest.approx((500, 700), abs=0.01)
        assert plan.stats == {"placed_village": 1}

    def test_off_terrain_and_unknown_kinds_are_counted(self, transformer):
        plan = plan_place_names([
            _at(transformer, 500, 500, "Inne", "village"),
            _at(transformer, -50, 500, "Väster", "village"),
            _at(transformer, 500, SIZE[1] + 50, "Norr", "village"),
            _at(transformer, 900, 900, "Konstig", "castle"),
        ], transformer, SIZE)
        assert [p.place.name for p in plan.placed] == ["Inne"]
        assert plan.stats["off_terrain"] == 2 and plan.stats["unknown_kind"] == 1

    def test_the_same_place_once(self, transformer):
        plan = plan_place_names([
            _at(transformer, 500, 500, "Byn", "village", rank=1),
            _at(transformer, 560, 500, "BYN", "village"),          # the same village again
            _at(transformer, 1800, 1800, "Byn", "village"),        # another one far away
            _at(transformer, 700, 500, "Byn", "lake"),             # a lake of that name
        ], transformer, SIZE)
        assert sorted((p.place.kind, round(p.x)) for p in plan.placed) == [
            ("lake", 700), ("village", 500), ("village", 1800)]
        assert plan.stats["duplicate"] == 1

    def test_capped_at_vanilla_density_keeping_the_largest(self, transformer):
        cap = kind_caps(*SIZE)["town"]
        places = [_at(transformer, 150 + 300 * i, 1000, f"Stad {i}", "town", rank=i)
                  for i in range(cap + 3)]
        plan = plan_place_names(places, transformer, SIZE)
        assert len(plan.placed) == cap
        assert plan.stats["over_cap"] == 3
        assert {p.place.rank for p in plan.placed} == set(range(3, cap + 3))

    def test_labels_never_stack(self, transformer):
        plan = plan_place_names([
            _at(transformer, 1000, 1000, "Staden", "town"),
            _at(transformer, 1000 + PLACE_MIN_SPACING_M / 2, 1000, "Backen", "hill"),
            _at(transformer, 1000 + PLACE_MIN_SPACING_M * 2, 1000, "Sjön", "lake"),
        ], transformer, SIZE)
        assert [p.place.name for p in plan.placed] == ["Staden", "Sjön"]
        assert plan.stats["crowded"] == 1

    def test_the_same_map_every_run(self, transformer):
        places = [_at(transformer, 100 + 37 * i, 100 + 53 * i, f"N{i % 7}", "farm", rank=i % 3)
                  for i in range(40)]
        a = plan_place_names(places, transformer, SIZE)
        b = plan_place_names(list(reversed(places)), transformer, SIZE)
        assert [(p.place.name, p.x, p.z) for p in a.placed] == [(p.place.name, p.x, p.z) for p in b.placed]

    def test_nothing_without_places_or_transformer(self, transformer):
        assert plan_place_names([], transformer, SIZE).placed == []
        assert plan_place_names([_at(transformer, 1, 1, "A", "farm")], None, SIZE).placed == []


class TestEntityText:
    def test_both_names_and_the_prefab(self):
        place = PlaceName("Åmål Ærø Øst", "village", 0, 0, source="osm", ref="osm node 7")
        text = location_entity_text(PlacedName(place, 123.4567, 765.4321), 54.25)
        p = LOCATION_PREFABS["village"]
        assert text.startswith(f'GenericEntity : "{{{p.guid}}}{p.path}" {{ // village | osm osm node 7\n')
        assert 'SCR_EditableCommentComponent "{529AB059519FE609}"' in text
        assert 'm_UIInfo SCR_EditableCommentUIInfo "{5298E609432D192D}"' in text
        assert 'SCR_MapDescriptorComponent "{527892B6ED748CEB}"' in text
        # E2E 2026-12-14: the game reads the layer string as Latin-1, so the
        # letters are written without their marks (owner: Ö as O, ÅÄ as A).
        assert text.count('"Amal AEro Ost"') == 2
        assert ' Name "Amal AEro Ost"' in text and ' DisplayName "Amal AEro Ost"' in text
        assert text.isascii()
        assert text.endswith(" coords 123.457 54.250 765.432\n}")
        assert "MainType" not in text
        assert text.count("{") == text.count("}")

    @pytest.mark.parametrize("raw,shown", [
        ("Kärneberget", "Karneberget"), ("Södra Fallet", "Sodra Fallet"),
        ("Bråne", "Brane"), ("Åsen", "Asen"), ("Grämyren", "Gramyren"),
        ("Bærum", "Baerum"), ("Tromsø", "Tromso"), ("Łódź", "Lodz"),
        ("Võru", "Voru"), ("Jyväskylä", "Jyvaskyla"), ("Čierna", "Cierna"),
    ])
    def test_the_shown_name_is_ascii(self, raw, shown):
        assert display_name(raw) == shown

    def test_ridge_sets_its_type(self):
        place = PlaceName("Långåsen", "ridge", 0, 0)
        text = location_entity_text(PlacedName(place, 1, 2), 3)
        assert LOCATION_PREFABS["ridge"].path in text
        assert '   MainType "Name Ridge"\n' in text

    def test_a_quote_cannot_break_the_layer(self):
        place = PlaceName('Bad "name} \\ here', "farm", 0, 0)
        text = location_entity_text(PlacedName(place, 1, 2), 3)
        assert 'DisplayName "Bad name here"' in text


# ---------------------------------------------------------------------------
# Sweden: Topografi 50 text (a cut of the Geotorget file, 59 points)
# ---------------------------------------------------------------------------

class TestTopografi:
    @pytest.mark.parametrize("category, size, name, kind", [
        ("Tätort", 7, "Edsvalla", "town"),
        ("Tätort", 9, "Karlstad", "city"),
        ("Bebyggelse", 5, "Kärne", "village"),
        ("Bebyggelse", 3, "Bråne", "settlement"),
        ("Bebyggelse", 2, "Humletorp", "farm"),
        ("Bebyggelse", None, "Lyckan", "farm"),
        ("Hydrografi", 3, "Rödmossen", "lake"),
        ("Hydrografi", 7, "Vänern", "lake_major"),
        ("Hydrografi", 4, "Kolsnäsviken", "sea"),
        ("Terrängnamn", 2, "Kärneberget", "hill"),
        ("Terrängnamn", 2, "Störåsen", "ridge"),
        ("Terrängnamn", 2, "Mossen", "local"),
        ("Upplysningstext", 2, "Skjutbana", None),
        ("Kyrka", 2, "Kyrka", None),
    ])
    def test_kind(self, category, size, name, kind):
        from services.national_place_names import topografi_kind

        assert topografi_kind(category, size, name) == kind

    def test_find_the_file(self, tmp_path):
        from services.national_place_names import find_topografi_text

        assert find_topografi_text(None) == (None, "off")
        assert find_topografi_text(tmp_path / "gone") == (None, "missing")
        assert find_topografi_text(tmp_path) == (None, "missing")
        (tmp_path / "text_sverige.zip").write_bytes(b"zip")
        assert find_topografi_text(tmp_path) == (tmp_path / "text_sverige.zip", "found")
        (tmp_path / "text_sverige.gpkg").write_bytes(b"gpkg")
        assert find_topografi_text(tmp_path) == (tmp_path / "text_sverige.gpkg", "found")

    def test_names_of_the_owners_map(self, tmp_path, monkeypatch, se_transformer):
        from services.national_place_names import fetch_topografi_places

        shutil.copy(TOPO_CUT, tmp_path / "text_sverige.gpkg")
        monkeypatch.setenv("USER_GEODATA_DIR", str(tmp_path))
        places, status = fetch_topografi_places(se_transformer)
        assert status == "found"
        names = {p.name: p for p in places}
        # Presence first: the box holds these names, letters and all.
        for name, kind in (("Kärne", "village"), ("Östra Tolerud", "village"),
                           ("Kärneberget", "hill"), ("Brakerudsmossen", "local"),
                           ("Humletorp", "farm")):
            assert names[name].kind == kind and names[name].source == "topografi50"
        # Points near Karlstad are in the cut but outside this map; the
        # Upplysningstext rows never name a place.
        import sqlite3

        with sqlite3.connect(TOPO_CUT) as con:
            assert con.execute("SELECT count(*) FROM textpunkt WHERE textstrang = 'Sommarro'"
                               ).fetchone()[0] == 1
            assert con.execute("SELECT count(*) FROM textpunkt WHERE textstrang = 'Tolerudsmossen'"
                               ).fetchone()[0] == 2
        assert "Sommarro" not in names
        assert all(p.ref != "Upplysningstext" for p in places)
        # A name printed in two parts comes once, whole.
        assert [p.name for p in places].count("Tolerudsmossen") == 1
        assert len(names) == len(places)

        plan = plan_place_names(places, se_transformer, SE_SIZE)
        assert len(plan.placed) == len(places) == 28
        assert all(0 <= p.x <= SE_SIZE[0] and 0 <= p.z <= SE_SIZE[1] for p in plan.placed)

    def test_only_name_texts(self, tmp_path, monkeypatch, se_transformer):
        # texttyp U (explanatory text: "Grustag", "Skjutbana") is never a
        # name, whatever its category says.
        import sqlite3

        from services.national_place_names import fetch_topografi_places

        target = tmp_path / "text_sverige.gpkg"
        shutil.copy(TOPO_CUT, target)
        with sqlite3.connect(target) as con:
            con.execute("UPDATE textpunkt SET texttyp = 'U' WHERE textstrang = 'Kärne'")
        monkeypatch.setenv("USER_GEODATA_DIR", str(tmp_path))
        places, _ = fetch_topografi_places(se_transformer)
        names = {p.name for p in places}
        assert "Kärneberget" in names and "Kärne" not in names

    def test_the_zip_is_unpacked_once(self, tmp_path, monkeypatch, se_transformer):
        import zipfile

        import config
        from services import national_place_names as npn

        folder = tmp_path / "geodata"
        folder.mkdir()
        with zipfile.ZipFile(folder / "text_sverige.zip", "w") as z:
            z.write(TOPO_CUT, "text_sverige.gpkg")
        monkeypatch.setenv("USER_GEODATA_DIR", str(folder))
        monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "out")
        places, status = npn.fetch_topografi_places(se_transformer)
        assert status == "found" and len(places) == 28
        cached = tmp_path / "out" / npn.TOPOGRAFI_CACHE_DIRNAME / "text_sverige.gpkg"
        mtime = cached.stat().st_mtime_ns
        npn.fetch_topografi_places(se_transformer)
        assert cached.stat().st_mtime_ns == mtime

    def test_off_and_broken_fall_back(self, tmp_path, monkeypatch, se_transformer):
        from services.national_place_names import fetch_topografi_places

        monkeypatch.delenv("USER_GEODATA_DIR", raising=False)
        assert fetch_topografi_places(se_transformer) == (None, "off")
        (tmp_path / "text_sverige.gpkg").write_bytes(b"not a geopackage")
        monkeypatch.setenv("USER_GEODATA_DIR", str(tmp_path))
        assert fetch_topografi_places(se_transformer) == (None, "unreadable")


# ---------------------------------------------------------------------------
# Norway and Finland (answers shaped as the live APIs gave them, 2026-12-14)
# ---------------------------------------------------------------------------

def _kv(number, kind, name, lon, lat, status="aktiv", extra_names=()):
    return {"stedsnummer": number, "navneobjekttype": kind, "stedstatus": status,
            "representasjonspunkt": {"øst": lon, "nord": lat},
            "stedsnavn": [*extra_names, {"navnestatus": "hovednavn", "skrivemåte": name,
                                         "skrivemåtestatus": "godkjent og prioritert"}]}


class TestKartverket:
    def test_circles_cover_the_box(self):
        from services.national_place_names import kartverket_circles

        w, s, e, n = 10.0, 60.0, 10.2, 60.1
        centres = kartverket_circles(w, s, e, n, 5000)
        assert len(centres) > 1
        for lon in np.linspace(w, e, 9):
            for lat in np.linspace(s, n, 9):
                d = min(np.hypot((lon - cx) * 111_320 * np.cos(np.radians(lat)), (lat - cy) * 110_540)
                        for cx, cy in centres)
                assert d <= 5000

    def test_records(self):
        from services.national_place_names import kartverket_places

        page1 = {"navn": [
            _kv(1, "Tettsted", "Ørsta", 6.13, 62.2),
            _kv(2, "Gard", "Bøen", 6.14, 62.21,
                extra_names=[{"navnestatus": "sidenavn", "skrivemåte": "Bø"}]),
            _kv(3, "Annen administrativ inndeling", "Hedmark fylke", 6.1, 62.2),
            _kv(4, "Fjell", "Gamlefjellet", 6.15, 62.22, status="relikt"),
        ]}
        page2 = {"navn": [_kv(1, "Tettsted", "Ørsta", 6.13, 62.2)]}   # the next circle again
        places = kartverket_places([page1, page2])
        assert [(p.name, p.kind) for p in places] == [("Ørsta", "town"), ("Bøen", "farm")]
        assert places[0].ref == "stedsnummer 1" and places[0].source == "kartverket"
        assert (places[0].lon, places[0].lat) == (6.13, 62.2)

    def test_failure_falls_back(self, monkeypatch):
        import httpx

        from services import national_place_names as npn

        class Boom(httpx.AsyncClient):
            async def get(self, *a, **k):
                raise httpx.ConnectError("down")

        monkeypatch.setattr(httpx, "AsyncClient", Boom)
        box = {"west": 10.0, "south": 60.0, "east": 10.05, "north": 60.03}
        assert asyncio.run(npn.fetch_kartverket_places(box)) == (None, "failed")
        huge = {"west": 5.0, "south": 58.0, "east": 12.0, "north": 63.0}
        assert asyncio.run(npn.fetch_kartverket_places(huge)) == (None, "too_large")


def _nls(pid, ptype, spelling, lang="fin", scale=25000, lon=25.0, lat=62.0):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"placeId": pid, "placeType": ptype, "spelling": spelling,
                           "language": lang, "scaleRelevance": scale}}


class TestNls:
    def test_one_name_per_place_in_finnish_first(self):
        from services.national_place_names import nls_places

        places = nls_places([
            _nls(1, 3010110, "Pargas", lang="swe"),
            _nls(1, 3010110, "Parainen"),
            _nls(2, 2010210, "Pyhäjärvi", scale=500000),
            _nls(3, 1010110, "Pereensaari"),
            _nls(4, 9999999, "Unknown"),
            _nls(5, 3010110, "Sámi", lang="sme"),
        ])
        assert sorted((p.name, p.kind) for p in places) == [
            ("Parainen", "village"), ("Pereensaari", "island"), ("Pyhäjärvi", "lake_major")]
        assert all(p.source == "nls" for p in places)

    def test_no_key_no_call(self, monkeypatch):
        from services import national_place_names as npn

        monkeypatch.delenv("NLS_FINLAND_API_KEY", raising=False)
        box = {"west": 25.0, "south": 62.0, "east": 25.1, "north": 62.05}
        assert asyncio.run(npn.fetch_nls_places(box)) == (None, "no_key")


class TestChain:
    def test_no_national_source_abroad(self):
        from services.national_place_names import fetch_national_places

        assert asyncio.run(fetch_national_places("DE", {}, None)) == (None, "", "none")
        assert asyncio.run(fetch_national_places(None, {}, None)) == (None, "", "none")

    def test_sweden_without_the_file_uses_osm(self, monkeypatch, se_transformer):
        from services.map_generator import step_place_names

        monkeypatch.delenv("USER_GEODATA_DIR", raising=False)
        lon, lat = se_transformer.local_to_wgs84(2000, 2000)
        osm = {"places": {"type": "FeatureCollection",
                          "features": [_osm_point(lon, lat, "Våle", place="hamlet")]}}
        logs = []
        job = SimpleNamespace(feature_sources={"places": "OpenStreetMap"},
                              add_log=lambda msg, level="info": logs.append((msg, level)))
        places, block = asyncio.run(step_place_names(osm, "SE", se_transformer, job))
        assert [p.name for p in places] == ["Våle"]
        assert block["source"] == "osm" and block["national_source"] == "topografi50"
        assert block["national_status"] == "off" and block["candidates"] == 1
        assert "OpenStreetMap" in block["attribution"]
        assert logs and "topografi50" in logs[0][0]

    def test_sweden_with_the_file_uses_topografi(self, tmp_path, monkeypatch, se_transformer):
        from services.map_generator import step_place_names

        shutil.copy(TOPO_CUT, tmp_path / "text_sverige.gpkg")
        monkeypatch.setenv("USER_GEODATA_DIR", str(tmp_path))
        job = SimpleNamespace(feature_sources={}, add_log=lambda *a, **k: None)
        places, block = asyncio.run(step_place_names({}, "SE", se_transformer, job))
        assert len(places) == 28 and block["source"] == "topografi50"
        assert "Lantmäteriet" in block["attribution"]
        assert job.feature_sources["place_names"].startswith("Lantmäteriet")


# ---------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------

N = 1025   # 2048 m at 2 m


def _generator(transformer, places):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    heights = np.tile(np.linspace(10.0, 60.0, N, dtype=np.float32), (N, 1))
    gen = EnfusionProjectGenerator(
        map_name="PlaceTest",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 10, "max_elevation_m": 60},
        },
        road_data={"roads": []},
        transformer=transformer,
        elevation_array=heights,
        place_names=places,
    )
    gen._reset_naming_state()
    return gen


class TestLayer:
    def test_written_on_the_ground(self, transformer):
        gen = _generator(transformer, [
            _at(transformer, 400, 600, "Övre Byn", "village"),
            _at(transformer, 1500, 900, "Kärnberget", "hill"),
            _at(transformer, -100, 900, "Utanför", "hill"),
        ])
        text = gen._generate_locations_layer()
        assert text is not None
        assert gen.place_counts == {"village": 1, "hill": 1}
        assert gen.place_stats == {"off_terrain": 1}
        assert text.count("GenericEntity : ") == 2
        assert 'DisplayName "Ovre Byn"' in text and 'DisplayName "Karnberget"' in text
        for line in text.splitlines():
            if line.startswith(" coords "):
                x, y, z = map(float, line.split()[1:])
                ground = gen._built_ground()[0].at(np.array([x]), np.array([z]))[0]
                assert y == pytest.approx(max(float(ground), 0.0), abs=0.01)
                assert y > 10.0

    def test_no_layer_without_names(self, transformer):
        assert _generator(transformer, None)._generate_locations_layer() is None
        gen = _generator(transformer, [_at(transformer, -100, 900, "Utanför", "hill")])
        assert gen._generate_locations_layer() is None
        assert gen.place_stats == {"off_terrain": 1}

    def test_written_into_the_project(self, transformer, tmp_path):
        gen = _generator(transformer, [_at(transformer, 400, 600, "Åby", "village")])
        layer = gen._generate_locations_layer()
        assert layer is not None and "Aby" in layer and layer.isascii()
        # The encoding the layer is written with keeps the letters.
        out = tmp_path / "locations.layer"
        out.write_text(layer, encoding="utf-8")
        assert "Aby" in out.read_bytes().decode("ascii")


# ---------------------------------------------------------------------------
# What the user is told
# ---------------------------------------------------------------------------

class TestReported:
    def _guide(self, tmp_path, block):
        from services.setup_guide_generator import SetupGuideGenerator

        metadata = {
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": 2.0},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            "degraded_run": [],
            "roads": {"total_segments": 3, "by_surface": {"concrete": 3}},
        }
        if block is not None:
            metadata["place_names"] = block
        return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")

    def test_guide_names_what_was_placed(self, tmp_path):
        text = self._guide(tmp_path, {
            "source": "topografi50", "placed": {"farm": 13, "village": 4},
            "left_out": {"over_cap": 2}, "candidates": 19,
        })
        assert "Place names" in text
        assert "**17** place name(s)" in text
        assert "13 farm" in text and "4 village" in text
        assert "Topografi 50" in text

    def test_guide_is_unchanged_without_them(self, tmp_path):
        assert "Step 5.1h" not in self._guide(tmp_path, None)
        assert "Step 5.1h" not in self._guide(tmp_path, {"source": "osm", "placed": {}})

    def test_log_line(self):
        from services.map_generator import place_names_log

        assert place_names_log({"source": "osm", "placed": {"village": 2, "hill": 5}}) == (
            "✓ Place names: 7 on the map from OpenStreetMap (hill: 5, village: 2)")
        assert place_names_log({"placed": {}}) is None

    def test_manifest_block(self):
        from services.import_manifest import _place_names

        assert _place_names(None) == {"detected": False}
        assert _place_names({"placed": {"farm": 1}, "source": "osm"})["detected"] is True
        assert _place_names({"placed": {}, "left_out": {"off_terrain": 3}})["detected"] is False

    def test_manifest_validates(self):
        import json

        from services.import_manifest import build_import_manifest
        from tests.test_import_manifest import _validate

        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        block = {"source": "osm", "national_source": "topografi50", "national_status": "off",
                 "attribution": "© OpenStreetMap contributors", "candidates": 16,
                 "placed": {"village": 3, "lake": 2}, "left_out": {"crowded": 1}}
        for meta in ({"place_names": block}, {}):
            manifest = build_import_manifest("T", meta, [], [])
            assert manifest["place_names"]["detected"] is bool(meta)
            assert _validate(json.loads(json.dumps(manifest)), schema) == []
        bad = build_import_manifest("T", {"place_names": {**block, "extra": 1}}, [], [])
        assert _validate(json.loads(json.dumps(bad)), schema) != []
