"""Lantmäteriet Byggnader as the Swedish footprint source, with purpose (#397).

Fixture ``fixtures/lm_byggnader_knivsta_cut.gpkg``: 134 real buildings of
Knivsta kommun (0330, Lantmäteriet Byggnad Nedladdning vektor, CC BY 4.0,
downloaded 2026-12-12), cut to SWEREF 99 TM 656950-657300 / 6623950-6624250
(Knivsta centre: Sankta Birgittakyrkan, a school, flats, villas, sheds). The
file keeps the product's own schema and R-tree.
"""

from __future__ import annotations

import asyncio
import collections
import shutil
import sqlite3
import struct
import zipfile
from pathlib import Path

import pytest
from shapely import wkb
from shapely.geometry import Polygon, box, mapping

from config import buildings as cb
from config import lm_buildings as cfg
from services import map_generator
from services.feature_extractor import extract_building_features
from services.lantmateriet import byggnader_service as bs
from services.lantmateriet.ogc_features_client import LantmaterietUnavailable

FIXTURE = Path(__file__).parent / "fixtures" / "lm_byggnader_knivsta_cut.gpkg"
FIXTURE_BBOX = (656950.0, 6623950.0, 657300.0, 6624250.0)
# lon/lat box a little inside the fixture's cut
FIXTURE_WGS84 = (17.7921, 59.7242, 17.7967, 59.7259)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _gpkg_blob(geom, srid=3006) -> bytes:
    return b"GP" + bytes([0, 0x01]) + struct.pack("<i", srid) + wkb.dumps(geom)


def _make_gpkg(path: Path, rows, *, srid=3006, drop_column=None, rtree=True) -> Path:
    """A minimal GeoPackage with the product's table and columns."""
    cols = ["fid INTEGER PRIMARY KEY", "geometri BLOB", "objektidentitet TEXT",
            "objekttypnr INTEGER", "andamal1 TEXT", "byggnadsnamn1 TEXT"]
    if drop_column:
        cols = [c for c in cols if not c.startswith(drop_column + " ")]
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT,"
                " geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('byggnad','geometri','MULTIPOLYGON',?,0,0)",
                (srid,))
    con.execute(f"CREATE TABLE byggnad ({', '.join(cols)})")
    if rtree:
        con.execute("CREATE VIRTUAL TABLE rtree_byggnad_geometri USING rtree(id, minx, maxx, miny, maxy)")
    for fid, (geom, oid, typ, andamal, name) in enumerate(rows, start=1):
        values = {"fid": fid, "geometri": _gpkg_blob(geom, srid), "objektidentitet": oid,
                  "objekttypnr": typ, "andamal1": andamal, "byggnadsnamn1": name}
        if drop_column:
            values.pop(drop_column)
        con.execute(f"INSERT INTO byggnad ({', '.join(values)}) VALUES "
                    f"({', '.join('?' * len(values))})", tuple(values.values()))
        if rtree:
            x0, y0, x1, y1 = geom.bounds
            con.execute("INSERT INTO rtree_byggnad_geometri VALUES (?,?,?,?,?)", (fid, x0, x1, y0, y1))
    con.commit()
    con.close()
    return path


def _sq(x, y, s=10.0):
    return box(x, y, x + s, y + s)


# ---------------------------------------------------------------------------
# purpose -> building value
# ---------------------------------------------------------------------------

MEASURED_ANDAMAL = [  # every andamal1 seen in Uppsala + Knivsta, 2026-12-12
    ("Komplementbyggnad;", 2066, "outbuilding"),
    ("Bostad;Småhus friliggande", 2061, "detached"),
    ("Bostad;Flerfamiljshus", 2061, "apartments"),
    ("Bostad;Småhus kedjehus", 2061, "terrace"),
    ("Bostad;Småhus radhus", 2061, "terrace"),
    ("Övrig byggnad;", 2067, "outbuilding"),
    ("Samhällsfunktion;Ospecificerad", 2063, "public"),
    ("Verksamhet;", 2064, "commercial"),
    ("Industri;Ospecificerad", 2062, "industrial"),
    ("Samhällsfunktion;Skola", 2063, "school"),
    ("Industri;Tillverkning", 2062, "industrial"),
    ("Bostad;Småhus med flera lägenheter", 2061, "residential"),
    ("Ekonomibyggnad;", 2065, "outbuilding"),
    ("Samhällsfunktion;Universitet", 2063, "university"),
    ("Samhällsfunktion;Kulturbyggnad", 2063, "public"),
    ("Samhällsfunktion;Sjukhus", 2063, "hospital"),
    ("Samhällsfunktion;Sporthall", 2063, "sports_hall"),
    ("Samhällsfunktion;Vårdcentral", 2063, "hospital"),
    ("Samhällsfunktion;Djursjukhus", 2063, "public"),
    ("Samhällsfunktion;Ridhus", 2063, "sports_hall"),
    ("Samhällsfunktion;Ishall", 2063, "sports_hall"),
    ("Samhällsfunktion;Brandstation", 2063, "fire_station"),
    ("Samhällsfunktion;Badhus", 2063, "sports_hall"),
    ("Samhällsfunktion;Järnvägsstation", 2063, "train_station"),
    ("Samhällsfunktion;Polisstation", 2063, "police"),            # #564
    ("Samhällsfunktion;Högskola", 2063, "university"),
    ("Bostad;Ospecificerad", 2061, "residential"),
    ("Samhällsfunktion;Multiarena", 2063, "sports_hall"),
    ("Samhällsfunktion;Kommunhus", 2063, "townhall"),
]


@pytest.mark.parametrize("andamal,typ,expected", MEASURED_ANDAMAL)
def test_every_measured_purpose_is_mapped(andamal, typ, expected):
    assert bs.lm_building_type(typ, andamal) == (expected, True)


def test_samfund_is_a_church_only_by_name_or_osm():
    s = cfg.LM_SAMFUND
    assert bs.lm_building_type(2063, s, "Sankta Birgittakyrkan") == ("church", True)
    assert bs.lm_building_type(2063, s, "Stillhetens kapell") == ("church", True)
    assert bs.lm_building_type(2063, s, "Livets ord") == ("public", True)
    assert bs.lm_building_type(2063, s, "") == ("public", True)
    assert bs.lm_building_type(2063, s, "", osm_church=True) == ("church", True)
    # a church name on another purpose does not make a church
    assert bs.lm_building_type(2061, "Bostad;Flerfamiljshus", "Kyrkbacken") == ("apartments", True)


def test_unknown_detail_falls_back_to_main_class_then_generic():
    assert bs.lm_building_type(2063, "Samhällsfunktion;Rymdhamn") == ("public", True)
    assert bs.lm_building_type(2062, None) == ("industrial", True)
    assert bs.lm_building_type(9999, "Okänt;Okänt") == ("yes", False)
    assert bs.lm_building_type("x", "") == ("yes", False)


def test_every_mapped_value_has_a_category_or_is_generic():
    """Every building value LM can produce reaches a catalogued category
    through the feature extractor's one table (#388/#397); none falls
    through to Building_Generic by accident."""
    generic_on_purpose = {"yes"}
    values = set(cfg.LM_ANDAMAL_BUILDING_TYPE.values()) | set(cfg.LM_OBJEKTTYP_BUILDING_TYPE.values()) | {"church"}
    for value in values - generic_on_purpose:
        fc = {"features": [{"type": "Feature", "geometry": mapping(
            Polygon([(17.78, 59.72), (17.7809, 59.72), (17.7809, 59.72045), (17.78, 59.72045)])),
            "properties": {"osm_id": "x", "building_type": value}}]}
        out = extract_building_features(fc, "SE")["buildings"][0]
        assert out["prefab_category"] != "Building_Generic" or value in ("public",), value


# ---------------------------------------------------------------------------
# outbuilding ladder (owner 2026-12-12)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pack", [None, "sfp_objects"])
@pytest.mark.parametrize("area,expected", [
    (8, "Shed_01.et"), (20, "Shed_01.et"), (30, "HouseAddon_Garage_E_01.et"),
    (60, "HouseAddon_Garage_E_01.et"), (100, "Barn_E_03_closed.et"),
    (200, "Barn_E_03_closed.et"), (1500, "CowShed_E_01_long.et"),
])
def test_outbuilding_ladder(pack, area, expected):
    path = cb.select_building_prefab("Building_Outbuilding", area, None, pack=pack)
    assert path.endswith(expected)


def test_outbuilding_never_becomes_a_house():
    houses = {p for c in ("Building_House", "Building_Residential", "Building_Generic")
              for ladder in (cb.BUILDING_SIZE_CLASSES, cb.PACK_BUILDING_SIZE_CLASSES["sfp_objects"])
              for p in ladder.get(c, ()) if "Shed" not in p}
    for pack in (None, "sfp_objects"):
        for area in range(5, 3000, 7):
            assert cb.select_building_prefab("Building_Outbuilding", area, None, pack=pack) not in houses


def test_large_pack_outbuilding_is_the_red_barn():
    assert cb.select_building_prefab("Building_Outbuilding", 450, (25, 18), pack="sfp_objects").endswith(
        "Hayloft_E_01_wood_red.et")


# ---------------------------------------------------------------------------
# GeoPackage reading (real fixture)
# ---------------------------------------------------------------------------

def test_fixture_is_the_product():
    bs.validate_gpkg(FIXTURE)


def test_read_real_fixture_counts():
    rows = bs.read_gpkg_buildings(FIXTURE, FIXTURE_BBOX)
    assert len(rows) == 134
    counts = collections.Counter(r["andamal"] for r in rows)
    assert counts["Komplementbyggnad;"] == 52
    assert counts["Bostad;Småhus friliggande"] == 41
    assert counts["Samhällsfunktion;Samfund"] == 6
    names = {r["name"] for r in rows}
    assert "Sankta Birgittakyrkan" in names
    assert all(r["geom"].geom_type == "MultiPolygon" for r in rows)


def test_read_uses_the_bbox():
    x0, y0, x1, y1 = FIXTURE_BBOX
    part = bs.read_gpkg_buildings(FIXTURE, (x0, y0, (x0 + x1) / 2, (y0 + y1) / 2))
    assert 0 < len(part) < 134
    for r in part:
        gx0, gy0, _, _ = r["geom"].bounds
        assert gx0 <= (x0 + x1) / 2 and gy0 <= (y0 + y1) / 2
    assert bs.read_gpkg_buildings(FIXTURE, (0, 0, 10, 10)) == []


def test_read_without_rtree_gives_the_same(tmp_path):
    rows = [(_sq(100, 100), "a", 2061, "Bostad;Flerfamiljshus", ""),
            (_sq(5000, 5000), "b", 2066, "Komplementbyggnad;", "")]
    with_rt = _make_gpkg(tmp_path / "a.gpkg", rows)
    without = _make_gpkg(tmp_path / "b.gpkg", rows, rtree=False)
    for p in (with_rt, without):
        got = bs.read_gpkg_buildings(p, (0, 0, 1000, 1000))
        assert [r["id"] for r in got] == ["a"]


def test_validate_rejects_other_files(tmp_path):
    rows = [(_sq(0, 0), "a", 2061, "Bostad;Flerfamiljshus", "")]
    with pytest.raises(ValueError):
        bs.validate_gpkg(_make_gpkg(tmp_path / "a.gpkg", rows, drop_column="andamal1"))
    with pytest.raises(ValueError):
        bs.validate_gpkg(_make_gpkg(tmp_path / "b.gpkg", rows, srid=4326))
    bs.validate_gpkg(_make_gpkg(tmp_path / "c.gpkg", rows))


def test_features_from_real_fixture():
    rows = bs.read_gpkg_buildings(FIXTURE, FIXTURE_BBOX)
    feats, unknown = bs._to_wgs84_features(rows, FIXTURE_BBOX)
    assert unknown == {}
    types = collections.Counter(f["properties"]["building_type"] for f in feats)
    assert types["outbuilding"] >= 50          # sheds and Övrig, minus the < 4 m² ones
    assert types["church"] >= 1                # Sankta Birgittakyrkan by name
    assert types["school"] == 5
    assert types["apartments"] == 12
    assert all(f["properties"]["source"] == "lantmateriet" for f in feats)
    lon, lat = feats[0]["geometry"]["coordinates"][0][0]
    assert 17.7 < lon < 17.9 and 59.7 < lat < 59.8
    ids = [f["properties"]["osm_id"] for f in feats]
    assert len(ids) == len(set(ids))


def test_small_footprints_are_dropped(tmp_path):
    rows = [(_sq(0, 0, 1.9), "tiny", 2067, "Övrig byggnad;", ""),
            (_sq(20, 0, 2.1), "small", 2067, "Övrig byggnad;", "")]
    p = _make_gpkg(tmp_path / "a.gpkg", rows)
    feats, _ = bs._to_wgs84_features(bs.read_gpkg_buildings(p, (-10, -10, 100, 100)), (-10, -10, 100, 100))
    assert [f["properties"]["osm_id"] for f in feats] == ["small"]


def test_unknown_purpose_is_counted(tmp_path):
    rows = [(_sq(0, 0), "a", 2099, "Ny klass;", "")]
    p = _make_gpkg(tmp_path / "a.gpkg", rows)
    feats, unknown = bs._to_wgs84_features(bs.read_gpkg_buildings(p, (-1, -1, 50, 50)), (-1, -1, 50, 50))
    assert feats[0]["properties"]["building_type"] == "yes"
    assert unknown == {"2099|Ny klass;": 1}


# ---------------------------------------------------------------------------
# catalogue liveness, download, cache
# ---------------------------------------------------------------------------

def _item(kid="0330", href=None, size=10, updated="2026-12-11T23:03:15.763000Z"):
    return {"type": "Feature", "id": kid, "properties": {"updated": updated},
            "assets": {"data": {"href": href or f"https://dl1.lantmateriet.se/byggnadsverk/byggnad_kn{kid}.zip",
                                "file:size": size}}}


def test_parse_items_accepts_the_product():
    items = bs.parse_items({"type": "FeatureCollection", "features": [_item(), _item("0380")]})
    assert [i["id"] for i in items] == ["0330", "0380"]
    assert bs.parse_items({"type": "FeatureCollection", "features": []}) == []


@pytest.mark.parametrize("payload", [
    {"type": "Collection", "features": []},
    {"type": "FeatureCollection"},
    {"type": "FeatureCollection", "features": [_item(href="https://evil.example/x.zip")]},
    {"type": "FeatureCollection", "features": [_item(kid="Uppsala")]},
    {"type": "FeatureCollection", "features": [_item(size=0)]},
    {"type": "FeatureCollection", "features": [_item(updated="")]},
    [],
])
def test_parse_items_liveness(payload):
    with pytest.raises(ValueError):
        bs.parse_items(payload)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    d.mkdir()
    monkeypatch.setattr(bs, "CACHE_DIR", d)
    monkeypatch.setattr(bs, "RETRY_DELAY_S", 0)
    return d


def _zip_of(tmp_path, gpkg: Path) -> Path:
    z = tmp_path / "x.zip.part"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(gpkg, "byggnad_kn0330.gpkg")
    return z


def test_install_checks_size_and_replaces_old_version(tmp_path, cache_dir):
    z = _zip_of(tmp_path, FIXTURE)
    old = cache_dir / "byggnad_kn0330_20250101.gpkg"
    old.write_bytes(b"old")
    with pytest.raises(ValueError):
        bs._install(z, {"id": "0330", "size": z.stat().st_size + 1, "updated": "2026-12-11"})
    path = bs._install(z, {"id": "0330", "size": z.stat().st_size, "updated": "2026-12-11"})
    assert path.is_file() and not old.exists()
    bs.validate_gpkg(path)


def test_install_rejects_a_zip_without_the_table(tmp_path, cache_dir):
    bad = _make_gpkg(tmp_path / "bad.gpkg", [(_sq(0, 0), "a", 2061, "x", "")], drop_column="objekttypnr")
    z = _zip_of(tmp_path, bad)
    with pytest.raises(ValueError):
        bs._install(z, {"id": "0330", "size": z.stat().st_size, "updated": "2026-12-11"})
    assert list(cache_dir.glob("*.gpkg")) == []


def test_download_all_retries_once_then_gives_up(cache_dir, monkeypatch):
    calls = collections.Counter()

    async def flaky(client, item):
        calls[item["id"]] += 1
        if item["id"] == "0001" and calls["0001"] == 1:
            raise OSError("dropped")
        if item["id"] == "0002":
            raise OSError("down")
        return Path(item["id"])

    monkeypatch.setattr(bs, "_download", flaky)
    got = asyncio.run(bs._download_all(None, [{"id": "0001"}, {"id": "0003"}]))
    assert got == [Path("0001"), Path("0003")] and calls["0001"] == 2 and calls["0003"] == 1
    with pytest.raises(OSError):
        asyncio.run(bs._download_all(None, [{"id": "0002"}]))
    assert calls["0002"] == 2


def test_auth_refusal_is_not_retried(cache_dir, monkeypatch):
    calls = collections.Counter()

    async def refused(client, item):
        calls["n"] += 1
        raise bs._AuthRefused(403)

    monkeypatch.setattr(bs, "_download", refused)
    with pytest.raises(bs._AuthRefused):
        asyncio.run(bs._download_all(None, [{"id": "0001"}]))
    assert calls["n"] == 1


def _with_credentials(monkeypatch):
    from config import lantmateriet as lm
    monkeypatch.setattr(lm, "LANTMATERIET_CONFIG", lm.LantmaterietConfig(username="u", password="p"))


def test_fetch_end_to_end_from_cache(cache_dir, monkeypatch):
    _with_credentials(monkeypatch)
    item = {"id": "0330", "href": "https://dl1.lantmateriet.se/x.zip", "size": 1,
            "updated": "2026-12-11T23:03:15Z"}
    shutil.copy(FIXTURE, bs._cache_path(item))

    async def search(client, bbox):
        return [item]

    monkeypatch.setattr(bs, "search_items", search)
    fc = asyncio.run(bs.fetch_lm_buildings(FIXTURE_WGS84))
    assert fc["lm_municipalities"] == ["0330"]
    assert 20 < len(fc["features"]) < 134       # the map box is inside the cut
    assert fc["lm_unknown_purposes"] == {}


@pytest.mark.parametrize("failure", ["search", "auth", "download"])
def test_fetch_failure_is_unavailable_with_fixed_text(cache_dir, monkeypatch, failure):
    _with_credentials(monkeypatch)
    secret = "https://u:p@dl1.lantmateriet.se/secret"

    async def search(client, bbox):
        if failure == "search":
            raise OSError(secret)
        return [{"id": "0330", "href": secret, "size": 1, "updated": "x"}]

    async def download(client, item):
        if failure == "auth":
            raise bs._AuthRefused(403)
        raise OSError(secret)

    monkeypatch.setattr(bs, "search_items", search)
    monkeypatch.setattr(bs, "_download", download)
    with pytest.raises(LantmaterietUnavailable) as exc:
        asyncio.run(bs.fetch_lm_buildings(FIXTURE_WGS84))
    assert "secret" not in str(exc.value) and "u:p" not in str(exc.value)


def test_fetch_without_credentials(monkeypatch):
    from config import lantmateriet as lm
    monkeypatch.setattr(lm, "LANTMATERIET_CONFIG", lm.LantmaterietConfig())
    with pytest.raises(LantmaterietUnavailable):
        asyncio.run(bs.fetch_lm_buildings(FIXTURE_WGS84))


# ---------------------------------------------------------------------------
# merge with OSM
# ---------------------------------------------------------------------------

def _f(poly, **props):
    return {"type": "Feature", "geometry": mapping(poly), "properties": props}


def _lm_fc(*feats):
    return {"type": "FeatureCollection", "features": list(feats), "lm_unknown_purposes": {}}


def test_merge_replaces_osm_in_sweden_and_keeps_it_outside():
    sweden = box(0, 0, 10, 10)
    lm = _lm_fc(_f(box(1, 1, 2, 2), osm_id="lm1", building_type="house", name="", height=0,
                   lm_purpose="Bostad;Småhus radhus"))
    osm = {"features": [
        _f(box(1.1, 1.1, 1.9, 1.9), osm_id=1, building_type="yes", name="Villa X", height=7, levels="2"),
        _f(box(5, 5, 6, 6), osm_id=2, building_type="garage"),        # in Sweden, LM lacks it
        _f(box(20, 20, 21, 21), osm_id=3, building_type="house"),     # Norway
    ]}
    fc, stats = bs.merge_with_osm(lm, osm, sweden)
    ids = [f["properties"]["osm_id"] for f in fc["features"]]
    assert ids == ["lm1", 3]
    lm1 = fc["features"][0]["properties"]
    assert lm1["building_type"] == "house"          # LM wins over OSM yes
    assert lm1["name"] == "Villa X" and lm1["height"] == 7
    assert stats["osm_replaced"] == 2 and stats["osm_kept_outside_sweden"] == 1
    assert lm["features"][0]["properties"]["name"] == ""   # input not mutated


def test_merge_replaces_osm_over_lm_outside_the_simplified_border():
    sweden = box(0, 0, 10, 10)   # LM building on an island the border polygon misses
    lm = _lm_fc(_f(box(12, 12, 13, 13), osm_id="lm1", building_type="detached", name="", height=0,
                   lm_purpose="Bostad;Småhus friliggande"))
    osm = {"features": [_f(box(12.1, 12.1, 12.9, 12.9), osm_id=1, building_type="house")]}
    fc, stats = bs.merge_with_osm(lm, osm, sweden)
    assert [f["properties"]["osm_id"] for f in fc["features"]] == ["lm1"]


def test_merge_lm_name_wins_and_osm_church_tags_samfund():
    lm = _lm_fc(
        _f(box(1, 1, 2, 2), osm_id="a", building_type="public", name="Församlingshem", height=0,
           lm_purpose=cfg.LM_SAMFUND),
        _f(box(3, 3, 4, 4), osm_id="b", building_type="public", name="", height=0,
           lm_purpose="Samhällsfunktion;Ospecificerad"),
    )
    osm = {"features": [_f(box(1, 1, 2, 2), osm_id=1, building_type="church", name="X kyrka"),
                        _f(box(3, 3, 4, 4), osm_id=2, building_type="church", name="Y")]}
    fc, stats = bs.merge_with_osm(lm, osm, None)
    a, b = (f["properties"] for f in fc["features"])
    assert a["building_type"] == "church" and a["name"] == "Församlingshem"
    assert b["building_type"] == "public"           # only Samfund takes the OSM church
    assert stats["churches_from_osm"] == 1


def test_merge_without_osm():
    lm = _lm_fc(_f(box(1, 1, 2, 2), osm_id="a", building_type="house", name="", height=0, lm_purpose=""))
    fc, stats = bs.merge_with_osm(lm, None, None)
    assert len(fc["features"]) == 1 and stats["osm_replaced"] == 0


# ---------------------------------------------------------------------------
# pipeline wiring
# ---------------------------------------------------------------------------

class _Job:
    def __init__(self):
        self.degradations = []
        self.logs = []
        self.options = {}

    def add_log(self, msg, level="info"):
        self.logs.append((level, msg))


def test_sweden_buildings_falls_back_to_osm_and_flags():
    job = _Job()
    osm = {"type": "FeatureCollection", "features": [_f(box(17.7, 59.7, 17.71, 59.71), osm_id=1,
                                                           building_type="yes")]}
    fc, label = map_generator._sweden_buildings(LantmaterietUnavailable("x"), osm, "OSM", job)
    assert fc["features"] == osm["features"]
    assert "unavailable" in label
    assert [d["key"] for d in job.degradations] == ["buildings_lm_unavailable"]


def test_sweden_buildings_not_flagged_when_buildings_are_off():
    job = _Job()
    job.options = {"features": {"buildings": False}}
    map_generator._sweden_buildings(None, None, "OSM", job)
    assert job.degradations == []


def test_sweden_buildings_uses_lm_and_keeps_osm_in_norway():
    job = _Job()
    lm = _lm_fc(_f(box(12.50, 59.20, 12.5002, 59.2001), osm_id="lm1", building_type="school",
                   name="", height=0, lm_purpose="Samhällsfunktion;Skola"))
    osm = {"features": [
        _f(box(12.50001, 59.20001, 12.50015, 59.20008), osm_id=1, building_type="yes"),
        _f(box(10.70, 59.90, 10.7002, 59.9001), osm_id=2, building_type="house"),   # Oslo
    ]}
    fc, label = map_generator._sweden_buildings(lm, osm, "OSM", job)
    assert [f["properties"]["osm_id"] for f in fc["features"]] == ["lm1", 2]
    assert label == "Lantmäteriet Byggnader + OSM outside Sweden"
    assert fc["lm_stats"]["by_type"] == {"school": 1}
    assert job.degradations == []


def test_real_fixture_through_the_extractor_gives_purpose_prefabs():
    """The fixture's buildings, through the feature extractor: outbuildings
    are sheds/garages/barns, the named church is the church, schools the
    school, and the generic ladder takes none of them."""
    rows = bs.read_gpkg_buildings(FIXTURE, FIXTURE_BBOX)
    feats, _ = bs._to_wgs84_features(rows, FIXTURE_BBOX)
    out = extract_building_features({"features": feats}, "SE", object_pack="sfp_objects")["buildings"]
    by_purpose = collections.defaultdict(collections.Counter)
    lm_purpose = {f["properties"]["osm_id"]: f["properties"]["lm_purpose"] for f in feats}
    for b in out:
        by_purpose[lm_purpose[b["osm_id"]]][b["prefab_category"]] += 1
    assert set(by_purpose["Komplementbyggnad;"]) == {"Building_Outbuilding"}
    assert set(by_purpose["Övrig byggnad;"]) == {"Building_Outbuilding"}
    assert set(by_purpose["Bostad;Flerfamiljshus"]) == {"Building_Apartments"}
    assert by_purpose["Samhällsfunktion;Samfund"]["Building_Church"] >= 1
    assert "Building_Generic" not in by_purpose["Bostad;Småhus friliggande"]
    _, ladders, large = cb.building_catalogue("sfp_objects")
    allowed = set(ladders["Building_Outbuilding"]) | set(large["Building_Outbuilding"])
    for b in out:
        if lm_purpose[b["osm_id"]] == "Komplementbyggnad;":
            assert b["enfusion_prefab"] in allowed


@pytest.mark.parametrize("label,cc_by", [
    ("Lantmäteriet Byggnader", True),
    ("Lantmäteriet Byggnader + OpenStreetMap (Overpass) outside Sweden", True),
    ("OpenStreetMap (Overpass) (Lantmäteriet Byggnader unavailable)", False),
])
def test_setup_guide_credits_byggnader_cc_by(label, cc_by):
    from services.setup_guide_generator import SetupGuideGenerator
    from tests.test_setup_guide_generator import TestDataSourcesAppendix

    meta = TestDataSourcesAppendix()._meta_with_sources(
        "Lantmäteriet STAC Höjd (1 m)", 1, None,
        {"roads": "OpenStreetMap (Overpass)", "buildings": label},
    )
    guide = SetupGuideGenerator("TestMap", meta)._appendix_data_sources()
    assert ("CC BY 4.0" in guide) is cc_by


@pytest.mark.parametrize("bbox,kept", [
    ({"west": 17.74, "south": 59.70, "east": 17.82, "north": 59.74}, False),   # Knivsta: all Sweden
    ({"west": 11.60, "south": 59.00, "east": 11.90, "north": 59.10}, True),    # SE/NO border
])
def test_failed_osm_building_query_is_withdrawn_only_on_an_all_swedish_map(bbox, kept):
    from services.degraded_run import mark
    job = _Job()
    mark(job, "buildings_unavailable")
    lm = _lm_fc(_f(box(17.78, 59.72, 17.7801, 59.7201), osm_id="a", building_type="house",
                   name="", height=0, lm_purpose=""))
    map_generator._sweden_buildings(lm, None, "OSM", job, bbox)
    assert ("buildings_unavailable" in [d["key"] for d in job.degradations]) is kept


# ---------------------------------------------------------------------------
# review round: size fallback, refusal, empty catalogue, purpose carried,
# outbuildings after houses in the overlap order
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("category,area,expected", [
    ("Building_Commercial", 100, "Building_Generic"),     # < 0.5 x 483
    ("Building_Commercial", 300, "Building_Commercial"),
    ("Building_Commercial", 900, "Building_Commercial"),
    ("Building_Commercial", 1000, "Building_Hall"),       # > 2 x 483: a hall (#564)
    ("Building_Industrial", 100, "Building_Generic"),     # < 0.5 x 255
    ("Building_Industrial", 300, "Building_Industrial"),
    ("Building_Industrial", 600, "Building_Generic"),     # > 2 x 255
    ("Building_Industrial", 0, "Building_Industrial"),    # size unknown
    ("Building_School", 50, "Building_School"),           # not this rule's (#388's)
])
def test_lm_size_fallback(category, area, expected):
    assert cb.lm_size_fallback(category, area) == expected


def _one(fc_props, side_m):
    d = side_m / 111320.0 / 0.5            # ~59.7 N: a degree of lon is ~0.5 of lat
    dl = side_m / 110540.0
    poly = Polygon([(17.78, 59.72), (17.78 + d, 59.72), (17.78 + d, 59.72 + dl), (17.78, 59.72 + dl)])
    fc = {"features": [{"type": "Feature", "geometry": mapping(poly), "properties": fc_props}]}
    return extract_building_features(fc, "SE")["buildings"][0]


def test_small_and_large_lm_business_leave_the_shop_but_a_large_osm_shop_stays():
    lm = {"osm_id": "a", "building_type": "commercial", "source": "lantmateriet",
          "lm_purpose": "Verksamhet;"}
    assert _one(lm, 6)["prefab_category"] == "Building_Generic"
    assert _one(lm, 20)["prefab_category"] == "Building_Commercial"
    big = _one(lm, 45)
    # #564: a large business is a closed hall by shape, never a barn or cowshed.
    assert big["prefab_category"] == "Building_Hall"
    assert big["enfusion_prefab"] in cb.BUILDING_HALL_STOCK
    osm = {"osm_id": 1, "building_type": "commercial"}
    # #388: a small OSM shop takes the ladder too; #564 (owner 2026-12-16): a
    # large OSM shop is a hall as well, a mid-sized one keeps the shop.
    assert _one(osm, 6)["prefab_category"] == "Building_Generic"
    assert _one(osm, 20)["prefab_category"] == "Building_Commercial"
    assert _one(osm, 45)["prefab_category"] == "Building_Hall"


def test_purpose_is_carried_into_the_building():
    b = _one({"osm_id": "a", "building_type": "school", "source": "lantmateriet",
              "lm_purpose": "Samhällsfunktion;Skola"}, 25)
    assert b["source"] == "lantmateriet" and b["lm_purpose"] == "Samhällsfunktion;Skola"
    assert _one({"osm_id": 1, "building_type": "yes"}, 10)["source"] == "osm"


def test_metadata_counts_per_purpose():
    from services.feature_extractor import _lm_building_summary
    placed = [{"source": "lantmateriet", "lm_purpose": "Komplementbyggnad;", "prefab_category": "Building_Outbuilding"}] * 3 + \
             [{"source": "lantmateriet", "lm_purpose": "Samhällsfunktion;Skola", "prefab_category": "Building_School"},
              {"source": "osm", "prefab_category": "Building_Generic"}]
    out = _lm_building_summary(placed, {"lm_buildings": 9, "osm_replaced": 4, "by_type": {"x": 1},
                                        "unknown_purposes": {"2099|Ny;": 1}})
    assert out["placed"] == 4
    assert out["placed_by_purpose"] == {"Komplementbyggnad;": 3, "Samhällsfunktion;Skola": 1}
    assert out["placed_by_category"] == {"Building_Outbuilding": 3, "Building_School": 1}
    assert out["unknown_purposes"] == {"2099|Ny;": 1} and "by_type" not in out
    assert _lm_building_summary([{"source": "osm"}], None) is None


def test_refused_product_gets_its_own_flag():
    from services.lantmateriet.byggnader_service import LantmaterietRefused
    job = _Job()
    _, label = map_generator._sweden_buildings(LantmaterietRefused("x"), None, "OSM", job)
    assert [d["key"] for d in job.degradations] == ["buildings_lm_refused"]
    assert "Geotorget" in job.degradations[0]["detail"]


def test_auth_refusal_raises_refused(cache_dir, monkeypatch):
    _with_credentials(monkeypatch)

    async def search(client, bbox):
        return [{"id": "0330", "href": "https://dl1.lantmateriet.se/x.zip", "size": 1, "updated": "x"}]

    async def download(client, item):
        raise bs._AuthRefused(403)

    monkeypatch.setattr(bs, "search_items", search)
    monkeypatch.setattr(bs, "_download", download)
    with pytest.raises(bs.LantmaterietRefused):
        asyncio.run(bs.fetch_lm_buildings(FIXTURE_WGS84))


def test_an_empty_catalogue_answer_is_a_failure(cache_dir, monkeypatch):
    _with_credentials(monkeypatch)

    async def search(client, bbox):
        return []

    monkeypatch.setattr(bs, "search_items", search)
    with pytest.raises(LantmaterietUnavailable) as exc:
        asyncio.run(bs.fetch_lm_buildings(FIXTURE_WGS84))
    assert not isinstance(exc.value, bs.LantmaterietRefused)


def test_two_downloads_of_one_municipality_do_not_share_temp_files(cache_dir, monkeypatch):
    seen = []
    real_install = bs._install

    def spy(zip_path, item):
        seen.append(zip_path.name)
        raise ValueError("stop")

    class _Resp:
        status_code = 200
        def raise_for_status(self): pass
        async def aiter_bytes(self, n): yield b"x"

    class _Stream:
        async def __aenter__(self): return _Resp()
        async def __aexit__(self, *a): return False

    class _Client:
        def stream(self, *a, **k): return _Stream()

    _with_credentials(monkeypatch)
    monkeypatch.setattr(bs, "_install", spy)
    item = {"id": "0330", "href": "h", "size": 1, "updated": "x"}
    for _ in range(2):
        with pytest.raises(ValueError):
            asyncio.run(bs._download(_Client(), item))
    assert len(set(seen)) == 2
    assert list(cache_dir.iterdir()) == []         # both temp files cleaned up
    assert real_install is not None


def test_outbuildings_yield_to_houses_in_the_overlap_order():
    from services.building_overlap import _precedence
    garage = {"building_type": "outbuilding", "footprint_area_m2": 80, "osm_id": "g"}
    house = {"building_type": "house", "footprint_area_m2": 70, "osm_id": "h"}
    untyped = {"building_type": "yes", "footprint_area_m2": 200, "osm_id": "y"}
    assert sorted([garage, untyped, house], key=_precedence) == [house, garage, untyped]
