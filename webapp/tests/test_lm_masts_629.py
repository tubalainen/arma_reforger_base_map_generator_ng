"""#629: Lantmäteriet's Topografi 50 masts join the OSM landmark points
(Sweden): the reader, the merge, the pipeline step, the layer and what the
user is told.

Presence first: every "none here" assertion has a populated control beside
it (#198)."""
from __future__ import annotations

import asyncio
import inspect
import sqlite3
import zipfile
from pathlib import Path

import pytest
from pyproj import Transformer
from shapely.geometry import Point

from config.landmarks import LANDMARK_TOWER_DEFAULT
from config.user_geodata import LM_MAST_SAME_AS_OSM_M, POINT_SOURCES
from tests.test_landmarks import BBOX, CELL, N, _fc, _generator, _point, transformer  # noqa: F401
from tests.test_stones import _gp_blob, _job

FILE = "byggnadsverk_sverige.gpkg"


def _make_gpkg(path: Path, rows, table="byggnadsanlaggningspunkt", hojd=True):
    """rows: (objekttypnr, hojd, shapely point), as Topografi 50 lays the
    table out (measured on the owner's download, 2026-12-19)."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, "
                "geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'POINT', 3006, 0, 0)",
                (table,))
    con.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, geom BLOB, "
                "objektidentitet TEXT, objekttypnr INTEGER, objekttyp TEXT"
                + (", hojd INTEGER" if hojd else "") + ", rotation REAL)")
    for i, (typ, h, g) in enumerate(rows, 1):
        name = {2019: "Mast", 2022: "Skorsten"}.get(typ, "?")
        if hojd:
            con.execute(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, 0.0)",
                        (i, _gp_blob(g), f"id-{i}", typ, name, h))
        else:
            con.execute(f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, 0.0)",
                        (i, _gp_blob(g), f"id-{i}", typ, name))
    con.commit()
    con.close()


@pytest.fixture
def geodata(tmp_path, monkeypatch):
    folder = tmp_path / "user_geodata"
    folder.mkdir()
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setenv("USER_GEODATA_DIR", str(folder))
    import config
    monkeypatch.setattr(config, "OUTPUT_DIR", out, raising=False)
    return folder


def _sweref(transformer, x, z):
    """A terrain-local point in SWEREF 99 TM."""
    lon, lat = transformer.local_to_wgs84(x, z)
    return Point(*Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True).transform(lon, lat))


def _rows(transformer):
    return [
        (2019, None, _sweref(transformer, 200, 300)),     # a mast, no height
        (2019, 0, _sweref(transformer, 400, 500)),        # a mast, height 0: unknown
        (2019, 42, _sweref(transformer, 600, 600)),       # the one mast with a height
        (2022, 60, _sweref(transformer, 700, 700)),       # a chimney: not a mast
        (2019, None, _sweref(transformer, 90_000, 300)),  # a mast far off the map
    ]


def _box(transformer):
    from services.user_geodata import sweref_box

    return sweref_box(transformer)


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


# --------------------------------------------------------------------------- the reader

class TestReader:
    def test_the_source_is_topografi_50s_mast_table(self):
        (spec,) = POINT_SOURCES["mast"]
        assert (spec.product, spec.table, spec.type_column, spec.type_value) == (
            "Topografi 50", "byggnadsanlaggningspunkt", "objekttypnr", 2019)
        assert spec.file_patterns == ("byggnadsverk_sverige.gpkg", "byggnadsverk_sverige.zip")
        assert spec.value_column == "hojd"

    def test_only_masts_on_the_map_with_their_heights(self, geodata, transformer):
        from services.user_geodata import load_points

        _make_gpkg(geodata / FILE, _rows(transformer))
        r = load_points("mast", ["SE"], _box(transformer))
        assert r.status == "ok" and r.product == "Topografi 50"
        assert len(r.points) == 3 and r.values == [None, 0.0, 42.0]
        assert r.total_in_source == 4                    # the far mast too, not the chimney

    def test_zip_is_read_and_the_cache_reused(self, geodata, tmp_path, transformer):
        from services.user_geodata import load_points

        g = tmp_path / FILE
        _make_gpkg(g, _rows(transformer))
        with zipfile.ZipFile(geodata / "byggnadsverk_sverige.zip", "w") as z:
            z.write(g, FILE)
        first = load_points("mast", ["SE"], _box(transformer))
        second = load_points("mast", ["SE"], _box(transformer))
        assert first.status == second.status == "ok" and len(second.points) == 3
        assert first.cache_built and not second.cache_built
        assert second.values == [None, 0.0, 42.0]

    def test_a_file_without_hojd_still_gives_its_masts(self, geodata, transformer):
        from services.user_geodata import load_points

        _make_gpkg(geodata / FILE, _rows(transformer), hojd=False)
        r = load_points("mast", ["SE"], _box(transformer))
        assert r.status == "ok" and len(r.points) == 3 and r.values == [None, None, None]

    def test_springs_still_read_beside_the_new_value_column(self, geodata):
        """The value column is new in the shared cache: a source without one
        reads as before."""
        from services.user_geodata import load_points
        from tests.test_rock_groups import BOX, SPRING, _make_points_gpkg
        from tests.test_rock_groups import _rows as spring_rows

        _make_points_gpkg(geodata / "naturvard_sverige.gpkg", spring_rows())
        r = load_points("spring", ["SE"], BOX)
        assert r.status == "ok" and r.points == [(SPRING.x, SPRING.y)] and r.values == [None]

    def test_never_raises(self, geodata, monkeypatch, transformer):
        from services.user_geodata import load_points

        box = _box(transformer)
        assert load_points("mast", ["NO"], box).status == "not_sweden"
        assert load_points("mast", ["SE"], box).status == "missing"         # empty folder
        _make_gpkg(geodata / FILE, _rows(transformer), table="byggnadspunkt")
        assert load_points("mast", ["SE"], box).status == "missing"         # no such table
        (geodata / FILE).write_bytes(b"this is not a geopackage" * 50)
        assert load_points("mast", ["SE"], box).status in ("missing", "unreadable")
        monkeypatch.delenv("USER_GEODATA_DIR")
        assert load_points("mast", ["SE"], box).status == "off"


# --------------------------------------------------------------------------- the merge

LON, LAT = 15.0, 59.0
M_PER_DEG_LAT = 110_540.0


def _osm(**props):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [LON, LAT]},
            "properties": {"osm_id": 5, "osm_type": "node", **props}}


def _north(metres):
    return (LON, LAT + metres / M_PER_DEG_LAT)


class TestMerge:
    def test_added_as_a_mast_with_no_invented_height(self):
        from services.landmarks import landmark_kind, tower_prefab
        from services.map_generator import merge_lm_masts

        merged, added = merge_lm_masts(None, [_north(0), _north(500), _north(900)],
                                       [None, 0.0, 42.0])
        assert added == 3 and merged["type"] == "FeatureCollection"
        a, b, c = (f["properties"] for f in merged["features"])
        for p in (a, b, c):
            assert p["man_made"] == "mast" and p["source"] == "lantmateriet"
            assert landmark_kind(p) == ("tower", "")
        assert "height" not in a and "height" not in b          # None and 0: unknown
        assert tower_prefab(a.get("height")) == LANDMARK_TOWER_DEFAULT == "TransmitterTower_01_small"
        assert c["height"] == "42" and tower_prefab(c["height"]) == "TransmitterTower_01"
        assert len({p["osm_id"] for p in (a, b, c)}) == 3

    def test_the_same_mast_as_osm_within_30_m_is_dropped(self):
        from services.map_generator import merge_lm_masts

        assert LM_MAST_SAME_AS_OSM_M == 30.0
        osm = _fc(_osm(man_made="mast"))
        merged, added = merge_lm_masts(osm, [_north(29.0), _north(31.0)])
        assert added == 1 and len(merged["features"]) == 2
        assert merged["features"][-1]["geometry"]["coordinates"] == list(_north(31.0))
        assert len(osm["features"]) == 1                         # the input is not changed

    def test_an_osm_communication_tower_is_a_mast_too(self):
        from services.map_generator import merge_lm_masts

        near = [_north(10.0)]
        assert merge_lm_masts(_fc(_osm(man_made="tower", tower_type="communication")), near)[1] == 0
        # Control: what OSM would not place as a mast does not hide Lantmäteriet's.
        assert merge_lm_masts(_fc(_osm(man_made="tower", tower_type="observation")), near)[1] == 1
        assert merge_lm_masts(_fc(_osm(natural="stone")), near)[1] == 1
        assert merge_lm_masts(_fc(_osm(highway="bus_stop")), near)[1] == 1


# --------------------------------------------------------------------------- the pipeline step

class TestStep:
    def test_masts_reach_the_landmark_points_and_the_layer(self, geodata, transformer):
        from services.map_generator import step_lm_masts

        _make_gpkg(geodata / FILE, _rows(transformer))
        osm = _fc(_point(transformer, 820, 200, osm_id=7, highway="bus_stop"))
        job = _job()
        landmarks, meta = _run(step_lm_masts(osm, ["SE"], transformer, job))
        assert meta["status"] == "ok" and meta["points"] == 3 and meta["added"] == 3
        masts = [f for f in landmarks["features"] if f["properties"].get("man_made") == "mast"]
        assert len(masts) == 3 and len(landmarks["features"]) == 4
        assert any("Masts (Lantmäteriet Topografi 50): 3 on this map" in e["message"]
                   for e in job.logs)

        gen = _generator(transformer, landmarks)
        text = gen._generate_landmarks_layer()
        assert gen.landmark_counts.get("TransmitterTower_01_small") == 2
        assert gen.landmark_counts.get("TransmitterTower_01") == 1      # the 42 m one
        assert "Lantmäteriet Topografi 50" in text
        # Where Topografi 50 has them: (200, 300), (400, 500), (600, 600).
        import re
        placed = sorted((round(float(x)), round(float(z))) for x, z in re.findall(
            r"TransmitterTower_01[^\n]*\n(?:[^\n]*\n)*?\s*coords (\S+) \S+ (\S+)", text))
        assert placed == [(200, 300), (400, 500), (600, 600)]

    def test_deduped_against_osm_in_the_step(self, geodata, transformer):
        from services.map_generator import step_lm_masts

        _make_gpkg(geodata / FILE, _rows(transformer))
        osm = _fc(_point(transformer, 210, 300, osm_id=7, man_made="mast"))   # 10 m off
        landmarks, meta = _run(step_lm_masts(osm, ["SE"], transformer, _job()))
        assert meta["points"] == 3 and meta["added"] == 2
        assert len(landmarks["features"]) == 3

    def test_a_missing_file_is_a_clean_run(self, geodata, transformer, monkeypatch):
        from services.map_generator import step_lm_masts

        osm = _fc(_point(transformer, 210, 300, osm_id=7, man_made="mast"))
        job = _job()
        landmarks, meta = _run(step_lm_masts(osm, ["SE"], transformer, job))
        assert landmarks is osm and meta["status"] == "missing" and meta["used"] is False
        assert "added" not in meta
        assert job.degradations == [] and all(e["level"] != "error" for e in job.logs)
        # No folder at all, and no landmark points either.
        monkeypatch.delenv("USER_GEODATA_DIR")
        job = _job()
        landmarks, meta = _run(step_lm_masts(None, ["SE"], transformer, job))
        assert landmarks is None and meta["status"] == "off"
        assert job.degradations == []

    def test_an_unreadable_file_is_a_degraded_run_not_an_error(self, geodata, transformer):
        from services.map_generator import step_lm_masts

        (geodata / "byggnadsverk_sverige.zip").write_bytes(b"this is not a zip" * 100)
        osm = _fc(_point(transformer, 210, 300, osm_id=7, man_made="mast"))
        job = _job()
        landmarks, meta = _run(step_lm_masts(osm, ["SE"], transformer, job))
        assert landmarks is osm and meta["status"] == "unreadable" and meta["used"] is False
        assert [d["key"] for d in job.degradations] == ["lm_masts_unreadable"]
        assert any(e["level"] == "warning" and "Masts (Lantmäteriet)" in e["message"]
                   for e in job.logs)
        assert all(e["level"] != "error" for e in job.logs)

    def test_outside_sweden_the_file_is_not_opened(self, geodata, transformer):
        from services.map_generator import step_lm_masts

        _make_gpkg(geodata / FILE, _rows(transformer))
        job = _job()
        landmarks, meta = _run(step_lm_masts(None, ["NO"], transformer, job))
        assert landmarks is None and meta is None and job.logs == []
        # Control: the same file gives masts to a Swedish map.
        assert _run(step_lm_masts(None, ["SE"], transformer, _job()))[1]["added"] == 3

    def test_the_pipeline_calls_the_step_and_not_behind_rock_groups(self):
        """Guard: the masts are merged in the pipeline, passed on to the
        project generator and recorded; and unlike the springs they do not
        depend on the rock-groups switch."""
        from services import map_generator

        src = inspect.getsource(map_generator._run_pipeline)
        call = src.index("landmark_features, lm_masts_meta = await step_lm_masts(")
        assert call < src.index("landmark_features=landmark_features,")
        assert 'metadata["landmarks"]["lantmateriet_masts"] = lm_masts_meta' in src
        line = src[src.rindex("\n", 0, call) + 1:call]
        springs = src.index("if rock_groups_requested(job.options):\n            from services.user_geodata import load_points")
        springs_indent = len(src[src.rindex("\n", 0, springs) + 1:springs])
        assert len(line) == springs_indent          # beside the springs' if, not inside it


# --------------------------------------------------------------------------- what the user is told

class TestGuide:
    def _guide(self, tmp_path, landmarks):
        from services.setup_guide_generator import SetupGuideGenerator

        metadata = {
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
            "degraded_run": [],
            "roads": {"total_segments": 3, "by_surface": {"concrete": 3}},
            "landmarks": landmarks,
        }
        return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")

    def test_no_masts_are_described_when_none_is_placed(self, tmp_path):
        """The owner's map: bus stops and tanks only."""
        text = self._guide(tmp_path, {
            "aeroways": {}, "placed": {"SignBusStop_01": 14, "FuelTank_03_grey": 2},
            "left_out": {},
            "lantmateriet_masts": {"status": "missing", "used": False},
        })
        assert "14 `SignBusStop_01`" in text
        assert "masts and communication towers" not in text and "boulders" not in text
        assert "No mast or communication tower was placed" in text
        assert "byggnadsverk_sverige.zip" in text
        # Control: with masts and boulders placed, both are described.
        text = self._guide(tmp_path, {
            "aeroways": {}, "placed": {"TransmitterTower_01_small": 3, "Granite_Boulder_02": 1},
            "left_out": {},
            "lantmateriet_masts": {"status": "ok", "used": True, "product": "Topografi 50",
                                   "points": 3, "added": 3},
        })
        assert "masts and communication towers" in text and "boulders" in text
        assert "No mast or communication tower was placed" not in text
        assert "**3** mast(s) came from Lantmäteriet's Topografi 50" in text

    def test_an_unreadable_file_is_not_asked_for_again(self, tmp_path):
        text = self._guide(tmp_path, {
            "aeroways": {}, "placed": {"SignBusStop_01": 1}, "left_out": {},
            "lantmateriet_masts": {"status": "unreadable", "used": False}})
        assert "could not be read: download it again" in text
        assert "put `byggnadsverk_sverige.zip`" not in text

    def test_outside_sweden_lantmateriet_is_not_named(self, tmp_path):
        text = self._guide(tmp_path, {
            "aeroways": {}, "placed": {"SignBusStop_01": 1}, "left_out": {}})
        assert "No mast or communication tower was placed" in text
        assert "Lantmäteriet" not in text.split("Step 5.1e")[1].split("###")[0]
