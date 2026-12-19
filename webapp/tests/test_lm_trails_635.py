"""#635: paths and tractor roads from Lantmäteriet Topografi 50.

The rules (config.lm_trails): a line is used only where no OSM way runs
within 15 m; a line OSM follows part of the way is cut there and the rest is
joined to the OSM way; every kept type is a ``highway=path`` (a dirt trail,
no ditch, a ford at a stream, no bridge deck); cycleways and winter trails
are left out; no file is a clean run, an unreadable file a degraded one.
"""

import asyncio
import sqlite3
import zipfile
from pathlib import Path

import pytest
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString

from config import lm_trails as cfg
from config.bridges import BRIDGE_NO_DECK_CLASSES
from config.roads import ROAD_DITCH_PROP, ROAD_MERGE_KEY_PROPS
from services import lm_trails as lt
from services.road_processor import (
    classify_road_features, export_roads_geojson, feature_built_width_m, process_roads,
)
from services.road_topology import stitch_ways
from services.stream_crossings import FORD_HIGHWAYS
from tests.test_stones import _gp_blob

# A map corner in SWEREF 99 TM, and its 2 x 2 km box.
O = (650_000.0, 6_600_000.0)
_TO_WGS = Transformer.from_crs("EPSG:3006", "EPSG:4326", always_xy=True)
_TO_TM = Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True)


def _lonlat(x, y):
    lon, lat = _TO_WGS.transform(O[0] + x, O[1] + y)
    return [lon, lat]


def _bbox(size=2000.0):
    w, s = _lonlat(0, 0)
    e, n = _lonlat(size, size)
    return {"west": w, "south": s, "east": e, "north": n}


def _tm(*pts):
    return LineString([(O[0] + x, O[1] + y) for x, y in pts])


def _osm_way(osm_id, pts, highway="track", **props):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [_lonlat(x, y) for x, y in pts]},
        "properties": {"osm_id": osm_id, "highway": highway, "surface": "", "width": "",
                       "name": "", "bridge": "no", "tunnel": "no", "lanes": "", **props},
    }


def _roads(*ways):
    return {"type": "FeatureCollection", "features": list(ways)}


def _line(fid, typ, line, execution="Normal"):
    return lt.TrailLine(fid, typ, execution, line)


def _make_gpkg(path: Path, rows, srs=3006, table=cfg.LM_TRAILS_TABLE):
    """rows: (fid, objekttypnr, vagutforande, shapely line)."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, "
                "geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'MULTILINESTRING', ?, 0, 0)",
                (table, srs))
    con.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, objekttypnr INTEGER, "
                "objekttyp TEXT, vagutforande TEXT, geom BLOB)")
    con.executemany(f"INSERT INTO {table} VALUES (?, ?, '', ?, ?)",
                    [(f, t, e, _gp_blob(g)) for f, t, e, g in rows])
    con.commit()
    con.close()


def _file_rows():
    return [
        (1, 1628, "Normal", MultiLineString([_tm((100, 100), (900, 100))])),      # tractor road
        (2, 1624, "Bro", MultiLineString([_tm((100, 300), (400, 300))])),         # footpath, bridge
        (3, 1623, "Normal", MultiLineString([_tm((100, 500), (900, 500))])),      # cycleway: left out
        (4, 1848, "Normal", MultiLineString([_tm((100, 700), (900, 700))])),      # winter trail: left out
        (5, 1628, "Normal", MultiLineString([_tm((90_000, 100), (90_500, 100))])),  # off the map
        (6, 1846, "Underfart", MultiLineString([_tm((100, 900), (400, 900))])),   # hiking trail, underpass
    ]


@pytest.fixture
def geodata(tmp_path, monkeypatch):
    import config

    folder = tmp_path / "geodata"
    folder.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("USER_GEODATA_DIR", str(folder))
    monkeypatch.setattr(config, "OUTPUT_DIR", out, raising=False)
    return folder


class _Job:
    def __init__(self):
        self.logs = []
        self.degradations = []
        self.feature_sources = {}
        self.job_id = "test"

    def add_log(self, text, level="info"):
        self.logs.append((level, text))


# --------------------------------------------------------------------------- reader

class TestReader:
    def test_reads_only_the_trail_types_on_the_map(self, geodata):
        _make_gpkg(geodata / cfg.LM_TRAILS_GPKG_NAME, _file_rows())
        result = lt.load_trails(["SE"], _bbox())
        assert result.status == "ok"
        assert sorted(line.fid for line in result.lines) == [1, 2, 6]
        # The cache holds the kept types only: not the cycleway, not the
        # winter trail; the line off the map is in it but not on the map.
        assert result.total_in_source == 4
        assert {line.typ for line in result.lines} <= set(cfg.LM_TRAIL_TYPES)
        assert result.cache_built is True

    def test_left_out_types_are_not_trail_types(self):
        assert not set(cfg.LM_TRAIL_TYPES) & set(cfg.LM_TRAIL_TYPES_LEFT_OUT)
        assert 1623 in cfg.LM_TRAIL_TYPES_LEFT_OUT       # cycleways are #637
        assert 1628 in cfg.LM_TRAIL_TYPES                # tractor roads are the gain

    def test_second_read_uses_the_cache(self, geodata):
        _make_gpkg(geodata / cfg.LM_TRAILS_GPKG_NAME, _file_rows())
        assert lt.load_trails(["SE"], _bbox()).cache_built is True
        again = lt.load_trails(["SE"], _bbox())
        assert again.cache_built is False
        assert len(again.lines) == 3

    def test_reads_the_zip_it_is_downloaded_as(self, geodata, tmp_path):
        gpkg = tmp_path / cfg.LM_TRAILS_GPKG_NAME
        _make_gpkg(gpkg, _file_rows())
        with zipfile.ZipFile(geodata / cfg.LM_TRAILS_ZIP_NAME, "w") as z:
            z.write(gpkg, cfg.LM_TRAILS_GPKG_NAME)
        result = lt.load_trails(["SE"], _bbox())
        assert result.status == "ok"
        assert len(result.lines) == 3
        # Nothing is left behind in the cache folder but the cache.
        assert [p.name for p in lt._cache_path().parent.iterdir()] == [cfg.LM_TRAILS_CACHE_NAME]

    def test_not_sweden_does_not_look(self, geodata):
        _make_gpkg(geodata / cfg.LM_TRAILS_GPKG_NAME, _file_rows())
        result = lt.load_trails(["NO"], _bbox())
        assert result.status == "not_sweden"
        assert not lt._cache_path().exists()

    def test_no_folder_is_off(self, monkeypatch):
        monkeypatch.delenv("USER_GEODATA_DIR", raising=False)
        assert lt.load_trails(["SE"], _bbox()).status == "off"

    def test_empty_folder_is_off_and_other_files_are_missing(self, geodata):
        assert lt.load_trails(["SE"], _bbox()).status == "off"
        (geodata / "mark_sverige.gpkg").write_bytes(b"x")
        assert lt.load_trails(["SE"], _bbox()).status == "missing"

    def test_a_file_without_the_table_is_invalid(self, geodata):
        _make_gpkg(geodata / cfg.LM_TRAILS_GPKG_NAME, _file_rows(), table="vaglinje")
        assert lt.load_trails(["SE"], _bbox()).status == "invalid"

    def test_a_damaged_file_is_unreadable(self, geodata):
        path = geodata / cfg.LM_TRAILS_GPKG_NAME
        _make_gpkg(path, _file_rows())
        con = sqlite3.connect(path)
        con.execute(f"UPDATE {cfg.LM_TRAILS_TABLE} SET geom = x'00112233' WHERE fid = 1")
        con.commit()
        con.close()
        result = lt.load_trails(["SE"], _bbox())
        assert result.status == "unreadable"
        assert result.lines == []


# --------------------------------------------------------------------------- the 15 m rule

class TestOnlyWhereOsmHasNone:
    def test_a_line_osm_follows_is_dropped(self):
        # The same track drawn 8 m to the side.
        roads = _roads(_osm_way(1, [(0, 108), (1000, 108)]))
        feats, stats = lt.trail_road_features(
            [_line(1, 1628, _tm((100, 100), (900, 100)))], roads, _bbox())
        assert feats == []
        assert stats["by_type"]["traktorvag"]["in_file_m"] == pytest.approx(800.0, abs=0.5)
        assert stats["by_type"]["traktorvag"]["added_m"] == 0.0

    def test_a_line_far_from_osm_is_kept_whole(self):
        roads = _roads(_osm_way(1, [(0, 500), (1000, 500)]))
        feats, stats = lt.trail_road_features(
            [_line(1, 1628, _tm((100, 100), (900, 100)))], roads, _bbox())
        assert len(feats) == 1
        assert stats["length_m"] == pytest.approx(800.0, abs=0.5)
        assert stats["joined_ends"] == 0
        assert len(feats[0]["geometry"]["coordinates"]) == 2

    def test_just_outside_the_distance_is_kept_and_just_inside_dropped(self):
        line = [_line(1, 1628, _tm((100, 100), (900, 100)))]
        outside = _roads(_osm_way(1, [(0, 100 + cfg.LM_TRAILS_NEAR_OSM_M + 2), (1000, 100 + cfg.LM_TRAILS_NEAR_OSM_M + 2)]))
        inside = _roads(_osm_way(1, [(0, 100 + cfg.LM_TRAILS_NEAR_OSM_M - 2), (1000, 100 + cfg.LM_TRAILS_NEAR_OSM_M - 2)]))
        assert len(lt.trail_road_features(line, outside, _bbox())[0]) == 1
        assert lt.trail_road_features(line, inside, _bbox())[0] == []

    def test_a_line_osm_follows_part_of_the_way_is_cut_and_joined(self):
        # OSM has the first 400 m (5 m to the side), then turns away north.
        roads = _roads(_osm_way(1, [(100, 105), (500, 105), (500, 900)]))
        feats, stats = lt.trail_road_features(
            [_line(1, 1628, _tm((100, 100), (900, 100)))], roads, _bbox())
        assert len(feats) == 1
        # What is added is the part beyond the OSM way's reach, not the whole line.
        assert 380.0 < stats["length_m"] < 390.0
        assert stats["joined_ends"] == 1
        # The cut end is carried on to the OSM way itself: no gap of 15 m.
        to_tm = Transformer.from_crs("EPSG:4326", "EPSG:3006", always_xy=True)
        piece = LineString([to_tm.transform(*c) for c in feats[0]["geometry"]["coordinates"]])
        way = _tm((100, 105), (500, 105), (500, 900))
        ends = [piece.interpolate(0), piece.interpolate(1, normalized=True)]
        assert min(way.distance(e) for e in ends) < 0.05
        # The far end is the line's own end, 400 m from any OSM way: left free.
        assert max(way.distance(e) for e in ends) > 300.0

    def test_a_short_piece_between_two_osm_ways_is_dropped(self):
        # Two OSM ways cover the line except about 20 m in the middle.
        roads = _roads(
            _osm_way(1, [(100, 104), (475, 104)]),
            _osm_way(2, [(525, 104), (900, 104)]),
        )
        feats, _ = lt.trail_road_features(
            [_line(1, 1628, _tm((100, 100), (900, 100)))], roads, _bbox())
        assert feats == []
        assert cfg.LM_TRAILS_MIN_PIECE_M >= 30.0

    def test_any_osm_class_counts_as_having_the_way(self):
        line = [_line(1, 1624, _tm((100, 100), (900, 100)))]
        for highway in ("path", "cycleway", "residential", "service"):
            roads = _roads(_osm_way(1, [(0, 104), (1000, 104)], highway=highway))
            assert lt.trail_road_features(line, roads, _bbox())[0] == [], highway

    def test_without_osm_roads_every_line_is_kept(self):
        feats, _ = lt.trail_road_features(
            [_line(1, 1628, _tm((100, 100), (900, 100)))], _roads(), _bbox())
        assert len(feats) == 1

    def test_a_line_is_cut_to_the_map(self):
        feats, stats = lt.trail_road_features(
            [_line(1, 1628, _tm((-500, 100), (900, 100)))], _roads(), _bbox())
        # The map's box is not square to the SWEREF grid: a few metres' slack.
        assert stats["length_m"] == pytest.approx(900.0, abs=6.0)


# --------------------------------------------------------------------------- what a kept line is

class TestFeatureShape:
    def _feats(self):
        lines = [
            _line(7, 1628, _tm((100, 100), (900, 100))),
            _line(8, 1624, _tm((100, 300), (400, 300)), "Bro"),
            _line(9, 1846, _tm((100, 900), (400, 900)), "Underfart"),
            _line(10, 1848, _tm((100, 700), (900, 700))),          # not a trail type
        ]
        return lt.trail_road_features(lines, _roads(), _bbox())[0]

    def test_every_kept_type_is_a_path_with_its_source(self):
        feats = self._feats()
        assert len(feats) == 3
        for f in feats:
            p = f["properties"]
            assert p["highway"] == "path"
            assert p["surface"] == "dirt"
            assert p["source"] == cfg.LM_TRAILS_SOURCE
            assert p["tracktype"] == ""           # not a #465 track
        assert [f["properties"]["lm_type"] for f in feats] == ["traktorvag", "gangstig", "vandringsled"]

    def test_ids_are_negative_and_unique(self):
        roads = _roads(_osm_way(1, [(450, 0), (450, 200)]))      # cuts line 7 in two
        feats, _ = lt.trail_road_features(
            [_line(7, 1628, _tm((100, 100), (900, 100))),
             _line(8, 1624, _tm((100, 300), (400, 300)))], roads, _bbox())
        ids = [f["properties"]["osm_id"] for f in feats]
        assert len(ids) == 3
        assert len(set(ids)) == 3
        assert all(i < 0 for i in ids)

    def test_bridge_and_underpass(self):
        by_type = {f["properties"]["lm_type"]: f["properties"] for f in self._feats()}
        assert (by_type["gangstig"]["bridge"], by_type["gangstig"]["tunnel"]) == ("yes", "no")
        assert (by_type["vandringsled"]["bridge"], by_type["vandringsled"]["tunnel"]) == ("no", "yes")
        assert (by_type["traktorvag"]["bridge"], by_type["traktorvag"]["tunnel"]) == ("no", "no")


# --------------------------------------------------------------------------- downstream rules

class TestBuiltAsATrail:
    def _classified(self):
        feats, _ = lt.trail_road_features(
            [_line(7, 1628, _tm((100, 100), (900, 100)))], _roads(), _bbox())
        return classify_road_features(_roads(*feats), None, "SE")["features"][0]

    def test_a_tractor_road_is_a_narrowed_forest_road_without_a_ditch(self):
        # #637 (owner, 2026-12-19): RG_Road_Forest_01 at 3 m, where #635
        # first built the 1.75 m dirt trail. Still a path: no ditch.
        f = self._classified()
        # Guard the guard: an OSM track on the same map does get the ditch stamp.
        track = classify_road_features(
            _roads(_osm_way(1, [(100, 100), (900, 100)])), None, "SE")["features"][0]
        assert track["properties"][ROAD_DITCH_PROP] is True
        assert f["properties"][ROAD_DITCH_PROP] is False
        assert feature_built_width_m(f) == 3.0
        road = process_roads(_roads(f), "SE")["roads"][0]
        assert road["enfusion_prefab"] == "RG_Road_Forest_01"
        assert road["surface"] == "gravel"
        assert road["highway_type"] == "path"

    def test_a_footpath_stays_the_dirt_trail(self):
        from config.roads import ROAD_NATURAL_PATH_WIDTH_M

        feats, _ = lt.trail_road_features(
            [_line(7, 1624, _tm((100, 100), (900, 100)))], _roads(), _bbox())
        f = classify_road_features(_roads(*feats), None, "SE")["features"][0]
        road = process_roads(_roads(f), "SE")["roads"][0]
        assert road["enfusion_prefab"] == "RG_TrailDirt_01"
        assert road["surface"] == "dirt"
        assert road["built_width_m"] == ROAD_NATURAL_PATH_WIDTH_M

    def test_it_fords_streams_and_gets_no_deck(self):
        highway = self._classified()["properties"]["highway"]
        assert highway in FORD_HIGHWAYS            # #628: water runs through, no pipe
        assert highway in BRIDGE_NO_DECK_CLASSES   # #601: no deck for a path bridge

    def test_the_source_reaches_the_reference_export_only_for_lm_ways(self):
        feats, _ = lt.trail_road_features(
            [_line(7, 1628, _tm((100, 100), (900, 100)))], _roads(), _bbox())
        osm = _osm_way(1, [(100, 600), (900, 600)], highway="path")
        exported = export_roads_geojson(process_roads(_roads(osm, *feats), "SE"))["features"]
        by_id = {f["properties"]["osm_id"]: f["properties"] for f in exported}
        assert by_id[feats[0]["properties"]["osm_id"]]["source"] == cfg.LM_TRAILS_SOURCE
        assert "source" not in by_id[1]

    def test_an_lm_piece_is_not_welded_into_an_osm_path(self):
        assert "source" in ROAD_MERGE_KEY_PROPS
        # An OSM path that ends exactly where the Lantmäteriet piece starts.
        feats, _ = lt.trail_road_features(
            [_line(7, 1624, _tm((500, 100), (900, 100)))], _roads(), _bbox())
        lm = classify_road_features(_roads(*feats), None, "SE")["features"][0]
        # Untagged, like the Lantmäteriet footpath: both are natural paths
        # of one width (#637), so only the source keeps them apart.
        osm = _osm_way(1, [(100, 100), (500, 100)], highway="path", surface="")
        osm["geometry"]["coordinates"][-1] = list(lm["geometry"]["coordinates"][0])
        osm = classify_road_features(_roads(osm), None, "SE")["features"][0]
        assert len(stitch_ways([osm, lm])) == 2
        # Guard the guard: two OSM paths meeting the same way are one road.
        twin = {**lm, "properties": {
            **lm["properties"], "source": "", "surface": "", "osm_id": 2}}
        assert len(stitch_ways([osm, twin])) == 1


# --------------------------------------------------------------------------- the pipeline step

class TestPipelineStep:
    def _run(self, osm_data, countries=("SE",), tmp=None):
        from services.map_generator import step_merge_lm_trails

        job = _Job()
        block = asyncio.run(step_merge_lm_trails(osm_data, _bbox(), list(countries), tmp, job))
        return job, block

    def test_adds_the_new_trails_and_writes_the_reference_file(self, geodata, tmp_path):
        _make_gpkg(geodata / cfg.LM_TRAILS_GPKG_NAME, _file_rows())
        osm_data = {"roads": _roads(_osm_way(1, [(0, 104), (1000, 104)]))}   # has fid 1
        job, block = self._run(osm_data, tmp=tmp_path)
        added = [f for f in osm_data["roads"]["features"] if f["properties"].get("source")]
        assert {f["properties"]["lm_type"] for f in added} == {"gangstig", "vandringsled"}
        assert len(osm_data["roads"]["features"]) == 1 + len(added)
        assert block["used"] is True and block["pieces"] == 2
        assert "_features" not in block
        assert (tmp_path / "lantmateriet_trails.geojson").is_file()
        assert "trails_national" in job.feature_sources
        assert job.degradations == []

    def test_missing_file_is_a_clean_run(self, geodata, tmp_path):
        roads = _roads(_osm_way(1, [(0, 104), (1000, 104)]))
        osm_data = {"roads": roads}
        job, block = self._run(osm_data, tmp=tmp_path)
        assert osm_data["roads"] is roads
        assert len(roads["features"]) == 1
        assert block == {"status": "off", "used": False}
        assert job.degradations == []
        assert all(level == "info" for level, _ in job.logs)
        assert not (tmp_path / "lantmateriet_trails.geojson").exists()

    def test_unreadable_file_is_a_degraded_run_without_trails(self, geodata, tmp_path):
        (geodata / cfg.LM_TRAILS_GPKG_NAME).write_bytes(b"SQLite format 3\x00" + b"\x00" * 200)
        osm_data = {"roads": _roads(_osm_way(1, [(0, 104), (1000, 104)]))}
        job, block = self._run(osm_data, tmp=tmp_path)
        assert len(osm_data["roads"]["features"]) == 1
        assert block["used"] is False
        assert block["status"] in ("unreadable", "invalid")
        if block["status"] == "unreadable":
            assert [d["key"] for d in job.degradations] == ["lm_trails_unreadable"]

    def test_a_damaged_geometry_marks_the_run_degraded(self, geodata, tmp_path):
        path = geodata / cfg.LM_TRAILS_GPKG_NAME
        _make_gpkg(path, _file_rows())
        con = sqlite3.connect(path)
        con.execute(f"UPDATE {cfg.LM_TRAILS_TABLE} SET geom = x'00112233' WHERE fid = 2")
        con.commit()
        con.close()
        osm_data = {"roads": _roads()}
        job, block = self._run(osm_data, tmp=tmp_path)
        assert block["status"] == "unreadable"
        assert [d["key"] for d in job.degradations] == ["lm_trails_unreadable"]
        assert osm_data["roads"]["features"] == []

    def test_outside_sweden_nothing_is_said(self, geodata, tmp_path):
        _make_gpkg(geodata / cfg.LM_TRAILS_GPKG_NAME, _file_rows())
        osm_data = {"roads": _roads()}
        job, block = self._run(osm_data, countries=("NO",), tmp=tmp_path)
        assert block is None
        assert job.logs == []
        assert osm_data["roads"]["features"] == []


# --------------------------------------------------------------------------- houses, water, big roads

def _poly(x0, y0, x1, y1, **props):
    ring = [_lonlat(x0, y0), _lonlat(x1, y0), _lonlat(x1, y1), _lonlat(x0, y1), _lonlat(x0, y0)]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


class TestHousesWaterAndBigRoads:
    FAR = _roads(_osm_way(1, [(0, 900), (1000, 900)]))

    def _line(self, execution="Normal"):
        return [_line(1, 1628, _tm((100, 100), (900, 100)), execution)]

    def _spans(self, feats):
        out = []
        for f in feats:
            xs = [_TO_TM.transform(*c)[0] - O[0] for c in f["geometry"]["coordinates"]]
            out.append((min(xs), max(xs)))
        return sorted(out)

    def test_a_line_through_a_house_is_cut_clear_of_it(self):
        house = _fc(_poly(495, 95, 505, 105))
        whole, _ = lt.trail_road_features(self._line(), self.FAR, _bbox())
        assert len(whole) == 1                                   # the control
        feats, stats = lt.trail_road_features(self._line(), self.FAR, _bbox(), buildings=house)
        spans = self._spans(feats)
        assert len(spans) == 2
        clear = cfg.LM_TRAILS_BUILDING_CLEAR_M
        assert spans[0][1] == pytest.approx(495 - clear, abs=0.3)
        assert spans[1][0] == pytest.approx(505 + clear, abs=0.3)
        assert stats["length_m"] == pytest.approx(800 - 10 - 2 * clear, abs=1.0)

    def test_a_short_end_left_beyond_a_house_is_dropped(self):
        house = _fc(_poly(875, 95, 885, 105))                    # 15 m of line beyond it
        feats, _ = lt.trail_road_features(self._line(), self.FAR, _bbox(), buildings=house)
        assert len(feats) == 1
        assert self._spans(feats)[0][1] < 875

    def test_a_line_is_cut_at_a_lake_but_not_at_a_stream(self):
        lake = _fc(_poly(400, 0, 600, 200, water_type="lake"))
        feats, _ = lt.trail_road_features(self._line(), self.FAR, _bbox(), water=lake)
        assert [(round(a), round(b)) for a, b in self._spans(feats)] == [(100, 400), (600, 900)]
        stream = _fc({"type": "Feature", "properties": {"water_type": "stream"},
                      "geometry": {"type": "LineString",
                                   "coordinates": [_lonlat(500, 0), _lonlat(500, 200)]}})
        feats, _ = lt.trail_road_features(self._line(), self.FAR, _bbox(), water=stream)
        assert len(feats) == 1                                   # a path fords it (#628)

    def test_a_bridge_in_the_file_is_not_cut_at_water(self):
        lake = _fc(_poly(400, 0, 600, 200, water_type="river"))
        feats, _ = lt.trail_road_features(self._line("Bro"), self.FAR, _bbox(), water=lake)
        assert len(feats) == 1
        assert feats[0]["properties"]["bridge"] == "yes"

    @pytest.mark.parametrize("highway,props,joined", [
        ("track", {}, 1),                                        # the control
        ("motorway", {}, 0),
        ("trunk", {}, 0),
        ("tertiary", {"bridge": "yes"}, 0),
        ("tertiary", {"tunnel": "yes"}, 0),
    ])
    def test_a_cut_end_joins_a_road_but_not_a_motorway_bridge_or_tunnel(self, highway, props, joined):
        roads = _roads(_osm_way(1, [(100, 105), (500, 105), (500, 900)], highway=highway, **props))
        feats, stats = lt.trail_road_features(self._line(), roads, _bbox())
        assert len(feats) == 1
        assert stats["joined_ends"] == joined

    def test_the_pipeline_hands_over_buildings_and_water(self):
        result = lt.TrailResult(status="ok", looked_at="x", lines=self._line(), total_in_source=1)
        osm = {"roads": self.FAR, "buildings": _fc(_poly(495, 95, 505, 105)),
               "water": _fc(_poly(700, 0, 750, 200))}
        block = lt.merge_trails(osm, result, _bbox())
        assert block["pieces"] == 3


# --------------------------------------------------------------------------- the package

def test_the_added_lines_ship_in_reference(tmp_path):
    from services.export_service import organize_export_structure

    (tmp_path / "lantmateriet_trails.geojson").write_text("{}")
    (tmp_path / "national_power.geojson").write_text("{}")      # the control
    organize_export_structure(tmp_path, "T635")
    assert (tmp_path / "Reference" / "national_power.geojson").is_file()
    assert (tmp_path / "Reference" / "lantmateriet_trails.geojson").is_file()
    assert not (tmp_path / "lantmateriet_trails.geojson").exists()
