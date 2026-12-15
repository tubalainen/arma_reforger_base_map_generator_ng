"""Rock groups and springs (forest decoration plan, phase 3): the
Lantmäteriet point reader (services/user_geodata.py), the groups
(services/stones.py, config/stones.py), springs as landmarks and the
generator wiring.

Presence first: every "none here" assertion has a populated control beside
it (#198)."""
from __future__ import annotations

import math
import re
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point

from config.stones import (
    ROCK_GROUP_MEMBERS_MAX, ROCK_GROUP_MEMBERS_MIN, ROCK_GROUP_RADIUS_MAX_M,
    ROCK_GROUP_RADIUS_MIN_M, STONE_CLASS_CODES, STONE_MIN_SPACING_M, STONE_PREFABS,
)
from services import stones as st
from tests.test_stones import _gp_blob, _raster

GROUP = STONE_CLASS_CODES["group"]
BOULDERS = {"Granite_Boulder_01", "Granite_Boulder_02"}


# --------------------------------------------------------------------------- point reader

def _make_points_gpkg(path: Path, rows, srs=3006, table="naturvardspunkt"):
    """rows: (fid, objekttypnr, subtype, shapely point)."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, "
                "geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'POINT', ?, 0, 0)",
                (table, srs))
    con.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, objekttypnr INTEGER, "
                "ovrigt_naturobjektstyp TEXT, geom BLOB)")
    con.executemany(f"INSERT INTO {table} VALUES (?, ?, ?, ?)",
                    [(f, t, s, _gp_blob(g)) for f, t, s, g in rows])
    con.commit()
    con.close()


O = (650_000.0, 6_600_000.0)
BOX = (O[0], O[1], O[0] + 2000, O[1] + 2000)
SPRING = Point(O[0] + 500, O[1] + 600)


def _rows(spring=SPRING):
    return [
        (1, 5803, "Källa", spring),
        (2, 5803, "Grotta", Point(O[0] + 700, O[1] + 700)),     # not a spring
        (3, 5804, "Ingen information", Point(O[0] + 800, O[1] + 800)),
        (4, 5803, "Källa", Point(O[0] + 90_000, O[1])),          # off the map
    ]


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


class TestPointReader:
    def test_t50_springs_read_and_only_springs(self, geodata):
        from services.user_geodata import load_points

        _make_points_gpkg(geodata / "naturvard_sverige.gpkg", _rows())
        r = load_points("spring", ["SE"], BOX)
        assert r.status == "ok" and r.product == "Topografi 50"
        assert r.points == [(SPRING.x, SPRING.y)]
        assert r.total_in_source == 2                    # both Källa, the far one too
        assert r.summary()["tried"] == {"Topografi 10": "missing", "Topografi 50": "ok"}

    def test_zip_and_cache_reused(self, geodata, tmp_path):
        from services.user_geodata import load_points

        g = tmp_path / "naturvard_sverige.gpkg"
        _make_points_gpkg(g, _rows())
        with zipfile.ZipFile(geodata / "naturvard_sverige.zip", "w") as z:
            z.write(g, "naturvard_sverige.gpkg")
        first = load_points("spring", ["SE"], BOX)
        second = load_points("spring", ["SE"], BOX)
        assert first.status == second.status == "ok" and len(first.points) == 1
        assert first.cache_built and not second.cache_built

    def test_topografi_10_wins_over_50(self, geodata):
        from services.user_geodata import load_points

        _make_points_gpkg(geodata / "naturvard_sverige.gpkg", _rows())
        t10 = geodata / "topografi10"
        t10.mkdir()
        other = Point(O[0] + 1500, O[1] + 1500)
        _make_points_gpkg(t10 / "naturvard_1480.gpkg", _rows(spring=other))
        r = load_points("spring", ["SE"], BOX)
        assert r.status == "ok" and r.product == "Topografi 10"
        assert r.points == [(other.x, other.y)]

    def test_a_t10_file_without_the_table_does_not_shadow_t50(self, geodata):
        from services.user_geodata import load_points

        _make_points_gpkg(geodata / "naturvard_sverige.gpkg", _rows())
        t10 = geodata / "topografi10"
        t10.mkdir()
        _make_points_gpkg(t10 / "naturvard_1480.gpkg", _rows(), table="skyddadnatur")
        r = load_points("spring", ["SE"], BOX)
        assert r.status == "ok" and r.product == "Topografi 50"
        assert r.summary()["tried"]["Topografi 10"] == "no_table"

    def test_a_local_sweref_zone_is_reprojected(self, geodata):
        from pyproj import Transformer

        from services.user_geodata import load_points

        # SWEREF 99 15 00 (EPSG:3010), the zone a T10 municipal extract may use.
        to_local = Transformer.from_crs("EPSG:3006", "EPSG:3010", always_xy=True)
        lx, ly = to_local.transform(SPRING.x, SPRING.y)
        t10 = geodata / "topografi10"
        t10.mkdir()
        _make_points_gpkg(t10 / "naturvard_x.gpkg", [(1, 5803, "Källa", Point(lx, ly))], srs=3010)
        r = load_points("spring", ["SE"], BOX)
        assert r.status == "ok" and len(r.points) == 1
        assert math.dist(r.points[0], (SPRING.x, SPRING.y)) < 0.01

    def test_a_misnamed_t10_file_is_said(self, geodata, caplog):
        from services.user_geodata import load_points

        _make_points_gpkg(geodata / "naturvard_sverige.gpkg", _rows())
        (geodata / "topografi10").mkdir()
        _make_points_gpkg(geodata / "topografi10" / "nature_points.gpkg", _rows())
        with caplog.at_level("WARNING"):
            r = load_points("spring", ["SE"], BOX)
        assert r.status == "ok" and r.product == "Topografi 50"
        assert "none matches" in caplog.text and "topografi10" in caplog.text

    def test_never_raises(self, geodata, monkeypatch):
        from services.user_geodata import load_points

        assert load_points("spring", ["NO"], BOX).status == "not_sweden"
        assert load_points("spring", ["SE"], BOX).status == "missing"       # empty folder
        (geodata / "naturvard_sverige.gpkg").write_bytes(b"this is not a geopackage" * 50)
        assert load_points("spring", ["SE"], BOX).status in ("missing", "unreadable")
        monkeypatch.delenv("USER_GEODATA_DIR")
        assert load_points("spring", ["SE"], BOX).status == "off"

    def test_no_lantmateriet_product_holds_boulders(self, geodata):
        """Measured 2026-12-15: neither Topografi 50 nor 10 has boulder
        points; an empty source leaves the groups to OSM and the rule."""
        from config.user_geodata import POINT_SOURCES
        from services.user_geodata import load_points

        assert POINT_SOURCES["boulder"] == ()
        assert POINT_SOURCES["spring"]                          # control: springs have one
        assert load_points("boulder", ["SE"], BOX).status == "no_source"


class TestMergeSprings:
    def test_lm_spring_added_unless_osm_has_it(self):
        from services.map_generator import merge_lm_springs

        osm = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": {"type": "Point", "coordinates": [13.0, 59.0]},
            "properties": {"natural": "spring", "osm_id": 5}}]}
        merged, added = merge_lm_springs(osm, [(13.0001, 59.0), (13.01, 59.0)])
        assert added == 1 and len(merged["features"]) == 2
        new = merged["features"][-1]["properties"]
        assert new["natural"] == "spring" and new["source"] == "lantmateriet"

    def test_flag(self):
        from services.map_generator import rock_groups_requested

        assert rock_groups_requested({}) and rock_groups_requested({"features": {}})
        assert not rock_groups_requested({"features": {"rock_groups": False}})


# --------------------------------------------------------------------------- groups

class TestBuildGroups:
    def test_a_boulder_with_stones_round_it(self):
        centres = np.array([[100.0, 100.0], [300.0, 300.0], [500.0, 100.0]])
        g = st.build_groups(centres, np.ones(3, dtype=bool), seed=3)
        assert len(g) > 0 and set(g.cls) == {GROUP}
        for cx, cz in centres:
            d = np.hypot(g.x - cx, g.z - cz)
            mine = d <= ROCK_GROUP_RADIUS_MAX_M + 1e-6
            at_centre = mine & (d < 1e-6)
            assert at_centre.sum() == 1 and g.prefab[at_centre][0] in BOULDERS
            others = mine & ~at_centre
            assert ROCK_GROUP_MEMBERS_MIN <= others.sum() <= ROCK_GROUP_MEMBERS_MAX
            assert (d[others] >= ROCK_GROUP_RADIUS_MIN_M - 1e-6).all()
        xz = np.column_stack([g.x, g.z])
        dd = np.hypot(*(xz[:, None, :] - xz[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(dd, np.inf)
        assert dd.min() >= STONE_MIN_SPACING_M - 1e-6
        # Upright prefabs lean a little only; the rest turn every way.
        assert all(abs(p) <= 8.0 for p, n in zip(g.pitch, g.prefab) if STONE_PREFABS[n].upright)

    def test_round_a_mapped_boulder_no_second_boulder_at_its_centre(self):
        g = st.build_groups(np.array([[50.0, 50.0]]), np.zeros(1, dtype=bool), seed=3)
        d = np.hypot(g.x - 50.0, g.z - 50.0)
        assert ROCK_GROUP_MEMBERS_MIN <= len(g) <= ROCK_GROUP_MEMBERS_MAX
        assert d.min() >= ROCK_GROUP_RADIUS_MIN_M - 1e-6

    def test_same_centre_same_group(self):
        a = st.build_groups(np.array([[10.0, 20.0], [99.0, 99.0]]), np.ones(2, bool), seed=1)
        b = st.build_groups(np.array([[99.0, 99.0]]), np.ones(1, bool), seed=1)
        mask = np.hypot(a.x - 99.0, a.z - 99.0) < 10
        assert np.allclose(a.x[mask], b.x) and list(a.prefab[mask]) == list(b.prefab)


class TestInsideTerrain:
    def test_a_group_at_the_edge_keeps_no_stone_off_the_terrain(self):
        g = st.build_groups(np.array([[2.0, 500.0], [500.0, 997.0]]), np.ones(2, bool), seed=5)
        outside = (g.x < 1.0) | (g.z > 999.0)
        assert outside.any()                              # control: members do reach out
        kept, dropped = st.inside_terrain(g, 1000.0, 1000.0, 1.0)
        assert dropped == int(outside.sum()) and len(kept) == len(g) - dropped > 0
        assert ((kept.x >= 1.0) & (kept.z <= 999.0)).all()


class TestSlope:
    def test_a_plane_has_its_slope_and_a_ditch_is_no_slope(self):
        rows = cols = 201
        x = np.arange(cols) * 2.0
        plane = np.tile(math.tan(math.radians(20)) * x, (rows, 1))
        s = st.slope_cells(plane, 2.0, (200, 200), 2.0, 4.0)
        assert abs(np.median(s) - 20.0) < 0.5
        flat = np.zeros((rows, cols))
        flat[:, 100] = -3.0                               # a 3 m deep ditch, one vertex wide
        raw = st.slope_cells(flat, 2.0, (200, 200), 2.0, 0.0)
        smooth = st.slope_cells(flat, 2.0, (200, 200), 2.0, 4.0)
        assert raw.max() >= 15.0 > smooth.max()           # control: unsmoothed it is steep


class TestRuleZones:
    def test_groups_on_steep_forest_and_in_blockig_none_on_flat_or_grass(self):
        from shapely.geometry import box

        forest = box(0, 200, 1000, 1000)
        grass = box(0, 0, 1000, 200)
        raster = _raster(land={"forest_coniferous": [forest], "grass": [grass]},
                         blockig=[box(600, 600, 800, 800)])
        slope = np.zeros(raster.codes.shape)
        slope[:, 250:350] = 25.0                          # x 500..700 m steep
        zones = st.rule_group_zones(raster, slope, 15.0, ("forest_coniferous",))
        per_ha = {st._STREAM_BLOCKIG_GROUPS: 2.0, st._STREAM_STEEP_GROUPS: 2.0}
        xz, stream = st.rule_group_centres(raster, zones, per_ha, seed=11)
        steep = xz[stream == st._STREAM_STEEP_GROUPS]
        blk = xz[stream == st._STREAM_BLOCKIG_GROUPS]
        assert len(steep) > 0 and len(blk) > 0
        assert ((steep[:, 0] >= 500) & (steep[:, 0] <= 700)).all()
        assert (steep[:, 1] > 200).all()                  # the grass strip is steep too: none
        assert ((blk[:, 0] >= 600) & (blk[:, 0] <= 800) & (blk[:, 1] >= 600)).all()
        # Steep forest: 200 m x 800 m = 16 ha at 2/ha, Poisson.
        assert 15 <= len(steep) <= 55
        half, _ = st.rule_group_centres(raster, zones, per_ha, seed=11, share=0.5)
        assert 0 < len(half) < len(xz)
        assert {tuple(p) for p in half.round(3)} <= {tuple(p) for p in xz.round(3)}


# --------------------------------------------------------------------------- generator

class _LandmarkTransformer:
    """tests.test_forest_planter._Transformer plus the array form landmarks use."""

    def transform_points(self, points, elevation_array=None):
        return [{"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
                for p in points]

    def wgs84_to_local_arrays(self, lon, lat):
        return np.asarray(lon) * 1000.0, np.asarray(lat) * 1000.0


RAMP = (950.0, 1050.0)                     # x range of a 25 deg slope in the forest
FLAT_STONE = (0.85, 1.15)                  # an OSM boulder, flat forest (lon/lat x1000)
SPRING_AT = (1.15, 0.85)


def _ramp_elevation(n=2049, cell=2.0):
    x = np.arange(n) * cell
    rise = math.tan(math.radians(25))
    h = 20.0 + np.clip(x - RAMP[0], 0, RAMP[1] - RAMP[0]) * rise
    return np.tile(h, (n, 1))


def _landmarks():
    def pt(xy, **props):
        return {"type": "Feature", "geometry": {"type": "Point", "coordinates": list(xy)},
                "properties": {"osm_id": 42, "osm_type": "node", **props}}
    return {"type": "FeatureCollection",
            "features": [pt(FLAT_STONE, natural="stone"), pt(SPRING_AT, natural="spring")]}


def _stream():
    """A stream that rises at the spring and runs 150 m east."""
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [
            [SPRING_AT[0] + i * 0.01, SPRING_AT[1]] for i in range(16)]},
        "properties": {"water_type": "stream", "waterway": "stream"},
    }]}


def _run(tmp_path, rock_groups=True, name="p"):
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from tests.test_forest_planter import FOREST, _collection, _metadata, _poly

    elevation = _ramp_elevation()
    gen = EnfusionProjectGenerator(
        map_name="RockMap", metadata=_metadata("2049x2049"), road_data={"roads": []},
        transformer=_LandmarkTransformer(), elevation_array=elevation,
        forest_features=_collection(_poly(FOREST, leaf_type="needleleaved")),
        water_features=_stream(), building_data={"buildings": []},
        landmark_features=_landmarks(), rock_groups=rock_groups,
    )
    gen.plant_gardens = False
    gen.plant_shrub_lines = False
    out = tmp_path / name
    gen.generate_all(out)
    layers = {p.stem: p.read_text(encoding="utf-8") for p in out.rglob("*.layer")}
    return gen, layers, elevation


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("rock_groups"))


class TestTheGenerator:
    def test_groups_on_the_slope_and_round_the_osm_boulder(self, generated):
        gen, _layers, _ = generated
        s = gen.stone_summary()
        rg = s["rock_groups"]
        assert rg["enabled"] and rg["groups_steep_forest"] > 0 and rg["groups_osm_boulder"] == 1
        assert s["by_class"].get("group", 0) == rg["stones_kept"] > 0
        g = gen.stones.take(gen.stones.cls == GROUP)
        near_osm = np.hypot(g.x - FLAT_STONE[0] * 1000, g.z - FLAT_STONE[1] * 1000) <= 7.5
        on_ramp = (g.x >= RAMP[0] - 8) & (g.x <= RAMP[1] + 8)
        assert near_osm.sum() >= 1 and on_ramp.sum() > 0
        # Control above: no group stone in the flat forest away from both.
        assert (~near_osm & ~on_ramp).sum() == 0
        assert not (set(g.prefab[near_osm]) - set(STONE_PREFABS))

    def test_the_layer_holds_them_relative_y(self, generated):
        gen, layers, _ = generated
        body = layers["stones"]
        assert len(re.findall(r"^ coords ", body, re.M)) == len(gen.stones)
        assert not re.search(r"^ coords \S+ (?!0\.000)\S+ ", body, re.M)

    def test_trees_keep_off_the_group_boulders(self, generated):
        from config.stones import STONE_TREE_CORE_SHARE
        from tests.test_forest_planter import _all_trees

        gen, layers, _ = generated
        trees = _all_trees(layers["vegetation"])
        g = gen.stones.take((gen.stones.cls == GROUP)
                            & np.isin(gen.stones.prefab, list(BOULDERS)))
        assert len(trees) > 0 and len(g) > 0 and gen.trees_kept_off_stones > 0
        from scipy.spatial import cKDTree
        d, _ = cKDTree(trees[:, [0, 2]]).query(np.column_stack([g.x, g.z]))
        assert (d >= g.radius() * STONE_TREE_CORE_SHARE - 0.01).all()

    def test_a_spring_set_into_the_ground(self, generated):
        """It rises at a stream's first node: the stream's clear ground
        does not push it out (a spring is where a stream starts)."""
        gen, layers, elevation = generated
        assert "stream" in layers.get("water", "").lower() or gen._water_layer_ids
        from config.landmarks import LANDMARK_SPRING_SINK_M
        from services.forest_planter import TerrainHeights

        body = layers["landmarks"]
        m = re.search(r'SCR_DestructibleEntity : "\{48DC564D488D8071\}Prefabs/Structures/'
                      r'Forest/Spring_01\.et" \{.*?coords (\S+) (\S+) (\S+)', body, re.S)
        assert m, body[:500]
        x, y, z = map(float, m.groups())
        ground = float(TerrainHeights(elevation, 2.0).at(np.array([x]), np.array([z]))[0])
        assert abs(y - (ground - LANDMARK_SPRING_SINK_M)) < 0.05
        assert gen.landmark_counts.get("Spring_01") == 1

    def test_every_stone_round_the_osm_boulder_is_kept(self, generated):
        """Its own footprint (clear ground for everything else) does not
        thin its group."""
        gen, _layers, _ = generated
        drawn = st.build_groups(np.array([[FLAT_STONE[0] * 1000, FLAT_STONE[1] * 1000]]),
                                np.zeros(1, dtype=bool), st.group_seed("RockMap"))
        g = gen.stones.take(gen.stones.cls == GROUP)
        near = np.hypot(g.x - FLAT_STONE[0] * 1000, g.z - FLAT_STONE[1] * 1000) <= 7.5
        assert len(drawn) >= 3 and near.sum() == len(drawn)

    def test_groups_change_the_scatter_only_beside_them(self, generated, tmp_path):
        """With the flag on, the scattered stones are the flag-off ones less
        those within spacing of a group stone, or on the spring (whose
        footprint is clear ground): nothing else moves."""
        from scipy.spatial import cKDTree

        gen_on, _, _ = generated
        gen_off, _, _ = _run(tmp_path, rock_groups=False, name="off_scatter")
        on = gen_on.stones.take(gen_on.stones.cls != GROUP)
        off = gen_off.stones
        group = gen_on.stones.take(gen_on.stones.cls == GROUP)
        assert len(group) > 0 and len(off) >= len(on) > 0
        key = lambda s: {(round(x, 3), round(z, 3)) for x, z in zip(s.x, s.z)}
        assert key(on) <= key(off)
        gone = np.array(sorted(key(off) - key(on))).reshape(-1, 2)
        if not len(gone):
            return
        d, _ = cKDTree(np.column_stack([group.x, group.z])).query(gone)
        at_spring = np.hypot(gone[:, 0] - SPRING_AT[0] * 1000, gone[:, 1] - SPRING_AT[1] * 1000) < 4.0
        assert ((d < STONE_MIN_SPACING_M + 1e-6) | at_spring).all()

    def test_off_means_no_groups_and_no_springs(self, generated, tmp_path):
        gen_on, _, _ = generated
        gen, layers, _ = _run(tmp_path, rock_groups=False, name="off")
        assert gen_on.stone_summary()["by_class"].get("group", 0) > 0      # control
        assert gen.stone_summary()["by_class"].get("group", 0) == 0
        assert gen.stone_summary()["rock_groups"]["enabled"] is False
        assert "Spring_01" not in layers.get("landmarks", "")
        assert gen.landmark_counts.get("Granite_Boulder_01", 0) + \
            gen.landmark_counts.get("Granite_Boulder_02", 0) == 1         # the OSM boulder stays

    def test_no_group_stone_off_the_terrain(self, tmp_path):
        """An OSM boulder 2 m from the west edge: its group is cut at the
        terrain's inset, and the cut is counted."""
        from services.enfusion_project_generator import TREE_TERRAIN_INSET_M
        from tests.test_forest_planter import FOREST, _collection, _metadata, _poly
        from services.enfusion_project_generator import EnfusionProjectGenerator

        lm = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": {"type": "Point", "coordinates": [0.002, 1.0]},
            "properties": {"osm_id": 7, "osm_type": "node", "natural": "stone"}}]}
        gen = EnfusionProjectGenerator(
            map_name="EdgeMap", metadata=_metadata("2049x2049"), road_data={"roads": []},
            transformer=_LandmarkTransformer(), elevation_array=_ramp_elevation(),
            forest_features=_collection(_poly(FOREST, leaf_type="needleleaved")),
            water_features=_collection(), building_data={"buildings": []},
            landmark_features=lm,
        )
        gen.plant_gardens = False
        gen.plant_shrub_lines = False
        gen.generate_all(tmp_path / "edge")
        g = gen.stones.take(gen.stones.cls == GROUP)
        near = np.hypot(g.x - 2.0, g.z - 1000.0) <= 7.5
        assert near.sum() > 0                                     # control: the group exists
        assert (g.x >= TREE_TERRAIN_INSET_M).all() and (gen.stones.x >= TREE_TERRAIN_INSET_M).all()
        assert gen.stone_summary()["rock_groups"]["dropped_off_terrain"] > 0

    def test_the_cap_holds(self, tmp_path, monkeypatch):
        import config.stones as cs

        monkeypatch.setattr(cs, "STONE_MAX_OBJECTS", 60)
        gen, _layers, _ = _run(tmp_path, name="cap")
        s = gen.stone_summary()
        assert 0 < s["stone_count"] <= 60
        assert s["rock_groups"]["rule_share"] < 1.0
        assert s["by_class"].get("group", 0) > 0
