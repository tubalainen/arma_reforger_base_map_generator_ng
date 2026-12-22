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
    ROCK_GROUP_LARGE_MIN_MEMBERS, ROCK_GROUP_MEMBER_COUNTS, ROCK_GROUP_RADIUS_QUANTILES,
    STONE_CLASS_CODES, STONE_MIN_SPACING_M, STONE_PREFABS,
)
from services import stones as st
from tests.test_stones import _gp_blob, _raster

GROUP = STONE_CLASS_CODES["group"]
R_MIN = ROCK_GROUP_RADIUS_QUANTILES[0][1]
R_MAX = ROCK_GROUP_RADIUS_QUANTILES[-1][1]
M_MAX = len(ROCK_GROUP_MEMBER_COUNTS) - 1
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
    def test_a_boulder_with_stones_round_it_as_arland_has_them(self):
        # 400 groups far apart: Arland's count of stones within 6 m of a
        # boulder (mean 1.86, 23 % none) and its distances.
        centres = np.array([[100.0 + 50 * (i % 20), 100.0 + 50 * (i // 20)] for i in range(400)])
        g = st.build_groups(centres, np.ones(len(centres), dtype=bool), seed=3)
        assert len(g) > 0 and set(g.cls) == {GROUP}
        members = []
        for cx, cz in centres:
            d = np.hypot(g.x - cx, g.z - cz)
            mine = d <= R_MAX + 1e-6
            at_centre = mine & (d < 1e-6)
            assert at_centre.sum() == 1 and g.prefab[at_centre][0] in BOULDERS
            others = mine & ~at_centre
            assert others.sum() <= M_MAX
            assert (d[others] >= R_MIN - 1e-6).all()
            members.append(int(others.sum()))
        members = np.array(members)
        counts = np.array(ROCK_GROUP_MEMBER_COUNTS, dtype=float)
        want_mean = (np.arange(len(counts)) * counts).sum() / counts.sum()
        assert abs(members.mean() - want_mean) < 0.35
        assert 0.15 < (members == 0).mean() < 0.32            # lone boulders too
        assert members.max() >= 5                              # and the big ones
        xz = np.column_stack([g.x, g.z])
        from scipy.spatial import cKDTree
        pairs = cKDTree(xz).query_pairs(STONE_MIN_SPACING_M - 1e-6)
        assert not pairs
        # Upright prefabs lean a little only; the rest turn every way.
        assert all(abs(p) <= 8.0 for p, n in zip(g.pitch, g.prefab) if STONE_PREFABS[n].upright)
        # No ForestCluster (measured ~0 % round Arland's boulders).
        assert not any("ForestCluster" in n for n in g.prefab)

    def test_round_a_mapped_boulder_a_large_group_no_second_boulder(self):
        centres = np.array([[50.0 + 40 * i, 50.0] for i in range(30)])
        g = st.build_groups(centres, np.zeros(30, dtype=bool), seed=3,
                            large=np.ones(30, dtype=bool))
        for cx, cz in centres:
            d = np.hypot(g.x - cx, g.z - cz)
            mine = d <= R_MAX + 1e-6
            assert d.min() >= R_MIN - 1e-6
            # Large: Arland's upper part, a few may not find room.
            assert ROCK_GROUP_LARGE_MIN_MEMBERS - 1 <= mine.sum() <= M_MAX

    def test_same_centre_same_group(self):
        a = st.build_groups(np.array([[10.0, 20.0], [99.0, 99.0]]), np.ones(2, bool), seed=1)
        b = st.build_groups(np.array([[99.0, 99.0]]), np.ones(1, bool), seed=1)
        mask = np.hypot(a.x - 99.0, a.z - 99.0) < 10
        assert np.allclose(a.x[mask], b.x) and list(a.prefab[mask]) == list(b.prefab)


class TestTrimWholeGroups:
    def test_whole_groups_in_a_seeded_order_not_by_position(self):
        """Coordinator review of #514: an overshoot drops whole groups, chosen
        by a seeded random order, never the last ones in tile order."""
        centres = np.column_stack([np.linspace(10, 990, 200), np.full(200, 500.0)])
        stones, idx = st.build_groups(centres, np.ones(200, bool), seed=5, with_index=True)
        assert len(stones) == len(idx) and set(idx) == set(range(200))
        room = len(stones) // 2
        keep = st.trim_whole_groups(idx, 200, room, seed=5)
        kept = keep[idx]
        assert kept.sum() <= room and kept.sum() > room * 0.8
        sizes = np.bincount(idx, minlength=200)
        assert kept.sum() == sizes[keep].sum()                  # no group split
        assert keep[:100].any() and keep[100:].any() and not keep[:keep.sum()].all()
        assert np.array_equal(keep, st.trim_whole_groups(idx, 200, room, seed=5))
        assert not np.array_equal(keep, st.trim_whole_groups(idx, 200, room, seed=6))
        assert st.trim_whole_groups(idx, 200, len(stones), seed=5).all()


class TestInsideTerrain:
    def test_a_group_at_the_edge_keeps_no_stone_off_the_terrain(self):
        g = st.build_groups(np.array([[2.0, 500.0], [500.0, 997.0]]), np.ones(2, bool),
                            seed=5, large=np.ones(2, bool))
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
        s4 = st.slope_cells(plane, 2.0, (200, 200), 2.0, 4.0, sample_m=4.0)
        assert abs(np.median(s4) - 20.0) < 0.5
        flat = np.zeros((rows, cols))
        flat[:, 100] = -3.0                               # a 3 m deep ditch, one vertex wide
        raw = st.slope_cells(flat, 2.0, (200, 200), 2.0, 0.0)
        smooth = st.slope_cells(flat, 2.0, (200, 200), 2.0, 4.0, sample_m=4.0)
        assert raw.max() >= 15.0 > smooth.max()           # control: unsmoothed it is steep


class TestRuleRates:
    def test_arland_density_by_distance_from_exposed_rock(self):
        from shapely.geometry import box

        from config.stones import (
            ROCK_GROUP_BAND_BOULDERS_PER_HA, ROCK_GROUP_FAR_BOULDERS_PER_HA,
            ROCK_GROUP_NEAR_BOULDERS_PER_HA,
        )

        forest = box(0, 200, 1000, 1000)
        field = box(0, 0, 1000, 200)
        rock = box(100, 800, 140, 840)
        raster = _raster(land={"forest_coniferous": [forest], "rock": [rock]},
                         no_land=[field])
        slope = np.zeros(raster.codes.shape)
        slope[:, 400:410] = 25.0                          # x 800..820 m: a steep bank, no rock mapped
        rate, label, outcrop = st.rule_group_rates(raster, slope)
        cell = raster.cell_m

        def at(x, z):
            return float(rate[int((raster.depth_m - z) / cell), int(x / cell)])

        assert outcrop[int((1000 - 820) / cell), int(120 / cell)]           # the mapped rock
        assert outcrop[int((1000 - 500) / cell), int(810 / cell)]           # the steep bank
        assert at(120, 820) == pytest.approx(ROCK_GROUP_NEAR_BOULDERS_PER_HA[0])   # on it
        assert at(120, 780) == pytest.approx(ROCK_GROUP_NEAR_BOULDERS_PER_HA[0])   # 20 m off
        assert at(120, 760) == pytest.approx(ROCK_GROUP_BAND_BOULDERS_PER_HA[0])   # 40 m
        assert at(120, 720) == pytest.approx(ROCK_GROUP_BAND_BOULDERS_PER_HA[1])   # 80 m
        assert at(400, 500) == pytest.approx(ROCK_GROUP_FAR_BOULDERS_PER_HA)       # far
        assert at(810, 500) == pytest.approx(ROCK_GROUP_NEAR_BOULDERS_PER_HA[-1])  # steep: by slope
        assert at(500, 100) == 0.0                                                 # the field
        # Centres follow the rate: thick by the rock and the bank, thin far off.
        xz, where = st.rule_group_centres(raster, rate * 10, label, seed=11)
        assert len(xz) > 0
        near = (where == st.GROUP_NEAR).sum() / (label[rate > 0] == st.GROUP_NEAR).sum()
        far = (where == st.GROUP_FAR).sum() / (label[rate > 0] == st.GROUP_FAR).sum()
        assert near > 8 * far > 0
        assert (xz[:, 1] > 200).all()                     # none on the field
        half, _ = st.rule_group_centres(raster, rate * 10, label, seed=11, share=0.5)
        assert 0 < len(half) < len(xz)
        assert {tuple(p) for p in half.round(3)} <= {tuple(p) for p in xz.round(3)}


# --------------------------------------------------------------------------- generator

class TestSlopeInStrips:
    """``slope_cells`` reads each cell's slope at its centre in strips of
    rows on threads; the whole raster asked at once (as it was, kept here)
    has to give the same numbers."""

    @staticmethod
    def _old(elevation, terrain_cell_m, shape, raster_cell_m, smooth_m, sample_m=0.0):
        """``slope_cells`` as it was (commit 9277ca2), word for word."""
        from scipy import ndimage

        grid = np.asarray(elevation, dtype=np.float64)
        finite = np.isfinite(grid)
        if not finite.any():
            return np.zeros(shape)
        if not finite.all():
            grid = np.where(finite, grid, np.nanmean(grid))
        k = max(1, int(round(sample_m / terrain_cell_m))) if sample_m > 0 else 1
        grid = grid[::k, ::k]
        step_m = terrain_cell_m * k
        sigma = max(0.0, smooth_m / step_m)
        if sigma > 0:
            grid = ndimage.gaussian_filter(grid, sigma, mode="nearest")
        if min(grid.shape) < 2:
            return np.zeros(shape)
        gz, gx = np.gradient(grid, step_m)
        slope = np.degrees(np.arctan(np.hypot(gx, gz)))
        rows, cols = shape
        r = np.clip((np.arange(rows) + 0.5) * raster_cell_m / step_m, 0, slope.shape[0] - 1)
        c = np.clip((np.arange(cols) + 0.5) * raster_cell_m / step_m, 0, slope.shape[1] - 1)
        rr, cc = np.meshgrid(r, c, indexing="ij")
        return ndimage.map_coordinates(slope, [rr, cc], order=1, mode="nearest")

    @pytest.mark.parametrize("terrain_cell, raster_cell, smooth, sample", [
        (2.0, 2.0, 0.0, 0.0), (2.0, 4.0, 12.0, 10.0), (1.0, 6.0, 8.0, 0.0), (2.0, 2.0, 20.0, 6.0),
    ])
    def test_the_same_slopes_as_the_whole_raster_at_once(self, terrain_cell, raster_cell, smooth,
                                                         sample, monkeypatch):
        from services.utils import tiles

        strips = []
        real = tiles.for_row_strips
        monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", 40_000)      # a few rows a strip
        monkeypatch.setattr(tiles, "for_row_strips",
                            lambda rows, per, fn, workers=None: (strips.append((rows, per)), real(rows, per, fn, 4))[1])
        rng = np.random.default_rng(int(terrain_cell * 10 + raster_cell))
        yy, xx = np.mgrid[0:601, 0:801]
        ground = 30 + 12 * np.sin(xx / 37.0) + 9 * np.cos(yy / 23.0) + rng.normal(0, 0.4, xx.shape)
        ground[100:104, 200:230] = np.nan                          # a hole in the heights
        shape = (int(600 * terrain_cell / raster_cell), int(800 * terrain_cell / raster_cell))
        want = self._old(ground.astype(np.float32), terrain_cell, shape, raster_cell, smooth, sample)
        got = st.slope_cells(ground.astype(np.float32), terrain_cell, shape, raster_cell, smooth, sample)
        assert got.dtype == want.dtype and got.shape == want.shape
        assert got.tobytes() == want.tobytes()
        # The control: slopes of every size, and more strips than one.
        assert want.max() > 10 and want.min() < 2 and len(np.unique(want)) > 1000
        assert strips and strips[0][0] > 3 * strips[0][1]

    def test_no_heights_and_a_grid_too_small(self):
        for ground in (np.full((40, 50), np.nan), np.full((1, 50), 3.0)):
            want = self._old(ground, 2.0, (20, 25), 4.0, 0.0)
            got = st.slope_cells(ground, 2.0, (20, 25), 4.0, 0.0)
            assert got.dtype == want.dtype and got.tobytes() == want.tobytes()


class TestRuleRatesByTheDistanceWithinReach:
    """``rule_group_rates`` asks only "nearer than a band" of the distance
    from exposed rock, so it takes the distance within the widest band, in
    tiles (``utils.tiles.edt_within``), not the whole map's transform. The
    rates and labels have to be the ones the whole-map transform gave."""

    @staticmethod
    def _old(raster, slope_deg):
        """``rule_group_rates`` as it was (commit 9277ca2), word for word."""
        from scipy import ndimage

        from config.stones import (
            ROCK_GROUP_BAND_BOULDERS_PER_HA, ROCK_GROUP_DISTANCE_BANDS_M,
            ROCK_GROUP_FAR_BOULDERS_PER_HA, ROCK_GROUP_LAND_CLASSES,
            ROCK_GROUP_NEAR_BOULDERS_PER_HA, ROCK_GROUP_NEAR_SLOPE_DEG, ROCK_GROUP_OUTCROP_DEG,
        )

        codes = raster.codes
        land = np.isin(codes, [STONE_CLASS_CODES[c] for c in ROCK_GROUP_LAND_CLASSES] + [st._BLOCKIG])
        outcrop = (codes == STONE_CLASS_CODES["rock"]) | (codes == st._BLOCKIG)
        if slope_deg is not None:
            outcrop |= land & (slope_deg >= ROCK_GROUP_OUTCROP_DEG)
        rate = np.zeros(codes.shape, dtype=np.float32)
        label = np.full(codes.shape, st.GROUP_FAR, dtype=np.uint8)
        if not land.any():
            return rate, label, outcrop
        if outcrop.any():
            dist = ndimage.distance_transform_edt(~outcrop) * raster.cell_m
        else:
            dist = np.full(codes.shape, np.inf, dtype=np.float32)
        near, band, outer = ROCK_GROUP_DISTANCE_BANDS_M
        rate[:] = ROCK_GROUP_FAR_BOULDERS_PER_HA
        m = dist < outer
        rate[m] = ROCK_GROUP_BAND_BOULDERS_PER_HA[1]
        label[m] = st.GROUP_OUTER
        m = dist < band
        rate[m] = ROCK_GROUP_BAND_BOULDERS_PER_HA[0]
        label[m] = st.GROUP_BAND
        m = dist < near
        label[m] = st.GROUP_NEAR
        slope = slope_deg if slope_deg is not None else np.zeros(codes.shape)
        which = np.searchsorted(np.asarray(ROCK_GROUP_NEAR_SLOPE_DEG), slope, side="right") - 1
        near_rate = np.asarray(ROCK_GROUP_NEAR_BOULDERS_PER_HA, dtype=np.float32)[
            np.clip(which, 0, len(ROCK_GROUP_NEAR_BOULDERS_PER_HA) - 1)]
        rate[m] = near_rate[m]
        rate[~land] = 0.0
        return rate, label, outcrop

    @pytest.mark.parametrize("cell", [2.0, 4.0, 6.0])
    @pytest.mark.parametrize("tile", [64, 512])
    def test_the_same_rates_labels_and_rock_as_the_whole_map_transform(self, cell, tile, monkeypatch):
        from services.utils import tiles

        monkeypatch.setattr(tiles, "EDT_TILE", tile)       # 64: every band crosses tile edges
        rng = np.random.default_rng(int(cell) * 100 + tile)
        rows, cols = 700, 900
        forest = STONE_CLASS_CODES["forest_coniferous"]
        codes = np.full((rows, cols), forest, dtype=np.uint8)
        codes[:, :120] = st._NONE                           # a field: no land for groups
        codes[rng.random((rows, cols)) < 0.0004] = STONE_CLASS_CODES["rock"]
        codes[300:330, 500:560] = st._BLOCKIG
        codes[600:, 700:] = STONE_CLASS_CODES["grass"]
        slope = rng.uniform(0.0, 12.0, (rows, cols))
        slope[100:104, 200:400] = 28.0                      # a steep bank: exposed rock, none mapped
        raster = st.ClassRaster(codes, cell, cols * cell, rows * cell)
        for slope_deg in (slope, None):
            want = self._old(raster, slope_deg)
            got = st.rule_group_rates(raster, slope_deg)
            for a, b in zip(got, want):
                assert a.dtype == b.dtype and np.array_equal(a, b)
            # The control: every band is there, and ground beyond the last one.
            label = want[1]
            for band in (st.GROUP_NEAR, st.GROUP_BAND, st.GROUP_OUTER, st.GROUP_FAR):
                assert int((label == band).sum()) > 500, band
            assert want[2].sum() > 100 and len(np.unique(want[0])) >= 4

    def test_no_exposed_rock_and_nothing_but_rock(self):
        forest = STONE_CLASS_CODES["forest_coniferous"]
        for codes in (np.full((90, 130), forest, dtype=np.uint8),
                      np.full((90, 130), STONE_CLASS_CODES["rock"], dtype=np.uint8)):
            raster = st.ClassRaster(codes, 2.0, 260.0, 180.0)
            for a, b in zip(st.rule_group_rates(raster, None), self._old(raster, None)):
                assert a.dtype == b.dtype and np.array_equal(a, b)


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


def _run(tmp_path, rock_groups=True, name="p", **extra):
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from tests.test_forest_planter import FOREST, _collection, _metadata, _poly

    elevation = _ramp_elevation()
    gen = EnfusionProjectGenerator(
        map_name="RockMap", metadata=_metadata("2049x2049"), road_data={"roads": []},
        transformer=_LandmarkTransformer(), elevation_array=elevation,
        forest_features=_collection(_poly(FOREST, leaf_type="needleleaved")),
        water_features=_stream(), building_data={"buildings": []},
        landmark_features=_landmarks(), rock_groups=rock_groups, **extra,
    )
    gen.plant_gardens = False
    gen.plant_shrub_lines = False
    out = tmp_path / name
    gen.generate_all(out)
    layers = {p.stem: p.read_text(encoding="utf-8") for p in out.rglob("*.layer")}
    return gen, layers, elevation


def _named_places(spot):
    """Jättestenen at ``spot``; Kungsstenen 10 m from it (merged into it);
    Storstenen beside the OSM boulder; Kartverket's Storsteinen (only ever a
    stone); the village Byn (a control)."""
    from services.place_names import PlaceName

    return [
        PlaceName("Jättestenen", "local", spot[0], spot[1], 0.0, "topografi50", "Terrängnamn", True),
        PlaceName("Kungsstenen", "local", spot[0] + 0.01, spot[1], 0.0, "topografi50",
                  "Terrängnamn", True),
        PlaceName("Storstenen", "local", FLAT_STONE[0] + 0.005, FLAT_STONE[1], 0.0,
                  "topografi50", "Terrängnamn", True),
        PlaceName("Storsteinen", "stone", 1.3, 1.3, 0.0, "kartverket", "", True),
        PlaceName("Byn", "village", 1.0, 0.9, 5.0, "topografi50", "Bebyggelse"),
    ]


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("rock_groups"))


class TestTheGenerator:
    def test_groups_thick_by_the_steep_slope_and_round_the_osm_boulder(self, generated):
        """The 25 deg ramp is exposed rock (no rock mapped): Arland's near
        density there, its far density in the flat forest beyond 100 m."""
        gen, _layers, _ = generated
        s = gen.stone_summary()
        rg = s["rock_groups"]
        assert rg["enabled"] and rg["groups_osm_boulder"] == 1
        assert rg["groups_near_exposed_rock"] > 0 and rg["exposed_rock_ha"] > 0
        assert s["by_class"].get("group", 0) == rg["stones_kept"] > 0
        g = gen.stones.take(gen.stones.cls == GROUP)
        near_osm = np.hypot(g.x - FLAT_STONE[0] * 1000, g.z - FLAT_STONE[1] * 1000) <= R_MAX
        boulders = np.isin(g.prefab, list(BOULDERS))
        by_ramp = (g.x >= RAMP[0] - 24) & (g.x <= RAMP[1] + 24)
        far = (g.x < RAMP[0] - 100) | (g.x > RAMP[1] + 100)
        near_ha = (RAMP[1] - RAMP[0] + 48) * 400 / 1e4
        far_ha = 2 * (RAMP[0] - 100 - 800) * 400 / 1e4
        d_near = (boulders & by_ramp & ~near_osm).sum() / near_ha
        d_far = (boulders & far & ~near_osm).sum() / far_ha
        assert d_near > 2.0 and d_near > 5 * d_far
        assert near_osm.sum() >= ROCK_GROUP_LARGE_MIN_MEMBERS - 1
        assert not (set(g.prefab) - set(STONE_PREFABS))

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
                                np.zeros(1, dtype=bool), st.group_seed("RockMap"),
                                large=np.ones(1, dtype=bool))
        g = gen.stones.take(gen.stones.cls == GROUP)
        mine = np.isin(np.round(g.x, 3), np.round(drawn.x, 3)) & \
            np.isin(np.round(g.z, 3), np.round(drawn.z, 3))
        assert len(drawn) >= ROCK_GROUP_LARGE_MIN_MEMBERS - 1 and mine.sum() == len(drawn)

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
        near = np.hypot(g.x - 2.0, g.z - 1000.0) <= R_MAX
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
        # Whole groups were dropped: every boulder kept still has its members,
        # and the cut is not along one edge (seeded random order, not tiles).
        assert s["rock_groups"]["rule_stones_trimmed"] > 0

    def test_a_named_stone_gets_a_large_group_and_no_map_name(self, tmp_path):
        """Owner answer 5: a gazetteer's "Jättestenen" is a large rock group
        with a boulder at its spot; one beside the OSM boulder is that
        boulder; a village beside it is still a map name (control)."""
        from services.place_names import PlaceName

        spot = (1.12, 1.12)
        gen, layers, _ = _run(tmp_path, name="named", place_names=_named_places(spot))
        rg = gen.stone_summary()["rock_groups"]
        # Jättestenen and Kartverket's Storsteinen; Storstenen is the OSM
        # boulder, Kungsstenen (10 m off) is Jättestenen.
        assert rg["groups_named_stone"] == 2 and rg["named_stones_on_osm_boulder"] == 1
        assert rg["named_stones_merged"] == 1
        g = gen.stones.take(gen.stones.cls == GROUP)
        d = np.hypot(g.x - spot[0] * 1000, g.z - spot[1] * 1000)
        centre = d < 1e-6
        assert centre.sum() == 1 and g.prefab[centre][0] in BOULDERS
        assert g.scale[centre][0] >= 1.05                       # the large centre
        assert (d <= R_MAX).sum() >= ROCK_GROUP_LARGE_MIN_MEMBERS
        loc = layers.get("locations", "")
        assert "Byn" in loc and "stenen" not in loc

    def test_flag_off_named_stones_print_as_before(self, tmp_path):
        """Coordinator review of #514: with rock groups off "Jättestenen"
        stays a map name (a Terrängnamn, kind "local") and makes no group;
        a name that only ever was a stone (Kartverket "Stein") is left out,
        as before."""
        gen, layers, _ = _run(tmp_path, rock_groups=False, name="named_off",
                              place_names=_named_places((1.12, 1.12)))
        assert gen.named_stones == []
        assert not (gen.stones.cls == GROUP).any()
        loc = layers.get("locations", "")
        # (names are written in ASCII, v1.43.1)
        assert "Jattestenen" in loc and "Storstenen" in loc and "Byn" in loc
        assert "Storsteinen" not in loc

    def test_named_stone_dedupe_does_not_hang_on_source_order(self, tmp_path):
        """Two named stones within 30 m: the same one is kept whatever order
        the sources answered in (Kartverket pages come in completion order)."""
        from services.place_names import PlaceName

        a = PlaceName(" Astenen", "local", 1.120, 1.12, 0.0, "topografi50", "Terrängnamn", True)
        b = PlaceName("Bstenen", "local", 1.125, 1.12, 0.0, "topografi50", "Terrängnamn", True)
        g1, _, _ = _run(tmp_path, name="ab", place_names=[a, b])
        g2, _, _ = _run(tmp_path, name="ba", place_names=[b, a])
        for gen in (g1, g2):
            assert gen.stone_summary()["rock_groups"]["named_stones_merged"] == 1
        k1 = g1.stones.take(g1.stones.cls == GROUP)
        k2 = g2.stones.take(g2.stones.cls == GROUP)
        assert np.array_equal(np.sort(k1.x), np.sort(k2.x))
        assert (np.hypot(k1.x - 1120, k1.z - 1120) < 1e-6).sum() == 1   # a, the west one

    def test_mapped_bare_rock_is_rock_and_groups_gather_round_it(self, tmp_path):
        """Owner answer 4: Berg i dagen (terrain metres) is the stone class
        rock, and Arland's near density of groups stands round it."""
        from shapely.geometry import box

        rock = box(820, 1080, 880, 1140)
        gen, _layers, _ = _run(tmp_path, name="bare", bare_rock_polygons=[rock])
        s = gen.stone_summary()
        assert s["bare_rock_polygons_on_map"] == 1
        inside = (gen.stones.x > 825) & (gen.stones.x < 875) & \
            (gen.stones.z > 1085) & (gen.stones.z < 1135)
        assert (gen.stones.cls[inside] == STONE_CLASS_CODES["rock"]).sum() > 0
        g = gen.stones.take(gen.stones.cls == GROUP)
        ring = rock.buffer(24.0)
        from shapely import contains_xy
        boulders = np.isin(g.prefab, list(BOULDERS))
        osm = np.hypot(g.x - FLAT_STONE[0] * 1000, g.z - FLAT_STONE[1] * 1000) <= R_MAX
        assert (boulders & ~osm & contains_xy(ring, g.x, g.z)).sum() >= 1



# --------------------------------------------------------------------------- named stones, bare rock

class TestNamedStones:
    def test_topografi_names_a_stone_by_category_and_ending(self):
        from services.national_place_names import topografi_kind

        from services.national_place_names import topografi_is_stone

        assert topografi_is_stone("Terrängnamn", "Jättestenen")
        assert topografi_is_stone("Terrängnamn", "Kungastenarna")
        assert topografi_is_stone("Skyddad natur", "Spökstenen")
        # A stone name keeps its kind as a map name (printed with rock groups off).
        assert topografi_kind("Terrängnamn", 2, "Jättestenen") == "local"
        # Monuments are never granite groups: the category, and rune or
        # standing stones by name in any category (coordinator review of #514).
        assert not topografi_is_stone("Kulturhistorisk lämning", "Tingsstenen")
        assert not topografi_is_stone("Kulturhistorisk lämning", "Jättestenen")
        for name in ("Runstenen", "Bautastenen", "Stora runstenen", "Runsteinen"):
            assert not topografi_is_stone("Terrängnamn", name), name
        # Controls: a farm, a lake, a rune-stone note and a hill stay what they were.
        assert topografi_kind("Bebyggelse", 2, "Klockesten") == "farm"
        assert topografi_kind("Hydrografi", 2, "Visten") == "lake"
        assert topografi_kind("Upplysningstext", 2, "Runsten") is None
        assert topografi_kind("Terrängnamn", 2, "Hästen") == "local"
        assert topografi_kind("Terrängnamn", 2, "Storberget") == "hill"

    def test_kartverket_stein_and_nls_kivi_are_stones(self):
        from services.national_place_names import kartverket_places, nls_places
        from tests.test_place_names import _kv, _nls

        kv = kartverket_places([{"navn": [_kv(1, "Stein", "Storsteinen", 10.0, 60.0),
                                          _kv(2, "Gard", "Nordgard", 10.1, 60.0)]}])
        assert {(p.name, p.kind) for p in kv} == {("Storsteinen", "stone"), ("Nordgard", "farm")}
        assert {p.name for p in kv if p.stone} == {"Storsteinen"}
        fi = nls_places([_nls(1, 1030105, "Karhunkivi"), _nls(2, 1010210, "Isomäki")])
        assert {(p.name, p.kind) for p in fi} == {("Karhunkivi", "stone"), ("Isomäki", "hill")}
        assert {p.name for p in fi if p.stone} == {"Karhunkivi"}

    def test_osm_locality_by_its_name_in_several_languages(self):
        from services.place_names import osm_place_kind

        from services.place_names import osm_is_stone, places_from_osm

        for name in ("Jättestenen", "Storsteinen", "Pirunkivi", "Głaz Mszczuja", "Teufelsstein"):
            assert osm_is_stone({"place": "locality"}, name), name
            # Its kind stays a map name's (printed with rock groups off).
            assert osm_place_kind({"place": "locality", "name": name}) == "local", name
        assert not osm_is_stone({"place": "locality"}, "Kivijärvi")
        assert not osm_is_stone({"place": "village"}, "Jättestenen")
        for name in ("Runestenen", "Bautasteinen", "Riimukivi"):
            assert not osm_is_stone({"place": "locality"}, name), name
        assert not osm_is_stone({"place": "locality", "historic": "rune_stone"}, "Storstenen")
        coll = {"features": [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [1, 2]},
                              "properties": {"name": "Jättestenen", "tags": {"place": "locality"}}}]}
        (p,) = places_from_osm(coll)
        assert p.stone and p.kind == "local"


class TestBergIDagen:
    def test_read_from_the_mark_file_beside_blockig(self, geodata):
        from shapely.geometry import box

        from services.user_geodata import load_blockig
        from tests.test_stones import BLK, MAP_BOX, ORIGIN, _good_rows, _make_gpkg

        rock = box(ORIGIN[0] + 600, ORIGIN[1] + 600, ORIGIN[0] + 650, ORIGIN[1] + 640)
        far = box(ORIGIN[0] + 80_000, ORIGIN[1], ORIGIN[0] + 80_050, ORIGIN[1] + 40)
        rows = _good_rows() + [(10, 1571, _gp_blob(rock)), (11, 1571, _gp_blob(far))]
        _make_gpkg(geodata / "mark_sverige.gpkg", rows)
        r = load_blockig(["SE"], MAP_BOX)
        assert r.status == "ok" and r.total_in_source == 2
        assert len(r.polygons) == 1 and r.polygons[0].equals(BLK)          # Blockig as before
        assert len(r.bare_rock) == 1 and r.bare_rock[0].equals(rock)
        s = r.summary()
        assert s["bare_rock_polygons"] == 1 and s["bare_rock_hectares"] == 0.2
