"""Scattered stones (#422): services/stones.py, config/stones.py, the Blockig
mark reader (services/user_geodata.py) and what the pipeline records.

Every "none here" assertion has a populated control beside it: a guard over
an empty map proves nothing (#198)."""
from __future__ import annotations

import os
import sqlite3
import struct
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from config.stones import (
    STONE_CLASS_CODES, STONE_LAND_CLASS, STONE_MAX_OBJECTS, STONE_PAINT_ORDER,
    STONE_PREFABS, STONE_RECIPES, STONE_SHORE_LAND_M, STONE_SHORE_WATER_M,
)
from services import stones as st

RECIPES = {STONE_CLASS_CODES[k]: r for k, r in STONE_RECIPES.items()}
NAMES = {c: n for n, c in STONE_CLASS_CODES.items()}
W = D = 1000.0
CELL = 2.0


def _raster(land=None, no_land=(), water=None, water_shapes=(), blockig=()):
    return st.build_class_raster(
        W, D, CELL, land or {}, no_land, water, water_shapes, blockig, STONE_PAINT_ORDER,
    )


def _scatter(raster, seed=7, factor=None):
    return st.scatter(raster, RECIPES, seed, factor, inset_m=1.0)


def _points(stones):
    return shapely.points(stones.x, stones.z)


def _inside(stones, geom):
    return shapely.contains_xy(geom, stones.x, stones.z)


# --------------------------------------------------------------------------- config


class TestConfig:
    def test_every_land_cover_type_has_a_stone_class(self):
        """A new land-cover type must be given a stone class, not silently
        get none (the inventory the surfaces use, plus WorldCover)."""
        from config.worldcover import WORLDCOVER_CLASSES
        from tests.test_land_cover_surfaces import fetched_land_cover_types

        types = fetched_land_cover_types()
        for entry in WORLDCOVER_CLASSES.values():
            if entry is not None and entry[0] in ("land_use", "forests"):
                types.add(entry[1]["type"])
        # Guard the guard.
        for expected in ("farmland", "forest", "meadow", "grassland", "fell",
                         "bare_rock", "heath", "sjv_parcel_crop", "sjv_block_grass"):
            assert expected in types
        assert sorted(types - set(STONE_LAND_CLASS)) == []

    def test_cropland_and_built_land_get_none(self):
        for t in ("farmland", "farmyard", "orchard", "vineyard", "residential",
                  "industrial", "quarry", "golf_course", "cemetery", "park"):
            assert STONE_LAND_CLASS[t] == "none", t

    def test_the_owners_classes(self):
        """Owner 2026-12-13: meadow, grassland (Öppen mark, WorldCover 30)
        sparse; fell, heath, scrub as fell; bare rock and scree as rock."""
        assert STONE_LAND_CLASS["meadow"] == STONE_LAND_CLASS["grassland"] == "grass"
        assert {STONE_LAND_CLASS[t] for t in ("fell", "heath", "scrub")} == {"fell"}
        assert {STONE_LAND_CLASS[t] for t in ("bare_rock", "scree")} == {"rock"}
        assert STONE_LAND_CLASS["forest"] == STONE_LAND_CLASS["wood"] == "forest"

    def test_recipes_name_known_prefabs_and_codes(self):
        assert len(set(STONE_CLASS_CODES.values())) == len(STONE_CLASS_CODES)
        for name, recipe in STONE_RECIPES.items():
            assert name in STONE_CLASS_CODES
            assert recipe.per_ha > 0 and recipe.kinds
            for k in recipe.kinds:
                assert k.prefab in STONE_PREFABS, k.prefab
                assert 0 < k.scale_min <= k.scale_max
        # Ground nobody classified, and "no" ground, have no recipe.
        assert "open" not in STONE_RECIPES and "none" not in STONE_RECIPES
        for name in STONE_PAINT_ORDER:
            assert name in STONE_RECIPES

    def test_every_prefab_lies_on_the_ground(self):
        """stones.layer writes y 0, which is the ground only for a RELATIVE_Y
        prefab. The GraniteSurfaceStone slabs are absolute (probe 2026-12-13)
        and must not come back without a height of their own."""
        assert all(p.relative_y for p in STONE_PREFABS.values())
        assert not [n for n in STONE_PREFABS if "SurfaceStone" in n]

    def test_prefab_references_are_well_formed(self):
        for p in STONE_PREFABS.values():
            assert p.path.startswith("Prefabs/Rocks/") and p.path.endswith(".et")
            assert len(p.guid) == 16 and int(p.guid, 16) >= 0
            assert p.reference == "{" + p.guid + "}" + p.path
            assert p.radius_m > 0


# --------------------------------------------------------------------------- fields


class TestFieldClasses:
    @pytest.mark.parametrize("props, cls", [
        ({"type": "sjv_parcel_crop", "crop_group": "cereal"}, "none"),
        ({"type": "sjv_parcel_row_crop", "crop_group": "row_crop"}, "none"),
        ({"type": "sjv_parcel_grass", "crop_group": "ley"}, "none"),
        ({"type": "sjv_parcel_grass", "crop_group": "pasture"}, "grass"),
        ({"type": "sjv_parcel_grass", "crop_group": "meadow"}, "grass"),
        ({"type": "sjv_parcel_grass", "crop_group": "fallow"}, "grass"),
        ({"type": "sjv_block_crop", "land_type": "arable"}, "none"),
        ({"type": "sjv_block_grass", "land_type": "permanent_grass"}, "none"),
        ({"type": "sjv_block_grass", "land_type": "pasture"}, "grass"),
        ({"type": "sjv_block_grass", "land_type": "meadow_inventory"}, "grass"),
    ])
    def test_field_class(self, props, cls):
        assert st._field_class(props) == cls


# --------------------------------------------------------------------------- raster + scatter


def _local(geom):
    """Identity 'to local' for features already in metres."""
    return geom


def _feature(geom: Polygon, **props):
    return {"type": "Feature", "geometry": shapely.geometry.mapping(geom), "properties": props}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


FOREST = box(100, 100, 500, 500)
CROP = box(300, 300, 400, 400)            # inside the forest: "no" wins
HEATH = box(600, 100, 900, 400)
MEADOW = box(600, 600, 900, 900)
ROCK = box(100, 600, 200, 700)


def _land():
    return st.collect_land(
        _local,
        forest_features=_fc(
            _feature(FOREST, type="forest", leaf_type="needleleaved"),
            _feature(HEATH, type="heath"),
        ),
        land_use_features=_fc(
            _feature(CROP, type="farmland"),
            _feature(MEADOW, type="meadow"),
            _feature(ROCK, type="bare_rock"),
            _feature(box(0, 0, 10, 10), type="no_such_type"),
        ),
    )


class TestLandToStones:
    @pytest.fixture(scope="class")
    def scattered(self):
        land, no_land, water, unknown = _land()
        raster = _raster(land, no_land, water_shapes=water)
        return raster, st.space_out(_scatter(raster)), unknown

    def test_unknown_types_are_counted(self, scattered):
        assert scattered[2] == {"no_such_type": 1}

    def test_stones_where_the_classes_say(self, scattered):
        _, stones, _ = scattered
        forest_ha = (FOREST.area - CROP.area) / 1e4
        in_forest = (_inside(stones, FOREST) & ~_inside(stones, CROP)).sum()
        assert in_forest > 0.5 * STONE_RECIPES["forest_coniferous"].per_ha * forest_ha
        assert _inside(stones, HEATH).sum() > 0.5 * STONE_RECIPES["fell"].per_ha * HEATH.area / 1e4
        assert _inside(stones, MEADOW).sum() > 0
        assert _inside(stones, ROCK).sum() > 0.5 * STONE_RECIPES["rock"].per_ha * ROCK.area / 1e4
        # The classes are the ones painted.
        assert set(stones.cls[_inside(stones, HEATH)]) == {STONE_CLASS_CODES["fell"]}
        assert set(stones.cls[_inside(stones, ROCK)]) == {STONE_CLASS_CODES["rock"]}

    def test_none_on_cropland_inside_the_forest(self, scattered):
        _, stones, _ = scattered
        # Control: the forest around the crop is full of stones.
        ring = FOREST.buffer(0).difference(CROP.buffer(30))
        assert _inside(stones, ring).sum() > 100
        assert _inside(stones, CROP.buffer(-CELL)).sum() == 0

    def test_none_on_ground_nobody_classified(self, scattered):
        _, stones, _ = scattered
        nobody = box(950, 0, 1000, 1000)
        assert _inside(stones, nobody).sum() == 0

    def test_deterministic_and_seeded_by_the_map(self, scattered):
        raster, stones, _ = scattered
        again = st.space_out(_scatter(raster))
        assert np.array_equal(again.x, stones.x) and np.array_equal(again.prefab, stones.prefab)
        other = st.space_out(_scatter(raster, seed=8))
        assert len(other) and not np.array_equal(other.x[:50], stones.x[:50])
        assert st.stone_seed("A") == st.stone_seed("A") != st.stone_seed("B")

    def test_a_change_moves_no_stone_elsewhere(self):
        """Ground changed in one place adds or removes stones there only:
        every stone outside it is the same, to the bit, and thinning keeps a
        subset of the same stones."""
        everywhere = {"forest_mixed": [box(0, 0, 1000, 1000)]}
        patch = box(400, 400, 500, 500)
        before = _scatter(_raster(everywhere))
        after = _scatter(_raster(everywhere, no_land=[patch]))
        out_b, out_a = ~_inside(before, patch.buffer(CELL)), ~_inside(after, patch.buffer(CELL))
        assert out_b.sum() > 1000
        assert np.array_equal(before.x[out_b], after.x[out_a])
        assert np.array_equal(before.scale[out_b], after.scale[out_a])
        half = _scatter(_raster(everywhere), factor={STONE_CLASS_CODES["forest_mixed"]: 0.5})
        assert 0.4 < len(half) / len(before) < 0.6
        assert set(half.x.tolist()) <= set(before.x.tolist())

    def test_spacing(self, scattered):
        from scipy.spatial import cKDTree

        _, stones, _ = scattered
        from config.stones import STONE_MIN_SPACING_M
        pairs = cKDTree(np.column_stack([stones.x, stones.z])).query_pairs(STONE_MIN_SPACING_M * 0.999)
        assert not pairs

    def test_rendered_entities(self, scattered):
        _, stones, _ = scattered
        lines = st.render_stones(stones.take(np.arange(len(stones)) < 3), NAMES)
        assert len(lines) == 3
        for block in lines:
            head, coords, angles, scale, end = block.split("\n")
            assert head.startswith("SCR_IndestructibleEnvironmentalEntity : \"{")
            assert coords.startswith(" coords ") and float(coords.split()[2]) == 0.0
            assert angles.startswith(" angles ") and scale.startswith(" scale ")
            assert end == "}"


class TestFields:
    """Jordbruksverket: the parcel decides over its block, the block over
    Marktäcke/OSM; permanent grass and ley get none, pasture some."""

    def test_parcel_over_block_over_osm(self):
        block = box(100, 100, 700, 700)          # pasture block: grass
        parcel = box(200, 200, 400, 400)         # a cereal parcel in it: none
        ley = box(500, 500, 650, 650)            # a ley parcel in it: none
        perm = box(750, 100, 950, 400)           # permanent grass block: none
        land, no_land, _w, _u = st.collect_land(
            _local,
            forest_features=_fc(_feature(box(0, 0, 1000, 1000), type="forest", leaf_type="mixed")),
            field_features=_fc(
                _feature(block, type="sjv_block_grass", land_type="pasture"),
                _feature(parcel, type="sjv_parcel_crop", crop_group="cereal"),
                _feature(ley, type="sjv_parcel_grass", crop_group="ley"),
                _feature(perm, type="sjv_block_grass", land_type="permanent_grass"),
            ),
        )
        stones = _scatter(_raster(land, no_land))
        grass = STONE_CLASS_CODES["grass"]
        pasture = block.difference(parcel.buffer(CELL)).difference(ley.buffer(CELL))
        # Controls: the pasture has (sparse) stones, the forest round it many.
        assert (_inside(stones, pasture) & (stones.cls == grass)).sum() > 0
        assert not (_inside(stones, block.buffer(-CELL)) & (stones.cls != grass)).any()
        assert _inside(stones, box(0, 750, 1000, 1000)).sum() > 100
        for none in (parcel, ley, perm):
            assert _inside(stones, none.buffer(-CELL)).sum() == 0


class TestShore:
    def test_a_band_at_the_water_line_none_in_deep_water(self):
        lake = box(300, 300, 700, 700)
        rows = cols = int(W / CELL)
        stones = _scatter(_raster(
            {"forest_mixed": [box(0, 0, 1000, 1000)]}, water_shapes=[lake],
        ))
        shore = stones.cls == STONE_CLASS_CODES["shore"]
        assert shore.sum() > 0.5 * STONE_RECIPES["shore"].per_ha * (
            lake.buffer(STONE_SHORE_LAND_M).area - lake.buffer(-STONE_SHORE_WATER_M).area
        ) / 1e4
        band = lake.buffer(STONE_SHORE_LAND_M + CELL).difference(
            lake.buffer(-STONE_SHORE_WATER_M - CELL))
        assert _inside(stones.take(shore), band).all()
        deep = lake.buffer(-STONE_SHORE_WATER_M - CELL)
        assert _inside(stones, deep).sum() == 0
        assert rows == cols

    def test_a_water_bed_mask_too(self):
        mask = np.zeros((int(D / CELL), int(W / CELL)), dtype=bool)
        mask[100:300, 100:300] = True            # rows from the north
        lake = box(200, D - 600, 600, D - 200)
        stones = _scatter(_raster({"forest_mixed": [box(0, 0, 1000, 1000)]}, water=mask))
        assert (stones.cls == STONE_CLASS_CODES["shore"]).sum() > 0
        assert _inside(stones, lake.buffer(-STONE_SHORE_WATER_M - CELL)).sum() == 0

    def test_no_shore_stones_on_no_ground(self):
        lake = box(300, 300, 700, 700)
        farm = box(0, 0, 1000, 500)
        stones = _scatter(_raster(
            {"forest_mixed": [box(0, 0, 1000, 1000)]}, no_land=[farm], water_shapes=[lake],
        ))
        shore = stones.take(stones.cls == STONE_CLASS_CODES["shore"])
        assert len(shore) > 0 and (shore.z > 500).all()
        assert _inside(stones, farm.buffer(-CELL)).sum() == 0


class TestBlockig:
    def test_dense_and_keeps_off_no_ground(self):
        blk = [box(100, 100, 300, 300)]
        farm = box(200, 0, 1000, 1000)
        stones = _scatter(_raster({}, no_land=[farm], blockig=blk))
        b = stones.cls == STONE_CLASS_CODES["blockig"]
        free = box(100, 100, 200, 300)
        assert b.sum() > 0.5 * STONE_RECIPES["blockig"].per_ha * free.area / 1e4
        assert _inside(stones, farm.buffer(-CELL)).sum() == 0

    def test_none_in_the_water_a_block_field_covers(self):
        """Blockig drawn over a lake (its outline is generalised) does not
        put stones in the deep water; the shore band keeps them."""
        lake = box(300, 300, 700, 700)
        stones = _scatter(_raster({}, water_shapes=[lake], blockig=[box(200, 200, 800, 800)]))
        b = stones.cls == STONE_CLASS_CODES["blockig"]
        assert _inside(stones.take(b), box(200, 200, 800, 800).difference(lake)).sum() > 1000
        assert _inside(stones, lake.buffer(-STONE_SHORE_WATER_M - CELL)).sum() == 0

    def test_budget_thins_blockig_first(self):
        raster = _raster({"rock": [box(0, 0, 1000, 500)]}, blockig=[box(0, 500, 1000, 1000)])
        rock, blk = STONE_CLASS_CODES["rock"], STONE_CLASS_CODES["blockig"]
        # 50 ha of rock and 50 ha of Blockig, at their recipes' densities.
        n_rock = 50 * RECIPES[rock].per_ha
        n_blk = 50 * RECIPES[blk].per_ha
        assert n_rock < 10_000 < n_rock + n_blk
        wanted, factor = st.budget(raster, RECIPES, max_objects=10_000)
        assert wanted[rock] < 10_000 < wanted[rock] + wanted[blk]
        assert factor[rock] == 1.0
        assert factor[blk] == pytest.approx((10_000 - n_rock) / n_blk, rel=0.01)
        assert abs(len(_scatter(raster, factor=factor)) - 10_000) < 500
        # Less than the rock alone: Blockig goes, then the rest is thinned.
        cap = int(n_rock * 0.8)
        wanted, factor = st.budget(raster, RECIPES, max_objects=cap)
        assert factor[blk] == 0.0 and factor[rock] == pytest.approx(0.8, rel=0.01)
        assert abs(len(_scatter(raster, factor=factor)) - cap) < 0.15 * cap
        assert st.budget(raster, RECIPES)[1] == {c: 1.0 for c in RECIPES}

    def test_the_cap_is_the_owners(self):
        assert STONE_MAX_OBJECTS == 250_000


# --------------------------------------------------------------------------- clear ground, trees


class TestClearGround:
    def test_stones_keep_off_roads_but_shore_stones_lie_at_the_water(self):
        stones = st.Stones(
            np.array(["GraniteStone_01"] * 3, dtype=object),
            np.array([STONE_CLASS_CODES["fell"], STONE_CLASS_CODES["shore"],
                      STONE_CLASS_CODES["fell"]], dtype=np.uint8),
            np.array([10.0, 50.0, 90.0]), np.zeros(3), np.array([10.0, 10.0, 10.0]),
            np.zeros(3), np.zeros(3), np.zeros(3), np.ones(3),
        )
        road = box(0, 0, 20, 20)
        water = box(40, 0, 60, 20)
        kept, dropped = st.drop_on_clear_ground(stones, [road, water], {id(water)})
        assert dropped == 1 and list(kept.x) == [50.0, 90.0]
        # The same water, not marked as water: the shore stone goes too.
        kept, dropped = st.drop_on_clear_ground(stones, [road, water], set())
        assert dropped == 2 and list(kept.x) == [90.0]

    def test_trees_keep_off_large_stones(self):
        xz = np.array([[100.0, 100.0]])
        x = np.array([100.5, 103.0, 200.0])
        z = np.array([100.0, 100.0, 200.0])
        ok = st.trees_clear_of_stones(x, z, xz, np.array([1.5]), 0.5)
        assert list(ok) == [False, True, True]
        assert st.trees_clear_of_stones(x, z, np.zeros((0, 2)), np.zeros(0), 0.5).all()

    def test_local_geometry_from_either_transformer(self):
        class Arrays:
            def wgs84_to_local_arrays(self, lon, lat):
                return np.asarray(lon) * 1000, np.asarray(lat) * 1000

        class Points:
            def transform_points(self, pts):
                return [{"x": p["x"] * 1000, "z": p["y"] * 1000} for p in pts]

        geom = box(0.1, 0.1, 0.2, 0.2)
        for t in (Arrays(), Points()):
            local = st.local_geometry_fn(t, 1000, 1000)(geom)
            assert local.equals(box(100, 100, 200, 200))
        assert st.local_geometry_fn(Arrays(), 1000, 1000)(box(5, 5, 6, 6)) is None


# --------------------------------------------------------------------------- the generator


class TestTheGenerator:
    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory):
        from tests.test_forest_planter import _collection, _generate, _poly, _ring

        land_use = _collection(
            _poly(_ring(0.2, 0.2, 0.6, 0.6), type="farmland"),
            _poly(_ring(1.4, 1.4, 1.8, 1.8), type="bare_rock"),
        )
        gen, layers = _generate(tmp_path_factory.mktemp("stones"), obstacles=False,
                                land_use=land_use)
        return gen, layers

    def test_a_stones_layer_with_stones_on_rock_and_in_forest(self, generated):
        import re

        gen, layers = generated
        assert "stones" in layers
        xz = np.array([
            (float(a), float(c)) for a, _b, c in
            re.findall(r"^ coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)$", layers["stones"], re.M)
        ])
        summary = gen.stone_summary()
        assert summary["stone_count"] == len(xz) > 0 and not summary["failed"]
        assert summary["by_class"].get("rock", 0) > 0
        assert summary["by_class"].get("forest_coniferous", 0) > 0
        # Control above, none on the farmland (in metres x1000).
        farm = box(200, 200, 600, 600).buffer(-CELL)
        assert shapely.contains_xy(farm, xz[:, 0], xz[:, 1]).sum() == 0
        assert sum(summary["by_prefab"].values()) == summary["stone_count"]

    def test_the_layer_is_relative_y_top_level(self, generated):
        _gen, layers = generated
        body = layers["stones"]
        assert "SCR_IndestructibleEnvironmentalEntity : \"{" in body
        assert not re.search(r"^ coords \S+ (?!0\.000)\S+ ", body, re.M)


import re  # noqa: E402  (used in the class above)


# --------------------------------------------------------------------------- Blockig file


def _gp_blob(geom) -> bytes:
    """A GeoPackage blob: magic, version, flags (little endian, 2D envelope),
    srs id, envelope, WKB."""
    minx, miny, maxx, maxy = geom.bounds
    flags = 0x01 | (1 << 1)
    return (b"GP" + bytes([0, flags]) + struct.pack("<i", 3006)
            + struct.pack("<4d", minx, maxx, miny, maxy) + geom.wkb)


def _make_gpkg(path: Path, rows, srs=3006, table="markframkomlighet", geom_col="geom"):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, "
                "geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, ?, 'MULTIPOLYGON', ?, 0, 0)",
                (table, geom_col, srs))
    con.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, objekttypnr INTEGER, "
                f"{geom_col} BLOB)")
    con.executemany(f"INSERT INTO {table} VALUES (?, ?, ?)", rows)
    con.commit()
    con.close()


ORIGIN = (650_000.0, 6_600_000.0)
BLK = box(ORIGIN[0] + 100, ORIGIN[1] + 100, ORIGIN[0] + 300, ORIGIN[1] + 200)
FAR = box(ORIGIN[0] + 90_000, ORIGIN[1], ORIGIN[0] + 90_100, ORIGIN[1] + 100)
OTHER = box(ORIGIN[0] + 400, ORIGIN[1] + 400, ORIGIN[0] + 500, ORIGIN[1] + 500)
MAP_BOX = (ORIGIN[0], ORIGIN[1], ORIGIN[0] + 2000, ORIGIN[1] + 2000)


def _good_rows():
    return [(1, 1573, _gp_blob(BLK)), (2, 1573, _gp_blob(FAR)), (3, 1572, _gp_blob(OTHER))]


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


class TestBlockigFile:
    def test_gpkg_geometry_header(self):
        assert st is not None
        from services.user_geodata import gpkg_geometry
        assert gpkg_geometry(_gp_blob(BLK)).equals(BLK)
        with pytest.raises(ValueError):
            gpkg_geometry(b"XXXXXXXXXX")

    def test_not_sweden_does_not_look(self, monkeypatch):
        from services.user_geodata import load_blockig
        monkeypatch.setenv("USER_GEODATA_DIR", "/does/not/exist")
        assert load_blockig(["NO"], MAP_BOX).status == "not_sweden"

    def test_unset_or_blank_is_off(self, monkeypatch):
        from services.user_geodata import load_blockig
        monkeypatch.delenv("USER_GEODATA_DIR", raising=False)
        assert load_blockig(["SE"], MAP_BOX).status == "off"
        monkeypatch.setenv("USER_GEODATA_DIR", "  ")
        assert load_blockig(["SE"], MAP_BOX).status == "off"

    def test_an_empty_folder_is_off(self, geodata):
        from services.user_geodata import load_blockig
        (geodata / ".keep").write_text("")
        assert load_blockig(["SE"], MAP_BOX).status == "off"

    def test_missing(self, geodata, tmp_path, monkeypatch):
        from services.user_geodata import load_blockig
        (geodata / "something_else.gpkg").write_text("x")
        r = load_blockig(["SE"], MAP_BOX)
        assert r.status == "missing" and "mark_sverige.gpkg" in r.looked_at
        monkeypatch.setenv("USER_GEODATA_DIR", str(tmp_path / "gone"))
        assert load_blockig(["SE"], MAP_BOX).status == "missing"

    def test_the_wrong_file_is_invalid(self, geodata):
        from services.user_geodata import load_blockig
        (geodata / "mark_sverige.gpkg").write_text("not a database at all " * 100)
        assert load_blockig(["SE"], MAP_BOX).status == "invalid"

    def test_another_geopackage_is_invalid(self, geodata):
        from services.user_geodata import load_blockig
        _make_gpkg(geodata / "mark_sverige.gpkg", _good_rows(), table="vagar")
        assert load_blockig(["SE"], MAP_BOX).status == "invalid"
        (geodata / "mark_sverige.gpkg").unlink()
        _make_gpkg(geodata / "mark_sverige.gpkg", _good_rows(), srs=4326)
        assert load_blockig(["SE"], MAP_BOX).status == "invalid"

    def test_a_damaged_file_is_unreadable(self, geodata):
        from services.user_geodata import load_blockig
        _make_gpkg(geodata / "mark_sverige.gpkg", [(1, 1573, b"GP\x00\x0ebroken")])
        r = load_blockig(["SE"], MAP_BOX)
        assert r.status == "unreadable" and r.looked_at.endswith("mark_sverige.gpkg")

    def test_read_from_the_gpkg_only_blockig_near_the_map(self, geodata):
        from services.user_geodata import load_blockig
        _make_gpkg(geodata / "mark_sverige.gpkg", _good_rows())
        r = load_blockig(["SE"], MAP_BOX)
        assert r.status == "ok" and r.cache_built and r.total_in_source == 2
        assert len(r.polygons) == 1 and r.polygons[0].equals(BLK)
        s = r.summary()
        assert s["used"] is True and s["polygons"] == 1 and s["hectares"] == pytest.approx(2.0)
        again = load_blockig(["SE"], MAP_BOX)
        assert again.status == "ok" and not again.cache_built

    def test_the_cache_is_rebuilt_for_a_new_file(self, geodata):
        from services.user_geodata import load_blockig
        path = geodata / "mark_sverige.gpkg"
        _make_gpkg(path, _good_rows()[:1])
        assert load_blockig(["SE"], MAP_BOX).total_in_source == 1
        path.unlink()
        _make_gpkg(path, _good_rows())
        later = time.time() + 10
        os.utime(path, (later, later))
        r = load_blockig(["SE"], MAP_BOX)
        assert r.cache_built and r.total_in_source == 2

    def test_read_from_the_zip(self, geodata, tmp_path):
        from services.user_geodata import load_blockig
        src = tmp_path / "mark_sverige.gpkg"
        _make_gpkg(src, _good_rows())
        with zipfile.ZipFile(geodata / "mark_sverige.zip", "w") as z:
            z.write(src, "topografi50/mark_sverige.gpkg")
        r = load_blockig(["SE"], MAP_BOX)
        assert r.status == "ok" and len(r.polygons) == 1
        import config
        leftovers = [p.name for p in (Path(config.OUTPUT_DIR) / ".user_geodata_cache").iterdir()]
        assert leftovers == ["blockig_mark.sqlite"]

    def test_a_zip_without_a_gpkg_is_invalid(self, geodata):
        from services.user_geodata import load_blockig
        with zipfile.ZipFile(geodata / "mark_sverige.zip", "w") as z:
            z.writestr("readme.txt", "hello")
        assert load_blockig(["SE"], MAP_BOX).status == "invalid"

    def test_terrain_local_and_cut_to_the_map(self):
        from services.user_geodata import to_terrain_local

        class T:
            terrain_bounds_projected = (ORIGIN[0], ORIGIN[1], ORIGIN[0] + 2000, ORIGIN[1] + 2000)
            crs = "EPSG:3006"

        local = to_terrain_local([BLK, FAR], T())
        assert len(local) == 1 and local[0].equals(box(100, 100, 300, 200))


# --------------------------------------------------------------------------- the job


def _job():
    from services.map_generator import MapGenerationJob
    return MapGenerationJob("stones-test", [], {}, "session")


class TestTheJob:
    @pytest.mark.parametrize("status, level, degraded", [
        ("off", "info", []),
        ("missing", "warning", []),
        ("invalid", "warning", []),
        ("unreadable", "warning", ["blockig_unreadable"]),
    ])
    def test_each_case_is_said(self, status, level, degraded):
        from services.map_generator import note_blockig
        from services.user_geodata import BlockigResult

        job = _job()
        meta = note_blockig(job, BlockigResult(status, looked_at="/x/mark_sverige.gpkg"))
        assert meta["status"] == status and meta["used"] is False
        said = [entry for entry in job.logs if "Blockig mark):" in entry["message"]]
        assert [entry["level"] for entry in said] == [level]
        assert [d["key"] for d in job.degradations] == degraded

    def test_not_sweden_is_silent(self):
        from services.map_generator import note_blockig
        from services.user_geodata import BlockigResult

        job = _job()
        assert note_blockig(job, BlockigResult("not_sweden")) is None
        assert job.logs == [] and job.degradations == []

    def test_read(self):
        from services.map_generator import note_blockig
        from services.user_geodata import BlockigResult

        job = _job()
        meta = note_blockig(job, BlockigResult(
            "ok", looked_at="/x/mark_sverige.gpkg", source="/x/mark_sverige.gpkg",
            polygons=[BLK], cache_built=True, total_in_source=19700))
        assert meta["used"] and meta["polygons"] == 1
        assert "1 polygon(s)" in job.logs[0]["message"] and job.logs[0]["level"] == "success"

    def test_stones_recorded_and_flagged(self):
        from services.map_generator import note_stones

        base = {"stone_count": 10, "failed": False, "thinned": False,
                "max_objects": STONE_MAX_OBJECTS}
        job, metadata = _job(), {}
        note_stones(job, metadata, base, {"status": "off"})
        assert metadata["stones"]["stone_count"] == 10
        assert metadata["stones"]["blockig_mark"] == {"status": "off"}
        assert job.degradations == [] and metadata["degraded_run"] == []

        job, metadata = _job(), {}
        note_stones(job, metadata, {**base, "thinned": True}, None)
        assert [d["key"] for d in metadata["degraded_run"]] == ["stones_thinned"]
        assert "250 000" in metadata["degraded_run"][0]["detail"]

        job, metadata = _job(), {}
        note_stones(job, metadata, {**base, "failed": True, "stone_count": 0}, None)
        assert [d["key"] for d in metadata["degraded_run"]] == ["stones_not_placed"]


# --------------------------------------------------------------------------- guide and manifest


def _stones_meta(**over):
    block = {"stone_count": 1234, "by_class": {"forest_mixed": 1000, "shore": 234},
             "thinned": False, "max_objects": STONE_MAX_OBJECTS,
             "blockig_mark": {"status": "ok", "used": True, "polygons": 7}}
    block.update(over)
    return block


class TestGuideAndManifest:
    def _guide(self, stones, tmp_path):
        from tests.test_forest_planter import _guide, _guide_metadata

        metadata = _guide_metadata()
        # The section sits among the road steps, as landmarks' does.
        metadata["roads"] = {"total_segments": 3, "by_surface": {"asphalt": 3}}
        if stones is not None:
            metadata["stones"] = stones
        return _guide(metadata, tmp_path)

    def test_the_guide_names_the_layer(self, tmp_path):
        guide = self._guide(_stones_meta(), tmp_path)
        assert "### Step 5.1f: Stones (base game)" in guide
        assert "`stones.layer` holds **1234** granite stones" in guide
        assert "1000 in mixed forest" in guide and "234 in the shore band" in guide
        assert "gave 7 block field(s)" in guide
        assert "thinned" not in guide.split("Step 5.1f")[1].split("###")[0]

    def test_the_guide_says_thinned_and_an_unusable_file(self, tmp_path):
        guide = self._guide(_stones_meta(
            thinned=True, blockig_mark={"status": "unreadable", "used": False}), tmp_path)
        section = guide.split("Step 5.1f")[1].split("\n### ")[0]
        assert "were thinned" in section and "not usable (unreadable)" in section

    def test_a_map_without_roads_still_names_them(self, tmp_path):
        from tests.test_forest_planter import _guide, _guide_metadata

        metadata = _guide_metadata()
        metadata["stones"] = _stones_meta()
        guide = _guide(metadata, tmp_path)
        assert "No roads were found" in guide
        assert "`stones.layer` holds **1234** granite stones" in guide

    def test_no_section_without_stones(self, tmp_path):
        assert "Step 5.1f" not in self._guide(None, tmp_path)
        assert "Step 5.1f" not in self._guide(
            _stones_meta(stone_count=0, by_class={}, blockig_mark={"status": "off"}), tmp_path)

    def test_the_manifest(self):
        from services.import_manifest import _stones

        assert _stones(None) == {"detected": False}
        block = _stones(_stones_meta())
        assert block["detected"] is True and block["stone_count"] == 1234


class TestLawnsAndYards:
    """#428 paints a lawn round each house and a yard round works and barns,
    from the building's box out to its reach; the generator records that
    ground as clear, so no stone lies on it. Bare rock (25 per ha) under the
    houses is the control: the ground round the yards is full of stones."""

    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory):
        from tests.test_forest_planter import _collection, _generate, _poly, _ring

        rock = _collection(_poly(_ring(1.04, 1.09, 1.22, 1.24), type="bare_rock"))
        gen, layers = _generate(tmp_path_factory.mktemp("yards"), land_use=rock)
        return gen, layers

    def test_no_stone_on_a_lawn_or_yard(self, generated):
        from services.building_yards import yard_of

        gen, layers = generated
        xz = np.array([
            (float(a), float(c)) for a, _b, c in
            re.findall(r"^ coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)$", layers["stones"], re.M)
        ])
        buildings = gen.building_data["buildings"]
        yards = [yard_of(b) for b in buildings]
        assert len(gen._building_boxes) == len(buildings) == 5
        assert all(y is not None and y[0] == "lawn" for y in yards)
        r = np.array([gen.stones.radius()[i] for i in range(len(gen.stones))])
        pts = shapely.points(gen.stones.x, gen.stones.z)
        assert len(xz) == len(gen.stones)
        near_total = 0
        for ring, (_kind, reach) in zip(gen._building_boxes, yards):
            lawn = Polygon(ring).buffer(reach)
            # No stone reaches the lawn ...
            assert not np.any(shapely.distance(lawn, pts) < r - 1e-6)
            # ... while the rock just beyond it holds stones (control).
            near_total += int(shapely.contains_xy(
                lawn.buffer(15.0).difference(lawn.buffer(4.0)), gen.stones.x, gen.stones.z,
            ).sum())
        # (rock at 25 per ha: ~10 expected in the 4-15 m rings)
        assert near_total > 5


class TestBigLakeIsNotValidatedWhole:
    """A lake like Vänern (#422 follow-up): one polygon far bigger than the
    map, with thousands of islands, nearly all outside it. Validating all of
    it held the GIL for 19 s; the islands and parts wholly outside the frame
    are dropped first, and what is left inside the frame is the same."""

    class Ident:
        def wgs84_to_local_arrays(self, lon, lat):
            return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)

    @staticmethod
    def lake(bad_island_outside=False):
        # 60 x 60 km lake round a 1 km map; islands every 400 m.
        holes = []
        for x in np.arange(-29_800.0, 30_000.0, 400.0):
            for z in np.arange(-29_800.0, 30_000.0, 400.0):
                holes.append([(x, z), (x + 50, z), (x + 50, z + 50), (x, z + 50)])
        if bad_island_outside:
            # A bow-tie island far outside the map: the whole lake is invalid.
            holes.append([(20_010, 20_010), (20_090, 20_090), (20_090, 20_010), (20_010, 20_090)])
        return Polygon([(-30_000, -30_000), (30_000, -30_000), (30_000, 30_000), (-30_000, 30_000)], holes)

    def test_result_equals_the_unpruned_cut(self):
        lake = self.lake()
        assert len(lake.interiors) > 20_000
        got = st.local_geometry_fn(self.Ident(), 1000, 1000)(lake)
        frame = box(-50, -50, 1050, 1050)
        want = shapely.make_valid(lake).intersection(frame)
        assert got.symmetric_difference(want).area == pytest.approx(0.0, abs=1e-6)
        assert got.area < frame.area                      # islands inside are kept

    def test_islands_outside_are_never_validated(self, monkeypatch):
        seen = []
        real = shapely.is_valid
        monkeypatch.setattr(shapely, "is_valid", lambda g: seen.append(g) or real(g))
        made = []
        real_make = shapely.make_valid
        monkeypatch.setattr(shapely, "make_valid", lambda g: made.append(g) or real_make(g))
        got = st.local_geometry_fn(self.Ident(), 1000, 1000)(self.lake(bad_island_outside=True))
        assert len(seen) == 1
        # Only islands touching the 1.1 km frame (+1 m) reach validation: ~16 of 22 000.
        assert 0 < len(seen[0].interiors) <= 25
        # The bad island outside was dropped, so nothing needed repairing.
        assert made == []
        assert got is not None and got.is_valid

    def test_drop_rings_outside_keeps_what_touches(self):
        poly = Polygon(
            [(-100, -100), (200, -100), (200, 200), (-100, 200)],
            [[(10, 10), (20, 10), (20, 20), (10, 20)],          # inside
             [(-5, 40), (5, 40), (5, 50), (-5, 50)],            # straddles the edge
             [(150, 150), (160, 150), (160, 160), (150, 160)]],  # outside
        )
        part_out = box(500, 500, 600, 600)
        multi = shapely.MultiPolygon([poly, part_out])
        out = st.drop_rings_outside(multi, (0, 0, 100, 100))
        assert out.geom_type == "Polygon" and len(out.interiors) == 2
        assert st.drop_rings_outside(part_out, (0, 0, 100, 100)) is None
        assert st.drop_rings_outside(box(0, 0, 1, 1), (0, 0, 100, 100)).equals(box(0, 0, 1, 1))


# --------------------------------------------------------------------------- clusters lie along the ground (#529)


def _axes(pitch, yaw, roll):
    """(right, up, forward) of Enfusion ``angles`` in degrees: yaw about Y,
    pitch about the turned X (positive lifts +Z), roll about the turned Z
    (positive dips +X); see forest_decor.axes_to_angles."""
    p, y, r = np.radians([pitch, yaw, roll])
    f0 = np.array([np.sin(y), 0.0, np.cos(y)])
    r0 = np.array([np.cos(y), 0.0, -np.sin(y)])
    u0 = np.array([0.0, 1.0, 0.0])
    fwd = np.cos(p) * f0 + np.sin(p) * u0
    up1 = np.cos(p) * u0 - np.sin(p) * f0
    right = np.cos(r) * r0 - np.sin(r) * up1
    up = np.cos(r) * up1 + np.sin(r) * r0
    return right, up, fwd


class _Plane:
    """A TerrainHeights stand-in: a plane rising ``deg`` towards +x."""

    def __init__(self, deg):
        self.k = np.tan(np.radians(deg))

    def at(self, x, z):
        return 10.0 + self.k * np.asarray(x, dtype=np.float64) + 0.0 * np.asarray(z)


def _one(prefab, pitch, yaw, roll, scale=1.0, x=50.0, z=50.0):
    return st.Stones(np.array([prefab]), np.array([1], dtype=np.uint8), np.array([x]),
                     np.array([0.0]), np.array([z]), np.array([pitch]), np.array([yaw]),
                     np.array([roll]), np.array([scale]))


def _lift(stones, ground, k=0):
    """How far the highest corner and edge midpoint of the stone's footprint
    (its reach, at y 0 in the stone's own frame) rises above the ground."""
    right, _up, fwd = _axes(stones.pitch[k], stones.yaw[k], stones.roll[k])
    r = stones.radius()[k]
    worst = -np.inf
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        off = r * (np.cos(a) * right + np.sin(a) * fwd)
        px, py, pz = stones.x[k] + off[0], ground.at(stones.x[k], stones.z[k]) + off[1], stones.z[k] + off[2]
        worst = max(worst, py - float(ground.at(px, pz)))
    return worst


class TestClustersFollowTheGround:
    from config.stones import STONE_CLUSTER_LEAN_DEG as LEAN, STONE_UPRIGHT_TILT_DEG as TILT

    @pytest.mark.parametrize("slope", [0.0, 8.0, 15.0, 25.0])
    @pytest.mark.parametrize("yaw", [0.0, 37.0, 90.0, -135.0])
    def test_a_cluster_drawn_with_the_full_lean_stays_on_the_ground(self, slope, yaw):
        ground = _Plane(slope)
        drawn = _one("Granite_Cluster_02", self.TILT, yaw, -self.TILT)
        # Control: as drawn, the cluster's rim leaves the ground (#528 measured up to 0.68 m).
        assert _lift(drawn, ground) > 0.12
        laid = st.follow_ground(drawn, ground)
        r = laid.radius()[0]
        # Tilted by at most LEAN about each axis off the slope; measured
        # straight up, the rim's height over a slope is its distance / cos.
        allowed = 1e-6 + r * np.sin(np.radians(self.LEAN * np.sqrt(2))) / np.cos(np.radians(slope))
        assert _lift(laid, ground) <= allowed <= 0.2
        _right, up, _fwd = _axes(laid.pitch[0], laid.yaw[0], laid.roll[0])
        normal = np.array([-np.tan(np.radians(slope)), 1.0, 0.0])
        normal /= np.linalg.norm(normal)
        assert np.degrees(np.arccos(np.clip(up @ normal, -1, 1))) <= self.LEAN * np.sqrt(2) + 1e-6

    def test_it_keeps_the_bearing_the_position_and_single_stones(self):
        ground = _Plane(12.0)
        both = st.concat_stones(_one("Granite_Cluster_03", 0.0, 70.0, 0.0),
                                _one("GraniteStone_01", 61.0, 70.0, -120.0, x=80.0))
        laid = st.follow_ground(both, ground)
        np.testing.assert_array_equal(laid.x, both.x)
        np.testing.assert_array_equal(laid.z, both.z)
        np.testing.assert_array_equal(laid.y, both.y)
        assert (laid.pitch[1], laid.yaw[1], laid.roll[1]) == (61.0, 70.0, -120.0)
        _r, _u, fwd = _axes(laid.pitch[0], laid.yaw[0], laid.roll[0])
        assert abs(np.degrees(np.arctan2(fwd[0], fwd[2])) - 70.0) < 1e-6

    def test_off_the_terrain_it_keeps_the_scaled_lean(self):
        class _Nan:
            def at(self, x, z):
                return np.full(np.shape(np.asarray(x, dtype=float)), np.nan)

        laid = st.follow_ground(_one("Granite_ForestCluster_02", 8.0, 10.0, -4.0), _Nan())
        assert laid.pitch[0] == pytest.approx(8.0 * self.LEAN / self.TILT)
        assert laid.roll[0] == pytest.approx(-4.0 * self.LEAN / self.TILT)


class TestTheGeneratorLaysClustersOnTheGround:
    def test_every_cluster_in_the_layer_lies_along_the_terrain(self, tmp_path):
        from config.stones import STONE_CLUSTER_LEAN_DEG, STONE_GROUND_FOLLOW_PREFABS
        from tests.test_forest_planter import _collection, _generate, _poly, _ring

        land_use = _collection(_poly(_ring(1.4, 1.4, 1.8, 1.8), type="bare_rock"))
        gen, layers = _generate(tmp_path, obstacles=False, land_use=land_use)
        ground, _ = gen._built_ground()
        rows = re.findall(r'Granite/(\w+)\.et" \{\n coords (\S+) \S+ (\S+)\n angles (\S+) (\S+) (\S+)',
                          layers["stones"])
        clusters = [r for r in rows if r[0] in STONE_GROUND_FOLLOW_PREFABS]
        assert len(clusters) > 20, "populated control: the forest scatters clusters"
        tilt_off = []
        for _name, x, z, pitch, yaw, roll in clusters:
            x, z = float(x), float(z)
            _r, up, _f = _axes(float(pitch), float(yaw), float(roll))
            d = 2.0
            n = np.array([-(ground.at(x + d, z) - ground.at(x - d, z)) / (2 * d), 1.0,
                          -(ground.at(x, z + d) - ground.at(x, z - d)) / (2 * d)])
            n /= np.linalg.norm(n)
            tilt_off.append(np.degrees(np.arccos(np.clip(up @ n, -1, 1))))
        # Rounded angles in the layer and a normal over 2 m, not the stone's reach.
        assert max(tilt_off) <= STONE_CLUSTER_LEAN_DEG * np.sqrt(2) + 1.0

    def test_a_failing_ground_follow_keeps_the_stones_layer(self, tmp_path, monkeypatch, caplog):
        from config.stones import STONE_GROUND_FOLLOW_PREFABS
        from tests.test_forest_planter import _collection, _generate, _poly, _ring

        def boom(stones, heights):
            raise ValueError("bad heights sample")

        monkeypatch.setattr(st, "follow_ground", boom)
        land_use = _collection(_poly(_ring(1.4, 1.4, 1.8, 1.8), type="bare_rock"))
        with caplog.at_level("WARNING"):
            gen, layers = _generate(tmp_path, obstacles=False, land_use=land_use)
        summary = gen.stone_summary()
        assert not summary["failed"] and "stones" in layers
        assert summary["stone_count"] > 0
        rows = re.findall(r'Granite/(\w+)\.et" \{', layers["stones"])
        assert len(rows) == summary["stone_count"]
        clusters = sum(name in STONE_GROUND_FOLLOW_PREFABS for name in rows)
        assert clusters > 0 and summary["clusters_ground_follow_failed"] == clusters
        assert "not laid along the ground" in caplog.text

    def test_a_working_ground_follow_counts_no_failure(self, tmp_path):
        from tests.test_forest_planter import _collection, _generate, _poly, _ring

        land_use = _collection(_poly(_ring(1.4, 1.4, 1.8, 1.8), type="bare_rock"))
        gen, _layers = _generate(tmp_path, obstacles=False, land_use=land_use)
        assert gen.stone_summary()["clusters_ground_follow_failed"] == 0


class TestTreesOffStonesWithAnIndex:
    """The stone index only skips stones that cannot matter: same answer."""

    @staticmethod
    def _scene(seed, n_stones=4000, size=4000.0):
        rng = np.random.default_rng(seed)
        xz = rng.uniform(0, size, (n_stones, 2))
        radius = rng.uniform(0.4, 3.5, n_stones)
        return rng, xz, radius

    @pytest.mark.parametrize("seed", range(6))
    def test_same_answer_for_a_small_plot(self, seed):
        rng, xz, radius = self._scene(seed)
        index = st.stone_index(xz)
        for _ in range(40):
            cx, cz = rng.uniform(0, 4000, 2)
            n = int(rng.integers(1, 60))
            x = cx + rng.uniform(-25, 25, n)
            z = cz + rng.uniform(-25, 25, n)
            # Some trees right on a stone, so the answer is not all True.
            k = int(rng.integers(0, len(xz)))
            x[0], z[0] = xz[k] + radius[k] * 0.5
            plain = st.trees_clear_of_stones(x, z, xz, radius, 0.5)
            fast = st.trees_clear_of_stones(x, z, xz, radius, 0.5, index=index)
            assert np.array_equal(plain, fast)

    def test_same_answer_for_trees_all_over_the_map(self):
        rng, xz, radius = self._scene(11)
        x, z = rng.uniform(0, 4000, (2, 60000))
        plain = st.trees_clear_of_stones(x, z, xz, radius, 0.5)
        fast = st.trees_clear_of_stones(x, z, xz, radius, 0.5, index=st.stone_index(xz))
        assert np.array_equal(plain, fast)
        assert 0 < (~plain).sum() < plain.size

    def test_a_tree_exactly_on_the_rim_is_found_both_ways(self):
        xz = np.array([[100.0, 100.0], [5000.0, 5000.0]])
        radius = np.array([1.5, 1.5])
        x, z = np.array([102.0, 102.0001]), np.array([100.0, 100.0])
        plain = st.trees_clear_of_stones(x, z, xz, radius, 0.5)
        fast = st.trees_clear_of_stones(x, z, xz, radius, 0.5, index=st.stone_index(xz))
        assert list(plain) == list(fast) == [False, True]

    def test_far_stones_are_not_looked_at(self):
        """The point of the index: a plot's check does not grow with the map."""
        rng, xz, radius = self._scene(3, n_stones=20000, size=30000.0)
        index = st.stone_index(xz)
        x = 15000 + rng.uniform(-20, 20, 30)
        z = 15000 + rng.uniform(-20, 20, 30)
        rows = st._stones_in_reach(x, z, xz, float(radius.max()) + 0.5, index)
        assert rows.size < 20
        assert list(rows) == sorted(rows)

    def test_no_stones_no_index(self):
        assert st.stone_index(np.zeros((0, 2))) is None
