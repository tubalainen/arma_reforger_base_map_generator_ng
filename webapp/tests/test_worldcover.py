"""
ESA WorldCover in the gaps OSM leaves, outside the Nordics (#394, G5).

Owner, 2026-12-12: class 10 is forest (painted and planted), the uncertain classes paint as
the matching OSM type, patches under 0.5 ha are merged away. Coordinator: any OSM polygon
wins, and only outside the Nordics.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.surfaces import LAND_COVER_GRASS, LAND_COVER_SURFACES  # noqa: E402
from config.worldcover import WORLDCOVER_CLASSES, WORLDCOVER_RES_DEG  # noqa: E402
import services.worldcover as wc  # noqa: E402

RES = WORLDCOVER_RES_DEG


# --- the table ------------------------------------------------------------------

def test_every_legend_code_is_decided():
    assert set(WORLDCOVER_CLASSES) == {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


def test_every_added_type_has_a_surface_or_is_grass_on_purpose():
    for code, target in WORLDCOVER_CLASSES.items():
        if target is None:
            continue
        _, props = target
        key = props.get("type") or props.get("water_type")
        assert (key in LAND_COVER_SURFACES) != (key in LAND_COVER_GRASS), (code, key)


def test_owner_choices():
    assert WORLDCOVER_CLASSES[10] == ("forests", {"type": "forest"})
    assert WORLDCOVER_CLASSES[20][1]["type"] == "scrub"
    assert WORLDCOVER_CLASSES[60][1]["type"] == "bare_rock"
    assert WORLDCOVER_CLASSES[70][1]["type"] == "bare_rock"
    assert WORLDCOVER_CLASSES[100][1]["type"] == "fell"
    # Herbaceous wetland is kept open: a subtype the planter leaves without trees.
    from config.forest_trees import WETLAND_KEPT_OPEN
    assert WORLDCOVER_CLASSES[90][1]["wetland"] in WETLAND_KEPT_OPEN


@pytest.mark.parametrize("country, applies", [
    ("DE", True), ("NL", True), ("US", True),
    ("SE", False), ("NO", False), ("DK", False), ("FI", False), ("IS", False), (None, False),
])
def test_applies_outside_the_nordics(country, applies):
    assert wc.applies_to(country) is applies


# --- tiles and the grid -------------------------------------------------------------

@pytest.mark.parametrize("lat, lon, name", [
    (48, 6, "N48E006"), (51, 6, "N51E006"), (-3, -12, "S03W012"), (0, 0, "N00E000"),
    (-36, 174, "S36E174"),
])
def test_tile_name(lat, lon, name):
    assert wc.tile_name(lat, lon) == name


def test_tiles_floor_down_for_negative_coordinates():
    tiles = wc.tiles_for_bbox({"west": -0.1, "south": -0.1, "east": 0.1, "north": 0.1})
    assert sorted(t[0] for t in tiles) == ["N00E000", "N00W003", "S03E000", "S03W003"]


def test_bbox_across_a_tile_edge_reads_both_tiles():
    tiles = wc.tiles_for_bbox({"west": 5.98, "south": 50.98, "east": 6.02, "north": 51.02})
    assert sorted(t[0] for t in tiles) == ["N48E003", "N48E006", "N51E003", "N51E006"]


def _fake_world(code_at):
    """A reader over a fake global grid: ``code_at(row, col)`` on WorldCover's global pixels."""
    calls = []

    def reader(tile, grid):
        name, lat0, lon0 = tile
        calls.append(name)
        row0, col0, rows, cols = grid
        size = 3 * 12000
        t_row0 = round((90 - (lat0 + 3)) * 12000)
        t_col0 = round((lon0 + 180) * 12000)
        r_a, r_b = max(row0, t_row0), min(row0 + rows, t_row0 + size)
        c_a, c_b = max(col0, t_col0), min(col0 + cols, t_col0 + size)
        rr, cc = np.mgrid[r_a:r_b, c_a:c_b]
        return r_a - row0, c_a - col0, code_at(rr, cc).astype(np.uint8)
    return reader, calls


def test_mosaic_places_every_tile_on_the_global_grid():
    """Each pixel holds what the global grid says, across the tile edge at 51 N 6 E."""
    bbox = {"west": 5.99, "south": 50.99, "east": 6.01, "north": 51.01}
    # The tile a pixel comes from, coded: 10 north-west, 40 north-east, 30 south-west, 60 south-east.
    edge_row = round((90 - 51) * 12000)
    edge_col = round((6 + 180) * 12000)

    def code_at(r, c):
        return np.where(r < edge_row, np.where(c < edge_col, 10, 40),
                        np.where(c < edge_col, 30, 60))
    reader, calls = _fake_world(code_at)
    arr = wc.read_mosaic(bbox, reader=reader)
    row0, col0, rows, cols = wc.grid_for_bbox(bbox)
    assert sorted(calls) == ["N48E003", "N48E006", "N51E003", "N51E006"]
    er, ec = edge_row - row0, edge_col - col0
    assert arr[er - 1, ec - 1] == 10 and arr[er - 1, ec] == 40
    assert arr[er, ec - 1] == 30 and arr[er, ec] == 60


def test_marker_lands_where_its_coordinates_say():
    """A forest square on the global grid comes back as a polygon at the same lon/lat."""
    bbox = {"west": 6.0, "south": 51.0, "east": 6.02, "north": 51.012}
    lon_a, lon_b, lat_a, lat_b = 6.005, 6.010, 51.004, 51.008
    c_a, c_b = round((lon_a + 180) * 12000), round((lon_b + 180) * 12000)
    r_a, r_b = round((90 - lat_b) * 12000), round((90 - lat_a) * 12000)

    def code_at(r, c):
        return np.where((r >= r_a) & (r < r_b) & (c >= c_a) & (c < c_b), 10, 30)
    reader, _ = _fake_world(code_at)
    fill = wc.vectorise(wc.read_mosaic(bbox, reader=reader), bbox)
    from shapely.geometry import shape
    (forest,) = fill["forests"]
    w, s, e, n = shape(forest["geometry"]).bounds
    for got, want in ((w, lon_a), (e, lon_b), (s, lat_a), (n, lat_b)):
        assert abs(got - want) <= RES, (got, want)


def test_garbage_values_are_rejected():
    with pytest.raises(ValueError):
        wc.check_codes(np.array([[10, 7]], dtype=np.uint8))
    wc.check_codes(np.array([[0, 10, 100]], dtype=np.uint8))


# --- failures --------------------------------------------------------------------

BBOX = {"west": 6.0, "south": 51.0, "east": 6.02, "north": 51.012}


def test_a_missing_tile_is_sea_not_a_failure():
    def reader(tile, grid):
        raise wc.TileMissing(tile[0])
    arr = wc.read_mosaic(BBOX, reader=reader)
    assert not arr.any()


def test_a_failed_tile_is_retried_once():
    attempts = []
    good, _ = _fake_world(lambda r, c: np.full(r.shape, 40))

    def reader(tile, grid):
        attempts.append(tile[0])
        if len(attempts) == 1:
            raise OSError("connection reset")
        return good(tile, grid)
    arr = wc.read_mosaic(BBOX, reader=reader)
    assert len(attempts) == 2 and (arr == 40).all()


def test_a_tile_failing_twice_fails_the_read():
    def reader(tile, grid):
        raise OSError("down")
    with pytest.raises(OSError):
        wc.read_mosaic(BBOX, reader=reader)


def test_fetch_never_raises_and_marks_the_run(monkeypatch):
    def broken(*a, **k):
        raise OSError("down")
    monkeypatch.setattr(wc, "build_fill", broken)

    class Job:
        degradations: list = []
    job = Job()
    job.degradations = []
    assert asyncio.run(wc.fetch_worldcover_fill(BBOX, {}, job)) is None
    assert [d["key"] for d in job.degradations] == ["land_cover_worldcover_unavailable"]


# --- vectorising and OSM winning ------------------------------------------------------

def _square_world(code, lon_a=6.004, lon_b=6.012, lat_a=51.002, lat_b=51.008, rest=50):
    c_a, c_b = round((lon_a + 180) * 12000), round((lon_b + 180) * 12000)
    r_a, r_b = round((90 - lat_b) * 12000), round((90 - lat_a) * 12000)
    return _fake_world(lambda r, c: np.where(
        (r >= r_a) & (r < r_b) & (c >= c_a) & (c < c_b), code, rest))[0]


def _poly(w, s, e, n, props):
    return {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [
        [[w, s], [e, s], [e, n], [w, n], [w, s]]]}}


def test_cropland_becomes_farmland_in_the_gap():
    fill = wc.build_fill(BBOX, {}, reader=_square_world(40))
    assert [f["properties"]["type"] for f in fill["land_use"]] == ["farmland"]
    assert fill["counts"] == {"40": 1}
    assert fill["land_use"][0]["properties"]["source"] == "ESA WorldCover 2021 v200"


@pytest.mark.parametrize("collection, props", [
    ("land_use", {"type": "residential"}),    # a grass type: still OSM's
    ("land_use", {"type": "park"}),
    ("forests", {"type": "forest"}),
    ("water", {"water_type": "lake"}),
])
def test_any_osm_polygon_wins(collection, props):
    reader = _square_world(40)
    assert wc.build_fill(BBOX, {}, reader=reader)["land_use"]  # presence: farmland without OSM
    osm = {collection: {"type": "FeatureCollection",
                        "features": [_poly(6.0, 51.0, 6.02, 51.012, props)]}}
    assert wc.build_fill(BBOX, osm, reader=reader)["land_use"] == []


def test_osm_cuts_out_only_its_own_part():
    reader = _square_world(10)
    osm = {"land_use": {"features": [_poly(6.004, 51.002, 6.008, 51.008, {"type": "residential"})]}}
    from shapely.geometry import shape
    (forest,) = wc.build_fill(BBOX, osm, reader=reader)["forests"]
    w, s, e, n = shape(forest["geometry"]).bounds
    assert w >= 6.008 - RES and e == pytest.approx(6.012, abs=RES)


def test_a_patch_under_half_a_hectare_is_merged_away():
    # 0.0006 x 0.0006 degrees at 51 N is about 42 x 67 m = 0.28 ha.
    tiny = _square_world(10, 6.010, 6.0106, 51.005, 51.0056)
    assert wc.build_fill(BBOX, {}, reader=tiny)["forests"] == []
    big = _square_world(10, 6.010, 6.0115, 51.005, 51.0065)  # ~105 x 167 m = 1.7 ha
    assert len(wc.build_fill(BBOX, {}, reader=big)["forests"]) == 1


def test_built_and_water_add_nothing():
    for code in (50, 80):
        fill = wc.build_fill(BBOX, {}, reader=_square_world(code, rest=code))
        assert not any(fill[k] for k in ("forests", "land_use", "water")), code


def test_grassland_becomes_grassland_in_the_gap():
    # #422: WorldCover grassland carries the sparse stones of open grass; it
    # paints the base grass as before (LAND_COVER_GRASS).
    fill = wc.build_fill(BBOX, {}, reader=_square_world(30))
    assert [f["properties"]["type"] for f in fill["land_use"]] == ["grassland"]
    assert not fill["forests"] and not fill["water"]


def test_merge_appends_to_the_collections():
    osm = {"forests": {"type": "FeatureCollection", "features": [{"id": 1}]}}
    out = wc.merge_fill(osm, {"forests": [{"id": 2}], "land_use": [{"id": 3}], "water": []})
    assert [f["id"] for f in out["forests"]["features"]] == [1, 2]
    assert [f["id"] for f in out["land_use"]["features"]] == [3]
    assert osm["forests"]["features"] == [{"id": 1}]  # the input is not changed


# --- the pipeline ---------------------------------------------------------------------

@pytest.mark.parametrize("country, called", [("DE", True), ("SE", False), ("NO", False)])
def test_fetch_step_fills_in_outside_the_nordics(monkeypatch, tmp_path, country, called):
    import services.jordbruksverket as sjv_mod
    import services.map_generator as mg
    from config.lantmateriet import LANTMATERIET_CONFIG

    calls = []

    async def fake_fill(bbox, osm_data, job=None):
        calls.append(bbox)
        return {"forests": [_poly(6.0, 51.0, 6.01, 51.01, {"type": "forest"})],
                "land_use": [], "water": [], "counts": {"10": 1}}

    async def fake_path(*a, **k):
        return {"forests": {"type": "FeatureCollection", "features": []}}

    async def no_sjv(*a, **k):
        return None

    monkeypatch.setattr(wc, "fetch_worldcover_fill", fake_fill)
    monkeypatch.setattr(sjv_mod, "fetch_sjv_fields", no_sjv)
    monkeypatch.setattr(mg, "_fetch_features_sweden", fake_path)
    monkeypatch.setattr(mg, "step_fetch_osm", fake_path)
    monkeypatch.setattr(LANTMATERIET_CONFIG, "has_credentials", lambda: False)

    class Job:
        def __init__(self):
            self.feature_sources = {}
            self.worldcover_summary = None
            self.fields_summary = None
            self.degradations = []

    job = Job()
    out = asyncio.run(mg.step_fetch_features(BBOX, country, tmp_path, job))
    assert bool(calls) == called
    assert len(out["forests"]["features"]) == (1 if called else 0)
    if called:
        assert job.feature_sources["land_cover_fill"] == "ESA WorldCover 2021 v200"
        assert job.worldcover_summary["added_by_class"] == {"10": 1}
        assert (tmp_path / "osm_worldcover.geojson").exists()


def test_speckle_inside_a_forest_is_merged_into_it():
    """A 0.3 ha cropland speck inside a forest leaves no hole in the forest."""
    def code_at(r, c):
        lon = c / 12000 - 180
        lat = 90 - r / 12000
        speck = (6.0080 <= lon) & (lon < 6.0086) & (51.0050 <= lat) & (lat < 51.0056)
        return np.where(speck, 40, 10)
    reader, _ = _fake_world(code_at)
    fill = wc.build_fill(BBOX, {}, reader=reader)
    from shapely.geometry import shape
    assert fill["land_use"] == []
    (forest,) = fill["forests"]
    assert len(shape(forest["geometry"]).interiors) == 0


def test_the_live_reader_checks_the_codes(monkeypatch):
    import rasterio

    class FakeDs:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, band, window=None):
            return np.full((int(window.height), int(window.width)), 7, dtype=np.uint8)

    monkeypatch.setattr(rasterio, "open", lambda url: FakeDs())
    grid = wc.grid_for_bbox(BBOX)
    with pytest.raises(ValueError):
        wc._read_tile(wc.tiles_for_bbox(BBOX)[0], grid)


def test_the_live_reader_reads_a_404_as_sea(monkeypatch):
    import rasterio
    from rasterio.errors import RasterioIOError

    def missing(url):
        raise RasterioIOError("HTTP response code: 404")
    monkeypatch.setattr(rasterio, "open", missing)
    with pytest.raises(wc.TileMissing):
        wc._read_tile(wc.tiles_for_bbox(BBOX)[0], wc.grid_for_bbox(BBOX))
