"""
Ditches between neighbouring crop fields (issue #488).

Every guard first shows the ditch it guards against on the same fixture: two
fields that meet get one, so no exclusion can pass because nothing was cut.

The fixture (local metres, a plane): a rural road north-south at x = 500 with
its ditches, a track north-south at x = 300, and four crop parcels:

* A (150..490 x 300..500) and B (150..490 x 500..700) meet along z = 500,
  from the field edge at x = 150 to the main road's ditch, across the track;
* C (300..500 x 720..900) and D (500..700 x 720..900) meet along x = 500,
  which is the main road itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from config.field_ditches import (
    FIELD_DITCH_COUNTRIES,
    FIELD_DITCH_DEPTH_M,
    FIELD_DITCH_GAP_M,
    FIELD_DITCH_MIN_LENGTH_M,
)
from config.roads import ROAD_DITCH_BOTTOM_M, ROAD_DITCH_COUNTRIES, ROAD_DITCH_OUTER_M
from services.coordinate_transformer import CoordinateTransformer
from services.field_ditches import (
    CROSSING_TYPE,
    boundary_lines,
    field_polygons,
    plan_field_ditches,
)
from services.road_bed import build_road_bed
from services.utils.terrain_surface import sample_surface_local
from tests.test_road_ditches import BBOX, CELL, N, SIZE, X, _collection, _grid, _road

BOUNDARY_Z = 500.0
TRACK_X = 300.0


@pytest.fixture(autouse=True)
def _no_entrances(monkeypatch):
    """The road ditches unbroken, so where a field ditch meets one is the
    same on every run."""
    import services.road_bed as road_bed

    monkeypatch.setattr(road_bed, "ROAD_DITCH_CROSSING_EVERY_M", (1e9, 1e9))
    monkeypatch.setattr(road_bed, "ROAD_DITCH_WOBBLE_M", 0.0)


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:3006", terrain_size_m=SIZE)


def _parcel(tr, x0, z0, x1, z1, t="sjv_parcel_crop", **props):
    ring = [(x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0)]
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon",
                     "coordinates": [[list(tr.local_to_wgs84(x, z)) for x, z in ring]]},
        "properties": {"type": t, **props},
    }


def _fields(tr, **kw):
    return _collection(
        _parcel(tr, 150, 300, 490, 500, **kw), _parcel(tr, 150, 500, 490, 700, **kw),
        _parcel(tr, 300, 720, 500, 900, **kw), _parcel(tr, 500, 720, 700, 900, **kw),
    )


def _roads(tr):
    return _collection(
        _road(tr, [(X, z) for z in range(100, 925, 8)]),
        _road(tr, [(TRACK_X, z) for z in range(250, 750, 8)], highway="track", width=4.5),
    )


def _terrain():
    x, z = _grid()
    return 60.0 - 0.01 * x + 0.005 * z


def _plan(tr, fields=None, roads=None, rails=None, land_use=None):
    plan = plan_field_ditches(
        _fields(tr) if fields is None else fields, land_use,
        _roads(tr) if roads is None else roads, rails, tr,
    )
    assert plan is not None
    return plan


def _cut(tr, plan=None, **kw):
    plan = _plan(tr) if plan is None else plan
    terrain = _terrain()
    out, stats = build_road_bed(terrain, _roads(tr), tr, CELL, field_ditches=plan["lines"], **kw)
    assert stats is not None
    return terrain, out, stats


def _drop(terrain, out, xs, zs):
    """How far the ground was lowered at the points."""
    xs, zs = np.broadcast_arrays(np.asarray(xs, float), np.asarray(zs, float))
    return sample_surface_local(terrain, xs, zs, SIZE) - sample_surface_local(out, xs, zs, SIZE)


# ---------------------------------------------------------------------------
# Where the boundaries are
# ---------------------------------------------------------------------------

class TestTheBoundaries:
    def test_two_fields_that_meet_share_one_line(self, transformer):
        plan = _plan(transformer, roads=_collection())
        lines = plan["lines"]
        assert lines                                                   # presence
        z500 = [ln for ln in lines if all(abs(c[1] - BOUNDARY_Z) < 0.5 for c in ln.coords)]
        assert len(z500) == 1 and z500[0].length == pytest.approx(340.0, abs=1.0)

    def test_no_hook_where_a_side_edge_ends_near_the_neighbour(self, transformer):
        """The side edges of A end within the gap of B: they are no
        boundary between the two."""
        for line in _plan(transformer, roads=_collection())["lines"]:
            for x, z in line.coords:
                assert abs(z - BOUNDARY_Z) < 0.5 or abs(x - X) < 0.5

    def test_a_field_alone_has_none(self, transformer):
        assert plan_field_ditches(
            _collection(_parcel(transformer, 150, 300, 490, 500)), None, None, None, transformer,
        ) is None

    def test_fields_further_apart_than_the_gap_have_none(self, transformer):
        apart = 150 + 0.0, 500 + FIELD_DITCH_GAP_M + 2.0
        fields = _collection(
            _parcel(transformer, 150, 300, 490, 500),
            _parcel(transformer, apart[0], apart[1], 490, 700),
        )
        assert plan_field_ditches(fields, None, None, None, transformer)["lines"] == []

    def test_a_small_gap_is_still_a_boundary(self, transformer):
        fields = _collection(
            _parcel(transformer, 150, 300, 490, 500),
            _parcel(transformer, 150, 500 + FIELD_DITCH_GAP_M / 2, 490, 700),
        )
        assert plan_field_ditches(fields, None, None, None, transformer)["lines"]

    def test_a_corner_is_no_boundary(self):
        from shapely.geometry import box

        assert boundary_lines([box(0, 0, 100, 100), box(100, 100, 200, 200)]) == []
        short = FIELD_DITCH_MIN_LENGTH_M - 5.0
        assert boundary_lines([box(0, 0, 100, 100), box(100 - short, 100, 200, 200)]) == []


class TestWhichFields:
    def test_crop_and_row_crop_parcels(self, transformer):
        for t in ("sjv_parcel_crop", "sjv_parcel_row_crop"):
            assert plan_field_ditches(_fields(transformer, t=t), None, None, None, transformer)["lines"]

    @pytest.mark.parametrize("group,ditch", [("ley", True), ("fallow", True),
                                             ("pasture", False), ("meadow", False)])
    def test_arable_grass_is_a_field_pasture_is_not(self, transformer, group, ditch):
        fields = _fields(transformer, t="sjv_parcel_grass", crop_group=group)
        feats, _ = field_polygons(fields, None)
        assert bool(feats) is ditch

    def test_parcels_before_blocks_before_farmland(self, transformer):
        block = _parcel(transformer, 0, 0, 900, 900, t="sjv_block_crop", land_type="arable")
        farmland = _parcel(transformer, 0, 0, 900, 900, t="farmland")
        parcels = list(_fields(transformer)["features"])
        assert field_polygons(_collection(*parcels, block), _collection(farmland))[1] == "parcel"
        assert field_polygons(_collection(block, block), _collection(farmland))[1] == "block"
        assert field_polygons(None, _collection(farmland, farmland))[1] == "land_use"

    def test_osm_farmland_outside_sweden(self, transformer):
        land_use = _collection(*[
            {**f, "properties": {"type": "farmland"}} for f in _fields(transformer)["features"]
        ])
        plan = plan_field_ditches(None, land_use, None, None, transformer)
        assert plan["stats"]["source"] == "land_use" and plan["lines"]

    def test_the_countries_are_the_road_ditches(self):
        assert FIELD_DITCH_COUNTRIES == ROAD_DITCH_COUNTRIES


# ---------------------------------------------------------------------------
# Roads: not doubled, crossed with pipes
# ---------------------------------------------------------------------------

class TestRoads:
    def test_a_boundary_along_a_road_is_left_to_the_road_ditch(self, transformer):
        bare = _plan(transformer, roads=_collection())
        assert any(abs(c[0] - X) < 0.5 for ln in bare["lines"] for c in ln.coords)  # presence
        plan = _plan(transformer)
        assert plan["stats"]["dropped_along_roads_m"] >= 170.0
        for line in plan["lines"]:
            xs = np.array([c[0] for c in line.coords])
            assert not (np.abs(xs - X) < 0.5).all()

    def test_it_runs_on_into_the_road_ditch(self, transformer):
        """The line reaches into the road's ditch zone: the two meet."""
        (line,) = [ln for ln in _plan(transformer)["lines"]
                   if all(abs(c[1] - BOUNDARY_Z) < 0.5 for c in ln.coords)]
        assert max(c[0] for c in line.coords) >= X - 14.0

    def test_a_track_across_it_is_a_crossing(self, transformer):
        (c,) = _plan(transformer)["crossings"]
        assert c["water_type"] == CROSSING_TYPE and c["highway"] == "track"
        assert abs(c["x"] - TRACK_X) < 0.5 and abs(c["z"] - BOUNDARY_Z) < 0.5
        assert c["angle_deg"] == pytest.approx(90.0, abs=1.0)

    def test_no_crossing_where_the_ditch_ends_at_the_road(self, transformer):
        for c in _plan(transformer)["crossings"]:
            assert abs(c["x"] - X) > 20.0

    def test_a_bridge_is_no_crossing(self, transformer):
        bridge = _road(transformer, [(TRACK_X, z) for z in range(250, 750, 8)],
                       highway="track", width=4.5, bridge="yes")
        plan = _plan(transformer, roads=_collection(_road(transformer, [(X, z) for z in range(100, 925, 8)]), bridge))
        assert plan["crossings"] == []


# ---------------------------------------------------------------------------
# The cut
# ---------------------------------------------------------------------------

class TestTheCut:
    def test_it_is_cut_to_its_depth(self, transformer):
        terrain, out, stats = _cut(transformer)
        xs = np.arange(160.0, 290.0, 1.0)
        drop = _drop(terrain, out, xs, BOUNDARY_Z)
        assert drop.min() == pytest.approx(FIELD_DITCH_DEPTH_M, abs=0.05)
        assert stats["field_ditch_cells"] > 0 and stats["field_ditch"].any()

    def test_its_profile_is_the_road_ditch_s(self, transformer):
        terrain, out, _ = _cut(transformer)
        reach = ROAD_DITCH_BOTTOM_M / 2.0 + ROAD_DITCH_OUTER_M
        for x in (200.0, 400.0):
            across = _drop(terrain, out, x, BOUNDARY_Z + np.array([0.0, reach / 2 + 0.5, reach + CELL]))
            assert across[0] > across[1] > across[2]
            assert across[2] == pytest.approx(0.0, abs=1e-4)

    def test_nothing_is_raised(self, transformer):
        terrain, out, stats = _cut(transformer)
        bare_out, _ = build_road_bed(terrain, _roads(transformer), transformer, CELL)
        changed = out != bare_out
        assert changed.any()
        assert (out[changed] <= bare_out[changed] + 1e-4).all()

    def test_the_track_bed_fills_it(self, transformer):
        terrain, out, _ = _cut(transformer)
        assert _drop(terrain, out, TRACK_X - 20.0, BOUNDARY_Z) > 0.5          # presence
        assert abs(_drop(terrain, out, TRACK_X, BOUNDARY_Z)) < 0.05

    def test_it_joins_the_road_ditch(self, transformer):
        """Walking along the boundary to the road, the ground never rises
        back to the field's: the field ditch runs into the road ditch."""
        terrain, out, _ = _cut(transformer)
        xs = np.arange(400.0, X - 6.0, 1.0)
        assert (_drop(terrain, out, xs, BOUNDARY_Z) > 0.5).all()

    def test_without_lines_the_bed_is_bit_identical(self, transformer):
        terrain = _terrain()
        a, sa = build_road_bed(terrain, _roads(transformer), transformer, CELL)
        b, sb = build_road_bed(terrain, _roads(transformer), transformer, CELL, field_ditches=[])
        assert np.array_equal(a, b)
        assert sa["field_ditch"] is None and sb["field_ditch"] is None

    def test_not_through_water(self, transformer):
        terrain, out, _ = _cut(transformer)
        assert _drop(terrain, out, 200.0, BOUNDARY_Z) > 0.5                  # presence
        x, z = _grid()
        water = (np.abs(x - 200.0) < 20.0) & (np.abs(z - BOUNDARY_Z) < 20.0)
        _, out, stats = _cut(transformer, protect_mask=water)
        assert abs(_drop(terrain, out, 200.0, BOUNDARY_Z)) < 1e-4
        assert not (stats["field_ditch"] & water).any()

    def test_not_through_a_building_or_town(self, transformer):
        terrain, out, _ = _cut(transformer)
        assert _drop(terrain, out, 220.0, BOUNDARY_Z) > 0.5                  # presence
        x, z = _grid()
        town = (np.abs(x - 220.0) < 15.0) & (np.abs(z - BOUNDARY_Z) < 15.0)
        _, out, stats = _cut(transformer, no_ditch_mask=town)
        assert abs(_drop(terrain, out, 220.0, BOUNDARY_Z)) < 1e-4
        assert not (stats["field_ditch"] & town).any()

    def test_not_under_a_building_s_apron(self, transformer):
        terrain, out, _ = _cut(transformer)
        x, z = _grid()
        under = (np.abs(x - 240.0) < 6.0) & (np.abs(z - BOUNDARY_Z) < 6.0)
        apron = (np.abs(x - 240.0) < 10.0) & (np.abs(z - BOUNDARY_Z) < 10.0)
        _, out, stats = _cut(transformer, building_masks=(under, apron))
        assert not (stats["field_ditch"] & apron).any()
        assert abs(_drop(terrain, out, 240.0, BOUNDARY_Z)) < 1e-4

    def test_not_on_a_road(self, transformer):
        _, _, stats = _cut(transformer)
        assert stats["field_ditch"].any()                                     # presence
        assert not (stats["field_ditch"] & stats["flat"]).any()


# ---------------------------------------------------------------------------
# The heightmap step, the pipes and the paint
# ---------------------------------------------------------------------------

class TestTheStep:
    def _step(self, transformer, lines, monkeypatch=None):
        import services.heightmap_generator as hg

        out = {}
        result = hg._road_bed_step(
            _terrain(), _roads(transformer), transformer, CELL, None, None,
            field_ditches=lines, field_out=out,
        )
        return result, out

    def test_the_mask_comes_back(self, transformer):
        (_, stats, *_), out = self._step(transformer, _plan(transformer)["lines"])
        assert out["mask"] is not None and out["mask"].any()
        assert "field_ditch" not in stats                                     # popped: JSON-safe

    def test_a_failure_costs_the_field_ditches_only(self, transformer, monkeypatch):
        import services.road_bed as road_bed

        class _Job:
            def __init__(self):
                self.degradations = []

            def add_log(self, *a, **k):
                pass

        def boom(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(road_bed, "_cut_field_ditches", boom)
        import services.heightmap_generator as hg

        job = _Job()
        out = {}
        bedded, stats, *_ = hg._road_bed_step(
            _terrain(), _roads(transformer), transformer, CELL, None, job,
            field_ditches=_plan(transformer)["lines"], field_out=out,
        )
        assert stats is not None and stats["ditch_cells"] > 0                # the road ditches stay
        assert out["mask"] is None
        assert any("field_ditches_unavailable" in str(d) for d in job.degradations)

    def test_crossings_keep_pipes_only_with_a_ditch_both_sides(self, transformer):
        import services.heightmap_generator as hg

        plan = _plan(transformer)
        (_, stats, *_), out = self._step(transformer, plan["lines"])
        lines, crossings = hg._field_ditch_results(plan, out["mask"], stats, transformer, CELL, None)
        assert len(crossings) == 1                                            # presence
        assert stats["field_ditches"]["crossings_with_ditch_both_sides"] == 1
        # The ditch east of the track gone (water, a building): no pipes.
        x, _ = _grid()
        west = out["mask"] & (x < TRACK_X)
        assert west.any()
        _, none = hg._field_ditch_results(plan, west, dict(stats), transformer, CELL, None)
        assert none == []


class TestThePipes:
    def test_a_chain_under_the_track(self, transformer):
        from services.culverts import place_stream_culverts
        from services.forest_planter import TerrainHeights

        plan = _plan(transformer)
        _, out, _ = _cut(transformer, plan)
        pipes, counts = place_stream_culverts(plan["crossings"], TerrainHeights(out, CELL))
        assert counts["crossings_with_pipes"] == 1 and len(pipes) >= 2
        for p in pipes:
            assert abs(p["z"] - BOUNDARY_Z) < 1.0 and abs(p["x"] - TRACK_X) < 12.0
        # Open where the ditch is: both mouths in the channel.
        assert counts["open_mouths"] == 2

    def test_the_generator_writes_them(self, transformer, tmp_path):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        plan = _plan(transformer)
        _, out, _ = _cut(transformer, plan)
        gen = EnfusionProjectGenerator.__new__(EnfusionProjectGenerator)
        gen.ditch_entrances, gen.stream_crossings = [], []
        gen.field_ditch_crossings = list(plan["crossings"])
        gen.road_bridges = []
        from services.entity_naming import EntityNamer

        gen._namer = EntityNamer(*SIZE)
        gen._built_ground = lambda: (__import__("services.forest_planter", fromlist=["x"]).TerrainHeights(out, CELL), "")
        lines = gen._generate_culverts()
        assert gen.culvert_counts["field_ditch_pipes"] == len(lines) >= 2
        assert all("field ditch" in ln for ln in lines)
        # #480's shrub lines keep a clear ring round every pipe end: these too.
        assert len(gen._culvert_xz) == len(lines)


class TestThePaint:
    def test_no_crop_in_the_ditch(self, tmp_path):
        """A farmland field with a field ditch across it (vertex mask, the
        heightmap step's) is grass on the ditch and its verge, and crop
        elsewhere; the same field without the mask is crop there."""
        from PIL import Image

        from services.surface_mask_generator import generate_surface_masks
        from tests.test_field_margin import BOUNDS, H, W, _fc, _rect

        def masks(out, ditch):
            generate_surface_masks(
                elevation=np.full((H, W), 100.0, dtype=np.float32),
                osm_data={"roads": _fc([]), "forests": _fc([]), "water": _fc([]),
                          "buildings": _fc([]),
                          "land_use": _fc([_rect(100, 100, 300, 250, {"type": "farmland"})])},
                bounds=BOUNDS, cell_size_m=1.0, output_dir=out, country_code="SE",
                heightmap_dimensions=(W, H), grass_variety=False, field_ditch_mask=ditch,
            )
            crop = np.zeros((H, W), dtype=np.int32)
            for name in ("crop", "row_crop"):
                p = out / f"surface_{name}.png"
                if p.exists():
                    crop += np.asarray(Image.open(p), dtype=np.int32)
            return crop

        ditch = np.zeros((H + 1, W + 1), dtype=bool)
        ditch[175:178, 120:281] = True
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        with_ditch = masks(tmp_path / "a", ditch)
        control = masks(tmp_path / "b", None)
        assert control[176, 150:250].min() > 150                            # presence
        assert with_ditch[176, 150:250].max() < 30
        from config.field_ditches import FIELD_DITCH_VERGE_M
        verge = int(FIELD_DITCH_VERGE_M)                                    # 1 m cells here
        assert with_ditch[177 + verge - 1, 150:250].max() < 30              # the verge
        assert with_ditch[140, 150:250].min() > 150                          # the field stays


MARGIN_DEG = 0.004


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, transformer):
    """``step_generate_heightmap`` over a plane with the fixture's roads and
    fields, on a Swedish map, a French one, and a Swedish one without fields."""
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    from services.map_generator import step_generate_heightmap

    west, north = BBOX["west"] - MARGIN_DEG, BBOX["north"] + MARGIN_DEG
    east, south = BBOX["east"] + MARGIN_DEG, BBOX["south"] - MARGIN_DEG
    step = 0.00005
    w, h = int(round((east - west) / step)), int(round((north - south) / step))
    lon = west + (np.arange(w) + 0.5) * step
    lat = north - (np.arange(h) + 0.5) * step
    arr = (200.0 - (lon[None, :] - west) * 57_000.0 * 0.01
           + (lat[:, None] - south) * 111_000.0 * 0.005).astype(np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=h, width=w, count=1, dtype="float32",
            transform=from_origin(west, north, step, step), crs="EPSG:4326",
        ) as ds:
            ds.write(arr, 1)
        dem = mem.read()
    out = {}
    for name, country, fields in (("se", "SE", _fields(transformer)), ("fr", "FR", _fields(transformer)),
                                  ("se_bare", "SE", None)):
        out[name] = step_generate_heightmap(
            dem_bytes=dem,
            osm_data={"roads": _roads(transformer), "water": None, "land_use": None, "fields": fields},
            target_size=N, target_resolution=SIZE[0] / (N - 1),
            output_dir=tmp_path_factory.mktemp(name), transformer=transformer,
            road_flatten=True, primary_country=country,
        )
    return out


class TestThePipeline:
    def test_a_swedish_map_gets_them(self, pipeline):
        se = pipeline["se"]
        assert se["_field_ditch_mask"] is not None and se["_field_ditch_mask"].any()
        assert len(se["_field_ditch_lines"]) >= 1 and len(se["_field_ditch_crossings"]) == 1
        # Trees keep off them: they are in the ditch mask too.
        assert (se["_ditch_mask"] & se["_field_ditch_mask"]).sum() == se["_field_ditch_mask"].sum()
        st = se["road_bed"]["field_ditches"]
        assert st["source"] == "parcel" and st["km"] > 0.3 and st["cells"] > 0

    def test_the_ditch_is_in_the_terrain(self, pipeline):
        se, bare = pipeline["se"]["_elevation_array"], pipeline["se_bare"]["_elevation_array"]
        drop = (sample_surface_local(bare, np.array([200.0]), np.array([BOUNDARY_Z]), SIZE)
                - sample_surface_local(se, np.array([200.0]), np.array([BOUNDARY_Z]), SIZE))
        assert drop[0] > 0.5

    def test_another_country_is_bit_identical_to_no_fields(self, pipeline):
        fr = pipeline["fr"]
        assert fr["_field_ditch_mask"] is None and fr["_field_ditch_lines"] == []
        assert "field_ditches" not in fr["road_bed"]
        # The same roads, no field ditch: the very same terrain.
        assert np.array_equal(fr["_elevation_array"], pipeline["se_bare"]["_elevation_array"])

    def test_no_fields_no_ditches(self, pipeline):
        bare = pipeline["se_bare"]
        assert bare["_field_ditch_mask"] is None and bare["_field_ditch_crossings"] == []


# ---------------------------------------------------------------------------
# The hedgerow along the ditch (#480's planner)
# ---------------------------------------------------------------------------

class TestTheShrubs:
    """test_forest_planter's map (a 6 m road along z = 1000, x 700..1300):
    two crop fields north of it, one over the other, with a ditch between
    them along z = 1050 (x 720..1280), its cut in the ditch mask as the
    heightmap step returns it. The ditch's shrubs are the ones a run with the
    ditch has and the same run without it has not."""

    DITCH_Z = 1050.0
    CUT_M = 3.5       # how far from its line the cut reaches (the 4 m wall's last centimetres are not cut)

    def _run(self, tmp_path, lines, name, *, kind="sjv_parcel_crop", group=None, mask=True, road=None):
        import tests.test_forest_planter as T
        from tests.test_shrub_lines import _lines

        props = {"type": kind, **({"crop_group": group} if group else {})}
        fields = T._collection(
            T._poly(T._ring(0.70, 1.01, 1.30, 1.05), **props),
            T._poly(T._ring(0.70, 1.05, 1.30, 1.09), **props),
        )
        cut = None
        if lines and mask:
            cut = T._bed(720.0, self.DITCH_Z - self.CUT_M, 1280.0, self.DITCH_Z + self.CUT_M)
        gen, layers = T._generate(tmp_path, name=name, forest=[], shrub_lines=True, fields=fields,
                                  field_ditch_lines=lines, ditch_mask=cut, field_ditch_mask=cut,
                                  road=road)
        return gen, _lines(layers["vegetation"])

    @staticmethod
    def _along():
        from shapely.geometry import LineString
        return [LineString([(720.0, TestTheShrubs.DITCH_Z), (1280.0, TestTheShrubs.DITCH_Z)])]

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("fdshrubs")
        return self._run(tmp, None, "base"), self._run(tmp, self._along(), "ditched")

    @staticmethod
    def _new(runs):
        (_, a), (gen, b) = runs
        old = {tuple(np.round(r, 2)) for r in a}
        return gen, np.array([r for r in b if tuple(np.round(r, 2)) not in old]).reshape(-1, 3)

    def test_presence_on_both_sides(self, runs):
        gen, new = self._new(runs)
        assert gen.shrub_line_counts["field_ditches"] > 0
        on = (new[:, 0] > 720) & (new[:, 0] < 1280) & (np.abs(new[:, 2] - self.DITCH_Z) < 10)
        assert (new[on, 2] > self.DITCH_Z).sum() >= 2 and (new[on, 2] < self.DITCH_Z).sum() >= 2

    def test_its_own_cut_does_not_push_it_off_the_verge(self, runs, tmp_path):
        # The ditch's cut is in the mask the planter keeps off (road ditches,
        # water): it must not take the verge's first metres from the line.
        _, (gen, _) = runs
        free, _ = self._run(tmp_path, self._along(), "nomask", mask=False)
        assert gen.shrub_line_counts["field_ditches"] >= 0.8 * free.shrub_line_counts["field_ditches"] > 5

    def test_a_road_ditch_still_keeps_it_off(self, tmp_path):
        # The same ground as a road's ditch (in the ditch mask, not the field
        # ditches'): no shrub of the line on it.
        import tests.test_forest_planter as T
        from tests.test_shrub_lines import _lines

        cut = T._bed(720.0, self.DITCH_Z - 8.0, 1280.0, self.DITCH_Z + 8.0)
        fields = T._collection(T._poly(T._ring(0.70, 1.01, 1.30, 1.09), type="sjv_parcel_crop"))
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True, fields=fields,
                                  field_ditch_lines=self._along(), ditch_mask=cut, field_ditch_mask=None)
        new = _lines(layers["vegetation"])
        assert not ((np.abs(new[:, 2] - self.DITCH_Z) < 7.0) & (new[:, 0] > 722) & (new[:, 0] < 1278)).any()

    def test_on_the_verge_never_in_the_ditch_nor_the_crop(self, runs):
        from config.field_ditches import FIELD_DITCH_VERGE_M
        from config.roads import ROAD_DITCH_BOTTOM_M, ROAD_DITCH_OUTER_M

        _, new = self._new(runs)
        on = (new[:, 0] > 715) & (new[:, 0] < 1285) & (np.abs(new[:, 2] - self.DITCH_Z) < 20)
        d = np.abs(new[on, 2] - self.DITCH_Z)
        top = ROAD_DITCH_BOTTOM_M / 2.0 + ROAD_DITCH_OUTER_M
        assert d.size and (d >= top).all() and (d <= top + FIELD_DITCH_VERGE_M + 0.01).all()

    def test_a_ditch_between_two_leys_gets_its_line(self, tmp_path):
        # A ley is mown to its edge (#480), but not the ditch's verge.
        gen, _ = self._run(tmp_path, self._along(), "ley", kind="sjv_parcel_grass", group="ley")
        assert gen.shrub_line_counts["field_ditches"] > 5

    @pytest.mark.parametrize("track", [False, True])
    def test_a_gap_where_it_crosses_a_road_or_track(self, tmp_path, track):
        # 19 ditches across the road (or a 4.5 m track in its place): shrubs
        # beside it, none on it or its shoulder.
        from shapely.geometry import LineString
        import tests.test_forest_planter as T

        road, half = None, T.ROAD_WIDTH / 2
        if track:
            road = {**T._road(), "highway_type": "track", "surface": "unpaved", "width_m": 4.5,
                    "enfusion_prefab": "RG_Road_Dirt_Forest_01"}
            half = 4.5 / 2
        lines = [LineString([(x, 940.0), (x, 1060.0)]) for x in np.arange(730.0, 1280.0, 30.0)]
        base = self._run(tmp_path, None, "b", road=road, mask=False)
        ditched = self._run(tmp_path, lines, "d", road=road, mask=False)
        _, new = self._new((base, ditched))
        d = np.abs(new[:, 2] - T.ROAD_Z)
        assert ((d > half + 2.0) & (d < half + 15.0)).sum() >= 5                # presence beside it
        assert not (d < half + 1.5).any()

    def test_a_house_by_the_ditch_keeps_its_garden(self, tmp_path, monkeypatch):
        # A house 10 m north of the ditch's middle: its garden (#480's 15 m
        # round the box) stays clear, the rest of the line is there.
        from shapely.geometry import LineString, Point, Polygon
        import tests.test_forest_planter as T

        monkeypatch.setattr(T, "BUILDINGS_AT", [(0.83, 1.060)])
        gen, shrubs = self._run(tmp_path, [LineString([(720.0, self.DITCH_Z), (940.0, self.DITCH_Z)])], "house")
        assert gen.shrub_line_counts["field_ditches"] >= 3                     # presence
        boxes = [Polygon(r) for r in gen._building_boxes]
        assert len(boxes) == 1
        garden = boxes[0].buffer(15.0 - 0.01)
        assert not any(garden.contains(Point(x, z)) for x, _, z in shrubs)

    def test_vanilla_count_and_clumps(self):
        from config.field_ditches import (
            FIELD_DITCH_SHRUB_BANDS, FIELD_DITCH_SHRUB_GAP_SHARE, FIELD_DITCH_SHRUB_GRAIN_M,
            FIELD_DITCH_SHRUBS_PER_100M,
        )
        from config.shrub_lines import EdgeProfile
        from services.shrub_lines import Edge, plant_lines
        from services.shrub_line_planting import FIELD_DITCH_SPECIES

        profile = EdgeProfile(bands=FIELD_DITCH_SHRUB_BANDS, grain_m=FIELD_DITCH_SHRUB_GRAIN_M,
                              gap_share=FIELD_DITCH_SHRUB_GAP_SHARE)
        assert abs(profile.per_100m - FIELD_DITCH_SHRUBS_PER_100M) < 0.01
        length = 20_000.0
        edge = Edge(np.array([[0.0, 0.0], [length, 0.0]]), start_m=4.0, key="d")
        planted = plant_lines([edge], profile, FIELD_DITCH_SPECIES, None, 7)
        per = len(planted) / 2 / (length / 100.0)
        assert 0.8 * FIELD_DITCH_SHRUBS_PER_100M < per < 1.1 * FIELD_DITCH_SHRUBS_PER_100M
        # clumped: most 10 m stretches of one side hold none
        north = np.sort(planted.x[planted.z > 0])
        held = np.unique((north // 10).astype(int)).size
        assert held / (length / 10) < 0.5

    def test_species_are_the_boundary_genera(self):
        from config.field_ditches import FIELD_DITCH_SHRUB_GENERA
        from services.shrub_line_planting import FIELD_DITCH_SPECIES, SHRUB_LINE_SPECIES

        assert len(FIELD_DITCH_SPECIES) >= 8
        assert {g for g in FIELD_DITCH_SHRUB_GENERA if any(g in k.path for k in FIELD_DITCH_SPECIES)} \
            == set(FIELD_DITCH_SHRUB_GENERA)
        assert {k.guid for k in FIELD_DITCH_SPECIES} <= {k.guid for k in SHRUB_LINE_SPECIES}

    def test_off_switch(self, tmp_path, monkeypatch):
        from shapely.geometry import LineString
        import config.field_ditches as C

        monkeypatch.setattr(C, "FIELD_DITCH_SHRUBS_ENABLED", False)
        gen, _ = self._run(tmp_path, [LineString([(720.0, self.DITCH_Z), (940.0, self.DITCH_Z)])], "off")
        assert "field_ditches" not in gen.shrub_line_counts
