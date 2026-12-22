"""#739: a 32x32 km map (16385x16385 px) must fit a 16 GB container.

Large maps keep their rasters in files through a NumPy memory handler
(``native/_bigalloc.c``, ``services/big_alloc.py``); the admission gate
reserves the small anonymous part and checks the disk; the time limit grows
with the map; Pillow may open a full-size raster; each step records its peak.

The handler itself is tested where it is built (the image, Linux); elsewhere
those tests skip.
"""

import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from services import big_alloc, memory_budget, memory_probe
from services.memory_budget import MemoryBudget, MapTooLargeForMemory, NotEnoughDisk

GB = 1024 ** 3
MAX_PX = 16385  # a 16384-face terrain's heightmap side

needs_module = pytest.mark.skipif(
    not big_alloc.available(), reason="_bigalloc is built only in the image (Linux)"
)


# ---------------------------------------------------------------- admission

def test_a_max_map_is_admitted_at_16_gb_when_its_rasters_are_in_files():
    budget = MemoryBudget(16 * GB)
    need = budget.check_fits(MAX_PX, MAX_PX, in_files=True)
    assert need <= budget.usable


def test_a_max_map_in_memory_is_still_refused_at_16_gb():
    with pytest.raises(MapTooLargeForMemory):
        MemoryBudget(16 * GB).check_fits(MAX_PX, MAX_PX)


def test_the_disk_check_refuses_a_map_the_disk_cannot_hold(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_budget.shutil, "disk_usage",
                        lambda p: SimpleNamespace(total=0, used=0, free=10 * GB))
    with pytest.raises(NotEnoughDisk) as err:
        memory_budget.check_disk(MAX_PX, MAX_PX, tmp_path / "not-yet" / ".bigalloc")
    text = str(err.value)
    assert "16385x16385" in text and "free disk" in text and "10.0 GB" in text


def test_the_disk_check_passes_with_room(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_budget.shutil, "disk_usage",
                        lambda p: SimpleNamespace(total=0, used=0, free=500 * GB))
    need = memory_budget.check_disk(MAX_PX, MAX_PX, tmp_path)
    assert need == memory_budget.estimate_disk_bytes(MAX_PX, MAX_PX)


def test_reserve_in_files_reserves_the_small_estimate(monkeypatch, tmp_path):
    monkeypatch.setattr(memory_budget.shutil, "disk_usage",
                        lambda p: SimpleNamespace(total=0, used=0, free=500 * GB))
    budget = MemoryBudget(16 * GB)

    async def run():
        async with budget.reserve(MAX_PX, MAX_PX, in_files=True, spill_dir=tmp_path) as need:
            assert budget.reserved == need
            assert need == memory_budget.estimate_peak_bytes(MAX_PX, MAX_PX, in_files=True)
        assert budget.reserved == 0

    asyncio.run(run())


# ---------------------------------------------------------------- timeout

def test_the_time_limit_grows_with_the_map(monkeypatch):
    from services import map_generator as mg
    monkeypatch.setattr(mg, "JOB_TIMEOUT_MINUTES", 60)
    assert mg.job_timeout_minutes(2049 * 2049) == 60
    assert mg.job_timeout_minutes(mg.TIMEOUT_BASE_PIXELS) == 60
    assert mg.job_timeout_minutes(MAX_PX * MAX_PX) == pytest.approx(60 * MAX_PX ** 2 / 4096 ** 2)


def test_lengthen_timeout_moves_the_running_deadline(monkeypatch):
    from services import map_generator as mg
    monkeypatch.setattr(mg, "JOB_TIMEOUT_MINUTES", 60)
    job = mg.MapGenerationJob.__new__(mg.MapGenerationJob)
    job.timeout_minutes = 60
    job.logs = []
    job.add_log = lambda msg, level="info": job.logs.append(msg)

    async def run():
        async with asyncio.timeout(3600) as deadline:
            job._deadline = deadline
            before = deadline.when()
            mg._lengthen_timeout(job, 8192 * 8192)
            return deadline.when() - before

    moved = asyncio.run(run())
    assert moved == pytest.approx(3 * 3600)
    assert job.timeout_minutes == 240
    assert job.logs and "4.0 h" in job.logs[0]


def test_lengthen_timeout_leaves_a_small_map_alone(monkeypatch):
    from services import map_generator as mg
    monkeypatch.setattr(mg, "JOB_TIMEOUT_MINUTES", 60)
    job = SimpleNamespace(timeout_minutes=60, _deadline=None, add_log=lambda *a, **k: None)
    mg._lengthen_timeout(job, 2049 * 2049)
    assert job.timeout_minutes == 60


# ---------------------------------------------------------------- Pillow

def test_pillow_opens_a_full_size_raster_of_the_largest_terrain():
    import services  # noqa: F401 - sets the limit on import
    from PIL import Image
    assert Image.MAX_IMAGE_PIXELS >= MAX_PX * MAX_PX


# ---------------------------------------------------------------- when on

def test_wanted_follows_the_mode_and_the_size(monkeypatch):
    monkeypatch.setattr(big_alloc, "available", lambda: True)
    monkeypatch.delenv("SPILL_TO_DISK", raising=False)
    assert not big_alloc.wanted(2049 * 2049)
    assert big_alloc.wanted(big_alloc.MIN_PIXELS)
    monkeypatch.setenv("SPILL_TO_DISK", "0")
    assert not big_alloc.wanted(MAX_PX * MAX_PX)
    monkeypatch.setenv("SPILL_TO_DISK", "1")
    assert big_alloc.wanted(10)


def test_without_the_module_nothing_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(big_alloc, "_bigalloc", None)
    assert not big_alloc.available()
    assert not big_alloc.wanted(MAX_PX * MAX_PX)
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX) as on:
        assert on is False
    assert not (tmp_path / big_alloc.SPILL_DIRNAME).exists()


# ---------------------------------------------------------------- the handler

def _files():
    return big_alloc.stats()["total_count"]


@needs_module
def test_large_arrays_go_to_files_and_keep_their_values(tmp_path):
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX) as on:
        assert on
        before = _files()
        a = np.arange(8 * 1024 * 1024, dtype=np.float32)          # 32 MB
        z = np.zeros((4096, 2048), dtype=np.float32)               # calloc
        small = np.ones(1000)
        assert _files() == before + 2
        assert float(a[-1]) == 8 * 1024 * 1024 - 1
        assert not z.any()
        b = a * 2                                                   # a temporary
        assert _files() == before + 3 and float(b[10]) == 20.0
        live = big_alloc.stats()["live_count"]
        del b
        assert big_alloc.stats()["live_count"] == live - 1
        assert small.sum() == 1000
    # Arrays made in the context outlive it.
    assert float(a[5]) == 5.0


@needs_module
def test_scipy_outputs_go_to_files(tmp_path):
    from scipy import ndimage
    src = np.random.default_rng(1).random((2048, 2048)).astype(np.float32)
    expected = ndimage.gaussian_filter(src, 2)
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX):
        before = _files()
        got = ndimage.gaussian_filter(src, 2)
        assert _files() > before
    np.testing.assert_array_equal(got, expected)


@needs_module
def test_resize_moves_a_buffer_into_and_out_of_a_file(tmp_path):
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX):
        a = np.arange(1000, dtype=np.float64)
        a.resize(4 * 1024 * 1024, refcheck=False)                  # into a file
        assert float(a[999]) == 999.0 and float(a[-1]) == 0.0
        a.resize(10, refcheck=False)                                # back out
        assert a.tolist() == list(range(10))


@needs_module
def test_the_handler_acts_only_inside_the_context(tmp_path):
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX):
        pass
    before = _files()
    np.empty(8 * 1024 * 1024, dtype=np.float32)
    assert _files() == before
    assert not (tmp_path / big_alloc.SPILL_DIRNAME).exists()


@needs_module
def test_a_small_map_keeps_its_arrays_in_memory(tmp_path, monkeypatch):
    monkeypatch.delenv("SPILL_TO_DISK", raising=False)
    with big_alloc.arrays_in_files(tmp_path, 2049 * 2049) as on:
        assert on is False
        before = _files()
        np.empty(8 * 1024 * 1024, dtype=np.float32)
        assert _files() == before


@needs_module
def test_to_thread_and_inheriting_threads_use_the_handler(tmp_path):
    def make():
        before = _files()
        x = np.ones(8 * 1024 * 1024, dtype=np.float32)
        return _files() - before, float(x.sum())

    async def run():
        with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX):
            return await asyncio.to_thread(make)

    made, total = asyncio.run(run())
    assert made == 1 and total == 8 * 1024 * 1024

    if big_alloc.thread_inheritance_on():
        out = []
        with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX):
            t = threading.Thread(target=lambda: out.append(make()))
            t.start()
            t.join()
        assert out[0][0] == 1


@needs_module
def test_a_failed_file_is_a_memory_error_not_a_crash(tmp_path):
    import _bigalloc
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX):
        _bigalloc.configure("/proc")  # a directory no file can be made in
        try:
            with pytest.raises(MemoryError):
                np.empty(8 * 1024 * 1024, dtype=np.float32)
        finally:
            _bigalloc.configure(str(tmp_path / big_alloc.SPILL_DIRNAME), big_alloc.THRESHOLD_BYTES)


# ---------------------------------------------------------------- probe

@pytest.mark.skipif(not memory_probe._probe.enabled, reason="no way to read memory here")
def test_probe_channels_keep_their_own_peaks():
    memory_probe.take_peak_bytes("a")
    memory_probe.take_peak_bytes("b")
    big = np.ones(64 * 1024 * 1024 // 8)
    memory_probe.current_bytes()
    peak_a = memory_probe.take_peak_bytes("a")
    del big
    peak_b = memory_probe.take_peak_bytes("b")
    assert peak_a is not None and peak_b is not None
    assert peak_b >= peak_a - 16 * 1024 * 1024  # "a" taking its peak did not reset "b"


@pytest.mark.skipif(not memory_probe._probe.enabled, reason="no way to read memory here")
def test_each_step_records_its_memory_peak():
    from services.map_generator import MapGenerationJob
    job = MapGenerationJob("x" * 22, [[0, 0]], {}, "session")
    job.status = "running"
    job.current_step = "one"
    job.current_step = "two"
    job.close_timing()
    assert [s["step"] for s in job.step_timings] == ["one", "two"]
    assert all(isinstance(s.get("peak_mb"), int) for s in job.step_timings)
    assert job.memory_summary()


def test_the_pipeline_turns_files_on_between_the_reservation_and_the_elevation():
    import inspect
    from services import map_generator
    src = inspect.getsource(map_generator._run_pipeline)
    wanted = src.index("big_alloc.wanted(terrain_px)")
    reserve = src.index("get_budget().reserve(")
    files = src.index("big_alloc.arrays_in_files(")
    assert wanted < reserve < files < src.index("step_fetch_elevation(")
    assert "in_files=in_files" in src[reserve:files]
    assert src.index("_lengthen_timeout(job, terrain_px)") < files


def test_polygons_are_drawn_in_their_own_box_and_give_the_same_mask():
    """#739: each polygon is drawn on a canvas of its own box, not of the whole
    map. The mask must be what drawing every polygon on a full-size canvas
    gives (the code before), holes, multipolygons and map edges included."""
    import math
    import random
    from PIL import Image, ImageChops, ImageDraw
    from services.utils import rasterize

    rng = random.Random(3)

    def ring(cx, cy, r, n):
        return [[cx + r * rng.uniform(0.3, 1) * math.cos(2 * math.pi * k / n),
                 cy + r * rng.uniform(0.3, 1) * math.sin(2 * math.pi * k / n)] for k in range(n)]

    feats = []
    for _ in range(200):
        cx, cy = rng.uniform(-0.1, 1.1), rng.uniform(-0.1, 1.1)
        r = rng.choice([0.002, 0.01, 0.05, 0.2])
        rings = [ring(cx, cy, r, rng.randint(3, 30))]
        if rng.random() < 0.4:
            rings.append(ring(cx, cy, r * 0.3, rng.randint(3, 10)))
        feats.append({"type": "Feature", "properties": {},
                      "geometry": {"type": "Polygon", "coordinates": rings}})
    w, h = 701, 503

    reference = Image.new("L", (w, h), 0)
    for f in feats:
        img = Image.new("L", (w, h), 0)
        for i, rg in enumerate(f["geometry"]["coordinates"]):
            px = rasterize._coords_to_pixels(rg, 0, 1, 1, 1, w, h)
            if len(px) >= 3:
                ImageDraw.Draw(img).polygon(px, fill=255 if i == 0 else 0)
        reference = ImageChops.lighter(reference, img)
    expected = (np.array(reference) > 0).astype(np.uint8)

    got = rasterize.rasterize_features_to_mask(
        {"type": "FeatureCollection", "features": feats}, w, h, (0, 0, 1, 1))
    assert expected.any() and not expected.all()
    np.testing.assert_array_equal(got, expected)


def test_within_of_matches_one_transform_over_the_map():
    """#739: the tiled reach is the whole-map transform's, cell for cell,
    across tile seams and edges and with a tile that has no line."""
    from scipy import ndimage

    from services import heightmap_generator as hg
    from services.utils import tiles

    rng = np.random.default_rng(7)
    # 10.0 at 2 m and 3.0 at 1 m: a whole number of cells, so cells exactly
    # at the reach exist and must count as within.
    for shape, cell, reach in [((301, 257), 2.0, 9.5), ((130, 520), 2.0, 14.0), ((64, 64), 1.0, 3.0),
                               ((200, 200), 2.0, 10.0)]:
        line = np.zeros(shape, dtype=bool)
        for _ in range(6):
            r, c = rng.integers(0, shape[0]), rng.integers(0, shape[1])
            line[r, max(c - 20, 0):c + 20] = True
        line[:, : shape[1] // 3] = False  # some tiles with nothing near
        old = ndimage.distance_transform_edt(~line) * cell <= reach
        saved = tiles.EDT_TILE
        try:
            tiles.EDT_TILE = 50
            new = hg._within_of(line, reach, cell)
        finally:
            tiles.EDT_TILE = saved
        assert old.any() and not old.all()
        assert np.array_equal(old, new)
    assert not hg._within_of(np.zeros((40, 40), dtype=bool), 6.0, 2.0).any()


def _garden_plots_for_test(n=160, seed=3):
    from shapely import affinity
    from shapely.geometry import box

    from config.gardens import GARDEN_EDGE_INSET_M
    from services.gardens import Plot

    rng = np.random.default_rng(seed)
    plots = []
    for i in range(n):
        x, z = rng.uniform(0, 400, 2)
        house = affinity.rotate(box(x, z, x + rng.uniform(6, 14), z + rng.uniform(6, 10)),
                                rng.uniform(0, 90))
        p = Plot(f"p{i:04d}", house, float(rng.uniform(4, 15)))
        p.whole_edge = house.buffer(max(p.reach - GARDEN_EDGE_INSET_M, 1.0), join_style="mitre")
        p.gate = house.centroid.buffer(1.5) if i % 3 == 0 else None
        plots.append(p)
    return plots


def test_garden_shares_match_the_union_of_every_earlier_plot():
    """#739: a plot cut by the earlier plots it meets keeps what it kept when
    cut by the union of every earlier plot."""
    import shapely

    from services.gardens import _less_earlier

    plots = _garden_plots_for_test()
    lawns = [p.box.buffer(p.reach, quad_segs=4) for p in plots]
    tree = shapely.STRtree(lawns)
    taken = None
    overlapped = 0
    for n, lawn in enumerate(lawns):
        old = lawn if taken is None else lawn.difference(taken)
        new = _less_earlier(lawn, n, lawns, tree)
        overlapped += old.area < lawn.area - 1e-6
        assert old.symmetric_difference(new).area < 1e-6
        taken = lawn if taken is None else taken.union(lawn)
    assert overlapped > 20


def test_garden_edges_match_the_whole_map_cut():
    """#739: plot_edges cut by what each outline meets draws the edges it
    drew when cut by the whole map's union."""
    import shapely
    from shapely.geometry import LineString

    from services.gardens import edge_kind, plot_edges
    from config.gardens import GARDEN_EDGE_OSM_BARRIER_M, GARDEN_HEDGE_MIN_M

    plots = _garden_plots_for_test()
    rng = np.random.default_rng(5)
    roads = [LineString([(0, z), (400, z + 30)]).buffer(3.0) for z in rng.uniform(0, 400, 6)]
    cut_pieces = roads + [p.box.buffer(1.5) for p in plots[::4]]
    cut = shapely.union_all(cut_pieces)
    existing_lines = [LineString([(x, 0), (x + 20, 400)]) for x in rng.uniform(0, 400, 5)]
    existing = shapely.union_all(existing_lines)

    away = existing.buffer(GARDEN_EDGE_OSM_BARRIER_M)
    old_edges = []
    taken = None
    for plot in plots:
        outline = plot.whole_edge.exterior
        if taken is not None:
            outline = outline.difference(taken)
        if plot.gate is not None:
            outline = outline.difference(plot.gate)
        outline = outline.difference(cut).difference(away)
        taken = plot.whole_edge if taken is None else taken.union(plot.whole_edge)
        if outline.is_empty:
            continue
        if outline.geom_type == "MultiLineString":
            outline = shapely.line_merge(outline)
        kind, _ = edge_kind(plot.key)
        for part in getattr(outline, "geoms", [outline]):
            if part.geom_type != "LineString" or part.is_empty:
                continue
            if kind == "hedge" and part.length < GARDEN_HEDGE_MIN_M:
                continue
            old_edges.append((plot.key, round(part.length, 6)))

    assert len(old_edges) > 50
    new_edges = [(e.key, round(e.line.length, 6)) for e in plot_edges(plots, cut, existing)]
    assert sorted(old_edges) == sorted(new_edges)
    # The pieces before their union, as the generator passes them: the same
    # edges, to within float noise where pieces overlap.
    pieces = plot_edges(plots, cut_pieces, existing_lines)
    got = sorted((e.key, e.line.length) for e in pieces)
    want = sorted((k, length) for k, length in old_edges)
    assert [k for k, _ in got] == [k for k, _ in want]
    assert max(abs(a[1] - b[1]) for a, b in zip(got, want)) < 1e-6


def test_value_noise_in_strips_is_the_same_noise():
    """#739: value noise worked out in strips of rows is bit for bit the
    noise of the whole raster at once."""
    from services import grass_variety as gv

    xs = np.arange(5000, dtype=np.float64) * 2.0 + 13.7
    ys = np.arange(700, dtype=np.float64)[::-1] * 2.0 - 5.1
    saved = gv._NOISE_STRIP_ROWS
    try:
        gv._NOISE_STRIP_ROWS = 10**9
        whole = gv.value_noise(xs, ys, 37.0, "seed")
        gv._NOISE_STRIP_ROWS = 64
        strips = gv.value_noise(xs, ys, 37.0, "seed")
    finally:
        gv._NOISE_STRIP_ROWS = saved
    assert strips.dtype == whole.dtype
    assert np.array_equal(strips, whole)


def test_track_end_near_another_road_is_the_old_scan():
    """#739: the index answers as the scan over every road did."""
    import shapely
    from shapely.geometry import LineString, Point

    from config.forest_furniture import TIMBER_STACK_DEAD_END_GAP_M as GAP
    from services.forest_furniture import _end_meets_another

    rng = np.random.default_rng(11)
    roads = [LineString(rng.uniform(0, 600, (4, 2))) for _ in range(60)]
    tree = shapely.STRtree(roads)
    seen = set()
    for line in roads[:30]:
        for x, z in (line.coords[0], line.coords[-1]):
            for dx, dz in ((0, 0), (GAP * 0.5, 0), (GAP * 0.99, 0), (0, GAP * 1.5)):
                px, pz = x + dx, z + dz
                old = 0
                for g in roads:
                    if g.equals(line):
                        continue
                    if g.distance(Point(px, pz)) <= GAP:
                        old = 1
                        break
                got = _end_meets_another(tree, roads, line, px, pz)
                assert got == old
                seen.add(old)
    assert seen == {0, 1}


# ------------------------------------------------- no second file for a raster

def test_without_the_handler_nothing_is_in_a_file():
    assert not big_alloc.in_a_file(np.zeros((8, 8), dtype=np.float32))
    assert not big_alloc.in_a_file(np.zeros((3000, 3000), dtype=np.float32))   # 36 MB, in memory
    assert not big_alloc.in_a_file(None)


def test_the_mask_spill_still_parks_an_in_memory_raster(tmp_path):
    """Outside a large job (no handler) the spill works as before."""
    from services.surface_mask_generator import RasterSpill

    spill = RasterSpill(tmp_path / ".spill", True)
    raster = np.arange(600 * 500, dtype=np.float32).reshape(600, 500)
    parked = spill(raster)
    assert isinstance(parked, np.memmap) and parked is not raster
    np.testing.assert_array_equal(parked, raster)
    assert spill(parked) is parked
    spill.close()


@needs_module
def test_a_raster_already_in_a_file_is_not_parked_in_a_second(tmp_path):
    """#739 + #687: with the job's rasters in files, the mask step's spill
    copied each of them whole into another file."""
    from services.surface_mask_generator import RasterSpill

    spill = RasterSpill(tmp_path / ".spill", True)
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX) as on:
        assert on
        big = np.ones((4096, 2048), dtype=np.float32)              # 32 MB: a file
        small = np.ones((512, 512), dtype=np.float32)              # 1 MB: memory
        assert big_alloc.in_a_file(big) and not big_alloc.in_a_file(small)
        assert not big_alloc.in_a_file(big[10:])                   # a view owns nothing
        before = _files()
        assert spill(big) is big
        assert _files() == before and spill.count == 0
        parked = spill(small)
        assert isinstance(parked, np.memmap) and spill.count == 1
        np.testing.assert_array_equal(parked, small)
    spill.close()


# ------------------------------------------------------- reading a raster back

def test_warm_leaves_in_memory_arrays_alone():
    assert big_alloc.warm(np.zeros((3000, 3000), dtype=np.float32), None, "x") == 0


@needs_module
def test_warm_reads_a_raster_in_a_file_and_changes_nothing(tmp_path):
    with big_alloc.arrays_in_files(tmp_path, MAX_PX * MAX_PX) as on:
        assert on
        for dtype in (np.float32, np.float64, bool, np.uint16):
            raster = np.ones((4200, 4100), dtype=dtype)             # 17 MB and up: a file
            raster[7, 9] = 0
            before = raster.copy()
            assert big_alloc.warm(raster, raster[5:], np.ones(10)) == 1   # the view and the small one: not
            np.testing.assert_array_equal(raster, before)
