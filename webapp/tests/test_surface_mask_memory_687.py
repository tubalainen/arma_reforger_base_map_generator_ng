"""The surface-mask step's memory (#687): the same masks, with far less RAM.

A 10 km map at 2 m held ~90 whole-map float rasters at once (15.5 GB), so the
kernel killed the server and every running job. The step now normalises and
paints the colour map in row strips, frees the floats before the colour map,
and parks long-lived rasters in memory-mapped files. None of that may change a
single output byte.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import surface_mask_generator as smg  # noqa: E402
from services.colour_map import paint_colour_map, variation  # noqa: E402
from services.surface_mask_generator import (  # noqa: E402
    RasterSpill,
    generate_surface_masks,
    normalize_with_grass,
)


def _stacked_reference(covers, water):
    """The whole-map arithmetic normalize_with_grass replaced."""
    stack = np.stack(covers, axis=-1)
    total = stack.sum(axis=-1)
    over = total > 1.0
    if np.any(over):
        safe_total = np.maximum(total, 1e-10)
        scale = np.where(over, 1.0 / safe_total, 1.0)
        stack *= scale[..., np.newaxis]
        total = stack.sum(axis=-1)
    grass = np.clip(1.0 - total, 0.0, 1.0)
    grass[water] = 0
    return [stack[..., i] for i in range(len(covers))], grass


def _covers(rng, n=15, shape=(97, 61)):
    return [rng.random(shape, dtype=np.float32) * rng.choice([0.0, 0.3, 1.0]) for _ in range(n)]


class TestNormalizeWithGrass:
    def test_matches_the_whole_map_stack_bit_for_bit(self):
        rng = np.random.default_rng(687)
        covers = _covers(rng)
        water = rng.random(covers[0].shape) < 0.1
        want, want_grass = _stacked_reference([c.copy() for c in covers], water)
        got, got_grass = normalize_with_grass([c.copy() for c in covers], water, chunk_pixels=500)
        assert got_grass.dtype == want_grass.dtype
        assert np.array_equal(got_grass, want_grass)
        for g, w in zip(got, want):
            assert g.dtype == w.dtype and np.array_equal(g, w)

    def test_one_array_twice_and_a_mixed_dtype(self):
        rng = np.random.default_rng(1)
        a = rng.random((40, 30), dtype=np.float32)
        b = rng.random((40, 30)).astype(np.float64)    # upcasts the stack
        covers = [a, a, b]
        water = np.zeros(a.shape, dtype=bool)
        want, want_grass = _stacked_reference([a.copy(), a.copy(), b.copy()], water)
        got, got_grass = normalize_with_grass(covers, water, chunk_pixels=100)
        assert got[0] is not got[1]
        assert np.array_equal(got_grass, want_grass)
        for g, w in zip(got, want):
            assert g.dtype == np.float64 and np.array_equal(g, w)


class TestRasterSpill:
    def test_parks_the_same_values_and_cleans_up(self, tmp_path):
        spill = RasterSpill(tmp_path / ".spill", True)
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        parked = spill(a)
        assert isinstance(parked, np.memmap)
        assert np.array_equal(parked, a)
        parked *= 2.0                       # in place, on the file's pages
        assert parked[2, 3] == 22.0
        assert spill(parked) is parked      # already a file's
        assert spill(None) is None
        del parked
        spill.close()
        assert not (tmp_path / ".spill").exists()

    def test_off_returns_the_array_itself(self, tmp_path):
        spill = RasterSpill(tmp_path / ".spill", False)
        a = np.zeros((4, 4), dtype=np.float32)
        assert spill(a) is a
        assert not (tmp_path / ".spill").exists()

    def test_mode_by_size_and_environment(self, tmp_path, monkeypatch):
        monkeypatch.delenv("SURFACE_MASK_SPILL", raising=False)
        assert not RasterSpill.for_map(tmp_path, 1000 * 1000).enabled
        assert RasterSpill.for_map(tmp_path, smg.SPILL_MIN_PIXELS).enabled
        monkeypatch.setenv("SURFACE_MASK_SPILL", "0")
        assert not RasterSpill.for_map(tmp_path, 10 ** 9).enabled
        monkeypatch.setenv("SURFACE_MASK_SPILL", "1")
        assert RasterSpill.for_map(tmp_path, 4).enabled


class TestColourMapStrips:
    def test_variation_rows_are_the_whole_maps_rows(self):
        whole = variation((50, 40), 2.0)
        assert np.array_equal(variation((50, 40), 2.0, rows=(13, 29)), whole[13:29])

    def test_strips_paint_the_same_map(self):
        rng = np.random.default_rng(448)
        shape = (83, 57)
        grass = rng.integers(0, 256, shape).astype(np.uint8)
        masks = {"grass": grass, "pine_floor": (255 - grass).astype(np.uint8)}
        overlay = rng.integers(0, 256, shape + (4,)).astype(np.uint8)
        whole = paint_colour_map(masks, "grass", 2.0, overlay, 0.5, chunk_pixels=10 ** 9)
        strips = paint_colour_map(masks, "grass", 2.0, overlay, 0.5, chunk_pixels=300)
        assert np.array_equal(whole, strips)


BBOX = (15.0, 58.0, 15.005, 58.003)
W, H = 256, 192


def _poly(x0, y0, x1, y1, props):
    return {"type": "Feature", "properties": props, "geometry": {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}


def _road(x0, y, x1, highway):
    return {"type": "Feature", "properties": {"highway": highway}, "geometry": {
        "type": "LineString", "coordinates": [[x0, y], [x1, y]]}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _run(tmp_path, monkeypatch, mode, river=False):
    monkeypatch.setenv("SURFACE_MASK_SPILL", mode)
    rng = np.random.default_rng(5)
    elevation = (100.0 + rng.random((H + 1, W + 1)) * 40.0).astype(np.float32)
    osm = {
        "roads": _fc(_road(15.0005, 58.0015, 15.0045, "residential"),
                     _road(15.001, 58.0024, 15.004, "track")),
        "water": _fc(_poly(15.0035, 58.0002, 15.0047, 58.0009, {"type": "lake"})),
        "forests": _fc(_poly(15.0002, 58.0002, 15.0025, 58.0012,
                             {"type": "forest", "leaf_type": "needleleaved"})),
        "buildings": _fc(),
        "land_use": _fc(_poly(15.0005, 58.0018, 15.003, 58.0028, {"type": "farmland"}),
                        _poly(15.003, 58.0016, 15.0048, 58.0028, {"type": "heath"})),
    }
    if river:
        # #677: a narrow stream's bed, whose gravel fringe scales with its
        # water's width, and a wide one beside it with the full fringe.
        osm["river_bed"] = _fc(
            _poly(15.0005, 58.0013, 15.0045, 58.00133,
                  {"surface": "river_bed", "water_type": "stream", "width_m": 3.0}),
            _poly(15.0005, 58.0029, 15.0045, 58.00298,
                  {"surface": "river_bed", "water_type": "river", "width_m": 9.0}))
    out = tmp_path / (mode + ("_river" if river else ""))
    out.mkdir()
    result = generate_surface_masks(
        elevation=elevation, osm_data=osm, bounds=BBOX, cell_size_m=1.0,
        output_dir=out, country_code="SE", heightmap_dimensions=(W, H),
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.png"))}
    return result, hashes, out


def test_spilling_writes_the_same_files(tmp_path, monkeypatch):
    in_ram, ram_hashes, _ = _run(tmp_path, monkeypatch, "0")
    spilled, spill_hashes, out = _run(tmp_path, monkeypatch, "1")
    assert ram_hashes and ram_hashes == spill_hashes
    assert in_ram["coverage"] == spilled["coverage"]
    assert in_ram["block_saturation"] == spilled["block_saturation"]
    assert not (out / ".spill").exists()


def test_a_scaled_river_fringe_writes_the_same_files(tmp_path, monkeypatch):
    """#677's per-cell fringe scale goes through the strip path unchanged."""
    in_ram, ram_hashes, _ = _run(tmp_path, monkeypatch, "0", river=True)
    spilled, spill_hashes, _ = _run(tmp_path, monkeypatch, "1", river=True)
    assert in_ram["coverage"] == spilled["coverage"]
    assert ram_hashes and ram_hashes == spill_hashes


def test_the_float_masks_are_freed_before_the_colour_map(monkeypatch, tmp_path):
    """The colour map runs with no whole-map float raster left in the step's locals."""
    import services.colour_map as cm

    seen = {}
    real = cm.write_colour_map

    def spy(masks, *a, **kw):
        caller = sys._getframe(1).f_locals
        seen["floats"] = sorted(
            name for name, value in caller.items()
            if isinstance(value, np.ndarray) and value.dtype.kind == "f" and value.size == W * H
        )
        seen["locals"] = len(caller)
        return real(masks, *a, **kw)

    monkeypatch.setattr(cm, "write_colour_map", spy)
    _run(tmp_path, monkeypatch, "0")
    assert seen["locals"] > 50          # it did look at the mask step's frame
    assert seen["floats"] == [], seen


def test_the_wrapper_passes_every_parameter_on():
    """generate_surface_masks only adds the spill around the step: a parameter
    added to one and not the other would be dropped silently."""
    import inspect

    outer = inspect.signature(smg.generate_surface_masks).parameters
    inner = dict(inspect.signature(smg._generate_surface_masks).parameters)
    inner.pop("spill")
    assert list(outer) == list(inner)
    src = inspect.getsource(smg.generate_surface_masks)
    for name in outer:
        assert f"{name}={name}" in src, name


@pytest.mark.parametrize("strip_rows", [1, 3, 7])
def test_strips_and_spill_write_the_same_surfaces_as_whole_map_in_ram(tmp_path, monkeypatch, strip_rows):
    """A small map fits in one strip, so force strips of a few rows plus the
    disk spill, and compare every surface_*.png with one whole-map pass in RAM."""
    import functools
    import services.colour_map as cm

    real = {
        (smg, "normalize_with_grass"): smg.normalize_with_grass,
        (smg, "quantize_masks_to_uint8"): smg.quantize_masks_to_uint8,
        (cm, "paint_colour_map"): cm.paint_colour_map,
    }

    def run(chunk, mode):
        for (mod, name), fn in real.items():
            monkeypatch.setattr(mod, name, functools.partial(fn, chunk_pixels=chunk))
        return _run(tmp_path, monkeypatch, mode)

    whole, whole_hashes, _ = run(1 << 40, "0")
    strips, strip_hashes, out = run(W * strip_rows, "1")
    surfaces = [n for n in whole_hashes if n.startswith("surface_")]
    assert len(surfaces) >= 5, surfaces
    assert whole_hashes == strip_hashes
    assert whole["coverage"] == strips["coverage"]
    assert not (out / ".spill").exists()
