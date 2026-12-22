"""The mask step's normalisation and rounding work in small row strips, side
by side. The masks are those of the whole stack at once, to the last bit,
whatever the strip."""

from __future__ import annotations

import numpy as np
import pytest

from services import surface_mask_generator as smg
from services.utils import tiles


def _covers(seed, shape=(210, 333), n=9, dtype=np.float32):
    rng = np.random.default_rng(seed)
    covers = []
    for _ in range(n):
        c = rng.random(shape).astype(dtype)
        c[rng.random(shape) < 0.6] = 0.0             # most cells: a few surfaces
        c[rng.random(shape) < 0.05] = 1.0
        covers.append(c)
    water = rng.random(shape) < 0.1
    return covers, water


def _normalise_whole(covers, water):
    """The whole stack at once: what normalize_with_grass is the strips of."""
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
    return [stack[..., i] for i in range(stack.shape[-1])], grass


def _quantise_whole(weights):
    n = len(weights)
    h, w = weights[0].shape
    scaled = np.stack([np.clip(np.asarray(wt, dtype=np.float64), 0.0, 1.0) for wt in weights],
                      axis=-1).reshape(-1, n)
    scaled *= 255.0
    counts = np.floor(scaled)
    short = np.rint(scaled.sum(axis=1)) - counts.sum(axis=1)
    need = np.flatnonzero(short > 0)
    remainder = scaled[need] - counts[need]
    order = np.argsort(-remainder, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n)[np.newaxis, :], axis=1)
    counts[need] += (rank < short[need][:, np.newaxis]) & (remainder > 0.0)
    np.clip(counts, 0.0, 255.0, out=counts)
    counts = counts.reshape(h, w, n)
    return [counts[..., i].astype(np.uint8) for i in range(n)]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("temp_bytes", [4096, 50_000, 12 * 1024 * 1024])
@pytest.mark.parametrize("n", [3, 9, 18])
def test_normalising_in_strips_is_the_whole_stacks(seed, temp_bytes, n, monkeypatch):
    covers, water = _covers(seed, n=n)
    want, want_grass = _normalise_whole([c.copy() for c in covers], water)
    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", temp_bytes)
    got, grass = smg.normalize_with_grass([c.copy() for c in covers], water)
    assert (np.stack(covers).sum(axis=0) > 1.0).mean() > 0.05, "populated control: cells over 1"
    np.testing.assert_array_equal(grass, want_grass)
    for a, b in zip(got, want):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("temp_bytes", [4096, 50_000, 12 * 1024 * 1024])
@pytest.mark.parametrize("n", [3, 9, 18])
def test_rounding_in_strips_is_the_whole_stacks(seed, temp_bytes, n, monkeypatch):
    covers, water = _covers(seed, n=n)
    weights, grass = _normalise_whole(covers, water)
    weights = weights + [grass]
    want = _quantise_whole(weights)
    monkeypatch.setattr(tiles, "STRIP_TEMP_BYTES", temp_bytes)
    got = smg.quantize_masks_to_uint8(weights)
    total = np.sum([g.astype(np.int64) for g in got], axis=0)
    assert (total[~water] == 255).all() and len(got) == n + 1
    for a, b in zip(got, want):
        assert a.dtype == np.uint8
        np.testing.assert_array_equal(a, b)


def test_a_strips_stack_is_never_a_file_of_its_own():
    from services import big_alloc

    for width in (4096, 8192, 16385):
        for n in (10, 18, 24):
            rows = tiles.strip_rows(width, n * 8, 1 << 20)
            assert rows >= 1
            assert rows * width * n * 8 < big_alloc.THRESHOLD_BYTES or rows == 1
    # One row of a 16385-wide map with 24 float64 channels is 3 MB: far under.
    assert 16385 * 24 * 8 < big_alloc.THRESHOLD_BYTES


def test_the_strips_cover_every_row_once_in_order():
    seen = tiles.for_row_strips(103, 10, lambda r0, r1: (r0, r1), workers=4)
    assert seen[0] == (0, 10) and seen[-1] == (100, 103)
    assert all(a[1] == b[0] for a, b in zip(seen, seen[1:]))
    assert tiles.for_row_strips(0, 10, lambda r0, r1: 1) == []
    assert tiles.for_row_strips(5, 10, lambda r0, r1: (r0, r1), workers=1) == [(0, 5)]
