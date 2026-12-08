"""
STAC Bild must not hang the job, or the process, at the COG merge (#284).

A Swedish job sat at 75 % for ever, and other jobs' GDAL warps stalled with
it. Live probing on the project's Windows host found the root cause: the reads
did not stall at all. Four header opens finished in 0.2 s, but the pool
threads that ran them never EXITED. A thread that has used GDAL /vsicurl/
frees GDAL's thread-local state from its exit hook; on Windows that hook runs
under the loader lock, where the cleanup deadlocks. The stuck exit keeps the
loader lock, so every later thread start or exit in the process blocks too.
Leaving ``with ThreadPoolExecutor`` joined those threads — the hang.

Fix, layer 1 (the root cause): every pool task frees GDAL's thread-local
state itself, via ``CPLCleanupTLS``, before it returns. With that, the same
live fetch completes in 4 s. ``TestThreadLocalCleanup`` covers it; the
deadlock itself needs Windows and the real server, so it is verified live,
not here.

Fix, layer 2 (the cap, for reads that really do stall): the 600 s cap
existed, but nothing could act on it:

* the header opens had no cap at all — and that is where the observed stall
  sat (the job's last line was "Found 9 orthophoto tile(s)… reading via COG
  range requests", with no "Opened N/M … headers" after it);
* the read loop checked the cap only *between* finished reads, so when every
  read was stuck, the check never ran;
* leaving ``with ThreadPoolExecutor`` waits for every thread — the stuck ones
  included;
* the serial retries ran inline, so one stuck retry held the merge too.

These tests make GDAL calls block (behind a gate with a safety timeout, so a
broken fix fails instead of hanging the suite) and assert that the merge
returns ``(None, None)`` within the cap plus slack, so the caller falls back.

What they do not show, because it is not true: that the stuck thread comes
back. It is left behind, still blocked, with the handles it holds.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from services.lantmateriet import stac_orthophoto_service as stac

# A blocked call waits at most this long, so a mutant that waits for its
# threads fails with a long elapsed time instead of hanging the suite.
SAFETY_S = 10.0
CAP_S = 1.0
# Scheduling, thread start and GDAL opens on a loaded CI box.
SLACK_S = 1.5

BOUNDS = (500_000, 6_400_000, 500_256, 6_400_128)


def _write_tile(path: Path, x_min: float, fill: int) -> str:
    size, res_m = 64, 2.0
    with rasterio.open(
        path, "w", driver="GTiff", height=size, width=size, count=4,
        dtype="uint8", crs="EPSG:3006",
        transform=from_origin(x_min, 6_400_128, res_m, res_m),
    ) as ds:
        ds.write(np.full((4, size, size), fill, dtype=np.uint8))
    return str(path)


@pytest.fixture
def tiles(tmp_path):
    return [
        _write_tile(tmp_path / "a.tif", 500_000, 200),
        _write_tile(tmp_path / "b.tif", 500_128, 100),
    ]


class _Job:
    def __init__(self):
        self.logs: list[tuple[str, str]] = []

    def add_log(self, message, level="info"):
        self.logs.append((message, level))


class _Gate:
    """Blocks GDAL calls until released; records that one was entered."""

    def __init__(self):
        self.release = threading.Event()
        self.entered = threading.Event()
        self.threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def block(self):
        with self._lock:
            self.threads.append(threading.current_thread())
        self.entered.set()
        self.release.wait(SAFETY_S)


@pytest.fixture
def gate():
    g = _Gate()
    yield g
    # Let the abandoned threads finish, and wait until they have: one that
    # is still on its way out runs its GDAL cleanup inside a later test, and
    # the test that counts cleanups then counts one too many (seen in the
    # image's run of PR #325).
    g.release.set()
    for thread in g.threads:
        thread.join(SAFETY_S)
    assert not any(thread.is_alive() for thread in g.threads), (
        "an abandoned GDAL thread outlived its test"
    )


class _Dataset:
    """A real dataset whose reads can be made to block or fail."""

    def __init__(self, ds, on_read):
        self._ds = ds
        self._on_read = on_read
        self.closed_while_reading = False
        self.reading = 0
        self.close_calls = 0

    def read(self, *args, **kwargs):
        self.reading += 1
        try:
            self._on_read()
            return self._ds.read(*args, **kwargs)
        finally:
            self.reading -= 1

    def close(self):
        self.close_calls += 1
        if self.reading:
            self.closed_while_reading = True
        self._ds.close()

    def __getattr__(self, name):
        return getattr(self._ds, name)


def _patch_open(monkeypatch, wrap):
    real_open = rasterio.open

    def fake_open(href, *args, **kwargs):
        return wrap(real_open(href, *args, **kwargs))

    monkeypatch.setattr(rasterio, "open", fake_open)


def _merge(tiles, job, cap=CAP_S):
    t0 = time.monotonic()
    out = stac._cog_merge_rgb(
        tiles, epsg3006_bounds=BOUNDS, target_width=128, target_height=64,
        job=job, merge_timeout_s=cap,
    )
    return out, time.monotonic() - t0


def _assert_gave_up(out, elapsed, job, cap=CAP_S):
    assert out == (None, None), "a stalled merge must return no data so the caller falls back"
    assert elapsed < cap + SLACK_S, (
        f"the merge took {elapsed:.1f}s against a {cap:.1f}s cap — it waited for "
        f"the stuck threads (#284)"
    )
    warnings = [m for m, level in job.logs if level == "warning" and "did not respond" in m]
    assert warnings, f"the job log must say why it fell back; got {job.logs}"


def test_control_an_unblocked_merge_returns_data_under_the_cap(tiles):
    """Without this, every 'returns None' below could be the cap firing on a
    merge that never worked in the first place."""
    job = _Job()
    (merged, _), elapsed = _merge(tiles, job, cap=30.0)
    assert merged is not None and merged.shape[0] == 3
    assert merged[0].max() == 200


def test_header_open_that_never_returns_gives_up_at_the_cap(tiles, gate, monkeypatch):
    """The stall seen in production: no 'Opened N/M headers' line ever came."""
    real_open = rasterio.open

    def blocking_open(href, *args, **kwargs):
        gate.block()
        return real_open(href, *args, **kwargs)

    monkeypatch.setattr(rasterio, "open", blocking_open)
    job = _Job()
    out, elapsed = _merge(tiles, job)

    assert gate.entered.is_set(), "the blocking open was never reached"
    _assert_gave_up(out, elapsed, job)


def test_tile_read_that_never_returns_gives_up_at_the_cap(tiles, gate, monkeypatch):
    opened: list[_Dataset] = []

    def wrap(ds):
        d = _Dataset(ds, on_read=gate.block)
        opened.append(d)
        return d

    _patch_open(monkeypatch, wrap)
    job = _Job()
    out, elapsed = _merge(tiles, job)

    assert gate.entered.is_set(), "the blocking read was never reached"
    _assert_gave_up(out, elapsed, job)
    # The stuck reads still hold their datasets: closing one under GDAL can
    # crash the process, so they must be left open.
    assert opened and all(d.close_calls == 0 for d in opened), (
        "a dataset was closed while a read may still be inside it"
    )


def test_serial_retry_that_never_returns_gives_up_at_the_cap(tiles, gate, monkeypatch):
    """Phase 1 fails fast, phase 2's retry then blocks. Retries used to run
    inline in the merge thread, out of reach of any cap."""
    calls = {"n": 0}
    lock = threading.Lock()

    def first_fails_then_blocks():
        with lock:
            calls["n"] += 1
            n = calls["n"]
        if n <= 2:                       # both tiles' phase-1 attempts
            raise RuntimeError("connection dropped")
        gate.block()                     # every serial retry

    _patch_open(monkeypatch, lambda ds: _Dataset(ds, on_read=first_fails_then_blocks))
    # Make the backoff short and deterministic; the cap still has to bound it.
    monkeypatch.setattr(stac.random, "uniform", lambda a, b: 0.0)
    job = _Job()
    cap = 2.5                            # > the 1 s first backoff, so a retry starts
    out, elapsed = _merge(tiles, job, cap=cap)

    assert calls["n"] >= 3 and gate.entered.is_set(), "no serial retry reached the blocking read"
    _assert_gave_up(out, elapsed, job, cap=cap)


def test_curl_aborts_slow_and_unopened_connections():
    """The layer under the cap: a trickling transfer or a connection that
    never opens is ended by curl itself, so the thread can come back."""
    env = stac._gdal_vsicurl_env()
    assert int(env["GDAL_HTTP_LOW_SPEED_TIME"]) > 0
    assert int(env["GDAL_HTTP_LOW_SPEED_LIMIT"]) > 0
    assert int(env["GDAL_HTTP_CONNECTTIMEOUT"]) > 0
    # GDAL must actually know these options; an unknown key is silently ignored.
    import glob
    import os
    libs = glob.glob(os.path.join(os.path.dirname(os.path.dirname(rasterio.__file__)),
                                  "rasterio.libs", "*gdal*"))
    libs += glob.glob(os.path.join(os.path.dirname(rasterio.__file__), "*gdal*"))
    libs = [p for p in libs if os.path.isfile(p)]
    if not libs:
        pytest.skip("no bundled GDAL library to inspect (system GDAL)")
    blob = open(libs[0], "rb").read()
    for key in ("GDAL_HTTP_LOW_SPEED_TIME", "GDAL_HTTP_LOW_SPEED_LIMIT",
                "GDAL_HTTP_CONNECTTIMEOUT"):
        assert key.encode() in blob, f"this GDAL does not know {key}"


class TestThreadLocalCleanup:
    """Layer 1: every GDAL pool task frees GDAL's thread-local state before it
    returns, so a pool thread has nothing left for its exit hook to clean up —
    the hook that deadlocks under the Windows loader lock (#284)."""

    def test_cleanup_function_is_found_in_rasterios_gdal(self):
        stac._cpl_cleanup_tls.cache_clear()
        assert stac._cpl_cleanup_tls() is not None, (
            "CPLCleanupTLS was not found in the GDAL rasterio loaded, so the "
            "cleanup is a silent no-op on this platform"
        )

    def test_every_open_and_read_task_cleans_up_in_its_own_thread(self, tiles, monkeypatch):
        cleaned: list[int] = []
        tasks: list[int] = []
        lock = threading.Lock()

        def record_cleanup():
            with lock:
                cleaned.append(threading.get_ident())

        real_task = stac._gdal_task

        def counting_task(fn):
            wrapped = real_task(fn)

            def run(*args, **kwargs):
                with lock:
                    tasks.append(threading.get_ident())
                return wrapped(*args, **kwargs)
            return run

        monkeypatch.setattr(stac, "_gdal_cleanup_thread_local", record_cleanup)
        monkeypatch.setattr(stac, "_gdal_task", counting_task)
        (merged, _), _ = _merge(tiles, _Job(), cap=30.0)

        assert merged is not None, "the merge itself failed, so this proves nothing"
        # 2 header opens + 2 tile reads, each on a pool thread.
        assert len(tasks) == 4, f"expected 4 GDAL pool tasks, saw {len(tasks)}"
        assert sorted(cleaned) == sorted(tasks), (
            "a GDAL pool task returned without freeing its thread-local state "
            "in its own thread"
        )
        assert threading.get_ident() not in cleaned, "cleanup ran on the wrong thread"

    def test_unwrapped_pool_submits_are_gone(self):
        """Source guard: a new submit of a GDAL task must go through
        _gdal_task, or its thread can hang on exit again."""
        import inspect
        src = inspect.getsource(stac._cog_merge_rgb)
        assert src.count(".submit(") == 3            # presence: opens, reads, serial retries
        assert src.count(".submit(_gdal_task(") == 3

    def test_cleanup_runs_when_the_task_raises(self, monkeypatch):
        calls = []
        monkeypatch.setattr(stac, "_gdal_cleanup_thread_local", lambda: calls.append(1))

        def boom():
            raise RuntimeError("read failed")

        with pytest.raises(RuntimeError):
            stac._gdal_task(boom)()
        assert calls == [1]
