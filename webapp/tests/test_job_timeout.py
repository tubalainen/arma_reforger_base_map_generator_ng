"""
A hung job is failed after JOB_TIMEOUT_MINUTES and its output cleanup is
scheduled (#282).

Before, a job stuck on an upstream stayed "running" for ever. The output sweep
never touches a running job, so its partial output was never deleted either.
The hang is faked in the first pipeline step, both on the event loop and in a
worker thread (the shape of the STAC Bild stall), with the timeout cut to a
fraction of a second.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import map_generator, output_cleanup  # noqa: E402

TIMEOUT_MIN = 0.2 / 60  # 0.2 s
HANG_S = 3.0  # far past the timeout; a missing timeout shows as a non-timeout failure


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(map_generator, "JOB_TIMEOUT_MINUTES", TIMEOUT_MIN)
    spawned: list[tuple[str, float]] = []
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: spawned.append((j, m)))

    def make_job(first_step):
        monkeypatch.setattr(map_generator, "step_detect_countries", first_step)
        return map_generator.MapGenerationJob(
            "HungJobHHHHHHHHHHHHH12", [[0, 0], [1, 0], [1, 1], [0, 0]], {}, "session-test",
        )

    return make_job, spawned


def _assert_timed_out(job, spawned, elapsed):
    assert job.status == "failed"
    assert any("timed out" in e for e in job.errors), job.errors
    assert job.current_step.startswith("Error: Generation timed out")
    assert any(entry["level"] == "error" and "timed out" in entry["message"] for entry in job.logs)
    assert spawned == [(job.job_id, output_cleanup.FILE_RETENTION_MINUTES)]
    assert elapsed < HANG_S, f"job was not cut off: ran {elapsed:.1f}s"


def test_job_hung_on_the_event_loop_times_out(pipeline):
    make_job, spawned = pipeline

    async def hang(*_a, **_k):
        await asyncio.sleep(HANG_S)
        raise RuntimeError("hang ended without a timeout")

    job = make_job(hang)
    t0 = time.monotonic()
    asyncio.run(map_generator.run_generation(job))
    _assert_timed_out(job, spawned, time.monotonic() - t0)


def test_job_hung_in_a_worker_thread_times_out(pipeline):
    """The job fails at the deadline even though the thread itself can't be stopped."""
    make_job, spawned = pipeline
    release = threading.Event()
    finished_at: list[float] = []

    async def hang_in_thread(*_a, **_k):
        await asyncio.to_thread(release.wait, HANG_S)
        raise RuntimeError("hang ended without a timeout")

    job = make_job(hang_in_thread)

    async def run():
        t0 = time.monotonic()
        await map_generator.run_generation(job)
        finished_at.append(time.monotonic() - t0)
        release.set()  # let the stuck thread go so asyncio.run can shut down

    asyncio.run(run())
    _assert_timed_out(job, spawned, finished_at[0])


def test_fast_failure_is_not_reported_as_a_timeout(pipeline):
    make_job, spawned = pipeline

    async def boom(*_a, **_k):
        raise RuntimeError("upstream down")

    job = make_job(boom)
    asyncio.run(map_generator.run_generation(job))

    assert job.status == "failed"
    assert job.errors == ["upstream down"]
    assert spawned == [(job.job_id, output_cleanup.FILE_RETENTION_MINUTES)]


@pytest.mark.parametrize(
    "raw, expected",
    [("", 60), ("90", 90), ("1.5", 1.5), ("0", 60), ("-5", 60), ("soon", 60)],
)
def test_job_timeout_env_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("JOB_TIMEOUT_MINUTES", raw)
    assert map_generator._env_minutes("JOB_TIMEOUT_MINUTES", 60) == expected
