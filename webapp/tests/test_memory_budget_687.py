"""Memory admission (#687): a map that would push the container over its memory
limit must not take the server, and every other running job, down with it."""

import asyncio

import pytest

from services import memory_budget as mb
from services.memory_budget import MapTooLargeForMemory, MemoryBudget

GB = 1024 ** 3


class FakeJob:
    def __init__(self):
        self.logs = []
        self.current_step = ""
        self.cancel_requested = False

    def add_log(self, msg, level="info"):
        self.logs.append((level, msg))

    def raise_if_cancelled(self):
        if self.cancel_requested:
            raise RuntimeError("cancelled")


def test_estimate_covers_the_measured_peak():
    # 5376x5376 px: the mask step's ~4.4 GB plus ~1.5 GB from earlier steps.
    assert mb.estimate_peak_bytes(5376, 5376) > 6 * GB
    # The owner's small map (1281 px) is well under 2 GB.
    assert mb.estimate_peak_bytes(1281, 1281) < 2 * GB


def test_cgroup_v2_limit_is_read(tmp_path, monkeypatch):
    monkeypatch.delenv("GENERATION_MEMORY_LIMIT_MB", raising=False)
    f = tmp_path / "memory.max"
    f.write_text("6442450944\n")
    assert mb.memory_limit_bytes(files=(f,)) == 6 * GB
    f.write_text("max\n")
    assert mb.memory_limit_bytes(files=(f,)) is None


def test_cgroup_v1_unlimited_and_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("GENERATION_MEMORY_LIMIT_MB", raising=False)
    f = tmp_path / "memory.limit_in_bytes"
    f.write_text(str(9223372036854771712))
    assert mb.memory_limit_bytes(files=(f,)) is None
    assert mb.memory_limit_bytes(files=(tmp_path / "absent",)) is None


def test_env_override(tmp_path, monkeypatch):
    f = tmp_path / "memory.max"
    f.write_text("6442450944")
    monkeypatch.setenv("GENERATION_MEMORY_LIMIT_MB", "20480")
    assert mb.memory_limit_bytes(files=(f,)) == 20 * GB
    monkeypatch.setenv("GENERATION_MEMORY_LIMIT_MB", "0")
    assert mb.memory_limit_bytes(files=(f,)) is None


def test_a_map_that_can_never_fit_fails_with_a_clear_message():
    budget = MemoryBudget(6 * GB)
    with pytest.raises(MapTooLargeForMemory) as err:
        budget.check_fits(7937, 7937)       # the 15.9 km map that OOM-killed the server
    msg = str(err.value)
    assert "7937x7937" in msg and "memory" in msg and "smaller area" in msg
    budget.check_fits(1281, 1281)           # a small map is admitted


def test_no_limit_admits_everything():
    budget = MemoryBudget(None)

    async def run():
        async with budget.reserve(16385, 16385):
            assert budget.reserved == 0

    asyncio.run(run())


def test_a_job_waits_until_the_running_one_releases_its_memory():
    budget = MemoryBudget(12 * GB)          # usable 10.8 GB
    order = []
    waiter = FakeJob()

    async def big(name, started, release):
        async with budget.reserve(5000, 5000):   # ~6.8 GB
            order.append(f"{name} start")
            started.set()
            await release.wait()
            order.append(f"{name} end")

    async def second(first_started):
        await first_started.wait()
        async with budget.reserve(5000, 5000, job=waiter, poll_s=0.01):
            order.append("b start")

    async def run():
        a_started, a_release = asyncio.Event(), asyncio.Event()
        task_a = asyncio.create_task(big("a", a_started, a_release))
        task_b = asyncio.create_task(second(a_started))
        await asyncio.sleep(0.05)
        assert order == ["a start"]          # b does not fit beside a
        assert budget.holders == 1
        a_release.set()
        await asyncio.gather(task_a, task_b)

    asyncio.run(run())
    assert order == ["a start", "a end", "b start"]
    assert waiter.current_step.startswith("Waiting for memory")
    assert any("Waiting for memory" in m for _, m in waiter.logs)
    assert budget.reserved == 0 and budget.holders == 0


def test_a_small_job_runs_beside_a_big_one():
    budget = MemoryBudget(12 * GB)

    async def run():
        async with budget.reserve(5000, 5000):
            async with budget.reserve(1281, 1281):
                assert budget.holders == 2

    asyncio.run(run())


def test_a_waiting_job_can_be_stopped():
    budget = MemoryBudget(12 * GB)
    job = FakeJob()

    async def run():
        async with budget.reserve(5000, 5000):
            job.cancel_requested = True
            with pytest.raises(RuntimeError):
                async with budget.reserve(5000, 5000, job=job, poll_s=0.01):
                    pass
        assert budget.reserved == 0

    asyncio.run(run())


def test_the_pipeline_reserves_before_the_elevation_download():
    """The reservation is taken right after the grid is sized, and released
    in the pipeline's finally."""
    import inspect
    from services import map_generator

    src = inspect.getsource(map_generator._run_pipeline)
    reserve = src.index("get_budget().reserve(\n                target_size_x, target_size_z")
    assert src.index("Terrain grid size") < reserve < src.index("step_fetch_elevation(")
    assert "await memory_hold.aclose()" in src[src.rindex("finally:"):]
