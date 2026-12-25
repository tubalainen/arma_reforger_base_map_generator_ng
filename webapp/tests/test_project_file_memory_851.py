"""Memory while the project files are written (#851): the reservation follows
the map's features, and the layers are written without copying their text."""

import asyncio
import inspect

import pytest

from services import enfusion_project_generator as epg
from services import memory_budget as mb
from services.enfusion_project_generator import EnfusionProjectGenerator
from services.memory_budget import MemoryBudget
from tests.test_memory_budget_687 import GB, FakeJob


def _run(coro):
    return asyncio.run(asyncio.wait_for(coro, 5))


async def _never_ends(task):
    done, _ = await asyncio.wait([task], timeout=0.1)
    return not done


def _budget(usable_gb):
    budget = MemoryBudget(100 * GB)
    budget.usable = usable_gb * GB
    return budget


def _reserve(budget, job):
    return budget.reserve(1000, 1000, job=job, poll_s=0.01, in_files=True)


def test_a_dense_map_reserves_more_than_an_empty_one_of_its_size():
    empty = mb.estimate_peak_bytes(10369, 10369, in_files=True)
    assert mb.estimate_with_features(10369, 10369, 0, 0) == empty
    assert mb.estimate_with_features(10369, 10369, 70_000, 40_000) > empty + 2 * GB


def test_the_reservation_covers_the_measured_maps():
    usable = int(16 * GB * mb.USABLE_FRACTION)      # the compose file's limit
    # Bergen 10.5 km ran to its end with a peak of 4.09 GB.
    bergen = mb.estimate_with_features(5248, 5248, 25_481, 18_597)
    assert 1.1 * 4.09e9 < bergen < 1.3 * 4.09e9
    assert 3 * bergen <= usable
    # Bergen 18 km was killed at 4.97 GB, before its own peak; alone it fits.
    assert 2 * 4.97e9 < mb.estimate_with_features(10369, 10369, 91_960, 47_755) <= usable
    # A thinly built map of the smaller one's size reserves little more than before.
    rural = mb.estimate_with_features(5248, 5248, 2_000, 2_500)
    assert rural < 1.2 * mb.estimate_peak_bytes(5248, 5248, in_files=True)


def test_the_reservation_follows_the_features_and_is_released():
    budget, job = _budget(20), FakeJob()

    async def run():
        async with _reserve(budget, job) as first:
            assert await budget.raise_for_features(job, 6 * GB) == 6 * GB
            assert budget.reserved == 6 * GB > first
            # Never lowered.
            assert await budget.raise_for_features(job, 2 * GB) == 6 * GB
        assert (budget.reserved, budget.holders) == (0, 0)

    _run(run())
    assert not job.logs


def test_a_map_let_in_alone_is_not_turned_away_for_its_features():
    budget, job = _budget(10), FakeJob()

    async def run():
        async with _reserve(budget, job):
            assert await budget.raise_for_features(job, 40 * GB) == 10 * GB

    _run(run())
    assert not job.logs


def _raise(budget, job, gb, poll_s=0.01):
    return asyncio.create_task(budget.raise_for_features(job, gb * GB, poll_s=poll_s))


def test_when_both_want_more_the_first_goes_on_and_the_later_waits():
    budget, first, later = _budget(10), FakeJob(), FakeJob()
    later.current_step = "Downloading map features"

    async def run():
        async with _reserve(budget, first):
            async with _reserve(budget, later):
                waiting = _raise(budget, later, 9.5)
                assert await _never_ends(waiting)
                assert later.current_step.startswith("Waiting for memory")
                # The only other one is paused: the first does not wait.
                assert await _raise(budget, first, 9) == 9 * GB
                assert await _never_ends(waiting)
                budget._holds[0].need = 0.1 * GB
                assert await waiting == 9.5 * GB

    _run(run())
    assert not first.logs
    assert later.current_step == "Downloading map features"


def test_the_first_job_waits_beside_a_running_one():
    """14 GB, one map raised to 13 while the other holds 3.4 and still works."""
    budget, first, other = _budget(10), FakeJob(), FakeJob()

    async def run():
        async with _reserve(budget, first):
            async with _reserve(budget, other):
                raising = _raise(budget, first, 9.5)
                assert await _never_ends(raising)
                assert budget.reserved <= budget.usable
            # The other one has ended.
            assert await raising == 9.5 * GB
            assert budget.reserved == 9.5 * GB

    _run(run())


def test_the_first_goes_on_as_soon_as_the_running_one_pauses():
    # A long poll: it must be told, not find out.
    budget, first, later = _budget(10), FakeJob(), FakeJob()

    async def run():
        async with _reserve(budget, first):
            async with _reserve(budget, later):
                raising = _raise(budget, first, 9.5, poll_s=60)
                assert await _never_ends(raising)
                paused = _raise(budget, later, 9.5, poll_s=60)
                assert await asyncio.wait_for(raising, 1) == 9.5 * GB
                assert await _never_ends(paused)
                paused.cancel()

    _run(run())


def test_the_first_job_can_be_stopped_while_it_waits():
    budget, first, other = _budget(10), FakeJob(), FakeJob()

    async def run():
        async with _reserve(budget, other):
            pass
        async with _reserve(budget, first):
            async with _reserve(budget, other):
                raising = _raise(budget, first, 9.5)
                assert await _never_ends(raising)
                first.cancel_requested = True
                with pytest.raises(RuntimeError, match="cancelled"):
                    await raising
                assert not any(h.paused for h in budget._holds)
                assert budget._holds[0].need < 2 * GB     # kept what it had

    _run(run())


def test_nobody_new_is_let_in_while_an_admitted_job_waits():
    budget, first, other, new = _budget(10), FakeJob(), FakeJob(), FakeJob()

    async def run():
        entered = asyncio.Event()

        async def newcomer():
            async with _reserve(budget, new):
                entered.set()

        async with _reserve(budget, first):
            async with _reserve(budget, other):
                raising = _raise(budget, first, 8)
                budget._holds[1].need = 3 * GB
                assert await _never_ends(raising)
                arriving = asyncio.create_task(newcomer())
                assert await _never_ends(arriving)
            await raising
            await asyncio.wait_for(entered.wait(), 1)     # 8 + 1 fits in 10
            await arriving

    _run(run())


def test_the_later_job_goes_on_when_the_first_ends():
    budget, first, later = _budget(10), FakeJob(), FakeJob()

    async def run():
        release = asyncio.Event()

        async def hold_first():
            async with _reserve(budget, first):
                await release.wait()

        running = asyncio.create_task(hold_first())
        await asyncio.sleep(0)
        async with _reserve(budget, later):
            waiting = asyncio.create_task(budget.raise_for_features(later, 40 * GB, poll_s=0.01))
            assert await _never_ends(waiting)
            release.set()
            assert await waiting == 10 * GB
        await running

    _run(run())


def test_a_stopped_job_leaves_the_wait():
    budget, first, later = _budget(10), FakeJob(), FakeJob()

    async def run():
        async with _reserve(budget, first):
            with pytest.raises(RuntimeError, match="cancelled"):
                async with _reserve(budget, later):
                    waiting = asyncio.create_task(
                        budget.raise_for_features(later, 40 * GB, poll_s=0.01))
                    assert await _never_ends(waiting)
                    later.cancel_requested = True
                    await waiting
            assert budget.holders == 1

    _run(run())


def test_the_wait_is_the_memory_wait_and_does_not_eat_the_timeout():
    from services.map_generator import MapGenerationJob

    budget, first = _budget(10), FakeJob()
    job = MapGenerationJob("j851", [[0, 0], [0, 1], [1, 1], [0, 0]], {}, "s851")
    job.status = "running"

    async def run():
        async with asyncio.timeout(100) as deadline:
            job._deadline = deadline
            job.current_step = "Downloading map features"
            before = deadline.when()
            async with _reserve(budget, first):
                async with _reserve(budget, job):
                    waiting = asyncio.create_task(
                        budget.raise_for_features(job, 9.5 * GB, poll_s=0.01))
                    assert await _never_ends(waiting)
                    assert job.wait == {"reason": "memory"}
                    budget._holds[0].need = 0
                    await waiting
            assert job.wait is None
            assert deadline.when() >= before + 0.09
            assert job.current_step == "Downloading map features"
            assert job.step_timings == []       # the same phase goes on

    _run(run())


def test_no_limit_means_no_wait():
    async def run():
        budget, job = MemoryBudget(None), FakeJob()
        async with _reserve(budget, job):
            assert await budget.raise_for_features(job, 99 * GB) == 99 * GB

    _run(run())


def test_the_pipeline_raises_it_once_the_features_are_known():
    from services import map_generator

    source = inspect.getsource(map_generator)
    fetched = source.index("feature_counts = {k: len(")
    raised = source.index("raise_for_features(job")
    assert fetched < raised < source.index('job.current_step = "Generating heightmap..."')


# --- the layers' text -------------------------------------------------------

def _generator():
    return EnfusionProjectGenerator("m851", {})


@pytest.mark.parametrize("name", ["a.layer", "a.ent", "a.conf"])
def test_pieces_are_written_as_the_joined_text(tmp_path, monkeypatch, name):
    monkeypatch.setattr(epg, "_WRITE_CHARS", 7)
    gen = _generator()
    pieces = ["// Vägar å\n", 'SplineShapeEntity A : "{1}x" {\r\n}', "\n", "", "ø" * 30, "\n"]
    whole, parts = tmp_path / "whole" / name, tmp_path / "parts" / name
    for path in (whole, parts):
        path.parent.mkdir()
    gen._write_file(whole, "".join(pieces))
    gen._write_file(parts, pieces)
    banner = "" if name.endswith(".conf") else gen._GENERATOR_BANNER
    assert whole.read_bytes() == parts.read_bytes() == (banner + "".join(pieces)).encode("utf-8")


def test_the_log_line_counts_over_the_pieces(tmp_path, caplog):
    import logging

    gen = _generator()
    with caplog.at_level(logging.INFO, logger=epg.logger.name):
        gen._write_file(tmp_path / "r.layer", ['SplineShapeEntity A {\n', ' B : "{1}x" {\n', 'SplineShapeEntity C {\n'])
    size = (tmp_path / "r.layer").stat().st_size
    assert f"Wrote r.layer ({size / 1024:.1f} KB, 2 spline entities, 1 prefab instance(s))" in caplog.text


def test_freed_memory_is_given_back_after_the_join_and_each_layer(tmp_path, monkeypatch):
    from shapely.geometry import box

    calls = []
    monkeypatch.setattr(epg, "give_back", lambda: calls.append(1))
    gen = _generator()
    shapes = [box(0, 0, 1, 1), box(3, 0, 4, 1)]
    joined = gen._barrier_keep_out_joined(shapes)
    assert len(calls) == 1
    assert gen._barrier_keep_out_joined(shapes) is joined and len(calls) == 1
    gen._write_file(tmp_path / "x.layer", "x\n")
    assert len(calls) == 2


def test_give_back_is_harmless_here():
    from services.utils.give_back import give_back

    assert give_back() is None
