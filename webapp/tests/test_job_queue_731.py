"""
The generation queue (#731): one map at a time (configurable), first come
first served, one queued or running map per session, position shown.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import job_queue, map_generator, output_cleanup  # noqa: E402
from services.job_queue import JobQueue  # noqa: E402

POLYGON = [[0, 0], [1, 0], [1, 1], [0, 0]]
FAST = 0.01


@pytest.fixture(autouse=True)
def fresh_queue(monkeypatch):
    monkeypatch.delenv("GENERATION_MAX_CONCURRENT_JOBS", raising=False)
    job_queue.reset_job_queue()
    yield
    job_queue.reset_job_queue()


def _job(name: str) -> map_generator.MapGenerationJob:
    return map_generator.MapGenerationJob(f"Q731{name:S<18}", POLYGON, {}, "s-" + name)


async def _hold(queue, job, events, release: asyncio.Event, **kw):
    async with queue.slot(job, poll_s=FAST, **kw):
        events.append(("start", job.job_id))
        await release.wait()
    events.append(("end", job.job_id))


# ---------------------------------------------------------------------------
# The queue itself
# ---------------------------------------------------------------------------

def test_one_at_a_time_in_order_with_positions():
    async def scenario():
        q = JobQueue(1)
        a, b, c = _job("a"), _job("b"), _job("c")
        rel = {j.job_id: asyncio.Event() for j in (a, b, c)}
        events: list = []
        tasks = []
        for j in (a, b, c):
            tasks.append(asyncio.create_task(_hold(q, j, events, rel[j.job_id])))
            await asyncio.sleep(FAST * 3)  # arrive in this order

        assert events == [("start", a.job_id)]
        assert q.position(a) is None and q.position(b) == 1 and q.position(c) == 2
        assert (q.waiting_count(), q.running_count()) == (2, 1)
        assert b.current_step == "Waiting in queue..."
        assert any("in the queue" in e["message"] for e in b.logs)

        rel[a.job_id].set()
        await asyncio.sleep(FAST * 5)
        assert events[-1] == ("start", b.job_id)
        assert q.position(c) == 1

        rel[b.job_id].set()
        rel[c.job_id].set()
        await asyncio.gather(*tasks)
        assert [e for e in events if e[0] == "start"] == [
            ("start", a.job_id), ("start", b.job_id), ("start", c.job_id),
        ]
        assert (q.waiting_count(), q.running_count()) == (0, 0)

    asyncio.run(scenario())


def test_guard_two_slots_run_two_at_once():
    async def scenario():
        q = JobQueue(2)
        a, b, c = _job("a"), _job("b"), _job("c")
        release = asyncio.Event()
        events: list = []
        tasks = [asyncio.create_task(_hold(q, j, events, release)) for j in (a, b, c)]
        await asyncio.sleep(FAST * 5)
        assert {e[1] for e in events} == {a.job_id, b.job_id}
        assert q.position(c) == 1
        release.set()
        await asyncio.gather(*tasks)

    asyncio.run(scenario())


def test_zero_means_no_limit():
    async def scenario():
        q = JobQueue(0)
        jobs = [_job(str(i)) for i in range(5)]
        release = asyncio.Event()
        events: list = []
        tasks = [asyncio.create_task(_hold(q, j, events, release)) for j in jobs]
        await asyncio.sleep(FAST * 5)
        assert len(events) == 5
        release.set()
        await asyncio.gather(*tasks)

    asyncio.run(scenario())


def test_a_slot_is_freed_when_the_body_raises():
    async def scenario():
        q = JobQueue(1)
        a, b = _job("a"), _job("b")

        async def failing():
            async with q.slot(a, poll_s=FAST):
                await asyncio.sleep(FAST * 3)
                raise RuntimeError("boom")

        events: list = []
        t1 = asyncio.create_task(failing())
        await asyncio.sleep(FAST)
        release = asyncio.Event()
        release.set()
        t2 = asyncio.create_task(_hold(q, b, events, release))
        with pytest.raises(RuntimeError):
            await t1
        await t2
        assert events == [("start", b.job_id), ("end", b.job_id)]
        assert q.running_count() == 0

    asyncio.run(scenario())


def test_a_stop_while_queued_leaves_the_line_and_renumbers():
    async def scenario():
        q = JobQueue(1)
        a, b, c = _job("a"), _job("b"), _job("c")
        release = asyncio.Event()
        events: list = []
        ta = asyncio.create_task(_hold(q, a, events, release))
        await asyncio.sleep(FAST * 2)
        tb = asyncio.create_task(_hold(q, b, events, release))
        await asyncio.sleep(FAST * 2)
        tc = asyncio.create_task(_hold(q, c, events, release))
        await asyncio.sleep(FAST * 2)
        assert q.position(c) == 2

        assert map_generator.request_cancel(b) is True
        with pytest.raises(map_generator.JobCancelled):
            await tb
        assert q.position(b) is None and q.position(c) == 1
        release.set()
        await asyncio.gather(ta, tc)
        assert ("start", b.job_id) not in events

    asyncio.run(scenario())


def test_an_abandoned_queued_job_leaves_the_line():
    async def scenario():
        q = JobQueue(1)
        a, b = _job("a"), _job("b")
        release = asyncio.Event()
        events: list = []
        ta = asyncio.create_task(_hold(q, a, events, release))
        await asyncio.sleep(FAST * 2)
        b.last_seen = time.monotonic() - 1000  # nobody has polled it
        with pytest.raises(map_generator.JobCancelled):
            await _hold(q, b, events, release, abandon_s=60)
        assert any("stopped asking" in e["message"] for e in b.logs)
        assert b.abandoned is True
        assert q.waiting_count() == 0
        release.set()
        await ta

    asyncio.run(scenario())


def test_a_polled_job_is_not_abandoned():
    async def scenario():
        q = JobQueue(1)
        a, b = _job("a"), _job("b")
        release = asyncio.Event()
        events: list = []
        ta = asyncio.create_task(_hold(q, a, events, release))
        await asyncio.sleep(FAST * 2)
        tb = asyncio.create_task(_hold(q, b, events, release, abandon_s=FAST * 4))
        for _ in range(10):  # the page keeps polling
            b.touch()
            await asyncio.sleep(FAST)
        assert q.position(b) == 1
        release.set()
        await asyncio.gather(ta, tb)
        assert ("start", b.job_id) in events

    asyncio.run(scenario())


@pytest.mark.parametrize("raw,expected", [
    ("", 1), ("1", 1), ("3", 3), ("0", 0), ("-2", 0), ("x", 1),
])
def test_env_setting(monkeypatch, raw, expected):
    monkeypatch.setenv("GENERATION_MAX_CONCURRENT_JOBS", raw)
    assert job_queue.max_concurrent_from_env() == expected


def test_abandon_limit_outlasts_a_throttled_background_tab():
    # A hidden tab may poll once a minute or not at all for minutes (#731).
    from config.jobs import QUEUE_ABANDON_SECONDS

    assert QUEUE_ABANDON_SECONDS >= 10 * 60


def test_status_shows_the_position_only_while_queued():
    q = job_queue.get_job_queue()
    a = _job("a")
    assert a.to_dict()["wait"] is None  # not in line yet
    q._waiting.append(a)
    a.begin_wait("queue", "Waiting in queue...")
    try:
        assert a.to_dict()["wait"] == {
            "reason": "queue", "position": 1, "waiting": 1, "running": 0,
        }
        q._waiting.clear()  # admitted
        assert a.to_dict()["wait"] is None
        a.begin_wait("memory", "Waiting for memory...")
        assert a.to_dict()["wait"] == {"reason": "memory"}
        a.end_wait()
        assert a.to_dict()["wait"] is None
    finally:
        q._waiting.clear()


# ---------------------------------------------------------------------------
# run_generation
# ---------------------------------------------------------------------------

@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: None)
    gates: dict[str, asyncio.Event] = {}
    started: list[str] = []

    async def fake_pipeline(job):
        job.status = "running"
        job.current_step = "Detecting countries..."
        started.append(job.job_id)
        await gates[job.job_id].wait()
        job.status = "completed"

    monkeypatch.setattr(map_generator, "_run_pipeline", fake_pipeline)
    monkeypatch.setattr(job_queue, "QUEUE_POLL_SECONDS", FAST)
    return gates, started


def test_run_generation_queues_the_second_job(pipeline):
    gates, started = pipeline

    async def scenario():
        a, b = _job("a"), _job("b")
        gates[a.job_id], gates[b.job_id] = asyncio.Event(), asyncio.Event()
        ta = asyncio.create_task(map_generator.run_generation(a))
        await asyncio.sleep(FAST * 3)
        tb = asyncio.create_task(map_generator.run_generation(b))
        await asyncio.sleep(FAST * 5)
        assert started == [a.job_id]
        assert b.status == "pending"
        assert b.to_dict()["wait"]["position"] == 1

        gates[a.job_id].set()
        await ta
        await asyncio.sleep(FAST * 5)
        assert started == [a.job_id, b.job_id]
        gates[b.job_id].set()
        await tb
        assert (a.status, b.status) == ("completed", "completed")
        # Queue time is not a pipeline step.
        assert all("queue" not in t["step"] for t in b.step_timings)

    asyncio.run(scenario())


def test_queue_time_does_not_count_against_the_timeout(pipeline, monkeypatch):
    gates, started = pipeline
    monkeypatch.setattr(map_generator, "JOB_TIMEOUT_MINUTES", 1.5 / 60)

    async def scenario():
        a, b = _job("a"), _job("b")
        gates[a.job_id], gates[b.job_id] = asyncio.Event(), asyncio.Event()
        ta = asyncio.create_task(map_generator.run_generation(a))
        await asyncio.sleep(FAST * 3)
        tb = asyncio.create_task(map_generator.run_generation(b))
        # Each runs 0.9 s of its 1.5 s: room for a loaded machine. b's wait and
        # run together are over 1.5 s, so it fails if its wait counts.
        await asyncio.sleep(0.9)
        gates[a.job_id].set()
        await ta
        await asyncio.sleep(0.9)
        gates[b.job_id].set()
        await tb
        assert (a.status, b.status) == ("completed", "completed")

    asyncio.run(scenario())


def test_a_timed_out_job_frees_its_slot(pipeline, monkeypatch):
    gates, started = pipeline
    monkeypatch.setattr(map_generator, "JOB_TIMEOUT_MINUTES", 0.1 / 60)

    async def scenario():
        a, b = _job("a"), _job("b")
        gates[a.job_id] = asyncio.Event()  # never set: a times out
        gates[b.job_id] = asyncio.Event()
        gates[b.job_id].set()
        await asyncio.gather(
            map_generator.run_generation(a), map_generator.run_generation(b),
        )
        assert a.status == "failed" and b.status == "completed"
        assert job_queue.get_job_queue().running_count() == 0

    asyncio.run(scenario())


def test_stopping_a_queued_job_ends_it_cancelled(pipeline):
    gates, started = pipeline

    async def scenario():
        a, b = _job("a"), _job("b")
        gates[a.job_id], gates[b.job_id] = asyncio.Event(), asyncio.Event()
        refunds: list = []
        ta = asyncio.create_task(map_generator.run_generation(a))
        await asyncio.sleep(FAST * 3)
        tb = asyncio.create_task(map_generator.run_generation(b))
        await asyncio.sleep(FAST * 3)
        map_generator.request_cancel(b, on_cancelled=lambda: refunds.append(1))
        await tb
        assert b.status == "cancelled" and refunds == [1]
        assert b.job_id not in started
        gates[a.job_id].set()
        await ta

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# The endpoint: one queued or running map per session
# ---------------------------------------------------------------------------

pytest.importorskip("fastapi", reason="fastapi required for the endpoint tests")
from starlette.testclient import TestClient  # noqa: E402


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    import config
    import main

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "validate_polygon", lambda _p: None)
    limits = main.RateLimitMiddleware.dispatch.__globals__
    monkeypatch.setitem(limits, "REQUESTS_PER_MINUTE", 1000)
    monkeypatch.setitem(limits, "GENERATE_PER_HOUR", 3)

    # The background task leaves the job pending, as if it were queued.
    async def queued(job):
        return None

    monkeypatch.setattr(map_generator, "run_generation", queued)
    created: list[str] = []
    real_create = map_generator.create_job

    def tracking_create(*a, **k):
        job = real_create(*a, **k)
        created.append(job.job_id)
        return job

    monkeypatch.setattr(map_generator, "create_job", tracking_create)
    yield main.app, created
    with map_generator._jobs_lock:
        for job_id in created:
            map_generator._jobs.pop(job_id, None)


BODY = {"polygon": POLYGON, "options": {}}


def _client(app) -> TestClient:
    client = TestClient(app, base_url="https://testserver")
    assert client.get("/").status_code == 200
    return client


def test_second_generate_from_the_same_session_is_refused(app_env):
    app, created = app_env
    owner = _client(app)
    other = _client(app)

    first = owner.post("/api/generate", json=BODY)
    assert first.status_code == 200
    job_id = first.json()["job_id"]

    # Refused, and the answer names the job so a reloaded page can follow it.
    # The rate-limit slot is handed back: the limit is 3, and 4 refused
    # attempts would otherwise have used it up.
    for _ in range(4):
        again = owner.post("/api/generate", json=BODY)
        assert again.status_code == 409
        body = again.json()
        assert body["job_id"] == job_id and body["access_token"]
        assert "already have a map" in body["detail"]
    assert len(created) == 1

    # Another session can still queue its map.
    assert other.post("/api/generate", json=BODY).status_code == 200

    # Once the first map has ended, the owner can start the next.
    map_generator.get_job(job_id).status = "completed"
    assert owner.post("/api/generate", json=BODY).status_code == 200


def test_status_poll_touches_the_job(app_env):
    app, _created = app_env
    owner = _client(app)
    job_id = owner.post("/api/generate", json=BODY).json()["job_id"]
    job = map_generator.get_job(job_id)
    job.last_seen = 0
    assert owner.get(f"/status/{job_id}").status_code == 200
    assert job.last_seen > 0


# ---------------------------------------------------------------------------
# The queue and the memory gate (#687) together
# ---------------------------------------------------------------------------

GB = 1024 ** 3
BIG = 5000  # px per side: about 7.3 GB, so a 10 GB limit fits one, not two


@pytest.fixture
def with_memory(tmp_path, monkeypatch):
    """Two queue slots, memory for one big map; a pipeline that reserves."""
    import config
    from services import memory_budget as mb

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: None)
    monkeypatch.setattr(job_queue, "QUEUE_POLL_SECONDS", FAST)
    monkeypatch.setenv("GENERATION_MAX_CONCURRENT_JOBS", "2")
    job_queue.reset_job_queue()
    monkeypatch.setattr(mb, "_budget", None)
    budget = mb.MemoryBudget(10 * GB)
    monkeypatch.setattr(mb, "get_budget", lambda: budget)

    gates: dict[str, asyncio.Event] = {}
    holding: list[str] = []
    run_s: dict[str, float] = {}

    async def fake_pipeline(job):
        job.status = "running"
        job.current_step = "Sizing terrain..."
        async with budget.reserve(BIG, BIG, job=job, poll_s=FAST):
            job.current_step = "Downloading elevation data..."
            holding.append(job.job_id)
            if job.job_id in run_s:
                await asyncio.sleep(run_s[job.job_id])
            else:
                await gates[job.job_id].wait()
        job.status = "completed"

    monkeypatch.setattr(map_generator, "_run_pipeline", fake_pipeline)
    return budget, gates, holding, run_s


def test_second_slot_waits_on_memory_and_third_on_the_queue(with_memory):
    budget, gates, holding, _run_s = with_memory

    async def scenario():
        a, b, c = _job("a"), _job("b"), _job("c")
        for j in (a, b, c):
            gates[j.job_id] = asyncio.Event()
        tasks = []
        for j in (a, b, c):
            tasks.append(asyncio.create_task(map_generator.run_generation(j)))
            await asyncio.sleep(FAST * 4)

        assert holding == [a.job_id]
        # b has its turn (a queue slot) but no memory yet; c waits in line.
        assert b.to_dict()["wait"] == {"reason": "memory"}
        assert b.current_step.startswith("Waiting for memory")
        assert c.to_dict()["wait"]["reason"] == "queue"
        assert c.to_dict()["wait"]["position"] == 1
        assert budget.holders == 1

        gates[a.job_id].set()
        await asyncio.sleep(FAST * 6)
        assert holding == [a.job_id, b.job_id]
        assert b.to_dict()["wait"] is None
        # c has b's old place: a slot, and now waits on memory.
        assert c.to_dict()["wait"] == {"reason": "memory"}

        gates[b.job_id].set()
        gates[c.job_id].set()
        await asyncio.gather(*tasks)
        assert [j.status for j in (a, b, c)] == ["completed"] * 3
        assert (budget.reserved, budget.holders) == (0, 0)
        assert job_queue.get_job_queue().running_count() == 0

    asyncio.run(scenario())


def test_memory_wait_is_not_a_step_and_not_against_the_timeout(with_memory, monkeypatch):
    # Over half a second to spare: 0.15 s failed on a server that was building maps.
    budget, gates, holding, run_s = with_memory
    monkeypatch.setattr(map_generator, "JOB_TIMEOUT_MINUTES", 1.6 / 60)

    async def scenario():
        a, b = _job("a"), _job("b")
        run_s[a.job_id] = 1.0   # holds the memory for 1.0 s of its 1.6 s
        run_s[b.job_id] = 0.9   # waits ~1.0 s, then runs 0.9 s: 1.9 s in all
        ta = asyncio.create_task(map_generator.run_generation(a))
        await asyncio.sleep(FAST * 2)
        await asyncio.gather(ta, map_generator.run_generation(b))
        assert (a.status, b.status) == ("completed", "completed"), b.errors
        sizing = [t for t in b.step_timings if t["step"] == "Sizing terrain..."]
        assert sizing and sizing[0]["seconds"] < 0.6, b.step_timings
        assert all("memory" not in t["step"].lower() for t in b.step_timings)

    asyncio.run(scenario())


def test_guard_without_the_memory_wait_b_would_time_out(with_memory, monkeypatch):
    """Mutation check for the test above: a deadline that is not pushed back."""
    budget, gates, holding, run_s = with_memory
    monkeypatch.setattr(map_generator, "JOB_TIMEOUT_MINUTES", 1.6 / 60)
    monkeypatch.setattr(map_generator.MapGenerationJob, "end_wait", lambda self: 0.0)

    async def scenario():
        a, b = _job("a"), _job("b")
        run_s[a.job_id] = 1.0
        run_s[b.job_id] = 0.9
        ta = asyncio.create_task(map_generator.run_generation(a))
        await asyncio.sleep(FAST * 2)
        await asyncio.gather(ta, map_generator.run_generation(b))
        assert b.status == "failed"

    asyncio.run(scenario())


def test_leaving_the_queue_releases_no_memory(with_memory, monkeypatch):
    budget, gates, holding, _run_s = with_memory
    monkeypatch.setenv("GENERATION_MAX_CONCURRENT_JOBS", "1")
    job_queue.reset_job_queue()

    async def scenario():
        a, b = _job("a"), _job("b")
        gates[a.job_id], gates[b.job_id] = asyncio.Event(), asyncio.Event()
        ta = asyncio.create_task(map_generator.run_generation(a))
        await asyncio.sleep(FAST * 3)
        tb = asyncio.create_task(map_generator.run_generation(b))
        await asyncio.sleep(FAST * 3)
        held = budget.reserved
        assert budget.holders == 1 and held > 0

        map_generator.request_cancel(b)
        await tb
        assert b.status == "cancelled"
        # a's reservation is untouched: b never reserved, so released nothing.
        assert (budget.reserved, budget.holders) == (held, 1)
        gates[a.job_id].set()
        await ta
        assert (budget.reserved, budget.holders) == (0, 0)

    asyncio.run(scenario())
