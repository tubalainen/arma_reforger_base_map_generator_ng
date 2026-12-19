"""
The Stop button (#645): the owner of a running generation can stop it.

The stop is cooperative. ``POST /api/job/{id}/cancel`` only sets a flag; the
pipeline looks at it at every step boundary, then ``run_generation`` removes
the job's files and ends the job as ``cancelled``: a terminal state of its
own, not ``failed``. A step running in a worker thread is never killed: the
job stays ``running`` (with ``cancel_requested``) until that step returns.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import map_generator, output_cleanup  # noqa: E402

JOB_ID = "StopJobSSSSSSSSSSSSS12"
POLYGON = [[0, 0], [1, 0], [1, 1], [0, 0]]
COUNTRY_INFO = {
    "primary_country": "SE",
    "countries": ["SE"],
    "crs": "EPSG:3006",
    "bbox": (0.0, 0.0, 1.0, 1.0),
}


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    spawned: list[tuple[str, float]] = []
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: spawned.append((j, m)))

    # The step after country detection. If the stop works it is never reached.
    second_step_calls: list[int] = []

    def second_step(*_a, **_k):
        second_step_calls.append(1)
        raise RuntimeError("the pipeline went on after the stop")

    from services.utils import geo

    monkeypatch.setattr(geo, "estimate_bbox_dimensions_m", second_step)

    def make_job(first_step):
        monkeypatch.setattr(map_generator, "step_detect_countries", first_step)
        return map_generator.MapGenerationJob(JOB_ID, POLYGON, {}, "session-test")

    return make_job, spawned, second_step_calls, tmp_path


def _assert_cancelled(job, spawned, second_step_calls, out):
    assert job.status == "cancelled"
    assert job.errors == [], "a stop is not a failure"
    assert job.result is None
    assert job.current_step == "Generation stopped"
    assert job.completed_at is not None
    assert second_step_calls == [], "the pipeline went on after the stop"
    assert any("stopped by the user" in e["message"] for e in job.logs)
    assert not any(e["level"] == "error" for e in job.logs)
    assert not (out / JOB_ID).exists(), "partial files were left behind"
    assert not (out / f"map_{JOB_ID}.zip").exists()
    # The usual delayed cleanup still runs, as a second try for a locked file.
    assert spawned == [(JOB_ID, output_cleanup.FILE_RETENTION_MINUTES)]


def test_stop_between_steps_ends_cancelled_and_removes_the_folder(pipeline):
    make_job, spawned, second_step_calls, out = pipeline

    async def first_step(*_a, **_k):
        # The pipeline has made the job folder; leave partial output in it.
        (out / JOB_ID / "heightmap.png").write_bytes(b"partial")
        (out / f"map_{JOB_ID}.zip").write_bytes(b"partial")
        assert map_generator.request_cancel(job) is True
        return COUNTRY_INFO

    job = make_job(first_step)
    asyncio.run(map_generator.run_generation(job))

    _assert_cancelled(job, spawned, second_step_calls, out)
    assert job.to_dict()["status"] == "cancelled"
    assert job.to_dict()["cancel_requested"] is True


def test_guard_the_second_step_sentinel_fires_without_a_stop(pipeline):
    """Mutation check: with no stop the sentinel is reached and the job fails."""
    make_job, _spawned, second_step_calls, _out = pipeline

    async def first_step(*_a, **_k):
        return COUNTRY_INFO

    job = make_job(first_step)
    asyncio.run(map_generator.run_generation(job))

    assert second_step_calls == [1]
    assert job.status == "failed"


def test_stop_during_a_worker_thread_waits_for_the_step(pipeline):
    """
    A step in ``asyncio.to_thread`` cannot be interrupted: the job stays
    "running" with ``cancel_requested`` (so the output sweep leaves the folder
    alone and the page shows "Stopping...") and stops when the step returns.
    """
    make_job, spawned, second_step_calls, out = pipeline
    release = threading.Event()
    in_thread = threading.Event()
    seen: dict = {}

    def blocking_work():
        in_thread.set()
        release.wait(5)

    async def first_step(*_a, **_k):
        await asyncio.to_thread(blocking_work)
        return COUNTRY_INFO

    job = make_job(first_step)

    async def run():
        task = asyncio.create_task(map_generator.run_generation(job))
        await asyncio.to_thread(in_thread.wait, 5)
        assert map_generator.request_cancel(job) is True
        await asyncio.sleep(0.2)  # the thread is still blocked
        seen["status"] = job.status
        seen["flag"] = job.cancel_requested
        seen["folder"] = (out / JOB_ID).exists()
        seen["live"] = output_cleanup._job_is_live(JOB_ID)
        release.set()
        await task

    with map_generator._jobs_lock:
        map_generator._jobs[JOB_ID] = job
    try:
        asyncio.run(run())
    finally:
        with map_generator._jobs_lock:
            map_generator._jobs.pop(JOB_ID, None)

    assert seen == {"status": "running", "flag": True, "folder": True, "live": True}
    _assert_cancelled(job, spawned, second_step_calls, out)


def test_stop_while_pending_never_starts_the_pipeline(pipeline):
    make_job, spawned, second_step_calls, out = pipeline
    first_step_calls: list[int] = []

    async def first_step(*_a, **_k):
        first_step_calls.append(1)
        return COUNTRY_INFO

    job = make_job(first_step)
    assert map_generator.request_cancel(job) is True
    asyncio.run(map_generator.run_generation(job))

    assert first_step_calls == []
    _assert_cancelled(job, spawned, second_step_calls, out)


def test_second_stop_is_harmless(pipeline):
    make_job, spawned, second_step_calls, out = pipeline

    async def first_step(*_a, **_k):
        assert map_generator.request_cancel(job) is True
        assert map_generator.request_cancel(job) is False
        return COUNTRY_INFO

    job = make_job(first_step)
    asyncio.run(map_generator.run_generation(job))
    _assert_cancelled(job, spawned, second_step_calls, out)

    logs_before = list(job.logs)
    assert map_generator.request_cancel(job) is False  # after it has stopped
    assert job.status == "cancelled"
    assert job.logs == logs_before
    assert sum("Stop requested" in e["message"] for e in job.logs) == 1


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_stop_on_an_ended_job_changes_nothing(state):
    job = map_generator.MapGenerationJob(JOB_ID, POLYGON, {}, "session-test")
    job.status = state
    job.result = {"zip_file": "map.zip"}
    before = job.to_dict()

    assert map_generator.request_cancel(job) is False
    assert job.to_dict() == before
    job.current_step = "still settable"  # the setter does not raise on an ended job


def test_timeout_wins_over_a_stop_that_never_got_a_step_boundary(pipeline, monkeypatch):
    """A stop requested on a hung step: the timeout still ends the job (failed)."""
    make_job, spawned, _calls, _out = pipeline
    monkeypatch.setattr(map_generator, "JOB_TIMEOUT_MINUTES", 0.2 / 60)

    async def hang(*_a, **_k):
        map_generator.request_cancel(job)
        await asyncio.sleep(3)

    job = make_job(hang)
    asyncio.run(map_generator.run_generation(job))

    assert job.status == "failed"
    assert any("timed out" in e for e in job.errors)


# ---------------------------------------------------------------------------
# The endpoint
# ---------------------------------------------------------------------------

pytest.importorskip("fastapi", reason="fastapi required for the endpoint tests")
from starlette.testclient import TestClient  # noqa: E402


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    """The real app, with the pipeline replaced by one that waits for a stop."""
    import config
    import main

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "validate_polygon", lambda _p: None)
    # The app's own rate limiter, with known limits: another test file
    # re-imports middleware.rate_limit with tiny ones, and whichever copy
    # main imported first is the one the app uses.
    limits = main.RateLimitMiddleware.dispatch.__globals__
    monkeypatch.setitem(limits, "REQUESTS_PER_MINUTE", 1000)
    monkeypatch.setitem(limits, "GENERATE_PER_HOUR", 4)

    # "release": cleared by a test to keep the job running after the stop
    # was requested (a step that has not returned yet). "end_as": how the job
    # ends once released. "refunds": results of every rate-limit refund.
    release = threading.Event()
    release.set()
    state = {"mode": "wait", "release": release, "end_as": "cancelled", "refunds": []}

    real_refund = main.RateLimitMiddleware.refund_generate

    def counting_refund(self, key):
        result = real_refund(self, key)
        state["refunds"].append(result)
        return result

    monkeypatch.setattr(main.RateLimitMiddleware, "refund_generate", counting_refund)

    async def fake_run_generation(job):
        job.status = "running"
        if state["mode"] == "complete":
            job.status = "completed"
            job.result = {"zip_file": f"map_{job.job_id}.zip"}
            return
        for _ in range(500):
            if job.cancel_requested and release.is_set():
                if state["end_as"] == "cancelled":
                    await map_generator._finish_cancelled(job)
                else:  # the step in progress ended the job some other way
                    job.status = state["end_as"]
                return
            await asyncio.sleep(0.01)
        job.status = "failed"

    monkeypatch.setattr(map_generator, "run_generation", fake_run_generation)
    created: list[str] = []
    real_create = map_generator.create_job

    def tracking_create(*a, **k):
        job = real_create(*a, **k)
        created.append(job.job_id)
        return job

    monkeypatch.setattr(map_generator, "create_job", tracking_create)
    yield main.app, state
    with map_generator._jobs_lock:
        for job_id in created:
            map_generator._jobs.pop(job_id, None)


BODY = {"polygon": POLYGON, "options": {}}


def _generate_limit() -> int:
    import main

    return main.RateLimitMiddleware.dispatch.__globals__["GENERATE_PER_HOUR"]


def _client(app) -> TestClient:
    # https: the session cookie is Secure for a non-local client.
    client = TestClient(app, base_url="https://testserver")
    assert client.get("/").status_code == 200  # sets the session cookie
    return client


def _start_in_thread(client) -> tuple[threading.Thread, dict]:
    """POST /api/generate; TestClient returns only when the job has ended."""
    box: dict = {}

    def post():
        box["resp"] = client.post("/api/generate", json=BODY)

    thread = threading.Thread(target=post, daemon=True)
    thread.start()
    return thread, box


def _running_job_of(session_cookie: str):
    for _ in range(500):
        with map_generator._jobs_lock:
            jobs = [
                j for j in map_generator._jobs.values()
                if j.session_id == session_cookie and j.status == "running"
            ]
        if jobs:
            return jobs[0]
        threading.Event().wait(0.01)
    raise AssertionError("the job never started")


def test_endpoint_owner_stops_the_job_and_other_sessions_are_refused(app_env):
    app, _state = app_env
    owner = _client(app)
    stranger = _client(app)
    owner_sid = owner.cookies.get("arma_session")
    assert owner_sid and owner_sid != stranger.cookies.get("arma_session")

    thread, box = _start_in_thread(owner)
    job = _running_job_of(owner_sid)
    url = f"/api/job/{job.job_id}/cancel"

    # Another session: refused, and the job is untouched.
    refused = stranger.post(url)
    assert refused.status_code == 403
    assert job.cancel_requested is False and job.status == "running"

    # No session cookie at all: a fresh session, so refused as well.
    assert TestClient(app, base_url="https://testserver").post(url).status_code == 403
    assert job.cancel_requested is False

    # Unknown job.
    assert owner.post("/api/job/" + "x" * len(job.job_id) + "/cancel").status_code == 404

    ok = owner.post(url)
    assert ok.status_code == 200
    assert ok.json()["cancel_requested"] is True
    assert ok.json()["status"] in ("running", "cancelled")

    thread.join(10)
    assert box["resp"].status_code == 200
    assert job.status == "cancelled"

    # The public status says so, and there is nothing to download.
    status = owner.get(f"/status/{job.job_id}").json()
    assert status["status"] == "cancelled"
    assert status["result"] is None
    assert owner.get(f"/download/{job.job_id}").status_code == 404

    # A second stop, now on an ended job: harmless, same answer.
    again = owner.post(url)
    assert again.status_code == 200
    assert again.json()["status"] == "cancelled"
    assert job.status == "cancelled"


def test_endpoint_stop_after_completion_changes_nothing(app_env):
    app, state = app_env
    state["mode"] = "complete"
    owner = _client(app)

    resp = owner.post("/api/generate", json=BODY)
    assert resp.status_code == 200
    job = map_generator.get_job(resp.json()["job_id"])
    assert job.status == "completed"
    before = job.to_dict()

    stop = owner.post(f"/api/job/{job.job_id}/cancel")
    assert stop.status_code == 200
    assert stop.json() == {
        "job_id": job.job_id, "status": "completed", "cancel_requested": False,
    }
    assert job.to_dict() == before


def test_stopped_generations_do_not_use_up_the_hourly_limit(app_env):
    """
    The slot is free afterwards: the session can start again at once, and a
    stopped job is not counted by the /api/generate rate limit.
    """
    app, state = app_env
    owner = _client(app)
    owner_sid = owner.cookies.get("arma_session")
    rounds = _generate_limit() + 2  # past the limit if stops counted

    for n in range(rounds):
        thread, box = _start_in_thread(owner)
        job = _running_job_of(owner_sid)
        assert owner.post(f"/api/job/{job.job_id}/cancel").status_code == 200
        # A repeated stop must not refund a second slot.
        assert owner.post(f"/api/job/{job.job_id}/cancel").status_code == 200
        thread.join(10)
        assert box["resp"].status_code == 200, f"start {n + 1} was rate limited"
        assert job.status == "cancelled"
    assert state["refunds"] == [True] * rounds


def test_slot_is_handed_back_when_the_job_has_stopped_not_at_the_click(app_env):
    """
    Owner decision on #645: while the stopped job is still running (its step
    has not returned) the slot stays taken; it is handed back exactly once,
    when the job reaches "cancelled".
    """
    app, state = app_env
    owner = _client(app)
    owner_sid = owner.cookies.get("arma_session")
    limit = _generate_limit()

    # Fill the hourly limit: limit - 1 finished jobs, then one that runs.
    state["mode"] = "complete"
    for _ in range(limit - 1):
        assert owner.post("/api/generate", json=BODY).status_code == 200
    state["mode"] = "wait"
    state["release"].clear()
    thread, box = _start_in_thread(owner)
    job = _running_job_of(owner_sid)

    # Stop requested, twice, but the job is still running: no refund yet,
    # and a new generation is still refused.
    for _ in range(2):
        stop = owner.post(f"/api/job/{job.job_id}/cancel")
        assert stop.json() == {
            "job_id": job.job_id, "status": "running", "cancel_requested": True,
        }
    assert state["refunds"] == []
    assert owner.post("/api/generate", json=BODY).status_code == 429

    # The step returns, the job reaches "cancelled": one refund.
    state["release"].set()
    thread.join(10)
    assert box["resp"].status_code == 200
    assert job.status == "cancelled"
    assert state["refunds"] == [True]

    # A stop on the ended job refunds nothing more.
    assert owner.post(f"/api/job/{job.job_id}/cancel").status_code == 200
    assert state["refunds"] == [True]

    # Exactly one slot is free: one more start is accepted, the next is not.
    state["mode"] = "complete"
    assert owner.post("/api/generate", json=BODY).status_code == 200
    assert owner.post("/api/generate", json=BODY).status_code == 429


@pytest.mark.parametrize("end_as", ["failed", "completed"])
def test_no_refund_if_the_job_ends_another_way_after_the_stop(app_env, end_as):
    """Stop requested, but the job fails (timeout) or completes first."""
    app, state = app_env
    owner = _client(app)
    owner_sid = owner.cookies.get("arma_session")
    limit = _generate_limit()

    state["mode"] = "complete"
    for _ in range(limit - 1):
        assert owner.post("/api/generate", json=BODY).status_code == 200
    state["mode"] = "wait"
    state["end_as"] = end_as
    state["release"].clear()
    thread, box = _start_in_thread(owner)
    job = _running_job_of(owner_sid)

    assert owner.post(f"/api/job/{job.job_id}/cancel").status_code == 200
    state["release"].set()
    thread.join(10)

    assert job.status == end_as
    assert state["refunds"] == []
    assert owner.post(f"/api/job/{job.job_id}/cancel").status_code == 200
    assert state["refunds"] == []
    assert owner.post("/api/generate", json=BODY).status_code == 429


def test_guard_unstopped_generations_do_hit_the_hourly_limit(app_env):
    """Mutation check for the test above: without stops the limit bites."""
    app, state = app_env
    state["mode"] = "complete"
    owner = _client(app)

    codes = [
        owner.post("/api/generate", json=BODY).status_code
        for _ in range(_generate_limit() + 1)
    ]
    assert codes == [200] * _generate_limit() + [429]


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def test_page_has_the_stop_button_and_handles_the_cancelled_state():
    html = (WEBAPP_DIR / "static" / "index.html").read_text(encoding="utf-8")
    js = (WEBAPP_DIR / "static" / "js" / "app.js").read_text(encoding="utf-8")

    overlay = html.index('id="progress-overlay"')
    results = html.index('id="results-panel"')
    assert overlay < html.index('id="btn-stop"') < results

    assert "/cancel`, { method: 'POST' }" in js
    assert "job.status === 'cancelled'" in js
    assert "job.cancel_requested" in js
    # A stopped job never reaches the results panel (nothing to download).
    cancelled = js.index("job.status === 'cancelled'")
    branch = js[cancelled:js.index("schedule();", cancelled)]
    assert "showResults" not in branch
    assert "btn-generate').disabled = false" in branch
