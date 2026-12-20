"""
A job cut off by a server restart is reported as such (#687).

A user saw "The server no longer knows this job (was it restarted?)" at 70 %
of a ~10.7 km map, twice. The job store is in memory and jobs are never
removed from it, so that 404 only comes from a new server process: the old
one died under the job (an out-of-memory kill restarted by Docker is the
usual way). Every running job now keeps a marker file; the next process finds
it, logs it, and ``/status`` answers 410 with what happened and where.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import job_markers, map_generator, output_cleanup  # noqa: E402

JOB_ID = "LostJob687LLLLLLLLLLL1"
# ~10.7 km square near Stockholm.
POLYGON = [[18.0, 59.3], [18.188, 59.3], [18.188, 59.396], [18.0, 59.396], [18.0, 59.3]]


@pytest.fixture(autouse=True)
def _clean_state():
    job_markers._active.clear()
    job_markers._interrupted.clear()
    yield
    job_markers._active.clear()
    job_markers._interrupted.clear()


def _job():
    return map_generator.MapGenerationJob(JOB_ID, POLYGON, {}, "session-test")


def test_map_size_km_is_about_right():
    w, h = job_markers.map_size_km(POLYGON)
    assert 10.0 < w < 11.5 and 10.0 < h < 11.5
    assert job_markers.map_size_km([]) is None
    assert job_markers.map_size_km([["x"]]) is None


def test_marker_lifecycle(tmp_path):
    job = _job()
    job_markers.start(job, tmp_path)
    marker = tmp_path / ".running" / f"{JOB_ID}.json"
    assert marker.exists()

    job.status = "running"
    job.progress = 70
    job.current_step = "Generating surface masks..."  # the setter notes it
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["step"] == "Generating surface masks..."
    assert data["progress"] == 70
    assert data["size_km"][0] > 10

    job_markers.end(JOB_ID)
    assert not marker.exists()
    job_markers.end(JOB_ID)  # twice is harmless


def test_a_marker_left_behind_is_reported_once_at_startup(tmp_path, caplog):
    job = _job()
    job_markers.start(job, tmp_path)
    job.current_step = "Generating surface masks..."
    # The process dies here: no end(). A new one starts.
    job_markers._active.clear()

    with caplog.at_level(logging.WARNING, logger="services.job_markers"):
        found = job_markers.collect_interrupted(tmp_path)

    assert list(found) == [JOB_ID]
    assert not any((tmp_path / ".running").iterdir()), "the marker is consumed"
    assert any("cut off by a server restart" in r.message for r in caplog.records)
    lost = job_markers.interrupted_job(JOB_ID)
    assert lost["step"] == "Generating surface masks..."
    msg = job_markers.interrupted_message(lost)
    assert "restarted" in msg and "memory" in msg
    assert "Generating surface masks" in msg and "km" in msg

    assert job_markers.collect_interrupted(tmp_path) == {}  # nothing new


def test_junk_in_the_marker_folder_is_harmless(tmp_path):
    folder = tmp_path / ".running"
    folder.mkdir()
    (folder / f"{JOB_ID}.json").write_text("{broken", encoding="utf-8")
    (folder / "not-a-job.json").write_text("{}", encoding="utf-8")
    found = job_markers.collect_interrupted(tmp_path)
    assert list(found) == [JOB_ID]
    assert "restarted" in job_markers.interrupted_message(found[JOB_ID])
    assert job_markers.collect_interrupted(tmp_path / "missing") == {}


def test_the_output_sweep_leaves_the_marker_folder_alone(tmp_path):
    job_markers.start(_job(), tmp_path)
    result = output_cleanup.sweep_output_dir(tmp_path, 0, lambda _j: False, now=1e12)
    assert result.deleted == []
    assert (tmp_path / ".running" / f"{JOB_ID}.json").exists()


def test_run_generation_removes_its_marker_however_it_ends(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda *_a: None)
    seen: dict = {}

    async def first_step(*_a, **_k):
        seen["during"] = (tmp_path / ".running" / f"{JOB_ID}.json").exists()
        raise RuntimeError("upstream down")

    monkeypatch.setattr(map_generator, "step_detect_countries", first_step)
    job = _job()
    asyncio.run(map_generator.run_generation(job))

    assert seen["during"] is True
    assert job.status == "failed"
    assert not (tmp_path / ".running" / f"{JOB_ID}.json").exists()


# ---------------------------------------------------------------------------
# The status endpoint
# ---------------------------------------------------------------------------

pytest.importorskip("fastapi", reason="fastapi required for the endpoint tests")
from starlette.testclient import TestClient  # noqa: E402


def test_status_answers_410_for_a_job_cut_off_by_a_restart(tmp_path):
    import main

    job_markers.start(_job(), tmp_path)
    job_markers._active.clear()
    job_markers.collect_interrupted(tmp_path)

    client = TestClient(main.app, base_url="https://testserver")
    resp = client.get(f"/status/{JOB_ID}")
    assert resp.status_code == 410
    body = resp.json()
    assert "restarted" in body["detail"] and "memory" in body["detail"]
    assert body["interrupted"]["size_km"][0] > 10

    # A job nobody ever ran is still a plain 404.
    other = "NeverRanNNNNNNNNNNNNN1"
    assert client.get(f"/status/{other}").status_code == 404
