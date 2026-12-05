"""
Job output is deleted for every terminal state and across restarts (#282).

Failed jobs never had their cleanup scheduled, the timer is in-memory and died
with every restart, and nothing swept ``OUTPUT_DIR``, a named Docker volume.
These tests build a populated temp output dir (never the real ``output/``),
assert every fixture exists first, then check what the sweep deletes and,
just as much, what it must leave alone. Each surviving fixture passes every
guard but one, so removing any single guard (age, job-ID pattern, live job)
deletes it and turns a test red.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import output_cleanup  # noqa: E402
from services.output_cleanup import sweep_output_dir  # noqa: E402

RETENTION_S = output_cleanup.FILE_RETENTION_MINUTES * 60
OLD = time.time() - 3 * 3600  # older than every age limit in play

# Real job IDs are secrets.token_urlsafe(16): 22 url-safe characters.
FAILED_ID = "FailedJobAAAAAAAAAAA-_"
ZIP_ONLY_ID = "ZipOnlyJobBBBBBBBBBB_-"
YOUNG_ID = "YoungJobCCCCCCCCCCCC12"
LIVE_ID = "RunningJobDDDDDDDDDD34"
STALE_DIR_FRESH_FILE_ID = "LongStepEEEEEEEEEEEE56"
for _id in (FAILED_ID, ZIP_ONLY_ID, YOUNG_ID, LIVE_ID, STALE_DIR_FRESH_FILE_ID):
    assert len(_id) == 22, _id

# Not job output. Old, so only the name keeps them alive.
NON_JOB_SHORT = "verify_logs"            # 11 chars: no job-ID pattern matches
NON_JOB_LOOSE = "verify_logs_2026-12"    # 19 chars: matches validators' {16,64}
HIDDEN = ".overpass_cache"
NON_JOB_ZIP = "map_backup.zip"


def _age(path: Path, mtime: float) -> None:
    """Set mtime on everything under path, children first (adding a child bumps the dir)."""
    if path.is_dir():
        for child in path.rglob("*"):
            os.utime(child, (mtime, mtime))
    os.utime(path, (mtime, mtime))


def _job_dir(root: Path, name: str, mtime: float) -> Path:
    d = root / name
    (d / "sub").mkdir(parents=True)
    (d / "heightmap.asc").write_text("x")
    (d / "sub" / "mask.png").write_bytes(b"x")
    _age(d, mtime)
    return d


def _file(root: Path, name: str, mtime: float) -> Path:
    f = root / name
    f.write_bytes(b"PK")
    _age(f, mtime)
    return f


@pytest.fixture
def output_dir(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "output"
    root.mkdir()
    paths = {
        "failed_dir": _job_dir(root, FAILED_ID, OLD),
        "failed_zip": _file(root, f"map_{FAILED_ID}.zip", OLD),
        "zip_only": _file(root, f"map_{ZIP_ONLY_ID}.zip", OLD),
        # passes pattern + not live; only the age check protects it
        "young_dir": _job_dir(root, YOUNG_ID, time.time()),
        # passes age + pattern; only the live check protects it
        "live_dir": _job_dir(root, LIVE_ID, OLD),
        # passes age + not live; only the pattern protects them
        "non_job_short": _job_dir(root, NON_JOB_SHORT, OLD),
        "non_job_loose": _job_dir(root, NON_JOB_LOOSE, OLD),
        "hidden": _job_dir(root, HIDDEN, OLD),
        "non_job_zip": _file(root, NON_JOB_ZIP, OLD),
    }
    # Folder itself is old, but a long step just wrote deep inside it.
    stale = _job_dir(root, STALE_DIR_FRESH_FILE_ID, OLD)
    fresh = stale / "sub" / "mask.png"
    now = time.time()
    os.utime(fresh, (now, now))
    os.utime(stale, (OLD, OLD))
    paths["stale_dir_fresh_file"] = stale
    paths["root"] = root
    return paths


def _is_live(job_id: str) -> bool:
    return job_id == LIVE_ID


def test_fixtures_exist_before_the_sweep(output_dir):
    for key, path in output_dir.items():
        assert path.exists(), key
    assert output_dir["failed_dir"].stat().st_mtime < time.time() - RETENTION_S
    assert output_dir["young_dir"].stat().st_mtime > time.time() - RETENTION_S


def test_sweep_deletes_expired_job_output(output_dir):
    result = sweep_output_dir(output_dir["root"], RETENTION_S, _is_live)

    assert not output_dir["failed_dir"].exists()
    assert not output_dir["failed_zip"].exists()
    assert not output_dir["zip_only"].exists()
    assert sorted(result.deleted) == sorted([FAILED_ID, ZIP_ONLY_ID])


def test_sweep_keeps_young_job_and_reports_time_left(output_dir):
    result = sweep_output_dir(output_dir["root"], RETENTION_S, _is_live)

    assert output_dir["young_dir"].exists()
    assert YOUNG_ID in result.young
    assert 0 < result.young[YOUNG_ID] <= RETENTION_S


def test_sweep_ages_a_job_by_its_newest_file(output_dir):
    result = sweep_output_dir(output_dir["root"], RETENTION_S, _is_live)

    assert output_dir["stale_dir_fresh_file"].exists()
    assert STALE_DIR_FRESH_FILE_ID in result.young


def test_sweep_never_touches_a_live_job(output_dir):
    result = sweep_output_dir(output_dir["root"], RETENTION_S, _is_live)

    assert output_dir["live_dir"].exists()
    assert (output_dir["live_dir"] / "heightmap.asc").exists()
    assert result.skipped_live == [LIVE_ID]


@pytest.mark.parametrize("key", ["non_job_short", "non_job_loose", "hidden", "non_job_zip"])
def test_sweep_never_touches_non_job_entries(output_dir, key):
    sweep_output_dir(output_dir["root"], RETENTION_S, _is_live)

    assert output_dir[key].exists()


def test_sweep_of_missing_dir_is_a_no_op(tmp_path):
    result = sweep_output_dir(tmp_path / "nope", RETENTION_S, _is_live)
    assert result.deleted == [] and result.young == {}


# ---------------------------------------------------------------------------
# The live predicate used in production
# ---------------------------------------------------------------------------

def test_job_is_live_follows_the_job_store():
    from services import map_generator

    job = map_generator.create_job([[0, 0], [1, 0], [1, 1], [0, 0]], {}, "session-test")
    try:
        assert output_cleanup._job_is_live(job.job_id)  # pending
        job.status = "running"
        assert output_cleanup._job_is_live(job.job_id)
        job.status = "failed"
        assert not output_cleanup._job_is_live(job.job_id)
        job.status = "completed"
        assert not output_cleanup._job_is_live(job.job_id)
        assert not output_cleanup._job_is_live("UnknownJobFFFFFFFFFF78")
    finally:
        with map_generator._jobs_lock:
            map_generator._jobs.pop(job.job_id, None)


# ---------------------------------------------------------------------------
# Startup sweep: delete expired, re-arm the timer for the rest
# ---------------------------------------------------------------------------

def test_startup_sweep_deletes_expired_and_reschedules_young(output_dir, monkeypatch):
    spawned: list[tuple[str, float]] = []
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: spawned.append((j, m)))
    monkeypatch.setattr(output_cleanup, "_job_is_live", _is_live)

    asyncio.run(output_cleanup.startup_sweep(output_dir["root"]))

    assert not output_dir["failed_dir"].exists()
    assert not output_dir["failed_zip"].exists()
    assert output_dir["young_dir"].exists()
    assert output_dir["live_dir"].exists()
    rescheduled = dict(spawned)
    assert set(rescheduled) == {YOUNG_ID, STALE_DIR_FRESH_FILE_ID}
    assert 0 < rescheduled[YOUNG_ID] <= output_cleanup.FILE_RETENTION_MINUTES


def test_startup_sweep_never_raises(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise PermissionError("denied")

    monkeypatch.setattr(output_cleanup, "sweep_output_dir", boom)
    result = asyncio.run(output_cleanup.startup_sweep(tmp_path))
    assert result.deleted == []


def test_lifespan_runs_the_startup_sweep_on_output_dir(monkeypatch, tmp_path):
    """The app's lifespan must sweep OUTPUT_DIR and start the periodic sweep."""
    import main

    swept: list[Path] = []
    periodic: list[Path] = []

    async def fake_startup(d):
        swept.append(d)

    async def fake_periodic(d):
        periodic.append(d)
        await asyncio.sleep(3600)

    monkeypatch.setattr(output_cleanup, "startup_sweep", fake_startup)
    monkeypatch.setattr(output_cleanup, "periodic_sweep", fake_periodic)

    async def run():
        async with main.lifespan(main.app):
            await asyncio.sleep(0)

    asyncio.run(run())
    assert swept == [main.OUTPUT_DIR]
    assert periodic == [main.OUTPUT_DIR]


# ---------------------------------------------------------------------------
# schedule_cleanup
# ---------------------------------------------------------------------------

def test_schedule_cleanup_deletes_job_output(output_dir):
    root = output_dir["root"]
    asyncio.run(output_cleanup.schedule_cleanup(FAILED_ID, 0, output_dir=root))

    assert not output_dir["failed_dir"].exists()
    assert not output_dir["failed_zip"].exists()
    assert output_dir["young_dir"].exists()
    assert FAILED_ID not in output_cleanup.scheduled_cleanups


# ---------------------------------------------------------------------------
# run_generation schedules the cleanup for failed and cancelled jobs
# ---------------------------------------------------------------------------

@pytest.fixture
def failing_pipeline(tmp_path, monkeypatch):
    import config
    from services import map_generator

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    spawned: list[tuple[str, float]] = []
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: spawned.append((j, m)))

    def make_job(exc: BaseException):
        async def raise_it(*_a, **_k):
            raise exc

        monkeypatch.setattr(map_generator, "step_detect_countries", raise_it)
        return map_generator.MapGenerationJob(
            "FailingJobGGGGGGGGGG90", [[0, 0], [1, 0], [1, 1], [0, 0]], {}, "session-test",
        )

    return make_job, spawned, tmp_path


def test_failed_job_schedules_cleanup(failing_pipeline):
    from services.map_generator import run_generation

    make_job, spawned, out = failing_pipeline
    job = make_job(RuntimeError("upstream down"))

    asyncio.run(run_generation(job))

    assert (out / job.job_id).is_dir()  # partial output exists...
    assert job.status == "failed"
    assert spawned == [(job.job_id, output_cleanup.FILE_RETENTION_MINUTES)]  # ...and will go


def test_cancelled_job_is_failed_and_schedules_cleanup(failing_pipeline):
    from services.map_generator import run_generation

    make_job, spawned, _ = failing_pipeline
    job = make_job(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_generation(job))

    assert job.status == "failed"
    assert spawned == [(job.job_id, output_cleanup.FILE_RETENTION_MINUTES)]
