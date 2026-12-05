"""
Deletion of job output: per-job retention timers and sweeps of OUTPUT_DIR.

Every job writes ``OUTPUT_DIR/<job_id>/`` and, on success,
``OUTPUT_DIR/map_<job_id>.zip``. Both are meant to live for
``FILE_RETENTION_MINUTES`` after the job ends (#282). Three things used to
leak them for ever, and ``output/`` is a named Docker volume, so they piled up
across restarts and image updates:

1. a failed job never had its cleanup scheduled (only the success path did);
2. the cleanup is an in-memory ``asyncio.sleep``, lost on a restart;
3. nothing swept ``OUTPUT_DIR``.

``run_generation`` now schedules the cleanup for every terminal state, the
app sweeps ``OUTPUT_DIR`` at startup (deleting what is past retention and
re-arming the timer for the rest), and a periodic sweep reclaims anything
older than ``ORPHAN_MAX_AGE_MINUTES`` whose timer was lost.

Safety rules of the sweep:

* Only names that are exactly a job ID touch the disk: a directory named
  ``<22 url-safe chars>`` or a file ``map_<22 url-safe chars>.zip``. Real IDs
  are ``secrets.token_urlsafe(16)``, always 22 characters. ``JOB_ID_PATTERN``
  in validators (16-64) is deliberately *not* reused: it would also match an
  unrelated folder such as ``verify_logs_2026-12``. Hidden folders like
  ``.overpass_cache`` never match.
* A job that is pending or running in this process is never touched, however
  old. A job hung on an upstream therefore keeps its output until the next
  restart, where the startup sweep reclaims it (the job store is in memory).
* Age is per job: the newest mtime anywhere in its folder or zip, so a long
  step that writes deep inside the folder keeps the whole job young.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Minutes a job's output is kept after the job ends.
FILE_RETENTION_MINUTES = 10

# The periodic sweep only deletes what is older than this. It is a safety net
# for a cleanup timer that was lost, not the normal path, so it is generous.
ORPHAN_MAX_AGE_MINUTES = 120

# How often the periodic sweep runs.
SWEEP_INTERVAL_MINUTES = 15

# secrets.token_urlsafe(JOB_ID_BYTES=16) is always 22 characters.
_JOB_ID = r"[A-Za-z0-9_-]{22}"
JOB_DIR_RE = re.compile(_JOB_ID)
JOB_ZIP_RE = re.compile(rf"map_({_JOB_ID})\.zip")

# Track scheduled cleanups: {job_id: cleanup_time} - thread-safe access required
scheduled_cleanups: dict[str, datetime] = {}
_cleanups_lock = threading.RLock()

# Strong references to the cleanup tasks: the event loop only keeps weak ones,
# so a fire-and-forget task can be garbage-collected before it runs.
_cleanup_tasks: set[asyncio.Task] = set()


def _default_output_dir() -> Path:
    from config import OUTPUT_DIR
    return OUTPUT_DIR


def _job_is_live(job_id: str) -> bool:
    """True while the job is pending or running, or being downloaded."""
    from services.map_generator import get_job, is_download_active

    if is_download_active(job_id):
        return True
    job = get_job(job_id)
    return job is not None and job.status in ("pending", "running")


async def schedule_cleanup(
    job_id: str,
    delay_minutes: float = FILE_RETENTION_MINUTES,
    output_dir: Optional[Path] = None,
):
    """
    Delete a job's output after a delay.

    Args:
        job_id: Job identifier
        delay_minutes: Delay in minutes before cleanup (default: 10)
        output_dir: Where the job's output lives (default: OUTPUT_DIR)
    """
    cleanup_time = datetime.now() + timedelta(minutes=delay_minutes)

    with _cleanups_lock:
        scheduled_cleanups[job_id] = cleanup_time

    logger.info(f"Scheduled cleanup for job {job_id[:8]}... at {cleanup_time}")

    await asyncio.sleep(max(0.0, delay_minutes) * 60)

    try:
        from services.export_service import cleanup_job
        from services.map_generator import is_download_active

        if output_dir is None:
            output_dir = _default_output_dir()

        if is_download_active(job_id):
            logger.info(f"Skipping cleanup for job {job_id[:8]}... (download in progress)")
            await asyncio.sleep(300)  # 5 minutes

        job_dir = output_dir / job_id
        zip_path = output_dir / f"map_{job_id}.zip"

        if job_dir.exists() or zip_path.exists():
            await asyncio.to_thread(cleanup_job, job_id, output_dir)
            logger.info(f"Auto-cleanup completed for job {job_id[:8]}...")
        else:
            logger.debug(f"Job {job_id[:8]}... already cleaned up")
    except Exception as e:
        logger.error(f"Auto-cleanup failed for job {job_id[:8]}...: {e}")
    finally:
        with _cleanups_lock:
            if scheduled_cleanups.get(job_id) == cleanup_time:
                scheduled_cleanups.pop(job_id, None)


def spawn_cleanup(job_id: str, delay_minutes: float = FILE_RETENTION_MINUTES) -> asyncio.Task:
    """Start ``schedule_cleanup`` as a task that cannot be garbage-collected."""
    task = asyncio.create_task(schedule_cleanup(job_id, delay_minutes))
    _cleanup_tasks.add(task)
    task.add_done_callback(_cleanup_tasks.discard)
    return task


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

@dataclass
class SweepResult:
    deleted: list[str] = field(default_factory=list)
    # job_id -> seconds left before it reaches the age limit
    young: dict[str, float] = field(default_factory=dict)
    skipped_live: list[str] = field(default_factory=list)


def _newest_mtime(path: Path) -> float:
    """Newest mtime of a file, or of a directory and everything in it."""
    newest = path.stat().st_mtime
    if path.is_dir():
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                try:
                    newest = max(newest, os.stat(os.path.join(root, name)).st_mtime)
                except OSError:
                    pass  # removed while we walked
    return newest


def _job_entries(output_dir: Path) -> dict[str, list[Path]]:
    """Group the entries of output_dir that belong to a job, by job ID."""
    jobs: dict[str, list[Path]] = {}
    for entry in output_dir.iterdir():
        name = entry.name
        if entry.is_symlink():
            continue
        if entry.is_dir() and JOB_DIR_RE.fullmatch(name):
            jobs.setdefault(name, []).append(entry)
        elif entry.is_file():
            m = JOB_ZIP_RE.fullmatch(name)
            if m:
                jobs.setdefault(m.group(1), []).append(entry)
    return jobs


def sweep_output_dir(
    output_dir: Path,
    max_age_seconds: float,
    is_live: Callable[[str], bool],
    now: Optional[float] = None,
) -> SweepResult:
    """
    Delete the output of every job in ``output_dir`` older than ``max_age_seconds``.

    Blocking: call it through ``asyncio.to_thread`` from async code.

    Args:
        output_dir: The directory to sweep. No default, on purpose.
        max_age_seconds: Jobs whose newest file is older than this are deleted.
        is_live: Returns True for a job that must not be touched (pending,
            running, being downloaded).
        now: Current time as a Unix timestamp (tests).
    """
    from services.export_service import cleanup_job

    result = SweepResult()
    if not output_dir.is_dir():
        return result
    if now is None:
        now = time.time()

    for job_id, entries in _job_entries(output_dir).items():
        try:
            if is_live(job_id):
                result.skipped_live.append(job_id)
                continue
            age = now - max(_newest_mtime(e) for e in entries)
        except OSError as e:
            logger.debug(f"Sweep: could not stat job {job_id[:8]}...: {e}")
            continue
        if age >= max_age_seconds:
            cleanup_job(job_id, output_dir)
            result.deleted.append(job_id)
        else:
            result.young[job_id] = max_age_seconds - age
    return result


async def startup_sweep(output_dir: Optional[Path] = None) -> SweepResult:
    """
    Delete job output past retention and re-arm the timer for the rest.

    Run once at startup: the timers of the previous process died with it.
    Never raises.
    """
    if output_dir is None:
        output_dir = _default_output_dir()
    try:
        result = await asyncio.to_thread(
            sweep_output_dir, output_dir, FILE_RETENTION_MINUTES * 60, _job_is_live,
        )
    except Exception as e:
        logger.error(f"Startup sweep of {output_dir} failed: {e}")
        return SweepResult()

    for job_id, seconds_left in result.young.items():
        spawn_cleanup(job_id, seconds_left / 60)
    logger.info(
        f"Startup sweep: deleted {len(result.deleted)} expired job output(s), "
        f"re-scheduled cleanup for {len(result.young)}"
    )
    return result


async def periodic_sweep(
    output_dir: Optional[Path] = None,
    interval_minutes: float = SWEEP_INTERVAL_MINUTES,
    max_age_minutes: float = ORPHAN_MAX_AGE_MINUTES,
) -> None:
    """Sweep for orphans whose cleanup timer was lost. Runs until cancelled."""
    if output_dir is None:
        output_dir = _default_output_dir()
    while True:
        await asyncio.sleep(interval_minutes * 60)
        try:
            result = await asyncio.to_thread(
                sweep_output_dir, output_dir, max_age_minutes * 60, _job_is_live,
            )
            if result.deleted:
                logger.info(f"Periodic sweep: deleted {len(result.deleted)} orphaned job output(s)")
        except Exception as e:
            logger.error(f"Periodic sweep of {output_dir} failed: {e}")
