"""The generation queue (#731): a fixed number of maps at a time, in turn.

Every job takes a place in line when it starts and runs once it is first in
line and a slot is free (``GENERATION_MAX_CONCURRENT_JOBS``, default 1). While
it waits it stays ``pending``; ``position`` says where it stands, and the
status poll shows that to the user. A stop request takes a waiting job out of
line at once, and so does a browser that stopped asking for the job's status
(``QUEUE_ABANDON_SECONDS``): with one job at a time, a closed tab would hold up
everyone behind it.

The queue is guarded by a thread lock and waited on by polling, not by an
asyncio primitive: those bind to the first event loop that uses them, and the
test client runs each request on a loop of its own.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from config.jobs import (
    DEFAULT_MAX_CONCURRENT_JOBS,
    QUEUE_ABANDON_SECONDS,
    QUEUE_POLL_SECONDS,
)

logger = logging.getLogger(__name__)


def max_concurrent_from_env() -> int:
    """GENERATION_MAX_CONCURRENT_JOBS, or the default; 0 means no limit."""
    raw = os.environ.get("GENERATION_MAX_CONCURRENT_JOBS", "").strip()
    if not raw:
        return DEFAULT_MAX_CONCURRENT_JOBS
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            f"Ignoring GENERATION_MAX_CONCURRENT_JOBS={raw!r}: not a whole number"
        )
        return DEFAULT_MAX_CONCURRENT_JOBS
    return max(0, value)


class JobQueue:
    """First come, first served admission of generation jobs."""

    def __init__(self, max_concurrent: int):
        self.max_concurrent = max_concurrent
        self._lock = threading.Lock()
        self._waiting: list = []
        self._running: set[str] = set()

    # -- what the status poll shows ---------------------------------------

    def position(self, job) -> Optional[int]:
        """1 for the next job to start; None if the job is not waiting."""
        with self._lock:
            for i, waiting in enumerate(self._waiting):
                if waiting is job:
                    return i + 1
        return None

    def waiting_count(self) -> int:
        with self._lock:
            return len(self._waiting)

    def running_count(self) -> int:
        with self._lock:
            return len(self._running)

    # -- admission ----------------------------------------------------------

    def _has_free_slot(self) -> bool:
        return self.max_concurrent <= 0 or len(self._running) < self.max_concurrent

    def _try_admit(self, job) -> bool:
        with self._lock:
            if self._waiting and self._waiting[0] is job and self._has_free_slot():
                self._waiting.pop(0)
                self._running.add(job.job_id)
                return True
            return False

    def _leave_line(self, job) -> None:
        with self._lock:
            self._waiting = [w for w in self._waiting if w is not job]

    @asynccontextmanager
    async def slot(
        self,
        job,
        poll_s: Optional[float] = None,
        abandon_s: Optional[float] = None,
    ):
        """Wait for this job's turn, then hold a slot for the body."""
        from services.map_generator import JobCancelled

        poll_s = QUEUE_POLL_SECONDS if poll_s is None else poll_s
        abandon_s = QUEUE_ABANDON_SECONDS if abandon_s is None else abandon_s

        with self._lock:
            self._waiting.append(job)
        waited = False
        try:
            while not self._try_admit(job):
                job.raise_if_cancelled()
                if time.monotonic() - job.last_seen > abandon_s:
                    job.cancel_requested = True
                    job.abandoned = True
                    job.add_log(
                        "Removed from the queue: the page stopped asking for "
                        "this map's status (was the tab closed?).",
                        "warning",
                    )
                    logger.info(f"[{job.job_id[:8]}] Left the queue: abandoned")
                    raise JobCancelled()
                if not waited:
                    waited = True
                    job.begin_wait("queue", "Waiting in queue...")
                    job.add_log(
                        "Another map is being generated. This one is in the queue "
                        "and starts by itself when it is its turn; keep this page open.",
                        "warning",
                    )
                    logger.info(
                        f"[{job.job_id[:8]}] Queued at position {self.position(job)}"
                    )
                await asyncio.sleep(poll_s)
        except BaseException:
            self._leave_line(job)
            raise
        if waited:
            job.end_wait()
            job.add_log("Your turn: generation is starting.", "info")
        try:
            yield
        finally:
            with self._lock:
                self._running.discard(job.job_id)


_queue: Optional[JobQueue] = None
_queue_lock = threading.Lock()


def get_job_queue() -> JobQueue:
    """The process-wide queue, built on first use from the environment."""
    global _queue
    with _queue_lock:
        if _queue is None:
            _queue = JobQueue(max_concurrent_from_env())
            limit = _queue.max_concurrent
            logger.info(
                "Generation queue: "
                + (f"{limit} map(s) at a time" if limit > 0 else "no limit")
            )
        return _queue


def reset_job_queue() -> None:
    """Forget the queue, so the next use reads the environment again (tests)."""
    global _queue
    with _queue_lock:
        _queue = None
