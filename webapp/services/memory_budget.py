"""Memory admission for generation jobs (#687).

Every job runs in the one uvicorn process, and its state lives in that
process's memory. When the container goes over its memory limit, the kernel
kills the process: every running job is lost, not only the one that used the
memory, and the browsers polling them see "Job lost".

So before a job allocates its big rasters it reserves an estimate of its peak
memory, which scales with the terrain's pixel count (the surface-mask step
holds dozens of full-size float32 rasters at once). A job that can never fit
under the limit fails at once with a clear message. One that fits but not
beside the jobs already running waits for them to finish.

The limit is the container's cgroup limit (``memory.max``), or
``GENERATION_MEMORY_LIMIT_MB`` when set. ``GENERATION_MEMORY_LIMIT_MB=0`` turns
the admission off. Where no limit can be found (a bare Windows run), there is
no admission either.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Measured 2026-12-20 on a 5376x5376 px terrain (10.7 km at 2 m), Linux under a
# cgroup: the surface-mask step, the heaviest, peaked at ~160 bytes of
# anonymous memory per terrain pixel once its rasters were parked on disk
# (#687; 490 before), and the earlier steps hold ~50 per pixel when it starts.
# Kept well above that sum, so a job is not admitted on an estimate it overruns.
BYTES_PER_PIXEL = 250
# The server's own footprint plus a job's fixed overhead (imports, OSM data,
# GDAL caches) that does not scale with the terrain.
BASE_BYTES = 1024 ** 3
# The share of the limit the jobs may reserve; the rest is the margin for the
# estimate's error and for the process itself.
USABLE_FRACTION = 0.9

_CGROUP_FILES = (
    Path("/sys/fs/cgroup/memory.max"),                    # cgroup v2
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),  # cgroup v1
)
# cgroup v1 reports "no limit" as a huge number near 2**63.
_NO_LIMIT_ABOVE = 1 << 60


class MapTooLargeForMemory(Exception):
    """The job's estimated peak memory exceeds what the server may use."""


def estimate_peak_bytes(width_px: int, height_px: int) -> int:
    """Estimated peak memory of one job on a terrain of this many pixels."""
    return BASE_BYTES + BYTES_PER_PIXEL * int(width_px) * int(height_px)


def _read_cgroup_limit(files=_CGROUP_FILES) -> Optional[int]:
    for path in files:
        try:
            raw = path.read_text().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            value = int(raw)
        except ValueError:
            continue
        return None if value >= _NO_LIMIT_ABOVE else value
    return None


def memory_limit_bytes(files=_CGROUP_FILES) -> Optional[int]:
    """The memory the generator may use, or None for no admission."""
    override = os.environ.get("GENERATION_MEMORY_LIMIT_MB", "").strip()
    if override:
        try:
            mb = float(override)
        except ValueError:
            logger.warning(f"Ignoring GENERATION_MEMORY_LIMIT_MB={override!r}: not a number")
        else:
            return None if mb <= 0 else int(mb * 1024 * 1024)
    return _read_cgroup_limit(files)


def _gb(n: int) -> str:
    return f"{n / 1024 ** 3:.1f} GB"


class MemoryBudget:
    """Reservations of estimated peak memory against one limit."""

    def __init__(self, limit_bytes: Optional[int]):
        self.limit = limit_bytes
        self.usable = None if limit_bytes is None else int(limit_bytes * USABLE_FRACTION)
        self.reserved = 0
        self.holders = 0
        self._changed = asyncio.Condition()

    def max_pixels(self) -> Optional[int]:
        if self.usable is None:
            return None
        return max(0, (self.usable - BASE_BYTES) // BYTES_PER_PIXEL)

    def check_fits(self, width_px: int, height_px: int) -> int:
        """Return the estimate, or raise if this job can never be admitted."""
        need = estimate_peak_bytes(width_px, height_px)
        if self.usable is not None and need > self.usable:
            side = int(self.max_pixels() ** 0.5)
            raise MapTooLargeForMemory(
                f"This map is too large for this server's memory: a "
                f"{width_px}x{height_px} px terrain needs about {_gb(need)}, and the "
                f"server may use {_gb(self.usable)} of its {_gb(self.limit)} limit. "
                f"Draw a smaller area (up to about {side}x{side} px, "
                f"{side * 2 / 1000:.1f} km at 2 m), or raise the generator "
                f"container's memory limit (docker-compose.yml, "
                f"deploy.resources.limits.memory)."
            )
        return need

    @asynccontextmanager
    async def reserve(self, width_px: int, height_px: int, job=None, poll_s: float = 2.0):
        """Hold a reservation for the body; wait while it does not fit yet."""
        need = self.check_fits(width_px, height_px)
        if self.usable is None:
            yield need
            return
        announced = False
        async with self._changed:
            while self.reserved + need > self.usable:
                if job is not None:
                    job.raise_if_cancelled()
                    if not announced:
                        announced = True
                        text = "Waiting for memory: other maps are being generated..."
                        # #731: one wait state with the queue's, left out of
                        # the step timings and of the job's timeout.
                        if hasattr(job, "begin_wait"):
                            job.begin_wait("memory", text)
                        else:
                            job.current_step = text
                        job.add_log(
                            f"Waiting for memory: this map needs about {_gb(need)} and "
                            f"{self.holders} other map(s) hold {_gb(self.reserved)} of "
                            f"{_gb(self.usable)}. It starts as soon as there is room.",
                            "warning",
                        )
                try:
                    await asyncio.wait_for(self._changed.wait(), timeout=poll_s)
                except TimeoutError:
                    pass
            self.reserved += need
            self.holders += 1
        if announced and hasattr(job, "end_wait"):
            job.end_wait()
        try:
            yield need
        finally:
            async with self._changed:
                self.reserved -= need
                self.holders -= 1
                self._changed.notify_all()


_budget: Optional[MemoryBudget] = None


def get_budget() -> MemoryBudget:
    """The process-wide budget, built on first use from the current limit."""
    global _budget
    if _budget is None:
        limit = memory_limit_bytes()
        _budget = MemoryBudget(limit)
        if limit is None:
            logger.info("Memory admission: no container limit found, off")
        else:
            logger.info(
                f"Memory admission: limit {_gb(limit)}, jobs may reserve "
                f"{_gb(_budget.usable)} (about {_budget.max_pixels() / 1e6:.0f} M terrain px)"
            )
    return _budget
