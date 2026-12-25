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
import shutil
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
# #739: a job whose large arrays live in files (services.big_alloc) holds only
# what stays in anonymous memory: arrays under the file threshold, the
# features and their geometries, Python objects. Its file pages are page cache
# the kernel reclaims under the limit, so they are not reserved.
IN_FILES_BYTES_PER_PIXEL = 24
# #851: ...and what the map's buildings and roads hold while the project files
# are written, which no pixel count tells. Measured 2026-12-25 on one map, 10.5
# km of Bergen (5248x5248 px, 25,481 buildings and 18,597 roads as downloaded):
# a peak of 4.09 GB, 2.35 GB over what its pixels reserve, or 53 kB for each
# building and road. One map cannot tell the two apart, so both get the same
# amount, with a third added because nothing larger was run to its end. The
# peak came while the forests were planted, clear of all of those shapes.
IN_FILES_BYTES_PER_BUILDING = 70_000
IN_FILES_BYTES_PER_ROAD = 70_000
# ...but they need the disk: about what the arrays would have taken in
# memory at their peak.
IN_FILES_DISK_BYTES_PER_PIXEL = 250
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


class NotEnoughDisk(MapTooLargeForMemory):
    """A job that keeps its rasters in files would fill the disk."""


def estimate_peak_bytes(width_px: int, height_px: int, in_files: bool = False) -> int:
    """Estimated peak memory of one job on a terrain of this many pixels."""
    per_px = IN_FILES_BYTES_PER_PIXEL if in_files else BYTES_PER_PIXEL
    return BASE_BYTES + per_px * int(width_px) * int(height_px)


def estimate_with_features(width_px: int, height_px: int, buildings: int, roads: int) -> int:
    """Estimated peak memory of a job that keeps its arrays in files, once its
    features are known (#851)."""
    return (estimate_peak_bytes(width_px, height_px, in_files=True)
            + IN_FILES_BYTES_PER_BUILDING * int(buildings)
            + IN_FILES_BYTES_PER_ROAD * int(roads))


def estimate_disk_bytes(width_px: int, height_px: int) -> int:
    """Disk a job that keeps its rasters in files needs at its peak (#739)."""
    return IN_FILES_DISK_BYTES_PER_PIXEL * int(width_px) * int(height_px)


def check_disk(width_px: int, height_px: int, directory) -> int:
    """Raise NotEnoughDisk when the spill directory's disk is too small."""
    need = estimate_disk_bytes(width_px, height_px)
    probe = Path(directory)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return need
    if free < need:
        raise NotEnoughDisk(
            f"This map is too large for this server's free disk space: a "
            f"{width_px}x{height_px} px terrain keeps its rasters in files while "
            f"it is generated and needs about {_gb(need)} free, and the disk under "
            f"{probe} has {_gb(free)}. Draw a smaller area or free disk space "
            f"on the generator's output volume."
        )
    return need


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


class _Hold:
    """One admitted job's reservation."""

    def __init__(self, job, need: int):
        self.job = job
        self.need = need
        self.paused = False         # waiting in raise_for_features


class MemoryBudget:
    """Reservations of estimated peak memory against one limit."""

    def __init__(self, limit_bytes: Optional[int]):
        self.limit = limit_bytes
        self.usable = None if limit_bytes is None else int(limit_bytes * USABLE_FRACTION)
        self._holds: list[_Hold] = []       # in the order they were admitted
        self._changed = asyncio.Condition()

    @property
    def reserved(self) -> int:
        return sum(hold.need for hold in self._holds)

    @property
    def holders(self) -> int:
        return len(self._holds)

    def max_pixels(self, in_files: bool = False) -> Optional[int]:
        if self.usable is None:
            return None
        per_px = IN_FILES_BYTES_PER_PIXEL if in_files else BYTES_PER_PIXEL
        return max(0, (self.usable - BASE_BYTES) // per_px)

    def check_fits(self, width_px: int, height_px: int, in_files: bool = False) -> int:
        """Return the estimate, or raise if this job can never be admitted."""
        need = estimate_peak_bytes(width_px, height_px, in_files)
        if self.usable is not None and need > self.usable:
            side = int(self.max_pixels(in_files) ** 0.5)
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
    async def reserve(self, width_px: int, height_px: int, job=None, poll_s: float = 2.0,
                      in_files: bool = False, spill_dir=None):
        """Hold a reservation for the body; wait while it does not fit yet.

        ``in_files`` (#739): the job keeps its large arrays in files under
        ``spill_dir``; it reserves far less memory, and needs the disk.
        """
        need = self.check_fits(width_px, height_px, in_files)
        if in_files and spill_dir is not None:
            disk = check_disk(width_px, height_px, spill_dir)
            if job is not None:
                job.add_log(
                    f"Memory reserved: about {_gb(need)}; rasters on disk need "
                    f"up to about {_gb(disk)}"
                )
        if self.usable is None:
            yield need
            return
        hold = _Hold(job, need)
        async with self._changed:
            await self._wait_until(
                # Nobody new while an admitted job waits for room: a row of
                # small maps could keep it waiting for ever (#851).
                lambda: (self.reserved + need <= self.usable
                         and not any(h.paused for h in self._holds)), job, need, 0,
                "It starts as soon as there is room.", poll_s)
            self._holds.append(hold)
        try:
            yield need
        finally:
            async with self._changed:
                self._holds.remove(hold)
                self._changed.notify_all()

    async def raise_for_features(self, job, need: int, poll_s: float = 2.0) -> int:
        """Raise ``job``'s reservation to ``need`` now that its features are
        known (#851); returns what it holds after. Never lowered.

        Never more than one job may use: a map that was let in is not turned
        away here, it is only kept from running beside others. It waits while
        the others leave no room. Nobody waits for ever: the job admitted
        first goes on, room or not, once every other one is paused here too,
        and each of those that still run either ends or comes to its own raise.

        What that leaves: the paused jobs keep what they hold already (their
        features and elevation), so the total can go over the usable memory by
        that much while the first one finishes.
        """
        hold = next((h for h in self._holds if h.job is job), None)
        if hold is None or self.usable is None:
            return need
        need = min(need, self.usable)
        async with self._changed:
            if need > hold.need:
                step = getattr(job, "current_step", None)

                def may_go_on() -> bool:
                    if self.reserved - hold.need + need <= self.usable:
                        return True
                    return self._holds[0] is hold and all(
                        h.paused for h in self._holds if h is not hold)

                hold.paused = not may_go_on()
                # The first job may be waiting for this one to pause.
                self._changed.notify_all()
                try:
                    waited = await self._wait_until(
                        may_go_on, job, need, hold.need,
                        "It goes on as soon as there is room.", poll_s)
                    hold.need = need
                finally:
                    hold.paused = False
                    self._changed.notify_all()
                if waited and step:
                    job.current_step = step
        return hold.need

    async def _wait_until(self, fits, job, need: int, own: int, then: str, poll_s: float) -> bool:
        """Wait, holding ``_changed``, until ``fits()``. ``own``: what the job
        holds already. Returns whether it waited; a stopped job leaves by
        ``raise_if_cancelled``."""
        announced = False
        while not fits():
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
                        f"{self.holders - (1 if own else 0)} other map(s) hold "
                        f"{_gb(self.reserved - own)} of {_gb(self.usable)}. {then}",
                        "warning",
                    )
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=poll_s)
            except TimeoutError:
                pass
        if announced and hasattr(job, "end_wait"):
            job.end_wait()
        return announced


_budget: Optional[MemoryBudget] = None


def get_budget() -> MemoryBudget:
    """The process-wide budget, built on first use from the current limit."""
    global _budget
    if _budget is None:
        limit = memory_limit_bytes()
        _budget = MemoryBudget(limit)
        from services import big_alloc
        logger.info(
            "Large maps keep their rasters in files: "
            + ("yes" if big_alloc.available() else "no (native module not built)")
            + ("" if big_alloc.thread_inheritance_on() else
               "; PYTHON_THREAD_INHERIT_CONTEXT is off, worker threads keep theirs in memory")
        )
        if limit is None:
            logger.info("Memory admission: no container limit found, off")
        else:
            logger.info(
                f"Memory admission: limit {_gb(limit)}, jobs may reserve "
                f"{_gb(_budget.usable)} (about {_budget.max_pixels() / 1e6:.0f} M terrain px)"
            )
    return _budget
