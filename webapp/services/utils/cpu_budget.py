"""How many CPUs this process may actually use.

``os.cpu_count()`` is the host's logical CPUs. Inside a container it ignores
the CPU quota: with ``cpus: '4'`` on a 16-thread host it still says 16, so
every pool sized from it started two to six times more threads than the
container may run, and the kernel throttled them (164 s of throttled time
on one 32 km job, 2026-12-22). Sizing from the quota is the fix.

The budget is the smallest of:

- ``GENERATION_CPU_THREADS``, when set to a positive integer (an operator's
  explicit choice, also the way to use fewer CPUs than the container has);
- the CPUs the scheduler lets this process run on (affinity, cpusets);
- the cgroup CPU quota, rounded up (``cpus: '2.5'`` is three threads).
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

ENV_VAR = "GENERATION_CPU_THREADS"

_CGROUP_V2 = Path("/sys/fs/cgroup/cpu.max")
_CGROUP_V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
_CGROUP_V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")

_cached: Optional[int] = None


def _cgroup_quota() -> Optional[float]:
    """The cgroup CPU quota in CPUs, or None when there is none to read."""
    try:
        quota, period = _CGROUP_V2.read_text().split()[:2]
        if quota == "max":
            return None
        return int(quota) / int(period)
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        quota = int(_CGROUP_V1_QUOTA.read_text())
        period = int(_CGROUP_V1_PERIOD.read_text())
        if quota <= 0 or period <= 0:
            return None
        return quota / period
    except (OSError, ValueError):
        return None


def _schedulable_cpus() -> int:
    count = getattr(os, "process_cpu_count", os.cpu_count)()
    return count or 2


def _from_env() -> Optional[int]:
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("%s=%r is not a whole number; ignored", ENV_VAR, raw)
        return None
    if value < 1:
        logger.warning("%s=%r must be at least 1; ignored", ENV_VAR, raw)
        return None
    return value


def compute_cpu_budget() -> int:
    """Work the budget out from the environment, uncached."""
    budget = _schedulable_cpus()
    quota = _cgroup_quota()
    if quota is not None:
        budget = min(budget, max(1, math.ceil(quota)))
    chosen = _from_env()
    if chosen is not None:
        budget = min(budget, chosen)
    return max(1, budget)


def cpu_budget() -> int:
    """Threads worth running at once in this process (cached; at least 1)."""
    global _cached
    if _cached is None:
        _cached = compute_cpu_budget()
    return _cached


def worker_count(cap: Optional[int] = None) -> int:
    """The budget, optionally capped (network pools cap for the far end's sake)."""
    budget = cpu_budget()
    return max(1, min(budget, cap)) if cap else budget


def reset_cpu_budget() -> None:
    """Forget the cached budget (tests, and a changed ``GENERATION_CPU_THREADS``)."""
    global _cached
    _cached = None
