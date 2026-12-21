"""Peak memory per pipeline step (#739).

A daemon thread samples the process's anonymous memory (the part the kernel
cannot drop or write back to a file: what an OOM kill counts) a few times a
second. The job reads and resets the peak at every step boundary, so each
entry of ``step_timings`` carries the step's own peak, and the activity log
names the heaviest steps. This is how a large map's memory is found, step by
step, instead of guessed.

Linux reads ``RssAnon`` from ``/proc/self/status``. Elsewhere psutil's RSS is
used when it is installed (private bytes on Windows); with neither, the probe is off and reports None.
"""

from __future__ import annotations

import os
import threading
from typing import Optional

_STATUS = "/proc/self/status"
_SAMPLE_S = 0.25


def _read_linux_anon() -> Optional[int]:
    try:
        with open(_STATUS, "rb") as fh:
            for line in fh:
                if line.startswith(b"RssAnon:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _psutil_reader():
    try:
        import psutil  # noqa: WPS433 - optional
    except ImportError:
        return None
    proc = psutil.Process(os.getpid())

    def read() -> int:
        info = proc.memory_info()
        # Windows: private bytes, the closest to Linux's anonymous memory
        # (a file-backed map's pages are not in it).
        return getattr(info, "private", None) or info.rss

    return read


def _pick_reader():
    if os.path.exists(_STATUS) and _read_linux_anon() is not None:
        return _read_linux_anon
    return _psutil_reader()


class _Probe:
    def __init__(self) -> None:
        self._read = _pick_reader()
        self._lock = threading.Lock()
        self._peaks: dict[str, int] = {}
        self._thread: Optional[threading.Thread] = None

    @property
    def enabled(self) -> bool:
        return self._read is not None

    def _run(self) -> None:
        event = threading.Event()
        while not event.wait(_SAMPLE_S):
            self.sample()

    def _ensure_thread(self) -> None:
        if self._thread is None and self.enabled:
            self._thread = threading.Thread(target=self._run, name="memory-probe", daemon=True)
            self._thread.start()

    def sample(self) -> Optional[int]:
        if not self.enabled:
            return None
        try:
            now = self._read()
        except Exception:  # noqa: BLE001 - a probe never fails a job
            return None
        if now is None:
            return None
        with self._lock:
            for key, value in self._peaks.items():
                if now > value:
                    self._peaks[key] = now
        return now

    def current(self) -> Optional[int]:
        self._ensure_thread()
        return self.sample()

    def take_peak(self, channel: str = "step") -> Optional[int]:
        """The channel's peak since its last call, then start a new one from now."""
        self._ensure_thread()
        now = self.sample()
        if now is None:
            return None
        with self._lock:
            peak = max(self._peaks.get(channel, now), now)
            self._peaks[channel] = now
        return peak


_probe = _Probe()


def current_bytes() -> Optional[int]:
    """The process's anonymous memory now, or None when it cannot be read."""
    return _probe.current()


def take_peak_bytes(channel: str = "step") -> Optional[int]:
    """Process-wide peak since the channel's previous call (all jobs together).

    Each channel keeps its own peak: the step timings read "step", the finer
    trace inside a step reads "trace", and neither resets the other.
    """
    return _probe.take_peak(channel)
