"""Large maps keep their rasters in files, not in memory (#739).

A 32x32 km map is a 16385x16385 px terrain: one float32 raster is 1 GB, and
the pipeline holds dozens of them. In anonymous memory that is well past a
16 GB container limit, and the kernel kills the server and every job on it.

``native/_bigalloc.c`` is a NumPy memory handler that puts every array of at
least ``THRESHOLD_BYTES`` in an unnamed, preallocated file under
``OUTPUT_DIR/.bigalloc``, mapped shared. Its pages are page cache: under the
limit the kernel writes them back and drops them instead of killing the
process. NumPy keeps the handler in a context variable, so it acts only in a
job that turned it on, and in the threads that job starts (asyncio.to_thread
copies the context; the image sets PYTHON_THREAD_INHERIT_CONTEXT=1 for the
rest). A small job, or a large one where the module is missing (a Windows dev
host), runs in memory as before.

``SPILL_TO_DISK``: ``auto`` (default) turns it on from ``MIN_PIXELS``, ``1``
on every map, ``0`` never.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:  # Built in the image's builder stage (Dockerfile); absent elsewhere.
    import _bigalloc  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - depends on the platform
    _bigalloc = None

# Arrays from this size go to a file: a full-size raster of a map past
# MIN_PIXELS is several times larger, a row strip or a feature's samples are
# not.
THRESHOLD_BYTES = 16 * 1024 * 1024
# From here a job's rasters go to files: about 8 km at 2 m, where the in-memory
# peak passes 4 GB.
MIN_PIXELS = 4096 * 4096
SPILL_DIRNAME = ".bigalloc"
# The handler's name in native/_bigalloc.c, as NumPy reports it for an array.
HANDLER_NAME = "bigalloc_file_backed"

_lock = threading.Lock()
_users = 0
_directory: Optional[Path] = None


def available() -> bool:
    """Whether this process can put arrays in files at all."""
    return _bigalloc is not None


def _mode() -> str:
    raw = os.environ.get("SPILL_TO_DISK", "auto").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw in ("1", "on", "true", "yes"):
        return "on"
    return "auto"


def wanted(pixels: int) -> bool:
    """Whether a map of this many terrain pixels keeps its rasters in files."""
    if not available():
        return False
    mode = _mode()
    if mode == "off":
        return False
    return mode == "on" or int(pixels) >= MIN_PIXELS


def thread_inheritance_on() -> bool:
    """Threads a job starts inherit its context (and so the handler)."""
    return bool(getattr(sys.flags, "thread_inherit_context", 0))


def in_a_file(array) -> bool:
    """Whether ``array``'s own buffer is one of the handler's files: an
    array of at least ``THRESHOLD_BYTES`` made while a job keeps its rasters
    in files. False for a view, a small array, and everywhere without the
    module."""
    if _bigalloc is None:
        return False
    try:
        from numpy._core.multiarray import get_handler_name
    except ImportError:  # pragma: no cover - a NumPy without the handler API
        return False
    return (
        getattr(array, "nbytes", 0) >= THRESHOLD_BYTES
        and get_handler_name(array) == HANDLER_NAME
    )


def warm(*arrays) -> int:
    """Read these arrays' files back in, front to back, before a step that
    reads them at scattered places. Returns how many were read.

    A raster in a file is dropped from memory when a later step fills the
    job's limit with its own (the mask step does). A step that then samples
    it at scattered points (a height per road vertex, per tree) pages it back
    in four kilobytes at a time, wherever the point falls: on a spinning disk
    that is a seek per point, and the road step of a 16 km map stood at 6 %
    of one core for minutes. One page out of each, in order, is a sequential
    read the kernel's read-ahead keeps up with: seconds for a gigabyte, and
    next to nothing when the pages are still there.
    """
    done = 0
    for array in arrays:
        if not in_a_file(array):
            continue
        try:
            # One byte of every 4 KiB page of its own buffer, in order.
            array.view(np.uint8).reshape(-1)[::4096].max()
            done += 1
        except Exception as exc:  # noqa: BLE001 - a courtesy, never a failure
            logger.debug("warm: %s", exc)
    return done


def spill_directory(output_root: Path) -> Path:
    return Path(output_root) / SPILL_DIRNAME


def _acquire(output_root: Path) -> None:
    global _users, _directory
    with _lock:
        if _users == 0:
            directory = spill_directory(output_root)
            # Files of a process that died are unnamed and already gone;
            # this only clears what a non-O_TMPFILE fallback left behind.
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True, exist_ok=True)
            _bigalloc.configure(str(directory), THRESHOLD_BYTES)
            _directory = directory
        _users += 1


def _release() -> None:
    global _users, _directory
    with _lock:
        _users -= 1
        if _users == 0:
            _bigalloc.configure(None)
            if _directory is not None:
                shutil.rmtree(_directory, ignore_errors=True)
            _directory = None


def stats() -> Optional[dict]:
    """The handler's counters (live/peak bytes in files), or None without it."""
    return None if _bigalloc is None else _bigalloc.stats()


def reset_peak() -> None:
    if _bigalloc is not None:
        _bigalloc.reset_peak()


@contextmanager
def arrays_in_files(output_root: Path, pixels: int, job=None):
    """
    Within the body, large arrays made in this context go to files, when the
    map is large enough and the module is there. Yields whether it is on.
    """
    if not wanted(pixels):
        yield False
        return
    _acquire(output_root)
    previous = _bigalloc.install()
    try:
        if job is not None:
            note = "" if thread_inheritance_on() else (
                " (threads started by the steps keep theirs in memory: "
                "PYTHON_THREAD_INHERIT_CONTEXT is not set)"
            )
            job.add_log(
                "Large map: rasters are kept in files on disk rather than in "
                f"memory, so the server stays within its memory limit{note}",
                "info",
            )
        yield True
    finally:
        try:
            _bigalloc.restore(previous)
        finally:
            _release()
