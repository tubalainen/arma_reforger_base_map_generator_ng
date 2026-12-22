"""
Jobs that a server restart cut off (#687).

The job store is in memory, so a job whose server process died (most often
killed for running out of memory on a large map, then restarted by Docker's
``restart: unless-stopped``) is simply gone: the browser's next poll got a
bare 404 and could only guess "was it restarted?".

Every running job therefore keeps a small marker file in
``OUTPUT_DIR/.running/<job_id>.json``: its map size and the step it is on.
The job removes it when it ends, whatever way it ends. A marker still there at
startup belongs to a job the previous process never finished. The app logs it,
keeps what it said in memory, and the status endpoints answer that job ID with
410 and a message that says what happened instead of a bare 404.

The folder is hidden, so the output sweep never takes it for a job's output.
Nothing here ever raises into the pipeline: a marker that cannot be written
only costs the clearer message.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MARKER_DIR_NAME = ".running"
_JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")

# The markers this process wrote: {job_id: marker path}. Only these are
# rewritten on a step change.
_active: dict[str, Path] = {}
# Jobs the previous process left unfinished: {job_id: marker content}.
_interrupted: dict[str, dict] = {}
_lock = threading.RLock()


def _default_output_dir() -> Path:
    from config import OUTPUT_DIR
    return OUTPUT_DIR


def _marker_dir(output_dir: Optional[Path]) -> Path:
    return (output_dir if output_dir is not None else _default_output_dir()) / MARKER_DIR_NAME


def map_size_km(polygon_coords: list) -> Optional[tuple[float, float]]:
    """Rough east-west x north-south size of the drawn area, in km."""
    try:
        lngs = [float(c[0]) for c in polygon_coords]
        lats = [float(c[1]) for c in polygon_coords]
    except (TypeError, ValueError, IndexError):
        return None
    if not lngs:
        return None
    mid_lat = math.radians((max(lats) + min(lats)) / 2)
    return (
        round((max(lngs) - min(lngs)) * 111.32 * math.cos(mid_lat), 1),
        round((max(lats) - min(lats)) * 110.57, 1),
    )


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(path)


def start(job, output_dir: Optional[Path] = None) -> None:
    """Write the marker of a job that starts running."""
    try:
        folder = _marker_dir(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{job.job_id}.json"
        size = map_size_km(job.polygon_coords)
        data = {
            "job_id": job.job_id,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "size_km": list(size) if size else None,
            "step": job.current_step or "",
            "progress": getattr(job, "progress", 0),
        }
        _write(path, data)
        with _lock:
            _active[job.job_id] = path
    except Exception as e:  # noqa: BLE001 - never fail a job for its marker
        logger.debug(f"Could not write the running marker of job {job.job_id[:8]}...: {e}")


def note_step(job_id: str, step: str, progress: int = 0) -> None:
    """Record the step a running job is on, for the message after a restart."""
    with _lock:
        path = _active.get(job_id)
    if path is None:
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["step"] = step
        data["progress"] = progress
        _write(path, data)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"Could not update the running marker of job {job_id[:8]}...: {e}")


def end(job_id: str) -> None:
    """Remove the marker of a job that has ended."""
    with _lock:
        path = _active.pop(job_id, None)
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as e:
        logger.debug(f"Could not remove the running marker of job {job_id[:8]}...: {e}")


def collect_interrupted(output_dir: Optional[Path] = None) -> dict[str, dict]:
    """
    At startup: read and remove the markers the previous process left.

    Returns {job_id: marker content} for each, and keeps them for
    ``interrupted_job``. Never raises.
    """
    found: dict[str, dict] = {}
    try:
        folder = _marker_dir(output_dir)
        if not folder.is_dir():
            return found
        for path in folder.iterdir():
            job_id = path.stem
            if path.suffix == ".tmp" or not _JOB_ID_RE.fullmatch(job_id):
                path.unlink(missing_ok=True)
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    data = {}
            except (OSError, ValueError):
                data = {}
            data["job_id"] = job_id
            found[job_id] = data
            path.unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Could not read the running-job markers: {e}")
    with _lock:
        _interrupted.update(found)
    for job_id, data in found.items():
        size = data.get("size_km")
        size_txt = f"{size[0]} x {size[1]} km" if size else "unknown size"
        logger.warning(
            f"Job {job_id[:8]}... ({size_txt}, started {data.get('started_at', '?')}) "
            f"was cut off by a server restart at: {data.get('step') or '?'} "
            f"({data.get('progress', '?')}%). If the container was killed for "
            f"running out of memory, the map was too large for its memory limit."
        )
    return found


def interrupted_job(job_id: str) -> Optional[dict]:
    """What the marker said, for a job the previous process left unfinished."""
    with _lock:
        return _interrupted.get(job_id)


def interrupted_message(data: dict) -> str:
    """The message the browser shows for a job cut off by a restart."""
    size = data.get("size_km")
    where = data.get("step") or "an unknown step"
    size_txt = f" ({size[0]} × {size[1]} km)" if size else ""
    return (
        f"The server restarted while this map{size_txt} was being generated, "
        f"at: {where}. The usual cause is the server running out of memory on a "
        "large map: try a smaller area, or give the server (Docker container) "
        "more memory."
    )
