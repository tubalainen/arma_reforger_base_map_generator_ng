"""
Stop inside the long steps (#653, follow-up to #645).

A stop used to be looked at only at step boundaries, so it took as long as the
step in progress. Now it is also looked at:

- on every move of the progress bar, which the long steps make between their
  own phases, also from inside a worker thread;
- every STOP_POLL_SECONDS while a download waits on the network
  (``until_stopped``);
- before every file packed into the ZIP.

And a stop raised inside one branch of the Swedish feature download is not
mistaken for a failed source.
"""

from __future__ import annotations

import asyncio
import sys
import time
import zipfile
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from services import map_generator, output_cleanup  # noqa: E402
from services.map_generator import JobCancelled, MapGenerationJob  # noqa: E402

JOB_ID = "StopJob653SSSSSSSSSS12"
POLYGON = [[0, 0], [1, 0], [1, 1], [0, 0]]
COUNTRY_INFO = {
    "primary_country": "SE",
    "countries": ["SE"],
    "crs": "EPSG:3006",
    "bbox": (0.0, 0.0, 1.0, 1.0),
}


def _job(status: str = "running") -> MapGenerationJob:
    job = MapGenerationJob(JOB_ID, POLYGON, {}, "session-test")
    job.status = status
    return job


# ---------------------------------------------------------------------------
# The progress bar is a checkpoint
# ---------------------------------------------------------------------------


def test_progress_move_raises_after_a_stop():
    job = _job()
    job.progress = 40  # no stop: just moves
    assert job.progress == 40
    assert map_generator.request_cancel(job) is True
    with pytest.raises(JobCancelled):
        job.progress = 45
    assert job.progress == 40, "the bar does not move past a stop"


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled"])
def test_progress_move_on_an_ended_job_never_raises(state):
    job = _job()
    job.cancel_requested = True
    job.status = state
    job.progress = 100
    assert job.progress == 100


def test_new_job_starts_at_zero():
    job = MapGenerationJob(JOB_ID, POLYGON, {}, "session-test")
    assert job.progress == 0
    assert job.to_dict()["progress"] == 0


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path)
    spawned: list = []
    monkeypatch.setattr(output_cleanup, "spawn_cleanup", lambda j, m: spawned.append((j, m)))
    second_step_calls: list[int] = []

    def second_step(*_a, **_k):
        second_step_calls.append(1)
        raise RuntimeError("the pipeline went on after the stop")

    from services.utils import geo

    monkeypatch.setattr(geo, "estimate_bbox_dimensions_m", second_step)

    def make_job(first_step):
        monkeypatch.setattr(map_generator, "step_detect_countries", first_step)
        return MapGenerationJob(JOB_ID, POLYGON, {}, "session-test")

    return make_job, spawned, second_step_calls, tmp_path


def _assert_cancelled(job, second_step_calls, out):
    assert job.status == "cancelled"
    assert job.errors == []
    assert job.current_step == "Generation stopped"
    assert second_step_calls == []
    assert not any(e["level"] == "error" for e in job.logs)
    assert not (out / JOB_ID).exists(), "partial files were left behind"


def test_stop_inside_a_worker_thread_ends_at_its_next_progress_move(pipeline):
    """The step in a worker thread stops at its next phase, not at its end."""
    make_job, _spawned, second_step_calls, out = pipeline
    phases_done: list[str] = []

    def long_step_in_a_thread():
        job.progress = 42
        phases_done.append("resample")
        (out / JOB_ID / "heightmap_partial.png").write_bytes(b"partial")
        map_generator.request_cancel(job)  # the owner presses Stop meanwhile
        job.progress = 50  # the next phase: the stop lands here
        phases_done.append("road bed")  # never reached

    async def first_step(*_a, **_k):
        await asyncio.to_thread(long_step_in_a_thread)
        return COUNTRY_INFO

    job = make_job(first_step)
    asyncio.run(map_generator.run_generation(job))

    assert phases_done == ["resample"]
    _assert_cancelled(job, second_step_calls, out)


# ---------------------------------------------------------------------------
# Downloads: until_stopped
# ---------------------------------------------------------------------------


def test_until_stopped_cuts_a_download_short(monkeypatch):
    monkeypatch.setattr(map_generator, "STOP_POLL_SECONDS", 0.05)
    job = _job()
    seen: dict = {}

    async def slow_download():
        try:
            await asyncio.sleep(30)  # a request in flight
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise
        return "never"

    async def run():
        async def press_stop():
            await asyncio.sleep(0.1)
            map_generator.request_cancel(job)

        stopper = asyncio.create_task(press_stop())
        start = time.perf_counter()
        with pytest.raises(JobCancelled):
            await map_generator.until_stopped(job, slow_download())
        seen["seconds"] = time.perf_counter() - start
        await stopper

    asyncio.run(run())
    assert seen["cancelled"] is True, "the download itself was not cancelled"
    assert seen["seconds"] < 2.0


def test_until_stopped_passes_the_result_and_errors_through():
    job = _job()

    async def ok():
        await asyncio.sleep(0)
        return {"data": b"dem"}

    async def broken():
        raise ValueError("upstream 500")

    assert asyncio.run(map_generator.until_stopped(job, ok())) == {"data": b"dem"}
    with pytest.raises(ValueError, match="upstream 500"):
        asyncio.run(map_generator.until_stopped(job, broken()))


def test_until_stopped_takes_the_download_along_on_a_timeout():
    """The job timeout cancels the pipeline: the download must not live on."""
    job = _job()
    seen: dict = {}

    async def slow_download():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    async def run():
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await map_generator.until_stopped(job, slow_download())
        await asyncio.sleep(0)  # let the inner task see its cancellation

    asyncio.run(run())
    assert seen.get("cancelled") is True


def test_stop_during_the_elevation_download_ends_cancelled(pipeline, monkeypatch):
    """End to end through run_generation: a hung elevation request is cut short."""
    monkeypatch.setattr(map_generator, "STOP_POLL_SECONDS", 0.05)
    make_job, _spawned, _calls, out = pipeline
    import services.utils.geo as geo

    # Let the pipeline reach the elevation download this time.
    monkeypatch.setattr(geo, "estimate_bbox_dimensions_m", lambda _b: (1000.0, 1000.0))
    monkeypatch.setattr(map_generator, "derive_terrain_grid_projected", lambda _t, _c: (512, 512))

    class _Transformer:
        terrain_bounds_projected = (0.0, 0.0, 1024.0, 1024.0)
        projected_width = projected_depth = 1024.0

        def __init__(self, **_k):
            pass

        def set_terrain_size(self, _s):
            pass

        def wgs84_envelope_of_terrain(self, pad_m=0.0):
            return (0.0, 0.0, 1.0, 1.0)

    import services.coordinate_transformer as ct

    monkeypatch.setattr(ct, "CoordinateTransformer", _Transformer)

    async def hung_elevation(*_a, **_k):
        map_generator.request_cancel(job)
        await asyncio.sleep(30)

    monkeypatch.setattr(map_generator, "step_fetch_elevation", hung_elevation)

    async def first_step(*_a, **_k):
        return {**COUNTRY_INFO,
                "bbox": {"west": 0.0, "south": 0.0, "east": 1.0, "north": 1.0}}

    job = make_job(first_step)
    start = time.perf_counter()
    asyncio.run(map_generator.run_generation(job))
    elapsed = time.perf_counter() - start

    if job.status == "failed":  # a setup step this test does not stub
        pytest.fail(f"pipeline failed before the download: {job.errors}")
    assert job.status == "cancelled"
    assert elapsed < 5.0
    assert not (out / JOB_ID).exists()


# ---------------------------------------------------------------------------
# The Swedish feature download's branches
# ---------------------------------------------------------------------------


def test_stop_in_one_branch_of_the_swedish_download_is_not_a_failed_source(monkeypatch, tmp_path):
    import services.lantmateriet.byggnader_service as bygg
    import services.lantmateriet.hydrografi_service as hydro
    import services.lantmateriet.marktacke_service as markt
    import services.osm_service as osm

    job = _job()
    degraded: list = []
    import services.degraded_run as degraded_run

    monkeypatch.setattr(degraded_run, "mark_category_unavailable",
                        lambda _j, c: degraded.append(c))

    async def probe(*_a, **_k):
        return []

    async def empty(*_a, **_k):
        return None

    async def osm_branch(*_a, **_k):
        map_generator.request_cancel(job)
        job.progress = 30  # its checkpoint: raises JobCancelled in the branch
        return {}

    monkeypatch.setattr(osm, "probe_overpass_mirrors", probe)
    monkeypatch.setattr(osm, "fetch_categories", osm_branch)
    monkeypatch.setattr(hydro, "fetch_lantmateriet_water", empty)
    monkeypatch.setattr(markt, "fetch_lantmateriet_land_cover", empty)
    monkeypatch.setattr(bygg, "fetch_lm_buildings", empty)

    bbox = {"west": 15.0, "south": 59.0, "east": 15.01, "north": 59.01}
    with pytest.raises(JobCancelled):
        asyncio.run(map_generator._fetch_features_sweden(bbox, tmp_path, job))
    assert degraded == [], "the stop was taken for a failed download"


# ---------------------------------------------------------------------------
# The ZIP
# ---------------------------------------------------------------------------


def test_zip_stops_between_files(tmp_path):
    src = tmp_path / "out"
    src.mkdir()
    for i in range(5):
        (src / f"f{i}.txt").write_text("x" * 100)
    job = _job()
    map_generator.request_cancel(job)
    zip_file = tmp_path / "map.zip"
    with pytest.raises(JobCancelled):
        map_generator._write_zip_archive(src, zip_file, "MyMap", JOB_ID, job)


def test_zip_without_a_stop_is_whole(tmp_path):
    src = tmp_path / "out"
    src.mkdir()
    for i in range(3):
        (src / f"f{i}.txt").write_text("x" * 100)
    zip_file = tmp_path / "map.zip"
    map_generator._write_zip_archive(src, zip_file, "MyMap", JOB_ID, _job())
    with zipfile.ZipFile(zip_file) as zf:
        assert len(zf.namelist()) == 3
