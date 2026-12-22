"""Thread pools are sized from the container's CPU limit, not the host's CPUs.

A container limited to 4 CPUs on a 16-thread host reported 16 from
``os.cpu_count()``, so the mask step ran 3 tasks x 8 distance threads on 4
CPUs and the kernel throttled them.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from services.utils import cpu_budget as cb
from services.utils import parallel


@pytest.fixture(autouse=True)
def _fresh_budget(monkeypatch):
    monkeypatch.delenv(cb.ENV_VAR, raising=False)
    cb.reset_cpu_budget()
    yield
    cb.reset_cpu_budget()


def _host(monkeypatch, cpus: int, quota=None):
    monkeypatch.setattr(cb, "_schedulable_cpus", lambda: cpus)
    monkeypatch.setattr(cb, "_cgroup_quota", lambda: quota)


def _cgroup_files(monkeypatch, tmp_path, v2=None, v1=None):
    v2_file = tmp_path / "cpu.max"
    quota_file, period_file = tmp_path / "quota", tmp_path / "period"
    if v2 is not None:
        v2_file.write_text(v2)
    if v1 is not None:
        quota_file.write_text(str(v1[0]))
        period_file.write_text(str(v1[1]))
    monkeypatch.setattr(cb, "_CGROUP_V2", v2_file)
    monkeypatch.setattr(cb, "_CGROUP_V1_QUOTA", quota_file)
    monkeypatch.setattr(cb, "_CGROUP_V1_PERIOD", period_file)


class TestQuotaFiles:
    def test_cgroup_v2_quota(self, monkeypatch, tmp_path):
        _cgroup_files(monkeypatch, tmp_path, v2="400000 100000\n")
        assert cb._cgroup_quota() == 4.0

    def test_cgroup_v2_without_a_limit(self, monkeypatch, tmp_path):
        _cgroup_files(monkeypatch, tmp_path, v2="max 100000\n")
        assert cb._cgroup_quota() is None

    def test_cgroup_v1_quota(self, monkeypatch, tmp_path):
        _cgroup_files(monkeypatch, tmp_path, v1=(250000, 100000))
        assert cb._cgroup_quota() == 2.5

    def test_cgroup_v1_without_a_limit(self, monkeypatch, tmp_path):
        _cgroup_files(monkeypatch, tmp_path, v1=(-1, 100000))
        assert cb._cgroup_quota() is None

    def test_no_cgroup_files_at_all(self, monkeypatch, tmp_path):
        _cgroup_files(monkeypatch, tmp_path)
        assert cb._cgroup_quota() is None

    def test_garbage_is_not_a_quota(self, monkeypatch, tmp_path):
        _cgroup_files(monkeypatch, tmp_path, v2="not a number\n")
        assert cb._cgroup_quota() is None


class TestBudget:
    def test_quota_below_the_host_count_wins(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=4.0)
        assert cb.cpu_budget() == 4

    def test_a_fractional_quota_rounds_up(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=2.5)
        assert cb.cpu_budget() == 3

    def test_a_quota_under_one_cpu_is_one_thread(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=0.5)
        assert cb.cpu_budget() == 1

    def test_no_quota_is_the_schedulable_cpus(self, monkeypatch):
        _host(monkeypatch, cpus=12)
        assert cb.cpu_budget() == 12

    def test_a_quota_above_the_host_count_changes_nothing(self, monkeypatch):
        _host(monkeypatch, cpus=8, quota=16.0)
        assert cb.cpu_budget() == 8

    def test_the_operator_can_ask_for_fewer(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=8.0)
        monkeypatch.setenv(cb.ENV_VAR, "2")
        assert cb.cpu_budget() == 2

    def test_the_operator_cannot_ask_for_more_than_the_limit(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=4.0)
        monkeypatch.setenv(cb.ENV_VAR, "32")
        assert cb.cpu_budget() == 4

    @pytest.mark.parametrize("raw", ["0", "-3", "many", "2.5"])
    def test_a_bad_setting_is_ignored(self, monkeypatch, raw):
        _host(monkeypatch, cpus=16, quota=4.0)
        monkeypatch.setenv(cb.ENV_VAR, raw)
        assert cb.cpu_budget() == 4

    def test_worker_count_caps(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=8.0)
        assert cb.worker_count() == 8
        assert cb.worker_count(cap=4) == 4
        assert cb.worker_count(cap=64) == 8

    def test_the_budget_is_read_once(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=4.0)
        assert cb.cpu_budget() == 4
        _host(monkeypatch, cpus=16, quota=8.0)
        assert cb.cpu_budget() == 4
        cb.reset_cpu_budget()
        assert cb.cpu_budget() == 8


class TestParallelHelpersFollowTheBudget:
    def test_default_workers_is_the_budget(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=4.0)
        assert parallel.default_workers() == 4

    def test_a_task_among_several_gets_a_share(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=8.0)
        with parallel.share_of_cpus(3) as share:
            assert share == 2
            assert parallel.default_workers() == 2
        assert parallel.default_workers() == 8

    def test_a_share_is_never_zero(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=2.0)
        with parallel.share_of_cpus(9):
            assert parallel.default_workers() == 1

    def test_a_share_is_the_working_threads_own(self, monkeypatch):
        """One task's share does not leak into another thread's defaults."""
        _host(monkeypatch, cpus=16, quota=8.0)
        seen = {}
        inside, release = threading.Event(), threading.Event()

        def task():
            with parallel.share_of_cpus(4):
                seen["task"] = parallel.default_workers()
                inside.set()
                release.wait(5)

        thread = threading.Thread(target=task)
        thread.start()
        assert inside.wait(5)
        seen["other"] = parallel.default_workers()
        release.set()
        thread.join()
        assert seen == {"task": 2, "other": 8}

    def test_the_distance_transform_is_given_the_budget(self, monkeypatch):
        edt = pytest.importorskip("edt")
        _host(monkeypatch, cpus=16, quota=4.0)
        asked = []
        real = edt.edt

        def spy(mask, **kwargs):
            asked.append(kwargs.get("parallel"))
            return real(mask, **kwargs)

        monkeypatch.setattr(edt, "edt", spy)
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:40, 20:40] = True
        parallel.parallel_edt(mask)
        with parallel.share_of_cpus(4):
            parallel.parallel_edt(mask)
        assert asked == [4, 1]

    def test_gdal_all_cpus_becomes_the_budget(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=4.0)
        monkeypatch.setenv("GDAL_NUM_THREADS", "ALL_CPUS")
        parallel.configure_gdal_threading()
        import os
        assert os.environ["GDAL_NUM_THREADS"] == "4"

    def test_an_explicit_gdal_thread_count_is_kept(self, monkeypatch):
        _host(monkeypatch, cpus=16, quota=4.0)
        monkeypatch.setenv("GDAL_NUM_THREADS", "2")
        parallel.configure_gdal_threading()
        import os
        assert os.environ["GDAL_NUM_THREADS"] == "2"


class TestMaskPoolSharesTheBudget:
    def test_soft_edge_tasks_share_the_budget(self, monkeypatch, tmp_path):
        """Pool width x distance threads per task stays within the budget."""
        import services.surface_mask_generator as smg

        _host(monkeypatch, cpus=16, quota=8.0)
        in_pool, outside = [], []
        real = smg.parallel_edt

        def spy(mask, workers=None):
            used = parallel.default_workers() if workers is None else workers
            pooled = threading.current_thread().name.startswith("ThreadPoolExecutor")
            (in_pool if pooled else outside).append(used)
            return real(mask, workers=workers)

        monkeypatch.setattr(smg, "parallel_edt", spy)
        size, bbox = 128, (15.0, 59.0, 15.0045, 59.0023)

        def polygon(tags, x0, y0, x1, y1):
            w, s_, e, n = bbox
            lon = lambda f: w + (e - w) * f
            lat = lambda f: s_ + (n - s_) * f
            ring = [[lon(x0), lat(y0)], [lon(x1), lat(y0)], [lon(x1), lat(y1)],
                    [lon(x0), lat(y1)], [lon(x0), lat(y0)]]
            return {"type": "Feature", "properties": tags,
                    "geometry": {"type": "Polygon", "coordinates": [ring]}}

        def fc(features):
            return {"type": "FeatureCollection", "features": features}

        osm = {
            "roads": fc([]), "buildings": fc([]),
            "water": fc([polygon({"natural": "water"}, 0.6, 0.6, 0.8, 0.8)]),
            "forests": fc([polygon({"landuse": "forest"}, 0.1, 0.1, 0.4, 0.4)]),
            "land_use": fc([polygon({"landuse": "farmland"}, 0.1, 0.6, 0.4, 0.9)]),
        }
        elevation = np.full((size, size), 50.0, dtype=np.float64)
        smg.generate_surface_masks(
            elevation=elevation, osm_data=osm, bounds=bbox, cell_size_m=2.0,
            output_dir=tmp_path, country_code="SE",
        )
        assert in_pool, "no soft-edge task ran a distance transform"
        pool = min(smg.SOFT_EDGE_WORKERS, cb.cpu_budget())
        assert pool == 8
        assert set(in_pool) == {cb.cpu_budget() // pool}
        assert all(used == cb.cpu_budget() for used in outside)
