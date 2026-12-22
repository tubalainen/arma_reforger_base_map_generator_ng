"""The export works the built ground and the water-bed mask out once.

Some twenty layers ask for the built ground; each answer used to encode the
whole elevation raster again. On a large map that was several whole-map
rasters written and thrown away per layer.
"""

from __future__ import annotations

import numpy as np

from tests.test_forest_planter import _Transformer, _collection, _metadata, _plane


def _gen(elevation, **extra):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    return EnfusionProjectGenerator(
        map_name="CacheMap", metadata=_metadata("257x129"), road_data={"roads": []},
        transformer=_Transformer(), elevation_array=elevation,
        forest_features=_collection(), water_features=_collection(),
        building_data={"buildings": []}, **extra,
    )


def _counting_encoder(monkeypatch):
    import services.heightmap_generator as hg

    calls = []
    real = hg.generate_heightmap_from_array

    def spy(grid, *args, **kwargs):
        calls.append(grid.shape)
        return real(grid, *args, **kwargs)

    monkeypatch.setattr(hg, "generate_heightmap_from_array", spy)
    return calls


class TestBuiltGround:
    def test_the_raster_is_encoded_once(self, monkeypatch):
        calls = _counting_encoder(monkeypatch)
        gen = _gen(_plane(129, 257))
        first, reason = gen._built_ground()
        assert first is not None and reason is None
        for _ in range(5):
            again, _ = gen._built_ground()
            assert again is first
        assert gen._terrain_heights() is first
        assert len(calls) == 1

    def test_the_cached_answer_is_the_uncached_one(self, monkeypatch):
        gen = _gen(_plane(129, 257))
        cached = gen._built_ground()[0]
        fresh = gen._encode_built_ground()[0]
        x = np.linspace(0.0, cached.width_m, 300)
        z = np.linspace(0.0, cached.depth_m, 300)
        np.testing.assert_array_equal(cached.at(x, z), fresh.at(x, z))

    def test_another_raster_is_another_ground(self, monkeypatch):
        calls = _counting_encoder(monkeypatch)
        gen = _gen(_plane(129, 257))
        low = gen._built_ground()[0]
        gen.elevation_array = _plane(129, 257) + 25.0
        high = gen._built_ground()[0]
        assert high is not low and len(calls) == 2
        assert float(high.at(10.0, 10.0)) - float(low.at(10.0, 10.0)) > 20.0

    def test_a_refusal_is_remembered_with_its_reason(self):
        gen = _gen(None)
        assert gen._built_ground() == (None, "no_elevation")
        assert gen._built_ground() == (None, "no_elevation")
        gen = _gen(_plane(64, 64))
        assert gen._built_ground() == (None, "elevation_shape")
        assert gen._terrain_heights() is None
        assert gen.trees_not_planted_reason == "elevation_shape"


class TestWaterBeds:
    def test_the_mask_is_built_once_and_the_flag_is_kept(self):
        beds = np.zeros((129, 257), dtype=bool)
        beds[40:60, 100:140] = True
        gen = _gen(_plane(129, 257), water_bed_mask=beds)
        first = gen._water_beds()
        assert first is not None and gen.water_bed_used is True
        gen.water_bed_used = False
        assert gen._water_beds() is first
        assert gen.water_bed_used is True

    def test_ditches_join_the_beds(self):
        beds = np.zeros((129, 257), dtype=bool)
        ditches = np.zeros((129, 257), dtype=bool)
        beds[10, 10] = True
        ditches[100, 200] = True
        gen = _gen(_plane(129, 257), water_bed_mask=beds, ditch_mask=ditches)
        mask = gen._water_beds()
        assert mask._grid[10, 10] and mask._grid[100, 200] and mask._grid.sum() == 2

    def test_no_mask_stays_none(self):
        gen = _gen(_plane(129, 257))
        assert gen._water_beds() is None and gen._water_beds() is None
        assert gen.water_bed_used is False

    def test_another_mask_is_read_again(self):
        beds = np.zeros((129, 257), dtype=bool)
        beds[5, 5] = True
        gen = _gen(_plane(129, 257), water_bed_mask=beds)
        first = gen._water_beds()
        other = np.zeros((129, 257), dtype=bool)
        other[80, 80] = True
        gen.water_bed_mask = other
        second = gen._water_beds()
        assert second is not first and second._grid[80, 80] and not second._grid[5, 5]
