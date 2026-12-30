"""#903: a lake's water is written below the level its shore is shaped to.

The Lake Generator's sheet reaches the ring, a cell and a metre outside the
shoreline, and was hidden there by 0.2 m of ground beside a bed that falls a
metre a cell on a small lake: seen from a distance, where terrain is drawn
from fewer vertices, it came through the bank in straight-edged patches. The
water of a lake, a pond and a flat river area now lies
``LAKE_SURFACE_BELOW_LEVEL_M`` under the level, the bed is carved that much
deeper, and a stream's water comes down to it where the two meet.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.lakes import (  # noqa: E402
    LAKE_MOUTH_BELOW_WATER_M,
    LAKE_MOUTH_SLOPE_M_PER_M,
    LAKE_RIM_LIP_M,
    LAKE_RIM_MOUTH_TOLERANCE_M,
    LAKE_SURFACE_BELOW_LEVEL_M,
    lake_ring_buffer_m,
)
from config.rivers import (  # noqa: E402
    FIELD_STREAM_DEPTH_M,
    RIVER_SURFACE_BELOW_LEVEL_M,
    STREAM_DEPTH_M,
)
from services import heightmap_generator as hg  # noqa: E402
from services.heightmap_generator import (  # noqa: E402
    carve_flowing_water,
    flatten_water_in_heightmap,
)
from services.river_water import meet_standing_water, plan_river_water  # noqa: E402

CELL = 2.0
DROP = LAKE_SURFACE_BELOW_LEVEL_M


def test_the_drop_is_real_and_leaves_water_in_a_streams_mouth():
    """The numbers the change rests on: the water is lowered at all, and a
    stream's channel (cut ``STREAM_DEPTH_M`` under the lake's level where it
    meets it) still holds water under the lowered lake, a field stream's too."""
    assert DROP >= 0.4
    assert STREAM_DEPTH_M - DROP - LAKE_MOUTH_BELOW_WATER_M >= 0.4
    assert FIELD_STREAM_DEPTH_M - DROP - LAKE_MOUTH_BELOW_WATER_M >= 0.25


class TestTheBedGoesDownWithTheWater:
    """``flatten_water_in_heightmap(surface_drop_m=...)``."""

    @staticmethod
    def _scene(radius):
        n = 2 * radius + 41
        yy, xx = np.mgrid[:n, :n]
        lake = np.hypot(yy - n // 2, xx - n // 2) <= radius
        # A shore that rises away from the water, which lies flat at 50 m.
        dist = ndimage.distance_transform_edt(~lake)
        ground = (50.0 + 0.1 * dist).astype(np.float64)
        return ground, lake

    @pytest.mark.parametrize("radius", [8, 60])
    def test_every_water_cell_is_carved_deeper_by_the_drop(self, radius):
        ground, lake = self._scene(radius)
        kwargs = dict(transition_px=3, pixel_size_m=CELL, max_depth_m=15.0, shore_slope_m_per_m=0.5)
        level_a = np.full(ground.shape, np.nan)
        level_b = np.full(ground.shape, np.nan)
        before = flatten_water_in_heightmap(ground, lake, level_out=level_a, **kwargs)
        after = flatten_water_in_heightmap(
            ground, lake, level_out=level_b, surface_drop_m=DROP, **kwargs,
        )
        assert lake.sum() > 150                                   # presence
        assert np.allclose(after[lake], before[lake] - DROP)
        # The shore and the level it is shaped to stay where they were.
        assert np.array_equal(after[~lake], before[~lake])
        assert np.array_equal(level_a[lake], level_b[lake])
        assert np.allclose(level_b[lake], 50.0)

    def test_a_wide_lakes_first_cells_lie_under_the_lowered_water(self):
        """A lake over 60 m across falls centimetres a cell from its shore
        (15 m over its half width): lowering the sheet alone would lay a
        band many cells wide bare, #622 again."""
        ground, lake = self._scene(60)
        level = np.full(ground.shape, np.nan)
        kwargs = dict(transition_px=3, pixel_size_m=CELL, max_depth_m=15.0, shore_slope_m_per_m=0.5)
        sheet_only = flatten_water_in_heightmap(ground, lake, **kwargs)
        after = flatten_water_in_heightmap(
            ground, lake, level_out=level, surface_drop_m=DROP, **kwargs,
        )
        water = level - DROP
        # Guard: without the deeper bed the lowered sheet leaves cells bare.
        assert (sheet_only[lake] > water[lake]).sum() > 100
        assert (after[lake] < water[lake]).all()


class TestThePipelineLowersTheLakeOnly:
    """The heightmap step, with a pond on a hillside and a wetland."""

    SIZE = (512.0, 512.0)
    VERTS = 257
    BBOX = {"south": 59.217, "north": 59.2215, "west": 14.851, "east": 14.860}

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        pytest.importorskip("rasterio")
        from rasterio.io import MemoryFile
        from rasterio.transform import from_origin

        from services.coordinate_transformer import CoordinateTransformer

        tr = CoordinateTransformer(bbox=self.BBOX, crs="EPSG:3006")
        tr.set_terrain_size(self.SIZE)
        margin = 0.004
        west, north = self.BBOX["west"] - margin, self.BBOX["north"] + margin
        east, south = self.BBOX["east"] + margin, self.BBOX["south"] - margin
        step = 0.00005
        w, h = int(round((east - west) / step)), int(round((north - south) / step))
        lon = west + (np.arange(w) + 0.5) * step
        lat = north - (np.arange(h) + 0.5) * step
        arr = (200.0 - (lon[None, :] - west) * 57_000.0 * 0.03
               + (lat[:, None] - south) * 111_000.0 * 0.03).astype(np.float32)
        with MemoryFile() as mem:
            with mem.open(
                driver="GTiff", height=h, width=w, count=1, dtype="float32",
                transform=from_origin(west, north, step, step), crs="EPSG:4326",
            ) as ds:
                ds.write(arr, 1)
            dem = mem.read()

        def _poly(ring, **props):
            return {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [
                    [list(tr.local_to_wgs84(x, z)) for x, z in ring]]},
                "properties": props,
            }

        pond = [(200.0, 200.0), (280.0, 200.0), (280.0, 280.0), (200.0, 280.0), (200.0, 200.0)]
        bog = [(360.0, 360.0), (440.0, 360.0), (440.0, 440.0), (360.0, 440.0), (360.0, 360.0)]
        water = {"type": "FeatureCollection", "features": [
            _poly(pond, water_type="pond", natural="water"),
            _poly(bog, water_type="wetland", natural="wetland"),
        ]}
        out = {}
        for name, drop in (("was", 0.0), ("now", DROP)):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(hg, "LAKE_SURFACE_BELOW_LEVEL_M", drop)
                out[name] = hg.generate_heightmap(
                    dem, water_features=water, target_size=self.VERTS,
                    target_resolution_m=CELL, output_dir=tmp_path_factory.mktemp(name),
                    transformer=tr,
                )
        return out

    @staticmethod
    def _cells(x0, z0, x1, z1, verts=257, size=512.0):
        cols = np.arange(verts) * size / (verts - 1)
        north = (verts - 1 - np.arange(verts)) * size / (verts - 1)
        return ((north[:, None] > z0) & (north[:, None] < z1)
                & (cols[None, :] > x0) & (cols[None, :] < x1))

    def test_the_bed_lies_under_the_written_water(self, runs):
        now = runs["now"]
        level, ground = now["_lake_level"], now["_elevation_array"]
        lake = np.isfinite(level)
        assert lake.sum() > 1000                                  # presence
        dry = lake & (ground >= level - DROP)
        # The final smoothing lifts the odd shore cell where the hillside
        # stands high beside it (the pond's uphill corner here): the outer
        # cell only, and no more of them than there were under the level
        # before.
        inner = ndimage.distance_transform_edt(lake) > 1.0
        assert not (dry & inner).any()
        was = runs["was"]
        above_before = (was["_elevation_array"][lake] >= was["_lake_level"][lake]).sum()
        assert dry.sum() <= max(above_before, 2)
        # Guard: with the sheet lowered over the bed as it was, tens of
        # the lake's cells stand out of the water.
        assert (was["_elevation_array"][lake] >= was["_lake_level"][lake] - DROP).sum() > 20

    def test_the_bank_stands_that_much_higher_over_the_water(self, runs):
        """What hides the sheet between the shoreline and the ring: the
        lip and the drop, over the whole strip the ring's ground is read in."""
        now = runs["now"]
        level, ground = now["_lake_level"], now["_elevation_array"]
        lake = np.isfinite(level)
        dist, (ir, ic) = ndimage.distance_transform_edt(~lake, return_indices=True)
        strip = (~lake) & (dist * CELL <= lake_ring_buffer_m(CELL) + 1e-6)
        assert strip.sum() > 150                                  # presence
        water = level[ir, ic] - DROP
        assert (ground[strip] >= water[strip] + DROP + LAKE_RIM_LIP_M - 1e-3).all()

    def test_the_level_and_the_shore_did_not_move(self, runs):
        was, now = runs["was"], runs["now"]
        shift = now["land_datum_m"] - was["land_datum_m"]
        lake = np.isfinite(now["_lake_level"])
        assert np.array_equal(lake, np.isfinite(was["_lake_level"]))
        assert np.allclose(now["_lake_level"][lake] + shift, was["_lake_level"][lake], atol=1e-3)
        land = ndimage.distance_transform_edt(~lake) * CELL > 2.0 * CELL
        assert np.allclose(
            (now["_elevation_array"] + shift)[land], was["_elevation_array"][land], atol=2e-3,
        )

    def test_a_wetland_is_not_lowered(self, runs):
        was, now = runs["was"], runs["now"]
        shift = now["land_datum_m"] - was["land_datum_m"]
        bog = self._cells(370.0, 370.0, 430.0, 430.0)
        assert bog.sum() > 500                                    # presence
        # Guard: the wetland was levelled at all.
        assert np.ptp(was["_elevation_array"][bog]) < 1.5
        assert np.allclose(
            (now["_elevation_array"] + shift)[bog], was["_elevation_array"][bog], atol=2e-3,
        )
        pond = self._cells(210.0, 210.0, 270.0, 270.0)
        assert np.allclose(
            (now["_elevation_array"] + shift)[pond], was["_elevation_array"][pond] - DROP,
            atol=2e-3,
        )


class TestTheLayerWritesTheLoweredWater:
    def test_a_lake_and_a_flat_river_area_alike(self):
        from tests.test_river_water import AREA, _area_level, _gen

        level = _area_level((1024, 1537, 500, 1001, 7.25))
        for kwargs in ({"river_area_level": level}, {"lake_level": level}):
            features = AREA
            if "lake_level" in kwargs:
                features = {"type": "FeatureCollection", "features": [{
                    **AREA["features"][0],
                    "properties": {"water_type": "lake", "natural": "water"},
                }]}
            out = _gen(features, **kwargs)._generate_water_layer()
            assert out.count("LakeGeneratorEntity") == 1, kwargs
            (y,) = re.findall(r"(?m)^ coords \S+ (\S+) \S+$", out)
            assert float(y) == pytest.approx(7.25 - DROP), kwargs
            # The spline itself stays flat.
            block = out[out.index("SplineShapeEntity"):out.index("LakeGeneratorEntity")]
            ys = [float(v) for v in re.findall(r"Position \S+ (\S+) \S+", block)]
            assert len(ys) >= 4 and all(v == 0.0 for v in ys)


class TestAFlatRiverAreasBedGoesDownToo:
    def test_flat_is_deeper_by_the_drop_and_sloping_is_not(self, monkeypatch):
        from tests.test_flowing_water import BBOX, N, STREAM_X, _area, _features, _line, _px

        area = _area("river", STREAM_X - 6.0, 150.0, STREAM_X + 6.0, 250.0)
        line = _line("river", [[STREAM_X, 330.0], [STREAM_X, 70.0]])
        north_m = (N - 1 - np.arange(N)) * CELL

        def carve(slope, drop):
            terrain = np.repeat((10.0 + slope * north_m)[:, None], N, axis=1)
            flat = np.full(terrain.shape, np.nan)
            monkeypatch.setattr(hg, "LAKE_SURFACE_BELOW_LEVEL_M", drop)
            out, stats = carve_flowing_water(
                terrain, _features(area, line), BBOX, CELL, flat_area_level_out=flat,
            )
            return out, flat, stats

        row, col = _px(STREAM_X, 200.0)
        was, _, _ = carve(0.001, 0.0)
        now, flat, stats = carve(0.001, DROP)
        assert stats["areas_flat"] == 1                           # presence
        inside = np.isfinite(flat)
        assert inside[row, col] and inside.sum() > 200
        # The whole bed lies under the water as written; the line's own
        # channel through the area was cut deeper than the area's bed
        # already, so not every cell moves by the whole drop.
        assert (now[inside] < flat[inside] - DROP).all()
        # ... and the water over its shallowest cell is as deep as it was.
        depth_was = float((flat - was)[inside].min())
        assert depth_was > 0.3
        assert float((flat - DROP - now)[inside].min()) >= depth_was - 1e-9
        assert (now[inside] <= was[inside] + 1e-9).all()
        assert (now[inside] >= was[inside] - DROP - 1e-9).all()
        assert np.array_equal(now[~inside], was[~inside])

        was, _, _ = carve(0.05, 0.0)
        now, flat, stats = carve(0.05, DROP)
        assert stats["areas"] == 1 and not stats.get("areas_flat")   # presence: it slopes
        assert np.array_equal(now, was)


class TestALinesWaterMeetsTheLoweredWater:
    """``meet_standing_water``: surface per sample in downstream order, a
    metre a sample."""

    N = 80
    ALONG = np.arange(N, dtype=np.float64)
    LEVEL = 10.0
    WATER = LEVEL - DROP
    CAP = WATER - LAKE_MOUTH_BELOW_WATER_M

    def _body(self, a, b):
        in_body = np.zeros(self.N, dtype=bool)
        in_body[a:b] = True
        water = np.where(in_body, self.WATER, np.nan)
        return in_body, water

    def test_an_inlet_comes_down_to_the_lake_over_its_last_metres(self):
        # The line's own water: its level less RIVER_SURFACE_BELOW_LEVEL_M,
        # flat at the lake's level on its way in.
        surface = np.full(self.N, self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M)
        in_body, water = self._body(60, self.N)
        out = meet_standing_water(surface, self.ALONG, in_body, water)
        assert out[59:] == pytest.approx(self.CAP)
        assert out[58] == pytest.approx(self.CAP + LAKE_MOUTH_SLOPE_M_PER_M)
        # Never raised, never steeper than the slope, and back on its own
        # water within the reach the slope gives.
        assert (out <= surface + 1e-12).all()
        assert (np.diff(out[:60]) >= -LAKE_MOUTH_SLOPE_M_PER_M - 1e-9).all()
        reach = int(np.ceil((surface[0] - self.CAP) / LAKE_MOUTH_SLOPE_M_PER_M))
        assert 5 < reach < 30
        assert np.array_equal(out[:59 - reach], surface[:59 - reach])
        assert (out[60 - reach:60] < surface[60 - reach:60]).all()

    def test_a_steep_stream_is_eased_over_the_same_few_metres(self):
        """Steeper than the easing's own slope: a ramp against the lake's
        level alone never met the stream's water again, and took the whole
        stream down under its bed."""
        surface = self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M + 0.05 * (59.0 - self.ALONG)
        surface[60:] = self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M
        in_body, water = self._body(60, self.N)
        out = meet_standing_water(surface, self.ALONG, in_body, water)
        assert out[59] == pytest.approx(self.CAP)
        reach = int(np.ceil((surface[59] - self.CAP) / LAKE_MOUTH_SLOPE_M_PER_M))
        assert np.array_equal(out[:59 - reach], surface[:59 - reach])
        assert (np.diff(out[:60]) <= 1e-12).all()                 # still downhill all the way

    def test_an_outlet_stays_at_the_lakes_water_until_it_falls_below(self):
        surface = np.full(self.N, self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M)
        surface[30:] -= 0.02 * np.arange(self.N - 30)          # falls away downstream
        in_body, water = self._body(0, 20)
        out = meet_standing_water(surface, self.ALONG, in_body, water)
        below = np.flatnonzero(surface <= self.CAP)
        assert below.size and below[0] > 35                       # presence
        assert out[20:below[0]] == pytest.approx(self.CAP)
        assert np.array_equal(out[below[0]:], surface[below[0]:])
        assert (np.diff(out) <= 1e-12).all()                      # no step up on the way

    def test_a_line_through_a_lake_is_eased_in_and_held_out(self):
        surface = np.full(self.N, self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M)
        in_body, water = self._body(30, 50)
        out = meet_standing_water(surface, self.ALONG, in_body, water)
        assert out[29] == pytest.approx(self.CAP) and self.CAP < out[25] < surface[25]
        assert out[10] == surface[10]
        assert out[50:] == pytest.approx(self.CAP)

    def test_water_that_comes_in_over_a_fall_is_left_alone(self):
        """More than the mouths' tolerance over the level: the bank is
        closed across it (#646) and its water ends above the lake's."""
        high = self.LEVEL + LAKE_RIM_MOUTH_TOLERANCE_M + 0.2
        surface = np.full(self.N, high - RIVER_SURFACE_BELOW_LEVEL_M)
        in_body, water = self._body(60, self.N)
        out = meet_standing_water(surface, self.ALONG, in_body, water)
        assert np.array_equal(out, surface)
        # Guard: just inside the tolerance it is taken down.
        surface = surface - 0.3
        assert meet_standing_water(surface, self.ALONG, in_body, water)[59] < surface[59]

    def test_it_does_not_follow_a_line_that_climbs(self):
        surface = np.full(self.N, self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M)
        surface[40:] += 0.2                                       # a barrier downstream
        in_body, water = self._body(0, 20)
        out = meet_standing_water(surface, self.ALONG, in_body, water)
        assert out[20:40] == pytest.approx(self.CAP)
        assert np.array_equal(out[40:], surface[40:])

    def test_a_body_with_no_level_changes_nothing(self):
        surface = np.full(self.N, self.LEVEL - RIVER_SURFACE_BELOW_LEVEL_M)
        in_body, _ = self._body(60, self.N)
        out = meet_standing_water(surface, self.ALONG, in_body, np.full(self.N, np.nan))
        assert np.array_equal(out, surface)


class TestTheWaterPlanReadsTheLakesLevel:
    """``plan_river_water`` on a stream that runs down into a lake whose
    level is the ground's where they meet."""

    def _plan(self, monkeypatch, drop):
        from services import river_water
        from tests.test_river_water import CELL as C, H, SIZE, STREAM_UP, W, _carve, _fc

        carved, profiles = _carve(_fc(STREAM_UP))
        rows = np.arange(H)[:, None] + np.zeros((1, W), dtype=int)
        south = (H - 1 - rows) * C < 60.0
        prof = profiles[0]
        px = np.asarray(prof["px"])
        at = int(np.argmin(np.abs((H - 1 - px[:, 1]) * C - 60.0)))
        level = float(np.asarray(prof["surface_level"])[at])
        lake = np.where(south, level, np.nan)
        monkeypatch.setattr(river_water, "LAKE_SURFACE_BELOW_LEVEL_M", drop)
        stretches, stats = plan_river_water(profiles, carved, SIZE, lake_level=lake)
        (st,) = stretches
        pts = np.array(st.points)
        return pts[np.argsort(pts[:, 2])], level, stats

    def test_the_streams_end_lies_just_under_the_lakes_water(self, monkeypatch):
        was, level, _ = self._plan(monkeypatch, 0.0)
        now, _, stats = self._plan(monkeypatch, DROP)
        assert stats["dry_km"]["standing_water"] > 0.03           # presence: it meets the lake
        # Before: the stream's own water, RIVER_SURFACE_BELOW_LEVEL_M under
        # the level, which would stand above the lowered lake.
        assert was[0, 1] > level - DROP
        assert now[0, 1] == pytest.approx(level - DROP - LAKE_MOUTH_BELOW_WATER_M, abs=0.08)
        # Away from the mouth the stream is as it was.
        assert now[-1, 2] > now[0, 2] + 40.0
        assert np.allclose(now[-1], was[-1], atol=1e-6)
