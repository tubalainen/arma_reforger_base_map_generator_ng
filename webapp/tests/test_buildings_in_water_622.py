"""Issue #622: buildings stood in water.

A building with more than 5 % of its placed prefab box on ground below the
water is skipped (owner, 2026-12-19). Wet is measured: inside the water as
the layer writes it (a lake's ring, a river area's ring, a stream's ribbon)
*and* on ground lower than that water. A building inside an outline on dry
ground stays. Beside a lake (ring within 3 m of the box) ground under the
box below the lake's level is wet outside the ring too, except for a
building at a mapped dam. A large building on a stream is kept and the stream is dry
under it. A neighbour that the overlap pass dropped for a building that then
goes for water comes back.

Every test that asserts a building is gone first asserts that it is there
without the rule, and that the same building on dry ground stays.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from shapely.geometry import Point, Polygon, box as rect  # noqa: E402

from config.buildings import (  # noqa: E402
    BUILDING_LAKE_REACH_M,
    BUILDING_STREAM_GAP_MIN_AREA_M2,
    BUILDING_WATER_MAX_SHARE,
)
from config.dams import DAM_POWER_BUILDING_CLEAR_M  # noqa: E402
from config.lakes import LAKE_RING_CLOSE_M, lake_ring_buffer_m  # noqa: E402
from services.building_overlap import placed_box, resolve_building_overlaps  # noqa: E402
from services.building_water import (  # noqa: E402
    WrittenWater,
    grown_ring,
    local_dams,
    skip_wet_buildings,
    stream_gap_mask,
    written_rings,
)
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.feature_extractor import extract_building_features  # noqa: E402
from services.river_water import (  # noqa: E402
    RiverStretch,
    plan_river_water,
    stream_water_half_width_m,
)

LAT0, LON0 = 59.217, 14.851
BBOX = {"south": LAT0, "north": LAT0 + 0.009, "west": LON0, "east": LON0 + 0.018}
CELL = 2.0
SIZE = (1024.0, 1024.0)
N = 513
RING = lake_ring_buffer_m(CELL)
LEVEL = 50.0


def _transformer() -> CoordinateTransformer:
    tr = CoordinateTransformer(bbox=BBOX, crs="EPSG:3006")
    tr.set_terrain_size(SIZE)
    return tr


TR = _transformer()


def _ll(x: float, z: float) -> list[float]:
    lon, lat = TR.local_to_wgs84(x, z)
    return [lon, lat]


def _ring(points) -> list[list[float]]:
    pts = [_ll(x, z) for x, z in points]
    return pts + [pts[0]]


def _building(x, z, w=10.0, d=8.0, osm_id=1, building_type="house", name=""):
    """A w x d footprint with its south-west corner at local (x, z)."""
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [
            _ring([(x, z), (x + w, z), (x + w, z + d), (x, z + d)])]},
        "properties": {"osm_id": osm_id, "building_type": building_type, "height": 0, "name": name},
    }


def _water(geometry_type, coordinates, water_type, **props):
    return {"type": "Feature", "geometry": {"type": geometry_type, "coordinates": coordinates},
            "properties": {"water_type": water_type, **props}}


def _lake(polygon: Polygon, water_type="lake"):
    rings = [_ring(list(polygon.exterior.coords)[:-1])]
    rings += [_ring(list(i.coords)[:-1]) for i in polygon.interiors]
    return _water("Polygon", rings, water_type)


def _stream(points, water_type="stream", **props):
    return _water("LineString", [_ll(x, z) for x, z in points], water_type, **props)


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _extract(*features) -> list[dict]:
    return extract_building_features(_fc(*features), "SE")["buildings"]


def _box(building) -> Polygon:
    b = placed_box(building, TR)
    assert b is not None and b.area > 5.0
    return b


def _ids(buildings) -> list:
    return [b["osm_id"] for b in buildings]


def _grid():
    """Local x and z of every vertex (row 0 north)."""
    cols, rows = np.meshgrid(np.arange(N), np.arange(N))
    return cols * CELL, (N - 1 - rows) * CELL


def _level_raster(polygon: Polygon, level=LEVEL):
    """The heightmap step's level raster: ``level`` on the vertices inside
    the water's own polygon."""
    import shapely

    x, z = _grid()
    out = np.full((N, N), np.nan)
    out[shapely.contains_xy(polygon, x, z)] = level
    return out


def _lake_scene(building, ground, lake: Polygon | None = None):
    """``building`` in a lake that reaches 60 m round it, on ``ground``."""
    if lake is None:
        x0, z0, x1, z1 = _box(building).bounds
        lake = rect(x0 - 60.0, z0 - 60.0, x1 + 60.0, z1 + 60.0)
    return WrittenWater(
        ground, TR, CELL, water_features=_fc(_lake(lake)), lake_level=_level_raster(lake),
    )


def _flat(height):
    return np.full((N, N), float(height))


def _corner_ground(box: Polygon, leg_m: float):
    """A plane through the lake's level: below it in the box's south-west
    corner, a triangle with legs of ``leg_m``; above it everywhere else."""
    x0, z0, _, _ = box.bounds
    x, z = _grid()
    return LEVEL + 0.2 * ((x - x0) + (z - z0) - leg_m)


def _leg_for(building, share: float) -> float:
    """The corner triangle's leg at which ``share`` of the box reads wet."""
    box = _box(building)
    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        got, _ = _lake_scene(building, _corner_ground(box, mid)).wet_share(box)
        lo, hi = (mid, hi) if got < share else (lo, mid)
    return hi


def _one(osm_id="b", **kw):
    (building,) = _extract(_building(500.0, 500.0, osm_id=osm_id, **kw))
    return building


class TestWetIsMeasured:
    def test_the_threshold_is_five_percent(self):
        assert BUILDING_WATER_MAX_SHARE == 0.05

    def test_the_share_is_the_wet_part_of_the_box(self):
        """Ground below the level under the west half of the box only."""
        building = _one()
        box = _box(building)
        x0, _, x1, _ = box.bounds
        x, _ = _grid()
        ground = np.where(x < 0.5 * (x0 + x1), LEVEL - 1.0, LEVEL + 1.0)
        share, kind = _lake_scene(building, ground).wet_share(box)
        assert share == pytest.approx(0.5, abs=0.06) and kind == "lake"

    @pytest.mark.parametrize("target, stays", [(0.04, True), (0.06, False)])
    def test_four_percent_stays_six_goes(self, target, stays):
        building = _one()
        box = _box(building)
        water = _lake_scene(building, _corner_ground(box, _leg_for(building, target)))
        share, _ = water.wet_share(box)
        assert abs(share - target) < 0.012 and (share <= 0.05) == stays
        buildings = [building]
        stats = skip_wet_buildings(buildings, water, TR)
        assert (buildings == [building]) == stays
        assert stats["dropped"] == (0 if stays else 1) and stats["considered"] == 1

    def test_inside_the_outline_on_dry_ground_stays(self):
        """The round-1 rule took it: the whole box is inside the lake's
        ring. The ground under it is above the water."""
        building = _one()
        box = _box(building)
        (ring,) = written_rings(_fc(_lake(box.buffer(60.0))), TR, CELL)["lake"]
        assert ring.contains(box)
        dry = _lake_scene(building, _flat(LEVEL + 0.3))
        assert dry.wet_share(box) == (0.0, "")
        buildings = [building]
        assert skip_wet_buildings(buildings, dry, TR)["dropped"] == 0 and buildings
        # Guard: the same building on ground below the level goes.
        wet = _lake_scene(building, _flat(LEVEL - 0.3))
        assert wet.wet_share(box)[0] == pytest.approx(1.0)
        assert skip_wet_buildings(buildings, wet, TR)["dropped"] == 1 and not buildings

    def test_low_ground_outside_the_water_is_dry(self):
        """Inside the written water only (no reach): a hollow beside a
        lake holds no water, the lake's ring ends ``RING`` outside its
        shore."""
        building = _one()
        box = _box(building)
        x0, z0, _, z1 = box.bounds
        beside = rect(x0 - 80.0, z0 - 40.0, x0 - RING - 0.5, z1 + 40.0)
        assert _lake_scene(building, _flat(LEVEL - 1.0), beside).wet_share(box)[0] == 0.0
        # Guard: a lake 4 m nearer reaches under the box.
        nearer = rect(x0 - 80.0, z0 - 40.0, x0 - RING + 3.5, z1 + 40.0)
        assert _lake_scene(building, _flat(LEVEL - 1.0), nearer).wet_share(box)[0] > 0.2

    def test_a_ring_without_a_level_of_its_own_borrows_none(self):
        """A sliver of a pond the heightmap step levelled no vertex for: the
        lake a hundred metres off, a metre higher, is not its water."""
        import shapely

        building = _one()
        box = _box(building)
        sliver = box.buffer(10.0)
        other = rect(700.0, 400.0, 800.0, 600.0)
        level = _level_raster(other, LEVEL + 1.0)
        water = WrittenWater(
            _flat(LEVEL), TR, CELL, water_features=_fc(_lake(sliver), _lake(other)),
            lake_level=level,
        )
        assert any(shapely.contains(ring, box) for ring in water.rings)
        assert water.wet_share(box)[0] == 0.0
        # Guard: with its own level a metre up it is all wet.
        own = WrittenWater(
            _flat(LEVEL), TR, CELL, water_features=_fc(_lake(sliver), _lake(other)),
            lake_level=np.where(np.isfinite(level), level, _level_raster(sliver, LEVEL + 1.0)),
        )
        assert own.wet_share(box)[0] == pytest.approx(1.0)

    def test_the_prefab_box_decides_not_the_footprint(self):
        """A 10.4 x 2.4 m footprint that gets a garage far wider than it:
        the water is under the prefab, north of the footprint."""
        (building,) = _extract(_building(500.0, 500.0, w=10.4, d=2.4, building_type="garage"))
        box = _box(building)
        _, _, _, z1 = box.bounds
        assert z1 > 502.4 + 1.0
        _, z = _grid()
        ground = np.where(z > 502.4 + 0.5, LEVEL - 1.0, LEVEL + 1.0)
        water = _lake_scene(building, ground)
        assert water.wet_share(box)[0] > 0.05
        buildings = [building]
        assert skip_wet_buildings(buildings, water, TR)["dropped_by_type"] == {"garage": 1}

    def test_a_real_boathouse_goes_too(self):
        building = _one(building_type="boathouse")
        buildings = [building]
        stats = skip_wet_buildings(buildings, _lake_scene(building, _flat(LEVEL - 1.0)), TR)
        assert not buildings and stats["dropped_by_water"] == {"lake": 1}

    def test_an_island_is_land(self):
        building = _one()
        box = _box(building)
        lake = Polygon(box.buffer(60.0).exterior.coords, [box.buffer(RING + 2.0, join_style=2).exterior.coords])
        water = WrittenWater(
            _flat(LEVEL - 1.0), TR, CELL, water_features=_fc(_lake(lake)),
            lake_level=_level_raster(lake),
        )
        assert water.wet_share(box)[0] == 0.0

    def test_a_river_area_counts(self):
        building = _one()
        box = _box(building)
        area = box.buffer(40.0)
        water = WrittenWater(
            _flat(LEVEL - 1.0), TR, CELL, water_features=_fc(_lake(area, "river")),
            river_area_level=_level_raster(area),
        )
        assert water.wet_share(box) == (pytest.approx(1.0), "river_area")

    def test_a_wetland_is_not_water(self):
        building = _one()
        box = _box(building)
        bog = box.buffer(40.0)
        water = WrittenWater(
            _flat(LEVEL - 1.0), TR, CELL, water_features=_fc(_lake(bog, "wetland")),
            lake_level=_level_raster(bog),
        )
        assert not water.any() and water.wet_share(box)[0] == 0.0

    def test_no_water_no_change(self):
        building = _one()
        buildings = [building]
        water = WrittenWater(_flat(LEVEL), TR, CELL)
        assert skip_wet_buildings(buildings, water, TR)["dropped"] == 0 and buildings


def _lake_west(building, gap_m: float, water_type="lake") -> Polygon:
    """A lake west of ``building`` whose ring ends ``gap_m`` short of its box."""
    x0, z0, _, z1 = _box(building).bounds
    return rect(x0 - 80.0, z0 - 40.0, x0 - RING - gap_m, z1 + 40.0)


def _dam(x: float, z0: float, z1: float) -> dict:
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {"category": "dams"},
        "geometry": {"type": "LineString", "coordinates": [_ll(x, z0), _ll(x, z1)]},
    }]}


class TestALakesLevelBesideItsRing:
    """Owner, 2026-12-19: the garage below the outlet of Lake_NE_007 had 53 %
    of its box under the pond's level and 1 % inside its ring, and its
    steps in the water. Beside a lake the level counts outside the ring."""

    def test_the_reach_is_three_metres(self):
        assert BUILDING_LAKE_REACH_M == 3.0

    def test_low_ground_beside_a_lake_takes_the_building(self):
        building = _one()
        box = _box(building)
        water = _lake_scene(building, _flat(LEVEL - 1.0), _lake_west(building, 2.0))
        assert water.wet_share(box) == (0.0, "")       # nothing inside the ring
        assert water.wet_share(box, BUILDING_LAKE_REACH_M) == (pytest.approx(1.0), "lake")
        buildings = [building]
        stats = skip_wet_buildings(buildings, water, TR)
        assert not buildings and stats["dropped_by_water"] == {"lake": 1}

    def test_without_the_reach_it_stays(self):
        building = _one()
        water = _lake_scene(building, _flat(LEVEL - 1.0), _lake_west(building, 2.0))
        buildings = [building]
        assert skip_wet_buildings(buildings, water, TR, lake_reach_m=0.0)["dropped"] == 0
        assert buildings == [building]

    def test_a_lake_further_off_takes_nothing(self):
        building = _one()
        water = _lake_scene(building, _flat(LEVEL - 1.0), _lake_west(building, 4.0))
        buildings = [building]
        assert skip_wet_buildings(buildings, water, TR)["dropped"] == 0 and buildings

    def test_a_house_on_the_bank_stays(self):
        """Ground above the level beside the lake: an ordinary shore."""
        building = _one()
        water = _lake_scene(building, _flat(LEVEL + 0.3), _lake_west(building, 0.5))
        buildings = [building]
        assert skip_wet_buildings(buildings, water, TR)["dropped"] == 0 and buildings

    def test_only_the_ground_below_the_level_counts(self):
        building = _one()
        box = _box(building)
        x0, _, x1, _ = box.bounds
        x, _ = _grid()
        ground = np.where(x < 0.5 * (x0 + x1), LEVEL - 1.0, LEVEL + 1.0)
        water = _lake_scene(building, ground, _lake_west(building, 2.0))
        share, kind = water.wet_share(box, BUILDING_LAKE_REACH_M)
        assert share == pytest.approx(0.5, abs=0.06) and kind == "lake"

    def test_the_level_is_that_lakes_own(self):
        """Ground between the levels of two lakes: the near, lower lake
        decides, not the higher one across the map."""
        building = _one()
        box = _box(building)
        near = _lake_west(building, 2.0)
        far = rect(700.0, 400.0, 800.0, 600.0)
        level = np.where(np.isfinite(_level_raster(near)), LEVEL, _level_raster(far, LEVEL + 2.0))
        water = WrittenWater(
            _flat(LEVEL + 1.0), TR, CELL, water_features=_fc(_lake(near), _lake(far)),
            lake_level=level,
        )
        assert sorted(water.ring_level(i) for i in range(len(water.rings))) == [LEVEL, LEVEL + 2.0]
        assert water.wet_share(box, BUILDING_LAKE_REACH_M) == (0.0, "")
        # Guard: ground below the near lake's level is wet.
        low = WrittenWater(
            _flat(LEVEL - 1.0), TR, CELL, water_features=_fc(_lake(near), _lake(far)),
            lake_level=level,
        )
        assert low.wet_share(box, BUILDING_LAKE_REACH_M)[0] == pytest.approx(1.0)

    def test_a_river_area_has_no_reach(self):
        """A river area's level slopes: only a lake's counts outside its
        ring, also where a lake's levelled vertices lie inside the area's."""
        building = _one()
        area = _lake_west(building, 2.0)
        water = WrittenWater(
            _flat(LEVEL - 1.0), TR, CELL, water_features=_fc(_lake(area, "river")),
            river_area_level=_level_raster(area), lake_level=_level_raster(area),
        )
        assert water.rings and water.wet_share(_box(building), BUILDING_LAKE_REACH_M) == (0.0, "")

    def test_a_ring_with_no_level_reaches_nothing(self):
        building = _one()
        lake = _lake_west(building, 2.0)
        other = rect(700.0, 400.0, 800.0, 600.0)
        water = WrittenWater(
            _flat(LEVEL - 1.0), TR, CELL, water_features=_fc(_lake(lake), _lake(other)),
            lake_level=_level_raster(other),
        )
        assert water.wet_share(_box(building), BUILDING_LAKE_REACH_M) == (0.0, "")

    def test_a_building_at_a_dam_is_not_measured_against_its_lake(self):
        building = _one()
        box = _box(building)
        x0, z0, _, z1 = box.bounds
        water = _lake_scene(building, _flat(LEVEL - 1.0), _lake_west(building, 2.0))
        at = local_dams(_dam(x0 - DAM_POWER_BUILDING_CLEAR_M + 2.0, z0, z1), TR)
        buildings = [building]
        assert skip_wet_buildings(buildings, water, TR, dams=at)["dropped"] == 0
        assert buildings == [building]
        # Guard: a dam further off than a station stands exempts nobody.
        off = local_dams(_dam(x0 - DAM_POWER_BUILDING_CLEAR_M - 3.0, z0, z1), TR)
        assert skip_wet_buildings(buildings, water, TR, dams=off)["dropped"] == 1 and not buildings

    def test_at_a_dam_the_water_inside_the_ring_still_counts(self):
        building = _one()
        x0, z0, _, z1 = _box(building).bounds
        dams = local_dams(_dam(x0 - 5.0, z0, z1), TR)
        buildings = [building]
        stats = skip_wet_buildings(buildings, _lake_scene(building, _flat(LEVEL - 1.0)), TR, dams=dams)
        assert not buildings and stats["dropped"] == 1

    def test_dams_come_as_lines_and_areas_in_terrain_metres(self):
        line = _dam(300.0, 100.0, 200.0)
        area = {"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [_ring([(400, 100), (410, 100), (410, 200), (400, 200)])]}}
        line["features"].append(area)
        a, b = local_dams(line, TR)
        assert a.geom_type == "LineString" and a.length == pytest.approx(100.0, abs=0.5)
        assert a.centroid.x == pytest.approx(300.0, abs=0.5)
        assert b.geom_type == "Polygon" and b.area == pytest.approx(1000.0, rel=0.02)
        assert local_dams(None, TR) == [] and local_dams({"features": []}, TR) == []

    def test_the_heightmap_step_hands_over_the_dams(self, monkeypatch):
        import services.building_water as bw
        from services.heightmap_generator import _skip_wet_buildings_step

        building = _one()
        x0, z0, _, z1 = _box(building).bounds
        lake = _lake_west(building, 2.0)
        seen = {}
        real = bw.skip_wet_buildings

        def spy(*args, **kwargs):
            seen.update(kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(bw, "skip_wet_buildings", spy)

        def run(dam_features):
            features = {"buildings": [building]}
            stats = _skip_wet_buildings_step(
                _flat(LEVEL - 1.0), features, TR, {"warped_to_terrain": True}, CELL,
                _fc(_lake(lake)), _level_raster(lake), None, None, None, None, None, None,
                dam_features=dam_features,
            )
            return stats["dropped"]

        assert run(_dam(x0 - 10.0, z0, z1)) == 0
        assert len(seen["dams"]) == 1
        assert run(None) == 1


def _stretch_through(box: Polygon, width=8.0, surface=LEVEL, water_type="stream"):
    x0, z0, x1, z1 = box.bounds
    zc = 0.5 * (z0 + z1)
    pts = [(x, surface, zc) for x in np.arange(x0 - 60.0, x1 + 60.0, 3.0)]
    return RiverStretch(water_type=water_type, name="", width_m=width, points=pts)


def _lake_with_tongue(width: float) -> Polygon:
    """A 200 x 200 m lake with a tongue of land ``width`` wide reaching 120 m
    into it from its north shore."""
    return rect(400.0, 400.0, 600.0, 600.0).difference(
        rect(500.0 - width / 2.0, 480.0, 500.0 + width / 2.0, 600.0)
    )


# The widest tongue the ring closes over: a ring on each side and the closing.
_TONGUE_M = 2.0 * (RING + LAKE_RING_CLOSE_M)
_ON_TONGUE = Point(500.0, 540.0)


class TestALandTongue:
    """#622 (pictures, 2026-12-19): a spit of land 6-12 m wide stood 0-6 m
    wide between the 3 m rings on its two sides, most of it carved below
    the level: a straight-edged hole in the lake's sheet. The 5 m ring had
    swallowed it. The ring is closed by ``LAKE_RING_CLOSE_M``."""

    def test_the_closing_is_three_metres(self):
        assert LAKE_RING_CLOSE_M == 3.0 and _TONGUE_M == pytest.approx(12.0)

    @pytest.mark.parametrize("width, closed", [
        (_TONGUE_M - 1.0, True), (6.5, True), (_TONGUE_M + 1.0, False), (30.0, False),
    ])
    def test_a_thin_tongue_is_under_the_ring(self, width, closed):
        lake = _lake_with_tongue(width)
        plain = lake.buffer(RING, join_style=2)
        assert not lake.contains(_ON_TONGUE)
        if width > 2.0 * RING:
            assert not plain.contains(_ON_TONGUE)      # guard: the plain ring leaves it
        ring = grown_ring(lake, RING, LAKE_RING_CLOSE_M)
        assert ring.contains(_ON_TONGUE) == closed
        if not closed:
            assert ring.equals(plain)

    def test_without_a_closing_the_tongue_stays(self):
        lake = _lake_with_tongue(_TONGUE_M - 1.0)
        assert grown_ring(lake, RING).equals(lake.buffer(RING, join_style=2))
        assert grown_ring(lake, RING, 0.0).equals(lake.buffer(RING, join_style=2))

    def test_a_ring_with_no_tongue_is_the_plain_ring(self):
        """Corners and bays wider than the closing: not a vertex moves."""
        lake = Polygon([
            (400, 400), (600, 400), (600, 460), (520, 520), (600, 600), (440, 600),
            (470, 520), (400, 500),
        ])
        ring = grown_ring(lake, RING, LAKE_RING_CLOSE_M)
        plain = lake.buffer(RING, join_style=2)
        assert list(ring.exterior.coords) == list(plain.exterior.coords)

    def test_the_rest_of_the_ring_does_not_move(self):
        lake = _lake_with_tongue(_TONGUE_M - 1.0)
        plain = lake.buffer(RING, join_style=2)
        ring = grown_ring(lake, RING, LAKE_RING_CLOSE_M)
        added = ring.difference(plain)
        assert added.area == pytest.approx(5.0 * 120.0, rel=0.02)   # ring to ring, shore to tip
        assert added.bounds[0] > 495.0 and added.bounds[2] < 505.0
        kept = set(ring.exterior.coords)
        away = [c for c in plain.exterior.coords if abs(c[0] - 500.0) > 10.0]
        assert len(away) >= 4 and all(c in kept for c in away)

    def test_only_tongues_are_added_not_the_whole_closing(self):
        """A nick the rings leave a hand wide (under a square metre) is
        what every corner of a real shore leaves: the ring is not redrawn
        for it."""
        nick = rect(450.0 - 3.075, 595.0, 450.0 + 3.075, 600.0)
        lake = _lake_with_tongue(_TONGUE_M - 1.0).difference(nick)
        plain = lake.buffer(RING, join_style=2)
        in_nick = Point(450.0, 601.0)
        closing = lake.buffer(RING + LAKE_RING_CLOSE_M, join_style=2).buffer(
            -LAKE_RING_CLOSE_M, join_style=2)
        assert closing.contains(in_nick) and not plain.contains(in_nick)   # presence
        ring = grown_ring(lake, RING, LAKE_RING_CLOSE_M)
        assert ring.contains(_ON_TONGUE) and not ring.contains(in_nick)

    def test_the_layers_ring_and_the_measured_ring_are_one(self):
        lake = _lake_with_tongue(_TONGUE_M - 1.0)
        (ring,) = written_rings(_fc(_lake(lake)), TR, CELL)["lake"]
        assert ring.contains(_ON_TONGUE)
        assert ring.area == pytest.approx(grown_ring(lake, RING, LAKE_RING_CLOSE_M).area, rel=1e-3)

    def test_two_ponds_get_no_bridge_between_them(self):
        """The layer closes each ring on its own. So does the measurement:
        the land between two ponds is no tongue of either."""
        apart = _TONGUE_M - 2.0
        west = rect(400.0, 400.0, 500.0, 500.0)
        east = rect(500.0 + apart, 400.0, 600.0 + apart, 500.0)
        between = Point(500.0 + apart / 2.0, 450.0)
        rings = written_rings(_fc(_lake(west), _lake(east)), TR, CELL)["lake"]
        assert len(rings) == 2 and not any(r.contains(between) for r in rings)
        # Guard: as one outline the same strip of land is a tongue, and closes.
        joined = west.union(east).union(rect(450.0, 380.0, 650.0, 400.0))
        (ring,) = written_rings(_fc(_lake(joined)), TR, CELL)["lake"]
        assert ring.contains(between)

    def test_a_river_areas_ring_is_not_closed(self):
        lake = _lake_with_tongue(_TONGUE_M - 1.0)
        (ring,) = written_rings(_fc(_lake(lake, water_type="river")), TR, CELL)["river_area"]
        assert not ring.contains(_ON_TONGUE)

    def test_low_ground_on_a_closed_tongue_is_wet(self):
        """The middle of the tongue is further from the levelled water than
        the plain ring reaches: the level is read that far."""
        lake = _lake_with_tongue(_TONGUE_M - 1.0)
        box = rect(499.0, 539.0, 501.0, 541.0)

        def scene(ground):
            return WrittenWater(
                ground, TR, CELL, water_features=_fc(_lake(lake)),
                lake_level=_level_raster(lake),
            )

        assert scene(_flat(LEVEL - 0.3)).wet_share(box) == (pytest.approx(1.0), "lake")
        assert scene(_flat(LEVEL + 0.3)).wet_share(box) == (0.0, "")
        # Guard: on a tongue too wide to close, the same low ground is dry.
        wide = _lake_with_tongue(_TONGUE_M + 4.0)
        dry = WrittenWater(
            _flat(LEVEL - 0.3), TR, CELL, water_features=_fc(_lake(wide)),
            lake_level=_level_raster(wide),
        )
        assert dry.wet_share(box) == (0.0, "")


class TestAStreamsWater:
    def test_a_ribbon_over_low_ground_takes_a_small_building(self):
        building = _one(building_type="shed", w=5.0, d=4.0)
        box = _box(building)
        water = WrittenWater(_flat(LEVEL - 0.5), TR, CELL, stretches=[_stretch_through(box)])
        share, kind = water.wet_share(box)
        assert share > 0.3 and kind == "ribbon"
        buildings = [building]
        assert skip_wet_buildings(buildings, water, TR)["dropped_by_water"] == {"ribbon": 1}

    def test_a_ribbon_over_ground_above_it_takes_nothing(self):
        """Where the water is written but the ground stands above it (a
        bank, a line drawn a few metres off its channel), nothing is wet."""
        building = _one(building_type="shed", w=5.0, d=4.0)
        box = _box(building)
        water = WrittenWater(_flat(LEVEL + 0.5), TR, CELL, stretches=[_stretch_through(box)])
        assert water.wet_share(box)[0] == 0.0

    def test_the_water_is_as_wide_as_it_is_written(self):
        """Low ground everywhere: only the ribbon's own width is wet."""
        building = _one()
        box = _box(building)
        _, z0, _, z1 = box.bounds
        narrow = WrittenWater(_flat(LEVEL - 0.5), TR, CELL, stretches=[_stretch_through(box, 2.0)])
        wide = WrittenWater(_flat(LEVEL - 0.5), TR, CELL, stretches=[_stretch_through(box, 6.0)])
        assert narrow.wet_share(box)[0] == pytest.approx(2.0 / (z1 - z0), abs=0.07)
        assert wide.wet_share(box)[0] == pytest.approx(6.0 / (z1 - z0), abs=0.07)

    def test_the_level_follows_the_stretch(self):
        """A stretch that falls along its way: wet below the nearest point's
        surface, dry above it."""
        building = _one(building_type="shed", w=5.0, d=4.0)
        box = _box(building)
        st = _stretch_through(box)
        xc = box.centroid.x
        st.points = [(x, LEVEL - 0.02 * (x - xc), z) for x, _, z in st.points]
        x, _ = _grid()
        under = LEVEL - 0.02 * (x - xc) - 0.3
        over = LEVEL - 0.02 * (x - xc) + 0.3
        assert WrittenWater(under, TR, CELL, stretches=[st]).wet_share(box)[0] > 0.3
        assert WrittenWater(over, TR, CELL, stretches=[st]).wet_share(box)[0] == 0.0


class TestTheNeighbourComesBack:
    """The overlap pass runs first. A named house in the water pushes the
    plain building beside it off the map there, and then goes itself."""

    def _scene(self, wet_east=False):
        buildings = _extract(
            _building(500.0, 500.0, w=12.0, d=10.0, osm_id="wet", name="Strandvillan"),
            _building(511.0, 500.0, w=9.0, d=8.0, osm_id="dry", building_type="yes"),
            _building(700.0, 700.0, osm_id="far"),
        )
        wet = next(b for b in buildings if b["osm_id"] == "wet")
        dry = next(b for b in buildings if b["osm_id"] == "dry")
        shared = _box(wet).intersection(_box(dry)).area
        assert shared > 0.02 * min(_box(wet).area, _box(dry).area)
        # Ground below the lake under the west third of the wet one only;
        # ``wet_east``: under everything.
        x0, _, x1, _ = _box(wet).bounds
        assert x0 + (x1 - x0) / 3.0 < _box(dry).bounds[0] - 1.0
        x, _ = _grid()
        edge = 1e9 if wet_east else x0 + (x1 - x0) / 3.0
        ground = np.where(x < edge, LEVEL - 1.0, LEVEL + 1.0)
        lake = rect(x0 - 80.0, 440.0, x1 + 80.0, 570.0)
        water = WrittenWater(
            ground, TR, CELL, water_features=_fc(_lake(lake)), lake_level=_level_raster(lake),
        )
        return buildings, water

    def test_the_overlap_pass_alone_drops_the_dry_one(self):
        buildings, _ = self._scene()
        evicted: list = []
        resolve_building_overlaps(buildings, TR, evicted_out=evicted)
        assert _ids(buildings) == ["wet", "far"]
        assert [(a["osm_id"], b["osm_id"]) for a, b in evicted] == [("dry", "wet")]

    def test_the_dry_neighbour_is_put_back(self):
        buildings, water = self._scene()
        evicted: list = []
        resolve_building_overlaps(buildings, TR, evicted_out=evicted)
        stats = skip_wet_buildings(buildings, water, TR, evicted=evicted)
        assert sorted(_ids(buildings)) == ["dry", "far"]
        assert stats["dropped"] == 1 and stats["readmitted"] == 1

    def test_not_without_the_overlap_passs_list(self):
        buildings, water = self._scene()
        resolve_building_overlaps(buildings, TR)
        stats = skip_wet_buildings(buildings, water, TR)
        assert _ids(buildings) == ["far"] and stats["readmitted"] == 0

    def test_a_wet_neighbour_stays_out(self):
        buildings, water = self._scene(wet_east=True)
        evicted: list = []
        resolve_building_overlaps(buildings, TR, evicted_out=evicted)
        stats = skip_wet_buildings(buildings, water, TR, evicted=evicted)
        assert _ids(buildings) == ["far"] and stats["readmitted"] == 0

    def test_a_neighbour_evicted_by_a_dry_building_stays_out(self):
        """Only the one that goes for water gives its neighbour back."""
        buildings, _ = self._scene()
        evicted: list = []
        resolve_building_overlaps(buildings, TR, evicted_out=evicted)
        far = next(b for b in buildings if b["osm_id"] == "far")
        water = _lake_scene(far, _flat(LEVEL - 1.0))       # the lake is at "far"
        stats = skip_wet_buildings(buildings, water, TR, evicted=evicted)
        assert _ids(buildings) == ["wet"] and stats["dropped"] == 1 and stats["readmitted"] == 0

    def test_a_neighbour_whose_evictor_left_for_another_reason_stays_out(self):
        """The railway step took the named house off the track bed. Its
        neighbour is not put back by the water rule: nothing went for
        water there."""
        buildings, _ = self._scene()
        evicted: list = []
        resolve_building_overlaps(buildings, TR, evicted_out=evicted)
        buildings[:] = [b for b in buildings if b["osm_id"] != "wet"]
        far = next(b for b in buildings if b["osm_id"] == "far")
        stats = skip_wet_buildings(buildings, _lake_scene(far, _flat(LEVEL - 1.0)), TR, evicted=evicted)
        assert buildings == [] and stats["dropped"] == 1 and stats["readmitted"] == 0

    def test_a_neighbour_that_stands_in_a_kept_building_stays_out(self):
        buildings, water = self._scene()
        evicted: list = []
        resolve_building_overlaps(buildings, TR, evicted_out=evicted)
        dry = evicted[0][0]
        # A third building, kept, where the dry one would come back.
        (blocker,) = _extract(_building(512.0, 500.0, w=9.0, d=8.0, osm_id="blocker", name="Annexet"))
        assert _box(blocker).intersection(_box(dry)).area > 0.5 * _box(dry).area
        buildings.append(blocker)
        stats = skip_wet_buildings(buildings, water, TR, evicted=evicted)
        assert sorted(_ids(buildings)) == ["blocker", "far"] and stats["readmitted"] == 0


class TestTheStreamGap:
    def test_the_size_is_a_hundred_square_metres(self):
        assert BUILDING_STREAM_GAP_MIN_AREA_M2 == 100.0

    def test_a_large_building_gets_its_box_and_a_margin(self):
        (hall,) = _extract(_building(500.0, 500.0, w=30.0, d=24.0, building_type="sports_hall"))
        assert hall["footprint_area_m2"] >= 100.0
        mask = stream_gap_mask([hall], TR, (N, N), CELL)
        box = _box(hall)
        margin = stream_water_half_width_m(CELL)
        x, z = _grid()
        import shapely

        inside = shapely.contains_xy(box.buffer(margin - 0.01), x, z)
        outside = ~shapely.contains_xy(box.buffer(margin + 0.01), x, z)
        assert inside.sum() > 100 and mask[inside].all() and not mask[outside].any()

    @pytest.mark.parametrize("side, gap", [(9.9, False), (10.1, True)])
    def test_only_from_a_hundred_square_metres(self, side, gap):
        (building,) = _extract(_building(500.0, 500.0, w=side, d=side))
        assert (building["footprint_area_m2"] >= 100.0) == gap
        assert (stream_gap_mask([building], TR, (N, N), CELL) is not None) == gap

    def test_no_buildings_no_mask(self):
        assert stream_gap_mask([], TR, (N, N), CELL) is None
        assert stream_gap_mask(None, TR, (N, N), CELL) is None


# --------------------------------------------------------------------------
# The heightmap step, for real: a plane falling east, a stream along it.

STREAM_Z = 500.0


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    """``step_generate_heightmap`` twice over the same ground and water:
    with a hall on the stream ("hall") and with a building just under the
    size on the same spot ("small")."""
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    from services.map_generator import step_generate_heightmap, step_resolve_building_overlaps

    margin = 0.004
    west, north = BBOX["west"] - margin, BBOX["north"] + margin
    east, south = BBOX["east"] + margin, BBOX["south"] - margin
    step = 0.00005
    w, h = int(round((east - west) / step)), int(round((north - south) / step))
    lon = west + (np.arange(w) + 0.5) * step
    lat = north - (np.arange(h) + 0.5) * step
    arr = (200.0 - (lon[None, :] - west) * 57_000.0 * 0.01
           + (lat[:, None] - south) * 111_000.0 * 0.01).astype(np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=h, width=w, count=1, dtype="float32",
            transform=from_origin(west, north, step, step), crs="EPSG:4326",
        ) as ds:
            ds.write(arr, 1)
        dem = mem.read()

    pond = rect(640.0, 560.0, 720.0, 640.0)
    water = _fc(
        _stream([(x, STREAM_Z) for x in range(100, 925, 20)]),
        _lake(pond, "pond"),
        _lake(rect(560.0, 660.0, 602.0, 700.0), "pond"),
    )
    out = {}
    for name, side in (("hall", (30.0, 24.0)), ("small", (9.0, 9.0))):
        buildings = extract_building_features(_fc(
            _building(300.0 - side[0] / 2, STREAM_Z - side[1] / 2, w=side[0], d=side[1],
                      osm_id="on_stream", building_type="sports_hall"),
            _building(497.5, STREAM_Z - 2.0, w=5.0, d=4.0, osm_id="shed", building_type="shed"),
            _building(495.0, STREAM_Z + 40.0, osm_id="dry"),
            _building(677.0, 597.0, w=6.0, d=5.0, osm_id="in_pond", building_type="boathouse"),
            _building(735.0, 596.0, osm_id="at_pond"),
            # A named house in the pond that stands into the plain one.
            # (at the west end of a second pond).
            _building(600.0, 675.0, w=12.0, d=10.0, osm_id="wet_named", name="Strandvillan"),
            _building(611.0, 675.0, w=9.0, d=8.0, osm_id="plain", building_type="yes"),
        ), "SE")
        before = _ids(buildings["buildings"])
        step_resolve_building_overlaps(buildings, TR)
        before = (before, _ids(buildings["buildings"]))
        result = step_generate_heightmap(
            dem_bytes=dem, osm_data={"roads": None, "water": water},
            target_size=N, target_resolution=CELL,
            output_dir=tmp_path_factory.mktemp(name), transformer=TR,
            building_features=buildings, road_flatten=True,
        )
        out[name] = (before, buildings, result)
    return out


def _plane_dem() -> bytes:
    """The pipeline's ground: a plane falling east and south, as a GeoTIFF."""
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    margin = 0.004
    west, north = BBOX["west"] - margin, BBOX["north"] + margin
    east, south = BBOX["east"] + margin, BBOX["south"] - margin
    step = 0.00005
    w, h = int(round((east - west) / step)), int(round((north - south) / step))
    lon = west + (np.arange(w) + 0.5) * step
    lat = north - (np.arange(h) + 0.5) * step
    arr = (200.0 - (lon[None, :] - west) * 57_000.0 * 0.01
           + (lat[:, None] - south) * 111_000.0 * 0.01).astype(np.float32)
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=h, width=w, count=1, dtype="float32",
            transform=from_origin(west, north, step, step), crs="EPSG:4326",
        ) as ds:
            ds.write(arr, 1)
        return mem.read()


class TestBelowAPondInTheHeightmapStep:
    """A house on the falling ground just east of a pond, 3 m from its ring
    and wholly outside it: below the pond's level."""

    @pytest.fixture(scope="class")
    def runs(self, tmp_path_factory):
        pytest.importorskip("rasterio")
        from services.map_generator import step_generate_heightmap, step_resolve_building_overlaps

        dem = _plane_dem()
        pond = rect(640.0, 560.0, 720.0, 640.0)
        out = {}
        for name, dams in (
            ("no_dam", None),
            ("dam", _dam(721.0, 560.0, 640.0)),
            ("far_dam", _dam(800.0, 560.0, 640.0)),
        ):
            buildings = extract_building_features(_fc(_building(725.0, 596.0, osm_id="below")), "SE")
            step_resolve_building_overlaps(buildings, TR)
            box = _box(buildings["buildings"][0])
            result = step_generate_heightmap(
                dem_bytes=dem, osm_data={"roads": None, "water": _fc(_lake(pond, "pond")), "dams": dams},
                target_size=N, target_resolution=CELL,
                output_dir=tmp_path_factory.mktemp(name), transformer=TR,
                building_features=buildings, road_flatten=True,
            )
            out[name] = (box, _ids(buildings["buildings"]), result)
        return out

    def test_the_house_is_outside_the_ring_and_within_reach(self, runs):
        box, _, _ = runs["no_dam"]
        (ring,) = written_rings(_fc(_lake(rect(640.0, 560.0, 720.0, 640.0), "pond")), TR, CELL)["lake"]
        assert not ring.intersects(box) and ring.distance(box) <= BUILDING_LAKE_REACH_M

    def test_it_goes(self, runs):
        _, kept, result = runs["no_dam"]
        assert kept == [] and result["_buildings_in_water"]["dropped_by_water"] == {"lake": 1}

    def test_at_a_dam_it_stays(self, runs):
        _, kept, result = runs["dam"]
        assert kept == ["below"] and result["_buildings_in_water"]["dropped"] == 0

    def test_a_dam_far_off_changes_nothing(self, runs):
        box, kept, _ = runs["far_dam"]
        assert box.bounds[2] + DAM_POWER_BUILDING_CLEAR_M < 800.0 and kept == []


def _plan(result, gap=True):
    return plan_river_water(
        result["_river_profiles"], result["_elevation_array"], SIZE,
        lake_level=result.get("_lake_level"),
        river_area_level=result.get("_river_area_level"),
        sea_mask=result.get("_sea_mask"),
        building_gap_mask=result.get("_stream_gap_mask") if gap else None,
    )


class TestTheHeightmapStep:
    def test_every_building_reaches_the_step(self, pipeline):
        (before, _), _, result = pipeline["hall"]
        assert sorted(before) == sorted(
            ["on_stream", "shed", "dry", "in_pond", "at_pond", "wet_named", "plain"])
        assert result["_buildings_in_water"] is not None

    def test_the_wet_ones_go_and_the_dry_ones_stay(self, pipeline):
        _, buildings, result = pipeline["hall"]
        kept = set(_ids(buildings["buildings"]))
        assert {"shed", "in_pond", "wet_named"}.isdisjoint(kept)
        assert {"dry", "at_pond"} <= kept
        stats = result["_buildings_in_water"]
        assert stats["dropped"] == 3 and stats["considered"] == 6
        assert stats["dropped_by_water"] == {"lake": 2, "ribbon": 1}
        assert buildings["stats"]["in_water"] is stats
        assert buildings["stats"]["total"] == len(buildings["buildings"])

    def test_the_hall_on_the_stream_stays(self, pipeline):
        _, buildings, result = pipeline["hall"]
        assert "on_stream" in _ids(buildings["buildings"])
        assert result["_stream_gap_mask"] is not None and result["_stream_gap_mask"].any()

    def test_a_building_under_the_size_on_the_same_spot_goes(self, pipeline):
        (_, before), buildings, result = pipeline["small"]
        assert "on_stream" in before and "on_stream" not in _ids(buildings["buildings"])
        # (The named house in the pond is over the size; this one is not.)
        row, col = N - 1 - int(STREAM_Z / CELL), int(300.0 / CELL)
        assert not result["_stream_gap_mask"][row, col]
        assert pipeline["hall"][2]["_stream_gap_mask"][row, col]
        assert result["_buildings_in_water"]["dropped"] == 4

    def test_the_stream_is_dry_under_the_hall(self, pipeline):
        _, buildings, result = pipeline["hall"]
        hall = next(b for b in buildings["buildings"] if b["osm_id"] == "on_stream")
        # The gap is read at a sample's nearest vertex, so the water may end
        # up to half a cell inside it (#684: the carve and the gap share the
        # vertex rule; the carve's old half-cell shift hid this).
        zone = _box(hall).buffer(stream_water_half_width_m(CELL) - 0.5 * CELL - 0.05)
        stretches, stats = _plan(result)
        assert stretches and stats["dry_km"]["building"] > 0.02
        points = [Point(p[0], p[2]) for st in stretches for p in st.points]
        assert len(points) > 40 and not any(zone.contains(p) for p in points)
        # The water runs on both sides of it.
        xs = [p.x for p in points]
        assert min(xs) < zone.bounds[0] - 20.0 and max(xs) > zone.bounds[2] + 20.0

    def test_the_stream_has_water_there_without_the_hall(self, pipeline):
        """Guard: on the same spot, with no large building, the water runs
        through."""
        _, _, result = pipeline["small"]
        stretches, stats = _plan(result)
        assert stats["dry_km"]["building"] == 0.0
        assert any(
            min(p[0] for p in st.points) < 290.0 and max(p[0] for p in st.points) > 310.0
            for st in stretches
        )

    def test_the_neighbour_of_the_wet_house_is_back(self, pipeline):
        (before, after_overlap), buildings, result = pipeline["hall"]
        # The overlap pass dropped it for the named house.
        assert "plain" in before and "plain" not in after_overlap
        assert "wet_named" in after_overlap
        kept = _ids(buildings["buildings"])
        assert "plain" in kept and "wet_named" not in kept
        assert result["_buildings_in_water"]["readmitted"] == 1

    def test_the_eviction_list_does_not_outlive_the_step(self, pipeline):
        for _, buildings, _ in pipeline.values():
            assert "overlap_evicted" not in buildings

    def test_the_order_in_the_step(self):
        import inspect

        from services import heightmap_generator, map_generator

        source = inspect.getsource(heightmap_generator.generate_heightmap)
        carve = source.index("_carve_flowing_water_step(")
        gap = source.index("_stream_gap_step(")
        dams = source.index("_raise_dams_step(")
        wet = source.index("_skip_wet_buildings_step(")
        bed = source.index("_road_bed_step(")
        pads = source.index("_seat_buildings_step(")
        assert gap < carve < dams < wet < bed < pads
        assert source.count("stream_gap_mask=stream_gap,") == 1
        assert "building_gap_mask=heightmap_result.get(\"_stream_gap_mask\")" in inspect.getsource(
            map_generator.step_plan_river_water)


class TestTheEvictionListAndTheDemRetry:
    """``step_generate_heightmap`` is run a second time, on another DEM, when
    the first one comes back truncated. The second run needs the list."""

    @staticmethod
    def _run(monkeypatch, error):
        from services import heightmap_generator, map_generator

        def fail(**_):
            raise error

        monkeypatch.setattr(heightmap_generator, "generate_heightmap", fail)
        features = {"buildings": [], "stats": {}, "overlap_evicted": [("a", "b")]}
        with pytest.raises(type(error)):
            map_generator.step_generate_heightmap(
                dem_bytes=b"", osm_data={}, target_size=N, target_resolution=CELL,
                output_dir=None, transformer=TR, building_features=features,
            )
        return features

    def test_a_truncated_dem_keeps_the_list_for_the_retry(self, monkeypatch):
        from services.heightmap_generator import ElevationTruncatedError

        features = self._run(monkeypatch, ElevationTruncatedError("cut"))
        assert features["overlap_evicted"] == [("a", "b")]

    def test_any_other_failure_drops_it(self, monkeypatch):
        assert "overlap_evicted" not in self._run(monkeypatch, RuntimeError("no"))


class TestTheGuide:
    def test_the_summary_and_the_guide_count_them(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.features = {"buildings_in_water": {"dropped": 3, "max_share": 0.05, "readmitted": 2}}
        note = guide._buildings_in_water_note()
        assert "3 building(s) were skipped" in note and "5%" in note
        assert "2 building(s) that had been skipped" in note
        guide.features = {"buildings_in_water": {"dropped": 3, "max_share": 0.05, "readmitted": 0}}
        assert "placed after all" not in guide._buildings_in_water_note()
        guide.features = {"buildings_in_water": {"dropped": 0, "max_share": 0.05}}
        assert guide._buildings_in_water_note() == ""
        guide.features = {}
        assert guide._buildings_in_water_note() == ""


class TestTheLevelFieldInTiles:
    """``WrittenWater.level`` (the nearest levelled vertex's level, no
    further off than a ring lies outside its water) is looked for tile by
    tile. It is the field of one distance transform over the whole map."""

    @staticmethod
    def _whole(lake_level, river_area_level, cell):
        """The field as ``WrittenWater`` worked it out before."""
        from scipy import ndimage

        from config.rivers import RIVER_AREA_RING_BUFFER_M

        shape = np.shape(lake_level)
        finite = np.zeros(shape, dtype=bool)
        levels = np.full(shape, np.nan)
        for raster in (river_area_level, lake_level):
            here = np.isfinite(raster)
            levels[here] = np.asarray(raster, dtype=np.float64)[here]
            finite |= here
        reach = max(lake_ring_buffer_m(cell) + LAKE_RING_CLOSE_M, RIVER_AREA_RING_BUFFER_M + cell) + cell
        dist, (ir, ic) = ndimage.distance_transform_edt(~finite, return_indices=True)
        field = levels[ir, ic]
        field[dist * cell > reach] = np.nan
        return field

    @pytest.mark.parametrize("tile", [24, 100, 512])
    def test_the_whole_maps_field(self, monkeypatch, tile):
        from services.utils import tiles

        rng = np.random.default_rng(3)
        lakes, lake_level = [], np.full((N, N), np.nan)
        for k in range(14):
            x, z = rng.uniform(80.0, 940.0, 2)
            lake = Point(x, z).buffer(float(rng.uniform(8.0, 60.0)), quad_segs=3)
            lakes.append(lake)
            here = np.isfinite(_level_raster(lake))
            lake_level[here] = LEVEL + k * 0.5
        # Level steps on a whole-number grid: vertices with two nearest.
        lake_level[100:140:4, 300:340:4] = LEVEL + 20.0
        lake_level[101:140:4, 301:340:4] = LEVEL + 21.0
        river = rect(0.0, 500.0, 1024.0, 520.0)
        river_level = _level_raster(river, LEVEL - 3.0)
        features = _fc(*[_lake(lake) for lake in lakes], _lake(river, "river"))

        monkeypatch.setattr(tiles, "EDT_TILE", tile)
        water = WrittenWater(_flat(LEVEL), TR, CELL, water_features=features,
                             lake_level=lake_level, river_area_level=river_level)
        want = self._whole(lake_level, river_level, CELL)
        known = np.isfinite(want)
        assert known.sum() > 5000 and (~known).sum() > 50000                    # near and far
        assert (known & ~np.isfinite(lake_level) & ~np.isfinite(river_level)).sum() > 1000   # round the water
        assert len(np.unique(want[known])) >= 14
        assert water.level.dtype == want.dtype and water.level.shape == want.shape
        np.testing.assert_array_equal(np.isfinite(water.level), known)
        assert water.level.tobytes() == want.tobytes()
