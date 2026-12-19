"""Issue #622: buildings stood in water.

The water reaches as far as the water layer writes it (a lake's ring, a
river area's ring, a stream's ribbon), and the building is its placed prefab
box, not its mapped footprint. A building with more than 5 % of that box in
the water is skipped before the overlap pass and the heightmap (owner,
2026-12-19). Every test that asserts a building is gone first asserts that
it is there without the pass, and that the same building a little further
from the water stays.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from shapely.geometry import Polygon, box as rect  # noqa: E402

from config.buildings import BUILDING_WATER_MAX_SHARE  # noqa: E402
from config.lakes import lake_ring_buffer_m  # noqa: E402
from config.rivers import RIVER_AREA_RING_BUFFER_M  # noqa: E402
from services.building_overlap import placed_box  # noqa: E402
from services.building_water import skip_buildings_in_water, written_water  # noqa: E402
from services.coordinate_transformer import CoordinateTransformer  # noqa: E402
from services.feature_extractor import extract_building_features  # noqa: E402
from services.map_generator import (  # noqa: E402
    step_resolve_building_overlaps,
    step_skip_buildings_in_water,
)
from services.river_water import stream_water_half_width_m  # noqa: E402

LAT0, LON0 = 59.217, 14.851
BBOX = {"south": LAT0, "north": LAT0 + 0.009, "west": LON0, "east": LON0 + 0.018}
CELL = 2.0
RING = lake_ring_buffer_m(CELL)


def _transformer() -> CoordinateTransformer:
    tr = CoordinateTransformer(bbox=BBOX, crs="EPSG:3006")
    tr.set_terrain_size((1024.0, 1024.0))
    return tr


TR = _transformer()


def _ll(x: float, z: float) -> list[float]:
    lon, lat = TR.local_to_wgs84(x, z)
    return [lon, lat]


def _ring(points) -> list[list[float]]:
    pts = [_ll(x, z) for x, z in points]
    return pts + [pts[0]]


def _building(x, z, w=10.0, d=8.0, osm_id=1, building_type="house"):
    """A w x d footprint with its south-west corner at local (x, z)."""
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [
            _ring([(x, z), (x + w, z), (x + w, z + d), (x, z + d)])]},
        "properties": {"osm_id": osm_id, "building_type": building_type, "height": 0, "name": ""},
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


def _water_west_of(box: Polygon, share: float, reach: float) -> Polygon:
    """A source polygon west of ``box`` whose written outline (``reach``
    metres outside it) covers exactly ``share`` of the box."""
    x0, z0, x1, z1 = box.bounds
    lo, hi = x0, x1
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        part = box.intersection(rect(x0 - 500.0, z0 - 200.0, mid, z1 + 200.0)).area / box.area
        lo, hi = (mid, hi) if part < share else (lo, mid)
    edge = 0.5 * (lo + hi)
    return rect(max(x0 - 300.0, 5.0), z0 - 60.0, edge - reach, z1 + 60.0)


def _ids(buildings) -> list:
    return [b["osm_id"] for b in buildings]


class TestTheFivePercentRule:
    def test_the_threshold_is_five_percent(self):
        assert BUILDING_WATER_MAX_SHARE == pytest.approx(0.05)

    @pytest.mark.parametrize("share,stays", [(0.04, True), (0.06, False), (0.50, False)])
    def test_four_percent_stays_six_goes(self, share, stays):
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        lake = _lake(_water_west_of(box, share, RING))
        # Guard: the fixture is what it says, measured on the written ring.
        water = written_water(_fc(lake), TR, CELL)
        (ring,) = water["lake"]
        assert ring.intersection(box).area / box.area == pytest.approx(share, abs=0.004)
        buildings = [building]
        stats = skip_buildings_in_water(buildings, _fc(lake), TR, CELL)
        assert (len(buildings) == 1) is stays
        assert stats["dropped"] == (0 if stays else 1)
        assert stats["considered"] == 1 and stats["max_share"] == BUILDING_WATER_MAX_SHARE
        if not stays:
            assert stats["dropped_by_water"] == {"lake": 1}
            assert stats["dropped_by_type"] == {building["building_type"]: 1}

    def test_a_dry_building_beside_a_lake_stays(self):
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        x0, z0, _, z1 = box.bounds
        # The source shoreline 0.5 m outside the ring's reach of the box.
        lake = _lake(rect(x0 - 300.0, z0 - 60.0, x0 - RING - 0.5, z1 + 60.0))
        buildings = [building]
        stats = skip_buildings_in_water(buildings, _fc(lake), TR, CELL)
        assert len(buildings) == 1 and stats["dropped"] == 0

    def test_the_prefab_box_decides_not_the_footprint(self):
        """The owner's garage: a 10.4 x 2.4 m footprint that is dry on the
        map, under a prefab box far wider than it."""
        (building,) = _extract(_building(500.0, 500.0, w=10.4, d=2.4, building_type="garage"))
        box = _box(building)
        foot = rect(500.0, 500.0, 510.4, 502.4)
        assert box.area > 1.5 * foot.area
        # Water from the north, up to 0.5 m short of the footprint.
        z_edge = 502.4 + 0.5
        lake = _lake(rect(400.0, z_edge + RING, 620.0, z_edge + RING + 80.0))
        (ring,) = written_water(_fc(lake), TR, CELL)["lake"]
        assert ring.intersection(foot).area == 0.0
        assert ring.intersection(box).area / box.area > BUILDING_WATER_MAX_SHARE
        buildings = [building]
        skip_buildings_in_water(buildings, _fc(lake), TR, CELL)
        assert buildings == []

    def test_a_real_boathouse_goes_too(self):
        (building,) = _extract(_building(500.0, 500.0, w=6.0, d=4.0, building_type="boathouse"))
        box = _box(building)
        lake = _lake(_water_west_of(box, 0.6, RING))
        buildings = [building]
        skip_buildings_in_water(buildings, _fc(lake), TR, CELL)
        assert buildings == []

    def test_an_island_is_land(self):
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        x0, z0, x1, z1 = box.bounds
        island = rect(x0 - RING - 1.0, z0 - RING - 1.0, x1 + RING + 1.0, z1 + RING + 1.0)
        lake = Polygon(rect(300.0, 300.0, 700.0, 700.0).exterior.coords,
                       [list(island.exterior.coords)])
        buildings = [building]
        stats = skip_buildings_in_water(buildings, _fc(_lake(lake)), TR, CELL)
        assert len(buildings) == 1 and stats["dropped"] == 0
        # Guard: without the island the same building is in the lake.
        skip_buildings_in_water(buildings, _fc(_lake(rect(300.0, 300.0, 700.0, 700.0))), TR, CELL)
        assert buildings == []


class TestEveryKindOfWrittenWater:
    def test_the_lake_ring_is_a_cell_and_a_metre_out(self):
        source = rect(300.0, 300.0, 400.0, 400.0)
        (ring,) = written_water(_fc(_lake(source)), TR, CELL)["lake"]
        assert RING == pytest.approx(3.0)
        assert ring.bounds == pytest.approx((300 - RING, 300 - RING, 400 + RING, 400 + RING), abs=0.02)

    def test_a_river_area_counts_with_its_own_ring(self):
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        reach = RIVER_AREA_RING_BUFFER_M + CELL
        for share, stays in ((0.04, True), (0.06, False)):
            area = _lake(_water_west_of(box, share, reach), water_type="river")
            buildings = [building]
            stats = skip_buildings_in_water(buildings, _fc(area), TR, CELL)
            assert (len(buildings) == 1) is stays, share
            if not stays:
                assert stats["dropped_by_water"] == {"river_area": 1}

    def test_a_stream_through_the_building_takes_it(self):
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        cx = box.centroid.x
        stream = _stream([(cx, 300.0), (cx, 700.0)])
        buildings = [building]
        stats = skip_buildings_in_water(buildings, _fc(stream), TR, CELL)
        assert buildings == [] and stats["dropped_by_water"] == {"ribbon": 1}

    def test_a_stream_is_as_wide_as_its_water(self):
        """The ribbon is the carve's channel (7.5 m of water at the median
        on SE_59N_15E's 2 m grid), not the 3 m of the stream's type."""
        half = stream_water_half_width_m(CELL)
        assert 3.0 <= half <= 4.5
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        x0 = box.bounds[0]
        width = box.bounds[2] - x0
        # The ribbon's edge 4 % and 6 % of the box's width inside it.
        for share, stays in ((0.04, True), (0.06, False)):
            line_x = x0 + share * width - half
            buildings = [building]
            skip_buildings_in_water(buildings, _fc(_stream([(line_x, 300.0), (line_x, 700.0)])), TR, CELL)
            assert (len(buildings) == 1) is stays, share

    def test_a_river_line_is_as_wide_as_its_type(self):
        (building,) = _extract(_building(500.0, 500.0))
        x0 = _box(building).bounds[0]
        near = _stream([(x0 - 6.0, 300.0), (x0 - 6.0, 700.0)], water_type="river")    # 15 m wide
        far = _stream([(x0 - 9.0, 300.0), (x0 - 9.0, 700.0)], water_type="river")
        buildings = [building]
        skip_buildings_in_water(buildings, _fc(far), TR, CELL)
        assert len(buildings) == 1
        skip_buildings_in_water(buildings, _fc(near), TR, CELL)
        assert buildings == []

    @pytest.mark.parametrize("line", [
        dict(water_type="ditch"), dict(water_type="drain"),
        dict(water_type="stream", intermittent="yes"),
        dict(water_type="stream", tunnel="culvert"),
    ])
    def test_a_line_without_water_takes_nothing(self, line):
        (building,) = _extract(_building(500.0, 500.0))
        cx = _box(building).centroid.x
        buildings = [building]
        stats = skip_buildings_in_water(buildings, _fc(_stream([(cx, 300.0), (cx, 700.0)], **line)), TR, CELL)
        assert len(buildings) == 1 and stats["dropped"] == 0

    def test_a_wetland_is_not_water(self):
        (building,) = _extract(_building(500.0, 500.0))
        bog = _lake(rect(300.0, 300.0, 700.0, 700.0), water_type="wetland")
        buildings = [building]
        assert skip_buildings_in_water(buildings, _fc(bog), TR, CELL)["dropped"] == 0
        assert len(buildings) == 1

    def test_lake_and_stream_add_up(self):
        """4 % in the lake and 4 % in the stream on the other side is 8 %."""
        (building,) = _extract(_building(500.0, 500.0))
        box = _box(building)
        x1 = box.bounds[2]
        width = x1 - box.bounds[0]
        half = stream_water_half_width_m(CELL)
        lake = _lake(_water_west_of(box, 0.04, RING))
        line_x = x1 - 0.04 * width + half
        stream = _stream([(line_x, 300.0), (line_x, 700.0)])
        for water, stays in ((_fc(lake), True), (_fc(stream), True), (_fc(lake, stream), False)):
            buildings = [building]
            skip_buildings_in_water(buildings, water, TR, CELL)
            assert (len(buildings) == 1) is stays


class TestThePipelineStep:
    def _features(self):
        """A garage in the pond, the house beside it that the garage's box
        overlaps, and a house far from any water."""
        buildings = _extract(
            _building(500.0, 500.0, w=7.0, d=8.0, osm_id="garage", building_type="garage"),
            _building(700.0, 700.0, osm_id="far"),
        )
        garage = next(b for b in buildings if b["osm_id"] == "garage")
        pond = _lake(_water_west_of(_box(garage), 0.5, RING))
        return {"buildings": buildings, "stats": {}}, _fc(pond)

    def test_the_wet_building_goes_and_is_counted(self):
        features, water = self._features()
        assert _ids(features["buildings"]) == ["garage", "far"]
        stats = step_skip_buildings_in_water(features, water, TR, CELL)
        assert _ids(features["buildings"]) == ["far"]
        assert features["stats"]["in_water"] is stats and stats["dropped"] == 1
        # The overlap pass then counts what is left.
        step_resolve_building_overlaps(features, TR)
        assert features["stats"]["total"] == 1

    def test_no_water_no_change(self):
        features, _ = self._features()
        stats = step_skip_buildings_in_water(features, _fc(), TR, CELL)
        assert stats["dropped"] == 0 and len(features["buildings"]) == 2
        assert step_skip_buildings_in_water(features, None, TR, CELL)["dropped"] == 0

    def test_a_wet_building_evicts_no_dry_neighbour(self):
        """Run after the overlap pass, a named garage in the water would
        first push the plain house beside it off the map and then go
        itself. The water pass runs first."""
        def scene():
            buildings = _extract(
                {**_building(500.0, 500.0, w=12.0, d=10.0),
                 "properties": {"osm_id": "wet", "building_type": "house", "height": 0,
                                "name": "Strandvillan"}},
                _building(511.0, 500.0, w=9.0, d=8.0, osm_id="dry", building_type="yes"),
            )
            wet = next(b for b in buildings if b["osm_id"] == "wet")
            dry = next(b for b in buildings if b["osm_id"] == "dry")
            shared = _box(wet).intersection(_box(dry)).area
            assert shared > 0.02 * min(_box(wet).area, _box(dry).area)
            # Water under the west third of the wet one only: the dry one's
            # box is clear of it.
            x0, z0, x1, z1 = _box(wet).bounds
            pond = _lake(rect(x0 - 100.0, z0 - 50.0, x0 + (x1 - x0) / 3.0 - RING, z1 + 50.0))
            (ring,) = written_water(_fc(pond), TR, CELL)["lake"]
            assert ring.intersection(_box(dry)).area == 0.0
            return {"buildings": buildings, "stats": {}}, _fc(pond)

        # Guard: the overlap pass alone keeps the named one and drops "dry".
        features, water = scene()
        step_resolve_building_overlaps(features, TR)
        assert _ids(features["buildings"]) == ["wet"]
        # The pipeline's order: water first.
        features, water = scene()
        step_skip_buildings_in_water(features, water, TR, CELL)
        step_resolve_building_overlaps(features, TR)
        assert _ids(features["buildings"]) == ["dry"]

    def test_generate_map_runs_it_before_the_overlap_pass(self):
        import inspect

        from services import map_generator

        source = inspect.getsource(map_generator)
        water = source.index("step_skip_buildings_in_water, building_features")
        overlap = source.index("step_resolve_building_overlaps, building_features")
        heightmap = source.index("# Step 4: Generate heightmap")
        assert water < overlap < heightmap

    def test_the_summary_and_the_guide_count_them(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator.__new__(SetupGuideGenerator)
        guide.features = {"buildings_in_water": {"dropped": 3, "max_share": 0.05}}
        note = guide._buildings_in_water_note()
        assert "3 building(s) were skipped" in note and "5%" in note
        guide.features = {"buildings_in_water": {"dropped": 0, "max_share": 0.05}}
        assert guide._buildings_in_water_note() == ""
        guide.features = {}
        assert guide._buildings_in_water_note() == ""
