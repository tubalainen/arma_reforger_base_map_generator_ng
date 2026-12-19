"""#602: a river drawn only as an area gets a centre line.

Svartån at Garphyttan (map SE_59N_15E): Lantmäteriet Hydrografi maps it as
two WatercoursePolygons with no WatercourseLine through them. The river water
(#569) runs along lines, so it had no water, and the heightmap levelled the
area on its own low ground (``areas_without_line``).
"""

from __future__ import annotations

import asyncio
import json
import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, shape

from services.river_area_centrelines import (
    FLOWING_AREA_TYPES,
    add_area_centrelines,
    join_tributaries_to_area_lines,
)

# A map ~2 km across at Garphyttan's latitude.
LAT0, LON0 = 59.23, 14.90
KX = 111_320.0 * math.cos(math.radians(LAT0))
KY = 110_540.0
BBOX = (LON0 - 1000 / KX, LAT0 - 1000 / KY, LON0 + 1000 / KX, LAT0 + 1000 / KY)


def _deg(x, y):
    return [LON0 + x / KX, LAT0 + y / KY]


def _m(lon, lat):
    return ((lon - LON0) * KX, (lat - LAT0) * KY)


# The river's course in metres: a bend, west to east, 1.6 km.
COURSE = LineString([(-800, -200), (-300, 100), (200, 50), (800, 300)])
STRIP = COURSE.buffer(15.0, cap_style="flat")  # 30 m wide


def _area(poly: Polygon, water_type="river", name="", fid=1):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon",
                     "coordinates": [[_deg(x, y) for x, y in poly.exterior.coords]]},
        "properties": {"osm_id": fid, "water_type": water_type, "name": name,
                       "natural": "water", "waterway": "", "intermittent": "no"},
    }


def _line(line: LineString, water_type="stream", fid=10):
    return {
        "type": "Feature",
        "geometry": {"type": "LineString", "coordinates": [_deg(x, y) for x, y in line.coords]},
        "properties": {"osm_id": fid, "water_type": water_type, "name": "",
                       "natural": "", "waterway": water_type, "intermittent": "no"},
    }


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _drawn(water):
    return [f for f in water["features"] if f["properties"].get("centreline_of_area")]


def _metric(feature):
    return LineString([_m(*c) for c in feature["geometry"]["coordinates"]])


class TestAreaWithNoLine:
    def test_the_fixture_has_no_line(self):
        # Presence first: one river area, no line at all.
        water = _fc(_area(STRIP, name="Svartån"))
        assert [f["geometry"]["type"] for f in water["features"]] == ["Polygon"]

    def test_it_gets_one_centre_line_along_the_river(self):
        water = _fc(_area(STRIP, name="Svartån"))
        stats = add_area_centrelines(water, BBOX)
        assert stats["areas"] == 1 and stats["added"] == 1 and stats["with_line"] == 0
        [line] = _drawn(water)
        props = line["properties"]
        assert props["water_type"] == "river" and props["waterway"] == "river"
        assert props["name"] == "Svartån" and props["intermittent"] == "no"
        assert props["osm_id"] < 0
        centre = _metric(line)
        # Along the middle of the strip, end to end.
        assert centre.length == pytest.approx(COURSE.length, rel=0.05)
        samples = [centre.interpolate(t, normalized=True) for t in np.linspace(0.05, 0.95, 19)]
        assert max(COURSE.distance(p) for p in samples) < 3.0
        ends = {tuple(round(v) for v in centre.coords[0]), tuple(round(v) for v in centre.coords[-1])}
        assert min(Point(e).distance(Point(COURSE.coords[0])) for e in ends) < 5.0
        assert min(Point(e).distance(Point(COURSE.coords[-1])) for e in ends) < 5.0

    def test_two_copies_of_one_river_get_one_line(self):
        # Hydrografi and Marktäcke both map it; the copies differ a little.
        copy = COURSE.buffer(14.0, cap_style="flat")
        water = _fc(_area(STRIP, fid=1), _area(copy, fid="9293546"))
        stats = add_area_centrelines(water, BBOX)
        assert stats["added"] == 1 and len(_drawn(water)) == 1

    def test_a_canal_area_gets_a_canal_and_rapids_a_river(self):
        for area_type, line_type in (("canal", "canal"), ("rapids", "river")):
            water = _fc(_area(STRIP, water_type=area_type))
            add_area_centrelines(water, BBOX)
            [line] = _drawn(water)
            assert line["properties"]["water_type"] == line_type

    def test_a_ditch_through_it_is_not_its_line(self):
        water = _fc(_area(STRIP), _line(COURSE, water_type="ditch"))
        assert add_area_centrelines(water, BBOX)["added"] == 1

    def test_only_the_part_on_the_map_is_drawn(self):
        long = LineString([(-3000, 0), (3000, 0)])
        water = _fc(_area(long.buffer(15.0, cap_style="flat")))
        add_area_centrelines(water, BBOX)
        [line] = _drawn(water)
        assert _metric(line).length < 2000 + 2 * 100 + 10


class TestNothingNew:
    def test_an_area_a_line_runs_through_keeps_it(self):
        # The guard: OSM's waterway=river inside its water=river area.
        water = _fc(_area(STRIP), _line(COURSE, water_type="river"))
        stats = add_area_centrelines(water, BBOX)
        assert stats["areas"] == 1 and stats["with_line"] == 1 and stats["added"] == 0
        assert len(water["features"]) == 2

    def test_a_line_a_little_off_the_area_still_counts(self):
        off = LineString([(x, y + 3.0) for x, y in COURSE.coords])
        water = _fc(_area(STRIP), _line(off, water_type="stream"))
        assert add_area_centrelines(water, BBOX)["added"] == 0

    def test_a_tributary_ending_at_the_area_does_not(self):
        trib = LineString([(-300, 600), (-300, 110)])
        water = _fc(_area(STRIP), _line(trib, water_type="stream"))
        assert add_area_centrelines(water, BBOX)["added"] == 1

    def test_lakes_and_wetlands_get_no_line(self):
        lake = _area(Point(0, 0).buffer(200), water_type="lake")
        wet = _area(Point(500, 500).buffer(100), water_type="wetland")
        water = _fc(lake, wet)
        assert add_area_centrelines(water, BBOX) == {
            "areas": 0, "with_line": 0, "added": 0, "km": 0.0,
        }
        assert len(water["features"]) == 2

    def test_no_water(self):
        assert add_area_centrelines(None, BBOX)["added"] == 0
        assert add_area_centrelines(_fc(), BBOX)["added"] == 0


def test_the_area_types_are_the_heightmaps():
    from services.heightmap_generator import FLOWING_AREA_TYPES as HEIGHTMAP_TYPES
    assert FLOWING_AREA_TYPES == HEIGHTMAP_TYPES


def test_the_heightmap_carves_the_area_along_the_new_line():
    """End to end with the carve: before, the area had no line and was
    levelled on its own ground; with the drawn line it follows its profile,
    and the line is a carved profile the river water is written from."""
    from services.heightmap_generator import carve_flowing_water

    cell = 2.0
    n = 400  # 800 m: the strip's middle part, sloping 1 m per 100 m eastwards
    half = n * cell / 2
    bbox_m = (-half, -half, half, half)
    course = LineString([(-half - 50, 0), (half + 50, 0)])
    strip = course.buffer(15.0, cap_style="flat")
    cols = np.arange(n)
    x_m = -half + (cols + 0.5) * cell
    ground = np.repeat((20.0 - x_m * 0.01)[None, :], n, axis=0)

    def projected(fc):
        # Back to the carve's projected metres (it reads x, y as given).
        out = []
        for f in fc["features"]:
            g = shape(f["geometry"])
            coords = (
                [[list(_m(*c)) for c in g.exterior.coords]] if g.geom_type == "Polygon"
                else [list(_m(*c)) for c in g.coords]
            )
            out.append({"type": "Feature", "properties": f["properties"],
                        "geometry": {"type": f["geometry"]["type"], "coordinates": coords}})
        return {"type": "FeatureCollection", "features": out}

    water = _fc(_area(strip))
    _, before = carve_flowing_water(ground, projected(water), bbox_m, cell)
    assert before["areas"] == 1 and before["areas_without_line"] == 1

    add_area_centrelines(water, BBOX)
    profiles: list = []
    out, after = carve_flowing_water(ground, projected(water), bbox_m, cell, profiles_out=profiles)
    assert after["areas"] == 1 and after["areas_without_line"] == 0
    assert [p["water_type"] for p in profiles] == ["river"]
    # The water level falls along the river, 8 m over the map.
    level = profiles[0]["level"]
    assert abs(float(level[0]) - float(level[-1])) > 5.0
    # Never above the ground it was cut from.
    assert np.all(out <= ground + 1e-9)


def test_the_fetch_step_adds_the_line_and_rewrites_osm_water(tmp_path):
    from services.map_generator import _add_river_area_centrelines

    class Job:
        def __init__(self):
            self.logs = []

        def add_log(self, msg, *a, **k):
            self.logs.append(msg)

    result = {"water": _fc(_area(STRIP))}
    job = Job()
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, job))
    assert len(_drawn(result["water"])) == 1
    written = json.loads((tmp_path / "osm_water.geojson").read_text())
    assert len(_drawn(written)) == 1
    assert any("centre line" in m for m in job.logs)


def test_the_fetch_step_never_fails_the_job(tmp_path, monkeypatch):
    import services.river_area_centrelines as mod
    from services.map_generator import _add_river_area_centrelines

    def boom(*a, **k):
        raise RuntimeError("medial axis")

    monkeypatch.setattr(mod, "add_area_centrelines", boom)
    result = {"water": _fc(_area(STRIP))}
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, None))
    assert len(result["water"]["features"]) == 1
    assert not (tmp_path / "osm_water.geojson").exists()


class TestTributariesJoinTheAreasLine:
    """#626: Hydrografi ends a tributary at the river polygon's outline;
    it is carried on to the line through the area, which gets a node."""

    # The strip's upper edge at x = 500 is about y = 191; its centre 175.
    TRIB = LineString([(520, 420), (500, 192)])

    def _joined(self, *extra, trib=None):
        water = _fc(_area(STRIP), _line(trib or self.TRIB), *extra)
        add_area_centrelines(water, BBOX)
        stats = join_tributaries_to_area_lines(water, BBOX)
        return water, stats

    def test_the_fixture_ends_at_the_outline(self):
        end = Point(self.TRIB.coords[-1])
        assert STRIP.exterior.distance(end) < 3.0
        assert 10.0 < COURSE.distance(end) < 20.0

    def test_the_end_is_carried_on_to_the_centre_line(self):
        water, stats = self._joined()
        assert stats["joined"] == 1 and 10.0 < stats["m"] < 20.0
        centre = _metric(_drawn(water)[0])
        trib = _metric(water["features"][1])
        assert len(trib.coords) == len(self.TRIB.coords) + 1
        assert centre.distance(Point(trib.coords[-1])) < 0.05
        # The rest of the line is untouched.
        assert LineString(trib.coords[:-1]).hausdorff_distance(self.TRIB) < 0.05

    def test_the_centre_line_gets_one_node_there(self):
        before = _fc(_area(STRIP))
        add_area_centrelines(before, BBOX)
        n = len(_drawn(before)[0]["geometry"]["coordinates"])
        water, _ = self._joined()
        centre = _drawn(water)[0]
        assert len(centre["geometry"]["coordinates"]) == n + 1
        end = Point(_metric(water["features"][1]).coords[-1])
        assert min(Point(c).distance(end) for c in _metric(centre).coords) < 0.05
        # A node on the line: its course is the same.
        assert _metric(centre).hausdorff_distance(_metric(_drawn(before)[0])) < 0.05

    def test_a_line_that_starts_at_the_area_is_joined_at_its_start(self):
        water, stats = self._joined(trib=LineString(list(self.TRIB.coords)[::-1]))
        assert stats["joined"] == 1
        trib = _metric(water["features"][1])
        assert _metric(_drawn(water)[0]).distance(Point(trib.coords[0])) < 0.05

    def test_a_line_from_one_river_area_to_another_is_left_alone(self):
        """SE_59N_15E at (2890, 152): the spillway round a dam, from the
        pond above it to the river below. Carried on to the pond's line it
        cut a 3 m channel into the dam's upstream face."""
        other = STRIP.__class__([(480, 300), (540, 300), (540, 340), (480, 340)])
        spill = LineString([(500, 192), (510, 300)])
        water, stats = self._joined(_area(other), trib=spill)
        assert stats["joined"] == 0 and stats["between_areas"] >= 1
        assert len(water["features"][1]["geometry"]["coordinates"]) == 2
        # Presence: the same line ending on dry land is joined.
        _, stats = self._joined(trib=spill)
        assert stats["joined"] == 1

    def test_an_osm_style_join_is_left_alone(self):
        """The tributary already ends on the line through the area."""
        through = _line(COURSE, water_type="river", fid=20)
        node = COURSE.interpolate(COURSE.project(Point(500, 175)))
        trib = _line(LineString([(520, 420), (node.x, node.y)]), fid=21)
        water = _fc(_area(STRIP), through, trib)
        before = json.dumps(water)
        assert join_tributaries_to_area_lines(water, BBOX)["joined"] == 0
        assert json.dumps(water) == before

    def test_a_mapped_line_through_the_area_is_joined_to(self):
        through = _line(COURSE, water_type="river", fid=20)
        water = _fc(_area(STRIP), through, _line(self.TRIB))
        assert join_tributaries_to_area_lines(water, BBOX)["joined"] == 1
        assert _metric(through).distance(Point(_metric(water["features"][2]).coords[-1])) < 0.05
        assert len(through["geometry"]["coordinates"]) == len(COURSE.coords) + 1

    def test_a_stream_that_ends_short_of_the_area_is_not(self):
        water, stats = self._joined(trib=LineString([(520, 420), (505, 230)]))
        assert stats["joined"] == 0

    def test_no_way_round_a_headland(self):
        """The straight way to the line leaves the area: not joined."""
        bay = STRIP.union(Polygon([(480, 191), (520, 191), (560, 260), (540, 262)]))
        trib = LineString([(600, 400), (552, 258)])
        water = _fc(_area(bay), _line(COURSE, water_type="river", fid=20), _line(trib))
        stats = join_tributaries_to_area_lines(water, BBOX)
        assert stats == {"joined": 0, "m": 0.0, "blocked": 1, "between_areas": 0}

    def test_no_areas_or_no_lines(self):
        assert join_tributaries_to_area_lines(_fc(_line(self.TRIB)), BBOX)["joined"] == 0
        assert join_tributaries_to_area_lines(_fc(_area(STRIP)), BBOX)["joined"] == 0
        assert join_tributaries_to_area_lines(None, BBOX)["joined"] == 0


def test_the_fetch_step_joins_and_rewrites_osm_water(tmp_path):
    from services.map_generator import _add_river_area_centrelines

    class Job:
        def __init__(self):
            self.logs = []

        def add_log(self, msg, *a, **k):
            self.logs.append(msg)

    through = _line(COURSE, water_type="river", fid=20)
    result = {"water": _fc(_area(STRIP), through, _line(TestTributariesJoinTheAreasLine.TRIB))}
    job = Job()
    bbox = dict(zip(("west", "south", "east", "north"), BBOX))
    asyncio.run(_add_river_area_centrelines(result, bbox, tmp_path, job))
    written = json.loads((tmp_path / "osm_water.geojson").read_text())
    assert written["features"][2]["properties"]["joined_to_area_line"] is True
    assert any("joined" in m for m in job.logs)

