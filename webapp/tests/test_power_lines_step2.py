"""Power lines step 2 (#369): substations, step-downs and junction poles.

Every rule is tested on a fixture that triggers it, next to a control that
differs only in the guarded condition (a substation 40 m away instead of 20,
a low-voltage line starting 20 m off the distribution line, a fourth line
from the other side of the yard)."""

import math

import pytest
from shapely.geometry import Point, box

from config.power_lines import (
    HV_02_POLE,
    HV_03_JUNCTION_LEFT,
    HV_03_JUNCTION_RIGHT,
    HV_03_POLE,
    HV_03_POLE_END,
    HV_03_POLE_END_STEP_DOWN,
    HV_03_POLE_JUNCTION,
    HV_03_STEP_DOWN_LV,
    KIOSK,
    KIOSK_HV_OUT,
    KIOSK_LV,
    LV_01_POLE,
    LV_01_POLE_JUNCTION,
    STATION_110KV,
)
from services import power_lines as pl
from tests.test_power_lines import (  # noqa: F401 - fixtures
    _fc,
    _generator,
    _line,
    _plan,
    _towers,
    flat,
    transformer,
)


def _sub_area(transformer, x0, z0, x1, z1, power="substation"):
    ring = [(x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0)]
    return {"type": "Feature", "properties": {"power": power, "voltage": "", "name": ""},
            "geometry": {"type": "Polygon",
                         "coordinates": [[list(transformer.local_to_wgs84(x, z)) for x, z in ring]]}}


def _node(transformer, x, z, power="substation"):
    return {"type": "Feature", "properties": {"power": power, "voltage": "", "name": ""},
            "geometry": {"type": "Point", "coordinates": list(transformer.local_to_wgs84(x, z))}}


def _dist(transformer, points):
    return _line(transformer, points, power="minor_line", voltage="22000")


def _lv(transformer, points):
    # A minor_line without a voltage and poles 35 m apart is low voltage.
    return _line(transformer, points, power="minor_line", voltage="")


def _world(pole, group):
    """World (x, y, z) of a placed pole's local slots."""
    x, y, z = pole["coords"]
    out = []
    for sx, sy, sz in group:
        dx, dz = pl._rot(pole["yaw"], sx, sz)
        out.append((x + dx, y + sy, z + dz))
    return out


def _ends(wire):
    ox, oy, oz = wire["coords"]
    a = [(ox + p[0], oy + p[1], oz + p[2]) for p, _ in wire["cables"]]
    b = [(ox + q[0], oy + q[1], oz + q[2]) for _, q in wire["cables"]]
    return a, b


def _on(points, slots, tol=0.001):
    return all(any(math.dist(p, s) <= tol for s in slots) for p in points)


def _wire_to(r, slots):
    """The wires with an end on all of ``slots`` (any order)."""
    out = []
    for w in r["wires"]:
        a, b = _ends(w)
        if _on(a, slots) or _on(b, slots):
            out.append(w)
    return out


def _at(r, x, z, tol=3.0):
    return [p for p in r["poles"] if math.dist((p["coords"][0], p["coords"][2]), (x, z)) <= tol]


# ---------------------------------------------------------------------------
# OSM
# ---------------------------------------------------------------------------

class TestOsm:
    def test_the_query_asks_for_substations_and_transformers(self):
        from services.osm_service import build_overpass_query

        q = build_overpass_query({"south": 61, "west": 10, "north": 61.1, "east": 10.1}, ["power"])
        assert 'way["power"="substation"];' in q
        assert 'node["power"~"^(substation|transformer)$"];' in q

    def test_stations_become_polygons_and_points(self):
        from services.osm_service import _process_power_elements

        ring = [{"lon": 10.0, "lat": 61.0}, {"lon": 10.001, "lat": 61.0},
                {"lon": 10.001, "lat": 61.001}, {"lon": 10.0, "lat": 61.0}]
        els = [
            {"type": "way", "id": 1, "tags": {"power": "substation", "voltage": "132000"}, "geometry": ring},
            {"type": "way", "id": 2, "tags": {"power": "substation"}, "geometry": ring[:3]},
            {"type": "node", "id": 3, "lon": 10.0, "lat": 61.0, "tags": {"power": "substation"}},
            {"type": "node", "id": 4, "lon": 10.0, "lat": 61.0, "tags": {"power": "transformer"}},
            {"type": "node", "id": 5, "lon": 10.0, "lat": 61.0, "tags": {"power": "tower"}},
        ]
        got = {f["properties"]["osm_id"]: f for f in _process_power_elements(els)}
        assert got[1]["geometry"]["type"] == "Polygon" and got[1]["properties"]["voltage"] == "132000"
        assert 2 not in got  # an open fence is not an area
        assert got[3]["geometry"]["type"] == "Point" and got[4]["properties"]["power"] == "transformer"
        assert 5 not in got  # a tower is a support, not a feature

    def test_only_lines_count_as_power_lines(self, transformer):
        from services.map_generator import powerlines_block
        from tests.test_power_lines import TestBlock

        job = TestBlock()._job()
        with_line = _fc(_line(transformer, _towers(200, 600, 100)), _node(transformer, 620, 1000))
        assert powerlines_block({"power": with_line}, job)["ways"] == 1
        only_station = _fc(_node(transformer, 620, 1000), _node(transformer, 700, 1000, "transformer"))
        assert powerlines_block({"power": only_station}, job)["detected"] is False


# ---------------------------------------------------------------------------
# Substations
# ---------------------------------------------------------------------------

YARD = (600.0, 980.0, 640.0, 1020.0)


class TestSubstations:
    def test_a_transmission_line_ends_on_the_110kv_gantry(self, transformer, flat):
        r = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)),
                  _sub_area(transformer, *YARD))
        stations = [p for p in r["poles"] if p["station"]]
        assert len(stations) == 1 and stations[0]["prefab"] is STATION_110KV
        st = stations[0]
        gantry = _world(st, STATION_110KV.slots)
        # The gantry stands on the line's end and faces the line.
        mid = (sum(g[0] for g in gantry) / 3, sum(g[2] for g in gantry) / 3)
        assert math.dist(mid, (600.0, 1000.0)) < 0.1
        assert st["coords"][0] > 600.0
        # The last span ends on the gantry; no pole stands where the line ended.
        assert len(_wire_to(r, gantry)) == 1
        assert not [p for p in _at(r, 600.0, 1000.0) if not p["station"]]
        s = r["stats"]["substations"]
        assert s == {"mapped": 1, "stations_110kv": 1, "kiosks": 0, "lines_connected": 1, "blocked": 0}
        # Stations are not counted as poles.
        assert r["stats"]["placed"] == 4

    def test_without_a_substation_the_line_ends_on_a_pole(self, transformer, flat):
        r = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)))
        assert not [p for p in r["poles"] if p["station"]]
        assert [p["prefab"] for p in _at(r, 600.0, 1000.0)] == [HV_02_POLE]
        assert r["stats"]["substations"]["mapped"] == 0

    @pytest.mark.parametrize("dx,expected", [(20.0, 1), (40.0, 0)])
    def test_a_distribution_line_ends_on_a_kiosk_near_a_substation_node(self, transformer, flat, dx, expected):
        r = _plan(transformer, flat, _dist(transformer, _towers(200, 400, 50)),
                  _node(transformer, 400.0 + dx, 1000.0))
        kiosks = [p for p in r["poles"] if p["station"] and p["prefab"] is KIOSK]
        assert len(kiosks) == expected
        if expected:
            assert len(_wire_to(r, _world(kiosks[0], KIOSK.slots))) == 1
            assert r["stats"]["substations"]["kiosks"] == 1
        else:
            assert [p["prefab"] for p in _at(r, 400.0, 1000.0)] == [HV_03_POLE_END]

    def test_a_second_line_from_the_gantry_side_shares_it(self, transformer, flat):
        west = _line(transformer, _towers(200, 600, 100))
        wnw = _line(transformer, [(200.0, 1100.0), (300.0, 1075.0), (400.0, 1050.0), (500.0, 1025.0),
                                  (600.0, 1000.0)])
        r = _plan(transformer, flat, west, wnw, _sub_area(transformer, *YARD))
        assert r["stats"]["substations"]["stations_110kv"] == 1
        assert r["stats"]["substations"]["lines_connected"] == 2
        st = next(p for p in r["poles"] if p["station"])
        assert len(_wire_to(r, _world(st, STATION_110KV.slots))) == 2

    def test_a_line_from_behind_the_yard_ends_on_its_own_pole_outside_it(self, transformer, flat):
        west = _line(transformer, _towers(200, 600, 100))
        # From the east, through the fence (640) to a portal (615) and an end
        # (605), both inside the yard the west line placed.
        east = _line(transformer, [(900.0, 1000.0), (800.0, 1000.0), (700.0, 1000.0), (640.0, 1000.0),
                                   (615.0, 1000.0), (605.0, 1000.0)])
        r = _plan(transformer, flat, west, east, _sub_area(transformer, *YARD))
        st = next(p for p in r["poles"] if p["station"])
        yard = pl._footprint(STATION_110KV, st["coords"][0], st["coords"][2], st["yaw"])
        inside = [p for p in r["poles"] if not p["station"] and yard.contains(Point(p["coords"][0], p["coords"][2]))]
        assert inside == []
        assert r["stats"]["substations"]["lines_connected"] == 1
        assert _at(r, 640.0, 1000.0, 0.5)

    def test_a_distribution_line_into_a_yard_stops_outside_it(self, transformer, flat):
        west = _line(transformer, _towers(200, 600, 100))
        north = _dist(transformer, [(610.0, 1200.0), (610.0, 1150.0), (610.0, 1100.0), (610.0, 1050.0),
                                    (610.0, 1005.0)])
        r = _plan(transformer, flat, west, north, _sub_area(transformer, *YARD))
        assert r["stats"]["substations"]["kiosks"] == 0
        assert [p["prefab"] for p in _at(r, 610.0, 1050.0, 0.5)] == [HV_03_POLE_END]
        assert not _at(r, 610.0, 1005.0, 0.5)

    def test_the_station_ground_is_kept_clear_of_trees(self, transformer, flat):
        r = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)),
                  _sub_area(transformer, *YARD))
        st = next(p for p in r["poles"] if p["station"])
        cuts = [g.buffer(half) for g, half in r["corridors"]]
        centre = Point(st["coords"][0], st["coords"][2])
        # The yard's far corner, 9 m beyond its origin, is off the line's corridor.
        far = Point(st["coords"][0] + 9.0, st["coords"][2] + 5.0)
        assert any(c.contains(centre) for c in cuts) and any(c.contains(far) for c in cuts)
        plain = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)))
        assert not any(g.buffer(h).contains(far) for g, h in plain["corridors"])

    def test_the_yard_is_laid_inside_a_long_fence(self, transformer, flat):
        # A 40 x 20 m fence along the line; a shed 1-5 m inside its west
        # edge stops the yard placed from the line's end, not the one laid
        # along the fence's long axis, centred.
        shed = box(601.0, 997.0, 605.0, 1003.0)
        r = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)),
                  _sub_area(transformer, 600.0, 990.0, 640.0, 1010.0), keep_out=[shed])
        st = [p for p in r["poles"] if p["station"]]
        assert len(st) == 1 and st[0]["prefab"] is STATION_110KV
        gantry = _world(st[0], STATION_110KV.slots)
        mid = (sum(g[0] for g in gantry) / 3, sum(g[2] for g in gantry) / 3)
        assert mid[0] == pytest.approx(620.0 - 10.65, abs=0.2) and mid[1] == pytest.approx(1000.0, abs=0.2)
        assert len(_wire_to(r, gantry)) == 1
        # Without the fence's shape (a node) only the end placement is tried.
        r2 = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)),
                   _node(transformer, 620.0, 1000.0), keep_out=[shed])
        assert not [p for p in r2["poles"] if p["station"]]
        assert r2["stats"]["substations"]["blocked"] == 1

    def test_a_station_on_a_building_is_not_placed(self, transformer, flat):
        house = box(608.0, 995.0, 614.0, 1005.0)
        r = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)),
                  _sub_area(transformer, *YARD), keep_out=[house])
        assert not [p for p in r["poles"] if p["station"]]
        assert r["stats"]["substations"]["blocked"] == 1
        assert [p["prefab"] for p in _at(r, 600.0, 1000.0)] == [HV_02_POLE]


# ---------------------------------------------------------------------------
# Step-downs
# ---------------------------------------------------------------------------

LV_NORTH = [(600.0, 1000.0 + 35.0 * k) for k in range(5)]


class TestStepDowns:
    def test_a_distribution_end_with_an_lv_line_is_a_step_down_pole(self, transformer, flat):
        r = _plan(transformer, flat, _dist(transformer, _towers(200, 600, 50)), _lv(transformer, LV_NORTH))
        here = _at(r, 600.0, 1000.0)
        assert [p["prefab"] for p in here] == [HV_03_POLE_END_STEP_DOWN]
        lv_slot = _world(here[0], HV_03_STEP_DOWN_LV)
        lv_wire = _wire_to(r, lv_slot)
        assert len(lv_wire) == 1 and lv_wire[0]["family"] == "lv"
        assert r["stats"]["step_downs"]["end_pole"] == 1

    def test_an_lv_line_starting_off_the_line_keeps_its_own_end_pole(self, transformer, flat):
        lv = [(600.0, 1020.0 + 35.0 * k) for k in range(5)]
        r = _plan(transformer, flat, _dist(transformer, _towers(200, 600, 50)), _lv(transformer, lv))
        assert [p["prefab"] for p in _at(r, 600.0, 1000.0)] == [HV_03_POLE_END]
        assert _at(r, 600.0, 1020.0, 0.5)
        assert r["stats"]["step_downs"] == {"end_pole": 0, "kiosk": 0, "substation": 0, "skipped": 0}

    def test_a_passing_distribution_line_gets_a_kiosk(self, transformer, flat):
        r = _plan(transformer, flat, _dist(transformer, _towers(400, 800, 50)), _lv(transformer, LV_NORTH))
        here = _at(r, 600.0, 1000.0)
        assert [p["prefab"] for p in here] == [KIOSK]
        k = here[0]
        assert len(_wire_to(r, _world(k, KIOSK.slots))) == 1
        assert len(_wire_to(r, _world(k, KIOSK_HV_OUT))) == 1
        assert len(_wire_to(r, _world(k, KIOSK_LV))) == 1
        assert r["stats"]["step_downs"]["kiosk"] == 1

    def test_a_kiosk_that_would_hit_a_road_is_skipped(self, transformer, flat):
        road = box(601.5, 995.0, 602.5, 1005.0)
        r = _plan(transformer, flat, _dist(transformer, _towers(400, 800, 50)), _lv(transformer, LV_NORTH),
                  keep_out=[road])
        assert HV_03_POLE in [p["prefab"] for p in _at(r, 600.0, 1000.0)]
        assert KIOSK not in [p["prefab"] for p in r["poles"]]
        assert r["stats"]["step_downs"]["skipped"] == 1

    def test_an_lv_line_at_a_substation_kiosk_takes_its_lv_slot(self, transformer, flat):
        r = _plan(transformer, flat, _dist(transformer, _towers(200, 400, 50)), _node(transformer, 420.0, 1000.0),
                  _lv(transformer, [(400.0, 1000.0 + 35.0 * k) for k in range(5)]))
        k = next(p for p in r["poles"] if p["station"])
        assert len(_wire_to(r, _world(k, KIOSK_LV))) == 1
        assert r["stats"]["step_downs"]["substation"] == 1


# ---------------------------------------------------------------------------
# Junctions
# ---------------------------------------------------------------------------

class TestJunctions:
    def test_three_lv_lines_meet_on_a_junction_pole(self, transformer, flat):
        west = _lv(transformer, [(600.0 - 35.0 * k, 1000.0) for k in range(4, -1, -1)])
        east = _lv(transformer, [(600.0 + 35.0 * k, 1000.0) for k in range(4, -1, -1)])
        north = _lv(transformer, [(600.0, 1000.0 + 35.0 * k) for k in range(4, -1, -1)])
        r = _plan(transformer, flat, west, east, north)
        here = _at(r, 600.0, 1000.0)
        assert [p["prefab"] for p in here] == [LV_01_POLE_JUNCTION]
        assert len(_wire_to(r, _world(here[0], LV_01_POLE_JUNCTION.slots))) == 3
        assert r["stats"]["junctions"] == {"distribution": 0, "lv": 1}

    def test_two_lv_lines_end_to_end_stay_one_line_on_a_normal_pole(self, transformer, flat):
        west = _lv(transformer, [(600.0 - 35.0 * k, 1000.0) for k in range(4, -1, -1)])
        east = _lv(transformer, [(600.0 + 35.0 * k, 1000.0) for k in range(5)])
        r = _plan(transformer, flat, west, east)
        assert [p["prefab"] for p in _at(r, 600.0, 1000.0)] == [LV_01_POLE]
        assert r["stats"]["junctions"]["lv"] == 0

    def test_distribution_branches_leave_from_the_side_facing_them(self, transformer, flat):
        through = _dist(transformer, _towers(400, 800, 50))
        north = _dist(transformer, [(600.0, 1200.0), (600.0, 1150.0), (600.0, 1100.0), (600.0, 1050.0),
                                    (600.0, 1000.0)])
        southeast = _dist(transformer, [(700.0, 800.0), (675.0, 850.0), (650.0, 900.0), (625.0, 950.0),
                                        (600.0, 1000.0)])
        r = _plan(transformer, flat, through, north, southeast)
        j = [p for p in _at(r, 600.0, 1000.0) if p["prefab"] is HV_03_POLE_JUNCTION]
        assert len(j) == 1
        j = j[0]
        # The straight line passes on the main group.
        assert len(_wire_to(r, _world(j, HV_03_POLE_JUNCTION.slots))) == 2
        # Each branch leaves from the side group on its own side of the pole.
        for nx, nz in ((600.0, 1050.0), (625.0, 950.0)):
            branch = (nx - 600.0, nz - 1000.0)
            sides = []
            for group in (HV_03_JUNCTION_LEFT, HV_03_JUNCTION_RIGHT):
                slots = _world(j, group)
                for w in _wire_to(r, slots):
                    a, b = _ends(w)
                    other = b if _on(a, slots) else a
                    if math.dist((other[0][0], other[0][2]), (nx, nz)) < 3.0:
                        cx = sum(s[0] for s in slots) / 3 - 600.0
                        cz = sum(s[2] for s in slots) / 3 - 1000.0
                        sides.append(cx * branch[0] + cz * branch[1])
            assert len(sides) == 1 and sides[0] > 0
        assert r["stats"]["junctions"]["distribution"] == 1

    def test_a_transmission_tee_keeps_the_normal_pole(self, transformer, flat):
        through = _line(transformer, _towers(400, 800, 100))
        branch = _line(transformer, [(600.0, 1300.0), (600.0, 1200.0), (600.0, 1100.0), (600.0, 1000.0)])
        r = _plan(transformer, flat, through, branch)
        assert [p["prefab"] for p in _at(r, 600.0, 1000.0)] == [HV_02_POLE]
        assert r["stats"]["junctions"] == {"distribution": 0, "lv": 0}


# ---------------------------------------------------------------------------
# The layer, the guide
# ---------------------------------------------------------------------------

class TestLayerAndGuide:
    def test_the_layer_writes_the_kiosk_as_a_substation(self, transformer):
        fc = _fc(_dist(transformer, _towers(200, 400, 50)), _node(transformer, 420.0, 1000.0))
        gen = _generator(transformer, fc)
        layer = gen._generate_powerlines_layer()
        assert layer.count(f'SCR_DestructibleBuildingEntity : "{{{KIOSK.guid}}}{KIOSK.path}"') == 1
        assert "Substation_001 | TransformerSubstation_01 | distribution" in layer
        block = gen.power_lines_block()
        assert block["substations"]["kiosks"] == 1 and block["poles"]["placed"] == 4

    def _guide(self, extra):
        from tests.test_power_lines import TestManifestAndGuide

        power = {"detected": True, "option": "on", "ways": 4,
                 "lines": {"transmission_km": 5.5, "distribution_km": 2.0, "lv_km": 1.0},
                 "poles": {"placed": 120, "from_osm": 90, "filled": 30, "moved": 2},
                 "wires": {"spans": 110}, "corridor_ha": 14.2, "gaps": {}}
        power.update(extra)
        return TestManifestAndGuide()._guide(power)

    def test_the_guide_names_stations_junctions_and_step_downs(self):
        text = self._guide({
            "substations": {"stations_110kv": 1, "kiosks": 2, "lines_connected": 3, "blocked": 1},
            "junctions": {"distribution": 2, "lv": 1},
            "step_downs": {"end_pole": 1, "kiosk": 2, "substation": 0},
        })
        assert "3 substation(s) got a station: 1 110 kV yard(s)" in text
        assert "1 substation(s) got no station" in text
        assert "3 junction pole(s)" in text
        assert "3 low-voltage line(s) are fed" in text

    def test_the_guide_says_nothing_of_them_when_there_are_none(self):
        text = self._guide({"substations": {}, "junctions": {}, "step_downs": {}})
        assert "substation" not in text and "junction" not in text and "low-voltage line(s) are fed" not in text


# ---------------------------------------------------------------------------
# Invented feeders (owner decision D5 = A, off by default)
# ---------------------------------------------------------------------------

from config.power_lines import FEEDERS, FeederRules  # noqa: E402
from services.power_feeders import plan_feeders  # noqa: E402

# A distribution line along z 1000; a road north from its pole at x 500.
ROAD_N = ([(500.0, 1000.0), (500.0, 1300.0), (500.0, 1650.0)], "unclassified", 3.0)
# A side road east at z 1300.
ROAD_E = ([(500.0, 1300.0), (650.0, 1300.0), (820.0, 1300.0)], "unclassified", 2.5)
VILLAGE_N = [(515.0, 1540.0), (545.0, 1540.0), (515.0, 1570.0), (545.0, 1570.0), (530.0, 1600.0),
             (570.0, 1555.0), (485.0, 1590.0)]
VILLAGE_E = [(800.0, 1320.0), (830.0, 1320.0), (800.0, 1350.0), (830.0, 1350.0), (815.0, 1375.0)]


def _base(transformer, flat):
    return _plan(transformer, flat, _dist(transformer, _towers(200, 800, 50)))


class TestFeeders:
    def test_a_village_gets_a_feeder_beside_its_road(self, transformer, flat):
        base = _base(transformer, flat)
        ways, st = plan_feeders(base, [ROAD_N], VILLAGE_N)
        assert st["villages"] == 1 and st["fed"] == 1 and len(ways) == 1
        props, coords, sups = ways[0]
        assert props["power"] == "minor_line" and props["voltage"] == "400" and props["feeder"]
        assert not any(sups)
        # It starts on the distribution pole and runs 3 + 4 m off the road.
        assert coords[0] == pytest.approx((500.0, 1000.0))
        assert all(abs(abs(x - 500.0) - 7.0) < 0.01 for x, _ in coords[1:])
        assert coords[-1][1] == pytest.approx(1560.0, abs=20.0)
        assert st["km"] == pytest.approx(0.56, abs=0.03)

    def test_the_planner_steps_down_and_poles_the_feeder(self, transformer, flat):
        ways, _ = plan_feeders(_base(transformer, flat), [ROAD_N], VILLAGE_N)
        r = _plan(transformer, flat, _dist(transformer, _towers(200, 800, 50)), extra_ways=ways)
        assert [p["prefab"] for p in _at(r, 500.0, 1000.0)] == [KIOSK]
        assert r["stats"]["step_downs"]["kiosk"] == 1
        lv = [p for p in r["poles"] if p["family"] == "lv"]
        assert len(lv) >= 15 and all(abs(abs(p["coords"][0] - 500.0) - 7.0) < 0.5 for p in lv)

    def test_four_buildings_are_not_a_village(self, transformer, flat):
        ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], VILLAGE_N[:4])
        assert ways == [] and st["villages"] == 0

    def test_buildings_further_apart_than_the_link_are_not_a_village(self, transformer, flat):
        spread = [(x, 1500.0 + 70.0 * k) for k, (x, _) in enumerate(VILLAGE_N[:6])]
        ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], spread)
        assert ways == [] and st["villages"] == 0

    def test_a_village_near_a_wire_is_served(self, transformer, flat):
        near = [(x, z - 450.0) for x, z in VILLAGE_N]   # ~100 m from the line
        ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], near)
        assert ways == [] and st["served"] == 1

    def test_a_village_too_far_by_road_gets_none(self, transformer, flat):
        ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], VILLAGE_N,
                                FeederRules(max_road_m=400.0))
        assert ways == [] and st["too_far"] == 1
        ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], VILLAGE_N, FEEDERS)
        assert st["fed"] == 1

    def test_footpaths_are_not_followed(self, transformer, flat):
        path = (ROAD_N[0], "footway", 1.0)
        ways, st = plan_feeders(_base(transformer, flat), [path], VILLAGE_N)
        assert ways == [] and st["no_road"] == 1

    def test_no_distribution_line_no_feeder(self, transformer, flat):
        r = _plan(transformer, flat, _line(transformer, _towers(200, 800, 100, z=900.0)))
        ways, st = plan_feeders(r, [ROAD_N], VILLAGE_N)
        assert ways == [] and st["too_far"] == 1

    def test_a_second_village_branches_off_the_first_feeder(self, transformer, flat):
        base = _base(transformer, flat)
        ways, st = plan_feeders(base, [ROAD_N, ROAD_E], VILLAGE_N + VILLAGE_E)
        assert st["villages"] == 2 and st["fed"] == 2 and st["branched"] == 1
        # No second line beside the shared road: 3 pieces meet at one point.
        ends = [c[0] for _, c, _ in ways] + [c[-1] for _, c, _ in ways]
        joint = [e for e in ends if sum(math.dist(e, f) < 0.01 for f in ends) == 3]
        assert joint and joint[0][1] == pytest.approx(1300.0, abs=10.0)
        r = _plan(transformer, flat, _dist(transformer, _towers(200, 800, 50)), extra_ways=ways)
        assert r["stats"]["junctions"]["lv"] == 1


class TestFeederOption:
    def test_off_unless_asked_and_only_with_power_lines(self):
        from services.map_generator import power_feeders_requested as req

        assert req({}) is False
        assert req({"features": {}}) is False
        assert req({"features": {"power_feeders": True}}) is True
        assert req({"features": {"power_feeders": True, "power_lines": False}}) is False
        assert req({"features": {"power_feeders": "yes"}}) is False

    def _gen(self, transformer, on):
        from services.enfusion_project_generator import EnfusionProjectGenerator  # noqa: F401
        gen = _generator(transformer, _fc(_dist(transformer, _towers(200, 800, 50))))
        gen.power_feeders = on
        roads = [{"spline_points": [{"x": lon, "y": lat} for lon, lat in
                                    (transformer.local_to_wgs84(x, z) for x, z in ROAD_N[0])],
                  "highway_type": "unclassified", "built_width_m": 6.0}]
        gen.road_data = {"roads": roads}
        gen.building_data = {"buildings": [{"center": list(transformer.local_to_wgs84(x, z))}
                                           for x, z in VILLAGE_N]}
        return gen

    def test_the_generator_plans_feeders_only_when_on(self, transformer):
        on = self._gen(transformer, True)
        layer = on._generate_powerlines_layer()
        block = on.power_lines_block()
        assert block["feeders"]["option"] == "on" and block["feeders"]["fed"] == 1
        assert block["lines"]["lv_km"] > 0.5 and "TransformerSubstation_01" in layer
        off = self._gen(transformer, False)
        off._generate_powerlines_layer()
        block = off.power_lines_block()
        assert block["feeders"] == {"option": "off"} and block["lines"]["lv_km"] == 0

    @pytest.mark.parametrize("flag", ["is_bridge", "is_tunnel"])
    def test_no_feeder_follows_a_bridge_or_tunnel(self, transformer, flag):
        gen = self._gen(transformer, True)
        gen.road_data["roads"][0][flag] = True
        gen._generate_powerlines_layer()
        assert gen.power_lines_block()["feeders"]["fed"] == 0

    def test_the_guide_says_the_feeders_are_invented(self):
        text = TestLayerAndGuide()._guide({"feeders": {"option": "on", "fed": 3, "km": 2.4, "too_far": 1}})
        assert "3 village(s) got a low-voltage line" in text and "made up" in text
        assert "Invented feeders" not in TestLayerAndGuide()._guide({"feeders": {"option": "off"}})


def test_a_village_beside_a_planned_feeder_is_served(transformer, flat):
    smaller = [(x, z - 230.0) for x, z in VILLAGE_N[:5]]     # 30-60 m east of the feeder
    ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], VILLAGE_N + smaller)
    assert st["villages"] == 2 and st["fed"] == 1 and st["served"] == 1 and len(ways) == 1


def test_a_village_far_from_any_road_gets_none(transformer, flat):
    off_road = [(x + 200.0, z) for x, z in VILLAGE_N]          # ~185 m east of the road
    ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], off_road)
    assert ways == [] and st["no_road"] == 1
    ways, st = plan_feeders(_base(transformer, flat), [ROAD_N], VILLAGE_N)
    assert st["fed"] == 1 and st["no_road"] == 0
