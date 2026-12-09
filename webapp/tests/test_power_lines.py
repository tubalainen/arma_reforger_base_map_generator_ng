"""Power lines (#361, step 1): OSM fetch, planning, the layer, the manifest
block and the guide.

Every guard is tested with input that has something to guard: a line with
towers, a pole on a road, a span over a hill. Each assertion of absence has
a sibling asserting presence on the same fixture."""

import math

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from config.power_lines import (
    CABLE_ID_BASE,
    EHV_01_HALFPOLE,
    FAMILIES,
    HV_02_POLE,
    HV_03_POLE,
    HV_03_POLE_END,
    HV_03_POLE_JUNCTION,
    LV_01_POLE,
)
from config.powerline import POWERLINE_WIRE_GUID, POWERLINE_WIRE_PATH
from services import power_lines as pl
from services.coordinate_transformer import CoordinateTransformer
from services.forest_planter import TerrainHeights

SIZE = (2048.0, 2048.0)
CELL = 2.0
N = 1025
BBOX = {"west": 10.40, "south": 61.09, "east": 10.44, "north": 61.11}


@pytest.fixture(scope="module")
def transformer():
    return CoordinateTransformer(bbox=BBOX, crs="EPSG:25833", terrain_size_m=SIZE)


def _ground(fn):
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    x, z = cols * CELL, (N - 1 - rows) * CELL
    return TerrainHeights(fn(x, z), CELL)


@pytest.fixture(scope="module")
def flat():
    return _ground(lambda x, z: np.full_like(x, 40.0))


def _line(transformer, points, supports=None, **tags):
    props = {"power": "line", "voltage": "132000", "cables": "3"}
    props.update(tags)
    props["supports"] = list(supports) if supports is not None else [True] * len(points)
    return {
        "type": "Feature",
        "geometry": {"type": "LineString",
                     "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]},
        "properties": props,
    }


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def _towers(x0, x1, step, z=1000.0):
    n = int(round((x1 - x0) / step))
    return [(x0 + step * k, z) for k in range(n + 1)]


def _plan(transformer, heights, *features, **kw):
    return pl.plan_power(_fc(*features), transformer, heights, SIZE, **kw)


def _close(a, b, tol=0.05):
    return all(abs(p - q) <= tol for p, q in zip(a, b))


# ---------------------------------------------------------------------------
# OSM
# ---------------------------------------------------------------------------

class TestOsm:
    def test_the_query_asks_for_lines_and_supports(self):
        from services.osm_service import build_overpass_query

        q = build_overpass_query({"south": 61, "west": 10, "north": 61.1, "east": 10.1}, ["power"])
        assert 'way["power"~"^(line|minor_line)$"];' in q
        assert 'node["power"~"^(tower|pole|portal|terminal)$"];' in q

    def test_ways_and_support_nodes_go_to_power(self):
        from services.osm_service import split_elements_by_category

        els = [
            {"type": "way", "id": 1, "tags": {"power": "line"}},
            {"type": "node", "id": 2, "tags": {"power": "tower"}},
            {"type": "node", "id": 3, "tags": {"power": "substation"}},
            {"type": "way", "id": 4, "tags": {"power": "cable"}},
            {"type": "way", "id": 5, "tags": {"power": "substation"}},
            {"type": "node", "id": 6, "tags": {"power": "transformer"}},
            {"type": "node", "id": 7, "tags": {"power": "switch"}},
        ]
        got = split_elements_by_category(els, ["power"])["power"]
        # #369: substations (nodes and fences) and transformers come along.
        assert [e["id"] for e in got] == [1, 2, 3, 5, 6]

    def test_supports_follow_the_node_ids(self):
        from services.osm_service import _process_power_elements

        els = [
            {"type": "node", "id": 11, "lat": 61.0, "lon": 10.0, "tags": {"power": "tower"}},
            {"type": "node", "id": 13, "lat": 61.0, "lon": 10.002, "tags": {"power": "pole"}},
            {"type": "way", "id": 100, "nodes": [11, 12, 13],
             "geometry": [{"lat": 61.0, "lon": 10.0}, {"lat": 61.0, "lon": 10.001},
                          {"lat": 61.0, "lon": 10.002}],
             "tags": {"power": "line", "voltage": "66000;22000", "cables": "3"}},
        ]
        [f] = _process_power_elements(els)
        assert f["properties"]["supports"] == [True, False, True]
        assert f["properties"]["voltage"] == "66000;22000"
        assert len(f["geometry"]["coordinates"]) == 3

    @pytest.mark.parametrize("tags", [
        {"power": "line", "line": "busbar"},
        {"power": "line", "line": "bay"},
        {"power": "minor_line", "location": "underground"},
    ])
    def test_substation_internals_and_buried_lines_are_left_out(self, tags):
        from services.osm_service import _process_power_elements

        geom = [{"lat": 61.0, "lon": 10.0}, {"lat": 61.0, "lon": 10.001}]
        kept = _process_power_elements([{"type": "way", "id": 1, "nodes": [1, 2], "geometry": geom,
                                         "tags": {"power": "line"}}])
        dropped = _process_power_elements([{"type": "way", "id": 1, "nodes": [1, 2], "geometry": geom,
                                            "tags": tags}])
        assert len(kept) == 1 and dropped == []


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

class TestFamily:
    @pytest.mark.parametrize("value, volts", [
        ("132000", 132000), ("300000;66000", 300000), ("22 kV", 22000), ("", None), ("medium", None),
    ])
    def test_voltage(self, value, volts):
        assert pl.voltage_v(value) == volts

    @pytest.mark.parametrize("props, spacing, want", [
        ({"power": "line", "voltage": "300000", "cables": "6"}, None, ("ehv", 6)),
        ({"power": "line", "voltage": "300000", "cables": "3"}, None, ("ehv_half", 3)),
        ({"power": "line", "voltage": "400000", "circuits": "1"}, None, ("ehv_half", 3)),
        ({"power": "line", "voltage": "132000", "cables": "6"}, None, ("hv", 6)),
        ({"power": "line", "voltage": "66000", "cables": "3"}, None, ("hv", 3)),
        ({"power": "line", "voltage": "22000"}, None, ("distribution", 3)),
        ({"power": "line"}, None, ("hv", 3)),
        ({"power": "minor_line", "voltage": "22000"}, None, ("distribution", 3)),
        ({"power": "minor_line", "voltage": "400"}, None, ("lv", 1)),
        # Measured on Lillehammer: 22 kV ways have a median of 78 m, the
        # low-voltage ones 40 m.
        ({"power": "minor_line"}, 78.0, ("distribution", 3)),
        ({"power": "minor_line"}, 40.0, ("lv", 1)),
        ({"power": "minor_line"}, None, ("lv", 1)),
    ])
    def test_family(self, props, spacing, want):
        assert pl.family_for(props, spacing) == want

    def test_caps_are_one_and_a_half_vanilla(self):
        assert {k: f.max_span_m for k, f in FAMILIES.items()} == {
            "ehv": 195.0, "ehv_half": 195.0, "hv": 120.0, "distribution": 75.0, "lv": 52.5}


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

class TestPoles:
    def test_poles_stand_on_the_mapped_towers(self, transformer, flat):
        towers = _towers(200, 1800, 100)
        r = _plan(transformer, flat, _line(transformer, towers))
        xs = sorted(round(p["coords"][0]) for p in r["poles"])
        assert xs == [round(x) for x, _ in towers]
        assert r["stats"]["from_osm"] == len(towers) and r["stats"]["filled"] == 0
        assert {p["prefab"].key for p in r["poles"]} == {HV_02_POLE.key}

    def test_a_span_over_the_cap_between_towers_is_split_evenly(self, transformer, flat):
        # 132 kV: cap 120 m. Towers 300 m apart -> three 100 m spans each.
        r = _plan(transformer, flat, _line(transformer, _towers(200, 1400, 300)))
        spans = sorted({w["span_m"] for w in r["wires"]})
        assert spans == [100.0]
        assert r["stats"]["filled"] == 8 and r["stats"]["from_osm"] == 5
        assert r["stats"]["longest_span_m"] <= FAMILIES["hv"].max_span_m

    def test_a_stretch_without_towers_is_filled_at_the_vanilla_span(self, transformer, flat):
        pts = [(200.0, 1000.0), (1000.0, 1000.0)]
        r = _plan(transformer, flat, _line(transformer, pts, supports=[False, False]))
        # 800 m at 80 m: ten spans.
        assert r["stats"]["spans"] == 10
        assert all(abs(w["span_m"] - 80.0) < 0.2 for w in r["wires"])

    def test_a_sharp_bend_gets_a_pole_on_a_partly_mapped_way(self, transformer, flat):
        pts = [(200.0, 1000.0), (500.0, 1000.0), (500.0, 1300.0)]
        r = _plan(transformer, flat, _line(transformer, pts, supports=[True, False, True]))
        assert any(_close((p["coords"][0], p["coords"][2]), (500.0, 1000.0), 0.5) for p in r["poles"])

    def test_a_mostly_mapped_way_uses_every_vertex(self, transformer, flat):
        # The unmapped vertex at 430 m is not where a split would put a pole.
        pts = [(200.0 + 100.0 * k, 1000.0) for k in range(3)] + [(430.0, 1000.0)] +               [(500.0 + 100.0 * k, 1000.0) for k in range(7)]
        sups = [True] * len(pts)
        sups[3] = False
        r = _plan(transformer, flat, _line(transformer, pts, supports=sups))
        assert r["stats"]["placed"] == len(pts)
        assert any(abs(p["coords"][0] - 430.0) < 0.01 for p in r["poles"])
        # Below the share, only the mapped ones (and the ends) carry a pole.
        few = [k in (0, 2, 5, 8, 10) for k in range(len(pts))]
        r = _plan(transformer, flat, _line(transformer, pts, supports=few))
        assert not any(abs(p["coords"][0] - 430.0) < 0.01 for p in r["poles"])

    def test_poles_are_written_on_the_ground_and_turn_along_the_line(self, transformer, flat):
        r = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)))
        for p in r["poles"]:
            assert p["ground"] == pytest.approx(40.0, abs=0.01)
            assert p["yaw"] in (pytest.approx(90.0, abs=0.01), pytest.approx(270.0, abs=0.01))

    def test_a_middle_pole_takes_the_bisector(self, transformer, flat):
        pts = [(200.0, 1000.0), (300.0, 1000.0), (300.0, 1100.0)]
        r = _plan(transformer, flat, _line(transformer, pts))
        mid = next(p for p in r["poles"] if _close((p["coords"][0], p["coords"][2]), (300.0, 1000.0), 0.5))
        assert mid["yaw"] == pytest.approx(45.0, abs=0.5)


class TestEnds:
    def test_a_real_end_gets_the_end_pole_facing_its_line(self, transformer, flat):
        pts = _towers(400, 800, 50)
        r = _plan(transformer, flat, _line(transformer, pts, power="minor_line", voltage="22000"))
        ends = [p for p in r["poles"] if p["prefab"] is HV_03_POLE_END]
        assert len(ends) == 2
        first = min(ends, key=lambda p: p["coords"][0])
        last = max(ends, key=lambda p: p["coords"][0])
        assert first["yaw"] == pytest.approx(90.0, abs=0.01)   # faces +X, the line
        assert last["yaw"] == pytest.approx(270.0, abs=0.01)
        assert sum(p["prefab"] is HV_03_POLE for p in r["poles"]) == len(pts) - 2

    def test_an_end_cut_by_the_edge_gets_a_normal_pole(self, transformer, flat):
        pts = [(-300.0, 1000.0)] + _towers(0, 400, 50)[1:]
        r = _plan(transformer, flat, _line(transformer, pts, power="minor_line", voltage="22000"))
        west = min(r["poles"], key=lambda p: p["coords"][0])
        assert west["prefab"] is HV_03_POLE
        assert west["coords"][0] == pytest.approx(2.0, abs=0.01)
        assert sum(p["prefab"] is HV_03_POLE_END for p in r["poles"]) == 1

    def test_a_line_off_the_terrain_places_nothing(self, transformer, flat):
        on = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100)))
        off = _plan(transformer, flat, _line(transformer, _towers(200, 600, 100, z=3000.0)))
        assert on["poles"] and off["poles"] == [] and off["wires"] == []

    def test_lines_meeting_share_one_pole(self, transformer, flat):
        a = _line(transformer, _towers(200, 1000, 50), power="minor_line", voltage="22000")
        b = _line(transformer, [(600.0, 1000.0), (600.0, 1050.0), (600.0, 1100.0)],
                  power="minor_line", voltage="22000")
        r = _plan(transformer, flat, a, b)
        at = [p for p in r["poles"] if _close((p["coords"][0], p["coords"][2]), (600.0, 1000.0), 3.0)]
        assert len(at) == 1 and r["stats"]["shared"] == 1
        # Three directions meet there: a junction pole (#369), the passing
        # line along its local Z.
        assert at[0]["prefab"] is HV_03_POLE_JUNCTION
        assert r["stats"]["junctions"]["distribution"] == 1
        assert min(abs(at[0]["yaw"] - 90.0), abs(at[0]["yaw"] - 270.0)) < 1.0


class TestWires:
    def test_wire_ends_lie_on_the_slots(self, transformer, flat):
        r = _plan(transformer, flat, _line(transformer, [(200.0, 1000.0), (300.0, 1000.0), (380.0, 1060.0)]))
        poles = r["poles"]
        assert r["wires"]
        for w in r["wires"]:
            ox, oy, oz = w["coords"]
            ends = [(ox + a[0], oy + a[1], oz + a[2]) for a, _ in w["cables"]]
            ends += [(ox + b[0], oy + b[1], oz + b[2]) for _, b in w["cables"]]
            slots = []
            for p in poles:
                for sx, sy, sz in p["prefab"].slots:
                    dx, dz = pl._rot(p["yaw"], sx, sz)
                    slots.append((p["coords"][0] + dx, p["ground"] + sy, p["coords"][2] + dz))
            for e in ends:
                assert min(math.dist(e, s) for s in slots) < 1e-3

    def test_three_cables_or_six(self, transformer, flat):
        three = _plan(transformer, flat, _line(transformer, _towers(200, 400, 100), cables="3"))
        six = _plan(transformer, flat, _line(transformer, _towers(200, 400, 100), cables="6"))
        assert {len(w["cables"]) for w in three["wires"]} == {3}
        assert {len(w["cables"]) for w in six["wires"]} == {6}

    def test_cables_do_not_cross(self, transformer, flat):
        # The end pole at the far end faces back: slot i of it lies on the
        # other side of the line from slot i of its neighbour.
        r = _plan(transformer, flat, _line(transformer, _towers(200, 400, 50),
                                           power="minor_line", voltage="22000"))
        assert sum(p["prefab"] is HV_03_POLE_END for p in r["poles"]) == 2
        for w in r["wires"]:
            straight = sum(math.dist(a, b) for a, b in w["cables"])
            crossed = sum(math.dist(a, b) for a, b in zip([c[0] for c in w["cables"]],
                                                           [c[1] for c in w["cables"]][::-1]))
            assert straight <= crossed + 1e-6

    def test_materials_by_family(self, transformer, flat):
        r = _plan(
            transformer, flat,
            _line(transformer, _towers(200, 500, 100, z=500.0), voltage="300000"),
            _line(transformer, _towers(200, 350, 50, z=800.0), power="minor_line", voltage="400"),
        )
        mats = {w["family"]: w["material"] for w in r["wires"]}
        assert mats == {"ehv_half": FAMILIES["ehv_half"].wire_material, "lv": FAMILIES["lv"].wire_material}
        assert {p["prefab"].key for p in r["poles"]} >= {EHV_01_HALFPOLE.key, LV_01_POLE.key}


class TestKeepOff:
    def test_a_pole_on_a_road_slides_along_its_line(self, transformer, flat):
        towers = _towers(200, 600, 100)
        road = LineString([(400.0, 800.0), (400.0, 1200.0)]).buffer(4.0)
        clear = _plan(transformer, flat, _line(transformer, towers))
        moved = _plan(transformer, flat, _line(transformer, towers), keep_out=[road])
        assert any(abs(p["coords"][0] - 400.0) < 0.01 for p in clear["poles"])
        assert not any(road.intersects(Point(p["coords"][0], p["coords"][2])) for p in moved["poles"])
        assert moved["stats"]["moved"] == 1 and moved["stats"]["placed"] == len(towers)

    def test_a_pole_with_no_room_is_dropped_when_its_neighbours_stay_within_the_cap(self, transformer, flat):
        towers = _towers(200, 600, 50)   # hv: cap 120 m, so 100 m without the middle one is fine
        blocked = box(380, 900, 420, 1100)
        r = _plan(transformer, flat, _line(transformer, towers, power="line", voltage="66000"),
                  keep_out=[blocked])
        assert r["stats"]["dropped"] >= 1
        assert not any(blocked.intersects(Point(p["coords"][0], p["coords"][2])) for p in r["poles"])

    def test_a_pole_with_no_room_and_far_neighbours_is_kept_and_counted(self, transformer, flat):
        towers = _towers(200, 600, 100)  # 200 m without the middle one: over the 120 m cap
        blocked = box(370, 900, 430, 1100)
        r = _plan(transformer, flat, _line(transformer, towers), keep_out=[blocked])
        assert r["stats"]["blocked_kept"] == 1
        assert r["stats"]["placed"] == len(towers)

    def test_water_too_wide_breaks_the_line(self, transformer, flat):
        towers = _towers(200, 600, 100)
        lake = box(330, 900, 470, 1100)
        dry = _plan(transformer, flat, _line(transformer, towers))
        wet = _plan(transformer, flat, _line(transformer, towers), water=[lake])
        assert dry["stats"]["gaps"]["water"] == 0 and dry["stats"]["spans"] == 4
        assert wet["stats"]["gaps"]["water"] == 1
        assert wet["stats"]["spans"] == 2
        assert not any(lake.intersects(Point(p["coords"][0], p["coords"][2])) for p in wet["poles"])

    # #370: a pole on a national line may move as far as its source's buffer.
    _BAR = box(370, 960, 430, 1040)    # 60 m along, 80 m across: free 41 m to the side

    def _bar(self, transformer, flat, towers=None, **tags):
        towers = towers or _towers(200, 600, 100)
        return _plan(transformer, flat, _line(transformer, towers, **tags), keep_out=[self._BAR])

    def test_a_national_pole_moves_off_within_its_buffer(self, transformer, flat):
        r = self._bar(transformer, flat, national_source="lantmateriet")
        assert r["stats"]["blocked_kept"] == 0 and r["stats"]["moved"] == 1
        poles = sorted((p["coords"][0], p["coords"][2]) for p in r["poles"])
        assert not any(self._BAR.intersects(Point(x, z)) for x, z in poles)
        off = [pt for pt in poles if abs(pt[1] - 1000.0) > 1.0]
        assert len(off) == 1 and 40.0 < abs(off[0][1] - 1000.0) <= 50.0
        cap = FAMILIES["hv"].max_span_m
        assert all(math.dist(a, b) <= cap + 1e-6 for a, b in zip(poles, poles[1:]))
        # The trees are cleared under the wires, through the moved pole.
        assert any(g.distance(Point(off[0])) < 0.01 for g, _ in r["corridors"])

    def test_an_osm_pole_does_not_move_further(self, transformer, flat):
        r = self._bar(transformer, flat)
        assert r["stats"]["blocked_kept"] == 1
        assert all(abs(p["coords"][2] - 1000.0) < 0.01 for p in r["poles"])

    def test_the_search_stops_at_the_sources_buffer(self, transformer, flat):
        r = self._bar(transformer, flat, national_source="nve")      # 30 m: not far enough
        assert r["stats"]["blocked_kept"] == 1

    def test_the_search_is_a_disc_not_a_square(self, transformer, flat):
        # The end pole is ringed 51 m round: nothing within the 50 m buffer
        # is free, only the corners of the square around it.
        ring = Point(400.0, 1000.0).buffer(51.0)
        r = _plan(transformer, flat, _line(transformer, [(400.0, 1000.0), (500.0, 1000.0)],
                                            national_source="lantmateriet"), keep_out=[ring])
        assert r["stats"]["blocked_kept"] == 1
        assert all(abs(p["coords"][2] - 1000.0) < 0.01 for p in r["poles"])

    def test_a_move_keeps_the_span_cap(self, transformer, flat):
        towers = [(285.0, 1000.0), (400.0, 1000.0), (515.0, 1000.0)]    # hypot(115, 41) > 120
        r = self._bar(transformer, flat, towers, national_source="lantmateriet")
        assert r["stats"]["blocked_kept"] == 1

    def test_a_pole_where_an_osm_line_runs_gets_no_radius(self):
        nat = ({"power": "line", "national_source": "lantmateriet"}, [(0.0, 0.0), (100.0, 0.0)], [])
        osm = ({"power": "line"}, [(50.0, -50.0), (50.0, 50.0)], [])
        idx = pl._National([nat, osm])
        assert idx.radius(20.0, 0.0) == 50.0
        assert idx.radius(50.0, 0.0) == 0.0
        assert idx.radius(20.0, 5.0) == 0.0

    def test_an_edge_pole_is_not_moved(self, transformer, flat):
        pts = [(-100.0, 1000.0), (200.0, 1000.0)]
        r = _plan(transformer, flat, _line(transformer, pts, supports=[False, True]),
                  keep_out=[box(0, 990, 10, 1010)])
        assert any(p["coords"][0] == pytest.approx(2.0, abs=0.01) for p in r["poles"])


class TestClearance:
    def test_a_hill_between_two_towers_gets_a_pole(self, transformer):
        hill = _ground(lambda x, z: 40.0 + 25.0 * np.exp(-((x - 300.0) ** 2) / (2 * 15.0 ** 2)))
        flat = _ground(lambda x, z: np.full_like(x, 40.0))
        line = _line(transformer, [(200.0, 1000.0), (300.0, 1000.0), (400.0, 1000.0)],
                     supports=[True, False, True], power="minor_line", voltage="22000")
        assert _plan(transformer, flat, line)["stats"]["clearance_poles"] == 0
        r = _plan(transformer, hill, line)
        assert r["stats"]["clearance_poles"] >= 1
        assert r["stats"]["gaps"]["ground_clearance"] == 0


class TestCorridor:
    def test_corridors_by_class_and_none_for_low_voltage(self, transformer, flat):
        r = _plan(
            transformer, flat,
            _line(transformer, _towers(200, 500, 100, z=400.0), voltage="300000", cables="6"),
            _line(transformer, _towers(200, 500, 100, z=700.0), voltage="66000"),
            _line(transformer, _towers(200, 500, 50, z=1000.0), power="minor_line", voltage="22000"),
            _line(transformer, _towers(200, 500, 30, z=1300.0), power="minor_line", voltage="400"),
        )
        assert sorted(half for _, half in r["corridors"]) == [6.0, 12.0, 20.0]


# ---------------------------------------------------------------------------
# The layer, the block, the manifest and the guide
# ---------------------------------------------------------------------------

def _generator(transformer, features, on=True):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    ground = np.full((N, N), 40.0, dtype=np.float32)
    ground[0, 0] = 0.0
    return EnfusionProjectGenerator(
        map_name="T",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        },
        transformer=transformer, elevation_array=ground,
        power_features=features, power_lines=on,
    )


class TestLayer:
    def test_the_layer_holds_poles_and_vanilla_wires(self, transformer):
        gen = _generator(transformer, _fc(_line(transformer, _towers(200, 600, 100))))
        layer = gen._generate_powerlines_layer()
        assert layer
        stats = gen.power_result["stats"]
        assert layer.count(f'SCR_PowerPole : "{{{HV_02_POLE.guid}}}{HV_02_POLE.path}"') == stats["placed"] == 5
        assert layer.count(f'PowerlineEntity : "{{{POWERLINE_WIRE_GUID}}}{POWERLINE_WIRE_PATH}"') == stats["spans"] == 4
        assert layer.count("angleY ") == 5
        assert f'Cable "{{{CABLE_ID_BASE:016X}}}"' in layer
        # RELATIVE_Y: the poles are written at 0, the wires at the ground.
        assert " coords 200.000 0.000 " in layer or "coords 200.000 0.000" in layer
        assert "coords 200.000 40.0" in layer

    def test_the_corridor_is_kept_clear_of_trees(self, transformer):
        gen = _generator(transformer, _fc(_line(transformer, _towers(200, 600, 100))))
        gen._reset_tree_state()
        gen._generate_powerlines_layer()
        assert any(g.contains(Point(400.0, 1000.0)) for g in gen._clear_ground)
        assert gen.power_result["stats"]["corridor_ha"] == pytest.approx(0.96 + 0.045, abs=0.02)

    @pytest.mark.parametrize("case", ["off", "no_lines", "off_terrain", "no_ground"])
    def test_nothing_to_place_no_layer(self, transformer, case):
        features = {
            "off": _fc(_line(transformer, _towers(200, 600, 100))),
            "no_lines": None,
            "off_terrain": _fc(_line(transformer, _towers(200, 600, 100, z=3000.0))),
            "no_ground": _fc(_line(transformer, _towers(200, 600, 100))),
        }[case]
        gen = _generator(transformer, features, on=case != "off")
        if case == "no_ground":
            gen.elevation_array = None
        gen._reset_tree_state()
        assert gen._generate_powerlines_layer() is None
        assert not any(g.contains(Point(400.0, 1000.0)) for g in gen._clear_ground)

    def test_generate_all_writes_the_file(self, transformer, tmp_path):
        gen = _generator(transformer, _fc(_line(transformer, _towers(200, 600, 100))))
        files = gen.generate_all(tmp_path)
        assert "powerlines.layer" in files
        assert (tmp_path / "Worlds" / "T_Layers" / "powerlines.layer").exists()
        none = _generator(transformer, None).generate_all(tmp_path / "b")
        assert "powerlines.layer" not in none


class TestBlock:
    def _job(self, options=None, unfetched=()):
        class J:
            pass
        j = J()
        j.options = options or {}
        j.osm_unfetched = set(unfetched)
        return j

    def test_block_with_lines(self, transformer):
        from services.map_generator import power_lines_log, powerlines_block

        fc = _fc(_line(transformer, _towers(200, 600, 100)))
        gen = _generator(transformer, fc)
        gen._generate_powerlines_layer()
        block = powerlines_block({"power": fc}, self._job(), gen)
        assert block["detected"] and block["fetched"] and block["option"] == "on"
        assert block["poles"]["placed"] == 5 and block["wires"]["spans"] == 4
        ok, warn = power_lines_log(block)
        assert ok.startswith("Power lines: 5 poles") and warn is None

    def test_block_without_lines_and_unfetched(self):
        from services.map_generator import powerlines_block

        assert powerlines_block({}, self._job()) == {"detected": False, "fetched": True, "source": "osm",
                                                     "sources": {"osm": {"fetched": True}}}
        assert powerlines_block({}, self._job(unfetched=["power"]))["fetched"] is False

    def test_block_switched_off(self, transformer):
        from services.map_generator import power_lines_log, power_lines_requested, powerlines_block

        fc = _fc(_line(transformer, _towers(200, 600, 100)))
        job = self._job({"features": {"power_lines": False}})
        assert power_lines_requested(job.options) is False
        assert power_lines_requested({}) is True
        block = powerlines_block({"power": fc}, job, _generator(transformer, fc, on=False))
        assert block == {"detected": True, "fetched": True, "source": "osm", "ways": 1, "option": "off",
                         "sources": {"osm": {"fetched": True}}}
        assert power_lines_log(block) == (None, None)

    def test_gaps_make_a_warning(self):
        from services.map_generator import power_lines_log

        block = {"detected": True, "option": "on", "poles": {"placed": 3, "blocked_kept": 1},
                 "lines": {"transmission_km": 1.0}, "wires": {"spans": 1},
                 "gaps": {"water": 1, "ground_clearance": 0, "too_long": 0}}
        ok, warn = power_lines_log(block)
        assert ok and "1 break(s) over water" in warn and "1 pole(s) left on" in warn


class TestManifestAndGuide:
    def test_manifest_always_has_the_block(self):
        from services.import_manifest import build_import_manifest  # noqa: F401
        import services.import_manifest as im

        src = open(im.__file__, encoding="utf-8").read()
        assert '"powerlines": metadata.get("powerlines") or {"detected": False}' in src

    def _guide(self, power):
        from services.setup_guide_generator import SetupGuideGenerator

        g = SetupGuideGenerator.__new__(SetupGuideGenerator)
        g.metadata = {"powerlines": power}
        return g._powerlines_section()

    def test_guide_section_when_placed(self):
        text = self._guide({
            "detected": True, "option": "on", "ways": 4,
            "lines": {"transmission_km": 5.5, "distribution_km": 2.0, "lv_km": 1.0},
            "poles": {"placed": 120, "from_osm": 90, "filled": 30, "moved": 2, "blocked_kept": 1},
            "wires": {"spans": 110}, "corridor_ha": 14.2, "gaps": {"water": 1},
        })
        assert "Step 5.1c: Power lines (base game)" in text
        assert "**120** poles" in text and "**110** wire" in text
        assert "14.2 ha" in text and "1 line(s) stop at the water" in text
        assert "1 pole(s) could not be moved" in text

    def test_guide_section_off_and_absent(self):
        assert "switched off" in self._guide({"detected": True, "option": "off", "ways": 2})
        assert self._guide({"detected": False}) == ""
