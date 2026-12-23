"""#765: a bar gate across the road where a barrier is mapped on it.

Presence first: every "none here" assertion has a populated control beside
it (#198)."""
from __future__ import annotations

import inspect
import json
import math
import sqlite3
from pathlib import Path

import pytest
from pyproj import Transformer
from shapely.geometry import LineString, Point, box

from config import bar_gates as cfg
from config.military import BAR_GATE, BAR_GATE_POST_INNER_X, BAR_GATE_REST_INNER_X, BAR_GATE_SPAN_M
from services.bar_gates import NATIONAL, OSM, Barrier, GateRoad, plan_bar_gates
from tests.test_lm_masts_629 import _box, _run, _sweref, geodata  # noqa: F401
from tests.test_military import _base, _fc, _generator, _square, transformer  # noqa: F401
from tests.test_stones import _gp_blob, _job

SIZE = (2000.0, 2000.0)
FILE = "kommunikation_sverige.gpkg"


def _road(*pts, highway="track", half=2.0, **kw):
    return GateRoad(LineString(pts), half, highway, **kw)


NS = _road((500, 100), (500, 900))                     # runs north


def _osm(x, z, n=1):
    return Barrier(x, z, OSM, f"osm node {n}")


def _lm(x, z, n=1, bearing=None):
    return Barrier(x, z, NATIONAL, f"lantmateriet {n}", bearing)


def _plan(barriers, roads=(NS,), **kw):
    return plan_bar_gates(barriers, list(roads), SIZE, **kw)


# ----------------------------------------------------------------- the planner

class TestAcrossTheRoad:
    @pytest.mark.parametrize("end", [(500, 900), (900, 500), (800, 800), (200, 700)])
    def test_turned_with_the_road_and_centred_on_it(self, end):
        road = _road((500, 500), end)
        s = road.line.length / 2
        mid = road.line.interpolate(s)
        (gate,) = _plan([_osm(mid.x, mid.y)], [road]).placements
        assert gate.prefab is BAR_GATE
        want = math.degrees(math.atan2(end[0] - 500, end[1] - 500)) % 360
        assert gate.yaw == pytest.approx(want)
        # The inner faces of both posts, from local X: as far from the road's
        # centre one way as the other, and off the carriageway.
        c, sn = math.cos(math.radians(gate.yaw)), math.sin(math.radians(gate.yaw))
        posts = [Point(gate.x + x * c, gate.z - x * sn)
                 for x in (BAR_GATE_POST_INNER_X, BAR_GATE_REST_INNER_X)]
        assert [p.distance(road.line) for p in posts] == pytest.approx([BAR_GATE_SPAN_M / 2] * 2)
        assert LineString(posts).crosses(road.line)
        assert LineString(posts).interpolate(0.5, normalized=True).distance(mid) < 1e-6

    @pytest.mark.parametrize("highway,kind,placed", [
        ("track", "", 1), ("service", "", 1), ("unclassified", "", 1), ("path", "tractor_road", 1),
        ("tertiary", "", 0), ("primary", "", 0), ("residential", "", 0), ("path", "", 0),
        ("cycleway", "foot_cycle_path", 0),
    ])
    def test_road_classes(self, highway, kind, placed):
        plan = _plan([_osm(500, 500)], [_road((500, 100), (500, 900), highway=highway, kind=kind)])
        assert len(plan.placements) == placed
        assert plan.left_out == ({} if placed else {"road_class": 1})

    def test_no_wider_than_the_gate(self):
        fits = _road((500, 100), (500, 900), half=BAR_GATE_SPAN_M / 2)
        wide = _road((500, 100), (500, 900), half=BAR_GATE_SPAN_M / 2 + 0.1)
        assert len(_plan([_osm(500, 500)], [fits]).placements) == 1
        assert _plan([_osm(500, 500)], [wide]).left_out == {"too_wide": 1}

    def test_a_gate_beside_the_road_is_not_on_it(self):
        assert len(_plan([_osm(501, 500)]).placements) == 1
        assert _plan([_osm(505, 500)]).left_out == {"no_road": 1}
        assert _plan([_osm(500, 500)], []).left_out == {"no_road": 1}


class TestNationalFirst:
    def test_an_osm_node_near_a_national_point_is_the_same_barrier(self):
        plan = _plan([_osm(500, 520), _lm(503, 500)])
        assert plan.by_source == {NATIONAL: 1, OSM: 0}
        assert plan.left_out == {"same_as_national": 1}
        assert plan.placements[0].source == "lantmateriet 1"
        far = _plan([_osm(500, 500 + cfg.BAR_GATE_SAME_M + 1), _lm(503, 500)])
        assert far.by_source == {NATIONAL: 1, OSM: 1} and far.left_out == {}

    def test_not_the_same_on_another_road(self):
        other = _road((520, 100), (520, 900))
        plan = _plan([_osm(520, 500), _lm(500, 500)], [NS, other])
        assert plan.by_source == {NATIONAL: 1, OSM: 1}

    def test_a_national_point_without_a_gate_hides_no_osm_node(self):
        assert _plan([_osm(500, 500), _lm(515, 500)]).by_source == {NATIONAL: 0, OSM: 1}

    def test_the_rotation_picks_the_road_at_a_junction(self):
        ew = _road((500, 500), (900, 500))
        # Nearer the north-south road, but turned along the other.
        turned = _plan([_lm(503, 504, bearing=90.0)], [NS, ew]).placements
        assert turned[0].yaw == pytest.approx(90.0)
        assert _plan([_lm(503, 504)], [NS, ew]).placements[0].yaw == pytest.approx(0.0)
        # No road along it: the nearest one all the same.
        assert len(_plan([_lm(503, 700, bearing=45.0)]).placements) == 1

    def test_the_same_point_twice_is_one_gate(self):
        plan = _plan([_lm(500, 500, 1), _lm(500, 500, 2)])
        a = plan.placements[0].footprint()
        assert all(not a.intersects(p.footprint()) for p in plan.placements[1:])


class TestRoom:
    def test_moved_out_of_a_junction(self):
        main = _road((100, 500), (900, 500), highway="tertiary", half=3.5)
        side = _road((500, 500), (500, 900))
        plan = _plan([_osm(500, 501.5)], [main, side])
        (gate,) = plan.placements
        assert plan.moved == 1
        assert not gate.footprint().intersects(main.line.buffer(main.half))
        assert gate.z == pytest.approx(505, abs=1.5)

    def test_left_out_where_there_is_no_room(self):
        lane = _road((506, 100), (506, 900))           # beside it all the way
        assert _plan([_osm(500, 500)], [NS, lane]).left_out == {"no_room": 1}
        path = _road((506, 100), (506, 900), highway="footway", half=1.0)
        assert len(_plan([_osm(500, 500)], [NS, path]).placements) == 1

    def test_a_road_in_two_parts_is_no_junction(self):
        parts = [_road((500, 100), (500, 500)), _road((500, 500), (500, 900))]
        (gate,) = _plan([_osm(500, 500)], parts).placements
        assert abs(gate.z - 500) <= 2

    def test_keeps_off_a_deck_or_ford(self):
        small, long = box(490, 495, 510, 505), box(490, 470, 510, 530)
        plan = _plan([_osm(500, 500)], keep_out=[small])
        assert plan.moved == 1 and not plan.placements[0].footprint().intersects(small)
        assert _plan([_osm(500, 500)], keep_out=[long]).left_out == {"no_room": 1}

    def test_not_on_a_bridge_way(self):
        bridge = _road((500, 100), (500, 900), bridge=True)
        assert _plan([_osm(500, 500)], [bridge]).left_out == {"on_bridge": 1}

    @pytest.mark.parametrize("barrier", [_osm(500, 500), _lm(503, 502, bearing=0.0)])
    def test_at_a_bridge_end_it_stands_on_the_approach(self, barrier):
        """Uppsala (652496, 6659566): a point as near the bridge way as the
        road leading to it."""
        bridge = _road((500, 500), (500, 521), bridge=True)
        deck = box(495, 499, 505, 522)
        (gate,) = _plan([barrier], [bridge, _road((500, 100), (500, 500))],
                        keep_out=[deck]).placements
        assert not gate.footprint().intersects(deck) and gate.z == pytest.approx(498, abs=1.5)

    def test_not_where_the_military_gate_stands(self):
        gate = _plan([_osm(500, 500)]).placements
        plan = _plan([_osm(500, 520), _osm(500, 700, 2)], military_gates=gate)
        assert plan.left_out == {"military_gate": 1} and len(plan.placements) == 1

    def test_inside_the_terrain(self):
        edge = _road((0, 500), (1000, 500))
        (gate,) = _plan([_osm(0.5, 500)], [edge]).placements
        assert gate.footprint().bounds[0] >= 1.0


# ------------------------------------------------------------------ the reader

def _make_gpkg(path: Path, rows, table="vagpunkt"):
    """rows: (objekttypnr, rotation, point), as Topografi 50 lays it out."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, "
                "geometry_type_name TEXT, srs_id INTEGER, z INTEGER, m INTEGER)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'POINT', 3006, 0, 0)", (table,))
    con.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, geom BLOB, objekttypnr INTEGER, "
                "objekttyp TEXT, rotation REAL, vaghindertyp TEXT)")
    for i, (typ, rotation, g) in enumerate(rows, 1):
        con.execute(f"INSERT INTO {table} VALUES (?, ?, ?, '', ?, '')", (i, _gp_blob(g), typ, rotation))
    con.commit()
    con.close()


class TestStep:
    def test_reads_the_barriers_only(self, geodata, transformer):  # noqa: F811
        from services.map_generator import step_lm_bar_gates

        _make_gpkg(geodata / FILE, [
            (2203, 51.73, _sweref(transformer, 500, 500)),
            (2205, 10.0, _sweref(transformer, 600, 600)),          # a turning place
            (2203, 20.0, _sweref(transformer, 90_000, 500)),       # far off the map
        ])
        job = _job()
        points, meta = _run(step_lm_bar_gates(["SE"], transformer, job))
        ((lon, lat, rotation),) = points
        assert rotation == 51.73 and meta["status"] == "ok" and meta["points"] == 1
        assert (lon, lat) == pytest.approx(transformer.local_to_wgs84(500, 500), abs=1e-6)

    def test_no_file_or_no_source_is_a_clean_run(self, geodata, transformer, monkeypatch):  # noqa: F811
        from services.map_generator import step_lm_bar_gates

        job = _job()
        assert _run(step_lm_bar_gates(["NO"], transformer, job)) == ([], None)
        points, meta = _run(step_lm_bar_gates(["SE"], transformer, job))
        assert points == [] and meta["status"] == "missing"
        monkeypatch.delenv("USER_GEODATA_DIR")
        points, meta = _run(step_lm_bar_gates(["SE"], transformer, job))
        assert points == [] and meta["status"] == "off"
        assert not getattr(job, "degradations", None)

    def test_an_unreadable_file_is_a_degraded_run(self, geodata, transformer, monkeypatch):  # noqa: F811
        from services import user_geodata
        from services.map_generator import step_lm_bar_gates

        _make_gpkg(geodata / FILE, [(2203, 0.0, _sweref(transformer, 500, 500))])
        monkeypatch.setattr(user_geodata, "_read_gpkg_points",
                            lambda *a: (_ for _ in ()).throw(user_geodata.BlockigUnreadable("x")))
        job = _job()
        assert _run(step_lm_bar_gates(["SE"], transformer, job))[0] == []
        assert [d["key"] for d in job.degradations] == ["lm_bar_gates_unreadable"]

    def test_the_pipeline_hands_them_to_the_generator(self):
        from services import map_generator

        source = inspect.getsource(map_generator._run_pipeline)
        assert "step_lm_bar_gates(" in source and "lm_bar_gates=lm_bar_gates" in source


# ------------------------------------------------------------------- the layer

TRACK = ({"width_m": 4.0, "highway_type": "track", "osm_id": 5}, [(500.0, 200.0), (500.0, 800.0)])


def _node(transformer, x, z, barrier="lift_gate", osm_id=77):  # noqa: F811
    return {"type": "Feature",
            "geometry": {"type": "Point", "coordinates": list(transformer.local_to_wgs84(x, z))},
            "properties": {"type": "opening", "barrier": barrier, "osm_id": osm_id}}


def _fence(transformer, *pts):  # noqa: F811
    return {"type": "Feature",
            "geometry": {"type": "LineString",
                         "coordinates": [list(transformer.local_to_wgs84(*p)) for p in pts]},
            "properties": {"osm_id": 9, "type": "fence", "fence_type": "chain_link"}}


class TestLayer:
    def test_written_as_the_military_gate_is(self, transformer):  # noqa: F811
        gen = _generator(transformer, None, barriers=_fc(_node(transformer, 500, 500)), roads=[TRACK])
        layer = gen._generate_bar_gates_layer()
        assert f'{BAR_GATE.cls} : "{{{BAR_GATE.guid}}}{BAR_GATE.path}"' in layer
        assert "bar_gate | BarGate_01 | osm node 77" in layer and " angles 0 " in layer
        assert "components" not in layer                 # nothing set on the bar
        block = gen.bar_gates_block()
        assert block["detected"] and block["placed"] == 1 and block["by_source"]["osm"] == 1

    @pytest.mark.parametrize("barrier,placed", [
        ("swing_gate", 1), ("lift_gate", 1), ("gate", 0), ("stile", 0)])
    def test_only_bar_gates(self, transformer, barrier, placed):  # noqa: F811
        gen = _generator(transformer, None, barriers=_fc(_node(transformer, 500, 500, barrier)),
                         roads=[TRACK])
        assert bool(gen._generate_bar_gates_layer()) == bool(placed)

    def test_the_national_rotation_runs_counter_clockwise(self, transformer):  # noqa: F811
        gen = _generator(transformer, None)
        gen.lm_bar_gates = [(*transformer.local_to_wgs84(500, 500), 30.0),
                            (*transformer.local_to_wgs84(500, 600), None)]
        assert [b.bearing for b in gen._mapped_bar_gates()] == [330.0, None]

    def test_trees_keep_off(self, transformer):  # noqa: F811
        gen = _generator(transformer, None, barriers=_fc(_node(transformer, 500, 500)), roads=[TRACK])
        before = len(gen._clear_ground)
        gen._generate_bar_gates_layer()
        assert any(g.contains(Point(504, 500)) for g in gen._clear_ground[before:])

    def test_a_fence_opens_for_the_whole_gate(self, transformer):  # noqa: F811
        fence = _fence(transformer, (400, 500), (600, 500))

        def nearest(node):
            gen = _generator(transformer, None, barriers=_fc(fence, node), roads=[TRACK])
            gen._generate_barriers_layer()
            runs = gen.barrier_result["runs"]
            assert len(runs) == 2                        # the opening is there
            assert gen.barrier_result["stats"]["openings"] == 1
            return gen, [LineString([(p[0], p[2]) for p in r.points]) for r in runs]

        _, plain = nearest(_node(transformer, 500, 500, "gate"))
        assert min(line.distance(Point(500, 500)) for line in plain) < 4.0
        gen, gated = nearest(_node(transformer, 500, 500))
        (gate,) = gen._bar_gates_for_map().placements
        assert all(not line.intersects(gate.footprint(0.2)) for line in gated)

    def test_not_at_the_military_gate(self, transformer):  # noqa: F811
        road = ({"width_m": 6.0, "highway_type": "unclassified", "osm_id": 5},
                [(500.0, 200.0), (500.0, 500.0)])
        base = _fc(_base(transformer, _square(400, 400, 600, 600), osm_id=100))
        nodes = _fc(_node(transformer, 500, 400), _node(transformer, 500, 250, osm_id=78))
        gen = _generator(transformer, base, barriers=nodes, roads=[road])
        assert any(p.kind == "gate" for p in gen._military_plan_for_map().placements)
        layer = gen._generate_bar_gates_layer()
        assert "osm node 78" in layer and "osm node 77" not in layer
        assert gen.bar_gates_block()["left_out"] == {"military_gate": 1}

    def test_nothing_without_a_barrier(self, transformer):  # noqa: F811
        gen = _generator(transformer, None, roads=[TRACK])
        assert gen._generate_bar_gates_layer() is None and gen.bar_gates_block() is None

    def test_a_failure_costs_only_the_gates(self, transformer, monkeypatch):  # noqa: F811
        import services.bar_gates as mod

        monkeypatch.setattr(mod, "plan_bar_gates", lambda *a, **k: 1 / 0)
        gen = _generator(transformer, None, barriers=_fc(_node(transformer, 500, 500)), roads=[TRACK])
        assert gen._generate_bar_gates_layer() is None
        assert gen.bar_gates_block()["failed"] is True


class TestReported:
    BLOCK = {"detected": True, "failed": False, "placed": 3, "by_source": {"national": 2, "osm": 1},
             "mapped": {"national": 2, "osm": 4}, "moved": 1, "left_out": {"road_class": 3},
             "layer": "Worlds/T_Layers/bar_gates.layer", "lantmateriet": {"status": "ok"}}

    def test_log_line(self):
        from services.map_generator import bar_gates_log

        text, level = bar_gates_log(self.BLOCK)
        assert level == "success" and "3 across" in text and "road class 3" in text
        assert bar_gates_log(None) is None and bar_gates_log({"failed": True})[1] == "warning"

    def test_guide_section(self):
        from services.setup_guide_generator import SetupGuideGenerator

        guide = SetupGuideGenerator("T", {"bar_gates": self.BLOCK})._bar_gates_section()
        assert "**3** bar gate(s) (`BarGate_01`)" in guide and "2 from the national" in guide
        assert SetupGuideGenerator("T", {})._bar_gates_section() == ""

    def test_manifest_valid_and_only_with_a_barrier(self):
        from services.import_manifest import build_import_manifest
        from tests.test_import_manifest import _validate

        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        manifest = build_import_manifest("T", {"bar_gates": self.BLOCK}, [], [])
        assert manifest["bar_gates"]["placed"] == 3
        assert _validate(json.loads(json.dumps(manifest)), schema) == []
        assert "bar_gates" not in build_import_manifest("T", {}, [], [])
