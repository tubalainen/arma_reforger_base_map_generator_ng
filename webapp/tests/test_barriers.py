"""#389: fences, walls, retaining walls and guard rails along OSM barriers."""

import math
import re

import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from config.barriers import (
    BARRIER_OPENING_HALF_M,
    BARRIER_ROAD_CLEARANCE_M,
    GUARD_RAIL_EDGE_M,
    WallFamily,
    WallGroup,
    WallPiece,
)
from services import barriers as br
from services.coordinate_transformer import CoordinateTransformer
from services.forest_planter import TerrainHeights

SIZE = (2048.0, 2048.0)
CELL = 2.0
N = 1025
BBOX = {"west": 10.40, "south": 61.09, "east": 10.44, "north": 61.11}

P2 = WallPiece("Prefabs/T/Fence_2m.et", "0000000000000002", "WallEntity", 2.0)
P4 = WallPiece("Prefabs/T/Fence_4m.et", "0000000000000004", "WallEntity", 4.0)
P8 = WallPiece("Prefabs/T/Fence_8m.et", "0000000000000008", "WallEntity", 8.0)
POLE = WallPiece("Prefabs/T/Fence_Pole.et", "00000000000000F0", "WallEntity", 0.2)
FAM = WallFamily(
    key="test_fence", generator_path="Prefabs/T/WG_Test.et", generator_guid="00000000000000AA",
    groups=(WallGroup((P2,)), WallGroup((P4,)), WallGroup((P8,))),
    last=POLE, overshoot=0.0,
)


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


@pytest.fixture(scope="module")
def slope():
    # 5 % up to the east, plus a hump along z.
    return _ground(lambda x, z: 40.0 + 0.05 * x + 3.0 * np.sin(z / 40.0))


def _feature(transformer, points, kind="fence", osm_id=1, **tags):
    props = {"type": kind, "barrier": kind, "osm_id": osm_id, "fence_type": "", "wall": "",
             "material": "", "height": "", "name": ""}
    props.update(tags)
    return {
        "type": "Feature",
        "geometry": {"type": "LineString",
                     "coordinates": [list(transformer.local_to_wgs84(x, z)) for x, z in points]},
        "properties": props,
    }


def _gate(transformer, x, z, osm_id=99):
    return {"type": "Feature",
            "geometry": {"type": "Point", "coordinates": list(transformer.local_to_wgs84(x, z))},
            "properties": {"type": "opening", "barrier": "gate", "osm_id": osm_id}}


def _fc(*features):
    return {"type": "FeatureCollection", "features": list(features)}


@pytest.fixture
def test_family(monkeypatch):
    monkeypatch.setattr(br, "family_for", lambda props: FAM)
    return FAM


def _plan(transformer, heights, *features, **kw):
    return br.plan_barriers(_fc(*features), transformer, heights, SIZE, **kw)


def _piece_ends(run):
    """World (x, z) start and end of every piece along its yaw."""
    o = np.asarray(run.points[0])
    out = []
    for p in run.pieces:
        yaw = math.radians(p.yaw + 90.0)           # undo UseXAsForward
        dx, dz = math.sin(yaw), math.cos(yaw)
        sx, sz = o[0] + p.x, o[2] + p.z
        out.append(((sx, sz), (sx + dx * p.piece.length, sz + dz * p.piece.length)))
    return out


# ---------------------------------------------------------------------------
# The port of WallGeneratorEntity.GenerateInStraightLine
# ---------------------------------------------------------------------------

class TestLayWall:
    def test_straight_line_longest_first_then_last_object(self):
        pieces = br.lay_wall([(0, 0, 0), (22, 0, 0)], FAM, seed=1)
        names = [p.piece.path.rsplit("_", 1)[1] for p in pieces]
        # 22 m: 8, 8, then 6 left -> 4, then 2 left -> nothing < 2; pole closes.
        assert names == ["8m.et", "8m.et", "4m.et", "Pole.et"]
        xs = [round(p.x, 3) for p in pieces]
        assert xs == [0.0, 8.0, 16.0, 20.0]

    def test_pieces_touch_end_to_end(self):
        pieces = br.lay_wall([(0, 0, 0), (40, 0, 30)], FAM, seed=1)
        for a, b in zip(pieces, pieces[1:]):
            end = np.array([a.x, a.y, a.z]) + np.array([0.8, 0.0, 0.6]) * a.piece.length
            assert np.allclose(end, [b.x, b.y, b.z], atol=1e-6)

    def test_yaw_matches_the_line(self):
        # Along +X a piece modelled along +X needs no turn; along +Z it is -90.
        assert br.lay_wall([(0, 0, 0), (10, 0, 0)], FAM, 1)[0].yaw == pytest.approx(0.0)
        assert br.lay_wall([(0, 0, 0), (0, 0, 10)], FAM, 1)[0].yaw == pytest.approx(-90.0)

    def test_paddings_are_applied(self):
        fam = WallFamily(key="p", generator_path="x", generator_guid="0" * 16,
                         groups=(WallGroup((P4,)),), pre_padding=-0.1, post_padding=-0.2,
                         overshoot=0.0, pre_pad_first=False)
        pieces = br.lay_wall([(0, 0, 0), (12, 0, 0)], fam, 1)
        # First piece not pre-padded (PrePadFirst 0); then step 4-0.2, pre -0.1.
        assert [round(p.x, 3) for p in pieces] == [0.0, 3.7, 7.4]

    def test_a_long_last_object_never_reaches_past_the_end(self):
        # PoleFence_01 ends on a 3.3 m panel the vanilla loop lays after the
        # line is used up; on a 4.7 m line it would end 1.7 m past the end
        # (in the road the line was cut at).
        end_panel = WallPiece("Prefabs/T/Fence_End.et", "00000000000000E0", "WallEntity", 3.3)
        fam = WallFamily(key="t", generator_path="g", generator_guid="00000000000000AA",
                         groups=(WallGroup((WallPiece("Prefabs/T/F3.et", "0000000000000003",
                                                      "WallEntity", 3.2),)),),
                         last=end_panel)
        for length in (4.7, 6.0, 9.5, 13.0, 31.0):
            pieces = br.lay_wall([(0, 0, 0), (length, 0, 0)], fam, seed=1)
            assert pieces
            assert max(p.x + p.piece.length for p in pieces) <= length + 0.3 + 1e-6

    def test_too_short_for_any_piece(self):
        assert br.lay_wall([(0, 0, 0), (1.5, 0, 0)], FAM, 1) == [] or all(
            p.piece is POLE for p in br.lay_wall([(0, 0, 0), (1.5, 0, 0)], FAM, 1))

    def test_follows_3d_segments(self):
        pieces = br.lay_wall([(0, 0, 0), (16, 4, 0)], FAM, 1)
        for p in pieces[:-1]:
            assert p.y == pytest.approx(p.x * 4 / 16, abs=1e-6)


# ---------------------------------------------------------------------------
# From OSM to runs
# ---------------------------------------------------------------------------

class TestPlan:
    def test_lays_a_fence(self, transformer, flat, test_family):
        out = _plan(transformer, flat, _feature(transformer, [(500, 500), (560, 500)]))
        assert out["stats"]["runs"] == 1
        run = out["runs"][0]
        assert run.length_m == pytest.approx(60.0, abs=0.2)
        assert len(run.pieces) >= 7
        assert all(p.y == pytest.approx(0.0, abs=1e-6) for p in run.pieces)

    def test_road_crossing_cuts_a_gap(self, transformer, flat, test_family):
        road = (LineString([(530, 400), (530, 600)]), 3.0)
        out = _plan(transformer, flat, _feature(transformer, [(500, 500), (560, 500)]), roads=[road])
        assert out["stats"]["runs"] == 2
        assert out["stats"]["cut_by_roads"] == 1
        clear = road[0].buffer(road[1] + BARRIER_ROAD_CLEARANCE_M - 0.01)
        for run in out["runs"]:
            for a, b in _piece_ends(run):
                assert not LineString([a, b]).intersects(clear)

    def test_no_piece_on_a_road_running_alongside(self, transformer, flat, test_family):
        road = (LineString([(400, 502), (700, 502)]), 4.0)
        out = _plan(transformer, flat, _feature(transformer, [(500, 500), (560, 500)]), roads=[road])
        assert out["stats"]["runs"] == 0

    def test_gate_node_opens_the_line(self, transformer, flat, test_family):
        out = _plan(transformer, flat, _feature(transformer, [(500, 500), (560, 500)]),
                    _gate(transformer, 530, 500))
        assert out["stats"]["openings"] == 1
        assert out["stats"]["runs"] == 2
        hole = Point(530, 500).buffer(BARRIER_OPENING_HALF_M - 0.01)
        for run in out["runs"]:
            for a, b in _piece_ends(run):
                assert not LineString([a, b]).intersects(hole)

    def test_keep_out_is_respected(self, transformer, flat, test_family):
        house = box(520, 490, 540, 510)
        out = _plan(transformer, flat, _feature(transformer, [(500, 500), (560, 500)]), keep_out=[house])
        assert out["stats"]["runs"] == 2
        for run in out["runs"]:
            for a, b in _piece_ends(run):
                assert not LineString([a, b]).intersects(house.buffer(-0.01))

    def test_guard_rail_on_the_road_is_pushed_to_its_edge(self, transformer, flat, test_family):
        road = (LineString([(400, 500), (700, 500)]), 3.5)
        rail = _feature(transformer, [(500, 501), (600, 501.5)], kind="guard_rail")
        out = _plan(transformer, flat, rail, roads=[road])
        assert out["stats"]["guard_rails_pushed"] == 1
        assert out["stats"]["runs"] == 1
        run = out["runs"][0]
        for x, _, z in run.points:
            assert z == pytest.approx(500 + 3.5 + GUARD_RAIL_EDGE_M, abs=0.05)

    @pytest.mark.parametrize("points", [[(500, 506), (600, 506)], [(600, 506), (500, 506)],
                                        [(500, 494), (600, 494)], [(600, 494), (500, 494)]])
    def test_guard_rail_beam_faces_the_road(self, transformer, flat, test_family, points):
        # #507: the beam hangs on the piece's local +Z, the left of the
        # laying direction. Whichever way OSM drew it, the road ends up there.
        road = (LineString([(400, 500), (700, 500)]), 3.5)
        out = _plan(transformer, flat, _feature(transformer, points, kind="guard_rail"), roads=[road])
        run = out["runs"][0]
        a, b = np.asarray(run.points[0]), np.asarray(run.points[-1])
        tx, tz = b[0] - a[0], b[2] - a[2]
        rx, rz = 0.0, 500.0 - a[2]           # towards the road
        assert rx * tz - rz * tx < 0         # road on the left
        for p in run.pieces:                 # piece +Z (world) points at the road
            yaw = math.radians(p.yaw)
            plus_z = (math.sin(yaw), math.cos(yaw))
            assert plus_z[1] * rz > 0

    def test_a_fence_on_the_road_is_not_pushed(self, transformer, flat, test_family):
        road = (LineString([(400, 500), (700, 500)]), 3.5)
        out = _plan(transformer, flat, _feature(transformer, [(500, 501), (600, 501.5)]), roads=[road])
        assert out["stats"]["guard_rails_pushed"] == 0
        assert out["stats"]["runs"] == 0

    def test_stands_on_the_ground(self, transformer, slope, test_family):
        out = _plan(transformer, slope, _feature(transformer, [(500, 300), (700, 520), (900, 530)]))
        run = out["runs"][0]
        o = np.asarray(run.points[0])
        xs = np.array([o[0] + p.x for p in run.pieces])
        zs = np.array([o[2] + p.z for p in run.pieces])
        ys = np.array([o[1] + p.y for p in run.pieces])
        gap = np.abs(ys - slope.at(xs, zs))
        assert len(run.pieces) > 20
        assert gap.max() < 0.25

    def test_half_outside_is_clipped_to_the_terrain(self, transformer, flat, test_family):
        out = _plan(transformer, flat, _feature(transformer, [(-100, 500), (60, 500)]))
        run = out["runs"][0]
        xs = [x for x, _, _ in run.points]
        assert min(xs) >= 0.99 and max(xs) == pytest.approx(60, abs=0.01)
        assert all(a[0] >= 0.99 for a, _ in _piece_ends(run))

    def test_a_stub_shorter_than_any_piece_is_not_laid(self, transformer, flat, test_family):
        out = _plan(transformer, flat, _feature(transformer, [(500, 500), (501.5, 500)]))
        assert out["stats"]["runs"] == 0 and out["stats"]["dropped_short"] == 1

    def test_origins_on_bumpy_ground(self, transformer, test_family):
        # Ruts and a ditch between the line's points: each origin is on the
        # ground, not on the chord (Lillehammer had 1.7 m before).
        bumpy = _ground(lambda x, z: 40.0 + 0.6 * np.sin(x / 1.3) + 0.4 * np.cos(z / 1.1))
        out = _plan(transformer, bumpy, _feature(transformer, [(500, 300), (700, 520)]))
        run = out["runs"][0]
        o = np.asarray(run.points[0])
        xs = np.array([o[0] + p.x for p in run.pieces])
        zs = np.array([o[2] + p.z for p in run.pieces])
        ys = np.array([o[1] + p.y for p in run.pieces])
        assert len(run.pieces) > 20
        assert np.abs(ys - bumpy.at(xs, zs)).max() < 0.01

    def test_outside_the_terrain(self, transformer, flat, test_family):
        out = _plan(transformer, flat, _feature(transformer, [(-100, 500), (-50, 500)]))
        assert out["stats"]["runs"] == 0 and out["stats"]["outside"] == 1


# ---------------------------------------------------------------------------
# The real families (config/barriers.py)
# ---------------------------------------------------------------------------

from config import barriers as cfg  # noqa: E402

_REF = re.compile(r"^\{[0-9A-F]{16}\}Prefab(s|Library)/.+\.et$")


class TestFamilies:
    def test_every_family_has_pieces_with_references(self):
        assert len(cfg.FAMILIES) >= 9
        for key, fam in cfg.FAMILIES.items():
            assert fam.key == key
            assert re.fullmatch(r"[0-9A-F]{16}", fam.generator_guid)
            assert fam.generator_path.startswith("Prefabs/WEGenerators/Walls/")
            lengths = [g.length for g in fam.groups]
            assert lengths == sorted(lengths) and lengths[0] > 0
            for g in fam.groups:
                for piece in g.pieces:
                    assert _REF.match(piece.reference), piece.reference
                    assert piece.length > 0 and piece.weight > 0

    @pytest.mark.parametrize("props, key", [
        ({"type": "fence"}, "pole_fence_01"),
        ({"type": "fence", "fence_type": "chain_link"}, "net_fence_03"),
        ({"type": "fence", "fence_type": "railing"}, "pipe_railing_01"),
        ({"type": "fence", "fence_type": "picket"}, "wooden_fence_01"),
        ({"type": "wall"}, "stone_wall_01"),
        ({"type": "wall", "material": "brick"}, "brick_wall_02"),
        ({"type": "wall", "wall": "concrete_panel"}, "concrete_wall_01"),
        ({"type": "retaining_wall"}, "stone_wall_01"),
        ({"type": "guard_rail"}, "crash_barrier_01"),
        ({"type": "hedge"}, None),
        ({"type": "opening"}, None),
    ])
    def test_family_for_tags(self, props, key):
        assert cfg.family_key(props) == key
        fam = cfg.family_for(props)
        assert (fam.key if fam else None) == key

    def test_real_family_lays_a_fence_on_the_ground(self, transformer, slope):
        out = _plan(transformer, slope, _feature(transformer, [(500, 300), (700, 520)]))
        run = out["runs"][0]
        assert run.family.key == "pole_fence_01"
        ends = _piece_ends(run)
        # consecutive pieces meet within the generator's paddings (the
        # family's broken-fence and lone-post variants leave a 3 m gap on
        # purpose, one pick in ten)
        gaps = [math.dist(ends[i][1], ends[i + 1][0]) for i in range(len(ends) - 2)]
        assert len(gaps) > 20 and float(np.median(gaps)) < 0.3
        assert sum(g > 0.5 for g in gaps) <= len(gaps) // 4
        covered = sum(math.dist(a, b) for a, b in ends)
        assert covered > 0.8 * math.dist((500, 300), (700, 520))


# ---------------------------------------------------------------------------
# OSM: the barriers category
# ---------------------------------------------------------------------------

class TestOsm:
    def _geo(self, pts):
        return [{"lon": x, "lat": y} for x, y in pts]

    def test_category_takes_lines_and_openings_not_hedges(self):
        from services.osm_service import CATEGORY_SELECTORS, split_elements_by_category

        assert any("guard_rail" in s and s.startswith("way") for s in CATEGORY_SELECTORS["barriers"])
        assert any("gate" in s and s.startswith("node") for s in CATEGORY_SELECTORS["barriers"])
        elements = [
            {"type": "way", "id": 1, "tags": {"barrier": "fence"}},
            {"type": "way", "id": 2, "tags": {"barrier": "retaining_wall"}},
            {"type": "way", "id": 3, "tags": {"barrier": "hedge"}},
            {"type": "node", "id": 4, "tags": {"barrier": "gate"}},
            {"type": "node", "id": 5, "tags": {"barrier": "bollard"}},
            {"type": "way", "id": 6, "tags": {"barrier": "guard_rail"}},
            {"type": "way", "id": 7, "tags": {"barrier": "kerb"}},
        ]
        buckets = split_elements_by_category(elements)
        assert [e["id"] for e in buckets["barriers"]] == [1, 2, 4, 6]
        assert 3 in [e["id"] for e in buckets["trees"]]

    def test_processor_keeps_lines_points_and_tags(self):
        from services.osm_service import _build_feature_collection

        elements = [
            {"type": "way", "id": 1, "tags": {"barrier": "fence", "fence_type": "chain_link"},
             "geometry": self._geo([(10.0, 61.0), (10.001, 61.0), (10.001, 61.001), (10.0, 61.0)])},
            {"type": "way", "id": 2, "tags": {"barrier": "wall", "material": "brick"},
             "geometry": self._geo([(10.0, 61.0)])},
            {"type": "node", "id": 3, "lat": 61.0, "lon": 10.0005, "tags": {"barrier": "gate"}},
            {"type": "node", "id": 4, "lat": 61.0, "lon": 10.0005, "tags": {"barrier": "bollard"}},
        ]
        fc = _build_feature_collection("barriers", elements)
        by_id = {f["properties"]["osm_id"]: f for f in fc["features"]}
        assert sorted(by_id) == [1, 3]
        assert by_id[1]["geometry"]["type"] == "LineString"
        assert len(by_id[1]["geometry"]["coordinates"]) == 4     # a closed fence stays a line
        assert by_id[1]["properties"]["type"] == "fence"
        assert by_id[1]["properties"]["fence_type"] == "chain_link"
        assert by_id[3]["geometry"]["type"] == "Point"
        assert by_id[3]["properties"]["type"] == "opening"


# ---------------------------------------------------------------------------
# The layer, the metadata block, the log line, the guide
# ---------------------------------------------------------------------------

def _generator(transformer, features, ground=40.0):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    g = np.full((N, N), ground, dtype=np.float32)
    g[0, 0] = 0.0
    return EnfusionProjectGenerator(
        map_name="T",
        metadata={
            "heightmap": {"dimensions": f"{N}x{N}", "grid_cell_size_m": CELL},
            "elevation": {"min_elevation_m": 0, "max_elevation_m": 100},
        },
        transformer=transformer, elevation_array=g,
        barrier_features=features,
    )


_CHILD = re.compile(r'^    (\w+) : "(\{[0-9A-F]{16}\}[^"]+)" \{\n     coords ([-\d.]+) ([-\d.]+) ([-\d.]+)\n'
                    r'     angles ([-\d.]+) ([-\d.]+) 0\n    \}', re.M)


class TestLayer:
    def test_layer_holds_lines_generators_and_real_pieces(self, transformer):
        fc = _fc(_feature(transformer, [(500, 500), (560, 500), (560, 540)], osm_id=11),
                 _feature(transformer, [(700, 700), (760, 700)], kind="wall", osm_id=12, material="brick"))
        gen = _generator(transformer, fc)
        layer = gen._generate_barriers_layer()
        assert layer
        assert layer.count("PolylineShapeEntity ") == 2
        pole = cfg.FAMILIES["pole_fence_01"]
        brick = cfg.FAMILIES["brick_wall_02"]
        assert f'WallGeneratorEntity : "{{{pole.generator_guid}}}{pole.generator_path}"' in layer
        assert f'WallGeneratorEntity : "{{{brick.generator_guid}}}{brick.generator_path}"' in layer
        assert "// osm way 11 | fence" in layer and "// osm way 12 | wall" in layer
        children = _CHILD.findall(layer)
        assert len(children) == gen.barriers_block()["pieces"] > 10
        known = {p.reference for f in cfg.FAMILIES.values() for g in f.groups for p in g.pieces}
        known |= {f.last.reference for f in cfg.FAMILIES.values() if f.last}
        known |= {f.first.reference for f in cfg.FAMILIES.values() if f.first}
        for cls, ref, *_ in children:
            assert ref in known and cls == "SCR_DestructibleEntity"
        assert "${" not in layer
        # flat ground: every piece stands at the generator's height
        assert {float(c[3]) for c in children} == {0.0}

    def test_keeps_off_the_road_as_written(self, transformer):
        # The road written to roads.layer is simplified and can run off its
        # OSM line; Workbench builds the written one. Here OSM has no road
        # at all and the written one crosses the fence at z 520.
        gen = _generator(transformer, _fc(_feature(transformer, [(500, 480), (500, 560)])))
        gen._road_lines_written = [({"width_m": 5}, [(400.0, 520.0), (700.0, 520.0)])]
        gen._generate_barriers_layer()
        runs = gen.barrier_result["runs"]
        assert len(runs) == 2
        for run in runs:
            for a, b in _piece_ends(run):
                assert LineString([a, b]).distance(LineString([(400, 520), (700, 520)])) >= 2.5 + 0.3

    def test_keeps_off_the_placed_building_box(self, transformer):
        # The prefab's measured box reaches past its OSM footprint; there is
        # no OSM building here at all, only the box buildings.layer placed.
        gen = _generator(transformer, _fc(_feature(transformer, [(500, 500), (560, 500)])))
        gen._building_boxes = [[(525.0, 495.0), (535.0, 495.0), (535.0, 505.0), (525.0, 505.0)]]
        gen._generate_barriers_layer()
        runs = gen.barrier_result["runs"]
        assert len(runs) == 2
        house = box(525, 495, 535, 505)
        for run in runs:
            for a, b in _piece_ends(run):
                # the 0.3 m margin less the family's negative pre-padding
                assert LineString([a, b]).distance(house) >= 0.2

    def test_trees_keep_off_the_line(self, transformer):
        gen = _generator(transformer, _fc(_feature(transformer, [(500, 500), (560, 500)])))
        gen._reset_tree_state()
        gen._generate_barriers_layer()
        assert any(g.contains(Point(530.0, 500.3)) for g in gen._clear_ground)

    @pytest.mark.parametrize("case", ["none", "empty", "off_terrain"])
    def test_nothing_to_lay_no_layer(self, transformer, case):
        features = {"none": None, "empty": _fc(),
                    "off_terrain": _fc(_feature(transformer, [(3000, 500), (3060, 500)]))}[case]
        gen = _generator(transformer, features)
        assert gen._generate_barriers_layer() is None

    def test_generate_all_writes_the_file(self, transformer, tmp_path):
        gen = _generator(transformer, _fc(_feature(transformer, [(500, 500), (560, 500)])))
        files = gen.generate_all(tmp_path)
        assert "barriers.layer" in files
        assert (tmp_path / "Worlds" / "T_Layers" / "barriers.layer").exists()
        assert "barriers.layer" not in _generator(transformer, None).generate_all(tmp_path / "b")

    def test_planning_failure_costs_nothing(self, transformer, monkeypatch):
        import services.barriers as mod

        monkeypatch.setattr(mod, "plan_barriers", lambda *a, **k: 1 / 0)
        gen = _generator(transformer, _fc(_feature(transformer, [(500, 500), (560, 500)])))
        assert gen._generate_barriers_layer() is None
        assert gen.barriers_block()["failed"] is True


class TestBlockLogGuide:
    def test_block_log_and_guide(self, transformer):
        from services.map_generator import barriers_block, barriers_log
        from services.setup_guide_generator import SetupGuideGenerator

        fc = _fc(_feature(transformer, [(500, 500), (560, 500)]), _gate(transformer, 530, 500))
        gen = _generator(transformer, fc)
        gen._generate_barriers_layer()
        block = barriers_block({"barriers": fc}, gen)
        assert block["detected"] and block["ways"] == 1
        assert block["runs"] == 2 and block["pieces"] > 4
        assert block["families"] == {"pole_fence_01": block["pieces"]}
        line, level = barriers_log(block)
        assert level == "success" and line.startswith(f"Barriers: {block['pieces']} wall pieces")
        guide = SetupGuideGenerator("T", {"barriers": block})._barriers_section()
        assert "Step 5.1d" in guide and "| fence | 2 |" in guide

    def test_no_barriers(self, transformer):
        from services.map_generator import barriers_block, barriers_log
        from services.setup_guide_generator import SetupGuideGenerator

        gen = _generator(transformer, None)
        assert barriers_block({}, gen) == {"detected": False}
        assert barriers_log({"detected": False}) is None
        assert SetupGuideGenerator("T", {"barriers": {"detected": False}})._barriers_section() == ""

    def test_manifest_carries_the_block_and_validates(self, transformer):
        import json
        from pathlib import Path

        from services.import_manifest import build_import_manifest
        from services.map_generator import barriers_block
        from tests.test_import_manifest import _validate

        schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                             "import_manifest.schema.json").read_text(encoding="utf-8"))
        fc = _fc(_feature(transformer, [(500, 500), (560, 500)]))
        gen = _generator(transformer, fc)
        gen._generate_barriers_layer()
        for block in (barriers_block({"barriers": fc}, gen), {"detected": False}, None):
            metadata = {"barriers": block} if block is not None else {}
            manifest = build_import_manifest("T", metadata, [], [])
            assert manifest["barriers"] == (block or {"detected": False})
            assert _validate(json.loads(json.dumps(manifest)), schema) == []


class TestTheCutAreasAreAskedPrepared:
    """Each way asks the roads', the openings' and the keep-out's joined
    outline whether it reaches it. Prepared outlines answer the same."""

    def test_the_same_runs_with_and_without(self, transformer, flat, test_family, monkeypatch):
        from shapely.geometry import LineString, box

        rng = np.random.default_rng(11)
        size = float(SIZE if not isinstance(SIZE, tuple) else SIZE[0])
        ways, gates = [], []
        for k in range(60):
            x, z = rng.uniform(60, size - 160, 2)
            pts = [(x, z)]
            for _ in range(int(rng.integers(1, 5))):
                pts.append((pts[-1][0] + rng.uniform(-40, 60), pts[-1][1] + rng.uniform(-40, 60)))
            # A guard rail now and then: its own cut area is joined (and
            # prepared) only when one asks.
            ways.append(_feature(transformer, pts, kind="guard_rail" if k % 9 == 5 else "fence",
                                 osm_id=k + 1))
            if k % 4 == 0:
                gates.append(_gate(transformer, (pts[0][0] + pts[1][0]) / 2,
                                   (pts[0][1] + pts[1][1]) / 2, osm_id=500 + k))
        roads = [(LineString([(rng.uniform(0, size), 0.0), (rng.uniform(0, size), size)]), 3.0)
                 for _ in range(8)]
        keep_out = [box(x, z, x + 14, z + 10) for x, z in rng.uniform(40, size - 60, (150, 2))]

        def plan():
            got = _plan(transformer, flat, *ways, *gates, roads=roads, keep_out=keep_out)
            runs = [(r.osm_id, r.kind, r.points, [(p.piece.path, p.x, p.z, p.yaw) for p in r.pieces])
                    for r in got["runs"]]
            return runs, got["stats"]

        import shapely

        prepared = []
        real = shapely.prepare
        monkeypatch.setattr(shapely, "prepare", lambda g, **kw: (prepared.append(g), real(g, **kw))[1])
        with_runs, with_stats = plan()
        assert len(prepared) >= 4, "roads, rail roads, openings and keep-out"
        # It is the prepared area that is asked: a way asking the area does
        # not use the area's index (measured 200 times slower).
        import inspect
        import re

        source = inspect.getsource(br.plan_barriers) + inspect.getsource(br.plan_carriageway_rails)
        assert not re.search(r"\bgeom\.intersects\((?!cut\b)", source)
        assert len(re.findall(r"\b(?:cut|opening_area|blocked|deck_area|osm_area)\.intersects\(geom\)", source)) == 6
        monkeypatch.setattr(shapely, "prepare", lambda g, **kw: None)
        without_runs, without_stats = plan()
        assert with_runs == without_runs and with_stats == without_stats
        # Populated: every kind of cut happens in this scene.
        assert with_stats["cut_by_roads"] > 0 and with_stats["cut_by_openings"] > 0
        assert len(with_runs) > 40
        free = _plan(transformer, flat, *ways, *gates, roads=roads)
        assert free["stats"]["length_m"] > with_stats["length_m"], "the keep-out cuts some"
