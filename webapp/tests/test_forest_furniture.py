"""Forest decoration phase 2: deer stands, feed racks, anthills, bark-beetle
traps and timber stacks (services/forest_furniture.py).

Presence first: the scene below must give at least one object of every kind
before any rule about where they go is checked, so no rule passes on an
empty plan.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, box

from config.forest_furniture import (
    DEER_STAND_FACING_JITTER_DEG,
    DEER_STAND_INSIDE_M,
    DEER_STAND_MIN_SPACING_M,
    DEER_STAND_ROAD_M,
    FEED_RACK_INSIDE_M,
    FEED_RACK_STAND_M,
    FEED_RACK_TRACK_M,
    FURNITURE_PREFABS,
    TIMBER_STACK_EDGE_M,
)
from services import forest_furniture as ff
from services.forest_planter import TerrainHeights

CELL = 2.0
W = 4000.0
CONIFER = box(200, 200, 3000, 3800)
BIRCH = box(200, 3800, 3000, 3990)
FIELD = box(3000, 200, 3900, 3800)
MAIN_X = 3100.0
TRACK_Z = (600.0, 1400.0, 2200.0, 3000.0)
OSM_STAND = (1000.0, 1000.0)


def _ground(x, z):
    return 100.0 + 0.01 * np.asarray(x, dtype=float)


def _heights() -> TerrainHeights:
    n = int(W / CELL) + 1
    xs = np.arange(n) * CELL
    return TerrainHeights(np.tile(_ground(xs, 0), (n, 1)), CELL)


def _roads():
    roads = [ff.Road(((MAIN_X, 0.0), (MAIN_X, W)), 3.0, "tertiary", "asphalt")]
    for z in TRACK_Z:
        roads.append(ff.Road(((MAIN_X, z), (800.0, z)), 2.25, "track", ""))
    return roads


def _clear(roads):
    return [LineString(r.coords).buffer(r.half_width_m + 1.5) for r in roads]


def _inputs(seed=1, **kw):
    roads = _roads()
    args = dict(
        width_m=W, depth_m=W, heights=_heights(),
        forests=[(CONIFER, "coniferous"), (BIRCH, "deciduous")],
        open_land=[FIELD], roads=roads, clear=_clear(roads),
        osm_stands=[OSM_STAND], seed=seed,
    )
    args.update(kw)
    return ff.FurnitureInputs(**args)


@pytest.fixture(scope="module")
def plan():
    return ff.plan_forest_furniture(_inputs())


def _of(plan, kind):
    return [o for o in plan.objects if o.kind == kind]


# --------------------------------------------------------------------------- presence


def test_every_kind_is_placed(plan):
    counts = plan.counts()
    for kind in ff.KINDS:
        assert counts[kind] > 0, (kind, plan.stats)
    assert sum(plan.prefab_counts().values()) == len(plan.objects)


def test_osm_stand_is_placed_where_mapped(plan):
    osm = [o for o in _of(plan, "deer_stand") if o.source == "osm"]
    assert len(osm) == 1
    assert (osm[0].x, osm[0].z) == OSM_STAND
    assert plan.stats["deer_stand_osm_placed"] == 1


def test_deterministic_and_seeded(plan):
    again = ff.plan_forest_furniture(_inputs())
    assert [(o.key, round(o.x, 6), round(o.z, 6)) for o in again.objects] == \
        [(o.key, round(o.x, 6), round(o.z, 6)) for o in plan.objects]
    other = ff.plan_forest_furniture(_inputs(seed=2))
    assert [(o.x, o.z) for o in other.objects] != [(o.x, o.z) for o in plan.objects]


# --------------------------------------------------------------------------- deer stands


def test_rule_stands_sit_in_the_edge_facing_the_field(plan):
    roads = shapely.union_all([LineString(r.coords) for r in _roads()])
    rule = [o for o in _of(plan, "deer_stand") if o.source == "rule"]
    assert rule
    for o in rule:
        p = Point(o.x, o.z)
        assert CONIFER.contains(p)
        inside = CONIFER.exterior.distance(p)
        assert DEER_STAND_INSIDE_M[0] - 0.6 <= inside <= DEER_STAND_INSIDE_M[1] + 0.1
        # The field is east: the edge it faces is x = 3000.
        assert 3000 - o.x == pytest.approx(inside, abs=0.6)
        d = roads.distance(p)
        assert DEER_STAND_ROAD_M[0] <= d <= DEER_STAND_ROAD_M[1]
        # Local -Z faces the open ground (east, bearing 90): yaw -90 +- 20.
        assert abs(ff._wrap(o.yaw - (-90.0))) <= DEER_STAND_FACING_JITTER_DEG + 0.01


def test_stands_keep_their_spacing(plan):
    stands = _of(plan, "deer_stand")
    for i, a in enumerate(stands):
        for b in stands[i + 1:]:
            assert math.hypot(a.x - b.x, a.z - b.z) >= DEER_STAND_MIN_SPACING_M


def test_no_open_land_no_rule_stands():
    p = ff.plan_forest_furniture(_inputs(open_land=[]))
    assert all(o.source == "osm" for o in _of(p, "deer_stand"))
    assert len(_of(p, "deer_stand")) == 1


# --------------------------------------------------------------------------- feed racks


def test_feed_racks_near_a_stand_inside_beside_a_track(plan):
    stands = _of(plan, "deer_stand")
    tracks = shapely.union_all([LineString(r.coords) for r in _roads()[1:]])
    racks = _of(plan, "feed_rack")
    assert racks
    for o in racks:
        p = Point(o.x, o.z)
        near = min(math.hypot(o.x - s.x, o.z - s.z) for s in stands)
        assert FEED_RACK_STAND_M[0] <= near <= FEED_RACK_STAND_M[1]
        assert FEED_RACK_INSIDE_M[0] <= CONIFER.exterior.distance(p) <= FEED_RACK_INSIDE_M[1]
        assert FEED_RACK_TRACK_M[0] - 0.01 <= tracks.distance(p) <= FEED_RACK_TRACK_M[1] + 0.01
    assert {o.key for o in racks} <= {"FeedRack_01", "FeedRack_02"}


# --------------------------------------------------------------------------- anthills, traps


def test_anthills_and_traps_only_in_coniferous_forest(plan):
    for kind in ("anthill", "beetle_trap"):
        objs = _of(plan, kind)
        assert objs
        xs = np.array([o.x for o in objs])
        zs = np.array([o.z for o in objs])
        assert shapely.contains_xy(CONIFER, xs, zs).all(), kind
        assert not shapely.contains_xy(BIRCH, xs, zs).any(), kind


def test_anthills_are_spaced(plan):
    from scipy.spatial import cKDTree

    xz = np.array([(o.x, o.z) for o in _of(plan, "anthill")])
    assert len(xz) > 10
    assert not cKDTree(xz).query_pairs(30.0 - 1e-6)


def test_traps_stand_beside_a_track_facing_it(plan):
    tracks = shapely.union_all([LineString(r.coords) for r in _roads()[1:]])
    for o in _of(plan, "beetle_trap"):
        d = tracks.distance(Point(o.x, o.z))
        assert 2.25 + 2.0 - 0.01 <= d <= 2.25 + 10.0 + 0.01
        # Tracks run east-west: facing them is yaw 0 or 180.
        assert min(abs(ff._wrap(o.yaw)), abs(ff._wrap(o.yaw - 180))) < 1.0


# --------------------------------------------------------------------------- timber stacks


def _stacks(plan):
    out: dict[int, list] = {}
    for o in _of(plan, "timber_stack"):
        out.setdefault(o.group, []).append(o)
    return out


def test_stacks_are_vanilla_compositions(plan):
    stacks = _stacks(plan)
    assert stacks
    for pieces in stacks.values():
        keys = [o.key for o in pieces]
        family = {k.split("_")[1] for k in keys if k.startswith("WoodPile")}
        assert len(family) == 1, keys                      # 01 or 02, never mixed
        piles = [o for o in pieces if o.key.startswith("WoodPile")]
        ends = [o for o in piles if "end" in o.key.lower()]
        assert len(ends) >= 2
        # Every piece is upright at the stack's yaw or turned by 180, except
        # the loose logs.
        yaws = {round(ff._wrap(o.yaw)) % 180 for o in piles}
        assert len(yaws) == 1


def test_stacks_lie_beside_a_track_off_the_carriageway(plan):
    tracks = [LineString(r.coords) for r in _roads()[1:]]
    for pieces in _stacks(plan).values():
        piles = [o for o in pieces if o.key.startswith("WoodPile")]
        foot = shapely.union_all([
            ff.box_polygon(FURNITURE_PREFABS[o.key], o.x, o.z, o.yaw) for o in piles])
        d = min(t.distance(foot) for t in tracks) - 2.25
        assert TIMBER_STACK_EDGE_M[0] - 0.3 <= d <= TIMBER_STACK_EDGE_M[1] + 0.3


def test_stack_pieces_sit_on_the_ground(plan):
    for o in _of(plan, "timber_stack"):
        g = float(_ground(o.x, o.z))
        tier = o.y - g > 1.0
        lift = 1.40 if tier else 0.0
        assert o.y - lift == pytest.approx(g, abs=0.1), o


# --------------------------------------------------------------------------- heights, ground


def test_heights_follow_the_probe(plan):
    for o in plan.objects:
        prefab = FURNITURE_PREFABS[o.key]
        if prefab.relative_y:
            assert o.y == 0.0
        elif o.kind != "timber_stack":
            assert o.y == pytest.approx(float(_ground(o.x, o.z)), abs=0.1)


def test_nothing_on_the_clear_ground(plan):
    clear = shapely.union_all(_clear(_roads()))
    for o in plan.objects:
        if o.key.startswith("WoodLog"):
            continue
        assert not ff.box_polygon(FURNITURE_PREFABS[o.key], o.x, o.z, o.yaw).intersects(clear), o


def test_every_object_is_in_its_cleared_ground(plan):
    cleared = shapely.union_all(plan.footprints)
    xs = np.array([o.x for o in plan.objects])
    zs = np.array([o.z for o in plan.objects])
    assert shapely.contains_xy(cleared, xs, zs).all()


def test_objects_do_not_overlap():
    p = ff.plan_forest_furniture(_inputs())
    singles = [o for o in p.objects if o.kind != "timber_stack"]
    boxes = [ff.box_polygon(FURNITURE_PREFABS[o.key], o.x, o.z, o.yaw) for o in singles]
    tree = shapely.STRtree(boxes)
    for i, b in enumerate(boxes):
        hits = [j for j in tree.query(b, predicate="intersects") if j != i]
        assert not hits


def test_steep_ground_gets_no_stack():
    n = int(W / CELL) + 1
    xs = np.arange(n) * CELL
    steep = TerrainHeights(np.tile(100.0 + 0.3 * xs, (n, 1)), CELL)
    p = ff.plan_forest_furniture(_inputs(heights=steep))
    assert p.counts()["timber_stack"] == 0
    assert p.stats["timber_stack_sites"].get("steep", 0) > 0


@pytest.mark.parametrize("axis", ["along", "across"])
def test_gentle_slope_still_gets_stacks(axis):
    """A 5 % slope (ordinary forest-road ground, along or across the
    tracks) keeps its stacks; each piece still sits on level-enough ground
    under itself."""
    n = int(W / CELL) + 1
    ramp = 100.0 + 0.05 * np.arange(n) * CELL
    grid = np.tile(ramp, (n, 1)) if axis == "along" else np.tile(ramp[:, None], (1, n))
    heights = TerrainHeights(grid, CELL)
    p = ff.plan_forest_furniture(_inputs(heights=heights))
    stacks = _of(p, "timber_stack")
    assert p.counts()["timber_stack"] > 0, p.stats["timber_stack_sites"]
    for o in stacks:
        prefab = FURNITURE_PREFABS[o.key]
        _, rise = ff.ground_y(prefab, heights, o.x, o.z, o.yaw)
        assert rise <= ff.TIMBER_STACK_MAX_RISE_M + 1e-6


def _ramp_across_tracks():
    """A 5 % slope across the tracks (TerrainHeights row 0 is the north
    edge, so it rises southward): the loose logs, which lie square to the
    track, run down the fall line."""
    n = int(W / CELL) + 1
    ramp = 100.0 + 0.05 * np.arange(n) * CELL
    return (TerrainHeights(np.tile(ramp[:, None], (1, n)), CELL),
            (lambda x, z: 100.0 + 0.05 * (W - z)))


def _log_line_gap(o, ground):
    """Largest gap between a loose log's axis and the ground under it, over
    its length (positive pitch lifts local +Z, forest_decor.axes_to_angles)."""
    prefab = FURNITURE_PREFABS[o.key]
    p, yaw = math.radians(o.pitch), math.radians(o.yaw)
    worst = 0.0
    for s in np.linspace(prefab.min_z, prefab.max_z, 7):
        x = o.x + s * math.cos(p) * math.sin(yaw)
        z = o.z + s * math.cos(p) * math.cos(yaw)
        worst = max(worst, abs(o.y + s * math.sin(p) - ground(x, z)))
    return worst


def test_loose_logs_lie_along_a_slope():
    """#535: a loose log down a slope lies tilted on the ground, as
    vanilla's do. Upright and lowered to its lowest corner it sank by about
    its own height at the middle, and the navmesh no longer carved it
    (measured: 0 of 32 such logs carved, 21 of 32 tilted ones)."""
    heights, ground = _ramp_across_tracks()
    p = ff.plan_forest_furniture(_inputs(heights=heights))
    logs = [o for o in _of(p, "timber_stack") if o.key.startswith("WoodLog")]
    assert len(logs) >= 3, p.stats["timber_stack_sites"]          # presence first
    tilted = [o for o in logs if abs(o.pitch) > 1.0]
    assert len(tilted) == len(logs), [(o.key, o.pitch) for o in logs]
    for o in logs:
        # Down the fall line: the slope is about 2.9 degrees.
        assert abs(abs(o.pitch) - math.degrees(math.atan(0.05))) < 1.5, o
        assert _log_line_gap(o, ground) < 0.05, o
        # The middle sits on the ground, not sunk into it.
        assert o.y == pytest.approx(ground(o.x, o.z), abs=0.05), o


def test_loose_logs_lie_flat_on_flat_ground(plan):
    logs = [o for o in _of(plan, "timber_stack") if o.key.startswith("WoodLog")]
    assert logs
    for o in logs:
        # The fixture's ground rises 1 % along X: the logs tilt with it a
        # little, and every other piece stays upright.
        assert abs(o.pitch) < 1.0 and abs(o.roll) < 1.0, o
        assert _log_line_gap(o, lambda x, z: float(_ground(x, z))) < 0.05, o
    for o in p_upright(plan):
        assert o.pitch == 0.0 and o.roll == 0.0, o


def p_upright(plan):
    return [o for o in plan.objects if not o.key.startswith("WoodLog")]


def test_taken_index_matches_brute_force():
    """The batched footprint index answers like a plain scan, across
    several rebuilds."""
    pl = ff._Planner(_inputs())
    rng = np.random.default_rng(3)
    boxes = []
    for _ in range(3 * ff._TAKEN_BATCH + 17):
        x, z = rng.uniform(300, 2900, 2)
        b = box(x, z, x + 3, z + 3)
        if pl.free(b):
            pl.take(b, b)
            boxes.append(b)
    assert len(boxes) > 2 * ff._TAKEN_BATCH
    for _ in range(400):
        x, z = rng.uniform(300, 2900, 2)
        q = box(x, z, x + 3, z + 3)
        assert pl._taken_hits(q) == any(b.intersects(q) for b in boxes)


def test_budget_thins_anthills():
    p = ff.plan_forest_furniture(_inputs(max_objects=60))
    assert len(p.objects) <= 60 + 40          # stacks are whole
    assert p.counts()["anthill"] < 60


# --------------------------------------------------------------------------- helpers


def test_local_axes():
    x, z = ff.local_to_world(0, 0, 90.0, 0.0, 1.0)     # +Z at yaw 90 is east
    assert (float(x), float(z)) == pytest.approx((1.0, 0.0))
    x, z = ff.local_to_world(0, 0, 90.0, 1.0, 0.0)     # +X at yaw 90 is south
    assert (float(x), float(z)) == pytest.approx((0.0, -1.0))
    assert ff.bearing(1, 0) == pytest.approx(90.0)


def test_is_forest_track():
    assert ff.is_forest_track(ff.Road(((0, 0), (1, 1)), 2, "track", ""))
    assert ff.is_forest_track(ff.Road(((0, 0), (1, 1)), 2, "service", "gravel"))
    assert not ff.is_forest_track(ff.Road(((0, 0), (1, 1)), 2, "service", "asphalt"))
    assert not ff.is_forest_track(ff.Road(((0, 0), (1, 1)), 2, "primary", "gravel"))
    # Untagged surface: a minor road counts, a service road (driveway, yard) does not.
    assert ff.is_forest_track(ff.Road(((0, 0), (1, 1)), 2, "unclassified", ""))
    assert not ff.is_forest_track(ff.Road(((0, 0), (1, 1)), 2, "service", ""))


def test_render(plan):
    text = "\n".join(ff.render_layer(plan))
    stand = FURNITURE_PREFABS["DeerStand_01"]
    assert f'SCR_DestructibleBuildingEntity : "{stand.reference}"' in text
    assert re.search(r'SCR_DestructibleBuildingEntity : "[^"]+" \{\n coords \S+ 0\.000 ', text)
    trap = FURNITURE_PREFABS["BarkBeetleTrap_E_01"]
    assert f'SCR_DestructibleEntity : "{trap.reference}"' in text
    assert text.count(" coords ") == len(plan.objects)
    # A loose log carries its tilt (#535); the rest are written upright.
    log = next(o for o in plan.objects if o.key.startswith("WoodLog") and o.pitch)
    assert f" angles {log.pitch:.3f} {log.yaw:.2f} {log.roll:.3f}\n" in text
    assert re.search(r'DeerStand_01\.et" \{\n coords [^\n]+\n angles 0\.000 \S+ 0\.000\n', text)


def test_probe_facts():
    # The #306 trap: only the stand, a building, is relative to the ground.
    rel = {k for k, p in FURNITURE_PREFABS.items() if p.relative_y}
    assert rel == {"DeerStand_01"}
    assert FURNITURE_PREFABS["DeerStand_01"].cls == "SCR_DestructibleBuildingEntity"
    for p in FURNITURE_PREFABS.values():
        assert re.fullmatch(r"[0-9A-F]{16}", p.guid) and p.path.endswith(".et")
        assert p.min_x < p.max_x and p.min_z < p.max_z and p.min_y < p.max_y


# --------------------------------------------------------------------------- OSM, flags


def test_hunting_stands_are_fetched_and_kept():
    from services import osm_service
    from services.landmarks import landmark_kind, plan_landmarks

    assert any('"amenity"="hunting_stand"' in q
               for q in osm_service.CATEGORY_SELECTORS["landmarks"])
    feats = osm_service._process_landmark_elements([
        {"type": "node", "id": 7, "lat": 0.5, "lon": 0.5, "tags": {"amenity": "hunting_stand"}},
    ])
    assert feats[0]["properties"]["amenity"] == "hunting_stand"
    assert landmark_kind(feats[0]["properties"]) == (None, "hunting_stand")

    class T:
        def wgs84_to_local_arrays(self, lon, lat):
            return np.asarray(lon) * 1000, np.asarray(lat) * 1000

    spots, stats = plan_landmarks({"features": feats}, T(), (1000.0, 1000.0))
    assert not spots and not stats              # not a landmark left out
    assert ff.osm_hunting_stands(T(), {"features": feats}) == [(500.0, 500.0)]


def test_hunting_stand_tower_follows_the_flag():
    """With forest furniture off, a hunting stand mapped as a tower stays the
    landmark tower it was before; with it on, the deer stand takes it."""
    from config.landmarks import LANDMARK_TOWER_TYPES
    from services.landmarks import landmark_kind

    tower_type = sorted(LANDMARK_TOWER_TYPES)[0]
    tower = {"amenity": "hunting_stand", "man_made": "tower", "tower_type": tower_type}
    assert landmark_kind(tower, forest_furniture=True) == (None, "hunting_stand")
    off_kind, _ = landmark_kind(tower, forest_furniture=False)
    assert off_kind == landmark_kind({"man_made": "tower", "tower_type": tower_type})[0]
    assert off_kind is not None
    plain = {"amenity": "hunting_stand"}
    assert landmark_kind(plain, forest_furniture=False) == (None, "hunting_stand")


def test_hunting_stand_matches_the_landmarks_category():
    from services import osm_service

    assert osm_service._matches_category("landmarks", "node", {"amenity": "hunting_stand"})
    assert not osm_service._matches_category("landmarks", "node", {"amenity": "bench"})


def test_feature_flag():
    from services.map_generator import forest_furniture_requested, forest_furniture_log

    assert forest_furniture_requested({})
    assert forest_furniture_requested({"features": {}})
    assert not forest_furniture_requested({"features": {"forest_furniture": False}})
    assert forest_furniture_log({"placed": {"deer_stand": 2, "anthill": 0}}) == \
        "Forest furniture: 2 deer stand(s)"
    assert forest_furniture_log({}) == ""


def test_manifest_block():
    from services.import_manifest import _forest_furniture

    assert _forest_furniture(None)["detected"] is False
    block = _forest_furniture({"object_count": 3, "placed": {"deer_stand": 1}})
    assert block["detected"] and block["layer"] == "forest_furniture.layer"


def test_manifest_block_validates_against_the_schema():
    import json
    from pathlib import Path

    from services.import_manifest import _forest_furniture
    from tests.test_import_manifest import _validate

    schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" /
                         "import_manifest.schema.json").read_text(encoding="utf-8"))
    sub = schema["properties"]["forest_furniture"]
    block = _forest_furniture({
        "enabled": True, "placed": {"deer_stand": 2, "timber_stack": 1},
        "by_prefab": {"DeerStand_01": 2, "WoodPile_01_A": 3}, "object_count": 5,
        "stats": {"forest_ha": 120.5, "timber_stack_sites": {"wet": 2}}, "failed": False})
    assert block["detected"] is True
    assert _validate(json.loads(json.dumps(block)), sub, root=schema) == []
    assert _validate(_forest_furniture(None), sub, root=schema) == []
    assert _validate({**block, "bogus": 1}, sub, root=schema) != []    # the schema does bite


# --------------------------------------------------------------------------- the generator


class TestTheGenerator:
    @pytest.fixture(scope="class")
    def generated(self, tmp_path_factory):
        from tests.test_forest_planter import _collection, _generate, _poly, _ring

        forest = [_poly(_ring(0.2, 0.2, 1.2, 1.8), leaf_type="needleleaved")]
        land_use = _collection(_poly(_ring(1.2, 0.2, 1.9, 1.8), type="farmland"))
        road = {
            "osm_id": 9, "name": "", "highway_type": "track", "surface": "gravel",
            "width_m": 4.5, "is_bridge": False, "is_tunnel": False,
            "enfusion_prefab": "RG_TrailGravel_01",
            "spline_points": [{"x": 1.3 - i * 0.05, "y": 1.0, "z": 0} for i in range(21)],
            "point_count": 21,
        }
        gen, layers = _generate(tmp_path_factory.mktemp("furniture"), forest=forest,
                                land_use=land_use, road=road)
        return gen, layers

    def test_the_layer_is_written_and_counted(self, generated):
        gen, layers = generated
        assert "forest_furniture" in layers, gen.forest_furniture_summary()
        summary = gen.forest_furniture_summary()
        assert summary["object_count"] > 0 and not summary["failed"]
        body = layers["forest_furniture"]
        assert body.count("\n coords ") == summary["object_count"]
        assert sum(summary["by_prefab"].values()) == summary["object_count"]
        assert summary["placed"]["anthill"] > 0

    def test_trees_keep_off_the_furniture(self, generated):
        from tests.test_forest_planter import _all_trees

        gen, layers = generated
        trees = _all_trees(layers["vegetation"])
        assert len(trees)
        cleared = shapely.union_all(gen.furniture_plan.footprints)
        assert not shapely.contains_xy(cleared, trees[:, 0], trees[:, 2]).any()

    def test_off_means_no_layer(self, tmp_path):
        from tests.test_forest_planter import _generate

        from services.enfusion_project_generator import EnfusionProjectGenerator

        orig = EnfusionProjectGenerator.__init__

        def off(self, *a, **kw):
            orig(self, *a, **kw)
            self.forest_furniture = False

        EnfusionProjectGenerator.__init__ = off
        try:
            gen, layers = _generate(tmp_path)
        finally:
            EnfusionProjectGenerator.__init__ = orig
        assert "forest_furniture" not in layers
        assert gen.forest_furniture_summary()["enabled"] is False
