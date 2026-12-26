"""Dead wood and understory in the planted forests (forest decoration plan,
phase 1).

Every guard is checked against a populated control first: the same ground
without the thing that should keep the decoration out holds decoration.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, box

import services.forest_decor as fd
from config.forest_decor import (
    BUSHES_PER_HA,
    CONIFEROUS,
    DEAD_PER_HA,
    DEAD_SWAP,
    DECIDUOUS,
    FALLEN_TREE_EDGE_M,
    FALLEN_TREE_ROAD_M,
    LOG_GROUND_TOLERANCE_M,
    LOG_MIN_GAP_M,
    LOGS_PER_HA,
    MIXED,
    STUMP_PATCH_SHARE,
    STUMPS_PER_HA,
)
from config.forest_trees import FOREST_RECIPES, TREE_MIN_SPACING_M
from services.forest_decor import (
    DEBRIS_KINDS,
    axes_to_angles,
    decorate_forest,
    lay_on_ground,
    render_debris,
)
from services.forest_planter import GroundMask, TerrainHeights, plant_forest

CELL = 2.0


def _ground(size_m=1200.0, kind="plane"):
    n = int(size_m / CELL) + 1
    x = np.arange(n) * CELL
    z = (n - 1 - np.arange(n)) * CELL               # row 0 at the north edge
    xx, zz = np.meshgrid(x, z)
    if kind == "plane":
        g = 50.0 + 0.03 * xx - 0.01 * zz
    elif kind == "flat":
        g = np.full_like(xx, 50.0)
    elif kind == "rolling":
        g = 50.0 + 4.0 * np.sin(xx / 35.0) + 3.0 * np.cos(zz / 47.0)
    else:                                            # bumps a log cannot bridge
        g = 50.0 + 0.6 * np.sin(xx / 2.5) * np.cos(zz / 3.0)
    return TerrainHeights(g, CELL)


FOREST = box(100, 100, 700, 700)                     # 36 ha


def _decorate(generator=CONIFEROUS, forest=FOREST, area=None, heights=None, seed=3, **kw):
    heights = heights or _ground()
    area = forest if area is None else area
    recipe = FOREST_RECIPES[generator]
    trees = plant_forest(area, recipe, heights, 11, keep_off=kw.get("keep_off"))
    return trees, decorate_forest(trees, recipe, generator, forest, area, heights, seed, **kw)


def _of(done, name_part):
    """Rows of ``done.trees`` whose prefab path contains ``name_part``."""
    paths = np.array([k.path for k in done.recipe.species])
    return np.char.find(paths[done.trees.kind].astype(str), name_part) >= 0


@pytest.fixture(scope="module")
def conifer():
    return _decorate()


# ---------------------------------------------------------------------------
# Orientation: the angle convention measured in Workbench
# ---------------------------------------------------------------------------

# Seven angle triples set on a log in Workbench 1.9.0.42 (2026-12-15) and the
# world axes (local X, Y, Z) read back from its transform.
_MEASURED = [
    ((20, 0, 0), (1, 0, 0), (0, 0.939693, -0.34202), (0, 0.34202, 0.939693)),
    ((0, 0, 20), (0.939693, -0.34202, 0), (0.34202, 0.939693, 0), (0, 0, 1)),
    ((0, 90, 0), (0, 0, -1), (0, 1, 0), (1, 0, 0)),
    ((20, 90, 0), (0, 0, -1), (-0.34202, 0.939693, 0), (0.939693, 0.34202, 0)),
    ((0, 90, 20), (0, -0.34202, -0.939693), (0, 0.939693, -0.34202), (1, 0, 0)),
    ((10, 30, -15), (0.814045, 0.254887, -0.521885), (-0.30801, 0.951251, -0.01585),
     (0.492404, 0.173648, 0.852868)),
    ((-12, 200, 7), (-0.924022, -0.119206, 0.363281), (-0.1851, 0.970857, -0.152235),
     (-0.334546, -0.207912, -0.919158)),
]


def _matrix(pitch, yaw, roll):
    """Axes (X, Y, Z) for layer angles, as measured: yaw, then pitch about
    the turned X (+ lifts Z), then roll about the turned Z (+ dips X)."""
    p, y, r = (math.radians(v) for v in (pitch, yaw, roll))
    fwd = np.array([math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)])
    right0 = np.array([math.cos(y), 0.0, -math.sin(y)])
    up0 = np.cross(fwd, right0)
    right = right0 * math.cos(r) - up0 * math.sin(r)
    up = np.cross(fwd, right)
    return right, up, fwd


class TestAngles:
    @pytest.mark.parametrize("angles,x,y,z", _MEASURED)
    def test_the_measured_transforms_give_back_their_angles(self, angles, x, y, z):
        got = axes_to_angles(np.array(x), np.array(y), np.array(z))
        want = list(angles)
        want[1] = (want[1] + 180) % 360 - 180
        assert got == pytest.approx(want, abs=0.05)

    @pytest.mark.parametrize("angles,x,y,z", _MEASURED)
    def test_the_model_matrix_matches_the_measurement(self, angles, x, y, z):
        for got, want in zip(_matrix(*angles), (x, y, z)):
            assert got == pytest.approx(np.array(want), abs=1e-4)


class TestLayOnGround:
    def test_on_a_plane_both_ends_and_the_middle_touch(self):
        h = _ground(kind="plane")
        for bearing in (0, 37, 90, 211):
            laid = lay_on_ground(500, 500, bearing, "z", -3.1, 3.2, 1.0, h)
            assert laid is not None and laid.worst < 1e-6
            # The log's own axis, through the transform, ends on the ground.
            right, up, fwd = _matrix(laid.pitch, laid.yaw, laid.roll)
            for t, (ex, ez) in zip((-3.1, 3.2), laid.ends):
                end = np.array([laid.x, laid.y, laid.z]) + fwd * t
                assert end[0] == pytest.approx(ex, abs=1e-6) and end[2] == pytest.approx(ez, abs=1e-6)
                assert end[1] == pytest.approx(float(h.at(ex, ez)), abs=1e-6)
            # Level across: the up axis has no part along the slope's cross line.
            assert abs(np.dot(right, [0, 1, 0])) < 0.05

    def test_an_x_long_object_lies_along_its_x_axis(self):
        h = _ground(kind="plane")
        laid = lay_on_ground(500, 500, 120, "x", -7.6, 7.5, 1.0, h)
        right, up, fwd = _matrix(laid.pitch, laid.yaw, laid.roll)
        end = np.array([laid.x, laid.y, laid.z]) + right * 7.5
        assert (end[0], end[2]) == pytest.approx(laid.ends[1], abs=1e-6)
        assert end[1] == pytest.approx(float(h.at(*laid.ends[1])), abs=1e-6)

    def test_across_a_ridge_it_reports_the_gap(self):
        flat = lay_on_ground(500, 500, 0, "z", -3, 3, 1.0, _ground(kind="flat"))
        assert flat.worst < 1e-9                           # control
        n = 601
        g = np.full((n, n), 50.0)
        g[:, 249:252] = 51.0                               # a 1 m ridge at x = 500
        ridge = lay_on_ground(500, 500, 90, "z", -3, 3, 1.0, TerrainHeights(g, CELL))
        assert ridge.worst > LOG_GROUND_TOLERANCE_M

    def test_off_the_terrain_is_none(self):
        assert lay_on_ground(1, 1, 225, "z", -3, 3, 1.0, _ground()) is None


# ---------------------------------------------------------------------------
# One forest
# ---------------------------------------------------------------------------


class TestStumpsAndPatches:
    def test_about_the_owner_density_with_the_recipe_stumps(self, conifer):
        trees, done = conifer
        ha = FOREST.area / 1e4
        stumps = int(_of(done, "stump").sum())
        assert stumps > 0
        assert 0.75 * STUMPS_PER_HA <= stumps / ha <= 1.15 * STUMPS_PER_HA

    def test_most_in_patches(self, conifer):
        _, done = conifer
        patch = done.counts["patch_stumps"]
        scattered = done.counts["scattered_stumps"]
        assert done.patches > 5
        assert patch / (patch + scattered) == pytest.approx(STUMP_PATCH_SHARE, abs=0.12)

    def test_patch_stumps_stand_where_cut_trees_stood(self, conifer):
        trees, done = conifer
        before = cKDTree(np.column_stack([trees.x, trees.z]))
        stump = _of(done, "stump")
        d, _ = before.query(np.column_stack([done.trees.x[stump], done.trees.z[stump]]))
        # Patch stumps sit exactly on a planted tree's spot; scattered ones do not.
        assert (d < 1e-9).sum() >= done.counts["patch_stumps"] * 0.95
        assert done.trees_cut >= done.counts["patch_stumps"]

    def test_a_patch_is_thinned_never_cleared(self, conifer):
        trees, done = conifer
        stump = _of(done, "stump")
        sx, sz = done.trees.x[stump], done.trees.z[stump]
        live = np.ones(len(done.trees), dtype=bool)
        for part in ("stump", "/Bush", "rubus", "corylus", "fallen"):
            live &= ~_of(done, part)
        lt = cKDTree(np.column_stack([done.trees.x[live], done.trees.z[live]]))
        # Round every stump, live trees still stand within 10 m.
        assert (np.array([len(n) for n in lt.query_ball_point(np.column_stack([sx, sz]), 10.0)]) > 0).mean() > 0.95


class TestUnderstoryAndDead:
    def test_bushes_raised_toward_the_owner_number(self, conifer):
        _, done = conifer
        ha = FOREST.area / 1e4
        bush = _of(done, "/Bushes/")
        assert bush.sum() / ha >= 0.8 * BUSHES_PER_HA[CONIFEROUS]
        assert _of(done, "rubus").sum() > 0 and _of(done, "corylus").sum() > 0

    def test_raspberry_keeps_to_the_edges_and_patches(self, conifer):
        _, done = conifer
        r = _of(done, "rubus")
        inner = FOREST.buffer(-40)
        import shapely
        deep = shapely.contains_xy(inner, done.trees.x[r], done.trees.z[r])
        assert (~deep).sum() > deep.sum()

    def test_birch_forest_gets_no_more_bushes(self):
        _, done = _decorate(DECIDUOUS)
        assert DECIDUOUS not in BUSHES_PER_HA
        assert "hazel" not in done.counts and "edge_raspberry" not in done.counts

    def test_the_dead_2dw_is_swapped_for_its_live_sibling(self, conifer):
        trees, done = conifer
        recipe = FOREST_RECIPES[CONIFEROUS]
        (dead_ref, (live, share)), = DEAD_SWAP[CONIFEROUS].items()
        i = [k.reference for k in recipe.species].index(dead_ref)
        assert (trees.kind == i).sum() > 50                 # it was there
        refs = np.array([k.reference for k in done.recipe.species])
        assert (refs[done.trees.kind] == dead_ref).sum() == 0
        assert done.counts["dead_swapped_live"] == (trees.kind == i).sum()

    @pytest.mark.parametrize("generator", [CONIFEROUS, MIXED, DECIDUOUS])
    def test_about_three_standing_dead_per_ha(self, generator):
        _, done = _decorate(generator)
        assert done.counts["standing_dead"] / (FOREST.area / 1e4) == pytest.approx(
            DEAD_PER_HA[generator], rel=0.35)

    def test_nothing_closer_than_the_planter_spacing(self, conifer):
        _, done = conifer
        upright = ~_of(done, "fallen")
        p = np.column_stack([done.trees.x[upright], done.trees.z[upright]])
        d, _ = cKDTree(p).query(p, k=2)
        # Patch stumps replace a tree on its own spot; the rest keep 1.2 m.
        assert np.quantile(d[:, 1], 0.001) >= TREE_MIN_SPACING_M - 1e-6


class TestLogs:
    def test_about_the_arland_density_isolated(self, conifer):
        _, done = conifer
        logs = np.array([DEBRIS_KINDS[k].path.endswith(".et") and "trunk" in DEBRIS_KINDS[k].path
                         for k in done.debris.kind])
        n = int(logs.sum())
        assert n == pytest.approx(LOGS_PER_HA * FOREST.area / 1e4, rel=0.4)
        p = np.column_stack([done.debris.x[logs], done.debris.z[logs]])
        d, _ = cKDTree(p).query(p, k=2)
        assert d[:, 1].min() >= LOG_MIN_GAP_M

    def test_logs_lie_on_the_ground_at_both_ends(self):
        h = _ground(kind="rolling")
        _, done = _decorate(heights=h)
        assert len(done.debris) > 20
        for i in range(len(done.debris)):
            k = DEBRIS_KINDS[done.debris.kind[i]]
            right, up, fwd = _matrix(done.debris.pitch[i], done.debris.yaw[i], done.debris.roll[i])
            axis = fwd if k.long_axis == "z" else right
            o = np.array([done.debris.x[i], done.debris.y[i], done.debris.z[i]])
            for t in (k.end_min, k.end_max):
                e = o + axis * t * done.debris.scale[i]
                assert abs(e[1] - float(h.at(e[0], e[2]))) < 0.02
            # The origin is on the ground line: the middle within tolerance.
            assert abs(o[1] - float(h.at(o[0], o[2]))) <= 0.36

    def test_bumpy_ground_drops_some_never_floats_them(self):
        _, done = _decorate(heights=_ground(kind="bumpy"))
        _, flat = _decorate(heights=_ground(kind="flat"))
        # Control: on flat ground the only log not laid is one whose end
        # leaves the forest (the same count holds both), a handful at most.
        assert flat.dropped_off_ground <= 3
        assert done.dropped_off_ground > 10 * max(flat.dropped_off_ground, 1)

    def test_no_live_trunk_through_a_log(self, conifer):
        _, done = conifer
        trees = np.column_stack([done.trees.x, done.trees.z])
        logs = [i for i in range(len(done.debris)) if "trunk" in DEBRIS_KINDS[done.debris.kind[i]].path]
        assert logs
        for i in logs:
            k = DEBRIS_KINDS[done.debris.kind[i]]
            right, up, fwd = _matrix(done.debris.pitch[i], done.debris.yaw[i], done.debris.roll[i])
            o = np.array([done.debris.x[i], done.debris.z[i]])
            a = o + fwd[[0, 2]] * k.end_min * done.debris.scale[i]
            b = o + fwd[[0, 2]] * k.end_max * done.debris.scale[i]
            assert not fd._near_segment(trees, a, b, 0.99).any()


class TestFallenTrees:
    def test_deep_in_the_stand_and_off_the_roads(self, monkeypatch):
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 3.0)
        road = LineString([(100, 400), (700, 400)])
        _, done = _decorate(roads=road, heights=_ground(kind="flat"))
        lying = _of(done, "fallen")
        assert lying.sum() >= 5                            # presence first
        pts = [Point(x, z) for x, z in zip(done.trees.x[lying], done.trees.z[lying])]
        assert min(FOREST.exterior.distance(p) for p in pts) >= FALLEN_TREE_EDGE_M
        assert min(road.distance(p) for p in pts) >= FALLEN_TREE_ROAD_M

    def test_a_road_through_the_middle_keeps_them_away(self, monkeypatch):
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 3.0)
        _, free = _decorate(heights=_ground(kind="flat"))
        lying = _of(free, "fallen")
        near = np.abs(free.trees.z[lying] - 400) < FALLEN_TREE_ROAD_M
        assert near.sum() > 0                              # control: they lie there without a road
        _, done = _decorate(heights=_ground(kind="flat"), roads=LineString([(100, 400), (700, 400)]))
        lying = _of(done, "fallen")
        assert (np.abs(done.trees.z[lying] - 400) < FALLEN_TREE_ROAD_M).sum() == 0

    def test_the_road_zone_made_once_gives_the_same_forest(self, monkeypatch):
        """The generator grows the map's roads once and hands the zone to
        every forest; a forest decorated with it is the one decorated from
        the lines, and the lines are not grown again."""
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 3.0)
        roads = MultiLineString([[(100, 400), (700, 400)], [(300, 100), (420, 700)]])
        _, from_lines = _decorate(roads=roads, heights=_ground(kind="flat"))
        zone = fd.fallen_tree_road_zone(roads)
        grown = []
        real = fd.fallen_tree_road_zone
        monkeypatch.setattr(fd, "fallen_tree_road_zone", lambda r: (grown.append(1), real(r))[1])
        _, from_zone = _decorate(roads=roads, road_zone=zone, heights=_ground(kind="flat"))
        assert not grown
        assert _of(from_lines, "fallen").sum() >= 5        # presence first
        for name in ("x", "z", "kind"):
            np.testing.assert_array_equal(getattr(from_zone.trees, name), getattr(from_lines.trees, name))
        assert from_zone.counts == from_lines.counts and from_zone.by_prefab == from_lines.by_prefab
        assert fd.fallen_tree_road_zone(None) is None

    @pytest.mark.parametrize("generator", [CONIFEROUS, MIXED])
    def test_the_spruce_lies_only_where_it_is_level(self, monkeypatch, generator):
        """G2: the engine doubles a fallen spruce's pitch (see LyingTree)."""
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 3.0)
        _, flat = _decorate(generator, heights=_ground(kind="flat"))
        assert _of(flat, "picea_abies_3d_fallen").sum() > 0                   # control
        _, hilly = _decorate(generator, heights=_ground(kind="plane"))      # ~1.8 deg slope
        spruce = _of(hilly, "picea_abies_3d_fallen")
        pine = _of(hilly, "_fallen") & ~spruce
        assert pine.sum() > 0
        assert np.abs(hilly.trees.pitch[spruce]).max(initial=0.0) <= 0.38
        assert spruce.sum() < _of(flat, "picea_abies_3d_fallen").sum()

    def test_none_in_birch_forest(self, monkeypatch):
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 3.0)
        _, done = _decorate(DECIDUOUS)
        assert _of(done, "fallen").sum() == 0


class TestGuards:
    def test_clear_ground_takes_no_decor(self):
        strip = box(100, 380, 700, 420)                    # a road corridor
        _, free = _decorate()
        def inside(x, z):
            return (z > 380) & (z < 420)

        assert inside(free.trees.x, free.trees.z).sum() > 0               # control
        _, done = _decorate(area=FOREST.difference(strip))
        assert inside(done.trees.x, done.trees.z).sum() == 0
        assert inside(done.debris.x, done.debris.z).sum() == 0

    def test_flagged_ground_takes_no_decor(self):
        n = 601
        flags = np.zeros((n, n), dtype=bool)
        flags[:, 200:226] = True                           # x 400..450, a water bed
        mask = GroundMask(flags, CELL)
        _, free = _decorate()
        def added(d):
            n = sum(v for k, v in d.by_prefab.items() if not k.startswith(("T_trunk", "BranchTrash")))
            return np.arange(len(d.trees)) >= len(d.trees) - n

        a = added(free)
        assert a.sum() > 0 and mask.touches(free.trees.x[a], free.trees.z[a]).sum() > 0   # control
        _, done = _decorate(keep_off=mask)
        a = added(done)
        assert a.sum() > 0
        assert mask.touches(done.trees.x[a], done.trees.z[a]).sum() == 0
        assert mask.touches(done.debris.x, done.debris.z).sum() == 0

    def test_heath_and_scrub_are_left_alone(self):
        from config.forests import _BL
        gen = _BL + "FG_Brushland_Sparse.et"
        recipe = FOREST_RECIPES[gen]
        h = _ground()
        trees = plant_forest(FOREST, recipe, h, 1)
        done = decorate_forest(trees, recipe, gen, FOREST, FOREST, h, 1)
        assert done.trees is trees and not len(done.debris)

    def test_the_same_seed_gives_the_same_forest(self):
        _, a = _decorate(seed=5)
        _, b = _decorate(seed=5)
        _, c = _decorate(seed=6)
        assert np.array_equal(a.trees.x, b.trees.x) and np.array_equal(a.debris.y, b.debris.y)
        assert not np.array_equal(a.trees.x, c.trees.x)

    def test_the_budget_factors_thin_it(self, conifer):
        _, full = conifer
        _, thin = _decorate(density_factor=0.5, debris_factor=0.5)
        assert thin.counts["hazel"] < 0.7 * full.counts["hazel"]
        assert len(thin.debris) < 0.75 * len(full.debris)


def test_render_debris_writes_absolute_altitude():
    _, done = _decorate(heights=_ground(kind="plane"))
    text = "\n".join(render_debris(done.debris))
    rows = re.findall(r'^GenericEntity : "\{[0-9A-F]{16}\}([^"]+)" \{\n coords (\S+) (\S+) (\S+)', text, re.M)
    assert len(rows) == len(done.debris) > 0
    for _, x, y, z in rows:
        assert float(y) == pytest.approx(50.0 + 0.03 * float(x) - 0.01 * float(z), abs=0.01)


# ---------------------------------------------------------------------------
# The whole generator: what the layers hold, and what the manifest says
# ---------------------------------------------------------------------------

_TREE_REF = re.compile(r'^ *(?:\$grp )?Tree : "\{[0-9A-F]{16}\}([^"]+)" \{$')
_TREE_XYZ = re.compile(r"^ {5,6}coords ")


def _tree_prefabs(vegetation: str) -> dict[str, int]:
    """{prefab file name: objects} under the forest generators."""
    out: dict[str, int] = {}
    current = None
    for line in vegetation.splitlines():
        m = _TREE_REF.match(line)
        if m:
            current = m[1].rsplit("/", 1)[-1]
            continue
        if current and _TREE_XYZ.match(line):
            out[current] = out.get(current, 0) + 1
    return out


def _debris_prefabs(layer: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in re.finditer(r'^GenericEntity : "\{[0-9A-F]{16}\}([^"]+)" \{', layer, re.M):
        name = m[1].rsplit("/", 1)[-1]
        out[name] = out.get(name, 0) + 1
    return out


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    from tests.test_forest_planter import FOREST as RING, _generate, _poly

    tmp = tmp_path_factory.mktemp("decor")
    on = _generate(tmp, forest=[_poly(RING, leaf_type="needleleaved")], forest_decor=True, name="on")
    off = _generate(tmp, forest=[_poly(RING, leaf_type="needleleaved")], forest_decor=False, name="off")
    return on, off


class TestTheGeneratorWritesIt:
    def test_decor_goes_under_the_generator_and_debris_in_its_layer(self, generated):
        (gen, layers), _ = generated
        summary = gen.forest_decor_summary()
        assert summary["enabled"] and summary["detected"]
        assert summary["tree_objects"] > 500 and summary["debris_count"] > 5
        assert "forest_decor" in layers
        trees = _tree_prefabs(layers["vegetation"])
        debris = _debris_prefabs(layers["forest_decor"])
        assert sum(debris.values()) == summary["debris_count"]
        # Every prefab the summary counts is on disk at least that often
        # (the recipe plants some of the same stumps itself).
        for name, n in summary["by_prefab"].items():
            on_disk = debris.get(name, 0) if name.startswith(("T_trunk", "BranchTrash")) else trees.get(name, 0)
            assert on_disk >= n, name
        # Exact where the recipe plants none of the same prefab.
        assert {k: v for k, v in summary["by_prefab"].items()
                if k.startswith(("T_trunk", "BranchTrash"))} == debris
        for name in ("t_pinus_sylvestris_stump_01.et", "t_picea_abies_3dw.et", "b_rubus_idaeus_0s.et"):
            assert summary["by_prefab"].get(name, 0) == trees.get(name, 0) > 0, name
        # Debris is never a Tree under a generator, and no Tree is top level.
        assert not any(k.startswith(("T_trunk", "BranchTrash")) for k in trees)
        assert "Tree :" not in layers["forest_decor"]

    def test_the_decor_trees_are_counted_with_the_forest(self, generated):
        (gen, layers), (off_gen, _) = generated
        from tests.test_forest_planter import _trees

        s = gen.tree_summary()
        in_layer = sum(len(v) for v in _trees(layers["vegetation"]).values())
        assert s["tree_count"] == in_layer + gen.edge_shrub_count
        assert s["tree_count"] > off_gen.tree_summary()["tree_count"]

    def test_debris_altitude_is_the_ground_s(self, generated):
        from tests.test_forest_planter import _plane_at

        (_, layers), _ = generated
        rows = re.findall(r"^ coords (\S+) (\S+) (\S+)$", layers["forest_decor"], re.M)
        assert rows
        x, y, z = (np.array([float(r[i]) for r in rows]) for i in range(3))
        assert np.abs(y - _plane_at(x, z)).max() < 0.01

    def test_the_manifest_and_the_guide_say_so(self, generated, tmp_path):
        from services.import_manifest import build_import_manifest
        from tests.test_forest_planter import _guide, _guide_metadata, _metadata

        (gen, _), _ = generated
        metadata = _metadata()
        metadata["forest_trees"] = gen.tree_summary()
        metadata["forest_decor"] = gen.forest_decor_summary()
        block = build_import_manifest("TestMap", metadata, gen.road_splines, gen.forest_splines)["forest_decor"]
        assert block["detected"] is True
        assert block["layer"] == "Worlds/TestMap_Layers/forest_decor.layer"
        assert block["by_prefab"] == metadata["forest_decor"]["by_prefab"]
        guide_md = _guide_metadata(gen.tree_summary())
        guide_md["forest_decor"] = metadata["forest_decor"]
        guide = _guide(guide_md, tmp_path)
        assert "Dead wood and understory" in guide and "forest_decor.layer" in guide

    def test_off_writes_nothing_and_leaves_the_forest_as_it_was(self, generated, tmp_path):
        from tests.test_forest_planter import FOREST as RING, _generate, _poly

        (_, on_layers), (off_gen, off_layers) = generated
        assert "forest_decor" not in off_layers
        assert off_gen.forest_decor_summary()["detected"] is False
        assert on_layers["vegetation"] != off_layers["vegetation"]           # control
        # With the flag off, the layer is what the generator wrote before.
        _, again = _generate(tmp_path, forest=[_poly(RING, leaf_type="needleleaved")], name="again")
        assert again["vegetation"] == off_layers["vegetation"]
        decor_only = ("t_pinus_sylvestris_stump_01.et", "t_picea_abies_3dw.et", "b_rubus_idaeus_0s.et")
        assert any(k in _tree_prefabs(on_layers["vegetation"]) for k in decor_only)      # control
        assert not any(k in _tree_prefabs(off_layers["vegetation"]) for k in decor_only)


@pytest.mark.parametrize("options,want", [
    ({}, True), ({"features": {}}, True), ({"features": {"forest_decor": True}}, True),
    ({"features": {"forest_decor": False}}, False), (None, True),
])
def test_the_feature_flag_defaults_on(options, want):
    from services.map_generator import forest_decor_requested

    assert forest_decor_requested(options) is want


def test_the_web_page_sends_the_flag():
    from pathlib import Path

    static = Path(__file__).parent.parent / "static"
    assert 'id="opt-forest-decor" checked' in (static / "index.html").read_text(encoding="utf-8")
    assert "forest_decor: document.getElementById('opt-forest-decor').checked" in (
        static / "js" / "app.js").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Review fixes: whole lengths on clear ground, counts of what survives
# ---------------------------------------------------------------------------

def _axes(done):
    """Every fallen tree's, log's and branch pile's long axis, as segments."""
    from shapely.geometry import LineString

    _, _, ends = fd.lying_axes(done.trees, done.recipe.species, done.debris)
    return [LineString(e) for e in ends]


# Thin strips of clear ground: 2.5 m wide, 30 m apart, both ways (tracks,
# streams). Narrower than a log, so only the whole length tells.
_STRIPS = None


def _strips():
    global _STRIPS
    if _STRIPS is None:
        from shapely.ops import unary_union

        lines = [box(x, 100, x + 2.5, 700) for x in np.arange(115, 700, 30)]
        lines += [box(100, z, 700, z + 2.5) for z in np.arange(115, 700, 30)]
        _STRIPS = unary_union(lines)
    return _STRIPS


class TestWholeLengthOnClearGround:
    def test_no_log_or_fallen_tree_crosses_a_strip(self, monkeypatch):
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 2.0)
        monkeypatch.setattr(fd, "LOGS_PER_HA", 4.0)
        flat = _ground(kind="flat")
        # Control: laid over the whole forest, many cross a strip line.
        _, free = _decorate(heights=flat)
        crossing = [s for s in _axes(free) if s.intersects(_strips())]
        assert len(crossing) > 20
        area = FOREST.difference(_strips())
        _, done = _decorate(area=area, heights=flat)
        axes = _axes(done)
        assert len(axes) > 30 and _of(done, "_fallen").sum() > 0          # presence
        assert not [s for s in axes if s.intersects(_strips())]

    def test_no_log_or_fallen_tree_crosses_flagged_ground(self, monkeypatch):
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 2.0)
        monkeypatch.setattr(fd, "LOGS_PER_HA", 4.0)
        flags = np.zeros((601, 601), dtype=bool)
        flags[:, 100:351:15] = True                          # one-vertex lines every 30 m
        mask = GroundMask(flags, CELL)
        flat = _ground(kind="flat")
        _, free = _decorate(heights=flat)

        def on_flags(done):
            bad = 0
            for s in _axes(done):
                x, z = fd._segment_points(s.coords[0], s.coords[-1])
                bad += bool(mask.touches(x, z).any())
            return bad

        assert on_flags(free) > 20                            # control
        _, done = _decorate(heights=flat, keep_off=mask)
        assert len(_axes(done)) > 20
        assert on_flags(done) == 0


class TestCountsAreWhatStands:
    def test_counts_match_the_objects_written(self, monkeypatch):
        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 2.0)
        monkeypatch.setattr(fd, "LOGS_PER_HA", 4.0)
        trees, done = _decorate(heights=_ground(kind="flat"))
        debris_roles = {"logs", "branch_piles"}
        tree_roles = {k: v for k, v in done.counts.items() if k not in debris_roles | {"dead_swapped_live"}}
        n_added = sum(v for k, v in done.by_prefab.items() if not k.startswith(("T_trunk", "BranchTrash")))
        assert done.trees_cut > done.counts["patch_stumps"]     # logs cleared some decor too
        assert sum(tree_roles.values()) == n_added == len(done.added_what) > 0
        assert done.counts.get("logs", 0) + done.counts.get("branch_piles", 0) == len(done.debris) > 0
        # The tail rows are the decor, role by role.
        tail = done.trees.kind[len(done.trees) - n_added:]
        species = [done.recipe.species[int(k)].path for k in tail]
        assert all("fallen" in p for p, w in zip(species, done.added_what) if w == "fallen_trees")

    def test_stones_take_lying_objects_by_their_whole_length(self, monkeypatch):
        from services.enfusion_project_generator import EnfusionProjectGenerator

        monkeypatch.setattr(fd, "FALLEN_TREES_PER_HA", 2.0)
        _, done = _decorate(heights=_ground(kind="flat"))
        _, _, ends = fd.lying_axes(done.trees, done.recipe.species, done.debris)
        # One stone 2 m short of the far end of every other axis: off the
        # centre, so a centre test misses it.
        xz = []
        for a, b in ends[::2]:
            a, b = np.array(a), np.array(b)
            v = (b - a) / np.linalg.norm(b - a)
            xz.append(b - 2.0 * v)
        gen = EnfusionProjectGenerator.__new__(EnfusionProjectGenerator)
        gen.stones = [object()]
        gen._large_stones_cache = (np.array(xz), np.full(len(xz), 0.6))
        gen.trees_kept_off_stones = 0
        gen._building_boxes = []
        planted, debris, by_prefab, counts = gen._decor_off_stones(done)
        lying_before = len(ends)
        _, _, after = fd.lying_axes(planted, done.recipe.species, debris)
        assert lying_before - len(after) >= len(xz) * 0.9
        # The counts follow what is left.
        assert counts.get("fallen_trees", 0) == sum(v for k, v in by_prefab.items() if "fallen" in k)
        assert counts.get("logs", 0) + counts.get("branch_piles", 0) == len(debris)


def test_the_debris_layer_failing_costs_the_map_nothing(tmp_path, monkeypatch):
    from tests.test_forest_planter import FOREST as RING, _generate, _poly

    def boom(_):
        raise RuntimeError("render failed")

    monkeypatch.setattr(fd, "render_debris", boom)
    gen, layers = _generate(tmp_path, forest=[_poly(RING, leaf_type="needleleaved")], forest_decor=True)
    s = gen.forest_decor_summary()
    assert "forest_decor" not in layers and s["layer_failed"] is True
    assert s["debris_count"] == 0 and s["tree_objects"] > 0
    assert not any(k.startswith(("T_trunk", "BranchTrash")) for k in s["by_prefab"])
    assert "logs" not in s["placed"]


def test_the_roads_are_grown_once_for_all_the_forests(tmp_path, monkeypatch):
    """Per forest, growing the map's whole road network for the fallen
    trees was 158 s of a 16 km export. Once for the map."""
    from tests.test_forest_planter import FOREST as RING, _generate, _poly, _ring

    grown = []
    real = fd.fallen_tree_road_zone
    monkeypatch.setattr(fd, "fallen_tree_road_zone", lambda roads: (grown.append(roads), real(roads))[1])
    forests = [_poly(RING, leaf_type="needleleaved"),
               _poly(_ring(0.3, 0.3, 0.6, 0.6), leaf_type="needleleaved"),
               _poly(_ring(1.4, 1.4, 1.7, 1.7), leaf_type="needleleaved")]
    gen, _ = _generate(tmp_path, forest=forests, forest_decor=True)
    assert gen.forest_decor_forests == 3
    assert len(grown) == 1 and grown[0] is not None and not grown[0].is_empty
