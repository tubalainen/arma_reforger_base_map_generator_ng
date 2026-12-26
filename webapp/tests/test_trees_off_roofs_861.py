"""#861: a forest's medium and grown trees keep their crowns off the roofs,
and the forest floor gives way to grass round a building in the forest."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import shapely

from config.forest_trees import (
    FOREST_RECIPES,
    TALL_TREE_BUILDING_CLEARANCE_M,
    TREE_BUILDING_CLEARANCE_M,
)
from config.surfaces import FOREST_CLEARING_M, YARD_EDGE_M
from services.building_yards import forest_clearing_m, yard_of
from services.feature_extractor import extract_building_features
from services.forest_stands import growth_stage, is_tall_tree
from tests import test_building_yards as yards
from tests import test_forest_planter as planter

_REF = re.compile(r'"\{[0-9A-F]{16}\}([^"]+)" \{')


class TestWhichTreesAreTall:
    def test_the_recipes_by_their_growth_stage(self):
        kinds = [k for r in FOREST_RECIPES.values() for k in r.species]
        staged = [k for k in kinds if growth_stage(k) is not None]
        assert {growth_stage(k) for k in staged} == {0, 1, 2, 3}
        for k in staged:
            assert is_tall_tree(k) == (growth_stage(k) >= 2), k.path
        bushes = [k for k in kinds if "/b_" in k.path.lower()]
        assert bushes and not any(is_tall_tree(k) for k in bushes)

    def test_standing_dead_trees_are_tall_and_stumps_are_not(self):
        from config.forest_decor import DEAD_SPECIES, STUMP_SPECIES

        # (A birch stump is among the dead species.)
        dead = [k for group in DEAD_SPECIES.values() for k in group if "stump" not in k.path]
        assert len(dead) >= 6 and all(is_tall_tree(k) for k in dead)
        stumps = [k for group in STUMP_SPECIES.values() for k in group]
        assert stumps and not any(is_tall_tree(k) for k in stumps)


def _sheds():
    """A field of 60 sheds in the forest: a building with no yard or lawn."""
    features = []
    for i in range(60):
        lon, lat = 0.90 + (i % 10) * 0.030, 1.09 + (i // 10) * 0.030
        dx, dy = 2.0 / (111320.0 * math.cos(math.radians(lat))), 1.5 / 110540.0
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy],
                [lon - dx, lat + dy], [lon - dx, lat - dy]]]},
            "properties": {"osm_id": 5000 + i, "building_type": "shed", "height": 0, "name": ""},
        })
    return extract_building_features(planter._collection(*features), "SE")["buildings"]


def _trees_with_prefab(vegetation):
    """[(prefab path, x, z)] of every planted object of the splines."""
    out, name, origin, path = [], None, None, None
    for line in vegetation.splitlines():
        if m := planter._SPLINE.match(line):
            name, origin = m[1], None
        elif (m := planter._TOP_COORDS.match(line)) and name and origin is None:
            origin = tuple(map(float, m.groups()))
        elif m := planter._TREE_COORDS.match(line):
            if name:
                out.append((path, origin[0] + float(m[1]), origin[2] + float(m[3])))
        elif m := _REF.search(line):
            path = m[1]
    return out


def _wall_distances(gen, layers):
    """(is tall, distance to the nearest building box) per planted object."""
    by_path = {}
    trees = _trees_with_prefab(layers["vegetation"])
    for path, _, _ in trees:
        if path not in by_path:
            kind = type("K", (), {"path": path})
            by_path[path] = is_tall_tree(kind)
    boxes = shapely.union_all([shapely.Polygon(r) for r in gen._building_boxes])
    points = shapely.points([t[1] for t in trees], [t[2] for t in trees])
    return np.array([by_path[t[0]] for t in trees]), shapely.distance(boxes, points)


def _forest_with_sheds(tmp_path, monkeypatch, name="sheds"):
    sheds = _sheds()
    assert len(sheds) == 60 and all(yard_of(b) is None for b in sheds)
    monkeypatch.setattr(planter, "_buildings", lambda: sheds)
    return planter._generate(
        tmp_path, forest=[planter._poly(planter.FOREST, leaf_type="needleleaved")],
        forest_decor=True, name=name,
    )


class TestTheTreesInTheLayer:
    def test_no_tall_tree_close_to_a_wall(self, tmp_path, monkeypatch):
        import services.enfusion_project_generator as epg

        gen, layers = _forest_with_sheds(tmp_path, monkeypatch)
        tall, d = _wall_distances(gen, layers)
        assert len(gen._building_boxes) > 40
        assert d[tall].min() >= TALL_TREE_BUILDING_CLEARANCE_M - 0.01
        # Saplings and bushes still stand closer, at the clearance of old.
        assert (d[~tall] < TALL_TREE_BUILDING_CLEARANCE_M).sum() > 10
        assert d.min() >= TREE_BUILDING_CLEARANCE_M - 0.01
        assert gen.trees_kept_off_walls > 10

        # The control: without the rule tall trees stand there, and the rule
        # takes those and nothing else.
        monkeypatch.setattr(epg, "TALL_TREE_BUILDING_CLEARANCE_M", 0.0)
        old, old_layers = _forest_with_sheds(tmp_path, monkeypatch, "old")
        old_tall, old_d = _wall_distances(old, old_layers)
        close = int((old_tall & (old_d < TALL_TREE_BUILDING_CLEARANCE_M)).sum())
        assert close > 10
        assert old.trees_kept_off_walls == 0
        assert abs((len(old_d) - len(d)) - close) <= 0.02 * len(old_d)

    def test_the_counts_follow(self, tmp_path, monkeypatch):
        gen, layers = _forest_with_sheds(tmp_path, monkeypatch)
        in_forest = len(_trees_with_prefab(layers["vegetation"]))
        record = [f for f in gen.forest_splines if f["generator_fq"]]
        assert sum(f["tree_count"] for f in record) == in_forest


# --- the ground -----------------------------------------------------------------

@pytest.fixture(scope="module")
def shed_in_forest(tmp_path_factory):
    before = yards._buildings
    shed = yards._building(4, "shed", yards._box(*yards.FOREST_HOUSE, 4.0, 3.0))
    yards._buildings = lambda: extract_building_features(yards._fc(shed), "SE")
    try:
        return yards._run(tmp_path_factory.mktemp("shed861"))
    finally:
        yards._buildings = before


@pytest.fixture(scope="module")
def no_shed(tmp_path_factory):
    return yards._run(tmp_path_factory.mktemp("bare861"), with_buildings=False)


def test_grass_round_a_building_in_the_forest(shed_in_forest, no_shed):
    building = yards._by_id(shed_in_forest, 4)
    assert yard_of(building) is None
    reach = forest_clearing_m(building)
    assert FOREST_CLEARING_M[0] <= reach <= FOREST_CLEARING_M[1]
    dist = yards._distance_to_box(shed_in_forest, 4)
    ring = (dist > yards.LAWN_FROM) & (dist < reach - yards.CELL)
    assert ring.sum() > 40
    assert (yards._mask(no_shed, "forest_floor")[ring] >= 250).all()
    assert (yards._mask(shed_in_forest, "forest_floor")[ring] == 0).all()
    # The map's grass, with its patches of tall grass (#449).
    grass = yards._mask(shed_in_forest, "grass") + yards._mask(shed_in_forest, "meadow")
    assert (grass[ring] >= 250).all()
    # Past the ring the forest floor is what it was, and so is the open ground
    # (short and tall grass together: their patches share a block's surfaces).
    beyond = dist > reach + YARD_EDGE_M + yards.CELL

    def open_ground(run):
        return yards._mask(run, "grass") + yards._mask(run, "meadow")

    assert np.array_equal(yards._mask(shed_in_forest, "forest_floor")[beyond],
                          yards._mask(no_shed, "forest_floor")[beyond])
    assert np.abs(open_ground(shed_in_forest) - open_ground(no_shed))[beyond].max() <= 1


def test_each_building_has_its_own_reach_the_same_every_run():
    reaches = [forest_clearing_m({"osm_id": i}) for i in range(300)]
    assert reaches == [forest_clearing_m({"osm_id": i}) for i in range(300)]
    assert min(reaches) >= FOREST_CLEARING_M[0] and max(reaches) <= FOREST_CLEARING_M[1]
    assert max(reaches) - min(reaches) > 1.5
