"""Shrubs along roads through forest (#487).

Presence first, on populated input: test_forest_planter's map with its forest
(400 x 400 m of coniferous forest, a 600 m primary road through its middle at
z = 1000, a lake south of the road, a river north of it, five houses). Every
guard is shown to hold back something the same fixture plants without it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from config.forest_trees import EDGE_BAND_WIDTH_M, TREE_MIN_SPACING_M
from config.shrub_lines import (
    FOREST_ROAD_PROFILE,
    FOREST_ROAD_SPECIES,
    FOREST_TRAIL_PROFILE,
    FOREST_TRAIL_SPECIES,
    FOREST_TREE_SPACING_LOSS,
    POND_SPECIES,
    ROAD_PROFILE,
    ROAD_SPECIES,
    EdgeProfile,
    planted_profile,
)
from services.shrub_line_planting import SHRUB_LINE_SPECIES
from services.shrub_lines import Edge, plant_lines
from tests import test_forest_planter as T
from tests.test_shrub_lines import _lines, _offsets, _road

F0, F1 = 800.0, 1200.0            # the forest, both axes
HALF = T.ROAD_WIDTH / 2.0
# Bushes only the forest tables have: a shrub of these is the forest band's.
FOREST_ONLY = {k.reference for k in FOREST_ROAD_SPECIES + FOREST_TRAIL_SPECIES} - {
    k.reference for k in ROAD_SPECIES + POND_SPECIES}


def _refs(veg: str) -> list[str]:
    """The prefab of each shrub of the #480 section, in _lines' order."""
    import re

    body = []
    for line in veg.split("// Shrub lines (#480)", 1)[1].split("\n")[1:]:
        if line.startswith("//"):
            if body:
                break
            continue
        body.append(line)
    return re.findall(r'^Tree : "(\{[0-9A-F]{16}\}[^"]+)" \{', "\n".join(body), re.M)


def _in_forest(shrubs, inset=0.0):
    return ((shrubs[:, 0] > F0 + inset) & (shrubs[:, 0] < F1 - inset)
            & (shrubs[:, 2] > F0 + inset) & (shrubs[:, 2] < F1 - inset))


@pytest.fixture(scope="module")
def wooded(tmp_path_factory):
    return T._generate(tmp_path_factory.mktemp("wooded"), shrub_lines=True)


# ---------------------------------------------------------------------------
# The measured tables
# ---------------------------------------------------------------------------

def test_the_profiles_are_the_measured_means():
    # roads: the mean of Eden asphalt, Eden dirt and Arland dirt, 11.0 per
    # 100 m per side, peaking 6 to 8 m out; trails nearer the path.
    assert FOREST_ROAD_PROFILE.per_100m == pytest.approx(11.0, abs=0.15)
    assert FOREST_TRAIL_PROFILE.per_100m == pytest.approx(4.7, abs=0.15)
    peak = max(FOREST_ROAD_PROFILE.bands, key=lambda b: b[2])
    assert peak[:2] == (6.0, 8.0)
    tpeak = max(FOREST_TRAIL_PROFILE.bands, key=lambda b: b[2])
    assert tpeak[1] <= 4.0
    for prof in (FOREST_ROAD_PROFILE, FOREST_TRAIL_PROFILE):
        assert isinstance(prof, EdgeProfile)
        assert all(a < b and d >= 0 for a, b, d in prof.bands)


def test_every_table_is_in_the_written_table():
    # _remap indexes SHRUB_LINE_SPECIES by GUID: a kind missing there would
    # lose its whole line.
    written = {k.guid for k in SHRUB_LINE_SPECIES}
    for table in (FOREST_ROAD_SPECIES, FOREST_TRAIL_SPECIES):
        assert {k.guid for k in table} <= written
        assert sum(k.weight for k in table) > 95
        # hazel leads
        assert "corylus" in max(table, key=lambda k: k.weight).path


def test_planted_profile_keeps_the_measured_excess_after_the_tree_spacing():
    # A 4 km road through a random forest of the Karlstad density: the band
    # planted denser by the measured loss keeps the measured count once the
    # shrubs within TREE_MIN_SPACING_M of a tree are dropped.
    rng = np.random.default_rng(3)
    length, depth = 4000.0, 40.0
    n = rng.poisson(476 / 1e4 * length * depth * 2)
    trees = np.c_[rng.uniform(0, length, n), rng.uniform(-depth, depth, n)]
    trees = trees[np.abs(trees[:, 1]) > HALF + 1.5]
    near = lambda p: np.isfinite(cKDTree(trees).query(
        np.c_[p.x, p.z], distance_upper_bound=TREE_MIN_SPACING_M)[0])
    kept = []
    for prof in (planted_profile(FOREST_ROAD_PROFILE), FOREST_ROAD_PROFILE):
        p = plant_lines([_road(length=length, half=HALF)], prof, FOREST_ROAD_SPECIES, None, 11)
        kept.append(int((~near(p)).sum()))
    want = FOREST_ROAD_PROFILE.per_100m * 2 * length / 100
    assert kept[0] == pytest.approx(want, rel=0.12)
    assert kept[1] < 0.88 * want               # without it the band comes out thin
    assert 0.1 < FOREST_TREE_SPACING_LOSS < 0.3


def test_the_road_band_lies_deeper_than_the_open_line():
    a = plant_lines([_road()], FOREST_ROAD_PROFILE, FOREST_ROAD_SPECIES, None, 4)
    b = plant_lines([_road()], ROAD_PROFILE, ROAD_SPECIES, None, 4)
    off_a, _ = _offsets(a)
    off_b, _ = _offsets(b)
    assert np.median(off_a) > np.median(off_b) + 2.0
    assert off_a.min() >= 2.0 - 1e-6 and off_a.max() <= 20.0 + 1e-6


# ---------------------------------------------------------------------------
# On a map
# ---------------------------------------------------------------------------

class TestThroughAForest:
    def test_the_road_through_the_forest_gets_a_band(self, wooded):
        gen, layers = wooded
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        inside = near & _in_forest(shrubs, inset=2.0)
        assert gen.shrub_line_counts["forest_roads"] > 30                 # presence
        assert inside.sum() > 30
        assert set(_refs(layers["vegetation"])) & FOREST_ONLY

    def test_off_planted_trees(self, wooded):
        _, layers = wooded
        shrubs = _lines(layers["vegetation"])
        trees = T._all_trees(layers["vegetation"])
        assert len(trees) > 1000                                           # the forest is there
        d = cKDTree(trees[:, [0, 2]]).query(shrubs[:, [0, 2]])[0]
        assert d.min() >= TREE_MIN_SPACING_M - 1e-3

    def test_none_outside_the_forest_from_its_table(self, wooded):
        # Past the forest's east and west ends the road runs through open
        # ground: the open line, never a forest-only kind, and nothing in the
        # #392 band in front of the forest's edge.
        _, layers = wooded
        veg = layers["vegetation"]
        shrubs = _lines(veg)
        refs = np.array(_refs(veg))
        assert len(refs) == len(shrubs)
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        out = near & ((shrubs[:, 0] < F0 - 1.0) | (shrubs[:, 0] > F1 + 1.0))
        assert out.sum() > 5                                               # the open line: presence
        assert not np.isin(refs[out], list(FOREST_ONLY)).any()
        band = near & (((shrubs[:, 0] > F0 - EDGE_BAND_WIDTH_M) & (shrubs[:, 0] < F0 - 0.5))
                       | ((shrubs[:, 0] > F1 + 0.5) & (shrubs[:, 0] < F1 + EDGE_BAND_WIDTH_M)))
        assert not band.any()

    def test_density_is_the_measured_excess(self, tmp_path):
        # North of the road the forest runs 100 m to the river: the whole
        # band fits. Written per 100 m: the profile's. A 350 m clumped line
        # is noisy (21 to 43 shrubs over six seeds), so four maps.
        n = 0
        for k in range(4):
            _, layers = T._generate(tmp_path, shrub_lines=True, map_name=f"Dense{k}", name=f"d{k}")
            shrubs = _lines(layers["vegetation"])
            n += ((shrubs[:, 2] > T.ROAD_Z) & (shrubs[:, 2] < T.ROAD_Z + HALF + 21)
                  & (shrubs[:, 0] > F0 + 25) & (shrubs[:, 0] < F1 - 25)).sum()
        per100 = n / 4 / ((F1 - F0 - 50) / 100)
        assert 0.7 * FOREST_ROAD_PROFILE.per_100m < per100 < 1.3 * FOREST_ROAD_PROFILE.per_100m

    def test_off_switch(self, tmp_path, monkeypatch):
        import services.shrub_line_planting as SLP

        monkeypatch.setattr(SLP, "FOREST_ROAD_LINES_ENABLED", False)
        gen, layers = T._generate(tmp_path, shrub_lines=True)
        assert "forest_roads" not in gen.shrub_line_counts
        assert not set(_refs(layers["vegetation"])) & FOREST_ONLY


class TestGuards:
    def test_scrub_stays_closed(self, tmp_path):
        # The same outline as scrub: shrubland already, so no band in it (the
        # open line stays out of it too).
        gen, layers = T._generate(tmp_path, forest=[T._poly(T.FOREST, type="scrub")],
                                  shrub_lines=True)
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        assert (near & ~_in_forest(shrubs, inset=-1.0)).sum() > 5        # presence outside
        assert not (near & _in_forest(shrubs, inset=1.0)).any()
        assert not gen.shrub_line_counts.get("forest_roads")

    def test_town_land_in_the_forest_stays_closed(self, tmp_path):
        # Residential land over the forest's west half along the road: the
        # band keeps to the east half, like the open line (#480).
        town = T._poly(T._ring(0.79, 0.95, 1.0, 1.05), type="residential")
        gen, layers = T._generate(tmp_path, shrub_lines=True, land_use=T._collection(town))
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        assert (near & (shrubs[:, 0] > 1002) & (shrubs[:, 0] < F1 - 2)).sum() > 10   # presence east
        assert not (near & (shrubs[:, 0] > F0) & (shrubs[:, 0] < 999)).any()

    def test_forest_land_use_over_the_forest_stays_open(self, tmp_path):
        # OSM often maps the same wood twice, as a forest outline and as
        # landuse=forest. The #392 list closes forest land use to the open
        # lines; the band is in a forest by design, so it keeps growing on
        # both halves. Scrub land use over the east half still closes it.
        wood = T._poly(T._ring(0.79, 0.8, 1.2, 1.2), type="forest")
        scrub = T._poly(T._ring(1.0, 0.8, 1.2, 1.2), type="scrub")
        gen, layers = T._generate(tmp_path, shrub_lines=True, land_use=T._collection(wood))
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        assert (near & (shrubs[:, 0] > F0 + 2) & (shrubs[:, 0] < 998)).sum() > 10    # west
        assert (near & (shrubs[:, 0] > 1002) & (shrubs[:, 0] < F1 - 2)).sum() > 10   # east
        gen, layers = T._generate(tmp_path / "s", shrub_lines=True,
                                  land_use=T._collection(wood, scrub))
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        assert (near & (shrubs[:, 0] > F0 + 2) & (shrubs[:, 0] < 998)).sum() > 10
        assert not (near & (shrubs[:, 0] > 1001) & (shrubs[:, 0] < F1 - 1)).any()

    def test_scrub_over_a_forest_stays_closed(self, tmp_path):
        # Scrub mapped over the forest's east half: the band stays in the
        # west half, where only the forest is.
        scrub = T._poly(T._ring(1.0, 0.8, 1.2, 1.2), type="scrub")
        gen, layers = T._generate(tmp_path, forest=[T._poly(T.FOREST, leaf_type="needleleaved"), scrub],
                                  shrub_lines=True)
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < HALF + 25
        assert (near & (shrubs[:, 0] > F0 + 2) & (shrubs[:, 0] < 998)).sum() > 10   # presence west
        assert not (near & (shrubs[:, 0] > 1001) & (shrubs[:, 0] < F1 - 1)).any()

    def test_the_band_starts_past_the_ditch(self, tmp_path):
        # A ditch 2 to 10 m past the north edge through the forest: nothing
        # in it, and the band measured from its top.
        z0, z1 = T.ROAD_Z + HALF + 2.0, T.ROAD_Z + HALF + 10.0
        gen, layers = T._generate(tmp_path, shrub_lines=True,
                                  ditch_mask=T._bed(F0, z0, F1, z1))
        shrubs = _lines(layers["vegetation"])
        north = (shrubs[:, 2] > T.ROAD_Z) & _in_forest(shrubs, inset=5.0) \
            & (shrubs[:, 2] < T.ROAD_Z + 60)
        assert north.sum() > 20                                            # presence
        off = shrubs[north, 2] - T.ROAD_Z - HALF
        assert off.min() > 10.0                                            # past the ditch's top
        assert np.median(off) > 10.0 + 6.0                                 # the profile from there

    def test_the_band_starts_at_the_ditch_edge_not_a_cell_past(self, tmp_path, monkeypatch):
        # Owner's option (b): beside a ditch the band starts where the mask
        # ends, not a terrain cell past it as #480's open line does. A ditch
        # whose last vertex row (1010) lies between the probes: the exact
        # read ends a metre sooner, so the same seed plants the band nearer.
        import services.shrub_line_planting as P
        z0, z1 = T.ROAD_Z + HALF + 2.0, T.ROAD_Z + HALF + 8.0
        med = {}
        for exact in (True, False):
            monkeypatch.setattr(P, "FOREST_ROAD_DITCH_EXACT", exact)
            gen, layers = T._generate(tmp_path / str(exact), shrub_lines=True,
                                      ditch_mask=T._bed(F0, z0, F1, z1))
            shrubs = _lines(layers["vegetation"])
            north = (shrubs[:, 2] > T.ROAD_Z) & _in_forest(shrubs, inset=5.0) \
                & (shrubs[:, 2] < T.ROAD_Z + 60)
            assert north.sum() > 20                                        # presence
            off = shrubs[north, 2] - T.ROAD_Z - HALF
            assert off.min() > 8.0                                         # never in the ditch
            med[exact] = float(np.median(off))
        assert med[True] < med[False] - 0.5

    def test_a_broken_table_costs_only_its_line(self, tmp_path, monkeypatch):
        # A kind missing from the written table: the forest band is lost, the
        # forest and every other line are not.
        import services.shrub_line_planting as SLP

        monkeypatch.setattr(SLP, "SHRUB_LINE_SPECIES", tuple(
            k for k in SLP.SHRUB_LINE_SPECIES if k.guid != "F1DB9A8115310093"))
        gen, layers = T._generate(tmp_path, shrub_lines=True)
        assert gen.shrub_line_counts["forest_roads"] == 0
        assert gen.shrub_line_counts["roads"] > 5
        assert len(T._all_trees(layers["vegetation"])) > 1000


def test_the_band_is_planted_denser_by_the_tree_spacing_loss(tmp_path, monkeypatch):
    # The generator plants planted_profile(FOREST_ROAD_PROFILE): about
    # 1 / (1 - loss) as many as the bare profile on the same map.
    import services.shrub_line_planting as SLP

    full, _ = T._generate(tmp_path, shrub_lines=True, name="full")
    monkeypatch.setattr(SLP, "planted_profile", lambda profile: profile)
    bare, _ = T._generate(tmp_path, shrub_lines=True, name="bare")
    assert bare.shrub_line_counts["forest_roads"] > 30                     # presence
    ratio = full.shrub_line_counts["forest_roads"] / bare.shrub_line_counts["forest_roads"]
    assert ratio == pytest.approx(1 / (1 - FOREST_TREE_SPACING_LOSS), rel=0.15)
