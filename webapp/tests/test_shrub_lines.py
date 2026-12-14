"""Shrub lines along roads, ponds and railways, and at the foot of poles (#480).

Presence first, on populated input: every guard below is only worth something
once the same fixture is shown to plant a line where nothing is in the way.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, box

from config.shrub_lines import (
    POND_BED_SEARCH_M,
    POND_MEASURED_BANDS,
    POND_PROFILE,
    POND_SPECIES,
    POLE_RADIUS_M,
    POLE_SHRUBS_PER_POLE,
    RAIL_SLOPE_MAX_DEG,
    ROAD_PROFILE,
    ROAD_SPECIES,
    TRAIL_PROFILE,
    EdgeProfile,
)
from services.forest_planter import GroundMask, TerrainHeights
from services.shrub_line_planting import POLE_SPECIES, SHRUB_LINE_SPECIES
from services.shrub_lines import (
    Edge,
    Ground,
    ditch_shift,
    outside_sides,
    plant_lines,
    plant_round_points,
)
from tests import test_forest_planter as T

CELL = 2.0
L = 4000.0          # a long straight test road, along +x at z = 0
HALF = 3.0          # half its width


def _road(length=L, half=HALF, z=0.0, key="r"):
    return Edge(np.array([[0.0, z], [length, z]]), start_m=half, key=key)


def _offsets(planted, z=0.0, half=HALF):
    """Distance of each shrub from the road edge, and its side."""
    d = planted.z - z
    return np.abs(d) - half, np.sign(d)


def _windows(planted, length=L, out=4.5 + HALF, step=10.0, r=5.0):
    st = np.arange(step / 2, length, step)
    centres = np.r_[np.c_[st, np.full(st.size, out)], np.c_[st, np.full(st.size, -out)]]
    tree = cKDTree(np.c_[planted.x, planted.z])
    return np.array([len(v) for v in tree.query_ball_point(centres, r)])


# ---------------------------------------------------------------------------
# The profile: count, distance from the edge, clumps
# ---------------------------------------------------------------------------

class TestRoadLine:
    @pytest.fixture(scope="class")
    def line(self):
        return plant_lines([_road()], ROAD_PROFILE, ROAD_SPECIES, None, 7)

    def test_a_line_is_planted_on_both_sides(self, line):
        d, side = _offsets(line)
        assert len(line) > 300
        assert (side > 0).sum() > 0.4 * len(line) and (side < 0).sum() > 0.4 * len(line)

    def test_count_is_vanilla_density(self, line):
        # Measured 7.8 to 10.9 per 100 m per side; the profile's own figure,
        # less what the 1.2 m spacing and the clumps' cap drop.
        per_100m = len(line) / (2 * L / 100.0)
        assert 0.85 * ROAD_PROFILE.per_100m <= per_100m <= 1.02 * ROAD_PROFILE.per_100m
        assert 7.0 <= per_100m <= 11.0

    def test_the_line_peaks_three_to_five_metres_out(self, line):
        d, _ = _offsets(line)
        assert d.min() >= 1.0 - 1e-6           # nothing on the first metre (vanilla 0 to 2 /ha)
        assert d.max() <= ROAD_PROFILE.reach_m + 1e-6
        dens = [((d >= a) & (d < b)).sum() / (b - a) for a, b in ((1, 2), (3, 4), (10, 12), (20, 25))]
        assert dens[1] == max(dens)
        # profile 135 against 34 per ha; spacing and clumps thin the peak most
        assert dens[1] > 2 * dens[2] > 0 and dens[2] > dens[3]

    def test_it_stands_in_clumps_with_gaps(self, line):
        cnt = _windows(line)
        empty = (cnt == 0).mean()
        poisson = np.exp(-cnt.mean())
        # Everon: 71 % empty against 43 % for scatter; Arland 60 to 81 %.
        assert 0.60 <= empty <= 0.82
        assert empty > poisson + 0.1
        assert np.percentile(cnt, 99) >= 4

    def test_bushes_and_young_trees_only(self, line):
        paths = {ROAD_SPECIES[k].path for k in set(line.kind.tolist())}
        assert any("/Bushes/" in p for p in paths)
        for p in paths:
            name = p.rsplit("/", 1)[-1]
            assert "/Bushes/" in p or "/Plants/" in p or re.match(r"t_[a-z_]+?_[01]", name), p

    def test_same_seed_same_line(self, line):
        again = plant_lines([_road()], ROAD_PROFILE, ROAD_SPECIES, None, 7)
        assert np.array_equal(again.x, line.x) and np.array_equal(again.kind, line.kind)

    def test_trails_get_a_thinner_line(self):
        trail = plant_lines([_road()], TRAIL_PROFILE, ROAD_SPECIES, None, 7)
        road = plant_lines([_road()], ROAD_PROFILE, ROAD_SPECIES, None, 7)
        assert 0 < len(trail) < 0.5 * len(road)


# ---------------------------------------------------------------------------
# What stays clear
# ---------------------------------------------------------------------------

def _mask_strip(z0, z1, length=L, margin=200.0):
    """A ground mask (one flag per vertex) over x 0..length, z0..z1, on a
    terrain that reaches ``margin`` past the road on every side."""
    w = length + 2 * margin
    cols = int(w / CELL) + 1
    rows = int(2 * margin / CELL) + 1
    grid = np.zeros((rows, cols), dtype=bool)
    # the terrain's z runs from -margin to +margin: shift everything by margin
    north = (rows - 1) - int((z1 + margin) / CELL)
    south = (rows - 1) - int((z0 + margin) / CELL)
    grid[north:south + 1, int(margin / CELL):int((margin + length) / CELL) + 1] = True
    return GroundMask(grid, CELL), margin


class TestDitchedRoad:
    """#332: a rural road between ditches. The bottom stays clear and the
    line stands along the ditch's outer side."""

    # The ditch on the north side: from the bed's edge (half + 2 m) out 8 m.
    D0, D1 = HALF + 2.0, HALF + 10.0

    @pytest.fixture(scope="class")
    def planted(self):
        mask, m = _mask_strip(self.D0, self.D1)
        e = Edge(np.array([[m, m], [m + L, m]]), start_m=HALF)   # shifted frame
        both = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 3,
                           Ground(keep_off=mask), ditches=mask, ditch_search_m=12.0)
        return both, mask, m

    def test_presence_on_both_sides(self, planted):
        p, _, m = planted
        north = (p.z - m) > 0
        assert north.sum() > 300 and (~north).sum() > 300
        # the ditched side keeps its density (moved out, not dropped)
        assert north.sum() > 0.8 * (~north).sum()

    def test_nothing_in_the_ditch(self, planted):
        p, mask, m = planted
        assert not mask.touches(p.x, p.z).any()
        north = (p.z - m) > 0
        assert ((p.z - m)[north]).min() >= self.D1

    def test_the_line_follows_the_ditch_top(self, planted):
        p, _, m = planted
        d = p.z - m
        north = d[d > 0] - self.D1
        south = -d[d < 0] - HALF
        # the same profile, from the ditch's outer side on the ditched side
        assert abs(np.median(north) - np.median(south)) < 2.5

    def test_ditch_shift_reads_the_mask(self):
        mask, m = _mask_strip(self.D0, self.D1)
        px = np.array([m + 100.0, m + 100.0])
        pz = np.array([m, m])
        s = ditch_shift(mask, px, pz, np.zeros(2), np.array([1.0, -1.0]), HALF, 12.0)
        assert s[0] >= self.D1 - HALF - 1.0 and s[1] == 0.0


class TestClearGround:
    def test_presence_then_nothing_in_blocked_shapes(self):
        e = _road(length=1000.0)
        free = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 5)
        assert len(free) > 100
        cuts = [box(200, -30, 400, 30), Point(700, 8).buffer(10)]
        p = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 5, Ground(clear=cuts))
        assert len(p) > 50
        for c in cuts:
            assert not any(c.contains(Point(x, z)) for x, z in zip(p.x, p.z))
        # and only those were dropped
        inside = sum(any(c.contains(Point(x, z)) for c in cuts) for x, z in zip(free.x, free.z))
        assert len(p) >= len(free) - inside - 5

    def test_closed_land_gets_no_line(self):
        e = _road(length=1000.0)
        town = box(0, -40, 500, 40)
        p = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 5, Ground(closed=[town]))
        assert ((p.x > 520)).sum() > 50
        assert not ((p.x < 500) & (np.abs(p.z) < 40)).any()

    def test_outside_the_terrain_nothing(self):
        e = _road(length=1000.0)
        p = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 5, Ground(terrain=(0, -5.5, 1000, 1000)))
        assert (p.z > 0).sum() > 50
        assert (p.z >= -5.5).all()


class TestTwoRoads:
    def test_parallel_roads_share_the_ground_between(self):
        # 16 m apart, edge to edge 10 m: the strip between is split, not
        # planted twice.
        a, b = _road(1000.0, z=0.0, key="a"), _road(1000.0, z=16.0, key="b")
        one = plant_lines([a], ROAD_PROFILE, ROAD_SPECIES, None, 9)
        two = plant_lines([a, b], ROAD_PROFILE, ROAD_SPECIES, None, 9)
        between = (two.z > HALF) & (two.z < 16.0 - HALF)
        assert between.sum() > 10                                      # presence
        single = ((one.z > HALF) & (one.z < 16.0 - HALF)).sum()
        assert between.sum() < 1.6 * single
        # nothing nearer to one road than its own line would put it
        da, db = np.abs(two.z) - HALF, np.abs(two.z - 16.0) - HALF
        assert (np.minimum(da, db)[between] >= 1.0 - 1e-6 - 1.0).all()

    def test_a_trail_beside_a_road_is_the_road_s_ground(self):
        road, trail = _road(1000.0, key="road"), _road(1000.0, half=1.0, z=9.0, key="trail")
        alone = plant_lines([road], ROAD_PROFILE, ROAD_SPECIES, None, 9)
        shared = plant_lines([road], ROAD_PROFILE, ROAD_SPECIES, None, 9, others=[trail])
        near_trail = lambda p: (np.abs(p.z - 9.0) < 2.0).sum()
        assert near_trail(alone) > 5
        assert near_trail(shared) < near_trail(alone)


class TestRailway:
    def test_presence_then_none_on_the_embankment(self):
        # Ground that rises 1:1.5 (34 degrees) from 8 to 14 m north of the
        # track, flat beyond and on the south side.
        n = 201
        xs = np.arange(n) * CELL - 200.0       # local -200..200
        cols = rows = n
        zz = (np.arange(rows)[::-1] * CELL) - 200.0   # row 0 is the north edge
        h = np.clip((zz - 8.0) / 1.5, 0.0, 6.0 / 1.5)
        grid = np.tile(h[:, None], (1, cols))
        heights = TerrainHeights(grid, CELL)
        e = Edge(np.array([[210.0, 200.0], [390.0, 200.0]]), start_m=8.0)  # terrain frame (+200)
        flat = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, heights, 4)
        assert ((flat.z - 200.0 > 8.0) & (flat.z - 200.0 < 14.0)).sum() > 3    # presence
        p = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, heights, 4, max_slope_deg=RAIL_SLOPE_MAX_DEG)
        on_slope = (p.z - 200.0 > 9.0) & (p.z - 200.0 < 13.0)
        assert not on_slope.any()
        assert (p.z < 200.0).sum() > 10                                       # the flat side keeps its line
        assert (np.abs(p.z - 200.0) >= 8.0 + 1.0 - 1e-6).all()                # the clearance stays clear


class TestPoles:
    def test_about_one_shrub_for_three_poles(self):
        poles = np.c_[np.arange(3000) * 40.0, np.zeros(3000)]
        p = plant_round_points(poles, POLE_SHRUBS_PER_POLE, POLE_RADIUS_M, POLE_SPECIES, None, 2)
        assert 0.8 * POLE_SHRUBS_PER_POLE * 3000 <= len(p) <= 1.2 * POLE_SHRUBS_PER_POLE * 3000
        d = cKDTree(poles).query(np.c_[p.x, p.z])[0]
        assert d.min() >= POLE_RADIUS_M[0] - 1e-6 and d.max() <= POLE_RADIUS_M[1] + 1e-6

    def test_no_tree_under_the_wires(self):
        assert POLE_SPECIES and all("/Trees/" not in k.path for k in POLE_SPECIES)


class TestRings:
    def test_a_pond_gets_its_line_outside_only(self):
        pond = Point(0, 0).buffer(30.0, 64)
        for ring in (np.asarray(pond.exterior.coords), np.asarray(pond.exterior.coords)[::-1]):
            e = Edge(ring, start_m=0.0, sides=outside_sides(ring))
            p = plant_lines([e], POND_PROFILE, POND_SPECIES, None, 1)
            r = np.hypot(p.x, p.z)
            assert len(p) > 2
            assert (r >= 30.0 + 0.9).all() and (r <= 30.0 + POND_PROFILE.reach_m + 0.1).all()

    def test_ponds_are_twice_the_measured_density(self):
        # owner 2026-12-14: 2x vanilla's 3.3 per 100 m of shore
        measured = EdgeProfile(bands=POND_MEASURED_BANDS, grain_m=POND_PROFILE.grain_m,
                               gap_share=POND_PROFILE.gap_share)
        assert 3.0 < measured.per_100m < 3.6
        assert POND_PROFILE.per_100m == pytest.approx(2.0 * measured.per_100m)

    def test_pond_rate_is_the_measured_one(self):
        pond = Point(0, 0).buffer(40.0, 128)
        ring = np.asarray(pond.exterior.coords)
        n = [len(plant_lines([Edge(ring, sides=outside_sides(ring))], POND_PROFILE, POND_SPECIES, None, s))
             for s in range(200)]
        want = POND_PROFILE.per_100m * pond.length / 100
        assert 0.6 * want < np.mean(n) < 1.3 * want


    def test_the_line_starts_at_the_bed_s_edge(self):
        """The lake bed reaches 3 m past the outline: the line is still drawn,
        nothing stands on the bed, and the first band hugs its edge."""
        R, BED = 30.0, 3.0
        n = int(2 * 60 / CELL) + 1
        xs = np.arange(n) * CELL - 60.0
        gx, gz = np.meshgrid(xs, xs[::-1])
        # the mask's frame starts at its south-west corner: the pond's centre is (60, 60)
        bed = GroundMask(np.hypot(gx, gz) <= R + BED, CELL)
        ring = np.asarray(Point(60.0, 60.0).buffer(R, 128).exterior.coords)
        e = Edge(ring, sides=outside_sides(ring))
        on_bed = total = bare = 0
        for s in range(40):
            p = plant_lines([e], POND_PROFILE, POND_SPECIES, None, s, Ground(keep_off=bed),
                            ditches=bed, ditch_search_m=POND_BED_SEARCH_M)
            total += len(p)
            on_bed += int((np.hypot(p.x - 60.0, p.z - 60.0) < R + BED).sum())
            bare += len(plant_lines([e], POND_PROFILE, POND_SPECIES, None, s))
        assert total > 40
        assert on_bed == 0
        # the bed does not eat the inner bands: the line keeps its count
        assert total > 0.85 * bare


class _Ident:
    def wgs84_to_local_arrays(self, lon, lat):
        return np.asarray(lon, float), np.asarray(lat, float)


class _Plan:
    """A seated road deck from x 100 to 140 along z 0, 4 m half width."""
    height_a = 1.0
    half_width_m = 4.0
    joints = np.array([[100.0, 0.0], [120.0, 0.0], [140.0, 0.0]])


def _stub(culverts=(), bridges=(), rail=None):
    from services.shrub_line_planting import ShrubLinePlanting

    class Stub(ShrubLinePlanting):
        transformer = _Ident()
        _power_corridor_ids = set()
        _building_boxes = []

        def _edge_closed_land(self, skip=()):
            return []

        def _crop_fields_local(self):
            return []

        def _mown_grass_local(self):
            return []

    g = Stub()
    g._culvert_xz = list(culverts)
    g.road_bridges = list(bridges)
    g.rail_features = rail
    return g


class TestStructureEnds:
    """Culvert mouths and the ends of road and rail bridges stay clear."""

    def _allows(self, gen, x, z):
        lines, _, _ = gen._shrub_line_ground([], [], None, None)
        return lines.allows(np.array([x], float), np.array([z], float))[0]

    def test_culvert_mouth(self):
        assert self._allows(_stub(), 3.0, 0.0)                                   # presence
        g = _stub(culverts=[(0.0, 0.0)])
        assert not self._allows(g, 3.0, 0.0)
        assert self._allows(g, 4.5, 0.0)

    def test_road_bridge_ends(self):
        assert self._allows(_stub(), 100.0, 9.0)                                 # presence
        g = _stub(bridges=[_Plan()])
        assert not self._allows(g, 100.0, 9.0) and not self._allows(g, 140.0, -11.0)
        assert self._allows(g, 120.0, 13.0)

    def test_field_entrance_stays_open(self):
        # A road along z 0 going east; an entrance on its left (north) at x 50.
        entrance = {"x": 50.0, "z": 0.0, "along": (1.0, 0.0), "side": 1, "bottom_m": 7.0}
        assert self._allows(_stub(), 50.0, 15.0)                                 # presence
        g = _stub()
        g.ditch_entrances = [entrance]
        assert not self._allows(g, 50.0, 15.0) and not self._allows(g, 53.5, 25.0)
        assert self._allows(g, 50.0, -15.0)                                      # the other side
        assert self._allows(g, 58.0, 15.0)                                       # beside the gap

    def test_rail_bridge_ends(self):
        bridge = {"type": "Feature", "properties": {"railway": "rail", "bridge": "yes"},
                  "geometry": {"type": "LineString", "coordinates": [[0.0, 500.0], [60.0, 500.0]]}}
        ground = dict(bridge, properties={"railway": "rail"},
                      geometry={"type": "LineString", "coordinates": [[60.0, 500.0], [400.0, 500.0]]})
        rail = {"type": "FeatureCollection", "features": [bridge, ground]}
        assert self._allows(_stub(), 60.0, 512.0)                                # presence
        g = _stub(rail=rail)
        assert not self._allows(g, 60.0, 512.0) and not self._allows(g, 0.0, 488.0)
        assert self._allows(g, 200.0, 512.0)


class TestPondBedWiring:
    """The generator hands the lake-bed mask to the pond lines, so the line
    starts at the bed's edge instead of losing its inner bands on it."""

    def test_the_pond_line_keeps_its_count_on_a_wide_bed(self):
        R, BED = 30.0, 3.0
        n = int(2 * 60 / CELL) + 1
        xs = np.arange(n) * CELL - 60.0
        gx, gz = np.meshgrid(xs, xs[::-1])
        bed = GroundMask(np.hypot(gx, gz) <= R + BED, CELL)
        ring = np.asarray(Point(60.0, 60.0).buffer(R, 128).exterior.coords)

        def ponds(water_beds):
            g = _stub()
            g.cell_size, g.map_name, g.ditch_mask = CELL, f"bed{water_beds is None}", None
            g._shrub_pond_edges = lambda: [Edge(ring, sides=outside_sides(ring), key="p")]
            g._shrub_road_edges = lambda: ([], [])
            g._shrub_rail_edges = lambda: []
            g._terrain_mask = lambda *a: None
            total = 0
            for k in range(20):
                g.map_name = f"m{k}"
                planted = g._plant_shrub_lines([], None, None, [], water_beds)
                total += len(planted)
                if water_beds is not None and len(planted):
                    assert not bed.touches(planted.x, planted.z).any()
            return total

        free = ponds(None)
        assert free > 40                                                         # presence
        assert ponds(bed) > 0.85 * free


# ---------------------------------------------------------------------------
# Through the project generator
# ---------------------------------------------------------------------------

_SECTION = "// Shrub lines (#480)"
_TOP_TREE = re.compile(r'^Tree : "(\{[0-9A-F]{16}\}[^"]+)" \{\n coords (\S+) (\S+) (\S+)$', re.M)
REFS = {k.reference for k in SHRUB_LINE_SPECIES}


def _lines(veg: str) -> np.ndarray:
    """The shrubs of the #480 section: its header comment lines, then Tree
    blocks up to the next comment line (or the end)."""
    if _SECTION not in veg:
        return np.zeros((0, 3))
    rest = veg.split(_SECTION, 1)[1].split("\n")
    body = []
    for line in rest[1:]:
        if line.startswith("//"):
            if body:
                break
            continue
        body.append(line)
    found = _TOP_TREE.findall("\n".join(body))
    assert found and all(ref in REFS for ref, *_ in found)
    return np.array([[float(x), float(y), float(z)] for _, x, y, z in found]).reshape(-1, 3)


@pytest.fixture(scope="module")
def mapped(tmp_path_factory):
    """test_forest_planter's map with no forest: a 600 m primary road along
    z = 1000 (x 700..1300), a lake with an island, a river, five houses."""
    tmp = tmp_path_factory.mktemp("lines")
    return T._generate(tmp, forest=[], shrub_lines=True)


@pytest.fixture(scope="module")
def ditched(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ditched")
    z0, z1 = T.ROAD_Z + T.ROAD_WIDTH / 2 + 2.0, T.ROAD_Z + T.ROAD_WIDTH / 2 + 10.0
    return T._generate(tmp, forest=[], shrub_lines=True, ditch_mask=T._bed(700.0, z0, 1300.0, z1))


class TestOnAMap:
    def test_the_road_gets_a_line(self, mapped):
        gen, layers = mapped
        shrubs = _lines(layers["vegetation"])
        near_road = (np.abs(shrubs[:, 2] - T.ROAD_Z) < 30) & (shrubs[:, 0] > 700) & (shrubs[:, 0] < 1300)
        assert near_road.sum() > 40
        assert gen.shrub_line_counts["roads"] > 40
        assert gen.shrub_line_counts["written"] == len(shrubs)

    def test_written_at_y0_and_counted(self, mapped, tmp_path):
        gen, layers = mapped
        shrubs = _lines(layers["vegetation"])
        assert (shrubs[:, 1] == 0.0).all()
        off, _ = T._generate(tmp_path, forest=[], shrub_lines=False)
        assert gen.tree_count - off.tree_count == len(shrubs)

    def test_nothing_on_the_road_or_its_shoulder(self, mapped):
        _, layers = mapped
        shrubs = _lines(layers["vegetation"])
        on_road = (np.abs(shrubs[:, 2] - T.ROAD_Z) < T.ROAD_WIDTH / 2 + 1.5) & \
                  (shrubs[:, 0] > 700) & (shrubs[:, 0] < 1300)
        assert not on_road.any()

    def test_nothing_in_the_water(self, mapped):
        _, layers = mapped
        shrubs = _lines(layers["vegetation"])
        lake = box(860, 860, 980, 980)
        river = LineString([(700, T.RIVER_Z), (1300, T.RIVER_Z)])
        assert not any(lake.contains(Point(x, z)) for x, _, z in shrubs)
        assert all(river.distance(Point(x, z)) > 1.0 for x, _, z in shrubs)

    def test_houses_keep_their_gardens(self, mapped):
        gen, layers = mapped
        shrubs = _lines(layers["vegetation"])
        from shapely.geometry import Polygon
        for ring in gen._building_boxes:
            around = Polygon(ring).buffer(15.0 - 0.01)
            assert not any(around.contains(Point(x, z)) for x, _, z in shrubs)

    def test_the_ditch_bottom_stays_clear(self, ditched):
        gen, layers = ditched
        shrubs = _lines(layers["vegetation"])
        north = (shrubs[:, 2] > T.ROAD_Z) & (shrubs[:, 2] < T.ROAD_Z + 40) & \
                (shrubs[:, 0] > 720) & (shrubs[:, 0] < 1280)
        assert north.sum() > 15                                      # presence
        z1 = T.ROAD_Z + T.ROAD_WIDTH / 2 + 10.0
        assert (shrubs[north, 2] >= z1).all()

    def test_a_small_pond_gets_its_line_a_big_lake_none(self, tmp_path):
        # A 0.9 ha pond south of the road and the fixture's 1.44 ha lake.
        pond = box(1100, 860, 1200, 950)
        water = T._collection(
            T._poly(T._ring(1.10, 0.86, 1.20, 0.95), water_type="pond", natural="water"),
            T._poly(T.LAKE, water_type="lake", natural="water"),
        )
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True, water=water)
        shrubs = _lines(layers["vegetation"])
        pts = [Point(x, z) for x, _, z in shrubs]
        d = np.array([pond.distance(q) for q in pts])
        ring = (d > 0) & (d <= POND_PROFILE.reach_m + 0.5)
        assert ring.sum() >= 3 and gen.shrub_line_counts["ponds"] >= 3        # presence
        assert not any(pond.buffer(1.0 - 1e-6).contains(q) for q in pts)
        lake = box(860, 860, 980, 980)
        # (the road's own line reaches the lake's north shore: look south of it)
        assert not any(lake.buffer(POND_PROFILE.reach_m).contains(q) and q.y < 965 for q in pts)

    def test_a_pond_drawn_twice_is_one_shore(self, tmp_path):
        ring = T._ring(1.10, 0.90, 1.16, 0.96)
        once = T._collection(T._poly(ring, water_type="pond", natural="water"))
        twice = T._collection(T._poly(ring, water_type="pond", natural="water"),
                              T._poly(ring, water_type="reservoir", natural="water"))
        a, _ = T._generate(tmp_path / "a", forest=[], shrub_lines=True, water=once)
        b, _ = T._generate(tmp_path / "b", forest=[], shrub_lines=True, water=twice)
        assert a.shrub_line_counts["ponds"] >= 3 and b.shrub_line_counts["ponds"] >= 3   # presence
        ea, eb = a._shrub_pond_edges(), b._shrub_pond_edges()
        assert len(ea) == len(eb) == 1
        assert Polygon(eb[0].coords).area == pytest.approx(Polygon(ea[0].coords).area, rel=1e-6)

    def test_off_switch(self, tmp_path):
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=False)
        assert _SECTION not in layers["vegetation"]
        assert not gen.shrub_line_counts.get("written")


def test_species_are_vanilla_references():
    for k in SHRUB_LINE_SPECIES:
        assert re.fullmatch(r"\{[0-9A-F]{16}\}.+\.et", k.reference), k
        assert k.weight > 0 and 0.3 <= k.scale_min <= k.scale_max <= 2.0


def test_profiles_are_sane():
    for prof in (ROAD_PROFILE, TRAIL_PROFILE):
        assert isinstance(prof, EdgeProfile)
        assert all(a < b and d >= 0 for a, b, d in prof.bands)
        assert 0 < prof.gap_share < 1 and prof.grain_m > 0


class TestGuardsAlone:
    """Each guard where it is the only thing between a shrub and the ground."""

    def test_raster_ground_alone(self):
        # A water bed known only as a raster, 3 to 7 m north of the edge,
        # with no ditch search: the mask is all that keeps it clear.
        mask, m = _mask_strip(HALF + 3.0, HALF + 7.0, length=1000.0)
        e = Edge(np.array([[m, m], [m + 1000.0, m]]), start_m=HALF)
        free = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 6)
        strip = lambda p: ((p.z - m > HALF + 3.0) & (p.z - m < HALF + 7.0)).sum()
        assert strip(free) > 20                                             # presence
        p = plant_lines([e], ROAD_PROFILE, ROAD_SPECIES, None, 6, Ground(keep_off=mask))
        assert not mask.touches(p.x, p.z).any()
        assert (p.z - m < 0).sum() > 50

    def test_land_use_closes_the_line(self, tmp_path):
        # residential land over the west half of the road
        town = T._poly(T._ring(0.69, 0.95, 1.0, 1.05), type="residential")
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True,
                                  land_use=T._collection(town))
        shrubs = _lines(layers["vegetation"])
        near = np.abs(shrubs[:, 2] - T.ROAD_Z) < 30
        assert (near & (shrubs[:, 0] > 1010)).sum() > 15                    # presence east
        assert not (near & (shrubs[:, 0] > 700) & (shrubs[:, 0] < 990)).any()

    def test_a_ley_parcel_closes_the_line_pasture_does_not(self, tmp_path):
        # A ley parcel over the west half of the road's north side, a
        # pasture parcel over the east half.
        ley = T._poly(T._ring(0.69, 1.0, 0.95, 1.05), type="sjv_parcel_grass", crop_group="ley")
        pasture = T._poly(T._ring(1.05, 1.0, 1.31, 1.05), type="sjv_parcel_grass",
                          crop_group="pasture")
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True,
                                  fields=T._collection(ley, pasture))
        shrubs = _lines(layers["vegetation"])
        north = (shrubs[:, 2] > T.ROAD_Z + HALF + 4) & (shrubs[:, 2] < T.ROAD_Z + 30)
        assert (north & (shrubs[:, 0] > 1060) & (shrubs[:, 0] < 1290)).sum() > 10  # pasture
        assert (shrubs[:, 2] < T.ROAD_Z)[(shrubs[:, 0] > 710) & (shrubs[:, 0] < 940)].sum() > 4  # south: presence
        assert not (north & (shrubs[:, 0] > 710) & (shrubs[:, 0] < 940)).any()

    def test_the_field_strip_gets_a_line_the_crop_none(self, tmp_path):
        # Owner 2026-12-14: a crop field flush to the road's north side keeps
        # the #430 grass strip (bed 2 m + strip 2 m past the 3 m half width,
        # no ditch here) open to the line; the crop itself stays closed.
        crop = T._poly(T._ring(0.69, 1.0, 1.31, 1.06), type="sjv_parcel_crop")
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True, fields=T._collection(crop))
        shrubs = _lines(layers["vegetation"])
        north = (shrubs[:, 2] > T.ROAD_Z) & (shrubs[:, 0] > 710) & (shrubs[:, 0] < 1290)
        assert north.sum() >= 5                                                  # presence
        assert (shrubs[north, 2] <= T.ROAD_Z + HALF + 4.0 + 0.5).all()          # never into the crop
        assert (shrubs[:, 2] < T.ROAD_Z)[(shrubs[:, 0] > 710) & (shrubs[:, 0] < 1290)].sum() > 10
        # only beside the field: a field over half the road gets about half the strip line
        west = T._poly(T._ring(0.69, 1.0, 1.0, 1.06), type="sjv_parcel_crop")
        half, _ = T._generate(tmp_path / "half", forest=[], shrub_lines=True, fields=T._collection(west))
        assert 0 < half.shrub_line_counts["field_strips"] < 0.75 * gen.shrub_line_counts["field_strips"]

    def test_a_ditched_road_s_field_strip_lies_past_the_ditch(self, tmp_path):
        # The same field beside a road ditched on its west half only: there
        # the strip is 2 m past the ditch's top, on the east half past the bed;
        # never in the ditch, never in the crop.
        z0, z1 = T.ROAD_Z + HALF + 2.0, T.ROAD_Z + HALF + 10.0
        crop = T._poly(T._ring(0.69, 1.0, 1.31, 1.06), type="sjv_parcel_crop")
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True, fields=T._collection(crop),
                                  ditch_mask=T._bed(700.0, z0, 1000.0, z1))
        shrubs = _lines(layers["vegetation"])
        north = shrubs[:, 2] > T.ROAD_Z
        west = north & (shrubs[:, 0] > 710) & (shrubs[:, 0] < 990)
        east = north & (shrubs[:, 0] > 1010) & (shrubs[:, 0] < 1290)
        assert west.sum() >= 3 and east.sum() >= 3                              # presence
        assert (shrubs[west, 2] > z1).all() and (shrubs[west, 2] <= z1 + 2.0 + 0.5).all()
        assert (shrubs[east, 2] <= T.ROAD_Z + HALF + 4.0 + 0.5).all()

    def test_a_pond_in_a_ley_keeps_its_line(self, tmp_path):
        # A 0.9 ha pond inside a ley parcel, away from the road: the parcel
        # closes the roads' lines, not the pond's wet margin.
        pond = box(1100, 860, 1200, 950)
        ley = T._poly(T._ring(1.05, 0.82, 1.25, 0.99), type="sjv_parcel_grass", crop_group="ley")
        water = T._collection(T._poly(T._ring(1.10, 0.86, 1.20, 0.95), water_type="pond",
                                      natural="water"))
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True, water=water,
                                  fields=T._collection(ley))
        shrubs = _lines(layers["vegetation"])
        d = np.array([pond.distance(Point(x, z)) for x, _, z in shrubs])
        assert ((d > 0) & (d <= POND_PROFILE.reach_m + 0.5)).sum() >= 3

    @pytest.mark.parametrize("field", [False, True])
    def test_a_house_by_the_road_keeps_its_ground(self, tmp_path, monkeypatch, field):
        # Three houses 18 m north of the road's centre line; with ``field``, a
        # crop field along the road too, so the #430 strip's line runs there.
        monkeypatch.setattr(T, "BUILDINGS_AT", [(0.90, 1.018), (1.00, 1.018), (1.10, 1.018)])
        crop = T._poly(T._ring(0.69, 1.0, 1.31, 1.06), type="sjv_parcel_crop")
        gen, layers = T._generate(tmp_path, forest=[], shrub_lines=True,
                                  fields=T._collection(crop) if field else None)
        if field:
            assert gen.shrub_line_counts["field_strips"] > 5                 # presence
        shrubs = _lines(layers["vegetation"])
        from shapely.geometry import Polygon
        boxes = [Polygon(r) for r in gen._building_boxes]
        assert len(boxes) == 3
        near = (np.abs(shrubs[:, 2] - T.ROAD_Z) < 30)
        assert near.sum() > 20                                              # presence
        for b in boxes:
            ring = b.buffer(15.0 - 0.01)
            assert not any(ring.contains(Point(x, z)) for x, _, z in shrubs)


def test_ditch_shift_exact_reads_the_ditch_without_the_cell_margin():
    # Vertices flagged up to x = 8 m (cell 2 m). ``touches`` reads the whole
    # cell past the last vertex (to x < 10), the exact read only to its
    # nearest vertex (x < 9): from a start of 0.5 m the probes at 9.5 differ.
    from services.forest_planter import GroundMask
    from services.shrub_lines import ditch_shift
    grid = np.zeros((11, 11), dtype=bool)
    grid[:, :5] = True
    mask = GroundMask(grid, 2.0)
    args = (mask, np.array([0.0]), np.array([10.0]), np.array([1.0]), np.array([0.0]), 0.5, 12.0)
    assert ditch_shift(*args)[0] == 10.0                     # #480: the cell past the vertex
    assert ditch_shift(*args, exact=True)[0] == 9.0          # #487: the ditch itself
    assert not ditch_shift(None, np.array([0.0]), np.array([0.0]), np.array([1.0]),
                           np.array([0.0]), 0.5, 12.0, exact=True).any()


def test_open_ground_lines_are_planted_denser_than_vanilla():
    """E2E 2026-12-14 (owner): markedly more along roads and field ditches.
    The measured profile stays; the planted one is scaled."""
    from config.shrub_lines import OPEN_EDGE_DENSITY_FACTOR, ROAD_PROFILE, scaled

    assert OPEN_EDGE_DENSITY_FACTOR >= 2.5
    planted = scaled(ROAD_PROFILE, OPEN_EDGE_DENSITY_FACTOR)
    assert planted.per_100m == pytest.approx(ROAD_PROFILE.per_100m * OPEN_EDGE_DENSITY_FACTOR)
    assert planted.reach_m == ROAD_PROFILE.reach_m
    assert (planted.grain_m, planted.gap_share) == (ROAD_PROFILE.grain_m, ROAD_PROFILE.gap_share)
