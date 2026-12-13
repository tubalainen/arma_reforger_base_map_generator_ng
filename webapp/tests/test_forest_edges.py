"""The shrub band in front of a forest that meets open ground (#392).

Every guard here is checked against a populated control first: the same
ground without the thing that should keep the shrubs out holds shrubs.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, box

from config.forest_trees import (
    EDGE_BAND_WIDTH_M,
    EDGE_GAP_SHARE,
    EDGE_PATCH_M,
    EDGE_SHRUB_SPECIES,
    EDGE_SHRUBS_PER_100M,
    TREE_MIN_SPACING_M,
)
from services.forest_planter import GroundMask, TerrainHeights, patch_field, plant_edge_band
from tests.test_forest_planter import (
    CELL,
    FOREST,
    _collection,
    _generate,
    _plane,
    _poly,
    _ring,
)

FOREST_BOX = box(0, 0, 2000, 200)      # 4.4 km of outline


def _band(forest=FOREST_BOX, seed=1, **kw):
    args = dict(width_m=EDGE_BAND_WIDTH_M, per_100m=EDGE_SHRUBS_PER_100M,
                grain_m=EDGE_PATCH_M, gap_share=EDGE_GAP_SHARE)
    args.update(kw)
    return plant_edge_band(forest, EDGE_SHRUB_SPECIES, None, seed, **args)


def _xz(band):
    return np.column_stack([band.shrubs.x, band.shrubs.z])


def _distance(points, geometry):
    import shapely
    return shapely.distance(geometry, shapely.points(points[:, 0], points[:, 1]))


class TestTheBand:
    def test_shrubs_stand_outside_the_forest_and_within_the_band(self):
        band = _band()
        pts = _xz(band)
        assert len(pts) > 150
        d = _distance(pts, FOREST_BOX)
        assert (d > 0).all()                         # none in the forest
        assert d.max() <= EDGE_BAND_WIDTH_M          # none past the band
        assert band.edge_m == pytest.approx(FOREST_BOX.length, rel=1e-6)

    def test_about_the_measured_number_per_100_m(self):
        counts = [len(_band(seed=s).shrubs) / (FOREST_BOX.length / 100) for s in range(4)]
        assert 0.75 * EDGE_SHRUBS_PER_100M <= np.mean(counts) <= 1.05 * EDGE_SHRUBS_PER_100M

    def test_thinner_away_from_the_trees(self):
        d = np.concatenate([_distance(_xz(_band(seed=s)), FOREST_BOX) for s in range(4)])
        inner = (d <= EDGE_BAND_WIDTH_M / 2).sum()
        outer = (d > EDGE_BAND_WIDTH_M / 2).sum()
        assert inner > 2 * outer > 0

    def test_in_clumps_with_gaps(self):
        """Everon: 57 % of 8 m spots along the edge hold no shrub; spread
        evenly at this density it would be about 37 %."""
        empty, even = [], []
        along = np.arange(5, 2000, 10.0)
        spots = np.column_stack([np.r_[along, along], np.r_[np.zeros_like(along),
                                                          np.full_like(along, 200.0)]])
        for s in range(4):
            pts = _xz(_band(seed=s))
            counts = np.array([len(v) for v in cKDTree(pts).query_ball_point(spots, 8.0)])
            empty.append((counts == 0).mean())
            gapless = _xz(_band(seed=s, gap_share=0.0))
            counts = np.array([len(v) for v in cKDTree(gapless).query_ball_point(spots, 8.0)])
            even.append((counts == 0).mean())
        assert 0.45 <= np.mean(empty) <= 0.70
        assert np.mean(even) < np.mean(empty) - 0.1     # the gaps are the field's doing

    def test_several_species_in_the_measured_scale(self):
        band = _band()
        kinds = np.bincount(band.shrubs.kind, minlength=len(EDGE_SHRUB_SPECIES))
        assert (kinds > 0).sum() >= 4
        lo = np.array([k.scale_min for k in EDGE_SHRUB_SPECIES])[band.shrubs.kind]
        hi = np.array([k.scale_max for k in EDGE_SHRUB_SPECIES])[band.shrubs.kind]
        assert ((band.shrubs.scale >= lo) & (band.shrubs.scale <= hi)).all()

    def test_no_two_closer_than_the_spacing(self):
        pts = _xz(_band())
        assert cKDTree(pts).query(pts, k=2)[0][:, 1].min() >= TREE_MIN_SPACING_M

    def test_the_same_seed_gives_the_same_band(self):
        a, b, c = _band(seed=7), _band(seed=7), _band(seed=8)
        assert np.array_equal(a.shrubs.x, b.shrubs.x) and np.array_equal(a.shrubs.kind, b.shrubs.kind)
        assert not (len(a.shrubs) == len(c.shrubs) and np.array_equal(a.shrubs.x, c.shrubs.x))

    def test_heights_come_from_the_ground(self):
        grid = _plane(101, 2101)
        heights = TerrainHeights(grid, 1.0)
        forest = box(100, 20, 1900, 80)
        band = plant_edge_band(forest, EDGE_SHRUB_SPECIES, heights, 3, width_m=8, per_100m=20,
                               grain_m=16, gap_share=0.3)
        assert len(band.shrubs)
        assert np.allclose(band.shrubs.y, heights.at(band.shrubs.x, band.shrubs.z))

    def test_a_forest_with_a_spike_still_gets_its_band(self):
        """make_valid turns a ring with a spike into a polygon plus a stray
        line; its boundary was None and the error cost every tree on the
        map (#394 G5, a WorldCover outline on a Gelderland map)."""
        minx, minz, maxx, maxz = FOREST_BOX.bounds
        midz = (minz + maxz) / 2
        spiked = Polygon([(minx, minz), (maxx, minz), (maxx, midz), (maxx + 50, midz),
                          (maxx, midz), (maxx, maxz), (minx, maxz), (minx, minz)])
        assert not spiked.is_valid
        assert len(_band(forest=spiked).shrubs) > 0
        # The generator makes the outline valid before it calls the band:
        # a valid GeometryCollection.
        import shapely
        made_valid = shapely.make_valid(spiked)
        assert made_valid.geom_type == "GeometryCollection" and made_valid.is_valid
        assert len(_band(forest=made_valid).shrubs) > 0

    def test_nothing_for_nothing(self):
        assert len(_band(forest=Polygon()).shrubs) == 0
        assert len(_band(per_100m=0).shrubs) == 0
        assert len(plant_edge_band(FOREST_BOX, (), None, 1, width_m=8, per_100m=7,
                                   grain_m=16, gap_share=0.5).shrubs) == 0


class TestWhereThereIsNoBand:
    SIDE = box(0, 200, 2000, 300)              # the ground north of the forest

    def _north(self, band):
        pts = _xz(band)
        return int(((pts[:, 1] > 200) & (pts[:, 0] > 0) & (pts[:, 0] < 2000)).sum())

    def test_closed_ground_takes_none_and_does_not_count_as_edge(self):
        assert self._north(_band()) > 30                                   # control
        band = _band(closed=self.SIDE)
        assert self._north(band) == 0
        assert band.edge_m == pytest.approx(FOREST_BOX.length - 2000, abs=1.0)
        # The other sides keep their density per metre.
        assert len(band.shrubs) > 0.5 * EDGE_SHRUBS_PER_100M * band.edge_m / 100

    def test_blocked_ground_takes_none(self):
        road = LineString([(-50, 203), (2050, 203)]).buffer(1.5)
        free = _xz(_band(seed=2))
        assert (_distance(free, road) == 0).sum() > 5                      # control
        pts = _xz(_band(seed=2, blocked=road))
        assert (_distance(pts, road) == 0).sum() == 0

    def test_past_a_road_along_the_edge_is_not_the_edge(self):
        """A road 2 m off the outline cuts the band; what is left beyond it
        does not touch the forest and gets nothing."""
        road = LineString([(-50, 203.5), (2050, 203.5)]).buffer(1.5)   # 202 to 205
        free = _xz(_band(seed=3))
        far = lambda p: (p[:, 1] > 205) & (p[:, 0] > 10) & (p[:, 0] < 1990)
        assert far(free).sum() > 10                                        # control
        pts = _xz(_band(seed=3, blocked=road))
        assert far(pts).sum() == 0
        assert ((pts[:, 1] > 200) & (pts[:, 1] < 202)).sum() > 0          # the near verge keeps its

    def test_ground_off_the_terrain_takes_none(self):
        terrain = box(-1000, -1000, 3000, 202)
        assert self._north(_band()) > 30                                   # control
        pts = _xz(_band(terrain=terrain))
        assert pts[:, 1].max() <= 202

    def test_flagged_ground_takes_none(self):
        grid = np.zeros((301, 2101), dtype=bool)
        grid[:, :] = False
        grid[0:96, :] = True                    # rows from the north edge: z > 204
        mask = GroundMask(grid, 1.0)
        free = _xz(_band(seed=4, terrain=box(0, -10, 2100, 300)))
        assert (free[:, 1] > 206).sum() > 5                                # control
        pts = _xz(_band(seed=4, terrain=box(0, -10, 2100, 300), keep_off=mask))
        assert (pts[:, 1] > 204).sum() == 0

    def test_between_two_forests_each_takes_its_own_side(self):
        a, b = box(0, 0, 1000, 200), box(0, 206, 1000, 400)
        pts_a = _xz(_band(forest=a, seed=5, closed=b, rivals=b))
        pts_b = _xz(_band(forest=b, seed=6, closed=a, rivals=a))
        gap_a = pts_a[(pts_a[:, 1] > 200) & (pts_a[:, 1] < 206)]
        gap_b = pts_b[(pts_b[:, 1] > 200) & (pts_b[:, 1] < 206)]
        assert len(gap_a) and len(gap_b)
        assert (gap_a[:, 1] <= 203).all() and (gap_b[:, 1] >= 203).all()
        free = _xz(_band(forest=a, seed=5, closed=b))
        assert (free[(free[:, 1] > 200) & (free[:, 1] < 206)][:, 1] > 203).any()   # control


class TestPatchField:
    def test_in_range_and_smooth(self):
        x = np.linspace(0, 500, 5001)
        f = patch_field(x, np.zeros_like(x), 16.0, 9)
        assert f.min() >= 0 and f.max() <= 1 and f.std() > 0.1
        assert np.abs(np.diff(f)).max() < 0.05          # 0.1 m steps

    def test_a_point_has_its_value_whatever_else_is_asked(self):
        x = np.array([10.0, 250.5, 3333.3])
        z = np.array([-40.0, 7.5, 1234.5])
        whole = patch_field(x, z, 16.0, 11)
        alone = np.array([patch_field(x[i:i + 1], z[i:i + 1], 16.0, 11)[0] for i in range(3)])
        assert np.array_equal(whole, alone)
        assert not np.array_equal(whole, patch_field(x, z, 16.0, 12))


# --- On a generated map -------------------------------------------------------

_TOP_TREE = re.compile(
    r'^Tree : "(\{[0-9A-F]{16}\}[^"]+)" \{\n coords (\S+) (\S+) (\S+)$', re.M
)
EDGE_REFS = {k.reference for k in EDGE_SHRUB_SPECIES}


def _edge_shrubs(veg: str) -> np.ndarray:
    part = veg.split("// Forest edges (#392)")
    if len(part) < 2:
        return np.zeros((0, 3))
    found = _TOP_TREE.findall(part[1])
    assert all(ref in EDGE_REFS for ref, *_ in found)
    return np.array([[float(x), float(y), float(z)] for _, x, y, z in found]).reshape(-1, 3)


FOREST_POLY = Polygon([(p[0] * 1000, p[1] * 1000) for p in FOREST])   # 800..1200 m


@pytest.fixture(scope="module")
def edged(tmp_path_factory):
    """The fixture map of test_forest_planter: one forest with a road and a
    river through it, a lake and five houses in it."""
    tmp = tmp_path_factory.mktemp("edged")
    gen, layers = _generate(tmp, forest=[_poly(FOREST, leaf_type="needleleaved")])
    return gen, layers, _edge_shrubs(layers["vegetation"])


@pytest.fixture(scope="module")
def edged_free(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("edged_free")
    gen, layers = _generate(tmp, obstacles=False)
    return gen, layers, _edge_shrubs(layers["vegetation"])


class TestOnAMap:
    def test_written_and_counted(self, edged):
        gen, layers, shrubs = edged
        assert len(shrubs) == gen.edge_shrub_count > 50
        assert gen.edge_forests == 1
        assert 1500 < gen.edge_length_m <= FOREST_POLY.length
        summary = gen.tree_summary()
        assert summary["edge_shrub_count"] == len(shrubs)
        # Top-level trees stand on the ground: written at height 0.
        assert (shrubs[:, 1] == 0.0).all()
        refs = set(re.findall(r'^Tree : "([^"]+)"', layers["vegetation"].split("// Forest edges")[1], re.M))
        assert len(refs) >= 2

    def test_counted_in_the_map_total(self, edged):
        gen = edged[0]
        forest_trees = sum(f["tree_count"] for f in gen.forest_splines)
        assert forest_trees > 0 and gen.edge_shrub_count > 0
        assert gen.tree_count == forest_trees + gen.edge_shrub_count

    def test_no_shrub_crowds_a_forest_tree(self, edged):
        from tests.test_forest_planter import _all_trees

        gen, layers, shrubs = edged
        trees = _all_trees(layers["vegetation"])[:, [0, 2]]
        gap = cKDTree(trees).query(shrubs[:, [0, 2]], k=1)[0]
        assert gap.min() >= TREE_MIN_SPACING_M - 0.002     # printed to the mm
        # Control: the band starts at the outline, where the trees stand.
        assert np.quantile(gap, 0.05) < 4.0

    def test_outside_the_forest_in_the_band(self, edged):
        _, _, shrubs = edged
        d = _distance(shrubs[:, [0, 2]], FOREST_POLY)
        assert (d > 0).all() and d.max() <= EDGE_BAND_WIDTH_M

    def test_none_on_the_road(self, edged, edged_free):
        road_z = 1000.0
        near = lambda s: (np.abs(s[:, 2] - road_z) < 3.0 + 1.5) & (np.abs(s[:, 0] - 1000) > 190)
        _, _, shrubs = edged
        assert near(shrubs).sum() == 0

    def test_none_in_the_river(self, edged):
        _, _, shrubs = edged
        assert (np.abs(shrubs[:, 2] - 1100.0) < 4.0).sum() == 0

    def test_the_free_map_has_shrubs_where_road_and_river_cross(self, edged_free):
        """The control for the two above: without them the same strips hold shrubs."""
        _, _, shrubs = edged_free
        strips = (np.abs(shrubs[:, 2] - 1000.0) < 8.0) | (np.abs(shrubs[:, 2] - 1100.0) < 8.0)
        assert strips.sum() > 0

    def test_planting_off_writes_none(self, tmp_path):
        gen, layers = _generate(tmp_path, plant=False)
        assert gen.edge_shrub_count == 0
        assert "Forest edges" not in layers["vegetation"]


class TestOpenGroundOnly:
    BESIDE = _ring(1.2, 0.8, 1.4, 1.2)             # east of the forest, touching it

    def _east(self, tmp_path, **kw):
        gen, layers = _generate(tmp_path, obstacles=False, **kw)
        shrubs = _edge_shrubs(layers["vegetation"])
        return gen, shrubs, shrubs[shrubs[:, 0] > 1200.0]

    def test_unmapped_and_farmland_take_a_band(self, tmp_path):
        _, _, east = self._east(tmp_path / "a")
        assert len(east) > 3
        _, _, east = self._east(tmp_path / "b", land_use=_collection(_poly(self.BESIDE, type="farmland")))
        assert len(east) > 3

    @pytest.mark.parametrize("kind", ["residential", "industrial", "farmyard", "orchard"])
    def test_built_up_and_planted_land_take_none(self, tmp_path, kind):
        gen, shrubs, east = self._east(tmp_path, land_use=_collection(_poly(self.BESIDE, type=kind)))
        assert len(east) == 0
        assert len(shrubs) > 0                     # the other three sides keep theirs

    @pytest.mark.parametrize("kind", ["scrub", "heath"])
    def test_scrub_and_heath_take_none(self, tmp_path, kind):
        # 1 m apart: touching outlines are merged into one forest before
        # anything is planted (spline_cleanup.normalize_polygons).
        beside = _ring(1.201, 0.8, 1.4, 1.2)
        forests = [_poly(FOREST, leaf_type="needleleaved"), _poly(beside, type=kind)]
        gen, layers = _generate(tmp_path, obstacles=False, forest=forests)
        shrubs = _edge_shrubs(layers["vegetation"])
        assert len(shrubs) > 0 and (shrubs[:, 0] > 1201.0).sum() == 0
        assert gen.edge_forests == 1               # scrub and heath grow no band of their own

    def test_a_field_keeps_the_band_inside_its_margin(self, tmp_path):
        """#430: over a crop field the band stops at the field margin; the
        control is the same edge with no field, which holds shrubs past it."""
        from config.surfaces import FIELD_MARGIN_FOREST_M

        _, _, free = self._east(tmp_path / "free")
        assert (free[:, 0] > 1200.0 + FIELD_MARGIN_FOREST_M).sum() > 0
        farmland = _collection(_poly(self.BESIDE, type="farmland"))
        _, _, east = self._east(tmp_path / "farm", land_use=farmland)
        assert len(east) > 0
        assert (east[:, 0] > 1200.0 + FIELD_MARGIN_FOREST_M).sum() == 0

    def test_a_crop_parcel_keeps_the_band_inside_its_margin(self, tmp_path):
        from config.surfaces import FIELD_MARGIN_FOREST_M

        fields = _collection(_poly(self.BESIDE, type="sjv_parcel_crop"))
        _, _, east = self._east(tmp_path, fields=fields)
        assert len(east) > 0
        assert (east[:, 0] > 1200.0 + FIELD_MARGIN_FOREST_M).sum() == 0

    def test_a_ley_parcel_on_mapped_farmland_takes_the_whole_band(self, tmp_path):
        """A ley parcel decides over the mapped farmland (field_surfaces):
        it is grass, so the band reaches its full width there."""
        from config.surfaces import FIELD_MARGIN_FOREST_M

        farmland = _collection(_poly(self.BESIDE, type="farmland"))
        fields = _collection(_poly(self.BESIDE, type="sjv_parcel_grass"))
        _, _, east = self._east(tmp_path, land_use=farmland, fields=fields)
        assert (east[:, 0] > 1200.0 + FIELD_MARGIN_FOREST_M).sum() > 0

    def test_water_takes_none_and_nothing_beyond_it(self, tmp_path):
        lake = _ring(1.2005, 0.8, 1.4, 1.2)          # 0.5 m off the forest
        water = _collection(_poly(lake, water_type="lake"))
        gen, layers = _generate(tmp_path, obstacles=False, water=water)
        shrubs = _edge_shrubs(layers["vegetation"])
        assert len(shrubs) > 0 and (shrubs[:, 0] > 1200.0).sum() == 0


class TestTheGuide:
    def test_said_only_when_planted(self, edged, tmp_path):
        from tests.test_forest_planter import _guide, _guide_metadata

        gen = edged[0]
        text = _guide(_guide_metadata(gen.tree_summary()), tmp_path)
        assert f"{gen.edge_shrub_count} shrubs (hazel" in text
        summary = dict(gen.tree_summary(), edge_shrub_count=0)
        (tmp_path / "b").mkdir()
        assert "shrubs (hazel" not in _guide(_guide_metadata(summary), tmp_path / "b")
