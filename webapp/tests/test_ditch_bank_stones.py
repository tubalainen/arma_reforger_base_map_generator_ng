"""Stones on ditch banks (#544).

Presence first (a run with ditches writes them, on both banks of a field
ditch and on the field bank of a road ditch), then the guards: never in a
ditch's bottom, on a road's bed, in the crop, at a pipe or an entrance,
where the ditch was filled or never cut, and the same stones every run.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from shapely.geometry import LineString

from config.roads import (
    ROAD_BED_MARGIN_M, ROAD_DITCH_BOTTOM_M, ROAD_DITCH_INNER_M, ROAD_DITCH_OUTER_M,
)
from config.stones import (
    STONE_CLASS_CODES, STONE_DITCH_BANK_KINDS, STONE_DITCH_BANK_MAX_SHARE,
    STONE_DITCH_BANK_PAST_TOP_M, STONE_MAX_OBJECTS, STONE_PREFABS, STONE_TREE_CORE_SHARE,
)
from services.ditch_bank_stones import (
    BANK_CODE, Bank, bank_candidates, ditch_bank_stones, field_beyond, rises_like_a_bank,
    thin_to,
)
from services.forest_planter import TerrainHeights

CELL = 2.0
DITCH_Z = 1050.0
FIELD_LO = ROAD_DITCH_BOTTOM_M / 2.0                       # the bottom's edge, 1 m
FIELD_HI = FIELD_LO + ROAD_DITCH_OUTER_M                   # the top, 4 m
FIELD_DEPTH = 0.7
ROAD_Z = 1000.0
ROAD_HALF = 3.0
ROAD_EDGE = ROAD_HALF + ROAD_BED_MARGIN_M                   # 5 m
ROAD_BOTTOM_IN = ROAD_EDGE + ROAD_DITCH_INNER_M             # 8 m
ROAD_LO = ROAD_BOTTOM_IN + ROAD_DITCH_BOTTOM_M              # 10 m
ROAD_HI = ROAD_LO + ROAD_DITCH_OUTER_M                      # 13 m
ROAD_DEPTH = 1.2


def _core(stones):
    return STONE_TREE_CORE_SHARE * stones.radius()


def _profile(d, lo, hi, depth, inner=None):
    """Depth below the ground at ``|d|`` from a ditch: flat bottom to
    ``lo``, rising to 0 at ``hi``; with ``inner`` (a road ditch) the bottom
    runs from ``inner[1]`` and the inner wall rises to 0 at ``inner[0]``."""
    d = np.abs(d)
    out = np.where(d <= lo, depth, np.where(d < hi, depth * (hi - d) / (hi - lo), 0.0))
    if inner is not None:
        a, b = inner
        out = np.where(d < a, 0.0, np.where(d < b, depth * (d - a) / (b - a), out))
    return out


def _terrain(rows=2049, cols=2049, field=True, road=True):
    """test_forest_planter's plane with the ditches cut into it: a field
    ditch along z = DITCH_Z (x 720..1280) and the road's ditches along
    z = ROAD_Z (x 700..1300). Returns (elevation, field cut, road cut)."""
    import tests.test_forest_planter as T

    elev = T._plane(rows, cols)
    x = np.arange(cols) * CELL
    z = (rows - 1 - np.arange(rows)) * CELL
    X, Z = np.meshgrid(x, z)
    field_cut = np.zeros_like(elev, dtype=bool)
    road_cut = np.zeros_like(elev, dtype=bool)
    if field:
        span = (X >= 720) & (X <= 1280)
        cut = _profile(Z - DITCH_Z, FIELD_LO, FIELD_HI, FIELD_DEPTH) * span
        elev = elev - cut
        field_cut = cut > 0
    if road:
        span = (X >= 700) & (X <= 1300)
        cut = _profile(Z - ROAD_Z, ROAD_LO, ROAD_HI, ROAD_DEPTH,
                       inner=(ROAD_EDGE, ROAD_BOTTOM_IN)) * span
        elev = elev - cut
        road_cut = cut > 0
    return elev, field_cut, road_cut


def _fields():
    import tests.test_forest_planter as T

    # Two crop fields north of the road, the ditch between them.
    return T._collection(
        T._poly(T._ring(0.70, 1.0135, 1.30, 1.05), type="sjv_parcel_crop"),
        T._poly(T._ring(0.70, 1.05, 1.30, 1.09), type="sjv_parcel_crop"),
    )


def _ditch_lines():
    return [LineString([(720.0, DITCH_Z), (1280.0, DITCH_Z)])]


_ENTITY = re.compile(r'^\S+ : "\{[0-9A-F]{16}\}(\S+?)\.et" \{\n coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)',
                     re.M)


def _layer_stones(text: str) -> np.ndarray:
    """(x, y, z) of each stone in stones.layer."""
    rows = [(float(x), float(y), float(z)) for _, x, y, z in _ENTITY.findall(text or "")]
    return np.array(rows).reshape(-1, 3)


def _run(tmp_path, name, *, fields=True, field=True, road=True, cut_terrain=True):
    import tests.test_forest_planter as T

    elev, field_cut, road_cut = _terrain(field=field, road=road)
    if not cut_terrain:
        elev = T._plane(2049, 2049)
    gen, layers = T._generate(
        tmp_path, name=name, forest=[], elevation=elev,
        fields=_fields() if fields else None,
        field_ditch_lines=_ditch_lines() if field else None,
        ditch_mask=(field_cut | road_cut) if (field or road) else None,
        field_ditch_mask=field_cut if field else None,
    )
    return gen, layers


def _bank(gen):
    s = gen.stones
    return s.take(s.cls == BANK_CODE)


# ---------------------------------------------------------------------------
# Through the whole project generation
# ---------------------------------------------------------------------------

class TestOnTheMap:

    @pytest.fixture(scope="class")
    def run(self, tmp_path_factory):
        return _run(tmp_path_factory.mktemp("bank"), "bank")

    def test_presence_on_both_banks_of_the_field_ditch(self, run):
        gen, layers = run
        bank = _bank(gen)
        assert gen.stone_counts.get("ditch_bank", 0) == len(bank) > 0
        on = (bank.x > 720) & (bank.x < 1280) & (np.abs(bank.z - DITCH_Z) < 10)
        assert (bank.z[on] > DITCH_Z).sum() >= 5 and (bank.z[on] < DITCH_Z).sum() >= 5
        # and they are in the layer, as stones lying on the ground
        written = _layer_stones(layers["stones"])
        near = (np.abs(written[:, 2] - DITCH_Z) < FIELD_HI + 1) & (written[:, 0] > 720)
        assert near.sum() == on.sum()
        assert (written[near, 1] == 0.0).all()
        assert gen.stone_summary()["ditch_banks"]["laid_field_ditch"] >= on.sum()

    def test_presence_on_the_field_bank_of_the_road_ditch_only(self, run):
        gen, _ = run
        bank = _bank(gen)
        d = bank.z - ROAD_Z
        road = (np.abs(d) < 20) & (bank.x > 700) & (bank.x < 1300)
        assert (d[road] > 0).sum() >= 5             # north: the field beyond
        assert not (d[road] < 0).any()              # south: no field, no stone
        assert gen.ditch_bank_stats["laid_road_ditch"] >= road.sum()

    def test_on_the_bank_never_the_bottom_nor_the_crop(self, run):
        gen, _ = run
        bank = _bank(gen)
        core = _core(bank)
        f = np.abs(bank.z - DITCH_Z) < 10
        d = np.abs(bank.z[f] - DITCH_Z)
        assert (d - core[f] >= FIELD_LO - 1e-6).all()
        assert (d <= FIELD_HI + STONE_DITCH_BANK_PAST_TOP_M + 1e-6).all()
        r = np.abs(bank.z - ROAD_Z) < 20
        d = bank.z[r] - ROAD_Z
        assert (d - core[r] >= ROAD_LO - 1e-6).all()
        assert (d <= ROAD_HI + STONE_DITCH_BANK_PAST_TOP_M + 1e-6).all()

    def test_varied_small_to_medium_kinds(self, run):
        gen, _ = run
        bank = _bank(gen)
        assert set(bank.prefab) <= {k.prefab for k in STONE_DITCH_BANK_KINDS}
        assert len(set(bank.prefab)) >= 3
        assert bank.scale.max() / bank.scale.min() > 1.5
        assert (bank.radius() <= 1.5).all()

    def test_clusters_lie_along_the_bank(self, run):
        # #530: a cluster's up axis is the ground's; on the north bank of the
        # field ditch the ground rises north, so it leans (pitch) that way.
        gen, _ = run
        bank = _bank(gen)
        cl = np.array(["Cluster" in p for p in bank.prefab])
        if not cl.any():
            pytest.skip("no cluster drawn on this map")
        tilt = np.hypot(bank.pitch[cl], bank.roll[cl])
        assert (tilt > 2.0).any()

    def test_the_same_stones_every_run(self, run, tmp_path):
        gen, _ = run
        again, _ = _run(tmp_path, "again")
        a, b = _bank(gen), _bank(again)
        assert len(a) == len(b) and np.allclose(a.x, b.x) and np.allclose(a.z, b.z)

    def test_no_cut_no_bank_no_stone(self, tmp_path):
        # The masks say ditch but the ground is flat (a bed filled it all):
        # no bank to lie on.
        gen, _ = _run(tmp_path, "flat", cut_terrain=False)
        assert len(_bank(gen)) == 0
        assert gen.ditch_bank_stats["not_on_a_bank"] > 0

    def test_without_ditches_none(self, tmp_path):
        gen, _ = _run(tmp_path, "none", field=False, road=False)
        assert len(_bank(gen)) == 0

    def test_without_fields_no_road_bank_stones(self, tmp_path):
        gen, _ = _run(tmp_path, "nofield", fields=False, field=False)
        assert len(_bank(gen)) == 0

    def test_a_failure_costs_these_stones_only(self, tmp_path, monkeypatch):
        import services.ditch_bank_stones as M

        def boom(*a, **k):
            raise RuntimeError("boom")
        monkeypatch.setattr(M, "ditch_bank_stones", boom)
        gen, layers = _run(tmp_path, "boom")
        assert gen.ditch_bank_stats == {"failed": True}
        assert not gen.stones_failed
        assert len(_bank(gen)) == 0


# ---------------------------------------------------------------------------
# The guards, on a stand-in generator
# ---------------------------------------------------------------------------

class _Gen:
    """What ditch_bank_stones reads from the project generator."""

    def __init__(self, *, field=True, road=True, culverts=(), entrances=(), roads=None,
                 lines=None, crops=True, heights=True):
        from shapely.geometry import box

        elev, field_cut, road_cut = _terrain(field=field, road=road)
        self.map_name = "Bank"
        self.cell_size = CELL
        self.elevation = elev
        self.field_ditch_lines = _ditch_lines() if lines is None else lines
        self.field_ditch_mask = field_cut
        self.ditch_mask = field_cut | road_cut
        self._culvert_xz = list(culverts)
        self.ditch_entrances = list(entrances)
        self._road_lines_written = roads if roads is not None else [
            ({"width_m": 2 * ROAD_HALF}, [(700.0, ROAD_Z), (1300.0, ROAD_Z)])]
        self._crops = [box(700, 1013.5, 1300, 1050), box(700, 1050, 1300, 1090)] if crops else []
        self._heights = heights
        if not heights:
            self.field_ditch_mask = None        # no cut known: geometry alone

    def _terrain_mask(self, mask, what):
        return None if mask is None else np.asarray(mask, dtype=bool)

    def _crop_fields_local(self):
        return self._crops

    def _built_ground(self):
        if not self._heights:
            return None, "no_elevation"
        return TerrainHeights(self.elevation, CELL), None


class TestGuards:

    @pytest.fixture(scope="class")
    def base(self):
        return ditch_bank_stones(_Gen(), STONE_MAX_OBJECTS)

    def test_presence(self, base):
        stones, stats = base
        assert stats["laid_field_ditch"] > 5 and stats["laid_road_ditch"] > 5

    def test_a_pipe_end_keeps_its_ring(self, base):
        stones, _ = base
        x = float(stones.x[0])
        z = float(stones.z[0])
        near, _ = ditch_bank_stones(_Gen(culverts=[(x, z)]), STONE_MAX_OBJECTS)
        assert len(near) < len(stones)
        assert not (np.hypot(near.x - x, near.z - z) < 4.0 + near.radius()).any()

    def test_an_entrance_stays_open(self, base):
        stones, _ = base
        road = np.abs(stones.z - ROAD_Z) < 20
        x = float(stones.x[road][0])
        # an entrance on the north side, along +x (left of +x is +z)
        e = {"x": x, "z": ROAD_Z + ROAD_EDGE, "along": (1.0, 0.0), "side": 1, "bottom_m": 2.0}
        near, _ = ditch_bank_stones(_Gen(entrances=[e]), STONE_MAX_OBJECTS)
        r = np.abs(near.z - ROAD_Z) < 20
        assert not (np.abs(near.x[r] - x) < 5.0).any()
        assert r.sum() > 0

    def test_never_in_a_neighbour_ditch_s_bottom(self):
        # Field ditches across the first every 15 m (geometry alone, no
        # heights): stones by the joints, none of either in the other's
        # bottom.
        from shapely import distance, points

        lines = _ditch_lines() + [LineString([(x, 1030.0), (x, 1070.0)])
                                  for x in np.arange(730.0, 1280.0, 15.0)]
        stones, stats = ditch_bank_stones(_Gen(lines=lines, heights=False), STONE_MAX_OBJECTS)
        assert stats["on_bottom_or_bed"] > 0
        core = STONE_TREE_CORE_SHARE * stones.radius()
        for ln in lines:
            d = distance(ln, points(stones.x, stones.z))
            assert (d - core >= FIELD_LO - 1e-6).all()
        joint = np.abs(((stones.x - 730.0 + 7.5) % 15.0) - 7.5)
        assert ((joint < 6.0) & (np.abs(stones.z - DITCH_Z) < 6.0)).sum() >= 3

    def test_never_on_a_road_bed(self):
        # A track along the ditch's south bank: its bed takes that bank.
        track = ({"width_m": 3.0}, [(700.0, DITCH_Z - 3.0), (1300.0, DITCH_Z - 3.0)])
        roads = [({"width_m": 2 * ROAD_HALF}, [(700.0, ROAD_Z), (1300.0, ROAD_Z)]), track]
        stones, _ = ditch_bank_stones(_Gen(roads=roads), STONE_MAX_OBJECTS)
        core = STONE_TREE_CORE_SHARE * stones.radius()
        d = np.abs(stones.z - (DITCH_Z - 3.0))
        assert (d - core >= 1.5 + ROAD_BED_MARGIN_M - 1e-6).all()
        assert (stones.z > DITCH_Z).sum() > 0            # the north bank keeps its stones

    def test_no_crop_no_road_bank_stones(self):
        stones, stats = ditch_bank_stones(_Gen(crops=False), STONE_MAX_OBJECTS)
        assert stats.get("laid_road_ditch", 0) == 0 and stats["laid_field_ditch"] > 0

    def test_the_cap(self):
        stones, stats = ditch_bank_stones(_Gen(), 7)
        assert len(stones) == 7 and stats["thinned"] > 0
        assert STONE_DITCH_BANK_MAX_SHARE * STONE_MAX_OBJECTS >= 1000


class TestCandidates:

    def _banks(self):
        coords = np.array([[0.0, 0.0], [500.0, 0.0]])
        return [Bank(coords, s, FIELD_LO, FIELD_HI, 0.0, "field") for s in (1, -1)]

    def test_clusters_on_both_sides_within_the_band(self):
        c = bank_candidates(self._banks(), 1)
        assert len(c) > 10
        core = STONE_TREE_CORE_SHARE * c.stones.radius()
        d = np.abs(c.stones.z)
        assert (d - core >= FIELD_LO - 1e-9).all()
        assert (d <= FIELD_HI + STONE_DITCH_BANK_PAST_TOP_M + 1e-9).all()
        assert (c.stones.z > 0).any() and (c.stones.z < 0).any()
        assert (c.stones.cls == STONE_CLASS_CODES["ditch_bank"]).all()

    def test_clustered_not_even(self):
        c = bank_candidates(self._banks()[:1], 3, clusters_per_100m=1.0)
        gaps = np.diff(np.sort(c.stones.x))
        assert (gaps > 20).sum() >= 1 and (gaps < 4).sum() >= 1

    def test_a_bank_s_stones_do_not_depend_on_the_others(self):
        one = bank_candidates(self._banks()[:1], 5)
        other = Bank(np.array([[0.0, 300.0], [400.0, 300.0]]), 1, 1.0, 4.0, 0.0, "field")
        both = bank_candidates(self._banks()[:1] + [other], 5)
        mine = both.stones.z < 100
        assert np.allclose(np.sort(one.stones.x), np.sort(both.stones.x[mine]))

    def test_a_bank_is_where_the_ground_rises(self):
        c = bank_candidates(self._banks(), 1)
        rows, cols = 21, 301
        z = (rows - 1 - np.arange(rows)) * CELL - 20.0
        depth = _profile(z, FIELD_LO, FIELD_HI, FIELD_DEPTH)
        grid = np.tile((10.0 - depth)[:, None], (1, cols))

        class H:
            def at(self, x, zz):
                return TerrainHeights(grid, CELL).at(np.asarray(x), np.asarray(zz) + 20.0)
        ok = rises_like_a_bank(c, H())
        assert ok.mean() > 0.8
        flat = rises_like_a_bank(c, type("F", (), {"at": lambda s, x, z: np.zeros(np.size(x))})())
        assert not flat.any()

    def test_field_beyond(self):
        from shapely.geometry import box

        coords = np.array([[0.0, 0.0], [200.0, 0.0]])
        banks = [Bank(coords, s, 10.0, 13.0, 9.0, "road", field_probe_m=17.0) for s in (1, -1)]
        c = bank_candidates(banks, 2)
        keep = field_beyond(c, box(0, 15, 200, 60))
        assert keep.any() and (c.stones.z[keep] > 0).all()
        assert not field_beyond(c, None).any()

    def test_thin_keeps_a_subset(self):
        c = bank_candidates(self._banks(), 1)
        t = thin_to(c, len(c) // 2, 9)
        assert len(t) == len(c) // 2
        assert set(zip(t.stones.x.round(3), t.stones.z.round(3))) <= set(
            zip(c.stones.x.round(3), c.stones.z.round(3)))

    def test_the_kinds_are_vanilla_stones_of_the_422_set(self):
        for k in STONE_DITCH_BANK_KINDS:
            assert k.prefab in STONE_PREFABS
            assert STONE_PREFABS[k.prefab].radius_m * k.scale_max <= 1.5


class TestTheRateIsTheBanks:
    """#621: about three times the stones on the banks between fields; the
    road ditches as before."""

    COORDS = np.array([[0.0, 0.0], [2000.0, 0.0]])

    def test_a_bank_without_a_rate_is_drawn_as_before(self):
        from config.stones import STONE_DITCH_BANK_CLUSTERS_PER_100M

        plain = bank_candidates([Bank(self.COORDS, 1, FIELD_LO, FIELD_HI, 0.0, "road")], 3)
        same = bank_candidates([Bank(self.COORDS, 1, FIELD_LO, FIELD_HI, 0.0, "road",
                                     per_100m=STONE_DITCH_BANK_CLUSTERS_PER_100M)], 3)
        assert len(plain) > 50
        assert np.array_equal(plain.stones.x, same.stones.x)
        assert np.array_equal(plain.stones.z, same.stones.z)

    def test_the_road_ditch_keeps_its_rate_and_the_field_ditch_has_three_times(self):
        from config.stones import (
            STONE_DITCH_BANK_CLUSTERS_PER_100M, STONE_FIELD_BANK_CLUSTERS_PER_100M,
        )
        from services.ditch_bank_stones import field_ditch_banks, road_ditch_banks

        roads = road_ditch_banks(
            [({"width_m": 6.0}, [(0.0, 0.0), (2000.0, 0.0)])], np.ones((2, 2), dtype=bool))
        assert roads and all(b.per_100m is None for b in roads)
        fields = field_ditch_banks([LineString([(0.0, 0.0), (2000.0, 0.0)])])
        assert all(b.per_100m == STONE_FIELD_BANK_CLUSTERS_PER_100M for b in fields)
        assert STONE_FIELD_BANK_CLUSTERS_PER_100M == 3 * STONE_DITCH_BANK_CLUSTERS_PER_100M
        dense = len(bank_candidates(fields, 3))
        base = len(bank_candidates(
            [Bank(b.coords, b.side, b.lo_m, b.hi_m, b.bottom_m, b.kind) for b in fields], 3))
        assert 2.4 < dense / base < 3.6


def _stretch(in_field=None, water_type="stream", widths=True, z0=1150.0):
    from services.river_water import RiverStretch

    xs = np.arange(720.0, 1281.0, 8.0)
    return RiverStretch(
        water_type, "", 7.5, [(float(x), 10.0, z0) for x in xs],
        [7.5] * len(xs) if widths else None,
        ([in_field] * len(xs)) if in_field is not None else None,
    )


class TestAStreamsBanks:
    """#620: stones along a stream, in its shallows and at the water's edge."""

    def test_both_sides_of_the_water(self):
        from config.stones import (
            STONE_STREAM_BANK_CLUSTERS_PER_100M, STONE_STREAM_BANK_IN_WATER_M,
            STONE_STREAM_BANK_PAST_EDGE_M,
        )
        from services.ditch_bank_stones import stream_banks

        banks = stream_banks([_stretch()])
        assert banks and {b.side for b in banks} == {1, -1}
        assert all(b.kind == "stream" for b in banks)
        assert all(b.per_100m == STONE_STREAM_BANK_CLUSTERS_PER_100M for b in banks)
        assert all(b.lo_m == pytest.approx(3.75 - STONE_STREAM_BANK_IN_WATER_M) for b in banks)
        assert all(b.hi_m == pytest.approx(3.75 + STONE_STREAM_BANK_PAST_EDGE_M) for b in banks)
        # The whole stretch, once on each side.
        assert sum(b.length_m for b in banks) == pytest.approx(2 * 560.0)
        c = bank_candidates(banks, 5)
        assert c.stream.all() and not c.road.any() and len(c) > 20

    def test_a_field_watercourse_at_the_field_banks_rate(self):
        from config.stones import STONE_FIELD_BANK_CLUSTERS_PER_100M
        from services.ditch_bank_stones import stream_banks

        banks = stream_banks([_stretch(in_field=True)])
        assert banks and all(b.per_100m == STONE_FIELD_BANK_CLUSTERS_PER_100M for b in banks)

    def test_not_a_river_nor_water_without_a_width(self):
        from services.ditch_bank_stones import stream_banks

        assert stream_banks([_stretch(water_type="river"), _stretch(widths=False)]) == []
        assert stream_banks(None) == []

    def test_on_the_map_they_lie_at_the_water(self, tmp_path):
        """Through the whole project generation: the stream's line keeps the
        ground clear 5 m to each side (trees), and the stream's own stones
        are told from that water as the shore's are."""
        import tests.test_forest_planter as T

        z0 = 1150.0
        rows, cols = 2049, 2049
        elev = T._plane(rows, cols)
        zz = ((rows - 1 - np.arange(rows)) * CELL)[:, None] + np.zeros((1, cols))
        xx = (np.arange(cols) * CELL)[None, :] + np.zeros((rows, 1))
        elev = elev - _profile(zz - z0, 1.0, 4.0, 1.0) * ((xx >= 700) & (xx <= 1300))
        heights = TerrainHeights(elev, CELL)
        st = _stretch(z0=z0)
        st.points = [(x, float(heights.at(np.array([x]), np.array([z]))[0]) + 0.7, z)
                     for x, _y, z in st.points]
        stream = {"type": "Feature", "properties": {"water_type": "stream"},
                  "geometry": {"type": "LineString",
                               "coordinates": [[0.72, z0 / 1000.0], [1.28, z0 / 1000.0]]}}
        gen, layers = T._generate(
            tmp_path, name="stream", forest=[], obstacles=False, elevation=elev,
            water=T._collection(stream), river_stretches=[st],
        )
        assert gen.ditch_bank_stats["laid_stream_bank"] > 20
        s = gen.stones
        d = np.abs(s.z - z0)
        at_water = (s.x > 715) & (s.x < 1285) & (d < 6.0)
        assert at_water.sum() > 0.5 * gen.ditch_bank_stats["laid_stream_bank"]
        assert d[at_water].min() >= 3.75 - 1.2 - 1e-6
