"""Power-line corridors through forest are dressed (#636).

Bushes, young trees, grass tufts and stumps grow where a line's corridor
crosses a planted forest, and only there; the corridor's floor is tall grass
with heather patches instead of forest floor.

Every guard is tested on input that has something to guard, and shown to
bite: the same fixture without the guard (no poles, no keep-off ground, a
rule switched off) plants or paints what the guard holds back."""

from __future__ import annotations

import re

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import LineString, Point, box

from config.enfusion import SURFACE_MATERIAL_MAP
from config.forest_decor import CONIFEROUS, DECIDUOUS, MIXED
from config.forest_trees import TREE_MAX_OBJECTS, TREE_MIN_SPACING_M
from config.power_corridors import (
    CORRIDOR_HEATH_SHARE,
    CORRIDOR_KINDS,
    CORRIDOR_MAX_STAGE,
    CORRIDOR_MIX,
    CORRIDOR_SPECIES,
    CORRIDOR_STUMP_KINDS,
    CORRIDOR_STUMPS_PER_HA,
    CORRIDOR_TUFTS_PER_HA,
    CORRIDOR_ZONES,
    POLE_BUSH_ONLY_M,
    POLE_FOOT_CLEAR_M,
    WIRE_CLEARANCE_MARGIN_M,
    WIRE_SIDE_MARGIN_M,
)
from config.power_lines import FAMILIES, HV_02_POLE
from services import power_corridors as PC
from services.power_corridors import CorridorLine, clear_of_wires, plant_corridors, zone_of
from services.power_lines import _footprint
from services.shrub_lines import Ground
from tests import test_forest_planter as T

HV = FAMILIES["hv"]
W_HV = HV.corridor_half_width_m
REACH_HV = max(abs(s[0]) for s in HV_02_POLE.slots)
Z0 = 1000.0

KIND_OF = {k.kind.guid: k for k in CORRIDOR_KINDS}
N_KINDS = len(CORRIDOR_KINDS)


def _hv(points) -> CorridorLine:
    return CorridorLine(LineString(points), W_HV, "hv", HV.min_clearance_m)


def _line_of(family: str, points) -> CorridorLine:
    fam = FAMILIES[family]
    return CorridorLine(LineString(points), fam.corridor_half_width_m, family, fam.min_clearance_m)


def _feet(xs, z=Z0):
    return [(float(x), z, _footprint(HV_02_POLE, float(x), z, 90.0, POLE_FOOT_CLEAR_M)) for x in xs]


def _group(planted) -> np.ndarray:
    """"bush" / "young" / "tuft" / "stump" of each planted object."""
    names = [KIND_OF[CORRIDOR_SPECIES[k].guid].group if k < N_KINDS else "stump"
             for k in planted.kind]
    return np.array(names, dtype=object)


def _stage(planted) -> np.ndarray:
    return np.array([KIND_OF[CORRIDOR_SPECIES[k].guid].stage if k < N_KINDS else -1
                     for k in planted.kind])


def _top(planted) -> np.ndarray:
    return np.array([KIND_OF[CORRIDOR_SPECIES[k].guid].top_m if k < N_KINDS else 0.0
                     for k in planted.kind]) * planted.scale


# A 3 km line through one big coniferous forest that it leaves at both ends:
# x 0..3000 along z 1000, the forest x 500..2500.
LONG = [(0.0, Z0), (3000.0, Z0)]
WOOD = box(500.0, 0.0, 2500.0, 2000.0)


@pytest.fixture(scope="module")
def long_run():
    return plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="m")


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------

class TestConfig:
    def test_every_prefab_is_a_measured_tree_reference(self):
        assert len(CORRIDOR_KINDS) >= 25
        for k in CORRIDOR_KINDS:
            assert re.fullmatch(r"\{[0-9A-F]{16}\}.+\.et", k.kind.reference), k
            assert k.group in ("bush", "young", "tuft")
            assert 0.3 <= k.top_m <= 9.0 and 0.3 <= k.half_m <= 4.0, k
            assert 0.3 <= k.kind.scale_min <= k.kind.scale_max <= 1.5, k

    def test_no_young_tree_past_stage_one(self):
        young = [k for k in CORRIDOR_KINDS if k.group == "young"]
        assert {k.stage for k in young} == {0, 1}
        assert CORRIDOR_MAX_STAGE == 1
        # The stage is the one in the prefab's name.
        for k in young:
            assert re.search(rf"_{k.stage}[a-z]*\.et$", k.kind.path), k

    def test_every_forest_type_has_every_mix(self):
        assert set(CORRIDOR_MIX) == {CONIFEROUS, DECIDUOUS, MIXED}
        for mixes in CORRIDOR_MIX.values():
            assert set(mixes) == {"bush", "young0", "young1", "tuft"}
            for key, mix in mixes.items():
                assert mix and all(w > 0 for _, w in mix)
                want = {"young0": ("young", 0), "young1": ("young", 1)}.get(key)
                for kind, _ in mix:
                    if want:
                        assert (kind.group, kind.stage) == want
                    else:
                        assert kind.group == key

    def test_stage_zero_fits_under_every_familys_wires(self):
        """Stage 0 is what stands under the wires: its tallest stays under
        the lowest clearance of any family with a corridor, less the margin."""
        lowest = min(f.min_clearance_m for f in FAMILIES.values() if f.corridor_half_width_m > 0)
        for k in CORRIDOR_KINDS:
            if k.group == "young" and k.stage == 0:
                assert k.top_m * k.kind.scale_max <= lowest - WIRE_CLEARANCE_MARGIN_M, k

    def test_nothing_outgrows_a_transmission_line(self):
        """Every prefab at its largest stays under the 5 m a transmission
        line allows, so the height rule drops nothing there; and the two
        "stage 1" prefabs that cannot are not in the tables."""
        limit = HV.min_clearance_m - WIRE_CLEARANCE_MARGIN_M
        assert limit == 5.0 and len(CORRIDOR_KINDS) > 25
        for k in CORRIDOR_KINDS:
            assert k.top_m * k.kind.scale_max <= limit, k
            assert k.kind.scale_min < k.kind.scale_max
        tall = [k for k in CORRIDOR_KINDS if k.top_m * k.kind.scale_max > limit - 0.1]
        assert len(tall) >= 4                                       # the caps do bind
        paths = {k.kind.path.rsplit("/", 1)[-1] for k in CORRIDOR_KINDS}
        assert "t_betula_pendula_1sw.et" in paths
        assert not paths & {"t_betula_pendula_1s.et", "t_picea_abies_1f.et"}

    def test_the_wires_hang_inside_the_wire_zone(self):
        for fam in FAMILIES.values():
            if fam.corridor_half_width_m <= 0:
                continue
            reach = max(abs(s[0]) for p in (fam.pole, fam.end_pole) if p for s in p.slots)
            assert reach + WIRE_SIDE_MARGIN_M <= CORRIDOR_ZONES[0].hi * fam.corridor_half_width_m + 1.0

    def test_species_table_is_the_kinds_then_the_stumps(self):
        assert CORRIDOR_SPECIES[:N_KINDS] == tuple(k.kind for k in CORRIDOR_KINDS)
        assert CORRIDOR_SPECIES[N_KINDS:] == CORRIDOR_STUMP_KINDS
        assert len({k.guid for k in CORRIDOR_SPECIES}) == len(CORRIDOR_SPECIES)

    def test_zones_tile_the_half_width(self):
        assert CORRIDOR_ZONES[0].lo == 0.0 and CORRIDOR_ZONES[-1].hi == 1.0
        for a, b in zip(CORRIDOR_ZONES, CORRIDOR_ZONES[1:]):
            assert a.hi == b.lo
        assert zone_of(np.array([0.0, 0.49, 0.5, 0.79, 0.8, 1.0])).tolist() == [0, 0, 1, 1, 2, 2]


# ---------------------------------------------------------------------------
# The placement
# ---------------------------------------------------------------------------

class TestPlacement:
    def test_only_inside_the_forest(self, long_run):
        planted, stats = long_run
        assert len(planted) > 600                                   # presence
        assert planted.x.min() >= 500.0 and planted.x.max() <= 2500.0
        assert np.abs(planted.z - Z0).max() <= W_HV
        # The same line with forest everywhere plants the open stretches too.
        everywhere, _ = plant_corridors([_hv(LONG)], [(box(0, 0, 3000, 2000), CONIFEROUS)], [],
                                        None, salt="m")
        assert ((everywhere.x < 500.0) | (everywhere.x > 2500.0)).sum() > 150

    def test_no_forest_nothing(self):
        planted, stats = plant_corridors([_hv(LONG)], [], [], None, salt="m")
        assert len(planted) == 0 and stats["planted"] == 0

    def test_scrub_and_heath_are_not_dressed(self):
        from config.forests import KNOWN_FOREST_PREFABS

        others = [g for g in KNOWN_FOREST_PREFABS if g not in CORRIDOR_MIX]
        assert others
        planted, _ = plant_corridors([_hv(LONG)], [(WOOD, others[0])], [], None, salt="m")
        assert len(planted) == 0

    def test_densities_are_the_tables(self):
        total = {}
        for k in range(8):
            _, stats = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt=f"d{k}")
            for z, row in stats["zones"].items():
                for key, v in row.items():
                    total[z, key] = total.get((z, key), 0) + v
        length = 2000.0 * 8
        for zone in CORRIDOR_ZONES:
            ha = length * 2 * W_HV * (zone.hi - zone.lo) / 1e4
            assert total[zone.key, "forest_ha"] == pytest.approx(ha, rel=0.06)
            # About a tenth is lost to the spacing and the wires.
            assert 0.75 * zone.bushes_per_ha <= total[zone.key, "bush"] / ha <= 1.05 * zone.bushes_per_ha
            assert 0.75 * zone.young_per_ha <= total[zone.key, "young"] / ha <= 1.05 * zone.young_per_ha
            assert total[zone.key, "tuft"] / ha == pytest.approx(CORRIDOR_TUFTS_PER_HA, rel=0.3)
            assert total[zone.key, "stump"] / ha == pytest.approx(CORRIDOR_STUMPS_PER_HA, rel=0.5)

    def test_stage_zero_only_under_the_wires(self, long_run):
        planted, _ = long_run
        zone = zone_of(np.abs(planted.z - Z0) / W_HV)
        young = _group(planted) == "young"
        stage = _stage(planted)
        assert (young & (zone == 0)).sum() > 40                     # presence
        assert not (young & (zone == 0) & (stage != 0)).any()
        assert (young & (zone == 1) & (stage == 0)).sum() > 10
        assert (young & (zone == 1) & (stage == 1)).sum() > 10
        assert (young & (zone == 2)).sum() > 30
        assert not (young & (zone == 2) & (stage != 1)).any()
        assert stage[young].max() <= CORRIDOR_MAX_STAGE

    def test_the_stage_rule_bites(self, monkeypatch):
        """With the wire zone's stages opened, stage 1 does stand there."""
        monkeypatch.setattr(PC, "zone_stages", lambda zone, family: ((0, 0.5), (1, 0.5)))
        planted, _ = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="m")
        zone = zone_of(np.abs(planted.z - Z0) / W_HV)
        assert ((_group(planted) == "young") & (zone == 0) & (_stage(planted) == 1)).sum() > 5

    def test_nothing_tall_under_or_beside_the_wires(self, long_run):
        """The whole cut is low, its edge zone too: nothing over the wires'
        clearance less the margin (5 m on this line), and nothing dropped
        for it, since no prefab is scaled past that."""
        planted, stats = long_run
        top, d = _top(planted), np.abs(planted.z - Z0)
        limit = HV.min_clearance_m - WIRE_CLEARANCE_MARGIN_M
        edge = d > CORRIDOR_ZONES[-1].lo * W_HV
        assert edge.sum() > 200 and top[edge].max() > limit - 1.0   # presence: the edge has its tall ones
        assert top.max() <= limit
        assert clear_of_wires(top, HV.min_clearance_m).all()
        assert stats["dropped"]["wires"] == 0

    def test_the_wire_rule_bites(self):
        """A distribution line hangs lower (4 m is its limit): the bushes
        that fit a transmission line's cut and not this one are dropped."""
        line = _line_of("distribution", LONG)
        fam = FAMILIES["distribution"]
        limit = fam.min_clearance_m - WIRE_CLEARANCE_MARGIN_M
        planted, stats = plant_corridors([line], [(WOOD, CONIFEROUS)], [], None, salt="m")
        assert limit < HV.min_clearance_m - WIRE_CLEARANCE_MARGIN_M
        assert stats["dropped"]["wires"] >= 3
        assert _top(planted).max() <= limit and _top(planted).max() > limit - 1.0

    def test_nothing_at_a_poles_foot(self, long_run):
        xs = np.arange(540.0, 2500.0, 80.0)
        feet = _feet(xs)
        planted, stats = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], feet, None, salt="m")
        import shapely

        pts = shapely.points(planted.x, planted.z)
        union = shapely.union_all([f for _, _, f in feet])
        assert not shapely.intersects(union, pts).any()
        # Bushes and tufts do stand near a pole; no tree does.
        d = np.min(np.hypot(planted.x[:, None] - xs[None, :], planted.z[:, None] - Z0), axis=1)
        near = d < POLE_BUSH_ONLY_M
        groups = _group(planted)
        assert (near & (groups != "young")).sum() > 5
        assert not (near & (groups == "young")).any()
        assert stats["dropped"]["pole_foot"] > 10
        # Without the poles the same ground is planted, trees too.
        bare, _ = long_run
        bare_pts = shapely.points(bare.x, bare.z)
        assert shapely.intersects(union, bare_pts).sum() > 10
        d0 = np.min(np.hypot(bare.x[:, None] - xs[None, :], bare.z[:, None] - Z0), axis=1)
        assert ((d0 < POLE_BUSH_ONLY_M) & (_group(bare) == "young")).sum() > 3

    def test_keeps_off_other_clear_ground(self, long_run):
        import shapely

        road = box(1000.0, 0.0, 1012.0, 2000.0)             # a road across the corridor
        ground = Ground(clear=[road], clear_tree=shapely.STRtree([road]))
        planted, stats = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="m",
                                         ground=ground)
        assert not ((planted.x > 1000.0) & (planted.x < 1012.0)).any()
        assert stats["dropped"]["ground"] > 0
        bare, _ = long_run
        assert ((bare.x > 1000.0) & (bare.x < 1012.0)).sum() > 2

    def test_spacing(self, long_run):
        from scipy.spatial import cKDTree

        planted, _ = long_run
        d = cKDTree(np.column_stack([planted.x, planted.z])).query(
            np.column_stack([planted.x, planted.z]), k=2)[0][:, 1]
        assert d.min() >= TREE_MIN_SPACING_M

    def test_clumps_and_glades(self, long_run):
        """Patchy: far more empty 10 m cells than an even spread leaves."""
        planted, _ = long_run
        main = np.isin(_group(planted), ("bush", "young"))
        cells = np.zeros((200, 2), dtype=int)
        col = ((planted.x[main] - 500.0) // 10).astype(int).clip(0, 199)
        row = (planted.z[main] > Z0).astype(int)
        np.add.at(cells, (col, row), 1)
        mean = cells.mean()
        assert (cells == 0).mean() > np.exp(-mean) + 0.08

    def test_species_follow_the_forest(self):
        by = {}
        for gen in (CONIFEROUS, DECIDUOUS):
            planted, _ = plant_corridors([_hv(LONG)], [(WOOD, gen)], [], None, salt="m")
            paths = [CORRIDOR_SPECIES[k].path for k in planted.kind]
            by[gen] = {name: sum(name in p for p in paths)
                       for name in ("pinus_sylvestris_0", "pinus_sylvestris_1", "betula_pendula",
                                    "betula_nana")}
        assert by[CONIFEROUS]["pinus_sylvestris_0"] > 20 and by[DECIDUOUS]["pinus_sylvestris_0"] == 0
        assert by[CONIFEROUS]["pinus_sylvestris_1"] > 20 and by[DECIDUOUS]["pinus_sylvestris_1"] == 0
        assert by[DECIDUOUS]["betula_pendula"] > 2 * by[CONIFEROUS]["betula_pendula"] > 0
        assert by[CONIFEROUS]["betula_nana"] > 0 and by[DECIDUOUS]["betula_nana"] == 0

    def test_two_forest_types_along_one_line(self):
        west, east = box(500, 0, 1500, 2000), box(1500, 0, 2500, 2000)
        planted, _ = plant_corridors([_hv(LONG)], [(west, CONIFEROUS), (east, DECIDUOUS)], [],
                                     None, salt="m")
        pine = np.array(["pinus_sylvestris_0" in CORRIDOR_SPECIES[k].path
                         or "pinus_sylvestris_1" in CORRIDOR_SPECIES[k].path for k in planted.kind])
        assert pine[planted.x < 1500].sum() > 20
        assert pine[planted.x > 1500].sum() == 0

    def test_seeded_per_line(self):
        a, _ = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="m")
        b, _ = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="m")
        assert np.array_equal(a.x, b.x) and np.array_equal(a.kind, b.kind)
        other, _ = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="other map")
        assert len(other) != len(a) or not np.array_equal(a.x, other.x)
        # A second line far away leaves the first line's plants as they were.
        far = _hv([(0.0, 1800.0), (3000.0, 1800.0)])
        both, _ = plant_corridors([_hv(LONG), far], [(WOOD, CONIFEROUS)], [], None, salt="m")
        mine = np.abs(both.z - Z0) <= W_HV
        assert mine.sum() == len(a) and (~mine).sum() > 300
        assert np.array_equal(np.sort(both.x[mine]), np.sort(a.x))

    def test_overlapping_corridors_are_planted_once_and_zoned_by_the_nearer_line(self):
        """Two parallel lines 14 m apart: each one's edge zone would reach
        under the other's wires."""
        a = _hv(LONG)
        b = _hv([(0.0, Z0 + 14.0), (3000.0, Z0 + 14.0)])
        planted, stats = plant_corridors([a, b], [(WOOD, CONIFEROUS)], [], None, salt="m")
        share = np.minimum(np.abs(planted.z - Z0), np.abs(planted.z - Z0 - 14.0)) / W_HV
        young = _group(planted) == "young"
        assert (young & (share < 0.5)).sum() > 60
        assert not (young & (share < 0.5) & (_stage(planted) != 0)).any()
        # 38 m wide in all, not 48: the overlap is planted once.
        assert stats["forest_ha"] == pytest.approx(2000.0 * 38.0 / 1e4, rel=0.06)
        alone, alone_stats = plant_corridors([a], [(WOOD, CONIFEROUS)], [], None, salt="m")
        assert len(planted) / stats["forest_ha"] == pytest.approx(
            len(alone) / alone_stats["forest_ha"], rel=0.25)

    def test_a_bend_is_covered_once(self):
        bent = _hv([(0.0, 400.0), (1500.0, 1000.0), (3000.0, 400.0)])
        _, stats = plant_corridors([bent], [(box(0, 0, 3000, 2000), CONIFEROUS)], [], None, salt="m")
        assert stats["forest_ha"] == pytest.approx(bent.line.buffer(W_HV).area / 1e4, rel=0.06)

    def test_distribution_lines_get_bushes_and_stage_zero_only(self):
        line = _line_of("distribution", LONG)
        planted, stats = plant_corridors([line], [(WOOD, CONIFEROUS)], [], None, salt="m")
        groups, stage = _group(planted), _stage(planted)
        assert (groups == "young").sum() > 20 and (groups == "bush").sum() > 30
        assert not ((groups == "young") & (stage != 0)).any()
        assert np.abs(planted.z - Z0).max() <= line.half_m
        fam = FAMILIES["distribution"]
        assert clear_of_wires(_top(planted), fam.min_clearance_m).all()
        # The same ground under an HV line does get stage 1.
        hv, _ = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], None, salt="m")
        assert ((_group(hv) == "young") & (_stage(hv) == 1)).sum() > 20

    def test_objects_stand_on_the_ground(self):
        from services.forest_planter import TerrainHeights

        rows, cols = np.mgrid[0:1025, 0:1537].astype(np.float64)
        heights = TerrainHeights((cols * 2.0 * 0.01 + 30.0).astype(np.float32), 2.0)
        planted, _ = plant_corridors([_hv(LONG)], [(WOOD, CONIFEROUS)], [], heights, salt="m")
        assert len(planted) > 600
        assert np.allclose(planted.y, planted.x * 0.01 + 30.0, atol=0.05)


# ---------------------------------------------------------------------------
# Through the project generator
# ---------------------------------------------------------------------------

class _Transformer(T._Transformer):
    """test_forest_planter's transformer, and the two calls the power lines
    make: lon/lat x 1000 = terrain metres."""

    def wgs84_to_local_arrays(self, lon, lat):
        return np.asarray(lon, dtype=float) * 1000.0, np.asarray(lat, dtype=float) * 1000.0


def _power(points, **tags):
    props = {"power": "line", "voltage": "132000", "cables": "3",
             "supports": [True] * len(points)}
    props.update(tags)
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "LineString",
                         "coordinates": [[x / 1000.0, z / 1000.0] for x, z in points]}}


# The line runs along z 1000 from x 500 to 1500: through test_forest_planter's
# forest (x 800..1200) and out of it on both sides. West of the forest lies
# a mapped meadow (stones lie on it), east of it nothing.
LINE_X = (500.0, 1500.0)
F0, F1 = 800.0, 1200.0
MEADOW = T._ring(0.5, 0.8, 0.8, 1.2)
_SECTION = "// Power-line corridors through forest (#636)"
_TOP_TREE = re.compile(
    r'^Tree : "(\{[0-9A-F]{16}\}[^"]+)" \{\n coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)\n', re.M)


def _generate(tmp_path, name="p", dressing=True, forest_type="needleleaved", stones=True,
              map_name="Corridor"):
    from services.enfusion_project_generator import EnfusionProjectGenerator

    towers = [(x, Z0) for x in np.arange(LINE_X[0], LINE_X[1] + 1.0, 100.0)]
    gen = EnfusionProjectGenerator(
        map_name=map_name,
        metadata=T._metadata(),
        road_data={"roads": []},
        transformer=_Transformer(),
        elevation_array=T._plane(2049, 2049),
        forest_features=T._collection(T._poly(T.FOREST, leaf_type=forest_type)),
        water_features=T._collection(),
        building_data={"buildings": []},
        land_use_features=T._collection(T._poly(MEADOW, type="meadow")),
        power_features=T._collection(_power(towers)),
        power_lines=True,
    )
    gen.plant_gardens = False
    gen.plant_shrub_lines = False
    gen.dress_power_corridors = dressing
    if not stones:
        gen.place_stones = False
    out = tmp_path / name
    gen.generate_all(out)
    layers = {p.stem: p.read_text(encoding="utf-8") for p in out.rglob("*.layer")}
    return gen, layers


def _section(veg: str):
    """``(reference, x, y, z)`` of every tree of the #636 section."""
    if _SECTION not in veg:
        return []
    body = []
    for line in veg.split(_SECTION, 1)[1].split("\n")[1:]:
        if line.startswith("//"):
            if body:
                break
            continue
        body.append(line)
    return [(ref, float(x), float(y), float(z)) for ref, x, y, z in _TOP_TREE.findall("\n".join(body))]


_STONE = re.compile(r"^\s*coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)$", re.M)


def _stones(layers) -> np.ndarray:
    found = _STONE.findall(layers.get("stones", ""))
    return np.array([[float(x), float(z)] for x, _, z in found]).reshape(-1, 2)


@pytest.fixture(scope="module", autouse=True)
def _uniform_forests():
    """These tests count the corridor's plants against the forest's own
    trees, with controls sized for the generator's raw density and one run
    compared with another tree for tree: the forest stands
    (tests/test_forest_stands.py) are off here."""
    import services.forest_stand_planting as stand_planting

    before = stand_planting.FOREST_STANDS
    stand_planting.FOREST_STANDS = False
    yield
    stand_planting.FOREST_STANDS = before


@pytest.fixture(scope="module")
def dressed(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("dressed"))


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    return _generate(tmp_path_factory.mktemp("bare"), dressing=False)


class TestLayer:
    def test_the_corridor_is_dressed_in_its_own_block(self, dressed):
        gen, layers = dressed
        rows = _section(layers["vegetation"])
        refs = {k.reference for k in CORRIDOR_SPECIES}
        assert len(rows) > 100
        assert all(ref in refs for ref, *_ in rows)
        # RELATIVE_Y single trees: written at 0, as the #480 shrubs.
        assert all(y == 0.0 for _, _, y, _ in rows)
        assert gen.power_corridor_stats["written"] == len(rows)
        assert gen.power_corridor_stats["planted"] >= len(rows)

    def test_only_where_the_line_crosses_the_forest(self, dressed):
        _, layers = dressed
        xz = np.array([(x, z) for _, x, _, z in _section(layers["vegetation"])])
        assert (xz[:, 0] >= F0).all() and (xz[:, 0] <= F1).all()
        assert (np.abs(xz[:, 1] - Z0) <= W_HV).all()
        # The line itself runs 300 m further each way, over open ground.
        poles = dressed[0].power_result["poles"]
        assert min(p["coords"][0] for p in poles) <= 510 and max(p["coords"][0] for p in poles) >= 1490

    def test_nothing_at_a_pole_foot_and_no_tree_near_one(self, dressed):
        gen, layers = dressed
        rows = _section(layers["vegetation"])
        in_forest = [p for p in gen.power_result["poles"] if F0 < p["coords"][0] < F1]
        assert len(in_forest) >= 3
        young = {k.kind.reference for k in CORRIDOR_KINDS if k.group == "young"}
        close = 0
        for pole in in_forest:
            x, _, z = pole["coords"]
            foot = _footprint(pole["prefab"], x, z, pole["yaw"], POLE_FOOT_CLEAR_M)
            for ref, px, _, pz in rows:
                assert not foot.contains(Point(px, pz))
                d = np.hypot(px - x, pz - z)
                close += d < 15.0
                assert not (d < POLE_BUSH_ONLY_M and ref in young)
        assert close > 10

    def test_no_stage_above_the_zones_limit(self, dressed):
        _, layers = dressed
        by_ref = {k.kind.reference: k for k in CORRIDOR_KINDS}
        seen = {0: set(), 1: set(), 2: set()}
        for ref, x, _, z in _section(layers["vegetation"]):
            kind = by_ref.get(ref)
            if kind is None or kind.group != "young":
                continue
            zone = int(zone_of(np.array([abs(z - Z0) / W_HV]))[0])
            seen[zone].add(kind.stage)
        assert seen[0] == {0}
        assert seen[1] == {0, 1}
        assert seen[2] == {1}

    def test_the_forests_own_trees_still_keep_off_the_corridor(self, dressed):
        _, layers = dressed
        trees = T._all_trees(layers["vegetation"])
        assert len(trees) > 5000
        assert not ((np.abs(trees[:, 2] - Z0) < W_HV - 0.5)
                    & (trees[:, 0] > F0) & (trees[:, 0] < F1)).any()
        # ... and the corridor's plants keep TREE_MIN_SPACING_M off them.
        from scipy.spatial import cKDTree

        xz = np.array([(x, z) for _, x, _, z in _section(layers["vegetation"])])
        assert cKDTree(trees[:, [0, 2]]).query(xz)[0].min() >= TREE_MIN_SPACING_M

    def test_counted_with_the_trees(self, dressed, bare):
        gen, layers = dressed
        plain, plain_layers = bare
        written = gen.power_corridor_stats["written"]
        assert _SECTION not in plain_layers["vegetation"]
        assert plain.power_corridor_stats == {}
        assert gen.tree_count == plain.tree_count + written
        assert gen.tree_count <= TREE_MAX_OBJECTS
        assert layers["vegetation"].count('Tree : "') == plain_layers["vegetation"].count('Tree : "') + written
        assert gen.tree_summary()["power_corridors"]["written"] == written

    def test_off_switch(self, tmp_path, monkeypatch, dressed):
        import services.power_corridor_planting as PCP

        monkeypatch.setattr(PCP, "POWER_CORRIDOR_DRESSING_ENABLED", False)
        gen, layers = _generate(tmp_path)
        assert _SECTION not in layers["vegetation"]
        assert _SECTION in dressed[1]["vegetation"]

    def test_a_birch_forest_gets_birch_not_pine(self, tmp_path):
        _, layers = _generate(tmp_path, forest_type="broadleaved", stones=False)
        refs = [ref for ref, *_ in _section(layers["vegetation"])]
        assert len(refs) > 100
        assert sum("betula_pendula" in r for r in refs) > 20
        assert not any("pinus_sylvestris_0" in r or "pinus_sylvestris_1" in r for r in refs)


class TestStones:
    def test_stones_come_back_in_the_forest_part_only(self, dressed, bare):
        gen, layers = dressed
        _, plain_layers = bare
        stones, plain = _stones(layers), _stones(plain_layers)

        def strip(s, x0, x1):
            return s[(np.abs(s[:, 1] - Z0) < W_HV - 1.0) & (s[:, 0] > x0) & (s[:, 0] < x1)]

        # Stones lie on the meadow and in the forest (presence) ...
        assert ((plain[:, 0] > 500) & (plain[:, 0] < F0)).sum() > 20
        assert ((plain[:, 0] > F0) & (plain[:, 0] < F1)).sum() > 100
        # ... before, none in the cut anywhere; now in its forest part only.
        assert len(strip(plain, 500.0, 1500.0)) == 0
        assert len(strip(stones, F0 + 2, F1 - 2)) >= 5
        assert len(strip(stones, 500.0, F0 - 2)) == 0

    def test_open_ground_is_unchanged(self, dressed, bare):
        stones, plain = _stones(dressed[1]), _stones(bare[1])

        def outside(s):
            s = s[(s[:, 0] < F0 - 2) | (s[:, 0] > F1 + 2)]
            return s[np.lexsort((s[:, 1], s[:, 0]))]

        assert len(outside(plain)) > 20
        assert np.array_equal(outside(stones), outside(plain))

    @staticmethod
    def _at_a_foot(gen, layers) -> int:
        """Stones inside a pole's kept-clear foot, the poles in the forest."""
        stones = _stones(layers)
        hits = 0
        for pole in gen.power_result["poles"]:
            x, _, z = pole["coords"]
            if not F0 < x < F1:
                continue
            foot = _footprint(pole["prefab"], x, z, pole["yaw"], POLE_FOOT_CLEAR_M)
            hits += sum(foot.contains(Point(sx, sz)) for sx, sz in stones
                        if abs(sx - x) < 10 and abs(sz - z) < 10)
        return hits

    def test_no_stone_at_a_pole_foot(self, tmp_path, monkeypatch, dressed):
        """A stone at a pole's foot is rare (three poles in 1 ha of forest
        corridor): find a map where one lands there with the feet left out,
        then the same map with the rule has none."""
        import services.power_corridor_planting as PCP

        assert self._at_a_foot(*dressed) == 0
        with monkeypatch.context() as m:
            m.setattr(PCP.PowerCorridorPlanting, "_corridor_pole_feet", lambda self: [])
            found = None
            for k in range(16):
                if self._at_a_foot(*_generate(tmp_path, name=f"f{k}", map_name=f"Feet{k}")):
                    found = k
                    break
        assert found is not None
        assert self._at_a_foot(*_generate(tmp_path, name="guarded", map_name=f"Feet{found}")) == 0


# ---------------------------------------------------------------------------
# The mapped corridors and the corridor's floor (surface masks)
# ---------------------------------------------------------------------------

class TestMappedCorridors:
    def test_one_per_way_with_the_familys_width(self):
        from services.power_lines import mapped_corridors, plan_power

        tr = _Transformer()
        hv = _power([(200.0, 500.0), (900.0, 500.0)])
        ehv = _power([(200.0, 800.0), (900.0, 800.0)], voltage="400000", cables="6")
        dist = _power([(200.0, 1100.0), (900.0, 1100.0)], power="minor_line", voltage="20000")
        lv = _power([(200.0, 1400.0), (900.0, 1400.0)], power="minor_line", voltage="400")
        got = mapped_corridors(T._collection(hv, ehv, dist, lv), tr, (2048.0, 2048.0))
        assert sorted((half, key) for _, half, key in got) == [
            (6.0, "distribution"), (12.0, "hv"), (20.0, "ehv")]
        # The planner's own corridors run along the same lines.
        from services.forest_planter import TerrainHeights

        flat = TerrainHeights(np.full((1025, 1025), 40.0, dtype=np.float32), 2.0)
        planned = plan_power(T._collection(hv, ehv, dist, lv), tr, flat, (2048.0, 2048.0))
        assert len(planned["corridor_lines"]) == 3
        for line, half, key in planned["corridor_lines"]:
            twin = next(LineString(c) for c, h, k in got if k == key)
            assert half == FAMILIES[key].corridor_half_width_m
            assert line.hausdorff_distance(twin) < 1.0
            assert any(g is line for g, _ in planned["corridors"])

    def test_projected_polygons_for_the_masks(self):
        from services.map_generator import power_corridor_polygons_projected

        tr = _Transformer()
        tr.terrain_size_m = (2048.0, 2048.0)
        fc = power_corridor_polygons_projected(
            T._collection(_power([(200.0, 500.0), (900.0, 500.0)])), tr, (1000.0, 5000.0))
        (feature,) = fc["features"]
        from shapely.geometry import shape

        poly = shape(feature["geometry"])
        assert feature["properties"]["family"] == "hv"
        assert poly.bounds == pytest.approx((1188.0, 5488.0, 1912.0, 5512.0))
        assert power_corridor_polygons_projected(None, tr, (0.0, 0.0)) is None
        assert power_corridor_polygons_projected(T._collection(), tr, (0.0, 0.0)) is None


BOUNDS = (15.0, 58.0, 15.01, 58.005)
MW, MH = 320, 160
CELL = 2.0
# A pine forest (cols 60..200), a birch forest (cols 200..260), open ground
# either side. The corridor runs west-east across all of it, 12 px (24 m)
# wide round row 80.
PINE = (60, 200)
BIRCH = (200, 260)
CORRIDOR_ROWS = (74, 86)


def _lng(col):
    return BOUNDS[0] + col / MW * (BOUNDS[2] - BOUNDS[0])


def _lat(row):
    return BOUNDS[3] - row / MH * (BOUNDS[3] - BOUNDS[1])


def _rect(c0, r0, c1, r1, props):
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _masks(tmp_path, corridor=True, extra=None, grass_variety=False):
    from services.surface_mask_generator import generate_surface_masks

    fc = T._collection
    data = {
        "roads": fc(), "water": fc(), "land_use": fc(), "buildings": fc(),
        "forests": fc(
            _rect(PINE[0], 20, PINE[1], 140, {"type": "forest", "leaf_type": "needleleaved"}),
            _rect(BIRCH[0], 20, BIRCH[1], 140, {"type": "forest", "leaf_type": "broadleaved"}),
        ),
    }
    if corridor:
        data["power_corridors"] = fc(
            _rect(10, CORRIDOR_ROWS[0], 310, CORRIDOR_ROWS[1], {"surface": "power_corridor"}))
    data.update(extra or {})
    tmp_path.mkdir(parents=True, exist_ok=True)
    result = generate_surface_masks(
        elevation=np.full((MH + 1, MW + 1), 50.0, dtype=np.float32), osm_data=data,
        bounds=BOUNDS, cell_size_m=CELL, output_dir=tmp_path, country_code="SE",
        heightmap_dimensions=(MW, MH), grass_variety=grass_variety,
    )
    masks = {
        name: np.asarray(Image.open(tmp_path / f"surface_{name}.png"), dtype=np.int32)
        if (tmp_path / f"surface_{name}.png").exists() else np.zeros((MH, MW), dtype=np.int32)
        for name in SURFACE_MATERIAL_MAP
    }
    return result, masks


@pytest.fixture(scope="module")
def painted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("floor")
    return _masks(tmp / "with"), _masks(tmp / "without", corridor=False)


class TestFloor:
    ROWS = slice(CORRIDOR_ROWS[0] + 3, CORRIDOR_ROWS[1] - 3)      # the corridor's core

    def test_the_corridor_through_forest_is_grass_and_heather(self, painted):
        (result, masks), (_, plain) = painted
        core = (self.ROWS, slice(PINE[0] + 15, PINE[1] - 15))
        assert plain["pine_floor"][core].min() >= 250               # it was forest floor
        assert masks["pine_floor"][core].max() <= 5
        assert (masks["meadow"][core] + masks["heath"][core]).min() >= 250
        stats = result["power_corridor"]
        assert stats["corridor_m2"] == pytest.approx(200 * 12 * 4.0, rel=0.02)
        assert stats["meadow_m2"] > 0 and stats["heath_m2"] > 0
        assert stats["kept_forest_floor_m2"] == pytest.approx(0.0, abs=1.0)

    def test_heather_only_in_the_coniferous_part_and_about_its_share(self, painted):
        (result, masks), (_, plain) = painted
        pine = (self.ROWS, slice(PINE[0] + 15, PINE[1] - 15))
        birch = (self.ROWS, slice(BIRCH[0] + 15, BIRCH[1] - 15))
        assert plain["forest_floor"][birch].min() >= 250
        assert masks["forest_floor"][birch].max() <= 5
        assert masks["meadow"][birch].min() >= 250
        assert masks["heath"][birch].max() == 0
        share = (masks["heath"][pine] > 127).mean()
        assert share == pytest.approx(CORRIDOR_HEATH_SHARE, abs=0.2) and 0 < share < 1
        # No heath anywhere without the corridor: it is the corridor's.
        assert plain["heath"].max() == 0

    def test_open_ground_and_the_rest_of_the_forest_are_unchanged(self, painted):
        (_, masks), (_, plain) = painted
        changed = np.zeros((MH, MW), dtype=bool)
        for name in SURFACE_MATERIAL_MAP:
            changed |= masks[name] != plain[name]
        assert changed.sum() > 1500                                  # presence
        rows, cols = np.nonzero(changed)
        assert rows.min() >= CORRIDOR_ROWS[0] and rows.max() < CORRIDOR_ROWS[1]
        assert cols.min() >= PINE[0] and cols.max() < BIRCH[1]
        # The corridor polygon runs 50 cells further out on both sides.
        assert not changed[:, :PINE[0]].any() and not changed[:, BIRCH[1]:].any()

    def test_the_grass_patches_on_open_ground_do_not_move(self, tmp_path):
        """The tall-grass patches (#449) are cut as a share of the whole map's
        open grass: a corridor that repainted the grass inside a forest
        outline shifted every patch on the map a little. Only the forest
        floor's share of a cell is repainted, so the grass is as it was."""
        _, masks = _masks(tmp_path / "with", grass_variety=True)
        _, plain = _masks(tmp_path / "without", corridor=False, grass_variety=True)
        open_cols = np.r_[0:PINE[0] - 4, BIRCH[1] + 4:MW]
        assert (plain["meadow"][:, open_cols] > 127).sum() > 300       # patches are there
        assert (plain["grass"][:, open_cols] > 127).sum() > 300
        changed = np.zeros((MH, MW), dtype=bool)
        for name in SURFACE_MATERIAL_MAP:
            changed |= masks[name] != plain[name]
        assert changed.sum() > 1500                                    # presence
        assert not changed[:, open_cols].any()
        rows, _ = np.nonzero(changed)
        assert rows.min() >= CORRIDOR_ROWS[0] - 2 and rows.max() < CORRIDOR_ROWS[1] + 2

    def test_other_ground_inside_a_forest_outline_stays(self, tmp_path):
        """A mapped meadow, a yard or a verge that lies inside a forest outline
        is not forest floor: only the forest floor's share of a cell is
        repainted."""
        glade = _rect(100, 60, 130, 100, {"type": "meadow"})
        extra = {"land_use": T._collection(glade)}
        _, masks = _masks(tmp_path / "with", extra=extra)
        _, plain = _masks(tmp_path / "without", corridor=False, extra=extra)
        core = (self.ROWS, slice(105, 125))
        assert plain["pine_floor"][core].max() <= 5                    # presence: not forest floor
        assert plain["fell"][core].min() >= 250
        for name in SURFACE_MATERIAL_MAP:
            assert (masks[name][core] == plain[name][core]).all(), name
        beside = (self.ROWS, slice(140, 180))
        assert masks["pine_floor"][beside].max() <= 5                  # the forest beside it is painted

    def test_a_full_block_keeps_its_forest_floor(self, tmp_path, monkeypatch):
        """Where a block has no room for another surface the corridor is not
        painted there (MAX_SURFACES_PER_BLOCK)."""
        import services.surface_mask_generator as SMG

        # Room for grass and the forest floor only.
        monkeypatch.setattr(SMG, "MAX_SURFACES_PER_BLOCK", 2)
        result, masks = _masks(tmp_path / "full")
        core = (self.ROWS, slice(PINE[0] + 40, PINE[1] - 40))
        assert masks["pine_floor"][core].min() >= 250
        assert masks["meadow"][core].max() == 0 and masks["heath"][core].max() == 0
        assert result["power_corridor"]["kept_forest_floor_m2"] > 1000.0

    def test_within_the_block_limit(self, painted):
        (result, _), _ = painted
        from config.enfusion import MAX_SURFACES_PER_BLOCK

        saturation = result.get("block_saturation") or {}
        assert saturation.get("max_surfaces_in_block", 0) <= MAX_SURFACES_PER_BLOCK

    def test_a_road_keeps_its_own_ground_through_the_corridor(self, tmp_path):
        road = {"type": "Feature", "properties": {"highway": "unclassified", "surface": "gravel",
                                                  "osm_id": 7},
                "geometry": {"type": "LineString",
                             "coordinates": [[_lng(130), _lat(30)], [_lng(130), _lat(130)]]}}
        _, masks = _masks(tmp_path / "road", extra={"roads": T._collection(road)})
        assert masks["gravel"][80, 130] >= 200
        assert masks["meadow"][80, 130] + masks["heath"][80, 130] <= 55

    def test_off_switch(self, tmp_path, monkeypatch, painted):
        import services.surface_mask_generator as SMG

        monkeypatch.setattr(SMG, "CORRIDOR_SURFACE_ENABLED", False)
        result, masks = _masks(tmp_path / "off")
        (_, _), (_, plain) = painted
        for name in SURFACE_MATERIAL_MAP:
            assert np.array_equal(masks[name], plain[name]), name
        assert result["power_corridor"]["corridor_m2"] == 0.0
