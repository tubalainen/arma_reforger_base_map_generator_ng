"""
Forests are planted by the generator (#308).

Properties, not coordinates: the image runs other numpy and shapely builds
than the host, so nothing here pins where a single tree stands. Every "no
tree in X" guard has a control beside it that shows trees WOULD stand in X
without the rule, so the guard cannot pass on an empty patch of forest.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.forest_trees import (  # noqa: E402
    FOREST_RECIPES,
    TREE_BUILDING_CLEARANCE_M,
    TREE_MAX_TILT_DEG,
    TREE_MIN_SPACING_M,
    TREE_NOT_PLANTED_REASONS,
    TREE_ROAD_CLEARANCE_M,
    TREE_TERRAIN_INSET_M,
    TREE_WATER_CLEARANCE_M,
    ForestRecipe,
    TreeKind,
)
from config.forests import KNOWN_FOREST_PREFABS  # noqa: E402
from services.forest_planter import (  # noqa: E402
    GroundMask,
    TerrainHeights,
    forest_seed,
    plant_forest,
    plantable_area,
    render_trees,
)

CELL = 2.0


# ---------------------------------------------------------------------------
# The planter on its own
# ---------------------------------------------------------------------------

def _plane(rows: int, cols: int, base=50.0, east=0.02, north=-0.01) -> np.ndarray:
    """A sloping plane as a vertex grid, row 0 at the north edge."""
    x = np.arange(cols) * CELL
    z = (rows - 1 - np.arange(rows)) * CELL
    return base + east * x[None, :] + north * z[:, None]


def _plane_at(x, z, base=50.0, east=0.02, north=-0.01):
    return base + east * np.asarray(x) + north * np.asarray(z)


_RECIPE = ForestRecipe(
    objects_per_ha=400.0,
    species=(
        TreeKind("AAAAAAAAAAAAAAAA", "a/spruce.et", 3.0, 0.8, 1.2),
        TreeKind("BBBBBBBBBBBBBBBB", "a/birch.et", 1.0, 0.6, 0.9),
    ),
)


def _square(x0, z0, size):
    from shapely.geometry import box
    return box(x0, z0, x0 + size, z0 + size)


class TestTerrainHeights:
    def test_a_cell_is_split_on_the_north_west_to_south_east_diagonal(self):
        # One cell, only its north-east corner raised. Enfusion's split
        # leaves the diagonal from NW to SE at the low height; the other
        # diagonal, or a bilinear patch, would lift the cell's centre.
        grid = np.array([[0.0, 10.0],     # north row: NW, NE
                         [0.0, 0.0]])     # south row: SW, SE
        h = TerrainHeights(grid, CELL)
        assert h.at(1.0, 1.0) == pytest.approx(0.0)          # centre, on the diagonal
        assert h.at(0.5, 0.5) == pytest.approx(0.0)          # SW triangle is flat
        assert h.at(1.5, 1.5) == pytest.approx(5.0)          # halfway up the NE triangle
        assert h.at(2.0, 2.0) == pytest.approx(10.0)         # the NE vertex itself

    def test_row_zero_is_north_and_columns_run_east(self):
        grid = np.array([[1.0, 2.0, 3.0],
                         [4.0, 5.0, 6.0]])
        h = TerrainHeights(grid, CELL)
        assert h.at(0.0, 0.0) == pytest.approx(4.0)          # south-west
        assert h.at(4.0, 0.0) == pytest.approx(6.0)          # south-east
        assert h.at(0.0, 2.0) == pytest.approx(1.0)          # north-west
        assert h.at(4.0, 2.0) == pytest.approx(3.0)          # north-east
        assert (h.width_m, h.depth_m) == (4.0, 2.0)

    def test_a_plane_is_reproduced_everywhere(self):
        h = TerrainHeights(_plane(40, 70), CELL)
        rng = np.random.default_rng(1)
        x = rng.uniform(0, h.width_m, 500)
        z = rng.uniform(0, h.depth_m, 500)
        assert np.allclose(h.at(x, z), _plane_at(x, z), atol=1e-9)

    def test_outside_the_terrain_there_is_no_height(self):
        h = TerrainHeights(_plane(10, 10), CELL)
        out = h.at(np.array([-0.1, 5.0, 18.1, 5.0]), np.array([5.0, -0.1, 5.0, 18.1]))
        assert np.isnan(out).all()
        assert np.isfinite(h.at(18.0, 18.0))                 # the far corner is inside

    def test_a_grid_that_is_not_a_grid_is_refused(self):
        with pytest.raises(ValueError):
            TerrainHeights(np.zeros(5), CELL)
        with pytest.raises(ValueError):
            TerrainHeights(np.zeros((3, 3)), 0.0)


class TestGroundMask:
    def test_a_flagged_vertex_takes_the_four_cells_around_it_and_no_more(self):
        grid = np.zeros((9, 9), dtype=bool)
        grid[4, 4] = True                       # the vertex at x = 8, z = 8
        mask = GroundMask(grid, CELL)
        for x, z in ((7.0, 7.0), (9.0, 7.0), (7.0, 9.0), (9.0, 9.0)):
            assert mask.touches(x, z), (x, z)
        for x, z in ((5.0, 7.0), (11.0, 7.0), (7.0, 5.0), (7.0, 11.0), (11.0, 11.0)):
            assert not mask.touches(x, z), (x, z)

    def test_row_zero_is_north_and_columns_run_east(self):
        grid = np.zeros((5, 9), dtype=bool)
        grid[0, 0] = True                       # the north-west vertex
        mask = GroundMask(grid, CELL)
        assert (mask.width_m, mask.depth_m) == (16.0, 8.0)
        assert mask.touches(1.0, 7.0)           # north-west cell
        assert not mask.touches(1.0, 1.0)       # south-west
        assert not mask.touches(15.0, 7.0)      # north-east
        grid = np.zeros((5, 9), dtype=bool)
        grid[4, 8] = True                       # the south-east vertex
        assert GroundMask(grid, CELL).touches(15.0, 1.0)

    def test_it_reads_like_the_heights_do(self):
        # The same grid as heights and as flags: wherever the ground is
        # raised, the mask says so. One layout, not two.
        rng = np.random.default_rng(5)
        flags = rng.random((30, 50)) < 0.05
        heights = TerrainHeights(flags.astype(float), CELL)
        mask = GroundMask(flags, CELL)
        x = rng.uniform(0, heights.width_m, 4000)
        z = rng.uniform(0, heights.depth_m, 4000)
        raised = heights.at(x, z) > 0
        assert raised.sum() > 100
        assert mask.touches(x, z)[raised].all()

    def test_outside_the_terrain_nothing_is_touched(self):
        mask = GroundMask(np.ones((5, 5), dtype=bool), CELL)
        assert mask.touches(4.0, 4.0)
        out = mask.touches(np.array([-0.1, 4.0, 8.1, 4.0]), np.array([4.0, -0.1, 4.0, 8.1]))
        assert not out.any()

    def test_a_grid_that_is_not_a_grid_is_refused(self):
        with pytest.raises(ValueError):
            GroundMask(np.zeros(5, dtype=bool), CELL)
        with pytest.raises(ValueError):
            GroundMask(np.zeros((3, 3), dtype=bool), 0.0)


class TestPlantForest:
    HEIGHTS = TerrainHeights(_plane(200, 200), CELL)

    def _forest(self, seed=7, factor=1.0, area=None):
        return plant_forest(
            area if area is not None else _square(50, 50, 200),
            _RECIPE, self.HEIGHTS, seed, factor,
        )

    def test_it_plants_about_the_recipe_density(self):
        forest = self._forest()
        wanted = 400.0 * 4.0                                 # 4 ha
        assert 0.85 * wanted <= len(forest) <= wanted

    def test_every_tree_is_inside_and_on_the_ground(self):
        import shapely
        area = _square(50, 50, 200)
        forest = self._forest(area=area)
        assert len(forest) > 1000
        assert shapely.contains_xy(area, forest.x, forest.z).all()
        assert np.allclose(forest.y, _plane_at(forest.x, forest.z), atol=1e-9)

    def test_no_two_trees_stand_closer_than_the_spacing(self):
        from scipy.spatial import cKDTree
        forest = self._forest()
        nearest = cKDTree(np.column_stack([forest.x, forest.z])).query(
            np.column_stack([forest.x, forest.z]), k=2,
        )[0][:, 1]
        assert nearest.min() >= TREE_MIN_SPACING_M
        # Control: uniform points at this density do come closer, so the
        # rule is doing something.
        rng = np.random.default_rng(3)
        raw = rng.uniform(0, 200, (len(forest), 2))
        assert cKDTree(raw).query(raw, k=2)[0][:, 1].min() < TREE_MIN_SPACING_M

    def test_the_same_seed_gives_the_same_forest(self):
        a, b = self._forest(seed=11), self._forest(seed=11)
        for field in ("kind", "x", "y", "z", "pitch", "yaw", "roll", "scale"):
            assert np.array_equal(getattr(a, field), getattr(b, field)), field
        c = self._forest(seed=12)
        assert len(c) != len(a) or not np.array_equal(a.x, c.x)

    def test_the_seed_comes_from_the_names_alone(self):
        assert forest_seed("Forest_Pine_NE_001", "MapA") == forest_seed("Forest_Pine_NE_001", "MapA")
        assert forest_seed("Forest_Pine_NE_001", "MapA") != forest_seed("Forest_Pine_NE_002", "MapA")
        assert forest_seed("Forest_Pine_NE_001", "MapA") != forest_seed("Forest_Pine_NE_001", "MapB")

    def test_species_scale_and_tilt_stay_in_the_recipe(self):
        forest = self._forest()
        assert set(np.unique(forest.kind)) == {0, 1}
        share = (forest.kind == 0).mean()
        assert 0.70 < share < 0.80                           # weights 3 : 1
        for index, kind in enumerate(_RECIPE.species):
            scale = forest.scale[forest.kind == index]
            assert scale.min() >= kind.scale_min and scale.max() <= kind.scale_max
        assert np.abs(forest.pitch).max() <= TREE_MAX_TILT_DEG
        assert np.abs(forest.roll).max() <= TREE_MAX_TILT_DEG
        assert forest.yaw.min() >= -180.0 and forest.yaw.max() <= 180.0
        assert np.ptp(forest.yaw) > 300.0                    # all the way round

    def test_the_density_factor_thins_it(self):
        full, half = self._forest(factor=1.0), self._forest(factor=0.5)
        assert 0.45 * len(full) <= len(half) <= 0.56 * len(full)

    def test_nothing_is_planted_where_nothing_can_be(self):
        from shapely.geometry import Polygon
        assert len(self._forest(area=Polygon())) == 0
        assert len(self._forest(area=_square(50, 50, 2))) == 0       # 4 m2: under one tree
        assert len(plant_forest(_square(50, 50, 200), ForestRecipe(400.0, ()), self.HEIGHTS, 1)) == 0
        # Off the terrain there is no ground to stand on.
        assert len(self._forest(area=_square(5000, 5000, 200))) == 0

    def test_clear_ground_is_cut_out_before_planting(self):
        import shapely
        whole = _square(50, 50, 200)
        blocker = _square(100, 100, 60)
        area = plantable_area(whole, [blocker])
        assert area.area == pytest.approx(whole.area - blocker.area)
        forest = self._forest(area=area)
        assert not shapely.contains_xy(blocker, forest.x, forest.z).any()
        # Control: the whole square does put trees there.
        free = self._forest(area=whole)
        assert shapely.contains_xy(blocker, free.x, free.z).sum() > 50

    def test_no_tree_where_the_mask_says_and_the_rest_is_the_same_forest(self):
        grid = np.zeros((200, 200), dtype=bool)
        grid[:, 60:90] = True                   # a band, x = 120 .. 178
        mask = GroundMask(grid, CELL)
        free = self._forest()
        dry = plant_forest(_square(50, 50, 200), _RECIPE, self.HEIGHTS, 7, 1.0, keep_off=mask)

        def in_band(f):
            return (f.x >= 120.0) & (f.x <= 178.0)

        assert in_band(free).sum() > 200, "control: trees would stand there"
        assert in_band(dry).sum() == 0
        # Nothing moved in to fill the gap, nothing else was lost.
        kept = ~mask.touches(free.x, free.z)
        assert np.array_equal(dry.x, free.x[kept]) and np.array_equal(dry.z, free.z[kept])
        assert len(dry) < len(free)

    def test_plantable_area_with_nothing_to_avoid_is_the_polygon(self):
        whole = _square(0, 0, 10)
        assert plantable_area(whole, []).equals(whole)
        assert plantable_area(whole, [None]).equals(whole)


class TestRenderTrees:
    def _forest(self, n_area=200):
        return plant_forest(_square(50, 50, n_area), _RECIPE, TestPlantForest.HEIGHTS, 5)

    def test_one_group_per_prefab_in_the_form_workbench_saves(self):
        forest = self._forest()
        lines = render_trees(forest, _RECIPE, (10.0, 20.0, 30.0), "Tree", indent="   ")
        text = "\n".join(lines)
        assert lines[0] == "   {" and lines[-1] == "   }"
        assert text.count('    $grp Tree : "{AAAAAAAAAAAAAAAA}a/spruce.et" {') == 1
        assert text.count('    $grp Tree : "{BBBBBBBBBBBBBBBB}a/birch.et" {') == 1
        assert text.count("      coords ") == len(forest)
        assert text.count("      angles ") == len(forest)
        assert text.count("      scale ") == len(forest)
        assert text.count("{") == text.count("}")

    def test_coordinates_are_relative_to_the_origin_as_given(self):
        forest = self._forest()
        origin = (10.0, 20.0, 30.0)
        lines = render_trees(forest, _RECIPE, origin, "Tree")
        coords = [tuple(map(float, l.split()[1:])) for l in lines if l.strip().startswith("coords")]
        assert len(coords) == len(forest)
        want = sorted(
            (round(x - 10.0, 3), round(y - 20.0, 3), round(z - 30.0, 3))
            for x, y, z in zip(forest.x, forest.y, forest.z)
        )
        # Compared as arrays: pytest.approx refuses nested sequences from
        # pytest 9.2 on (the image's pin; 9.0 on the host took them), with a
        # TypeError and not a failed comparison.
        assert np.allclose(np.array(sorted(coords)), np.array(want), rtol=0.0, atol=1.1e-3)

    def test_a_single_tree_of_a_prefab_is_not_a_group(self):
        from services.forest_planter import PlantedForest
        one = PlantedForest(
            kind=np.array([1]), x=np.array([5.0]), y=np.array([6.0]), z=np.array([7.0]),
            pitch=np.array([0.5]), yaw=np.array([90.0]), roll=np.array([-0.5]),
            scale=np.array([0.75]),
        )
        assert render_trees(one, _RECIPE, (0.0, 0.0, 0.0), "Tree") == [
            "{",
            ' Tree : "{BBBBBBBBBBBBBBBB}a/birch.et" {',
            "  coords 5.000 6.000 7.000",
            "  angles 0.500 90.000 -0.500",
            "  scale 0.750",
            " }",
            "}",
        ]

    def test_no_trees_no_lines(self):
        from shapely.geometry import Polygon
        empty = plant_forest(Polygon(), _RECIPE, None, 1)
        assert render_trees(empty, _RECIPE, (0.0, 0.0, 0.0), "Tree") == []


class TestRecipes:
    def test_every_forest_type_in_use_has_a_recipe(self):
        for forest_type, path in KNOWN_FOREST_PREFABS.items():
            recipe = FOREST_RECIPES.get(path)
            assert recipe is not None, forest_type
            # Heath stands at 190 per hectare, scrub 219 (measured #316).
            assert 150.0 < recipe.objects_per_ha < 800.0
            assert len(recipe.species) >= 5

    def test_every_species_is_a_guid_qualified_prefab_with_a_sane_scale(self):
        for path, recipe in FOREST_RECIPES.items():
            for kind in recipe.species:
                assert re.fullmatch(r"\{[0-9A-F]{16}\}.+\.et", kind.reference), (path, kind)
                assert kind.weight > 0
                assert 0.3 <= kind.scale_min <= kind.scale_max <= 2.0, (path, kind)


# ---------------------------------------------------------------------------
# Through the project generator: what reaches vegetation.layer
# ---------------------------------------------------------------------------

ORIGIN_Y = 7.25


class _Transformer:
    """lon/lat x 1000 -> terrain x (east) / z (north). Every point gets the
    same height, which is NOT the ground's: the trees must not inherit it."""

    def transform_points(self, points, elevation_array=None):
        return [
            {"x": round(p["x"] * 1000, 3), "y": ORIGIN_Y, "z": round(p["y"] * 1000, 3)}
            for p in points
        ]


def _metadata(dims="2049x2049"):
    return {
        "heightmap": {"dimensions": dims, "grid_cell_size_m": CELL},
        "elevation": {
            "min_elevation_m": 0, "max_elevation_m": 100,
            "height_scale": 0.03125, "height_offset": 0,
        },
        "input": {"bbox": {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}},
    }


def _poly(ring, holes=(), **props):
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring, *holes]},
        "properties": props,
    }


def _ring(x0, z0, x1, z1):
    return [[x0, z0], [x1, z0], [x1, z1], [x0, z1], [x0, z0]]


def _collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# One 400 m forest (16 ha, about 8 000 trees) in terrain-local kilometres.
FOREST = _ring(0.8, 0.8, 1.2, 1.2)
CLEARING = _ring(1.05, 0.85, 1.15, 0.95)
LAKE = _ring(0.86, 0.86, 0.98, 0.98)
ISLAND = _ring(0.90, 0.90, 0.94, 0.94)
ROAD_Z = 1000.0
ROAD_WIDTH = 6.0
RIVER_Z = 1100.0
BUILDINGS_AT = [(1.10, 1.15), (1.13, 1.15), (1.16, 1.15), (1.10, 1.18), (1.13, 1.18)]


def _road():
    points = [{"x": 0.70 + i * 0.05, "y": ROAD_Z / 1000.0, "z": 0} for i in range(13)]
    return {
        "osm_id": 1, "name": "", "highway_type": "primary", "surface": "asphalt",
        "width_m": ROAD_WIDTH, "is_bridge": False, "is_tunnel": False,
        "enfusion_prefab": "RG_Road_Asphalt_E_01",
        "spline_points": points, "point_count": len(points),
    }


def _water():
    return _collection(
        _poly(LAKE, [ISLAND], water_type="lake"),
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [
                [0.70 + i * 0.05, RIVER_Z / 1000.0] for i in range(13)
            ]},
            "properties": {"water_type": "river"},
        },
    )


def _buildings():
    """Five houses, measured by the real extractor (it works in real metres:
    a 12 x 9 m footprint around each point)."""
    from services.feature_extractor import extract_building_features

    features = []
    for idx, (lon, lat) in enumerate(BUILDINGS_AT):
        m_lon = 111320.0 * math.cos(math.radians(lat))
        dx, dy = 6.0 / m_lon, 4.5 / 110540.0
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [[
                [lon - dx, lat - dy], [lon + dx, lat - dy], [lon + dx, lat + dy],
                [lon - dx, lat + dy], [lon - dx, lat - dy],
            ]]},
            "properties": {"osm_id": 900 + idx, "building_type": "house", "height": 0, "name": ""},
        })
    return extract_building_features(_collection(*features), "SE")["buildings"]


def _generate(tmp_path, *, forest=None, obstacles=True, elevation="plane",
              dims="2049x2049", map_name="TestMap", plant=None, name="p",
              water=None, water_bed_mask=None, road=None, ditch_mask=None,
              trees=None, land_use=None, fields=None, gardens=False,
              shrub_lines=False, field_ditch_lines=None, field_ditch_mask=None,
              forest_decor=False, river_stretches=None):
    """Run the whole project generation and return (generator, layers).
    The houses' gardens (#466) and the shrub lines (#480) are left out unless
    ``gardens`` / ``shrub_lines``: these tests count the forest's own trees;
    tests/test_gardens.py and tests/test_shrub_lines.py plant them. The
    forest decoration likewise (tests/test_forest_decor.py)."""
    from services.enfusion_project_generator import EnfusionProjectGenerator

    vertex_x, vertex_z = (int(v) for v in dims.split("x"))
    if isinstance(elevation, str):
        elevation = _plane(vertex_z, vertex_x)
    gen = EnfusionProjectGenerator(
        map_name=map_name,
        metadata=_metadata(dims),
        road_data={"roads": [road or _road()] if obstacles else []},
        transformer=_Transformer(),
        elevation_array=elevation,
        forest_features=_collection(
            *(forest if forest is not None else [_poly(FOREST, leaf_type="needleleaved")])
        ),
        water_features=(
            water if water is not None
            else _water() if obstacles else _collection()
        ),
        building_data={"buildings": _buildings() if obstacles else []},
        water_bed_mask=water_bed_mask,
        ditch_mask=ditch_mask,
        tree_features=trees,
        land_use_features=land_use,
        field_features=fields,
        field_ditch_lines=field_ditch_lines,
        field_ditch_mask=field_ditch_mask,
        forest_decor=forest_decor,
        river_stretches=river_stretches,
    )
    if plant is not None:
        gen.plant_trees = plant
    gen.plant_gardens = gardens
    gen.plant_shrub_lines = shrub_lines
    out = tmp_path / name
    gen.generate_all(out)
    layers = {p.stem: p.read_text(encoding="utf-8") for p in out.rglob("*.layer")}
    return gen, layers


_TREE_COORDS = re.compile(r"^ {5,6}coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)$")
_SPLINE = re.compile(r"^SplineShapeEntity (\w+) \{")
_TOP_COORDS = re.compile(r"^ coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)$")


def _trees(vegetation: str) -> dict[str, np.ndarray]:
    """{spline name: array of world (x, y, z)} read back from the layer text,
    each tree's coordinates added to its spline's origin as printed."""
    out: dict[str, list] = {}
    name, origin = None, None
    for line in vegetation.splitlines():
        m = _SPLINE.match(line)
        if m:
            name, origin = m[1], None
            out[name] = []
            continue
        m = _TOP_COORDS.match(line)
        if m and name and origin is None:
            origin = tuple(map(float, m.groups()))
            continue
        m = _TREE_COORDS.match(line)
        if m and name:
            rel = tuple(map(float, m.groups()))
            out[name].append(tuple(o + r for o, r in zip(origin, rel)))
    return {k: np.array(v, dtype=float).reshape(-1, 3) for k, v in out.items()}


def _all_trees(vegetation: str) -> np.ndarray:
    groups = [v for v in _trees(vegetation).values() if len(v)]
    return np.vstack(groups) if groups else np.zeros((0, 3))


@pytest.fixture(scope="module", autouse=True)
def _uniform_forests():
    """The tests of this file are about where a tree may stand and how the
    trees are counted, and their controls are sized for the generator's raw
    density: the forest stands (tests/test_forest_stands.py) are off here."""
    import services.forest_stand_planting as stand_planting

    before = stand_planting.FOREST_STANDS
    stand_planting.FOREST_STANDS = False
    yield
    stand_planting.FOREST_STANDS = before


@pytest.fixture(scope="module")
def planted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("planted")
    gen, layers = _generate(
        tmp, forest=[_poly(FOREST, [CLEARING], leaf_type="needleleaved")],
    )
    return {"gen": gen, "layers": layers, "trees": _all_trees(layers["vegetation"])}


@pytest.fixture(scope="module")
def unobstructed(tmp_path_factory):
    """The same forest with no road, water, building or clearing: the
    control that shows where trees stand when nothing forbids it."""
    tmp = tmp_path_factory.mktemp("free")
    gen, layers = _generate(tmp, obstacles=False)
    return {"gen": gen, "layers": layers, "trees": _all_trees(layers["vegetation"])}


def _in_ring(trees, ring, shrink=0.0):
    x0, z0 = ring[0][0] * 1000 + shrink, ring[0][1] * 1000 + shrink
    x1, z1 = ring[2][0] * 1000 - shrink, ring[2][1] * 1000 - shrink
    return (trees[:, 0] > x0) & (trees[:, 0] < x1) & (trees[:, 2] > z0) & (trees[:, 2] < z1)


class TestTheLayerHoldsTheForest:
    def test_the_forest_is_planted_and_counted(self, planted):
        gen, trees = planted["gen"], planted["trees"]
        assert len(trees) > 4000
        # #392: the shrubs in front of the forest are counted with it.
        assert gen.edge_shrub_count > 0
        assert gen.tree_count == len(trees) + gen.edge_shrub_count
        record = [f for f in gen.forest_splines if f["generator_fq"]]
        assert len(record) == 1 and record[0]["tree_count"] == len(trees)
        summary = gen.tree_summary()
        assert summary["tree_count"] == len(trees) + summary["edge_shrub_count"]
        assert summary["forests_planted"] == 1
        assert summary["density_factor"] == 1.0
        assert summary["not_planted_reason"] is None

    def test_the_trees_sit_inside_the_generator_block(self, planted):
        veg = planted["layers"]["vegetation"]
        path = KNOWN_FOREST_PREFABS["coniferous"]
        block = veg[veg.index("ForestGeneratorEntity"):]
        assert block.startswith(f'ForestGeneratorEntity : "{{')
        assert path in block.splitlines()[0]
        lines = block.splitlines()
        assert lines[1] == "   coords 0.000 0.000 0.000"
        assert lines[2] == "   {"
        assert lines[3].startswith('    $grp Tree : "{') or lines[3].startswith('    Tree : "{')
        # Every tree is one of the recipe's prefabs, GUID and all.
        # (#392: the edge shrubs after the forests are top-level trees.)
        forest_part = veg.split("// Forest edges (#392)")[0]
        refs = set(re.findall(r'Tree : "(\{[0-9A-F]{16}\}[^"]+)"', forest_part))
        assert refs and refs <= {k.reference for k in FOREST_RECIPES[path].species}
        assert veg.count("{") == veg.count("}")
        assert "@@" not in veg

    def test_each_tree_stands_on_the_ground_not_at_the_spline_height(self, planted):
        trees = planted["trees"]
        ground = _plane_at(trees[:, 0], trees[:, 2])
        # The plane spans 123 m: one 16-bit step of it is 2 mm, and a
        # coordinate is printed to the millimetre.
        assert np.abs(trees[:, 1] - ground).max() < 0.006
        # Control: the spline's own height is metres away from the ground
        # everywhere in this forest, so a tree at 'coords y = 0' would fail.
        assert np.abs(ORIGIN_Y - ground).min() > 40.0

    def test_the_header_states_the_count(self, planted):
        veg = planted["layers"]["vegetation"]
        gen = planted["gen"]
        total = len(planted['trees']) + gen.edge_shrub_count
        assert f"// {total} trees and bushes are planted in 1 forest(s)" in veg
        assert f"// {gen.edge_shrub_count} shrubs stand in front of 1 forest(s)," in veg
        assert "THE TREES ARE NOT IN THIS FILE" not in veg


class TestTreesKeepClear:
    def test_of_the_road(self, planted, unobstructed):
        reach = ROAD_WIDTH / 2.0 + TREE_ROAD_CLEARANCE_M

        def beside_road(trees):
            return np.abs(trees[:, 2] - ROAD_Z) < reach - 0.01

        assert beside_road(unobstructed["trees"]).sum() > 50, "control: trees would stand there"
        assert beside_road(planted["trees"]).sum() == 0

    def test_of_the_road_as_wide_as_it_is_built(self, tmp_path, unobstructed):
        """A 3 m driveway is built by an 8 m prefab and the ground is levelled
        8 m wide (#317): no tree on the part of the road OSM does not know."""
        road = _road()
        road.update(width_m=3.0, built_width_m=8.0, enfusion_prefab="RG_Road_Asphalt_E_01_Narrow")
        _, layers = _generate(tmp_path, road=road, water=_collection())
        trees = _all_trees(layers["vegetation"])
        built = np.abs(trees[:, 2] - ROAD_Z) < 8.0 / 2.0 + TREE_ROAD_CLEARANCE_M - 0.01
        osm_only = np.abs(unobstructed["trees"][:, 2] - ROAD_Z) < 3.0 / 2.0 + TREE_ROAD_CLEARANCE_M
        assert np.count_nonzero(
            (np.abs(unobstructed["trees"][:, 2] - ROAD_Z) < 8.0 / 2.0 + TREE_ROAD_CLEARANCE_M)
            & ~osm_only
        ) > 20, "control: trees would stand on the built road beyond the OSM width"
        assert built.sum() == 0

    def test_of_the_river(self, planted, unobstructed):
        from services.enfusion_project_generator import _RIVER_WIDTH_M
        reach = _RIVER_WIDTH_M["river"] / 2.0 + TREE_WATER_CLEARANCE_M

        def in_river(trees):
            return np.abs(trees[:, 2] - RIVER_Z) < reach - 0.01

        assert in_river(unobstructed["trees"]).sum() > 50
        assert in_river(planted["trees"]).sum() == 0

    def test_of_the_lake_but_not_of_its_island(self, planted, unobstructed):
        def in_water(trees):
            return _in_ring(trees, LAKE, -TREE_WATER_CLEARANCE_M + 0.01) & ~_in_ring(
                trees, ISLAND, TREE_WATER_CLEARANCE_M - 0.01)

        assert in_water(unobstructed["trees"]).sum() > 200
        assert in_water(planted["trees"]).sum() == 0
        # An island in the lake is land: it keeps its trees.
        assert _in_ring(planted["trees"], ISLAND, TREE_WATER_CLEARANCE_M).sum() > 20

    def test_of_the_clearing_mapped_inside_the_forest(self, planted, unobstructed):
        assert _in_ring(unobstructed["trees"], CLEARING).sum() > 200
        assert _in_ring(planted["trees"], CLEARING).sum() == 0

    def test_of_every_building(self, planted, unobstructed):
        from config.buildings import BUILDING_PREFAB_FOOTPRINT_M

        placed = re.findall(
            r'^\w+ : "\{[0-9A-F]{16}\}([^"]+)" \{[^\n]*\n coords (-?[\d.]+) -?[\d.]+ (-?[\d.]+)',
            planted["layers"]["buildings"], re.MULTILINE,
        )
        assert len(placed) == len(BUILDINGS_AT)

        def near_a_house(trees):
            hits = np.zeros(len(trees), dtype=bool)
            for (path, _x, _z), (lon, lat) in zip(placed, BUILDINGS_AT):
                width, depth = BUILDING_PREFAB_FOOTPRINT_M[path]
                # The circle inside the measured box, plus the clear strip:
                # inside it whatever way the house is turned.
                radius = min(width, depth) / 2.0 + TREE_BUILDING_CLEARANCE_M - 0.01
                hits |= np.hypot(trees[:, 0] - lon * 1000, trees[:, 2] - lat * 1000) < radius
            return hits

        assert near_a_house(unobstructed["trees"]).sum() > 10
        assert near_a_house(planted["trees"]).sum() == 0

    def test_off_every_lawn(self, planted, unobstructed):
        """#428: nor on the house's lawn, its own reach from the box."""
        from config.buildings import BUILDING_PREFAB_FOOTPRINT_M
        from services.building_yards import lawn_reach_m

        buildings = _buildings()
        reaches = [lawn_reach_m(b) for b in buildings]
        assert max(reaches) > TREE_BUILDING_CLEARANCE_M + 3.0

        def on_a_lawn(trees):
            hits = np.zeros(len(trees), dtype=bool)
            for building, reach, (lon, lat) in zip(buildings, reaches, BUILDINGS_AT):
                width, depth = BUILDING_PREFAB_FOOTPRINT_M[building["enfusion_prefab"]]
                radius = min(width, depth) / 2.0 + reach - 0.01
                hits |= np.hypot(trees[:, 0] - lon * 1000, trees[:, 2] - lat * 1000) < radius
            return hits

        assert on_a_lawn(unobstructed["trees"]).sum() > 30
        assert on_a_lawn(planted["trees"]).sum() == 0

    def test_of_the_terrain_edge(self, tmp_path):
        # A forest that runs off the south-west corner of the map.
        gen, layers = _generate(
            tmp_path, obstacles=False,
            forest=[_poly(_ring(-0.2, -0.2, 0.2, 0.2), leaf_type="broadleaved")],
        )
        trees = _all_trees(layers["vegetation"])
        assert len(trees) > 500
        assert trees[:, 0].min() >= TREE_TERRAIN_INSET_M - 0.001
        assert trees[:, 2].min() >= TREE_TERRAIN_INSET_M - 0.001
        assert trees[:, 0].min() < 5.0 and trees[:, 2].min() < 5.0   # right up to it


# Water the water layer writes no spline for. 240 x 40 m, inside the forest.
WATER_AREA = _ring(0.86, 1.02, 1.10, 1.06)
# A sea bed known only as a raster: x 900..960, z 1040..1160. Not square, so
# a mask read with its axes swapped clears other ground.
SEA = (900.0, 1040.0, 960.0, 1160.0)


def _bed(x0, z0, x1, z1, dims="2049x2049"):
    """A water-bed mask as the heightmap step returns it: one flag per
    vertex, row 0 at the north edge."""
    vertex_x, vertex_z = (int(v) for v in dims.split("x"))
    mask = np.zeros((vertex_z, vertex_x), dtype=bool)
    north = (vertex_z - 1) - int(z1 / CELL)
    south = (vertex_z - 1) - int(z0 / CELL)
    mask[north:south + 1, int(x0 / CELL):int(x1 / CELL) + 1] = True
    return mask


def _metres_from_ring(trees, ring):
    """Distance from each tree to the rectangle ``ring`` (0 inside it)."""
    x0, z0, x1, z1 = ring[0][0] * 1000, ring[0][1] * 1000, ring[2][0] * 1000, ring[2][1] * 1000
    dx = np.maximum(np.maximum(x0 - trees[:, 0], trees[:, 0] - x1), 0.0)
    dz = np.maximum(np.maximum(z0 - trees[:, 2], trees[:, 2] - z1), 0.0)
    return np.hypot(dx, dz)


def _within(trees, x0, z0, x1, z1):
    return (trees[:, 0] >= x0) & (trees[:, 0] <= x1) & (trees[:, 2] >= z0) & (trees[:, 2] <= z1)


class TestTreesKeepOffAllTheWaterOfTheMap:
    """The first version read the clear ground from what water.layer wrote.
    The layer writes no spline for a river drawn as an area, and 36 387 of
    475 217 trees stood in such areas on an 8 km map while the check
    against the layer's own splines read zero. Each case below first shows
    that the layer holds nothing for the water in question."""

    @pytest.mark.parametrize("props", [
        {"water_type": "river", "natural": "water"},     # a river drawn as an area
        {"water_type": "basin", "natural": "water"},
        {"water_type": "", "natural": "water"},          # known by its tag alone
        {"water_type": "basin"},
    ])
    def test_of_a_water_area_the_layer_has_no_spline_for(self, tmp_path, unobstructed, props):
        _gen, layers = _generate(
            tmp_path, obstacles=False, water=_collection(_poly(WATER_AREA, **props)),
        )
        assert "SplineShapeEntity" not in layers["water"], "premise: not in the layer"
        trees = _all_trees(layers["vegetation"])
        assert _in_ring(unobstructed["trees"], WATER_AREA).sum() > 200, "control"
        assert _metres_from_ring(trees, WATER_AREA).min() >= TREE_WATER_CLEARANCE_M - 0.01
        # Right up to it, though: the strip is the clearance and no wider.
        assert _metres_from_ring(trees, WATER_AREA).min() < TREE_WATER_CLEARANCE_M + 1.0
        assert len(trees) > 5000                         # the forest is still there

    def test_of_a_water_area_whose_outline_crosses_itself(self, tmp_path, unobstructed):
        # A figure of eight: two triangles meeting at (980, 1040). Repairing
        # it the cheap way keeps one of them. Half the river areas of a
        # real map were invalid like this.
        from shapely.geometry import Polygon
        eight = [[0.86, 1.02], [1.10, 1.06], [1.10, 1.02], [0.86, 1.06], [0.86, 1.02]]
        _gen, layers = _generate(
            tmp_path, obstacles=False,
            water=_collection(_poly(eight, water_type="river", natural="water")),
        )
        west = Polygon([(860, 1020), (980, 1040), (860, 1060)])
        east = Polygon([(1100, 1060), (1100, 1020), (980, 1040)])

        def inside(trees, lobe):
            import shapely
            return shapely.contains_xy(lobe, trees[:, 0], trees[:, 2]).sum()

        trees = _all_trees(layers["vegetation"])
        for lobe in (west, east):
            assert inside(unobstructed["trees"], lobe) > 50, "control"
            assert inside(trees, lobe) == 0

    def test_an_island_in_such_an_area_keeps_its_trees(self, tmp_path):
        island = _ring(0.94, 1.03, 1.02, 1.05)
        _gen, layers = _generate(
            tmp_path, obstacles=False,
            water=_collection(_poly(WATER_AREA, [island], water_type="river", natural="water")),
        )
        trees = _all_trees(layers["vegetation"])
        assert _in_ring(trees, island, TREE_WATER_CLEARANCE_M).sum() > 20
        in_water = _in_ring(trees, WATER_AREA) & ~_in_ring(
            trees, island, TREE_WATER_CLEARANCE_M - 0.01)
        assert in_water.sum() == 0

    def test_of_a_stream_the_layer_has_no_spline_for(self, tmp_path, unobstructed):
        from services.enfusion_project_generator import _RIVER_WIDTH_M
        stream = {
            "type": "Feature",
            "geometry": {"type": "MultiLineString", "coordinates": [
                [[0.70 + i * 0.05, RIVER_Z / 1000.0] for i in range(13)],
            ]},
            "properties": {"water_type": "stream"},
        }
        _gen, layers = _generate(tmp_path, obstacles=False, water=_collection(stream))
        assert "SplineShapeEntity" not in layers["water"], "premise: not in the layer"
        # #620: as wide as the stream's water lies in its carved channel,
        # wider than the 3 m of the type.
        from services.river_water import stream_water_half_width_m
        half = stream_water_half_width_m(_gen.cell_size)
        assert half > _RIVER_WIDTH_M["stream"] / 2.0 + 1.0
        reach = half + TREE_WATER_CLEARANCE_M

        def in_stream(trees):
            return np.abs(trees[:, 2] - RIVER_Z) < reach - 0.01

        assert in_stream(unobstructed["trees"]).sum() > 30, "control"
        assert in_stream(_all_trees(layers["vegetation"])).sum() == 0

    def test_of_a_stream_as_written_which_is_not_the_line_of_the_source(self, tmp_path, unobstructed):
        # A stream that wanders 15 m to either side. The spline written to
        # the layer is simplified, so it runs where the source does not;
        # the trees keep off both.
        from shapely.geometry import LineString
        from services.enfusion_project_generator import _RIVER_WIDTH_M

        source = [
            [0.70 + i * 0.004, (RIVER_Z + 15.0 * math.sin(i * 0.6)) / 1000.0]
            for i in range(151)
        ]
        stream = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": source},
                  "properties": {"water_type": "stream"}}
        _gen, layers = _generate(tmp_path, obstacles=False, water=_collection(stream))

        block = layers["water"].split("SplineShapeEntity", 1)[1]
        ox, _oy, oz = (float(v) for v in re.search(
            r"^ coords (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)", block, re.MULTILINE).groups())
        written = LineString([
            (ox + float(x), oz + float(z))
            for x, z in re.findall(r"Position (-?[\d.]+) -?[\d.]+ (-?[\d.]+)", block)
        ])
        mapped = LineString([(lon * 1000, lat * 1000) for lon, lat in source])
        reach = _RIVER_WIDTH_M["stream"] / 2.0 + TREE_WATER_CLEARANCE_M

        def metres(trees, line):
            import shapely
            return shapely.distance(line, shapely.points(trees[:, 0], trees[:, 2]))

        free = unobstructed["trees"]
        only_written = (metres(free, written) < reach - 0.01) & (metres(free, mapped) > reach)
        assert only_written.sum() > 10, "premise: the written line leaves the source's"
        trees = _all_trees(layers["vegetation"])
        assert (metres(trees, written) < reach - 0.01).sum() == 0
        assert (metres(trees, mapped) < reach - 0.01).sum() == 0

    def test_wetland_is_ground_and_keeps_its_trees(self, tmp_path, unobstructed):
        _gen, layers = _generate(
            tmp_path, obstacles=False,
            water=_collection(_poly(WATER_AREA, water_type="wetland", natural="wetland")),
        )
        trees = _all_trees(layers["vegetation"])
        there = _in_ring(trees, WATER_AREA).sum()
        assert there > 200
        assert there == _in_ring(unobstructed["trees"], WATER_AREA).sum()

    def test_of_the_sea_bed_the_heightmap_carved(self, tmp_path, unobstructed):
        gen, layers = _generate(tmp_path, obstacles=False, water_bed_mask=_bed(*SEA))
        trees, free = _all_trees(layers["vegetation"]), unobstructed["trees"]
        assert _within(free, *SEA).sum() > 200, "control: trees would stand there"
        assert _within(trees, *SEA).sum() == 0
        # The same rectangle with x and z exchanged is dry land. A mask read
        # sideways would have cleared that instead.
        sideways = (SEA[1], SEA[0], SEA[3], SEA[2])
        assert _within(trees, *sideways).sum() == _within(free, *sideways).sum() > 200
        # Away from the bed, the one cell around it and the shore band whose
        # stones keep trees off (#422), it is the same forest.
        from config.stones import (
            STONE_PREFABS, STONE_RECIPES, STONE_SHORE_LAND_M,
            STONE_TREE_CLEARANCE_M,
        )
        reach = CELL + STONE_SHORE_LAND_M + STONE_TREE_CLEARANCE_M + max(
            STONE_PREFABS[k.prefab].radius_m * k.scale_max
            for r in STONE_RECIPES.values() for k in r.kinds
        )
        x0, z0, x1, z1 = SEA
        rim = (x0 - reach, z0 - reach, x1 + reach, z1 + reach)
        # (The layer groups trees by species, so compare them as sets.)
        def standing(t):
            xz = t[~_within(t, *rim)][:, [0, 2]]
            return xz[np.lexsort((xz[:, 1], xz[:, 0]))]

        assert np.array_equal(standing(trees), standing(free))
        assert gen.tree_summary()["water_beds_kept_clear"] is True
        assert unobstructed["gen"].tree_summary()["water_beds_kept_clear"] is False

    def test_of_the_ditches_beside_roads(self, tmp_path, unobstructed):
        """#332: the road bed's ditch cells, passed as their own mask."""
        gen, layers = _generate(tmp_path, obstacles=False, ditch_mask=_bed(*SEA))
        trees, free = _all_trees(layers["vegetation"]), unobstructed["trees"]
        assert _within(free, *SEA).sum() > 200, "control: trees would stand there"
        assert _within(trees, *SEA).sum() == 0
        assert gen.tree_summary()["water_beds_kept_clear"] is False
        # Both at once: each keeps its own ground clear.
        sideways = (SEA[1], SEA[0], SEA[3], SEA[2])
        _gen, both = _generate(
            tmp_path, obstacles=False, name="both",
            water_bed_mask=_bed(*SEA), ditch_mask=_bed(*sideways),
        )
        trees = _all_trees(both["vegetation"])
        assert _within(free, *sideways).sum() > 200
        assert _within(trees, *SEA).sum() == 0 == _within(trees, *sideways).sum()

    def test_a_water_bed_mask_of_another_shape_is_not_used(self, tmp_path, unobstructed):
        gen, layers = _generate(
            tmp_path, obstacles=False, water_bed_mask=np.ones((100, 100), dtype=bool),
        )
        assert len(_all_trees(layers["vegetation"])) == len(unobstructed["trees"]) > 5000
        assert gen.tree_summary()["water_beds_kept_clear"] is False

    def test_a_feature_that_cannot_be_read_costs_nothing_else(self, tmp_path, unobstructed):
        broken = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[["a", "b"]]]},
                  "properties": {"natural": "water"}}
        _gen, layers = _generate(
            tmp_path, obstacles=False,
            water=_collection(broken, _poly(WATER_AREA, water_type="river", natural="water")),
        )
        trees = _all_trees(layers["vegetation"])
        assert len(trees) > 5000
        assert _metres_from_ring(trees, WATER_AREA).min() >= TREE_WATER_CLEARANCE_M - 0.01


def _geotiff(arr: np.ndarray, west: float, north: float, step: float) -> bytes:
    pytest.importorskip("rasterio")
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
            dtype="float32", transform=from_origin(west, north, step, step), crs="EPSG:4326",
        ) as ds:
            ds.write(arr.astype(np.float32), 1)
        return mem.read()


class TestTheHeightmapSaysWhereItsWaterBedsAre:
    """The other half: the heightmap step hands over the beds it carved, and
    the pipeline passes them on."""

    N = 257
    WEST, NORTH, STEP = 10.0, 60.0257, 0.0001

    def _box(self, c0, r0, c1, r1):
        """A ring around pixel columns c0..c1 and rows r0..r1."""
        w, n = self.WEST + c0 * self.STEP, self.NORTH - r0 * self.STEP
        e, s_ = self.WEST + c1 * self.STEP, self.NORTH - r1 * self.STEP
        return [[w, s_], [e, s_], [e, n], [w, n], [w, s_]]

    def _run(self, tmp_path, water, ground=None):
        from services.heightmap_generator import generate_heightmap

        arr = np.full((self.N, self.N), 100.0, dtype=np.float32) if ground is None else ground
        return generate_heightmap(
            _geotiff(arr, self.WEST, self.NORTH, self.STEP),
            water_features=water, target_size=self.N, output_dir=tmp_path,
        )

    def test_standing_water_is_a_bed_wetland_and_streams_are_not(self, tmp_path):
        stream_row = 200
        water = _collection(
            _poly(self._box(20, 20, 60, 60), water_type="lake", natural="water"),
            _poly(self._box(100, 20, 140, 60), water_type="river", natural="water"),
            _poly(self._box(180, 20, 220, 60), water_type="wetland", natural="wetland"),
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [
                    [self.WEST + c * self.STEP, self.NORTH - stream_row * self.STEP]
                    for c in (20, 120, 230)
                ]},
                "properties": {"water_type": "river"},
            },
        )
        result = self._run(tmp_path, water)
        bed, ground = result["_water_bed_mask"], result["_elevation_array"]
        assert bed.shape == ground.shape and bed.dtype == np.bool_
        assert bed[40, 40], "the lake"
        assert bed[40, 120], "the river drawn as an area"
        assert not bed[40, 200], "wetland is ground"
        assert not bed[stream_row, 120], "a river line is kept clear at its own width"
        assert not bed[120, 120], "dry land"
        # Premise: the wetland and the river line were carved, so their
        # absence from the mask is a choice and not an empty input.
        dry = float(ground[120, 120])
        assert float(ground[40, 200]) < dry - 0.2
        assert float(ground[stream_row, 120]) < dry - 0.2

    def test_the_sea_is_a_bed_though_no_lake_matches_it(self, tmp_path):
        ground = np.full((self.N, self.N), 30.0, dtype=np.float32)
        ground[:, :110] = 0.0
        sea = _poly(self._box(0, 0, 110, self.N), water_type="coastline")
        bed = self._run(tmp_path, _collection(sea), ground)["_water_bed_mask"]
        assert bed is not None and bed[128, 50], "open sea"
        assert not bed[128, 200], "land"

    def test_a_map_without_water_has_no_beds(self, tmp_path):
        assert self._run(tmp_path, _collection())["_water_bed_mask"] is None
        assert self._run(tmp_path, None)["_water_bed_mask"] is None

    def test_the_pipeline_hands_the_beds_to_the_project_generator(self):
        import ast

        source = (WEBAPP_DIR / "services" / "map_generator.py").read_text(encoding="utf-8")
        calls = [
            node for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "EnfusionProjectGenerator"
        ]
        assert len(calls) == 1
        passed = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
        assert passed["water_bed_mask"] == "heightmap_result.get('_water_bed_mask')"
        assert passed["elevation_array"] == "heightmap_result.get('_elevation_array')"

    def test_the_planter_and_the_lake_pass_share_one_filter(self):
        from services.heightmap_generator import STANDING_WATER_TAGS
        from services.utils.rasterize import feature_matches_tags, rasterize_features_to_mask

        square = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8], [0.2, 0.2]]
        for props, expected in (
            ({"water_type": "river", "natural": "water"}, True),
            ({"water_type": "pond"}, True),
            ({"water_type": "wetland", "natural": "wetland"}, False),
            ({"water_type": "river", "natural": ""}, False),
            ({}, False),
        ):
            feature = _poly(square, **props)
            assert feature_matches_tags(feature, STANDING_WATER_TAGS) is expected, props
            mask = rasterize_features_to_mask(
                _collection(feature), 20, 20, (0.0, 0.0, 1.0, 1.0),
                filter_tags=STANDING_WATER_TAGS,
            )
            assert bool(mask.any()) is expected, props
        assert feature_matches_tags({"properties": None}, None)


class TestSameInputSameForest:
    def test_two_runs_write_the_same_layer(self, tmp_path, planted):
        _gen, again = _generate(
            tmp_path, forest=[_poly(FOREST, [CLEARING], leaf_type="needleleaved")],
        )
        assert again["vegetation"] == planted["layers"]["vegetation"]

    def test_another_map_name_is_another_forest(self, tmp_path, unobstructed):
        _gen, other = _generate(tmp_path, obstacles=False, map_name="OtherMap")
        a, b = unobstructed["trees"], _all_trees(other["vegetation"])
        assert len(a) > 1000 and len(b) > 1000
        assert len(a) != len(b) or not np.allclose(a, b)

    def test_planting_does_not_change_the_other_layers(self, tmp_path, planted):
        _gen, off = _generate(
            tmp_path, plant=False,
            forest=[_poly(FOREST, [CLEARING], leaf_type="needleleaved")],
        )
        for name in ("roads", "water", "buildings", "default", "managers", "gamemode"):
            assert off[name] == planted["layers"][name], name
        assert off["vegetation"] != planted["layers"]["vegetation"]


class TestRectangularTerrain:
    DIMS = "1025x513"                                        # 2048 m east, 1024 m north

    def test_trees_stand_on_a_terrain_that_is_not_square(self, tmp_path):
        gen, layers = _generate(
            tmp_path, obstacles=False, dims=self.DIMS,
            forest=[_poly(_ring(1.5, 0.6, 2.3, 1.3), leaf_type="needleleaved")],
        )
        assert (gen.vertex_count_x, gen.vertex_count_z) == (1025, 513)
        trees = _all_trees(layers["vegetation"])
        assert len(trees) > 5000
        # Inside the terrain on both axes, each against its own length.
        assert trees[:, 0].max() <= 2048.0 - TREE_TERRAIN_INSET_M + 0.001
        assert trees[:, 2].max() <= 1024.0 - TREE_TERRAIN_INSET_M + 0.001
        assert trees[:, 0].max() > 2040.0 and trees[:, 2].max() > 1016.0
        # And on the ground: a swapped or mirrored axis is tens of metres off.
        ground = _plane_at(trees[:, 0], trees[:, 2])
        assert np.abs(trees[:, 1] - ground).max() < 0.006


def _empty_generator_block(forest_type="coniferous"):
    from config.forests import FOREST_PREFAB_GUIDS
    path = KNOWN_FOREST_PREFABS[forest_type]
    return (
        " {\n"
        f'  ForestGeneratorEntity : "{{{FOREST_PREFAB_GUIDS[path]}}}{path}" {{\n'
        "   coords 0.000 0.000 0.000\n"
        "  }\n"
        " }\n"
        "}"
    )


class TestWhenTreesCannotBePlanted:
    """A map without trees is still a map: the generator stays, empty, in the
    form that was measured to load, and everything says the trees are missing."""

    def _assert_empty(self, gen, layers, reason):
        veg = layers["vegetation"]
        assert _empty_generator_block() in veg
        assert "Tree :" not in veg
        assert "@@" not in veg
        assert "THE TREES ARE NOT IN THIS FILE" in veg
        assert gen.tree_count == 0
        assert all(f["tree_count"] == 0 for f in gen.forest_splines)
        summary = gen.tree_summary()
        assert summary["tree_count"] == 0
        assert summary["not_planted_reason"] == reason
        if reason:
            assert reason in TREE_NOT_PLANTED_REASONS

    def test_no_elevation_data(self, tmp_path):
        gen, layers = _generate(tmp_path, obstacles=False, elevation=None)
        self._assert_empty(gen, layers, "no_elevation")

    def test_an_elevation_raster_of_another_shape(self, tmp_path):
        # One row short: a different ground from the one the terrain gets.
        gen, layers = _generate(tmp_path, obstacles=False, elevation=_plane(2048, 2049))
        self._assert_empty(gen, layers, "elevation_shape")

    def test_axes_swapped_on_a_rectangular_terrain(self, tmp_path):
        gen, layers = _generate(
            tmp_path, obstacles=False, dims="1025x513", elevation=_plane(1025, 513),
            forest=[_poly(_ring(0.2, 0.2, 0.6, 0.6), leaf_type="needleleaved")],
        )
        self._assert_empty(gen, layers, "elevation_shape")

    def test_an_elevation_raster_with_no_valid_cell(self, tmp_path):
        gen, layers = _generate(
            tmp_path, obstacles=False, elevation=np.full((2049, 2049), np.nan),
        )
        self._assert_empty(gen, layers, "elevation_empty")

    def test_the_planting_step_failing(self, tmp_path, monkeypatch):
        import services.forest_planter as planter

        def boom(*_args, **_kwargs):
            raise RuntimeError("secret/path/in/the/message")

        monkeypatch.setattr(planter, "plant_forest", boom)
        gen, layers = _generate(tmp_path, obstacles=False)
        self._assert_empty(gen, layers, "planting_failed")
        assert "secret" not in str(gen.tree_summary())
        assert "secret" not in layers["vegetation"]

    def test_one_forest_failing_does_not_stop_the_others(self, tmp_path, monkeypatch):
        """#394: a forest whose planting raises is logged and left empty;
        the other forests are planted and the run says how many failed."""
        import services.forest_planter as planter
        from services.map_generator import note_forest_trees

        real = planter.plant_forest
        calls = []

        def first_fails(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("one bad outline")
            return real(*args, **kwargs)

        monkeypatch.setattr(planter, "plant_forest", first_fails)
        gen, layers = _generate(tmp_path, obstacles=False, forest=[
            _poly(_ring(0.3, 0.3, 0.6, 0.6), leaf_type="needleleaved", name="A"),
            _poly(_ring(1.2, 1.2, 1.5, 1.5), leaf_type="needleleaved", name="B"),
        ])
        assert len(calls) == 2
        counts = sorted(f["tree_count"] for f in gen.forest_splines)
        assert counts[0] == 0 and counts[1] > 1000
        summary = gen.tree_summary()
        assert summary["forests_failed"] == 1
        assert summary["not_planted_reason"] is None
        assert len(_all_trees(layers["vegetation"])) >= counts[1]

        class Job:
            degradations: list = []
        job = Job()
        job.degradations = []
        note_forest_trees(job, {}, summary)
        assert [d["key"] for d in job.degradations] == ["trees_partly_planted"]

    def test_a_forest_with_a_spike_is_planted(self, tmp_path, monkeypatch):
        """#394: a projected ring with a spike (the Gelderland WorldCover
        forest that planted 0 trees on the whole map) still gets its trees
        and its edge band. The spike is put into the ring the planter
        receives: the outline clean-up before it removes a spike in the
        input, but not one the projection makes."""
        from services.enfusion_project_generator import EnfusionProjectGenerator

        real = EnfusionProjectGenerator._plant_pending

        def with_a_spike(self, pending):
            ring = pending[0]["ring"]
            xs = [x for x, _ in ring]
            zs = [z for _, z in ring]
            east, mid = max(xs), (min(zs) + max(zs)) / 2
            pending[0]["ring"] = [
                (min(xs), min(zs)), (east, min(zs)), (east, mid), (east + 80.0, mid),
                (east, mid), (east, max(zs)), (min(xs), max(zs)), (min(xs), min(zs)),
            ]
            return real(self, pending)

        monkeypatch.setattr(EnfusionProjectGenerator, "_plant_pending", with_a_spike)
        gen, layers = _generate(tmp_path, obstacles=False,
                                forest=[_poly(FOREST, leaf_type="needleleaved")])
        summary = gen.tree_summary()
        assert summary["not_planted_reason"] is None
        assert summary["forests_failed"] == 0
        assert gen.forest_splines[0]["tree_count"] > 1000
        assert summary["edge_forests"] == 1 and summary["edge_shrub_count"] > 0

    def test_planting_switched_off_is_not_a_failure(self, tmp_path):
        gen, layers = _generate(tmp_path, obstacles=False, plant=False)
        self._assert_empty(gen, layers, None)
        assert gen.tree_summary()["enabled"] is False

    def test_a_forest_too_small_for_a_tree_is_not_a_failure(self, tmp_path):
        # 12 x 12 m of scrubby wood: under half a tree at this density... but
        # the cleanup drops slivers under 100 m2, so use 0.02 ha fully
        # covered by a lake instead.
        from services.enfusion_project_generator import EnfusionProjectGenerator

        gen = EnfusionProjectGenerator(
            map_name="TestMap", metadata=_metadata(), road_data={"roads": []},
            transformer=_Transformer(), elevation_array=_plane(2049, 2049),
            forest_features=_collection(_poly(_ring(0.90, 0.90, 0.95, 0.95), leaf_type="needleleaved")),
            water_features=_collection(_poly(_ring(0.85, 0.85, 1.0, 1.0), water_type="lake")),
            building_data={"buildings": []},
        )
        gen.generate_all(tmp_path / "p")
        veg = next((tmp_path / "p").rglob("vegetation.layer")).read_text(encoding="utf-8")
        assert _empty_generator_block() in veg
        assert "@@" not in veg and "Tree :" not in veg
        summary = gen.tree_summary()
        assert summary["tree_count"] == 0 and summary["not_planted_reason"] is None


class TestTreeBudget:
    def test_a_map_over_the_budget_is_thinned_evenly_and_says_so(self, tmp_path, monkeypatch):
        import services.enfusion_project_generator as epg

        monkeypatch.setattr(epg, "TREE_MAX_OBJECTS", 1000)
        forests = [
            _poly(_ring(0.8, 0.8, 1.2, 1.2), leaf_type="needleleaved"),     # 16 ha
            _poly(_ring(2.0, 2.0, 2.2, 2.2), leaf_type="broadleaved"),      # 4 ha
        ]
        gen, layers = _generate(tmp_path, obstacles=False, forest=forests)
        by_forest = {k: len(v) for k, v in _trees(layers["vegetation"]).items()}
        total = sum(by_forest.values()) + gen.edge_shrub_count
        assert 850 <= total <= 1000
        summary = gen.tree_summary()
        assert 0.0 < summary["density_factor"] < 0.2
        assert summary["max_objects"] == 1000
        assert summary["not_planted_reason"] is None
        # Both forests are thinned, neither is dropped.
        counts = sorted(by_forest.values())
        assert len(counts) == 2 and counts[0] > 100 and counts[1] > 3 * counts[0] * 0.8
        assert "// Thinned to " in layers["vegetation"]

    def test_under_the_budget_nothing_is_thinned(self, planted):
        assert planted["gen"].tree_summary()["density_factor"] == 1.0
        assert "Thinned" not in planted["layers"]["vegetation"]


class TestTheGroundIsTheHeightmaps:
    def test_trees_stand_on_the_heights_the_heightmap_file_holds(self, tmp_path):
        """The heightmap file stores 16-bit steps. The planter must stand its
        trees on those steps, as the file writer computes them, and not on
        the unrounded metres."""
        from services.enfusion_project_generator import EnfusionProjectGenerator
        from services.heightmap_generator import (
            generate_heightmap_from_array, save_heightmap_asc,
        )

        rng = np.random.default_rng(4)
        elevation = (
            _plane(257, 257, base=120.0, east=0.31, north=0.17)
            + rng.normal(0.0, 0.4, (257, 257))
        ).astype(np.float32)
        heightmap, info = generate_heightmap_from_array(elevation)
        asc = tmp_path / "heightmap.asc"
        save_heightmap_asc(
            heightmap, str(asc), cellsize=CELL,
            height_scale=info["height_scale"], height_offset=info["height_offset"],
        )
        written = np.loadtxt(asc, skiprows=6)

        gen = EnfusionProjectGenerator(
            map_name="TestMap", metadata=_metadata("257x257"), road_data={"roads": []},
            transformer=_Transformer(), elevation_array=elevation,
            forest_features=_collection(_poly(_ring(0.1, 0.1, 0.4, 0.4), leaf_type="needleleaved")),
        )
        heights = gen._terrain_heights()
        assert heights is not None
        cols = np.arange(257) * CELL
        rows = (256 - np.arange(257)) * CELL
        at_vertices = heights.at(cols[None, :] + 0 * rows[:, None], rows[:, None] + 0 * cols[None, :])
        # The file is float32 printed to the millimetre.
        assert np.abs(at_vertices - written).max() < 0.002
        # Control: the unrounded metres differ from the file by more than that.
        assert np.abs(elevation.astype(np.float64) - written).max() > 0.002


# ---------------------------------------------------------------------------
# What the manifest, the guide and the job say
# ---------------------------------------------------------------------------

class TestManifestSaysWhatWasWritten:
    @staticmethod
    def _manifest(gen):
        from services.import_manifest import build_import_manifest
        metadata = _metadata()
        metadata["forest_trees"] = gen.tree_summary()
        return build_import_manifest("TestMap", metadata, gen.road_splines, gen.forest_splines)

    def test_planted(self, planted):
        manifest = self._manifest(planted["gen"])
        forests = manifest["forests"]
        in_layer = {k: len(v) for k, v in _trees(planted["layers"]["vegetation"]).items()}
        assert forests["trees_in_layer"] is True
        assert forests["edge_shrub_count"] == planted["gen"].edge_shrub_count > 0
        assert forests["tree_count"] == sum(in_layer.values()) + forests["edge_shrub_count"]
        assert sum(in_layer.values()) > 4000
        assert forests["tree_entity_class"] == "Tree"
        assert forests["tree_density_factor"] == 1.0
        assert manifest["verification"]["expected_tree_count"] == forests["tree_count"]
        # Spline by spline, the manifest's count is the layer's.
        assert {f["entity"]: f["tree_count"] for f in forests["splines"]} == in_layer

    def test_not_planted(self, tmp_path):
        gen, layers = _generate(tmp_path, obstacles=False, elevation=None)
        manifest = self._manifest(gen)
        assert manifest["forests"]["generator_count"] == 1
        assert manifest["forests"]["trees_in_layer"] is False
        assert manifest["forests"]["tree_count"] == 0
        assert manifest["verification"]["expected_tree_count"] == 0
        assert "Tree :" not in layers["vegetation"]

    def test_both_validate_against_the_schema(self, planted, tmp_path):
        import json
        from tests.test_import_manifest import _validate

        schema = json.loads(
            (WEBAPP_DIR / "schemas" / "import_manifest.schema.json").read_text(encoding="utf-8")
        )
        gen, _layers = _generate(tmp_path, obstacles=False, elevation=None)
        for manifest in (self._manifest(planted["gen"]), self._manifest(gen)):
            assert _validate(json.loads(json.dumps(manifest)), schema) == []


def _guide_metadata(forest_trees=None, degraded=()):
    metadata = _metadata()
    metadata["features"] = {"forest_areas": 3, "lakes": 0, "rivers": 0, "buildings": 0}
    metadata["degraded_run"] = list(degraded)
    if forest_trees is not None:
        metadata["forest_trees"] = forest_trees
    return metadata


def _guide(metadata, tmp_path) -> str:
    from services.setup_guide_generator import SetupGuideGenerator
    return SetupGuideGenerator("T", metadata).generate(tmp_path).read_text(encoding="utf-8")


class TestGuideSaysWhatWasWritten:
    def test_planted(self, planted, tmp_path):
        summary = planted["gen"].tree_summary()
        guide = _guide(_guide_metadata(summary), tmp_path)
        count = f"{summary['tree_count']:,}".replace(",", " ")
        assert f"**The trees are in the project: {count} trees and bushes in 1 forest(s).**" in guide
        assert "There is nothing to build." in guide
        assert "The trees are not in the project" not in guide
        assert "no trees until built" not in guide
        assert "Use Forest Generator to add tree cover" not in guide
        # What Phase 2 does to the trees is measured (two runs in the editor,
        # contract 11.27.2); what was not measured is said, not papered over.
        assert "Phase 2 does not\ndisturb them" in guide
        assert "every one of 10 805 trees stood\nwithin 3 cm of the imported terrain" in guide
        assert "between the import and the reopen was\nnot checked" in guide
        assert "Those three cases have\n**not** been measured" in guide
        assert "Look at one forest from the ground" not in guide
        assert "Thinned to" not in guide
        # Which water, said as it is: also what has no spline, and not wetland.
        assert "every lake, pond and river area in the map data" in guide
        assert "Mapped\n  wetland is ground and is planted" in guide
        # A rebuild is not needed; what it does in the editor is not known.
        assert "A forest generator does not need to be rebuilt." in guide
        assert "whether they were the same trees was not checked" in guide
        assert "unless you want the engine's planting" not in guide

    def test_not_planted_keeps_the_old_truth(self, tmp_path):
        for metadata in (_guide_metadata(None), _guide_metadata({"tree_count": 0})):
            guide = _guide(metadata, tmp_path)
            assert "**The trees are not in the project yet.**" in guide
            assert "The trees are in the project" not in guide
            assert "Nothing to build" not in guide
            assert "no trees until built" in guide
            assert "should have had its trees planted" not in guide

    def test_a_failed_planting_gives_its_reason(self, tmp_path):
        guide = _guide(
            _guide_metadata({"tree_count": 0, "not_planted_reason": "elevation_shape"}), tmp_path,
        )
        assert "should have had its trees planted and has not" in guide
        assert TREE_NOT_PLANTED_REASONS["elevation_shape"] in guide

    def test_a_thinned_map_says_by_how_much(self, tmp_path):
        guide = _guide(_guide_metadata({
            "tree_count": 1000, "forests_planted": 2, "density_factor": 0.13,
            "max_objects": 1000,
        }), tmp_path)
        assert "**Thinned to 13%.**" in guide
        assert "more than 1 000 trees and bushes" in guide


class TestTheJobIsFlagged:
    @staticmethod
    def _job():
        from services.map_generator import MapGenerationJob
        return MapGenerationJob("trees-test", [], {}, "session")

    def _note(self, summary):
        from services.map_generator import note_forest_trees
        job, metadata = self._job(), _guide_metadata()
        note_forest_trees(job, metadata, summary)
        return job, metadata

    def test_a_planted_map_is_a_clean_run(self, planted, tmp_path):
        job, metadata = self._note(planted["gen"].tree_summary())
        assert job.degradations == [] and metadata["degraded_run"] == []
        assert metadata["forest_trees"]["tree_count"] == planted["gen"].tree_count
        assert "missing or substitute data" not in _guide(metadata, tmp_path)

    def test_planting_that_did_not_run_reaches_the_guide_banner(self, tmp_path):
        gen, _layers = _generate(tmp_path, obstacles=False, elevation=None)
        job, metadata = self._note(gen.tree_summary())
        assert [d["key"] for d in job.degradations] == ["trees_not_planted"]
        # Raised after the metadata took its copy: the copy must be refreshed.
        assert [d["key"] for d in metadata["degraded_run"]] == ["trees_not_planted"]
        guide = _guide(metadata, tmp_path)
        assert "This map was generated with missing or substitute data" in guide
        assert "Forests have no trees: planting did not run — regenerate" in guide

    def test_a_thinned_map_is_flagged_with_the_factor_and_no_regenerate(self, tmp_path):
        job, metadata = self._note({
            "tree_count": 1000, "forests_planted": 2, "density_factor": 0.13,
            "max_objects": 1000, "not_planted_reason": None,
        })
        assert [d["key"] for d in metadata["degraded_run"]] == ["trees_thinned"]
        entry = metadata["degraded_run"][0]
        assert "13%" in entry["detail"] and "1 000" in entry["detail"]
        assert "regenerate" not in entry["title"].lower()
        assert "Regenerating gives the same result" in entry["detail"]
        assert "Forests are thinned" in _guide(metadata, tmp_path)

    def test_no_room_left_for_the_forests_is_flagged(self, tmp_path):
        # #754: the extras took the whole budget, so the factor is 0.0. That
        # read as full density (``0.0 or 1.0``) and the map was called clean
        # while its 3640 forests stood empty.
        job, metadata = self._note({
            "tree_count": 1_525_120, "forests_planted": 0, "forests_with_generator": 3640,
            "density_factor": 0.0, "max_objects": 1_000_000, "not_planted_reason": None,
        })
        assert [d["key"] for d in metadata["degraded_run"]] == ["trees_budget_spent"]
        entry = metadata["degraded_run"][0]
        assert entry["title"].startswith("Forests have no trees")
        assert "1 000 000" in entry["detail"]
        assert "Regenerating gives the same result" in entry["detail"]
        guide = _guide(metadata, tmp_path)
        assert "Forests have no trees: the map is over its tree budget" in guide
        assert "**The forests have no trees.**" in guide
        assert "Thinned to 0%" not in guide

    def test_full_density_without_a_factor_is_a_clean_run(self):
        job, metadata = self._note({
            "tree_count": 10, "forests_planted": 1, "forests_with_generator": 1,
            "density_factor": None, "max_objects": 1000, "not_planted_reason": None,
        })
        assert job.degradations == []

    def test_planting_switched_off_is_a_clean_run(self, tmp_path):
        gen, _layers = _generate(tmp_path, obstacles=False, plant=False)
        job, metadata = self._note(gen.tree_summary())
        assert job.degradations == [] and metadata["degraded_run"] == []

    def test_earlier_degradations_are_kept(self):
        from services.degraded_run import mark
        from services.map_generator import note_forest_trees

        job, metadata = self._job(), _guide_metadata()
        mark(job, "elevation_fallback", source="X")
        note_forest_trees(job, metadata, {"tree_count": 0, "not_planted_reason": "no_elevation"})
        assert [d["key"] for d in metadata["degraded_run"]] == [
            "elevation_fallback", "trees_not_planted",
        ]


# --- #316: rows along a line, single trees at a point ----------------------

from config.forest_trees import LineRecipe, TreeKind  # noqa: E402
from services.forest_planter import plant_line, plant_points  # noqa: E402

_ROW_KINDS = (
    TreeKind("0000000000000001", "a.et", 60.0, 0.9, 1.1),
    TreeKind("0000000000000002", "b.et", 40.0, 0.8, 1.0),
)
_ROW = LineRecipe(gap_m=4.0, gap_jitter=0.25, offset_m=0.5, species=_ROW_KINDS)


class TestPlantLine:
    def _line(self):
        from shapely.geometry import LineString
        return LineString([(10, 10), (110, 10), (110, 60)])   # 150 m, one bend

    def test_plants_along_the_whole_line_at_the_spacing(self):
        row = plant_line(self._line(), _ROW, None, seed=1)
        assert 150 / 4.0 * 0.8 <= len(row) <= 150 / 4.0 * 1.25
        from shapely.geometry import LineString, Point
        line = self._line()
        along = np.sort([line.project(Point(x, z)) for x, z in zip(row.x, row.z)])
        gaps = np.diff(along)
        assert gaps.min() >= 4.0 * 0.75 - 1.0      # bend and offset cost a little
        assert np.median(gaps) == pytest.approx(4.0, rel=0.2)
        assert along[0] <= 4.0 and along[-1] >= 150 - 4.0 * 1.25
        off = [line.distance(Point(x, z)) for x, z in zip(row.x, row.z)]
        assert max(off) <= 0.5 + 1e-6
        assert set(np.unique(row.kind)) == {0, 1}

    def test_same_seed_same_row(self):
        a = plant_line(self._line(), _ROW, None, seed=7)
        b = plant_line(self._line(), _ROW, None, seed=7)
        assert np.array_equal(a.x, b.x) and np.array_equal(a.kind, b.kind)

    def test_blocked_ground_is_left_out_and_the_rest_kept(self):
        from shapely.geometry import box
        road = box(50, 0, 60, 20)
        free = plant_line(self._line(), _ROW, None, seed=3)
        cut = plant_line(self._line(), _ROW, None, seed=3, blocked=road)
        assert len(free) > len(cut) > 0
        inside = (free.x >= 50) & (free.x <= 60)
        assert inside.any()                         # the control is not zero
        assert not ((cut.x >= 50) & (cut.x <= 60)).any()

    def test_heights_come_from_the_ground(self):
        heights = TerrainHeights(np.full((3, 3), 12.5), 100.0)
        row = plant_line(self._line(), _ROW, heights, seed=2)
        assert len(row) and np.allclose(row.y, 12.5)

    def test_short_line_still_gets_one(self):
        from shapely.geometry import LineString
        assert len(plant_line(LineString([(0, 0), (1, 0)]), _ROW, None, seed=1)) == 1


class TestPlantPoints:
    def test_one_per_point_except_blocked(self):
        from shapely.geometry import box
        xs, zs = [5.0, 50.0, 95.0], [5.0, 50.0, 95.0]
        assert len(plant_points(xs, zs, _ROW_KINDS, None, seed=1)) == 3
        kept = plant_points(xs, zs, _ROW_KINDS, None, seed=1, blocked=box(40, 40, 60, 60))
        assert sorted(kept.x.tolist()) == [5.0, 95.0]

    def test_point_off_the_terrain_is_dropped(self):
        heights = TerrainHeights(np.zeros((3, 3)), 50.0)    # 100 m square
        kept = plant_points([10.0, 150.0], [10.0, 10.0], _ROW_KINDS, heights, seed=1)
        assert kept.x.tolist() == [10.0]


# --- #316: rows, hedges and single trees in the layer -----------------------

_HEDGE_PATH = "Prefabs/WEGenerators/Bushline/PG_Bushline_Corylus_01.et"


@pytest.fixture()
def tree_tables(monkeypatch):
    """A made-up line recipe and single-tree species: the mechanics are
    under test here, not the recipes (those are checked against the game)."""
    import services.enfusion_project_generator as epg
    monkeypatch.setattr(epg, "TREE_LINE_PREFABS", {"hedge": _HEDGE_PATH})
    monkeypatch.setattr(epg, "TREE_LINE_PREFAB_GUIDS", {_HEDGE_PATH: "59B839313DD31D8C"})
    monkeypatch.setattr(epg, "TREE_LINE_RECIPES", {_HEDGE_PATH: _ROW})
    monkeypatch.setattr(epg, "SINGLE_TREE_SPECIES", _ROW_KINDS)


def _tree_features():
    return _collection(
        {"type": "Feature", "properties": {"type": "hedge", "osm_id": 1},
         # 100 m north-south, across the road at z = 1000 m.
         "geometry": {"type": "LineString", "coordinates": [[0.75, 0.95], [0.75, 1.05]]}},
        {"type": "Feature", "properties": {"type": "tree", "osm_id": 2},
         "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}},
        {"type": "Feature", "properties": {"type": "tree", "osm_id": 3},
         "geometry": {"type": "Point", "coordinates": [0.75, 1.0]}},        # on the road
        {"type": "Feature", "properties": {"type": "tree_row", "osm_id": 4},  # no recipe
         "geometry": {"type": "LineString", "coordinates": [[0.3, 0.3], [0.4, 0.3]]}},
    )


class TestTreesOutsideForests:
    def test_hedge_and_single_trees_are_written(self, tmp_path, tree_tables):
        gen, layers = _generate(tmp_path, trees=_tree_features())
        veg = layers["vegetation"]
        assert veg.count("PolylineShapeEntity ") == 1         # the hedge; the row has no recipe
        assert f'PrefabGeneratorEntity : "{{59B839313DD31D8C}}{_HEDGE_PATH}"' in veg
        assert len(gen.tree_lines) == 1 and gen.tree_lines[0]["kind"] == "hedge"
        assert 15 <= gen.tree_lines[0]["tree_count"] <= 25    # 100 m at 4 m, less the road
        assert gen.single_tree_count == 1                    # the one on the road is not
        singles = re.findall(r'^Tree : "\{0000000000000001|^Tree : "\{0000000000000002', veg, re.M)
        assert len(singles) == 1
        # A top-level tree's height is above the ground: written as 0.
        single = re.search(r'^Tree : "\{000000000000000[12]\}[^\n]*\n( coords [^\n]*)$', veg, re.M)
        assert single and re.match(r"^ coords \S+ 0\.000 \S+$", single[1]), single
        # Counted in the map's total with the forest.
        forest_only = sum(f["tree_count"] for f in gen.forest_splines)
        assert gen.tree_count == (
            forest_only + gen.tree_lines[0]["tree_count"] + 1 + gen.edge_shrub_count
        )

    def test_hedge_keeps_off_the_road(self, tmp_path, tree_tables):
        gen, layers = _generate(tmp_path, trees=_tree_features())
        veg = layers["vegetation"]
        block = veg[veg.index("PolylineShapeEntity "):]
        origin = tuple(map(float, re.search(r"^ coords (\S+) (\S+) (\S+)$", block, re.M).groups()))
        rel = np.array([tuple(map(float, m)) for m in re.findall(
            r"^ {5,6}coords (\S+) (\S+) (\S+)$", block, re.M)])
        z = rel[:, 2] + origin[2]
        assert len(z) and (z < ROAD_Z).any() and (z > ROAD_Z).any()   # both sides planted
        reach = ROAD_WIDTH / 2 + TREE_ROAD_CLEARANCE_M
        assert np.abs(z - ROAD_Z).min() >= reach - 0.6               # offset up to 0.5 m

    def test_nothing_without_recipes(self, tmp_path, monkeypatch):
        import services.enfusion_project_generator as epg
        monkeypatch.setattr(epg, "TREE_LINE_PREFABS", {})
        monkeypatch.setattr(epg, "SINGLE_TREE_SPECIES", ())
        gen, layers = _generate(tmp_path, trees=_tree_features())
        assert "PolylineShapeEntity" not in layers["vegetation"]
        assert gen.single_tree_count == 0 and gen.tree_lines == []

    def test_rows_and_trees_without_any_forest(self, tmp_path, tree_tables):
        gen, layers = _generate(tmp_path, forest=[], trees=_tree_features())
        assert gen.tree_lines and gen.single_tree_count == 1
        assert gen.tree_count == gen.tree_lines[0]["tree_count"] + 1


class TestTheDecidedRecipes:
    """#316 with the tables as shipped (owner's choices, 2026-12-08)."""

    def test_rows_hedges_and_trees_use_the_chosen_generators(self, tmp_path):
        from config.forest_trees import SINGLE_TREE_SPECIES, TREE_LINE_PREFABS
        gen, layers = _generate(tmp_path, trees=_tree_features())
        veg = layers["vegetation"]
        kinds = sorted(r["kind"] for r in gen.tree_lines)
        assert kinds == ["hedge", "tree_row"]
        assert "PG_Bushline_Corylus_01.et" in TREE_LINE_PREFABS["hedge"]
        assert "PG_Treeline_Birch_02.et" in TREE_LINE_PREFABS["tree_row"]
        for path in TREE_LINE_PREFABS.values():
            assert f"}}{path}\" {{" in veg
        assert gen.single_tree_count == 1
        assert all("betula" in k.path for k in SINGLE_TREE_SPECIES)
        single = re.search(r'^Tree : "\{[0-9A-F]{16}\}([^"]+)"[^\n]*\n coords \S+ 0\.000 ', veg, re.M)
        assert single and "betula" in single[1]

    def test_a_needleleaved_tree_is_a_spruce_or_pine(self, tmp_path):
        trees = _collection(
            {"type": "Feature", "properties": {"type": "tree", "osm_id": 2, "leaf_type": "needleleaved"},
             "geometry": {"type": "Point", "coordinates": [0.5, 0.5]}},
            {"type": "Feature", "properties": {"type": "tree", "osm_id": 5, "genus": "Pinus"},
             "geometry": {"type": "Point", "coordinates": [0.5, 0.6]}},
            {"type": "Feature", "properties": {"type": "tree", "osm_id": 6, "genus": "Quercus"},
             "geometry": {"type": "Point", "coordinates": [0.5, 0.7]}},
        )
        gen, layers = _generate(tmp_path, forest=[], trees=trees)
        paths = re.findall(r'^Tree : "\{[0-9A-F]{16}\}([^"]+)"', layers["vegetation"], re.M)
        assert gen.single_tree_count == 3 and len(paths) == 3
        conifers = [p for p in paths if "picea" in p or "pinus" in p]
        assert len(conifers) == 2
        assert len([p for p in paths if "betula" in p]) == 1

    def test_an_orchard_is_planted_in_rows(self, tmp_path):
        from config.forest_trees import ORCHARD_ROW_GAP_M, ORCHARD_TREE_GAP_M
        orchard = _poly(_ring(0.3, 0.3, 0.42, 0.36), type="orchard", osm_id=9)   # 120 x 60 m
        gen, layers = _generate(tmp_path, forest=[], land_use=_collection(orchard))
        veg = layers["vegetation"]
        assert len(gen.orchards) == 1
        n = gen.orchards[0]["tree_count"]
        expected = 120 * 60 / (ORCHARD_ROW_GAP_M * ORCHARD_TREE_GAP_M)
        assert expected * 0.75 <= n <= expected * 1.2
        rows = re.findall(r'^Tree : "\{[0-9A-F]{16}\}([^"]+)"[^\n]*\n coords (\S+) 0\.000 (\S+)$', veg, re.M)
        assert len(rows) == n
        assert all("malus" in p or "prunus" in p for p, _, _ in rows)
        xs = np.array([float(x) for _, x, _ in rows])
        zs = np.array([float(z) for _, _, z in rows])
        assert xs.min() >= 300 - 1.1 and xs.max() <= 420 + 1.1
        assert zs.min() >= 300 - 1.1 and zs.max() <= 360 + 1.1
        # Rows run along the long (x) side: few distinct row lines in z.
        assert len(np.unique(np.round(zs / ORCHARD_ROW_GAP_M))) <= 7
        assert gen.tree_count == n
        assert gen.tree_summary()["orchard_tree_count"] == n

    def test_a_farmland_area_is_not_an_orchard(self, tmp_path):
        farm = _poly(_ring(0.3, 0.3, 0.42, 0.36), type="farmland")
        gen, _ = _generate(tmp_path, forest=[], land_use=_collection(farm))
        assert gen.orchards == [] and gen.tree_count == 0

    @pytest.mark.parametrize("kind,marker", [
        ("scrub", "FG_Brushland_Sparse.et"),
        ("heath", "FG_Brushland_JuniperusPinusWeathered_2.et"),
    ])
    def test_scrub_and_heath_are_planted(self, tmp_path, kind, marker):
        gen, layers = _generate(tmp_path, forest=[_poly(FOREST, type=kind)], obstacles=False)
        veg = layers["vegetation"]
        assert marker in veg
        trees = _all_trees(veg)
        # 16 ha at about 200 per hectare.
        assert 16 * 150 <= len(trees) <= 16 * 260
        assert gen.forest_splines[0]["tree_count"] == len(trees)

    def test_bog_is_kept_open_and_swamp_is_planted(self, tmp_path):
        mire = TestOpenWetland.MIRE
        def water(subtag):
            return _collection(_poly(mire, natural="wetland", water_type="wetland", wetland=subtag))
        _, bog = _generate(tmp_path, obstacles=False, water=water("bog"), name="bog")
        _, swamp = _generate(tmp_path, obstacles=False, water=water("swamp"), name="swamp")
        _, plain = _generate(tmp_path, obstacles=False, water=water(""), name="plain")
        inside = lambda layers: int(_in_ring(_all_trees(layers["vegetation"]), mire, shrink=0.5).sum())
        assert inside(swamp) > 100 and inside(plain) > 100
        assert inside(bog) == 0


class TestOpenWetland:
    """#316: a mapped wetland is planted unless its subtag is kept open."""

    MIRE = _ring(1.0, 1.0, 1.08, 1.08)     # inside FOREST, clear of the clearing and houses

    def _water(self, subtag):
        return _collection(_poly(self.MIRE, natural="wetland", water_type="wetland",
                                 wetland=subtag))

    def _inside(self, layers):
        return int(_in_ring(_all_trees(layers["vegetation"]), self.MIRE, shrink=0.5).sum())

    def test_planted_when_nothing_is_kept_open(self, tmp_path, monkeypatch):
        import services.enfusion_project_generator as epg
        monkeypatch.setattr(epg, "WETLAND_KEPT_OPEN", ())
        _, layers = _generate(tmp_path, obstacles=False, water=self._water("bog"))
        assert self._inside(layers) > 100                      # the control

    def test_bog_kept_open_swamp_planted(self, tmp_path, monkeypatch):
        import services.enfusion_project_generator as epg
        monkeypatch.setattr(epg, "WETLAND_KEPT_OPEN", ("bog", "fen", "marsh"))
        _, bog = _generate(tmp_path, obstacles=False, water=self._water("bog"), name="bog")
        _, swamp = _generate(tmp_path, obstacles=False, water=self._water("swamp"), name="swamp")
        assert self._inside(bog) == 0
        assert self._inside(swamp) > 100


class TestPlantRows:
    def test_rows_along_the_long_side_at_the_spacing(self):
        from shapely import affinity
        from shapely.geometry import box
        from services.forest_planter import plant_rows
        orchard = affinity.rotate(box(0, 0, 120, 40), 30, origin=(0, 0))   # 120 x 40 m, turned
        rows = plant_rows(orchard, _ROW_KINDS, 6.0, 4.0, 0.0, None, seed=1)
        assert len(rows) == pytest.approx(120 * 40 / 24, rel=0.15)
        # In the orchard's own frame the trees sit on a 4 x 6 m grid.
        ang = math.radians(-30)
        a = rows.x * math.cos(ang) - rows.z * math.sin(ang)
        b = rows.x * math.sin(ang) + rows.z * math.cos(ang)
        assert np.ptp(np.mod(a - a[0] + 0.01, 4.0)) < 0.05
        assert np.ptp(np.mod(b - b[0] + 0.01, 6.0)) < 0.05
        from shapely.geometry import Point
        assert all(orchard.contains(Point(x, z)) for x, z in zip(rows.x, rows.z))
