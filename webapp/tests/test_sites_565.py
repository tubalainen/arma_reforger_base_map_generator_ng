"""
#565: golf course parts, car parks and sports pitches get their own surfaces.

* the ``sites`` Overpass category and its classifier mirror each other, and
  what it fetches is typed, carried and merged into the land use, the water
  and the roads;
* each site paints its surface (every fixture is asserted to paint what the
  test is about first), at the sizes they really have: a 12 m bunker inside a
  fairway inside the rough, a tennis court, a car park;
* a map without any of them comes out as it did (here: the site path changes nothing; against ``main`` the
  masks were compared byte for byte when #565 was built);
* the ground under a pitch is level, and no building ends with more open
  ground under it than it had;
* #606: the rest of a golf course outline, outside its mapped parts, woods,
  water, fields and mapped land cover, is lawn.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

WEBAPP_DIR = Path(__file__).parent.parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config.enfusion import SURFACE_MATERIAL_MAP  # noqa: E402
from config.sites import (  # noqa: E402
    GOLF_AREA_TYPES,
    SITE_PAD_MAX_CHANGE_M,
    SITE_PAD_RING_M,
    SITE_PAD_RING_PER_M,
    SITE_TYPES,
)
from config.surfaces import (  # noqa: E402
    GRASS_VARIETY_EXCLUDED,
    LAND_COVER_GRASS,
    LAND_COVER_SURFACES,
)
from services import osm_service  # noqa: E402
from services.osm_service import (  # noqa: E402
    CATEGORY_SELECTORS,
    _build_feature_collection,
    _matches_category,
    split_elements_by_category,
)
from services.sites import merge_sites, site_features_by_surface, site_surface  # noqa: E402
from services.surface_mask_generator import generate_surface_masks  # noqa: E402


# --- elements -----------------------------------------------------------------

def _ring(x0, y0, x1, y1):
    return [{"lon": x0, "lat": y0}, {"lon": x1, "lat": y0}, {"lon": x1, "lat": y1},
            {"lon": x0, "lat": y1}, {"lon": x0, "lat": y0}]


def _way(i, closed=True, **tags):
    geometry = _ring(0.0, 0.0, 0.001, 0.001) if closed else [
        {"lon": 0.0, "lat": 0.0}, {"lon": 0.001, "lat": 0.0},
        {"lon": 0.001, "lat": 0.001}, {"lon": 0.002, "lat": 0.001}]
    return {"type": "way", "id": i, "tags": tags, "geometry": geometry}


def _relation(i, **tags):
    return {"type": "relation", "id": i, "tags": {"type": "multipolygon", **tags},
            "members": [{"type": "way", "ref": 1000 + i, "role": "outer",
                         "geometry": _ring(0.0, 0.0, 0.001, 0.001)}]}


# --- the selectors and the classifier mirror each other -----------------------

_FILTER = re.compile(r'\[(!?)"([\w:]+)"(?:(=|~|!~)"([^"]*)")?\]')


def _parse(selector: str):
    """(element type, [(negated key test, key, op, values)]) of one selector."""
    elem_type = selector.split("[", 1)[0]
    filters = []
    for neg, key, op, value in _FILTER.findall(selector):
        if op in ("~", "!~"):
            values = re.fullmatch(r"\^\(([^)]*)\)\$", value).group(1).split("|")
        else:
            values = [value] if op else []
        filters.append((neg, key, op, values))
    return elem_type, filters


class TestSitesSelectors:
    def test_selectors_are_parsed(self):
        """Guard the guard: every sites selector parses into a type and at
        least one positive filter."""
        for selector in CATEGORY_SELECTORS["sites"]:
            elem_type, filters = _parse(selector)
            assert elem_type in ("way", "relation"), selector
            assert any(op in ("=", "~") for _, _, op, _ in filters), selector

    def test_every_value_each_selector_asks_for_is_classified_as_sites(self):
        checked = 0
        for selector in CATEGORY_SELECTORS["sites"]:
            elem_type, filters = _parse(selector)
            positive = [(k, v) for neg, k, op, v in filters if op in ("=", "~")]
            # #584: a second positive filter is a single fixed value
            # (`["area"="yes"]`, `["type"="multipolygon"]`).
            assert len(positive) == 1 or all(len(v) == 1 for _, v in positive[1:]), selector
            key, values = positive[0]
            extra = {k: v[0] for k, v in positive[1:]}
            for value in values:
                assert _matches_category("sites", elem_type, {key: value, **extra}), (selector, value)
                if extra:
                    # ... and each of them is needed.
                    assert not _matches_category("sites", elem_type, {key: value}), (selector, value)
                checked += 1
        assert checked >= 15

    def test_what_a_selector_filters_out_is_not_classified_as_sites(self):
        for selector in CATEGORY_SELECTORS["sites"]:
            elem_type, filters = _parse(selector)
            key, values = next((k, v) for neg, k, op, v in filters if op in ("=", "~"))
            for neg, k, op, excluded in filters:
                if op == "!~":
                    for value in excluded:
                        assert not _matches_category("sites", elem_type, {key: values[0], k: value})
                elif neg == "!":
                    assert not _matches_category("sites", elem_type, {key: values[0], k: "path"})

    @pytest.mark.parametrize("elem_type, tags", [
        ("node", {"golf": "bunker"}),
        ("node", {"amenity": "parking"}),
        ("relation", {"golf": "cartpath"}),
        ("way", {"golf": "hole"}),
        ("way", {"golf": "pin"}),
        ("way", {"leisure": "park"}),
        ("way", {"amenity": "parking", "parking": "underground"}),
        ("way", {"amenity": "parking", "parking": "multi-storey"}),
        ("way", {"amenity": "parking", "parking": "rooftop"}),
        ("way", {"golf": "cartpath", "highway": "service"}),
    ])
    def test_near_misses_are_not_sites(self, elem_type, tags):
        assert not _matches_category("sites", elem_type, tags)

    def test_merged_query_carries_the_parking_filter(self):
        body = " ".join(CATEGORY_SELECTORS["sites"])
        assert '["parking"!~"^(underground|multi-storey|rooftop)$"]' in body
        assert '[!"highway"]' in body

    def test_split_sends_sites_to_their_category(self):
        elements = [
            _way(1, golf="fairway"), _way(2, amenity="parking"), _way(3, leisure="pitch"),
            _way(4, highway="residential"),
            _way(5, amenity="parking", parking="underground"),
        ]
        buckets = split_elements_by_category(elements)
        assert [e["id"] for e in buckets["sites"]] == [1, 2, 3]
        # A pitch is land use as before, and a site too: the merge drops the copy.
        assert [e["id"] for e in buckets["land_use"]] == [3]

    def test_sweden_fetches_the_sites(self):
        """Lantmäteriet's land cover has no golf course, car park or pitch:
        the Swedish path asks Overpass for the sites category."""
        import inspect

        from services import map_generator

        source = inspect.getsource(map_generator._fetch_features_sweden)
        assert '"sites"' in source and "merge_sites" in source


# --- typing and the tags carried --------------------------------------------

def _land_use(elements):
    return _build_feature_collection("land_use", elements)["features"]


def _sites(elements):
    return _build_feature_collection("sites", elements)["features"]


class TestTyping:
    def test_a_bunker_drawn_as_sand_is_a_bunker(self):
        [feature] = _land_use([_way(1, natural="sand", golf="bunker")])
        assert feature["properties"]["type"] == "golf_bunker"

    @pytest.mark.parametrize("golf, kind", sorted(GOLF_AREA_TYPES.items()))
    def test_golf_parts(self, golf, kind):
        [feature] = _sites([_way(1, golf=golf)])
        assert feature["properties"]["type"] == kind
        assert feature["properties"]["site"] == "area"

    def test_grave_yard_is_a_cemetery(self):
        [way] = _sites([_way(1, amenity="grave_yard")])
        [rel] = _sites([_relation(2, amenity="grave_yard")])
        assert way["properties"]["type"] == rel["properties"]["type"] == "cemetery"

    @pytest.mark.parametrize("tags, kind", [
        ({"landuse": "allotments"}, "allotments"),
        ({"leisure": "playground"}, "playground"),
        ({"landuse": "cemetery"}, "cemetery"),
    ])
    def test_gardens_keep_the_type_they_have_everywhere(self, tags, kind):
        """#566 reads these on Swedish maps, where only this category brings
        them: the same type as the land_use category gives them, and they
        paint nothing of their own here."""
        [site] = _sites([_way(1, **tags)])
        [land] = _land_use([_way(1, **tags)])
        assert site["properties"]["type"] == land["properties"]["type"] == kind
        assert site_surface(site["properties"]) is None
        assert kind not in SITE_TYPES

    def test_underground_parking_does_not_retype_the_land_use(self):
        [feature] = _land_use([_way(1, landuse="residential", amenity="parking",
                                    parking="underground")])
        assert feature["properties"]["type"] == "residential"

    def test_a_wood_that_is_a_rough_stays_a_forest(self):
        [feature] = _build_feature_collection("forests", [_way(1, natural="wood", golf="rough")])["features"]
        assert feature["properties"]["type"] == "wood"

    def test_tags_are_carried_on_ways_and_relations(self):
        [way] = _sites([_way(1, leisure="pitch", sport="tennis", surface="clay")])
        [rel] = _sites([_relation(2, leisure="pitch", sport="soccer", surface="grass")])
        assert (way["properties"]["sport"], way["properties"]["surface"]) == ("tennis", "clay")
        assert (rel["properties"]["sport"], rel["properties"]["surface"]) == ("soccer", "grass")
        assert way["properties"]["osm_type"] == "way" and rel["properties"]["osm_type"] == "relation"
        [golf] = _sites([_way(3, golf="green")])
        assert golf["properties"]["golf"] == "green"

    def test_a_track_line_is_not_an_area(self):
        assert _sites([_way(1, leisure="track")]) == []
        [area] = _sites([_way(2, leisure="track", area="yes")])
        assert area["properties"]["type"] == "track"

    def test_an_open_way_is_not_a_site_area(self):
        assert _sites([_way(1, closed=False, leisure="pitch")]) == []

    def test_water_hazard_is_a_pond(self):
        [pond] = _sites([_way(1, golf="water_hazard")])
        assert pond["properties"]["site"] == "water"
        assert pond["properties"]["water_type"] == "pond"
        assert pond["geometry"]["type"] == "Polygon"

    def test_cartpath_is_a_gravel_path(self):
        [path] = _sites([_way(1, closed=False, golf="cartpath")])
        assert path["properties"]["site"] == "road"
        assert path["properties"]["highway"] == "path"
        assert path["properties"]["surface"] == "gravel"
        [paved] = _sites([_way(2, closed=False, golf="cartpath", surface="asphalt")])
        assert paved["properties"]["surface"] == "asphalt"


def test_a_cartpath_is_a_road_generator_the_manifest_lists():
    """Importer #21: the import builds every RoadGeneratorEntity in the world
    and fails unless their number is the manifest's road splines (plus the
    airfield's). A cart path goes the normal road way: roads.layer, listed
    by name in ``roads.splines``."""
    from services.enfusion_project_generator import EnfusionProjectGenerator
    from services.import_manifest import build_import_manifest
    from services.road_processor import process_roads
    from tests.test_import_manifest import _IdentityTransformer, _metadata

    def way(i, pts, **tags):
        return {"type": "way", "id": i, "tags": tags,
                "geometry": [{"lon": x, "lat": y} for x, y in pts]}

    osm = merge_sites({
        "roads": _build_feature_collection("roads", [way(2, [(0.2, 0.8), (1.5, 0.8)], highway="tertiary")]),
        "sites": _build_feature_collection("sites", [way(1, [(0.3, 0.3), (0.6, 0.35), (0.9, 0.5)], golf="cartpath")]),
    })
    result = process_roads(osm["roads"], "SE")
    cartpath = [r for r in result["roads"] if r.get("osm_id") == 1]
    assert cartpath and cartpath[0]["highway_type"] == "path"      # presence first

    gen = EnfusionProjectGenerator(map_name="TestMap", metadata=_metadata(), road_data=result,
                                   transformer=_IdentityTransformer(), elevation_array=None)
    gen._reset_naming_state()
    layer = gen._generate_roads_layer()
    manifest = build_import_manifest("TestMap", _metadata(), gen.road_splines, gen.forest_splines)
    roads = manifest["roads"]

    generators = []
    current = None
    for line in layer.splitlines():
        m = re.match(r"^SplineShapeEntity (\S+) \{", line)
        if m:
            current = m.group(1)
        elif "RoadGeneratorEntity :" in line:
            generators.append(current)
    assert len(generators) == 2
    assert roads["spline_count"] == roads["generator_count"] == len(generators)
    assert [s["entity"] for s in roads["splines"]] == generators
    assert any("Gravel" in s["entity"] for s in roads["splines"])


# --- the merge ---------------------------------------------------------------

def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def _square(x0, y0, size, props):
    ring = [[x0, y0], [x0 + size, y0], [x0 + size, y0 + size], [x0, y0 + size], [x0, y0]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


class TestMerge:
    def test_without_sites_nothing_changes(self):
        data = {"land_use": _fc([_square(0, 0, 1, {"type": "farmland"})]), "water": _fc([])}
        before = {k: v for k, v in data.items()}
        assert merge_sites(data) == before
        data["sites"] = _fc([])
        assert merge_sites(data) == before

    def test_areas_join_the_land_use_once(self):
        pitch = _square(0, 0, 1, {"type": "pitch", "osm_type": "way", "osm_id": 7, "site": "area"})
        fairway = _square(2, 0, 1, {"type": "golf_fairway", "osm_type": "way", "osm_id": 8, "site": "area"})
        # Lantmäteriet's id 7 is no OSM way 7.
        marktacke = _square(4, 0, 1, {"type": "grassland", "osm_id": 8})
        data = {
            "land_use": _fc([_square(0, 0, 1, {"type": "pitch", "osm_type": "way", "osm_id": 7}),
                             marktacke]),
            "sites": _fc([pitch, fairway]),
        }
        merge_sites(data)
        assert "sites" not in data
        types = [f["properties"]["type"] for f in data["land_use"]["features"]]
        assert types == ["pitch", "grassland", "golf_fairway"]

    def test_water_hazards_join_the_water_unless_mapped_there(self):
        mapped = _square(0, 0, 1, {"water_type": "lake"})
        covered = _square(0.2, 0.2, 0.5, {"water_type": "pond", "site": "water"})
        alone = _square(5, 5, 1, {"water_type": "pond", "site": "water"})
        data = {"water": _fc([mapped]), "sites": _fc([covered, alone])}
        merge_sites(data)
        assert data["water"]["features"] == [mapped, alone]

    def test_cartpaths_join_the_roads(self):
        road = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
                "properties": {"highway": "path", "surface": "gravel", "site": "road"}}
        data = {"roads": _fc([]), "sites": _fc([road])}
        merge_sites(data)
        assert data["roads"]["features"] == [road]


# --- what each paints ------------------------------------------------------------

class TestSiteSurface:
    @pytest.mark.parametrize("props, surface", [
        ({"type": "golf_fairway"}, "lawn"), ({"type": "golf_green"}, "lawn"),
        ({"type": "golf_tee"}, "lawn"), ({"type": "golf_rough"}, "fell"),
        ({"type": "golf_bunker"}, "sand"),
        ({"type": "parking"}, "asphalt"),
        ({"type": "parking", "surface": "gravel"}, "gravel"),
        ({"type": "parking", "surface": "fine_gravel"}, "gravel"),
        ({"type": "parking", "surface": "grass_paver"}, "lawn"),
        ({"type": "parking", "surface": "dirt"}, "dirt"),
        ({"type": "pitch"}, "lawn"),
        ({"type": "pitch", "sport": "soccer"}, "lawn"),
        ({"type": "pitch", "surface": "artificial_turf"}, "lawn"),
        ({"type": "pitch", "sport": "tennis"}, "asphalt"),
        ({"type": "pitch", "sport": "tennis", "surface": "clay"}, "dirt"),
        ({"type": "pitch", "sport": "beachvolleyball"}, "sand"),
        ({"type": "pitch", "sport": "soccer;basketball"}, "asphalt"),
        ({"type": "pitch", "surface": "sand"}, "sand"),
        ({"type": "track"}, "asphalt"),
        ({"type": "track", "surface": "tartan"}, "asphalt"),
        ({"type": "track", "sport": "horse_racing"}, "dirt"),
        ({"type": "golf_course"}, None), ({"type": "cemetery"}, None), ({"type": "park"}, None),
    ])
    def test_surface(self, props, surface):
        assert site_surface(props) == surface

    def test_every_site_type_is_land_cover_on_purpose(self):
        for kind in SITE_TYPES:
            assert kind in LAND_COVER_SURFACES, kind
            assert kind not in LAND_COVER_GRASS, kind
            assert LAND_COVER_SURFACES[kind] in SURFACE_MATERIAL_MAP, kind
            assert kind in GRASS_VARIETY_EXCLUDED, kind

    def test_the_setup_guide_names_every_site_surface(self):
        from services.setup_guide_generator import SITE_GUIDE_MASKS, SITE_GUIDE_VERIFICATION

        painted = {site_surface({"type": kind}) for kind in SITE_TYPES} | {"asphalt", "gravel", "dirt"}
        painted.discard(None)
        assert painted <= set(SITE_GUIDE_VERIFICATION) == set(SITE_GUIDE_MASKS)
        assert "golf" in SITE_GUIDE_VERIFICATION["sand"] and "car park" in SITE_GUIDE_MASKS["asphalt"]

    def test_no_stones_on_any_site(self):
        from config.stones import STONE_LAND_CLASS

        for kind in SITE_TYPES:
            assert STONE_LAND_CLASS[kind] == "none", kind


# --- the masks ------------------------------------------------------------------

BOUNDS = (15.0, 58.0, 15.01, 58.005)
W, H = 320, 160          # 2 m cells: 640 x 320 m
CELL = 2.0


def _lng(col):
    return BOUNDS[0] + col / W * (BOUNDS[2] - BOUNDS[0])


def _lat(row):
    return BOUNDS[3] - row / H * (BOUNDS[3] - BOUNDS[1])


def _rect(c0, r0, c1, r1, props):
    ring = [[_lng(c0), _lat(r0)], [_lng(c1), _lat(r0)], [_lng(c1), _lat(r1)],
            [_lng(c0), _lat(r1)], [_lng(c0), _lat(r0)]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def _run(tmp_path, osm, grass_variety=False):
    elevation = np.full((H + 1, W + 1), 50.0, dtype=np.float32)
    data = {"roads": _fc([]), "water": _fc([]), "forests": _fc([]),
            "land_use": _fc([]), "buildings": _fc([])}
    data.update(osm)
    result = generate_surface_masks(
        elevation=elevation, osm_data=data, bounds=BOUNDS, cell_size_m=CELL,
        output_dir=tmp_path, country_code="SE", heightmap_dimensions=(W, H),
        grass_variety=grass_variety,
    )
    masks = {
        name: np.asarray(Image.open(tmp_path / f"surface_{name}.png"), dtype=np.int32)
        if (tmp_path / f"surface_{name}.png").exists()
        else np.zeros((H, W), dtype=np.int32)
        for name in SURFACE_MATERIAL_MAP
    }
    return result, masks


# A golf course with its parts at their real sizes, a wood over part of the
# rough, two car parks and four pitches. (col0, row0, col1, row1), 2 m cells.
GOLF_COURSE = (10, 10, 200, 150)
ROUGH = (20, 20, 190, 140)             # 340 x 240 m
FAIRWAY = (40, 50, 160, 80)            # 240 x 60 m
BUNKER = (100, 60, 106, 65)            # 12 x 10 m, in the fairway
GREEN = (165, 40, 180, 55)             # 30 x 30 m, in the rough
TEE = (25, 60, 33, 65)                 # 16 x 10 m
WOOD = (150, 90, 215, 158)             # over the rough's south-east corner
PARKING = (220, 10, 260, 40)
GRAVEL_PARKING = (270, 10, 300, 40)
FOOTBALL = (220, 60, 275, 95)          # 110 x 70 m
TENNIS = (280, 60, 298, 72)            # 36 x 24 m
CLAY = (280, 80, 298, 92)
BEACH_VOLLEY = (220, 110, 232, 118)    # 24 x 16 m


def _centre(cell):
    c0, r0, c1, r1 = cell
    return (r0 + r1) // 2, (c0 + c1) // 2


@pytest.fixture(scope="module")
def sites(tmp_path_factory):
    land_use = [
        _rect(*GOLF_COURSE, {"type": "golf_course"}),
        _rect(*ROUGH, {"type": "golf_rough"}),
        _rect(*FAIRWAY, {"type": "golf_fairway"}),
        _rect(*BUNKER, {"type": "golf_bunker"}),
        _rect(*GREEN, {"type": "golf_green"}),
        _rect(*TEE, {"type": "golf_tee"}),
        _rect(*PARKING, {"type": "parking", "surface": ""}),
        _rect(*GRAVEL_PARKING, {"type": "parking", "surface": "gravel"}),
        _rect(*FOOTBALL, {"type": "pitch", "sport": "soccer", "surface": "grass"}),
        _rect(*TENNIS, {"type": "pitch", "sport": "tennis"}),
        _rect(*CLAY, {"type": "pitch", "sport": "tennis", "surface": "clay"}),
        _rect(*BEACH_VOLLEY, {"type": "pitch", "sport": "beachvolleyball"}),
    ]
    forests = [_rect(*WOOD, {"type": "forest", "leaf_type": "broadleaved"})]
    return _run(tmp_path_factory.mktemp("sites"),
                {"land_use": _fc(land_use), "forests": _fc(forests)})


class TestMasks:
    def test_fixture_has_every_site(self, sites):
        """Presence first: the fixture paints what the tests are about."""
        groups = site_features_by_surface(_fc([
            _rect(*FAIRWAY, {"type": "golf_fairway"}), _rect(*BUNKER, {"type": "golf_bunker"}),
            _rect(*ROUGH, {"type": "golf_rough"}), _rect(*PARKING, {"type": "parking"}),
            _rect(*GRAVEL_PARKING, {"type": "parking", "surface": "gravel"}),
            _rect(*CLAY, {"type": "pitch", "surface": "clay"}),
        ]))
        assert set(groups) == {"sand", "asphalt", "gravel", "dirt", "lawn", "fell"}
        _, masks = sites
        for surface in ("lawn", "fell", "sand", "asphalt", "gravel", "dirt"):
            assert masks[surface].max() == 255, surface

    @pytest.mark.parametrize("cell, surface", [
        (FAIRWAY, "lawn"), (GREEN, "lawn"), (TEE, "lawn"), (BUNKER, "sand"),
        (PARKING, "asphalt"), (GRAVEL_PARKING, "gravel"), (FOOTBALL, "lawn"),
        (TENNIS, "asphalt"), (CLAY, "dirt"), (BEACH_VOLLEY, "sand"),
    ])
    def test_site_paints_its_surface(self, sites, cell, surface):
        _, masks = sites
        row, col = _centre(cell)
        if cell == FAIRWAY:
            col = FAIRWAY[0] + 20          # the centre is the bunker
        assert masks[surface][row, col] == 255, {n: int(m[row, col]) for n, m in masks.items() if m[row, col]}

    def test_a_12_m_bunker_is_sand_to_its_edge(self, sites):
        """Hard-edged like a yard: every cell of the bunker is full sand,
        not the faint middle a 10 m soft edge would leave."""
        _, masks = sites
        c0, r0, c1, r1 = BUNKER
        assert masks["sand"][r0 + 1:r1 - 1, c0 + 1:c1 - 1].min() == 255
        assert masks["lawn"][r0 + 1:r1 - 1, c0 + 1:c1 - 1].max() == 0

    def test_the_rough_is_tall_grass_up_to_the_fairway(self, sites):
        _, masks = sites
        row = 70
        assert masks["fell"][row, 25] == 255          # rough, west of the tee
        assert masks["fell"][100, 100] == 255         # rough, south of the fairway
        assert masks["lawn"][row, 60] == 255          # fairway
        # The fairway's edge: no strip of base grass between the two.
        c = FAIRWAY[0]
        assert masks["grass"][row, c - 2:c + 2].max() <= 128

    def test_trees_may_stand_in_the_rough(self, sites):
        """A wood over the rough keeps its forest floor; the fairway and the
        green never get one."""
        _, masks = sites
        assert masks["forest_floor"][130, 180] == 255     # wood over the rough
        assert masks["fell"][130, 180] == 0
        assert masks["forest_floor"][130, 195] == 255     # wood outside the rough
        for cell in (FAIRWAY, GREEN, BUNKER, TEE):
            c0, r0, c1, r1 = cell
            assert masks["forest_floor"][r0:r1, c0:c1].max() == 0, cell

    def test_masks_still_sum_to_255(self, sites):
        result, masks = sites
        total = sum(masks.values())
        assert (total == 255).all(), np.unique(total)
        assert result["block_saturation"]["violations"] == 0

    def test_no_tall_grass_patches_on_a_site(self, tmp_path):
        """The tall-grass patches of #449 keep off the sites as off a park."""
        land_use = [_rect(*FOOTBALL, {"type": "pitch", "surface": "grass"}),
                    _rect(*FAIRWAY, {"type": "golf_fairway"})]
        _, masks = _run(tmp_path, {"land_use": _fc(land_use)}, grass_variety=True)
        assert masks["meadow"].max() > 0                  # presence: patches elsewhere
        for cell in (FOOTBALL, FAIRWAY):
            c0, r0, c1, r1 = cell
            assert masks["meadow"][r0 + 2:r1 - 2, c0 + 2:c1 - 2].max() == 0, cell


class TestGolfCourseGround:
    """#606: what the mapped parts leave of a golf course is mown lawn, not
    the base grass (Lanna Lodge: one hole of 18 mapped, 89 % base grass)."""

    def test_a_course_without_parts_is_lawn(self, tmp_path):
        _, masks = _run(tmp_path, {"land_use": _fc([_rect(*GOLF_COURSE, {"type": "golf_course"})])})
        c0, r0, c1, r1 = GOLF_COURSE
        inside = (slice(r0 + 1, r1 - 1), slice(c0 + 1, c1 - 1))
        assert masks["lawn"][inside].min() == 255
        assert masks["grass"][inside].max() == 0
        # Outside the outline nothing changed: the base grass.
        assert masks["lawn"][r1 + 5:, :].max() == 0
        assert masks["lawn"][:, c1 + 5:].max() == 0
        assert masks["grass"][r1 + 5, c1 + 5] == 255

    def test_the_parts_keep_their_surfaces_and_the_rest_is_lawn(self, sites):
        _, masks = sites
        assert masks["lawn"][15, 15] == 255                # course, outside the rough
        assert masks["fell"][100, 100] == 255              # tagged rough: tall grass
        assert masks["lawn"][100, 100] == 0
        assert masks["sand"][62, 103] == 255               # bunker
        assert masks["lawn"][70, 60] == 255                # fairway

    def test_a_wood_in_the_course_keeps_its_floor(self, sites):
        """Outside the rough too: the course's lawn does not take a wood."""
        _, masks = sites
        assert masks["forest_floor"][145, 195] == 255
        assert masks["lawn"][145, 195] == 0

    def test_water_fields_and_mapped_cover_in_the_course_keep_theirs(self, tmp_path):
        land_use = [
            _rect(*GOLF_COURSE, {"type": "golf_course"}),
            _rect(30, 30, 70, 70, {"type": "farmland"}),
            _rect(120, 30, 170, 70, {"type": "heath"}),
        ]
        water = [_rect(30, 100, 70, 140, {"water_type": "wetland", "wetland": "bog"})]
        _, masks = _run(tmp_path, {"land_use": _fc(land_use), "water": _fc(water)})
        assert masks["lawn"][15, 100] == 255               # presence: the course is lawn
        assert masks["crop"][50, 50] + masks["row_crop"][50, 50] == 255
        assert masks["heath"][50, 145] == 255
        assert masks["wetland"][120, 50] == 255
        for row, col in ((50, 50), (50, 145), (120, 50)):
            assert masks["lawn"][row, col] == 0, (row, col)

    def test_masks_still_sum_to_255(self, tmp_path):
        result, masks = _run(tmp_path, {"land_use": _fc([
            _rect(*GOLF_COURSE, {"type": "golf_course"}),
            _rect(*FAIRWAY, {"type": "golf_fairway"}),
            _rect(*BUNKER, {"type": "golf_bunker"}),
        ])}, grass_variety=True)
        total = sum(masks.values())
        assert (total == 255).all(), np.unique(total)
        assert result["block_saturation"]["violations"] == 0


class TestUnchanged:
    @pytest.mark.parametrize("land_use", [
        [],
        [_rect(*GOLF_COURSE, {"type": "golf_course", "golf": "", "sport": "", "surface": ""}),
         _rect(220, 10, 300, 60, {"type": "farmland"}),
         _rect(220, 80, 300, 150, {"type": "cemetery"})],
    ])
    def test_the_site_path_changes_nothing_without_sites(self, tmp_path, monkeypatch, land_use):
        """With no site area on the map, the masks are those of a run with
        the site path taken out."""
        forests = [_rect(*WOOD, {"type": "forest", "leaf_type": "needleleaved"})]
        osm = {"land_use": _fc(land_use), "forests": _fc(forests)}
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        _, with_path = _run(tmp_path / "a", osm, grass_variety=True)
        import services.surface_mask_generator as smg

        monkeypatch.setattr(smg, "site_features_by_surface", lambda *_: {})
        _, without = _run(tmp_path / "b", osm, grass_variety=True)
        for name in SURFACE_MATERIAL_MAP:
            assert np.array_equal(with_path[name], without[name]), name


# --- trees keep off the sites -------------------------------------------------

class _Transformer:
    """lon/lat x 1000 -> terrain x/z metres."""

    def transform_points(self, points, elevation_array=None):
        return [{"x": round(p["x"] * 1000, 3), "y": 0.0, "z": round(p["y"] * 1000, 3)}
                for p in points]


def _km_square(x0, z0, size, props):
    """A square in terrain metres, as lon/lat for ``_Transformer``."""
    ring = [[x0 / 1000, z0 / 1000], [(x0 + size) / 1000, z0 / 1000],
            [(x0 + size) / 1000, (z0 + size) / 1000], [x0 / 1000, (z0 + size) / 1000],
            [x0 / 1000, z0 / 1000]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": props}


def test_trees_keep_off_the_mown_and_paved_sites_not_the_rough():
    from shapely.geometry import Point

    from services.enfusion_project_generator import EnfusionProjectGenerator

    n = 257
    land_use = _fc([
        _km_square(100, 100, 50, {"type": "golf_fairway"}),
        _km_square(200, 100, 50, {"type": "golf_rough"}),
        _km_square(300, 100, 40, {"type": "parking"}),
        _km_square(100, 300, 40, {"type": "pitch"}),
        _km_square(300, 300, 40, {"type": "golf_course"}),
    ])
    gen = EnfusionProjectGenerator(
        map_name="T",
        metadata={"heightmap": {"dimensions": f"{n}x{n}", "grid_cell_size_m": 2.0},
                  "elevation": {"min_elevation_m": 0, "max_elevation_m": 100}},
        transformer=_Transformer(), elevation_array=np.full((n, n), 40.0, dtype=np.float32),
        land_use_features=land_use,
    )
    gen._keep_clear_aprons()

    def clear(x, z):
        return any(g.contains(Point(x, z)) for g in gen._clear_ground)

    assert clear(125, 125) and clear(320, 120) and clear(120, 320)
    assert not clear(225, 125)          # the rough: trees may stand there
    assert not clear(320, 320)          # the golf course outline, as before


# --- level ground under a pitch -------------------------------------------------

N = 257                    # vertices per side: a 512 m terrain


def _plane(per_m_east=0.0, per_m_north=0.0, base=50.0):
    cols = np.arange(N) * CELL
    north = ((N - 1) - np.arange(N)) * CELL
    return (base + per_m_east * cols[None, :] + per_m_north * north[:, None]).astype(np.float64)


def _vertex(x, z):
    """(row, col) of the vertex at terrain (x, z)."""
    return (N - 1) - int(round(z / CELL)), int(round(x / CELL))


def _pitch(x0, z0, w, d, **props):
    ring = [[x0 / 1000, z0 / 1000], [(x0 + w) / 1000, z0 / 1000],
            [(x0 + w) / 1000, (z0 + d) / 1000], [x0 / 1000, (z0 + d) / 1000],
            [x0 / 1000, z0 / 1000]]
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"type": "pitch", **props}}


def _inside_vertices(x0, z0, w, d):
    rows = slice(_vertex(0, z0 + d)[0], _vertex(0, z0)[0] + 1)
    cols = slice(_vertex(x0, 0)[1], _vertex(x0 + w, 0)[1] + 1)
    return rows, cols


class TestPitchPads:
    def test_the_pitch_is_flat_at_its_median_height(self):
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.02) + 0.3 * np.sin(np.arange(N) / 3.0)[:, None]
        result, stats = level_site_pads(natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(), CELL)
        rows, cols = _inside_vertices(200, 200, 100, 64)
        assert stats["levelled"] == 1
        inside = result[rows, cols]
        assert inside.max() - inside.min() < 1e-6
        assert abs(inside[0, 0] - np.median(natural[rows, cols])) < 0.05
        assert stats["max_cut_m"] > 0.5 and stats["max_fill_m"] > 0.5

    def test_the_ground_returns_to_natural_beyond_the_ring(self):
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.02)
        result, stats = level_site_pads(natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(), CELL)
        moved = np.abs(result - natural) > 1e-9
        rows, cols = np.nonzero(moved)
        x, z = cols * CELL, ((N - 1) - rows) * CELL
        ring = max(SITE_PAD_RING_M, SITE_PAD_RING_PER_M * 1.0) + CELL
        assert x.min() >= 200 - ring and x.max() <= 300 + ring
        assert z.min() >= 200 - ring and z.max() <= 264 + ring
        # The bank is no steeper than the ring allows (1 m per SITE_PAD_RING_PER_M).
        step = np.abs(np.diff(result[_vertex(0, 232)[0], :])) / CELL
        assert step.max() <= 1.0 / SITE_PAD_RING_PER_M + 0.02 + 1e-9

    def test_no_building_ends_with_more_open_ground(self):
        """A house in the pitch's ring keeps exactly the ground it stood on,
        so its gap (``building_pads._gap``) is what it was."""
        from services import building_pads
        from services.building_pads import building_ground_masks
        from services.site_pads import level_site_pads

        house = ("Prefabs/Structures/Houses/Village/House_Village_E_1I01/"
                 "House_Village_E_1I01.et")
        natural = _plane(per_m_east=0.03)
        buildings = [{"center": [0.306, 0.230], "enfusion_prefab": house, "rotation_deg": 0.0,
                      "building_type": "house", "osm_id": 1}]
        under, apron = building_ground_masks(buildings, _Transformer(), natural.shape, CELL)
        assert under.any()                                  # presence: the house is on the raster
        result, stats = level_site_pads(
            natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(), CELL,
            building_mask=apron,
        )
        assert stats["levelled"] == 1
        assert np.abs(result - natural).max() > 0.5        # presence: the ground moved nearby
        assert stats["building_vertices_moved"] == 0
        assert np.array_equal(result[apron], natural[apron])
        # Without the mask the ring would have reached under it.
        unguarded, _ = level_site_pads(natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(), CELL)
        assert not np.array_equal(unguarded[under], natural[under])

    def test_kept_ground_is_kept(self):
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.02)
        keep = np.zeros(natural.shape, dtype=bool)
        keep[_vertex(0, 232)[0], :] = True                  # a street across the pitch
        result, stats = level_site_pads(natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(),
                                        CELL, keep_mask=keep)
        assert stats["levelled"] == 1
        assert np.array_equal(result[keep], natural[keep])

    def test_a_road_beside_a_pitch_meets_it_on_a_bank_712(self):
        """#712 (owner 2026-12-20: every built road): a road 6 m past the
        pitch's east side is kept, and the ring meets it on a bank of at
        most 1 in BUILDING_PAD_RING_PER_M. Closer, the pitch's own ground
        would stand over the road's edge: the pad is withdrawn, no trench."""
        from config.buildings import BUILDING_PAD_RING_PER_M
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.02)                   # 1 m across the pitch
        for gap_m, levelled in ((6.0, 1), (1.0, 0)):
            road = np.zeros(natural.shape, dtype=bool)
            col = _vertex(300 + gap_m, 0)[1]
            road[:, col] = True
            result, stats = level_site_pads(
                natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(), CELL,
                road_mask=road,
            )
            assert stats["levelled"] == levelled, gap_m
            assert stats["near_road"] == 1 - levelled
            assert np.array_equal(result[road], natural[road])
            row = _vertex(0, 232)[0]
            beside = np.arange(_vertex(300, 0)[1] + 1, col)     # between pitch and road
            metres = (col - beside) * CELL
            moved = np.abs(result[row, beside] - natural[row, beside])
            assert (moved <= metres / BUILDING_PAD_RING_PER_M + 1e-9).all(), gap_m
        # The control: kept only (as before #712), the close road gets a pad
        # whose wall stands a metre over it, two metres away.
        road = np.zeros(natural.shape, dtype=bool)
        col = _vertex(301.0, 0)[1]
        road[:, col] = True
        walled, stats = level_site_pads(natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(),
                                        CELL, keep_mask=road)
        assert stats["levelled"] == 1
        assert abs(walled[row, col - 1] - natural[row, col - 1]) > 0.9

    @pytest.mark.parametrize("feature, reason", [
        (_pitch(200, 200, 100, 64, sport="motocross"), "skipped_sport"),
        (_pitch(100, 100, 200, 200), "too_large"),
        ({**_pitch(200, 200, 100, 64), "properties": {"type": "golf_fairway"}}, None),
        ({**_pitch(200, 200, 100, 64), "properties": {"type": "parking"}}, None),
    ])
    def test_what_is_not_levelled(self, feature, reason):
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.02)
        result, stats = level_site_pads(natural, _fc([feature]), _Transformer(), CELL)
        assert np.array_equal(result, natural)
        assert stats["levelled"] == 0
        if reason:
            assert stats[reason] == 1

    def test_too_steep_is_left_as_it_is(self):
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.1)                    # 10 m over the pitch
        result, stats = level_site_pads(natural, _fc([_pitch(200, 200, 100, 64)]), _Transformer(), CELL)
        assert stats["too_steep"] == 1 and stats["levelled"] == 0
        assert 100 * 0.1 / 2 > SITE_PAD_MAX_CHANGE_M
        assert np.array_equal(result, natural)

    def test_the_order_of_the_pitches_does_not_matter(self):
        from services.site_pads import level_site_pads

        natural = _plane(per_m_east=0.02, per_m_north=0.01)
        a, b = _pitch(150, 200, 60, 40), _pitch(214, 200, 60, 40)
        one, _ = level_site_pads(natural, _fc([a, b]), _Transformer(), CELL)
        two, _ = level_site_pads(natural, _fc([b, a]), _Transformer(), CELL)
        assert np.allclose(one, two, atol=1e-9)

    def test_a_map_without_pitches_is_left_as_it_is(self):
        from services.site_pads import level_site_pads, level_site_pads_step

        natural = _plane(per_m_east=0.02)
        land_use = _fc([{**_pitch(200, 200, 100, 64), "properties": {"type": "farmland"}}])
        result, stats = level_site_pads(natural, land_use, _Transformer(), CELL)
        assert result is natural and stats["considered"] == 0
        result, stats = level_site_pads_step(
            natural, land_use, [], _Transformer(), {"warped_to_terrain": True}, CELL,
            None, None, None,
        )
        assert result is natural and stats is None


class TestTheRoadDistanceInTiles:
    """The distance to the nearest kept road is worked out only as far as a
    pad's largest change can reach, tile by tile. Every pad is levelled or
    withdrawn, and every ring held back, as with the distance over the
    whole map."""

    @staticmethod
    def _whole(mask, reach_px, scale=1.0, dtype=np.float32, invert=False):
        from scipy import ndimage

        assert invert
        return (ndimage.distance_transform_edt(~mask) * scale).astype(dtype)

    @staticmethod
    def _site(dtype):
        from scipy import ndimage

        rng = np.random.default_rng(5)
        natural = (_plane(per_m_east=0.06, per_m_north=-0.015)
                   + ndimage.gaussian_filter(rng.normal(0.0, 4.0, (N, N)), 10)).astype(dtype)
        roads = np.zeros(natural.shape, dtype=bool)
        for col in (60, 128, 200):
            roads[:, col] = True
        roads[90, :150] = True
        pitches = []
        gaps = iter([1.0, 2.5, 4.0, 6.0, 8.0, 10.0, 12.0, 3.0, 5.0])
        for z in (30, 200, 360):
            for road_x in (120.0, 256.0, 400.0):
                # The east side that far from the road east of it.
                pitches.append(_pitch(road_x - 70.0 - next(gaps), z, 70, 44))
        for z in (100, 300, 420):
            pitches.append(_pitch(432, z, 60, 40))           # near no road
        return natural, roads, _fc(pitches)

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("tile", [16, 512])
    def test_the_same_pads_and_the_same_ground(self, monkeypatch, dtype, tile):
        from services import site_pads
        from services.site_pads import level_site_pads
        from services.utils import tiles

        natural, roads, land_use = self._site(dtype)
        monkeypatch.setattr(tiles, "EDT_TILE", tile)
        got, stats = level_site_pads(natural, land_use, _Transformer(), CELL, road_mask=roads)
        with monkeypatch.context() as patch:
            patch.setattr(tiles, "edt_within", self._whole)
            want, want_stats = level_site_pads(natural, land_use, _Transformer(), CELL, road_mask=roads)
            # The controls: some pads are withdrawn at a road, and the bank
            # holds the rings of others back.
            patch.setattr(site_pads, "BUILDING_PAD_RING_PER_M", 1e-9)
            free, _ = level_site_pads(natural, land_use, _Transformer(), CELL, road_mask=roads)
        assert want_stats["levelled"] >= 4 and want_stats["near_road"] >= 2
        assert (np.abs(free - natural) > np.abs(want - natural) + 0.02).sum() > 30
        assert stats == want_stats
        assert got.dtype == want.dtype and got.tobytes() == want.tobytes()

    @pytest.mark.parametrize("gap_cells, withdrawn", [(4, 1), (5, 1), (6, 0), (9, 0)])
    def test_a_road_as_far_off_as_a_change_can_bank_still_withdraws(self, monkeypatch, gap_cells, withdrawn):
        """The reach is the largest change's whole bank: a road four or five
        cells from a pitch's side, in the next tile and past a narrow margin
        round this one, withdraws a pad that stands 2.8 m over it there."""
        from services import site_pads
        from services.site_pads import level_site_pads
        from services.utils import tiles

        monkeypatch.setattr(site_pads, "BUILDING_PAD_ROAD_STEP_M", 0.0)
        monkeypatch.setattr(tiles, "EDT_TILE", 16)
        natural = _plane(per_m_east=0.08)
        roads = np.zeros(natural.shape, dtype=bool)
        wall_col = 127                                       # the last column of a tile
        roads[:, wall_col + gap_cells] = True
        land_use = _fc([_pitch(wall_col * CELL - 70.0, 200, 70, 44)])
        got, stats = level_site_pads(natural, land_use, _Transformer(), CELL, road_mask=roads)
        with monkeypatch.context() as patch:
            patch.setattr(tiles, "edt_within", self._whole)
            want, want_stats = level_site_pads(natural, land_use, _Transformer(), CELL, road_mask=roads)
        assert want_stats["near_road"] == withdrawn and want_stats["levelled"] == 1 - withdrawn
        assert stats == want_stats
        assert got.tobytes() == want.tobytes()
