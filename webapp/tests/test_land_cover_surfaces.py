"""
Every fetched land-cover type paints a surface or is grass on purpose (#391).

Before #391 wetland, heath, bare rock, scree, fell and meadow were fetched and
then painted as grass (heath as deciduous forest floor), and sand went only
round lakes: the sea arrives as ``water_type: coastline`` (an OSM line plus a
flood fill, or a Lantmäteriet "Hav" polygon) and fell outside the shore test.

The inventory is built from the fetchers themselves, the Overpass selectors
and the Lantmäteriet translation table, so a newly fetched type that nobody
mapped fails here instead of falling through to grass. Every behaviour test
asserts first that its fixture paints what it is about.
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

from config.enfusion import (  # noqa: E402
    SURFACE_IMPORT_ORDER,
    SURFACE_MATERIAL_MAP,
    surface_material_resource,
)
from config.surfaces import (  # noqa: E402
    LAND_COVER_GRASS,
    LAND_COVER_SURFACES,
    SURFACE_CLASSES,
)
from services.surface_mask_generator import generate_surface_masks  # noqa: E402


# --- the inventory ----------------------------------------------------------

def _selector_values(category: str, keys: tuple[str, ...]) -> set[str]:
    """Every value the Overpass selectors of ``category`` ask for under
    ``keys``, both ``="v"`` and ``~"^(a|b)$"`` forms."""
    from services.osm_service import CATEGORY_SELECTORS

    values: set[str] = set()
    for selector in CATEGORY_SELECTORS[category]:
        for key, eq, alt in re.findall(
            r'\["(\w+)"(?:="([\w]+)"|~"\^\(([\w|]+)\)\$")\]', selector,
        ):
            if key in keys:
                values.update([eq] if eq else alt.split("|"))
    return values


def fetched_land_cover_types() -> set[str]:
    """The ``type`` / ``water_type`` of every land-cover feature any
    fetcher can return."""
    from services.lantmateriet.marktacke_service import _OBJEKTTYP_MAP

    types = _selector_values("land_use", ("landuse", "leisure", "natural"))
    types |= _selector_values("forests", ("landuse", "natural"))
    # Water that is ground rather than water: wetland, and the sea, whose
    # shore is painted. Lakes and rivers are water, not land cover.
    types |= _selector_values("water", ("natural",)) - {"water"}
    for entry in _OBJEKTTYP_MAP.values():
        if entry is None:
            continue
        props = entry["props"]
        if entry["target"] in ("land_use", "forests"):
            types.add(props["type"])
        elif props.get("water_type") in ("wetland", "coastline"):
            types.add(props["water_type"])
    # Lantmäteriet Hydrografi's wetland layer.
    types.add("wetland")
    # #394 C2: Jordbruksverket's fields, as services.jordbruksverket types them.
    from config.jordbruksverket import FIELD_TYPES
    types |= FIELD_TYPES
    # #565: golf course parts, car parks and sports grounds, fetched in
    # every country and merged into the land use. The golf and amenity
    # values are typed through the tables in config.sites.
    from config.sites import AMENITY_AREA_TYPES, GOLF_AREA_TYPES
    types |= _selector_values("sites", ("landuse", "leisure"))
    golf = _selector_values("sites", ("golf",))
    types |= {kind for value, kind in GOLF_AREA_TYPES.items() if value in golf}
    amenity = _selector_values("sites", ("amenity",))
    types |= {kind for value, kind in AMENITY_AREA_TYPES.items() if value in amenity}
    return types


class TestInventory:
    def test_inventory_is_populated(self):
        """Guard the guard: the parser must find the types it is about."""
        types = fetched_land_cover_types()
        for expected in ("farmland", "meadow", "golf_course", "bare_rock", "scree",
                         "fell", "beach", "heath", "scrub", "wood", "wetland",
                         "coastline", "grassland", "forest",
                         # #565
                         "golf_fairway", "golf_green", "golf_tee", "golf_rough",
                         "golf_bunker", "parking", "pitch", "track", "cemetery"):
            assert expected in types, expected
        assert len(types) >= 30

    def test_every_fetched_type_paints_a_surface_or_is_grass_on_purpose(self):
        unmapped = fetched_land_cover_types() - set(LAND_COVER_SURFACES) - LAND_COVER_GRASS
        assert not unmapped, (
            f"fetched but neither painted nor on LAND_COVER_GRASS: {sorted(unmapped)}"
        )

    def test_no_type_is_both(self):
        assert not set(LAND_COVER_SURFACES) & LAND_COVER_GRASS

    def test_every_painted_surface_has_a_vanilla_material(self):
        for land_cover, surface in LAND_COVER_SURFACES.items():
            assert surface in SURFACE_MATERIAL_MAP, (land_cover, surface)
            assert surface_material_resource(SURFACE_MATERIAL_MAP[surface]), surface

    def test_new_surfaces_are_registered_everywhere(self):
        for surface in ("wetland", "heath", "fell", "meadow", "row_crop"):
            assert surface in SURFACE_CLASSES
            assert surface in SURFACE_IMPORT_ORDER

    def test_owner_materials(self):
        """Chosen by the owner on 2026-12-12."""
        expected = {
            "wetland": "Grass_03.emat", "meadow": "Grass_03.emat",  # meadow: #449
            "heath": "Heather_01.emat", "fell": "MountainGrass_01.emat",
            "sand": "BeachGrass_01.emat",
        }
        for surface, emat in expected.items():
            assert SURFACE_MATERIAL_MAP[surface].endswith("/" + emat)


def test_export_moves_every_mask_into_sourcefiles(tmp_path):
    """The export layout listed the ten old masks by hand; a new mask stayed
    at the top of the ZIP (#391)."""
    from services.export_service import organize_export_structure

    for surface in SURFACE_MATERIAL_MAP:
        (tmp_path / f"surface_{surface}.png").write_bytes(b"x")
    organize_export_structure(tmp_path, "Map")
    for surface in SURFACE_MATERIAL_MAP:
        assert (tmp_path / "Sourcefiles" / f"surface_{surface}.png").exists(), surface


# --- the generator ----------------------------------------------------------

BOUNDS = (15.0, 58.0, 15.01, 58.005)
W, H = 320, 160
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


def _fc(features):
    return {"type": "FeatureCollection", "features": features}


def _run(tmp_path, osm, elevation=None, sea_mask=None, country="SE"):
    if elevation is None:
        elevation = np.full((H + 1, W + 1), 50.0, dtype=np.float32)
    data = {"roads": _fc([]), "water": _fc([]), "forests": _fc([]),
            "land_use": _fc([]), "buildings": _fc([])}
    data.update(osm)
    result = generate_surface_masks(
        elevation=elevation, osm_data=data, bounds=BOUNDS, cell_size_m=CELL,
        output_dir=tmp_path, country_code=country, heightmap_dimensions=(W, H),
        sea_mask=sea_mask,
        # #449's patches and dry slopes have tests of their own
        # (test_grass_variety); here each land cover paints its one surface.
        grass_variety=False,
    )
    masks = {
        name: np.asarray(Image.open(tmp_path / f"surface_{name}.png"), dtype=np.int32)
        if (tmp_path / f"surface_{name}.png").exists()
        else np.zeros((H, W), dtype=np.int32)
        for name in SURFACE_MATERIAL_MAP
    }
    return result, masks


def _dominant(masks, row, col):
    return max(masks, key=lambda n: masks[n][row, col])


# Eight land-cover rectangles, 30 px apart, each 30 x 40 px (60 x 80 m).
_CELLS = [(10 + 38 * i, 20, 40 + 38 * i, 60) for i in range(8)]


@pytest.fixture(scope="module")
def land_cover(tmp_path_factory):
    land_use = [
        _rect(*_CELLS[0], {"type": "meadow"}),
        _rect(*_CELLS[1], {"type": "bare_rock"}),
        _rect(*_CELLS[2], {"type": "scree"}),
        _rect(*_CELLS[3], {"type": "beach"}),
        _rect(*_CELLS[4], {"type": "fell"}),
        _rect(*_CELLS[5], {"type": "grassland"}),
        _rect(*_CELLS[6], {"type": "quarry"}),
    ]
    forests = [
        _rect(*_CELLS[7], {"type": "heath", "leaf_type": ""}),
        # A forest with an open bog and a swamp in it, and a bog outside it.
        _rect(10, 80, 170, 160, {"type": "forest", "leaf_type": "broadleaved"}),
    ]
    water = [
        _rect(30, 100, 70, 140, {"water_type": "wetland", "wetland": "bog"}),
        _rect(90, 100, 130, 140, {"water_type": "wetland", "wetland": "swamp"}),
        _rect(180, 100, 230, 140, {"water_type": "wetland", "wetland": ""}),
    ]
    out = tmp_path_factory.mktemp("land_cover")
    return _run(out, {"land_use": _fc(land_use), "forests": _fc(forests),
                      "water": _fc(water)})


@pytest.mark.parametrize("cell, surface", [
    (0, "fell"), (1, "rock"), (2, "rock"), (3, "sand"), (4, "fell"),  # 0: meadow, #543
    (5, "grass"), (6, "rock"), (7, "heath"),
])
def test_land_cover_paints_its_surface(land_cover, cell, surface):
    _, masks = land_cover
    c0, r0, c1, r1 = _CELLS[cell]
    row, col = (r0 + r1) // 2, (c0 + c1) // 2
    assert masks[surface][row, col] == 255, {n: int(m[row, col]) for n, m in masks.items() if m[row, col]}


def test_heath_is_not_forest_floor(land_cover):
    _, masks = land_cover
    c0, r0, c1, r1 = _CELLS[7]
    assert masks["heath"][r0 + 10:r1 - 10, c0 + 10:c1 - 10].min() == 255
    assert masks["forest_floor"][r0:r1, c0:c1].max() == 0


def test_open_wetland_in_a_forest_is_wetland(land_cover):
    _, masks = land_cover
    assert masks["forest_floor"][120, 150] == 255  # presence: the forest
    assert masks["wetland"][120, 50] == 255
    assert masks["forest_floor"][120, 50] == 0


def test_wooded_wetland_keeps_its_forest_floor(land_cover):
    """A swamp is planted like the forest round it (#316), so its ground
    stays forest floor."""
    _, masks = land_cover
    assert masks["forest_floor"][120, 110] == 255
    assert masks["wetland"][120, 110] == 0


def test_wetland_outside_a_forest_is_wetland(land_cover):
    _, masks = land_cover
    assert masks["wetland"][120, 205] == 255


def test_masks_still_sum_to_255(land_cover):
    result, masks = land_cover
    assert result["block_saturation"]["violations"] == 0
    total = sum(masks.values())
    assert (total == 255).all(), np.unique(total)


def test_fell_above_the_treeline_is_fell_not_rock(tmp_path):
    """Above the treeline everything turns to rock; a fell polygon says what
    the ground there is."""
    elevation = np.full((H + 1, W + 1), 2000.0, dtype=np.float32)
    _, masks = _run(tmp_path, {"land_use": _fc([_rect(100, 40, 200, 120, {"type": "fell"})])},
                    elevation=elevation)
    assert masks["rock"][20, 20] == 255  # control: the treeline rule still runs
    assert masks["fell"][80, 150] == 255
    assert masks["rock"][80, 150] == 0


# --- the sea ------------------------------------------------------------------

def _sea_left(cols):
    """A sea mask at vertex resolution covering the first ``cols`` columns."""
    sea = np.zeros((H + 1, W + 1), dtype=bool)
    sea[:, :cols] = True
    return sea


def test_sea_shore_gets_a_wide_sand_ring(tmp_path):
    result, masks = _run(tmp_path, {}, sea_mask=_sea_left(100))
    row = H // 2
    # Nothing but the gravel bed is painted on the sea (#695).
    assert (masks["gravel"][row, :98] == 255).all()
    assert sum(m[row, :98] for n, m in masks.items() if n != "gravel").max() == 0
    # Full sand from the waterline to 20 m (10 px), fading over the next 10 m.
    assert (masks["sand"][row, 100:109] == 255).all(), masks["sand"][row, 98:125]
    assert masks["sand"][row, 125] == 0
    # The water-edge ring beyond it, then grass.
    assert masks["water_edge"][row, 110:125].max() > 128
    assert masks["grass"][row, 200] == 255
    # The sand ring is the sea's: nothing along the map's other edges.
    assert masks["sand"][:, 200:].max() == 0
    assert "sand" in result["surfaces_present"]


def test_lantmateriet_sea_polygon_gets_the_same_ring(tmp_path):
    """Lantmäteriet's "Hav" is a polygon with water_type coastline; there
    is no carved sea mask when it did not qualify as open sea."""
    hav = _rect(0, 0, 100, H, {"water_type": "coastline", "natural": "water"})
    _, masks = _run(tmp_path, {"water": _fc([hav])})
    row = H // 2
    assert masks["sand"][row, 101:108].min() == 255
    assert (masks["gravel"][row, :98] == 255).all()                 # #695: the bed
    assert sum(m[row, :98] for n, m in masks.items() if n != "gravel").max() == 0


def test_osm_coastline_line_alone_paints_no_sand(tmp_path):
    """The OSM coastline is a line: its sea is the heightmap's flood fill,
    passed in as ``sea_mask``. The line itself is not a shore."""
    line = {"type": "Feature", "properties": {"water_type": "coastline"},
            "geometry": {"type": "LineString",
                         "coordinates": [[_lng(100), _lat(0)], [_lng(100), _lat(H)]]}}
    _, masks = _run(tmp_path, {"water": _fc([line])})
    assert masks["sand"].max() == 0


def test_inland_map_has_no_sand(tmp_path):
    _, masks = _run(tmp_path, {})
    assert masks["sand"].max() == 0
    assert (masks["grass"] == 255).all()


def test_a_shore_mapped_as_bare_rock_gets_no_sand(tmp_path):
    """Skerries and rocky shores are mapped as bare rock; the sea's sand ring
    does not paint over them (seen on Lofoten: 41% sand on bare rock)."""
    rock = _rect(100, 40, 130, 120, {"type": "bare_rock"})
    _, masks = _run(tmp_path, {"land_use": _fc([rock])}, sea_mask=_sea_left(100))
    assert masks["sand"][20, 107] == 255  # presence: the ring beside the rock
    assert masks["rock"][80, 107] == 255
    assert masks["sand"][80, 107] == 0


def test_wetland_inside_a_heath_is_wetland(tmp_path):
    """Seen on a Danish heath map: bogs mapped inside heath polygons."""
    heath = _rect(20, 20, 300, 140, {"type": "heath"})
    bog = _rect(100, 50, 200, 110, {"water_type": "wetland", "wetland": "bog"})
    _, masks = _run(tmp_path, {"forests": _fc([heath]), "water": _fc([bog])})
    assert masks["heath"][80, 60] == 255  # presence: the heath round it
    assert masks["wetland"][80, 150] == 255
    assert masks["heath"][80, 150] == 0
