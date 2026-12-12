"""Surface classes for Enfusion masks, and which land cover paints which."""

from config.jordbruksverket import FIELD_LEVELS, field_type

SURFACE_CLASSES: dict[str, dict] = {
    "asphalt":      {"color": 128, "description": "Paved roads and urban areas"},
    "gravel":       {"color": 160, "description": "Gravel roads and paths"},
    "crop":         {"color": 145, "description": "Agricultural land / crop fields"},
    # #394 C2
    "row_crop":     {"color": 150, "description": "Row crops, vegetables, orchards, energy wood"},
    "dirt":         {"color": 140, "description": "Dirt roads and paths"},
    "grass":        {"color": 100, "description": "Grassland and meadows"},
    "forest_floor": {"color":  80, "description": "Forest floor - deciduous"},
    "pine_floor":   {"color":  70, "description": "Forest floor - coniferous"},
    "rock":         {"color": 200, "description": "Exposed rock and steep slopes"},
    "sand":         {"color": 220, "description": "Sandy areas and beaches"},
    "water_edge":   {"color": 180, "description": "Near-water transition zone"},
    # #391
    "wetland":      {"color":  90, "description": "Wetland: bog, marsh, mire"},
    "heath":        {"color": 110, "description": "Heath / heather"},
    "fell":         {"color": 120, "description": "Fell: open ground above the forest"},
    "meadow":       {"color": 105, "description": "Meadow: taller grass than the base"},
}

# ---------------------------------------------------------------------------
# #391: every land-cover type the fetchers return, and what it paints.
#
# Keys are the ``type`` of a land_use or forest feature, or the
# ``water_type`` of a wetland / sea feature (the two never collide). A type
# is either in LAND_COVER_SURFACES or in LAND_COVER_GRASS, never both and
# never neither: tests/test_land_cover_surfaces.py builds the inventory from
# the Overpass selectors and the Lantmäteriet tables and fails on a type that
# is in neither, so a newly fetched type cannot fall through to grass unseen.
#
# Materials (owner, 2026-12-12): wetland Grass_03, meadow Grass_02, fell and
# Kalfjäll MountainGrass_01, heath Heather_01; the sea coast gets a sand ring
# wider than a lake's. Vanilla has no mud or mire surface.
# ---------------------------------------------------------------------------
LAND_COVER_SURFACES: dict[str, str] = {
    # Fields. A vineyard is not a crop field: deliberately grass.
    "farmland": "crop",
    "farmyard": "crop",
    "allotments": "crop",
    "orchard": "crop",
    # Forest polygons. leaf_type=needleleaved paints pine_floor instead.
    "forest": "forest_floor",
    "wood": "forest_floor",
    "scrub": "forest_floor",
    "heath": "heath",
    "fell": "fell",
    "meadow": "meadow",
    # Bare ground. Lantmäteriet's Glaciär arrives as bare_rock: vanilla has
    # no snow or ice surface.
    "bare_rock": "rock",
    "scree": "rock",
    "quarry": "rock",
    "beach": "sand",
    "sand": "sand",
    # Water features that are land cover rather than water.
    "wetland": "wetland",
    # The sea itself is not painted (it is under water); its shore gets the
    # sand ring. Listed so the inventory knows the type is handled.
    "coastline": "sand",
    # #394 C2: Jordbruksverket fields (Sweden). A parcel decides over its
    # block, a block over Marktäcke/OSM (FIELD_LEVELS); the grass classes are
    # below, and take the field away from the crop surfaces.
    **{field_type(level, "crop"): "crop" for level in FIELD_LEVELS},
    **{field_type(level, "row_crop"): "row_crop" for level in FIELD_LEVELS},
}

# Fetched, and painted as the base grass (Grass_01) on purpose.
LAND_COVER_GRASS: frozenset[str] = frozenset({
    # Built-up land is not painted as asphalt (#55); its roads are.
    "residential", "industrial", "commercial", "retail", "military",
    # Mown grass: Grass_01 is the short lawn grass.
    "park", "garden", "pitch", "playground", "golf_course",
    "cemetery", "recreation_ground",
    # Rows of vines on grass; no vanilla vineyard surface.
    "vineyard",
    # OSM grassland and Lantmäteriet "Öppen mark" (2640), which covers much
    # of a Swedish map: the base grass, not the meadow grass (owner).
    "grassland",
    # #394 C2: ley, fallow, pasture, meadow parcels, pasture blocks and the
    # meadow inventory: the base grass (owner), not the meadow grass.
    *(field_type(level, "grass") for level in FIELD_LEVELS),
})


def land_cover_types_for(surface: str) -> list[str]:
    """The land-cover types that paint ``surface``, sorted."""
    return sorted(t for t, s in LAND_COVER_SURFACES.items() if s == surface)
