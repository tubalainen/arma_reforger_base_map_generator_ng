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
    # #428
    "lawn":         {"color": 95, "description": "Lawn round the houses"},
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

# Fetched, and painted as the base grass (Grass_02 since #428) on purpose.
LAND_COVER_GRASS: frozenset[str] = frozenset({
    # Built-up land is not painted as asphalt (#55); its roads are.
    "residential", "industrial", "commercial", "retail", "military",
    # Mown grass. The lawn surface (#428) is painted round houses only, not
    # from land use: a whole park or garden polygon is the base grass.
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


# ---------------------------------------------------------------------------
# #430: the grass strip between a crop field and a forest edge or a road.
#
# A cultivated field never reaches the trees or the road: there is always a
# strip of grass between (owner, 2026-12-12). Measured on Hammarö, Uppsala
# and Söderslätt (2026-12-13): Jordbruksverket's crop parcels meet the
# Marktäcke forest outline at about 0 m (medians +0.8 and -0.6 m), so the
# sources cannot give the forest width; the parcels stop a median 1.3-5.9 m
# past the built road edge. Owner's numbers, 2026-12-13:
#
# * forest: 4 m of grass from the forest outline (the trunk line). The
#   forest-edge shrubs (#392) stay inside it where the open ground is a field.
# * road: no crop on the road's level bed and its ditch (#332), and 2 m of
#   grass beyond them; a road without a ditch gets the 2 m from its bed.
# * the strip is the base grass (Grass_02 since #428), the complement of the masks, so
#   it adds no surface to a block (5 per block).
# * every crop field, whatever its source; a field that would lose more than
#   FIELD_MARGIN_MAX_LOSS of its area keeps its outline, so a narrow parcel
#   does not vanish.
# ---------------------------------------------------------------------------
FIELD_MARGIN_FOREST_M = 4.0
FIELD_MARGIN_ROAD_M = 2.0
FIELD_MARGIN_MAX_LOSS = 0.5
# Only a field this big is kept whole. Smaller patches of crop are specks the
# rasterising leaves between outlines (1708 of 1864 crop patches on Hammarö
# were under 100 m2); in the strip they turn to grass like the rest of it.
FIELD_MARGIN_MIN_FIELD_M2 = 500.0

# ---------------------------------------------------------------------------
# #453: the grass verge of a road through a forest.
#
# The forest and pine floor used to run right up to the road edge. With the
# trees kept off the road, that bare floor read as a wide band of pale orange
# dirt with heather beside every forest road (owner's E2E on ESOK,
# 2026-12-13), and the 2-3 m median between two carriageways looked like a
# dark trench. Owner's choice, 2026-12-13: the same zone a crop field keeps
# off (#430: the built road, its level bed, its ditch where it has one, and
# FIELD_MARGIN_ROAD_M) is grass in a forest too.
#
# A road built narrower than ROAD_VERGE_MIN_BUILT_WIDTH_M (the 1.75 m trails
# a footway, a path or a narrow track is built with) runs through the forest
# floor without a verge. Otherwise every path would cut a lane of grass
# 10-20 m wide through the forest.
# Owner, 2026-12-13: no verge on trails (143 of ESOK's 274 splines).
# ---------------------------------------------------------------------------
ROAD_VERGE_MIN_BUILT_WIDTH_M = 2.0


# ---------------------------------------------------------------------------
# #428: the ground round a building. Owner, 2026-12-13, from the census of
# Everon's and Arland's buildings against their terrain surfaces (the share of
# the ground near the walls, against 35-60 m away):
#
# * houses (and farmhouses and apartments): a lawn of Grass_01 reaching
#   LAWN_REACH_M from the walls, its own reach per house, seeded by the
#   building so the same input gives the same map. Grass_01 was 26 % of the
#   ground within 6 m of a vanilla house, 18 % at 10-15 m, near background
#   past 15 m. Sheds and outbuildings get none of their own.
# * commercial: asphalt to 10 m (31 % vs 4 %); industrial: asphalt to 8 m
#   (asphalt 23 % + dirt 17 % vs 12 %); garages: asphalt to 4 m (25 %);
#   barns: a dirt apron to 3 m (16 % vs 8 %). Churches and civic: nothing.
#
# The yard belongs to the building (#55: no land-use polygon is painted as
# asphalt). A road keeps its own surface through a yard, water is never
# painted, an asphalt or dirt yard wins over a neighbour's lawn, and both win
# over the land cover (forest floor, crop, meadow...).
# ---------------------------------------------------------------------------
LAWN_CATEGORIES: frozenset[str] = frozenset({
    "Building_House", "Building_Residential", "Building_Farmhouse", "Building_Apartments",
})
LAWN_REACH_M: tuple[float, float] = (5.0, 12.0)
# Building category -> (surface, reach from the walls in metres).
YARD_SURFACES: dict[str, tuple[str, float]] = {
    "Building_Commercial": ("asphalt", 10.0),
    "Building_Industrial": ("asphalt", 8.0),
    "Building_Garage": ("asphalt", 4.0),
    "Building_Barn": ("dirt", 3.0),
}
# A building tagged only ``building=yes`` (and the types the table does not
# know, such as ``semidetached_house`` and ``terrace``) gets the lawn when the
# base game's size ladder makes it a house (owner, 2026-12-13): on OSM maps
# these are 48-100 % of the buildings. See services.building_yards.
#
# A lawn or a yard is full weight to its reach and fades to nothing over
# YARD_EDGE_M beyond.
YARD_EDGE_M = 2.0
