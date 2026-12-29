"""Surface classes for Enfusion masks, and which land cover paints which."""

from config.jordbruksverket import FIELD_LEVELS, field_type
from config.sites import (
    GOLF_SURFACES,
    PARKING_DEFAULT_SURFACE,
    PEDESTRIAN_AREA_DEFAULT_SURFACE,
    PEDESTRIAN_AREA_TYPE,
    PITCH_DEFAULT_SURFACE,
    SITE_TYPES,
    TRACK_DEFAULT_SURFACE,
)

SURFACE_CLASSES: dict[str, dict] = {
    "asphalt":      {"color": 128, "description": "Paved roads and urban areas"},
    "gravel":       {"color": 160, "description": "Gravel roads and paths"},
    "crop":         {"color": 145, "description": "Crop fields: standing wheat"},
    # #394 C2
    "row_crop":     {"color": 150, "description": "Stubble: row crops, vegetables, orchards, energy wood, and the cut grain fields (#450)"},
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
    "fell":         {"color": 120, "description": "Fell, dry hillsides, meadows and hay fields (MountainGrass_01, the tallest grass)"},
    "meadow":       {"color": 105, "description": "Tall-grass patches (Grass_03): taller grass than the base"},
    # #750
    "clearing":     {"color": 115, "description": "Fresh clear-cuts: brown ground"},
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
# Materials (owner, 2026-12-12): wetland Grass_03, meadow MountainGrass_01 (#543; Grass_03 in #449), fell and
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
    # #543: a mapped meadow (slåtteräng) is the tallest base-game grass,
    # MountainGrass_01 (0.7 m), like ley and meadow parcels.
    "meadow": "fell",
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
    # #565: golf course parts, car parks, pitches and tracks. Painted by
    # services.sites.site_surface, hard-edged like a yard (a 12 m bunker is
    # sand at full weight), not by the soft-edged land-cover path above; the
    # surface here is the one they paint without a ``surface`` or ``sport``
    # tag. A pitch was base grass before #565.
    **GOLF_SURFACES,
    "parking": PARKING_DEFAULT_SURFACE,
    "pitch": PITCH_DEFAULT_SURFACE,
    "track": TRACK_DEFAULT_SURFACE,
    # #584: a pedestrian square.
    PEDESTRIAN_AREA_TYPE: PEDESTRIAN_AREA_DEFAULT_SURFACE,
}

# Fetched, and painted as the base grass (Grass_02 since #428) on purpose.
LAND_COVER_GRASS: frozenset[str] = frozenset({
    # Built-up land is not painted as asphalt (#55); its roads are.
    "residential", "industrial", "commercial", "retail", "military",
    # Mown grass. The lawn surface (#428) is painted round houses only, not
    # from land use: a whole park or garden polygon is the base grass.
    # #606: a golf course is the exception: what its mapped parts leave of
    # it is painted lawn (config.sites.GOLF_COURSE_TYPE). Listed here so no
    # grass patch reaches it.
    "park", "garden", "playground", "golf_course",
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
# A building tagged only ``building=yes`` (and a type the table does not
# know; ``semidetached_house`` and ``terrace`` are houses since #564) gets the lawn when the
# base game's size ladder makes it a house (owner, 2026-12-13): on OSM maps
# these are 48-100 % of the buildings. See services.building_yards.
#
# A lawn or a yard is full weight to its reach and fades to nothing over
# YARD_EDGE_M beyond.
YARD_EDGE_M = 2.0

# #549 (owner 2026-12-16): a gravel bed under every building and
# BUILDING_BED_M round its walls, as round a slab foundation, so no grass
# stands against a wall or comes up through a floor. Painted into the gravel
# mask: Pebbles_01, the one base-game gravel with no clutter at all (its
# .emat has no ClutterConfig; Pebbles_02 has a clutter set). The lawn
# (#428) starts outside the bed. A building with an asphalt or dirt yard
# keeps its yard: that ground is bare already. The masks are drawn with every
# cell an outline touches, so on a 2 m mask the strip is one or two cells:
# every cell a wall crosses is gravel.
BUILDING_BED_M = 0.75

# #861: round every building the forest floor gives way to the map's grass,
# this far from the walls (each building its own reach in the range, the same
# every run). Only the forest floor: a yard, a lawn, a field or a road keeps
# its own surface, and the trees past TALL_TREE_BUILDING_CLEARANCE_M stay.
FOREST_CLEARING_M: tuple[float, float] = (8.0, 10.0)


# ---------------------------------------------------------------------------
# #449: grass varied by place. Owner, 2026-12-13, from the census of Everon's
# and Arland's open land (TMAT, 2 m): one grass carpet (Grass_03, ~70 %)
# with Grass_02 patches of 0.2-2.3 ha (area-weighted p25-p75, 12-17 %), and
# 60 % of the open 66 m blocks holding two grass kinds. Ours keeps Grass_02
# as the base (#428) and varies it three ways, none of them a new mask:
#
# * patches of tall grass (the meadow surface, Grass_03) over
#   GRASS_PATCH_SHARE of the open base grass, placed by seeded noise in
#   metres so the same input gives the same map;
# * meadow, slåtteräng and ley paint the fell surface (MountainGrass_01,
#   0.7 m, the tallest base-game grass; #543, was the meadow surface), so a
#   hay field stands clearly above the grazed grass. Pasture keeps the base:
#   TALL_GRASS_CROP_GROUPS in config.jordbruksverket;
# * dry sunny hillsides, open grass facing south on slopes from
#   DRY_SLOPE_DEG up, paint the fell surface (MountainGrass_01, 0.7 m dry
#   grass with flowers). Rock takes over from 25 degrees as before.
#
# Neither the patches nor the dry slopes reach the grass that is grass on
# purpose: built-up land, parks and the other LAND_COVER_GRASS types, pasture,
# and airfields. The dry slopes skip the road bed's own earthworks (#434).
# ---------------------------------------------------------------------------
GRASS_PATCH_SHARE = 0.30
# The noise: two octaves of value noise, lattice spacing in metres, the
# second at GRASS_PATCH_DETAIL_WEIGHT of the first. Sized so the patches come
# out at vanilla's sizes: on open ground 0.38 / 0.98 / 1.70 ha (area-weighted
# p25 / median / p75) against Everon's 0.30 / 1.05 / 2.31 and Arland's
# 0.18 / 0.60 / 1.45 (test_grass_variety measures them).
GRASS_PATCH_WAVELENGTH_M = 35.0
GRASS_PATCH_DETAIL_M = 14.0
GRASS_PATCH_DETAIL_WEIGHT = 0.4
# A patch fades into the base grass over this many metres.
GRASS_PATCH_EDGE_M = 6.0
GRASS_PATCH_SEED = "grass-patches-449"
# Dry slopes: the slope where they start (full weight DRY_SLOPE_RAMP_DEG
# later), and how squarely the ground must face south: the cosine of the
# angle between the downhill direction and due south, from no weight to full
# weight (0.5 = 60 degrees off south, 0.75 = 41 degrees off).
DRY_SLOPE_DEG = 12.0
DRY_SLOPE_RAMP_DEG = 2.0
DRY_SLOPE_FACING_COS = (0.5, 0.75)
# The ground is smoothed this much (sigma, metres) before its slope and
# facing are read, so a 2 m DEM's micro-relief does not speckle the hillside.
DRY_SLOPE_SMOOTH_M = 8.0
# The grass that is grass on purpose, which neither the patches nor the dry
# slopes reach: LAND_COVER_GRASS but the open grassland (OSM grassland and
# Lantmäteriet Öppen mark), which is the open land they are for. Airfields
# (aeroway=aerodrome) are kept out too.
# #565: nor the golf course parts, car parks and sports grounds, which paint
# surfaces of their own.
GRASS_VARIETY_EXCLUDED: frozenset[str] = (LAND_COVER_GRASS - {"grassland"}) | SITE_TYPES


# ---------------------------------------------------------------------------
# #450: the crop varied between fields. The base game has two crop plants:
# standing wheat (Crop_Field_01, cp_wheat_01, 0.6 m + up to 0.3 m) and cut
# stubble (Crop_Field_02, cp_wheat_cut_01, 0.2 m), and no other cereal or
# height. Owner, 2026-12-13: each cereal, oilseed or pulse field (and each OSM
# or Marktäcke farmland polygon) is standing or cut, CROP_CUT_SHARE of them
# cut, chosen per field by a sha256 of its id (services.crop_stage). A cut
# field paints the row_crop surface, Crop_Field_02; row crops stay stubble.
# ---------------------------------------------------------------------------
CROP_CUT_SHARE = 0.30
CROP_STAGE_SEED = "crop-stage-450"
# #481: a field paints its surface at full weight, and the engine draws the
# wheat in proportion to the weight (captured: 0.7 short and sparse, 1.0 tall
# like Everon). #543 (owner, 2026-12-16: "a varied landscape that looks
# realistic"): every standing field is tall, at full weight. The medium stage
# of 2026-12-14 (weight 0.85) is gone: next to a tall field it could not be
# told apart, and it kept a fifth of the wheat below Everon's. Cut stubble
# stays on CROP_CUT_SHARE of the fields, the same fields as before.
#
# A field's edge fades over CROP_EDGE_PX (2 m px) into the grass round it.
# It was 8 px, 16 m: the outer strip of every field had thin, low wheat, and
# only 48 % of ESOK3's wheat texels were at full weight against Everon's 97 %
# (#543, measured from the game's tiles). The field margin (#430) still puts
# the grass strip between a field and a forest or a road.
CROP_EDGE_PX = 3
# The land-use types a field's stage applies to: the fields, not a farmyard,
# allotments or an orchard.
CROP_STAGE_LAND_USE: frozenset[str] = frozenset({"farmland"})


# --- Bedrock on cliffs (#878) -------------------------------------------------
#
# A natural wall is ground that is steep in the source elevation, before the
# pipeline carves, fills or levels anything, and part of a real height
# difference: at least NATURAL_WALL_RELIEF_M within NATURAL_WALL_WINDOW_M.
# Measured on Garphyttan and Ugglarp (1 m lidar, 2026-12-29): 97 % of the faces
# of 35 degrees or more pass; a ditch, a dug pond's bank or a road's shoulder
# (2-5 m) does not.
NATURAL_WALL_RELIEF_M = 6.0
NATURAL_WALL_WINDOW_M = 16.0
# A block with this many faces of rock ground (48 m2 at 2 m) holds a real
# cliff, and the block merge takes out another land cover before its rock.
CLIFF_BLOCK_MIN_FACES = 12

# Bedrock need not be a wall. A source of mapped rock, from any country, gives
# its polygons one of these classes (``osm_data["exposed_rock"]``, property
# ``rock_class``), and the class says how much of the ground is painted rock:
#
#   exposed     the outline is the rock itself (OSM bare_rock and scree, read
#               from the land cover): all of it
#   outcrops    rock in the day drawn at a small scale, with soil and trees
#               between (Lantmäteriet Topografi 50, Berg i dagen)
#   shallow     a soil map's bedrock with no soil cover mapped on it
#   thin_cover  a soil map's bedrock under a mapped thin cover
#
# A share under 1 is laid as patches where the ground is convex and steep
# (services.exposed_rock). The shares are chosen by eye in the hand trial on
# Garphyttan (2026-12-29), not measured.
EXPOSED_ROCK_SHARE: dict[str, float] = {
    "exposed": 1.0, "outcrops": 0.5, "shallow": 0.38, "thin_cover": 0.12,
}
# The classes a full terrain block keeps, like a cliff; the others give way to
# what the block holds already.
EXPOSED_ROCK_KEPT = ("exposed", "outcrops")
# The class of Topografi 50's Berg i dagen.
BERG_I_DAGEN_ROCK_CLASS = "outcrops"
# No patch this near a building; nor on a lawn, a yard, a field or a wetland,
# whatever the source says.
OUTCROP_BUILDING_CLEAR_M = 10.0
# How a patch finds its place: the height over the ground round it (between
# two smoothings, metres), the slope (degrees) and an irregular noise.
OUTCROP_FINE_M = 2.0
OUTCROP_COARSE_M = 16.0
OUTCROP_CONVEX_WEIGHT = 0.7           # per metre
OUTCROP_CONVEX_RANGE_M = (-2.0, 3.0)
OUTCROP_SLOPE_WEIGHT = 1.0 / 18.0     # per degree
OUTCROP_NOISE_WEIGHT = 1.6            # over the noise's whole range
OUTCROP_NOISE_WAVELENGTHS_M = ((24.0, 0.65), (8.0, 0.35))
OUTCROP_EDGE = 0.25                   # half the soft edge, in the same score
