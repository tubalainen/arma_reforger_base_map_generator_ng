"""Scattered stones in nature, by land class (issue #422).

Where (owner, 2026-12-12 and 2026-12-13): forest, fell, heath, scrub, bare rock
and scree, uncultivated grass (pasture, meadow, fallow, semi-natural grassland,
Lantmäteriet Öppen mark, OSM grassland and meadow, WorldCover grassland), and a
band along the shores of the sea and of lakes. Densest inside Lantmäteriet's
``Blockig mark`` where the operator supplied the file. None on cropland
(crop, row_crop), on ley or on arable land under permanent grass, nor on
built-up land, gardens, pitches and the like; none on roads, buildings,
water, railways and landmarks (the clear ground the trees keep off).

Numbers:
* Forest: measured. The base game's forest generators, built headless on the
  Lillehammer test map (35 ha, 94 polygons, Workbench 1.9.0.42, #308), scatter
  granite stones at 10.9 (FG_Forest_Spruce_Pine_Mix_50), 4.8 (FG_Forest_Birch)
  and 20.6 (FG_Forest_Pioneer_BirchSpruce1) per hectare: the three generators
  the app writes for coniferous, deciduous and mixed forest. The mix and the
  scale ranges (5th to 95th percentile) are that bake's, pooled. The app
  writes twice those densities (owner, E2E of v1.38.0, #451).
* Everything else: the owner's provisional numbers (2026-12-13), to be checked
  against the stones of the base game's own maps.

Prefab facts (class, box, RELATIVE_Y): the Workbench prefab probe, never from
memory. Paths and GUIDs: the game's resourceDatabase.rdb (1.9), checked by
tests/test_vanilla_resources.py.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.jordbruksverket import FIELD_LEVELS, field_type

STONE_ENTITY_CLASS = "SCR_IndestructibleEnvironmentalEntity"


@dataclass(frozen=True)
class StonePrefab:
    path: str
    guid: str
    # Half the diagonal of the measured box on the ground (X, Z) at scale 1:
    # the radius the stone may reach whichever way it is turned.
    radius_m: float
    # Height of the measured box at scale 1.
    height_m: float
    # coords Y is a height above the terrain (EntityFlags.RELATIVE_Y).
    relative_y: bool
    # A group of rocks modelled standing up (a cluster, a boulder): turned
    # about the vertical only, leaned a little. A single stone is turned
    # every way, as the engine's forests do.
    upright: bool
    cls: str = STONE_ENTITY_CLASS

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


@dataclass(frozen=True)
class StoneKind:
    prefab: str          # key of STONE_PREFABS
    weight: float        # share, percent
    scale_min: float
    scale_max: float


@dataclass(frozen=True)
class StoneRecipe:
    per_ha: float
    kinds: tuple[StoneKind, ...]


_G = "Prefabs/Rocks/Granite/"

# Measured 2026-12-13 by the Workbench prefab probe on Arland (game 1.9.0.42):
# radius = half the larger side of the prefab's own box, height = its top above
# the origin, every one RELATIVE_Y (coords Y is the height above the terrain).
# upright: Arland stands it within a few degrees of vertical (beach stones and
# clusters, tilt p95 6-20 deg); the rest lie at any angle (tilt p50 38-89 deg).
# Left out: GraniteSurfaceStone_01-04, rock slabs 12-21 m across that are NOT
# RELATIVE_Y (absolute height) and that Arland sinks 2-3 m into the ground.
def _p(name: str, guid: str, radius: float, height: float, upright: bool) -> StonePrefab:
    return StonePrefab(path=_G + name + ".et", guid=guid, radius_m=radius, height_m=height,
                       relative_y=True, upright=upright)


STONE_PREFABS: dict[str, StonePrefab] = {
    "GraniteStone_01": _p("GraniteStone_01", "038844285FEE0D7A", 1.44, 0.97, False),
    "GraniteStone_02": _p("GraniteStone_02", "6FDC70C8E32A8254", 0.71, 0.66, False),
    "GraniteStone_03": _p("GraniteStone_03", "8A403C31EFCF153F", 0.90, 0.98, False),
    "Granite_ForestStone_01": _p("Granite_ForestStone_01", "FF676E917668C455", 1.95, 1.76, False),
    "Granite_ForestStone_02": _p("Granite_ForestStone_02", "93335A71CAAC4B7B", 1.97, 1.54, False),
    "Granite_ForestStone_03": _p("Granite_ForestStone_03", "76AF1688C649DC10", 1.90, 1.34, False),
    "Granite_ForestCluster_01": _p("Granite_ForestCluster_01", "28B3BD910DA69CD5", 2.66, 0.73, True),
    "Granite_ForestCluster_02": _p("Granite_ForestCluster_02", "44E78971B16213FB", 3.59, 0.58, True),
    "Granite_BeachStone_01": _p("Granite_BeachStone_01", "07FBB9A2F51332E4", 1.95, 1.76, True),
    "Granite_BeachStone_02": _p("Granite_BeachStone_02", "6BAF8D4249D7BDCA", 1.97, 1.54, True),
    "Granite_BeachStone_03": _p("Granite_BeachStone_03", "8E33C1BB45322AA1", 1.90, 1.34, True),
    "Granite_BeachCluster_01": _p("Granite_BeachCluster_01", "45BE489A63A25CA6", 2.66, 0.73, True),
    "Granite_BeachCluster_02": _p("Granite_BeachCluster_02", "29EA7C7ADF66D388", 3.59, 0.58, True),
    "Granite_Boulder_01": _p("Granite_Boulder_01", "735E970ACBB1B473", 1.95, 2.73, False),
    "Granite_Boulder_02": _p("Granite_Boulder_02", "1F0AA3EA77753B5D", 1.80, 2.32, False),
    "Granite_Cluster_01": _p("Granite_Cluster_01", "450AAF1BC197F8C9", 1.81, 0.29, True),
    "Granite_Cluster_02": _p("Granite_Cluster_02", "295E9BFB7D5377E7", 2.17, 0.31, True),
    "Granite_Cluster_03": _p("Granite_Cluster_03", "CCC2D70271B6E08C", 1.43, 0.19, True),
}


def _k(prefab: str, weight: float, lo: float, hi: float) -> StoneKind:
    return StoneKind(prefab, weight, lo, hi)


# The engine's forest stones (#308 bake, pooled over its eight generators):
# share and 5th to 95th percentile of scale.
_FOREST_KINDS: tuple[StoneKind, ...] = (
    _k("GraniteStone_01", 38.8, 0.24, 1.15),
    _k("GraniteStone_03", 26.3, 0.57, 1.14),
    _k("Granite_ForestStone_01", 9.2, 0.24, 0.95),
    _k("Granite_ForestCluster_02", 9.2, 0.71, 0.96),
    _k("Granite_ForestStone_02", 7.1, 0.26, 1.02),
    _k("Granite_ForestStone_03", 5.3, 0.30, 0.99),
    _k("GraniteStone_02", 3.3, 0.55, 1.04),
    _k("Granite_ForestCluster_01", 0.9, 0.73, 1.05),
)
# Open land, fell and grass: Arland's stones on open ground above the shore
# (census 2026-12-13, the small ones), scale 5th to 95th percentile there.
_OPEN_KINDS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 40.0, 0.77, 1.25),
    _k("Granite_Boulder_02", 14.0, 0.78, 1.15),
    _k("GraniteStone_02", 13.0, 0.88, 1.20),
    _k("GraniteStone_01", 9.0, 0.71, 0.99),
    _k("Granite_Boulder_01", 6.0, 0.81, 1.13),
    _k("Granite_Cluster_01", 6.0, 0.6, 1.0),
    _k("Granite_Cluster_02", 6.0, 0.6, 1.0),
    _k("Granite_Cluster_03", 6.0, 0.6, 1.0),
)
# Bare rock and scree: Arland's stones within 24 m of exposed rock
# (2026-12-15), without its boulders (the rock groups bring those): GraniteStone_03
# 42 %, GraniteStone_02 18 %, GraniteStone_01 15 %; scales round its boulders.
_ROCK_KINDS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 56.0, 0.78, 1.24),
    _k("GraniteStone_02", 24.0, 0.87, 1.23),
    _k("GraniteStone_01", 20.0, 0.53, 0.99),
)
_GRASS_KINDS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 40.0, 0.77, 1.25),
    _k("GraniteStone_01", 25.0, 0.5, 0.99),
    _k("GraniteStone_02", 15.0, 0.88, 1.20),
    _k("Granite_Boulder_02", 12.0, 0.78, 1.15),
    _k("Granite_Boulder_01", 8.0, 0.81, 1.13),
)
# Arland's shore (terrain at most 3 m above the sea), share and scale there.
_SHORE_KINDS: tuple[StoneKind, ...] = (
    _k("Granite_BeachCluster_02", 50.0, 0.26, 1.14),
    _k("Granite_BeachCluster_01", 15.0, 0.63, 1.19),
    _k("Granite_BeachStone_01", 14.0, 0.23, 1.15),
    _k("Granite_BeachStone_03", 6.5, 0.54, 1.16),
    _k("Granite_BeachStone_02", 6.0, 0.62, 1.16),
    _k("GraniteStone_03", 4.5, 0.71, 1.23),
    _k("Granite_Boulder_02", 2.0, 0.79, 1.14),
    _k("GraniteStone_01", 2.0, 0.26, 1.08),
)
# Blockig mark: "blocks over about 1 m across" (Lantmäteriet's definition).
_BLOCKIG_KINDS: tuple[StoneKind, ...] = (
    _k("Granite_Boulder_01", 20.0, 0.4, 1.0),
    _k("Granite_Boulder_02", 20.0, 0.4, 1.0),
    _k("Granite_Cluster_01", 10.0, 0.5, 1.0),
    _k("Granite_Cluster_02", 10.0, 0.5, 1.0),
    _k("Granite_Cluster_03", 10.0, 0.5, 1.0),
    _k("GraniteStone_01", 15.0, 0.9, 1.3),
    _k("GraniteStone_03", 15.0, 0.9, 1.3),
)

# class name -> what it is scattered with (owner 2026-12-13: the forest as the
# engine does it, the rest provisional, adjusted to Arland where it differs a
# lot). Arland, census 2026-12-13: about 24 small stones per ha of forest and
# about 2 per ha of open land, in line with these. Its shore (~27 km) holds
# ~240 stones per km above the water, ~200 in shallow water (to 2 m deep) and
# ~210 deeper; the band here (8 m of land, 2 m of water) takes the first two:
# 400 per ha, ~440 per km (owner 2026-12-13), the same on the sea, lakes and
# rivers drawn as areas.
STONE_RECIPES: dict[str, StoneRecipe] = {
    # Twice the engine bake's 10.9 / 4.8 / 20.6: the owner's E2E of v1.38.0
    # (2026-12-13, #451) asked for double the stones in the forest.
    "forest_coniferous": StoneRecipe(21.8, _FOREST_KINDS),
    "forest_deciduous": StoneRecipe(9.6, _FOREST_KINDS),
    "forest_mixed": StoneRecipe(41.2, _FOREST_KINDS),
    "fell": StoneRecipe(20.0, _OPEN_KINDS),
    # Arland within 24 m of exposed rock: 33-42 stones per ha, ~14 of them in
    # the rock groups there (2026-12-15); the owner's provisional 100 was
    # before that measurement.
    "rock": StoneRecipe(25.0, _ROCK_KINDS),
    "grass": StoneRecipe(3.0, _GRASS_KINDS),
    "shore": StoneRecipe(400.0, _SHORE_KINDS),
    "blockig": StoneRecipe(500.0, _BLOCKIG_KINDS),
}

# --- Land classes ------------------------------------------------------------

# Codes of the class raster. NONE: no stones, and nothing may put any there
# (cropland, ley, built-up land). OPEN: no stones of its own, but the shore
# band and Blockig mark may reach it (unmapped ground, a beach).
STONE_CLASS_CODES: dict[str, int] = {
    "open": 0,
    "grass": 1,
    "forest_coniferous": 2,
    "forest_deciduous": 3,
    "forest_mixed": 4,
    "fell": 5,
    "rock": 6,
    "shore": 7,
    "blockig": 8,
    # Rock groups (phase 3): never painted, a code of their own for counts.
    "group": 9,
    # Stones on ditch banks (#544): never painted, laid along the ditches.
    "ditch_bank": 10,
    "none": 255,
}

# Painted in this order, later over earlier (a meadow inside a forest is a
# meadow, a scree on a fell is rock). Fields, the "no" land and the shore and
# Blockig zones are laid over these in the order the generator documents.
STONE_PAINT_ORDER: tuple[str, ...] = (
    "grass", "forest_coniferous", "forest_deciduous", "forest_mixed", "fell", "rock",
)

# Every land-cover type the fetchers return (config.surfaces' inventory) ->
# its stone class. Forest polygons ("forest", "wood") take their class from
# the forest type (coniferous, deciduous, mixed), as their generator does.
# tests/test_stones.py fails on a type missing here.
STONE_LAND_CLASS: dict[str, str] = {
    # Cropland (owner: no).
    "farmland": "none", "farmyard": "none", "allotments": "none", "orchard": "none",
    "vineyard": "none",
    # Forest.
    "forest": "forest", "wood": "forest",
    # Fell, heath, scrub.
    "scrub": "fell", "heath": "fell", "fell": "fell",
    # Bare ground.
    "bare_rock": "rock", "scree": "rock",
    # A quarry is worked ground, a beach and sand are the shore's.
    "quarry": "none", "beach": "open", "sand": "open",
    # Uncultivated grass (owner 2026-12-13: OSM meadow, OSM grassland and
    # Lantmäteriet Öppen mark, which arrives as grassland).
    "meadow": "grass", "grassland": "grass",
    # Built-up land and mown grass.
    "residential": "none", "industrial": "none", "commercial": "none", "retail": "none",
    "military": "none", "park": "none", "garden": "none", "pitch": "none",
    "playground": "none", "golf_course": "none", "cemetery": "none",
    "recreation_ground": "none",
    # #565: golf course parts (the rough too: no stones on a course), car
    # parks and running tracks.
    "golf_fairway": "none", "golf_green": "none", "golf_tee": "none",
    "golf_rough": "none", "golf_bunker": "none", "parking": "none", "track": "none",
    # #584: a pedestrian square.
    "pedestrian_area": "none",
    # Water features that are land cover. An open mire has no stones; a wooded
    # wetland is planted like the forest around it and keeps its forest class.
    "wetland": "open",
    "coastline": "open",
    # Jordbruksverket fields: decided per parcel and block, see below.
    **{field_type(level, cls): "field"
       for level in FIELD_LEVELS for cls in ("crop", "row_crop", "grass")},
}

# Jordbruksverket: which grass fields get sparse stones. A parcel by its crop
# group, a block by its land type (owner: ley and "Åkermark - permanent
# gräsmark" are arable land, no stones; pasture, meadow and fallow yes).
STONE_FIELD_GROUPS_GRASS: frozenset[str] = frozenset({"pasture", "meadow", "fallow"})
STONE_FIELD_LAND_TYPES_GRASS: frozenset[str] = frozenset({"pasture", "meadow_inventory"})

# The shore band: from this far out in the water to this far up the bank,
# around the sea and standing water (owner, 2026-12-13).
STONE_SHORE_WATER_M = 2.0
STONE_SHORE_LAND_M = 8.0

# --- Placement rules ---------------------------------------------------------

# No two stones closer than this (centre to centre). The engine's forest
# stones: 5 % closer than 1.3 m to the next stone.
STONE_MIN_SPACING_M = 1.2
# A stone keeps this far, beyond its own radius, from the clear ground (the
# road's carriageway, a building's box, a landmark, water outside the shore
# band). The clear ground already carries the trees' clearance.
STONE_CLEARANCE_M = 0.0
# A tree keeps off a stone this big (radius at its scale): small stones lie
# between the trees, as in the engine's forests. It keeps off the stone's core,
# CORE_SHARE of that radius plus the clearance: the radius is half the side of
# the prefab's box, wider than an irregular stone, and the engine's own forests
# stand trees 0.86 m from a stone's centre at the closest (1.28 m p5; forest308
# bake). The whole box kept nearly every tree out of a Blockig block field.
STONE_TREE_KEEP_OFF_RADIUS_M = 1.0
STONE_TREE_CORE_SHARE = 0.6
STONE_TREE_CLEARANCE_M = 0.0
# Upright rocks lean at most this much; single stones are turned every way.
STONE_UPRIGHT_TILT_DEG = 8.0

# Clusters (#529): a Granite_*Cluster_* prefab is one rigid piece of several
# low stones spread over 3-7 m, only 0.2-0.7 m high. Leaned by up to 8 deg
# about the level, one side rose off a sloping ground. On FLODA (24x24 traces
# under each of 100 random clusters' boxes, v1.44.1, lift computed against
# FLODA's own heights, #528/#530): 39 had a
# member stone more than 5 cm above the terrain, 10 more than 0.2 m, up to
# 0.82 m (single stones: 0 of 100). Lying along the ground, as below, the same
# clusters measured in Workbench 3 of 100, none above 0.2 m, at most 0.08 m.
# So a cluster's up axis is the terrain normal, averaged over its own reach,
# and it leans at most STONE_CLUSTER_LEAN_DEG off that.
STONE_GROUND_FOLLOW_PREFABS = frozenset(
    name for name in STONE_PREFABS if "Cluster" in name
)
STONE_CLUSTER_LEAN_DEG = 2.0
# The normal is taken over at least this span (metres) either side.
STONE_GROUND_NORMAL_MIN_M = 1.0

# Above this many stones on one map the Blockig mark zones are thinned first,
# then every class by one factor, and the run says so (owner, 2026-12-13).
STONE_MAX_OBJECTS = 250_000

# The class raster's cell: the terrain's own 2 m cell, coarser on a terrain
# wider than this many cells (memory).
STONE_RASTER_MAX_CELLS = 8192

# --- Rock groups (forest decoration phase 3, 2026-12-15) --------------------
#
# A boulder with stones round it. Part of stones.layer: the same class code
# machinery, the same cap, the same tree keep-off.
#
# Owner (answers on #510, 2026-12-15): "roughly the same as Arland/Everon";
# density and group size measured there, the full measured distribution.
#
# Measured 2026-12-15 (census of every editor entity, Workbench 1.9.0.42, plus
# a 4 m terrain-height grid sampled by ARBMG_TerrainGridPlugin; slope of the
# ground smoothed by a 4 m gaussian on that grid):
# * Everon: its forest rocks are inside forest generators, not editor
#   entities; only 132 boulders on 12 800 ha, none with a stone within 6 m.
#   It cannot be measured for groups. Its hand-placed rock is slabs
#   (GraniteSurfaceStone/GraniteRock_*_Forest, ~1 per ha), not used here.
#   Arland is the reference for everything below.
# * Arland, 2 232 Granite_Boulder_01/02. What sets their density is the
#   distance to exposed rock (Arland models it as cliff and slab objects,
#   GraniteCliff/GraniteRock/SurfaceStone/Cluster_Large, at slopes p50 20 deg),
#   not the slope as such. Boulders per ha, land more than 30 m from water:
#       slope    0-24 m   24-50 m   50-100 m   > 100 m from exposed rock
#       0-5       5.88     2.40      0.86       0.14
#       5-10      6.49     3.66      0.85       0.41
#       10-15     6.83     4.24      1.00       0.14
#       15-20     8.20     3.69      0.22       0.34
#       20+       9.0      5.2       0.6        0.0
#   Forest and open land alike (0-24 m 7.5 / 7.1, 24-50 m 4.1 / 2.7).
# * Steep ground by roads: 6.8 within 15 m of a road, 6.0 at 15-50 m, 6.4
#   beyond: a road cut is any steep ground, no rule of its own.
# * Lake banks: Arland has 4.7 ha of lake (1.7 ha of steep bank), too little
#   to measure; its steep sea cliffs (19.7/ha within 30 m) are slab country.
#   No bank rule: a steep bank is steep ground.
#
# So: exposed rock is mapped bare rock (OSM bare_rock and scree, Lantmäteriet
# Berg i dagen), Blockig mark, and, where nothing is mapped, ground at least
# ROCK_GROUP_OUTCROP_DEG steep (Arland's slabs stand at p50 20 deg). Boulders
# per ha by distance from it, the near band by slope; on the natural land
# classes (forest, fell, grass, rock), never on fields, built-up land or the
# shore band.

ROCK_GROUP_CLASS = "group"            # its code in STONE_CLASS_CODES
ROCK_GROUP_LAND_CLASSES: tuple[str, ...] = (
    "forest_coniferous", "forest_deciduous", "forest_mixed", "fell", "grass", "rock",
)
# Distance bands from exposed rock (m, upper edges) and boulders per ha in
# each; the first band by slope (ROCK_GROUP_NEAR_SLOPE_DEG lower edges).
ROCK_GROUP_DISTANCE_BANDS_M: tuple[float, ...] = (24.0, 50.0, 100.0)
ROCK_GROUP_NEAR_SLOPE_DEG: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0)
ROCK_GROUP_NEAR_BOULDERS_PER_HA: tuple[float, ...] = (5.88, 6.49, 6.83, 8.20, 9.0)
ROCK_GROUP_BAND_BOULDERS_PER_HA: tuple[float, ...] = (3.5, 0.8)   # 24-50, 50-100 m
ROCK_GROUP_FAR_BOULDERS_PER_HA = 0.25                            # beyond 100 m
# Steep ground that stands in for exposed rock where none is mapped.
ROCK_GROUP_OUTCROP_DEG = 20.0
# The slope as measured: the terrain sampled every SAMPLE_M, smoothed by a
# gaussian of SMOOTH_M (ESOK2: 84 ha of its forest >= 15 deg raw, 38 ha
# smoothed by 4 m; a ditch wall or a road-bed fill is not a slope).
ROCK_GROUP_SLOPE_SAMPLE_M = 4.0
ROCK_GROUP_SLOPE_SMOOTH_M = 4.0

# Stones within 6 m of an Arland boulder: how many (n = 2 232; 0 to 10, the
# few above 10 folded in), how far (quantiles of the distance, m), which.
# A boulder among them is itself a centre in the count above, so the centres
# are the boulders divided by 1 + 0.287 x 1.86 (boulder share of the members
# x their mean): ROCK_GROUP_CENTRE_SHARE.
ROCK_GROUP_MEMBER_COUNTS: tuple[int, ...] = (506, 592, 492, 309, 179, 73, 37, 18, 14, 8, 4)
ROCK_GROUP_RADIUS_QUANTILES: tuple[tuple[float, float], ...] = (
    (0.0, 1.5), (0.05, 1.71), (0.10, 1.98), (0.25, 2.51), (0.50, 3.35),
    (0.75, 4.56), (0.90, 5.41), (0.95, 5.70), (1.0, 6.0),
)
ROCK_GROUP_CENTRE_SHARE = 0.65
ROCK_GROUP_CENTRE: tuple[StoneKind, ...] = (
    _k("Granite_Boulder_02", 70.5, 0.79, 1.14),
    _k("Granite_Boulder_01", 29.5, 0.79, 1.14),
)
# ForestCluster, in the first brief, measured ~0 % round Arland's boulders:
# left out.
ROCK_GROUP_MEMBERS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 49.7, 0.78, 1.24),
    _k("Granite_Boulder_02", 19.6, 0.78, 1.14),
    _k("GraniteStone_02", 12.2, 0.87, 1.23),
    _k("Granite_Boulder_01", 9.1, 0.79, 1.15),
    _k("GraniteStone_01", 9.1, 0.53, 0.99),
)
# A mapped boulder (OSM natural=stone) and a named stone (a gazetteer's
# "Jättestenen", owner answer 5) are notable: the large group, Arland's upper
# part (3 to 10 stones within 6 m, p75 and up), the centre at the top of the
# boulder scale.
ROCK_GROUP_LARGE_MIN_MEMBERS = 3
ROCK_GROUP_LARGE_CENTRE_SCALE: tuple[float, float] = (1.05, 1.14)
# Members' centres keep this share of the two radii apart (the radius is half
# the box's diagonal, wider than the rock), at least the stones' own spacing.
ROCK_GROUP_MEMBER_GAP_SHARE = 0.6
ROCK_GROUP_TRIES = 12
# Groups may take at most this share of STONE_MAX_OBJECTS; above it the rule
# groups are thinned (mapped and named ones are kept).
ROCK_GROUP_MAX_SHARE = 0.5
# A named stone this close to an OSM boulder is that boulder.
ROCK_GROUP_NAMED_DEDUPE_M = 30.0

# --- Stones on ditch banks (#544) -------------------------------------------
#
# Owner request 2026-12-16: stones of varied size along the banks of the
# ditches between neighbouring fields (#488) and of the roadside ditches next
# to fields (#332), in sparse clusters: what a farmer lifts off the field and
# drops at its edge. On the bank (the slope between the ditch's bottom and its
# top), never in the bottom, on the field or on the road. Vanilla has no field
# ditch (#488), so nothing to measure: the numbers are provisional.
#
# Where: both banks of a field ditch; the outer (field) bank of a road ditch
# where a crop field lies beyond it. The road's inner bank, between the
# carriageway and the bottom, is left out.
STONE_DITCH_BANK_CLASS = "ditch_bank"      # its code in STONE_CLASS_CODES
# Clusters per 100 m of each bank, and how many stones one holds (1, 2, ...
# stones, weights): about 5 stones per 100 m of bank.
STONE_DITCH_BANK_CLUSTERS_PER_100M = 2.0
# #621 (owner, 2026-12-18: about three times the stones on the banks of the
# ditches and dug watercourses between fields; the road ditches as before).
STONE_FIELD_BANK_CLUSTERS_PER_100M = 6.0
# #620 (owner, 2026-12-18: stones along a stream): on each side of a
# stream's water, from STONE_STREAM_BANK_IN_WATER_M inside the water's edge
# (the shallows) to STONE_STREAM_BANK_PAST_EDGE_M outside it. The water's
# width changes along the stream, so the band is laid out anew every
# STONE_STREAM_BANK_PIECE_POINTS points of the water's line.
STONE_STREAM_BANK_CLUSTERS_PER_100M = 4.0
STONE_STREAM_BANK_IN_WATER_M = 1.2
STONE_STREAM_BANK_PAST_EDGE_M = 0.3
STONE_STREAM_BANK_PIECE_POINTS = 8
STONE_DITCH_BANK_CLUSTER_SIZES: tuple[float, ...] = (25.0, 30.0, 25.0, 12.0, 8.0)
# A cluster's stones lie within this far of its centre along the bank.
STONE_DITCH_BANK_SPREAD_M = 4.0
# Small to medium stones of #422's set, sized to the 3 m bank: a stone's
# core (STONE_TREE_CORE_SHARE of its radius) stays on the bank.
STONE_DITCH_BANK_KINDS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 35.0, 0.5, 1.0),
    _k("GraniteStone_02", 30.0, 0.6, 1.2),
    _k("GraniteStone_01", 25.0, 0.4, 0.8),
    _k("Granite_Cluster_03", 10.0, 0.5, 0.9),
)
# A stone's centre lies from the bottom's edge plus its core up to this far
# past the top of the bank (the field ditch's grass verge is 3 m, the road
# strip's lies beyond): the lip of the bank, never the crop.
STONE_DITCH_BANK_PAST_TOP_M = 0.5
# Built heights: a stone lies between these shares of the way from the
# bottom up to the top beside it, on a ditch at least this deep. Where the
# ground was not cut (a road bed filled it, an entrance crosses it) there
# is no bank and no stone.
STONE_DITCH_BANK_RISE_SHARE: tuple[float, float] = (0.08, 1.1)
STONE_DITCH_BANK_MIN_DEPTH_M = 0.25
# A crop field must lie this far past the road ditch's top (the road side).
STONE_DITCH_BANK_FIELD_PROBE_M = 4.0
# Kept off the pipe ends (#334) and the entrances across a road ditch, as
# the shrub lines are (#480).
STONE_DITCH_BANK_CULVERT_CLEAR_M = 4.0
# At most this share of STONE_MAX_OBJECTS; above it they are thinned.
STONE_DITCH_BANK_MAX_SHARE = 0.1
