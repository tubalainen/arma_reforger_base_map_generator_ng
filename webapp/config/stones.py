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
# Bare rock and scree: more of the large stones and the flat clusters.
_ROCK_KINDS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 25.0, 0.6, 1.25),
    _k("GraniteStone_01", 15.0, 0.6, 1.1),
    _k("Granite_Boulder_01", 12.0, 0.8, 1.15),
    _k("Granite_Boulder_02", 12.0, 0.8, 1.15),
    _k("Granite_Cluster_01", 12.0, 0.6, 1.0),
    _k("Granite_Cluster_02", 12.0, 0.6, 1.0),
    _k("Granite_Cluster_03", 12.0, 0.6, 1.0),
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
    "rock": StoneRecipe(100.0, _ROCK_KINDS),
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

# Above this many stones on one map the Blockig mark zones are thinned first,
# then every class by one factor, and the run says so (owner, 2026-12-13).
STONE_MAX_OBJECTS = 250_000

# The class raster's cell: the terrain's own 2 m cell, coarser on a terrain
# wider than this many cells (memory).
STONE_RASTER_MAX_CELLS = 8192

# --- Rock groups (forest decoration phase 3, 2026-12-15) --------------------
#
# A boulder with stones round it, where a boulder is mapped (OSM natural=stone;
# Lantmäteriet has no boulder points, see config.user_geodata) and by rule
# inside Blockig mark and on steep forest slopes. Part of stones.layer: the
# same class code machinery, the same cap, the same tree keep-off.
#
# Measured on Arland (census 2026-12-15, 2 232 Granite_Boulder_01/02):
#   rocks within 6 m of a boulder p10/50/90 0/2/4 (19 % none), within 10 m
#   1/3/8; neighbours 2.2/4.5/7.4 m away (p10/50/90); within 8 m they are
#   GraniteStone_03 49 %, Granite_Boulder_02 19 %, GraniteStone_02 13 %,
#   GraniteStone_01 9 %, Granite_Boulder_01 9 %; ForestCluster almost never.
#   Boulder scale 0.83/1.03/1.13, GraniteStone scale 0.52/0.94/1.19.
#   Boulder_02 : Boulder_01 = 70 : 30. Eden's boulders stand alone.
# The owner asked for *larger* rock groups than the scattered stones, so the
# group takes Arland's upper half (3-6 others within 7 m, p50 to p90), its mix
# and scales; the ForestCluster share is the brief's, kept small. Starting
# values, set by eye at street level (gate G2).

ROCK_GROUP_CLASS = "group"            # its code in STONE_CLASS_CODES
ROCK_GROUP_CENTRE: tuple[StoneKind, ...] = (
    _k("Granite_Boulder_02", 70.0, 0.83, 1.13),
    _k("Granite_Boulder_01", 30.0, 0.83, 1.13),
)
ROCK_GROUP_MEMBERS: tuple[StoneKind, ...] = (
    _k("GraniteStone_03", 45.0, 0.55, 1.19),
    _k("Granite_Boulder_02", 15.0, 0.70, 1.05),
    _k("GraniteStone_02", 12.0, 0.55, 1.19),
    _k("GraniteStone_01", 9.0, 0.45, 1.0),
    _k("Granite_Boulder_01", 7.0, 0.70, 1.05),
    _k("Granite_ForestCluster_02", 7.0, 0.71, 0.96),
    _k("Granite_ForestCluster_01", 5.0, 0.73, 1.05),
)
ROCK_GROUP_MEMBERS_MIN = 3
ROCK_GROUP_MEMBERS_MAX = 6
# Members lie this far from the centre (Arland p10 2.2 m, p90 7.4 m) ...
ROCK_GROUP_RADIUS_MIN_M = 2.2
ROCK_GROUP_RADIUS_MAX_M = 7.0
# ... and their centres this far apart, as a share of the two radii (the
# radius is half the box's diagonal, wider than the rock), at least the
# stones' own spacing.
ROCK_GROUP_MEMBER_GAP_SHARE = 0.6
ROCK_GROUP_TRIES = 12

# By rule, groups per hectare (provisional, owner to set by eye):
# Blockig mark ("blocks over about 1 m, at least 5 per 100 m2") already gets
# 500 scattered stones/ha; the groups add the big ones.
ROCK_GROUP_BLOCKIG_PER_HA = 2.0
# Steep forest: slope of the ground smoothed over ROCK_GROUP_SLOPE_SMOOTH_M
# (gaussian sigma), so a ditch wall or a road cut is not a slope. ESOK2
# (5 km, Värmland): 38 ha of its 1 410 ha of forest is >= 15 deg (sigma 4 m),
# 84 ha unsmoothed (ditches).
ROCK_GROUP_STEEP_PER_HA = 2.0
ROCK_GROUP_STEEP_DEG = 15.0
ROCK_GROUP_SLOPE_SMOOTH_M = 4.0
# The forest classes the slope rule applies to.
ROCK_GROUP_STEEP_CLASSES: tuple[str, ...] = (
    "forest_coniferous", "forest_deciduous", "forest_mixed",
)
# Groups may take at most this share of STONE_MAX_OBJECTS; above it the rule
# groups are thinned (mapped ones are kept).
ROCK_GROUP_MAX_SHARE = 0.5
