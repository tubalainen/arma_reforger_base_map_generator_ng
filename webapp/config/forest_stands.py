"""
How dense a forest is planted, and how that varies over the ground.

The recipes in ``config.forest_trees`` are what the engine's forest generator
placed when it was built headless: 404 to 495 objects per hectare, the same
everywhere. Bohemia's own maps are not left like that. Measured on Arland
(the forest decoration census, 172 665 entities) and Everon (``Eden.wst``,
1.11 M objects), inside forest (at least 100 live trees per hectare in 20 m
cells, smoothed over 60 m), per whole hectare:

    live trees per hectare, mean     Arland 261     Everon 239
    median (10th-90th percentile)    254 (181-348)  228 (181-309)
    variation between hectares (CV)  0.24           0.25
    every object per hectare         about 345      about 290
    bushes per hectare by depth in   85, 60, 37, 30 (0-20, 20-40, 40-60 m,
    from the forest's edge           deeper), the same on both maps

Those means hide what the forests are made of. Everon's are small and
patchy: stands of grown trees with a closed canopy, and between them glades
of young spruce on grass. Per 50 m cell, a stand of grown trees holds 123
medium and grown trees per hectare on average, 208 at the 90th percentile,
and the densest stand 231 (with 284 live trees in all); the glades hold 41.

Planted at the island's mean (250 live trees per hectare everywhere, the
first cut of this module) a Swedish forest, which is forest all the way,
read in Workbench as open woodland on bare needle floor, from the ground
and from the air, where Everon's stands and the generators' own build are
closed (pictures 2026-12-22, #763). So the level here is that of Everon's
stands, not of its mean: the grown and the thinning stand carry about 200
medium and grown trees per hectare, as the raw recipe did, and what is taken
out is mostly the saplings under them.

The owner's rule (2026-12-22): a forest looks natural and alive, not
generated, whatever the size of the map; it need not match the real forest
tree for tree. Density follows the ground (stands, edges, wet and rocky
ground), never the map.

What is measured and what is chosen: the density of a grown stand, the
variation between hectares and the bush profile are measured. The stand
classes, their shares and their make-up are a choice: the felling classes of
Swedish forestry (clear-felled, young, thinning, mature), with fewer young
and clear-felled stands than productive forest land has (a forest here
should read as forest), drawn with the prefabs the recipe already has. No
prefab is added and none is rescaled.

The ground follows the stands (#769): a young and a clear-felled stand stand
on grass, as the glades of young spruce on Everon do, and the grown stands
on the forest floor. On the needle floor a clear-felled stand was a brown
field, from the air and at eye level.
"""

from __future__ import annotations

from dataclasses import dataclass

# Off: every forest is planted at its generator's raw density, uniformly.
FOREST_STANDS = True

# Live trees (not bushes, stumps or fallen trees) per hectare, on average
# over the stands. A recipe that plants more is thinned to it as a whole, its
# bushes and stumps with it; one that plants fewer (birch, brushland, heath)
# is left alone. The spruce recipe plants 481.
FOREST_LIVE_TREES_PER_HA = 350.0


@dataclass(frozen=True)
class StandClass:
    name: str
    # Share of the forest ground in the mosaic; 0 for a class only the
    # ground gives (mapped rock, mapped wooded wetland).
    share: float
    # Objects per hectare relative to the level above.
    density: float
    # A tree's weight in the recipe is multiplied by this, by the growth
    # stage in its prefab name (``t_picea_abies_0sw`` is stage 0, a sapling;
    # ``_3f`` stage 3, a grown tree). The live trees keep their share of the
    # stand's objects; only the mix between the stages moves.
    stage: tuple[float, float, float, float]
    # The same by genus, as it stands in the prefab name; others 1.
    genus: tuple[tuple[str, float], ...] = ()


# In the order the mosaic deals them out. Productive forest land has about
# 3-5 % clear-felled, 25-30 % young, 35-40 % thinning and 30 % final-felling
# forest; the young and the clear-felled share are held lower here (see the
# top of the file).
MATURE, THINNING, YOUNG, CLEARCUT, ROCK, SWAMP = range(6)
STAND_CLASSES: tuple[StandClass, ...] = (
    # Final-felling age: tall trees, few saplings under them.
    StandClass("mature", 0.40, 0.89, (0.5, 0.7, 1.0, 1.4)),
    # Thinning age: the most medium and grown trees per hectare.
    StandClass("thinning", 0.42, 1.04, (0.5, 0.8, 3.0, 1.0)),
    # Young forest: a thicket of small and medium trees, a third more of
    # them, none grown. Of saplings only, and no denser than the rest, it
    # read as open ground with a few plants on it.
    StandClass("young", 0.15, 1.38, (0.5, 1.6, 5.0, 0.0)),
    # Clear-felled: a few seed trees left standing and what has come up.
    StandClass("clearcut", 0.03, 0.09, (1.5, 0.5, 0.0, 1.0)),
    # Pine on bare rock (the map's bare rock polygons).
    StandClass("rock", 0.0, 0.50, (0.8, 1.2, 1.2, 0.6), (("pinus", 3.0), ("picea", 0.3))),
    # Wooded wetland (a mapped wetland that is not an open mire, #316):
    # low pine and birch, thin.
    StandClass("swamp", 0.0, 0.60, (1.2, 1.4, 1.0, 0.3),
               (("pinus", 1.5), ("betula", 3.0), ("picea", 0.4))),
)

# A stand is a cell of a jittered lattice this wide: about 4 hectares each,
# between 1 and 10.
STAND_GRAIN_M = 200.0

# A forest smaller than this has no clear-felled and no young stand: a small
# wood between fields is a wood. Those cells are planted as mature and
# thinning forest there.
STAND_SMALL_FOREST_HA = 3.0
STAND_SMALL_FOREST_AS: dict[int, int] = {CLEARCUT: MATURE, YOUNG: THINNING}

# Within a stand the density drifts by this share either way over
# STAND_CLUMP_GRAIN_M, so that no hectare is quite like the next. With the
# stand classes it gives a variation between hectares of about a fifth
# (tests/test_forest_stands.py holds the figure); Arland and Everon have a
# quarter, with their glades counted.
STAND_CLUMP = 0.45
STAND_CLUMP_GRAIN_M = 90.0

# #769: the stands whose ground is grass, not forest floor: the surface masks
# leave the forest floor out there, and the open grass with its patches of
# tall grass (config.surfaces, #449) takes its place.
STAND_GRASS_CLASSES: tuple[int, ...] = (YOUNG, CLEARCUT)
# The masks read the mosaic on a grid this coarse (the stands are 200 m
# across, the edge of the forest floor is softened anyway); a mask cell
# takes the stand of the grid cell it lies in.
STAND_GROUND_GRID_M = 8.0

# The mosaic is a function of where the ground is in the country's projected
# coordinates and of this number, nothing else: the same hectare is the same
# stand on a 2 km map and on a 32 km one.
STAND_SEED = 0x5F0E57

# What a clear-felled stand gets besides its few trees, per hectare of it:
# the stumps of what was felled, and the raspberry that comes up in the light.
CLEARCUT_STUMPS_PER_HA = 110.0
CLEARCUT_RASPBERRIES_PER_HA = 45.0

# The bushes the decoration adds (config.forest_decor.BUSHES_PER_HA) keep
# their number and move towards the edge: the weight of a bush by its depth
# in from the forest's outline, ``(to this depth in metres, weight)``.
BUSH_DEPTH_WEIGHTS: tuple[tuple[float, float], ...] = (
    (20.0, 3.0), (40.0, 2.0), (60.0, 1.0), (float("inf"), 0.7),
)

# ---------------------------------------------------------------------------
# #750: real clear-cuts and young forest (Sweden)
# ---------------------------------------------------------------------------
# Where two Swedish agencies say what stage a forest is in, their answer takes
# the place of the mosaic's young and clear-felled stands. The mosaic still
# deals mature against thinning, and everything where they have no data (the
# far side of a border) and in every other country. If either service fails,
# the whole map keeps the mosaic.
#
#   clear-felled   a regeneration felling up to FELLED_CLEARCUT_MAX_YEARS ago
#   young          a felling up to FELLED_YOUNG_MAX_YEARS ago, or "temporarily
#                  not forest" in the land cover raster
#   grown          everything else
#
# Checked on two 3 x 3 km areas against orthophotos of spring 2026 and laser
# height (docs in issue #750): ground felled 13-20 years ago has a median
# height of 6.5 m, 21-27 years ago 9 m.
FOREST_REAL_STAGES = True
FELLED_CLEARCUT_MAX_YEARS = 7
FELLED_YOUNG_MAX_YEARS = 20
# A clearing felled this recently has brown ground (the ``clearing`` surface),
# an older one has grass.
FELLED_BARE_MAX_YEARS = 3
# An open patch (clear-felled and young together) smaller than this stays
# grown forest.
REAL_STAGE_MIN_PATCH_HA = 0.5
# No young stand this close to a building: thinned ground round a house is
# "temporarily not forest" to the raster, and would become a thicket.
YOUNG_BUILDING_CLEAR_M = 50.0

# The raster's own cell, on whole tens of metres in EPSG:3006, and how far
# past the map it is read, so that a patch on the edge is measured whole.
STAGE_CELL_M = 10
STAGE_MARGIN_M = 200
STAGE_CRS = "EPSG:3006"
# Raster ground "temporarily not forest" this close to a fresh felling is the
# rim of the same clearing.
STAGE_RIM_CELLS = 2

# Naturvårdsverket, Nationella Marktäckedata (NMD): keyless WMS, CC0. A
# palette GeoTIFF, one colour per class. NMD2023 has no data in much of the
# northern mountain forest; NMD2018, from the same service, has.
NMD_WMS_URL = "https://geodata.naturvardsverket.se/inspire/lc-nmd/wms"
NMD_LAYER = "LC.LandCoverRaster.Bas.2023.v2.x"
NMD_FALLBACK_LAYER = "LC.LandCoverRaster.Bas.2018"
NMD_SOURCE = "Naturvårdsverket NMD"
# The service refuses an image of more than 64 MB at 3 bytes a pixel.
NMD_MAX_SIDE_PX = 4000
# Classes by colour, read back from the service with GetFeatureInfo on
# 2026-12-23. The palette index differs between the layers, and the printed
# colour table of the product description is off by 1-2 steps.
# 118 / 128 "temporärt ej skog" on firm ground / on wetland.
NMD_OPEN_FOREST_COLOURS: tuple[tuple[int, int, int], ...] = ((205, 205, 102), (137, 137, 68))
# 111-117 / 121-127, the grown forest. Read only to know the palette is still
# the one these colours came from.
NMD_GROWN_FOREST_COLOURS: tuple[tuple[int, int, int], ...] = (
    (110, 140, 5), (45, 95, 0), (78, 112, 0), (56, 168, 0),
    (76, 230, 0), (170, 255, 0), (151, 230, 0),
    (89, 140, 85), (48, 94, 80), (35, 115, 90), (67, 136, 112),
    (137, 205, 155), (165, 245, 120), (171, 205, 120),
)
# No data. In NMD2023 also arable land, which NMD2018 has in another colour:
# only a cell white in both is unknown.
NMD_NO_DATA_COLOUR = (255, 255, 255)

# Skogsstyrelsen, "Utförda avverkningar": keyless REST, CC0. Polygons of
# fellings with their date, paged.
FELLINGS_URL = (
    "https://geodpags.skogsstyrelsen.se/arcgis/rest/services/Geodataportal/"
    "GeodataportalVisaUtfordavverkning/MapServer/1/query"
)
FELLINGS_SOURCE = "Skogsstyrelsen Utförda avverkningar"
# The felling that clears a stand; the others are for roads, golf courses...
FELLINGS_KIND = "Föryngringsavverkning"
FELLINGS_PAGE = 2000
# 33 x 33 km in Bergslagen has 5 536. More than this is not a map's answer.
FELLINGS_MAX = 60_000
FELLINGS_SIMPLIFY_M = 3
STAGE_REQUESTS_AT_ONCE = 3
STAGE_TIMEOUT_S = 60.0
# For the whole step. 32 x 32 km takes about 10 s; this only stops a hang.
STAGE_WATCHDOG_S = 180.0
