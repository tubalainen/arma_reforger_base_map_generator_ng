"""
Which trees a forest is made of, from real data (#749, Sweden).

Lantmäteriet's Marktäcke draws the forests' outlines but knows three kinds of
them only, and "conifer and mixed forest" is one kind: a pine heath, a dense
spruce stand and a birch wood inside one outline were planted alike.
Naturvårdsverket's land cover raster (NMD, config.forest_stands has the
service) tells seven kinds of forest apart in 10 m cells.

**The outline stays whole.** One kind for each outline does not work: the
outlines over 20 ha hold nearly all the forest, and their commonest kind
covers little more than a quarter of them (study in issue #749). So the
raster says at each spot which mix is planted there, how thick, and which
forest floor lies under it. Where it says nothing the outline's own kind
decides, as before and as in every other country.

**The mixes are the recipes the generators already have**
(config.forest_trees). For the conifers the measured spruce-pine recipe is
shifted between its two species: ``FG_Forest_Pine1`` is no pine heath, it was
measured at 36 % pine, 37 % hazel and 26 % birch. The base game has no oak
and no beech, so birch stands in for them. That and the smoothing below are
the study's proposal (issue #749); the owner has not decided on them.

The density is each recipe's own level (config.forest_stands): 350 live trees
per hectare for the conifers and the mixed wood, 276 for birch, whose recipe
has no more. The growth stage (#750) is untouched: a felled or a young area
keeps its stage, the kind only says of which species.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.forest_decor import CONIFEROUS, DECIDUOUS, MIXED

# Off: every forest is planted as its outline says.
FOREST_REAL_TYPES = True


@dataclass(frozen=True)
class ForestType:
    name: str
    generator: str      # whose recipe, forest floor and decoration it gets
    # A species' weight in the recipe times this, by genus in the prefab name.
    genus: tuple[tuple[str, float], ...] = ()


# The codes of a TypeGrid's cells. 0: no data, the outline decides.
NO_TYPE, PINE, SPRUCE, CONIFER_MIX, MIXED_WOOD, BROADLEAF = range(6)
FOREST_TYPES: dict[int, ForestType] = {
    # Live trees after the shift: 88 % pine, 10 % spruce, 2 % birch.
    PINE: ForestType("pine", CONIFEROUS, (("pinus", 8.0), ("picea", 0.35))),
    # 89 % spruce, 5 % pine, 6 % birch.
    SPRUCE: ForestType("spruce", CONIFEROUS, (("pinus", 0.15),)),
    # 52 % spruce, 44 % pine, 4 % birch.
    CONIFER_MIX: ForestType("conifer_mix", CONIFEROUS, (("pinus", 2.2),)),
    MIXED_WOOD: ForestType("mixed", MIXED),
    BROADLEAF: ForestType("broadleaf", DECIDUOUS),
}

# The raster's grown forest classes, in the order of
# config.forest_stands.NMD_GROWN_FOREST_COLOURS: 111-117 on firm ground, then
# 121-127, the same on wetland. Read back from the service for both layers
# (NMD2023 and NMD2018) on 2026-12-25.
#   1 pine, 2 spruce, 3 conifer mix, 4 mixed, 5 broadleaf (birch, alder,
#   aspen), 6 oak, beech and the like, 7 broadleaf with some of those
_BY_LAST_DIGIT = (PINE, SPRUCE, CONIFER_MIX, MIXED_WOOD, BROADLEAF, BROADLEAF, BROADLEAF)
NMD_GROWN_FOREST_TYPES: tuple[int, ...] = _BY_LAST_DIGIT * 2

# Each cell takes the commonest kind of the square this wide around it (the
# study's proposal): single
# cells are too fine (6 000 patches on 9 km2), 50 m gives stands.
TYPE_SMOOTH_M = 50
# Forest ground the raster has no kind for, in either year, takes the nearest
# one up to this far away; past it the outline decides.
TYPE_REACH_M = 200.0

# The forest floors blend into each other over about this many of the
# raster's cells either side of the line between two kinds.
TYPE_FLOOR_BLEND_CELLS = 0.8
