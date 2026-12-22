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

So a forest here is planted at that level, in stands that differ, with its
bushes towards the edge. The owner's rule (2026-12-22): a forest looks
natural whatever the size of the map. Density follows the ground (stands,
edges, wet and rocky ground), never the map.

What is measured and what is chosen: the level, the variation between
hectares and the bush profile are measured on the two maps. The stand
classes, their shares and their make-up are a choice: the felling classes of
Swedish forestry (clear-felled, young, thinning, mature), in roughly the
shares productive forest land has them, drawn with the prefabs the recipe
already has. No prefab is added and none is rescaled.
"""

from __future__ import annotations

from dataclasses import dataclass

# Off: every forest is planted at its generator's raw density, uniformly.
FOREST_STANDS = True

# Live trees (not bushes, stumps or fallen trees) per hectare of a closed
# stand. A recipe that plants more is thinned to it as a whole, its bushes
# and stumps with it; one that plants fewer (brushland, heath) is left alone.
FOREST_LIVE_TREES_PER_HA = 250.0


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


# In the order the mosaic deals them out. The shares are those of productive
# forest land by felling class, rounded (clear-felled 3-5 %, young 25-30 %,
# thinning 35-40 %, final felling about 30 %).
MATURE, THINNING, YOUNG, CLEARCUT, ROCK, SWAMP = range(6)
STAND_CLASSES: tuple[StandClass, ...] = (
    # Final-felling age: tall trees, room between them.
    StandClass("mature", 0.34, 0.85, (0.4, 0.6, 1.0, 1.6)),
    # Thinning age: mid-sized trees.
    StandClass("thinning", 0.38, 1.00, (0.5, 1.3, 2.2, 0.8)),
    # Young forest: a thicket of small trees, half as many again. Planted
    # as thin as the rest and of saplings only it read as open ground with
    # a few plants on it, from the ground and from the air (Workbench
    # pictures 2026-12-22, #763).
    StandClass("young", 0.23, 1.50, (1.0, 2.4, 1.0, 0.0)),
    # Clear-felled: a few seed trees left standing and what has come up.
    StandClass("clearcut", 0.05, 0.10, (1.5, 0.5, 0.0, 1.0)),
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
# stand classes it gives a variation between hectares of about a quarter,
# as measured (tests/test_forest_stands.py holds the figure).
STAND_CLUMP = 0.25
STAND_CLUMP_GRAIN_M = 90.0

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
