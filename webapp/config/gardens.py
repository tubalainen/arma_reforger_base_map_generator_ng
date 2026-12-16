"""Gardens round houses (#466): fruit trees, bushes, nettles, a kitchen garden
and a fence or hedge round the plot.

Owner, 2026-12-13 (AskUserQuestion), from a survey of the base game's own
gardens: vanilla density; nettles by the walls; kitchen gardens on about one
house in four; every house plot enclosed, about three in four by a vanilla
fence and one in four by a hazel hedge, right round the plot with a gate gap
towards the nearest road.

The survey (output/tmp/issue_466 on the dev host) counted the vegetation
round every vanilla house against the #428 building census: Everon from its
static vegetation file (worlds/Eden/Eden.wst), Arland from a Workbench dump
of its vegetation entities. Houses in open country (fewer than 60 trees and
bushes per hectare 35-60 m out, the setting of a generated map's houses),
counted within 12 m of the walls:

                         Everon (64 houses)    Arland (11 houses)
    any apple            58 %  mean 1.16       55 %  mean 0.91
    any plum             20 %  mean 0.28       27 %  mean 0.27
    bushes               p25/50/75 2/6.5/13    2.5/5/11.5
    other trees          mean 2.1 (birch)      mean 2.1
    vegetables           25 % of houses        almost none
    nettles (urtica)     about 2 per house     about 7 per house

Fruit trees stand 2 to 12 m out (almost none within 2 m); bushes at every
distance, a seventh of them within 2 m. Hedges along a plot edge are rare
(8 % of Everon's houses, none on Arland); fences are not: 95-98 % of houses
have fence or wall pieces within 20 m, at a median 12 m from the walls.

A garden is planted in the house's lawn (#428): from the walls out to its
lawn reach (``LAWN_REACH_M``, 5-12 m). The vanilla numbers are per 12 m of
ring round the walls, so each count is scaled by the share of that ring the
plot can plant (its lawn, less the ground kept clear).

Doors: a building has no measured front, so a door cannot be kept clear by
position. Woody plants keep ``GARDEN_WALL_CLEARANCE_M`` off every wall, and
the strip between the wall facing the nearest road and the plot edge (the
way in) stays open.
"""

from __future__ import annotations

from config.forest_trees import TreeKind

# Which buildings get a garden: the houses of the #428 lawn, not apartment
# blocks (the issue: "houses and farmhouses only").
GARDEN_CATEGORIES: frozenset[str] = frozenset({
    "Building_House", "Building_Residential", "Building_Farmhouse",
})

# --- Counts per house, as vanilla stands them within 12 m of the walls -----
# Fruit trees: Everon and Arland, apple and plum together: 6 houses in 10
# have one or more, mean about 1.2, rarely more than 3.
GARDEN_FRUIT_COUNTS: dict[int, float] = {0: 0.37, 1: 0.30, 2: 0.18, 3: 0.15}
# Bushes: median 6 (p25 2, p75 12); drawn log-normal, clipped.
GARDEN_BUSH_MEDIAN = 6.0
GARDEN_BUSH_SIGMA = 0.8
GARDEN_BUSH_RANGE: tuple[int, int] = (2, 12)
# A birch or a rowan in about half the gardens (other trees: mean 2 per
# vanilla house, counting forest edges).
GARDEN_YARD_TREE_SHARE = 0.5
# Nettle clumps along the walls: between Everon's 2 and Arland's 7.
GARDEN_NETTLE_MEAN = 3.0
GARDEN_NETTLE_MAX = 8
# Kitchen gardens on about one house in four (Everon).
GARDEN_KITCHEN_SHARE = 0.25

# The ring the vanilla counts are for: 12 m round the walls.
GARDEN_REFERENCE_REACH_M = 12.0
# Owner 2026-12-13, after the first Workbench shots (PR #468): the woody
# plants (fruit trees, bushes, birch/rowan) twice as dense as vanilla.
# Nettles, kitchen beds and the plot edge are not scaled.
GARDEN_WOODY_DENSITY = 2.0

# --- Where in the plot -----------------------------------------------------
# Off the walls: every woody plant; a fruit or yard tree further.
GARDEN_WALL_CLEARANCE_M = 2.0
GARDEN_FRUIT_WALL_M = 3.0
GARDEN_YARD_TREE_WALL_M = 4.0
# Nettles stand this close to a wall (not the one facing the road).
GARDEN_NETTLE_WALL_M: tuple[float, float] = (0.3, 1.5)
# Between plants: trees, bushes, nettles (centre to centre).
GARDEN_TREE_SPACING_M = 5.0
GARDEN_BUSH_SPACING_M = 1.8
GARDEN_NETTLE_SPACING_M = 0.6
# Off the plot edge (a fence or hedge stands there).
GARDEN_EDGE_CLEARANCE_M = 1.0
# The way in: the strip from the road-facing wall to the plot edge, this
# much wider than the wall on each side, stays open.
GARDEN_WAY_IN_MARGIN_M = 1.0
# The nearest road counts within this distance of the house.
GARDEN_ROAD_REACH_M = 150.0

# --- Kitchen garden: beds as Everon lays them out --------------------------
# 563 beds (vegetables within 3 m of each other): a median 5 plants (p75 10),
# about 2 x 4 m, nearly always one vegetable per bed. Plants about 0.8 m
# apart (potato long rows 1.3 m, pumpkins 2-3 m).
GARDEN_BED_SIZE_M: tuple[float, float] = (2.0, 4.0)     # across, along
GARDEN_BED_ROW_GAP_M = 0.9
GARDEN_BED_WALL_M = 3.0          # from the wall it runs along
GARDEN_BEDS: tuple[int, ...] = (1, 1, 2)                 # beds per kitchen garden

# --- The plot edge ---------------------------------------------------------
GARDEN_EDGES_ENABLED = True
# Fence or hedge, per plot.
GARDEN_HEDGE_SHARE = 0.25
# The vanilla fence families the generator lays (config.barriers), weighted
# by what stands round Everon's and Arland's houses: wooden fences and walls
# most, then pole fences, a few stone walls.
# Owner, 2026-12-16 (#562): no house has NetFence_03 round it, a net fence
# with barbed wire on top (it was 15 of 100 here). It stands round works
# instead (config.industrial_fences).
GARDEN_FENCE_FAMILIES: dict[str, float] = {
    "wooden_fence_01": 30.0,
    "wooden_fence_02": 25.0,
    "pole_fence_01": 20.0,
    "stone_wall_01": 10.0,
}
# The fence stands this far inside the lawn's reach.
GARDEN_EDGE_INSET_M = 0.5
# The gate gap towards the nearest road.
GARDEN_GATE_WIDTH_M = 4.0
# An OSM barrier or hedge this close to the plot edge already encloses it.
GARDEN_EDGE_OSM_BARRIER_M = 3.0
# A hedge stub shorter than this is not planted.
GARDEN_HEDGE_MIN_M = 4.0

# --- Species ---------------------------------------------------------------
# Paths and GUIDs from the game's resource database (1.9.0.42), the
# Prefabs/Vegetation tree Arland uses; scale p5-p95 from Arland's own
# objects of each prefab. Weights in percent of the group.
_V = "Prefabs/Vegetation/"
GARDEN_FRUIT_SPECIES: tuple[TreeKind, ...] = (
    # Apple 4 : plum 1 (Everon 3603 : 904, Arland 530 : 57; near houses 4 : 1).
    TreeKind("1C6F9AD2669C17F9", _V + "Tree/t_malus_domestica/t_malus_domestica_2s.et", 80.0, 0.82, 1.24),
    TreeKind("CEFEBF266E7040A9", _V + "Tree/t_prunus_domestica/t_prunus_domestica_2s.et", 20.0, 0.81, 1.17),
)
GARDEN_BUSH_SPECIES: tuple[TreeKind, ...] = (
    # Within 12 m of vanilla houses in open country: hazel about half, then
    # dog rose, raspberry, elder and juniper about equally.
    TreeKind("C98A6C1C2372354E", _V + "Bush/b_corylus_avellana_1.et", 15.0, 0.70, 1.20),
    TreeKind("AF4BFBE29028A9FD", _V + "Bush/b_corylus_avellana_1l.et", 15.0, 0.75, 1.17),
    TreeKind("A5DE58FC9FB6BA60", _V + "Bush/b_corylus_avellana_2.et", 15.0, 0.70, 1.17),
    TreeKind("D9DF1D13919F19A0", _V + "Bush/b_rosa_canina_0s.et", 7.0, 0.85, 1.25),
    TreeKind("AED5759B653DF6D0", _V + "Bush/b_rosa_canina_1s.et", 7.0, 0.78, 1.25),
    TreeKind("7BAA3CF64495B691", _V + "Bush/b_rubus_idaeus_0s.et", 6.0, 0.82, 1.16),
    TreeKind("0CA0547EB03759E1", _V + "Bush/b_rubus_idaeus_1s.et", 6.0, 0.82, 1.23),
    TreeKind("D6EC31A48403A52A", _V + "Bush/b_sambucus_nigra_1.et", 7.0, 0.82, 1.15),
    TreeKind("BAB8054438C72A04", _V + "Bush/b_sambucus_nigra_2.et", 7.0, 0.77, 1.25),
    TreeKind("81EE8FAE7539DAA1", _V + "Bush/b_juniperus_communis_0.et", 8.0, 0.82, 1.19),
    TreeKind("A43BE7E364B5CD67", _V + "Bush/b_juniperus_communis_2w.et", 7.0, 0.86, 1.24),
)
GARDEN_YARD_TREE_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("C547FFD0C63A6F3E", _V + "Tree/t_betula_pendula/t_betula_pendula_1s.et", 35.0, 0.63, 1.18),
    TreeKind("5C594649DBDD5EAE", _V + "Tree/t_betula_pendula/t_betula_pendula_2s.et", 25.0, 0.77, 1.19),
    TreeKind("7FAB7F6C07302D10", _V + "Tree/t_sorbus_aucuparia/t_sorbus_aucuparia_1w.et", 40.0, 0.82, 1.17),
)
GARDEN_NETTLE_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("3042375F6C45AF68", _V + "Plant/p_urtica_dioica_0s.et", 100.0, 0.87, 1.28),
)


class Vegetable:
    """One vegetable as a kitchen-garden bed plants it."""

    def __init__(self, kind: TreeKind, gap_m: float, along_z: bool):
        self.kind = kind
        self.gap_m = gap_m          # between plants in a row
        # The prefab's own Z axis runs along the row (Everon: potato rows,
        # median 3-7 degrees off the bed's axis); otherwise any yaw.
        self.along_z = along_z


# Scale p5-p95 from Everon's beds (0.86-1.14 for every vegetable).
GARDEN_VEGETABLES: tuple[Vegetable, ...] = (
    Vegetable(TreeKind("9453357AF589DBE4", _V + "Vegetables/PotatoCrop_01_Shortline.et", 40.0, 0.86, 1.13), 0.84, True),
    Vegetable(TreeKind("014BBD51756DB620", _V + "Vegetables/CabbageCrop_01.et", 30.0, 0.86, 1.13), 0.83, False),
    Vegetable(TreeKind("F8A57337BD45B783", _V + "Vegetables/TomatoCrop_01.et", 15.0, 0.87, 1.14), 0.80, False),
    Vegetable(TreeKind("84D41925E6153AAF", _V + "Vegetables/PumpkinCrop_01.et", 15.0, 0.86, 1.15), 2.28, False),
)

GARDEN_SEED = "garden-466"
