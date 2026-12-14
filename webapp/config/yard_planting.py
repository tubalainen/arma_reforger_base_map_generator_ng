"""Planting round farm buildings and works (#479): trees, bushes, a fruit
tree and nettles round barns, cowsheds, haylofts and industrial buildings,
as the base game stands them round its own.

Owner, 2026-12-14: vanilla density, measured, not twice it (the gardens of
#466 keep their 2x).

Measured from the dumps already on the dev host (output/tmp/479/survey):
Everon's static vegetation (worlds/Eden/Eden.wst) and a Workbench dump of
Arland's vegetation entities (#392), against the #428 building census of
both worlds. Objects inside any building's box are left out; nettles
(``b_urtica`` and ``p_urtica``) count as plants, reed is left out. Buildings
in open country (fewer than 60 woody objects per hectare 35-60 m out, the
setting of a generated map's buildings), counted within 15 m of the walls:

                      farm (36: Everon 35, Arland 1)   industrial (26, Everon)
    trees / ha        21.4  (mean 3.1 per building)    12.6  (2.0)
    bushes / ha       45.6  (6.6)                      40.9  (6.6)
    fruit trees / ha   9.9  (1.4)                       2.9  (0.5)
    plants / ha       28.4  (4.1, nettles 80 %)        13.8  (2.2)
    background 35-60 m, woody / ha   45                 40
    woody clumps      63 % single, p75 3, p90 5        51 % single, p75 2, p90 4
    nearest woody     median 2.5 m                     median 2.4 m
    empty 45-degree sectors (no woody 1-15 m): about half (4.4 and 5.0 of 8)

Arland has a single farm and no works in open country; its wooded ones are
the second-map cross-check (farm trees 24/ha against Everon's 30/ha, the
same mix). Trees stand off the walls (p10 4-5 m), bushes from about 1.5 m;
nettles crowd the walls (78/ha within 2 m of a barn, 15/ha further out).
"""

from __future__ import annotations

from config.forest_trees import TreeKind

# Which buildings: by the prefab the layer draws them as (a Lantmäteriet
# barn is an "outbuilding" drawn as a barn), or by use.
YARD_FARM_PREFAB_MARK = "/Agriculture/"
YARD_INDUSTRIAL_PREFAB_MARK = "/Industrial/"
YARD_FARM_CATEGORIES: frozenset[str] = frozenset({"Building_Barn"})
YARD_INDUSTRIAL_CATEGORIES: frozenset[str] = frozenset({"Building_Industrial"})

# The ring the vanilla densities are for: 15 m round the walls.
YARD_REFERENCE_REACH_M = 15.0
# Planted from the yard's edge (the dirt apron of a barn, the asphalt of a
# works, #428) or this far from the walls, whichever is further, out to
# ``YARD_REFERENCE_REACH_M`` or ``YARD_MIN_DEPTH_M`` past the yard.
YARD_WALL_CLEARANCE_M = 1.5
YARD_PAVED_CLEARANCE_M = 0.5
YARD_MIN_DEPTH_M = 10.0

# Per hectare of the 15 m ring: (trees, bushes, fruit trees, plants).
YARD_DENSITY_PER_HA: dict[str, tuple[float, float, float, float]] = {
    "farm": (21.4, 45.6, 9.9, 28.4),
    "industrial": (12.6, 40.9, 2.9, 13.8),
}

# Woody clump sizes (4 m link), counts of clumps of 1, 2, 3, ... objects.
YARD_CLUMP_SIZES: dict[str, tuple[int, ...]] = {
    "farm": (104, 19, 12, 7, 7, 5, 2, 1, 2, 1),
    "industrial": (52, 24, 12, 7, 1, 1, 0, 0, 1),
}
# Within a clump: members this far from its centre at most (grows with
# the clump), and this far apart (centre to centre).
YARD_CLUMP_RADIUS_M = 1.6
YARD_BUSH_SPACING_M = 1.6
YARD_TREE_SPACING_M = 2.4
# Off the walls, by kind.
YARD_TREE_WALL_M = 4.0
YARD_FRUIT_WALL_M = 3.0
YARD_BUSH_WALL_M = 1.5
# Half the plants by the walls (nettles), the rest among the bushes.
YARD_PLANT_WALL_SHARE = 0.5
YARD_PLANT_WALL_M: tuple[float, float] = (0.3, 2.0)
YARD_PLANT_SPACING_M = 0.6

# Vanilla leaves whole sides bare (about half the 45-degree sectors round a
# farm have no woody object): the clumps stand in one half of the ring (an arc
# of YARD_PLANTED_ARC_DEG), centred on the side away from the road (or a side of its own when
# no road is near).
YARD_PLANTED_ARC_DEG = 180.0

# The way in: the strip from the wall facing the nearest road out past the
# planted ring, this much wider than that wall on each side, stays open.
YARD_WAY_IN_MARGIN_M = 2.0
YARD_ROAD_REACH_M = 150.0

# --- Species ---------------------------------------------------------------
# Paths and GUIDs from the game's resource database (1.9.0.42), the
# Prefabs/Vegetation tree; scale p5-p95 of Everon's own objects. Weights in
# percent of the kind, from the species within 15 m of the walls.
_V = "Prefabs/Vegetation/"
_BIRCH = (
    TreeKind("C547FFD0C63A6F3E", _V + "Tree/t_betula_pendula/t_betula_pendula_1s.et", 30.0, 0.65, 1.17),
    TreeKind("5C594649DBDD5EAE", _V + "Tree/t_betula_pendula/t_betula_pendula_2s.et", 30.0, 0.73, 1.18),
)
_HORNBEAM = (
    TreeKind("D209D617451DACC3", _V + "Tree/t_carpinus_betulus/t_carpinus_betulus_1f.et", 20.0, 0.65, 1.32),
    TreeKind("F89B942712FD22D6", _V + "Tree/t_carpinus_betulus/t_carpinus_betulus_2s.et", 20.0, 0.73, 1.21),
)


def _weighted(kinds: tuple[TreeKind, ...], total: float) -> tuple[TreeKind, ...]:
    """``kinds`` with their weights scaled to sum to ``total``."""
    s = sum(k.weight for k in kinds)
    return tuple(TreeKind(k.guid, k.path, k.weight * total / s, k.scale_min, k.scale_max) for k in kinds)


# Farm trees: birch 53, hornbeam 31 (and a few spruce, poplar, lime: left
# out, no Prefabs/Vegetation row measured for them here).
YARD_TREE_SPECIES: dict[str, tuple[TreeKind, ...]] = {
    "farm": _weighted(_BIRCH, 63.0) + _weighted(_HORNBEAM, 37.0),
    # Works: birch 33, pine 7, hornbeam 4.
    "industrial": _weighted(_BIRCH, 75.0) + (
        TreeKind("B6FEA2C769DA6395", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_2s.et",
                 15.0, 0.81, 1.29),
    ) + _weighted(_HORNBEAM[:1], 10.0),
}
_HAZEL = (
    TreeKind("C98A6C1C2372354E", _V + "Bush/b_corylus_avellana_1.et", 1.0, 0.70, 1.20),
    TreeKind("AF4BFBE29028A9FD", _V + "Bush/b_corylus_avellana_1l.et", 1.0, 0.75, 1.17),
    TreeKind("A5DE58FC9FB6BA60", _V + "Bush/b_corylus_avellana_2.et", 1.0, 0.70, 1.17),
)
_ELDER = (
    TreeKind("D6EC31A48403A52A", _V + "Bush/b_sambucus_nigra_1.et", 1.0, 0.82, 1.15),
    TreeKind("BAB8054438C72A04", _V + "Bush/b_sambucus_nigra_2.et", 1.0, 0.77, 1.25),
)
_ROSE = (
    TreeKind("D9DF1D13919F19A0", _V + "Bush/b_rosa_canina_0s.et", 1.0, 0.85, 1.25),
    TreeKind("AED5759B653DF6D0", _V + "Bush/b_rosa_canina_1s.et", 1.0, 0.78, 1.25),
)
_RASPBERRY = (
    TreeKind("7BAA3CF64495B691", _V + "Bush/b_rubus_idaeus_0s.et", 1.0, 0.82, 1.16),
    TreeKind("0CA0547EB03759E1", _V + "Bush/b_rubus_idaeus_1s.et", 1.0, 0.82, 1.23),
)
_WILLOW = (
    TreeKind("124518D13290A687", _V + "Bush/b_salix_cinerea_0.et", 1.0, 0.79, 1.22),
    TreeKind("BA785041AC632123", _V + "Bush/b_salix_cinerea_1.et", 1.0, 0.75, 1.21),
)
_JUNIPER = (
    TreeKind("81EE8FAE7539DAA1", _V + "Bush/b_juniperus_communis_0.et", 1.0, 0.82, 1.19),
    TreeKind("A43BE7E364B5CD67", _V + "Bush/b_juniperus_communis_2w.et", 1.0, 0.86, 1.24),
)
YARD_BUSH_SPECIES: dict[str, tuple[TreeKind, ...]] = {
    # Farm: hazel 119, elder 50, rose 28, raspberry 27, willow 11.
    "farm": (_weighted(_HAZEL, 50.0) + _weighted(_ELDER, 21.0) + _weighted(_ROSE, 12.0)
             + _weighted(_RASPBERRY, 12.0) + _weighted(_WILLOW, 5.0)),
    # Works: hazel 94, elder 31, raspberry 15, juniper 14, rose 10, willow 8.
    "industrial": (_weighted(_HAZEL, 55.0) + _weighted(_ELDER, 18.0) + _weighted(_RASPBERRY, 9.0)
                   + _weighted(_JUNIPER, 8.0) + _weighted(_ROSE, 6.0) + _weighted(_WILLOW, 4.0)),
}
# Apple 4 : plum 1, as round the houses (#466).
YARD_FRUIT_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("1C6F9AD2669C17F9", _V + "Tree/t_malus_domestica/t_malus_domestica_2s.et", 80.0, 0.82, 1.24),
    TreeKind("CEFEBF266E7040A9", _V + "Tree/t_prunus_domestica/t_prunus_domestica_2s.et", 20.0, 0.81, 1.17),
)
_NETTLE = TreeKind("3042375F6C45AF68", _V + "Plant/p_urtica_dioica_0s.et", 1.0, 0.87, 1.28)
_THISTLE = TreeKind("B3B8F051A298B68E", _V + "Plant/p_carduus_acanthoides_0s.et", 1.0, 0.82, 1.18)
_MUGWORT = TreeKind("CA75EC62F90F5614", _V + "Plant/p_artemisia_vulgaris_0s.et", 1.0, 0.86, 1.18)
YARD_PLANT_SPECIES: dict[str, tuple[TreeKind, ...]] = {
    # Farm: nettle 118, thistle 17, mugwort 12. Works: 42, 11, 3.
    "farm": _weighted((_NETTLE,), 80.0) + _weighted((_THISTLE,), 12.0) + _weighted((_MUGWORT,), 8.0),
    "industrial": _weighted((_NETTLE,), 75.0) + _weighted((_THISTLE,), 20.0) + _weighted((_MUGWORT,), 5.0),
}

