"""
Dead wood and understory in the planted forests (forest decoration plan,
phase 1: docs/plans/FOREST_DECORATION_PLAN.md §5.1, owner decisions §8,
2026-12-15).

The owner's goal is a forest that looks alive and real at street level, not
a copy of Arland: the numbers below are starting values from the Arland
census (``workbench/crossing/deco_Arland.txt``), to be set by eye.

Every prefab below was measured in Workbench 1.9.0.42 with the prefab probe
(gate G1, 2026-12-15): entity class, local box and RELATIVE_Y.

* The ``Tree`` prefabs (stumps, fallen whole trees, bushes, snags) are
  RELATIVE_Y. They are written under the forest generator the way the
  planter writes its trees, where y is literal (contract §11.26, §11.35).
* The logs and branch piles are ``GenericEntity`` and NOT RELATIVE_Y: a
  top-level ``coords`` y is an absolute altitude. Arland's own logs sit with
  their origin at the ground height under their centre.

The paths are the ``Prefabs/`` tree Arland places by hand. The
``PrefabLibrary/`` copies the engine's generators use inherit them and add
only editor randomisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from config.forest_trees import TreeKind
from config.forests import _FG

DEBRIS_ENTITY_CLASS = "GenericEntity"

# The forest types that are decorated, by generator. Scrub and heath are
# not forest floor.
CONIFEROUS = _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et"
DECIDUOUS = _FG + "FG_Forest_Birch.et"
MIXED = _FG + "FG_Forest_Pioneer_BirchSpruce1.et"
DECOR_FOREST_GENERATORS: tuple[str, ...] = (CONIFEROUS, DECIDUOUS, MIXED)


@dataclass(frozen=True)
class DebrisKind:
    """A log or branch pile: a GenericEntity laid on the ground.

    ``end_min``/``end_max`` are where the measured box ends along its long
    axis ``long_axis`` ("x" or "z"), ``bottom`` its lowest point (local y),
    all unscaled metres from the probe."""

    guid: str
    path: str
    weight: float
    scale_min: float
    scale_max: float
    long_axis: str
    end_min: float
    end_max: float
    bottom: float

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


@dataclass(frozen=True)
class LyingTree:
    """A fallen whole tree: a ``Tree`` laid along the ground. Box as for
    ``DebrisKind``."""

    kind: TreeKind
    long_axis: str
    end_min: float
    end_max: float
    bottom: float
    # Steepest lay along the long axis this prefab is given, or None. G2
    # (2026-12-15, ESOK2, Workbench 1.9.0.42): the spruce fallen trees under
    # a generator come out tilted by TWICE the written pitch, about their -Z
    # end (59 measured, residual <= 0.34 m); the pine ones, whose lay is a
    # roll, land as written. Until that is understood the spruce lies only
    # where a doubled pitch keeps the far end within FALLEN_TREE_GROUND_TOLERANCE_M.
    max_pitch_deg: Optional[float] = None


_T = "Prefabs/Vegetation/Tree/"
_D = _T + "Debris/"
_LIB_BUSH = "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/"


# --- Stumps (Tree) -----------------------------------------------------------
# Arland: 22.7 per ha of forest, 63 % of them in groups (thinning patches),
# pine stump_01 92 %. Owner 2026-12-15: about 23/ha, about 60 % in patches,
# species follow the forest.
#
# Measured: pine stump_01 1.2 m high, spruce stump_01/02 1.7/2.0 m. The
# birch stump_01 is 4.8 m high: a broken snag, not a cut stump (G0 shot), so
# it is standing dead below, never a stump.
_PINE_STUMP = TreeKind("1263BEF0B822A24A", _T + "t_pinus_sylvestris/t_pinus_sylvestris_stump_01.et",
                       0.0, 0.55, 1.15)
_SPRUCE_STUMP_1 = TreeKind("26421B603AD0753A", _T + "t_picea_abies/t_picea_abies_stump_01.et",
                           0.0, 0.55, 1.15)
_SPRUCE_STUMP_2 = TreeKind("4A162F808614FA14", _T + "t_picea_abies/t_picea_abies_stump_02.et",
                           0.0, 0.55, 1.15)


def _w(kind: TreeKind, weight: float) -> TreeKind:
    return TreeKind(kind.guid, kind.path, weight, kind.scale_min, kind.scale_max)


STUMP_SPECIES: dict[str, tuple[TreeKind, ...]] = {
    CONIFEROUS: (_w(_PINE_STUMP, 70), _w(_SPRUCE_STUMP_1, 18), _w(_SPRUCE_STUMP_2, 12)),
    MIXED: (_w(_SPRUCE_STUMP_1, 40), _w(_SPRUCE_STUMP_2, 30), _w(_PINE_STUMP, 30)),
    DECIDUOUS: (_w(_SPRUCE_STUMP_1, 50), _w(_PINE_STUMP, 50)),
}

# Stumps per hectare in all, the recipe's own stumps included (the decor
# adds the difference), and the share of them in thinning patches.
STUMPS_PER_HA = 23.0
STUMP_PATCH_SHARE = 0.6

# --- Thinning patches (gallringsytor) ------------------------------------------
# A disc where part of the stand was cut: some of its live trees become
# stumps where they stood, so the patch keeps the forest's own spacing and
# clear ground. Arland: median 23 stumps a group, live density around them
# normal (17 vs 18 trees within 15 m).
PATCH_RADIUS_M = (15.0, 35.0)
PATCH_STUMPS = (10, 40)
PATCH_THINNING = (0.30, 0.50)       # share of the patch's live trees cut
PATCH_BRANCH_PILES = (0, 3)
PATCH_BRANCH_PILE_FROM_STUMP_M = (3.0, 10.0)
PATCH_RASPBERRIES = (2, 8)

# --- Fallen logs (GenericEntity) ------------------------------------------------
# Arland: 1.2 per ha of forest, T_trunk_debris_04 63 %, isolated. Laid along
# the ground line between their ends; dropped where the ground under them is
# not straight enough (an end or the middle more than LOG_GROUND_TOLERANCE_M
# off it), never floated.
LOGS_PER_HA = 1.2
LOG_MIN_GAP_M = 8.0
LOG_ROLL_JITTER_DEG = 10.0          # about the log's own axis: the ends stay put
LOG_GROUND_TOLERANCE_M = 0.15
LOG_TREE_CLEARANCE_M = 1.0          # no live trunk this close to a log's axis
LOG_TRIES = 6                       # candidate spots per log wanted

LOG_KINDS: tuple[DebrisKind, ...] = (
    DebrisKind("5E38FA40875595CF", _D + "T_trunk_debris_04.et", 60, 0.80, 1.10, "z", -3.112, 3.202, -0.095),
    DebrisKind("86909381FEDC8B93", _D + "T_trunk_debris_02.et", 12, 0.80, 1.05, "z", -3.884, 4.787, -0.602),
    DebrisKind("630CDF78F2391CF8", _D + "T_trunk_debris_03.et", 12, 0.80, 1.05, "z", -3.416, 6.497, -0.099),
    DebrisKind("BBA4B6B98BB002A4", _D + "T_trunk_debris_05.et", 16, 0.80, 1.10, "z", -2.728, 2.659, -0.038),
)

# --- Branch piles (GenericEntity), in the thinning patches ------------------------
BRANCH_PILE_KINDS: dict[str, tuple[DebrisKind, ...]] = {
    CONIFEROUS: (DebrisKind("71F41635D2497C25", _D + "BranchTrash_con_01.et", 1, 0.75, 1.20,
                            "x", -2.433, 2.343, -0.962),),
    MIXED: (DebrisKind("71F41635D2497C25", _D + "BranchTrash_con_01.et", 1, 0.75, 1.20,
                       "x", -2.433, 2.343, -0.962),),
    DECIDUOUS: (DebrisKind("EC86208E5412E6D2", _D + "BranchTrash_dec_01.et", 1, 0.75, 1.20,
                           "x", -2.723, 2.530, -0.414),),
}
# A branch pile is a heap, not a beam: the ground check is looser.
BRANCH_GROUND_TOLERANCE_M = 0.35

# --- Fallen whole trees (Tree) ---------------------------------------------------
# Arland: 0.1 per ha, deep in the stand (43-102 m from the edge). Owner: at
# least 40 m from the edge and 30 m from a road.
FALLEN_TREES_PER_HA = 0.1
FALLEN_TREE_EDGE_M = 40.0
FALLEN_TREE_ROAD_M = 30.0
FALLEN_TREE_GROUND_TOLERANCE_M = 0.30
FALLEN_TREE_TRIES = 30

_PICEA_FALLEN = TreeKind("8B3736CD82DEFF16", _T + "t_picea_abies/t_picea_abies_3d_fallen.et", 0.0, 0.85, 1.05)
_PICEA_FALLEN_MOSSY = TreeKind("8368AB77B4188CD0", _T + "t_picea_abies/t_picea_abies_3d_fallen_mossy.et",
                               0.0, 0.85, 1.05)
_PINUS_FALLEN_2D = TreeKind("9A7562AC1676F2F3", _T + "t_pinus_sylvestris/T_Pinus_sylvestris_02_2d_fallen.et",
                            0.0, 0.85, 1.05)
_PINUS_FALLEN_3D = TreeKind("0E9309390E836F40", _T + "t_pinus_sylvestris/T_Pinus_sylvestris_02_3d_fallen.et",
                            0.0, 0.85, 1.05)

# 22.3 m x sin(0.38 deg) = 0.15 m: the far end's error once the pitch doubles.
_PICEA_MAX_PITCH_DEG = 0.38

FALLEN_TREE_KINDS: dict[str, tuple[LyingTree, ...]] = {
    CONIFEROUS: (
        LyingTree(_w(_PICEA_FALLEN, 25), "z", -11.009, 11.324, -0.974, _PICEA_MAX_PITCH_DEG),
        LyingTree(_w(_PICEA_FALLEN_MOSSY, 25), "z", -11.009, 11.324, -0.974, _PICEA_MAX_PITCH_DEG),
        LyingTree(_w(_PINUS_FALLEN_2D, 25), "x", -7.652, 7.533, -0.261),
        LyingTree(_w(_PINUS_FALLEN_3D, 25), "x", -12.629, 13.128, -0.689),
    ),
    # Spruce where the ground is level enough (see LyingTree), pine elsewhere.
    MIXED: (
        LyingTree(_w(_PICEA_FALLEN, 30), "z", -11.009, 11.324, -0.974, _PICEA_MAX_PITCH_DEG),
        LyingTree(_w(_PICEA_FALLEN_MOSSY, 30), "z", -11.009, 11.324, -0.974, _PICEA_MAX_PITCH_DEG),
        LyingTree(_w(_PINUS_FALLEN_2D, 20), "x", -7.652, 7.533, -0.261),
        LyingTree(_w(_PINUS_FALLEN_3D, 20), "x", -12.629, 13.128, -0.689),
    ),
    DECIDUOUS: (),
}

# --- Understory (Tree) -----------------------------------------------------------
# Arland: 56 bushes per ha of forest, hazel. Owner 2026-12-15: about 50/ha
# in coniferous and mixed forest, the recipe's own bushes included; hazel,
# with raspberry at the edges and in the thinning patches. Birch forest
# already holds about 137/ha.
BUSHES_PER_HA: dict[str, float] = {CONIFEROUS: 50.0, MIXED: 50.0}
HAZEL_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("A35E15EBC6033C07", _LIB_BUSH + "b_corylus_avellana_1.et", 45, 0.70, 1.15),
    TreeKind("DA7492F3E6B63251", _LIB_BUSH + "b_corylus_avellana_1l.et", 40, 0.75, 1.15),
    TreeKind("CF0A210B7AC7B329", _LIB_BUSH + "b_corylus_avellana_2.et", 15, 0.70, 1.10),
)
RASPBERRY_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("5D1A7A4A41161E8A", _LIB_BUSH + "b_rubus_idaeus_0s.et", 55, 0.80, 1.20),
    TreeKind("2A1012C2B5B4F1FA", _LIB_BUSH + "b_rubus_idaeus_1s.et", 45, 0.80, 1.20),
)
RASPBERRY_SHARE = 0.25              # of the bushes added, in the edge strip
RASPBERRY_EDGE_M = 12.0             # the strip inside the forest's outline

# --- Standing dead (Tree) ---------------------------------------------------------
# Gate G0 (2026-12-15, street-level shots of each candidate on open ground,
# ESOK2 copy, Workbench 1.9.0.42):
#   dead, bare or dry:  spruce 2dw, 3dw; Pinus_02 3d; birch 2sd; birch stump_01 (a snag)
#   dying (sparse, brown top): spruce 2d, 3d, 3d_high
#   alive: spruce 1dw (a suppressed young spruce, sparse but green); pine 3x and 3w
# So Arland's "dead-candidate" 3.4/ha was mostly live 3x pine. Our coniferous
# recipe writes about 8/ha of dead 2dw (1.7 % of 495/ha); its 1dw and 3x stay.
# Owner rule: about 3/ha of standing dead in all. The 2dw are swapped for the
# live 2sw of the same recipe, and every forest gets its snags here.
_C = "PrefabLibrary/CainLibrary/Vegetation/Trees/"
DEAD_SWAP: dict[str, dict[str, tuple[TreeKind, float]]] = {
    # generator -> {dead kind's reference: (live kind, share swapped)}
    CONIFEROUS: {
        "{F9D95E78D3E54D1E}" + _C + "t_picea_abies_2dw.et":
            (TreeKind("009A68DF0B31B7B7", _C + "t_picea_abies_2sw.et", 0.0, 0.84, 1.18), 1.0),
    },
}
_SPRUCE_3DW = TreeKind("8FFDAE1F60894CEA", _T + "t_picea_abies/t_picea_abies_3dw.et", 0.0, 0.80, 1.05)
_SPRUCE_2DW = TreeKind("7BF5E9876D54249E", _T + "t_picea_abies/t_picea_abies_2dw.et", 0.0, 0.80, 1.15)
_SPRUCE_3D = TreeKind("E43B43250C70CE9C", _T + "t_picea_abies/t_picea_abies_3d.et", 0.0, 0.80, 1.00)
_PINE_02_3D = TreeKind("FDA7A1AF19953825", _T + "t_pinus_sylvestris/T_Pinus_sylvestris_02_3d.et",
                       0.0, 0.80, 1.05)
_BIRCH_2SD = TreeKind("45A5973AE6686EA1", _T + "t_betula_pendula/t_betula_pendula_2sd.et", 0.0, 0.80, 1.10)
_BIRCH_SNAG = TreeKind("3470A1B83A51196A", _T + "t_betula_pendula/t_betula_pendula_stump_01.et",
                       0.0, 0.75, 1.10)
DEAD_PER_HA: dict[str, float] = {CONIFEROUS: 3.0, MIXED: 3.0, DECIDUOUS: 3.0}
DEAD_SPECIES: dict[str, tuple[TreeKind, ...]] = {
    CONIFEROUS: (_w(_SPRUCE_3DW, 30), _w(_PINE_02_3D, 30), _w(_SPRUCE_2DW, 25), _w(_SPRUCE_3D, 15)),
    MIXED: (_w(_BIRCH_2SD, 35), _w(_SPRUCE_3DW, 25), _w(_SPRUCE_2DW, 20), _w(_BIRCH_SNAG, 20)),
    DECIDUOUS: (_w(_BIRCH_2SD, 65), _w(_BIRCH_SNAG, 35)),
}

# --- Budget ------------------------------------------------------------------------
# The Tree objects count against TREE_MAX_OBJECTS with the forests (the
# same thinning factor applies to them). Logs and branch piles have their
# own cap, thinned uniformly like the stones.
DECOR_MAX_OBJECTS = 200_000

# Off: the forests are planted exactly as before.
FOREST_DECOR = True
