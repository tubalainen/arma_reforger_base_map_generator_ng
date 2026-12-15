"""Hunting gear, forest furniture and timber stacks in the forests.

Phase 2 of the forest decoration plan (docs/plans/FOREST_DECORATION_PLAN.md
§5.2, the timber stacks of §5.3). Owner decisions 2026-12-15: the goal is a
forest that looks alive and real in game. The numbers below are starting
values, set by eye at street level on ESOK; they are not a copy of Arland.

Paths and GUIDs: the game's ``resourceDatabase.rdb`` (1.9), checked by
tests/test_vanilla_resources.py. Entity class, box and RELATIVE_Y: the
Workbench prefab probe (``WBB_PrefabProbePlugin``, CreateEntity + GetBounds,
no save) on Arland, Workbench 1.9.0.42, 2026-12-15. Nothing from memory.

Forest kinds: the forest polygons carry only ``leaf_type`` (ESOK's
Marktäcke forests have an empty ``wood_type``), so "spruce forest" and
"coniferous forest" are both the ``coniferous`` forest type of
config.forests, whose generator recipe is the spruce/pine mix (spruce 61 to
67 %).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FurniturePrefab:
    path: str
    guid: str
    cls: str
    # Measured box, local metres (mins and maxs).
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float
    # EntityFlags.RELATIVE_Y: a layer's coords Y is a height above the
    # terrain. Off: it is an absolute altitude.
    relative_y: bool

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"

    @property
    def half_extent(self) -> float:
        """Half the larger side of the footprint box, from the origin."""
        return max(abs(self.min_x), abs(self.max_x), abs(self.min_z), abs(self.max_z))


_FOREST = "Prefabs/Structures/Forest/"
_RACK = "Prefabs/Props/Forest/FeedRack/"
_PILE = "Prefabs/Props/Forest/WoodPile/"


def _p(path, guid, cls, mins, maxs, rel=False) -> FurniturePrefab:
    return FurniturePrefab(path, guid, cls, mins[0], maxs[0], mins[1], maxs[1],
                           mins[2], maxs[2], rel)


# key -> prefab. Probe 2026-12-15 (flags 1027 = no RELATIVE_Y; the deer
# stand 525315 = RELATIVE_Y, the #306 building trap).
FURNITURE_PREFABS: dict[str, FurniturePrefab] = {
    # A building: coords Y is the height above the ground. Box z -1.43..2.55:
    # the ladder side is +Z. Arland's stands face the open ground with -Z (4
    # of the 5 stands with a clear open side point +Z away from it).
    "DeerStand_01": _p(_FOREST + "DeerStands/DeerStand_01.et", "D0947E26A8A39ECF",
                       "SCR_DestructibleBuildingEntity",
                       (-1.401, -0.673, -1.429), (1.425, 7.870, 2.547), rel=True),
    "FeedRack_01": _p(_RACK + "FeedRack_01.et", "AFFB24010001435C", "GenericEntity",
                      (-0.802, -0.163, -0.863), (0.797, 1.804, 0.920)),
    # A large feeding station with a child entity, 5.4 x 6.4 m.
    "FeedRack_02": _p(_RACK + "FeedRack_02.et", "8E0E14882ED3DCBD", "GenericEntity",
                      (-2.650, -0.928, -3.241), (2.737, 4.441, 3.197)),
    "Anthill_01": _p(_FOREST + "Anthill_01.et", "B81851623E779431", "GenericEntity",
                     (-1.550, -0.199, -1.537), (1.487, 0.978, 1.509)),
    "BarkBeetleTrap_E_01": _p(_FOREST + "BarkBeetleTrap_E_01.et", "E9146AD559A299BB",
                              "SCR_DestructibleEntity",
                              (-0.229, -0.325, -0.151), (0.240, 1.602, 0.152)),
    # Timber stack pieces: 6.6 m logs along local Z, a piece 1.9-2.0 m wide
    # in X, 1.4-1.7 m high.
    "WoodPile_01_A": _p(_PILE + "WoodPile_01_A.et", "13FD3EC5D111AD6D", "GenericEntity",
                        (-0.967, -0.047, -3.310), (0.951, 1.561, 3.288)),
    "WoodPile_01_B": _p(_PILE + "WoodPile_01_B.et", "7FA90A256DD52243", "GenericEntity",
                        (-1.002, -0.062, -3.301), (0.976, 1.702, 3.274)),
    "WoodPile_01_End_A": _p(_PILE + "WoodPile_01_End_A.et", "2AE32F7E8BCF68EE",
                            "GenericEntity", (-1.002, -0.071, -3.301), (1.279, 1.362, 3.185)),
    "WoodPile_01_End_B": _p(_PILE + "WoodPile_01_End_B.et", "46B71B9E370BE7C0",
                            "GenericEntity", (-1.661, -0.072, -3.310), (2.122, 1.549, 3.288)),
    # Firewood (1.25 m) pieces, about 1.3 m square.
    "WoodPile_02_A": _p(_PILE + "WoodPile_02_A.et", "4D1517866E9C2362", "GenericEntity",
                        (-0.611, -0.005, -0.631), (0.658, 1.404, 0.671)),
    "WoodPile_02_B": _p(_PILE + "WoodPile_02_B.et", "21412366D258AC4C", "GenericEntity",
                        (-0.640, -0.002, -0.630), (0.658, 1.264, 0.661)),
    "WoodPile_02_end_A": _p(_PILE + "WoodPile_02_end_A.et", "6A130E5B3DD3EAA9",
                            "GenericEntity", (-0.599, -0.011, -0.614), (0.740, 0.946, 0.606)),
    "WoodPile_02_end_B": _p(_PILE + "WoodPile_02_end_B.et", "06473ABB81176587",
                            "GenericEntity", (-0.638, -0.013, -0.606), (0.604, 1.132, 0.610)),
    # Loose logs, along local Z.
    "WoodLog_01_A": _p(_PILE + "WoodLog_01_A.et", "32654927F2657E8A", "GenericEntity",
                       (-0.201, -0.014, -2.944), (0.134, 0.275, 3.059)),
    "WoodLog_01_B": _p(_PILE + "WoodLog_01_B.et", "5E317DC74EA1F1A4", "GenericEntity",
                       (-0.139, -0.018, -2.960), (0.095, 0.231, 2.752)),
    "WoodLog_01_C": _p(_PILE + "WoodLog_01_C.et", "BBAD313E424466CF", "GenericEntity",
                       (-0.102, -0.009, -2.832), (0.109, 0.183, 2.815)),
    "WoodLog_01_D": _p(_PILE + "WoodLog_01_D.et", "869914063728EFF8", "GenericEntity",
                       (-0.175, -0.004, -3.061), (0.182, 0.351, 3.123)),
}

# --- Deer stands (owner 2026-12-15) -----------------------------------------

# One stand per this many hectares of forest that touches open land.
DEER_STAND_HA_PER_STAND = 40.0
DEER_STAND_MIN_SPACING_M = 250.0
# Inside the trunk line (the forest outline), from the edge facing open land.
DEER_STAND_INSIDE_M = (5.0, 25.0)
# From the nearest road or track's centre line.
DEER_STAND_ROAD_M = (10.0, 150.0)
# Facing the open ground: the edge normal, give or take this much.
DEER_STAND_FACING_JITTER_DEG = 20.0
# The stand's local axis that faces the open ground: -Z (measured on
# Arland), so yaw = bearing to the open ground + 180.
DEER_STAND_YAW_TO_OPEN = 180.0
# Open ground in front of a candidate must reach at least this far out from
# the edge: a stand overlooks a field or a mire, not a strip of verge.
DEER_STAND_OPEN_DEPTH_M = 40.0
# Candidate spots along the open-facing edge, this far apart.
DEER_STAND_EDGE_STEP_M = 20.0
# Trees keep this far off the stand's box.
DEER_STAND_TREE_MARGIN_M = 2.0
# Ground under the box may differ by this much at most: the legs are buried
# 0.67 m (box mins Y), more than that and a leg floats.
DEER_STAND_MAX_RISE_M = 0.6

# --- Feed racks -------------------------------------------------------------

# Racks per stand on average (owner: one per 1-2 stands).
FEED_RACKS_PER_STAND = 0.67
FEED_RACK_STAND_M = (100.0, 400.0)
FEED_RACK_INSIDE_M = (20.0, 120.0)
# From a forest track's centre line.
FEED_RACK_TRACK_M = (10.0, 60.0)
FEED_RACK_02_SHARE = 0.15
FEED_RACK_MIN_SPACING_M = 150.0
# No tree within this distance of the rack's box (owner: 4 m).
FEED_RACK_TREE_MARGIN_M = 4.0
FEED_RACK_MAX_RISE_M = 0.5

# --- Anthills ---------------------------------------------------------------

ANTHILLS_PER_HA = 0.5
ANTHILL_FOREST_TYPES: tuple[str, ...] = ("coniferous",)
ANTHILL_MIN_SPACING_M = 30.0
ANTHILL_TREE_MARGIN_M = 0.5
ANTHILL_MAX_RISE_M = 0.8

# --- Bark-beetle traps ------------------------------------------------------

# One trap per this many metres of forest track through spruce forest.
BEETLE_TRAP_TRACK_M_PER_TRAP = 2000.0
BEETLE_TRAP_FOREST_TYPES: tuple[str, ...] = ("coniferous",)
# Beside the track: this far beyond the carriageway's edge.
BEETLE_TRAP_EDGE_M = (2.0, 10.0)
BEETLE_TRAP_TREE_MARGIN_M = 1.0

# --- Timber stacks (virkesupplag) -------------------------------------------

# One stack per this many metres of forest track (owner: 1 per 3 km).
TIMBER_STACK_TRACK_M_PER_STACK = 3000.0
# The stack's near side lies this far from the carriageway's edge.
TIMBER_STACK_EDGE_M = (3.0, 8.0)
# The ground under a stack may differ by this much at most (every piece is
# upright at an absolute height).
TIMBER_STACK_MAX_RISE_M = 0.35
# The stack as a whole may follow the ground at this slope (rise per metre
# across its pieces): 0.08 lets stacks stand on ordinary forest-road ground
# while each piece still keeps to TIMBER_STACK_MAX_RISE_M under itself.
TIMBER_STACK_MAX_SLOPE = 0.08
# Trees keep this far off the stack and the landing between it and the road.
TIMBER_STACK_TREE_MARGIN_M = 2.0
# A stack is laid at a turnout or dead end: a track end that meets no other
# road within this distance is a dead end.
TIMBER_STACK_DEAD_END_GAP_M = 8.0
# Long log stacks (WoodPile_01) vs firewood rows (WoodPile_02).
TIMBER_STACK_FIREWOOD_SHARE = 0.25
TIMBER_STACK_MIN_SPACING_M = 200.0

# Composition, measured on Everon and Arland (census dump, 2026-12-15;
# output/tmp/forest_furniture/stacks.py): pieces side by side along the
# stack's local X, every piece's yaw the stack's or turned by 180.
# WoodPile_01 (Everon, 14-21 piece stacks): middle pieces 1.68-1.83 m apart;
# an End piece at each end, End_A 1.57-1.71 m out, End_B 2.03-2.28 m out,
# its bulge (+X) turned outward (yaw 0 at +X, 180 at -X); a second tier
# 1.32-1.48 m up over the middle, capped by End_A pieces; 2-6 loose
# WoodLog_01 2-4 m past one end, within 12 degrees of the stack's yaw.
TIMBER_01_MIDDLE = (2, 5)              # middle pieces, inclusive
TIMBER_01_PITCH_M = 1.75
TIMBER_01_PITCH_JITTER_M = 0.07
TIMBER_01_END_PITCH_M = {"WoodPile_01_End_A": 1.65, "WoodPile_01_End_B": 2.15}
TIMBER_01_TIER_Y_M = 1.40
TIMBER_01_TIER_SHARE = 0.5             # stacks with a second tier
TIMBER_01_LOOSE_LOGS = (0, 4)
TIMBER_01_LOOSE_GAP_M = (1.5, 4.0)
TIMBER_01_LOOSE_YAW_DEG = 12.0
# WoodPile_02 (Arland, 7 of 7 measured rows): 1.17-1.19 m apart; the left
# half turned 180, the right half not; end_A at both outer ends, end_B at
# the two inner ends where the halves meet.
TIMBER_02_HALF = (2, 4)                # pieces per half, ends included
TIMBER_02_PITCH_M = 1.18

# --- Budget -----------------------------------------------------------------

# Most objects the pass writes on one map; anthills are thinned first.
FURNITURE_MAX_OBJECTS = 20_000
