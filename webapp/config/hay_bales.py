"""#481 B: hay bales in rows on cut stubble fields.

Owner, 2026-12-14: on one in three cut stubble fields (crop_stage "cut"),
hay bales lie in rows, round or square chosen per field. They keep off the
field's edge, the roads with their ditches, the buildings and the water.

Paths and GUIDs: the game's ``resourceDatabase.rdb`` (1.9), checked by
tests/test_vanilla_resources.py. Entity class, size, origin and RELATIVE_Y:
the Workbench prefab probe (``WBB_PrefabProbePlugin``, CreateEntity +
GetBounds, no save), 2026-12-14, never from memory.
"""
from __future__ import annotations

from dataclasses import dataclass

from config.roads import (
    ROAD_BED_MARGIN_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_OUTER_M,
)
from config.surfaces import FIELD_MARGIN_ROAD_M


@dataclass(frozen=True)
class BalePrefab:
    path: str
    guid: str
    cls: str
    # Measured box (local metres): X and Z extent of the footprint, Y height.
    size_x: float
    size_z: float
    height: float
    # The box centre's offset from the origin, in local X and Z.
    centre_x: float
    centre_z: float
    # The prefab carries EntityFlags.RELATIVE_Y: a layer's coords Y is the
    # height above the terrain.
    relative_y: bool
    # Added to a row's bearing to give the yaw: the bale's local axis that
    # lies along the row is +Z at 0 and +X at -90.
    yaw_to_row: float


# Measured 2026-12-14 (WBB_PrefabProbePlugin, Workbench 1.9.0.42): both
# GenericEntity, flags 1027, no RELATIVE_Y.
#   HayBale_01               mins (-1.001 -0.038 -0.787) maxs (1.001 1.963 0.792)
#   HayBale_01_square_big    mins (-0.899 -0.359 -1.630) maxs (0.843 1.399 1.530)
# The round bale lies on its curved side, 2.0 m across (X and Y), its axis
# along Z (1.58 m). Out of a baler it rolls along the row, axis across it, so
# its X lies along the row. The big square bale is long in Z, along the row.
# The origin is the ground line: the box reaching below it (0.36 m on the
# square bale) is not the hay's underside, so never add -mins Y to the height.
# Until v3.1.1 it was added, and every bale floated 0.36 m. Everon and Arland
# put the origin on the ground: median 0.00 m over 304 big square bales.
BALE_PREFABS: dict[str, BalePrefab] = {
    "round": BalePrefab(
        path="Prefabs/Props/Agriculture/Farm/HayBale_01.et", guid="6A8D0F8B78685E0A",
        cls="GenericEntity", size_x=2.002, size_z=1.579, height=2.001,
        centre_x=0.0, centre_z=0.0025, relative_y=False,
        yaw_to_row=-90.0,
    ),
    "square": BalePrefab(
        path="Prefabs/Props/Agriculture/Farm/HayBale_01_square_big.et", guid="24DE47095BD6BE7B",
        cls="GenericEntity", size_x=1.742, size_z=3.160, height=1.758,
        centre_x=-0.028, centre_z=-0.05, relative_y=False,
        yaw_to_row=0.0,
    ),
}

# Of the cut fields, the share with bales, and the seed of that draw and of
# the round-or-square one, both per field. Owner, #481: one in three. E2E
# 2026-12-14: bales on the cut fields "in a reasonable number" (ESOK2 had
# them on 4 of 40), and the big square bale only: the white wrapped silage
# bale the owner asked for exists in neither the base game nor SFP Objects,
# and the round one is the brown straw bale.
BALE_FIELD_SHARE = 0.75
BALE_KINDS = ("square",)
BALE_SEED = "hay-bales-481"
# A bale lies this far inside the field's outline at least, and this far
# from a road's built edge (bed, ditch and the field's grass strip are
# within it), a building or the water.
BALE_EDGE_INSET_M = 6.0
# Derived, not a second number: the road's level bed, its ditch (#332) and
# the field's grass strip (#430), plus BALE_ROAD_EXTRA_M.
BALE_ROAD_EXTRA_M = 2.0
BALE_ROAD_CLEAR_M = (ROAD_BED_MARGIN_M + ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M
                     + ROAD_DITCH_OUTER_M + FIELD_MARGIN_ROAD_M + BALE_ROAD_EXTRA_M)
BALE_OTHER_CLEAR_M = 4.0
# Rows run along the field's long side, BALE_ROW_SPACING_M apart; along a
# row a bale every BALE_SPACING_M, moved by up to BALE_JITTER_M and turned by
# up to BALE_YAW_JITTER_DEG.
BALE_ROW_SPACING_M = 22.0
BALE_SPACING_M = 16.0
BALE_JITTER_M = 3.0
BALE_YAW_JITTER_DEG = 12.0
# A field this small (m², inside the inset) gets none.
BALE_MIN_FIELD_M2 = 600.0
# At most this many bales per field and on the map.
BALE_MAX_PER_FIELD = 60
BALE_MAX_TOTAL = 4000
