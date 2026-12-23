"""Houses moved off the roads they would stand on (issue #843,
``services.houses_off_roads``). The rule is the owner's, 2026-12-23; the
numbers are chosen on Mariefred, Gamla stan, Reimegrend and Knivsta."""

from __future__ import annotations

from typing import NamedTuple

from config.scandi_objects import VILLA_BRICK, VILLA_BROWN, VILLA_YELLOW

# A house's box may reach this far onto a road's surface.
EDGE_TOLERANCE_M = 0.5
# No house is moved further than this. Further than that it is no longer the
# house on its plot, and a smaller one is taken instead.
MAX_SHIFT_M = 8.0
# A smaller prefab covers at least this part of the mapped outline's
# rectangle: no shed stands for a house.
MIN_SWAP_SHARE = 1.0 / 3.0
# Kept clear of a stream's or a river's centre line, beside the mapped water
# areas, when a house is moved.
STREAM_HALF_WIDTH_M = 2.0
RIVER_HALF_WIDTH_M = 5.0

# Ways a house is rather kept on than lost (every other one is a car road).
FOOT_WAYS: frozenset[str] = frozenset({
    "footway", "path", "cycleway", "steps", "pedestrian", "bridleway",
    "corridor", "platform",
})

# prefab category -> the categories whose prefabs may stand for it when none
# of its own is small enough. "Building_Shop" is the shop houses, which also
# need their gable to the road (#588).
NEIGHBOUR_KINDS: dict[str, tuple[str, ...]] = {
    "Building_Commercial": ("Building_Shop", "Building_Residential", "Building_House"),
    "Building_Shop": ("Building_Residential", "Building_House"),
    "Building_Pub": ("Building_Residential", "Building_House"),
    "Building_Restaurant": ("Building_Residential", "Building_House"),
    "Building_Hotel": ("Building_Apartments", "Building_Residential", "Building_House"),
    "Building_Apartments": ("Building_Residential", "Building_House"),
    "Building_Residential": ("Building_House",),
    "Building_Farmhouse": ("Building_Residential", "Building_House"),
    "Building_Generic": ("Building_Residential", "Building_House"),
    "Building_Civic": ("Building_Residential", "Building_House"),
    "Building_School": ("Building_Civic", "Building_Residential", "Building_House"),
    "Building_FireStation": ("Building_Civic", "Building_Residential", "Building_House"),
    "Building_Hall": ("Building_Barn", "Building_Garage"),
    "Building_Industrial": ("Building_Barn", "Building_Garage"),
    "Building_Barn": ("Building_Outbuilding", "Building_Garage", "Building_Shed"),
    "Building_Outbuilding": ("Building_Garage", "Building_Shed"),
    "Building_Garage": ("Building_Shed",),
}
# Only ever moved: what stands here is this very building.
NEVER_SWAPPED: frozenset[str] = frozenset({
    "Building_Hangar", "Building_ControlTower", "Building_Kiosk",
})

# ---------------------------------------------------------------------------
# Garage ramps and front steps (#847, ``services.ramps_off_roads``)
# ---------------------------------------------------------------------------


class EntryPart(NamedTuple):
    """A ramp or a flight of steps that stands out from a prefab's box and
    shows only where the ground falls away from the floor."""

    along: float                            # its middle along the wall
    half_width: float
    start: float                            # where it starts, across the wall
    out: int                                # 1: towards +, -1: towards -
    y: float                                # its top there, above the origin
    top: tuple[tuple[float, float], ...]    # (metres out, height above ``y``)
    axis: str = "z"                         # the prefab axis it goes out along


# Read 2026-12-23 from the game's models (1.9): ConcreteSlope_01_entry and
# ConcreteStairs_01_entry_2m. With the sockets below they end at z -12.486 and
# 12.147, which is what the addon's object list measures for the whole villa.
_RAMP = ((0.0, 0.0), (0.24, -0.14), (0.57, -0.23), (7.33, -2.66))
_STEPS = ((0.0, 0.0), (0.3, 0.0), (5.4, -3.22))
# The villa is the game's House_Village_E_1I04: a garage ramp and front steps
# on BOTH long sides. Sockets socket_entry_01..04 of its three models agree
# within 0.01 m. In the prefab's own frame, metres from its origin.
_VILLA_PARTS = (
    EntryPart(6.47, 2.3, 4.81, 1, 0.0, _RAMP),
    EntryPart(6.47, 2.3, -5.15, -1, 0.0, _RAMP),
    EntryPart(-4.03, 0.85, 4.83, 1, 0.18, _STEPS),
    EntryPart(-3.97, 0.85, -5.12, -1, 0.18, _STEPS),
)
# What a villa or a pack house becomes on a plot too steep to level
# (``building_pads.base_fallback``): steps on both gable ends, the same way
# read (ConcreteStairs_02_Narrow on Socket_entry_01 and 02).
STAND_IN = "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et"
_STAND_IN_STEPS = ((0.0, 0.0), (0.28, 0.0), (5.38, -3.4))
_STAND_IN_PARTS = (
    EntryPart(4.24, 0.93, -4.58, -1, 0.31, _STAND_IN_STEPS, "x"),
    EntryPart(4.24, 0.93, 4.32, 1, 0.31, _STAND_IN_STEPS, "x"),
)
VILLAS: tuple[str, ...] = (VILLA_BRICK, VILLA_BROWN, VILLA_YELLOW)
ENTRY_PARTS: dict[str, tuple[EntryPart, ...]] = {
    **dict.fromkeys(VILLAS, _VILLA_PARTS), STAND_IN: _STAND_IN_PARTS}
# The packs' other models with parts more than 1 m outside their box, by the
# packs' own bounds: steps, a ramp or a porch whose shape is not known here.
# They are not checked, but none is given to a villa for its ramp's sake.
OTHER_MODELS_WITH_PARTS: frozenset[str] = frozenset({
    "Prefabs/Structures/Houses/Nordic/SO_House_Wooden_E_1I01_Falu.et",
    "Prefabs/Structures/Industrial/Nordic/Fabrik/SO_Fabrik.et",
    "Prefabs/Structures/Cultural/Nordic/SO_Kyrka_Landsort.et",
    "Prefabs/Structures/Houses/BIS_Retex/SFP_Retex_House_Wooden_E_1I01.et",
    "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et",
    "Prefabs/Structures/Houses/Wooden/House04/House_House04_Yellow_Front.et",
    "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Hayloft_E_01_wood_red.et",
})
# A house is moved for its stand-in's steps only where the ground under it
# differs by more than this: on gentler plots it mostly stays itself.
STEEP_PLOT_M = 2.0
# A part shows where its top is this far above the ground. On a level plot no
# part does.
PART_SHOWS_M = 0.25
