"""Houses moved off the roads they would stand on (issue #843,
``services.houses_off_roads``). The rule is the owner's, 2026-12-23; the
numbers are chosen on Mariefred, Gamla stan, Reimegrend and Knivsta."""

from __future__ import annotations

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
