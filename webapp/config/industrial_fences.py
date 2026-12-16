"""A fence or a wall round industrial sites (#562).

Owner, 2026-12-16: houses have no net fence with barbed wire round them;
some industrial properties do, and until now no works had a fence or wall
at all. "Some" and the mix below are the generator's own choice, not a
measurement: provisional until the owner has seen them on a map.

A site is the works' halls with their asphalt yards (#428) taken together:
the yard belongs to the building, so the site does too (no land-use polygon
is used, as for the yards, #55). The fence stands just outside the asphalt.

Only families ``config.barriers`` already lays (measured there): no new
prefab comes with this.
"""

from __future__ import annotations

INDUSTRIAL_FENCES_ENABLED = True

# The share of the industrial sites that are enclosed ("some").
INDUSTRIAL_FENCE_SHARE = 0.6
# What an enclosed site is enclosed with (config.barriers FAMILIES keys):
# the net fence with barbed wire most, a concrete or a brick wall the rest.
INDUSTRIAL_FENCE_FAMILIES: dict[str, float] = {
    "net_fence_03": 60.0,
    "concrete_wall_01": 25.0,
    "brick_wall_02": 15.0,
}

# A wall is for a real hall: a site whose halls cover less than this (a
# pump house, a transformer hut: Lanna has a 2 x 2 m one) gets the net
# fence when it is enclosed, never 85 m of brick wall round a hut.
INDUSTRIAL_WALL_MIN_HALL_M2 = 100.0
INDUSTRIAL_FENCE_SMALL_FAMILY = "net_fence_03"

# The fence stands this far outside the yard's asphalt (config.surfaces
# YARD_SURFACES: 8 m from a works' walls) ...
INDUSTRIAL_FENCE_OUTSIDE_YARD_M = 1.0
# ... and should a works ever have no yard of its own, this reach.
INDUSTRIAL_FENCE_DEFAULT_REACH_M = 8.0
# Halls whose fence lines would stand closer than twice this are one site:
# no alley between two fences.
INDUSTRIAL_FENCE_JOIN_M = 6.0

# The gate: a gap this wide (lorries) at the point of the fence nearest a
# road, when no road ends in the site (such a road cuts its own gap). A
# road passing along the site is not a way in: the fence runs along its
# edge and the gate is cut in that frontage.
INDUSTRIAL_FENCE_GATE_WIDTH_M = 8.0
INDUSTRIAL_FENCE_ROAD_REACH_M = 150.0

# A mapped fence or wall within this distance of the site, for at least
# this length, already encloses it: the mapper drew the property's own
# fence, and a second one inside it is wrong.
INDUSTRIAL_FENCE_MAPPED_REACH_M = 40.0
INDUSTRIAL_FENCE_MAPPED_MIN_M = 20.0
# A stretch of the line this close to any mapped barrier or hedge is left
# out (as round the gardens).
INDUSTRIAL_FENCE_OSM_BARRIER_M = 3.0
# Off a house's plot (#466): its own fence or hedge stands on its edge.
INDUSTRIAL_FENCE_PLOT_CLEARANCE_M = 0.5
# Off other buildings' walls and off a road's built edge.
INDUSTRIAL_FENCE_BUILDING_CLEARANCE_M = 1.5
INDUSTRIAL_FENCE_ROAD_CLEARANCE_M = 1.0

# A stretch shorter than this is not laid: a stub of wall between two
# neighbours' fences is nothing a works builds.
INDUSTRIAL_FENCE_MIN_RUN_M = 6.0

INDUSTRIAL_FENCE_SEED = "industrial-fence-562"
