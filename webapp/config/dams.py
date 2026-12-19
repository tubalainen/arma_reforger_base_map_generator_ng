"""
Dams (#605).

OSM draws a dam as ``waterway=dam``: a line along its crest, or a closed way
round its outline. Until #605 dams were never fetched, so a dam left no trace
in the terrain: the water carve cut straight through it. Each dam is now
raised as an earth embankment (``services.dams``): a level crest, side slopes
down to the ground and the water on either side, a gravel top and grass on the
slopes.
"""

from __future__ import annotations

# The crest width of a dam drawn as a line without a ``width`` tag. Two
# terrain cells or more at the 2 m grid, so the top is a flat walkway and not
# a ridge.
DAM_CREST_WIDTH_M = 5.0
# A ``width`` tag is trusted between these.
DAM_MIN_CREST_WIDTH_M = 3.0
DAM_MAX_CREST_WIDTH_M = 30.0

# The crest stands this much above the highest water next to it (the
# upstream level), so the water surface the map draws never covers it.
DAM_FREEBOARD_M = 1.0
# How far from the crest the water levels are read.
DAM_WATER_REACH_M = 12.0
# The ground at an end of the dam (its abutment on the bank) is read this far
# round the end point: the median of what is there.
DAM_ABUTMENT_RADIUS_M = 4.0

# The side slopes: metres out per metre down (1:2, an earth embankment).
DAM_SIDE_SLOPE_RUN = 2.0
# The fill never spreads further than this from the crest.
DAM_MAX_SLOPE_REACH_M = 30.0
# Nor raises the crest more than this above the ground it stands on: a dam
# line drawn in the wrong place (across a valley it does not hold) must not
# build a wall across the map.
DAM_MAX_HEIGHT_M = 15.0

# The small buildings at a dam (owner, 2026-12-17, #605: "Ta bort"): a hut
# or shed within this distance of a dam is the dam's gate house, and goes
# with it rather than standing as a garage on the embankment.
DAM_BUILDING_CLEAR_M = 5.0
# Only buildings this small (footprint): a house beside a dam stays.
DAM_BUILDING_MAX_AREA_M2 = 100.0
# #624 (owner, 2026-12-19): the dam's power station goes with it too, at any
# size: a building OSM tags ``power=generator`` or ``power=plant`` within
# this distance of a dam. It stands at the dam's downstream foot (the
# owner's SE_59N_15E station: 253 m², its nearest wall 11 m from the dam's
# line), further out than a gate house, and the catalogue has no power
# station: it became a red hayloft on the tailrace.
DAM_POWER_BUILDING_CLEAR_M = 30.0
DAM_POWER_BUILDING_VALUES = ("generator", "plant")
