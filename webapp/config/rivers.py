"""
Water in rivers, streams and canals (#569).

Until #569 every flowing line was written as a bare spline and was dry in
game; only standing water had a generator (#492). The base game has one river
generator, ``R_RiverMedium_01`` (``RiverEntity``, RiverSurface_01 water). Its
child on a spline draws a ribbon of water ``Width`` metres wide along the
spline, at the spline's height plus ``SplineOffsetUp``. Measured 2026-12-16
in the World Editor (Tools 1.9.0.42, a copy of the owner's Lanna map): water
at once from the layer text, 3 m and 6 m wide in the carved channel, with no
build step and no flow map. Written as Workbench saves it on GRAD Zuhak and
GITFur: the child carries ``coords 0 0 0``, ``Width``, ``SplineOffsetUp`` and
a ``GUID`` of its own (the flow map a Workbench build writes is named after
that GUID, ``.Rivers/<GUID>_flow.edds``).

The water flows from the spline's last point to its first (#599): on GRAD
Zuhak and GITFur every spline drawn source first carries ``ReverseFlow 1``
and every one drawn mouth first the default, and Bad Orb's are all mouth
first. The project generator writes each stretch mouth first.
"""

from __future__ import annotations

RIVER_GENERATOR_CLASS = "RiverEntity"
RIVER_GENERATOR_PATH = "Prefabs/WEGenerators/Water/River/R_RiverMedium_01.et"

# path -> resource GUID, from the game's resourceDatabase.rdb (1.9.0.37).
RIVER_PREFAB_GUIDS: dict[str, str] = {
    RIVER_GENERATOR_PATH: "B7B923DFE6B4F9B9",
}

# The water types that get water (owner, 2026-12-16): streams, rivers and
# canals. Ditches and drains stay dry, and so does any waterway tagged
# intermittent (OSM ``intermittent=yes``, Lantmäteriet's ``persistence``).
WET_WATER_TYPES: tuple[str, ...] = ("river", "stream", "canal")

# The water surface sits this far below the level the heightmap carved the
# channel under (carve_flowing_water): the channel's banks start at that
# level, so the water stays inside them.
RIVER_SURFACE_BELOW_LEVEL_M = 0.15

# A sample is wet only where the water stands at least this deep over the
# lowest ground across the channel ...
RIVER_MIN_DEPTH_M = 0.05
# ... and the ground on each side rises to within RIVER_SPILL_TOLERANCE_M of
# the water somewhere between the channel's edge and the top of the bank the
# carve ramped up to it: otherwise the water would spill over a lower bank (a
# wetland levelled after the carve, a lake's shore blend).
RIVER_SPILL_TOLERANCE_M = 0.10

# The wet channel is painted as gravel this far beyond the water's edge on
# each side, so the 2 m mask cells cover the whole ribbon.
RIVER_BED_MARGIN_M = 0.5

# Dry where a road crosses on its embankment (the culverts of #336): the
# crossing's half road (``road_half_m``) plus this.
RIVER_CROSSING_CLEAR_M = 1.5

# Dry inside standing water, the sea and the river areas that got a Lake
# Generator, and as far beyond them as their own ring lies (#622: a lake's
# ``config.lakes.lake_ring_buffer_m``, a river area's
# RIVER_AREA_RING_BUFFER_M and a cell): the lake's water reaches that far.

# #628 (owner, 2026-12-18: 0.6-0.8 m of water in a stream, in a wider
# channel): a stream's channel is cut this far below its level at the
# centre and half of it one cell to each side; the banks rise from there.
# It was 0.6 m and 0.3 m: 0.33 m of water at the median on SE_59N_15E, with
# the bed showing through. On the 2 m grid the water is about 7 m wide.
# Rivers, canals, ditches and drains keep their profile.
# 1.03 since v2.0.0 (#717): the narrower channel below gave a median of
# 0.62 m on SE_59N_15E at 1.0 (0.68 m before). 1.04 and deeper leave the
# water's edge 0.12 m over the ground past a Large mouth's narrowing on a
# 60 deg stream (#686), so not deeper until that is settled.
STREAM_DEPTH_M = 1.03

# Owner 2026-12-20 (v2.0.0): a small stream's water was 7-8 m wide; it is
# narrower now, at the same depth. Its channel is cut by the true distance
# from each vertex to its line (in cells): full depth within
# STREAM_CORE_FULL_PX, none from STREAM_CORE_ZERO_PX, straight between, and
# its bank ramp is STREAM_BANK_SHORTER_PX cells shorter than a river's.
# Before, the depth went by the distance to the nearest centre cell: the
# line's cell at full depth and one each side at half. 3-4 m of water is not
# reachable on the 2 m grid: with a one-vertex floor the terrain's cells,
# split on one diagonal, put the ground between two floor vertices of a
# diagonal stream on two bank vertices, and the water stood under the ground
# on 15 % of a 45 degree line (output/tmp/v2/streams/angle.py). This is the
# narrowest channel with water over its whole line at every angle: on
# synthetic ground 6.0 m of water at the median (7.96 m before), 0.75 m deep
# (0.79), at least 0.38 m at 45 degrees. Field watercourses keep #621's.
STREAM_CORE_FULL_PX = 0.5
STREAM_CORE_ZERO_PX = 1.0
STREAM_BANK_SHORTER_PX = 1

# #620 (owner: the water's width follows the channel): a stream's water is
# as wide at each point as its carved channel there, from where the ground
# reaches the water on one side to where it does on the other (searched in
# steps of STREAM_BANK_STEP_M, STREAM_MAX_HALF_WIDTH_M out at most), with
# RIVER_AREA_EDGE_OVERLAP_M into each bank so the terrain draws the
# waterline. It was a ribbon 3 m wide everywhere, whose straight edges stood
# 0.19 m over the bed (median, SE_59N_15E) inside a wider channel.
STREAM_WIDTH_TYPES = ("stream",)
STREAM_BANK_STEP_M = 0.5
STREAM_MAX_HALF_WIDTH_M = 6.0
STREAM_MIN_WIDTH_M = 1.5
# The widths are smoothed over this length (and never wider than measured).
STREAM_WIDTH_SMOOTH_M = 9.0
# #620: a stretch that ends on dry ground (the channel got too shallow, or
# its banks too low) does not end as a cut-off sheet standing over the bed:
# over its last STREAM_END_TAPER_M the water narrows to STREAM_END_WIDTH_M
# and sinks to STREAM_END_SINK_M under the bed. A stream that starts from
# nothing (a source) does so over STREAM_SOURCE_TAPER_M. Not where the water
# ends at a pipe's mouth, at standing water or at the water it joins.
STREAM_END_TAPER_M = 5.0
STREAM_SOURCE_TAPER_M = 15.0
STREAM_END_WIDTH_M = 0.5
STREAM_END_SINK_M = 0.1
# At a source the carve's channel grows over the same length, from this
# share of its depth: it began as a pit of full depth at the line's first
# point.
STREAM_SOURCE_DEPTH_SHARE = 0.25

# --- #620 (owner, 2026-12-18): a stream's bed and banks are not ruled lines.
# The bed's depth varies by this much in all (half of it either way about
# STREAM_DEPTH_M, so the water stays 0.6-0.8 m deep at the median), in
# pools and shallows a few metres long.
STREAM_BED_NOISE_M = 0.2
STREAM_BED_NOISE_WAVE_M = 8.0
# The bank's ramp is this share longer or shorter along the stream.
STREAM_BANK_NOISE_SHARE = 0.3
STREAM_BANK_NOISE_WAVE_M = 14.0
# The slight meander (at most 0.4 m): the deep side of the channel wanders
# from one bank to the other. The cell beside the line's is cut to half the
# depth; this share more on one side and less on the other moves the
# water's edge about 0.2 m on each side on a 2 m grid, and the middle of
# the water with it. (The line's own cells cannot move 0.4 m on that grid.)
STREAM_MEANDER_SHARE = 0.4
STREAM_MEANDER_WAVE_M = 30.0

# --- #621 (owner, 2026-12-18: the dug watercourses between fields hold
# water, narrower and shallower than a forest stream, with more stones on
# their banks). A stream is a field watercourse where it has no name, runs
# straight (chord over path, FIELD_STREAM_WINDOW_M to each side) and has a
# crop field on both sides (at one of FIELD_STREAM_PROBES_M from the line),
# for FIELD_STREAM_MIN_RUN_M or more. There its channel is one cell wide and
# FIELD_STREAM_DEPTH_M deep, and its water at most
# 2 x FIELD_STREAM_MAX_HALF_WIDTH_M wide: about 0.5 m of water 4 m wide on
# SE_59N_15E's 2 m grid (0.6 m gave 0.33 m, the bed showing through as on
# #628; a channel one cell wide is read between two cells where the line
# runs between them). The depth changes over FIELD_STREAM_RAMP_M where a
# stream runs from forest into a field.
FIELD_STREAM_DEPTH_M = 0.9
FIELD_STREAM_PROBES_M = (8.0, 14.0)
FIELD_STREAM_STRAIGHT = 0.98
FIELD_STREAM_WINDOW_M = 40.0
FIELD_STREAM_MIN_RUN_M = 80.0
FIELD_STREAM_MAX_HALF_WIDTH_M = 2.0
FIELD_STREAM_RAMP_M = 10.0

# #628 (owner, 2026-12-18: a fall of 2.5-5 m in a stream has water over
# it): where the water surface drops more than this from one carved sample
# to the next, the depth is read over the lowest ground across the channel
# only. The ground at the written point itself is a blend of the lip and the
# foot there, and stood above the falling water.
RIVER_FALL_STEP_M = 0.25
# This far up and down the line from a fall, a bank lower than the water does
# not make it dry: at the lip the ground drops away to one side as well, and
# the stream is drawn over it all the same.
RIVER_FALL_REACH_M = 12.0

# #626: a tributary's water runs this far into the water of the line it
# joins (the two sheets overlap by this much and no more), so no dry strip
# is left between them.
RIVER_JOIN_OVERLAP_M = 1.0

# Dry gaps no longer than this (metres along the line) are filled when
# nothing hard (a crossing, standing water) makes them: one low bank pixel
# should not cut a stream in two.
RIVER_GAP_FILL_M = 4.0

# A wet stretch shorter than this is not written: no puddles.
RIVER_MIN_STRETCH_M = 15.0

# The written spline: the carved line's samples simplified with
# Douglas-Peucker in plan and height (the height weighted by
# RIVER_SIMPLIFY_HEIGHT_WEIGHT), with no two points further apart than
# RIVER_MAX_POINT_SPACING_M. The probe's 6 m spacing drew clean water.
RIVER_SIMPLIFY_TOLERANCE_M = 0.25
RIVER_SIMPLIFY_HEIGHT_WEIGHT = 8.0
RIVER_MAX_POINT_SPACING_M = 12.0

# A stretch with more points than this is written as several splines that
# share their end points.
RIVER_MAX_SPLINE_POINTS = 400

# A river area gets a Lake Generator only when at least this share of the
# vertices inside its ring carry its flat level (the ring is buffered, so
# its edge reaches past the area).
RIVER_AREA_MIN_LEVEL_COVERAGE = 0.5

# #633: a river area's ring is pushed out by one terrain cell and this much
# before it is written (lakes the same since #622). The carve cuts every
# cell the area touches, up to a cell beyond its outline, so that far out
# the ground is still the bed (0.3-0.6 m under the level on SE_59N_15E with
# a ring 1 m out); a metre further it is the shore, and the sheet ends in it.
RIVER_AREA_RING_BUFFER_M = 1.0
# ... and it gets no Lake Generator where the finished ground along that ring
# lies more than RIVER_AREA_FLOAT_TOLERANCE_M below the level on more than
# RIVER_AREA_MAX_FLOATING_SHARE of it: the sheet would end in the air. The
# inlet and the outlet are part of the ring, so the share is not zero.
RIVER_AREA_FLOAT_TOLERANCE_M = 0.3
RIVER_AREA_MAX_FLOATING_SHARE = 0.25

# No two points of a spline closer than this (the ends of a stretch apart):
# point pairs a metre apart beside 10 m segments are where Workbench reported
# degenerate triangles in the river mesh (86 on Lanna, drawn as red quads;
# the level's steps are eased into slopes too, river_water._ease_steps).
RIVER_MIN_POINT_SPACING_M = 3.0
# A corner's end cut (half the width x tan(turn / 2)) may take at most this
# share of the shorter segment beside it: Workbench's smoothed river line
# turns on a radius of about half a segment over tan(turn / 2), and its
# inner edge folds ("Degenerated triangles detected") past that.
# 0.5 puts the curve's radius exactly at half the width; 0.4 keeps a
# fifth in hand (bugfix round 1: 14 folds were left at 0.5 on SE_59N_15E_RF).
RIVER_CORNER_CUT_SHARE = 0.4
# A river (not a stream in its channel) narrows to this share of its width
# at such a corner before the corner point is dropped.
RIVER_CORNER_MIN_WIDTH_SHARE = 0.6
# The water's width changes by at most this many metres a metre along the
# line (only narrowing; a river area's line keeps its width).
RIVER_WIDTH_RAMP_SHARE = 0.5

# A river spread across its area (per-point widths) keeps no segment more
# than this many times as long as its neighbour. Workbench smooths the spline,
# and a short segment beside a long one swings the curve wide enough to fold
# the water's edge. Isar E2E, 2026-12-17: dropping points at tight bends left
# a 16.8 m segment beside a 3.3 m one, and Workbench reported degenerate
# triangles there. Segments 2.5 times their neighbour were drawn cleanly.
RIVER_AREA_SEGMENT_RATIO = 3.0

# Step 2 (#569): a river drawn as an area that slopes. Its floor is carved
# across the whole area (``_carve_flowing_areas``: a bowl below the level of
# the nearest centre-line sample, at that level on the shore), so the water
# spans the area: at each sample of the centre line, from the bank on one side
# to the bank on the other (where the ground rises to the water), centred
# between them, as a width per spline point (``RiverPointData`` with
# ``WidthOverride Fixed`` and ``FixedWidth``, as GRAD Zuhak writes it and as
# Arland carries it; the engine takes 0.1-100 m).
RIVER_AREA_MAX_WIDTH_M = 100.0
# The water reaches this far past each bank, under the rising ground, so no
# dry strip shows at the shore.
RIVER_AREA_EDGE_OVERLAP_M = 0.5
# The bank search steps out from the centre line this far at a time.
RIVER_AREA_BANK_STEP_M = 1.0
# Widths and centre shifts are a running median over this length of river:
# a tributary's mouth or a bay must not make the water bulge.
RIVER_AREA_SMOOTH_M = 24.0
# The water is moved over to the middle of the area by at most this much per
# metre along the river (0.5: 27 degrees), from nothing where the line enters
# the area: the spline's cross-section, and the water's edge, tilt with it.
RIVER_AREA_SHIFT_RATE = 0.5
# Douglas-Peucker weight on the width (a width change of 1/weight metres
# counts as RIVER_SIMPLIFY_TOLERANCE_M), so the spline keeps a point where
# the river widens or narrows.
RIVER_SIMPLIFY_WIDTH_WEIGHT = 0.25

# The per-point width block, as Workbench saves it (GRAD Zuhak's water layer,
# every point; Arland carries the same class and fields). The quoted ID is
# what Zuhak writes on every RiverPointData; it is not in Arland's binary
# world, so it is not a class constant we have seen twice.
RIVER_POINT_DATA_ID = "{0000000031BA958C}"

# The child's SplineOffsetUp: the spline is written at the water surface.
RIVER_SPLINE_OFFSET_UP = 0.0

# --- #826: a stream drawn along a road gives way to it. Its line is moved so
# that it lies this far outside the road's built edge: the channel's cells (up
# to 3 m from the line) and a level cell beside the carriageway.
STREAM_BESIDE_ROAD_CLEAR_M = 5.0
# Never further than this from where the map has it, ...
STREAM_BESIDE_ROAD_MAX_M = 10.0
# ... with at most this much sideways a metre along, ...
STREAM_BESIDE_ROAD_EASE = 0.5
# ... not within this distance of where any water crosses a way or railway
# (a pipe is often a way of its own): a chain of pipes reaches up to 20 m
# out, and the water narrows to its mouth from there.
STREAM_BESIDE_ROAD_CROSSING_M = 30.0
# ... and not nearer to a building than this (a building in the water is
# dropped, #622).
STREAM_BESIDE_ROAD_BUILDING_M = 4.0

# --- #831: a path drawn along a stream gives way to it (owner's round 5: the
# brook keeps its line). The path's edge comes this far from the stream's line,
PATH_BESIDE_STREAM_CLEAR_M = 3.0
# never further than this from where the map has it, ...
PATH_BESIDE_STREAM_MAX_M = 3.5
# ... not within this distance of a place where water crosses a way (nearer, the
# ground at the fords changes), ...
PATH_BESIDE_STREAM_CROSSING_M = 12.0
# ... and its edge not nearer than this to a house, a road's edge or a fence.
PATH_BESIDE_STREAM_KEEP_OFF_M = 0.5
