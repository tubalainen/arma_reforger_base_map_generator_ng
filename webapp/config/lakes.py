"""
Lake / water-body classification + Enfusion Lake Generator prefab catalog.

Same architecture as config.buildings and config.forests: catalog ships empty.
Populate KNOWN_LAKE_PREFABS with confirmed LG_*.et paths from a stock
Reforger install and the water layer will auto-attach the generator child to
every matching lake/pond/reservoir spline on the next generation.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Lake geometry / bathymetry tuning (issue #160, closes #106)
# ---------------------------------------------------------------------------
# Reporter feedback: generated lakes are "för grunt" (too shallow) and the
# splines "för små" (too small) — there is no margin to work with when placing
# a Lake Generator, and small inland lakes barely dip below the shoreline.
#
# LAKE_RING_BUFFER_M pushes every standing-water ring outward before it is
# emitted as a spline. Applied in projected local metres, after elevation
# sampling and before terrain clipping, so the buffer is exact and can't push
# a ring outside the map.
#
# #622 (owner, 2026-12-19): the ring is one terrain cell and this much out of
# the source shoreline (``lake_ring_buffer_m``), as a river area's is (#633).
# It was 5 m, from when the spline held no water (#160: "room for the Lake
# Generator"). Since #492 the spline holds a Lake Generator whose water fills
# every bit of ground inside it that lies below the level, so the ring is the
# water's edge: 5 m out it flooded the low ground at an outlet and the
# garages beside a pond. Not less than a cell and a metre either: the lake
# is carved on the heightmap's cells, up to one cell beyond its outline, and
# a sheet that ends before the bank leaves a strip of bare bed. Measured on
# SE_59N_15E (2 m cells, 30 lakes, 9 km of shore), the share of the ring's
# length over ground more than 0.05 m / 0.3 m below the level:
#   0 m 79 % / 64 %, 1 m 39 % / 21 %, 2 m 11 % / 2.9 %, 3 m 5.8 % / 2.0 %,
#   4 m 6.0 % / 3.1 %, 5 m 6.8 % / 4.1 %.
# What is left at 3 m is the outlets and inlets, where the ground does fall
# away; further out the ring only finds more of it.
LAKE_RING_BUFFER_M = 1.0


def lake_ring_buffer_m(cell_size_m: float) -> float:
    """How far a standing-water ring lies outside its source shoreline on a
    ``cell_size_m`` grid: one cell (the carve's reach) plus
    ``LAKE_RING_BUFFER_M``."""
    return LAKE_RING_BUFFER_M + float(cell_size_m)


# #622: a tongue of land between two stretches of a lake's ring that leaves
# less than twice this much between them is under the ring: what a closing
# by this much adds to the ring is added (``building_water.grown_ring``).
# A spit 7-12 m wide stood 1-6 m wide between the 3 m rings on its two
# sides, half of it carved below the level, and showed as a straight-edged
# hole in the sheet; the 5 m ring had swallowed it. At 2 m cells: tongues
# under 12 m wide. Measured on that spit (SE_59N_15E, 43 m2 between the
# rings, 23 m2 of it below the level), the ground left bare below the level:
#   0 m 23 m2, 1 m 20 m2, 2 m 19 m2, 2.5 m 13 m2, 3 m 0 m2.
# The written ring is simplified after this, so a change here moves a few
# of its other points by a metre or two as well.
LAKE_RING_CLOSE_M = 3.0

# ---------------------------------------------------------------------------
# The shore holds the water (#646, ``services.lake_rims``)
# ---------------------------------------------------------------------------
# The Lake Generator fills all ground inside the ring that is lower than the
# level; where the ground at the ring is lower too, the sheet ends in the
# air. Measured on SE_59N_15E (32 rings with water, 10.7 km): 53 m of ring
# on 5 bodies, up to 5.5 m above the ground, every stretch at an outlet over
# a dam or weir that is in the elevation data but not on the map, or where a
# stream's channel was cut through the shore.
#
# The ground is held this far above the water's level ...
LAKE_RIM_LIP_M = 0.2
# ... from the water out to the ring and this many cells beyond it: the
# ring's ground is read between vertices up to a cell's diagonal from it.
LAKE_RIM_CELLS = 2
# Beyond that the bank falls at 1 : this (a dam's side slope, ``config.dams``).
LAKE_RIM_SLOPE_RUN = 2.0
# Never raised by more than this: a lake drawn across a hillside must not
# build a wall. The largest fill the measured map needs is 5.6 m.
LAKE_RIM_MAX_FILL_M = 6.0
# A stream, river or canal with water that meets the lake no more than this
# far below its level keeps its channel through the bank (water meets
# water); a lower one gets the bank across it and comes out at its foot. The
# river areas' own tolerance (``RIVER_AREA_FLOAT_TOLERANCE_M``).
LAKE_RIM_MOUTH_TOLERANCE_M = 0.3

# Deepest point of a lake, in metres below its water surface. The old value of
# 8 m was rarely reached (see LAKE_SHORE_SLOPE_M_PER_M).
LAKE_MAX_DEPTH_M = 15.0

# Depth gained per metre of distance from shore. This — not LAKE_MAX_DEPTH_M —
# is what made small lakes shallow: depth ramps linearly from the shore, so at
# the old 0.3 m/m a lake had to be ~27 m from shore to centre before it reached
# 8 m. At 0.5 m/m a 30 m-wide pond reaches 7.5 m at its centre.
LAKE_SHORE_SLOPE_M_PER_M = 0.5

# Land this many pixels beyond a lake, pond or wetland polygon is blended
# toward the water surface by the levelling. The surface masks paint no slope
# rock on that carved bank (#411).
LAKE_SHORE_BLEND_PX = 3

# ---------------------------------------------------------------------------
# Sea / ocean bathymetry (issue #193)
# ---------------------------------------------------------------------------
# A sea is not a big lake. Lakes get one linear ramp from the shore; a coast
# has a shallow shelf you can wade and swim off, then a drop to real depth.
# The reporter asked for exactly that: "a shoreline for a realistic number of
# metres where the depth gradually increases up to max 10 horizontal metres
# and 2 vertical metres off shore, where the depth drops off dynamically to
# 30-100 metres".
#
#   depth(d) =  SEA_SHELF_DEPTH_M * d / SEA_SHELF_WIDTH_M          d <= shelf
#               SEA_SHELF_DEPTH_M + (d - shelf) * dropoff_slope     d >  shelf
#   capped at the region's own max depth.

# The wadeable shelf: 2 m down over the first 10 m out from the shore.
SEA_SHELF_WIDTH_M = 10.0
SEA_SHELF_DEPTH_M = 2.0

# Past the shelf the floor falls away. 0.5 m/m puts a region 100 m from shore
# at ~47 m, and one 200 m out at the 100 m ceiling.
SEA_DROPOFF_SLOPE_M_PER_M = 0.5

# "Dynamically to 30-100 m": each sea region gets its own ceiling, scaled by
# how far offshore it actually reaches, so a narrow strait does not get an
# abyss and open ocean is not capped at wading depth.
SEA_MIN_DEPTH_M = 30.0
SEA_MAX_DEPTH_M = 100.0

# Offshore distance at which a region earns the full SEA_MAX_DEPTH_M ceiling.
# Below it the ceiling is interpolated from SEA_MIN_DEPTH_M.
SEA_FULL_DEPTH_DISTANCE_M = 1500.0

# "Only where there clearly is a larger body of water."
#
# **Touching the map edge is the real discriminator**, not how much water there
# is. A sea continues past the selection; a lake that fits entirely inside the
# map is a lake however large. That test works identically for an island (sea
# on all sides) and for a shoreline map (sea on one side) — both are equally
# valid selections, and a coverage fraction does not distinguish them.
#
# The area floor is only a guard against a stray mis-tagged sliver, so it is
# deliberately small. It was 2% until a coastline map made the point that a
# mostly-inland selection with a strip of coast in one corner is legitimate and
# would have been rejected. The semantic signal is already strong before we get
# here: _synthesize_sea_mask only returns pixels derived from features the
# provider tagged as coastline (OSM natural=coastline, Marktacke "Hav").
SEA_MIN_AREA_FRACTION = 0.002
SEA_MUST_TOUCH_MAP_EDGE = True

# water_type → Enfusion LG_*.et path (#492). Every standing water spline gets
# a Lake Generator child, so the lake has water in game and the map exporter
# (MapDataExporter, the in-game map's .topo) writes it to the WATR chunk:
# measured 2026-12-14, Arland's WATR comes entirely from its 22
# LakeGeneratorEntity and 3 RiverEntity, and five generated lakes given
# LG_Lake_01 took SE_59N_13E's WATR from empty to 26 KB.
#
# The 1.9.0.37 resource database has five lake generators in
# `Prefabs/WEGenerators/Water/Lake/`: LG_Lake_01, LG_LakeDirty_01,
# LG_LakeMountain_01, LG_CainLake_01 and LG_DirtyDrainage_01. LG_Lake_01
# (PondSurface_01 water) is the natural one; LG_LakeDirty_01 is pool water.
LAKE_GENERATOR_CLASS = "LakeGeneratorEntity"
LAKE_GENERATOR_PATH = "Prefabs/WEGenerators/Water/Lake/LG_Lake_01.et"

# path → resource GUID, from the game's resourceDatabase.rdb (1.9.0.37).
LAKE_PREFAB_GUIDS: dict[str, str] = {
    LAKE_GENERATOR_PATH: "1F2254A7C9C8AA57",
}

KNOWN_LAKE_PREFABS: dict[str, str] = {
    "lake": LAKE_GENERATOR_PATH,
    "pond": LAKE_GENERATOR_PATH,
    "reservoir": LAKE_GENERATOR_PATH,
    "water": LAKE_GENERATOR_PATH,
}

# The water surface (#492). The heightmap gives every connected standing-water
# region one level (flatten_water_in_heightmap); the lake spline is written
# flat, LAKE_SURFACE_BELOW_LEVEL_M under that level, and the generator's
# water sits on the spline whether or not it flattens by the bottom plane (it
# does not move the terrain either way: measured, no change at 30 samples on
# five lakes). A ring with no levelled pixel under it gets no generator.
#
# The level is read at the ring's interior points, at most this many.
LAKE_LEVEL_MAX_SAMPLES = 400

# #903 (owner, 2026-12-30): the water of a lake, a pond and a river area
# carved flat lies this far below the level its shore is shaped to, and its
# bed is carved that much deeper. The sheet reaches the ring, 3 m outside the
# shoreline at 2 m cells, and was hidden there by LAKE_RIM_LIP_M (0.2 m) of
# ground beside a bed that falls a metre a cell on a small lake. Redrawn from
# every 2nd / 4th / 8th vertex, as terrain is at a distance, that ground
# dropped below the sheet over 33 % / 56 % / 56 % of the strip round the 37
# lakes under 5000 m2 of one 9 km map (13 % / 27 % / 44 % round all 82), and
# the water showed through the bank in straight-edged patches that changed as
# one walked round the lake. With the sheet 0.5 m lower: 0.8 % / 23 % / 37 %
# (1.0 m: 0.6 % / 6.8 % / 20 %). Not more than this: a stream's channel is
# STREAM_DEPTH_M (1.03 m) deep where it meets the lake, and the lake's water
# has to stand in it.
LAKE_SURFACE_BELOW_LEVEL_M = 0.5
# A stream or river meets that water at its own height: its surface is no
# higher than this far under the lake's water where it enters or leaves it,
# and comes down to it over its last metres upstream, this much steeper than
# it ran (0.4 m in 13 m). Downstream of a lake it stays at the lake's water
# until its own profile falls below it.
LAKE_MOUTH_BELOW_WATER_M = 0.05
LAKE_MOUTH_SLOPE_M_PER_M = 0.03
# Where that stream's water ends and the lake's begins there must be no bare
# bed (#903): the stream's ribbon ends square where the raster says the ring
# is, the ring is the shoreline simplified to a few points, and a straight-
# edged patch of carved channel lay between them under no water (28 of 82
# lakes on a 9 km map). So the lake's ring grows a tongue out to every end of
# river water that lies within LAKE_MOUTH_REACH_M of it in plan and within
# LAKE_MOUTH_STEP_M of its water in height (an end over a fall is further off
# and keeps its own end). The tongue is the stream's water wide there and
# LAKE_MOUTH_SIDE_M more on each side, and lies LAKE_MOUTH_OVERLAP_M over the
# ribbon's end, as a tributary's water lies over the river it joins
# (RIVER_JOIN_OVERLAP_M). Every mouth measured lay within 2.8 m of its ring.
LAKE_MOUTH_REACH_M = 8.0
LAKE_MOUTH_STEP_M = 0.25
LAKE_MOUTH_OVERLAP_M = 1.0
LAKE_MOUTH_SIDE_M = 0.3
# The tongue's outline carries a point every this many metres. The water is
# laid inside the straight lines between a ring's points; the spline itself is
# drawn as a uniform Catmull-Rom curve through them (closed_spline), and
# through a tongue's four corners alone that curve swings a third of the
# tongue's width off it and crosses the ring.
LAKE_MOUTH_POINT_SPACING_M = 2.0
# No Lake Generator's ring lies over another's (#903): a lake's ring is 3 m
# outside its shore and a flat river area's a cell and a metre outside its
# own, so where the two bodies touch they overlapped over a strip, two sheets
# 4 to 16 mm apart in height over 80 to 330 m2. The ring written later gives
# way; a piece of it smaller than LAKE_SHEET_MIN_PIECE_M2 is not written, and
# a spike of it thinner than LAKE_SHEET_MIN_NECK_M goes too.
LAKE_SHEET_MIN_PIECE_M2 = 4.0
LAKE_SHEET_MIN_NECK_M = 1.5
# The two rings are not cut to one line: the later one keeps this much of the
# strip, so the sheets lap by a hand's breadth and no hairline of bed shows
# between them. The line it is cut to is the earlier water's edge as the Lake
# Generator lays it: the straight lines between that ring's points
# (lake_sheets.sheet_polygon). Cut to the curve the spline is drawn as, a
# river area's ring stood 0.7 m off a lake's water along a 15 m edge, and the
# bed between them lay bare (seen in Workbench, 2026-12-30).
LAKE_SHEET_SEAM_M = 0.2
# Where the curve Enfusion draws through a ring crosses itself, a point of the
# ring is dropped only if the triangle it spans is at most this big; otherwise
# points are added until the curve follows the ring. (A forest's outline may
# lose a zig-zag of up to 1500 m2; a tarn's ring is its water.)
LAKE_RING_SPIKE_MAX_M2 = 0.5

# #906: a Lake Generator whose spline is written with more than 128 points,
# the repeated closing point counted, builds no water at all. Workbench logs
# one line, "ENTITY (E): Too many points to generate, terminating", and the
# carved bed lies bare. Measured in Workbench 1.9.0.42 (2026-12-30) on nine
# rings over one bed: 126, 127 and 128 points wet (circles of 8 m and a
# rectangle), 129, 130, 131, 132 and 141 dry, a 3 m circle among them, so
# the size of the lake does not enter into it.
LAKE_GENERATOR_MAX_WRITTEN_POINTS = 128
# What a lake's ring is held to, closing point not counted, with the points
# of its tongues, the graded ones and the untangling ones all in: 125
# written, three under the generator's own limit. The limit was measured to
# the point, so the room is for what was not measured, not for the count.
# 120 (the cap natural outlines have, MAX_SPLINE_POINTS_NATURAL) was tried
# first: on the 82 lake rings of a 9 km map it sent two more rings down the
# fitting path, left one drawn curve crossing itself and took 190 m2 more
# off Bjorktjarnen's outline than 124 does.
LAKE_RING_MAX_POINTS = 124
# A ring over the cap is first written with the same water in fewer points
# (lake_sheets.written_ring): without the points along its tongues' straight
# sides, and graded less closely. A ring's edges are graded so that none is
# more than 3 times its neighbour (spline_spacing.MAX_SEGMENT_RATIO); these
# looser ratios are tried next. On Tysslingen (2.2 km2, 46 points, six
# stream mouths) the ring is 162 points graded at 3 and 113 at 6, its drawn
# curve simple both times.
LAKE_RING_LOOSER_RATIOS = (6.0, 12.0)
# Should it still not fit, the lake's own outline is thinned by as many
# points as the ring is over, at most LAKE_RING_FIT_TRIES times, down to
# LAKE_RING_MIN_OWN_SHARE of its points and never under
# LAKE_RING_MIN_OWN_POINTS. Past that tongues are left out, the narrowest
# streams' first: a shore thinned further leaves more bed bare than a
# stream's mouth does.
LAKE_RING_FIT_TRIES = 6
LAKE_RING_MIN_OWN_SHARE = 2.0 / 3.0
LAKE_RING_MIN_OWN_POINTS = 8
# Which outline point goes first: the one with the smallest triangle to its
# neighbours, a triangle of water (an outward corner) counted this many
# times one of bank (a hollow corner). On Bjorktjarnen (111 points, four
# mouths, 13 points to give up) even weights cut five pieces of 67 to
# 136 m2 off the lake, up to 7.6 m in from a ring that lies 3 m outside the
# shore: more bare bed than the tongues were made to cover.
LAKE_RING_THIN_WATER_WEIGHT = 8.0

# #905: a Lake Generator lays exactly its ring's water only when each of the
# ring's two sides runs strictly one way in x (the entity's own x), from the
# westmost point to the eastmost. Measured in Workbench 1.9.0.42, 2026-12-31
# (contract 11.92; services/lake_monotone.py).
# #911: and it lays that water once only where the ring has no hollow
# corner, so a ring is written as pieces that have none (2027-01-01). Such
# a piece runs one way in x as it is, but for the two rules below.
#
# Two neighbours on one written x lose water: 1 mm apart was enough on every
# test ring, 1 cm is written, well clear of what a 32-bit float holds 32 km
# from the map's corner. A long run of such points (a shore cut by the
# map's west or east edge, graded) is spread over LAKE_RING_PART_MAX_M at
# the most, a millimetre a point at the least.
LAKE_RING_PART_STEP_M = 0.01
LAKE_RING_PART_MAX_M = 0.05
# A cut between two of the ring's points makes them neighbours in both
# pieces, so it never joins two points closer in x than this.
LAKE_RING_CUT_MIN_DX_M = 0.01
# Every cut gets a point this far from each of its ends, in both pieces, and
# so does the shore edge to either side: the in-game map fills a lake from
# each spline's drawn curve, and without them the curves of two pieces part
# along the cut's first stretch (services/lake_monotone.pin_cuts).
LAKE_RING_CUT_PIN_M = 5.0


def validate_lake_prefab(water_type: str | None) -> str | None:
    """
    Return the verified LG_*.et path for a water body type, or None if not cataloged.
    None signals the water-layer emitter to fall back to spline-only mode.
    """
    if not water_type:
        return None
    return KNOWN_LAKE_PREFABS.get(water_type)
