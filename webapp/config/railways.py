"""Railways, step 1 of #355: the track bed and its ballast, base game only.

No rails are placed (that is step 2, with the Rail Enfusion Redux addon).
What a map with rail gets is the ground a track would lie on: a level bed
along every railway that runs on the ground, embankments and cuttings back to
the natural ground, a strip of the gravel surface on top, and nothing growing
or standing on it. A map without rail is left exactly as it was.

The numbers come from the study on #355 (docs/plans/RAILWAY_PLAN.md).
"""

# --- What counts as a railway -----------------------------------------------
#
# The OSM ``railway`` values that get a bed. Razed, proposed and construction
# lines are not there on the ground; platforms, turntables and the rest are
# not track. Trams and subways run in streets and tunnels.
RAILWAY_VALUES = ("rail", "light_rail", "narrow_gauge", "disused", "abandoned")

# What each way becomes:
#   line      a running line: bed, ballast and clearance
#   yard      a siding, spur, yard or crossover (``service=*``): the same,
#             with less clearance
#   bed       an abandoned line: the bed is still in the ground, but there is
#             no ballast to paint and the trees have come back
RAIL_KIND_LINE = "line"
RAIL_KIND_YARD = "yard"
RAIL_KIND_BED = "bed"

# --- The bed in the heightmap (services/road_bed.py) -------------------------
#
# Top of the bed, centre line to centre line of the shoulders: one standard
# gauge track. A double track is two OSM ways about 4.5 m apart, whose beds
# overlap into one 9 m bed. Narrow gauge is narrower.
RAIL_BED_WIDTH_M = 4.5
RAIL_BED_WIDTH_NARROW_M = 3.5
# Level beyond the top by this much (the terrain is a 2 m grid; the vertex
# just outside the top still shapes its edge).
RAIL_BED_MARGIN_M = 0.5
# The bed's height along a line is the natural ground smoothed with a Gaussian
# of this sigma: a railway climbs at a few percent at most, where a road
# follows the ground (ROAD_BED_PROFILE_SIGMA_M is 5 m).
RAIL_BED_PROFILE_SIGMA_M = 100.0
# At a bridge over water (#733) the ground beside it gives the line its height
# where it lies at most this far under the line further back: lower is the
# valley's side, not the railway.
RAIL_BANK_SLUMP_M = 0.5
# The bed runs out on the bank as far as it has to raise it by at most this:
# it tops the bank up to the deck's end, and does not fill the valley.
RAIL_BANK_FILL_M = 2.0
# At a level crossing the track comes down (or up) to the road's own height,
# eased in over this distance along the line on each side, so the road is
# hardly moved and the track's grade stays gentle (3 m over 150 m is 2 %).
RAIL_CROSSING_BLEND_M = 150.0
# Side slopes of embankments and cuttings: this many metres out per metre
# down or up (1:1.5).
RAIL_BED_SIDE_SLOPE = 1.5
# The slope reaches at most this far beyond the bed's edge (20 m of height at
# 1:1.5). Past it the ground is left as it is.
RAIL_BED_SLOPE_REACH_M = 30.0

# --- The surface ---------------------------------------------------------------
#
# The ballast is painted into the gravel mask (Pebbles_01.emat, a base-game
# material already in every map's palette), the width of the bed's top.
RAIL_BALLAST_MASK = "gravel"

# --- What is kept off the bed ---------------------------------------------
#
# Trees, scrub, hedges and forests keep this far from the centre line.
RAIL_CLEARANCE_LINE_M = 8.0
RAIL_CLEARANCE_YARD_M = 5.0
# A building whose prefab box reaches onto the top of the bed (half its width
# from the centre line, plus this) is not placed: OSM put it on the track.
# Buildings beside the track (a station) are kept.
RAIL_BUILDING_MARGIN_M = 0.5

# Property stamped on a rail feature that gets a bed: the bed's top width in
# metres. road_bed.py reads it to tell a rail piece from a road.
RAIL_BED_WIDTH_PROP = "rail_bed_width_m"
# Property stamped on a piece of bed that ends at a bridge (#733): the point
# on the bridge's other side, ``{"start": [lon, lat], "end": [lon, lat]}``.
RAIL_BRIDGE_PROP = "rail_bridge_to"
# The ends of a piece of bed ("start", "end") that meet a tunnel (#804).
RAIL_TUNNEL_PROP = "rail_tunnel_at"
