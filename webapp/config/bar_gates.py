"""Bar gates across the road where a barrier is mapped on it (#765).

Sources, in the owner's order (2026-12-22): the country's own source first
(Sweden: Topografi 50, ``config.user_geodata.POINT_SOURCES["bar_gate"]``),
then the OSM ``barrier=lift_gate|swing_gate`` nodes the barriers query (#389)
already fetches. The prefab is the one the military areas use
(``config.military.BAR_GATE``), written the same way, so its bar has the same
state: the prefab's own (closed; nothing is written that opens it). Decided
by the owner, 2026-12-23.

Constants only; the layout is ``services.bar_gates``. The one marked
PROVISIONAL is measured, not decided by the owner.
"""

from __future__ import annotations

from config.roads import ROAD_KIND_TRACTOR

BAR_GATE_SOURCE = "bar_gate"        # its name in POINT_SOURCES

# OSM ``barrier=*`` values of a node that is a bar gate when it is on a road.
BAR_GATE_OSM_VALUES: frozenset = frozenset({"lift_gate", "swing_gate"})

# Decided (owner, 2026-12-23): the road classes that get a gate: forest roads and tracks,
# service and unclassified roads. No larger public road, no residential
# street. Within 57.45-57.75 N 18.1-18.6 E (Visby) and 59.6-60.05 N
# 17.2-17.95 E (Uppsala) that keeps 243 of 352 OSM nodes (80 are on foot and
# cycle paths, 29 on residential and living streets).
BAR_GATE_HIGHWAYS: frozenset = frozenset({"track", "service", "unclassified"})
# A tractor road (#637) counts as a track, whichever source drew it.
BAR_GATE_ROAD_KINDS: frozenset = frozenset({ROAD_KIND_TRACTOR})
# Ways a barrier for vehicles is never on, unless they are a tractor road:
# they neither draw a national point to them nor make a junction.
BAR_GATE_NOT_ROADS: frozenset = frozenset({
    "path", "footway", "cycleway", "bridleway", "steps", "pedestrian", "corridor",
})

# PROVISIONAL: an OSM node this near a national point, on the same road or one
# that touches it, is the same barrier, and the national one stands. Measured
# in the two areas above (483 national points): 38 pairs lie 1.6-30.1 m apart
# in the Uppsala area and 5 lie 2.6-13.7 m apart in the Visby one, spread
# evenly; from 30 to 60 m they are sparse. The planner merges 37 and 4 of
# them. Of OSM gates on one road 3 pairs are under 50 m apart, the nearest
# 23.8 m.
BAR_GATE_SAME_M = 30.0

# A national point stands this far from its road's line at most. Measured: of
# 417 points 365 are within 8 m of an OSM road; nearly all the rest are far
# beyond 10 m, on roads OSM does not have.
BAR_GATE_NATIONAL_SNAP_M = 10.0
# An OSM node lies on its way; the spline written for the way runs a little
# beside it (it is simplified).
BAR_GATE_OSM_SNAP_M = 2.0
# Of two roads this much apart in distance the nearer is the node's.
BAR_GATE_OSM_TIE_M = 0.5
# Topografi 50's ``rotation`` is the road's direction, counter-clockwise from
# north: 337 of 349 points are within 15 degrees of their road's. Where
# several roads are in reach, those within this many degrees come first.
BAR_GATE_ROTATION_TOLERANCE_DEG = 30.0

# A gate with no room where it is mapped (a junction, a bridge deck, a ford,
# a building) is moved along its road, this far at most, else left out.
BAR_GATE_SLIDE_M = 15
# Clear of the gate's box: other roads' carriageways and other gates.
BAR_GATE_CLEAR_M = 0.5
# Fences and walls keep this far from the gate's box, trees the second.
BAR_GATE_FENCE_CLEAR_M = 0.3
BAR_GATE_TREE_CLEAR_M = 1.0
BAR_GATE_POLE_CLEAR_M = 0.5
