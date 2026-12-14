"""Ditches between neighbouring crop fields (#488).

The owner's rule (2026-12-14): every two crop fields that meet are kept apart
by a ditch, like the ditches beside rural roads (#332), with shrubs along it.

Measured on the base game (2026-12-14, ``output/tmp/488/fields_eden3.py``):

* Arland has no crop field at all (no ``Crop_Field`` surface).
* Everon: 164 fields of at least 0.2 ha; 12.5 km of boundary between two of
  them off roads and water. The strip between is Grass_03, 8 m wide at the
  median. A trough of 0.3 m or more lies on 9.9 % of that length, against
  3.5 % along field edges with grass beyond and 0.5 % with the line moved
  200 m: vanilla has **no** systematic field ditch. The ditch is our rule.
* Vanilla does plant a hedgerow there: bushes stand within 3 m of the line
  (306, 201, 78 per ha at 0-1, 1-2, 2-3 m against 17 per ha 30-40 m out),
  3.1 per 100 m per side above the background, clumped (58 % of 5 m windows
  on the line empty). The shrubs follow that (``config.shrub_lines``).
"""

from __future__ import annotations

from config.roads import ROAD_DITCH_COUNTRIES

# Primary countries whose maps get field ditches: the road ditches' (#332).
FIELD_DITCH_COUNTRIES: tuple[str, ...] = ROAD_DITCH_COUNTRIES

# The profile across the ditch is the road ditch's (#332): a slope down, a
# bottom, a slope up, ROAD_DITCH_OUTER_M + ROAD_DITCH_BOTTOM_M +
# ROAD_DITCH_OUTER_M = 8 m in all, the median width of vanilla's strip
# between two fields. The bottom lies this far below the natural ground,
# smoothed along the ditch. Our choice (vanilla has no field ditch): the
# depth of the troughs Everon does have between fields (p50 0.69 m, p25-p75
# 0.47-0.75 m), shallower than a road ditch (1.2 m, #337).
FIELD_DITCH_DEPTH_M = 0.7
# The natural ground the bottom follows is smoothed along the ditch over
# this distance (a Gaussian's sigma), so it does not copy every bump.
FIELD_DITCH_SMOOTH_M = 10.0
# No crop in the ditch, nor this far past its cut on either side: the grass
# verge its hedgerow stands on (vanilla's bushes stand within 3 m of the
# boundary; ours start at the ditch top, 4 m out).
FIELD_DITCH_VERGE_M = 3.0
# Stations along each ditch line for the cut, this far apart.
FIELD_DITCH_STATION_M = 1.0

# Two fields are neighbours where their outlines lie at most this far apart:
# Jordbruksverket's parcels in one block share their edges, or nearly. Less
# than a track (#465: 4.5 m), so two fields either side of a track are not
# neighbours (the track's own ditches are there).
FIELD_DITCH_GAP_M = 3.0
# A shared boundary shorter than this gets no ditch (a corner where two
# fields touch, a sliver).
FIELD_DITCH_MIN_LENGTH_M = 20.0

# Fields: Jordbruksverket parcels (#394) of these classes. Arable ley and
# fallow are fields in the rotation; pasture and meadow are not.
FIELD_DITCH_PARCEL_CLASSES: frozenset[str] = frozenset({"crop", "row_crop"})
FIELD_DITCH_PARCEL_GROUPS: frozenset[str] = frozenset({"ley", "fallow"})
# Without parcels, Jordbruksverket's arable field blocks, and without those
# the land use's farmland (OSM, Marktäcke, WorldCover).
FIELD_DITCH_BLOCK_LAND: frozenset[str] = frozenset({"arable"})
FIELD_DITCH_LAND_USE: frozenset[str] = frozenset({"farmland"})

# Where a field ditch meets a road (or a railway bed):
# * a stretch of it inside the road's zone (its level bed, and the road's own
#   ditch where it has one) longer than the zone is wide at this angle runs
#   along the road, and is dropped: the road ditch is already there, and two
#   fields either side of a road are not neighbours;
# * a shorter stretch crosses the road, or ends in its ditch. The road's bed
#   fills it (as at a junction), and where the ditch goes on beyond the road
#   a chain of pipes takes it under (#336's, culverts.place_stream_culverts).
FIELD_DITCH_ALONG_ROAD_DEG = 25.0

# --- The hedgerow along the ditch ---------------------------------------------
#
# Vanilla's bushes between two Everon fields stand within 3 m of the boundary
# (excess over the background 17 per ha: 289, 184, 61 per ha at 0-1, 1-2,
# 2-3 m), 3.1 per 100 m per side in all, clumped: 58 % of 5 m windows on the
# line hold none. Our boundary holds the ditch, so the line starts at its top
# (FIELD_DITCH_EDGE_M from the centre) and stands on the grass verge beyond
# (FIELD_DITCH_VERGE_M), with vanilla's shape across the verge and its count.
FIELD_DITCH_SHRUBS_ENABLED = True
FIELD_DITCH_SHRUBS_PER_100M = 3.1
_SHAPE = ((0.3, 1.0, 289.0), (1.0, 2.0, 184.0), (2.0, 3.0, 61.0))
_SCALE = FIELD_DITCH_SHRUBS_PER_100M * 100.0 / sum((b - a) * d for a, b, d in _SHAPE)
FIELD_DITCH_SHRUB_BANDS: tuple[tuple[float, float, float], ...] = tuple(
    (a, b, round(d * _SCALE, 1)) for a, b, d in _SHAPE)
# Clumps: the road lines' grain (#480) with vanilla's share of empty windows.
FIELD_DITCH_SHRUB_GRAIN_M = 18.0
FIELD_DITCH_SHRUB_GAP_SHARE = 0.58
# The genera of Everon's field-boundary bushes (hazel 45 %, elder 28 %, young
# hornbeam 12 %, grey willow 5 %, young birch): the road lines' kinds of
# those genera (#480's table, checked against the game's resource database).
FIELD_DITCH_SHRUB_GENERA: tuple[str, ...] = (
    "corylus_avellana", "sambucus_nigra", "carpinus_betulus", "salix_cinerea", "betula_pendula")
