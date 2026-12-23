"""Road bridges (#375): the base-game concrete decks laid over OSM bridge ways.

Every number here was measured, never recalled:

* Vanilla use, from the Everon and Arland census (``workbench/crossing``,
  Workbench 1.9.0.42): road bridges are ``ConcreteBridge_01`` spans chained
  end to end, each pitched to meet both of its ends. The Narrow decks carry
  8 m and dirt roads, the Wide decks carry 12 m roads. A road spline ends at
  each deck end at the deck's origin height. Pillars stand 7.65 m (median of
  the census rows: 7.60 to 7.75 on level spans) below the deck origin, centred
  under the deck, turned with it.
* The prefabs themselves, from the #375 probe (``workbench/bridge375``,
  1.9.0.42, headless, nothing saved): class, bounds (whole child tree),
  and the drive surface by downward traces every 0.25 m across the deck. The
  origin is the deck's start: the span runs along local +X from x = 0 to its
  length, centred on local Z. The drive surface is level with the origin
  (y = 0.00) between the kerbs, which stand 0.11 m higher. The deck's
  underside is 1.325 m below the origin.
* Angles: a layer's ``angles X Y Z`` turn about X, then Y (yaw), then Z. A
  positive Y turns local +X from east toward south (``yaw = bearing - 90``,
  as the culverts use); a positive Z tilts local +X down.

Owner decisions, 2026-12-11 (issue #375):

* (Q1) A deck over a railway is lifted until its underside clears the
  catenary's messenger wire, with approaches no steeper than 6 %.
* (Q2) Footways, paths, cycleways, tracks and bridleways get the same Narrow
  deck. A way running alongside a bridge that already has a deck gets none.
  Superseded for paths, footways, steps and bridleways by #601 (below).

Owner decision, 2026-12-17 (issue #601, "Ingen bro alls"):

* A ``highway=path``, ``footway``, ``steps`` or ``bridleway`` bridge gets
  no deck of its own: the
  concrete road deck is far too big for it and the base game has no
  footbridge. It still rides a road bridge's deck when it lies along one.
* A bridge way that no other way meets at either end (a lone structure in
  OSM) gets no deck: it would be a road bridge with no road.
* (Q3) The road stays on the deck, its spline held just under the deck's
  drive surface (the deck shows its own asphalt; a road mesh on it would
  z-fight).
* (Q4) Long bridges are chains of 26 m spans with a pillar at every joint,
  stacked down to the ground.

Owner decisions, 2026-12-18 (issue #625, pillars in the water):

* Q4's "a pillar at every joint" stands, but the joints are laid so that no
  pillar stands in water where the spans can avoid it.
* A river wider than one span keeps one pillar in it, about mid-river.
* A pillar stands about 1 m from the water's edge (a rule of thumb, not a
  limit). No other bridge prefab is used for short spans.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.rail_track import RAIL_MAST_SLOTS

BRIDGE_DECK_CLASS = "SCR_DestructibleBuildingEntity"
# ABSOLUTE Y, measured (Workbench 1.9.0.42, 2026-12-11): every
# ConcreteBridge_01 deck and pillar created at terrain + 40 came back at
# terrain + 40, while the control BridgeConcrete_E_01_small (RELATIVE_Y) came
# back at 2 x terrain + 40. Their .et writes ``Flags 0x403 0x80000``: the
# 0x80000 (RELATIVE_Y) bit cleared. So the layer gets the absolute height.
BRIDGE_PREFABS_RELATIVE_Y = False


@dataclass(frozen=True)
class BridgeDeck:
    key: str
    path: str
    guid: str
    length_m: float
    half_width_m: float       # half the deck's width (bounds, local Z)
    carriageway_m: float      # level drive surface between the kerbs


_DIR = "Prefabs/Structures/Infrastructure/Bridges/ConcreteBridge_01"

# The _PillarSmall variants: the deck with its railing of small poles
# (``_Base`` has no railing; ``_PillarBig`` has balustrade poles). None of
# them includes a pillar: those are separate prefabs below.
BRIDGE_DECK_NARROW_13 = BridgeDeck(
    "narrow_13", f"{_DIR}/ConcreteBridge_01_Narrow_PillarSmall.et", "9B69E8736502C4B2",
    13.0, 5.0, 7.5)
BRIDGE_DECK_NARROW_26 = BridgeDeck(
    "narrow_26", f"{_DIR}/ConcreteBridge_01_Narrow_Long_PillarSmall.et", "D97095FEEDBD5613",
    26.0, 5.0, 7.5)
BRIDGE_DECK_WIDE_26 = BridgeDeck(
    "wide_26", f"{_DIR}/ConcreteBridge_01_Wide_PillarSmall.et", "C0EF16C9118ECB28",
    26.0, 6.52, 10.5)
BRIDGE_DECKS: tuple[BridgeDeck, ...] = (
    BRIDGE_DECK_NARROW_13, BRIDGE_DECK_NARROW_26, BRIDGE_DECK_WIDE_26,
)

# Below the drive surface (= the origin): the deck's underside.
BRIDGE_DECK_DEPTH_M = 1.325

# #385: the same decks with no railing, for the spans where two decks meet.
# Measured with the _PillarSmall ones (Workbench 1.9.0.42, 2026-12-11,
# workbench/bridge375/bridge_measured.jsonl): the same class, the same
# bounds to the millimetre, the same kerbs (0.11 m) and drive surface, and
# ABSOLUTE Y (created at terrain + 40, back at terrain + 40). Only the
# railing is missing. GUIDs from the game's resourceDatabase.rdb.
BRIDGE_DECK_BASE: dict[str, BridgeDeck] = {
    "narrow_13": BridgeDeck(
        "narrow_13_base", f"{_DIR}/ConcreteBridge_01_Narrow_Base.et", "12981279D4DB92D3",
        13.0, 5.0, 7.5),
    "narrow_26": BridgeDeck(
        "narrow_26_base", f"{_DIR}/ConcreteBridge_01_Narrow_Long_Base.et", "CF86E4F10D9173E9",
        26.0, 5.0, 7.5),
    "wide_26": BridgeDeck(
        "wide_26_base", f"{_DIR}/ConcreteBridge_01_Wide_Base.et", "CEF152812C79C4F2",
        26.0, 6.52, 10.5),
}

# #385: where a _Base span lost its railing, the railing is laid again in
# pieces, except across the road joining there. BridgeRailingMetal_01, the
# base game's 2.2 m metal bridge railing (Everon has 10). Measured with the
# decks: GenericEntity; box x -1.104..1.104 (it runs along its local X),
# y 0.056..1.315, z -0.029..0.029; ABSOLUTE Y (created at terrain + 40,
# back at terrain + 40).
BRIDGE_RAILING_PATH = "Prefabs/Structures/BuildingParts/Bridges/BridgeRailingMetal_01.et"
BRIDGE_RAILING_GUID = "B57FC418BD5B7C63"
BRIDGE_RAILING_CLASS = "GenericEntity"
BRIDGE_RAILING_LENGTH_M = 2.208
# #385 (owner, 2026-12-12: posts and tubes): the tubes alone read as loose
# pipes, so they stand between BridgeRailingConcrete_01_pole_small posts as
# on the _PillarSmall decks. Measured 2026-12-12: GenericEntity, box
# x/z -0.1..0.1, y -0.292..1.448, ABSOLUTE Y. The _PillarSmall decks build
# their railing of BridgeRailingConcrete_01_small_railing children (that
# post with this tube as its own child, the tube's middle 1.199 m behind
# the post along -X) 2.4 m apart, plus one bare post 1.0 m in from the
# deck's start; we lay the same post and tube as two entities.
BRIDGE_RAILING_POST_PATH = "Prefabs/Structures/BuildingParts/Bridges/BridgeRailingConcrete_01_pole_small.et"
BRIDGE_RAILING_POST_GUID = "A4A57B0565E0D567"
BRIDGE_RAILING_POST_CLASS = "GenericEntity"
BRIDGE_RAILING_POST_PITCH_M = 2.4
BRIDGE_RAILING_END_INSET_M = 1.0
# Where those children stand on the _PillarSmall decks, from the deck's
# origin: 4.52-4.57 m off the centre line on the Narrow decks, 6.05-6.09 m
# on the Wide one, post and tube both 0.12 m above the drive surface (the
# kerb top is 0.11; the post's foot sinks into it, the tube clears it).
BRIDGE_RAILING_OFFSET_M = {"narrow": 4.55, "wide": 6.065}
BRIDGE_RAILING_Y_M = 0.12
# Two decks overlapping at an angle are a junction when their surfaces lie
# within this of each other where they meet (layered BRIDGE_LAYER_M apart,
# or seated on one road); further apart one passes over the other.
BRIDGE_JUNCTION_GAP_M = 1.0
# A tube, with the posts at its two ends, is left out where it comes nearer
# than this to the other deck's footprint: the road joining there drives
# through the gap. A post stands only at the end of a tube that is laid.
BRIDGE_RAILING_GAP_CLEAR_M = 0.5


@dataclass(frozen=True)
class BridgePillar:
    key: str
    path: str
    guid: str


BRIDGE_PILLAR_NARROW = BridgePillar(
    "pillar_narrow", f"{_DIR}/ConcreteBridge_01_Pillar_narrow.et", "93575223CBE0E68D")
BRIDGE_PILLAR_WIDE = BridgePillar(
    "pillar_wide", f"{_DIR}/ConcreteBridge_01_Pillar.et", "FF4D386515F942C0")
BRIDGE_PILLARS: tuple[BridgePillar, ...] = (BRIDGE_PILLAR_NARROW, BRIDGE_PILLAR_WIDE)
# A pillar's box, local: x -3.825..1.858 (its centre 0.98 m behind the
# origin), y -4.300..7.045, z centred. It stands this far below the deck it
# carries (vanilla), and one pillar is this tall, so a deeper valley takes
# them stacked.
BRIDGE_PILLAR_BELOW_DECK_M = 7.65
BRIDGE_PILLAR_CENTRE_X_M = -0.98
BRIDGE_PILLAR_BOTTOM_M = -4.300
BRIDGE_PILLAR_HEIGHT_M = 11.345
# At most this many pillars stacked under one joint (90 m).
BRIDGE_PILLAR_MAX_STACK = 8
# No pillar where the ground under the joint is within this of the pillar's
# top: it would be buried whole.
BRIDGE_PILLAR_MIN_DROP_M = 1.0
# #625: the pillar's half length along the deck (its box above: 5.683 m),
# and how far its face is wanted from the water's edge (owner, 2026-12-18:
# about 1 m, a rule of thumb). A deck is laid afresh only when a pillar's
# box meets the water; the clearance then picks among the layouts that
# keep every pillar dry.
BRIDGE_PILLAR_HALF_LENGTH_M = 2.85
BRIDGE_PILLAR_WATER_CLEAR_M = 1.0
# The water as the pillars see it: the mapped water (a waterway's line at
# its nominal width, a river area, a lake) and this far beyond it. The
# carve cuts one terrain cell beyond the mapped channel, and the water
# stands there too: on SE_59N_15E (v1.49.0) the 3 m stream under the deck
# at (1842, 2096) was wet over 4.5 m, and its one pillar stood in it.
BRIDGE_WATER_EDGE_M = 2.0
# The chain of spans is tried this far apart when it is slid along the way
# (never less than BRIDGE_END_MARGIN_M over an end).
BRIDGE_WATER_SLIDE_STEP_M = 0.5
# At most this much more deck than the way needs, to get a pillar out of
# the water.
BRIDGE_WATER_EXTRA_M = 26.0
# No pillar on a road or track that passes under the bridge: kept this far
# beyond the half width of what passes under, from the pillar's centre.
BRIDGE_PILLAR_CLEAR_M = 3.5

# A road built at least this wide takes the Wide deck (only a 26 m span
# exists); every narrower way, paths included (Q2), the Narrow ones.
BRIDGE_WIDE_MIN_BUILT_M = 10.0

# The spans reach this far past each end of the OSM bridge, onto the land.
BRIDGE_END_MARGIN_M = 2.0

# The road's spline and its built road run this far under the deck's drive
# surface (Q3): hidden in the deck, the road network unbroken.
BRIDGE_ROAD_BELOW_DECK_M = 0.10

# Clearance under the deck's underside (Q1): over a railway, the catenary's
# messenger wire (``RAIL_MAST_SLOTS``: 7.62 m above the mast's foot, which
# stands on the bed) plus a margin; over a road, a lorry.
BRIDGE_RAIL_CLEARANCE_M = max(slot[1] for slot in RAIL_MAST_SLOTS) + 0.3
BRIDGE_ROAD_CLEARANCE_M = 4.5
# The bed under an approach is laid in full this far beyond the deck's end
# (#375), over the bank too, where it otherwise fades out: the road meets
# the deck instead of dipping to the water's edge just short of it. Covers
# the water feather (ROAD_BED_WATER_FEATHER_M, 6 m) and its 2-cell fade.
BRIDGE_ABUTMENT_M = 10.0
# A lifted deck's approaches climb at most this grade.
BRIDGE_RAMP_GRADE = 0.06
# A path from a bridge that ends at a more important road before its ramp is
# done comes down (or up) to it over the length it has, at most this steep;
# what is still left is a step there (#818). The road is never moved for it.
BRIDGE_PATH_MAX_GRADE = 0.35
# The same for a road for vehicles between a bridge and a more important road
# or a roundabout (#832).
BRIDGE_ROAD_MAX_GRADE = 0.12
# A step larger than this that is left there moves the more important road
# too, at BRIDGE_RAMP_GRADE both ways (#832); never a motorway.
BRIDGE_ROAD_STEP_OK_M = 0.3

# A way that lies at least this share of its length on a deck already laid
# (within the deck's half width plus the margin) shares that deck.
BRIDGE_SHARED_SHARE = 0.7
BRIDGE_SHARED_MARGIN_M = 1.0

# ``bridge=*`` values that are not a structure over a gap: a boardwalk lies
# on the ground, a low-water crossing is a ford.
# Ways that ride on a road bridge's deck when they lie along it (Q2); any
# other way shares a deck only as the same structure mapped twice, within
# this of its centre line.
BRIDGE_SHARED_PATH_CLASSES = frozenset({
    "footway", "path", "cycleway", "track", "bridleway", "pedestrian", "steps",
})
BRIDGE_DUPLICATE_M = 2.5
# #601 (owner, 2026-12-17): bridges of these classes get no deck of their
# own (they still share a road bridge's deck they lie along, above).
# Later the same day (coordinator, for the owner): steps and bridleways too.
# Pedestrian streets keep theirs (#584 builds them as roads; city pedestrian
# bridges are wide), as do cycleways and tracks.
BRIDGE_NO_DECK_CLASSES = frozenset({"path", "footway", "steps", "bridleway"})
# A way bending more than this between two spans gets no deck: straight
# 26 m spans would gape at the joint. On Lillehammer 5 of 163 decks
# (footway and cycleway bridges, one a 423 m hairpin) bend more.
BRIDGE_MAX_JOINT_TURN_DEG = 30.0
# A deck end further than this from the built ground under it is counted
# (the metadata's ``ends_off``): a step a vehicle notices.
BRIDGE_END_STEP_OK_M = 0.35
# Two decks meeting at an angle (a slip road joining a bridge) and lying at
# about one height: the lesser road's is set this far under the other's
# where they overlap, so the two surfaces do not fight for the same pixels.
BRIDGE_LAYER_M = 0.1
# Trees (and pole lines) keep this far beyond a deck's edge: a tree on the
# ground under a deck grows up through it.
BRIDGE_TREE_CLEAR_M = 3.0
# The ground under a deck (owner, 2026-12-11, "Schakta marken under
# däck"): at most this far under its drive surface, the road spline's own
# depth (BRIDGE_ROAD_BELOW_DECK_M), so the end of a deck is never more than
# this above the approach under it; round the deck, a side slope of 1 in
# BRIDGE_CUT_SIDE_SLOPE up from there, out to BRIDGE_CUT_REACH_M.
BRIDGE_GROUND_UNDER_DECK_M = 0.1
BRIDGE_CUT_SIDE_SLOPE = 1.5
BRIDGE_CUT_REACH_M = 20.0
# #631: the ground this close under a deck's drive surface is painted as the
# clutter-free gravel bed (Pebbles_01, as under buildings, #549). The deck
# is 1.325 m thick (BRIDGE_DECK_DEPTH_M) and the tallest ground clutter
# stands about 0.7 m (MountainGrass); the rest is slack for the 2 m cells.
# Measured on SE_59N_15E (v1.49.0): on 21 of 52 spans grass-type ground lay
# within 1 m under the drive surface, at 0.03-0.17 m at the deck ends on
# land, and grass stood up through the asphalt. Ground further down (a
# valley, a road or a stream under the span) keeps its own surface.
BRIDGE_BARE_GROUND_WITHIN_M = 2.2
# ... out to this many cells beyond the deck's own edge (the masks' cells
# do not follow it).
BRIDGE_BARE_GROUND_EDGE_CELLS = 1.0
# Past a deck's end the cut's slope rises this much more per metre along the
# road (m/m): a deck end lower than its approach (an end off the ground)
# does not get a trench either side of the approach, which is a bed and
# keeps its height.
BRIDGE_CUT_END_RISE = 1.0
# Twin decks (the two carriageways of a road, mapped closer than two decks
# are wide) are pushed apart sideways until this gap is left; decks at more
# than this angle to each other are not twins (owner decision, 2026-12-11).
BRIDGE_TWIN_GAP_M = 0.3
BRIDGE_TWIN_MAX_ANGLE_DEG = 20.0
# #641 (owner, 2026-12-18): twins whose two roads fit side by side on ONE
# wide deck get that deck, centred between the roads' outer edges, instead of
# two decks pushed apart (each road 2-2.5 m off its own deck, a dark gap
# between them: the Lanna interchange on SE_59N_15E). They fit when the
# roads' built widths and the gap between them come to no more than the wide
# deck's width (BRIDGE_DECK_WIDE_26, 13.04 m). Wider pairs are still parted.
BRIDGE_TWIN_MERGE_MAX_M = 2.0 * BRIDGE_DECK_WIDE_26.half_width_m
# #643 (owner's rule, 2026-12-18): two decks side by side over the same water
# are "in step" when every pillar of the one with fewer has a pillar of the
# other within this distance along the road.
BRIDGE_PAIR_IN_STEP_M = 2.0
# #427: the steepest a deck may lie (owner, 2026-12-13: 4 degrees, about
# 7 %). A deck steeper than this from the heights its roads arrive at has
# its lower end raised to it; a deck still steeper afterwards is counted
# (``decks_too_steep``) and told in the job log.
BRIDGE_MAX_DECK_SLOPE_DEG = 4.0
# Decks the cap leaves alone (owner, 2026-12-13: "vehicle roads only"): a
# footbridge down a hillside keeps its slope. Capped, Lillehammer's 51 m
# hillside footway had its lower end raised 10.4 m and the path built up to
# it on a long embankment. Such a deck over the cap is counted
# (``path_decks_over_cap``), not flagged.
BRIDGE_UNCAPPED_CLASSES = frozenset({
    "footway", "path", "cycleway", "steps", "bridleway", "pedestrian",
})
# #427: the elevation model has the bridge taken out, and the hole it leaves
# reaches past the OSM bridge's ends (Karlstad, road 61: 4-5 m), so the
# ground an approach starts on there is the side of the cutting, not the
# embankment. An end's height is also read from the approach's own ground
# this far out, a straight line fitted over the next BRIDGE_SEAT_READ_LEN_M
# and carried back to the end. It seats the deck where the end lies more than
# BRIDGE_END_STEP_OK_M under it and the line is no steeper than
# BRIDGE_RAMP_GRADE: on a hillside the road's own climb is not a hole
# (Lillehammer, ungated: a path's end raised 4.5 m, its deck 8 -> 26 degrees).
BRIDGE_SEAT_READ_FROM_M = 6.0
BRIDGE_SEAT_READ_LEN_M = 10.0
# #427: the two carriageways of one road crossing on decks of their own:
# parallel (within BRIDGE_TWIN_MAX_ANGLE_DEG), the same road class, centre
# lines at most this far apart (Karlstad, road 61: 10-11 m), and side by
# side. Their ends are set to one height, the higher, and they are lifted
# together (owner, 2026-12-13: the two sit at the same height).
BRIDGE_PAIR_MAX_GAP_M = 20.0
# Only the road classes that are built as divided carriageways pair, and
# only ways of comparable length (the shorter at least this share of the
# longer): two track bridges 16 m apart on Lillehammer (12.7 m and 5.1 m)
# are two crossings, not one.
BRIDGE_PAIR_CLASSES = frozenset({
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link",
})
BRIDGE_PAIR_MIN_LENGTH_SHARE = 0.5
# Two paired decks whose ends still differ by more than this are counted
# (``pairs_unlevel``) and told in the job log.
BRIDGE_PAIR_LEVEL_OK_M = 0.05
BRIDGE_NOT_A_DECK = frozenset({"no", "boardwalk", "low_water_crossing"})

# #623: a river drawn as an area is often split where a bridge crosses it
# (SE_59N_15E, T 691 at (2242, 3398): the two pieces 17 m apart, no line
# through the gap), and no water then runs under the deck. Two pieces of
# flowing area whose gap is at most BRIDGE_AREA_GAP_MAX_M and is crossed by
# a mapped bridge way are joined through it: the gap is filled between the
# pieces' facing parts (each piece's part within the gap plus
# BRIDGE_AREA_GAP_FACE_M of the other).
BRIDGE_AREA_GAP_MAX_M = 40.0
BRIDGE_AREA_GAP_FACE_M = 5.0
# The bridge must cross the gap near its middle: the shortest line between
# the pieces passes within this (or half the gap, if more) of the bridge way.
BRIDGE_AREA_GAP_REACH_M = 15.0
