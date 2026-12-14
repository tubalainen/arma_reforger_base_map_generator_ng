"""Runway markings and lights (#425): measured base-game prefabs and the layout.

Provenance. GUIDs from the game's resourceDatabase.rdb (1.9.0.42); class,
RELATIVE_Y and the local box from the Workbench prefab probe of 2026-12-13
(raw rows: tests/fixtures/runway_furniture_425_measured.jsonl, control
House_Village_E_1I01 reproduced). None is RELATIVE_Y: coords Y is an
altitude. The markings are flat decal meshes (box height 0).

Layout. Read off the base game's own runways with a read-only census of
Everon (18/36, 40 m) and Arland (08/26 and 14/32): what each runway carries
and where, relative to its threshold and centre line. The numbers below are
Everon's (a 40 m runway, the width this generator builds by default), with
Arland as the check; across offsets scale with the built width.
  - Vanilla places decals 0.01 m above the ground and lights on it.
  - The designator is the landing heading / 10 (bearing 75 -> "08",
    145 -> "14", 180 -> "18"). Its digits stand before the centre line,
    the tens on the pilot's left and the units on the right, each read
    along the landing direction (local +Z).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FurniturePrefab:
    path: str
    guid: str
    cls: str
    # Measured local box: X and Z extent (metres).
    size_x: float
    size_z: float


_MARK = "Prefabs/Structures/Infrastructure/Roads/Runway/"
_LIGHT = "Prefabs/Structures/Airport/LightRunway_01/"

RUNWAY_FURNITURE: dict[str, FurniturePrefab] = {
    # 30 x 22 m piano keys, long along local X.
    "keys": FurniturePrefab(_MARK + "Runway_CrossWalk_2x30.et", "92908467C49C83E5",
                            "GenericEntity", 30.076, 22.088),
    # 30 x 1.1 m centre-line dash, long along local X.
    "dash": FurniturePrefab(_MARK + "Runway_Line_1x30.et", "2D7BF1652764415D",
                            "GenericEntity", 30.069, 1.088),
    "edge_light": FurniturePrefab(_LIGHT + "LightRunway_01_white.et", "8746DE528BA26F02",
                                  "StaticModelEntity", 0.376, 0.376),
    "threshold_light": FurniturePrefab(_LIGHT + "LightRunway_01_green_red.et", "C1873CADC253F79B",
                                       "StaticModelEntity", 0.376, 0.376),
}
# Digits 0-9: (GUID, X, Z) measured, about 3 x 9 m, long along local Z.
_DIGITS = (
    ("B716516F961C0FF7", 3.075, 9.077),
    ("528A1D969AF9989C", 1.171, 9.070),
    ("3EDE2976263D17B2", 3.076, 9.079),
    ("DB42658F2AD880D9", 3.072, 9.087),
    ("E67640B75FB409EE", 4.345, 9.071),
    ("03EA0C4E53519E85", 3.072, 9.086),
    ("6FBE38AEEF9511AB", 3.072, 9.043),
    ("8A227457E37086C0", 3.533, 9.067),
    ("15D672DE054C03C5", 3.082, 9.084),
    ("F04A3E2709A994AE", 3.071, 9.042),
)
RUNWAY_DIGITS: tuple[FurniturePrefab, ...] = tuple(
    FurniturePrefab(_MARK + f"Runway_Num{d}.et", guid, "GenericEntity", x, z)
    for d, (guid, x, z) in enumerate(_DIGITS)
)
# The number painted is the runway's own when OSM gives it (ref "08/26",
# a suffix L/C/R dropped: the base game has no letter decals) and it agrees
# with the heading within this many tens of degrees; otherwise the heading's.
RUNWAY_REF_TOLERANCE = 3

# Height above the built ground (metres): vanilla's.
RUNWAY_DECAL_LIFT_M = 0.01
RUNWAY_LIGHT_LIFT_M = 0.0

# Along the runway, metres inwards from its end (the OSM way's end node).
RUNWAY_KEYS_AT_M = 15.0            # centre of the piano keys
RUNWAY_DIGITS_AT_M = 36.0          # centre of the designator
RUNWAY_DASH_FROM_M = 75.0          # first centre-line dash's centre
RUNWAY_DASH_PITCH_M = 60.0         # dash centre to dash centre
RUNWAY_EDGE_LIGHT_PITCH_M = 60.0
RUNWAY_THRESHOLD_LIGHT_PITCH_M = 2.5
# Across, metres: the keys at this share of the half-width each side, the
# edge lights this far outside the edge, the threshold lights this far
# inside it, the two digits this far either side of the centre line.
RUNWAY_KEYS_ACROSS_SHARE = 0.47
RUNWAY_EDGE_LIGHT_OUTSIDE_M = 0.5
RUNWAY_THRESHOLD_LIGHT_INSIDE_M = 2.0
RUNWAY_DIGIT_ACROSS_M = 2.5
# The piano keys are a pair from this built width up (Everon's 40 m runway
# carries a pair, overlapping), one in the middle below it.
RUNWAY_KEYS_PAIR_MIN_WIDTH_M = 36.0
# A runway shorter than this gets edge lights only: no keys, digits or dashes.
RUNWAY_MARKED_MIN_LENGTH_M = 300.0
# An end this close to the terrain's edge was cut by it: no threshold there.
RUNWAY_CUT_END_M = 5.0

# --- Edge lines (#462) ---------------------------------------------------------
# The worn grey band along the edge of the paved airfield, as the base game
# draws it: RG_RunwayBorder_01, a spline decal generator. Its emat is grey
# (Color 0.51 0.527 0.509) with a concrete detail normal and a damage mask: it
# is the ragged concrete edge, not the white line (that is RG_Runway_Line80_01,
# below; measured in Workbench 2026-12-14, output/tmp/462: moving the border
# 1.5 m moved the band with it). Read off Everon and Arland
# with a read-only census of every RunwayBorder spline's points and Width
# (2026-12-14, Workbench 1.9.0.42, output/tmp/462/findings.md):
#   - the line is centred on the concrete edge (Everon's 40 m runway: -20.10
#     to -19.96 and +19.93 to +20.10 from the centre line; Arland within 0.1);
#   - it traces the outline of the whole paved area: along a runway's sides,
#     across its ends corner to corner, and where a taxiway leaves it the line
#     breaks, turns round the fillet and follows the taxiway's edge; aprons and
#     the infields between runway and taxiway are outlined too;
#   - Width 1.5 along Everon's runway, 1.0 or 1.5 on taxiways and aprons
#     (Arland's are mostly 1.0); never a closed spline.
# GUID from the game's resourceDatabase.rdb; the RoadEntity child ID and its
# two ShapePoint names from the prefab file (data007.pak).
RUNWAY_BORDER_PATH = "Prefabs/WEGenerators/Decals/Runway/RG_RunwayBorder_01.et"
RUNWAY_BORDER_GUID = "2C79C26BC806F931"
RUNWAY_BORDER_CLASS = "RoadGeneratorEntity"
RUNWAY_BORDER_CHILD_ID = "55D87CCC3BAF5384"
RUNWAY_BORDER_POINT_NAMES = ("55D87CCCDDB60B81", "55D87CCCDDB60AC5")
# Width of the line along a runway's sides and ends, and along everything
# else (taxiways, aprons).
RUNWAY_BORDER_RUNWAY_WIDTH_M = 1.5
RUNWAY_BORDER_TAXIWAY_WIDTH_M = 1.0
# A stretch of outline this close to a runway's own rectangle is the runway's.
RUNWAY_BORDER_ON_RUNWAY_M = 0.3
# A corner sharper than this gets a point this far either side of it instead
# of one on it, as vanilla brackets its runway corners (~2 m), so the spline
# does not swing out round it.
RUNWAY_BORDER_CORNER_DEG = 30.0
RUNWAY_BORDER_CORNER_BRACKET_M = 2.0
# The outline is thinned to this (metres) before it is written: enough to fold
# the closing's sub-decimetre bevels back into one square runway corner.
RUNWAY_BORDER_SIMPLIFY_M = 0.3
# A loop stops this short of where it began: an open spline, like vanilla's
# (which ends ~0.07 m short), so no point repeats the first.
RUNWAY_BORDER_LOOP_GAP_M = 0.05
# A piece of outline shorter than this is not written.
RUNWAY_BORDER_MIN_LENGTH_M = 2.0
# Longest gap between two points of a line (the band and the edge line), at
# least as dense as Everon's
# (61 points over 2077 m). Fewer "invalid segments" warnings on ESOK than
# two points km apart (57706 vs 64018 in all); it was not why the line did
# not draw: that is the terrain supertexture's alpha (see #462).
RUNWAY_BORDER_MAX_SEGMENT_M = 20.0

# --- White edge line (#462: "the white edge line as on Everon") ---
# RG_Runway_Line80_01, a spline decal generator, down each side of a runway.
# Everon's (census 2026-12-14): the only spline decal at that offset, Width
# 0.9, two points per side over the whole runway (z 11055-12060 against the
# concrete's 11057-12057), 18.8-19.15 m from the centre line of its 40 m
# runway: 1.0 m inside the concrete's edge, where the band sits on it. None on
# taxiways (theirs are Line50 Yellow). Placed at half the BUILT width less the
# inset, so it keeps to the concrete the generator builds (45 m by default).
# GUID from the game's resourceDatabase.rdb; the RoadEntity child ID and its
# two ShapePoint names from the prefab file (data007.pak).
RUNWAY_EDGE_LINE_PATH = "Prefabs/WEGenerators/Decals/Runway/RG_Runway_Line80_01.et"
RUNWAY_EDGE_LINE_GUID = "C5720417BBC0FFBC"
RUNWAY_EDGE_LINE_CLASS = "RoadGeneratorEntity"
RUNWAY_EDGE_LINE_CHILD_ID = "56A8C9F9AF69987F"
RUNWAY_EDGE_LINE_POINT_NAMES = ("56A8C9FA35C571F9", "56A8C9FA35C57048")
RUNWAY_EDGE_LINE_WIDTH_M = 0.9
RUNWAY_EDGE_LINE_INSET_M = 1.0

# --- Skid marks (#462, the owner's choice 2026-12-14: light and dark, as on Everon) ---
# RG_SkidMarks_01 (dark) and _Light: spline decal generators down the centre
# line, as wide as the runway. Census of 2026-12-14 (output/tmp/462/findings.md):
#   Everon 18/36 (1000 m, 40 m): Light 124-208 m in from the north end; dark
#     98-230 m in from the south end, where landings head north (36): one end
#     dark, the other light.
#   Arland 08/26 (1217 m, 60 m): Light 138-230 and 356-458 m in from the west
#     end, 185-286 and 337-439 m from the east end (two zones per end).
# Rule: every real end (one with a threshold) gets a touchdown zone; the end
# landed on heading north (landing bearing 270-90, Everon's 36 end) gets the
# dark decal, the other the light one, as Everon pairs them. Only Everon has a
# dark one, so its orientation is the whole basis: no wind data behind it. A
# runway as long as Arland's main one gets a second, light zone further in at
# each end.
# GUIDs from the game's resourceDatabase.rdb; child IDs and ShapePoint names
# from the prefab files (data007.pak).
SKID_MARKS_PREFABS: dict[str, tuple[str, str, str, tuple[str, str]]] = {
    # kind: (path, GUID, RoadEntity child ID, its two ShapePoint names)
    "dark": ("Prefabs/WEGenerators/Decals/Runway/RG_SkidMarks_01.et", "84B8E06FB235058C",
             "5688A250F8A13691", ("5688A25092765CA0", "5688A25092765B03")),
    "light": ("Prefabs/WEGenerators/Decals/Runway/RG_SkidMarks_01_Light.et", "4C02871815ED50DE",
              "5688A250E979A34A", ("5688A25092765CA0", "5688A25092765B03")),
}
SKID_MARKS_CLASS = "RoadGeneratorEntity"
# Metres in from the runway's end: the first zone (Everon's light 124-208 and
# dark 98-230, Arland's 138-230 and 185-286), and the second (Arland's
# 337-458) on a runway at least SKID_MARKS_SECOND_MIN_LENGTH_M long.
SKID_MARKS_ZONE_M = (120.0, 220.0)
# Everon's own first zones, per decal (#462 follow-up, owner 2026-12-14: the
# light zones read too faint). Light 124-208 m in, dark 98-230 m in, and each
# narrower than the runway: light 35 m and dark 38 m on its 40 m runway. The
# light emat is the dark one's opacity map at AlphaMul 0.4 (black), the same
# on Everon: its light zone measures the same contrast as ours in Workbench
# (luminance std 11.2 vs 10.0 at 120 m), so this matches Everon's layout, it
# does not darken the decal.
SKID_MARKS_FIRST_ZONE_M = {"light": (124.0, 208.0), "dark": (98.0, 230.0)}
SKID_MARKS_WIDTH_SHARE = {"light": 35.0 / 40.0, "dark": 38.0 / 40.0}
SKID_MARKS_SECOND_ZONE_M = (340.0, 440.0)
SKID_MARKS_SECOND_MIN_LENGTH_M = 1200.0
# Landing bearings (degrees, [from, to), clockwise, may wrap past 360) whose
# end gets the dark decal.
SKID_MARKS_DARK_LANDING_DEG = (270.0, 90.0)
