"""Road classification tables for Enfusion (Atlas 2 alignment, v1.4.0)."""

import hashlib
import math

from config.enfusion import ROAD_PREFAB_BASE

# Country-specific road surface inference rules
ROAD_DEFAULT_SURFACE: dict[str, dict[str, str]] = {
    "NO": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "gravel",
        "forest_road_surface": "gravel",
    },
    "SE": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "asphalt",
        "forest_road_surface": "gravel",
    },
    "FI": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "gravel",
        "forest_road_surface": "gravel",
    },
    "DK": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "asphalt",
        "forest_road_surface": "gravel",
    },
    "EE": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "gravel",
        "forest_road_surface": "dirt",
    },
    "LV": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "gravel",
        "forest_road_surface": "dirt",
    },
    "LT": {
        "track_surface_default": "gravel",
        "residential_rural_surface": "asphalt",
        "forest_road_surface": "gravel",
    },
}

# ---------------------------------------------------------------------------
# Atlas 2 canonical Enfusion road prefab catalogue
# ---------------------------------------------------------------------------
# Names sourced directly from the SCR_SHPPrefabDataList section of
# "The Atlas 2: Arma Reforger Terrain Creation Guide" (Jakerod).
# Located in stock Reforger at:
#   {58D0FB3206B6F859}Prefabs/WEGenerators/Roads/
#
# v1.4.0 replaces our earlier fabricated `RG_Road_<Surface>_<Width>m` scheme
# (e.g. `RG_Road_Asphalt_8m`) which only sometimes matched the shipped names.
# Every entry below is a name documented in Atlas 2 — width and lane count
# are baked into the prefab variant, not the filename suffix.
KNOWN_ROAD_PREFABS: frozenset[str] = frozenset({
    # Asphalt family (Everon-set, "E_<NN>" suffix)
    "RG_Road_Asphalt_E_01",            # standard 2-lane
    "RG_Road_Asphalt_E_01_DashedLine", # standard 2-lane with dashed centre line
    "RG_Road_Asphalt_E_01_Narrow",     # narrow asphalt (service / small streets)
    "RG_Road_Asphalt_E_02",            # wider asphalt (primary / secondary)
    "RG_Road_Asphalt_E_03",            # widest asphalt (motorway / trunk)
    # Cobblestone
    "RG_Road_Cobblestone_01",
    # Dirt
    "RG_Road_Dirt_01",
    "RG_Road_Dirt_02",
    "RG_Road_Forest_01",               # forest service road
    # Trails (foot / animal / atv)
    "RG_TrailDirt_01",
    "RG_TrailGravel_01",
    # Runways and taxiways (#390): the base game's concrete runway generators.
    # Not in Atlas 2; read from the game data (see AEROWAY_* below).
    "RG_Runway_20m",
    "RG_Runway_40m",
    "RG_Runway_60m",
})

# Default surface inferred from each prefab name (for fallback selection).
PREFAB_SURFACE: dict[str, str] = {
    "RG_Road_Asphalt_E_01": "asphalt",
    "RG_Road_Asphalt_E_01_DashedLine": "asphalt",
    "RG_Road_Asphalt_E_01_Narrow": "asphalt",
    "RG_Road_Asphalt_E_02": "asphalt",
    "RG_Road_Asphalt_E_03": "asphalt",
    "RG_Road_Cobblestone_01": "cobblestone",
    "RG_Road_Dirt_01": "dirt",
    "RG_Road_Dirt_02": "dirt",
    "RG_Road_Forest_01": "gravel",
    "RG_TrailDirt_01": "dirt",
    "RG_TrailGravel_01": "gravel",
    "RG_Runway_20m": "concrete",
    "RG_Runway_40m": "concrete",
    "RG_Runway_60m": "concrete",
}

# Per-prefab GUIDs for the Atlas 2 road generators.
#
# First transcribed from the Atlas 2 SCR_SHPPrefabDataList block
# (docs/Atlas2.pdf, p. 12 — the shapefile-import prefab table). A PDF is
# weaker provenance than docs/ENFUSION_CONTRACT.md §2 asks for ("if we can't
# read a GUID off a real Workbench-saved layer, we don't ship it"), so every
# entry was re-verified 2026-09-12 (issue #200) against `.layer` files in
# public mod repositories — files Workbench itself wrote:
#
#   gh api search/code -f q='"Generators/Roads/Asphalt" extension:layer'
#   # then fetch each hit and grep {GUID}PrefabLibrary/Generators/Roads/…
#
# All 11 matched the Atlas 2 values exactly — no corrections were needed, and
# the Asphalt/ Cobblestone/ Dirt/ subdirectory split below is confirmed too.
# Independent repo count per entry:
#
#   RG_Road_Asphalt_E_01              2   DeadZoneReforger, HutanSimpan-1stMIR
#   RG_Road_Asphalt_E_01_DashedLine   2   HutanSimpan-1stMIR, Utflandia
#   RG_Road_Asphalt_E_01_Narrow       2   HutanSimpan-1stMIR, GITFur
#   RG_Road_Asphalt_E_02              3   Overthrow, GITFur, Utflandia
#   RG_Road_Asphalt_E_03              3   Bad-Orb-5km, khol-khol, Utflandia
#   RG_Road_Cobblestone_01            1   Overthrow
#   RG_Road_Dirt_01                   1   GITFur
#   RG_Road_Dirt_02                   1   GITFur
#   RG_Road_Forest_01                 1   khol-khol
#   RG_TrailDirt_01                   1   GITFur
#   RG_TrailGravel_01                 1   GITFur
#
# Two cautions when re-running that harvest:
#
#   * The corpus contains third-party generators under the same directory —
#     e.g. {DA5FEFD58D8E8702}…/Asphalt/RoadTakistan_Side.et from
#     gc-reforger-missions. Only count hits whose basename is in
#     KNOWN_ROAD_PREFABS, or you will catalogue a modded GUID as vanilla.
#   * Road generators genuinely live under `PrefabLibrary/`, unlike the
#     structure prefabs in config/buildings.py. The PrefabLibrary-rejection
#     guard added for #198 is deliberately scoped to the buildings catalogue;
#     do not generalise it here.
#
# Since #314 these GUIDs ARE emitted as an entity reference: roads.layer
# writes a `RoadGeneratorEntity : "{GUID}path.et" { coords 0 0 0 }` child
# under each road spline, in the form Workbench itself saves. A wrong value
# here is now a generator that resolves to nothing at world load, so it has
# #198's severity: check it against the game's resource database
# (tests/test_vanilla_resources.py).
#
# History: v1.1.0 nested a child here and Workbench stalled at 4 % on world
# load; v1.2.3 reverted it. That child was not this one. It was written as
# `${58D0FB3206B6F859}Prefabs/WEGenerators/Roads/RG_Road_Asphalt_<W>m.et`:
# the addon GUID instead of the file's (#198), a path that does not exist in
# the game, no entity class, no anonymous child block, and splines with no
# point cap (#161 came later). Which of those caused the stall was never
# isolated; the form written now loads (contract §11.20, §11.26, §11.33).
PREFAB_GUIDS: dict[str, str] = {
    "RG_Road_Asphalt_E_01":            "02AF8C5A31EC3A53",
    "RG_Road_Asphalt_E_01_DashedLine": "5E336AEB0923963F",
    "RG_Road_Asphalt_E_01_Narrow":     "31086BE1AF790FC5",
    "RG_Road_Asphalt_E_02":            "6EFBB8BA8D28B57D",
    "RG_Road_Asphalt_E_03":            "8B67F44381CD2216",
    "RG_Road_Cobblestone_01":          "ABC15429070F8391",
    "RG_Road_Dirt_01":                 "2D9AEF10F5FEA98B",
    "RG_Road_Dirt_02":                 "41CEDBF0493A26A5",
    "RG_Road_Forest_01":               "6C770E9E60A49C05",
    "RG_TrailDirt_01":                 "47E7068FE332800D",
    "RG_TrailGravel_01":               "98DF2267CDD17758",
    # #390: from the game's resourceDatabase.rdb (1.9), the PrefabLibrary
    # entries, each of which only inherits its Prefabs/WEGenerators base.
    "RG_Runway_20m":                   "97AE0665F9C51CB9",
    "RG_Runway_40m":                   "2A7E54E286DE00A7",
    "RG_Runway_60m":                   "809E3A39348EE6DC",
}


def fully_qualified_road_prefab(prefab_name: str) -> str | None:
    """
    Return the fully-qualified `{<guid>}<ROAD_PREFAB_BASE>/<sub>/<prefab>.et`
    string for a known Atlas 2 road prefab, or None if the name isn't catalogued.

    Subdirectory mapping (from Atlas 2 SCR_SHPPrefabDataList):
      Asphalt/    → all RG_Road_Asphalt_E_*.et
      Cobblestone/→ RG_Road_Cobblestone_01.et
      Dirt/       → RG_Road_Dirt_01..02.et, RG_Road_Forest_01.et,
                    RG_TrailDirt_01.et, RG_TrailGravel_01.et
    """
    guid = PREFAB_GUIDS.get(prefab_name)
    if guid is None:
        return None
    surface = PREFAB_SURFACE.get(prefab_name, "asphalt")
    # All non-asphalt non-cobblestone names live under Dirt/ per Atlas 2.
    if surface == "asphalt":
        subdir = "Asphalt"
    elif surface == "cobblestone":
        subdir = "Cobblestone"
    elif surface == "concrete":
        subdir = "Concrete"
    else:
        subdir = "Dirt"
    return f"{{{guid}}}{ROAD_PREFAB_BASE}/{subdir}/{prefab_name}.et"


# The entity class of a road generator child (#314). Workbench saves it
# unnamed under its spline: `RoadGeneratorEntity : "{GUID}path.et" { … }`.
ROAD_GENERATOR_CLASS = "RoadGeneratorEntity"


def road_generator_child(prefab_name: str) -> tuple[str, str, str] | None:
    """``(entity class, resource GUID, path)`` of the generator to write under
    a road spline, or ``None`` when the prefab has no measured GUID. ``None``
    means: write the outline only (a bare path resolves to nothing)."""
    guid = PREFAB_GUIDS.get(prefab_name)
    fq = fully_qualified_road_prefab(prefab_name)
    if guid is None or fq is None:
        return None
    return ROAD_GENERATOR_CLASS, guid, fq.split("}", 1)[1]


# #353: the built road, written under its generator as Workbench saves it after
# a build (ENFUSION_CONTRACT 11.41). Each generator's base prefab
# (Prefabs/WEGenerators/Roads/<sub>/<prefab>.et) holds one RoadEntity child; a
# built road is saved as an override of that child, keyed by the child's ID,
# and inherits its Material from it. Any other ID loads as a separate road
# with no material (drawn with the editor's checker texture) and the generator
# adds an empty child of its own. The first two ShapePoints keep the names of
# the prefab child's two points, as the engine's own save does.
# Read from the 1.9.0.42 game data (data.pak); ID equal in every engine build.
ROAD_ENTITY_CHILD: dict[str, tuple[str, tuple[str, str]]] = {
    "RG_Road_Asphalt_E_01":            ("556C655491CDCD64", ("556C6554868CB1B0", "556C6554868CB0CE")),
    "RG_Road_Asphalt_E_01_DashedLine": ("556C6556FAB8EA7A", ("556C6556BF2A9CBB", "556C6556BF2A9DE7")),
    "RG_Road_Asphalt_E_01_Narrow":     ("556C6554AF23997E", ("556C6554868CB1B0", "556C6554868CB0CE")),
    "RG_Road_Asphalt_E_02":            ("556C6C02C8F45A73", ("556C6C02BD077CFC", "556C6C02BD077389")),
    "RG_Road_Asphalt_E_03":            ("556C655534397360", ("556C6556BF2A9CBB", "556C6556BF2A9DE7")),
    "RG_Road_Cobblestone_01":          ("56F07CB2CD0F496C", ("56F07CB28583E030", "56F07CB28583FED6")),
    "RG_Road_Dirt_01":                 ("523EAA80CAA6C6B5", ("52346539D885C296", "52346539D885C1A2")),
    "RG_Road_Dirt_02":                 ("556C65569DF42CF7", ("556C65561A62B78A", "556C65561A62EBA9")),
    "RG_Road_Forest_01":               ("55F85D16D1C7EB8E", ("556C65561A62B78A", "556C65561A62EBA9")),
    "RG_TrailDirt_01":                 ("526283EEB3C31502", ("5256E6ED186CB7B5", "5256E6ED186CB58D")),
    "RG_TrailGravel_01":               ("5262CB47BB2B3833", ("5256DA7852E4536F", "5256DA7852E450A5")),
    # #425: the runways. Their base prefab's RoadEntity child has an ID but no
    # ShapePoints (Prefabs/WEGenerators/Roads/Concrete/RG_Runway_*.et, 1.9), so
    # every point of a built runway gets a name of its own. Read off the game
    # data and confirmed by the importer-built Karlstad layer (golden
    # SE_59N_13E_v1.37.0, Workbench 1.9.0.42): 12 runway/taxiway blocks, each
    # keyed by exactly these IDs.
    "RG_Runway_20m":                   ("54C4E85735D57C97", ()),
    "RG_Runway_40m":                   ("54C4E8573F9B873B", ()),
}


# Generators written without the built RoadEntity under them; Workbench
# builds them (OnShapeChanged, 11.22). #390 wrote every runway so, because the
# form a build saves was unknown; #425 read it off an importer-built layer
# (the 20 m and 40 m runways above). The 60 m prefab's child carries its own
# coords and angles (1098.05 0.132 -536.312, yaw -105), and no saved 60 m
# runway has been seen to say what a build writes over them.
ROAD_GENERATOR_ONLY: frozenset[str] = frozenset({
    "RG_Runway_60m",
})


def road_entity_lines(
    prefab_name: str, positions: list[str], width_m: float, seed: str,
    tangents: list[tuple[str, str]] | None = None,
) -> list[str] | None:
    """The built road's lines, to go after the generator's own properties:
    an anonymous child block with the ``RoadEntity`` in the form Workbench
    saves (ENFUSION_CONTRACT 11.41). ``positions`` are the spline's points as
    printed (``"x y z"``, relative to its first point). A later point equal to
    the first is left out, as the engine's build does (a loop back to the
    start); every other point is kept. ``tangents``: per point the
    ``("x y z", "x y z")`` in and out tangents the spline carries (#589); the
    generator copies them into its road, so the road written built carries
    them too. ``None`` when the prefab's child is not known: the generator is
    then written empty, to be built in Workbench."""
    child = ROAD_ENTITY_CHILD.get(prefab_name)
    if child is None:
        return None
    return built_road_entity_lines(child, positions, width_m, seed, tangents)


def spline_point_data_lines(tangent: tuple[str, str]) -> list[str]:
    """A spline point's explicit tangents (#589), as the lines of its ``Data``
    block in the form the game's own prefabs carry them
    (Prefabs/Animals/Birds/MovementSplines/*.et, 1.9): the road generator
    copies them from the spline into its ``RoadEntity``
    (RoadGeneratorEntity.UpdateRoadEntity, core data.pak)."""
    tin, tout = tangent
    return ["Data {", " SplinePointData SplinePointData {", f"  InTangent {tin}",
            f"  OutTangent {tout}", " }", "}"]


def built_road_entity_lines(
    child: tuple[str, tuple[str, ...]], positions: list[str], width_m: float, seed: str,
    tangents: list[tuple[str, str]] | None = None,
) -> list[str] | None:
    """``road_entity_lines`` for a generator whose ``RoadEntity`` child is
    given directly as ``(child ID, its ShapePoint names)``: any spline
    generator, a road's or a decal's (#462, the runway edge line)."""
    if not positions or not math.isfinite(width_m) or width_m <= 0:
        return None
    child_id, first_names = child
    keep = [0] + [j for j in range(1, len(positions)) if positions[j] != positions[0]]
    lines = ["{", " RoadEntity {", f'  ID "{child_id}"', "  SplinePoints {"]
    for k, j in enumerate(keep):
        if k < len(first_names):
            name = first_names[k]
        else:
            name = hashlib.sha256(f"{seed}|{k}".encode()).hexdigest()[:16].upper()
        lines += [f'   ShapePoint "{{{name}}}" {{', f"    Position {positions[j]}"]
        if tangents is not None:
            lines += [f"    {line}" for line in spline_point_data_lines(tangents[j])]
        lines += ["   }"]
    lines += ["  }", "  IsClosedSpline 0", f"  Width {width_m:g}", " }", "}"]
    return lines

# Single source of truth for OSM highway → Enfusion road mapping.
# Each row picks the closest Atlas 2 prefab for the OSM tag's typical
# width and surface. The `surface` column is that *typical* surface, not the
# road's: a road's surface is inferred per feature (explicit tag, country rule,
# urban context), and this row's prefab is used only when it paints that
# surface. Otherwise ROAD_PREFAB_BY_CLASS picks one that does (#266).
OSM_ROAD_TAGS: dict[str, dict] = {
    # The asphalt prefab follows the width the generator builds (#317,
    # ROAD_PREFAB_GEOMETRY): the two 12 m prefabs only for roads at least
    # ROAD_ASPHALT_MAIN_MIN_WIDTH_M wide, an 8 m one for everything narrower.
    # Before #317 a 5 m residential street got the 12 m road and a 14 m
    # motorway the 8 m one.
    # --- Motorway / trunk: the 12 m road with a centre line ---
    "motorway":      {"width": 14,  "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_DashedLine"},
    "motorway_link": {"width": 8,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "trunk":         {"width": 10,  "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_DashedLine"},
    "trunk_link":    {"width": 7,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    # --- Primary / secondary / tertiary: 8 m asphalt ---
    # E2E 2026-12-14 (owner, road 61): RG_Road_Asphalt_E_02 paints
    # Road_Asphalt_E_02.emat, grey patched asphalt that read as gravel next
    # to the bridge decks. The main roads and their slip roads now get the
    # clean Road_Asphalt_E_01.emat through E_01_Narrow (8 m, the RoadWidth
    # override measured for #323). E_02 stays a known prefab.
    "primary":       {"width": 8,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "primary_link":  {"width": 6,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "secondary":     {"width": 7,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "secondary_link": {"width": 5,  "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "tertiary":      {"width": 6,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "tertiary_link": {"width": 5,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    # --- Residential / small urban: 8 m asphalt, no centre line ---
    "residential":   {"width": 5,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "unclassified":  {"width": 4,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    # --- Service / narrow: narrow asphalt ---
    "service":       {"width": 3.5, "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    "living_street": {"width": 4,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    # #584: a pedestrian street (a town's shopping street, the lanes of an
    # old town, a street bridge such as Riksbron) is a paved street, built
    # like a living street. Only as a line: ROAD_LINE_ONLY_CLASSES.
    "pedestrian":    {"width": 6,   "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    # #637: a foot or cycle path has its class's fixed width
    # (ROAD_FOOT_CYCLE_WIDTH_M below); these rows say the same.
    "cycleway":      {"width": 3.0, "surface": "asphalt",     "enfusion_prefab": "RG_Road_Asphalt_E_01_Narrow"},
    # --- Tracks: gravel forest road by default (#465: a road, not a trail) ---
    "track":         {"width": 4.5, "surface": "gravel",      "enfusion_prefab": "RG_Road_Forest_01"},
    # --- Trails: dirt footpath ---
    "path":          {"width": 2.5, "surface": "dirt",        "enfusion_prefab": "RG_TrailDirt_01"},
    "footway":       {"width": 2.5, "surface": "dirt",        "enfusion_prefab": "RG_TrailDirt_01"},
    "bridleway":     {"width": 2,   "surface": "dirt",        "enfusion_prefab": "RG_TrailDirt_01"},
}

# --- Widths read from a `lanes` or `width` tag (#426) -------------------------
#
# A width from `lanes` is the lanes alone (`lanes x 3.5` on asphalt). A main
# road's carriageway also has shoulders: Trafikverket's 2+1 example section is
# 0.75 shoulder + 3.25 + 3.25 + 1.5 median + 3.5 + 0.75 shoulder (13.0 m), so
# its one-lane side is 0.75 + 3.5 + 0.75 = 5.0 m. Before #426 that side was
# built 3.5 m (road 61 north of Karlstad: 17 splines, 5.5 km). The owner's
# numbers, 2026-12-13: 0.75 m per side, more on a motorway's own carriageway
# (its outer shoulder is wide). Applied to every such way, one-way or not.
ROAD_LANES_SHOULDER_M: dict[str, float] = {
    "motorway": 3.0,
    "motorway_link": 1.5,
    "trunk": 1.5,
    "trunk_link": 1.5,
    "primary": 1.5,
    "primary_link": 1.5,
}
# No tag makes a road narrower than this (owner, 2026-12-13). Main roads: the
# one-lane side above. Secondary and tertiary: the vanilla forest road
# (RG_Road_Forest_01 and RG_Road_Dirt_02 are built 4.5 m on Everon and
# Arland), so a `lanes=1` tag cannot make one narrower than a forest road.
# Lower classes keep the asphalt minimum, ROAD_WIDTH_OVERRIDE_MIN_M.
ROAD_TAGGED_WIDTH_FLOOR_M: dict[str, float] = {
    "motorway": 5.0, "motorway_link": 5.0,
    "trunk": 5.0, "trunk_link": 5.0,
    "primary": 5.0, "primary_link": 5.0,
    "secondary": 4.5, "secondary_link": 4.5,
    "tertiary": 4.5, "tertiary_link": 4.5,
}

# --- Tracks and unpaved service ways: a road or a trail (#465) ---------------
#
# The owner's E2E of v1.39.0 (SE_59N_13E): a forest road, a bare
# `highway=track`, was built as the 1.75 m RG_TrailGravel_01, a narrow grey
# strip with no verge. Every untagged track (41 ways, 17.9 km on that map) and
# every rural gravel `service` way (its 3.5 m default is under the 4 m
# "medium" class) was. The owner's rules, 2026-12-13:
# * a track is a road, unless tagged a rough one (tracktype grade4/grade5);
# * an unpaved service way is a road, unless it is a driveway or a parking
#   aisle;
# * the road is RG_Road_Forest_01 at its own 4.5 m (RG_Road_Dirt_01 where
#   the road is dirt), with the ditches and #453 verge of any road that wide.
# Everon builds 120 km of RG_Road_Dirt_01 at 4 m and 55 km of
# RG_TrailGravel_01 at 1.75 m; vanilla has both, so which way a track goes is
# the owner's call, not a vanilla rule.
ROAD_TRAIL_TRACKTYPES: frozenset[str] = frozenset({"grade4", "grade5"})
ROAD_TRAIL_SERVICE_KINDS: frozenset[str] = frozenset({"driveway", "parking_aisle"})
# Width of such a road without a width tag, and the narrowest a width or
# lanes tag can make it (the "medium" class, so it stays a road).
ROAD_UNPAVED_ROAD_WIDTH_M = 4.5
ROAD_UNPAVED_ROAD_MIN_WIDTH_M = 4.0
# Default width of a track built as a trail (the pre-#465 track default).
# Since #637 such a track is a tractor road (ROAD_KIND_TRACTOR below), built
# at ROAD_TRACTOR_WIDTH_M whatever its width tag says.
ROAD_TRAIL_TRACK_WIDTH_M = 3.0
# --- Foot and cycle paths, tractor roads (#637, #635) -------------------------
#
# The owner's E2E of v1.49.0 (SE_59N_15E): a cycle path beside road T 566 was
# built as RG_TrailGravel_01, a 1.75 m two-rut strip that reads as a farm
# track, and a paved one at the 3.5 m asphalt floor. Measured in Workbench
# 1.9.0.42 on 2026-12-19 (18 generators at an overridden RoadWidth, each built
# at exactly that width, no invalid segment; ENFUSION_CONTRACT 11.37):
#
#   RG_Road_Asphalt_E_01_Narrow  3.5 / 3.0 / 2.5 / 1.75  clean at every width
#   RG_TrailDirt_01              1.75 / 2.5 / 3.0  fine grey-beige grain, no
#                                ruts: a stone-dust path
#   RG_TrailGravel_01            1.75 / 2.5 / 3.0  stones stretched 1.4-1.7x
#                                when widened: kept at its own width
#   RG_Road_Forest_01            4.5 / 3.0 / 2.5 / 1.75  keeps its two ruts;
#                                good at 3.0, miniature tyre tracks at 1.75
#
# The owner's decisions, 2026-12-19:
# * paved (asphalt): RG_Road_Asphalt_E_01_Narrow, 3.0 m for a cycleway,
#   2.5 m for a footway or a path. The 3.5 m floor (ROAD_WIDTH_OVERRIDE_MIN_M)
#   is lowered for these classes only;
# * unpaved: RG_TrailDirt_01 at the same widths. RG_TrailGravel_01 stays for
#   a literal `surface=gravel`, at its own 1.75 m;
# * no surface tag: asphalt inside a town, the stone-dust strip outside;
# * a tractor road (a grade4/5 track, Lantmäteriet's Traktorväg, #635) is
#   RG_Road_Forest_01 narrowed to 3.0 m. Which tracks are 4.5 m roads (#465)
#   is unchanged.
# The widths are the class's, not the mapper's: a `width` or `lanes` tag on
# one of these ways is not read.
#
# What a way is, stamped by the classifier on every road (ROAD_KIND_PROP) and
# one of the keys ways are stitched by, so every consumer agrees: the prefab
# and width choice, the paint, the verge, the ditch.
ROAD_KIND_PROP = "road_kind"
ROAD_KIND_FOOT_CYCLE = "foot_cycle_path"
ROAD_KIND_TRACTOR = "tractor_road"
# The classes that are foot or cycle paths. A bridleway stays the dirt trail.
ROAD_FOOT_CYCLE_CLASSES: tuple[str, ...] = ("cycleway", "footway", "path")
ROAD_FOOT_CYCLE_WIDTH_M: dict[str, float] = {
    "cycleway": 3.0, "footway": 2.5, "path": 2.5,
}
# `surface` values that make such a path paved, and the one that keeps the
# gravel trail. Every other value (unpaved, compacted, fine_gravel, dirt,
# ground, grass...) is the stone-dust strip.
ROAD_FOOT_CYCLE_PAVED_SURFACES: frozenset[str] = frozenset({
    "asphalt", "paved", "concrete", "concrete:plates", "concrete:lanes",
    "sett", "cobblestone", "paving_stones",
})
ROAD_FOOT_CYCLE_GRAVEL_SURFACES: frozenset[str] = frozenset({"gravel"})
# A gravel path is RG_TrailGravel_01 at the prefab's own width.
ROAD_FOOT_CYCLE_GRAVEL_WIDTH_M = 1.75
# A natural path: a `highway=path` outside a town with no `surface` tag (a
# hiking trail through forest), and every Lantmäteriet footpath. It stays a
# trail at the trail's own width (owner, 2026-12-19, from the pictures: at
# 2.5 m it read as a small road). Footways, cycleways, town paths and paths
# with a surface tag keep ROAD_FOOT_CYCLE_WIDTH_M.
ROAD_NATURAL_PATH_WIDTH_M = 1.75
ROAD_NATURAL_PATH_SURFACES: frozenset[str] = frozenset({""})
# Inside a town: the middle of the way lies in urban land use
# (URBAN_LAND_USE_TYPES), or a building stands within
# ROAD_SIDEWALK_BUILT_UP_BUILDING_M of it: the built-up test of #323, where
# land use alone left out 147 of Lillehammer's 191 sidewalks.
#
# A tractor road: RG_Road_Forest_01 at this width, painted gravel like every
# Forest_01 road.
ROAD_TRACTOR_PREFAB = "RG_Road_Forest_01"
ROAD_TRACTOR_WIDTH_M = 3.0
ROAD_TRACTOR_SURFACE = "gravel"
# Per kind: the prefabs built at the classifier's width instead of their own,
# and the range measured for each (the probe above). Any other prefab of
# that kind keeps road_width_for's ordinary rule.
ROAD_KIND_WIDTH_RANGE_M: dict[str, dict[str, tuple[float, float]]] = {
    ROAD_KIND_FOOT_CYCLE: {
        "RG_Road_Asphalt_E_01_Narrow": (2.5, 3.0),
        "RG_TrailDirt_01": (1.75, 3.0),
    },
    ROAD_KIND_TRACTOR: {
        ROAD_TRACTOR_PREFAB: (ROAD_TRACTOR_WIDTH_M, ROAD_TRACTOR_WIDTH_M),
    },
}
# #617: a town street of stone, tagged sett, paving_stones or cobblestone,
# is built on the base game's cobblestone road instead of asphalt. Central
# Stockholm: 291 of 413 pedestrian streets are sett or paving_stones; Gamla
# stan came out asphalt. Which classes (the coordinator's call, the owner
# left it open, 2026-12-20): pedestrian and living streets, and residential,
# service and unclassified roads, the stone streets of an old town (Gamla
# stan, Visby); tertiary and up stay asphalt (stone main roads are rare), and
# so do tracks and paths. The paint under it stays asphalt (owner: no new
# mask).
ROAD_KIND_STONE = "stone_street"
ROAD_STONE_CLASSES: frozenset[str] = frozenset({
    "pedestrian", "living_street", "residential", "service", "unclassified",
})
ROAD_STONE_SURFACES: frozenset[str] = frozenset({
    "sett", "paving_stones", "cobblestone", "unhewn_cobblestone",
})
ROAD_STONE_PREFAB = "RG_Road_Cobblestone_01"
# The narrowest RoadWidth RG_Road_Cobblestone_01 is built at (its own is
# 8 m). Measured 2026-12-20 (Workbench 1.9.0.42, v2.0.0 round W0, probe in
# output/tmp/v2/617probe): RoadWidth 3.5, 4, 5, 6, 7 and 8 all built
# exactly that wide, the stones tiled at their own size (not squashed), no
# .ttile changed, no invalid segment. 3.5 m: the same floor as the narrow
# asphalt (#323, ENFUSION_CONTRACT 11.37). ``None`` turns stone streets off.
ROAD_STONE_MIN_WIDTH_M: float | None = 3.5


def stone_streets_enabled() -> bool:
    """Whether stone streets are built on the cobblestone road (#617): only
    once its narrow ``RoadWidth`` is measured (``ROAD_STONE_MIN_WIDTH_M``)."""
    return ROAD_STONE_MIN_WIDTH_M is not None


# These kinds get no grass verge through a forest (#453: "no verge on
# trails"; the rule was "built under 2 m" while every trail was 1.75 m).
ROAD_NO_VERGE_KINDS: frozenset[str] = frozenset({ROAD_KIND_FOOT_CYCLE, ROAD_KIND_TRACTOR})

# --- A path beside a road (#637) ---------------------------------------------
#
# Owner, 2026-12-19: between a road and a foot or cycle path running along
# it there is a flat grass strip, no ditch. A path runs along a road where
# its centre line is within the road's ditch reach of the road's (the road's
# half width, its level bed, the ditch's three parts) plus the path's own
# half width and level bed, at an angle under ROAD_PATH_STRIP_MAX_ANGLE_DEG,
# for at least ROAD_PATH_STRIP_MIN_RUN_M along the road. On that side, along
# that stretch, the ditch is not cut; it fades out over ROAD_DITCH_FADE_M
# before the stretch. The other side keeps its ditch.
ROAD_PATH_STRIP_MAX_ANGLE_DEG = 45.0
ROAD_PATH_STRIP_MIN_RUN_M = 20.0
# Stations along the road at which the path is looked for.
ROAD_PATH_STRIP_STEP_M = 2.0

# Highway types whose prefab always follows the road's (surface, width class),
# never OSM_ROAD_TAGS: a track is a road or a trail by its width.
ROAD_PREFAB_BY_WIDTH_HIGHWAYS: frozenset[str] = frozenset({"track"})

# Derived dicts for backward compatibility with road_processor.
ROAD_DEFAULT_WIDTH: dict[str, dict[str, float]] = {
    k: {"width": v["width"]} for k, v in OSM_ROAD_TAGS.items()
}

ROAD_ENFUSION_PREFAB: dict[str, str] = {
    k: v["enfusion_prefab"] for k, v in OSM_ROAD_TAGS.items()
}

ROAD_PATH_LIT_PROP = "path_lit"

# Road classification (#265)
#
# Every road is classified exactly once, by
# services.road_processor.classify_road_features(), which stamps these two
# properties on each feature. The surface-mask path and the spline path both
# read the stamp, so the surface a road is painted with and the surface its
# spline declares cannot disagree. Before #265 each path called
# infer_road_surface() itself and fed it a different `is_in_urban`: the splines
# a tag heuristic (always urban for residential/service/living_street), the
# masks a polygon test — so untagged rural `service` roads shipped asphalt
# splines over gravel paint.
ROAD_SURFACE_PROP = "inferred_surface"
ROAD_WIDTH_PROP = "inferred_width_m"
# The width the generator builds along the road (road_width_for), stamped by
# the classifier so the stitch can key on it (#426).
ROAD_BUILT_WIDTH_PROP = "built_width_m"

# Land-use polygon types that make a road "urban" for surface inference: a road
# is urban when the middle vertex of its line lies inside one of them.
URBAN_LAND_USE_TYPES: tuple[str, ...] = (
    "residential", "industrial", "commercial", "retail",
)

# Tolerance for the terrain-bounds test applied to road spline vertices.
#
# `roads.layer` has always dropped vertices outside the terrain with a 1 m
# slack to avoid edge rounding artefacts. The four `Reference/` road exports
# were written from the pre-clip geometry and so carried vertices off the map
# (#268). Both paths now read this constant, so the layer and the reference
# files cannot disagree about which vertices exist.
ROAD_CLIP_MARGIN_M: float = 1.0

# --- Roads that stop short of the terrain's edge (#893) --------------------
#
# The terrain is larger than the drawn box: the grid rounds up, and the
# surplus is a margin of up to ~127 m on each side. Features are fetched for
# the drawn box, and Overpass returns only ways that touch it. So a road whose
# way ends in the margin, where the next way lies wholly outside the box,
# stops there, some metres before the edge, with no vertex ever dropped by the
# clip. On Garphyttan (9216 m, margin 113-129 m) that is the secondary road
# (118 m short of the south edge) and a tertiary one (78 m short): the two
# fastest roads on the map.
#
# Such an end counts as a road leaving the map when all of these hold:
# * it is the road's own end, not one the clip made by dropping vertices;
# * it lies outside the drawn box, or within ROAD_EDGE_BOX_SLACK_M inside it
#   (a source that cuts its lines at the box leaves the end on the box);
# * no other road comes within ROAD_EDGE_JOIN_M of it (it is not a junction).
# Which way the road is heading does not matter: Garphyttan's secondary road
# runs along the south edge where it stops, and would reach the edge only
# 500 m further on. The barrier therefore stands across the road at its end
# (config.edge_barriers), not at the edge.
# The road's bearing there is taken over its last ROAD_EDGE_HEADING_M, so a
# kink in its final metres does not turn the barrier.
#
# A real dead end in the margin gets a barrier too: the two cannot be told
# apart from the data. The cure is to fetch features for the whole terrain
# (the elevation already is, #274); this rule is then to be removed, since
# every road leaving the map will be cut by the clip.
ROAD_EDGE_BOX_SLACK_M: float = 3.0
ROAD_EDGE_JOIN_M: float = 2.0
ROAD_EDGE_HEADING_M: float = 15.0

# (surface, width_class) → Atlas 2 prefab. Used by road_processor whenever the
# OSM_ROAD_TAGS prefab for a highway type paints a different surface than the
# road was classified as (#266) — e.g. a gravel `residential` street — and for
# highway types OSM_ROAD_TAGS does not cover. Every entry paints its key's
# surface (PREFAB_SURFACE); a test holds that.
#
# Medium gravel (4–7 m) is RG_Road_Forest_01, decided on #266. Generator
# widths, read from the vanilla prefabs (data007.pak,
# Prefabs/WEGenerators/Roads/Dirt/*.et, `RoadWidth`, game 1.9):
#   RG_Road_Forest_01   4.5 m  Type "Road Trail"   (also the "wide" choice —
#                              the vanilla library has no wider gravel road)
#   RG_TrailGravel_01   1.75 m Type Path
#   RG_Road_Dirt_01     4 m,   RG_Road_Dirt_02 4.5 m,   RG_TrailDirt_01 1.75 m
# so a 5 m named gravel street is a 4.5 m forest road, not a 1.75 m trail.
# Narrow gravel (< 4 m) stays on the trail.
ROAD_PREFAB_BY_CLASS: dict[tuple[str, str], str] = {
    ("asphalt", "wide"):    "RG_Road_Asphalt_E_03",
    ("asphalt", "medium"):  "RG_Road_Asphalt_E_01_Narrow",
    ("asphalt", "narrow"):  "RG_Road_Asphalt_E_01_Narrow",
    ("gravel", "wide"):     "RG_Road_Forest_01",
    ("gravel", "medium"):   "RG_Road_Forest_01",
    ("gravel", "narrow"):   "RG_TrailGravel_01",
    ("dirt", "wide"):       "RG_Road_Dirt_02",
    ("dirt", "medium"):     "RG_Road_Dirt_01",
    ("dirt", "narrow"):     "RG_TrailDirt_01",
    ("cobblestone", "wide"):   "RG_Road_Cobblestone_01",
    ("cobblestone", "medium"): "RG_Road_Cobblestone_01",
    ("cobblestone", "narrow"): "RG_Road_Cobblestone_01",
}


def _surface_from_legacy_or_canonical(name: str) -> str | None:
    """
    Best-effort surface inference for any RG_*-style road prefab name.

    Handles:
    - Atlas 2 canonical names (Asphalt_E_01, Dirt_02, Forest_01, ...).
    - Legacy fabricated names from v1.3.x (Asphalt_8m, Gravel_4m, ...).
    """
    if name in PREFAB_SURFACE:
        return PREFAB_SURFACE[name]

    # Legacy `RG_Road_<Surface>_<W>m` pattern from v1.3.x — preserve so that
    # validate_road_prefab() can still find a sensible new home for old names
    # that may still live in metadata files or third-party catalogues.
    lower = name.lower()
    if lower.startswith("rg_road_") and lower.endswith("m"):
        body = name[len("RG_Road_"):-1]
        head = body.split("_", 1)[0].lower()
        if head in ("asphalt", "gravel", "dirt", "cobblestone"):
            return head
    if lower.startswith("rg_trail"):
        if "gravel" in lower:
            return "gravel"
        if "dirt" in lower:
            return "dirt"
    return None


def validate_road_prefab(name: str) -> str:
    """
    Return ``name`` if it matches a known Enfusion road prefab from the
    Atlas 2 catalogue, otherwise snap to the closest match on the same
    surface. Falls back to ``RG_Road_Asphalt_E_01_Narrow`` if surface
    inference fails — that variant is a safe, generic asphalt prefab.

    Prevents the road layer from emitting fabricated prefab names that
    don't exist in a stock Reforger install (Workbench silently drops the
    road generator at world load).
    """
    if name in KNOWN_ROAD_PREFABS:
        return name

    surface = _surface_from_legacy_or_canonical(name)
    if surface is None:
        return "RG_Road_Asphalt_E_01_Narrow"

    # Preference list per surface (widest match first, gracefully degrading).
    fallback_by_surface = {
        "asphalt": [
            "RG_Road_Asphalt_E_01",
            "RG_Road_Asphalt_E_01_DashedLine",
            "RG_Road_Asphalt_E_02",
            "RG_Road_Asphalt_E_03",
            "RG_Road_Asphalt_E_01_Narrow",
        ],
        "gravel": [
            "RG_Road_Forest_01",
            "RG_TrailGravel_01",
        ],
        "dirt": [
            "RG_Road_Dirt_01",
            "RG_Road_Dirt_02",
            "RG_TrailDirt_01",
        ],
        "cobblestone": [
            "RG_Road_Cobblestone_01",
        ],
    }

    for candidate in fallback_by_surface.get(surface, []):
        if candidate in KNOWN_ROAD_PREFABS:
            return candidate

    return "RG_Road_Asphalt_E_01_Narrow"


# ---------------------------------------------------------------------------
# Road topology / spline geometry (issue #161)
# ---------------------------------------------------------------------------
# OSM splits a road into a new way whenever any tag changes — a speed limit, a
# bridge, a name — so a single real road arrives as many fragments. Emitting one
# spline per way produced splines that "end in the middle" with a visible seam
# between them. These constants drive the stitch → rank → snap → densify
# pipeline in services/road_topology.py.

# Roads are merged through a shared endpoint only when both fragments agree on
# every property in this tuple, so a merged spline still maps to one prefab and
# one width.
#
# The inferred surface is in the key too (#265). It carries the urban context
# of each OSM way, which the raw tags do not: two untagged `service` fragments
# either side of a residential boundary share every tag above but are
# classified differently, and the masks paint them differently. Welding them
# would give one spline a surface the masks only paint on half of it.
# The built width is in the key too (#426). Until then fragments that
# differed only in a width or lanes tag were stitched and the spline kept the
# first fragment's width: on the Karlstad control 3.4 km of road 61's
# one-lane carriageway was built 8 m wide and 419 m of its two-lane side 5 m.
# The inferred width is not in the key: fragments whose tags differ but which
# are built alike (9 m and 8.5 m, both 8 m) are still one road.
# The source is in the key too (#635): a path from Lantmäteriet's Topografi 50
# (``source``, config.lm_trails) is never welded into an OSM way, so the
# reference files can say which trails came from where. OSM ways carry none.
ROAD_MERGE_KEY_PROPS: tuple[str, ...] = (
    "highway", "surface", "bridge", "tunnel", "ref", "name",
    ROAD_SURFACE_PROP, ROAD_BUILT_WIDTH_PROP, "source",
    # #637: what the way is (ROAD_KIND_PROP), and a foot or cycle path's own
    # `lit=yes` (ROAD_PATH_LIT_PROP): the only thing that lights one, so a lit
    # path is not welded into a dark one. Other roads carry neither.
    ROAD_KIND_PROP, ROAD_PATH_LIT_PROP,
)

# --- Short service stubs: painted, not built (#420) --------------------------
#
# Lillehammer (v1.37.0) wrote 9,877 road splines, 5,142 of them `service`, and
# Workbench's road build took ~18 of the import's 43 minutes. Chaining ways
# cannot bring the count down much (3-8 %: a stub has nothing to chain to).
# The owner's rule, 2026-12-13: a service way with a free end (an end no other
# road shares: a driveway, a parking spur) shorter than this, not on a bridge,
# gets no road spline. It keeps its paint, its road bed and its tree
# clearance, so it is still a driveway on the map. Lillehammer: 2,798 stubs,
# 67 of 977 km of road.
ROAD_STUB_PAINT_ONLY_CLASSES: frozenset[str] = frozenset({"service"})
ROAD_STUB_PAINT_ONLY_MAX_M = 50.0

# Importance ranking — lower wins. A "huvudled" (main road) keeps its geometry
# and side roads are snapped onto it, never the other way round.
ROAD_CLASS_RANK: dict[str, int] = {
    "motorway": 0, "trunk": 0,
    "motorway_link": 1, "trunk_link": 1,
    "primary": 2, "primary_link": 3,
    "secondary": 4, "secondary_link": 5,
    "tertiary": 6, "tertiary_link": 7,
    "unclassified": 8, "residential": 8,
    "living_street": 9, "pedestrian": 9, "service": 10,
    "track": 11,
    "path": 12, "footway": 12, "cycleway": 12, "bridleway": 12,
    # #390: a runway outranks every road, a taxiway every road but a motorway.
    "runway": 0, "taxiway": 1,
}
ROAD_RANK_DEFAULT = 8

# `highway=road` is OSM's tag for a road whose class the mapper did not know.
# It is a real, drivable road, and a bridge is often the piece left with it:
# on the Lanna map (E2E 2026-12-16) both ways tagged so were bridges over the
# E18, one of them on road 204. Left out of the road query, each was a gap
# between two road ends at the motorway bank, with no deck.
#
# Such a way is fetched and built as the road it is part of: the class of the
# ways that end where it starts and where it stops, when both ends agree on
# one, else the fallback. No table downstream ever sees the value itself.
ROAD_UNKNOWN_CLASS = "road"
ROAD_UNKNOWN_CLASS_FALLBACK = "unclassified"

# #584: road classes OSM also maps as an area. Such a way is a road only as
# a line; with `area=yes` it is the outline of a square, and built as a
# spline it would be a ring road round the square. The road query asks for
# the lines only. Central Stockholm (59.30-59.34 N, 18.02-18.10 E): 413
# pedestrian streets and 136 pedestrian squares (area=yes).
ROAD_LINE_ONLY_CLASSES: tuple[str, ...] = ("pedestrian",)

# #793: these classes, where OSM gives neither a width nor lanes, are built as
# wide as the space between the houses beside them: from
# ROAD_WIDTH_OVERRIDE_MIN_M (the narrowest both street prefabs are measured at)
# up to the class default (6 m, a square or a wide shopping street). An
# old-town lane 2-4 m between its walls was built 6 m, into the houses.
ROAD_FIT_BETWEEN_HOUSES_CLASSES: frozenset[str] = frozenset({"pedestrian"})
# The share of the way that may be narrower than the width taken: one corner
# that juts out does not make a street a lane.
ROAD_FIT_NARROWER_SHARE = 0.10
ROAD_FIT_STATION_M = 2.0
# In steps of this: ways of one street are joined only at the same width.
ROAD_FIT_STEP_M = 0.5

# #570: a bridge on a way whose `highway` value is not in the road query is
# not built, and #563 was one found only by eye. The road query therefore
# also asks for those bridge ways (and builds none of them), and a run warns
# about each with its OSM id. These values are left out on purpose and are
# only counted: a road not built yet or no longer there, a race track, a bus
# platform, and a corridor or a lift inside a building (a skyway).
# Tunnels are not asked for. A road in a tunnel (`tunnel=yes`) is left out of
# the map anyway (#396), and an unlisted way through a building passage is
# no different from any other unlisted way. In central Stockholm they were
# 223 ways, mostly stairs in metro stations, against 18 bridges.
ROAD_UNLISTED_BRIDGE_EXPECTED: tuple[str, ...] = (
    "proposed", "construction", "abandoned", "disused", "razed",
    "raceway", "platform", "corridor", "elevator",
)
# OSM ids listed per value in the log line and metadata.json.
ROAD_UNLISTED_BRIDGE_MAX_IDS = 20

# Streets and roads proper: everything more important than a service way.
# These keep the profile the heightmap gave them when the ground under a
# building is levelled (#309). A service way, track or path is a driveway, a
# yard or the walk to the door: it belongs to the plot and is levelled with it.
ROAD_STREET_CLASSES: tuple[str, ...] = tuple(
    road_class for road_class, rank in ROAD_CLASS_RANK.items()
    if rank < ROAD_CLASS_RANK["service"]
)

# A road end this close to a more important road is treated as a junction and
# snapped onto that road's exact vertex, so the two splines share a coordinate
# and leave no seam. Wide enough to cover OSM geometry noise, narrow enough not
# to grab a parallel road across a verge.
ROAD_JUNCTION_SNAP_M = 12.0

# Target spacing between spline control points *before* elevation sampling.
# Enfusion interpolates straight between control points, so a sparse spline
# cuts into rising ground and flies over falling ground (#161). 8 m tracks
# terrain closely without exploding the point budget.
ROAD_POINT_SPACING_M = 8.0

# #662: near a junction the road's heights are read this close together, this
# far along the road from the junction's point, before the spline is
# simplified. There the ground is another road's bed for the first metres
# (built / 2 + ROAD_BED_MARGIN_M, then its shoulder), level where this road
# climbs or falls: a shape shorter than ROAD_POINT_SPACING_M, which the
# simplifier never saw. The step is the terrain's cell; the reach covers the
# level bed and shoulder of a 13 m road met at 45 degrees (16 m) and the
# start of the ease beyond it.
ROAD_JUNCTION_SAMPLE_STEP_M = 2.0
ROAD_JUNCTION_SAMPLE_REACH_M = 20.0

# Never densify a single road beyond this many points, whatever its length.
ROAD_MAX_DENSIFIED_POINTS = 5000

# Simplification tolerances applied after elevation sampling. A point is
# dropped only when BOTH the horizontal deviation and the vertical deviation
# from the chord stay inside these bounds — the vertical term is what keeps the
# spline on the ground.
ROAD_HORIZONTAL_TOLERANCE_M = 1.0
# 5 cm, not the 25 cm it was until #317: the heightmap now carries a road bed
# at the spline's height, and a spline allowed to leave it by 25 cm lies under
# the ground it was levelled into. The terrain's own height step is 1/32 m.
ROAD_VERTICAL_TOLERANCE_M = 0.05


# ---------------------------------------------------------------------------
# What the road generator builds (#317)
# ---------------------------------------------------------------------------
# Read from the base game's generator prefabs, not from OSM and not from memory:
# data007.pak, Prefabs/WEGenerators/Roads/**/RG_*.et, game 1.9.0.37.
#
#   width     `RoadWidth`. The generator hands it to the RoadEntity it builds:
#             the street Workbench built from RG_Road_Asphalt_E_01_DashedLine
#             was saved with `Width 12` although the prefab's own nested
#             RoadEntity says 8 (ENFUSION_CONTRACT 11.21). This is the width
#             of the road that exists in the world, whatever OSM says.
#   falloff   `RoadFalloffWidth`, the distance over which the engine blends its
#             own terrain adjustment back to the natural ground.
#   priority  `AdjustHeightMapPriority`. Recorded, not used yet.
#   falloff_start  `FalloffStartWidth`: the flat band past the road's edge
#             before the falloff starts (#386). Read from the same .et files
#             (2026-12-12): 1 on the dirt, forest, trail and cobblestone
#             prefabs; the asphalt ones do not set it and take the script's
#             default, 2 (RoadGeneratorEntity.c, core data.pak).
#
# The heightmap arrives with the bed already in it (services/road_bed.py),
# and the surface masks with the road painted at this width. The engine's own
# flatter (AdjustHeightMap, 1 on every RG_ road prefab) runs when a road is
# rebuilt, the import's rebuild included, and moves that bed again (#632:
# up to 0.174 m along a main road at a junction, measured 2026-12-19), so
# the layer writes AdjustHeightMap 0 on every road generator.
ROAD_PREFAB_GEOMETRY: dict[str, dict[str, float]] = {
    "RG_Road_Asphalt_E_01":            {"width": 12.0, "falloff": 2.0, "priority": 50, "falloff_start": 2.0},
    "RG_Road_Asphalt_E_01_DashedLine": {"width": 12.0, "falloff": 2.0, "priority": 50, "falloff_start": 2.0},
    "RG_Road_Asphalt_E_01_Narrow":     {"width": 8.0,  "falloff": 2.0, "priority": 50, "falloff_start": 2.0},
    "RG_Road_Asphalt_E_02":            {"width": 8.0,  "falloff": 4.0, "priority": 47, "falloff_start": 2.0},
    "RG_Road_Asphalt_E_03":            {"width": 8.0,  "falloff": 2.0, "priority": 46, "falloff_start": 2.0},
    "RG_Road_Cobblestone_01":          {"width": 8.0,  "falloff": 4.0, "priority": 51, "falloff_start": 1.0},
    "RG_Road_Dirt_01":                 {"width": 4.0,  "falloff": 4.0, "priority": 45, "falloff_start": 1.0},
    "RG_Road_Dirt_02":                 {"width": 4.5,  "falloff": 4.0, "priority": 46, "falloff_start": 1.0},
    "RG_Road_Forest_01":               {"width": 4.5,  "falloff": 4.0, "priority": 46, "falloff_start": 1.0},
    "RG_TrailDirt_01":                 {"width": 1.75, "falloff": 2.2, "priority": 30, "falloff_start": 1.0},
    "RG_TrailGravel_01":               {"width": 1.75, "falloff": 2.2, "priority": 29, "falloff_start": 1.0},
    # #390: the runway prefabs set RoadWidth only; falloff, falloff start and
    # priority are the script's defaults (20, 2, 0), and AdjustHeightMap is
    # off (RoadGeneratorEntity.c, core data.pak, read 2026-12-12).
    "RG_Runway_20m":                   {"width": 20.0, "falloff": 20.0, "priority": 0, "falloff_start": 2.0},
    "RG_Runway_40m":                   {"width": 40.0, "falloff": 20.0, "priority": 0, "falloff_start": 2.0},
    "RG_Runway_60m":                   {"width": 60.0, "falloff": 20.0, "priority": 0, "falloff_start": 2.0},
}

# #386: a generator's terrain flatter reaches RoadWidth / 2 +
# FalloffStartWidth + RoadFalloffWidth from its spline (UpdateTerrain in
# RoadGeneratorEntity.c). The margin covers the engine's curve leaving the
# straight line between control points (up to 0.19 m, §11.22).
ROAD_FLATTER_MARGIN_M = 1.0

_unmeasured = KNOWN_ROAD_PREFABS - ROAD_PREFAB_GEOMETRY.keys()
if _unmeasured:  # pragma: no cover - a config error, caught at import
    raise RuntimeError(
        f"Road prefabs without a measured width: {sorted(_unmeasured)}. "
        f"Read RoadWidth from the prefab and add it to ROAD_PREFAB_GEOMETRY."
    )

# An asphalt road gets one of the two 12 m prefabs only when it is at least
# this wide; anything narrower gets an 8 m one, built at the road's own width
# by a RoadWidth override (road_width_for, #323).
ROAD_ASPHALT_MAIN_MIN_WIDTH_M = 10.0
ROAD_ASPHALT_MAIN_PREFAB = "RG_Road_Asphalt_E_01_DashedLine"
ROAD_ASPHALT_MINOR_PREFAB = "RG_Road_Asphalt_E_01_Narrow"
# #584: classes that never get the 12 m main road, whose mesh has a dashed
# centre line: a pedestrian street tagged 10 or 15 m wide (4 of Stockholm's
# 413) is built 8 m on the minor road instead.
ROAD_MINOR_PREFAB_ONLY_CLASSES: frozenset[str] = frozenset({"pedestrian"})


def road_built_width_m(prefab_name: str) -> float:
    """Width in metres of the road the generator ``prefab_name`` builds when
    nothing overrides it: the prefab's own ``RoadWidth``.

    A road's actual width is :func:`road_width_for`; this one is the prefab
    default, which the 12 m / 8 m choice in ``select_road_prefab`` reads.
    """
    return ROAD_PREFAB_GEOMETRY[validate_road_prefab(prefab_name)]["width"]


# --- Narrower asphalt (#323) ------------------------------------------------
#
# A `RoadWidth` line on the RoadGeneratorEntity overrides the prefab's width,
# and the RoadEntity Workbench builds from it has that Width. Measured in
# Workbench 1.9.0.42 on the French test map: 219 asphalt generators given
# their OSM width (3.5, 4, 5, 6, 7 m), built Width equal to it on every one,
# the line kept by a save, no terrain tile changed, the mesh narrower with
# the prefab's own texture (ENFUSION_CONTRACT 11.37). The base game does the
# same: RG_Path_Concrete_USSR_01 is a 7.5 m generator at RoadWidth 2.25.
#
# Only the prefabs and the range that were measured. A road is never built
# wider than its prefab (the 12 m choice is select_road_prefab's), and never
# narrower than the narrowest width built (a 2 m asphalt cycleway gets 3.5 m).
ROAD_WIDTH_OVERRIDE_PREFABS: frozenset[str] = frozenset({
    "RG_Road_Asphalt_E_01_Narrow",
    "RG_Road_Asphalt_E_02",
})
ROAD_WIDTH_OVERRIDE_MIN_M = 3.5

# A sidewalk mapped as a way of its own is kept only in a built-up area (the
# owner's rule for #323: "only in tätorter"). Built-up: urban land use
# (URBAN_LAND_USE_TYPES), or a building within this distance of the
# sidewalk's middle. 50 m is the gap between houses that Statistics Norway's
# tettsted definition allows. OSM land use alone left out 147 of Lillehammer's
# 191 sidewalks, all of them in town between the land-use polygons; with a
# building within 50 m, 3 were left out.
ROAD_SIDEWALK_BUILT_UP_BUILDING_M = 50.0


def road_width_for(prefab_name: str, width_m: float, kind: str = "") -> float:
    """Width in metres of the road built along a road ``width_m`` wide (its
    OSM or inferred width) with the generator ``prefab_name``. ``kind``: the
    way's ROAD_KIND_PROP; a foot or cycle path and a tractor road are built
    at their class's width on the prefabs measured for it (#637).

    The one place the built width is decided: the road bed, the paint, the
    ditches, the tree clearance, the manifest and the layer's ``RoadWidth``
    line all read it, so the ground is levelled and painted exactly as far as
    the road reaches (#317, #323).
    """
    prefab = validate_road_prefab(prefab_name)
    default = road_built_width_m(prefab)
    kind_range = ROAD_KIND_WIDTH_RANGE_M.get(kind or "", {}).get(prefab)
    if kind == ROAD_KIND_STONE and prefab == ROAD_STONE_PREFAB and stone_streets_enabled():
        # #617: a stone street at its own width, no narrower than measured.
        kind_range = (float(ROAD_STONE_MIN_WIDTH_M), default)
    if prefab in AEROWAY_WIDTH_RANGE_M or kind_range is not None:
        low, high = kind_range or AEROWAY_WIDTH_RANGE_M[prefab]
        try:
            width = float(width_m)
        except (TypeError, ValueError):
            return default
        if width != width or width <= 0:  # NaN, or no width
            return default if kind_range is None else low
        return min(high, max(low, width))
    if prefab not in ROAD_WIDTH_OVERRIDE_PREFABS:
        return default
    try:
        width = float(width_m)
    except (TypeError, ValueError):
        return default
    if width != width:  # NaN
        return default
    return min(default, max(ROAD_WIDTH_OVERRIDE_MIN_M, width))


def road_width_override_m(prefab_name: str, built_width_m: float) -> float | None:
    """The ``RoadWidth`` the layer has to write for a road built
    ``built_width_m`` wide with ``prefab_name``, or ``None`` when the prefab's
    own width is the one built."""
    default = road_built_width_m(prefab_name)
    built = float(built_width_m)
    # A runway may be built wider than its prefab (#425), and so may a path
    # on the 1.75 m dirt trail (#637): the line is written whenever the two
    # differ. No other road is ever built wider than its prefab
    # (road_width_for).
    return built if abs(built - default) > 1e-6 else None


# --- The road bed in the heightmap (services/road_bed.py, #317) -------------
#
# The control is the one street Workbench itself levelled on the reference
# map: terrain equal to the road's height to within one height step, flat to
# 6-7 m from the centre line of a 12 m road, natural again by about 11 m.
#
# Flat beyond the road's edge by this much. The terrain is a 2 m grid of
# triangles, so the vertex one cell outside the road still shapes the ground
# under its edge; and the spline may leave the surveyed centre line by
# ROAD_HORIZONTAL_TOLERANCE_M.
ROAD_BED_MARGIN_M = 2.0
# Beyond that the bed blends back to the natural ground over this distance.
ROAD_BED_SHOULDER_M = 4.0
# The bed's height along a road is the natural ground on its centre line,
# smoothed along that road with a Gaussian of this sigma.
ROAD_BED_PROFILE_SIGMA_M = 5.0
# Roads that meet at a junction get one height there, the most important
# road's. A lesser road is eased from that height back to its own over this
# distance along itself.
ROAD_BED_JUNCTION_BLEND_M = 15.0
# The bed keeps this far from water (and its banks) before it has full
# strength, so a road meets a carved stream without a step. A road running
# along the water, not across it, keeps its bed on its own carriageway and
# margin (#711, road_bed._pieces); only the ground beyond keeps off.
ROAD_BED_WATER_FEATHER_M = 6.0

# --- Ways side by side on a quay (services/quay_roads.py, #794) --------------
#
# The lower of two ways gets the higher one's height where their edges are
# closer than this: one terrain cell, which cannot hold a wall between them.
ROAD_QUAY_GAP_M = 2.0
# Only where the lower one's edge is this near the water, and the two run
# along each other at least this far. Measured on Gamla stan (quays) against
# two Lillehammer boxes (river paths that must stay where they are).
ROAD_QUAY_WATER_M = 4.0
ROAD_QUAY_RUN_M = 10.0
# More than this apart they are two terraces, and each keeps its height.
ROAD_QUAY_MAX_LIFT_M = 3.0
# The lift is let down along the way at this grade.
ROAD_QUAY_EASE_GRADE = 0.10
# The lifted way's bed fills the ground this far past its carriageway, over
# the edge of broad water too: half a cell, so its edge has ground under it.
ROAD_QUAY_FILL_M = 1.0

# --- Fords: a path through a small stream (services/path_fords.py, #668) ----
#
# A path, footway, bridleway or steps crossing a ditch, a drain or a stream
# gets no pipe (#628) and no bridge deck (#601): it goes down to the carved
# bed and the water runs over it. The bed step shapes that ford, so the path
# lies on its ground and its generator carries AdjustHeightMap 0 (#632).
#
# The steepest ramp down a bank, rise over run. 1 in 4 is about what the
# stream carve gives its own banks (18-26 % measured on SE_59N_15E), so the
# ford mostly levels the ground across the path and seldom digs; a footpath
# to a ford is commonly this steep, and a character walks it.
PATH_FORD_SLOPE = 0.25
# A ford is shaped only where each ramp is at most this long (a bank at most
# PATH_FORD_SLOPE x this = 4 m above the bed). A deeper crossing is a ravine,
# not a ford: the way keeps off the water as any road does.
PATH_FORD_MAX_RAMP_M = 16.0
# The stream's carved cells under the path's bed within this distance of the
# crossing are the ford's bottom; none of them is ever raised.
PATH_FORD_CHANNEL_M = 8.0
# The path's spline gets a point at least this often through a ford (the
# terrain's own cell, where it is larger), so the curve follows the ramps.
PATH_FORD_POINT_SPACING_M = 2.0

# Ground the bed step moved by more than this (bed, shoulders, ditches, fills)
# is the pipeline's own earthwork: the surface masks paint no slope rock on
# it (#434).
ROAD_BED_RESHAPED_MIN_M = 0.05

# --- Ditches beside rural roads (services/road_bed.py, #332) -----------------
#
# Rural roads in the Nordic countries run between ditches. The ditch is cut
# into the heightmap before the beds are laid, so every road that crosses it
# fills it again (a driveway or a junction), and its profile starts at the
# edge of the road's level bed (ROAD_BED_MARGIN_M beyond the built width):
#
#   bed (level) | inner slope | bottom | outer slope | natural ground
#
# Set by the road classifier on every road that may have a ditch; the bed
# reads only this, never the country or the class again.
ROAD_DITCH_PROP = "ditch"
# Primary countries whose maps get ditches.
ROAD_DITCH_COUNTRIES: tuple[str, ...] = ("SE", "NO", "DK", "FI")
# Road classes that get one. Not links (an interchange is not a ditch), not
# service ways (a driveway or a yard), not paths, footways or cycleways.
ROAD_DITCH_CLASSES: tuple[str, ...] = (
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "unclassified", "residential", "track",
)
# The bottom lies this far below the lower of the road and the natural ground
# beside it. 1.2 m from v1.26 on (#337): the owner found the 0.6 m of v1.24.0
# too shallow, and picked 1.2 m from street-level pictures of the same map at
# 0.6, 0.9 and 1.2 m. With the 3 m inner run that is an inner slope of 1:2.5.
ROAD_DITCH_DEPTH_M = 1.2
# The depth follows the land (#337, the owner's choice): it is the typical
# depth, moved per station along the road and kept within
# ROAD_DITCH_DEPTH_RANGE_M, then smoothed along the road over
# ROAD_DITCH_DEPTH_SMOOTH_M so it never steps.
ROAD_DITCH_DEPTH_RANGE_M: tuple[float, float] = (0.8, 1.6)
ROAD_DITCH_DEPTH_SMOOTH_M = 10.0
# Deeper in a hollow, where water gathers; shallower on a crest. The relief
# is the road's natural ground against the mean of the land on rings this far
# round it; each metre of it moves the depth by the gain, at most by the cap.
ROAD_DITCH_RELIEF_RINGS_M: tuple[float, ...] = (25.0, 50.0)
ROAD_DITCH_RELIEF_GAIN = 0.15
ROAD_DITCH_RELIEF_CAP_M = 0.3
# Shallower where the road climbs or falls steeply along its length (the water
# runs off along it): nothing below the first grade, the full cut at the second.
ROAD_DITCH_GRADE_FULL = 0.02
ROAD_DITCH_GRADE_SHALLOW = 0.08
ROAD_DITCH_GRADE_CUT_M = 0.3
# And a little irregular, so no ditch looks drawn with a ruler: two slow waves
# along the road, their lengths drawn from this range, together at most this
# much either way. Seeded by the road, like the entrances.
ROAD_DITCH_WOBBLE_M = 0.15
ROAD_DITCH_WOBBLE_WAVE_M: tuple[float, float] = (40.0, 120.0)
# From the edge of the level bed down to the bottom. In place of the bed's
# shoulder: the ditch is the road's way back to natural ground.
ROAD_DITCH_INNER_M = 3.0
# The bottom. Two metres, so that it holds at least one row of vertices
# whatever the road's angle to the grid.
ROAD_DITCH_BOTTOM_M = 2.0
# From the bottom back up to natural ground.
ROAD_DITCH_OUTER_M = 3.0
# Across a slope steeper than this the ditch fades out, and is gone at the
# second: the outer slope would become a cliff. The bed's shoulder stays.
ROAD_DITCH_SLOPE_FULL = 0.15
ROAD_DITCH_SLOPE_NONE = 0.25
# No ditch this close to a building, nor in urban land use or on the
# mountain: bare rock, scree, and fell (OSM natural=fell and Lantmäteriet
# Kalfjäll, #391; Glaciär arrives as bare_rock).
ROAD_DITCH_BUILDING_CLEAR_M = 10.0
ROAD_DITCH_NO_LAND_USE: tuple[str, ...] = (
    "residential", "industrial", "commercial", "retail", "bare_rock", "scree", "fell",
)
# Where a ditch reaches one of those, or water, it gets shallower over this
# distance instead of ending in a wall.
ROAD_DITCH_FADE_M = 8.0
# Field and forest entrances: the ditch is crossed where a tractor or a
# forest machine leaves the road, mostly where no way is mapped. On each side
# of a road, one every ROAD_DITCH_CROSSING_EVERY_M (drawn at random between
# the two, the same for the same road on every run). The ditch is filled
# over ROAD_DITCH_CROSSING_WIDTH_M and comes back over ROAD_DITCH_CROSSING_RAMP_M
# to each side. Crossings at mapped junctions come on top: there the
# crossing road's bed fills the ditch.
#
# #627 (owner, 2026-12-18): off. Nothing leads off the road at a drawn
# entrance, so its two pipes read as pipes lying in a ditch at random. The
# pipes go where a mapped way crosses the ditch instead
# (road_bed._way_crossings). Was (80.0, 250.0); a range switches them on again.
ROAD_DITCH_CROSSING_EVERY_M: tuple[float, float] | None = None
ROAD_DITCH_CROSSING_WIDTH_M = 6.0
# The fill's ends slope down into the ditch over this distance (about 1:1.25
# for a 1.2 m ditch, as a field entrance is built). Was 3.0 in v1.24.0; the
# pipe under it (#334) shows its mouth where the end is steep.
ROAD_DITCH_CROSSING_RAMP_M = 1.5
# A cell counts as ditch (and keeps its trees off) where it lies this much
# below the bed's own shoulder would have left it.
ROAD_DITCH_MIN_CUT_M = 0.15

# Culverts (#334): a concrete pipe under each end of a field or forest
# entrance, lying along the ditch on its bottom, its mouth just past the toe
# of the fill. The base game's only culvert (Culvert_01_small) is a 3.2 m
# headwall that needs about 1.5 m of drop; a 1.2 m ditch takes this pipe.
# Measured in Workbench 1.9.0.42 (workbench/sfp/pipe_measured.jsonl):
# GenericEntity, absolute Y (not RELATIVE_Y), local AABB X -1.975..2.025,
# Y 0..0.685, Z -0.344..0.341: 4 m long along X, origin at its bottom. It is
# a destructible prop with a replication component, not a static structure.
ROAD_CULVERT_PREFAB = "Prefabs/Props/Construction/ConcretePipe/ConcretePipe_01_Long.et"
ROAD_CULVERT_PREFAB_GUID = "6720CD0D5B7B7768"
ROAD_CULVERT_PREFAB_CLASS = "GenericEntity"
ROAD_CULVERT_LENGTH_M = 4.0
ROAD_CULVERT_DIAMETER_M = 0.685
# The box's centre lies this far along local +X from the origin.
ROAD_CULVERT_CENTRE_X_M = 0.025
# The pipe's bottom lies at least this far below the ditch bottom at its
# mouth (an invert is set into the bed, not on it), and deeper where the fill
# would not cover its other end by ROAD_CULVERT_COVER_M (where a ditch is
# shallow, a 0.685 m pipe has little room). Never more than half the mouth is
# buried.
ROAD_CULVERT_SINK_M = 0.15
ROAD_CULVERT_COVER_M = 0.05
# The mouth stands this far out past the toe of the fill: where the ditch has
# its full depth again (measured on the 2 m grid: about 1.5 m past the toe).
ROAD_CULVERT_MOUTH_OUT_M = 1.0
# Only where the ditch is really there beyond the entrance: the ground at the
# ditch bottom, a little past the mouth, at least this far below the road.
ROAD_CULVERT_MIN_DITCH_M = 0.4
# #627: and only where that ditch has its other bank. Below the road alone is
# not a ditch: a road on a bank over flat or falling land passes that test,
# and the pipe then lies on the grass beside it. The ground on the outer bank
# (past the bottom and the outer slope) stands at least this far above the
# ditch bottom at the mouth.
ROAD_CULVERT_MIN_BANK_M = 0.3
# And only under a fill: the ground over the pipe's inner end stands at least
# this far above the ditch bottom at its mouth.
ROAD_CULVERT_MIN_FILL_M = 0.3
# #627 (owner, D4): a stream mapped in a road's ditch line keeps its water,
# and the way over it the stream's own pipe (#336). No pair of ditch pipes
# within this distance of a stream's pipe.
ROAD_CULVERT_STREAM_CLEAR_M = 10.0

# Pipes under a road over a stream (#336, #634). The owner's choice of
# 2026-12-18 (D5, D6): the base game's 2 m pipe under a real road over a
# stream where the room allows it, the 0.685 m pipe everywhere else (ditches,
# drains, field ditches, narrow ways, and a stream with no room for the big
# one). Measured in Workbench 1.9.0.42 (probe of 2026-12-18, #634):
# ConcretePipe_01_Large is a GenericEntity, absolute Y, static (RigidBody,
# not dynamic), one hollow collider; local box X -1.251..1.251, Y 0..2.0,
# Z -1.0..1.0, its length along X centred on the origin, the origin at its
# bottom; bore 1.59 m, its inside bottom 0.205 m over the origin. Its ends
# are socket and spigot: pieces of one yaw overlap 0.15 m, 2.35 m apart.
ROAD_CULVERT_LARGE_PREFAB = "Prefabs/Props/Construction/ConcretePipe/ConcretePipe_01_Large.et"
ROAD_CULVERT_LARGE_PREFAB_GUID = "5E249786B7A6896D"
ROAD_CULVERT_LARGE_PREFAB_CLASS = "GenericEntity"
ROAD_CULVERT_LARGE_LENGTH_M = 2.5
ROAD_CULVERT_LARGE_PITCH_M = 2.35
ROAD_CULVERT_LARGE_DIAMETER_M = 2.0
ROAD_CULVERT_LARGE_CENTRE_X_M = 0.0
# Set into the stream bed at an open mouth: the pipe's inside bottom lies
# 0.4 m under the bed, so the stream (#628: about 0.75 m of water) runs in
# it, and a little less than a third of the pipe is under the ground.
ROAD_CULVERT_LARGE_SINK_M = 0.6
# Deeper than this it would show little more than its crown over the water:
# where the road leaves no room for the pipe and its cover at this depth, the
# small pipe (D6).
ROAD_CULVERT_LARGE_MAX_SINK_M = 0.8
# The road over it: at least this much ground over its top wherever it lies
# under the road's level bed. Where that does not fit, the small pipe (D6).
ROAD_CULVERT_LARGE_COVER_M = 0.3
# #627 (owner, D4): a narrow way over a stream (a driveway over a stream in
# a road's ditch line) is laid over it only as wide as its own bed, with no
# shoulder over the channel either side (a steep fill), and its pipe is as
# long as that bed and reaches this far into the open channel past it (one
# cell of the 2 m terrain: the fill's own step).
STREAM_CULVERT_NARROW_HIGHWAYS: tuple[str, ...] = ("service", "track", "cycleway")
STREAM_CULVERT_NARROW_MOUTH_OUT_M = 2.0
# Which pipe a stream gets under which way (#634). The big pipe only under
# these, and only over a stream (water_type "stream").
STREAM_CULVERT_LARGE_HIGHWAYS: tuple[str, ...] = (
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "road",
)

# Road paint (services/surface_mask_generator.py): full weight across the
# built width, then one cell of fade *outside* it. The fade used to run two
# cells inwards, which left a 5 m street without a single full-weight cell.
ROAD_PAINT_FADE_PX = 1


# ---------------------------------------------------------------------------
# Runways and taxiways (#390)
# ---------------------------------------------------------------------------
# OSM `aeroway=runway|taxiway` ways join the road network as roads of their
# own class (`highway` set to the aeroway value, `aeroway` kept): they are
# classified, bedded, painted and written as road generators like any road.
# The generators are the base game's concrete runways (Type Runway), which
# exist at 20, 40 and 60 m (10 m only outside PrefabLibrary, not used).
#
# Width from the tag (#425): the base game widens a runway with RoadWidth on
# the generator. Arland has an RG_Runway_40m at RoadWidth 43 whose RoadEntity
# is built 43 wide, and Everon an RG_Runway_10m at 12.75 (census of both
# worlds, 2026-12-13). So a runway is the 20 m or the 40 m prefab, both
# written built (§11.41), at its tagged width within the range below. The
# 60 m prefab's built form was never read off a saved layer, so it is
# no longer chosen.
AEROWAY_ROAD_CLASSES: tuple[str, ...] = ("runway", "taxiway")
# Width without a `width` tag. 40 m is a regional airfield's runway; a
# taxiway is rarely wider than 23 m.
AEROWAY_DEFAULT_WIDTH_M: dict[str, float] = {"runway": 40.0, "taxiway": 20.0}
# The prefab for a built width: the nearest of the three, never narrower than
# the paved strip by more than half the gap to the next.
AEROWAY_PREFAB_BY_WIDTH: tuple[tuple[float, str], ...] = (
    (30.0, "RG_Runway_20m"),
    (float("inf"), "RG_Runway_40m"),
)
# The widths each runway prefab is built at (RoadWidth), metres: from half
# to one and a half times its own, so the drawn markings are never squeezed
# or stretched further than that. A wider tag gets the upper bound.
AEROWAY_WIDTH_RANGE_M: dict[str, tuple[float, float]] = {
    "RG_Runway_20m": (10.0, 30.0),
    "RG_Runway_40m": (30.0, 60.0),
}
# A runway is concrete; a grass or gravel strip is not, and the concrete
# mesh would draw a paved runway where there is none. Such a strip is left
# out (no generator, no bed, no paint). Untagged counts as paved.
AEROWAY_PAVED_SURFACES: tuple[str, ...] = (
    "", "paved", "asphalt", "concrete", "concrete:plates", "concrete:lanes",
)
# The bed's height along a runway is the natural ground smoothed with this
# sigma: a runway's grade is about 1 %, where a road follows the ground
# (ROAD_BED_PROFILE_SIGMA_M is 5 m, a railway's 100 m).
AEROWAY_BED_PROFILE_SIGMA_M = 150.0
# Where a taxiway meets a runway (or another taxiway) it is brought to the
# other's height and eased back to its own over this distance: over a road's
# 15 m, a metre between two strips was a 27 % ramp on the Hamar test map.
AEROWAY_JUNCTION_BLEND_M = 100.0


def aeroway_prefab(width_m: float) -> str:
    """The runway generator for a paved runway or taxiway ``width_m`` wide."""
    try:
        width = float(width_m)
    except (TypeError, ValueError):
        width = AEROWAY_DEFAULT_WIDTH_M["runway"]
    if width != width:  # NaN
        width = AEROWAY_DEFAULT_WIDTH_M["runway"]
    for upper, prefab in AEROWAY_PREFAB_BY_WIDTH:
        if width < upper:
            return prefab
    return AEROWAY_PREFAB_BY_WIDTH[-1][1]  # pragma: no cover - inf above
