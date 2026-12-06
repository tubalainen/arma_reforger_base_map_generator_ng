"""
Building classification + Enfusion prefab catalog.

Same architecture as ``config.roads``: a known-good prefab catalog plus a
validator. When ``KNOWN_BUILDING_PREFABS`` has an entry for a category, the
buildings layer emits a positioned prefab instance; otherwise it falls back
to a closed-spline footprint marker the user wires manually.

v1.4.1 (2026-05-15) populates the catalog with verified paths sourced from
public Arma Reforger mod source on GitHub. The paths below appear in
production ``.layer`` files of community mods (Overthrow, Coalition,
PodvalAR, GB-Map, DarcMods, …) — i.e. they have been opened and saved by
Workbench against a stock Reforger install, proving the resources resolve.

How the catalog was assembled (v1.4.1):
  1. ``gh api search/code -q '"Prefabs/Structures/Houses" extension:layer'``
     across all public repos (~87 hits at sourcing time).
  2. Pulled the contents of 30 layer files.
  3. Regex-extracted every ``Prefabs/Structures/...\\.et`` reference.
  4. Frequency-ranked the unique paths and picked the most-cited base
     variant per category (e.g. ``FarmHouse_E_1L01.et`` had 5 references —
     more than any other farm building).
  5. Cross-checked against ``feature_extractor.extract_building_features``
     category labels so every category produced there has a mapping here.

Issue #73 (Part 2) is the trigger for this change: the user wants buildings
to appear in the editor as real Building_*.et prefab instances, not as
footprint splines. The v1.4.0 generator already emitted descriptive
``Building_<Type>_<Name|Quadrant>_NNN`` names — this commit finishes the
job by giving the auto-placement code real paths to instantiate.

To replace a chosen variant: edit the path in ``KNOWN_BUILDING_PREFABS``
below. To go back to footprint-marker mode for a category: remove its
entry. The catalog is intentionally hand-curated rather than auto-generated
so we never fabricate paths that fail to resolve in Workbench.

Maintenance: when Bohemia adds new building prefabs (or renames existing
ones in a Reforger patch), the layer files in the same mod corpus will be
updated to point at the new names — rerunning the harvest above will surface
the changes and inform the next maintenance pass on this catalog.
"""

from __future__ import annotations

import math

# Path under the ArmaReforger data root where structure prefabs live.
# All paths in KNOWN_BUILDING_PREFABS are relative to the addon root and
# resolve under this base.
BUILDING_PREFAB_BASE = "Prefabs/Structures"

# Verified (category → .et path) mappings sourced from public Reforger mod
# source on GitHub (v1.4.1). Every path in this dict appears in at least
# one shipped community mod's .layer file, which means Workbench has loaded
# it successfully against a stock Reforger install.
#
# Category labels are produced by
# services.feature_extractor.extract_building_features() from OSM
# ``building=<value>`` tags. All ten categories that extractor emits are
# covered below.
KNOWN_BUILDING_PREFABS: dict[str, str] = {
    # Civilian houses ---------------------------------------------------------
    # Single-floor village house. Most-cited single-storey house in the corpus.
    "Building_House": (
        "Prefabs/Structures/Houses/Village/"
        "House_Village_E_1I01/House_Village_E_1I01.et"
    ),
    # 2-floor town house used as the default residential prefab. The "I" in
    # ``2I01`` is the Everon model line (Interior). Three independent mods
    # use this exact path for residential buildings in towns.
    "Building_Residential": (
        "Prefabs/Structures/Houses/Town/"
        "House_Town_E_2I01/House_Town_E_2I01.et"
    ),
    # Apartments: Reforger 1.x doesn't ship a dedicated multi-unit block, so
    # the larger 2-floor "Villa" variant is the closest stand-in. Workbench
    # users can swap to a custom apartments prefab in the editor.
    "Building_Apartments": (
        "Prefabs/Structures/Houses/Villa/"
        "Villa_E_2I01/Villa_E_2I01.et"
    ),

    # Religious ---------------------------------------------------------------
    # v1.15.4 (issue #198): the previous path
    # ``Cultural/Churches/Church_01/Church_01.et`` was *inferred* from the
    # existence of ``Church_01_ruin.et`` and does not exist — the GitHub
    # layer corpus has no reference to it anywhere. The real resources under
    # ``Churches/`` are ``Church_01/Church_01_white.et``,
    # ``Church_01/Church_01_red.et``, ``ChurchSmall_E_01.et`` and
    # ``ChurchSmall_E_01_weathered.et``. ChurchSmall_E_01 is the one with two
    # independent references (HubSesk/QuickTvT_Podval, Sm1g00l/Predador-Core)
    # and reads as a generic village church, so it is the catalogued default.
    #
    # v1.18.5: the file sits in a same-named subfolder in the 1.9.0.37
    # resource database. Layers saved before 2026 reference it one level up;
    # the GUID is the same either way.
    "Building_Church": (
        "Prefabs/Structures/Cultural/Churches/"
        "ChurchSmall_E_01/ChurchSmall_E_01.et"
    ),

    # Commercial --------------------------------------------------------------
    # Modern shop building — single-storey concrete commercial unit. Used by
    # Overthrow's Test Island for generic shops.
    # v1.18.5: moved into a same-named subfolder, same GUID (see the church).
    "Building_Commercial": (
        "Prefabs/Structures/Commercial/Shops/"
        "ShopModern_E_01/ShopModern_E_01.et"
    ),

    # Industrial / warehouse --------------------------------------------------
    # Office building, the closest "industrial admin" prefab in stock content.
    "Building_Industrial": (
        "Prefabs/Structures/Industrial/Houses/Office_E_01/Office_E_01.et"
    ),

    # Outbuildings ------------------------------------------------------------
    # Garage prefab — comes from the "house addon" family (small civilian
    # outbuilding tied to a village house).
    "Building_Garage": (
        "Prefabs/Structures/Houses/Village/"
        "HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et"
    ),
    # Barn — most-cited agriculture prefab in the corpus.
    "Building_Barn": (
        "Prefabs/Structures/Agriculture/Barn/Barn_E_03/Barn_E_03_closed.et"
    ),
    # Shed — simple stand-alone wooden shed.
    "Building_Shed": (
        "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
    ),

    # Default fallback --------------------------------------------------------
    # When OSM has ``building=yes`` (no further detail) we use the single-storey
    # village house as a sensible default. The user can swap to a custom
    # prefab per-building in the editor if needed.
    "Building_Generic": (
        "Prefabs/Structures/Houses/Village/"
        "House_Village_E_1I01/House_Village_E_1I01.et"
    ),
}


# ---------------------------------------------------------------------------
# Per-resource GUID + entity class (issue #198)
# ---------------------------------------------------------------------------
# Until v1.15.3 the buildings layer emitted ``${<addon GUID>}<path>.et`` for
# every building. That form does not resolve in a ``.layer``: Workbench loads
# the world, creates no entity, and logs nothing at all — so every building in
# every generated map was silently dropped (a 7.9 km test lost all 5,991).
# It is the same defect as issue #111, which section 2 of
# docs/ENFUSION_CONTRACT.md already forbids; buildings were simply never
# migrated to the ``WORLD_PREFAB_*`` pattern when #111 was fixed.
#
# Two things were wrong: the GUID must be the ``.et`` file's **own** resource
# GUID (they differ per file, even between variants of one building), and an
# entity class is required left of the ``:``. The reporter on #198 tested five
# spellings with the addon GUID — including one with the correct class — and
# all five failed, which puts the GUID as the primary fault.
#
# Keyed by **path**, not category: the GUID and class are properties of the
# resource, so the two categories that share House_Village_E_1I01
# (Building_House and Building_Generic) need only one entry, and the tables
# cannot disagree with each other about one file.
#
# Provenance (contract §2: "if we can't read a GUID off a real
# Workbench-saved layer, we don't ship it"). Every GUID below was read off
# ``<Class> : "{GUID}<exact path>"`` lines in .layer files in public mod
# repositories — files Workbench itself wrote. Harvested 2026-09-12 via
# ``gh api search/code`` over ``extension:layer``, counting only references
# whose path matches ours **exactly**: the parallel ``PrefabLibrary/...``
# resources carry different GUIDs for the same building (House_Village_E_1I01
# is EDBC0E94793BA9F1 under ``Prefabs/Structures/`` but BB32FDB0A276A95D
# under ``PrefabLibrary/``), and mixing the two would reproduce #111.
#
#   path                      GUID              independent repos
#   House_Village_E_1I01      EDBC0E94793BA9F1  3 + reporter's Workbench 1.8.0.13
#   House_Town_E_2I01         38A5F3E4578087AB  3
#   Villa_E_2I01              5CADC96916FF1CC4  3
#   Office_E_01               51F233A0BA73532A  3
#   HouseAddon_Garage_E_01    448D2BD96AA205E4  3
#   ShopModern_E_01           CFE8511B2B7E8AAA  2
#   Shed_01                   F08D8E78433D713A  2
#   ChurchSmall_E_01          0FD764569422DBA7  2
#   Barn_E_03_closed          C363B659675041BA  1  <-- see caveat below
#
# Caveat: Barn_E_03_closed is single-source (JoshuaHeathcote1987/GB-Map) —
# 11 candidate layer files referenced the name, only that one at our exact
# path. The sibling ``Barn_E_03_open.et`` (66F1A0049CC2F5BD, a different
# repo) confirms the directory is real. Shipping it is still strictly better
# than the addon GUID, which is known-broken, but it is the first entry to
# re-check if a reporter says barns specifically fail to appear.
BUILDING_PREFAB_GUIDS: dict[str, str] = {
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et": "EDBC0E94793BA9F1",
    "Prefabs/Structures/Houses/Town/"
    "House_Town_E_2I01/House_Town_E_2I01.et": "38A5F3E4578087AB",
    "Prefabs/Structures/Houses/Villa/"
    "Villa_E_2I01/Villa_E_2I01.et": "5CADC96916FF1CC4",
    "Prefabs/Structures/Cultural/Churches/"
    "ChurchSmall_E_01/ChurchSmall_E_01.et": "0FD764569422DBA7",
    "Prefabs/Structures/Commercial/Shops/"
    "ShopModern_E_01/ShopModern_E_01.et": "CFE8511B2B7E8AAA",
    "Prefabs/Structures/Industrial/Houses/"
    "Office_E_01/Office_E_01.et": "51F233A0BA73532A",
    "Prefabs/Structures/Houses/Village/"
    "HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et": "448D2BD96AA205E4",
    "Prefabs/Structures/Agriculture/Barn/"
    "Barn_E_03/Barn_E_03_closed.et": "C363B659675041BA",
    "Prefabs/Structures/Houses/Shed/"
    "Shed_01/Shed_01.et": "F08D8E78433D713A",
    # Large generic stock (#293). Path and GUID read from the game's own
    # resourceDatabase.rdb (1.9.0.42), not harvested. A Workbench probe
    # then created each one, and it came back with the class below and
    # this GUID as its ancestor. These are offered only through
    # BUILDING_LARGE_STOCK, never as a category's default.
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_short.et": "4E0845B85F4535D8",
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_long.et": "8ED47AC94995D71A",
    "Prefabs/Structures/Industrial/Houses/"
    "FactoryHall_E_01/FactoryHall_E_01.et": "B1F1B1BEB21102A7",
}

# Entity class to emit left of the inheritance `:`. Unlike the world prefabs
# — where the class varies per prefab and is not derivable from the path —
# every stock *building* in the harvested corpus instantiates as
# ``SCR_DestructibleBuildingEntity``, across all nine of our paths and all
# 14 source repositories. The table is still explicit per path rather than a
# single constant, because the contract's rule is that the class is read off
# a reference, not assumed; a future non-destructible prefab (a static ruin,
# say, which the corpus shows as ``StaticModelEntity``) would need its own
# entry here rather than a special case in the emitter.
BUILDING_PREFAB_CLASS: dict[str, str] = {
    path: "SCR_DestructibleBuildingEntity" for path in BUILDING_PREFAB_GUIDS
}

# Fail at import time if the three tables ever disagree. KNOWN_BUILDING_PREFABS
# is the catalogue the extractor reads; a path in it with no GUID would emit an
# unresolvable entity, which is the #198 bug class all over again and is
# silent in Workbench. Cheap to check, impossible to forget.
_missing_guids = sorted(
    set(KNOWN_BUILDING_PREFABS.values()) - set(BUILDING_PREFAB_GUIDS)
)
if _missing_guids:  # pragma: no cover - import-time invariant
    raise RuntimeError(
        "config.buildings: these KNOWN_BUILDING_PREFABS paths have no entry "
        f"in BUILDING_PREFAB_GUIDS: {_missing_guids}. Capture the real "
        "resource GUID (right-click -> Copy Resource GUID in the Resource "
        "Browser, or read it off a Workbench-saved .layer) before shipping "
        "the path -- see docs/ENFUSION_CONTRACT.md section 2."
    )
del _missing_guids


# ---------------------------------------------------------------------------
# What a layer's `coords` Y means, per prefab (issue #306)
# ---------------------------------------------------------------------------
# Most stock building prefabs carry ``EntityFlags.RELATIVE_Y``. For those
# the engine reads the layer's Y as a height ABOVE THE TERRAIN, not as an
# altitude: the entity ends up at ``terrain + Y``. Until #306 the layer got
# the terrain altitude for every building, so each one stood one terrain
# height too high (42 m on average on the map it was found on) — invisible
# from above, a village in the sky from the street.
#
# True  = RELATIVE_Y: write the height above ground (0).
# False = absolute:   write the terrain altitude.
#
# Measured, not assumed, and it is NOT uniform: a Workbench plugin (Tools and
# game 1.9.0.42) created one instance of each prefab with
# ``WorldEditorAPI.CreateEntity`` at layer Y 0 and at layer Y 10 on a terrain
# whose surface was at ~12 m there, and read ``IEntity.GetOrigin`` and
# ``GetFlags``. Eleven came back at terrain + 0 and terrain + 10 with the
# flag set; FactoryHall_E_01 came back at 0 and 10 with it clear. Nothing
# was saved. A blanket "Y = 0" would therefore bury the factory hall at sea
# level, and a blanket altitude is the bug.
#
# A new prefab needs its own measurement — there is deliberately no default.
BUILDING_PREFAB_RELATIVE_Y: dict[str, bool] = {
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et": True,
    "Prefabs/Structures/Houses/Town/"
    "House_Town_E_2I01/House_Town_E_2I01.et": True,
    "Prefabs/Structures/Houses/Villa/"
    "Villa_E_2I01/Villa_E_2I01.et": True,
    "Prefabs/Structures/Cultural/Churches/"
    "ChurchSmall_E_01/ChurchSmall_E_01.et": True,
    "Prefabs/Structures/Commercial/Shops/"
    "ShopModern_E_01/ShopModern_E_01.et": True,
    "Prefabs/Structures/Industrial/Houses/"
    "Office_E_01/Office_E_01.et": True,
    "Prefabs/Structures/Houses/Village/"
    "HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et": True,
    "Prefabs/Structures/Agriculture/Barn/"
    "Barn_E_03/Barn_E_03_closed.et": True,
    "Prefabs/Structures/Houses/Shed/"
    "Shed_01/Shed_01.et": True,
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_short.et": True,
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_long.et": True,
    "Prefabs/Structures/Industrial/Houses/"
    "FactoryHall_E_01/FactoryHall_E_01.et": False,
}

if set(BUILDING_PREFAB_RELATIVE_Y) != set(BUILDING_PREFAB_GUIDS):  # pragma: no cover
    raise RuntimeError(
        "config.buildings: every prefab with a GUID needs a measured "
        "BUILDING_PREFAB_RELATIVE_Y entry (issue #306) -- without it the "
        "layer cannot know whether `coords` Y is an altitude or a height "
        "above the terrain: "
        f"{sorted(set(BUILDING_PREFAB_RELATIVE_Y) ^ set(BUILDING_PREFAB_GUIDS))}"
    )


# ---------------------------------------------------------------------------
# Foundation depth, per prefab (issue #309)
# ---------------------------------------------------------------------------
# How far the prefab's own geometry reaches BELOW its origin, in metres: the
# negated Y of ``IEntity.GetBounds`` mins, from the same Workbench probe as
# the footprints (Tools and game 1.9.0.42, nothing saved). The engine stands
# a building's origin on the terrain, so this is all the slope a building can
# take before daylight shows under its downhill wall: the long cowshed has
# 6 m of it, the shed 1.4 m. `services.building_pads` levels the ground under
# a building only when the terrain falls further than this inside its box.
#
# A new prefab needs its own measurement -- there is deliberately no default,
# because "unknown" read as "deep" is a floating house nobody is told about.
BUILDING_PREFAB_FOUNDATION_M: dict[str, float] = {
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et": 4.37,
    "Prefabs/Structures/Houses/Town/"
    "House_Town_E_2I01/House_Town_E_2I01.et": 5.45,
    "Prefabs/Structures/Houses/Villa/"
    "Villa_E_2I01/Villa_E_2I01.et": 4.90,
    "Prefabs/Structures/Cultural/Churches/"
    "ChurchSmall_E_01/ChurchSmall_E_01.et": 1.94,
    "Prefabs/Structures/Commercial/Shops/"
    "ShopModern_E_01/ShopModern_E_01.et": 6.00,
    "Prefabs/Structures/Industrial/Houses/"
    "Office_E_01/Office_E_01.et": 6.00,
    "Prefabs/Structures/Houses/Village/"
    "HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et": 2.62,
    "Prefabs/Structures/Agriculture/Barn/"
    "Barn_E_03/Barn_E_03_closed.et": 2.84,
    "Prefabs/Structures/Houses/Shed/"
    "Shed_01/Shed_01.et": 1.41,
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_short.et": 6.00,
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_long.et": 6.00,
    "Prefabs/Structures/Industrial/Houses/"
    "FactoryHall_E_01/FactoryHall_E_01.et": 3.90,
}

if set(BUILDING_PREFAB_FOUNDATION_M) != set(BUILDING_PREFAB_GUIDS):  # pragma: no cover
    raise RuntimeError(
        "config.buildings: every prefab with a GUID needs a measured "
        "BUILDING_PREFAB_FOUNDATION_M entry (issue #309): "
        f"{sorted(set(BUILDING_PREFAB_FOUNDATION_M) ^ set(BUILDING_PREFAB_GUIDS))}"
    )

# Levelling under buildings (services.building_pads).
#   CLEARANCE: how much of the foundation must stay in the ground. The pad is
#     cut when the terrain inside the box falls below
#     ``origin - foundation + clearance``.
#   GROW: the pad is this much wider than the box on every side. The
#     terrain between four vertices is interpolated from all four, and the
#     farthest of them is up to sqrt(2) cells (2.83 m on the 2 m grid) from a
#     point on the box's edge, so anything less leaves a turned building's
#     corners on sloping ground.
#   RING: outside the pad the ground returns to the natural terrain over at
#     least RING metres, and over RING_PER_M metres per metre of cut or fill
#     when that is more, so a deep pad gets a bank of about 1 in 4 and
#     not a wall.
#   MAX_CHANGE: a pad that would need more cut or fill than this anywhere
#     under the building is not cut. That much fall inside one footprint is
#     a cliff, a quarry face or a carved channel (#304), not a garden, and a
#     terrace there is a worse lie than a gap. Counted and logged.
BUILDING_PAD_CLEARANCE_M = 0.05
BUILDING_PAD_MAX_CHANGE_M = 3.0
BUILDING_PAD_GROW_M = 3.0
BUILDING_PAD_RING_M = 6.0
BUILDING_PAD_RING_PER_M = 4.0


def building_layer_y(path: str, terrain_altitude_m: float) -> float:
    """The Y to write in a building's layer ``coords`` (issue #306).

    0 for a ``RELATIVE_Y`` prefab, which the engine then stands on the
    terrain under the entity's own origin; the terrain altitude for an
    absolute one. Raises ``KeyError`` for an unmeasured path: guessing either
    way puts a building in the sky or under the ground.
    """
    if BUILDING_PREFAB_RELATIVE_Y[path]:
        return 0.0
    return terrain_altitude_m


# ---------------------------------------------------------------------------
# Measured footprints + size classes (issue #214)
# ---------------------------------------------------------------------------
# Until #214 the prefab was chosen from the OSM tag alone, so a 12 m² shed and
# a 642 m² building tagged ``building=yes`` both became House_Village_E_1I01.
#
# Width x depth in metres of each catalogued prefab, as Workbench itself
# reports it: a throw-away plugin (Tools and game 1.9.0.42) opened a
# generated world, created one instance of each prefab with
# ``WorldEditorAPI.CreateEntity`` at yaw 0, and read ``IEntity.GetBounds``
# (the root entity's local AABB, X = width, Z = depth). Nothing was saved.
# The same run read back ``SCR_DestructibleBuildingEntity`` as the class and
# the catalogued GUID as the ancestor for all nine, which re-confirms the
# tables above from the live editor.
#
# These are bounding boxes, not wall outlines: they include eaves, porches
# and steps, so House_Village_E_1I01 measures 9.9 x 12.5 m = 124 m², not the
# ~63 m² of its rooms. The extractor therefore compares them with the OSM
# polygon's *oriented bounding rectangle*, not its area — box against box.
BUILDING_PREFAB_FOOTPRINT_M: dict[str, tuple[float, float]] = {
    "Prefabs/Structures/Houses/Shed/"
    "Shed_01/Shed_01.et": (3.6, 2.7),                           # 9.6 m²
    "Prefabs/Structures/Houses/Village/"
    "HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et": (7.0, 8.2),  # 56.8 m²
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et": (9.9, 12.5),     # 123.6 m²
    "Prefabs/Structures/Agriculture/Barn/"
    "Barn_E_03/Barn_E_03_closed.et": (17.8, 7.3),               # 129.8 m²
    "Prefabs/Structures/Houses/Villa/"
    "Villa_E_2I01/Villa_E_2I01.et": (15.3, 12.7),               # 194.2 m²
    "Prefabs/Structures/Houses/Town/"
    "House_Town_E_2I01/House_Town_E_2I01.et": (12.4, 16.8),     # 207.2 m²
    "Prefabs/Structures/Industrial/Houses/"
    "Office_E_01/Office_E_01.et": (17.0, 15.0),                 # 255.8 m²
    "Prefabs/Structures/Cultural/Churches/"
    "ChurchSmall_E_01/ChurchSmall_E_01.et": (15.5, 22.3),       # 344.0 m²
    "Prefabs/Structures/Commercial/Shops/"
    "ShopModern_E_01/ShopModern_E_01.et": (24.4, 19.8),         # 483.4 m²
    # #293, same probe:
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_short.et": (19.6, 46.7),         # 912.6 m²
    "Prefabs/Structures/Industrial/Houses/"
    "FactoryHall_E_01/FactoryHall_E_01.et": (39.3, 26.2),       # 1028.5 m²
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_long.et": (19.7, 70.6),          # 1390.7 m²
}

# Centre of each prefab's bounding box in its own frame, (x, z) metres from
# the prefab's origin (#302). Origins are not at the box centre:
# CowShed_E_01_long runs from z -45.3 to +25.2, so placing its origin on a
# footprint's centroid left the building 10 m off along its length.
# Same GetBounds data as BUILDING_PREFAB_FOOTPRINT_M: (min + max) / 2 per
# axis. The #214 run (yaw 0) and the #294 run (yaw 30; GetBounds is local)
# agree to 0.01 m on every entry.
BUILDING_PREFAB_CENTRE_M: dict[str, tuple[float, float]] = {
    "Prefabs/Structures/Houses/Shed/"
    "Shed_01/Shed_01.et": (0.08, -0.06),
    "Prefabs/Structures/Houses/Village/"
    "HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et": (0.05, -0.60),
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et": (-0.14, 0.16),
    "Prefabs/Structures/Agriculture/Barn/"
    "Barn_E_03/Barn_E_03_closed.et": (-0.22, 0.00),
    "Prefabs/Structures/Houses/Villa/"
    "Villa_E_2I01/Villa_E_2I01.et": (-0.49, 1.40),
    "Prefabs/Structures/Houses/Town/"
    "House_Town_E_2I01/House_Town_E_2I01.et": (0.04, -0.32),
    "Prefabs/Structures/Industrial/Houses/"
    "Office_E_01/Office_E_01.et": (-0.30, -0.14),
    "Prefabs/Structures/Cultural/Churches/"
    "ChurchSmall_E_01/ChurchSmall_E_01.et": (0.00, -1.64),
    "Prefabs/Structures/Commercial/Shops/"
    "ShopModern_E_01/ShopModern_E_01.et": (0.73, -3.65),
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_short.et": (0.57, 1.91),
    "Prefabs/Structures/Industrial/Houses/"
    "FactoryHall_E_01/FactoryHall_E_01.et": (-0.35, 5.25),
    "Prefabs/Structures/Agriculture/CowShed/"
    "CowShed_E_01/CowShed_E_01_long.et": (0.54, -10.04),
}

if set(BUILDING_PREFAB_CENTRE_M) != set(BUILDING_PREFAB_FOOTPRINT_M):  # pragma: no cover
    raise RuntimeError(
        "config.buildings: every measured prefab needs its box centre too "
        "(issue #302): "
        f"{sorted(set(BUILDING_PREFAB_CENTRE_M) ^ set(BUILDING_PREFAB_FOOTPRINT_M))}"
    )

# Categories that have more than one plausible prefab, smallest first. A
# building in one of these gets the member whose measured footprint is
# closest to its own; every other category keeps its single catalogued
# prefab whatever the size, so an explicit tag is never overridden:
# ``building=shed`` stays a shed and ``building=church`` a church.
#
# Closeness is a log ratio, because sizes are multiplicative: with plain
# differences a 60 m² cottage would be nearer the 9.6 m² shed (50 away) than
# the 124 m² house (64 away). The cut between two neighbours is the geometric
# mean of their areas, so for Building_Generic the bands fall at ~34 m²
# (shed | village house) and ~160 m² (village house | town house).
#
# Deliberate omissions:
#   - Only ``building=yes`` can become a shed. A building tagged ``house`` or
#     ``residential`` under 34 m² is far more often a small cottage (a
#     Swedish ``stuga`` is 25-30 m²) than a shed.
#   - HouseAddon_Garage_E_01 (57 m²) is not in the generic ladder: a 40-80 m²
#     ``building=yes`` is as often a cottage as a garage, and the village
#     house is the established default there.
#   - The church, shop and office are not offered to a generic building
#     whatever its size: each is wrong for an unknown use. Large generic
#     buildings get BUILDING_LARGE_STOCK instead (#293, below).
_SHED = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
_VILLAGE_HOUSE = (
    "Prefabs/Structures/Houses/Village/"
    "House_Village_E_1I01/House_Village_E_1I01.et"
)
_TOWN_HOUSE = (
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et"
)
BUILDING_SIZE_CLASSES: dict[str, tuple[str, ...]] = {
    "Building_Generic": (_SHED, _VILLAGE_HOUSE, _TOWN_HOUSE),
    "Building_House": (_VILLAGE_HOUSE, _TOWN_HOUSE),
    "Building_Residential": (_VILLAGE_HOUSE, _TOWN_HOUSE),
}

# Large stock (#293): the top rung of a ladder. Big ``building=yes`` come in
# two shapes, and area alone cannot tell them apart: on the two reference
# maps the boxes over 414 m² are either long and narrow (15-20 m wide, 2-7x
# as long: barns, cowsheds, sheds) or compact (ratio 1.0-1.7: halls,
# warehouses), and the short cowshed (913 m²) and the factory hall
# (1029 m²) are almost the same area. So the rung is a group:
#   1. Area decides the rung as before. The group counts as its smallest
#      member, so the cut above the town house is
#      sqrt(207.2 * 912.6) = 435 m², and every band below it is unchanged.
#   2. Within the group, the member whose two box sides are closest wins:
#      |log(long / long')| + |log(short / short')|.
# Chosen from the 34 candidates the #214 probe measured, keeping only
# enclosed buildings with interiors (cowsheds: 76 and 104 child entities;
# the hall: 73). Left out: ShedMetal_E_04 and Hayloft_E_01_wood. The rdb
# has _cover/_covered variants of the metal shed, which suggests the base
# is an open frame, and a hayloft is a roof on posts. A footprint drawn as
# a closed building should not become an open one.
_COWSHED_SHORT = (
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_short.et"
)
_COWSHED_LONG = (
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et"
)
_FACTORY_HALL = (
    "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et"
)
BUILDING_LARGE_STOCK: dict[str, tuple[str, ...]] = {
    "Building_Generic": (_COWSHED_SHORT, _FACTORY_HALL, _COWSHED_LONG),
}
del _SHED, _VILLAGE_HOUSE, _TOWN_HOUSE
del _COWSHED_SHORT, _COWSHED_LONG, _FACTORY_HALL


def _check_size_classes() -> None:
    """Import-time invariant: a size class may only offer a prefab that is
    measured, has a verified GUID, and includes its category's own default
    (so the tag's prefab is always still reachable)."""
    for category, group in BUILDING_LARGE_STOCK.items():
        if category not in BUILDING_SIZE_CLASSES:  # pragma: no cover
            raise RuntimeError(
                f"config.buildings: large stock for {category}, which has "
                "no size class to top"
            )
        for path in group:
            if path not in BUILDING_PREFAB_GUIDS:  # pragma: no cover
                raise RuntimeError(
                    f"config.buildings: large stock {path} has no verified GUID"
                )
            if path not in BUILDING_PREFAB_FOOTPRINT_M:  # pragma: no cover
                raise RuntimeError(
                    f"config.buildings: large stock {path} was never measured"
                )
    for category, ladder in BUILDING_SIZE_CLASSES.items():
        default = KNOWN_BUILDING_PREFABS.get(category)
        if default not in ladder:  # pragma: no cover - import-time invariant
            raise RuntimeError(
                f"config.buildings: size class {category} does not contain "
                f"its catalogued default {default!r}"
            )
        for path in ladder:
            if path not in BUILDING_PREFAB_GUIDS:  # pragma: no cover
                raise RuntimeError(
                    f"config.buildings: size class {category} offers {path}, "
                    "which has no verified GUID (issue #198)"
                )
            if path not in BUILDING_PREFAB_FOOTPRINT_M:  # pragma: no cover
                raise RuntimeError(
                    f"config.buildings: size class {category} offers {path}, "
                    "whose footprint was never measured (issue #214)"
                )


_check_size_classes()


def prefab_footprint_m2(path: str) -> float | None:
    """Measured bounding-box area of a catalogued prefab, or ``None``."""
    size = BUILDING_PREFAB_FOOTPRINT_M.get(path)
    if not size:
        return None
    return size[0] * size[1]


def _box_sides(path: str) -> tuple[float, float]:
    """(long side, short side) of a measured prefab."""
    w, d = BUILDING_PREFAB_FOOTPRINT_M[path]
    return max(w, d), min(w, d)


def _pick_large(group: tuple[str, ...], size: float,
                sides: tuple[float, float] | None) -> str:
    """The member of a large-stock group closest in shape (#293); by area
    when the footprint's sides are unknown."""
    try:
        long_side, short_side = (float(v) for v in sides)  # type: ignore[union-attr]
        usable = (math.isfinite(long_side) and math.isfinite(short_side)
                  and short_side > 0 and long_side >= short_side)
    except (TypeError, ValueError):
        usable = False
    if not usable:
        return min(group, key=lambda p: abs(math.log(size / prefab_footprint_m2(p))))

    def distance(path: str) -> float:
        p_long, p_short = _box_sides(path)
        return (abs(math.log(long_side / p_long))
                + abs(math.log(short_side / p_short)))

    return min(group, key=distance)


def select_building_prefab(
    category: str | None,
    footprint_m2: float | None,
    footprint_sides: tuple[float, float] | None = None,
) -> str | None:
    """Prefab path for a building, by its category **and** its size.

    ``footprint_m2`` is the area of the OSM polygon's oriented bounding
    rectangle, the same kind of measure as ``BUILDING_PREFAB_FOOTPRINT_M``;
    ``footprint_sides`` is that rectangle's (long, short) sides in metres.
    Categories with a size class get the member closest to it (log ratio);
    above the class, a category with ``BUILDING_LARGE_STOCK`` gets the large
    prefab closest in shape. All other categories, and any building whose
    size is unknown (0, negative, NaN), get the category's catalogued prefab
    exactly as ``validate_building_prefab`` returns it.
    """
    default = validate_building_prefab(category)
    if default is None:
        return None
    ladder = BUILDING_SIZE_CLASSES.get(category or "")
    if not ladder:
        return default
    try:
        size = float(footprint_m2)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(size) or size <= 0:
        return default
    group = BUILDING_LARGE_STOCK.get(category or "", ())
    rungs: list[tuple[float, str | None]] = [
        (prefab_footprint_m2(path), path) for path in ladder
    ]
    if group:
        rungs.append((min(prefab_footprint_m2(p) for p in group), None))
    area, path = min(rungs, key=lambda rung: abs(math.log(size / rung[0])))
    if path is None:
        return _pick_large(group, size, footprint_sides)
    return path


# ---------------------------------------------------------------------------
# Yaw (issue #294)
# ---------------------------------------------------------------------------
# The layer writes ``angles 0 <yaw> 0``. What that yaw does was measured, not
# assumed: a Workbench plugin (Tools and game 1.9.0.42) created each prefab
# with angles "0 30 0", read the stored ``angles`` property back as
# "0 30 0" (the property the layer writes), and read the world transform:
#
#   local +Z -> (0.500, 0, 0.866)    i.e. 30 degrees east of north
#   local +X -> (0.866, 0, -0.500)   i.e. turned from east towards south
#
# with terrain x = east and z = north. So the yaw is a compass bearing
# (clockwise from north) of the prefab's local +Z, and its local +X points
# at bearing yaw + 90. A prefab is laid along a footprint whose long side
# has bearing B with yaw = B when it is long along Z, and yaw = B - 90 when
# it is long along X. Until #294 the extractor wrote the maths angle of the
# longest edge (anticlockwise from east, taken in raw degrees), which put
# every Z-long house across its footprint except at 45 degrees and
# mirrored every X-long one.
#
# Which axis is long comes from BUILDING_PREFAB_FOOTPRINT_M, the same
# measurement (width = X, depth = Z), so it cannot disagree with the size.


def prefab_long_axis(path: str | None) -> str:
    """``"X"`` or ``"Z"``: the prefab's local axis along its longer side.

    An unmeasured path, or a square one, is taken as ``"Z"`` (yaw = bearing).
    """
    size = BUILDING_PREFAB_FOOTPRINT_M.get(path or "")
    if size and size[0] > size[1]:
        return "X"
    return "Z"


def building_yaw_deg(path: str | None, bearing_deg: float) -> float:
    """Yaw in [0, 180) that lays ``path``'s long axis along ``bearing_deg``.

    A building has no measured front, so the yaw is folded into half a turn:
    the long side is parallel either way.
    """
    offset = 90.0 if prefab_long_axis(path) == "X" else 0.0
    return round((float(bearing_deg) - offset) % 180.0, 2) % 180.0


def written_yaw_deg(rotation_deg: float | None) -> float:
    """The yaw a building actually gets in the layer.

    The emitter writes ``angles 0 <yaw> 0`` to two decimals and leaves the
    line out for a building that is within 0.05 degrees of north-aligned
    (the convention in shipped layers), which the engine reads as yaw 0.
    Everything that has to agree with the placed building (the box-centre
    shift of #302, the levelled pad of #309) uses this, not the raw value.
    """
    yaw = float(rotation_deg or 0.0)
    if abs(yaw) <= 0.05:
        return 0.0
    return round(yaw, 2)


def local_to_world(x: float, z: float, yaw_deg: float) -> tuple[float, float]:
    """A vector in a prefab's own (x, z) frame, as (east, north) metres once
    the prefab is placed with ``angles 0 <yaw_deg> 0``.

    The rotation is the one measured in Workbench (see the yaw block above):
    local +X goes to (cos t, -sin t) and local +Z to (sin t, cos t).
    """
    t = math.radians(float(yaw_deg))
    c, s = math.cos(t), math.sin(t)
    return x * c + z * s, -x * s + z * c


def world_to_local(east: float, north: float, yaw_deg: float) -> tuple[float, float]:
    """Inverse of ``local_to_world``: an (east, north) vector in the placed
    prefab's own (x, z) frame."""
    t = math.radians(float(yaw_deg))
    c, s = math.cos(t), math.sin(t)
    return east * c - north * s, east * s + north * c


def prefab_placement_offset(path: str | None, yaw_deg: float) -> tuple[float, float]:
    """(east, north) metres to *subtract* from a footprint centroid so that
    ``path``'s bounding-box centre, not its origin, lands on it (#302).
    (0, 0) for an unmeasured path."""
    centre = BUILDING_PREFAB_CENTRE_M.get(path or "")
    if not centre:
        return 0.0, 0.0
    return local_to_world(centre[0], centre[1], yaw_deg)


def building_prefab_reference(path: str | None) -> tuple[str, str] | None:
    """Return ``(entity_class, guid)`` for a catalogued building prefab path.

    ``None`` when the path has no verified GUID, which the buildings-layer
    emitter treats as "skip this building and log it" — never as "emit it
    with the addon GUID", the #198 defect.
    """
    if not path:
        return None
    guid = BUILDING_PREFAB_GUIDS.get(path)
    if not guid:
        return None
    return BUILDING_PREFAB_CLASS.get(path, "SCR_DestructibleBuildingEntity"), guid


def validate_building_prefab(category: str | None) -> str | None:
    """
    Look up the verified Enfusion prefab path for a building category.

    Returns the full ``Prefabs/Structures/.../<Whatever>.et`` string if the
    category has a mapping in ``KNOWN_BUILDING_PREFABS``, otherwise returns
    ``None``.

    The buildings-layer emitter uses ``None`` as a signal to fall back to
    footprint-outline mode (a visible closed spline the user can wire
    manually) rather than fabricating a prefab path.
    """
    if not category:
        return None
    return KNOWN_BUILDING_PREFABS.get(category)
