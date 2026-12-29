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
import zlib
from collections.abc import Sequence
from functools import lru_cache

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
    # Apartments: the base game's blocks of flats (ApartmentBuilding_USSR_5I01,
    # ApartmentPrefab_USSR_5I01) are not measured yet (#885), so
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


# The building's use (OSM ``building=*``, refined by the amenity on its
# outline in services.osm_service) -> prefab category. THE table for it: a
# new source of a building's use (Lantmäteriet's purpose codes, say) maps
# onto these values or adds rows here, never a second table. A type that is
# not here is Building_Generic.
BUILDING_TYPE_CATEGORY: dict[str, str] = {
    "residential": "Building_Residential",
    "house": "Building_House",
    "apartments": "Building_Apartments",
    "detached": "Building_House",
    "church": "Building_Church",
    "chapel": "Building_Church",
    "commercial": "Building_Commercial",
    "industrial": "Building_Industrial",
    "warehouse": "Building_Industrial",
    "garage": "Building_Garage",
    "garages": "Building_Garage",
    "barn": "Building_Barn",
    # building=farm is the farmhouse, a dwelling; the farm's barns are
    # building=barn or farm_auxiliary (#388; its row: #880).
    "farm": "Building_Farmhouse",
    "shed": "Building_Shed",
    # Public buildings (#388), the owner's choice 2026-12-12: schools
    # get the base game's school, a hospital the municipal office (the
    # game has no civilian hospital), the fire station its own.
    "school": "Building_School",
    "kindergarten": "Building_School",
    "college": "Building_School",
    "university": "Building_School",
    "hospital": "Building_Civic",
    "civic": "Building_Civic",
    "public": "Building_Civic",
    "government": "Building_Civic",
    "townhall": "Building_Civic",
    "fire_station": "Building_FireStation",
    "office": "Building_Commercial",
    "retail": "Building_Commercial",
    "yes": "Building_Generic",}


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
# A pad never rewrites a built road (#712: every way built as a road; any
# way but a street its centre line and one vertex either side). A street
# (config.roads.ROAD_STREET_CLASSES): its centre line plus this many
# heightmap vertices to each side, 6 m of carriageway at 2 m per vertex.
# Narrower than the corridor the road step smooths, on
# purpose: that corridor is 10 m wide for every way down to a footpath and
# covered 30 % of a town, so that most houses stood partly "on a road".
BUILDING_PAD_STREET_HALF_WIDTH_PX = 1
# #712 (v2.0.0, coordinator 2026-12-20): in the heightmap step every built
# road is kept over its built width (a way with none: this) and this margin
# more each side, so a road's edge never meets a pad's wall. A pad whose
# own ground would change more than a 1-in-BUILDING_PAD_RING_PER_M bank from
# a kept road allows (plus BUILDING_PAD_ROAD_STEP_M) is withdrawn.
BUILDING_PAD_ROAD_MARGIN_M = 0.5
BUILDING_PAD_ROAD_DEFAULT_WIDTH_M = 3.0
BUILDING_PAD_ROAD_STEP_M = 0.25

# Overlapping prefabs (issue #310, services.building_overlap). A building is
# skipped when its placed box would share more than this part of the smaller
# of two boxes with a building already kept; tagged or named buildings are
# kept first, then the larger OSM footprint. The user chose 2 % on 2026-12-08
# (no visible overlap) over 10 % and 25 %, which keep more buildings but
# leave 13 % and 37 % of a French town's boxes overlapping a neighbour.
BUILDING_OVERLAP_MAX_SHARE = 0.02

# Buildings in water (#622, services.building_water). A building is skipped
# when more than this part of its placed box is on ground below the water as
# the water layer writes it: inside a lake's ring, a river area's ring or the
# ribbon of a stream, river or canal, where the ground is lower than that
# water. The owner chose 5 % on 2026-12-19, real boathouses included: no
# catalogue building stands in water. A building inside an outline on dry
# ground stays.
BUILDING_WATER_MAX_SHARE = 0.05

# #726: a building gives way to a road built on the ground when its placed
# prefab box covers more of the road's centre line than its mapped footprint
# does, by more than this. A prefab can be far larger than its footprint (the
# barn Hayloft_E_01, 24.9 x 18.7 m, on a 26.5 x 10.5 m outbuilding) and then
# stands on the road beside it; on SE_59N_15E such boxes cover 4-39 m of a
# road. Below this a box's corner only clips a centre line, which the pads'
# withdrawal from the road (#720) already settles.
BUILDING_ROAD_GIVE_WAY_M = 3.0
# Which buildings give way (owner/coordinator, 2026-12-21): farm, outbuilding
# and industrial categories only, the ones the large stock (barn, cowshed,
# factory hall) or a garage stands in for. A town's houses, apartments, shops
# and civic buildings stand at the street's edge, and their prefabs, a little
# larger than a narrow old-town footprint, reach over it: dropping them
# emptied a third of Gamla stan (66 of 246), worse than a road edge on a bank.
BUILDING_ROAD_GIVE_WAY_CATEGORIES: frozenset[str] = frozenset({
    "Building_Outbuilding", "Building_Barn", "Building_Shed",
    "Building_Garage", "Building_Industrial",
    # #766: the same small buildings under an object pack's own categories.
    "Building_Carport", "Building_Hut", "Building_Toilet", "Building_Boathouse",
})
# A lake's level also counts just outside its ring (owner, 2026-12-19): for a
# building whose box is within this distance of a lake's ring, ground under
# the box below that lake's level is wet, inside the ring or not. On
# SE_59N_15E a garage stood on the slope below a pond's outlet, 53 % of its
# box under the pond's level and 1 % inside its ring, with its steps in the
# water. Not for a building at a mapped dam (``DAM_POWER_BUILDING_CLEAR_M``),
# which stands below its lake by right.
BUILDING_LAKE_REACH_M = 3.0
# A large building on a stream is kept and the stream is left dry under it
# (owner, 2026-12-19): a mapped footprint of this size or more. 100 m², the
# size up to which a building at a dam is a hut (#605): below it a building
# is a shed, a garage or a boathouse and goes; from it up it is a house, a
# barn or a hall that the map should not lose to a stream line drawn through
# it (SE_59N_15E: a 792 m² sports hall).
BUILDING_STREAM_GAP_MIN_AREA_M2 = 100.0


def building_layer_y(path: str, terrain_altitude_m: float) -> float:
    """The Y to write in a building's layer ``coords`` (issue #306).

    0 for a ``RELATIVE_Y`` prefab, which the engine then stands on the
    terrain under the entity's own origin; the terrain altitude for an
    absolute one. Both plus ``building_floor_lift_m`` (#540): a prefab whose
    floor lies at or under its origin is set a little higher. Raises ``KeyError`` for an unmeasured path: guessing either
    way puts a building in the sky or under the ground.

    Less ``building_sink_m`` (#541): a prefab whose door has no steps is
    set into the ground until its sill is a step up (the villa, -1.25 m).
    """
    offset = building_floor_lift_m(path) - building_sink_m(path)
    if BUILDING_PREFAB_RELATIVE_Y[path]:
        return round(offset, 2)
    return terrain_altitude_m + offset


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


# ---------------------------------------------------------------------------
# Farmhouses and public buildings (issue #388)
# ---------------------------------------------------------------------------
# Until #388 ``building=farm`` became the barn and a school or a hospital the
# modern shop. ``building=farm`` is the farmhouse, a dwelling (OSM wiki); the
# farm's barns are ``barn`` / ``farm_auxiliary``. The owner chose on
# 2026-12-12: the farmhouse in the base game, the house ladder of the object
# pack where one is used; schools (kindergarten, college and university too)
# the base game's school; a hospital the municipal office, since the game has
# no civilian hospital (HospitalMilitary_USSR_01 is a Soviet military one);
# civic, public, government and town hall buildings the municipal office;
# fire stations the fire station.
#
# Provenance, Tools and game 1.9.0.42: path and GUID from the game's own
# resourceDatabase.rdb; class, RELATIVE_Y, box, box centre and foundation
# from the object-pack probe (workbench/sfp/probe.py, nothing saved), run
# with House_Village_E_1I01 as a control, which came back with exactly its
# catalogued row. The raw rows are tests/fixtures/buildings_388_measured.jsonl
# and test_building_types_388.py holds every number below to them. Each
# model's colour variants measured identical and are picked per building like
# the pack's villas.
_FARMHOUSE = "Prefabs/Structures/Houses/Farm/FarmHouse_E_1L01/FarmHouse_E_1L01{}.et"
_MUNICIPAL = (
    "Prefabs/Structures/Services/Government/MunicipalOffice_E_01/MunicipalOffice_E_01{}.et"
)
_FIRE_STATION = "Prefabs/Structures/Services/Fire/FireStation_E_01/FireStation_E_01{}.et"

_PUBLIC_GUIDS: dict[str, str] = {
    _FARMHOUSE.format(""): "CD370ECB385DE67A",
    _FARMHOUSE.format("_Green"): "87D032F62D9FF82F",
    _FARMHOUSE.format("_Wood"): "18B2439FBF6CADFD",
    _MUNICIPAL.format(""): "363A616E6C64BB7F",
    _MUNICIPAL.format("_beige"): "1A774A9DF37FE9CA",
    _MUNICIPAL.format("_school"): "B514DD5B90A27E78",
    _MUNICIPAL.format("_school_v2"): "D217E566992B77F4",
    _FIRE_STATION.format(""): "E8C14F26268A4D6D",
    _FIRE_STATION.format("_white"): "D4A317DFF3B40BFA",
}
# model -> (width X, depth Z), (box centre x, z), foundation; all metres.
_PUBLIC_GEOMETRY: dict[str, tuple[tuple[float, float], tuple[float, float], float]] = {
    _FARMHOUSE: ((16.2, 21.2), (-2.22, 1.07), 4.50),
    _MUNICIPAL: ((24.1, 17.8), (0.36, 0.56), 5.80),
    _FIRE_STATION: ((15.9, 15.7), (-0.18, -0.11), 4.45),
}

for _path, _guid in _PUBLIC_GUIDS.items():
    _model = next(m for m in _PUBLIC_GEOMETRY if _path.startswith(m.split("{}")[0]))
    _size, _centre, _foundation = _PUBLIC_GEOMETRY[_model]
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = "SCR_DestructibleBuildingEntity"  # measured, all nine
    BUILDING_PREFAB_RELATIVE_Y[_path] = True                         # measured, all nine
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
del _path, _guid, _model, _size, _centre, _foundation

KNOWN_BUILDING_PREFABS["Building_Farmhouse"] = _FARMHOUSE.format("")
KNOWN_BUILDING_PREFABS["Building_School"] = _MUNICIPAL.format("_school")
KNOWN_BUILDING_PREFABS["Building_Civic"] = _MUNICIPAL.format("")
KNOWN_BUILDING_PREFABS["Building_FireStation"] = _FIRE_STATION.format("")

# A public building far smaller than its prefab is not that building: OSM
# tags toilets, kiosks and sheds ``public``, ``school`` or ``hospital`` too
# (20-100 m² boxes on the Uppsala and Boulogne reference data, where the
# municipal office's box is 430 m²). Under this share of its category
# prefab's box it gets the generic size ladder instead, as ``building=yes``
# would: the owner's choice 2026-12-12. The same day the owner extended it to
# the church and the shop (``commercial`` / ``retail`` / ``office``): a 40 m²
# chapel or kiosk is not ChurchSmall_E_01 (344 m²) or ShopModern_E_01
# (483 m²). The farmhouse is not in it: its pack ladder already sizes it, and
# a small farmhouse is still a dwelling.
BUILDING_SMALL_PUBLIC_CATEGORIES = frozenset({
    "Building_School", "Building_Civic", "Building_FireStation",
    "Building_Church", "Building_Commercial",
})
BUILDING_SMALL_PUBLIC_SHARE = 0.5


def small_public_fallback(category: str, footprint_bbox_m2: float) -> str:
    """``category``, or ``Building_Generic`` for a public building whose box
    is under BUILDING_SMALL_PUBLIC_SHARE of its prefab's (#388). An unknown
    size (0) keeps the category."""
    if category not in BUILDING_SMALL_PUBLIC_CATEGORIES or not footprint_bbox_m2:
        return category
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[KNOWN_BUILDING_PREFABS[category]]
    if footprint_bbox_m2 < BUILDING_SMALL_PUBLIC_SHARE * width * depth:
        return "Building_Generic"
    return category


# ---------------------------------------------------------------------------
# Outbuildings (issue #397)
# ---------------------------------------------------------------------------
# Lantmäteriet's register says which Swedish buildings are outbuildings
# (Komplementbyggnad: 76 622 of Uppsala's 129 568, median 30 m², p90 119 m²),
# farm buildings (Ekonomibyggnad, median 243 m²) and other small structures
# (Övrig byggnad, median 19 m²). On the generic ladder a 60 m² outbuilding is
# a cottage; the owner chose 2026-12-12 that an outbuilding never becomes a
# house: shed | garage | barn, then the large stock, by size. All rows below
# were already measured (#214); nothing new is catalogued.
#   cuts: sqrt(9.6 * 57.4) = 23 m² | sqrt(57.4 * 129.8) = 86 m² |
#         sqrt(129.8 * 912.6) = 344 m² up to the large stock.
_GARAGE = KNOWN_BUILDING_PREFABS["Building_Garage"]
_BARN = KNOWN_BUILDING_PREFABS["Building_Barn"]
KNOWN_BUILDING_PREFABS["Building_Outbuilding"] = _GARAGE
# Lantmäteriet's Komplementbyggnad, Ekonomibyggnad and Övrig byggnad map to
# this value (config.lm_buildings); OSM itself has building=outbuilding too.
BUILDING_TYPE_CATEGORY["outbuilding"] = "Building_Outbuilding"

# Lantmäteriet's Verksamhet (business) and Industri buildings have one prefab
# each, the shop (483 m² box) and the office (255 m²), but range from sheds to
# warehouses: in Uppsala ~40 % are under half the prefab's box and ~25 % over
# 1 000 m². The owner chose 2026-12-12: under half the box the generic ladder,
# over twice the box the large stock (hall or cowshed by shape, via the
# generic ladder's top rung), the shop or office between. Swedish (LM)
# buildings only: an OSM-tagged shop elsewhere keeps the old rule.
LM_SIZE_FALLBACK_CATEGORIES = frozenset({"Building_Commercial", "Building_Industrial"})
LM_SIZE_FALLBACK_SMALL_SHARE = 0.5
LM_SIZE_FALLBACK_LARGE_SHARE = 2.0
# The category a large one takes instead of Building_Generic (#564, below).
LM_SIZE_FALLBACK_LARGE_CATEGORY: dict[str, str] = {}


def lm_size_fallback(category: str, footprint_bbox_m2: float,
                     pack: str | Sequence[str] | None = None) -> str:
    """``category``, or ``Building_Generic`` for an LM business/industrial
    building under half or over twice its prefab's box (#397). Generic's
    ladder then picks a small building, or the large stock for a big one.
    An unknown size (0) keeps the category. A large one keeps it too when
    ``pack`` has large buildings of that category's own (#766)."""
    if category not in LM_SIZE_FALLBACK_CATEGORIES or not footprint_bbox_m2:
        return category
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[KNOWN_BUILDING_PREFABS[category]]
    box = width * depth
    if footprint_bbox_m2 < LM_SIZE_FALLBACK_SMALL_SHARE * box:
        return "Building_Generic"
    if footprint_bbox_m2 > LM_SIZE_FALLBACK_LARGE_SHARE * box:
        if category in building_catalogue(pack)[2]:
            return category
        return LM_SIZE_FALLBACK_LARGE_CATEGORY.get(category, "Building_Generic")
    return category
BUILDING_SIZE_CLASSES["Building_Outbuilding"] = (_SHED, _GARAGE, _BARN)
BUILDING_LARGE_STOCK["Building_Outbuilding"] = BUILDING_LARGE_STOCK["Building_Generic"]


# ---------------------------------------------------------------------------
# Halls (issue #413)
# ---------------------------------------------------------------------------
# A sports hall, an ice rink or a swimming bath was ``building=yes`` and the
# generic large stock made it a CowShed_long, a cow barn in the middle of
# Knivsta. They now have their own category, fed by OSM (building=sports_hall,
# leisure=sports_hall / sports_centre / ice_rink / swimming_pool / water_park)
# and by Lantmäteriet's Sporthall, Ishall, Multiarena, Ridhus and Badhus
# (config.lm_buildings). Its large stock holds closed halls only: never a
# cowshed or the pack's red barn. A hall under half its prefab's box is a
# clubhouse or a changing room and takes the generic ladder, like the other
# public buildings (#388).
#
# Provenance: GUIDs from the game's resourceDatabase.rdb; class, RELATIVE_Y,
# box, box centre and foundation from the Workbench prefab probe of
# 2026-12-13 (Tools and game 1.9), control House_Village_E_1I01 reproduced
# exactly; raw rows in tests/fixtures/buildings_413_measured.jsonl.
# Warehouse_01 is the big hall vanilla itself uses (14 on Everon, census
# 2026-12-13); the gym is the base game's sports hall. Both box at ~792 m²
# but one is long along X and the other along Z, so a hall is chosen by
# shape among the whole stock, not by area (BUILDING_SHAPE_STOCK).
_GYM = "Prefabs/Structures/Recreation/Gym_02/Gym_E_02.et"
_WAREHOUSE = "Prefabs/Structures/Industrial/Houses/Warehouse_01/Warehouse_01.et"
# path -> GUID, (width X, depth Z), (box centre x, z), foundation; metres.
_HALL_ROWS: dict[str, tuple[str, tuple[float, float], tuple[float, float], float]] = {
    _GYM: ("9CB78575EDE724C9", (20.2, 39.2), (-2.03, 0.45), 5.80),
    _WAREHOUSE: ("12310677867A85D4", (41.3, 19.2), (0.17, 1.34), 3.95),
}
for _path, (_guid, _size, _centre, _foundation) in _HALL_ROWS.items():
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = "SCR_DestructibleBuildingEntity"  # measured
    BUILDING_PREFAB_RELATIVE_Y[_path] = True                         # measured
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
del _path, _guid, _size, _centre, _foundation


# ---------------------------------------------------------------------------
# Airfields (issue #424)
# ---------------------------------------------------------------------------
# Hangars, terminals and control towers were barns and houses. The owner's
# choices 2026-12-13: a hangar is the base game's Hangar_01, a big one a row
# of them; the terminal is ControlTower_01 (the base game has no terminal),
# and without a tower mapped of its own the largest terminal of each
# aerodrome stands as the tower (services.aeroways.mark_airfield_buildings);
# a mapped control tower is ControlTower_01 too.
#
# Provenance: GUIDs from the game's resourceDatabase.rdb; class, RELATIVE_Y,
# box, box centre and foundation from the Workbench prefab probe of
# 2026-12-13, control House_Village_E_1I01 reproduced (raw rows:
# tests/fixtures/airfield_buildings_424_measured.jsonl). Hangar_01's box is
# also the one a census of Everon and Arland read off the placed hangars.
_HANGAR = "Prefabs/Structures/Airport/Hangar_01/Hangar_01.et"
_CONTROL_TOWER = "Prefabs/Structures/Airport/ControlTower_01/ControlTower_01.et"
_AIRFIELD_ROWS: dict[str, tuple[str, tuple[float, float], tuple[float, float], float]] = {
    _HANGAR: ("CEB1F71D46592F3C", (44.4, 38.3), (0.01, 3.75), 3.35),
    _CONTROL_TOWER: ("9CEC8BB63429FF28", (18.8, 17.0), (0.88, 2.60), 4.87),
}
for _path, (_guid, _size, _centre, _foundation) in _AIRFIELD_ROWS.items():
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = "SCR_DestructibleBuildingEntity"  # measured
    BUILDING_PREFAB_RELATIVE_Y[_path] = True                         # measured
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
del _path, _guid, _size, _centre, _foundation

KNOWN_BUILDING_PREFABS["Building_Hall"] = _GYM
# Not a size ladder: all three box at 790-1030 m², so a hall is the stock
# member closest in shape (long and short side), the factory hall included.
BUILDING_HALL_STOCK: tuple[str, ...] = (_GYM, _WAREHOUSE, _FACTORY_HALL)
# Category -> stock picked by shape alone (an unknown size keeps the default).
BUILDING_SHAPE_STOCK: dict[str, tuple[str, ...]] = {"Building_Hall": BUILDING_HALL_STOCK}
BUILDING_SMALL_PUBLIC_CATEGORIES = BUILDING_SMALL_PUBLIC_CATEGORIES | {"Building_Hall"}
BUILDING_TYPE_CATEGORY["sports_hall"] = "Building_Hall"
BUILDING_TYPE_CATEGORY["sports_centre"] = "Building_Hall"


KNOWN_BUILDING_PREFABS["Building_Hangar"] = _HANGAR
KNOWN_BUILDING_PREFABS["Building_Terminal"] = _CONTROL_TOWER
KNOWN_BUILDING_PREFABS["Building_ControlTower"] = _CONTROL_TOWER
BUILDING_TYPE_CATEGORY["hangar"] = "Building_Hangar"
BUILDING_TYPE_CATEGORY["terminal"] = "Building_Terminal"
BUILDING_TYPE_CATEGORY["control_tower"] = "Building_ControlTower"
# A hangar under half Hangar_01's box is a small private one: the generic
# ladder (a garage, a barn) suits it better than a 44 m hall.
BUILDING_SMALL_PUBLIC_CATEGORIES = BUILDING_SMALL_PUBLIC_CATEGORIES | {"Building_Hangar"}


def hangar_row(box_long: float, box_short: float) -> tuple[int, bool]:
    """``(n, x_along)``: how many Hangar_01 side by side fill a hangar box
    ``box_long`` x ``box_short`` metres, and whether each lies with its own
    X (44.4 m) along the row (else its Z, 38.3 m). The owner's choice
    2026-12-13: a big hangar is a row of them. Of the two ways to lay them,
    the one whose single hangar is closest in shape to the box's share."""
    best = min(hangar_row_fits(box_long, box_short))
    return best[1], best[2]


def hangar_row_fits(box_long: float, box_short: float) -> list[tuple[float, int, bool]]:
    """``(error, n, x_along)`` for both ways of laying Hangar_01 in a hangar
    box (hangar_row takes the smaller error): the error is how far, in log
    units, one hangar's share of the box is from the hangar's own size."""
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[_HANGAR]
    out = []
    for along, across, x_along in ((width, depth, True), (depth, width, False)):
        n = max(1, round(float(box_long) / along))
        error = (abs(math.log(float(box_long) / n / along))
                 + abs(math.log(max(float(box_short), 1e-6) / across)))
        out.append((error, n, x_along))
    return out


# #452: Hangar_01's doors are on its local +Z side: placed with yaw t, they
# open towards compass bearing t (local_to_world puts +Z at (sin t, cos t)).
# Measured: the base game's Eden hangar (4931, 11762) stands with its +Z to
# the west, towards runway 18/36 160 m away; see docs in the #452 PR.
HANGAR_DOOR_BEARING_OFFSET_DEG = 0.0


# #452: a single hangar whose box fits Hangar_01 about as well either way
# round (hangar_row_fits errors within this, log units: ~5 % in size) may
# also take the quarter turn that opens its doors towards the pavement. A box
# smaller than the hangar on both sides is always such a tie: both errors are
# log(44.4 * 38.3 / (long * short)), so which way round it came out before
# was float noise. On the owner's ESOK map that is 7 of the 9 hangars.
HANGAR_FIT_TIE = 0.05


def hangar_door_yaw(yaw_deg: float, door_bearing_deg: float | None,
                    quarter_turns: bool = False) -> float:
    """Of ``yaw_deg`` and its half turn (or, with ``quarter_turns``, all four
    quarter turns), the one that opens a hangar's doors
    (HANGAR_DOOR_BEARING_OFFSET_DEG) closest to ``door_bearing_deg`` (#452).
    A half turn keeps the footprint. ``yaw_deg`` when no bearing."""
    if door_bearing_deg is None:
        return yaw_deg

    def miss(yaw: float) -> float:
        d = (yaw + HANGAR_DOOR_BEARING_OFFSET_DEG - float(door_bearing_deg)) % 360.0
        return min(d, 360.0 - d)

    steps = (0.0, 90.0, 180.0, 270.0) if quarter_turns else (0.0, 180.0)
    best = float(yaw_deg)
    for step in steps[1:]:
        turned = round((float(yaw_deg) + step) % 360.0, 2)
        if miss(turned) < miss(best) - 1e-9:
            best = turned
    return best


# ---------------------------------------------------------------------------
# Object pack: SFP Objects (issue #309)
# ---------------------------------------------------------------------------
# Swedish houses and a barn from the Workshop addon SFP Objects
# (config.object_packs.SFP_OBJECTS), the default on Scandinavian maps. These
# rows live in the same per-path tables as the base game's, because a path
# is a path to the emitter, the leveller and the yaw: only the *catalogue*
# (which prefab a category and size gets) differs per pack, further down.
#
# Provenance, addon version 0.0.17 on Tools and game 1.9.0.42: GUIDs from
# the addon's own resourceDatabase.rdb; class, RELATIVE_Y, box, box centre
# and foundation from the same Workbench probe as the base rows, validated
# first on the 43 base-game prefabs of #214 (identical boxes). The raw
# measurements are tests/fixtures/object_pack_sfp_objects.json and
# test_object_pack_sfp.py holds every number below to them. All 350
# non-editor prefabs of the addon were measured; these ten are the ones a
# building footprint can sensibly become. Looked at in Workbench before
# being catalogued, which is why three measured candidates are NOT here:
#   - Military/Polebarn/sfpro_storage_build_*: a roof on poles, no walls.
#   - Commercial/.../ShopModern__Konditori_E_01: the base game's shop with
#     a sign reading "Ekens Konditori & Cafe". One named cafe is charming;
#     every shop, school and hospital of a map being that cafe is not.
#   - Commercial/PostOffice/Postoffice_01: a base-game style house with a
#     letter box. Nothing in OSM's building tag asks for it.
#
# The two House04 rows are the *_Front variants (porch and steps on the long
# side). Their own box is the house alone; the porch is a child. They are
# catalogued with the box of the house AND its children, so the pad and the
# footprint match include the steps. For the other rows the children add
# nothing (House01) or only loose props (the cottage, the barn), and the
# entity's own box is used, as for every base-game row.
_SFP_VILLA = "Prefabs/Structures/Houses/Wooden/House01/sfp_house_01_{}.et"
_SFP_VILLA_RED = _SFP_VILLA.format("Red")
_SFP_HOUSE04 = "Prefabs/Structures/Houses/Wooden/House04/House_House04_Front.et"
_SFP_HOUSE04_YELLOW = (
    "Prefabs/Structures/Houses/Wooden/House04/House_House04_Yellow_Front.et"
)
_SFP_COTTAGE = "Prefabs/Structures/Houses/BIS_Retex/SFP_Retex_House_Wooden_E_1I01.et"
_SFP_BARN = (
    "Prefabs/Structures/Agriculture/Hayloft/Hayloft_E_01/Hayloft_E_01_wood_red.et"
)

_SFP_GUIDS: dict[str, str] = {
    _SFP_VILLA.format("Red"): "F741E521AEB0F5BC",
    _SFP_VILLA.format("Yellow"): "1751F154D8BDE41A",
    _SFP_VILLA.format("White"): "0BBDF62DB4A455E6",
    _SFP_VILLA.format("Blue"): "23177170A77520D7",
    _SFP_VILLA.format("Gray"): "67054134BD66DAFB",
    _SFP_VILLA.format("Pink"): "C86A30107543444D",
    _SFP_HOUSE04: "E2F24CD90A1B318E",
    _SFP_HOUSE04_YELLOW: "654180351AA8FFD1",
    _SFP_COTTAGE: "95D7BF3F047C9D4D",
    _SFP_BARN: "33DBEC09C88FF5A7",
}
# path -> (width X, depth Z), (box centre x, z), foundation; all metres.
_SFP_GEOMETRY: dict[str, tuple[tuple[float, float], tuple[float, float], float]] = {
    **{
        _SFP_VILLA.format(colour): ((10.8, 15.9), (2.77, -0.04), 0.15)
        for colour in ("Red", "Yellow", "White", "Blue", "Gray", "Pink")
    },
    _SFP_HOUSE04: ((12.5, 11.5), (0.06, -1.93), 0.77),
    _SFP_HOUSE04_YELLOW: ((12.5, 11.5), (0.06, -1.93), 0.77),
    _SFP_COTTAGE: ((13.5, 7.1), (0.86, -0.03), 1.93),
    _SFP_BARN: ((24.9, 18.7), (0.12, 0.04), 6.00),
}

# Which addon a prefab comes from: path -> config.object_packs key. A path
# that is not here is the base game's. The project generator adds a pack's
# addon to the dependency list when, and only when, it writes such a path.
BUILDING_PREFAB_ADDON: dict[str, str] = {path: "sfp_objects" for path in _SFP_GUIDS}

for _path, _guid in _SFP_GUIDS.items():
    _size, _centre, _foundation = _SFP_GEOMETRY[_path]
    BUILDING_PREFAB_GUIDS[_path] = _guid
    # Measured, not defaulted: all ten came back as this class. (The pack
    # also holds GenericEntity buildings with absolute Y; a row for one of
    # those must say so here and in BUILDING_PREFAB_RELATIVE_Y.)
    BUILDING_PREFAB_CLASS[_path] = "SCR_DestructibleBuildingEntity"
    BUILDING_PREFAB_RELATIVE_Y[_path] = True
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
del _path, _guid, _size, _centre, _foundation

# Entrances (issues #541, #542). Where a house's way in is, and how high its
# door sill stands above the prefab's origin (= above the ground the engine
# stands a RELATIVE_Y prefab on).
#
# Measured 2026-12-16 on Tools and game 1.9.0.42, SFP Objects 0.0.17: a
# Workbench plugin created each prefab at yaw 0 and walked its child
# entities (door leaves and frames, windows, the House04 porch), reading
# each one's origin, yaw and world box relative to the root; nothing saved.
# A door counts as an entrance when it stands in the plane of an outside
# wall (the windows give the wall planes); then the prefab was looked at
# from each side (workbench/sfp pictures, capture.py) for its steps.
#
#   villa sfp_house_01_*   five doors, sills all at y 1.50. One stands in the
#       +X wall (x 6.92, windows at 6.95), z -1.45; the four others are
#       inside the walls (x -1.42..6.95, z -7.26..7.19). No steps: on flat
#       ground the door is 1.5 m up a bare concrete plinth (#541). Seen from
#       -X: no door. Front: local +X.
#   House04 *_Front        the porch child stands at z -5.59 with its door at
#       z -6.80, sill 0.23, steps in front (seen). Two more outside doors
#       (+X gable, +Z back) at 0.25, no porch. Front: local -Z.
#   cottage SFP_Retex_House_Wooden_E_1I01   an open veranda across the +X
#       end, steps and door on its +Z side (seen from +Z and from +X: the
#       +X gable and the -Z side are closed). Door sill 1.16, reached by the
#       veranda's steps. Front: local +Z.
# The barn has no entrance here: its doors are a gable's width and any side
# does. The variants of one model (colours, _Alt) measured the same.
#
# path -> (front: compass bearing of the entrance side in the prefab's own
#          frame, clockwise from local +Z; sill height above the origin, m;
#          whether steps lead up to it)
BUILDING_PREFAB_ENTRANCE: dict[str, tuple[float, float, bool]] = {
    **{
        _SFP_VILLA.format(colour): (90.0, 1.50, False)
        for colour in ("Red", "Yellow", "White", "Blue", "Gray", "Pink")
    },
    _SFP_HOUSE04: (180.0, 0.23, True),
    _SFP_HOUSE04_YELLOW: (180.0, 0.23, True),
    _SFP_COTTAGE: (0.0, 1.16, True),
}

# #541: a door with no steps is set down until its sill is one step above
# the ground. The rest of the plinth goes into the ground (the villa reaches
# only 0.15 m below its origin, so this is new depth, not a cut into the
# model's own foundation).
BUILDING_DOOR_STEP_M = 0.25

# path -> metres the prefab is set into the ground: the layer writes
# ``-sink`` (plus any floor lift) as its Y above the terrain, and its floor
# then stands ``BUILDING_PREFAB_FLOOR_M - sink`` above the ground (the
# villa's 0.15 m; services.building_pads keeps the ground under it).
# Derived from the entrance table.
BUILDING_PREFAB_SINK_M: dict[str, float] = {
    path: round(sill - BUILDING_DOOR_STEP_M, 2)
    for path, (_front, sill, steps) in BUILDING_PREFAB_ENTRANCE.items()
    if not steps and sill > BUILDING_DOOR_STEP_M
}


def building_sink_m(path: str) -> float:
    """How far a prefab is set into the ground (#541): 0 for any prefab
    whose door has steps or is a step up already."""
    return BUILDING_PREFAB_SINK_M.get(path, 0.0)

# The pack's catalogue: what replaces the base tables above when a map is
# generated with the pack. A category that is not named keeps the base
# game's prefab, so the church, the shop, the office, the garage, the shed
# and the apartment block of a Swedish map are still Everon's.
#
#   Building_Generic   shed | cottage 96 m² | House04 143 m² | villa 172 m²
#                      then the large stock, now led by the red barn
#   Building_House     cottage | House04 | villa      (default: House04)
#   Building_Residential  the same ladder             (default: villa)
#   Building_Barn      base barn 130 m² | red barn 467 m²
#
# Cuts are geometric means as before: 30 | 117 | 157 m² for a generic
# building, and sqrt(172 * 467) = 283 m² up to the large stock.
PACK_BUILDING_PREFABS: dict[str, dict[str, str]] = {
    "sfp_objects": {
        "Building_House": _SFP_HOUSE04,
        "Building_Residential": _SFP_VILLA_RED,
        "Building_Generic": _SFP_HOUSE04,
        # #388: a farmhouse is a dwelling; with the pack it is one of the
        # pack's houses, as Building_House (the owner's choice 2026-12-12).
        "Building_Farmhouse": _SFP_HOUSE04,
    },
}
PACK_BUILDING_SIZE_CLASSES: dict[str, dict[str, tuple[str, ...]]] = {
    "sfp_objects": {
        "Building_Generic": (_SHED, _SFP_COTTAGE, _SFP_HOUSE04, _SFP_VILLA_RED),
        "Building_House": (_SFP_COTTAGE, _SFP_HOUSE04, _SFP_VILLA_RED),
        "Building_Residential": (_SFP_COTTAGE, _SFP_HOUSE04, _SFP_VILLA_RED),
        "Building_Farmhouse": (_SFP_COTTAGE, _SFP_HOUSE04, _SFP_VILLA_RED),
        "Building_Barn": (KNOWN_BUILDING_PREFABS["Building_Barn"], _SFP_BARN),
    },
}
PACK_BUILDING_LARGE_STOCK: dict[str, dict[str, tuple[str, ...]]] = {
    "sfp_objects": {
        "Building_Generic": (
            _SFP_BARN, _COWSHED_SHORT, _FACTORY_HALL, _COWSHED_LONG,
        ),
        # #397: a large outbuilding on a pack map is led by the red barn too.
        "Building_Outbuilding": (
            _SFP_BARN, _COWSHED_SHORT, _FACTORY_HALL, _COWSHED_LONG,
        ),
    },
}

# Colour and trim variants of one model: the catalogue names one member (the
# key) and a building gets one of the tuple, chosen by a stable hash of its
# OSM id, so a street is not one colour and a regenerated map is the same
# map. Weights are by repetition. The mix is a judgement, not a measurement:
# falu red leads, white and yellow follow, as on a Swedish street.
BUILDING_PREFAB_VARIANTS: dict[str, tuple[str, ...]] = {
    _SFP_VILLA_RED: (
        *(_SFP_VILLA.format("Red"),) * 6,
        *(_SFP_VILLA.format("White"),) * 3,
        *(_SFP_VILLA.format("Yellow"),) * 3,
        *(_SFP_VILLA.format("Gray"),) * 2,
        _SFP_VILLA.format("Blue"),
        _SFP_VILLA.format("Pink"),
    ),
    _SFP_HOUSE04: (_SFP_HOUSE04, _SFP_HOUSE04, _SFP_HOUSE04_YELLOW),
    # #388, base game. One look per model leads, the other colours follow.
    _FARMHOUSE.format(""): (
        _FARMHOUSE.format(""), _FARMHOUSE.format(""),
        _FARMHOUSE.format("_Green"), _FARMHOUSE.format("_Wood"),
    ),
    _MUNICIPAL.format("_school"): (_MUNICIPAL.format("_school"), _MUNICIPAL.format("_school_v2")),
    _MUNICIPAL.format(""): (_MUNICIPAL.format(""), _MUNICIPAL.format("_beige")),
    _FIRE_STATION.format(""): (_FIRE_STATION.format(""), _FIRE_STATION.format("_white")),
}


# Two packs on one map (#766): the first pack's prefabs lead, and a later
# pack adds a rung of its own only where the first has nothing of about that
# size: a box area more than this factor from every one of the first's. So
# the first pack's cottage (96 m²) stands for the second's (the same model),
# and the second's 143 and 172 m² houses fill the gap up to the first's
# 223 m² villa.
PACK_SAME_SIZE_RATIO = 1.25


def pack_keys(pack: str | Sequence[str] | None) -> tuple[str, ...]:
    """``pack`` as an ordered tuple of ``config.object_packs`` keys, first
    choice first: one key, several, or none. Keys without a building
    catalogue are left out."""
    keys = (pack,) if isinstance(pack, str) else tuple(pack or ())
    return tuple(dict.fromkeys(k for k in keys if k in PACK_BUILDING_PREFABS))


def _merge_pack_groups(groups: list[tuple[str, ...]]) -> tuple[str, ...]:
    """Several packs' prefabs for one category as one group, smallest first
    (``PACK_SAME_SIZE_RATIO``). One pack's group is returned as it is."""
    merged = list(groups[0])
    for group in groups[1:]:
        lead = [prefab_footprint_m2(path) for path in merged]
        merged.extend(
            path for path in group
            if all(abs(math.log(prefab_footprint_m2(path) / area))
                   > math.log(PACK_SAME_SIZE_RATIO) for area in lead)
        )
    if len(groups) == 1:
        return groups[0]
    return tuple(sorted(merged, key=prefab_footprint_m2))


@lru_cache(maxsize=None)
def _packs_catalogue(keys: tuple[str, ...]) -> tuple[
    dict[str, str], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]],
]:
    known = dict(KNOWN_BUILDING_PREFABS)
    for key in reversed(keys):
        known.update(PACK_BUILDING_PREFABS[key])
    merged = []
    for base, packs in ((BUILDING_SIZE_CLASSES, PACK_BUILDING_SIZE_CLASSES),
                        (BUILDING_LARGE_STOCK, PACK_BUILDING_LARGE_STOCK)):
        table = dict(base)
        for category in dict.fromkeys(c for key in keys for c in packs.get(key, {})):
            table[category] = _merge_pack_groups(
                [packs[key][category] for key in keys if category in packs.get(key, {})])
        merged.append(table)
    ladders, large = merged
    for category, ladder in ladders.items():
        default = known[category]
        if default not in ladder:
            # A later pack's default that gave way to a rung of its size.
            size = prefab_footprint_m2(default)
            known[category] = min(
                ladder, key=lambda p: abs(math.log(prefab_footprint_m2(p) / size)))
    return known, ladders, large


def building_catalogue(pack: str | Sequence[str] | None = None) -> tuple[
    dict[str, str], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]],
]:
    """``(category defaults, size classes, large stock)`` for a map generated
    with ``pack`` (a ``config.object_packs`` key, or several in order, the
    first leading: ``PACK_SAME_SIZE_RATIO``), or the base game's for ``None``
    and for a key no catalogue exists for."""
    keys = pack_keys(pack)
    if not keys:
        return KNOWN_BUILDING_PREFABS, BUILDING_SIZE_CLASSES, BUILDING_LARGE_STOCK
    return _packs_catalogue(keys)


def building_variant(path: str | None, variant_key: object = None) -> str | None:
    """One of ``path``'s colour/trim variants, picked by ``variant_key``
    (the building's OSM id); ``path`` itself when it has none or no key."""
    variants = BUILDING_PREFAB_VARIANTS.get(path or "")
    if not variants or variant_key is None or variant_key == "":
        return path
    return variants[zlib.crc32(str(variant_key).encode("utf-8")) % len(variants)]


# ---------------------------------------------------------------------------
# The floor: how high the prefab's floor lies above its origin (issue #540)
# ---------------------------------------------------------------------------
# A building occludes the grass under its floor (Building_Base's MeshObject
# has ClutterOccluder 1), but not the terrain: wherever the ground inside the
# box rises above the floor, the terrain and its grass come up through it. On
# the owner's ESOK3 world (v1.45.0) that was every hangar, hayloft and
# cowshed and a third of all buildings, because the pads below only looked at
# ground that fell away (daylight), never at ground that rose.
#
# Measured by a Workbench plugin (Tools and game 1.9.0.42, nothing saved):
# each prefab created at yaw 0 on the gate map, traced straight down at a 1 m
# grid inside its box from 0.6, 1.4 and 2.2 m above the origin, against that
# entity only; a hit at the start height or at the box bottom is no floor.
# The value is the median hit, or the 5th percentile when the low part is a
# shallow trough within 0.5 m of it (the cowsheds' gutters, the warehouse
# ramp) rather than a pit (the hangar's inspection pits reach -1.6 m).
# Data and plugin: output/tmp/issue_540/wb (floors2.jsonl).
#
# A new prefab needs its own measurement; there is no default.
BUILDING_PREFAB_FLOOR_M: dict[str, float] = {
    "Prefabs/Structures/Houses/Village/House_Village_E_1I01/House_Village_E_1I01.et": 0.34,
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01.et": 0.20,
    "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01.et": 0.00,
    "Prefabs/Structures/Cultural/Churches/ChurchSmall_E_01/ChurchSmall_E_01.et": 0.19,
    "Prefabs/Structures/Commercial/Shops/ShopModern_E_01/ShopModern_E_01.et": 0.00,
    "Prefabs/Structures/Industrial/Houses/Office_E_01/Office_E_01.et": 1.05,
    "Prefabs/Structures/Houses/Village/HouseAddon_Garage_E_01/HouseAddon_Garage_E_01.et": 0.30,
    "Prefabs/Structures/Agriculture/Barn/Barn_E_03/Barn_E_03_closed.et": 0.10,
    "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et": 0.03,
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_short.et": -0.25,
    "Prefabs/Structures/Agriculture/CowShed/CowShed_E_01/CowShed_E_01_long.et": -0.25,
    "Prefabs/Structures/Industrial/Houses/FactoryHall_E_01/FactoryHall_E_01.et": 0.10,
    _FARMHOUSE.format(""): 0.09,
    _FARMHOUSE.format("_Green"): 0.09,
    _FARMHOUSE.format("_Wood"): 0.09,
    _MUNICIPAL.format(""): 0.20,
    _MUNICIPAL.format("_beige"): 0.20,
    _MUNICIPAL.format("_school"): 0.20,
    _MUNICIPAL.format("_school_v2"): 0.20,
    _FIRE_STATION.format(""): 0.05,
    _FIRE_STATION.format("_white"): 0.05,
    _GYM: 0.20,
    _WAREHOUSE: -0.13,
    _HANGAR: -0.02,
    _CONTROL_TOWER: 0.17,
    _SFP_VILLA.format("Red"): 1.40,
    _SFP_VILLA.format("Yellow"): 1.40,
    _SFP_VILLA.format("White"): 1.40,
    _SFP_VILLA.format("Blue"): 1.40,
    _SFP_VILLA.format("Gray"): 1.40,
    _SFP_VILLA.format("Pink"): 1.40,
    _SFP_HOUSE04: 0.23,
    _SFP_HOUSE04_YELLOW: 0.23,
    _SFP_COTTAGE: 1.16,
    _SFP_BARN: 0.00,
}

# The ground under a building's box is kept this far below its floor
# (services.building_pads). Grass rooted under the floor is hidden by the
# building (ClutterOccluder); terrain that reaches the floor is not.
# Measured in Workbench on ESOK3's hangars, lifted so the highest ground in
# the box lay 0.5 m, 0.21 m, 0.09 m, 0.03 m, 0.004 m and -0.005 m under the
# floor: all six clean, the unlifted one (0.33 m above) shows grass. 0.05 m
# keeps a margin for the engine's triangles against the bilinear reading.
BUILDING_FLOOR_CLEARANCE_M = 0.05
# A floor higher than this above the origin counts as this high: the slack a
# raised floor would give is not relied on beyond 0.3 m, so a sloping plot
# under a house on a plinth is still levelled.
BUILDING_FLOOR_SLACK_CAP_M = 0.30


def building_floor_lift_m(path: str) -> float:
    """How far a building is set above where the engine would stand it, so
    that a flat plot lies ``BUILDING_FLOOR_CLEARANCE_M`` under its floor
    (issue #540). 0 for a floor that high already; the hangar's floor lies
    2 cm under its origin and gets 0.07 m. Its foundation hides the step."""
    return round(max(0.0, BUILDING_FLOOR_CLEARANCE_M - BUILDING_PREFAB_FLOOR_M[path]), 2)


def building_floor_above_origin_m(path: str) -> float:
    """The floor's height above where the engine stands the building, once
    it is lifted (``building_floor_lift_m``) and sunk (``building_sink_m``,
    #541), capped at ``BUILDING_FLOOR_SLACK_CAP_M``: never less than the
    clearance (checked at import for a sunk prefab)."""
    floor = (BUILDING_PREFAB_FLOOR_M[path] + building_floor_lift_m(path)
             - building_sink_m(path))
    return round(min(floor, max(BUILDING_FLOOR_SLACK_CAP_M, BUILDING_FLOOR_CLEARANCE_M)), 2)


def _check_sunk_floors() -> None:
    """Import-time invariant (#541): a prefab set into the ground keeps its
    floor at least ``BUILDING_FLOOR_CLEARANCE_M`` above the ground, or the
    sink would bury the floor the #540 rule keeps clear."""
    low = {
        path: round(BUILDING_PREFAB_FLOOR_M[path] - sink, 2)
        for path, sink in BUILDING_PREFAB_SINK_M.items()
        if BUILDING_PREFAB_FLOOR_M[path] - sink < BUILDING_FLOOR_CLEARANCE_M
    }
    if low:  # pragma: no cover - import-time invariant
        raise RuntimeError(f"config.buildings: a sink buries the floor (#541): {low}")


_check_sunk_floors()


# ---------------------------------------------------------------------------
# More building types (issue #564)
# ---------------------------------------------------------------------------
# Every OSM ``building=*`` value below fell to Building_Generic, where a
# building over ~435 m² becomes a cowshed or the factory hall and one under
# ~34 m² a shed: a cathedral outside Sweden could be a cowshed, a 25 m²
# cabin a shed. Each now has a row, mapped as the feature-mapping study
# proposed (2026-12-16); the owner's decisions are listed in the #564 PR.
BUILDING_TYPE_CATEGORY.update({
    # A cathedral is a church (the church ladder below sizes it).
    "cathedral": "Building_Church",
    # Dwellings: the house ladder, which is never a shed or a hall. A
    # terrace long enough is a row of houses (TERRACE_ROW_TYPES, below).
    "terrace": "Building_House",
    "semidetached_house": "Building_House",
    "bungalow": "Building_House",
    "cabin": "Building_House",
    "hut": "Building_House",
    "allotment_house": "Building_House",
    # Animal houses: the outbuilding ladder (#397): shed | garage | barn,
    # then the large stock by shape.
    "cowshed": "Building_Outbuilding",
    "stable": "Building_Outbuilding",
    "sty": "Building_Outbuilding",
    # Shops and a hotel: the shop, with the small-building rule (#388).
    "supermarket": "Building_Commercial",
    "kiosk": "Building_Commercial",
    "hotel": "Building_Commercial",
    # A station building is a public building (the municipal office).
    "train_station": "Building_Civic",
    # A boathouse is a shed.
    "boathouse": "Building_Shed",
    # A technical building: the transformer kiosk when it is that small,
    # the outbuilding ladder above (Building_Service, below).
    "service": "Building_Service",
    "transformer_tower": "Building_Service",
    # Public services (owner, 2026-12-16), from building=* or from an
    # amenity on building=yes (services.osm_service): the municipal office,
    # as a civic building, and a clinic as a hospital is. Both keep the #388
    # small-building rule, so a 20 m² hut tagged so is no municipal office.
    "prison": "Building_Civic",
    "courthouse": "Building_Civic",
    "library": "Building_Civic",
    "community_centre": "Building_Civic",
    "post_office": "Building_Civic",
    "clinic": "Building_Civic",
    "doctors": "Building_Civic",
})

# Provenance of every row below, Tools and game 1.9.0.42: path and GUID from
# the game's own resourceDatabase.rdb; class, RELATIVE_Y, box, box centre and
# foundation from the #564 probe (each prefab created at yaw 0 on a scratch
# copy of the gate world, nothing saved), run with House_Village_E_1I01 as a
# control, which came back with exactly its catalogued row; the floor by the
# #540 method (median first hit straight down inside the box), which gave the
# catalogued 0.34 / 0.20 / 0.19 for the village house, the town house and
# ChurchSmall_E_01 in the same run. The raw rows are
# tests/fixtures/buildings_564_measured.jsonl; test_building_types_564.py
# holds every number here to them. Colour variants measured identical.
_CHURCH = "Prefabs/Structures/Cultural/Churches/Church_01/Church_01_{}.et"
_CHAPEL = "Prefabs/Structures/Cultural/Chapels/Chapel_01/Chapel_01_{}.et"
_TOWN_HOUSE_ORANGE = (
    "Prefabs/Structures/Houses/Town/House_Town_E_2I01/House_Town_E_2I01_orange.et"
)
_TRANSFORMER_KIOSK = (
    "Prefabs/Structures/Infrastructure/Power/"
    "TransformerSubstation_01/TransformerSubstation_01.et"
)
_POLICE_VILLA = "Prefabs/Structures/Houses/Villa/Villa_E_2I01/Villa_E_2I01_Police.et"
_ROWS_564: dict[str, tuple[str, tuple[float, float], tuple[float, float], float, float]] = {
    # path: (GUID, (width X, depth Z), (box centre x, z), foundation, floor)
    _CHURCH.format("white"): ("40BE566C8F18D8B3", (20.0, 33.8), (1.86, 1.80), 6.00, 0.00),
    _CHURCH.format("red"): ("D645C54FF0E4D55E", (20.0, 33.8), (1.86, 1.80), 6.00, 0.00),
    _CHURCH.format("yellow"): ("22D7D4C89F6AEDDF", (20.0, 33.8), (1.86, 1.80), 6.00, 0.00),
    _CHURCH.format("blue"): ("A9BD0F3A7B7CFF9A", (20.0, 33.8), (1.86, 1.80), 6.00, 0.00),
    _CHAPEL.format("white"): ("5378B50CC2AC5F2A", (4.7, 4.7), (0.01, -0.07), 1.38, 0.18),
    _CHAPEL.format("yellow"): ("FC4C6642B6BF5564", (4.7, 4.7), (0.01, -0.07), 1.38, 0.18),
    _CHAPEL.format("pink"): ("6C4146212E67FFD4", (4.7, 4.7), (0.01, -0.07), 1.38, 0.18),
    _TOWN_HOUSE_ORANGE: ("C50CF821412A2E0F", (12.4, 16.8), (0.04, -0.32), 5.45, 0.20),
    _TRANSFORMER_KIOSK: ("A54F6416C3A6A4D7", (4.1, 4.6), (0.11, 0.02), 3.00, 0.01),
    # Measured in a second probe run (same tools, Villa_E_2I01 as its control,
    # which came back with its catalogued row): the police villa is the villa
    # with four more children (its signs), the same box to the centimetre.
    _POLICE_VILLA: ("151CFDB2968ADB77", (15.3, 12.7), (-0.49, 1.40), 4.90, 0.00),
}
for _path, (_guid, _size, _centre, _foundation, _floor) in _ROWS_564.items():
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = "SCR_DestructibleBuildingEntity"  # measured, all ten
    BUILDING_PREFAB_RELATIVE_Y[_path] = True                         # measured, all ten
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
    BUILDING_PREFAB_FLOOR_M[_path] = _floor
del _path, _guid, _size, _centre, _foundation, _floor

# --- The church ladder -------------------------------------------------------
# Every church was ChurchSmall_E_01 (15.5 x 22.3 m), and one under half its
# box was sized like building=yes (#388): a wayside chapel became a shed or a
# village house, a cathedral the small church. The church now has its own
# ladder, by box area as every ladder: Chapel_01 (4.7 x 4.7 m, 22 m²) |
# ChurchSmall_E_01 (344 m²) | Church_01 (20.0 x 33.8 m, 676 m², tower 41 m).
#   cuts: sqrt(22.1 * 344) = 87 m² | sqrt(344 * 676) = 482 m².
# So a church is never a shed or a house again, and the #388 small-building
# rule no longer applies to it (BUILDING_SMALL_PUBLIC_CATEGORIES, below).
# Church_01's _reddecor/_yellowdecor and _nocellar variants are left out:
# the four plain colours are enough, white leading as on a Swedish church.
BUILDING_SIZE_CLASSES["Building_Church"] = (
    _CHAPEL.format("white"), KNOWN_BUILDING_PREFABS["Building_Church"], _CHURCH.format("white"),
)
BUILDING_SMALL_PUBLIC_CATEGORIES = BUILDING_SMALL_PUBLIC_CATEGORIES - {"Building_Church"}
BUILDING_PREFAB_VARIANTS[_CHURCH.format("white")] = (
    *(_CHURCH.format("white"),) * 3,
    _CHURCH.format("yellow"), _CHURCH.format("red"), _CHURCH.format("blue"),
)
BUILDING_PREFAB_VARIANTS[_CHAPEL.format("white")] = (
    _CHAPEL.format("white"), _CHAPEL.format("white"),
    _CHAPEL.format("yellow"), _CHAPEL.format("pink"),
)

# --- Police stations ---------------------------------------------------------------
# amenity=police on building=yes (services.osm_service), building=police and
# Lantmäteriet's Polisstation. The owner chose 2026-12-16 "Alltid polisvillan"
# (always the police villa): Villa_E_2I01_Police at any size, so a police
# station is never under the #388 small-building rule and never the municipal
# office. One prefab, no ladder.
KNOWN_BUILDING_PREFABS["Building_Police"] = _POLICE_VILLA
BUILDING_TYPE_CATEGORY["police"] = "Building_Police"

# --- Large Swedish business buildings -------------------------------------------
# A Lantmäteriet Verksamhet building over twice the shop's box (966 m²) took
# the generic large stock (#397), which on a map with SFP Objects is led by
# the red barn: a supermarket or a shopping hall came out as a barn, and in
# the base game as a cowshed. It now takes the closed halls of #413 (sports
# hall, warehouse, factory hall) by shape, which keeps the owner's "hall by
# shape" of 2026-12-12 and drops the barns. Industri keeps the large stock.
# (Found by the shop analysis, docs/plans/feature_mapping/SHOPS_ANALYSIS.md.)
LM_SIZE_FALLBACK_LARGE_CATEGORY["Building_Commercial"] = "Building_Hall"

# The owner extended this to OpenStreetMap shops on 2026-12-16 ("Ja, samma
# regel": yes, the same rule; not "Bara stormarknader", supermarkets only,
# nor "Nej, behåll butiken", keep the shop): building=retail, commercial or
# supermarket, and building=yes with a shop=* tag (read as commercial), over
# twice ShopModern_E_01's box is a closed hall by shape. Smaller ones keep the
# shop. An office or a hotel is not a shop and keeps it at any size.
LARGE_SHOP_TYPES: frozenset[str] = frozenset({"commercial", "retail", "supermarket"})


def large_shop_fallback(category: str, building_type: str | None,
                        footprint_bbox_m2: float) -> str:
    """``Building_Hall`` for a shop over LM_SIZE_FALLBACK_LARGE_SHARE times the
    shop prefab's box, else ``category`` unchanged (#564). An unknown size (0)
    keeps the category."""
    if (category != "Building_Commercial" or building_type not in LARGE_SHOP_TYPES
            or not footprint_bbox_m2):
        return category
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[KNOWN_BUILDING_PREFABS[category]]
    if footprint_bbox_m2 > LM_SIZE_FALLBACK_LARGE_SHARE * width * depth:
        return "Building_Hall"
    return category

# --- Technical buildings -----------------------------------------------------
# building=service / transformer_tower: in Sweden mostly a 2-3 m nätstation,
# which the base game has as TransformerSubstation_01 (the kiosk the power
# step places, config.power_lines). Larger ones (pump houses, boiler houses)
# take the outbuilding ladder above the kiosk: garage | barn, then the large
# stock by shape; never a house.
#   cuts: sqrt(18.9 * 57.4) = 33 m² | sqrt(57.4 * 129.8) = 86 m² | 344 m².
KNOWN_BUILDING_PREFABS["Building_Service"] = _TRANSFORMER_KIOSK
BUILDING_SIZE_CLASSES["Building_Service"] = (_TRANSFORMER_KIOSK, _GARAGE, _BARN)
BUILDING_LARGE_STOCK["Building_Service"] = BUILDING_LARGE_STOCK["Building_Generic"]

# Roofs on posts with no walls. There is no base-game prefab of their size
# (the hayloft is 25 x 19 m, the metal shed 16 x 43 m), and a closed house
# where a carport stands is worse than nothing: skipped, and counted.
BUILDING_SKIP_TYPES: frozenset[str] = frozenset({"roof", "carport"})

# --- The rest of the world's building values (#880) ----------------------------
# Rows for types that had none; what the other OSM values and tags mean, and
# which of them get no building, is config.building_types.
from config.building_types import (  # noqa: E402
    BUILDING_NEVER_A_BARN,
    BUILDING_SKIP_REASONS,
    BUILDING_TYPE_ROWS,
)

BUILDING_TYPE_CATEGORY.update(BUILDING_TYPE_ROWS)

# A barn over the size between Barn_E_03 (130 m²) and the short cowshed
# (913 m²) was still the one small barn: it is a cowshed. The packs' own
# barn ladders replace this one.
#   cuts: sqrt(129.8 * 912.6) = 344 m², as on the outbuilding ladder, and
#   the two cowsheds' geometric mean.
BUILDING_SIZE_CLASSES["Building_Barn"] = (_BARN, _COWSHED_SHORT, _COWSHED_LONG)


def not_a_farm_category(category: str, building_type: str, footprint_bbox_m2: float,
                        pack: str | Sequence[str] | None = None) -> str:
    """The category of an OSM building that is never a farm building
    (``BUILDING_NEVER_A_BARN``, #880) once its ladder would make it one: over
    the cut between the garage and the barn (86 m²) it is sized as a works. A
    large toilet block was a barn, and a car park a town house. A tomb is a
    public building there. ``pack``'s own category (its toilet) is kept."""
    ladders = ("Building_Outbuilding", "Building_Service", "Building_Hall", "Building_Generic")
    if not footprint_bbox_m2 or category not in ladders:
        return category
    small = footprint_bbox_m2 ** 2 < prefab_footprint_m2(_GARAGE) * prefab_footprint_m2(_BARN)
    if building_type == "tomb":
        return category if small else small_public_fallback("Building_Civic", footprint_bbox_m2)
    if building_type not in BUILDING_NEVER_A_BARN or (small and building_type != "parking"):
        return category
    return works_size_fallback("Building_Industrial", footprint_bbox_m2, pack)


def works_size_fallback(category: str, footprint_bbox_m2: float,
                        pack: str | Sequence[str] | None = None) -> str:
    """The category of an OSM industrial building or warehouse by its size
    (#880). They all were Office_E_01 (255 m² box), a 5 000 m² warehouse as
    well as a 20 m² pump house. Over twice that box: a closed hall by shape,
    as a large shop is (#564), or ``pack``'s own works. A small one: a garage
    or a shed, cut at the geometric means as on the ladders. Never the
    outbuilding ladder: its barn would make a small works a farm, with a
    farm's planting and no works fence (#479, #562). Lantmäteriet's have the
    owner's rule of #397 (``lm_size_fallback``). An unknown size (0) keeps
    the category."""
    if category != "Building_Industrial" or not footprint_bbox_m2:
        return category
    width, depth = BUILDING_PREFAB_FOOTPRINT_M[KNOWN_BUILDING_PREFABS[category]]
    box = width * depth
    shed, garage = (prefab_footprint_m2(KNOWN_BUILDING_PREFABS[c])
                    for c in ("Building_Shed", "Building_Garage"))
    if footprint_bbox_m2 ** 2 < shed * garage:
        return "Building_Shed"
    if footprint_bbox_m2 ** 2 < garage * box:
        return "Building_Garage"
    if (footprint_bbox_m2 > LM_SIZE_FALLBACK_LARGE_SHARE * box
            and category not in building_catalogue(pack)[2]):
        return "Building_Hall"
    return category


# --- Terrace rows ------------------------------------------------------------
# A terrace (OSM building=terrace, Lantmäteriet Småhus radhus and kedjehus)
# drawn as one outline became one house in the middle of the row. When its
# box is longer than TERRACE_ROW_MIN_UNITS prefab widths along the row, it is
# laid as a row: as many houses as fit, wall to wall, centred on the box,
# alternating the two colour variants. Shorter boxes keep the house ladder.
TERRACE_ROW_TYPES: frozenset[str] = frozenset({"terrace", "semidetached_house"})
TERRACE_ROW_MIN_UNITS = 2
# The row house: House_Town_E_2I01 and its orange variant (12.4 m along the
# row). Of the five candidates (probe children, and pictures of four rows of
# each on the gate world, output/tmp/564/shots), its +-X gables are bare
# walls (no window or door child within 1.5 m of either; seen), so two of
# them wall to wall read as one terrace; its ridge runs along X.
# House_Town_E_2I02 (18.5 m) is bare at the gables too, but a third wider;
# 2I03 and House_Prefab_2I01 have gable windows (seen), House_Prefab_2I01 an
# outside stair and a lower wing on +X; House_Prefab_2I02t (10.0 m) is bare
# and looks most like a Swedish radhus, but has no colour variant.
TERRACE_ROW_PREFABS: tuple[str, str] = (_TOWN_HOUSE, _TOWN_HOUSE_ORANGE)
# The distance between two houses' centres. At the box width (12.36 m
# measured, 12.4 catalogued) the pictures show a strip of sky between two
# roofs: the gable walls stand a few centimetres inside the box. 12.25 m sets
# the gables into each other; the two boxes then share 0.15 x 16.8 m, 1.2 %
# of either, under BUILDING_OVERLAP_MAX_SHARE, so the overlap pass keeps
# every house. Not photographed again at this pitch.
TERRACE_ROW_PITCH_M = 12.25


def terrace_row_width_m() -> float:
    """One row house's place along the row: TERRACE_ROW_PITCH_M, a little
    under its measured width along the row (its local X)."""
    return TERRACE_ROW_PITCH_M


def terrace_row_units(building_type: str | None, box_long: float) -> int:
    """How many houses a terrace's box holds along its long side, or 0 when
    it is not laid as a row (not a terrace, unknown size, or no longer than
    TERRACE_ROW_MIN_UNITS houses)."""
    if building_type not in TERRACE_ROW_TYPES:
        return 0
    try:
        long_side = float(box_long)
    except (TypeError, ValueError):
        return 0
    width = terrace_row_width_m()
    if not math.isfinite(long_side) or long_side <= TERRACE_ROW_MIN_UNITS * width:
        return 0
    return int(math.floor(long_side / width + 1e-9))


# --- Terrace units merged into rows (#574) -------------------------------------
# Lantmäteriet (and OSM where it is mapped so) draws a terrace one unit at a
# time: in Uppsala 732 radhus/kedjehus outlines, median 12.1 x 6.9 m, the 12 m
# side the party wall. Each unit became a house of its own and the overlap
# pass dropped 326 of them. The owner decided (2026-12-16) to merge the units
# that share a wall into one row before the prefab is chosen, so the row
# above is laid along the merged run. Measured on that Uppsala box
# (output/tmp/574): 542 of 543 touching pairs meet within 0.1 m (none between
# 0.1 and 0.5 m); a shared wall is 4-15 m, a corner touch well under 1 m.
TERRACE_MERGE_TYPES: frozenset[str] = frozenset({"terrace"})
# Two units share a wall when their outlines come within this distance of
# each other along at least TERRACE_WALL_MIN_M.
TERRACE_WALL_SNAP_M = 0.3
TERRACE_WALL_MIN_M = 3.0
# A run of units is straight while the direction across its party walls
# stays within this angle of where the run began; a larger turn (a row bent
# at an angle, an L) starts a new row at that wall.
TERRACE_ROW_BEND_DEG = 20.0
# How far the row houses together may stand past the two ends of the units
# they replace (half at each end): an outline's own accuracy. Uppsala has
# two-unit kedjehus 11.2-11.8 m long, a row house's pitch short; without it
# they stayed two units and the overlap pass dropped one.
TERRACE_ROW_END_SLACK_M = 1.0


def terrace_merged_row_units(along_m: float) -> int:
    """How many row houses a run of merged units holds: as many as fit
    wall to wall in its length along the row, standing at most
    TERRACE_ROW_END_SLACK_M past its ends together. 0 when not even one
    fits (the units then stay as they were)."""
    try:
        along = float(along_m)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(along) or along <= 0:
        return 0
    return int(math.floor((along + TERRACE_ROW_END_SLACK_M) / terrace_row_width_m() + 1e-9))


def terrace_row_yaw(bearing_deg: float) -> float:
    """The yaw that lays a row house's local X (its party walls are its
    +-X gables) along a row whose long side has compass ``bearing_deg``,
    folded into [0, 180), as every building's yaw is (#294). The house has
    doors on both long sides, so either way round is a front."""
    return round((float(bearing_deg) - 90.0) % 180.0, 2) % 180.0


def terrace_row_prefab(osm_id: object, index: int) -> str:
    """The colour variant of house ``index`` in a row: the two variants
    alternate, and which one the row starts with is fixed by its id."""
    start = zlib.crc32(str(osm_id).encode("utf-8")) % 2 if osm_id is not None else 0
    return TERRACE_ROW_PREFABS[(start + int(index)) % 2]


# --- Church orientation --------------------------------------------------------
# A church prefab's tower end, as the compass bearing of that end in the
# prefab's own frame (0 = local +Z, 180 = local -Z). Of the two yaws that lay
# its long side along the footprint, the one that turns the tower towards
# CHURCH_TOWER_BEARING_DEG (west: a church's altar is to the east) is taken.
# A prefab not here (the chapel, a square tower) keeps its yaw.
# Both churches have their tower at local +Z and the rounded choir at -Z:
# the #564 probe's roof profile (2 m grid, straight down) peaks at 38.7 m at
# z +15 for Church_01 and 19.6 m at z +6 for ChurchSmall_E_01, and the
# pictures from the south show the choir in front of the tower.
CHURCH_TOWER_BEARING_DEG = 270.0
CHURCH_TOWER_LOCAL_BEARING: dict[str, float] = {
    **{_CHURCH.format(c): 0.0 for c in ("white", "red", "yellow", "blue")},
    KNOWN_BUILDING_PREFABS["Building_Church"]: 0.0,
}


def church_tower_yaw(path: str | None, yaw_deg: float) -> float:
    """``yaw_deg`` or its half turn, whichever puts ``path``'s tower nearer
    CHURCH_TOWER_BEARING_DEG. Unchanged for a prefab with no tower entry, and
    for an exact tie (a church whose long side runs north-south keeps the
    yaw it had only if both ends are equally far; otherwise the nearer)."""
    local = CHURCH_TOWER_LOCAL_BEARING.get(path or "")
    if local is None:
        return yaw_deg

    def miss(yaw: float) -> float:
        d = (yaw + local - CHURCH_TOWER_BEARING_DEG) % 360.0
        return min(d, 360.0 - d)

    turned = round((float(yaw_deg) + 180.0) % 360.0, 2)
    return turned if miss(turned) < miss(float(yaw_deg)) - 1e-9 else yaw_deg


# How much a variant's box may differ from its model's, per side. Colour
# variants are the same model and measure the same; the pack villas in brick
# and in panel (#766) are one house whose panel gable reaches 1.0 m further.
# Everything that places a building reads the chosen variant's own row.
BUILDING_VARIANT_SIZE_TOLERANCE_M = 1.0 + 1e-6


def _check_measured_rows() -> None:
    """Import-time invariant: every GUID'd path, base game or pack, carries
    the whole measured row. A missing value is never a default."""
    paths = set(BUILDING_PREFAB_GUIDS)
    for name, table in (
        ("BUILDING_PREFAB_CLASS", BUILDING_PREFAB_CLASS),
        ("BUILDING_PREFAB_RELATIVE_Y", BUILDING_PREFAB_RELATIVE_Y),
        ("BUILDING_PREFAB_FOOTPRINT_M", BUILDING_PREFAB_FOOTPRINT_M),
        ("BUILDING_PREFAB_CENTRE_M", BUILDING_PREFAB_CENTRE_M),
        ("BUILDING_PREFAB_FOUNDATION_M", BUILDING_PREFAB_FOUNDATION_M),
        ("BUILDING_PREFAB_FLOOR_M", BUILDING_PREFAB_FLOOR_M),
    ):
        if set(table) != paths:  # pragma: no cover - import-time invariant
            raise RuntimeError(
                f"config.buildings: {name} and BUILDING_PREFAB_GUIDS disagree "
                f"on {sorted(set(table) ^ paths)}"
            )
    for rep, variants in BUILDING_PREFAB_VARIANTS.items():
        if rep not in variants:  # pragma: no cover
            raise RuntimeError(f"config.buildings: {rep} is not among its own variants")
        for path in variants:
            if path not in paths:  # pragma: no cover
                raise RuntimeError(f"config.buildings: variant {path} has no measured row")
            same_size = all(
                abs(a - b) <= BUILDING_VARIANT_SIZE_TOLERANCE_M
                for a, b in zip(BUILDING_PREFAB_FOOTPRINT_M[path], BUILDING_PREFAB_FOOTPRINT_M[rep])
            )
            if (not same_size
                    or len({w > d for w, d in map(BUILDING_PREFAB_FOOTPRINT_M.get, (path, rep))}) > 1
                    or BUILDING_PREFAB_ADDON.get(path) != BUILDING_PREFAB_ADDON.get(rep)):  # pragma: no cover
                raise RuntimeError(
                    f"config.buildings: variant {path} is not the same size "
                    f"and addon as {rep}; it needs its own rung"
                )


# ---------------------------------------------------------------------------
# Military buildings (plan 5 C, issue #572)
# ---------------------------------------------------------------------------
# Rows, ladders and variants live in config.military (measured 2026-12-16,
# tests/fixtures/military_measured.jsonl); services.military retags the
# buildings inside a base (and tagged ones anywhere) "military".
from config.military import (  # noqa: E402
    MILITARY_BUILDING_CLASS as _MIL_CLASS,
    MILITARY_BUILDING_ROWS as _MIL_ROWS,
    MILITARY_BUNKER_DEFAULT as _MIL_BUNKER_DEFAULT,
    MILITARY_BUNKER_LADDER as _MIL_BUNKER_LADDER,
    MILITARY_DEFAULT as _MIL_DEFAULT,
    MILITARY_LADDER as _MIL_LADDER,
    MILITARY_LARGE_STOCK as _MIL_LARGE,
    MILITARY_VARIANTS as _MIL_VARIANTS,
)

for _path, (_guid, _size, _centre, _foundation, _floor) in _MIL_ROWS.items():
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = _MIL_CLASS        # measured
    BUILDING_PREFAB_RELATIVE_Y[_path] = True         # measured
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
    BUILDING_PREFAB_FLOOR_M[_path] = _floor
del _path, _guid, _size, _centre, _foundation, _floor
KNOWN_BUILDING_PREFABS["Building_Military"] = _MIL_DEFAULT
KNOWN_BUILDING_PREFABS["Building_Bunker"] = _MIL_BUNKER_DEFAULT
BUILDING_SIZE_CLASSES["Building_Military"] = _MIL_LADDER
BUILDING_LARGE_STOCK["Building_Military"] = _MIL_LARGE
BUILDING_SIZE_CLASSES["Building_Bunker"] = _MIL_BUNKER_LADDER
BUILDING_PREFAB_VARIANTS.update(_MIL_VARIANTS)
BUILDING_TYPE_CATEGORY["military"] = "Building_Military"
BUILDING_TYPE_CATEGORY["barracks"] = "Building_Military"
BUILDING_TYPE_CATEGORY["bunker"] = "Building_Bunker"


# ---------------------------------------------------------------------------
# Shops, pubs, restaurants, hotels and kiosks (issue #578)
# ---------------------------------------------------------------------------
# Every shop was one ShopModern_E_01, and a building's shop, amenity and
# hotel tags were read only as "commercial". The feature-mapping study
# (docs/plans/feature_mapping/SHOPS_ANALYSIS.md, 2026-12-16) mapped them onto
# the base game's shop houses, pubs, mountain hotel and newspaper booths; the
# owner's decisions the same day: Czech signs are fine, Cyrillic never (the
# ShopModern_USSR_01_* shops, NewspaperBooth_USSR_01_grey and the military
# Cafeteria_* are not used), a shop house on a map with SFP Objects only for a
# building with a shop tag or a shop node (always so here: a group comes only
# from a tag), no interior furniture.
#
# Provenance, Tools and game 1.9.0.42: path and GUID from the game's own
# resourceDatabase.rdb; class, RELATIVE_Y, box, box centre, foundation, floor
# and the door children from the #578 probe (each prefab created at yaw 0 on
# the gate world, nothing saved), run with House_Village_E_1I01,
# House_Town_E_2I01 and ShopModern_E_01 as controls, which came back with
# their catalogued rows. The raw rows are tests/fixtures/shops_578_measured.jsonl
# and test_shops_578.py holds every number here to them. Colour and sign
# variants of one model measured identical.
_SHOP_HOUSE = "Prefabs/Structures/Commercial/Shops/ShopHouse_E_2l01/ShopHouse_E_2I01t_{}.et"
_PUB_1L = "Prefabs/Structures/Commercial/Pubs/PubVillage_E_1L01/PubVillage_E_1L01.et"
_PUB_2L = "Prefabs/Structures/Commercial/Pubs/PubVillage_E_2L01/PubVillage_E_2L01_{}.et"
_HOTEL = "Prefabs/Structures/Services/Hotels/MountainHotel_01/MountainHotel_01_{}.et"
_BOOTH = "Prefabs/Structures/Commercial/Booth/NewspaperBooth_E_01/NewspaperBooth_E_01_{}.et"
_SHOP_MODERN = KNOWN_BUILDING_PREFABS["Building_Commercial"]
_SHOP_HOUSE_ROW = ((12.4, 16.8), (0.04, -0.32), 5.45, 0.20)
_PUB_2L_ROW = ((17.9, 17.0), (-0.55, -1.18), 6.20, 0.00)
_HOTEL_ROW = ((33.1, 18.9), (-3.03, -5.24), 6.01, 0.00)
_BOOTH_ROW = ((4.1, 5.0), (-0.14, -0.14), 1.06, 0.05)
_ROWS_578: dict[str, tuple[str, tuple[tuple[float, float], tuple[float, float], float, float]]] = {
    # path: (GUID, ((width X, depth Z), (box centre x, z), foundation, floor))
    _SHOP_HOUSE.format("foodstore"): ("2F830B9B3A7D4855", _SHOP_HOUSE_ROW),
    _SHOP_HOUSE.format("clothesstore"): ("92E8F78BCF17D93D", _SHOP_HOUSE_ROW),
    _SHOP_HOUSE.format("drugstore"): ("FF48B5059EB0AC65", _SHOP_HOUSE_ROW),
    _SHOP_HOUSE.format("householdwares"): ("F51B9B9BD15BBE64", _SHOP_HOUSE_ROW),
    _SHOP_HOUSE.format("shoestore"): ("7A1C57051B31036D", _SHOP_HOUSE_ROW),
    _PUB_1L: ("DD6953233EB10B88", ((16.5, 13.8), (0.00, 0.00), 5.83, 0.21)),
    _PUB_2L.format("V1"): ("1B68F3EE279C97A1", _PUB_2L_ROW),
    _PUB_2L.format("V2"): ("C7B11EF2ABFDF49F", _PUB_2L_ROW),
    _PUB_2L.format("V3_UCeperu"): ("7BFECEE28B046E72", _PUB_2L_ROW),
    _PUB_2L.format("V4_UGrocha"): ("2727C76FA6C96B21", _PUB_2L_ROW),
    _PUB_2L.format("V5_Mortonka"): ("D13E0BC1C8B07819", _PUB_2L_ROW),
    _PUB_2L.format("V6_Upirata"): ("DA1AA1BD5CBCD864", _PUB_2L_ROW),
    _PUB_2L.format("V8_ProgresBar"): ("965AFAD159CB0C8A", _PUB_2L_ROW),
    _HOTEL.format("green"): ("39FC44E47347DF5D", _HOTEL_ROW),
    _HOTEL.format("red"): ("FC4BFDB06DC30F3F", _HOTEL_ROW),
    _BOOTH.format("grey"): ("DD59BEBA94390C10", _BOOTH_ROW),
    _BOOTH.format("redwhite"): ("B0C7B3A0C937328B", _BOOTH_ROW),
    _BOOTH.format("redyellow"): ("DA33ED8E94FD68DF", _BOOTH_ROW),
}
for _path, (_guid, (_size, _centre, _foundation, _floor)) in _ROWS_578.items():
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = "SCR_DestructibleBuildingEntity"  # measured, all eighteen
    BUILDING_PREFAB_RELATIVE_Y[_path] = True                         # measured, all eighteen
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
    BUILDING_PREFAB_FLOOR_M[_path] = _floor
del _path, _guid, _size, _centre, _foundation, _floor

# One category per kind, so the size rules of a shop (#388, #397, #564) never
# send a pub to the house ladder, and the stats say what was placed.
KNOWN_BUILDING_PREFABS["Building_Shop"] = _SHOP_HOUSE.format("foodstore")
KNOWN_BUILDING_PREFABS["Building_Pub"] = _PUB_1L
KNOWN_BUILDING_PREFABS["Building_Restaurant"] = _PUB_2L.format("V3_UCeperu")
KNOWN_BUILDING_PREFABS["Building_Hotel"] = _HOTEL.format("green")
KNOWN_BUILDING_PREFABS["Building_Kiosk"] = _BOOTH.format("grey")
# A booth services.shops stands on a free-standing kiosk node. Its own type,
# so it gets no yard of asphalt (config.surfaces) as a shop would.
BUILDING_TYPE_CATEGORY["booth"] = "Building_Kiosk"

# Variants by the building's id: the pubs' names (V3 "RESTAURACE" is the
# restaurant's own; V7's green script sign was never read, so it is left
# out), the hotel's two colours, the kiosk's two booths (the red and yellow
# "OBČERSTVENÍ", refreshments, is the snack bar's).
BUILDING_PREFAB_VARIANTS[_PUB_2L.format("V1")] = tuple(
    _PUB_2L.format(v) for v in ("V1", "V2", "V4_UGrocha", "V5_Mortonka", "V6_Upirata", "V8_ProgresBar")
)
BUILDING_PREFAB_VARIANTS[_HOTEL.format("green")] = (_HOTEL.format("green"), _HOTEL.format("red"))
BUILDING_PREFAB_VARIANTS[_BOOTH.format("grey")] = (_BOOTH.format("grey"), _BOOTH.format("redwhite"))

# --- Shop groups ---------------------------------------------------------------
# What a shop sells, from its OSM tags: the study's table (section 3). A group
# with a shop house of its own takes it at shop-house size; the rest (a
# hairdresser, a bank, a plain building=retail) have no group and keep the
# shop rule they had.
SHOP_GROUP_FROM_SHOP: dict[str, str] = {
    **dict.fromkeys((
        "convenience", "greengrocer", "deli", "bakery", "pastry", "butcher", "seafood",
        "health_food", "general", "farm", "confectionery", "chocolate", "beverages",
        "alcohol", "wine",
    ), "food"),
    **dict.fromkeys(("supermarket", "department_store", "mall", "wholesale"), "supermarket"),
    **dict.fromkeys((
        "clothes", "boutique", "fashion_accessories", "bag", "second_hand", "charity", "fabric",
    ), "clothes"),
    "shoes": "shoes",
    **dict.fromkeys(("chemist", "cosmetics", "perfumery", "medical_supply"), "drugstore"),
    **dict.fromkeys((
        "hardware", "doityourself", "houseware", "furniture", "interior_decoration",
        "electronics", "variety_store", "garden_centre", "paint", "trade",
    ), "household"),
    **dict.fromkeys(("kiosk", "newsagent", "tobacco", "lottery"), "kiosk"),
}
SHOP_GROUP_FROM_AMENITY: dict[str, str] = {
    "pharmacy": "drugstore",
    "pub": "pub",
    "bar": "pub",
    "restaurant": "restaurant",
    "cafe": "restaurant",
    "fast_food": "snack",
    "ice_cream": "snack",
}
SHOP_GROUP_FROM_BUILDING: dict[str, str] = {
    "supermarket": "supermarket",
    "kiosk": "kiosk",
    "hotel": "hotel",
    "pub": "pub",                    # #880
    "restaurant": "restaurant",
}


def shop_group_of(tags: dict) -> str | None:
    """The shop group of a building or a node from its OSM tags
    (``building`` or ``building_type``, ``tourism``, ``amenity``, ``shop``),
    the building's own kind first. None for anything else."""
    building = str(tags.get("building_type") or tags.get("building") or "")
    if building in SHOP_GROUP_FROM_BUILDING:
        return SHOP_GROUP_FROM_BUILDING[building]
    if tags.get("tourism") == "hotel":
        return "hotel"
    group = SHOP_GROUP_FROM_AMENITY.get(str(tags.get("amenity") or ""))
    if group:
        return group
    return SHOP_GROUP_FROM_SHOP.get(str(tags.get("shop") or ""))


# group -> the shop house that sells it.
SHOP_HOUSE_FOR_GROUP: dict[str, str] = {
    "food": _SHOP_HOUSE.format("foodstore"),
    "supermarket": _SHOP_HOUSE.format("foodstore"),
    "clothes": _SHOP_HOUSE.format("clothesstore"),
    "shoes": _SHOP_HOUSE.format("shoestore"),
    "drugstore": _SHOP_HOUSE.format("drugstore"),
    "household": _SHOP_HOUSE.format("householdwares"),
}
# A shop node inside a building names its shop; one per building, the first
# group in this order (the study's: food, pharmacy, clothes, home, shoes, pub).
SHOP_NODE_PRIORITY: tuple[str, ...] = (
    "food", "supermarket", "drugstore", "clothes", "household", "shoes", "pub", "restaurant",
)
# Groups a node lends its building. A kiosk or snack bar node inside a
# building is a counter in it, and the hotel is taken from outlines only.
SHOP_NODE_GROUPS: frozenset[str] = frozenset(SHOP_NODE_PRIORITY)
# Groups a kiosk booth stands for, from an outline or a free-standing node.
SHOP_BOOTH_FOR_GROUP: dict[str, str] = {
    "kiosk": _BOOTH.format("grey"),
    "snack": _BOOTH.format("redyellow"),
}

# --- Size bands ---------------------------------------------------------------
# By box area, as every ladder (#214): a model from half its own box, and up
# to the geometric mean with the next model or twice its box.
#   shop house 208 m²: 104 | sqrt(208 * 483) = 317 m², then ShopModern_E_01
#     to 966 m² (#397) and a hall above (#564, owner's decision A);
#   pubs 228 / 304 m²: 114 | 609 m²; the restaurant the same;
#   hotel 626 m²: 313 | 1251 m²;  booth 20.5 m²: 10 | 41 m².
# Outside its band a building keeps the rule it had, which for one tagged as
# a shop is the shop's own (ShopModern_E_01, small ones the generic ladder).


def _band(low_path: str, high_path: str | None = None) -> tuple[float, float]:
    low = BUILDING_PREFAB_FOOTPRINT_M[low_path][0] * BUILDING_PREFAB_FOOTPRINT_M[low_path][1]
    if high_path is None:
        return round(0.5 * low, 1), round(2.0 * low, 1)
    high = BUILDING_PREFAB_FOOTPRINT_M[high_path][0] * BUILDING_PREFAB_FOOTPRINT_M[high_path][1]
    return round(0.5 * low, 1), round(math.sqrt(low * high), 1)


SHOP_HOUSE_BAND_M2 = _band(_SHOP_HOUSE.format("foodstore"), _SHOP_MODERN)
SHOP_PUB_BAND_M2 = (_band(_PUB_1L)[0], _band(_PUB_2L.format("V1"))[1])
SHOP_HOTEL_BAND_M2 = _band(_HOTEL.format("green"))
SHOP_BOOTH_BAND_M2 = _band(_BOOTH.format("grey"))
# The building categories a shop group may change: what its type gives before
# any size rule. Never a public building, a church, a hall, an apartment
# block (no model has a shop on the ground floor of a block of flats), the
# military's or an airfield's buildings. A booth may also stand for a small
# outbuilding (Lantmäteriet's Övrig byggnad holds the kiosks).
SHOP_CATEGORIES: frozenset[str] = frozenset({
    "Building_Generic", "Building_House", "Building_Residential", "Building_Commercial",
})
SHOP_BOOTH_CATEGORIES: frozenset[str] = SHOP_CATEGORIES | {"Building_Outbuilding", "Building_Kiosk"}


def _in_band(size: float, band: tuple[float, float]) -> bool:
    return band[0] <= size <= band[1]


def shop_choice(group: str | None, category: str | None, footprint_bbox_m2: float,
                footprint_sides: tuple[float, float] | None = None,
                variant_key: object = None, from_node: bool = False,
                pack: str | Sequence[str] | None = None,
                ) -> tuple[str, str] | None:
    """``(category, prefab)`` for a building of shop ``group`` whose type
    gives ``category`` and whose box is ``footprint_bbox_m2`` (#578), or None
    to keep the rule it had. ``from_node``: the group comes from a shop node
    inside the building, which only swaps a shop house or a pub, at their
    size. ``variant_key`` (the OSM id) picks a pub's name, the hotel's colour
    and the kiosk's booth. ``pack``'s own shops come first
    (``PACK_SHOP_PREFABS``, #766)."""
    try:
        size = float(footprint_bbox_m2)
    except (TypeError, ValueError):
        return None
    if not group or not math.isfinite(size) or size <= 0:
        return None
    if from_node and group not in SHOP_NODE_GROUPS:
        return None
    for key in pack_keys(pack):
        own = PACK_SHOP_PREFABS.get(key, {}).get(group)
        allowed = SHOP_BOOTH_CATEGORIES if group in SHOP_BOOTH_FOR_GROUP else SHOP_CATEGORIES
        # A food shop's point in a large building is a corner of it; only a
        # supermarket's names the whole.
        corner = from_node and group == "food"
        if own and not corner and category in allowed and _in_band(size, own[2]):
            return own[0], building_variant(own[1], variant_key)
    if group in SHOP_BOOTH_FOR_GROUP:
        if category in SHOP_BOOTH_CATEGORIES and _in_band(size, SHOP_BOOTH_BAND_M2):
            return "Building_Kiosk", building_variant(SHOP_BOOTH_FOR_GROUP[group], variant_key)
        return None
    if category not in SHOP_CATEGORIES:
        return None
    if group in SHOP_HOUSE_FOR_GROUP:
        if _in_band(size, SHOP_HOUSE_BAND_M2):
            return "Building_Shop", SHOP_HOUSE_FOR_GROUP[group]
        return None
    if group in ("pub", "restaurant"):
        if not _in_band(size, SHOP_PUB_BAND_M2):
            return None
        if group == "restaurant":
            return "Building_Restaurant", KNOWN_BUILDING_PREFABS["Building_Restaurant"]
        # The one-storey pub or the two-storey one, by shape (#293).
        pub = _pick_large((_PUB_1L, _PUB_2L.format("V1")), size, footprint_sides)
        return "Building_Pub", building_variant(pub, variant_key)
    if group == "hotel" and _in_band(size, SHOP_HOTEL_BAND_M2):
        return "Building_Hotel", building_variant(_HOTEL.format("green"), variant_key)
    return None


# A free-standing kiosk or snack-bar node (not in a building outline) gets a
# booth on the node when it has room: its box keeps this far from every
# building outline and from the edge of every road as built. A booth closer
# to a road than that is moved straight away from it, up to
# SHOP_BOOTH_MAX_SHIFT_M; one that still has no room is left out.
SHOP_BOOTH_CLEAR_M = 0.5
SHOP_BOOTH_MAX_SHIFT_M = 3.0

# Entrances (#542): the side the shop's front faces, turned to its road. All
# of them have steps or stand at ground level, so none is set into the
# ground (#541). Measured by the #578 probe's door children (door leaves
# 2.4-2.6 m tall, 1.3-1.6 m wide, standing in an outside wall) and, for the
# side, seen in the study's pictures:
#   ShopModern_E_01     the double door (sill 0.00) and the porch with its
#       two flights of steps, +Z; a single back door with steps on -Z
#   ShopHouse_E_2I01t_* the shop window and the double door (sill 0.21) with
#       its steps on the +Z gable (12.4 m); a back door (0.20) on -Z. The
#       four variants have the foodstore's door and steps children at the
#       same places (the probe's rows)
#   PubVillage_E_1L01   two doors (0.20) with steps on +Z, none elsewhere
#   PubVillage_E_2L01_* the door (0.00) with steps on its -Z long side, the
#       sign's side; a second door with steps on the +X side
#   NewspaperBooth_E_01 the glazed counter is its -X side (panes 1.23-2.23 m
#       up along the whole side), its door (0.05, no steps: a step up) is
#       round the corner on +Z: the counter faces the road
# The mountain hotel is an L with three outside doors, each with its steps
# (+Z, and the two wings' ends): no one front, no row here.
BUILDING_PREFAB_ENTRANCE.update({
    _SHOP_MODERN: (0.0, 0.00, True),
    **{_SHOP_HOUSE.format(v): (0.0, 0.21, True)
       for v in ("foodstore", "clothesstore", "drugstore", "householdwares", "shoestore")},
    _PUB_1L: (0.0, 0.20, True),
    **{_PUB_2L.format(v): (180.0, 0.00, True)
       for v in ("V1", "V2", "V3_UCeperu", "V4_UGrocha", "V5_Mortonka", "V6_Upirata", "V8_ProgresBar")},
    **{_BOOTH.format(v): (270.0, 0.05, False) for v in ("grey", "redwhite", "redyellow")},
})


# ---------------------------------------------------------------------------
# Object pack: Swedish Objects (issue #766)
# ---------------------------------------------------------------------------
# The measured rows live in config.scandi_objects; here is what each category
# and size gets on a map with the pack. It is the first pack on Scandinavian
# maps, SFP Objects the second (config.object_packs), merged by
# building_catalogue. A base game prefab stays on a ladder where the pack has
# nothing of that size (the wayside chapel and the large church, a small
# school, a small barn, a small works).
from config import scandi_objects as _so  # noqa: E402

for _path, (_guid, _size, _centre, _foundation, _floor) in _so.ROWS.items():
    BUILDING_PREFAB_GUIDS[_path] = _guid
    BUILDING_PREFAB_CLASS[_path] = _so.BUILDING_CLASS
    BUILDING_PREFAB_RELATIVE_Y[_path] = _path not in _so.ABSOLUTE_Y
    BUILDING_PREFAB_FOOTPRINT_M[_path] = _size
    BUILDING_PREFAB_CENTRE_M[_path] = _centre
    BUILDING_PREFAB_FOUNDATION_M[_path] = _foundation
    BUILDING_PREFAB_FLOOR_M[_path] = _floor
    BUILDING_PREFAB_ADDON[_path] = _so.SCANDI_PACK_KEY
del _path, _guid, _size, _centre, _foundation, _floor

# The sill is the floor. Unknown steps count as steps: never set into the
# ground on a guess (config.scandi_objects).
BUILDING_PREFAB_ENTRANCE.update({
    path: (front, BUILDING_PREFAB_FLOOR_M[path], steps is not False)
    for path, (front, steps) in _so.FRONTS.items()
})
CHURCH_TOWER_LOCAL_BEARING.update(_so.CHURCH_TOWER_BEARING)

# Categories of a building type that only a pack tells apart. The base game's
# prefabs here are what a plot too steep for the pack's gets
# (services.building_pads.base_fallback).
KNOWN_BUILDING_PREFABS["Building_Carport"] = _GARAGE
KNOWN_BUILDING_PREFABS["Building_Hut"] = _VILLAGE_HOUSE
KNOWN_BUILDING_PREFABS["Building_Toilet"] = _SHED
KNOWN_BUILDING_PREFABS["Building_Boathouse"] = _SHED
KNOWN_BUILDING_PREFABS["Building_Station"] = _MUNICIPAL.format("")
# A small station is sized like any other small public building (#388).
BUILDING_SMALL_PUBLIC_CATEGORIES = BUILDING_SMALL_PUBLIC_CATEGORIES | {"Building_Station"}

# pack -> building type -> category, over BUILDING_TYPE_CATEGORY.
PACK_BUILDING_TYPE_CATEGORY: dict[str, dict[str, str]] = {
    _so.SCANDI_PACK_KEY: {
        "carport": "Building_Carport",
        "hut": "Building_Hut",
        "toilets": "Building_Toilet",
        "boathouse": "Building_Boathouse",
        "train_station": "Building_Station",
    },
}
# Types whose pack prefab has one size: a building larger than this is not
# one, and keeps the rule it had (a long carport row is skipped, a public
# toilet block is a generic building). An outhouse up to twice its box, a
# carport up to a double one.
PACK_BUILDING_TYPE_MAX_M2: dict[str, float] = {
    "toilets": 2.0 * 2.0 * 2.4,
    "carport": 2.0 * 4.2 * 6.6,
}


def building_type_category(building_type: str, footprint_bbox_m2: float = 0.0,
                           pack: str | Sequence[str] | None = None) -> str | None:
    """The prefab category of a building type of this size: the first of
    ``pack``'s own (``PACK_BUILDING_TYPE_CATEGORY``), else
    ``BUILDING_TYPE_CATEGORY``. None for a type that gets no building
    (``BUILDING_SKIP_TYPES``, ``BUILDING_SKIP_REASONS``)."""
    limit = PACK_BUILDING_TYPE_MAX_M2.get(building_type)
    if limit is None or 0 < footprint_bbox_m2 <= limit:
        for key in pack_keys(pack):
            category = PACK_BUILDING_TYPE_CATEGORY.get(key, {}).get(building_type)
            if category:
                return category
    if building_type in BUILDING_SKIP_TYPES or building_type in BUILDING_SKIP_REASONS:
        return None
    return BUILDING_TYPE_CATEGORY.get(building_type, "Building_Generic")


# Box areas, m²: shed 9 | cabin 16 | wood shed 27 | carport 28 | garage 49 |
# cottage 96 | villa 223 | flats 338 | farmhouse 343 | church 346 |
# cowshed 405 | grocery 450 | station 664 | machine hall 793 | school 950 |
# factory 1030. Cuts between neighbours are geometric means, as before.
PACK_BUILDING_PREFABS[_so.SCANDI_PACK_KEY] = {
    "Building_House": _so.COTTAGE,
    "Building_Residential": _so.VILLA_BRICK,
    "Building_Generic": _so.COTTAGE,
    "Building_Farmhouse": _so.FARMHOUSE,
    "Building_Apartments": _so.FLATS,
    "Building_Garage": _so.GARAGE_WHITE,
    "Building_Carport": _so.CARPORT,
    "Building_Shed": _so.SHED,
    "Building_Hut": _so.CABIN,
    "Building_Toilet": _so.OUTHOUSE,
    "Building_Boathouse": _so.BOATHOUSE_RED,
    "Building_Outbuilding": _so.GARAGE_WHITE,
    "Building_Barn": _so.COWSHED,
    "Building_Industrial": KNOWN_BUILDING_PREFABS["Building_Industrial"],
    "Building_Church": _so.CHURCH,
    "Building_School": _so.SCHOOL,
    "Building_Station": _so.STATION,
    "Building_Service": _TRANSFORMER_KIOSK,
}
PACK_BUILDING_SIZE_CLASSES[_so.SCANDI_PACK_KEY] = {
    "Building_Generic": (_so.SHED, _so.COTTAGE, _so.VILLA_BRICK),
    "Building_House": (_so.COTTAGE, _so.VILLA_BRICK),
    "Building_Residential": (_so.COTTAGE, _so.VILLA_BRICK),
    "Building_Farmhouse": (_so.COTTAGE, _so.FARMHOUSE),
    # A small block of flats is a villa, as in the base catalogue.
    "Building_Apartments": (_so.VILLA_BRICK, _so.FLATS),
    "Building_Shed": (_so.SHED, _so.CABIN, _so.WOOD_SHED),
    "Building_Hut": (_so.CABIN, _so.COTTAGE),
    "Building_Boathouse": (_so.CABIN, _so.BOATHOUSE_RED, _BARN),
    "Building_Outbuilding": (_so.SHED, _so.CABIN, _so.WOOD_SHED, _so.GARAGE_WHITE, _BARN),
    "Building_Barn": (_BARN, _so.COWSHED, _so.HALL_RED),
    "Building_Industrial": (KNOWN_BUILDING_PREFABS["Building_Industrial"],),
    "Building_Church": (_CHAPEL.format("white"), _so.CHURCH, _CHURCH.format("white")),
    "Building_School": (_MUNICIPAL.format("_school"), _so.SCHOOL),
    "Building_Station": (_MUNICIPAL.format(""), _so.STATION),
    "Building_Service": (_TRANSFORMER_KIOSK, _so.GARAGE_WHITE, _BARN),
}
PACK_BUILDING_LARGE_STOCK[_so.SCANDI_PACK_KEY] = {
    "Building_Generic": (_so.COWSHED, _so.HALL_RED, _so.FACTORY, _COWSHED_LONG),
    "Building_Outbuilding": (_so.COWSHED, _so.HALL_RED, _COWSHED_LONG),
    # No farm building stands for a works.
    "Building_Industrial": (_so.HALL_GREY, _so.FACTORY),
}
BUILDING_PREFAB_VARIANTS.update({
    _so.VILLA_BRICK: (_so.VILLA_BRICK, _so.VILLA_BRICK, _so.VILLA_BROWN, _so.VILLA_YELLOW),
    _so.GARAGE_WHITE: (_so.GARAGE_WHITE, _so.GARAGE_YELLOW),
    _so.SHED: (_so.SHED, _so.SHED_SMALL),
    _so.BOATHOUSE_RED: (_so.BOATHOUSE_RED, _so.BOATHOUSE_RED, _so.BOATHOUSE_YELLOW,
                        _so.BOATHOUSE_GREY, _so.BOATHOUSE_WHITE),
    _so.STATION: (_so.STATION, _so.STATION_RED),
})

# What a pack building becomes when its plot is too steep to level, where the
# base game's own choice for the footprint is not it. The overlap pass keeps
# room for both (services.building_overlap), and the choice for the cowshed's
# footprint is CowShed_E_01_short, 46.7 m long: it would clear a farmyard.
# Likewise a cabin's is the shed, not the village house a hut would be; it
# stands deeper than the shed, so it is in fact never swapped.
PACK_SLOPE_FALLBACK: dict[str, str] = {_so.COWSHED: _BARN, _so.CABIN: _SHED}

# pack -> shop group -> (category, prefab, size band) before the base game's
# shop houses (shop_choice). A grocery from the foodstore's size up to twice
# its own box; the smaller ones stay ShopHouse_E_2I01t_foodstore.
_GROCERY_BAND_M2 = (_band(_SHOP_HOUSE.format("foodstore"), _so.GROCERY)[1], _band(_so.GROCERY)[1])
PACK_SHOP_PREFABS: dict[str, dict[str, tuple[str, str, tuple[float, float]]]] = {
    _so.SCANDI_PACK_KEY: {
        "food": ("Building_Commercial", _so.GROCERY, _GROCERY_BAND_M2),
        "supermarket": ("Building_Commercial", _so.GROCERY, _GROCERY_BAND_M2),
        "kiosk": ("Building_Kiosk", _so.KIOSK, _band(_so.KIOSK)),
        "snack": ("Building_Kiosk", _so.KIOSK, _band(_so.KIOSK)),
        # Given by services.fuel_stations to the shop of an amenity=fuel.
        "fuel": ("Building_Commercial", _so.FUEL_SHOP, _band(_so.FUEL_SHOP)),
    },
}


def booth_prefab(pack: str | Sequence[str] | None = None) -> str:
    """The booth a free-standing kiosk or snack-bar node gets."""
    for key in pack_keys(pack):
        if "kiosk" in PACK_SHOP_PREFABS.get(key, {}):
            return PACK_SHOP_PREFABS[key]["kiosk"][1]
    return KNOWN_BUILDING_PREFABS["Building_Kiosk"]


# pack -> (prefab, metres along the row): a terrace drawn as one prefab of
# several homes. SO_Radhus_4 is four homes of 6.60 m. Laid at its box width,
# so two of them stand 1 m apart at the gables: any closer and the boxes
# share more than BUILDING_OVERLAP_MAX_SHARE and one would be dropped.
PACK_TERRACE_ROW: dict[str, tuple[str, float]] = {
    _so.SCANDI_PACK_KEY: (_so.TERRACE, _so.ROWS[_so.TERRACE][1][0]),
}


def pack_terrace_row(building_type: str | None, along_m: float,
                     pack: str | Sequence[str] | None = None) -> tuple[str, int, float] | None:
    """``(prefab, n, pitch)`` of the pack's own row for a terrace ``along_m``
    long, or None when no pack has one or not even one fits
    (TERRACE_ROW_END_SLACK_M): the base game's row houses then stand."""
    if building_type not in TERRACE_ROW_TYPES or not math.isfinite(along_m):
        return None
    for key in pack_keys(pack):
        if key in PACK_TERRACE_ROW:
            prefab, pitch = PACK_TERRACE_ROW[key]
            n = int(math.floor((along_m + TERRACE_ROW_END_SLACK_M) / pitch + 1e-9))
            return (prefab, n, pitch) if n else None
    return None


_missing_categories = sorted(set(BUILDING_TYPE_CATEGORY.values()) - set(KNOWN_BUILDING_PREFABS))
if _missing_categories:  # pragma: no cover - import-time invariant
    # A building type mapped to a category with no prefab is dropped by the
    # emitter without a word: #388 would have done that to every farm.
    raise RuntimeError(
        f"config.buildings: BUILDING_TYPE_CATEGORY names {_missing_categories}, "
        "which have no KNOWN_BUILDING_PREFABS entry"
    )
del _missing_categories

_check_measured_rows()
if not (0.9 * BUILDING_PREFAB_FOOTPRINT_M[TERRACE_ROW_PREFABS[0]][0] < TERRACE_ROW_PITCH_M
        <= BUILDING_PREFAB_FOOTPRINT_M[TERRACE_ROW_PREFABS[0]][0]):  # pragma: no cover
    raise RuntimeError("config.buildings: TERRACE_ROW_PITCH_M is not a row house's width")


def _check_size_classes(pack: str | Sequence[str] | None = None) -> None:
    """Import-time invariant: a size class may only offer a prefab that is
    measured, has a verified GUID, and includes its category's own default
    (so the tag's prefab is always still reachable). Checked for the base
    catalogue and for every pack's."""
    KNOWN_BUILDING_PREFABS, BUILDING_SIZE_CLASSES, BUILDING_LARGE_STOCK = (
        building_catalogue(pack)
    )
    for path in KNOWN_BUILDING_PREFABS.values():
        owner = BUILDING_PREFAB_ADDON.get(path)
        if path not in BUILDING_PREFAB_GUIDS or owner not in (None, *pack_keys(pack)):  # pragma: no cover
            raise RuntimeError(
                f"config.buildings: catalogue {pack!r} names {path}, which "
                "has no measured row or belongs to another addon"
            )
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


def prefab_footprint_m2(path: str) -> float | None:
    """Measured bounding-box area of a catalogued prefab, or ``None``."""
    size = BUILDING_PREFAB_FOOTPRINT_M.get(path)
    if not size:
        return None
    return size[0] * size[1]


_check_size_classes()
for _pack in PACK_BUILDING_PREFABS:
    _check_size_classes(_pack)
del _pack
_check_size_classes(tuple(PACK_BUILDING_PREFABS))
_check_size_classes(tuple(reversed(PACK_BUILDING_PREFABS)))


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
    pack: str | Sequence[str] | None = None,
    variant_key: object = None,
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

    ``pack`` (a ``config.object_packs`` key, or several in order) selects
    that pack's catalogue over the base game's (#309, #766). ``variant_key`` (the building's OSM id)
    then picks one of the chosen model's colour variants, the same one every
    run; without it the catalogued member itself is returned.
    """
    return building_variant(
        _select_catalogued(category, footprint_m2, footprint_sides, pack),
        variant_key,
    )


def _select_catalogued(
    category: str | None,
    footprint_m2: float | None,
    footprint_sides: tuple[float, float] | None,
    pack: str | Sequence[str] | None,
) -> str | None:
    known, ladders, large = building_catalogue(pack)
    default = known.get(category) if category else None
    if default is None:
        return None
    shape_stock = BUILDING_SHAPE_STOCK.get(category or "")
    if shape_stock and footprint_sides:
        try:
            size = float(footprint_m2)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(size) or size <= 0:
            return default
        return _pick_large(shape_stock, size, footprint_sides)
    ladder = ladders.get(category or "")
    if not ladder:
        return default
    try:
        size = float(footprint_m2)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(size) or size <= 0:
        return default
    group = large.get(category or "", ())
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


# #542: a house turns its entrance to its road only when the road is clearly
# on that side: the angle between the entrance side and the way to the road
# must be under this. A road off the gable of a house whose door is on a
# long side is the same distance from both long sides, and either turn is
# as good; the house then keeps the yaw it had.
BUILDING_FRONT_MAX_MISS_DEG = 75.0
# The access road counts within this distance of the house's box centre
# (config.gardens.GARDEN_ROAD_REACH_M, so the gate and the door look for
# their road equally far).
BUILDING_FRONT_ROAD_REACH_M = 150.0


def building_front_yaw(path: str | None, yaw_deg: float,
                       road_bearing_deg: float | None) -> float:
    """Of ``yaw_deg`` and its half turn, the one that turns ``path``'s
    entrance (``BUILDING_PREFAB_ENTRANCE``) towards ``road_bearing_deg``, the
    compass bearing from the house to its road (#542). A half turn keeps the
    box on the OSM outline. ``yaw_deg`` unchanged for a prefab with no
    measured entrance, no bearing, or a road that neither turn faces within
    ``BUILDING_FRONT_MAX_MISS_DEG``."""
    entrance = BUILDING_PREFAB_ENTRANCE.get(path or "")
    if entrance is None or road_bearing_deg is None:
        return yaw_deg

    def miss(yaw: float) -> float:
        d = (yaw + entrance[0] - float(road_bearing_deg)) % 360.0
        return min(d, 360.0 - d)

    turned = round((float(yaw_deg) + 180.0) % 360.0, 2)
    best = min((float(yaw_deg), turned), key=miss)
    if miss(best) >= BUILDING_FRONT_MAX_MISS_DEG:
        return yaw_deg
    return best


# #588: a shop house (ShopHouse_E_2I01t_*) has its shop front on the 12.4 m
# gable, its short end, and the #542 half turn can only swap one gable for
# the other. So it is chosen only for an outline whose gable faces its road:
# the angle between the front, turned the better way, and the way to the
# road must be under this. 45 degrees is "the road is off the short side,
# not off a long one"; a gable up to 75 degrees off (the #542 limit) would
# still pass for a long side to the street. An outline that misses, or has
# no road within BUILDING_FRONT_ROAD_REACH_M, keeps the rule it had before
# #578 (ShopModern_E_01 and the generic ladder).
SHOP_HOUSE_FRONT_MAX_MISS_DEG = 45.0


def front_miss_deg(path: str | None, box_bearing_deg: float,
                   road_bearing_deg: float | None) -> float | None:
    """How far, in degrees, ``path``'s entrance (``BUILDING_PREFAB_ENTRANCE``)
    misses ``road_bearing_deg`` once it is laid along a box whose long side
    has compass bearing ``box_bearing_deg`` (``building_yaw_deg``) and given
    the better of the two half-turn yaws (``building_front_yaw``). None for
    a prefab with no measured entrance or no road bearing."""
    entrance = BUILDING_PREFAB_ENTRANCE.get(path or "")
    if entrance is None or road_bearing_deg is None:
        return None
    yaw = building_yaw_deg(path, box_bearing_deg)

    def miss(y: float) -> float:
        d = (y + entrance[0] - float(road_bearing_deg)) % 360.0
        return min(d, 360.0 - d)

    return round(min(miss(yaw), miss(yaw + 180.0)), 2)


def shop_house_faces_road(path: str | None, box_bearing_deg: float,
                          road_bearing_deg: float | None) -> bool:
    """#588: whether shop house ``path`` on a box of long-side bearing
    ``box_bearing_deg`` can turn its front to a road at ``road_bearing_deg``
    within ``SHOP_HOUSE_FRONT_MAX_MISS_DEG``. False without a road."""
    miss = front_miss_deg(path, box_bearing_deg, road_bearing_deg)
    return miss is not None and miss < SHOP_HOUSE_FRONT_MAX_MISS_DEG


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
    # The class is measured per path (`_check_measured_rows`); there is no
    # default, because the SFP pack alone has two building classes.
    return BUILDING_PREFAB_CLASS[path], guid


def validate_building_prefab(category: str | None,
                             pack: str | Sequence[str] | None = None) -> str | None:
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
    return building_catalogue(pack)[0].get(category)
