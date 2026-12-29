"""Street lights, farm yard lights and guard rails along dual carriageways (#467).

Constants only; the layout is ``services.street_lights`` (lamps) and
``services.barriers.plan_carriageway_rails`` (rails).

Measured on Everon and Arland (2026-12-13, offline: the #428 census of every
placed structure, 1.9.0.42, against the road centre lines of the #336
crossing survey; ``output/tmp/467/survey.py``, ``rows.py``, ``farms.py``):

* 625 lamps on Everon, 59 on Arland, all ``LampStreet_E_0x``. In rows of
  three or more along one road and side (235 on Everon), the spacing is
  33.6 m (p25 25.5, p75 41.7): the short E_01 poles 26-33 m, the tall E_02
  and E_03 37-38 m. The pole stands 0.6-1.4 m outside the road's edge
  (median by prefab). The E_02/E_03 arm reaches along the prefab's local +Z
  and points at the road (cos 1.00). Lamps mostly stand on one side: the
  next lamp along a road is on the same side 239 times, the other side 61.
* The short E_01 poles (4 m and 6 m) light the village streets and lanes
  (cobblestone, dirt, the narrower asphalt); E_02 (8 m) and E_03 (11 m) the
  through roads.
* Farms: 25 of Everon's 37 farmhouses have no lamp within 40 m, and the
  lamps near the others stand 0-8 m from a road centre: they are the
  passing street's lamps. Vanilla has no yard light and no lamp at a
  driveway's road end, so the yard light (owner, 2026-12-13) is ours, at
  the farmyard end only, on the short village pole.
* Guard rails: 1 305 CrashBarrier_01 pieces on Everon (130 runs, 7.8 km),
  1.8 m (median) outside the edge of the main asphalt roads. Neither
  Everon nor Arland has a dual carriageway (one pair of parallel asphalt
  roads on Everon, two roads converging at a junction), so vanilla gives
  no median rail to copy: none is laid (the issue: "the median where
  vanilla does so").

Paths and GUIDs from the game's resourceDatabase.rdb (1.9.0.42), and the
same as the census read from the placed lamps. Every lamp is a
``GenericEntity`` from ``Prefabs/Structures/Core/Lamps_Base.et``, whose
``Flags 0x80403`` include RELATIVE_Y (as the power poles, config.power_lines):
the layer writes y 0, the height above the ground.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LampPrefab:
    key: str
    path: str
    guid: str
    spacing_m: float
    cls: str = "GenericEntity"

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


_L = "Prefabs/Structures/Infrastructure/Lamps/"
# Spacing: vanilla's rows stand 26 m (E_01_4m) and 36 m (E_02/E_03)
# apart. The owner first wanted towns sparser, "about half" (2026-12-13,
# factor 2.0); after the 2026-12-17 E2E test they want twice as many lamps,
# so the spacing is halved back to vanilla's (factor 1.0). LAMP_MIN_GAP_M
# (12 m) stays below the shortest spacing, so the count doubles. The yard
# light's spacing is unused: one or two per farm.
LAMP_SPACING_FACTOR = 1.0
LAMP_VILLAGE = LampPrefab("LampStreet_E_01_4m", _L + "LampStreet_E_01/LampStreet_E_01_4m.et", "E021E2FFF02ADF0C", 26.0 * LAMP_SPACING_FACTOR)
LAMP_YARD = LampPrefab("LampStreet_E_01_6m", _L + "LampStreet_E_01/LampStreet_E_01_6m.et", "0E3533EE196F01EC", 32.0)
LAMP_STREET = LampPrefab("LampStreet_E_02_single", _L + "LampStreet_E_02/LampStreet_E_02_single.et", "B9003EF716A534D4", 36.0 * LAMP_SPACING_FACTOR)
LAMP_MAIN = LampPrefab("LampStreet_E_03_single", _L + "LampStreet_E_03/LampStreet_E_03_single.et", "614C7CCF23A6FB40", 36.0 * LAMP_SPACING_FACTOR)
LAMP_PREFABS: tuple[LampPrefab, ...] = (LAMP_VILLAGE, LAMP_YARD, LAMP_STREET, LAMP_MAIN)
# All four are RELATIVE_Y (Lamps_Base.et, Flags 0x80403).
LAMP_RELATIVE_Y = True
# The lamp's arm reaches along its local +Z: the layer turns +Z at the road.
LAMP_ARM_LOCAL_Z = +1

# Which lamp a road gets, by OSM class. Village streets the short pole, the
# through roads the tall ones (vanilla: E_01 on the narrow streets, E_02 on
# 8 m roads, E_03 on the widest).
LAMP_BY_CLASS: dict[str, LampPrefab] = {
    "living_street": LAMP_VILLAGE,
    "residential": LAMP_VILLAGE,
    "service": LAMP_VILLAGE,
    "unclassified": LAMP_STREET,
    "tertiary": LAMP_STREET,
    "secondary": LAMP_STREET,
    "primary": LAMP_MAIN,
    "trunk": LAMP_MAIN,
    "motorway": LAMP_MAIN,
    # #637 (owner, 2026-12-19): a foot or cycle path tagged lit=yes gets the
    # short village lamp. Lit by the tag only: these classes are not in
    # LIT_CLASSES, so no house lights one.
    "cycleway": LAMP_VILLAGE,
    "footway": LAMP_VILLAGE,
    "path": LAMP_VILLAGE,
}
# #637: a lit path beside a lit road shares the road's lamps. Where a lit
# stretch of a road (any class not listed here) runs within
# LAMP_PATH_SHARE_ROAD_M of the path's centre line, the path gets none of
# its own; what is left of the path's lit stretch is lit when it is at least
# one lamp spacing long. 15 m: the distance within which the issue counted a
# path as running beside a road.
LAMP_SHARING_CLASSES: frozenset = frozenset({"cycleway", "footway", "path"})
LAMP_PATH_SHARE_ROAD_M = 15.0

# --- Which roads are lit ------------------------------------------------------

# Lit where the houses are: a station on one of these roads is lit when
# enough dwellings stand along it, or it lies in residential land use, or
# OSM says lit=yes. lit=no is never lit.
LIT_CLASSES: frozenset = frozenset({
    "living_street", "residential", "unclassified", "tertiary", "secondary",
    "primary", "trunk",
})
# These only where OSM says lit=yes: a driveway or a motorway is not lit for
# the houses beside it.
LIT_TAG_ONLY_CLASSES: frozenset = frozenset({"service", "motorway"})
# building_type values that count as a dwelling (feature_extractor; OSM and
# Lantmäteriet's Bostad). Outbuildings, sheds and garages do not: a farm's
# barns are not a village.
DWELLING_TYPES: frozenset = frozenset({
    "house", "detached", "residential", "apartments", "semidetached_house",
    "terrace", "bungalow", "farm", "dormitory", "villa",
})
# A dwelling counts for a station when it stands this close to the road's
# centre line ...
LIT_DWELLING_REACH_M = 40.0
# ... and within this distance along the road either way of it ...
LIT_WINDOW_M = 60.0
# ... and the station is lit with at least this many.
LIT_MIN_DWELLINGS = 4
# The buildings that make a street a lit one: the dwellings and a town's
# other buildings (shops, offices, schools, public buildings), not its
# garages, sheds and barns, nor OSM's untyped building=yes (as often a barn
# as a house).
LIT_BUILDING_TYPES: frozenset = DWELLING_TYPES | frozenset({
    "retail", "commercial", "office", "civic", "public", "school", "kindergarten",
    "hotel", "townhall", "hospital", "church", "university", "fire_station",
    # #564: types that now have their own row; a cabin, a hut or an
    # allotment house does not light a road.
    "cathedral", "supermarket", "kiosk", "train_station",
    "police", "courthouse", "library", "community_centre", "post_office",
    "clinic", "doctors",
    # #880
    "religious", "pub", "restaurant",
})
# A residential or living street is a street with housing: two such
# buildings within the window light it. The other classes need
# LIT_MIN_DWELLINGS: a village's through road, not the farms along a
# country road (Lillehammer: a 3 km rural road tagged residential stays
# dark between its houses).
LIT_STREET_CLASSES: frozenset = frozenset({"residential", "living_street"})
LIT_STREET_MIN_DWELLINGS = 2
# Land use that lights its roads whatever the count.
LIT_LAND_USE: frozenset = frozenset({"residential", "commercial", "retail"})
# Lit stations are this far apart along a road; a lit stretch shorter than
# LIT_MIN_STRETCH_M is dropped (one or two houses by a crossing).
LIT_STATION_STEP_M = 5.0
LIT_MIN_STRETCH_M = 50.0

# --- Where a lamp stands ------------------------------------------------------

# Outside the road's built edge (vanilla 0.6-1.4 m). Inside the road bed's
# level margin (ROAD_BED_MARGIN_M, 2 m), so never on a ditch's slope.
LAMP_EDGE_OFFSET_M = 1.0
# Not this close to another road's built edge: a junction or a driveway.
LAMP_JUNCTION_CLEAR_M = 6.0
# Footways, cycleways and paths are no junction: a town maps its sidewalks
# as footways beside the street, and a 6 m gap from them leaves the whole
# centre dark (Lillehammer). A lamp only keeps off their surface.
LAMP_PATH_CLASSES: frozenset = frozenset({
    "footway", "path", "cycleway", "bridleway", "steps", "pedestrian", "corridor", "sidewalk",
})
LAMP_PATH_CLEAR_M = 0.3
# Clear of a building's placed box, a barrier line, a power pole, a bridge
# deck's footprint.
LAMP_BUILDING_CLEAR_M = 1.0
LAMP_BARRIER_CLEAR_M = 1.0
LAMP_POLE_CLEAR_M = 3.0
LAMP_DECK_CLEAR_M = 2.0
# Two lamps (of any road) never stand closer than this: where two lit
# streets meet, one lamp lights the corner.
LAMP_MIN_GAP_M = 12.0
# A blocked lamp slides along the road by up to this share of its spacing,
# in LAMP_SLIDE_STEP_M steps, before it tries the other side.
LAMP_SLIDE_SHARE = 0.35
LAMP_SLIDE_STEP_M = 2.0
# Kept this far inside the terrain's edge.
LAMP_TERRAIN_INSET_M = 2.0
# Trees keep this far from a lamp.
LAMP_TREE_CLEARANCE_M = 2.0

# --- Farm yard lights ---------------------------------------------------------

# A farm: a dwelling with farm buildings round it. Buildings closer than
# FARM_CLUSTER_GAP_M are one yard; a yard is a farm when it holds a dwelling
# and a farm building (barn, cowshed, farm_auxiliary, Lantmäteriet's
# Ekonomibyggnad) or an outbuilding of at least FARM_BIG_OUTBUILDING_M2,
# with farmland within FARM_FIELD_REACH_M, and it is not part of a village
# (fewer than FARM_MAX_NEIGHBOUR_DWELLINGS other dwellings within
# FARM_NEIGHBOUR_REACH_M). A landuse=farmyard with a building is a farm too.
FARM_CLUSTER_GAP_M = 25.0
FARM_BUILDING_TYPES: frozenset = frozenset({
    "barn", "farm_auxiliary", "cowshed", "stable", "sty", "silo", "greenhouse",
})
FARM_LM_PURPOSE = "Ekonomibyggnad;"
FARM_BIG_OUTBUILDING_M2 = 100.0
FARM_FIELD_LAND_USE: frozenset = frozenset({"farmland", "meadow", "farmyard", "grassland"})
FARM_FIELD_REACH_M = 150.0
FARM_NEIGHBOUR_REACH_M = 150.0
FARM_MAX_NEIGHBOUR_DWELLINGS = 4
# The driveway: a service way, track or unclassified road with an end this
# close to the yard's buildings.
FARM_DRIVEWAY_CLASSES: frozenset = frozenset({"service", "track", "unclassified"})
FARM_DRIVEWAY_END_REACH_M = 30.0
# The yard light stands this far beside the driveway's yard end, clear of
# the buildings and the driveway.
FARM_LIGHT_SEARCH_M: tuple[float, ...] = (4.0, 6.0, 8.0, 11.0, 14.0)
FARM_LIGHT_BUILDING_CLEAR_M = 2.5
FARM_LIGHT_ROAD_CLEAR_M = 1.5
# A second light on a big yard (this many farm buildings or more), at the
# yard's far side, at least FARM_SECOND_LIGHT_GAP_M from the first.
FARM_SECOND_LIGHT_BUILDINGS = 3
FARM_SECOND_LIGHT_GAP_M = 20.0

# --- Guard rails along dual carriageways ---------------------------------------

# A carriageway: a one-way way of these classes (or any motorway) with a
# twin, another one running the other way alongside it.
CARRIAGEWAY_CLASSES: frozenset = frozenset({"motorway", "trunk", "primary", "secondary"})
# The twin's centre line lies this far from the way's (Rv 61 at Karlstad:
# 8-25 m; a motorway's median up to 40).
CARRIAGEWAY_TWIN_MIN_M = 4.0
CARRIAGEWAY_TWIN_MAX_M = 40.0
# The twin runs the other way: their directions within this angle once one
# is turned round.
CARRIAGEWAY_TWIN_ANGLE_DEG = 30.0
# Stations along a carriageway that look for the twin.
CARRIAGEWAY_STEP_M = 5.0
# A stretch with a twin shorter than this is a junction's islands, not a
# dual carriageway.
CARRIAGEWAY_MIN_RUN_M = 80.0
# Gaps: a rail stops this far from the built edge of any other road that
# meets or crosses the carriageway (a junction, a slip road), and this far
# from a bridge deck's footprint (the deck has its own railing).
CARRIAGEWAY_JUNCTION_GAP_M = 8.0
CARRIAGEWAY_DECK_GAP_M = 2.0
# A piece of rail left shorter than this between two gaps is not laid
# (vanilla's runs: p10 10 m).
CARRIAGEWAY_MIN_RAIL_M = 16.0
# Where OSM already maps a guard rail this close, the mapped one stands.
CARRIAGEWAY_OSM_RAIL_M = 4.0
# The rail's family (the #389 guard rail, CrashBarrier_01).
CARRIAGEWAY_RAIL_FAMILY = "crash_barrier_01"
