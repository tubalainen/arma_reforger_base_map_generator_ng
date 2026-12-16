"""Military areas: a fence or wall round them, a gate where the main road
goes in, military buildings inside, bunkers and firing ranges (plan
FEATURE_MAPPING_PLAN.md 5 C, "Militärt område").

Constants only; the logic is ``services.military``. Every number below that
is a choice and not a measurement is marked "owner decision": the generator's
default, to be confirmed on a map.

Prefabs: path and GUID from the game's ``resourceDatabase.rdb`` (1.9);
class, box, children and RELATIVE_Y from one Workbench probe (Tools and game
1.9.0.42, nothing saved), raw rows in
``tests/fixtures/military_measured.jsonl`` and held to them by
``tests/test_military.py``. The ``_E_`` (Everon) variants are used where a
Soviet one exists too (owner decision: neutral over Soviet markings).
"""

from __future__ import annotations

from dataclasses import dataclass

MILITARY_ENABLED = True

# --- What is fetched (osm_service "military" category) ----------------------
# landuse=military areas (ways and multipolygons) and the military=* objects
# the generator places. The other military=* values are not fetched: an
# airfield, a danger area or a training area stays what the other
# categories make of it (owner decision).
MILITARY_LANDUSE = "military"
MILITARY_POINT_VALUES: tuple[str, ...] = ("bunker", "range")

# A landuse=military area that also carries one of these military=* values
# is not a base: no fence, no gate, no military buildings (owner decision).
# A training or danger area is open country, an airfield is the airfield's
# (#424), a range is placed as a range (below).
MILITARY_AREA_SKIPPED: tuple[str, ...] = ("training_area", "danger_area", "airfield", "range")

# --- Perimeter ---------------------------------------------------------------
# The wall families (config.barriers, all measured for #389) a base is
# enclosed with, and their weights; one per base, the same every run.
# Owner decision: mostly a chain-link fence with barbed wire, some concrete.
MILITARY_FENCE_FAMILIES: dict[str, float] = {
    "net_fence_03": 75.0,
    "concrete_wall_01": 25.0,
}
# A base larger than this (after joining touching areas) is not fenced: a
# large garrison or a training ground is open country with a guarded gate.
# Only its gate and guard post are placed. Owner decision.
MILITARY_FENCE_MAX_AREA_M2 = 2_000_000.0
# A base smaller than this is not one: no fence, no gate (a mapped compound
# of a few metres is a mast or a shed). Its buildings still turn military.
MILITARY_MIN_AREA_M2 = 2_000.0
# Touching or nearly touching areas are one base: one fence round them all.
MILITARY_JOIN_M = 5.0
# A stretch of the outline this close to a mapped fence or wall is left out:
# the mapper drew the real one, and a landuse edge is drawn loosely.
# Owner decision.
MILITARY_MAPPED_BARRIER_M = 10.0
# The barrier=* types (osm_service "barriers" ``type``) that count as the
# mapped enclosure: a guard rail along a road does not.
MILITARY_MAPPED_BARRIER_TYPES: tuple[str, ...] = (
    "fence", "wall", "retaining_wall", "hedge", "city_wall",
)
# The fence keeps this far off a road's built edge where the road goes
# through it (plan_barriers cuts at half width + 0.5 m already; this is the
# opening of the base itself).
MILITARY_ROAD_OPENING_M = 2.0
# Stretches shorter than this are not laid.
MILITARY_MIN_RUN_M = 6.0

# --- Gate --------------------------------------------------------------------
# The roads a gate may stand on, best first (OSM highway=*). A track or a
# footway is no way in for a vehicle gate.
MILITARY_GATE_ROAD_RANK: tuple[str, ...] = (
    "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
    "service", "living_street", "trunk_link", "primary_link", "secondary_link",
    "tertiary_link",
)
# How far inside the boundary the bar stands, along the road.
MILITARY_GATE_INSET_M = 6.0
# The bar's base and the guard post keep this far off the built edge.
MILITARY_GATE_EDGE_M = 0.8


@dataclass(frozen=True)
class MilitaryPrefab:
    """A measured prefab: path, GUID, class, RELATIVE_Y and the box of the
    prefab with its children (X, Z extent and centre in its own frame): the
    ground it takes, sandbags, counterweights and porches included."""

    path: str
    guid: str
    cls: str
    relative_y: bool
    size_x: float
    size_z: float
    centre_x: float = 0.0
    centre_z: float = 0.0

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


# All numbers below: the probe of 2026-12-16 (tests/fixtures/
# military_measured.jsonl, control House_Village_E_1I01 reproduced to the
# centimetre). Fronts and post positions from its ground-level shots, every
# prefab seen from four sides at yaw 0.

# BarGate_01: the own mesh is the hinge post at its -X end and a forked rest
# post at its +X end (-4.57 .. +4.17 m); the bar child swings between them,
# its counterweight out to -5.62 m. The bar spans the road when local Z runs
# along it.
BAR_GATE = MilitaryPrefab(
    "Prefabs/Structures/Infrastructure/Barriers/BarGate_01/BarGate_01.et",
    "07F043DD6AACCD0B", "StaticModelEntity", True, 9.863, 0.487, -0.688, -0.020,
)
# The inner faces of the two posts on local X (each post ~0.25 m thick, at
# the ends of the own box). The road between them must be no wider than
# the gap: a wider one gets no gate (BAR_GATE_SPAN_M).
BAR_GATE_POST_INNER_X = -4.32
BAR_GATE_REST_INNER_X = 3.92
BAR_GATE_SPAN_M = BAR_GATE_REST_INNER_X - BAR_GATE_POST_INNER_X

MILITARY_SEED = "military-areas-5c"

# --- Buildings ---------------------------------------------------------------
# Building types that are military wherever they stand (osm_service turns
# military=barracks|bunker on a building=yes into the type).
MILITARY_BUILDING_TYPES: tuple[str, ...] = ("military", "barracks", "bunker")
# Types a building inside a base may have and still be retagged military:
# the unspecified ones and those a base is built of. Any other (church,
# chapel, school, hospital, fire station, hangar, terminal, sports hall,
# farm, ...) keeps its own. Owner decision.
MILITARY_RETAG_TYPES: frozenset = frozenset({
    "yes", "building", "residential", "house", "detached", "apartments", "dormitory",
    "garage", "garages", "shed", "hut", "cabin", "outbuilding", "industrial", "warehouse",
    "storage", "office", "commercial", "service", "barn", "farm_auxiliary", "roof",
    "construction", "government", "public", "civic", "transportation",
})

# The catalogue rows config.buildings registers (two categories). Box: the
# prefab's own mesh, like every other catalogue row (children such as the
# bunkers' sandbag wings stand outside it). Floor: the #540 rule on the
# probe's traces (median; GuardHouse_02's stair well and the garage's
# inspection pits are pits, not troughs).
# path -> (GUID, (width X, depth Z), (box centre x, z), foundation, floor)
_HOUSES = "Prefabs/Structures/Military/Houses/"
_BUNKERS = "Prefabs/Structures/Military/Bunkers/"
MILITARY_SHED = _HOUSES + "ShedMilitary_01/ShedMilitary_E_01.et"
MILITARY_GUARDHOUSE_SMALL = _HOUSES + "GuardHouse_01/GuardHouse_01.et"
MILITARY_GUARDHOUSE = _HOUSES + "GuardHouse_02/GuardHouse_02.et"
MILITARY_CLUB = _HOUSES + "ClubMilitary_01/ClubMilitary_E_01.et"
MILITARY_BARRACKS = _HOUSES + "Barracks_01/Barracks_01_military_{}.et"
MILITARY_BARRACKS_LONG = _HOUSES + "Barracks_E_02/Barracks_E_02{}.et"
MILITARY_CAFETERIA = _HOUSES + "Cafeteria_E_01/Cafeteria_E_01_{}.et"
MILITARY_GARAGE = _HOUSES + "GarageMilitary_E_01/GarageMilitary_E_01{}.et"
MILITARY_BUNKER_1FP = _BUNKERS + "Bunker_01/Bunker_01_1fp.et"
MILITARY_SHELTER = _BUNKERS + "ShelterMilitary_E_01/ShelterMilitary_E_01.et"
MILITARY_SHELTER_LONG = _BUNKERS + "ShelterMilitary_E_01/ShelterMilitary_E_01_long.et"

MILITARY_BUILDING_ROWS: dict[str, tuple[str, tuple[float, float], tuple[float, float], float, float]] = {
    MILITARY_SHED: ("1439DAF1055016CD", (4.6, 4.0), (0.00, 0.09), 3.80, 0.19),
    MILITARY_GUARDHOUSE_SMALL: ("3F91DEEC9C78E473", (7.6, 8.9), (0.01, 0.73), 2.35, 0.20),
    MILITARY_GUARDHOUSE_SMALL.replace(".et", "_beige.et"):
        ("CCE6A451A226AF4E", (7.6, 8.9), (0.01, 0.73), 2.35, 0.20),
    MILITARY_GUARDHOUSE: ("05446F713779A94D", (12.8, 14.1), (-0.32, 0.36), 1.38, 0.36),
    MILITARY_CLUB: ("3AE5243288F71FA6", (15.1, 19.6), (0.00, 1.26), 3.81, 0.19),
    MILITARY_BARRACKS.format("white"): ("56073EA03FCF2043", (15.9, 30.1), (0.00, -1.21), 5.88, 0.12),
    MILITARY_BARRACKS.format("yellow"): ("88044D117268E628", (15.9, 30.1), (0.00, -1.21), 5.88, 0.12),
    MILITARY_BARRACKS.format("camo"): ("4D62E2F38A755750", (15.9, 30.1), (0.00, -1.21), 5.88, 0.12),
    MILITARY_BARRACKS_LONG.format(""): ("11F6A51BF6F04ABB", (46.0, 16.1), (-0.06, -0.14), 1.78, 0.22),
    MILITARY_BARRACKS_LONG.format("_camo"): ("ABF506279E60CA67", (46.0, 16.1), (-0.06, -0.14), 1.78, 0.22),
    MILITARY_CAFETERIA.format("white"): ("FF1362C170CD4625", (45.9, 17.7), (1.24, 0.38), 5.42, 0.58),
    MILITARY_CAFETERIA.format("yellow"): ("764E150099901016", (45.9, 17.7), (1.24, 0.38), 5.42, 0.58),
    MILITARY_CAFETERIA.format("camo"): ("BE8A5FE302E617B6", (45.9, 17.7), (1.24, 0.38), 5.42, 0.58),
    MILITARY_GARAGE.format(""): ("F16324CB8CB07C00", (49.8, 25.5), (4.09, 3.75), 4.60, 0.44),
    MILITARY_GARAGE.format("_V1"): ("26D21E6AD994B0D2", (49.8, 25.5), (4.09, 3.75), 4.60, 0.44),
    MILITARY_GARAGE.format("_V2"): ("4A862A8A65503FFC", (49.8, 25.5), (4.09, 3.75), 4.60, 0.44),
    MILITARY_BUNKER_1FP: ("44B2776836744D69", (5.5, 6.2), (0.01, -0.25), 2.28, 0.20),
    MILITARY_SHELTER: ("4BE4C27399CF3B00", (10.5, 7.1), (0.25, -1.10), 0.97, 0.10),
    MILITARY_SHELTER_LONG: ("DAC148D18C3835B9", (10.5, 10.3), (0.25, -0.32), 1.24, 0.10),
}
# Every row is a SCR_DestructibleBuildingEntity with RELATIVE_Y set (measured).
MILITARY_BUILDING_CLASS = "SCR_DestructibleBuildingEntity"

# Building_Military: a size ladder by box area (18 .. 480 m²), and above it
# the large stock (741 .. 1271 m²) picked by shape: the long barracks, the
# mess hall, the vehicle garage. Owner decision: a guard house for the
# small ones, the club, then barracks.
MILITARY_LADDER: tuple[str, ...] = (
    MILITARY_SHED, MILITARY_GUARDHOUSE_SMALL, MILITARY_GUARDHOUSE, MILITARY_CLUB,
    MILITARY_BARRACKS.format("white"),
)
MILITARY_LARGE_STOCK: tuple[str, ...] = (
    MILITARY_BARRACKS_LONG.format(""), MILITARY_CAFETERIA.format("white"), MILITARY_GARAGE.format(""),
)
MILITARY_DEFAULT = MILITARY_BARRACKS.format("white")
# Building_Bunker (building=bunker, military=bunker on a building): a field
# bunker, a shelter, a long shelter.
MILITARY_BUNKER_LADDER: tuple[str, ...] = (MILITARY_BUNKER_1FP, MILITARY_SHELTER, MILITARY_SHELTER_LONG)
MILITARY_BUNKER_DEFAULT = MILITARY_SHELTER
# Colour variants, by a stable hash of the OSM id (config.buildings).
MILITARY_VARIANTS: dict[str, tuple[str, ...]] = {
    MILITARY_GUARDHOUSE_SMALL: (MILITARY_GUARDHOUSE_SMALL, MILITARY_GUARDHOUSE_SMALL.replace(".et", "_beige.et")),
    MILITARY_BARRACKS.format("white"): tuple(MILITARY_BARRACKS.format(c) for c in ("white", "yellow", "camo")),
    MILITARY_BARRACKS_LONG.format(""): (MILITARY_BARRACKS_LONG.format(""), MILITARY_BARRACKS_LONG.format("_camo")),
    MILITARY_CAFETERIA.format("white"): tuple(MILITARY_CAFETERIA.format(c) for c in ("white", "yellow", "camo")),
    MILITARY_GARAGE.format(""): tuple(MILITARY_GARAGE.format(v) for v in ("", "_V1", "_V2")),
}

# --- Guard post at the gate --------------------------------------------------
# GuardBox_01 (2.25 m square, door on local +Z). Beige over blue: owner
# decision (the blue one is the same box).
GUARD_POST = MilitaryPrefab(
    "Prefabs/Structures/Military/Houses/GuardBox_01/GuardBox_01_beige.et",
    "F50905235FBAA094", "SCR_DestructibleBuildingEntity", True, 2.249, 2.265, 0.003, -0.015,
)
# How far back from the bar, along the road and away from the boundary, the
# post's centre stands (it sits inside the base, beside the bar).
GUARD_POST_BACK_M = 3.0
# The yaw, in the prefab's own frame, of the side with the door: 0 = local
# +Z (the shots: door on +Z, windows on the other three). The door faces
# the road.
GUARD_POST_FRONT_YAW = 0.0

# --- Bunkers -----------------------------------------------------------------
# A military=bunker drawn as a small way (and not as a building) takes the
# ladder member nearest its area, then 1fp or 3fp (same box) by hash; a
# node takes one of the point prefabs. Box with children: the sandbag wings
# make Bunker_01 13.65 m wide.
BUNKER_1FP = MilitaryPrefab(
    MILITARY_BUNKER_1FP,
    "44B2776836744D69", "SCR_DestructibleBuildingEntity", True, 13.655, 6.204, 0.001, -0.246,
)
BUNKER_3FP = MilitaryPrefab(
    "Prefabs/Structures/Military/Bunkers/Bunker_01/Bunker_01_3fp.et",
    "EE5219B38424AB12", "SCR_DestructibleBuildingEntity", True, 13.655, 6.312, 0.001, -0.192,
)
SHELTER_MILITARY = MilitaryPrefab(
    MILITARY_SHELTER,
    "4BE4C27399CF3B00", "SCR_DestructibleBuildingEntity", True, 10.546, 7.109, 0.252, -1.099,
)
SHELTER_MILITARY_LONG = MilitaryPrefab(
    MILITARY_SHELTER_LONG,
    "DAC148D18C3835B9", "SCR_DestructibleBuildingEntity", True, 10.548, 10.280, 0.252, -0.322,
)
# Rungs by area; a rung of several is one model in several cuts (by hash).
BUNKER_LADDER: tuple[tuple[MilitaryPrefab, ...], ...] = (
    (SHELTER_MILITARY,), (BUNKER_1FP, BUNKER_3FP), (SHELTER_MILITARY_LONG,),
)
BUNKER_POINT_PREFABS: tuple[MilitaryPrefab, ...] = (BUNKER_1FP, BUNKER_3FP, SHELTER_MILITARY)
# A bunker way larger than this is no field bunker (a hardened hangar, a
# bunker complex): nothing is placed. Owner decision.
BUNKER_MAX_WAY_M2 = 400.0

# --- Firing ranges -----------------------------------------------------------
# The base game has no range control post as a building: RangeCP_01_light_*
# are lamps (no geometry) and RangeCP_US_01 is a 0.3 m firing-range control
# panel. What stands at a range's firing end is WatchtowerRange_USSR_01, a
# two-storey brick range building (27.6 x 13.6 m with its steps, door and
# steps on local +Z); only a USSR version exists. It is placed behind the
# firing line, on the range's axis inside the firing end, its long side
# across the range, door away from the targets, when the geometry says which end fires: the end a
# road reaches while the other does not. Owner decision.
RANGE_TOWER = MilitaryPrefab(
    "Prefabs/Structures/Military/Training/WatchtowerRange_USSR_01/WatchtowerRange_USSR_01.et",
    "D85AB5883F48F24F", "SCR_DestructibleBuildingEntity", True, 27.646, 13.620, 0.025, 2.605,
)
# Its door side (local +Z) turns away from the targets.
RANGE_TOWER_FRONT_YAW = 0.0
# Its door face stands this far inside the firing end.
RANGE_TOWER_INSET_M = 2.0
# A range polygon must be this elongated (long side / short side) and this
# long for its ends to mean anything.
RANGE_MIN_ASPECT = 2.0
RANGE_MIN_LENGTH_M = 50.0
# A road this close to one end and not the other marks that end as firing.
RANGE_ROAD_REACH_M = 60.0
