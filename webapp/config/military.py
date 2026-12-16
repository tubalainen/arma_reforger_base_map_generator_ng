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
    """A measured prefab: path, GUID, class, RELATIVE_Y and the root's local
    box (X, Z extent and centre in its own frame)."""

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


# BarGate_01: the bar lies along local X, -4.57 to +4.17 m, the post and its
# base at the -X end (tree box to -5.62 m). The bar spans the road when local
# Z runs along it. Measured 2026-12-16 (feature_mapping_measured.jsonl).
BAR_GATE = MilitaryPrefab(
    "Prefabs/Structures/Infrastructure/Barriers/BarGate_01/BarGate_01.et",
    "07F043DD6AACCD0B", "StaticModelEntity", True, 8.736, 0.467, -0.201, -0.011,
)
# The post's inner edge on local X (the bar runs from it to the tip), and
# the bar's free end. PROVISIONAL until the ground-level shots.
BAR_GATE_POST_INNER_X = -4.57
BAR_GATE_TIP_X = 4.24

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

# --- Guard post at the gate --------------------------------------------------
# PROVISIONAL (box, front) until the probe rows are in.
GUARD_POST = MilitaryPrefab(
    "Prefabs/Structures/Military/Houses/GuardBox_01/GuardBox_01_beige.et",
    "F50905235FBAA094", "SCR_DestructibleBuildingEntity", True, 2.0, 2.0,
)
# How far back from the bar, along the road and away from the boundary, the
# post's centre stands (it sits inside the base, beside the bar).
GUARD_POST_BACK_M = 3.0
# The yaw, in the prefab's own frame, of the side with the door and window:
# 0 = local +Z, 90 = local +X. The post turns that side to the road.
GUARD_POST_FRONT_YAW = 0.0

# --- Bunkers -----------------------------------------------------------------
# A military=bunker drawn as a small way (and not as a building) takes the
# ladder member nearest its area; a node takes one of the point prefabs.
# Boxes from feature_mapping_measured.jsonl (tree box, the sandbags
# included). PROVISIONAL until the probe rows are in.
BUNKER_1FP = MilitaryPrefab(
    "Prefabs/Structures/Military/Bunkers/Bunker_01/Bunker_01_1fp.et",
    "44B2776836744D69", "SCR_DestructibleBuildingEntity", True, 13.66, 6.2, 0.0, -0.246,
)
BUNKER_3FP = MilitaryPrefab(
    "Prefabs/Structures/Military/Bunkers/Bunker_01/Bunker_01_3fp.et",
    "EE5219B38424AB12", "SCR_DestructibleBuildingEntity", True, 13.66, 6.31, 0.0, -0.192,
)
SHELTER_MILITARY = MilitaryPrefab(
    "Prefabs/Structures/Military/Bunkers/ShelterMilitary_E_01/ShelterMilitary_E_01.et",
    "4BE4C27399CF3B00", "SCR_DestructibleBuildingEntity", True, 10.544, 7.107, 0.252, -1.0995,
)
BUNKER_LADDER: tuple[MilitaryPrefab, ...] = (BUNKER_1FP, SHELTER_MILITARY, BUNKER_3FP)
BUNKER_POINT_PREFABS: tuple[MilitaryPrefab, ...] = (BUNKER_1FP, BUNKER_3FP, SHELTER_MILITARY)
# A bunker way larger than this is no field bunker (a hardened hangar, a
# bunker complex): nothing is placed. Owner decision.
BUNKER_MAX_WAY_M2 = 400.0

# --- Firing ranges -----------------------------------------------------------
# A range control post at the firing end and a watchtower beside it, when
# the geometry says which end fires: the end a road reaches while the other
# does not. PROVISIONAL (boxes, fronts) until the probe rows are in.
RANGE_CONTROL_POST = MilitaryPrefab(
    "Prefabs/Structures/Military/Training/RangeCP_01/RangeCP_01_light_white.et",
    "56F1E8C98C929662", "SCR_DestructibleBuildingEntity", True, 4.0, 4.0,
)
RANGE_TOWER = MilitaryPrefab(
    "Prefabs/Structures/Military/Training/WatchtowerRange_USSR_01/WatchtowerRange_USSR_01.et",
    "D85AB5883F48F24F", "SCR_DestructibleBuildingEntity", True, 3.0, 3.0,
)
RANGE_CONTROL_POST_FRONT_YAW = 0.0
RANGE_TOWER_FRONT_YAW = 0.0
# The objects stand this far inside the firing end, the tower this far to
# the side of the post.
RANGE_INSET_M = 8.0
RANGE_TOWER_SIDE_M = 8.0
# A range polygon must be this elongated (long side / short side) and this
# long for its ends to mean anything.
RANGE_MIN_ASPECT = 2.0
RANGE_MIN_LENGTH_M = 50.0
# A road this close to one end and not the other marks that end as firing.
RANGE_ROAD_REACH_M = 60.0
