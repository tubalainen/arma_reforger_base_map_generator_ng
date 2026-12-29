"""Point objects from OSM (#390): runways and taxiways, masts and towers,
single boulders.

Which kinds are built was the owner's choice (2026-12-12), from an inventory
of three reference maps (Lillehammer, Visby, Hamar) against the base game's
resource database:

* ``aeroway=runway|taxiway`` (paved): the concrete runway road generators,
  levelled like the road bed (config.roads ``AEROWAY_*``).
* ``man_made=mast``, and ``man_made=tower`` with ``tower:type=communication``:
  the transmitter tower in two heights.
* ``natural=stone``: a granite boulder.

#567 (2026-12-16, plan docs/plans/FEATURE_MAPPING_PLAN.md sections 5 B and
12) adds bus stops (a shed beside the road, or the sign), water towers,
lighthouses, chimneys, silos and storage tanks, wayside crosses and shrines,
and wells. Where to stand and which way to face come from the Everon census
(the whole-world entity dump of 2026-12-15, every bus shed, sign, calvary,
well and tower measured against the nearest road), written beside each
number below.

Everything else that was counted is left out on purpose, listed in
``LANDMARK_SKIPPED`` with the reason, so the next step starts from a list and
not from a search.

Paths and GUIDs: ``resourceDatabase.rdb`` of the game (1.9), checked by
tests/test_vanilla_resources.py. Entity class: the prefab's own root line in
the game's ``data*.pak``. Size, origin and RELATIVE_Y: the Workbench prefab
probe (``WBB_PrefabProbePlugin``, CreateEntity + GetBounds, no save), never
from memory.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- What is fetched -------------------------------------------------------

AEROWAY_WAY_VALUES: tuple[str, ...] = ("runway", "taxiway")
# #424: the aerodrome outline (ways and multipolygons), which decides what is
# an airfield building (services.aeroways.mark_airfield_buildings).
# #452: aprons, the paved ground a hangar's doors open onto (ways and
# multipolygons; services.aeroways.mark_hangar_doors); #425 also paints them
# as paved ground (services.aeroways.apron_features).
AEROWAY_AREA_VALUES: tuple[str, ...] = ("aerodrome", "apron")
# #424: a control tower mapped as a point (a node, or a way without a
# building tag); one on a building outline is the buildings layer's.
LANDMARK_AEROWAY_VALUES: tuple[str, ...] = ("tower",)
LANDMARK_MAN_MADE_VALUES: tuple[str, ...] = (
    "mast", "tower",
    # #567:
    "water_tower", "lighthouse", "chimney", "silo", "storage_tank", "water_well",
)
# #880: a ``building=*`` value that is one of these objects, for the outlines
# with no man_made tag. The object stands on the outline as a mapped one does
# (services.landmarks.claim_buildings).
LANDMARK_BUILDING_MAN_MADE: dict[str, str] = {
    "silo": "silo",
    "storage_tank": "storage_tank",
    "digester": "storage_tank",
    "gasometer": "storage_tank",
    "water_tower": "water_tower",
    "lighthouse": "lighthouse",
    "chimney": "chimney",
}
# #567: wayside crosses and shrines (nodes and ways).
LANDMARK_HISTORIC_VALUES: tuple[str, ...] = ("wayside_cross", "wayside_shrine")
# #567: bus stops. Nodes only: a stop is a point beside the road (a
# highway=bus_stop way is an old platform drawing, left out).
LANDMARK_HIGHWAY_NODE_VALUES: tuple[str, ...] = ("bus_stop",)
# ... and public_transport=platform nodes tagged bus=yes (PTv2 stops with no
# highway=bus_stop).
LANDMARK_BUS_PLATFORM_VALUE: str = "platform"
# Forest decoration phase 3: natural=spring, a forest spring (Spring_01).
LANDMARK_NATURAL_VALUES: tuple[str, ...] = ("stone", "spring")

# A man_made=tower is placed only as one of these tower:type values; any
# other tower (observation, bell tower, cooling, lighting, defensive, …) has
# no base-game match and is left out.
LANDMARK_TOWER_TYPES: tuple[str, ...] = ("communication",)


@dataclass(frozen=True)
class LandmarkPrefab:
    path: str
    guid: str
    cls: str
    # Measured box (local metres): X and Z extent of the footprint, Y height.
    size_x: float
    size_z: float
    height: float
    # The box centre's offset from the origin, in local X and Z.
    centre_x: float
    centre_z: float
    # coords Y is a height above the terrain (EntityFlags.RELATIVE_Y).
    relative_y: bool


_TOWERS = "Prefabs/Structures/Infrastructure/Towers/TransmitterTower_01/"
_GRANITE = "Prefabs/Rocks/Granite/"

# Measured by the Workbench prefab probe (Workbench 1.9.0.42, 2026-12-12):
# size and centre from the box mins/maxs, height = top above the origin.
LANDMARK_PREFABS: dict[str, LandmarkPrefab] = {
    # mins (-1.427, -0.891, -1.819), maxs (1.602, 23.236, 1.274)
    "TransmitterTower_01_small": LandmarkPrefab(
        path=_TOWERS + "TransmitterTower_01_small.et", guid="6A004A8F0571D456",
        cls="StaticModelEntity", size_x=3.029, size_z=3.093, height=23.236,
        centre_x=0.088, centre_z=-0.273, relative_y=False),
    # mins (-3.539, -0.600, -3.539), maxs (3.539, 42.511, 3.539)
    "TransmitterTower_01": LandmarkPrefab(
        path=_TOWERS + "TransmitterTower_01.et", guid="DBCDEC45DB834E8A",
        cls="StaticModelEntity", size_x=7.078, size_z=7.078, height=42.511,
        centre_x=0.0, centre_z=0.0, relative_y=False),
    # mins (-1.833, -0.989, -1.891), maxs (2.062, 2.726, 1.885)
    "Granite_Boulder_01": LandmarkPrefab(
        path=_GRANITE + "Granite_Boulder_01.et", guid="735E970ACBB1B473",
        cls="SCR_IndestructibleEnvironmentalEntity", size_x=3.895,
        size_z=3.776, height=2.726, centre_x=0.115, centre_z=-0.003,
        relative_y=True),
    # mins (-1.926, -1.958, -1.783), maxs (1.671, 2.324, 1.541)
    "Granite_Boulder_02": LandmarkPrefab(
        path=_GRANITE + "Granite_Boulder_02.et", guid="1F0AA3EA77753B5D",
        cls="SCR_IndestructibleEnvironmentalEntity", size_x=3.597,
        size_z=3.324, height=2.324, centre_x=-0.128, centre_z=-0.121,
        relative_y=True),
    # #424: an airfield control tower mapped as a point (aeroway=tower, or
    # man_made=tower + service=aircraft_control). The Workbench probe,
    # 2026-12-13: mins (-8.520, -4.865, -5.896), maxs (10.287, 24.073, 11.102).
    "ControlTower_01": LandmarkPrefab(
        path="Prefabs/Structures/Airport/ControlTower_01/ControlTower_01.et",
        guid="9CEC8BB63429FF28", cls="SCR_DestructibleBuildingEntity",
        size_x=18.807, size_z=16.998, height=24.073, centre_x=0.884,
        centre_z=2.603, relative_y=True),
    # Forest decoration phase 3: a spring (OSM natural=spring, Lantmäteriet
    # naturvardspunkt "Källa"). The Workbench probe, 2026-12-15 (Arland,
    # 1.9.0.42): class SCR_DestructibleEntity, flags 1027, NOT RELATIVE_Y,
    # mins (-0.558, -0.236, -0.456), maxs (0.530, 1.096, 0.803).
    "Spring_01": LandmarkPrefab(
        path="Prefabs/Structures/Forest/Spring_01.et", guid="48DC564D488D8071",
        cls="SCR_DestructibleEntity", size_x=1.088, size_z=1.259, height=1.096,
        centre_x=-0.014, centre_z=0.174, relative_y=False),
    # #567: bus stops, water towers, lighthouses, chimneys, silos and tanks,
    # wayside crosses and wells. The Workbench prefab probe, 1.9.0.42,
    # 2026-12-16 (docs/plans/FEATURE_MAPPING_PLAN.md section 12; the rows are
    # tests/fixtures/point_objects_567_measured.jsonl, which
    # tests/test_point_objects_567.py checks every row below against).
    # mins (-1.977, -0.836, -1.114), maxs (1.977, 2.840, 1.206)
    "BusShed_E_01_blue": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Bus/BusShed_E_01/BusShed_E_01_blue.et",
        guid="97380F89AA02D20B", cls="SCR_DestructibleBuildingEntity", size_x=3.954,
        size_z=2.320, height=2.840, centre_x=0.000,
        centre_z=0.046, relative_y=True),
    # mins (-1.977, -0.836, -1.114), maxs (1.977, 2.840, 1.206)
    "BusShed_E_01_green": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Bus/BusShed_E_01/BusShed_E_01_green.et",
        guid="FF45F0D3CBF5F8A6", cls="SCR_DestructibleBuildingEntity", size_x=3.954,
        size_z=2.320, height=2.840, centre_x=0.000,
        centre_z=0.046, relative_y=True),
    # mins (-0.152, -0.500, -0.027), maxs (0.152, 2.401, 0.582)
    "SignBusStop_01": LandmarkPrefab(
        path="Prefabs/Structures/Signs/Traffic/SignBusStop_01.et",
        guid="7FCD4E7C25D886A8", cls="GenericEntity", size_x=0.304,
        size_z=0.609, height=2.401, centre_x=0.000,
        centre_z=0.277, relative_y=False),
    # mins (-0.400, -0.397, -0.370), maxs (0.400, 3.286, 0.365)
    "CalvarySmall_01": LandmarkPrefab(
        path="Prefabs/Structures/Cultural/Calvaries/CalvarySmall_01.et",
        guid="5F3F8B510E5F3E8F", cls="SCR_DestructibleBuildingEntity", size_x=0.800,
        size_z=0.735, height=3.286, centre_x=0.000,
        centre_z=-0.003, relative_y=True),
    # mins (-0.285, -0.497, -0.281), maxs (0.285, 2.779, 0.278)
    "CalvarySmall_02": LandmarkPrefab(
        path="Prefabs/Structures/Cultural/Calvaries/CalvarySmall_02.et",
        guid="F1630DDB21E54AA5", cls="SCR_DestructibleBuildingEntity", size_x=0.570,
        size_z=0.559, height=2.779, centre_x=0.000,
        centre_z=-0.002, relative_y=True),
    # mins (-1.220, -1.722, -0.597), maxs (1.220, 4.249, 0.637)
    "CalvaryLarge_01": LandmarkPrefab(
        path="Prefabs/Structures/Cultural/Calvaries/CalvaryLarge_01.et",
        guid="C8FAB83670BCF7C3", cls="StaticModelEntity", size_x=2.440,
        size_z=1.234, height=4.249, centre_x=0.000,
        centre_z=0.020, relative_y=True),
    # mins (-1.102, -0.059, -0.394), maxs (1.108, 4.346, 0.532)
    "CalvaryLarge_02": LandmarkPrefab(
        path="Prefabs/Structures/Cultural/Calvaries/CalvaryLarge_02.et",
        guid="A4AE8CD6CC7878ED", cls="SCR_DestructibleBuildingEntity", size_x=2.210,
        size_z=0.926, height=4.346, centre_x=0.003,
        centre_z=0.069, relative_y=True),
    # mins (-3.895, -1.618, -3.895), maxs (3.895, 33.305, 3.895)
    "WaterTower_01": LandmarkPrefab(
        path="Prefabs/Structures/Agriculture/WaterTowers/WaterTower_01/WaterTower_01.et",
        guid="A6CCEBBD4B24A35F", cls="SCR_DestructibleBuildingEntity", size_x=7.790,
        size_z=7.790, height=33.305, centre_x=0.000,
        centre_z=0.000, relative_y=True),
    # mins (-1.309, -5.040, -1.308), maxs (1.312, 9.436, 2.458)
    "WaterTower_USSR_02_short": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Waterworks/WaterTower_02/WaterTower_USSR_02_short.et",
        guid="99659783E1880A9E", cls="SCR_DestructibleBuildingEntity", size_x=2.621,
        size_z=3.766, height=9.436, centre_x=0.002,
        centre_z=0.575, relative_y=True),
    # mins (-2.023, -4.200, -1.506), maxs (1.506, 22.754, 3.610)
    "WaterTower_USSR_02_tall": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Waterworks/WaterTower_02/WaterTower_USSR_02_tall.et",
        guid="860C39850EF0755E", cls="SCR_DestructibleBuildingEntity", size_x=3.529,
        size_z=5.116, height=22.754, centre_x=-0.259,
        centre_z=1.052, relative_y=True),
    # mins (-5.050, -6.013, -5.109), maxs (5.050, 26.446, 7.940)
    "LighthouseSmall_01": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Naval/Lighthouse/LighthouseSmall_01/LighthouseSmall_01.et",
        guid="1D75F5616BC5A335", cls="SCR_DestructibleBuildingEntity", size_x=10.100,
        size_z=13.049, height=26.446, centre_x=0.000,
        centre_z=1.416, relative_y=True),
    # mins (-5.594, -6.000, -5.594), maxs (5.594, 35.690, 5.594)
    "LighthouseMedium_01": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Naval/Lighthouse/LighthouseMedium_01/LighthouseMedium_01.et",
        guid="4F3627AC1E51584D", cls="SCR_DestructibleBuildingEntity", size_x=11.188,
        size_z=11.188, height=35.690, centre_x=0.000,
        centre_z=0.000, relative_y=True),
    # mins (-2.580, -5.778, -2.376), maxs (2.568, 30.189, 2.379)
    "Lighthouse_04": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Naval/Lighthouse/Lighthouse_04/Lighthouse_04.et",
        guid="0027D6C6A3BD5D77", cls="SCR_DestructibleBuildingEntity", size_x=5.148,
        size_z=4.755, height=30.189, centre_x=-0.006,
        centre_z=0.002, relative_y=True),
    # mins (-2.133, -3.790, -2.618), maxs (2.110, 10.123, 2.506)
    "LightBeacon_01": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Naval/Lighthouse/LightBeacon_01/LightBeacon_01.et",
        guid="4890FA03952D692B", cls="SCR_DestructibleBuildingEntity", size_x=4.243,
        size_z=5.124, height=10.123, centre_x=-0.012,
        centre_z=-0.056, relative_y=True),
    # mins (-2.076, -3.900, -1.896), maxs (4.584, 34.211, 2.040)
    "SmokestackBrick_E_01": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Smokestacks/SmokestackBrick_E_01/SmokestackBrick_E_01.et",
        guid="12C531A3B1CE3D56", cls="SCR_DestructibleBuildingEntity", size_x=6.660,
        size_z=3.936, height=34.211, centre_x=1.254,
        centre_z=0.072, relative_y=True),
    # mins (-2.280, -2.230, -2.242), maxs (2.280, 48.731, 2.329)
    "SmokestackMetal_E_01": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Smokestacks/SmokestackMetal_E_01/SmokestackMetal_E_01.et",
        guid="6FC492B696FF2DFC", cls="SCR_DestructibleBuildingEntity", size_x=4.560,
        size_z=4.571, height=48.731, centre_x=0.000,
        centre_z=0.044, relative_y=True),
    # mins (-1.243, -0.621, -1.974), maxs (1.243, 8.430, 1.680)
    "Silo_01": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Containers/Silos/Silo_01/Silo_01.et",
        guid="4D100F180B3EFEC1", cls="SCR_DestructibleBuildingEntity", size_x=2.486,
        size_z=3.654, height=8.430, centre_x=0.000,
        centre_z=-0.147, relative_y=True),
    # mins (-1.740, -0.973, -1.732), maxs (1.734, 15.078, 2.650)
    "Silo_02_white": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Containers/Silos/Silo_02/Silo_02_white.et",
        guid="ECC9D2866789526D", cls="SCR_DestructibleBuildingEntity", size_x=3.474,
        size_z=4.382, height=15.078, centre_x=-0.003,
        centre_z=0.459, relative_y=True),
    # mins (-1.740, -0.973, -1.732), maxs (1.734, 15.078, 2.650)
    "Silo_02_blue_red": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Containers/Silos/Silo_02/Silo_02_blue_red.et",
        guid="19FF1CEF92767E46", cls="SCR_DestructibleBuildingEntity", size_x=3.474,
        size_z=4.382, height=15.078, centre_x=-0.003,
        centre_z=0.459, relative_y=True),
    # mins (-1.740, -0.973, -1.732), maxs (1.734, 15.078, 2.650)
    "Silo_02_red_yellow": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Containers/Silos/Silo_02/Silo_02_red_yellow.et",
        guid="0DB364ED28333396", cls="SCR_DestructibleBuildingEntity", size_x=3.474,
        size_z=4.382, height=15.078, centre_x=-0.003,
        centre_z=0.459, relative_y=True),
    # mins (-2.642, -1.707, -2.248), maxs (2.521, 8.498, 2.389)
    "FuelTank_01_grey": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Containers/FuelTanks/FuelTank_01/FuelTank_01_grey.et",
        guid="389D6DF9941FF22D", cls="SCR_DestructibleBuildingEntity", size_x=5.163,
        size_z=4.637, height=8.498, centre_x=-0.060,
        centre_z=0.070, relative_y=True),
    # mins (-7.600, -2.072, -9.139), maxs (8.396, 10.480, 8.408)
    "FuelTank_03_grey": LandmarkPrefab(
        path="Prefabs/Structures/Industrial/Containers/FuelTanks/FuelTank_03/FuelTank_03_grey.et",
        guid="AAB10C30EE97D12D", cls="SCR_DestructibleBuildingEntity", size_x=15.996,
        size_z=17.547, height=10.480, centre_x=0.398,
        centre_z=-0.365, relative_y=True),
    # mins (-0.916, -1.184, -0.928), maxs (0.926, 1.227, 0.913)
    "Well_01": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Waterworks/Well_01/Well_01.et",
        guid="52F1B4468BB8AE09", cls="SCR_DestructibleBuildingEntity", size_x=1.842,
        size_z=1.841, height=1.227, centre_x=0.005,
        centre_z=-0.008, relative_y=True),
    # mins (-0.785, -0.668, -0.795), maxs (0.768, 0.438, 0.775)
    "Well_02_green": LandmarkPrefab(
        path="Prefabs/Structures/Infrastructure/Waterworks/Well_02/Well_02_green.et",
        guid="5E86B2DD27E139BF", cls="StaticModelEntity", size_x=1.553,
        size_z=1.570, height=0.438, centre_x=-0.009,
        centre_z=-0.010, relative_y=True),
}

# A spring sits this far below the ground at its origin: Arland's three
# Spring_01 lie 0.11-0.17 m below the terrain, Everon's twelve 0-0.35 m
# (census 2026-12-15). Its box reaches 0.236 m below the origin.
LANDMARK_SPRING_SINK_M = 0.12

# A mast or communication tower by its `height` tag: the shortest
# transmitter tower at least as tall, else the tallest. Untagged: the small
# one (most mapped masts are phone masts). TransmitterTower_01_medium is
# left out: it is as tall as the full tower (42.5 m), only slimmer.
LANDMARK_TOWER_LADDER: tuple[str, ...] = (
    "TransmitterTower_01_small", "TransmitterTower_01")
LANDMARK_TOWER_DEFAULT: str = "TransmitterTower_01_small"

# A boulder, chosen by the OSM id so a map is the same on every run. The
# rocks stand on the ground by RELATIVE_Y, their foot already below the
# origin. GraniteStone_* (1-3 m) are too small to read as a landmark stone;
# GraniteRock_* (15-25 m) are cliffs.
LANDMARK_STONES: tuple[str, ...] = ("Granite_Boulder_01", "Granite_Boulder_02")

# A landmark is left out when its footprint, grown by this much, reaches a
# building, a road as built or mapped water (what the trees keep off).
LANDMARK_CLEARANCE_M = 0.5

# What the inventory counted and this step does not build, with why.
LANDMARK_SKIPPED: dict[str, str] = {
    "man_made=pier": "owner's choice 2026-12-12: not in this step (many small "
                     "jetties; height on water needs its own work)",
    "man_made=breakwater|groyne": "not in this step; base game has "
                                  "BreakwaterStone_01 stacks",
    "man_made=beacon": "not in this step (lighthouses are placed, #567)",
    "man_made=chimney inside a larger building": "#567: on a factory roof, not free-standing",
    "highway=bus_stop on a way": "#567: a platform drawing; stops are nodes",
    "man_made=antenna": "rare (one per map); not in this step",
    "man_made=tower (other tower:type)": "no base-game match",
    "aeroway=apron": "an area; no object: hangar doors face it (#452), no paint in this step",
    "aeroway=helipad|windsock|…": "not in this step; hangars and terminals are "
                                  "buildings, a control tower point is placed (#424)",
    "aeroway=runway|taxiway (unpaved)": "the base game has concrete runways "
                                        "only; a grass strip is not drawn",
    "aeroway=runway|taxiway (area=yes)": "an outline, not a centre line",
    "natural=bare_rock|cliff|scree": "areas and lines, not points",
    "elements with building=*": "the buildings layer places them",
}


# --- #567: point objects ------------------------------------------------------
#
# The kind of each man_made value (services.landmarks.landmark_kind).
LANDMARK_MAN_MADE_KIND: dict[str, str] = {
    "water_tower": "water_tower",
    "lighthouse": "lighthouse",
    "chimney": "chimney",
    "silo": "silo",
    "storage_tank": "storage_tank",
    "water_well": "well",
}

# Chosen by the `height` tag: the shortest at least as tall, else the
# tallest; untagged, the default. Heights are the measured tops above the
# origin.
LANDMARK_HEIGHT_LADDERS: dict[str, tuple[str, ...]] = {
    # 9.4, 22.8, 33.3 m.
    "water_tower": ("WaterTower_USSR_02_short", "WaterTower_USSR_02_tall", "WaterTower_01"),
    # 10.1, 26.4, 30.2, 35.7 m. LightBeacon_01 is the small harbour light.
    "lighthouse": ("LightBeacon_01", "LighthouseSmall_01", "Lighthouse_04",
                   "LighthouseMedium_01"),
    # 34.2, 48.7 m.
    "chimney": ("SmokestackBrick_E_01", "SmokestackMetal_E_01"),
}
# Untagged: Everon's own choice where it has one. Its two water towers are
# both WaterTower_01; six of its nine lighthouses are LighthouseSmall_01; its
# one smokestack is the brick one.
LANDMARK_HEIGHT_DEFAULT: dict[str, str] = {
    "water_tower": "WaterTower_01",
    "lighthouse": "LighthouseSmall_01",
    "chimney": "SmokestackBrick_E_01",
}

# Silos and tanks by the diameter of the mapped outline: the first row whose
# limit is at least the diameter. Silo_02 comes in three colours, chosen by
# the OSM id.
LANDMARK_SILO_BY_DIAMETER_M: tuple[tuple[float, str], ...] = (
    (3.5, "Silo_01"),           # 2.5 x 3.7 m, 8.4 m tall
    (float("inf"), "Silo_02"),  # 3.5 x 4.4 m, 15.1 m tall
)
LANDMARK_SILO_02_COLOURS: tuple[str, ...] = (
    "Silo_02_white", "Silo_02_blue_red", "Silo_02_red_yellow")
# A silo with no outline: Silo_01 when its `height` tag is at most this,
# else (and untagged) Silo_02, the tall farm silo.
LANDMARK_SILO_TALL_M = 10.0
# FuelTank_03 only where the outline is nearly as wide as it (17.5 m less
# 2 m): a 12-15 m tank in a depot row (Visby) given the big tank reached its
# neighbour and was left out, and its claimed outline stood empty.
LANDMARK_TANK_BY_DIAMETER_M: tuple[tuple[float, str], ...] = (
    (15.5, "FuelTank_01_grey"),            # 5.2 x 4.6 m, 8.5 m tall
    (float("inf"), "FuelTank_03_grey"),    # 16.0 x 17.5 m, 10.5 m tall
)
# A tank or silo with no room for its prefab tries this smaller one before
# it is left out: its outline was claimed, so leaving it out leaves the
# ground empty where a building stood.
LANDMARK_SMALLER: dict[str, str] = {
    "FuelTank_03_grey": "FuelTank_01_grey",
    "Silo_02_white": "Silo_01",
    "Silo_02_blue_red": "Silo_01",
    "Silo_02_red_yellow": "Silo_01",
}
# A tank with no outline.
LANDMARK_TANK_DEFAULT = "FuelTank_01_grey"

# Wayside crosses: a small calvary; shrines: a large one. Chosen by the OSM
# id. Everon has 61 small and 17 large ones (census 2026-12-16).
LANDMARK_CROSSES: tuple[str, ...] = ("CalvarySmall_01", "CalvarySmall_02")
LANDMARK_SHRINES: tuple[str, ...] = ("CalvaryLarge_01", "CalvaryLarge_02")
# Wells, by the OSM id. Well_02 is measured in green only.
LANDMARK_WELLS: tuple[str, ...] = ("Well_01", "Well_02_green")
# Well_01 stands sunk into the ground: Everon's four 0.44-0.73 m, Arland's
# ten 0.31-0.62 m below the terrain at their origin (census 2026-12-16).
# Its box reaches 1.18 m below the origin. Well_02 stands on the ground.
LANDMARK_WELL_01_SINK_M = 0.5

# A calvary turns its +Z to the nearest road within this reach (Everon: of
# the calvaries within 10 m of a road edge, most have +Z within 25 degrees
# of the road); further off it keeps its fixed yaw.
LANDMARK_FACE_ROAD_REACH_M = 30.0

# Kinds that may stand where a building is also mapped: the footprint is the
# object (a water tower drawn as building=yes). The building is dropped and
# the prefab placed, unless the building is larger than this (m2): then the
# object stands on or in a bigger building (a chimney on a factory roof) and
# is left out. Lantmateriet footprints carry no OSM tags, so this goes by
# geometry: the building whose outline holds the point.
LANDMARK_CLAIM_MAX_AREA_M2: dict[str, float] = {
    "water_tower": 900.0,
    "lighthouse": 600.0,
    "chimney": 150.0,
    "silo": 600.0,
    "storage_tank": 2500.0,
}

# The new kinds keep off buildings, water and the other objects as the masts
# do, but off the roads only as built (half the built width plus
# LANDMARK_CLEARANCE_M), not the trees' wider verge: a cross or a well may
# stand at the roadside.
LANDMARK_ROADSIDE_KINDS: tuple[str, ...] = (
    "bus_stop", "water_tower", "lighthouse", "chimney", "silo", "storage_tank",
    "cross", "well",
)

# --- #567: bus stops --------------------------------------------------------
#
# Everon (census 2026-12-16): 44 stops, 26 with a BusShed_E_01 (21 of them
# with a SignBusStop_01 2.7-6.4 m away) and 18 with the sign alone. A shed
# stands with its +Z towards the road, its centre a median 3 m outside the
# road edge; a sign 0-3 m outside it.
BUS_SHEDS: tuple[str, ...] = ("BusShed_E_01_blue", "BusShed_E_01_green")
BUS_SIGN: str = "SignBusStop_01"
# Owner decision 2026-12-16: "Otaggade hållplatser får skylt, inte kur." A
# stop gets a shed only when tagged shelter=yes (or shelter=separate: there
# is one, mapped as its own object); shelter=no and untagged stops get the
# sign alone.
BUS_SHELTER_TAGS: tuple[str, ...] = ("yes", "separate")
# A stop mapped only as public_transport=platform + bus=yes (no
# highway=bus_stop; Visby has 55) is a bus stop too. One within this
# distance of a highway=bus_stop node is the same stop, mapped twice, and
# is dropped.
BUS_PLATFORM_SAME_STOP_M = 25.0
# With a shed, the sign stands beside it as at Everon (21 of 26).
BUS_SIGN_WITH_SHED = True
# The stop belongs to the nearest road as built within this reach of the
# node; a stop further off (a bay of a bus station) is left out.
BUS_STOP_ROAD_REACH_M = 25.0
# The shed's front this far outside the built road edge: on the level road
# bed (ROAD_BED_MARGIN_M 2 m), before any roadside ditch begins. Everon
# stands them a little further off (front about 1.9 m).
BUS_SHED_EDGE_GAP_M = 1.0
# The sign this far outside the built edge (as the road signs, #311), and
# this far along the road from the shed's centre, ahead in the direction of
# travel on that side.
BUS_SIGN_EDGE_GAP_M = 1.0
BUS_SIGN_ALONG_M = 3.5
# No shed where the built ground under its box falls more than this (a
# ditch or a bank): the sign stands there instead.
BUS_SHED_MAX_DROP_M = 0.6
# A node closer to the centre line than this has no side of its own: the
# stop goes on the right of the way's direction (right-hand traffic).
BUS_STOP_ON_LINE_M = 0.5
# Roads that carry no bus: a stop is never put beside these.
BUS_STOP_NO_ROAD: tuple[str, ...] = (
    "footway", "path", "cycleway", "bridleway", "steps", "pedestrian", "track",
    "corridor", "platform",
)
# Ways a shed or sign may stand on: the sidewalk and the platform, where a
# town's stop stands (Visby: 16 of 74 stops had no room before, by their
# mapped platforms and footways). Cycleways and tracks stay clear.
BUS_STOP_STANDS_ON: tuple[str, ...] = ("footway", "pedestrian", "platform", "path")
# Which way they turn: the yaw added to the bearing from the object to the
# road. Everon: 0 for the sheds (their +Z points at the road), 180 for the
# signs (18 of 31 by a road of 4 m or more; 13 the other way).
BUS_SHED_YAW_FROM_ROAD_DEG = 0.0
BUS_SIGN_YAW_FROM_ROAD_DEG = 180.0

# Every prefab #567 may place: the setup guide speaks of bus stops and the
# rest only on a map that has one.
POINT_OBJECT_PREFABS: frozenset[str] = frozenset(
    set(BUS_SHEDS) | {BUS_SIGN}
    | {p for ladder in LANDMARK_HEIGHT_LADDERS.values() for p in ladder}
    | {p for _, p in LANDMARK_TANK_BY_DIAMETER_M}
    | {p for _, p in LANDMARK_SILO_BY_DIAMETER_M if p != "Silo_02"} | set(LANDMARK_SILO_02_COLOURS)
    | set(LANDMARK_CROSSES) | set(LANDMARK_SHRINES) | set(LANDMARK_WELLS)
)
