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
LANDMARK_MAN_MADE_VALUES: tuple[str, ...] = ("mast", "tower")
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
    "man_made=lighthouse|beacon": "not in this step",
    "man_made=water_tower": "not in this step",
    "man_made=chimney|silo|storage_tank": "usually part of a building",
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
