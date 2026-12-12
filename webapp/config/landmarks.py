"""Point objects from OSM (#390): runways and taxiways, masts and towers,
single boulders.

Which kinds are built was the owner's choice (2026-12-12), from an inventory
of three reference maps (Lillehammer, Visby, Hamar) against the base game's
resource database:

* ``aeroway=runway|taxiway`` (paved): the concrete runway road generators,
  levelled like the road bed (config.roads ``AEROWAY_*``).
* ``man_made=mast``, and ``man_made=tower`` with ``tower:type=communication``:
  the transmitter tower in three heights.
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
LANDMARK_MAN_MADE_VALUES: tuple[str, ...] = ("mast", "tower")
LANDMARK_NATURAL_VALUES: tuple[str, ...] = ("stone",)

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

# Filled from the Workbench probe; see the module docstring.
LANDMARK_PREFABS: dict[str, LandmarkPrefab] = {}

# A mast or communication tower by its `height` tag: the shortest
# transmitter tower at least as tall, else the tallest. Untagged: the medium.
LANDMARK_TOWER_LADDER: tuple[str, ...] = ()
LANDMARK_TOWER_DEFAULT: str = ""

# A boulder, chosen by the OSM id so a map is the same on every run.
LANDMARK_STONES: tuple[str, ...] = ()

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
    "aeroway=apron": "an area; no object, only paint, not in this step",
    "aeroway=helipad|hangar|terminal|windsock|…": "not in this step; hangars "
                                                  "and terminals are buildings",
    "aeroway=runway|taxiway (unpaved)": "the base game has concrete runways "
                                        "only; a grass strip is not drawn",
    "aeroway=runway|taxiway (area=yes)": "an outline, not a centre line",
    "natural=bare_rock|cliff|scree": "areas and lines, not points",
    "elements with building=*": "the buildings layer places them",
}
