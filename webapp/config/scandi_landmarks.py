"""
Landmarks and street objects of Arma Scandinavian Objects (issue #766).

What a map with the pack gets beside its buildings (``config.scandi_objects``):

* the base game's bus shelter and stop sign, and its water tower, become the
  pack's (``services.landmarks`` still decides where they stand);
* what the base game has no model for, and is fetched only when the pack is
  on (``services.osm_service.fetch_street_objects``): petrol stations,
  recycling stations, post boxes, telephone boxes, notice boards, flagpoles
  and playgrounds mapped as a point;
* a playground area large enough gets the pack's whole playground in place
  of single pieces (``services.playgrounds``).

Provenance: as ``config.scandi_objects``; every row is checked against
``tests/fixtures/object_pack_scandi_objects.json``. The petrol station as a
whole and its pump have been measured but not yet tried in play
(addon version 1.0.0); those turned in 1.0.7 are described there.
"""

from __future__ import annotations

from config.land_use_sites import SitePrefab
from config.landmarks import LANDMARK_PREFABS, LandmarkPrefab
from config.scandi_objects import SCANDI_PACK_KEY


def _row(path: str, guid: str, cls: str, relative_y: bool,
         mins: tuple[float, float, float], maxs: tuple[float, float, float]) -> LandmarkPrefab:
    return LandmarkPrefab(
        path="Prefabs/" + path, guid=guid, cls=cls,
        size_x=round(maxs[0] - mins[0], 3), size_z=round(maxs[2] - mins[2], 3), height=maxs[1],
        centre_x=round((mins[0] + maxs[0]) / 2, 3), centre_z=round((mins[2] + maxs[2]) / 2, 3),
        relative_y=relative_y)


SCANDI_LANDMARKS: dict[str, LandmarkPrefab] = {
    "SO_Vattentorn_Svamp": _row("Structures/Industrial/Nordic/Vattentorn/SO_Vattentorn_Svamp.et", "BBF7B41DC920F06B",
        "SCR_DestructibleBuildingEntity", True, (-10.86, -0.6, -10.86), (10.86, 31.6, 11.23)),
    "SO_Vattentorn_Tegel": _row("Structures/Industrial/Nordic/Vattentorn/SO_Vattentorn_Tegel.et", "1FB8B526DDDB4F8E",
        "SCR_DestructibleBuildingEntity", True, (-5.16, -0.6, -5.16), (5.16, 28.152, 5.16)),
    "SO_Bensinstation_Mackapar": _row("Structures/Commercial/Nordic/SO_Bensinstation_Mackapar.et", "43B183B7A4F5C96C",
        "SCR_DestructibleBuildingEntity", True, (-14.1, -0.5, -9.6), (14.1, 1.55, 22.1)),
    "SO_Bensinstation_Skarmtak": _row("Structures/Commercial/Nordic/SO_Bensinstation_Skarmtak.et", "D2C2903BE8533077",
        "SCR_DestructibleBuildingEntity", True, (-8.02, -0.5, -4.52), (8.02, 5.6, 4.52)),
    "SO_Bensinstation_Prisskylt": _row("Structures/Commercial/Nordic/SO_Bensinstation_Prisskylt.et", "3563739CB818DE80",
        "SCR_DestructibleBuildingEntity", True, (-1.25, -0.5, -0.45), (1.25, 6.06, 0.45)),
    "SO_Bensinpump_01": _row("Structures/Commercial/Nordic/SO_Bensinpump_01.et", "AC677FDA8A9378C4",
        "GenericEntity", True, (-0.66, 0.0, -0.29), (0.66, 2.12, 0.29)),
    "SO_Busskur_Glas_01": _row("Props/Nordic/Utemiljo/SO_Busskur_Glas_01.et", "16F67398647AE148",
        "GenericEntity", False, (-1.88, -0.4, -0.82), (1.88, 2.36, 1.0)),
    "SO_Busskur_Tra_01": _row("Props/Nordic/Utemiljo/SO_Busskur_Tra_01.et", "9E38FB103CBA812B",
        "GenericEntity", False, (-1.772, -0.35, -1.09), (1.772, 2.537, 1.172)),
    "SO_Hallplats_01": _row("Props/Nordic/Utemiljo/SO_Hallplats_01.et", "BA09A5BC49F8049C",
        "GenericEntity", False, (-0.28, -0.6, -0.16), (0.28, 2.765, 0.16)),
    "SO_Atervinningsstation_01": _row("Props/Nordic/Utemiljo/SO_Atervinningsstation_01.et", "F253346C691A9742",
        "GenericEntity", False, (-6.0, -0.6, -1.25), (7.321, 2.115, 1.68)),
    "SO_Lekplats_01": _row("Props/Nordic/Utemiljo/SO_Lekplats_01.et", "D373F930AC62B828",
        "GenericEntity", False, (-5.868, -0.6, -3.993), (6.049, 2.825, 4.47)),
    "SO_Postlada_Gul": _row("Props/Nordic/Smaobjekt/SO_Postlada_Gul.et", "15B93D459011D0D5",
        "GenericEntity", False, (-0.252, -0.5, -0.185), (0.252, 1.447, 0.215)),
    "SO_Telefonkiosk_01": _row("Structures/Infrastructure/Nordic/Telefonkiosk/SO_Telefonkiosk_01.et", "E34E1E3EF2549805",
        "SCR_DestructibleBuildingEntity", True, (-0.655, -0.5, -0.655), (0.655, 2.5, 0.655)),
    "SO_Anslagstavla_Tatort_01": _row("Props/Nordic/Smaobjekt/SO_Anslagstavla_Tatort_01.et", "DC693014BD68C080",
        "GenericEntity", False, (-1.499, -0.6, -0.152), (1.187, 2.57, 0.152)),
    "SO_Anslagstavla_Tatort_01_Sliten": _row("Props/Nordic/Smaobjekt/SO_Anslagstavla_Tatort_01_Sliten.et", "B82C6B7E1CBBB6BC",
        "GenericEntity", False, (-1.499, -0.6, -0.152), (1.187, 2.57, 0.152)),
    "SO_Anslagstavla_Landsbygd_01": _row("Props/Nordic/Smaobjekt/SO_Anslagstavla_Landsbygd_01.et", "5AA6FD51185E23A2",
        "GenericEntity", False, (-1.98, -0.7, -0.47), (1.98, 2.151, 0.47)),
    "SO_Flaggstang_Flagga": _row("Props/Nordic/Utemiljo/SO_Flaggstang_Flagga.et", "78EF928BD2586A3B",
        "GenericEntity", False, (-0.32, -0.5, -0.32), (0.32, 10.155, 0.32)),
    "SO_Flaggstang_Vimpel": _row("Props/Nordic/Utemiljo/SO_Flaggstang_Vimpel.et", "0994139CC99681A7",
        "GenericEntity", False, (-0.32, -0.5, -0.32), (0.32, 10.155, 0.32)),
    "SO_Flaggstang_Tom": _row("Props/Nordic/Utemiljo/SO_Flaggstang_Tom.et", "5F38D262C2249DF6",
        "GenericEntity", False, (-0.32, -0.5, -0.32), (0.32, 10.155, 0.32)),
}


def landmark_row(name: str) -> LandmarkPrefab:
    """The measured prefab ``name``, the base game's or the pack's."""
    return SCANDI_LANDMARKS.get(name) or LANDMARK_PREFABS[name]


# --- In place of the base game's ---------------------------------------------
# A stop with a shelter: glass in a built-up place, wood outside it.
SHELTER_TOWN, SHELTER_COUNTRY = "SO_Busskur_Glas_01", "SO_Busskur_Tra_01"
# The stop sign, its front (+Z) to the road.
STOP_SIGN = "SO_Hallplats_01"
# On ground that falls, an object written at an altitude stands half way up
# the fall and at most this far above its lowest corner: the shelters' posts,
# the shortest, go 0.35 m down. (A shelter stands all the way up it.)
STAND_IN_M = 0.3

WATER_TOWER_WIDE, WATER_TOWER_BRICK = "SO_Vattentorn_Svamp", "SO_Vattentorn_Tegel"
# An outline at least this wide is the mushroom tower (its bowl is 22 m
# across), a narrower one the brick tower (10 m). Without an outline the OSM
# id chooses.
WATER_TOWER_WIDE_FROM_M = 15.0
# The ground may fall this much under a tower (its foundation is 0.6 m);
# on a steeper plot the base game's stands, whose foundation is 1.6 m.
WATER_TOWER_MAX_DROP_M = 0.6

# "Built-up": at least this many buildings within this distance.
TOWN_REACH_M = 150.0
TOWN_MIN_BUILDINGS = 12

# --- Points of their own -------------------------------------------------------
# kind -> prefabs, one chosen by the OSM id.
STREET_OBJECTS: dict[str, tuple[str, ...]] = {
    "fuel": ("SO_Bensinstation_Mackapar",),
    "fuel_canopy": ("SO_Bensinstation_Skarmtak",),
    "fuel_sign": ("SO_Bensinstation_Prisskylt",),
    "recycling": ("SO_Atervinningsstation_01",),
    "playground_point": ("SO_Lekplats_01",),
    "post_box": ("SO_Postlada_Gul",),
    "telephone": ("SO_Telefonkiosk_01",),
    "notice_board": ("SO_Anslagstavla_Tatort_01", "SO_Anslagstavla_Tatort_01_Sliten"),
    "flagpole": ("SO_Flaggstang_Flagga", "SO_Flaggstang_Vimpel"),
}
NOTICE_BOARD_COUNTRY = "SO_Anslagstavla_Landsbygd_01"
FLAGPOLE_BARE = "SO_Flaggstang_Tom"
FUEL_PUMP = "SO_Bensinpump_01"
# Swedish through and through: the yellow post box, the stop sign and the
# flag. Norwegian and Danish maps get the base game's sign, a bare flagpole
# and no post box.
SWEDISH_ONLY: frozenset[str] = frozenset({"post_box"})

# The side turned to the road, as a compass bearing in the prefab's own frame.
STREET_FRONT_DEG: dict[str, float] = {"fuel": 0.0, "telephone": 0.0}
# How far the road may be for the object to face it, and to be moved by it.
STREET_ROAD_REACH_M: dict[str, float] = {"fuel": 60.0, "fuel_sign": 60.0}
STREET_ROAD_REACH_DEFAULT_M = 30.0
# A node is often mapped on a wall, a kerb or a path. The object is tried
# where it is mapped, then in steps towards and away from its road, never
# across it, this far.
STREET_SHIFT_STEP_M = 0.5
STREET_SHIFT_MAX_M: dict[str, float] = {"fuel": 8.0}
STREET_SHIFT_DEFAULT_M = 4.0
# The clear ground kept round each; the small ones may stand close to a wall.
STREET_CLEARANCE_M: dict[str, float] = {
    "fuel": 0.5, "recycling": 0.5, "playground_point": 1.0, "fuel_canopy": 0.0}
STREET_CLEARANCE_DEFAULT_M = 0.1
# The most the ground may fall under the box ("level ground" in the addon's
# list); a small object stands on any.
STREET_MAX_DROP_M: dict[str, float] = {
    "fuel": 0.15, "fuel_canopy": 0.3, "fuel_sign": 0.4, "recycling": 0.35,
    "playground_point": 0.35}

# --- Petrol stations (services.fuel_stations) ------------------------------------
# Buildings that belong to an amenity=fuel mapped as a point: a canopy
# (building=roof) and a shop within these distances of it.
FUEL_CANOPY_REACH_M = 25.0
FUEL_SHOP_REACH_M = 40.0
# A canopy's outline, m² (the pack's is 145).
FUEL_CANOPY_AREA_M2: tuple[float, float] = (40.0, 600.0)
# The pumps' places under the canopy, metres along it from the middle.
FUEL_PUMPS_ALONG_M: tuple[float, ...] = (-4.0, 4.0)
# The price sign stands this far outside the road's built edge, its broad
# side across the road so that it reads along it.
FUEL_SIGN_EDGE_GAP_M = 1.5
FUEL_SIGN_ALONG_M: tuple[float, ...] = (0.0, 8.0, -8.0, 16.0, -16.0)

# --- Level ground (services.prepared_ground) -----------------------------------------
# The kinds placed and levelled in the heightmap step, in this order. Their
# asphalt lies 0.04 m above the ground and a shelter's floor at it, so the
# ground must not rise inside the box. (STREET_MAX_DROP_M is for one that
# could not be levelled there.)
PREPARED_KINDS: tuple[str, ...] = ("fuel", "fuel_canopy", "fuel_sign", "bus_stop")
# The most a vertex under one is moved, and the ring over which the ground
# returns: at least so wide, and so many metres per metre moved. By the
# road the ditch is filled in (measured 1.0-1.25 m deep), as for a real stop.
PREPARED_MAX_CHANGE_M: dict[str, float] = {
    "fuel": 1.0, "fuel_canopy": 1.0, "fuel_sign": 1.6, "bus_stop": 1.6}
PREPARED_DRIVE_MAX_CHANGE_M = 2.0
# Ground that may not be moved is level enough with this much fall.
PREPARED_LEVEL_ENOUGH_M = 0.1
# A road's ground is not moved, so a shelter whose box reaches it can keep a
# fall. It is then tried this far away on its own side of the road, in steps,
# until the ground under it is level (#801).
SHELTER_SHIFT_STEP_M = 0.5
SHELTER_SHIFT_MAX_M = 4.0
PREPARED_RING_M = 3.0
PREPARED_RING_PER_M = 3.0
# A road edge this near sets the level.
PREPARED_ROAD_LEVEL_REACH_M = 6.0
# Kept to every road beyond the usual gap, as the spline Workbench builds may
# run a few centimetres beside the mapped line.
PREPARED_ROAD_MARGIN_M = 0.2
# Asphalt round them, metres from the box. A station also gets a drive out to
# the street, over the ditch, when its edge is at most this far, no building is
# in the way and no service road is mapped at it.
APRON_REACH_M: dict[str, float] = {"fuel": 3.0, "fuel_canopy": 3.0, "bus_stop": 0.75}
APRON_ROAD_REACH_M = 30.0
# No bush or tree is rooted this near the pack's objects and aprons: a bush
# reaches 1-2 m from its stem.
PLANT_CLEARANCE_M = 2.0

# --- Playground areas --------------------------------------------------------------
def _site(name: str) -> SitePrefab:
    p = SCANDI_LANDMARKS[name]
    hx, hz = p.size_x / 2, p.size_z / 2
    return SitePrefab(p.path, p.guid, p.cls, p.relative_y,
                      (p.centre_x - hx, 0.0, p.centre_z - hz),
                      (p.centre_x + hx, p.height, p.centre_z + hz))


PACK_PLAYGROUND: dict[str, SitePrefab] = {SCANDI_PACK_KEY: _site("SO_Lekplats_01")}
