"""
Enfusion Workbench project generation constants.

Centralized configuration for generating Enfusion-compatible project files,
world entities, surface material mappings, and prefab paths.

Every resource path and GUID in this package is checked against the game's
own resource database (``addons/data/resourceDatabase.rdb``), last captured
from Arma Reforger 1.9.0.37 into ``tests/fixtures/vanilla_resources.json``.
``tests/test_vanilla_resources.py`` fails if a value here drifts from that
snapshot; ``python -m tests.vanilla_resources --write`` refreshes it from an
installed game after an update.
"""

import hashlib
import math

from config.terrain import (
    TERRAIN_TILE_FACES,
    MAX_TERRAIN_GRID_SIZE,
    DEFAULT_HEIGHT_SCALE,
)

# ---------------------------------------------------------------------------
# Generator version
# ---------------------------------------------------------------------------
# Single source of truth — imported by main.py for the web UI and by
# enfusion_project_generator.py to stamp into every generated file header.
# Bump here on every release; the README Docker tag pin should match.

APP_VERSION = "3.2.3"

# ---------------------------------------------------------------------------
# Base game dependency
# ---------------------------------------------------------------------------

ARMA_REFORGER_GUID = "58D0FB3206B6F859"

# ---------------------------------------------------------------------------
# Valid Enfusion terrain dimensions
# ---------------------------------------------------------------------------

# Terrain grid size = number of faces per axis. The "New Terrain" dialog
# requires it to be a multiple of the tile size (128 faces) — NOT a power of
# two (Everon is 6400). The imported heightmap PNG is faces + 1 vertices.
# Snapping is done by snap_to_tile_multiple() below.

# ---------------------------------------------------------------------------
# GenericWorldEntity environment materials — restored in v1.5.7 (issue #122)
# ---------------------------------------------------------------------------
# The v1.5.0 fix for #111 removed the entire environment block because the
# pre-1.5 form (`SkyPreset { … } PlanetPresets { … } SkyVolCloudsRenderer { … }
# OceanPreset { … }` as top-level siblings, with wrong class names) was
# rejected by Workbench as "Unknown class". That was an over-correction —
# every shipped Reforger map begins `default.layer` with a
# `GenericWorldEntity world { SkyPreset "…"; PlanetPreset { … }; CloudsRenderer
# SkyVolCloudsRenderer; CloudsPreset "…"; LensFlaresConfig "…" }` block
# (verified against BohemiaInteractive/Arma-Reforger-Samples and the Utflandia
# community map). v1.5.7 emits the correct form. The paint-crash root cause
# was the inline TerrainGridSizeX/Z + GridCellSize props on the terrain
# entity (still removed; tested in test_atlas2_alignment.py).
#
# Ocean materials (OceanMaterial/Simulation, WaterSimulation, ShoreSimulation)
# are intentionally NOT shipped. Per Atlas 2 p.5, the user drags the ocean
# materials onto the GenericWorldEntity's Environment tab in Workbench when
# their map needs water.

WORLD_ENV_SKY_PRESET = (
    "{621C7F2EC2763297}Terrains/Common/Sky/Atmosphere/Atmosphere.emat"
)
WORLD_ENV_PLANET_PRESET = [
    "{7037BF6589EEFD5D}Terrains/Common/Sky/Planets/Sun_01.emat",
    "{63C716F4064F5D43}Terrains/Common/Sky/Planets/Moon_01.emat",
    "{C8DD10DC67D45E10}Terrains/Common/Sky/Planets/Stars_01.emat",
    "{E9A96C987913DBD2}Terrains/Common/Sky/Clouds/Clouds_Distant_Semi01.emat",
]
WORLD_ENV_CLOUDS_RENDERER = "SkyVolCloudsRenderer"
WORLD_ENV_CLOUDS_PRESET = (
    "{D3683C927920C51D}Terrains/Common/Sky/Clouds/Clouds_Volumetric.emat"
)
WORLD_ENV_LENS_FLARES_CONFIG = (
    "{92489E4CCCB3D82F}Configs/LensFlares/LensFlares.conf"
)

# ---------------------------------------------------------------------------
# Terrain LOD defaults — REMOVED in v1.5.0
# ---------------------------------------------------------------------------
# The pre-1.5 generator wrote `CloseDistanceMax / CloseDistanceBlend /
# MiddleDistanceMax / MiddleDistanceBlend` (and `TerrainGridSizeX/Z`,
# `GridCellSize`, `HeightScale`, `HeightOffset`) as inline properties of
# `GenericTerrainEntity` in the layer file. The Workbench-saved reference
# shows that block is empty — those parameters live in the on-disk
# `tileMap.conf` Workbench writes when right-click → "Create new terrain"
# fires. Emitting them inline triggered the "Unknown keyword/data" cascade
# in Gunnar's error.log and was the proximate cause of the paint crash
# (issue #111).

# ---------------------------------------------------------------------------
# Surface material mapping
# ---------------------------------------------------------------------------

# Base path for all Enfusion surface materials
SURFACE_MATERIAL_BASE = "ArmaReforger/Terrains/Common/Surfaces"

# Map from our generated mask name -> Enfusion material resource path.
# Every entry below was verified against the Resource Browser inventory
# pasted by the senior World Editor creator who filed issue #151 (the
# definitive vanilla Reforger Surfaces/ folder listing). All 10 mappings
# resolve to a file that actually exists (#391 added four, read from
# the game's own terrains), so the SETUP_GUIDE can prescribe
# the exact name in every case (SURFACE_MATERIAL_VERIFIED is the full set).
#
# Pre-v1.7.4 the map referenced ForestFloor_01.emat, ForestFloor_Pine_01.emat,
# Gravel_01.emat, Sand_01.emat, Mud_01.emat, Crop_01.emat — none of which
# exist in vanilla. Workbench silently saves the missing references and NVTT
# crashes resolving them on world reopen (the "can't reopen" symptom in #151
# and a likely contributor to #138). Fixing the names is the proper cure.
SURFACE_MATERIAL_MAP = {
    # #428 (owner 2026-12-13): the base grass is Grass_02, as the open land of
    # the vanilla maps (Everon: Grass_03 17 %, Grass_02 4 %, Grass_01 0.3 %).
    # Grass_01 is vanilla's lawn: 26 % of the ground within 6 m of a house.
    "grass":        f"{SURFACE_MATERIAL_BASE}/Grass_02.emat",
    "lawn":         f"{SURFACE_MATERIAL_BASE}/Grass_01.emat",
    "forest_floor": f"{SURFACE_MATERIAL_BASE}/ForestDeciduous_01_Base.emat",
    "pine_floor":   f"{SURFACE_MATERIAL_BASE}/ForestPine_01_Base.emat",
    "asphalt":      f"{SURFACE_MATERIAL_BASE}/Asphalt_01.emat",
    # #425: runways, taxiways and aprons. Arland's terrain has Concrete_02
    # under all 21 of its 20/40 m runway and taxiway pieces (decoded from its
    # TMAT); Everon has Concrete_01 under its one runway.
    "concrete":     f"{SURFACE_MATERIAL_BASE}/Concrete_02.emat",
    "gravel":       f"{SURFACE_MATERIAL_BASE}/Pebbles_01.emat",
    "crop":         f"{SURFACE_MATERIAL_BASE}/Crop_Field_01.emat",
    # #394 C2 (owner 2026-12-12): row crops, vegetables, orchards and energy
    # wood from Jordbruksverket's parcels; cereal, oilseed and pulses stay
    # on Crop_Field_01. #450: Crop_Field_02 is cut stubble (cp_wheat_cut_01,
    # 0.2 m), so the grain fields that are cut paint it too.
    "row_crop":     f"{SURFACE_MATERIAL_BASE}/Crop_Field_02.emat",
    "dirt":         f"{SURFACE_MATERIAL_BASE}/Dirt_01.emat",
    "rock":         f"{SURFACE_MATERIAL_BASE}/Rock_01.emat",
    "sand":         f"{SURFACE_MATERIAL_BASE}/BeachGrass_01.emat",
    "water_edge":   f"{SURFACE_MATERIAL_BASE}/Dirt_02.emat",
    # #391, chosen by the owner 2026-12-12. All four are on Everon (Eden.terr
    # MATS) and all but MountainGrass_01 on Arland. Vanilla has no mire or
    # mud surface; wetland takes the tall wild grass.
    "wetland":      f"{SURFACE_MATERIAL_BASE}/Grass_03.emat",
    # #449 (owner, 2026-12-13): meadow, ley and the tall-grass patches are
    # Grass_03, the base Grass_02. The importer folds masks that share a
    # material into one layer, so a meadow beside a wetland costs one layer.
    "meadow":       f"{SURFACE_MATERIAL_BASE}/Grass_03.emat",
    "heath":        f"{SURFACE_MATERIAL_BASE}/Heather_01.emat",
    "fell":         f"{SURFACE_MATERIAL_BASE}/MountainGrass_01.emat",
    # #750: the ground of a fresh clear-cut. One surface for every kind of
    # forest: the leaf variant has the same mean colour, and a second one would
    # take a second of a block's five places.
    "clearing":     f"{SURFACE_MATERIAL_BASE}/ForestClearing_Coniferous_01.emat",
}

# #448: the colour the vanilla maps paint each surface in their colour map
# (supertexture), in sRGB code values. The engine tints a surface's plants
# (grass blades, wheat) and the distant ground with that map, so a satellite
# photo there turns grass grey-white and draws the photo's shapes into the
# game. Means of Everon's own supertexture over texels where one surface has
# at least 230/255 weight (Arland or Cain where Everon lacks the surface),
# measured 2026-12-13 on Reforger 1.9. The importer keeps the same table
# (core/src/terrain/colour.rs); change both together.
SURFACE_COLOUR_SRGB: dict[str, tuple[int, int, int]] = {
    "Grass_01": (59, 65, 40),
    "Grass_02": (57, 65, 39),
    "Grass_03": (67, 68, 44),
    "Grass_03_coastal": (67, 68, 44),
    "BeachGrass_01": (79, 76, 58),
    "MountainGrass_01": (88, 83, 65),
    "Heather_01": (67, 60, 41),
    "Crop_Field_01": (108, 97, 69),
    "Crop_Field_02": (76, 64, 48),
    "ForestConiferous_01_Base": (41, 47, 31),
    "ForestConiferous_02": (41, 47, 31),
    "ForestDeciduous_01_Base": (41, 47, 31),
    "ForestDeciduous_02": (41, 47, 31),
    "ForestPine_01_Base": (92, 78, 59),
    "ForestClearing_Coniferous_01": (86, 75, 56),
    "ForestClearing_Deciduous_01": (86, 75, 56),
    "Dirt_01": (76, 72, 60),
    "Dirt_02": (85, 78, 62),
    "Dirt_03": (80, 76, 66),
    "Pebbles_01": (91, 86, 81),
    "Pebbles_02": (75, 75, 69),
    "Rock_01": (75, 74, 69),
    "Debris_Rock_01": (73, 72, 63),
    "SeaBed_01": (53, 48, 39),
    "SulfurStream_01_bed": (70, 62, 23),
    "Asphalt_01": (72, 71, 67),
    "Concrete_01": (89, 86, 80),
    "Concrete_02": (86, 83, 79),
    "Cobblestone_01_Wave": (86, 85, 77),
}


def surface_colour(material: str) -> tuple[int, int, int]:
    """The colour-map colour of a surface material path (#448).

    Raises KeyError for a surface the table lacks: a new surface needs its
    measured colour, not a guess.
    """
    stem = material.rsplit("/", 1)[-1].removesuffix(".emat")
    return SURFACE_COLOUR_SRGB[stem]


# Materials confirmed to exist in a vanilla Reforger install's Resource Browser
# under ArmaReforger/Terrains/Common/Surfaces/. Names NOT in this set are shown
# with a "browse to find" instruction in the SETUP_GUIDE instead of a hardcoded
# path. As of v1.7.4 all 10 surfaces are verified (issue #151 Fix 4 complete).
SURFACE_MATERIAL_VERIFIED: frozenset[str] = frozenset(SURFACE_MATERIAL_MAP.keys())

# Alternative materials the user can swap to (for SETUP_GUIDE reference).
# Every alternative below is verified against the same Resource Browser
# inventory as SURFACE_MATERIAL_MAP — no fabricated names.
SURFACE_MATERIAL_ALTERNATIVES = {
    "grass": [
        f"{SURFACE_MATERIAL_BASE}/Grass_01.emat",
        f"{SURFACE_MATERIAL_BASE}/Grass_03.emat",
        f"{SURFACE_MATERIAL_BASE}/Grass_03_coastal.emat",
        f"{SURFACE_MATERIAL_BASE}/MountainGrass_01.emat",
    ],
    "lawn": [
        f"{SURFACE_MATERIAL_BASE}/Grass_03.emat",
    ],
    "forest_floor": [
        f"{SURFACE_MATERIAL_BASE}/ForestDeciduous_02.emat",
        f"{SURFACE_MATERIAL_BASE}/ForestClearing_Deciduous_01.emat",
    ],
    "pine_floor": [
        f"{SURFACE_MATERIAL_BASE}/ForestConiferous_01_Base.emat",
        f"{SURFACE_MATERIAL_BASE}/ForestConiferous_02.emat",
    ],
    "asphalt": [
        f"{SURFACE_MATERIAL_BASE}/Concrete_01.emat",
        f"{SURFACE_MATERIAL_BASE}/Concrete_02.emat",
        f"{SURFACE_MATERIAL_BASE}/Cobblestone_01_Wave.emat",
    ],
    "gravel": [
        f"{SURFACE_MATERIAL_BASE}/Pebbles_02.emat",
        f"{SURFACE_MATERIAL_BASE}/Debris_Rock_01.emat",
    ],
    # Crop_Field_02 is row_crop's own material since #394.
    "crop": [],
    "row_crop": [
        f"{SURFACE_MATERIAL_BASE}/Crop_Field_01.emat",
    ],
    "dirt": [
        f"{SURFACE_MATERIAL_BASE}/Dirt_02.emat",
        f"{SURFACE_MATERIAL_BASE}/Dirt_03.emat",
    ],
    "rock": [
        f"{SURFACE_MATERIAL_BASE}/Debris_Rock_01.emat",
        f"{SURFACE_MATERIAL_BASE}/Pebbles_01.emat",
    ],
    "sand": [
        f"{SURFACE_MATERIAL_BASE}/SeaBed_01.emat",
    ],
    "water_edge": [
        f"{SURFACE_MATERIAL_BASE}/Dirt_03.emat",
        f"{SURFACE_MATERIAL_BASE}/SulfurStream_01_bed.emat",
        f"{SURFACE_MATERIAL_BASE}/Heather_01.emat",
    ],
    "wetland": [
        f"{SURFACE_MATERIAL_BASE}/Dirt_02.emat",
        f"{SURFACE_MATERIAL_BASE}/MountainGrass_01.emat",
    ],
    "meadow": [
        f"{SURFACE_MATERIAL_BASE}/Grass_02.emat",
        f"{SURFACE_MATERIAL_BASE}/Grass_03_coastal.emat",
    ],
    "heath": [
        f"{SURFACE_MATERIAL_BASE}/MountainGrass_01.emat",
    ],
    "fell": [
        f"{SURFACE_MATERIAL_BASE}/Heather_01.emat",
        f"{SURFACE_MATERIAL_BASE}/Debris_Rock_01.emat",
    ],
    "clearing": [
        f"{SURFACE_MATERIAL_BASE}/ForestClearing_Deciduous_01.emat",
    ],
}

# Resource GUID of every material in SURFACE_MATERIAL_MAP (#305), keyed by the
# path as the game resolves it: no "ArmaReforger/" prefix. A terrain's material
# list (MATS in Terrain.terr) stores "{GUID}path"; a path without its GUID
# resolves to nothing. tests/test_vanilla_resources.py checks every pair
# against the game's resource database snapshot.
SURFACE_MATERIAL_GUIDS: dict[str, str] = {
    "Terrains/Common/Surfaces/Asphalt_01.emat": "37DC7E40C529A95A",
    "Terrains/Common/Surfaces/BeachGrass_01.emat": "FA496A6CA63EEB3D",
    "Terrains/Common/Surfaces/Concrete_02.emat": "4E613D55C8E2C7B3",
    "Terrains/Common/Surfaces/Crop_Field_01.emat": "07FC277559849F54",
    "Terrains/Common/Surfaces/Crop_Field_02.emat": "59140E36E609115B",
    "Terrains/Common/Surfaces/Dirt_01.emat": "B7455636ABA4F383",
    "Terrains/Common/Surfaces/Dirt_02.emat": "E9AD7F7514297D8C",
    "Terrains/Common/Surfaces/ForestClearing_Coniferous_01.emat": "B94AC985924177F3",
    "Terrains/Common/Surfaces/ForestDeciduous_01_Base.emat": "1D56AF99835B3D59",
    "Terrains/Common/Surfaces/ForestPine_01_Base.emat": "B065B644DA70652D",
    "Terrains/Common/Surfaces/Grass_01.emat": "5E80F5F438B08C00",
    "Terrains/Common/Surfaces/Grass_02.emat": "6D66BEE83536BCE9",
    "Terrains/Common/Surfaces/Grass_03.emat": "996EF97038EBD49D",
    "Terrains/Common/Surfaces/Heather_01.emat": "5DB25651114863A5",
    "Terrains/Common/Surfaces/MountainGrass_01.emat": "916E4B9FEFDDDAAC",
    "Terrains/Common/Surfaces/Pebbles_01.emat": "40CBF63A64D1D184",
    "Terrains/Common/Surfaces/Rock_01.emat": "F606AF5AE35A6C4C",
}

_SURFACE_MATERIAL_ADDON_PREFIX = "ArmaReforger/"


def surface_material_resource(material_path: str | None) -> str | None:
    """``{GUID}path.emat`` for a SURFACE_MATERIAL_MAP path, or None when the
    GUID is not known: never a guessed reference."""
    if not material_path:
        return None
    path = material_path
    if path.startswith(_SURFACE_MATERIAL_ADDON_PREFIX):
        path = path[len(_SURFACE_MATERIAL_ADDON_PREFIX):]
    guid = SURFACE_MATERIAL_GUIDS.get(path)
    return f"{{{guid}}}{path}" if guid else None

def parse_grid_string(value, default: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    """
    Parse the ``"<x>x<z>"`` strings the pipeline uses for per-axis terrain
    values (``heightmap.dimensions``, ``terrain_grid_size``, ``terrain_size_m``)
    into an ``(x, z)`` pair.

    A single number means a square terrain, so z mirrors x. Anything
    unparseable yields ``default`` rather than raising: a malformed metadata
    value must not abort a generation that otherwise succeeded.

    Shared by SETUP_GUIDE.md and import_manifest.json so the two cannot
    disagree about which axis is which (issue #197 was exactly that).
    """
    parts = str(value or "").lower().split("x")
    try:
        x = int(float(parts[0]))
    except (ValueError, IndexError, TypeError):
        return default
    try:
        z = int(float(parts[1]))
    except (ValueError, IndexError, TypeError):
        z = x
    return (x, z)


# Recommended import order (most specific -> least specific)
SURFACE_IMPORT_ORDER = [
    "rock", "pine_floor", "forest_floor", "asphalt",
    # #425: the airfield, paved like the roads.
    "concrete",
    "gravel", "crop", "row_crop", "dirt", "sand", "water_edge",
    # #750
    "clearing",
    # #391: grass-type surfaces after the dirt-type ones (Atlas 2), before
    # the base grass.
    "heath", "fell", "wetland", "meadow",
    # #428: the lawn round the houses, the last grass on top.
    "lawn",
]

# The base surface. Deliberately NOT in SURFACE_IMPORT_ORDER: it covers 100%
# of the terrain as the default layer, applied with "Fill surface layer"
# (SETUP_GUIDE Step 3.2), and is never painted from a mask. Listing it as a
# mask import would both duplicate the base layer and contradict the Atlas 2
# rule that the dirt-type surfaces composite on top of it.
SURFACE_BASE = "grass"


def mask_import_order(surfaces_present, *, default_surface=SURFACE_BASE) -> list[str]:
    """
    The surface masks to import, in order, for one generated map.

    Most specific first (``SURFACE_IMPORT_ORDER``), then the base surface,
    restricted to surfaces that actually have a mask on disk and excluding
    ``default_surface``, which is the filled default layer rather than a
    painted mask.

    ``surfaces_present`` is the writer's own record of the PNGs it wrote
    (``surface_mask_generator`` keeps a surface on area *or* on strong linear
    paint, #217/#218), and it is the only test applied here. The manifest used
    to drop anything at ``percentage == 0.0`` on top of that, an area test that
    discarded a written shoreline ``surface_water_edge.png`` with 30 dominant
    pixels: it shipped in the ZIP and was imported by nothing (#267).

    The default surface is the most-covered one and is usually ``grass``, but
    it can be any surface (``rock`` on a mountain map, ``pine_floor`` in a
    forest). Whatever it is, it is filled, not imported, and ``grass`` then
    needs a mask import of its own. Grass goes last: the Atlas 2 rule is that
    dirt-type surfaces are imported before grass-type ones.

    Single source of truth for ``SETUP_GUIDE.md`` Steps 3.3/3.4,
    ``import_manifest.json``, ``metadata.json``'s ``coverage.import_order``
    and ``surface_assignments.json``'s ``surface_import_order``. Those lists
    disagreeing with each other and with the files is exactly the drift this
    project has been bitten by, so none of them builds its own.
    """
    present = set(surfaces_present or ())
    order = list(SURFACE_IMPORT_ORDER) + [SURFACE_BASE]
    return [s for s in order if s in present and s != default_surface]

# ---------------------------------------------------------------------------
# Required world prefabs — paths/GUIDs/classes verified against a clean
# Workbench-saved reference at
#   …/ArmaReforgerWorkbench/addons/Testprojekt/Worlds/testworld_Layers/default.layer
# (one prefab per Atlas 2 §"Environment", produced by dragging each .et into
# the editor and saving). Every entry below appears verbatim in that file —
# anything we can't read off the reference is *not* shipped.
# ---------------------------------------------------------------------------

WORLD_PREFABS = {
    "world":            "Prefabs/World/DefaultWorld/GenericWorld_Default.et",
    "terrain":          "Prefabs/World/DefaultWorld/GenericTerrain_Default.et",
    "lighting":         "Prefabs/World/DefaultWorld/Lighting_Default.et",
    "fog":              "Prefabs/World/DefaultWorld/FogHaze_Default.et",
    "post_processing":  "Prefabs/World/DefaultWorld/GenericWorldPP_Default.et",
    "env_probe":        "Prefabs/World/DefaultWorld/EnvProbe_Default.et",
    "camera":           "Prefabs/World/Game/SCR_CameraManager.et",
    "time_weather":     "Prefabs/World/Game/TimeAndWeatherManager.et",
    "preload":          "Prefabs/World/Game/PreloadManager.et",
    "music_manager":    "Prefabs/Sounds/Music/MusicManager_Base.et",
    "radio_broadcast":  "Prefabs/Systems/Radio/RadioBroadcastManager_Everon.et",
    "forest_sync":      "Prefabs/World/Game/ForestSyncManager.et",
    "destruction":      "Prefabs/Systems/Destruction/DestructionManager.et",
    "mp_destruction":   "Prefabs/MP/MPDestructionManager.et",
    "sound_world":      "Prefabs/Sounds/SoundWorld/SoundWorld_Base.et",
}

# Per-prefab resource GUID. Workbench's resource DB requires the exact
# 16-hex GUID assigned to each prefab when it was registered — using the
# addon-level ARMA_REFORGER_GUID for all of them (the pre-1.5 mistake) made
# Workbench emit "Wrong GUID/name for resource …" and silently drop the
# prefab, which left the terrain entity uninitialised and crashed the NVTT
# bake on first brush stroke (issue #111).
WORLD_PREFAB_GUIDS: dict[str, str] = {
    # Confirmed by the maintainer on issue #159 against a correct layer file;
    # v1.7.5 and earlier emitted the world entity WITHOUT any prefab reference
    # (a bare `GenericWorldEntity world {`), the only entity we did not write
    # as a prefab instance.
    "world":            "08A95D735ECC517F",
    "terrain":          "221ABC927C672E4E",
    "lighting":         "5B2B348D9520F7C7",
    "fog":              "78D9BBF0F423FEB4",
    "post_processing":  "3AFFB0B0EC055284",
    "env_probe":        "B6B6A21399C5571B",
    "camera":           "33F9FD881E3700CC",
    "time_weather":     "A3BAF78F6F03315B",
    "preload":          "104F8505FD1871EF",
    "music_manager":    "359452CCDBDD03F6",
    "radio_broadcast":  "66B93BC296E2F977",
    "forest_sync":      "7699E66077068406",
    "destruction":      "E5B570B5F32A7BAE",
    "mp_destruction":   "9BB369F2803C6F71",
    "sound_world":      "FBE5065D0273E9E1",
}

# Class name to emit on the left of the inheritance `:` in the layer file.
# Some prefabs are instantiated by their concrete component class, others
# by generic wrappers — both forms appear verbatim in the reference layer.
WORLD_PREFAB_CLASS: dict[str, str] = {
    "world":            "GenericWorldEntity",
    "terrain":          "GenericTerrainEntity",
    "lighting":         "GenericWorldLightEntity",
    "fog":              "GenericWorldFogEntity",
    "post_processing":  "GenericWorldPPEffect",
    "env_probe":        "GameEnvironmentProbeEntity",
    "camera":           "SCR_CameraManager",
    "time_weather":     "TimeAndWeatherManagerEntity",
    "preload":          "BasePreloadManager",
    "music_manager":    "MusicManager",
    "radio_broadcast":  "RadioBroadcastManager",
    "forest_sync":      "GenericEntity",
    "destruction":      "SCR_DestructionManager",
    "mp_destruction":   "SCR_MPDestructionManager",
    "sound_world":      "SoundWorld",
}

# Two prefabs in the reference layer carry an explicit instance name
# between the class and the `:` — i.e. `<class> <instance> : "{GUID}path"`.
# All others are anonymous singletons.
WORLD_PREFAB_INSTANCE_NAME: dict[str, str] = {
    "world":    "world",
    "camera":   "SCR_CameraManager1",
    "preload":  "PreloadManager1",
}

# Country code → biome-specific AmbientSounds prefab. v1.5.0 routes every
# country to AmbientSounds_Arland because that is the only prefab whose
# GUID + path we have verified against a saved Workbench layer. The
# previous AmbientSounds_Everon entry was an unverified guess — see
# the v1.5.0 plan, Open question #1. Revisit when we have a captured
# Workbench reference line for Everon.
AMBIENT_SOUND_PREFABS: dict[str, str] = {
    "default":          "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "NO":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "SE":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "FI":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "DK":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "EE":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "LV":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
    "LT":               "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et",
}

# Per-prefab GUID for each AmbientSounds variant. Only Arland is verified
# (lifted from the reference layer line at line 34); the wrapper class for
# AmbientSounds is `GenericEntity`, identical to forest_sync, so we don't
# need a separate `AMBIENT_SOUND_CLASS` table.
AMBIENT_SOUND_PREFAB_GUIDS: dict[str, str] = {
    "Prefabs/Sounds/Environment/Arland/AmbientSounds_Arland.et": "56DA7A01AE88C7D6",
}

# Keys from WORLD_PREFABS that are emitted into the managers layer.
# Used by SETUP_GUIDE generator to render the "Bootstrap entities" status
# table and by tests to assert layer completeness. `projectile_sounds`
# and `map_entity` are dropped from the bootstrap set in v1.5.0 because
# they don't appear in the Workbench-saved reference layer (they belong
# in the GameMaster sub-scene, not the base scene).
MANDATORY_BOOTSTRAP_KEYS: tuple[str, ...] = (
    "camera",
    "time_weather",
    "sound_world",
    "forest_sync",
    "destruction",
    "mp_destruction",
    "preload",
    "radio_broadcast",
    "music_manager",
)



# ---------------------------------------------------------------------------
# Scenario sub-scene (#319, contract §11.30)
#
# The game mode and the AI world do not go in the base world. Bohemia's own
# "Game Mode Setup" World Editor plugin refuses a root world ("Please create a
# subscene for it instead, while leaving the root world intact"), and every
# vanilla Game Master world (GM_Eden, GM_Arland, GM_Cain) is a `SubScene`.
# The generator therefore writes a second world, `Worlds/GM_<Map>.ent`, whose
# only content is `SubScene { Parent "{base}Worlds/<Map>.ent" }`, with these
# entities in its `default.layer`. Measured: two SCR_AIWorld (base + scenario)
# load without a warning and the scenario's wins, so one in the base world
# would be silently ignored by any scenario built on top.
#
# The list is the plugin's Game Master template,
# `{6389BA4D41B187DC}Configs/Workbench/GameModeSetup/GameMaster.conf`; the
# classes are the prefabs' root classes, read from the game data and matching
# what the plugin writes into a saved layer.
# ---------------------------------------------------------------------------

SCENARIO_PREFABS: dict[str, str] = {
    "game_mode":    "Prefabs/MP/Modes/Editor/GameMode_Editor_Full.et",
    "perception":   "Prefabs/World/Game/PerceptionManager.et",
    "ai_world":     "Prefabs/AI/SCR_AIWorld.et",
    "map":          "Prefabs/World/Game/MapEntity.et",
}

SCENARIO_PREFAB_GUIDS: dict[str, str] = {
    "game_mode":    "DA3986AF1B5032B7",
    "perception":   "028DAEAD63E056BE",
    "ai_world":     "E0A05C76552E7F58",
    "map":          "731564B66F91B107",
}

SCENARIO_PREFAB_CLASS: dict[str, str] = {
    "game_mode":    "SCR_GameModeEditor",
    "perception":   "PerceptionManager",
    "ai_world":     "SCR_AIWorld",
    "map":          "SCR_MapEntity",
}

# The in-game map (#492). Each vanilla world's own map prefab
# (Prefabs/World/Game/Arland/MapEntity_Arland.et and the Everon and Cain ones)
# inherits MapEntity.et and sets these two properties: the .topo the map
# exporter writes (roads, buildings, areas, water, hills) and the rasterized
# background picture. Both are made by Workbench from the finished world
# (MapDataExporter; the "Export Map data" tool, the WorldDataExport plugin),
# from the scenario world, since the map entity lives there (measured: the
# base world is refused, "Map Entity not found"). The exporter names its
# files after the world it opened and accepts only a folder of the project.
MAP_GEOMETRY_PROPERTY = "Map Geometry Data"
MAP_BACKGROUND_PROPERTY = "Satellite background image"
MAP_DATA_DIR = "MapData"

# The sound map (measured 2026-12-15 on a copy of ESOK2, Workbench 1.9.0.42).
# Vanilla sets it on the SoundWorld entity (SoundWorld_Arland.et:
# Soundmap "{4590304588AAF119}worlds/Arland/Arland.smap"); our managers layer
# places bare SoundWorld_Base.et, so SoundWorld.GetMapValuesAtPos reads
# meadow = 1 everywhere: forests get meadow insects, the meadow ambient bed and
# no lake mosquitoes. Exported by the same MapDataExporter (type SOUNDMAP) from
# the BASE world (the SoundWorld is there; no map entity needed), named after
# that world. Not written by the generator: a property that names a missing
# file logs "Wrong GUID for resource" on every load.
SOUND_MAP_PROPERTY = "Soundmap"

# The scenario world's file name: vanilla's GM_<world> convention.
SCENARIO_WORLD_PREFIX = "GM_"

# Mission header value for a Game Master scenario, as the plugin's template
# and every vanilla GM header write it (a localisation key, not plain text).
SCENARIO_GAME_MODE_NAME = "#AR-Scenario_GameMode_GameMaster"
SCENARIO_PLAYER_COUNT = 64

# The world systems a Game Master scenario runs with. This is what turns saving
# on: SCR_PersistenceSystem is in no other config a GM world loads, neither
# ChimeraSystemsConfig.conf (the default) nor the game mode prefab. Every
# vanilla GM header (21_GM_Eden, 22_GM_Arland, 27_GM_Cain) names this file; the
# Game Mode Setup plugin's header template does not, so a header copied from
# the template gives a scenario that cannot save its placed objects.
SCENARIO_SYSTEMS_CONFIG = "Configs/Systems/GameMasterSystems.conf"
SCENARIO_SYSTEMS_CONFIG_GUID = "8DDC2A311929D52F"

# Navmesh ceiling (#319, contract §11.28). Every NavmeshWorldComponent of
# SCR_AIWorld.et carries `WorldSettings NavmeshWorldParams { MapMaxY 1000 }`,
# and the navmesh is not built above it: on a map lifted to 886–1 119 m the
# LowRes navmesh covered 1 of 20 probe points at or above 1 000 m, and 20 of
# 20 with MapMaxY 2000. (Soldiers/BTRlike above 1 000 m: not settled.)
# (navmesh project, component id, WorldSettings object id) as in the prefab.
NAVMESH_PROJECTS: tuple[tuple[str, str, str], ...] = (
    ("Soldiers", "5584F30E67F617AD", "50FC63B94224C505"),
    ("BTRlike",  "5584F30EEFEE1223", "50FC63B94224C505"),
    ("LowRes",   "5C8C9B750D124A63", "5C8C9B750CF2F846"),
)
NAVMESH_DEFAULT_MAP_MAX_Y = 1000
# Room above the highest ground for what stands on it (trees, masts, roofs).
NAVMESH_MAP_MAX_Y_HEADROOM_M = 100
NAVMESH_MAP_MAX_Y_STEP_M = 500


def navmesh_map_max_y(max_ground_y: float | None) -> int:
    """The `MapMaxY` a terrain needs: the prefab's 1 000 m unless the highest
    ground plus headroom reaches it, then the next multiple of 500 m above.

    `max_ground_y` is the in-game height of the highest terrain vertex (the
    elevation metadata's `max_elevation_m`). Derived, never a user input.
    """
    if max_ground_y is None:
        return NAVMESH_DEFAULT_MAP_MAX_Y
    needed = float(max_ground_y) + NAVMESH_MAP_MAX_Y_HEADROOM_M
    if needed < NAVMESH_DEFAULT_MAP_MAX_Y:
        return NAVMESH_DEFAULT_MAP_MAX_Y
    step = NAVMESH_MAP_MAX_Y_STEP_M
    return int((needed // step + 1) * step)


# Navmesh files, pre-wired (#496, contract §11.59). Per project, as in
# `{E0A05C76552E7F58}Prefabs/AI/SCR_AIWorld.et` (read from the game paks):
# (NavmeshSettings class, its object id, the BaseNavmeshFilesConfig id the
# prefab already has or None, the .nmn file-name suffix). Soldiers has no
# files config in the prefab, so the instance adds one with an id of our own
# (derived per map, `navmesh_files`). The suffixes are vanilla's naming
# (worlds/GameMaster/Navmeshes/GM_Arland.nmn, GM_Arland_vehicles.nmn) plus the
# `_LowRes` the importer's run used.
NAVMESH_WIRING: dict[str, tuple[str, str, str | None, str]] = {
    "Soldiers": ("NavmeshWorld",        "50FC63BEBE3973C5", None,               ""),
    "BTRlike":  ("ChimeraNavmeshWorld", "50FC63BEBE3973C5", "60CA9BE5536BF701", "_vehicles"),
    "LowRes":   ("NavmeshWorld",        "5C8C9B750B60C6E2", "5C90BD0EC793647D", "_LowRes"),
}
NAVMESH_DIR = "Worlds/Navmeshes"
# The `.nmn.meta` configurations, as Workbench itself wrote them on Save
# Navmesh (workbench/navmesh/addons/NavTest/Worlds/Navmeshes/*.nmn.meta,
# 2026-12-06): all six platforms, PS4/PS5 included. Packed game data has no
# `.meta` files to read this from.
NAVMESH_META_RESOURCE_CLASS = "NavMeshResourceClass"
NAVMESH_META_PLATFORMS = ("PC", "XBOX_ONE", "XBOX_SERIES", "PS4", "PS5", "HEADLESS")


def derived_guid(seed: str) -> str:
    """16 upper-case hex digits from a seed: the first 64 bits of its SHA-256.

    The one GUID scheme of the generator (``generate_guid`` delegates here),
    so a GUID the layer writes and the one the manifest states can never
    disagree.
    """
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16].upper()


def scenario_ent_guid(map_name: str) -> str:
    """The GM scenario world's ``.ent.meta`` GUID (#319): the value a headless
    ``-autogenerate "{GUID}Worlds/GM_<Map>.ent"`` takes."""
    return derived_guid(map_name + ":scenario.ent")


def navmesh_files(map_name: str) -> list[dict]:
    """The three navmesh files of a map's Game Master scenario, in
    ``NAVMESH_PROJECTS`` order (#496).

    Each: ``project``, ``component_id``, ``world_settings_id`` (the prefab's
    ``NavmeshWorldParams``), ``settings_class``, ``settings_id``,
    ``files_config_id``, ``nmn`` (package-relative path) and ``guid`` (the
    ``.nmn.meta`` GUID ``NavmeshFile`` names). GUIDs and the Soldiers files
    config id are derived from the map name: the same map always gets the
    same ones, and each seed is its own.
    """
    scenario = f"{SCENARIO_WORLD_PREFIX}{map_name}"
    out = []
    for project, component_id, world_settings_id in NAVMESH_PROJECTS:
        settings_class, settings_id, files_config_id, suffix = NAVMESH_WIRING[project]
        if files_config_id is None:
            files_config_id = derived_guid(f"{map_name}:navmesh-files-config:{project}")
        out.append({
            "project": project,
            "component_id": component_id,
            "world_settings_id": world_settings_id,
            "settings_class": settings_class,
            "settings_id": settings_id,
            "files_config_id": files_config_id,
            "nmn": f"{NAVMESH_DIR}/{scenario}{suffix}.nmn",
            "guid": derived_guid(f"{map_name}:navmesh:{project}"),
        })
    return out


def navmesh_meta(nmn: str, guid: str) -> str:
    """A ``.nmn.meta`` in the form Workbench writes on Save Navmesh."""
    configs = "".join(
        f"  {NAVMESH_META_RESOURCE_CLASS} {p}{'' if p == 'PC' else ' : PC'} {{\n  }}\n"
        for p in NAVMESH_META_PLATFORMS
    )
    return (
        "MetaFileClass {\n"
        f' Name "{{{guid}}}{nmn}"\n'
        " Configurations {\n"
        f"{configs}"
        " }\n"
        "}\n"
    )


def resolve_ambient_prefab(country_codes: list[str] | None) -> str:
    """
    Pick the biome-appropriate AmbientSounds_*.et prefab for a given set of
    country codes detected for the terrain. First matching country wins.
    Falls back to the "default" entry (AmbientSounds_Arland in v1.5.0).
    """
    if country_codes:
        for code in country_codes:
            if code in AMBIENT_SOUND_PREFABS:
                return AMBIENT_SOUND_PREFABS[code]
    return AMBIENT_SOUND_PREFABS["default"]

# ---------------------------------------------------------------------------
# Generator prefab base paths (verified from wiki Directory Structure)
# ---------------------------------------------------------------------------

# Road generators, as the World Editor's prefab library lists them:
#   PrefabLibrary/DefaultLibrary/Generators/Roads/<Asphalt|Cobblestone|Dirt>/<prefab>.et
#
# Atlas 2 (docs/Atlas2.pdf, p. 12) and Workbench layers saved up to 2025
# write this without the `DefaultLibrary/` segment. Bohemia has since split
# the library per terrain (`DefaultLibrary/`, `CainLibrary/`, and
# `RallyLibrary/` in the Rally DLC addon) and moved the files; the resource
# GUIDs did not change, so an old path still resolves by GUID. v1.18.5
# emits the current path, read from the 1.9.0.37 resource database.
#
# `Prefabs/WEGenerators/Roads/<sub>/` also exists and holds generators of the
# same names with *different* GUIDs — the two trees are not interchangeable
# in a `{GUID}path` reference.
ROAD_PREFAB_BASE = "PrefabLibrary/DefaultLibrary/Generators/Roads"
# Per-surface subdirectories — used when the SETUP_GUIDE quotes a
# fully-qualified path for the editor user to drag.
ROAD_PREFAB_SUBDIRS: dict[str, str] = {
    "asphalt": "Asphalt",
    "cobblestone": "Cobblestone",
    "dirt": "Dirt",       # also hosts gravel trail prefabs
    "gravel": "Dirt",     # RG_TrailGravel_01 / RG_Road_Forest_01 live here
}
# Forest / Lake generator directories. Both exist in the 1.9.0.37 resource
# database (`FG_Forest_Pine1.et`, `LG_Lake_01.et`, …). The
# KNOWN_FOREST_PREFABS / KNOWN_LAKE_PREFABS catalogues still ship empty:
# a path is not enough, each entry needs its own resource GUID as well.
FOREST_PREFAB_BASE = "Prefabs/WEGenerators/Forest"
LAKE_PREFAB_BASE = "Prefabs/WEGenerators/Water/Lake"

# ---------------------------------------------------------------------------
# Project file generation
# ---------------------------------------------------------------------------

# Default modding directory (verified from wiki "Mod Project Setup")
DEFAULT_ADDON_DIR = r"%userProfile%\Documents\My Games\ArmaReforgerWorkbench\addons"

# Platform configurations included in addon.gproj
PLATFORM_CONFIGS = ["PC", "XBOX_ONE", "XBOX_SERIES", "PS4", "PS5", "HEADLESS"]

# Resource class configurations included in .meta files
RESOURCE_CLASS_CONFIGS = {
    "ent": "ENTResourceClass",
    "conf": "CONFResourceClass",
    "layer": "LayerResourceClass",
}

# Characters allowed in Enfusion project names
PROJECT_NAME_ALLOWED_CHARS = set(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "_- ."
)

# Maximum project name length
PROJECT_NAME_MAX_LENGTH = 64

# ---------------------------------------------------------------------------
# Enfusion block system constants
# ---------------------------------------------------------------------------

# One block = 32x32 faces at highest LOD (33x33 vertices)
BLOCK_FACE_SIZE = 32
BLOCK_VERTEX_SIZE = BLOCK_FACE_SIZE + 1  # 33

# Maximum surfaces per block
MAX_SURFACES_PER_BLOCK = 5

# "Surface layer weight bits" in the New Terrain dialog. 8 bits is the engine
# default and is what gives MAX_SURFACES_PER_BLOCK surfaces per block.
SURFACE_LAYER_WEIGHT_BITS = 8

# ---------------------------------------------------------------------------
# import_manifest.json — the machine-readable import contract
# ---------------------------------------------------------------------------

# Bumped only on a BREAKING change to the manifest layout: a removed or
# renamed key, or a changed meaning/unit. Adding an optional key does not
# bump it, so a reader that checks `schema_version == N` keeps working.
# Any consumer must refuse a manifest whose major version it does not know.
IMPORT_MANIFEST_SCHEMA_VERSION = 1

# Written to the project root, beside SETUP_GUIDE.md, so an importer can find
# it without knowing the Reference/ layout.
IMPORT_MANIFEST_FILENAME = "import_manifest.json"

# Maximum ShapePoints per SplineShapeEntity.
# The Enfusion World Editor renderer freezes on very complex polygon splines
# (e.g. raw OSM forest boundaries can exceed 1 500 vertices).  Any ring that
# exceeds this limit is simplified with Ramer-Douglas-Peucker before emission.
MAX_SPLINE_POINTS = 200

# Tighter cap for "natural" splines (forests, lakes, rivers, wetlands).
# Atlas 2's manual workflow shows humans hand-clicking ~5–20 vertices for
# typical features — over-detailed splines look unnatural and make the World
# Editor sluggish.  Roads keep the looser MAX_SPLINE_POINTS because their
# shapes are dictated by real-world geometry and tested at that cap.
MAX_SPLINE_POINTS_NATURAL = 120

# Recommended max externally-generated masks (leave room for manual refinement)
RECOMMENDED_MAX_EXTERNAL_MASKS = 3

# Surface mask pixel threshold for "meaningful coverage" in block analysis
BLOCK_SURFACE_THRESHOLD = 10  # out of 255

# ---------------------------------------------------------------------------
# Surface mask save rule (issue #217)
# ---------------------------------------------------------------------------
# A mask ships if it covers enough of the map OR if it is strongly painted on
# at least MIN_STRONG_SURFACE_PIXELS pixels. The area test alone discards
# *linear* surfaces: roads are thin (a 6 m road is 3 px at 2 m/px), so even one
# crossing the whole map covers a tiny fraction of its area — and the area bar
# scales with map size while a road's width does not. On the map reported in
# #217 the bar was 16777 px and a real 13-segment asphalt network had 3911, so
# the main north-south road shipped as splines with no surface to paint, while
# `water_edge` (strongly painted nowhere at all) was kept for hugging enough
# shoreline.
#
# 512 px is ~2048 m² at 2 m/px — roughly a 340 m stretch of single-lane road.
# Low enough to keep any road worth driving, high enough that anti-aliased
# polygon fringes never reach it (those are dim, and the intensity test filters
# them first). Deliberately absolute, not a fraction.
MIN_STRONG_SURFACE_PIXELS = 512

# Intensity above which a pixel counts as *strongly* painted. Matches the
# `pixels_dominant` measure in compute_coverage_stats, so the save rule and the
# reported coverage stats agree about what "painted" means.
STRONG_SURFACE_INTENSITY = 128


def snap_to_tile_multiple(face_count: float) -> int:
    """
    Snap a terrain grid size (faces per axis) to a valid Enfusion value.

    The "New Terrain" dialog requires the terrain grid size to be a multiple of
    the tile size (``TERRAIN_TILE_FACES`` = 128) — not a power of two. Its own
    size label spells the rule out: "Terrain grid size (multiple of tile size =
    block size %1 x %2 = %3)", i.e. 32 faces per block x 4 blocks per tile.
    The requested value is rounded to the nearest tile multiple and clamped to
    ``[TERRAIN_TILE_FACES, MAX_TERRAIN_GRID_SIZE]``. The imported heightmap PNG
    is ``face_count + 1`` pixels per axis.

    **Rounds halves up, deliberately.** Python's built-in ``round()`` is
    banker's rounding: it sends an exact half to the *even* tile count, so 2.5
    tiles rounded down to 2 while 3.5 rounded up to 4. JavaScript's
    ``Math.round()`` rounds halves up unconditionally, so the browser and the
    pipeline disagreed on every odd half-tile — a 640 m axis (2.5 tiles) drew
    as 768 m on the map and generated as 512 m. The user saw one terrain and
    got another, silently. Reported by OrcVole on issue #197.

    ``deriveAxis()`` in ``static/js/app.js`` must stay in step with this.

    **Pass the raw ``metres / cell_size``, not a pre-rounded face count.**
    Rounding to whole faces first and to whole tiles second is a double
    rounding, and it does not agree with the browser's single step: a 383 m
    axis is 191.5 faces, which pre-rounds to 192 = exactly 1.5 tiles and then
    up to 2, where one step gives 1.496 tiles and therefore 1. That accounted
    for 127 of the frontend/backend disagreements between 100 m and 40 km.

    Args:
        face_count: Desired number of terrain faces per axis. May be
            fractional — that is the point.

    Returns:
        A valid terrain grid size — a multiple of 128.
    """
    tiles = max(1, math.floor(face_count / TERRAIN_TILE_FACES + 0.5))
    snapped = tiles * TERRAIN_TILE_FACES
    return max(TERRAIN_TILE_FACES, min(snapped, MAX_TERRAIN_GRID_SIZE))


def snap_terrain_faces(face_count: float) -> int:
    """Snap a terrain grid size **upwards** to a valid Enfusion value.

    Like :func:`snap_to_tile_multiple`, but always rounds up. Used when the
    grid is derived from the terrain's true projected extent (issue #203): the
    terrain has to *contain* the area the user drew, and the surplus is
    absorbed as margin around it rather than by scaling the content. Rounding
    to nearest would shrink the terrain below the drawn area up to half the
    time and clip the edges off.

    Args:
        face_count: Desired number of terrain faces per axis. May be
            fractional.

    Returns:
        A valid terrain grid size — a multiple of ``TERRAIN_TILE_FACES``.
    """
    tiles = max(1, math.ceil(face_count / TERRAIN_TILE_FACES - 1e-9))
    snapped = tiles * TERRAIN_TILE_FACES
    return max(TERRAIN_TILE_FACES, min(snapped, MAX_TERRAIN_GRID_SIZE))


def compute_height_scale(min_elevation: float, max_elevation: float) -> float:
    """
    Compute the Enfusion height scale for a given elevation range.

    Height scale maps the 16-bit heightmap range (0-65535) to real-world metres.
    Formula: height_scale = elevation_range / 65535

    Args:
        min_elevation: Minimum elevation in metres.
        max_elevation: Maximum elevation in metres.

    Returns:
        Height scale value for Enfusion terrain entity.
    """
    elev_range = max(max_elevation - min_elevation, 0.01)
    return elev_range / 65535.0


# Fraction of the vertical range reserved below world zero by the New Terrain
# dialog's "Zero height to entity coord" field (default 10%). This is how much
# of the 16-bit band can represent below-sea-level (negative) elevations.
ZERO_HEIGHT_TO_ENTITY_FRACTION = 0.10

# Clean, typeable height-scale values to climb when the engine default cannot
# represent the map's absolute elevation span. Each is a power-of-two fraction
# so it reads cleanly in the World Editor dialog.
HEIGHT_SCALE_LADDER = (0.03125, 0.0625, 0.125, 0.25, 0.5, 1.0)


def pick_clean_height_scale(
    min_elevation: float,
    max_elevation: float,
    zero_fraction: float = ZERO_HEIGHT_TO_ENTITY_FRACTION,
) -> float:
    """
    Pick the height-scale value the user should type into the "New Terrain"
    dialog.

    Heightmaps are imported as **metres relative to the lowest land point**,
    which the generator re-datums to world Y = 0 (issue #165), with *Resample
    heights* off, so the dialog's height scale only needs
    to be large enough to *represent* the elevation span — it does not rescale
    the data. Per Atlas 2 (p.4) the engine default ``0.03125`` is correct for
    almost every real-world map, so we return it unless the absolute span
    genuinely does not fit, in which case we climb a ladder of clean
    power-of-two fractions. Avoids the un-typeable ``range / 65535`` (issue #142).

    With height scale ``hs`` and a "Zero height to entity coord" reserve of
    ``zero_fraction`` (default 10%), the representable band is::

        [ -hs * 65535 * zero_fraction ,  +hs * 65535 * (1 - zero_fraction) ]

    Args:
        min_elevation: Minimum absolute elevation in metres (may be negative).
        max_elevation: Maximum absolute elevation in metres.
        zero_fraction: Fraction of the range reserved below zero.

    Returns:
        A clean height-scale value that represents the span, defaulting to the
        engine default ``DEFAULT_HEIGHT_SCALE``.
    """
    for hs in HEIGHT_SCALE_LADDER:
        upper = hs * 65535.0 * (1.0 - zero_fraction)
        lower = -hs * 65535.0 * zero_fraction
        if max_elevation <= upper and min_elevation >= lower:
            return hs
    # Span exceeds the cleanest ladder value (e.g. >5800 m of relief); fall back
    # to the smallest scale that physically represents the full span.
    span = max(max_elevation - min_elevation, 0.01)
    return max(DEFAULT_HEIGHT_SCALE, span / 65535.0)


def compute_terrain_size(face_count: int, cell_size: float) -> float:
    """
    Compute total terrain size in metres.

    Args:
        face_count: Number of terrain faces (power of 2).
        cell_size: Grid cell size in metres.

    Returns:
        Total terrain dimension in metres.
    """
    return face_count * cell_size
