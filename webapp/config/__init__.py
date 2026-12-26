"""
Application configuration package.

Re-exports all configuration values from sub-modules so that existing
``from config import X`` statements continue to work unchanged.

Configuration is split into focused modules:
- paths: BASE_DIR, OUTPUT_DIR, HOST, PORT
- countries: COUNTRY_CRS, COUNTRY_NAMES, TREELINE_ELEVATION
- elevation: CountryElevationConfig, ELEVATION_CONFIGS, EU_DEM_CONFIG, API keys
- roads: ROAD_DEFAULT_SURFACE, OSM_ROAD_TAGS, ROAD_DEFAULT_WIDTH, ROAD_ENFUSION_PREFAB, KNOWN_ROAD_PREFABS, validate_road_prefab
- buildings: BUILDING_PREFAB_BASE, KNOWN_BUILDING_PREFABS, validate_building_prefab
- surfaces: SURFACE_CLASSES
- endpoints: OVERPASS_*, OPENTOPOGRAPHY_*, SENTINEL2_*
- terrain: MAX_TERRAIN_GRID_SIZE, TERRAIN_TILE_FACES, DEFAULT_GRID_CELL_SIZE, height scale defaults
"""

# Paths & server
from config.paths import BASE_DIR, OUTPUT_DIR, HOST, PORT

# Country data
from config.countries import (
    COUNTRY_CRS, COUNTRY_NAMES, TREELINE_ELEVATION,
)

# Elevation APIs
from config.elevation import (
    CountryElevationConfig, ELEVATION_CONFIGS, EU_DEM_CONFIG, ELEVATION_FETCH_PAD_M,
    OPENTOPOGRAPHY_API_KEY,
    DATAFORDELER_API_KEY, NLS_FINLAND_API_KEY,
)

# Lantmäteriet (Sweden)
# Re-exported for convenience, but `from config import LANTMATERIET_CONFIG`
# takes the same stale snapshot described in config/lantmateriet.py. Service
# code imports the module and reads the attribute instead.
from config.lantmateriet import LantmaterietConfig, LANTMATERIET_CONFIG

# Road classification
from config.roads import (
    ROAD_DEFAULT_SURFACE, OSM_ROAD_TAGS,
    ROAD_DEFAULT_WIDTH, ROAD_ENFUSION_PREFAB,
    KNOWN_ROAD_PREFABS, validate_road_prefab,
)

# Building classification
from config.buildings import (
    BUILDING_PREFAB_BASE, KNOWN_BUILDING_PREFABS, validate_building_prefab,
)

# Forest classification
from config.forests import (
    KNOWN_FOREST_PREFABS, validate_forest_prefab, forest_type_from_osm,
)

# Lake / water-body classification
from config.lakes import (
    KNOWN_LAKE_PREFABS, validate_lake_prefab,
    LAKE_RING_BUFFER_M, LAKE_MAX_DEPTH_M, LAKE_SHORE_SLOPE_M_PER_M,
)


# Surface classes
from config.surfaces import SURFACE_CLASSES

# External API endpoints
from config.endpoints import (
    OVERPASS_ENDPOINTS, OVERPASS_ENDPOINT, OVERPASS_FALLBACK_ENDPOINT,
    OVERPASS_PLANET_ENDPOINTS, OVERPASS_REGIONAL_ENDPOINTS,
    overpass_planet_endpoints, overpass_status_url,
    OVERPASS_TIMEOUT, OVERPASS_HTTP_TIMEOUT, OVERPASS_PROBE_TIMEOUT,
    OVERPASS_RETRY_HTTP_TIMEOUT,
    OVERPASS_MERGED_TIMEOUT, OVERPASS_MERGED_HTTP_TIMEOUT,
    OVERPASS_CACHE_ENABLED, OVERPASS_CACHE_TTL_HOURS, OVERPASS_CACHE_MAX_MB,
    OPENTOPOGRAPHY_ENDPOINT,
    SENTINEL2_WMS_ENDPOINT, SENTINEL2_WMTS_URL,
)

# Terrain defaults
from config.terrain import (
    MAX_MAP_EXTENT_M, MAX_TERRAIN_GRID_SIZE, TERRAIN_TILE_FACES,
    BLOCKS_PER_TILE,
    DEFAULT_GRID_CELL_SIZE,
    DEFAULT_HEIGHT_SCALE, ENFUSION_HEIGHT_SCALE_DEFAULT,
    ENFUSION_MAX_SURFACES_PER_BLOCK, DEFAULT_TARGET_CRS,
)

# Enfusion Workbench project generation
from config.enfusion import (
    ARMA_REFORGER_GUID,
    SURFACE_MATERIAL_MAP, SURFACE_MATERIAL_ALTERNATIVES,
    SURFACE_MATERIAL_BASE, SURFACE_IMPORT_ORDER,
    SURFACE_BASE, mask_import_order,
    WORLD_PREFABS, WORLD_PREFAB_GUIDS, WORLD_PREFAB_CLASS,
    WORLD_PREFAB_INSTANCE_NAME, MANDATORY_BOOTSTRAP_KEYS,
    AMBIENT_SOUND_PREFABS, AMBIENT_SOUND_PREFAB_GUIDS, resolve_ambient_prefab,
    SCENARIO_PREFABS, SCENARIO_PREFAB_GUIDS, SCENARIO_PREFAB_CLASS,
    SCENARIO_WORLD_PREFIX, SCENARIO_GAME_MODE_NAME, SCENARIO_PLAYER_COUNT,
    SCENARIO_SYSTEMS_CONFIG, SCENARIO_SYSTEMS_CONFIG_GUID,
    NAVMESH_PROJECTS, NAVMESH_DEFAULT_MAP_MAX_Y, navmesh_map_max_y,
    NAVMESH_WIRING, NAVMESH_DIR, NAVMESH_META_PLATFORMS, NAVMESH_META_RESOURCE_CLASS,
    derived_guid, navmesh_files, navmesh_meta, scenario_ent_guid,
    ROAD_PREFAB_BASE, FOREST_PREFAB_BASE, LAKE_PREFAB_BASE,
    DEFAULT_ADDON_DIR, PLATFORM_CONFIGS, RESOURCE_CLASS_CONFIGS,
    PROJECT_NAME_ALLOWED_CHARS, PROJECT_NAME_MAX_LENGTH,
    BLOCK_FACE_SIZE, BLOCK_VERTEX_SIZE, MAX_SURFACES_PER_BLOCK,
    SURFACE_LAYER_WEIGHT_BITS,
    IMPORT_MANIFEST_SCHEMA_VERSION, IMPORT_MANIFEST_FILENAME,
    RECOMMENDED_MAX_EXTERNAL_MASKS, BLOCK_SURFACE_THRESHOLD,
    snap_to_tile_multiple, compute_height_scale, compute_terrain_size,
    pick_clean_height_scale,
)
