"""
Enfusion Workbench project file generator.

Generates all files required for a complete, ready-to-open Enfusion mod project:
- addon.gproj (project definition)
- World .ent file (layer index)
- Layer files (default, managers, gamemode, roads, vegetation, water)
- Mission .conf file (mission header)
- .meta files (resource metadata)

File format: Enfusion text serialization (C-like syntax).
All values are computed from the map generation metadata.
"""

from __future__ import annotations

import logging
import re
import zlib
from pathlib import Path
from typing import Optional

import math

import numpy as np

from config.bridges import BRIDGE_NO_DECK_CLASSES
from config.buildings import (
    BUILDING_PREFAB_ADDON, BUILDING_PREFAB_FOOTPRINT_M, building_layer_y,
    building_prefab_reference, local_to_world,
)
from config.building_ruins import building_ruin, ruin_layer_y, ruin_placement
from config.enfusion import (
    APP_VERSION,
    ARMA_REFORGER_GUID,
    PLATFORM_CONFIGS,
    FOREST_PREFAB_BASE,
    LAKE_PREFAB_BASE,
    WORLD_PREFABS,
    WORLD_PREFAB_GUIDS,
    WORLD_PREFAB_CLASS,
    WORLD_PREFAB_INSTANCE_NAME,
    WORLD_ENV_SKY_PRESET,
    WORLD_ENV_PLANET_PRESET,
    WORLD_ENV_CLOUDS_RENDERER,
    WORLD_ENV_CLOUDS_PRESET,
    WORLD_ENV_LENS_FLARES_CONFIG,
    AMBIENT_SOUND_PREFAB_GUIDS,
    SCENARIO_PREFABS,
    SCENARIO_PREFAB_GUIDS,
    SCENARIO_PREFAB_CLASS,
    SCENARIO_WORLD_PREFIX,
    SCENARIO_GAME_MODE_NAME,
    SCENARIO_PLAYER_COUNT,
    SCENARIO_SYSTEMS_CONFIG,
    SCENARIO_SYSTEMS_CONFIG_GUID,
    NAVMESH_PROJECTS,
    NAVMESH_DEFAULT_MAP_MAX_Y,
    navmesh_map_max_y,
    navmesh_files,
    navmesh_meta,
    derived_guid,
    scenario_ent_guid,
    PROJECT_NAME_ALLOWED_CHARS,
    PROJECT_NAME_MAX_LENGTH,
    MAX_SPLINE_POINTS,
    MAX_SPLINE_POINTS_NATURAL,
    MANDATORY_BOOTSTRAP_KEYS,
    resolve_ambient_prefab,
    compute_height_scale,
)
from config.roads import (
    ROAD_CLIP_MARGIN_M,
    ROAD_FLATTER_MARGIN_M,
    ROAD_PREFAB_GEOMETRY,
    ROAD_CULVERT_PREFAB,
    ROAD_CULVERT_PREFAB_CLASS,
    ROAD_CULVERT_STREAM_CLEAR_M as CULVERT_STREAM_CLEAR_M,
    ROAD_CULVERT_PREFAB_GUID,
    ROAD_CULVERT_LARGE_PREFAB,
    ROAD_CULVERT_LARGE_PREFAB_CLASS,
    ROAD_CULVERT_LARGE_PREFAB_GUID,
    ROAD_HORIZONTAL_TOLERANCE_M,
    ROAD_JUNCTION_SAMPLE_REACH_M,
    ROAD_JUNCTION_SAMPLE_STEP_M,
    ROAD_VERTICAL_TOLERANCE_M,
    ROAD_GENERATOR_CLASS,
    road_built_width_m,
    road_entity_lines,
    road_width_override_m,
    fully_qualified_road_prefab,
    road_generator_child,
    validate_road_prefab,
)
from config.forests import (
    forest_type_from_osm,
    generator_child_reference,
    validate_forest_prefab,
)
from config.forest_trees import (
    EDGE_BAND_NO_LAND_USE,
    EDGE_BAND_WIDTH_M,
    EDGE_FOREST_GENERATORS,
    EDGE_GAP_SHARE,
    EDGE_PATCH_M,
    EDGE_SHRUB_SPECIES,
    EDGE_SHRUBS_PER_100M,
    FOREST_PLANT_TREES,
    FOREST_RECIPES,
    LINE_GENERATOR_CLASS,
    NEEDLELEAVED_GENERA,
    ORCHARD_JITTER_M,
    ORCHARD_ROW_GAP_M,
    ORCHARD_SPECIES,
    ORCHARD_TREE_GAP_M,
    SINGLE_TREE_SPECIES,
    SINGLE_TREE_SPECIES_NEEDLELEAVED,
    TREE_LINE_PREFAB_GUIDS,
    TREE_LINE_PREFABS,
    TREE_LINE_RECIPES,
    TALL_TREE_BUILDING_CLEARANCE_M,
    TREE_BUILDING_CLEARANCE_M,
    TREE_ENTITY_CLASS,
    TREE_MAX_OBJECTS,
    TREE_ROAD_CLEARANCE_M,
    WORLD_BOUNDS_ABOVE_M,
    WORLD_BOUNDS_BELOW_M,
    WORLD_BOUNDS_MARGIN_M,
    WORLD_STREAMING_BLOCK_M,
    VEGETATION_WITHOUT_TREES,
    TREE_TERRAIN_INSET_M,
    TREE_WATER_CLEARANCE_M,
    WETLAND_KEPT_OPEN,
    ForestRecipe,
)
from config.lakes import (
    LAKE_LEVEL_MAX_SAMPLES,
    LAKE_GENERATOR_CLASS,
    LAKE_GENERATOR_MAX_WRITTEN_POINTS,
    LAKE_RING_MAX_POINTS,
    LAKE_SURFACE_BELOW_LEVEL_M,
    LAKE_RING_CLOSE_M,
    lake_ring_buffer_m,
    validate_lake_prefab,
)
from services.closed_spline import untangle_closed_ring
from services import lake_monotone
from services import lake_sheets
from services.entity_naming import EntityNamer, expected_surface, terrain_entity_name
from services.forest_decor_planting import ForestDecorPlanting
from services.forest_stand_planting import ForestStandPlanting
from config.edge_barriers import EDGE_BARRIER_OBJECT_CLEAR_M
from services.bar_gate_layer import BarGateLayer
from services.edge_barrier_layer import EdgeBarrierLayer
from services.military_layer import MilitaryLayer
from services.power_corridor_planting import PowerCorridorPlanting
from services.shrub_line_planting import ShrubLinePlanting
from services.spline_spacing import grade_spacing
from services.utils.give_back import give_back
from services.spline_cleanup import (
    CLIP_PAD_M,
    ElevationIndex,
    normalize_polygons,
    normalize_polylines,
    adaptive_tolerance,
)

logger = logging.getLogger(__name__)

# How much of a layer's text is encoded at a time when it is written (#851).
_WRITE_CHARS = 8 * 1024 * 1024

# Estimated river widths by OSM water_type (same values as feature_extractor)
_RIVER_WIDTH_M = {
    "river": 15.0,
    "stream": 3.0,
    "canal": 8.0,
    "ditch": 1.5,
    "drain": 2.0,
}

# #408: water islands are dropped from the clear ground beyond where the map's
# outlines reach, grown by the margin plus this: more than a forest's edge
# band looks past its outline.
_CLEAR_RING_PAD_M = 100.0
# #408: above this many vertices a water polygon is also cut to that area
# (Vänern: 434k after its far islands go; Mjøsa, the largest lake a map has
# finished with, 32k).
_CLEAR_RING_CUT_VERTICES = 100_000


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _merge_ruin_tally(first: dict, second: dict) -> dict:
    """Two passes of the buildings layer counted as one (#883)."""
    merged = {key: first.get(key, 0) + second.get(key, 0)
              for key in ("ruins", "stand_ins", "kept")
              if key in first or key in second}
    by_prefab = dict(first.get("by_prefab") or {})
    for name, n in (second.get("by_prefab") or {}).items():
        by_prefab[name] = by_prefab.get(name, 0) + n
    if by_prefab:
        merged["by_prefab"] = by_prefab
    return merged


def sanitize_project_name(name: str) -> str:
    """
    Convert a user-friendly name to a valid Enfusion project ID.

    Rules (from BI wiki "Mod Project Setup"):
    - Letters, numbers, spaces, hyphens, underscores, periods only
    - Max 64 characters

    Args:
        name: Raw user input name.

    Returns:
        Sanitized project name.
    """
    # Remove characters not allowed
    sanitized = "".join(c for c in name if c in PROJECT_NAME_ALLOWED_CHARS)

    # Collapse multiple spaces/underscores
    sanitized = re.sub(r"[\s_]+", "_", sanitized).strip("_. ")

    # Enforce max length
    if len(sanitized) > PROJECT_NAME_MAX_LENGTH:
        sanitized = sanitized[:PROJECT_NAME_MAX_LENGTH].rstrip("_. ")

    # Fallback if empty
    if not sanitized:
        sanitized = "GeneratedMap"

    return sanitized


def generate_guid(seed: str) -> str:
    """
    Generate a deterministic 16-character hex GUID from a seed string.

    Enfusion GUIDs are 16 hex characters. We use a SHA-256 hash of the
    seed truncated to 16 chars for deterministic reproducibility.

    Args:
        seed: Seed string (e.g., map_name + timestamp).

    Returns:
        16-character uppercase hex string.
    """
    return derived_guid(seed)


def _indent(text: str, level: int = 1) -> str:
    """Indent text by the given number of levels (1 space per level, Enfusion style)."""
    prefix = " " * level
    return "\n".join(prefix + line if line.strip() else line for line in text.splitlines())


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------

def _is_needleleaved(props: dict) -> bool:
    """Whether a mapped single tree is a conifer: leaf_type, or a genus or
    species tag naming one (#316)."""
    if (props.get("leaf_type") or "").lower() == "needleleaved":
        return True
    named = f"{props.get('genus') or ''} {props.get('species') or ''}".lower()
    return any(g in named for g in NEEDLELEAVED_GENERA)


def _is_wetland(feature: dict) -> bool:
    props = feature.get("properties", {}) or {}
    return props.get("natural") == "wetland" or props.get("water_type") == "wetland"


def _is_open_wetland(feature: dict) -> bool:
    """A mapped wetland whose ``wetland=*`` subtag is one that
    ``WETLAND_KEPT_OPEN`` keeps free of trees (#316)."""
    props = feature.get("properties", {}) or {}
    if not _is_wetland(feature):
        return False
    return (props.get("wetland") or "") in WETLAND_KEPT_OPEN



# #589: a point within this distance of a bridge deck keeps its place when a
# road's spline is fitted (the deck's edge and inner points, #375).
DECK_FIXED_DISTANCE_M = 1.0
# #589: how far a runway decal's fitted spline may stray from its line.
DECAL_FIT_TOLERANCE_M = 0.5


def _tangent_text(point: dict) -> Optional[tuple[str, str]]:
    """A fitted point's ``(in, out)`` tangents as written (#589), or ``None``."""
    if "tin" not in point:
        return None
    return tuple(f"{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" for c in (point["tin"], point["tout"]))


def _shape_point_block(index: int, position: str, tangent: Optional[tuple[str, str]],
                       indent: str = "   ") -> str:
    """A spline's ``ShapePoint``, with its explicit tangents when it has them (#589)."""
    from config.roads import spline_point_data_lines

    lines = [f"{indent}ShapePoint sp_{index} {{", f"{indent} Position {position}"]
    if tangent is not None:
        lines += [f"{indent} {line}" for line in spline_point_data_lines(tangent)]
    lines.append(f"{indent}}}")
    return "\n".join(lines)

# #668: the ways that go through a small stream as a ford (#628).
from services.stream_crossings import FORD_HIGHWAYS as _FORD_HIGHWAYS  # noqa: E402


class EnfusionProjectGenerator(ShrubLinePlanting, PowerCorridorPlanting, ForestDecorPlanting,
                               ForestStandPlanting, BarGateLayer, EdgeBarrierLayer, MilitaryLayer):
    """
    Generates all Enfusion Workbench project files from map generation metadata.

    Usage:
        gen = EnfusionProjectGenerator("MyMap", metadata, road_data)
        files = gen.generate_all(output_dir)
    """

    def __init__(
        self,
        map_name: str,
        metadata: dict,
        road_data: Optional[dict] = None,
        transformer=None,
        elevation_array=None,
        forest_features: Optional[dict] = None,
        water_features: Optional[dict] = None,
        building_data: Optional[dict] = None,
        country_codes: Optional[list[str]] = None,
        water_bed_mask=None,
        lake_level=None,
        ditch_mask=None,
        ditch_entrances=None,
        road_signs: Optional[list] = None,
        tree_features: Optional[dict] = None,
        land_use_features: Optional[dict] = None,
        stream_crossings=None,
        path_fords=None,
        field_ditch_crossings=None,
        field_ditch_lines=None,
        field_ditch_mask=None,
        rail_features: Optional[dict] = None,
        rail_track: bool = False,
        apron_features: Optional[dict] = None,
        rail_crossings: Optional[list] = None,
        power_features: Optional[dict] = None,
        power_lines: bool = False,
        power_feeders: bool = False,
        road_bridges: Optional[list] = None,
        road_bridge_plan_stats: Optional[dict] = None,
        road_bridge_seat_stats: Optional[dict] = None,
        barrier_features: Optional[dict] = None,
        landmark_features: Optional[dict] = None,
        place_names: Optional[list] = None,
        military_features: Optional[dict] = None,
        lm_bar_gates: Optional[list] = None,
        field_features: Optional[dict] = None,
        blockig_polygons: Optional[list] = None,
        bare_rock_polygons: Optional[list] = None,
        road_tags: Optional[dict] = None,
        rock_groups: bool = True,
        edge_barriers: bool = True,
        forest_decor: bool = True,
        forest_furniture: bool = True,
        ruins_only: bool = False,
        river_stretches: Optional[list] = None,
        river_plan_stats: Optional[dict] = None,
        river_area_level=None,
        object_packs: tuple[str, ...] = (),
        country: Optional[str] = None,
        prepared_ground=None,
        forest_stages=None,
        forest_types=None,
    ):
        """
        Initialize the project generator.

        Args:
            map_name: User-provided map name (will be sanitized).
            metadata: Full map generation metadata dict.
            road_data: Optional processed road data for road layer generation.
            transformer: Optional CoordinateTransformer for road coordinate conversion.
            elevation_array: Optional DEM array (metres) for road elevation sampling.
            forest_features: Optional GeoJSON FeatureCollection of forest polygons
                             (from osm_data["forests"]). When supplied with a transformer,
                             vegetation.layer is populated with one closed SplineShapeEntity
                             per forest polygon (drag a Forest Generator prefab onto each).
            water_features: Optional GeoJSON FeatureCollection of water polygons
                            (from osm_data["water"]). Same treatment for water.layer
                            (drag a Lake Generator prefab onto each spline).
            building_data: Optional dict from feature_extractor.extract_building_features
                           with a "buildings" list. When supplied, buildings.layer is
                           populated with one entity per building (positioned prefab
                           instance if a validated Enfusion prefab is in
                           config.buildings.KNOWN_BUILDING_PREFABS, otherwise a
                           closed-spline footprint marker the user wires manually).
                           Buildings whose centroid falls inside an asphalt-road
                           buffer are dropped (audit task L12).
        """
        self.map_name = sanitize_project_name(map_name)
        self.metadata = metadata
        self.road_data = road_data
        self.transformer = transformer
        self.elevation_array = elevation_array
        self.forest_features = forest_features
        # #316: single trees (points), tree rows and hedges (lines).
        self.tree_features = tree_features
        # #316: land use areas; orchards are planted from them.
        self.land_use_features = land_use_features
        # #430: Jordbruksverket's parcels and blocks (osm_data["fields"]), or
        # None; with the land use they say where a crop field is, which the
        # forest-edge shrubs keep out of beyond the field margin.
        self.field_features = field_features
        # #389: fences, walls, retaining walls, guard rails and the gates in
        # them (WGS84, osm_service "barriers"), or None.
        self.barrier_features = barrier_features
        # #389: what barriers.layer holds (services.barriers stats), or None.
        self.barrier_result: Optional[dict] = None
        # #467: OSM ``oneway`` and ``lit`` per road way id (osm_service), for
        # the street lights and the dual carriageways' guard rails.
        self.road_tags: dict = dict(road_tags or {})
        # Forest decoration phase 2: deer stands, feed racks, anthills,
        # bark-beetle traps and timber stacks (services.forest_furniture).
        self.forest_furniture = bool(forest_furniture)
        self.furniture_plan = None
        self.furniture_failed = False
        # #467: what lights.layer holds (services.street_lights), or None.
        self.light_result: Optional[dict] = None
        # #590: what delineators.layer holds (services.road_delineators), or None.
        self.delineator_result: Optional[dict] = None
        self.water_features = water_features
        self.building_data = building_data
        # #308: the heightmap step's sea and standing-water beds, one flag
        # per terrain vertex (the shape of elevation_array), or None.
        self.water_bed_mask = water_bed_mask
        # #492: each standing-water vertex's water level (world Y), NaN
        # elsewhere, the shape of elevation_array; or None.
        self.lake_level = lake_level
        # #492: how the lake splines came out, for the manifest and the log.
        self.lake_stats = {"with_generator": 0, "no_level": 0}
        # #905: the name the last closed spline was written with (a lake's
        # pieces after the first are named after it).
        self._last_spline_name: Optional[str] = None
        # #569: the stretches of the rivers, streams and canals that hold
        # water (services.river_water.plan_river_water), or None when no
        # plan was made: then every flowing line is a bare spline, as before.
        self.river_stretches = (
            list(river_stretches) if river_stretches is not None else None
        )
        self.river_plan_stats = dict(river_plan_stats or {})
        # #569: the level of each river area the heightmap carved flat (NaN
        # elsewhere; None without one), kept apart from ``lake_level``.
        self.river_area_level = river_area_level
        self.river_stats = {"with_water": 0}
        # #569: the river areas (water=river polygons) given a Lake Generator
        # at the level the heightmap carved them flat to, and those that
        # slope (outline only until step 2).
        self.river_area_stats = {"with_generator": 0, "no_level": 0}
        self._drop_unlevelled_rings = False
        self._ring_level_source = None
        # #903: the rings written with a Lake Generator so far, in plan, and
        # the ends of the river water (None until the water layer reads them).
        self._lake_sheets = lake_sheets.Sheets()
        self._river_ends: Optional[list] = None
        # #332: the vertices the road bed cut as a ditch, same shape, or None.
        self.ditch_mask = ditch_mask
        # #334: the field and forest entrances across the ditches
        # (road_bed._entrances records), where culverts may go.
        self.ditch_entrances = list(ditch_entrances or [])
        # #336: where roads cross small streams on an embankment
        # (stream_crossings.find_stream_crossings records); a pipe goes
        # under each.
        self.stream_crossings = list(stream_crossings or [])
        # #668: the fords the heightmap shaped where a path goes through a
        # small stream (path_fords.shape_fords records); the path's spline
        # gets points there, so its curve follows the ramps.
        self.path_fords = list(path_fords or [])
        self.road_points_at_fords = 0
        self.path_bridges_on_ground = 0
        # #488: where a ditch between two fields passes under a road (the
        # same records, ``field_ditches.plan_field_ditches``), and the
        # ditches' lines (shapely, local metres) and the cells they cut (a
        # vertex mask like ``ditch_mask``, which holds them too).
        self.field_ditch_crossings = list(field_ditch_crossings or [])
        self.field_ditch_lines = list(field_ditch_lines or [])
        self.field_ditch_mask = field_ditch_mask
        # #355: the railways on the terrain (WGS84, osm_service "railways"),
        # or None. Trees, scrub and hedges keep off their beds.
        self.rail_features = rail_features
        # #425: the paved aprons (WGS84, services.aeroways.apron_features), or
        # None. No tree stands on one.
        self.apron_features = apron_features
        self._aprons_kept = False
        self._sites_kept = False
        # #355 step 2: lay Rail Enfusion Redux track on the main lines, with
        # the level crossings (``[lon, lat]``) the road network shares.
        self.rail_track = bool(rail_track)
        self.rail_crossings = list(rail_crossings or [])
        self.rail_track_result: Optional[dict] = None
        self.rail_piece_count = 0
        # #361: the overhead power lines (WGS84, osm_service "power"), and
        # whether to build them ("Power lines (base game)"). The plan of the
        # last powerlines.layer written, or None.
        self.power_features = power_features
        self.power_lines = bool(power_lines)
        # #369: invent low-voltage feeders to villages no line serves
        # (off by default, owner decision D5 = A).
        self.power_feeders = bool(power_feeders)
        # #883: "Ruins only": every building is written as its ruin (off by
        # default). The tally of the last buildings.layer written.
        self.ruins_only = bool(ruins_only)
        self._building_ruin_tally: dict = {}
        # Forest decoration, phase 1: dead wood and understory in the forests.
        self.forest_decor = bool(forest_decor)
        self._reset_forest_decor()
        # #750: the real growth stages (services.forest_stage_source), or None.
        self.forest_stages = forest_stages
        # #749: the kinds of forest (services.forest_types), or None.
        self.forest_types = forest_types
        self._reset_forest_stands()
        self.power_result: Optional[dict] = None
        # Everything railways.layer holds from RER: pieces, portals, masts
        # and wires (#357). The dependency follows this, not the pieces.
        self.rer_entity_count = 0
        self.culvert_count = 0
        self.culvert_counts: dict = {}
        self.culverts_failed = False
        # #375: the decks over the bridge ways (road_bridges.BridgePlan,
        # seated by the road bed), and the numbers of the steps before.
        self.road_bridges = [
            b for b in (road_bridges or []) if getattr(b, "height_a", None) is not None
        ]
        self.road_bridge_unseated = len(road_bridges or []) - len(self.road_bridges)
        self.road_bridge_plan_stats = dict(road_bridge_plan_stats or {})
        self.road_bridge_seat_stats = dict(road_bridge_seat_stats or {})
        self.bridge_place_stats: dict = {}
        self.bridges_failed = False
        # #390: masts, towers and boulders (WGS84, osm_service "landmarks"),
        # and what landmarks.layer placed of them (by prefab) and left out.
        self.landmark_features = landmark_features
        self.landmark_counts: dict[str, int] = {}
        self.landmark_stats: dict[str, int] = {}
        # #567: the buildings that are a landmark's claimed outline, held
        # back for the object (by its OSM id), and the OSM ids placed.
        self._held_buildings: dict[tuple[str, int], list[dict]] = {}
        self._landmark_placed_ids: set[tuple[str, int]] = set()
        self._hold_claimed_buildings()
        # Plan 5 C: military areas, bunkers and ranges (WGS84, osm_service
        # "military"), or None; services.military_layer places them.
        self.military_features = military_features
        self._reset_military()
        # #765: Lantmäteriet's road barriers (lon, lat, rotation), or None;
        # OSM's are in barrier_features. services.bar_gate_layer places them.
        self.lm_bar_gates = lm_bar_gates
        self._reset_bar_gates()
        # #490: the place names (services.place_names.PlaceName, WGS84) and
        # what locations.layer wrote of them (by kind) and left out.
        # A named stone (PlaceName.stone: "Jättestenen", Kartverket "Stein",
        # NLS "Kivi") is no map name while rock groups are on: it gets a
        # large rock group (stones.layer, owner answer 5 on #510). With them
        # off every name prints as before, and a name that only ever was a
        # stone (kind "stone") is left out, as before.
        places = list(place_names or [])
        if rock_groups:
            self.named_stones = [p for p in places if p.stone]
            self.place_names = [p for p in places if not p.stone and p.kind != "stone"]
        else:
            self.named_stones = []
            self.place_names = [p for p in places if p.kind != "stone"]
        self.place_counts: dict[str, int] = {}
        self.place_stats: dict[str, int] = {}
        # #422: the fields above also decide where a grass field gets
        # stones; Lantmäteriet's Blockig mark polygons in terrain metres (the
        # operator's file), or None.
        self.blockig_polygons = list(blockig_polygons or [])
        # Lantmäteriet's Berg i dagen (bare rock), the same file and form:
        # the stone class "rock", as OSM bare_rock (owner answer 4 on #510).
        self.bare_rock_polygons = list(bare_rock_polygons or [])
        # Forest decoration phase 3: rock groups round mapped boulders and by
        # rule, and springs (features.rock_groups).
        self.rock_groups = bool(rock_groups)
        # #893: cliffs across the roads that leave the map (features.edge_barriers).
        self.edge_barriers = bool(edge_barriers)
        self._reset_edge_barriers()
        self._landmark_stone_xz: list = []
        self._landmark_stone_ids: set = set()
        self._reset_stone_state()
        self.road_points_on_decks = 0
        # #598: points added to even out a road spline's spacing.
        self.road_points_graded = 0
        # #662: height samples read near junctions before the simplifier.
        self.road_points_sampled_at_junctions = 0
        # #589: the roads' splines as fitted, and the check behind the manifest.
        self._reset_spline_check()
        # #386: bridge roads written with AdjustHeightMap 0.
        self.roads_on_decks_unflattened = 0
        self.roads_near_decks_unflattened = 0
        # #632: road generators written with AdjustHeightMap 0 (all of them
        # on a map whose heightmap carries the road bed), and the ones left
        # with their prefab's setting because the heightmap has no bed there.
        self.roads_flatter_off = 0
        self.roads_flatter_kept = 0
        # Pick the AmbientSounds_*.et variant from the detected country list,
        # falling back to the metadata's input.countries if not passed directly.
        if country_codes is None:
            country_codes = (
                self.metadata.get("input", {}).get("countries", []) or []
            )
        self.country_codes = list(country_codes)
        self.ambient_prefab = resolve_ambient_prefab(self.country_codes)
        # surface_assignments accumulated as splines are emitted, then written
        # to surface_assignments.json by the map_generator pipeline.
        self.surface_assignments: dict[str, str] = {}
        # One entry per road SplineShapeEntity actually written to
        # roads.layer, recorded here as it is emitted. The import manifest
        # reads this instead of re-deriving from road_data, which would be
        # wrong: splines are skipped when too short or out of bounds, clipped
        # to the terrain, and split into `_partN` chunks. Only the generator
        # knows the names that really ended up in the layer file.
        self.road_splines: list[dict] = []
        # #389: each road's centre line as written to roads.layer (simplified,
        # held on decks), with the OSM road it came from: what Workbench
        # builds, which the barriers keep off as well as the OSM line.
        self._road_lines_written: list[tuple[dict, list[tuple[float, float]]]] = []
        # #389: each placed building prefab's measured box, as a ring in
        # terrain metres (buildings.layer).
        self._building_boxes: list[list[tuple[float, float]]] = []
        # #861: (number of boxes, STRtree of them), and the trees it kept off.
        self._wall_index: Optional[tuple] = None
        self.trees_kept_off_walls: int = 0
        # One entry per forest spline written to vegetation.layer, with the
        # generator it carries (#308). Same reason as road_splines: only the
        # generator knows what reached the layer after merging and clipping.
        self.forest_splines: list[dict] = []
        self.generator_children: dict[str, int] = {}
        # #353: road splines written with their RoadEntity (the road built).
        self.roads_built: int = 0
        # #420: short service stubs kept clear and painted but not written.
        self.road_stubs_paint_only: int = 0
        # #308: the forests are planted here. See _plant_forests.
        self.plant_trees: bool = FOREST_PLANT_TREES
        # #466: gardens round houses (plots, fences, hedges, plants).
        self.plant_gardens: bool = True
        # #479: trees, bushes and nettles round farm buildings and works.
        self.plant_yards: bool = True
        # #562: a fence or wall round some industrial sites.
        self.industrial_fences: bool = True
        # #481 B: hay bales on cut stubble fields (props.layer).
        self.plant_hay_bales: bool = True
        # #566: walls, graves, plots and play equipment in cemeteries,
        # allotments and playgrounds (props.layer and barriers.layer).
        self.plant_land_use_sites: bool = True
        self.bale_counts: dict[str, int] = {}
        self.bale_stats: dict = {}
        # #480: shrub lines along roads, ponds, railways and poles.
        self.plant_shrub_lines: bool = True
        # #636: bushes and young trees in the power lines' corridors through
        # forest (with the trees: off when they are).
        self.dress_power_corridors: bool = True
        self._reset_tree_state()
        # Object pack key -> number of its prefabs written to a layer (#309).
        # Filled by the buildings layer; the project's dependency list is
        # derived from it, so an addon is required exactly when it is used.
        self.object_pack_usage: dict[str, int] = {}
        # #311: the road signs (services.road_signs.SignSpot) for props.layer,
        # and how many of each pack's signs it holds (part of the dependency).
        self.road_signs = list(road_signs or [])
        self.object_pack_sign_usage: dict[str, int] = {}
        # #766: the map's object packs and country, and how many landmarks
        # and street objects (by layer) are a pack's.
        self.object_packs = tuple(object_packs or ())
        self.country = country
        self._pack_object_usage: dict[str, int] = {}
        # The petrol stations and stops the heightmap step placed on level
        # ground (services.prepared_ground.PreparedGround), or None.
        self.prepared_ground = prepared_ground
        self.sign_counts: dict[str, int] = {}
        # Reset on each `generate_all` so a generator reused across requests
        # never carries naming state forward — see _reset_naming_state().
        self._namer: Optional[EntityNamer] = None

        # Addon GUID — identifies this project in addon.gproj and dependency
        # lists. The world.ent and mission.conf each need their own unique
        # GUID; reusing project_guid for both caused "duplicate GUID"
        # registration errors in Workbench (issue #61).
        self.project_guid = generate_guid(self.map_name)
        self.world_ent_guid = generate_guid(self.map_name + ":world.ent")
        self.mission_conf_guid = generate_guid(self.map_name + ":mission.conf")
        # #658: the scenario's preview picture; set by generate_all when the
        # picture is written, and only then named in the mission header.
        self.preview_guid = generate_guid(self.map_name + ":mission_preview.edds")
        self.preview = None
        # The scenario sub-scene (#319): a second world on top of the base
        # one, holding the game mode and the AI world. Its own GUID, like
        # every resource.
        self.scenario_name = f"{SCENARIO_WORLD_PREFIX}{self.map_name}"
        self.scenario_ent_guid = scenario_ent_guid(self.map_name)

        # Extract key values from metadata (terrain dims, elevation, location).
        self._extract_terrain_params()

        logger.info(
            f"EnfusionProjectGenerator initialized: name={self.map_name}, "
            f"guid={self.project_guid}, faces={self.face_count_x}x{self.face_count_z}"
        )

    def _reset_naming_state(self) -> None:
        """Re-create the EntityNamer + clear per-run emission bookkeeping."""
        self._namer = EntityNamer(self.terrain_width, self.terrain_depth)
        # Generator children written into shape entities, per entity class
        # (#308). Read by the guide and the import manifest: a generator in a
        # layer is not a built forest.
        self.generator_children: dict[str, int] = {}
        self.roads_built = 0
        self.road_stubs_paint_only = 0
        self.surface_assignments = {}
        self.road_splines = []
        self._road_lines_written = []
        self._reset_spline_check()
        self._building_boxes = []
        self._wall_index = None
        self.trees_kept_off_walls = 0
        self.forest_splines = []
        self._reset_military()
        self._reset_bar_gates()
        self._reset_edge_barriers()
        self._reset_tree_state()
        self._reset_stone_state()

    def _reset_stone_state(self) -> None:
        # #422: the stones stones.layer holds (services.stones.Stones), what
        # was asked for and kept per class, and why none were placed.
        self.stones = None
        self.stone_counts: dict[str, int] = {}
        self.stone_prefab_counts: dict[str, int] = {}
        self.stone_wanted: dict[str, float] = {}
        self.stone_factor: dict[str, float] = {}
        self.stone_dropped_clear_ground: int = 0
        self.stone_unknown_types: dict[str, int] = {}
        self.stones_failed: bool = False
        self.clusters_ground_follow_failed: int = 0
        self.rock_group_stats: dict = {}
        # #544: what the ditch banks' stones came to (ditch_bank_stones).
        self.ditch_bank_stats: dict = {}
        self.trees_kept_off_stones: int = 0
        self._water_layer_ids: set = set()

    def _reset_tree_state(self) -> None:
        # Ground the trees keep off: shapely geometries in terrain-local
        # metres, each already grown by its clearance. Roads, lakes and
        # buildings add theirs as their layers are written, so it is what
        # the layers hold; the water of the source data is added before
        # planting (_keep_clear_mapped_water), because the water layer
        # does not hold all of it.
        self._clear_ground: list = []
        # #361: the mapped water and the railways are added to the clear
        # ground once, by whichever of the power lines and the forests
        # needs them first.
        self._water_kept: bool = False
        self._railways_kept: bool = False
        self._water_ground: list = []
        self._wetland_ids: set = set()
        # #567: which clear ground is a road's verge and a building's box
        # with its yard, so the roadside landmarks can keep off them as built.
        self._road_ground_ids: set = set()
        self._building_ground_ids: set = set()
        self._landmark_roadside: list = []
        # Forests rendered with a generator, waiting to be planted.
        self._pending_forests: list[dict] = []
        # #316: what was planted outside the forests, and its layer text.
        self._extras_text: str = ""
        # #740: vegetation.layer's spline and generator text without the
        # trees, set while the layer is written; then the whole layer
        # without them (None until written).
        self._treeless_body: Optional[str] = None
        self.vegetation_without_trees: Optional[str] = None
        self.tree_lines: list[dict] = []
        self.single_tree_count: int = 0
        self.orchards: list[dict] = []
        # #466: gardens round houses. The plan (plots, fences, hedges) is
        # made once, at the barriers layer; the plants with the trees.
        self._garden_plan = None
        self._garden_planned: bool = False
        self._garden_hedge_ids: set[int] = set()
        self._lawn_ground_ids: set[int] = set()
        self.garden_counts: dict[str, int] = {}
        # #566: the cemeteries', allotments' and playgrounds' plans, made
        # once (the props layer asks first, the barriers layer after).
        self._site_plans = None
        self.land_use_site_counts: dict = {}
        self.land_use_site_stats: dict = {}
        # #479: planting round farm buildings and works.
        self.yard_planting_counts: dict[str, int] = {}
        self._yard_sites = None
        self._industrial_plan = None
        self._industrial_planned: bool = False
        # #392: the shrubs in front of the forests' open-facing edges.
        self.edge_shrub_count: int = 0
        # #480: shrubs per kind of line, and how many were written.
        self.shrub_line_counts: dict = {}
        self._power_corridor_ids: set[int] = set()
        # #636: the lines' cuts among them (not the stations' ground), and
        # what was planted in them where they cross forest.
        self._power_line_cut_ids: set[int] = set()
        self.power_corridor_stats: dict = {}
        self._culvert_xz: list = []
        self.edge_length_m: float = 0.0
        self.edge_forests: int = 0
        # Forests whose planting raised: logged and left empty, so one bad
        # outline costs that forest and not the map (#394).
        self.forests_failed: int = 0
        self._failed_tokens: set[str] = set()
        self.tree_count: int = 0
        # Below 1.0 when the map's forests exceeded TREE_MAX_OBJECTS and
        # were all thinned by this factor.
        self.tree_density_factor: float = 1.0
        # Why no tree was planted although forests have generators, or
        # None. Read by the pipeline to flag the run.
        self.trees_not_planted_reason: Optional[str] = None
        # True once the planter was given the heightmap's water beds.
        self.water_bed_used: bool = False

    def _keep_clear(self, geometry) -> None:
        if geometry is not None and not geometry.is_empty:
            self._clear_ground.append(geometry)

    def _keep_clear_line(self, local_points: list[dict], reach_m: float) -> None:
        """Trees keep ``reach_m`` away from the centre line through
        ``local_points`` (a road or a river as it was written)."""
        if len(local_points) < 2:
            return
        try:
            from shapely.geometry import LineString
            self._keep_clear(
                LineString([(p["x"], p["z"]) for p in local_points]).buffer(reach_m)
            )
        except Exception:  # noqa: BLE001 - a bad line must not cost the layer
            logger.warning("Could not record clear ground for a line", exc_info=True)

    def _keep_clear_ring(
        self,
        ring: list[tuple[float, float]],
        margin_m: float,
        holes: Optional[list] = None,
    ) -> None:
        """Trees keep ``margin_m`` away from the closed ``ring``. ``holes``
        are rings inside it that are not part of it (an island in a
        lake): they stay plantable, less the same margin."""
        if len(ring) < 3:
            return
        try:
            import shapely
            from shapely.geometry import Polygon, box

            # #408: the source's water arrives unclipped: Vänern is 1.2 M
            # vertices in 12 764 rings, and validating (49 s) and buffering
            # (over an hour) all of it hung the export. Clear ground is only
            # asked about where the map's own outlines reach
            # (_clear_ground_reach), so an island wholly outside that area,
            # grown by the margin and a pad, cannot change any answer and is
            # dropped before validating; so is a ring wholly outside it.
            # Only a giant (Vänern's shore alone is 409k vertices, which
            # every forest's union then carries: 17 min) is also cut to that
            # area. A cut keeps the ground but not its vertices, and the
            # forest edges planted against it move a little, so a lake any
            # map could finish with before (Mjøsa: 32k) is left whole: the
            # owner's choice, output unchanged wherever it was made.
            reach = self._clear_ground_reach()
            if reach is not None:
                pad = margin_m + _CLEAR_RING_PAD_M
                x0, z0 = reach[0] - pad, reach[1] - pad
                x1, z1 = reach[2] + pad, reach[3] + pad

                def outside(points) -> bool:
                    xs = [p[0] for p in points]
                    zs = [p[1] for p in points]
                    return max(xs) < x0 or min(xs) > x1 or max(zs) < z0 or min(zs) > z1

                if outside(ring):
                    return
                holes = [h for h in (holes or []) if len(h) >= 4 and not outside(h)]
            polygon = Polygon(ring, [h for h in (holes or []) if len(h) >= 4])
            if not polygon.is_valid:
                # Not buffer(0): of a ring that crosses itself it keeps one
                # lobe and drops the rest. Half the river areas of a test
                # map were invalid, and 5.6 ha of them went that way.
                polygon = shapely.make_valid(polygon)
            if reach is not None and shapely.get_num_coordinates(polygon) > _CLEAR_RING_CUT_VERTICES:
                bx0, bz0, bx1, bz1 = polygon.bounds
                if bx0 < x0 or bz0 < z0 or bx1 > x1 or bz1 > z1:
                    polygon = polygon.intersection(box(x0, z0, x1, z1))
                    if polygon.is_empty:
                        return
            self._keep_clear(polygon.buffer(margin_m))
        except Exception:  # noqa: BLE001
            logger.warning("Could not record clear ground for a ring", exc_info=True)

    def _clear_ground_reach(self) -> Optional[tuple[float, float, float, float]]:
        """The local ``(x0, z0, x1, z1)`` that the map's outlines can reach
        (#408): the terrain and the WGS84 rectangle every source polygon is
        pre-clipped to (``_wgs84_bounds`` plus spline_cleanup's collar),
        which reaches well past the terrain (1.9 km on Lillehammer). Forests
        and their edge bands ask the clear ground about all of it. None when
        it cannot be measured: then nothing is dropped or cut."""
        if "_clear_reach" in self.__dict__:
            return self.__dict__["_clear_reach"]
        reach = None
        try:
            from services.spline_cleanup import _padded_bounds

            padded = _padded_bounds(self._wgs84_bounds())
            if padded is not None and self.transformer is not None:
                west, south, east, north = padded
                steps = [k / 64.0 for k in range(65)]
                perimeter = (
                    [(west + (east - west) * t, south) for t in steps]
                    + [(east, south + (north - south) * t) for t in steps]
                    + [(east - (east - west) * t, north) for t in steps]
                    + [(west, north - (north - south) * t) for t in steps]
                )
                local = self.transformer.transform_points(
                    [{"x": lon, "y": lat} for lon, lat in perimeter]
                )
                if len(local) == len(perimeter):
                    xs = [p["x"] for p in local] + [0.0, float(self.terrain_width)]
                    zs = [p["z"] for p in local] + [0.0, float(self.terrain_depth)]
                    reach = (min(xs), min(zs), max(xs), max(zs))
        except Exception:  # noqa: BLE001 - keeping every island is only slower
            logger.warning("Could not measure where the clear ground is asked about", exc_info=True)
            reach = None
        self.__dict__["_clear_reach"] = reach
        return reach

    def _keep_clear_railways(self) -> None:
        """Trees, scrub and hedges keep off the track bed (#355):
        ``RAIL_CLEARANCE_LINE_M`` from a running line's centre,
        ``RAIL_CLEARANCE_YARD_M`` from yard track; none on a bridge, in a
        tunnel or on an old bed."""
        if self._railways_kept:
            return
        self._railways_kept = True
        if not (self.rail_features or {}).get("features") or self.transformer is None:
            return
        try:
            from services.railways import keep_clear_lines

            for line, reach in keep_clear_lines(self.rail_features, self.transformer):
                self._keep_clear(line.buffer(reach))
        except Exception:  # noqa: BLE001 - the trees are planted all the same
            logger.warning("Could not keep the trees off the railways", exc_info=True)

    def _keep_clear_sites(self) -> None:
        """#565: trees and stones keep off a golf course's fairways, greens,
        tees and bunkers, car parks and sports grounds (not the rough), by
        the road clearance."""
        if self._sites_kept:
            return
        self._sites_kept = True
        if self.transformer is None:
            return
        from config.sites import SITE_KEEP_CLEAR_SURFACES
        from services.sites import site_features_by_surface

        for surface, collection in site_features_by_surface(self.land_use_features).items():
            if surface not in SITE_KEEP_CLEAR_SURFACES:
                continue
            for feature in collection["features"]:
                try:
                    from shapely.geometry import shape

                    local = self._local_polygon(shape(feature["geometry"]))
                    if local is not None and not local.is_empty:
                        self._keep_clear(local.buffer(TREE_ROAD_CLEARANCE_M))
                except Exception:  # noqa: BLE001 - one bad outline must not cost the forests
                    logger.warning("Could not keep the trees off a sports ground", exc_info=True)

    def _keep_clear_aprons(self) -> None:
        """Trees keep off the paved aprons (#425), by the road clearance."""
        self._keep_clear_sites()
        if self._aprons_kept:
            return
        self._aprons_kept = True
        if not (self.apron_features or {}).get("features") or self.transformer is None:
            return

        def local(ring) -> list[tuple[float, float]]:
            points = [{"x": float(p[0]), "y": float(p[1])} for p in ring or [] if len(p) >= 2]
            return [(q["x"], q["z"]) for q in self.transformer.transform_points(points)] if points else []

        for feature in self.apron_features["features"]:
            geometry = feature.get("geometry") or {}
            coords = geometry.get("coordinates") or []
            try:
                for rings in ([coords] if geometry.get("type") == "Polygon" else coords):
                    if rings:
                        self._keep_clear_ring(
                            local(rings[0]), TREE_ROAD_CLEARANCE_M,
                            holes=[local(hole) for hole in rings[1:]],
                        )
            except Exception:  # noqa: BLE001 - one bad apron must not cost the forests
                logger.warning("Could not keep the trees off an apron", exc_info=True)

    def _keep_clear_mapped_water(self) -> None:
        """Trees keep off every water body in the map's data, whether or
        not water.layer holds a spline for it.

        The layer writes lakes, ponds and reservoirs and the river centre
        lines. It writes nothing for a river drawn as an area, and it
        drops slivers; the heightmap carves a bed under all of them. On
        an 8 km map 36 387 of 475 217 trees stood in river areas while
        the count against the layer's own splines read zero. So the
        polygons are taken from the source, with the filter the lake
        pass carves by. Wetland does not match it: a bog is ground.

        This adds to what the layers record as they are written, it does
        not replace it: a river's spline is simplified and a lake's ring
        is grown, so neither is the source's geometry.
        """
        if self._water_kept:
            return
        self._water_kept = True
        if not self.transformer or not self.water_features:
            return
        before = len(self._clear_ground)
        try:
            self._keep_clear_source_water()
        finally:
            # #361: the water alone, for the power lines' gap count.
            self._water_ground = self._clear_ground[before:]

    def _keep_wooded_wetland(self, kind: str, coords, local) -> None:
        """Remember a wooded wetland's outline in terrain metres: the forest
        on it is planted as a swamp stand (config.forest_stands)."""
        from shapely.geometry import Polygon

        for rings in ([coords] if kind == "Polygon" else coords):
            if not rings:
                continue
            outer = [(p["x"], p["z"]) for p in local(rings[0])]
            if len(outer) < 4:
                continue
            holes = [[(p["x"], p["z"]) for p in local(hole)] for hole in rings[1:]]
            shape = Polygon(outer, [h for h in holes if len(h) >= 4])
            if not shape.is_valid:
                shape = shape.buffer(0)
            if not shape.is_empty:
                self._wooded_wetland.append(shape)

    def _keep_clear_source_water(self) -> None:
        from services.heightmap_generator import STANDING_WATER_TAGS
        from services.utils.rasterize import feature_matches_tags

        def local(ring) -> list[dict]:
            points = [
                {"x": float(p[0]), "y": float(p[1])}
                for p in ring or [] if len(p) >= 2
            ]
            return self.transformer.transform_points(points) if points else []

        for feature in self.water_features.get("features", []) or []:
            geometry = feature.get("geometry", {}) or {}
            kind = geometry.get("type")
            coords = geometry.get("coordinates") or []
            try:
                if kind in ("LineString", "MultiLineString"):
                    water_type = (feature.get("properties", {}) or {}).get("water_type", "")
                    if water_type not in _RIVER_WIDTH_M:
                        continue
                    half = _RIVER_WIDTH_M[water_type] / 2.0
                    if water_type == "stream":
                        # #620: its water is as wide as its carved channel.
                        from services.river_water import stream_water_half_width_m
                        half = max(half, stream_water_half_width_m(self.cell_size))
                    reach = half + TREE_WATER_CLEARANCE_M
                    for line in ([coords] if kind == "LineString" else coords):
                        self._keep_clear_line(local(line), reach)
                elif kind in ("Polygon", "MultiPolygon"):
                    margin = TREE_WATER_CLEARANCE_M
                    wetland = _is_open_wetland(feature)
                    if wetland:
                        # #316: an open mire grows no forest; a wooded
                        # wetland (swamp, or no subtag) stays planted.
                        margin = 0.0
                    elif _is_wetland(feature):
                        # ... as a swamp stand, where it lies in a forest.
                        self._keep_wooded_wetland(kind, coords, local)
                        continue
                    elif not feature_matches_tags(feature, STANDING_WATER_TAGS):
                        continue
                    first = len(self._clear_ground)
                    for rings in ([coords] if kind == "Polygon" else coords):
                        if not rings:
                            continue
                        self._keep_clear_ring(
                            [(p["x"], p["z"]) for p in local(rings[0])],
                            margin,
                            holes=[
                                [(p["x"], p["z"]) for p in local(hole)]
                                for hole in rings[1:]
                            ],
                        )
                    if wetland:
                        # #361: a pole may stand in a bog.
                        self._wetland_ids.update(id(g) for g in self._clear_ground[first:])
            except Exception:  # noqa: BLE001 - one bad feature must not cost the forests
                logger.warning("Could not record clear ground for a water feature", exc_info=True)

    def _terrain_mask(self, mask, what: str):
        """``mask`` as a boolean array of the terrain's vertices, or None when
        there is none or it is not this terrain's."""
        if mask is None:
            return None
        mask = np.asarray(mask)
        expected = (self.vertex_count_z, self.vertex_count_x)
        if tuple(mask.shape) != expected:
            logger.warning(
                f"{what} mask is {mask.shape}, the terrain is {expected} "
                "vertices: not used for the forests"
            )
            return None
        return mask.astype(bool)

    def _water_beds(self):
        """The ground the planter keeps off, as it reads it: the heightmap's
        sea and standing-water beds (#308) and the ditches beside roads
        (#332). None when there is none (or it is not this terrain's)."""
        key = (id(self.water_bed_mask), id(self.ditch_mask),
               self.vertex_count_x, self.vertex_count_z, self.cell_size)
        cached = self.__dict__.get("_water_beds_cache")
        if cached is not None and cached[0] == key:
            self.water_bed_used = cached[1]
            return cached[2]
        beds = self._terrain_mask(self.water_bed_mask, "Water-bed")
        self.water_bed_used = beds is not None
        ditches = self._terrain_mask(self.ditch_mask, "Ditch")
        if ditches is not None and not ditches.any():
            ditches = None
        if beds is None and ditches is None:
            answer = None
        else:
            mask = beds if ditches is None else (ditches if beds is None else (beds | ditches))
            from services.forest_planter import GroundMask
            answer = GroundMask(mask, self.cell_size)
        # Kept for the export: four layers ask, and each answer copied two
        # whole-map masks.
        self._water_beds_cache = (key, self.water_bed_used, answer)
        return answer

    def _record_surface(self, entity_name: str, surface: Optional[str]) -> None:
        if surface:
            self.surface_assignments[entity_name] = surface

    def _extract_terrain_params(self):
        """Extract terrain parameters from metadata."""
        hm = self.metadata.get("heightmap", {})
        elev = self.metadata.get("elevation", {})

        # Parse dimensions from "WxH" string
        dims_str = hm.get("dimensions", "2049x2049")
        parts = dims_str.split("x")
        self.vertex_count_x = int(parts[0])
        self.vertex_count_z = int(parts[1]) if len(parts) > 1 else self.vertex_count_x

        # Faces = vertices - 1
        self.face_count_x = self.vertex_count_x - 1
        self.face_count_z = self.vertex_count_z - 1

        # Cell size
        self.cell_size = float(hm.get("grid_cell_size_m", 2.0))

        # Terrain size in metres
        self.terrain_width = self.face_count_x * self.cell_size
        self.terrain_depth = self.face_count_z * self.cell_size

        # Elevation
        self.min_elevation = float(elev.get("min_elevation_m", 0))
        self.max_elevation = float(elev.get("max_elevation_m", 100))
        self.height_scale = float(elev.get("height_scale", 0.03125))
        self.height_offset = float(elev.get("height_offset", self.min_elevation))

        # Location (for weather manager)
        input_data = self.metadata.get("input", {})
        bbox = input_data.get("bbox", {})
        self.center_lat = (bbox.get("south", 0) + bbox.get("north", 0)) / 2
        self.center_lon = (bbox.get("west", 0) + bbox.get("east", 0)) / 2

    def generate_all(self, output_dir: Path, job=None) -> dict:
        """
        Generate all project files in the output directory.

        Creates the full Enfusion project structure (v1.5.0 layout —
        layers under a per-world subfolder, mirroring what Workbench saves):
          <MapName>/
            addon.gproj
            Worlds/
              <MapName>.ent           (empty — editor populates on save)
              <MapName>.ent.meta
              <MapName>_Layers/
                default.layer
                managers.layer
                gamemode.layer
                roads.layer
                vegetation.layer
                water.layer
                buildings.layer
              GM_<MapName>.ent        (scenario sub-scene of <MapName>.ent)
              GM_<MapName>.ent.meta
              GM_<MapName>_Layers/
                default.layer         (game mode, AI world, perception, map)
            Missions/
              <MapName>.conf          (points at the scenario)
              <MapName>.conf.meta

        Args:
            output_dir: Root output directory for the project.

        Returns:
            Dict mapping file keys to their generated file paths.
        """
        # Create directory structure
        # v1.5.0: layers live in a per-world subfolder
        # `Worlds/<MapName>_Layers/<name>.layer` to match the layout
        # Workbench itself uses (verified against Testprojekt reference).
        # Pre-1.5 flat naming `Worlds/<MapName>_<name>.layer` was guessed.
        worlds_dir = output_dir / "Worlds"
        layers_dir = worlds_dir / f"{self.map_name}_Layers"
        missions_dir = output_dir / "Missions"
        worlds_dir.mkdir(parents=True, exist_ok=True)
        layers_dir.mkdir(parents=True, exist_ok=True)
        missions_dir.mkdir(parents=True, exist_ok=True)

        # What the steps before left free counts against the memory limit
        # until it is given back (#851).
        give_back()

        # Fresh per-call naming state so two consecutive generations from the
        # same generator never share name counters / collision tracking.
        self._reset_naming_state()

        if job:
            job.add_log("Generating addon project file...")

        # addon.gproj is written last (below): its dependency list depends
        # on which object-pack prefabs the layers turn out to contain. The
        # key is reserved here so the returned dict keeps its order.
        files = {"addon.gproj": ""}

        # World file (empty in v1.5.0 — editor populates BSP + bounds on save)
        files["world.ent"] = self._write_file(
            worlds_dir / f"{self.map_name}.ent",
            self._generate_world_ent()
        )

        # World metadata
        files["world.ent.meta"] = self._write_file(
            worlds_dir / f"{self.map_name}.ent.meta",
            self._generate_meta("ent", f"Worlds/{self.map_name}.ent", self.world_ent_guid)
        )

        # Layer files (under Worlds/<MapName>_Layers/, generic names)
        files["default.layer"] = self._write_file(
            layers_dir / "default.layer",
            self._generate_default_layer()
        )

        files["managers.layer"] = self._write_file(
            layers_dir / "managers.layer",
            self._generate_managers_layer()
        )

        files["gamemode.layer"] = self._write_file(
            layers_dir / "gamemode.layer",
            self._generate_gamemode_layer()
        )

        if job:
            road_count = len(self.road_data.get("roads", [])) if self.road_data else 0
            job.add_log(f"Generating world file with {road_count} road entities...")
        files["roads.layer"] = self._write_file(
            layers_dir / "roads.layer",
            self._roads_layer_pieces()
        )

        # vegetation.layer is written after water and buildings (#308):
        # the trees keep clear of what those layers hold. Its key is
        # reserved here so the returned dict keeps its order.
        files["vegetation.layer"] = ""

        water_first = len(self._clear_ground)
        files["water.layer"] = self._write_file(
            layers_dir / "water.layer",
            self._generate_water_layer()
        )
        # #422: the ground the water layer keeps clear is water; the shore
        # stones may lie in it.
        self._water_layer_ids = {id(g) for g in self._clear_ground[water_first:]}

        files["buildings.layer"] = self._write_file(
            layers_dir / "buildings.layer",
            self._generate_buildings_layer()
        )

        files["props.layer"] = self._write_file(
            layers_dir / "props.layer",
            self._generate_props_layer()
        )

        # #355 step 2: railways.layer exists only when a track piece is
        # written; a map without one is exactly what it was before.
        railways_layer = self._generate_railways_layer()
        if railways_layer is not None:
            files["railways.layer"] = self._write_file(
                layers_dir / "railways.layer", railways_layer,
            )

        # #361: powerlines.layer exists only when a pole is written, and it
        # is planned before the forests: the trees keep off its corridors.
        powerlines_layer = self._generate_powerlines_layer()
        if powerlines_layer is not None:
            files["powerlines.layer"] = self._write_file(
                layers_dir / "powerlines.layer", powerlines_layer,
            )

        # #389: barriers.layer exists only when a piece is laid, and it is
        # planned before the forests: no tree grows inside a wall.
        barriers_layer = self._generate_barriers_layer()
        if barriers_layer is not None:
            files["barriers.layer"] = self._write_file(
                layers_dir / "barriers.layer", barriers_layer,
            )

        # Plan 5 C: military.layer exists only when a gate, guard post,
        # bunker or range object is placed; the trees keep off them.
        military_layer = self._generate_military_layer()
        if military_layer is not None:
            files["military.layer"] = self._write_file(
                layers_dir / "military.layer", military_layer,
            )

        # #765: bar_gates.layer exists only when a road barrier is mapped.
        bar_gates_layer = self._generate_bar_gates_layer()
        if bar_gates_layer is not None:
            files["bar_gates.layer"] = self._write_file(
                layers_dir / "bar_gates.layer", bar_gates_layer,
            )

        # #893: edge_barriers.layer exists only when a road leaves the map.
        # After the buildings and the water, which it keeps off; before the
        # lamps, the edge posts and the trees, which keep off it.
        edge_barriers_layer = self._generate_edge_barriers_layer()
        if edge_barriers_layer is not None:
            files["edge_barriers.layer"] = self._write_file(
                layers_dir / "edge_barriers.layer", edge_barriers_layer,
            )

        # #390: landmarks.layer exists only when a mast, tower or boulder
        # is placed. Written before the trees, which keep off them.
        landmarks_layer = self._generate_landmarks_layer()
        if landmarks_layer is not None:
            files["landmarks.layer"] = self._write_file(
                layers_dir / "landmarks.layer", landmarks_layer,
            )
        # #567: a building held back for a landmark that was left out is
        # placed after all, so no outline is left empty.
        restored = self._restore_left_out_buildings()
        if restored:
            path = layers_dir / "buildings.layer"
            path.write_text(path.read_text(encoding="utf-8").rstrip("\n") + "\n" + restored,
                            encoding="utf-8")

        # #490: locations.layer exists only when a place name is written.
        locations_layer = self._generate_locations_layer()
        if locations_layer is not None:
            files["locations.layer"] = self._write_file(
                layers_dir / "locations.layer", locations_layer,
            )

        # #467: lights.layer exists only when a lamp is placed: street lights
        # where the houses are and a light on each farm's yard. After the
        # buildings, barriers, power lines and landmarks, which it keeps off;
        # before the trees, which keep off it.
        lights_layer = self._generate_lights_layer()
        if lights_layer is not None:
            files["lights.layer"] = self._write_file(
                layers_dir / "lights.layer", lights_layer,
            )

        # #590: delineators.layer exists only when an edge post is placed
        # along a motorway, trunk or primary road (#603: or a numbered one). After the lights, which
        # it keeps off; before the trees, which keep off it.
        delineators_layer = self._generate_delineators_layer()
        if delineators_layer is not None:
            files["delineators.layer"] = self._write_file(
                layers_dir / "delineators.layer", delineators_layer,
            )

        # #425: airfield.layer exists only when a runway gets its markings
        # and lights; it reads the runways the roads layer wrote.
        self.paved_geometry = None
        self.paved_mask_info = None
        airfield_layer = self._generate_airfield_layer()
        if self.paved_geometry is not None:
            try:
                from services.paved_mask import write_paved_mask
                self.paved_mask_info = write_paved_mask(
                    self.paved_geometry, self.terrain_width, self.terrain_depth, output_dir,
                )
            except Exception:  # noqa: BLE001 - optional in the import contract
                logger.warning("paved_mask.png not written", exc_info=True)
        if airfield_layer is not None:
            files["airfield.layer"] = self._write_file(
                layers_dir / "airfield.layer", airfield_layer,
            )

        # Forest decoration phase 2: forest_furniture.layer exists only when
        # an object is placed. Before the stones and the trees, which keep
        # off every object (its ground joins the clear ground).
        furniture_layer = self._generate_forest_furniture_layer()
        if furniture_layer is not None:
            files["forest_furniture.layer"] = self._write_file(
                layers_dir / "forest_furniture.layer", furniture_layer,
            )

        # #422: stones.layer exists only when a stone is placed. Written
        # before the trees, which keep off the large ones.
        stones_layer = self._generate_stones_layer()
        if stones_layer is not None:
            files["stones.layer"] = self._write_file(
                layers_dir / "stones.layer", stones_layer,
            )
        if job and self.stones is not None and len(self.stones):
            job.add_log(
                f"Scattered {len(self.stones)} stones by land class "
                f"({', '.join(f'{k} {v}' for k, v in sorted(self.stone_counts.items()))})",
                "success",
            )

        files["vegetation.layer"] = self._write_file(
            layers_dir / "vegetation.layer",
            self._vegetation_layer_pieces()
        )
        # #740: the layer without its trees, outside the layers folder (no
        # world loads it), for the importer to put in place of
        # vegetation.layer once the trees are in Worlds/<map>.wst.
        if self.tree_count and self.vegetation_without_trees is not None:
            reference_dir = output_dir / "Reference"
            reference_dir.mkdir(parents=True, exist_ok=True)
            files[VEGETATION_WITHOUT_TREES] = self._write_file(
                output_dir / VEGETATION_WITHOUT_TREES,
                self.vegetation_without_trees,
            )
        self.vegetation_without_trees = None
        # Forest decoration: forest_decor.layer exists only when a log or a
        # branch pile is laid; they are placed with the trees.
        decor_layer = self._generate_forest_decor_layer()
        if decor_layer is not None:
            files["forest_decor.layer"] = self._write_file(
                layers_dir / "forest_decor.layer", decor_layer,
            )
        if job and self.tree_count:
            job.add_log(
                f"Planted {self.tree_count} trees and bushes in "
                f"{sum(1 for f in self.forest_splines if f.get('tree_count'))} "
                f"forest(s), clear of roads, buildings and water",
                "success",
            )

        # Project definition, after the layers (see above).
        files["addon.gproj"] = self._write_file(
            output_dir / "addon.gproj",
            self._generate_gproj()
        )

        # Scenario sub-scene (#319, contract §11.30): the game mode and the
        # AI world live here, never in the base world.
        scenario_layers_dir = worlds_dir / f"{self.scenario_name}_Layers"
        scenario_layers_dir.mkdir(parents=True, exist_ok=True)
        files["scenario.ent"] = self._write_file(
            worlds_dir / f"{self.scenario_name}.ent",
            self._generate_scenario_ent()
        )
        files["scenario.ent.meta"] = self._write_file(
            worlds_dir / f"{self.scenario_name}.ent.meta",
            self._generate_meta(
                "ent", f"Worlds/{self.scenario_name}.ent", self.scenario_ent_guid
            )
        )
        files["scenario.default.layer"] = self._write_file(
            scenario_layers_dir / "default.layer",
            self._generate_scenario_layer()
        )
        # The navmesh files' .meta, written ahead with no .nmn beside them
        # (#496, §11.59): the layer above names them, and Workbench keeps
        # these GUIDs when it builds and saves the navmesh.
        for nav in self.navmesh_files:
            meta_path = output_dir / f"{nav['nmn']}.meta"
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            files[f"navmesh.{nav['project']}.nmn.meta"] = self._write_file(
                meta_path, navmesh_meta(nav["nmn"], nav["guid"])
            )
        if job:
            job.add_log(
                f"Wrote the Game Master scenario {self.scenario_name}.ent "
                f"(game mode and AI world, navmesh ceiling {self.navmesh_map_max_y} m)"
            )

        # #658: the preview picture, before the header that names it.
        from services.mission_preview import write_preview

        self.preview = write_preview(output_dir, self.map_name, self.map_name, self.preview_guid)
        if self.preview:
            files["mission.preview.edds"] = str(output_dir / self.preview["edds"])
            if job:
                job.add_log(
                    f"Scenario preview picture {self.preview['edds']} "
                    f"(from {self.preview['source']})", "success")

        # Mission header
        files["mission.conf"] = self._write_file(
            missions_dir / f"{self.map_name}.conf",
            self._generate_mission_conf()
        )

        files["mission.conf.meta"] = self._write_file(
            missions_dir / f"{self.map_name}.conf.meta",
            self._generate_meta("conf", f"Missions/{self.map_name}.conf", self.mission_conf_guid)
        )

        logger.info(f"Generated {len(files)} Enfusion project files in {output_dir}")
        if job:
            job.add_log(f"Generated {len(files)} Enfusion project files", "success")
        return files

    # Stamp the world files with the generator version (issue #99) so users
    # hunting crashes can tell which release produced their map. Only `.ent`
    # and `.layer` carry it. `addon.gproj` must start with `GameProject {`:
    # Workbench reads a leading `//` comment there, but the Workshop's upload
    # check does not and rejects the file (#649). `.meta` and `.conf` are
    # skipped because we haven't confirmed Enfusion's parser tolerates
    # leading `//` comments there. The version is also in
    # `import_manifest.json` (`generator.app_version`) and SETUP_GUIDE.md.
    _GENERATOR_BANNER = (
        f"// Generated by Arma Reforger Base Map Generator v{APP_VERSION}\n"
        f"// https://github.com/tubalainen/arma_reforger_base_map_generator_ng\n"
    )

    def _write_file(self, path: Path, content: str | list[str]) -> str:
        """Write content to file and return the path as string.

        ``content`` may be a list of pieces, written one after another: a
        dense map's roads.layer is 300 MB, and joining it, putting the banner
        before it and encoding it each made one more copy (#851).

        Prepends the generator-version banner to the world files
        (.ent/.layer). `.gproj`, `.meta` and `.conf` are passed through
        untouched: the Workshop rejects an `addon.gproj` that does not
        start with `GameProject {` (#649).
        """
        suffix = path.suffix.lower()
        pieces = [content] if isinstance(content, str) else content
        del content
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            if suffix in (".ent", ".layer"):
                f.write(self._GENERATOR_BANNER)
            for piece in pieces:
                for at in range(0, len(piece), _WRITE_CHARS):
                    f.write(piece[at:at + _WRITE_CHARS])
        # Report every project file as it lands. This used to be DEBUG, which
        # made the whole export phase look like dead air in the Activity Log.
        detail = f"{path.stat().st_size / 1024:.1f} KB"
        if suffix == ".layer":
            entities = sum(piece.count("SplineShapeEntity ") for piece in pieces)
            prefabs = sum(piece.count(' : "{') for piece in pieces)
            parts = []
            if entities:
                parts.append(f"{entities} spline entit{'y' if entities == 1 else 'ies'}")
            if prefabs:
                parts.append(f"{prefabs} prefab instance(s)")
            if parts:
                detail += ", " + ", ".join(parts)
        logger.info(f"Wrote {path.name} ({detail})")
        if suffix == ".layer":
            del pieces
            give_back()
        return str(path)

    # -----------------------------------------------------------------------
    # File generators
    # -----------------------------------------------------------------------

    def _generate_gproj(self) -> str:
        """Generate addon.gproj project definition.

        The form is the one Workbench writes and the Workshop accepts
        (#649), read off 173 published addons and off a map of ours as it
        was published: `GameProject {` as the first bytes, no comment
        anywhere, LF, one-space indentation, ID / GUID / TITLE /
        Dependencies, then a ``Configurations`` block with the six empty
        platform configs of ``PLATFORM_CONFIGS`` in that order, and no
        newline after the closing brace. (v1.5.0 dropped the block because
        one editor-saved project had none; 57 of the 173 are published
        without it, so it is not what the server checks, but it is what
        current Workbench writes.)

        Dependencies are the base game, plus the addon of every object pack
        whose prefabs were written to a layer (#309), one GUID per line. A
        project with two dependencies in exactly this form was opened by
        Workbench 1.9.0.42 and resolved the pack's prefabs. An addon is
        never listed "just in case": Workbench refuses to open a project
        whose dependency it cannot find.
        """
        dependencies = [ARMA_REFORGER_GUID] + [
            dep["addon_guid"] for dep in self.object_pack_dependencies()
        ]
        lines = "\n".join(f'  "{guid}"' for guid in dependencies)
        configs = "\n".join(
            f"  GameProjectConfig {platform} {{\n  }}" for platform in PLATFORM_CONFIGS
        )
        return f'''GameProject {{
 ID "{self.map_name}"
 GUID "{self.project_guid}"
 TITLE "{self.map_name} - Generated Terrain"
 Dependencies {{
{lines}
 }}
 Configurations {{
{configs}
 }}
}}'''

    def tree_summary(self) -> dict:
        """What was planted, from what was written to vegetation.layer.

        Valid after ``generate_all``. ``not_planted_reason`` is a key of
        ``TREE_NOT_PLANTED_REASONS`` when forests have generators but the
        planting step could not run, else None; a map whose forests are
        all too small to hold a tree is not a failure.
        """
        with_generator = sum(1 for f in self.forest_splines if f.get("generator_fq"))
        failed = bool(
            self.plant_trees and with_generator and not self.tree_count
            and self.trees_not_planted_reason
        )
        return {
            "enabled": bool(self.plant_trees),
            "entity_class": TREE_ENTITY_CLASS,
            "tree_count": int(self.tree_count),
            "forests_with_generator": with_generator,
            "forests_planted": sum(
                1 for f in self.forest_splines if f.get("tree_count")
            ),
            "density_factor": round(float(self.tree_density_factor), 4),
            "max_objects": TREE_MAX_OBJECTS,
            # Forests planted in stands (config.forest_stands).
            "forests_in_stands": int(self.forest_stands_used),
            # #750: only where the stages are real (Sweden).
            **({"real_stages": stages} if (stages := self._real_stage_summary()) else {}),
            # #749: only where the kinds of forest are read (Sweden).
            **({"real_types": types} if (types := self._real_type_summary()) else {}),
            "not_planted_reason": self.trees_not_planted_reason if failed else None,
            # Whether the heightmap's sea and lake beds were kept clear
            # too (a map with no carved water has none to keep clear).
            "water_beds_kept_clear": bool(self.water_bed_used),
            # #316: planted outside the forests (in tree_count too).
            "tree_lines": [dict(r) for r in self.tree_lines],
            "line_tree_count": sum(int(r["tree_count"]) for r in self.tree_lines),
            "single_tree_count": int(self.single_tree_count),
            "orchards": [dict(r) for r in self.orchards],
            "orchard_tree_count": sum(int(r["tree_count"]) for r in self.orchards),
            # #392: the shrubs in front of the forests (in tree_count too).
            "edge_shrub_count": int(self.edge_shrub_count),
            # #480: shrub lines along roads, ponds, railways and poles.
            "shrub_lines": dict(self.shrub_line_counts),
            # #636: in the power lines' corridors through forest.
            "power_corridors": dict(self.power_corridor_stats),
            "edge_length_m": round(float(self.edge_length_m), 1),
            "edge_forests": int(self.edge_forests),
            "forests_failed": int(self.forests_failed),
            # #466: gardens round houses (in tree_count too).
            "gardens": dict(self.garden_counts),
            # #479: round farm buildings and works (in tree_count too).
            "yard_planting": dict(self.yard_planting_counts),
            # #740: what the importer's -builddata needs to build the trees
            # into Worlds/<map>.wst (import_manifest.json, forests.wst).
            # tree_count is every Tree entity in vegetation.layer, which is
            # what the build log's `streamable <bytes> <N>` counts.
            "wst": self._wst_summary(),
        }

    def _wst_summary(self) -> dict:
        lo, hi = self._world_bounds()
        return {
            "build": bool(self.tree_count),
            "expected_streamable": int(self.tree_count),
            "streaming_block": WORLD_STREAMING_BLOCK_M,
            "world_bounds": {
                "min": [round(v, 3) for v in lo],
                "max": [round(v, 3) for v in hi],
            },
            "replacement": VEGETATION_WITHOUT_TREES if self.tree_count else None,
        }

    def object_pack_dependencies(self) -> list[dict]:
        """The object packs the written layers use, in a stable order: one
        dict per pack with its name, addon id and GUID, the addon version
        its catalogue was measured on, and how many buildings use it."""
        from config.object_packs import OBJECT_PACKS
        from config.scandi_objects import SCANDI_PACK_KEY

        out = []
        objects = sum(self._pack_object_usage.values())
        extra = {SCANDI_PACK_KEY} if objects else set()
        for key in sorted(set(self.object_pack_usage) | set(self.object_pack_sign_usage) | extra):
            pack = OBJECT_PACKS.get(key)
            count = self.object_pack_usage.get(key, 0)
            signs = self.object_pack_sign_usage.get(key, 0)
            others = objects if key == SCANDI_PACK_KEY else 0
            if pack is None or count + signs + others <= 0:
                continue
            entry = {
                "key": pack.key,
                "name": pack.name,
                "addon_id": pack.addon_id,
                "addon_guid": pack.addon_guid,
                "measured_version": pack.measured_version,
                "buildings": count,
            }
            if signs:  # props.layer (#311); absent when no sign is placed
                entry["signs"] = signs
            if others:  # landmarks.layer and a playground (#766)
                entry["objects"] = others
            out.append(entry)
        # #355 step 2: Rail Enfusion Redux, only when railways.layer holds
        # something of it (a track piece, a portal, a mast or a wire, #357).
        # Its Railway Generator comes in through RER's own addon.gproj.
        if self.rer_entity_count > 0:
            from config.rail_track import (
                RER_ADDON_GUID, RER_ADDON_ID, RER_ADDON_NAME, RER_MEASURED_VERSION,
            )

            out.append({
                "key": "rail_enfusion_redux",
                "name": RER_ADDON_NAME,
                "addon_id": RER_ADDON_ID,
                "addon_guid": RER_ADDON_GUID,
                "measured_version": RER_MEASURED_VERSION,
                "buildings": 0,
                "rail_pieces": int(self.rail_piece_count),
                "rail_objects": int(self.rer_entity_count),
            })
        return out

    def _generate_world_ent(self) -> str:
        """Generate world .ent file.

        The Workbench-saved reference at
        Testprojekt/Worlds/testworld.ent is zero bytes. The editor rebuilds
        the world entity (with its BSP, bounds, layer index) on first save.
        The pre-1.5 generator emitted a hand-built ``Layer default { Index 0 }
        Layer managers { Index 1 } …`` block; nothing else in the codebase
        ever read it back, and the editor overwrites it on save anyway.
        v1.5.0 emits an empty file (the version banner is added by
        ``_write_file`` regardless).
        """
        return ""

    def _generate_meta(self, resource_type: str, resource_path: str, guid: str) -> str:
        """
        Generate a .meta file for a resource.

        Args:
            resource_type: "ent" or "conf"
            resource_path: Relative path to the resource file.
            guid: Unique 16-char hex GUID for this specific resource.
        """
        # Determine resource class name
        if resource_type == "ent":
            class_name = "ENTResourceClass"
        elif resource_type == "conf":
            class_name = "CONFResourceClass"
        else:
            class_name = "ResourceClass"

        platforms = "\n".join(
            f'  {class_name} {platform}{" : PC" if platform != "PC" else ""} {{\n  }}'
            for platform in PLATFORM_CONFIGS
            if platform not in ("PS4", "PS5")  # PS not in standard meta configs
        )

        return f'''MetaFileClass {{
 Name "{{{guid}}}{resource_path}"
 Configurations {{
{platforms}
 }}
}}
'''

    def _render_prefab_instance(
        self,
        *,
        key: str | None = None,
        cls: str | None = None,
        guid: str | None = None,
        path: str | None = None,
        instance_name: str | None = None,
        coords: tuple[float, float, float] = (0.0, 0.0, 0.0),
        inline_comment: str | None = None,
        extra_lines: list[str] | None = None,
    ) -> str:
        """Render a single ``ClassName [Name] : "{GUID}path" { coords … }`` block.

        Matches the verbatim form Workbench writes to the saved
        ``testworld_Layers/default.layer`` reference: typed-inheritance with
        the per-prefab GUID, optional instance name, and a single ``coords``
        property. No inline schema-extension properties — anything beyond
        ``coords`` requires a verified reference line first.

        Either ``key`` (looked up in WORLD_PREFAB_*) or the four explicit
        ``cls / guid / path / instance_name`` arguments must be supplied.
        Explicit args take precedence over key-lookup defaults.

        ``extra_lines`` appends already-indented property lines after
        ``coords`` — currently only the buildings layer's ``angles 0 <yaw> 0``,
        which is verified against shipped community building layers. It is
        **not** an escape hatch for unverified properties: every line passed
        here needs a reference line behind it, same as ``coords`` (contract
        §3 — inline properties on a prefab instance caused #111).
        """
        if key is not None:
            cls = cls or WORLD_PREFAB_CLASS[key]
            guid = guid or WORLD_PREFAB_GUIDS[key]
            path = path or WORLD_PREFABS[key]
            instance_name = instance_name or WORLD_PREFAB_INSTANCE_NAME.get(key)
        if not (cls and guid and path):
            raise ValueError(
                "_render_prefab_instance requires either a known key or "
                "explicit cls/guid/path"
            )
        head = cls + (f" {instance_name}" if instance_name else "")
        head += f' : "{{{guid}}}{path}"'
        suffix = f" // {inline_comment}" if inline_comment else ""
        cx, cy, cz = coords
        body = [f" coords {cx:.3f} {cy:.3f} {cz:.3f}"]
        body.extend(extra_lines or [])
        return (
            f"{head} {{{suffix}\n"
            + "\n".join(body)
            + "\n}\n"
        )

    def _render_world_env_block(self) -> str:
        """Render the ``GenericWorldEntity world : "{GUID}…" { … }`` block.

        The world entity is a *prefab instance* like every other bootstrap
        entity — it inherits from ``GenericWorld_Default.et``. Up to and
        including v1.7.5 this method emitted a bare ``GenericWorldEntity
        world {`` with no prefab reference at all, making it the only entity
        in the layer without one (issue #159). The header is now built from
        the same ``WORLD_PREFAB*`` tables every other entity uses, so the
        GUID has a single source of truth.

        Env property values are verified against
        BohemiaInteractive/Arma-Reforger-Samples (Assets_Showcase_Base) and
        the Utflandia community map.

        BSP and blockSize are omitted: Workbench-authored spatial data,
        rebuilt on first save. ``boundMins`` / ``boundMaxs`` and
        ``streamingBlock`` are written (#740): with them the importer's
        ``-builddata`` writes the trees into ``Worlds/<map>.wst``, and
        without the bounds it keeps only the objects within about 1 km of
        the origin. A text world loads with them, with or without a
        ``.wst`` (measured on 1.9.0.42); Workbench rewrites the bounds on
        save. Ocean materials are omitted by policy; user drags them in via
        Workbench Environment tab per Atlas 2 p.5.
        """
        planets = "\n".join(f'  "{p}"' for p in WORLD_ENV_PLANET_PRESET)
        head = (
            f'{WORLD_PREFAB_CLASS["world"]} {WORLD_PREFAB_INSTANCE_NAME["world"]}'
            f' : "{{{WORLD_PREFAB_GUIDS["world"]}}}{WORLD_PREFABS["world"]}"'
        )
        lo, hi = self._world_bounds()
        return (
            f"{head} {{\n"
            f" boundMins {lo[0]:.3f} {lo[1]:.3f} {lo[2]:.3f}\n"
            f" boundMaxs {hi[0]:.3f} {hi[1]:.3f} {hi[2]:.3f}\n"
            f' SkyPreset "{WORLD_ENV_SKY_PRESET}"\n'
            " PlanetPreset {\n"
            f"{planets}\n"
            " }\n"
            f" CloudsRenderer {WORLD_ENV_CLOUDS_RENDERER}\n"
            f' CloudsPreset "{WORLD_ENV_CLOUDS_PRESET}"\n'
            f' LensFlaresConfig "{WORLD_ENV_LENS_FLARES_CONFIG}"\n'
            f" streamingBlock {WORLD_STREAMING_BLOCK_M}\n"
            "}\n"
        )

    def _world_bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The world box written into ``GenericWorldEntity`` (#740): the
        terrain with a margin, from below its lowest ground to well above
        its highest. ``import_manifest.json`` (forests.wst) carries the
        same box."""
        m = WORLD_BOUNDS_MARGIN_M
        lo = (-m, self.min_elevation - WORLD_BOUNDS_BELOW_M, -m)
        hi = (self.terrain_width + m, self.max_elevation + WORLD_BOUNDS_ABOVE_M,
              self.terrain_depth + m)
        return lo, hi

    def _generate_default_layer(self) -> str:
        """Generate the default layer.

        Mirrors the entity set every shipped Reforger map writes: a
        ``GenericWorldEntity world { Sky/Planet/Clouds/LensFlares }``
        block first, then ``GenericTerrainEntity <Map>_Terrain : "{GUID}…"`` (no
        inline grid/height props — those live in tileMap.conf), then
        Lighting, Fog, Post-processing, EnvProbe. The world entity's BSP /
        bounds / blockSize are Workbench-authored spatial data and are
        rebuilt on first save.
        """
        center_x = self.terrain_width / 2
        center_z = self.terrain_depth / 2
        camera_y = self.max_elevation + 200

        parts = [
            self._render_world_env_block(),
            self._render_prefab_instance(
                key="terrain",
                # #531: named after the map, so each map's terrain data gets
                # its own folder (Worlds/<Map>_Terrain/), not a shared one.
                instance_name=terrain_entity_name(self.map_name),
            ),
            self._render_prefab_instance(
                key="lighting",
                coords=(center_x, camera_y, center_z),
            ),
            self._render_prefab_instance(key="fog"),
            self._render_prefab_instance(key="post_processing"),
            self._render_prefab_instance(
                key="env_probe",
                coords=(center_x, 50.0, center_z),
            ),
        ]
        return "".join(parts)

    def _generate_managers_layer(self) -> str:
        """Generate the managers layer (Atlas 2 bootstrap entities).

        Emits every key from ``MANDATORY_BOOTSTRAP_KEYS`` plus the
        country-resolved AmbientSounds prefab. All entries are written in
        the typed-inheritance form ``ClassName [Name] : "{GUID}path"`` with
        per-prefab GUIDs lifted from the reference layer. No inline schema
        properties beyond ``coords`` — anything else (e.g.
        ``PlayFromCameraPosition``, ``Latitude``/``Longitude``) is dropped
        until we verify it against a saved-by-editor line. Issue #111.
        """
        center_x = self.terrain_width / 2
        center_z = self.terrain_depth / 2
        camera_y = self.max_elevation + 200

        header = (
            f"// Managers layer — Atlas 2 bootstrap entities, v1.5.0.\n"
            f"// Entries: {', '.join(MANDATORY_BOOTSTRAP_KEYS)}\n"
            f"// Ambient sounds: resolved to {self.ambient_prefab}\n"
            f"//   (countries detected: {', '.join(self.country_codes) or 'none'})\n"
        )

        # Camera goes at the terrain center, looking down from altitude;
        # env_probe entries already live in default.layer. Everything else
        # spawns at the origin — matches the reference where every manager
        # sits within a few metres of (0,0,0).
        prefab_renderers = {
            "camera": (center_x, camera_y, center_z),
            "time_weather": (0.0, 0.0, 0.0),
            "sound_world": (0.0, 0.0, 0.0),
            "forest_sync": (0.0, 0.0, 0.0),
            "destruction": (0.0, 0.0, 0.0),
            "mp_destruction": (0.0, 0.0, 0.0),
            "preload": (0.0, 0.0, 0.0),
            "radio_broadcast": (0.0, 0.0, 0.0),
            "music_manager": (0.0, 0.0, 0.0),
        }
        parts = [
            self._render_prefab_instance(key=key, coords=coords)
            for key, coords in prefab_renderers.items()
        ]

        # Ambient sounds — biome-resolved at __init__ time. Uses the path-keyed
        # GUID table, not WORLD_PREFAB_GUIDS; wrapper class is `GenericEntity`
        # (matches the reference line in default.layer).
        ambient_guid = AMBIENT_SOUND_PREFAB_GUIDS.get(self.ambient_prefab)
        if ambient_guid is None:
            raise ValueError(
                f"Unverified AmbientSounds prefab {self.ambient_prefab!r}: "
                "add its real Workbench GUID to AMBIENT_SOUND_PREFAB_GUIDS "
                "before shipping (see plan §Open questions #1)."
            )
        parts.append(
            self._render_prefab_instance(
                cls="GenericEntity",
                guid=ambient_guid,
                path=self.ambient_prefab,
                inline_comment="biome-matched ambient sound",
            )
        )

        return header + "".join(parts)

    def _generate_gamemode_layer(self) -> str:
        """The base world's ``gamemode`` layer: empty, on purpose.

        The game mode lives in the scenario sub-scene (#319,
        ``_generate_scenario_layer``), never in the base world: Bohemia's
        Game Mode Setup plugin refuses a root world, and a game mode or AI
        world here would clash with any scenario built on top. The empty
        layer is kept so the base world's layer list stays as it was.
        """
        return ""

    @property
    def navmesh_map_max_y(self) -> int:
        """``MapMaxY`` the AI world needs for this terrain (#319, §11.28)."""
        return navmesh_map_max_y(self.max_elevation)

    def _generate_scenario_ent(self) -> str:
        """The scenario world: a sub-scene of the base world, nothing else.

        Byte for byte what Workbench writes for File > New World > Sub-scene
        (contract §11.30), apart from the version banner and a final newline.
        """
        return (
            "SubScene {\n"
            f' Parent "{{{self.world_ent_guid}}}Worlds/{self.map_name}.ent"\n'
            "}\n"
        )

    def _generate_scenario_layer(self) -> str:
        """The scenario's ``default.layer``: game mode, perception, AI world, map.

        The four prefabs of Bohemia's Game Master template, unnamed at the
        origin, as measured to load and to pass the plugin's own validation
        (contract §11.30). ``SCR_AIWorld`` names one navmesh file per
        project, whose ``.meta`` the ZIP carries (#496, §11.59); Workbench
        builds and saves the files themselves. When the terrain reaches the
        navmesh ceiling, ``MapMaxY`` is raised on every navmesh project, in
        the form measured on a lifted map (§11.28).
        """
        header = (
            "// Scenario layer — Game Master mode and the AI world (#319).\n"
            f"// Sub-scene of Worlds/{self.map_name}.ent; open "
            f"Worlds/{self.scenario_name}.ent to play or to build the navmesh.\n"
        )
        parts: list[str] = []
        for key in SCENARIO_PREFABS:
            if key == "ai_world":
                parts.append(self._render_ai_world())
                continue
            parts.append(
                self._render_prefab_instance(
                    cls=SCENARIO_PREFAB_CLASS[key],
                    guid=SCENARIO_PREFAB_GUIDS[key],
                    path=SCENARIO_PREFABS[key],
                )
            )
        return header + "".join(parts)

    @property
    def navmesh_files(self) -> list[dict]:
        """The scenario's three navmesh files, pre-wired (#496, §11.59)."""
        return navmesh_files(self.map_name)

    def _render_ai_world(self) -> str:
        """``SCR_AIWorld`` with every navmesh project wired to its own file.

        Per ``NavmeshWorldComponent``, in the prefab's order: the
        ``WorldSettings NavmeshWorldParams`` override only when the terrain
        needs ``MapMaxY`` raised (§11.28), then ``NavmeshSettings`` with its
        ``BaseNavmeshFilesConfig { NavmeshFile }`` naming the file whose
        ``.nmn.meta`` the ZIP carries (#496). Without a named file every
        project of a headless build overwrites one
        ``worlds/autogeneratedNavmesh.nmn``.
        """
        head = (
            f'{SCENARIO_PREFAB_CLASS["ai_world"]} : '
            f'"{{{SCENARIO_PREFAB_GUIDS["ai_world"]}}}{SCENARIO_PREFABS["ai_world"]}" {{\n'
        )
        map_max_y = self.navmesh_map_max_y
        lines: list[str] = []
        if map_max_y != NAVMESH_DEFAULT_MAP_MAX_Y:
            lines.append(
                f"// Highest ground {self.max_elevation:.0f} m: navmesh ceiling raised "
                f"from {NAVMESH_DEFAULT_MAP_MAX_Y} to {map_max_y} m.\n"
            )
        lines += [head, " components {\n"]
        for f in self.navmesh_files:
            lines.append(f'  NavmeshWorldComponent "{{{f["component_id"]}}}" {{\n')
            if map_max_y != NAVMESH_DEFAULT_MAP_MAX_Y:
                lines += [
                    f'   WorldSettings NavmeshWorldParams "{{{f["world_settings_id"]}}}" {{\n',
                    f"    MapMaxY {map_max_y}\n",
                    "   }\n",
                ]
            lines += [
                f'   NavmeshSettings {f["settings_class"]} "{{{f["settings_id"]}}}" {{\n',
                f'    NavmeshFilesConfig BaseNavmeshFilesConfig "{{{f["files_config_id"]}}}" {{\n',
                f'     NavmeshFile "{{{f["guid"]}}}{f["nmn"]}"\n',
                "    }\n",
                "   }\n",
                "  }\n",
            ]
        lines += [" }\n", " coords 0.000 0.000 0.000\n", "}\n"]
        return "".join(lines)

    def _generate_roads_layer(self) -> str:
        """The roads layer as one text (:meth:`_roads_layer_pieces`)."""
        return "".join(self._roads_layer_pieces())

    def _roads_layer_pieces(self) -> list[str]:
        """
        Generate the roads layer: one SplineShapeEntity per road, with its
        ``RoadGeneratorEntity`` child (#314).

        The child is written in the form Workbench itself saves, in an
        anonymous child block of the spline, with the prefab file's own GUID
        (``config.roads.road_generator_child``). A prefab without a measured
        GUID keeps the outline only: a bare path resolves to nothing.

        The generator LOADS EMPTY, like a forest generator: its
        ``RoadEntity`` (the drivable surface) exists only after Workbench
        rebuilds it (``OnShapeChanged``, contract §11.22).

        v1.1.0 also nested a child here and world load stalled at 4 %
        (reverted in v1.2.3). That child used the addon GUID, paths that do
        not exist in the game, no entity class and no child block; see the
        comment over ``PREFAB_GUIDS`` in ``config/roads.py``.

        The prefab name and its ``{GUID}path`` stay in the trailing ``//``
        comment too, and ``Reference/roads_reference.csv`` carries them per
        road: a Workbench save drops comments.

        Spline points include Y (elevation) values sampled from the heightmap
        so roads follow the terrain surface, and are simplified to at most
        ``MAX_SPLINE_POINTS`` vertices to avoid choking the Workbench loader
        on long OSM ways.

        Entity format:
          SplineShapeEntity Road_N { // <name> | prefab: RG_Road_… | fq: {GUID}…
           coords X Y Z
           Points {
            ShapePoint sp_0 { Position 0 0 0 }
            ShapePoint sp_1 { Position relX relY relZ }
            ...
           }
           {
            RoadGeneratorEntity : "{GUID}PrefabLibrary/…/RG_Road_….et" {
             coords 0.000 0.000 0.000
            }
           }
          }

        Road entities are clipped to terrain bounds — roads with origin
        outside the terrain or fewer than 2 points within bounds are skipped.
        """
        if not self.road_data or not self.transformer:
            return [
                '// Road layer — no road data available or coordinate transformer not configured.\n'
                '// Use Reference/roads_enfusion.geojson to manually place roads.\n'
                '// Use Reference/roads_reference.csv for road type/surface/width details.\n'
            ]

        roads = self.road_data.get("roads", [])
        if not roads:
            return ['// Road layer — no road segments found in the area.\n']

        entities = []
        skipped = 0
        clipped = 0
        chunked = 0
        # #386: the ground under every deck, which no road's flatter may reach.
        # An STRtree, not one union: a map has thousands of road parts and
        # each asks only about the decks near it.
        deck_ground = None
        if self.road_bridges:
            from shapely import STRtree

            from services.road_bridges import _footprint

            prints = [_footprint(p) for p in self.road_bridges if p.height_a is not None]
            deck_ground = STRtree(prints) if prints else None

        # #662: the points two or more roads share, where one road's bed
        # lies over another's.
        junctions = self._road_junction_keys(roads)

        for i, road in enumerate(roads):
            points = road.get("spline_points", [])
            if len(points) < 2:
                skipped += 1
                continue

            # Transform points to local coordinates with elevation sampling
            local_points = self.transformer.transform_points(
                points,
                elevation_array=self.elevation_array,
            )
            # #662: near a junction the heights are read every 2 m, so the
            # simplifier below sees the other road's level bed and keeps the
            # points that hold this road on it.
            if not road.get("is_bridge"):
                sampled = self._sample_near_junctions(points, local_points, junctions)
                self.road_points_sampled_at_junctions += len(sampled) - len(local_points)
                local_points = sampled

            # Clip: keep only points within terrain bounds (with small margin).
            # Same constant road_processor.clip_roads_to_terrain() uses, so the
            # Reference/ exports and this layer agree on which vertices exist
            # (#268). Roads arriving here are normally already clipped, which
            # leaves this filter as an idempotent guard.
            margin = ROAD_CLIP_MARGIN_M
            def _inside(pts):
                return [
                    pt for pt in pts
                    if -margin <= pt["x"] <= self.terrain_width + margin
                    and -margin <= pt["z"] <= self.terrain_depth + margin
                ]

            in_bounds = _inside(local_points)

            if len(in_bounds) < 2:
                clipped += 1
                continue

            # Simplify on horizontal *and* vertical error so the spline keeps
            # the control points that hold it on the ground (#161), at the set
            # tolerances whatever the road's length: anything still over the
            # Workbench-safe cap is chunked below into splines that share
            # their boundary vertex. #689: loosening the tolerances for the
            # whole road once it was over the cap (2x .. 32x) let a 2.6 km
            # path on SE_59N_15E hang 0.45 m over a stream it crosses and lie
            # 0.65 m under its ground elsewhere, far from any junction.
            simplified = self._simplify_road_polyline(in_bounds, max_pts=len(in_bounds))
            if self.path_fords and road.get("highway_type") in _FORD_HIGHWAYS:
                # #668: after the simplifier, so every point through a ford
                # stays: a ramp down a bank is 4 m long.
                from services.path_fords import densify_at_fords

                simplified, at_fords = densify_at_fords(
                    simplified, self.path_fords, self.elevation_array,
                    getattr(self.transformer, "terrain_size_m", None), self.cell_size,
                )
                self.road_points_at_fords += at_fords
            on_own_deck = False
            own = None
            if self.road_bridges:
                # #375: on a deck the road runs just under its drive
                # surface: a bridge way's own road all the way, an approach
                # under the deck's overhang.
                from services.road_bridges import hold_on_decks, plan_for_road

                own = plan_for_road(
                    self.road_bridges, road.get("osm_ids") or [road.get("osm_id")],
                ) if road.get("is_bridge") else None
                simplified, held = hold_on_decks(simplified, self.road_bridges, own)
                self.road_points_on_decks += held
                # #386: a bridge way's own road lies on its deck, metres
                # over the ground cut under it. Its generator must never
                # level the terrain to it: Workbench's road flatter
                # (AdjustHeightMap, 1 on every RG_ prefab) would fill the
                # cut back up to the deck whenever the road is rebuilt in
                # the editor, burying the pillars (up to 12.6 m on
                # Lillehammer). Vanilla roads over ConcreteBridge_01 decks
                # mostly carry 0 as well (contract §11.50).
                on_own_deck = own is not None and held > 0
            # #598: a short segment between long ones makes Workbench's
            # Catmull-Rom curve stall and back up over it, and the road
            # mesh built along it crashed Workbench (Game Master, access
            # violation). Grade the spacing with points on the same line,
            # before the #589 fit, so the fit's tangents see the graded line.
            graded = grade_spacing(simplified)
            self.road_points_graded += len(graded) - len(simplified)
            simplified = graded
            road_name = road.get("name", "").replace('"', "'")
            prefab_name = validate_road_prefab(
                road.get("enfusion_prefab", "")
            )
            # #589: the spline the engine builds without invalid segments:
            # explicit tangents on every point, a too-tight bend opened up
            # (a point dropped or moved, none added), a hairpin split into
            # pieces that end there. Bridge deck edges stay where they are.
            fit_width = road.get("built_width_m")
            if fit_width is None:
                fit_width = road_built_width_m(prefab_name)
            pieces = self._fit_road(
                simplified, float(fit_width), self._deck_fixed(simplified, deck_ground),
            )
            if len(pieces) > 1:
                self.spline_fit_stats["roads_split"] += 1
                self.spline_fit_stats["splits"] += len(pieces) - 1
            chunks = []
            for piece in pieces:
                piece_chunks = self._chunk_polyline(piece, max_pts=MAX_SPLINE_POINTS)
                chunked += len(piece_chunks) > 1
                chunks.extend(piece_chunks)
            # The pieces share their end points: the road's line has each once.
            line = pieces[0] + [pt for piece in pieces[1:] for pt in piece[1:]]
            self._road_lines_written.append(
                (road, [(float(p["x"]), float(p["z"])) for p in line]))

            # Descriptive entity name (v1.4.0 — Atlas 2 alignment).
            namer_props = {
                "ref": road.get("ref", ""),
                "name": road_name,
                "surface": road.get("surface", "asphalt"),
            }
            paints = expected_surface("Road", namer_props)

            # One entity per chunk. Chunks share their boundary vertex, so a
            # split road still reads as one continuous road in the editor; the
            # `_partN` suffix keeps the relationship obvious in the hierarchy.
            for part_idx, local_points in enumerate(chunks):
                origin = local_points[0]
                # #308: no tree on the carriageway or its verge. The
                # carriageway is as wide as the generator builds it, which can
                # be wider than the real road (#317: a 4 m dirt prefab under a
                # 3 m track, an asphalt road under 3.5 m), and the ground is
                # levelled that wide.
                carriageway_m = max(
                    float(road.get("width_m") or 4.0),
                    float(road.get("built_width_m") or 0.0),
                )
                first = len(self._clear_ground)
                self._keep_clear_line(
                    local_points, carriageway_m / 2.0 + TREE_ROAD_CLEARANCE_M,
                )
                self._road_ground_ids.update(id(g) for g in self._clear_ground[first:])
                # #420: a short service stub keeps its clear ground (above),
                # its paint and its bed, but gets no spline.
                if road.get("paint_only"):
                    self.road_stubs_paint_only += 1
                    continue

                # #386: Workbench's road flatter levels the ground to the
                # spline out to RoadWidth/2 + FalloffStartWidth, blending
                # back over RoadFalloffWidth. Where that reaches under a
                # deck it fills the cut there (Rust importer, B386_F3LIL:
                # approach roads 2-5 m from a deck raised it by up to
                # 9.6 m), so such a part gets no flatter either; the
                # heightmap already carries its bed (#317).
                unflatten = on_own_deck
                if not unflatten and deck_ground is not None and len(local_points) >= 2:
                    from shapely.geometry import LineString

                    geo = ROAD_PREFAB_GEOMETRY.get(prefab_name)
                    if geo:
                        # The generator's own RoadWidth: the override the
                        # layer writes (#323), else the prefab's.
                        width = geo["width"]
                        if road.get("built_width_m") is not None:
                            width = road_width_override_m(
                                prefab_name, road["built_width_m"],
                            ) or width
                        reach = (width / 2.0 + geo["falloff_start"]
                                 + geo["falloff"] + ROAD_FLATTER_MARGIN_M)
                        part_line = LineString([(p["x"], p["z"]) for p in local_points])
                        unflatten = len(deck_ground.query(
                            part_line, predicate="dwithin", distance=reach,
                        )) > 0

                point_defs = []
                positions = []
                tangents = []
                for j, pt in enumerate(local_points):
                    rel_x = pt["x"] - origin["x"]
                    rel_y = pt["y"] - origin["y"]
                    rel_z = pt["z"] - origin["z"]
                    positions.append(f"{rel_x:.3f} {rel_y:.3f} {rel_z:.3f}")
                    tangents.append(_tangent_text(pt))
                    point_defs.append(_shape_point_block(j, positions[-1], tangents[-1]))

                # Descriptive entity name (v1.4.0 — Atlas 2 alignment).
                entity_name = self._namer.make_name(
                    "Road",
                    properties=namer_props,
                    x_local=origin["x"],
                    z_local=origin["z"],
                )
                if len(chunks) > 1:
                    entity_name = f"{entity_name}_part{part_idx + 1}"
                self._record_surface(entity_name, paints)
                self._check_spline(entity_name, "roads", local_points, float(fit_width))

                comment_parts = []
                if road_name:
                    comment_parts.append(road_name)
                comment_parts.append(f"prefab: {prefab_name}")
                if paints:
                    comment_parts.append(f"paints: {paints}")
                if len(chunks) > 1:
                    comment_parts.append(
                        f"part {part_idx + 1}/{len(chunks)} — shares its end "
                        f"vertex with the neighbouring part"
                    )
                # When the prefab is in the Atlas 2 catalogue, also surface its
                # fully-qualified `{guid}path.et` form so the editor user can
                # paste it directly into the RoadGeneratorEntity Prefab field
                # (saves a Resource Browser search).
                fq = fully_qualified_road_prefab(prefab_name)
                if fq:
                    comment_parts.append(f"fq: {fq}")
                comment = " // " + " | ".join(comment_parts)

                # #314: the generator, as Workbench saves it (§11.20):
                #   {
                #    RoadGeneratorEntity : "{GUID}path.et" {
                #     coords 0 0 0
                #    }
                #   }
                # Written alone it loads empty; #353 writes the road under it.
                # #323: a narrow asphalt road carries its real width as
                # RoadWidth, the line and form Workbench saved (§11.37), so
                # the road built is as wide as the bed and the paint.
                # #353: and the road built, as Workbench saves it after the
                # build (§11.41): a RoadEntity under the generator, keyed by
                # the ID of the prefab's own RoadEntity child so it inherits
                # the prefab's material. The road then loads built.
                child_block = ""
                road_width = None
                road_built = False
                flatter_off = False
                generator = road_generator_child(prefab_name)
                if generator:
                    cls, guid, path = generator
                    if road.get("built_width_m") is not None:
                        road_width = road_width_override_m(
                            prefab_name, road["built_width_m"],
                        )
                    # #632: the heightmap already carries the road's bed
                    # (#317), and the flatter the import's rebuild runs moves
                    # that ground again: measured in Workbench 2026-12-19,
                    # up to 0.174 m off the package along a main road where
                    # a side road joins, 0.03-0.05 m from the main road's
                    # own flatter 144 m from any junction, 0.015 m (the
                    # tile's quantisation) with it off on every road. So
                    # every generator carries AdjustHeightMap 0, except
                    # where the heightmap has no bed and only Workbench
                    # levels the ground: a map made without the bed, and a
                    # bridge way with no deck of its own (#386's parts stay
                    # off there all the same). #668: not a path bridge, which
                    # is built on the ground and has a bed (and a ford where
                    # it goes through a small stream).
                    on_ground = own is None and self._path_bridge_on_ground(road)
                    flatter_off = unflatten or not (
                        self._heightmap_without_road_bed()
                        or (bool(road.get("is_bridge")) and not on_own_deck and not on_ground)
                    )
                    self.path_bridges_on_ground += int(on_ground and flatter_off)
                    # Workbench saves a generator's properties in their
                    # declaration order: AdjustHeightMap before RoadWidth.
                    extra = [" AdjustHeightMap 0"] if flatter_off else []
                    if road_width is not None:
                        extra.append(f" RoadWidth {road_width:g}")
                    built_width = road.get("built_width_m")
                    if built_width is None:
                        built_width = road_built_width_m(prefab_name)
                    road_lines = road_entity_lines(
                        prefab_name, positions, float(built_width), entity_name,
                        tangents if None not in tangents else None,
                    )
                    if road_lines:
                        extra += [f" {line}" for line in road_lines]
                        road_built = True
                        self.roads_built += 1
                    instance = self._render_prefab_instance(
                        cls=cls, guid=guid, path=path,
                        extra_lines=extra or None,
                    )
                    child_block = (
                        " {\n"
                        + "".join(f"  {line}\n" for line in instance.splitlines())
                        + " }\n"
                    )
                    self.generator_children[cls] = (
                        self.generator_children.get(cls, 0) + 1
                    )
                    if flatter_off:
                        self.roads_flatter_off += 1
                    else:
                        self.roads_flatter_kept += 1
                    if unflatten:
                        self.roads_on_decks_unflattened += 1
                        if not on_own_deck:
                            self.roads_near_decks_unflattened += 1

                entities.append(
                    f'SplineShapeEntity {entity_name} {{{comment}\n'
                    f' coords {origin["x"]:.3f} {origin["y"]:.3f} {origin["z"]:.3f}\n'
                    f' Points {{\n'
                    + "\n".join(point_defs) + "\n"
                    f' }}\n'
                    + child_block
                    + '}'
                )

                # Record the spline exactly as emitted, for import_manifest.json.
                # `prefab_fq` is null when the prefab is not in the Atlas 2
                # GUID catalogue: a bare path silently resolves to nothing in
                # Workbench, so it is better for a consumer to see null and
                # fall back to a Resource Browser search than to paste a path
                # that fails quietly.
                self.road_splines.append({
                    "entity": entity_name,
                    "layer": "roads",
                    "prefab": prefab_name,
                    "prefab_fq": fq,
                    # #314: the RoadGeneratorEntity is in the layer under
                    # this spline. An importer must not attach a second one.
                    "generator_in_layer": bool(generator),
                    # #353: its RoadEntity is written too: the road loads built.
                    "road_in_layer": road_built,
                    "osm_id": road.get("osm_id"),
                    "road_name": road_name or None,
                    "highway_type": road.get("highway_type"),
                    "surface": road.get("surface"),
                    "width_m": road.get("width_m"),
                    # What the generator prefab builds, which is what the
                    # heightmap was levelled for and the mask painted to
                    # (#317). `width_m` is the real road's, from OSM.
                    "built_width_m": road.get("built_width_m"),
                    # #323: the RoadWidth written on this spline's generator,
                    # null when the prefab's own width is the one built.
                    "road_width_m": road_width,
                    # #632: false on every spline whose generator carries
                    # AdjustHeightMap 0: the heightmap has the bed, and a
                    # rebuild must not move it (nor refill the ground cut
                    # under a deck, #386). An importer must not switch it
                    # back on. True only where the heightmap has no bed
                    # (the prefab's own setting), or with no generator.
                    "adjust_height_map": not (bool(generator) and flatter_off),
                    "expected_paint_surface": paints or None,
                    "point_count": len(local_points),
                    "part": part_idx + 1 if len(chunks) > 1 else None,
                    "part_count": len(chunks) if len(chunks) > 1 else None,
                })

        if skipped > 0:
            logger.info(f"Skipped {skipped} road segments with < 2 points")
        if clipped > 0:
            logger.info(f"Clipped {clipped} road segments outside terrain bounds")
        if self.road_stubs_paint_only:
            logger.info(
                f"{self.road_stubs_paint_only} short service stub(s) painted, "
                f"not written as splines (#420)"
            )
        if self.road_points_sampled_at_junctions:
            logger.info(
                f"{self.road_points_sampled_at_junctions} height(s) read near "
                f"junctions before the road splines were simplified (#662)"
            )
        if self.road_points_at_fords:
            logger.info(
                f"{self.road_points_at_fords} point(s) added on paths through "
                f"{len(self.path_fords)} ford(s), so the path follows its ramps (#668)"
            )
        if self.road_points_graded:
            logger.info(
                f"{self.road_points_graded} point(s) added on long road segments "
                f"beside short ones, so no road curve backs up (#598)"
            )
        if chunked > 0:
            logger.info(
                f"Split {chunked} long road(s) into point-capped parts that "
                f"share their boundary vertex (#161)"
            )

        built = self.generator_children.get(ROAD_GENERATOR_CLASS, 0)
        if built:
            logger.info(
                f"{self.roads_flatter_off} of {built} road generator(s) written "
                f"with AdjustHeightMap 0: the heightmap carries their bed (#632)"
                + (f"; {self.roads_flatter_kept} keep their prefab's setting, "
                   "the heightmap has no bed under them"
                   if self.roads_flatter_kept else "")
            )
        logger.info(
            f"Generated {len(entities)} road splines for the roads layer, "
            f"{built} with a {ROAD_GENERATOR_CLASS} child, "
            f"{self.roads_built} written built"
        )
        header = (
            f"// Roads: {len(entities)} splines, {built} with a {ROAD_GENERATOR_CLASS},\n"
            f"// {self.roads_built} of them with the road built (a RoadEntity under the generator).\n"
        )
        if self.roads_built < built:
            logger.warning(
                f"{built - self.roads_built} road generator(s) written empty: "
                "their prefab's RoadEntity child ID is not known (#353)"
            )
            header += (
                f"// {built - self.roads_built} generator(s) load empty and build their road\n"
                "// only when Workbench rebuilds them: see SETUP_GUIDE.md, the roads phase.\n"
            )
        if built < len(entities):
            header += (
                f"// {len(entities) - built} spline(s) have no generator: their prefab has\n"
                "// no known resource GUID. Attach one by hand (Reference/roads_reference.csv).\n"
            )
        entities.extend(self._generate_culverts())
        entities.extend(self._generate_bridges())
        # header + "\n".join(entities) + "\n", without the copy.
        pieces = [header]
        for text in entities or [""]:
            pieces += (text, "\n")
        return pieces

    def _path_bridge_on_ground(self, road: dict) -> bool:
        """#668: True for a way tagged as a bridge that the heightmap gave a
        bed like any path's: a class that gets no deck (#601), on a map whose
        bed step shaped the fords (``elevation.road_bed.fords``; absent when
        that step failed or the package is older)."""
        if not road.get("is_bridge"):
            return False
        bed = (self.metadata.get("elevation") or {}).get("road_bed") or {}
        if not isinstance(bed.get("fords"), dict):
            return False
        return road.get("highway_type") in BRIDGE_NO_DECK_CLASSES

    def _heightmap_without_road_bed(self) -> bool:
        """#632: True when the heightmap was made without the road bed:
        "Flatten terrain along roads" switched off (#324), or the bed step
        failed (``elevation.road_bed`` written as None). The road generators
        then keep their prefab's AdjustHeightMap, since only Workbench's
        flatter levels the ground under those roads."""
        elev = self.metadata.get("elevation") or {}
        if elev.get("road_flatten", True) is False:
            return True
        return "road_bed" in elev and elev["road_bed"] is None

    def _generate_bridges(self) -> list[str]:
        """The concrete spans over each bridge way and the pillars under
        their joints (#375), as prefab instances for the roads layer. A
        failure costs the bridges only: logged and flagged."""
        self.bridge_place_stats = {}
        self.bridges_failed = False
        if not self.road_bridges:
            return []
        try:
            from config.bridges import BRIDGE_DECK_CLASS, BRIDGE_END_STEP_OK_M
            from services.road_bridges import place_bridges

            heights, reason = self._built_ground()
            if heights is None:
                raise ValueError(f"no terrain heights ({reason})")
            pieces, stats = place_bridges(self.road_bridges, heights)
            out = []
            for piece in pieces:
                name = self._namer.make_name(
                    "Bridge", properties={}, x_local=piece["x"], z_local=piece["z"],
                )
                what = {
                    "span": "bridge span",
                    "pillar": "pillar under a bridge joint",
                    "railing": "railing where two bridges meet",
                }[piece["role"]]
                out.append(
                    self._render_prefab_instance(
                        cls=piece.get("cls", BRIDGE_DECK_CLASS),
                        guid=piece["guid"], path=piece["path"],
                        coords=(piece["x"], piece["y"], piece["z"]),
                        inline_comment=f"{name} | {what}",
                        extra_lines=[
                            f" angles {piece['pitch']:.3f} {piece['yaw']:.3f} {piece['roll']:.3f}"
                        ],
                    ).rstrip("\n")
                )
        except Exception:  # noqa: BLE001 - the bridges must not cost the roads
            logger.warning("Placing the bridge decks failed", exc_info=True)
            self.bridges_failed = True
            return []
        self.bridge_place_stats = stats
        # Trees and poles keep off the decks, which are wider than the
        # road's own clear line and may stand off it (twins pushed apart).
        try:
            from shapely.geometry import LineString

            from config.bridges import BRIDGE_TREE_CLEAR_M

            for plan in self.road_bridges:
                if plan.height_a is not None:
                    self._keep_clear(LineString(plan.joints).buffer(
                        plan.half_width_m + BRIDGE_TREE_CLEAR_M, cap_style=2))
        except Exception:  # noqa: BLE001 - the decks stay all the same
            logger.warning("Could not keep the trees off the bridge decks", exc_info=True)
        logger.info(
            f"Bridges: {stats['spans']} span(s) on {stats['decks']} deck(s), "
            f"{stats['pillars']} pillar(s) under {stats['pillar_joints']} joint(s); "
            f"deck ends at most {stats['max_end_step_m']:.2f} m off the ground, "
            f"{stats['ends_off']} of {2 * stats['decks']} more than {BRIDGE_END_STEP_OK_M} m "
            f"({stats.get('ends_off_water', 0)} over water, "
            f"{stats.get('ends_off_no_road', 0)} with no road meeting them); "
            f"steepest road deck {stats.get('max_slope_deg', 0.0):.1f} deg "
            f"({stats.get('decks_too_steep', 0)} over the cap, "
            f"{stats.get('path_decks_over_cap', 0)} footbridge(s) left steeper); "
            f"{stats.get('junction_spans', 0)} span(s) where two decks meet laid "
            f"without their railing, {stats.get('railings', 0)} railing piece(s) "
            f"laid beside them ({stats.get('railings_left_out', 0)} left open); "
            f"{self.road_points_on_decks} road point(s) held under a deck; "
            f"{self.roads_on_decks_unflattened} road part(s) written with "
            f"AdjustHeightMap 0 ({self.roads_near_decks_unflattened} of them "
            f"beside a deck, not on it)"
        )
        return out

    def bridge_summary(self) -> dict:
        """What ``_generate_bridges`` wrote, for the metadata (#375)."""
        from services.road_bridges import bridge_summary

        summary = bridge_summary(
            self.road_bridges, self.road_bridge_plan_stats,
            self.road_bridge_seat_stats, self.bridge_place_stats,
        )
        summary["unseated"] = self.road_bridge_unseated
        summary["failed"] = self.bridges_failed
        summary["road_points_on_decks"] = self.road_points_on_decks
        summary["roads_unflattened"] = self.roads_on_decks_unflattened
        summary["roads_unflattened_beside"] = self.roads_near_decks_unflattened
        return summary

    def _generate_culverts(self) -> list[str]:
        """A concrete pipe under each end of every ditch entrance (#334), as
        prefab instances for the roads layer. A failure here costs the pipes
        only: it is logged and flagged, and the roads stay."""
        self.culvert_count = 0
        self.culvert_counts = {}
        self.culverts_failed = False
        if not self.ditch_entrances and not self.stream_crossings and not self.field_ditch_crossings:
            return []
        try:
            from services.culverts import place_culverts, place_stream_culverts

            heights, reason = self._built_ground()
            if heights is None:
                raise ValueError(f"no terrain heights ({reason})")
            pipes, counts = place_culverts(self.ditch_entrances, heights)
            # #336: and a run of them under the road at each stream crossing.
            stream_pipes, stream_counts = place_stream_culverts(
                self.stream_crossings, heights,
            )
            counts.update(stream_counts)
            # #488: and under the roads a ditch between fields passes under.
            field_pipes, field_counts = place_stream_culverts(
                self.field_ditch_crossings, heights,
            )
            counts["field_ditch_crossings"] = field_counts["crossings"]
            counts["field_ditch_pipes"] = field_counts["stream_pipes"]
            # #627 (owner, D4): where a stream runs in a road's ditch line,
            # the way over it has the stream's own pipe; no second pair.
            if pipes and (stream_pipes or field_pipes):
                from scipy.spatial import cKDTree

                water = cKDTree([(p["x"], p["z"]) for p in stream_pipes + field_pipes])
                near = water.query_ball_point([(p["x"], p["z"]) for p in pipes], CULVERT_STREAM_CLEAR_M)
                kept = [p for p, hits in zip(pipes, near) if not hits]
                counts["beside_stream_pipes"] = len(pipes) - len(kept)
                pipes = kept
            if self.road_bridges:
                # #375: no pipe under a bridge deck (a ditch beside an
                # approach under the deck's overhang, a chain running in).
                from services.road_bridges import under_a_deck

                pipes = [p for p in pipes if not under_a_deck(self.road_bridges, p["x"], p["z"])]
                kept = [p for p in stream_pipes if not under_a_deck(self.road_bridges, p["x"], p["z"])]
                counts["stream_pipes"] -= len(stream_pipes) - len(kept)
                stream_pipes = kept
                kept = [p for p in field_pipes if not under_a_deck(self.road_bridges, p["x"], p["z"])]
                counts["field_ditch_pipes"] -= len(field_pipes) - len(kept)
                field_pipes = kept
            # #480: no shrub line at a pipe's end.
            self._culvert_xz = [(p["x"], p["z"]) for p in pipes + stream_pipes + field_pipes]
            out = []
            for pipe, what in [
                (p, "a way across a road ditch" if p.get("kind") == "way" else "a ditch entrance")
                for p in pipes
            ] + [
                (p, "a road over a stream") for p in stream_pipes
            ] + [(p, "a road over a field ditch") for p in field_pipes]:
                name = self._namer.make_name(
                    "Culvert", properties={}, x_local=pipe["x"], z_local=pipe["z"],
                )
                # #634: the 2 m pipe under a real road over a stream.
                large = pipe.get("size") == "large"
                out.append(
                    self._render_prefab_instance(
                        cls=ROAD_CULVERT_LARGE_PREFAB_CLASS if large else ROAD_CULVERT_PREFAB_CLASS,
                        guid=ROAD_CULVERT_LARGE_PREFAB_GUID if large else ROAD_CULVERT_PREFAB_GUID,
                        path=ROAD_CULVERT_LARGE_PREFAB if large else ROAD_CULVERT_PREFAB,
                        coords=(pipe["x"], pipe["y"], pipe["z"]),
                        inline_comment=f"{name} | pipe under {what}",
                        extra_lines=[f" angles 0 {pipe['yaw']:.2f} 0"],
                    ).rstrip("\n")
                )
        except Exception:  # noqa: BLE001 - the pipes must not cost the roads
            logger.warning("Placing culverts under the ditch entrances failed", exc_info=True)
            self.culverts_failed = True
            return []
        self.culvert_count = len(out)
        self.culvert_counts = counts
        logger.info(
            f"Culverts: {len(out)} pipe(s) under {counts['with_pipes']} of "
            f"{counts['entrances']} fill(s) across a road ditch "
            f"({counts.get('way_crossings', 0)} where a way crosses it); "
            f"{counts['no_ditch']} had no ditch below the road, "
            f"{counts.get('no_bank', 0)} no ditch bank, {counts.get('no_fill', 0)} no fill, "
            f"{counts.get('exposed', 0)} too little cover, {counts.get('in_bed', 0)} a way's "
            f"bed where a pipe would lie, {counts['off_terrain']} were off the terrain; "
            f"{counts['stream_pipes']} pipe(s) under {counts['crossings']} road(s) "
            f"over a stream ({counts.get('large_pipes', 0)} large under "
            f"{counts.get('large_chains', 0) + counts.get('large_joined', 0)} road(s), {counts.get('large_no_room', 0)} "
            f"road(s) with no room for the large one); {counts['field_ditch_pipes']} under "
            f"{counts['field_ditch_crossings']} road(s) over a field ditch"
        )
        return out

    def road_generator_summary(self) -> dict:
        """What the roads layer wrote (#314), for the metadata the guide is
        written from: splines, how many carry their generator, and how many
        of those carry the road built (#353)."""
        return {
            "splines": len(self.road_splines),
            "generators": sum(
                1 for s in self.road_splines if s.get("generator_in_layer")
            ),
            "roads_built": sum(
                1 for s in self.road_splines
                if s.get("generator_in_layer") and s.get("road_in_layer")
            ),
        }

    def culvert_summary(self) -> dict:
        """What ``_generate_culverts`` wrote, for the metadata (#334)."""
        return {
            "pipes": self.culvert_count,
            "failed": self.culverts_failed,
            **self.culvert_counts,
        }

    def _generate_vegetation_layer(self) -> str:
        """The vegetation layer as one text (:meth:`_vegetation_layer_pieces`)."""
        return "".join(self._vegetation_layer_pieces())

    def _vegetation_layer_pieces(self) -> list[str]:
        """
        Emit one closed SplineShapeEntity per forest polygon, with the
        forest generator for its type as a child.

        The generator comes from ``config.forests.KNOWN_FOREST_PREFABS``
        (coniferous / deciduous / mixed / scrub / heath) and is written in the
        form Workbench saves, with the file's own resource GUID. A type
        without a generator stays an outline.

        A generator written here loads EMPTY (measured, #308): the trees
        appear only when Workbench rebuilds it. The layer header and the
        guide say so; nothing here may claim the map has trees.
        """
        def _forest_child(feature: dict) -> Optional[str]:
            props = feature.get("properties", {}) or {}
            ft = forest_type_from_osm(props)
            path = validate_forest_prefab(ft)
            return path  # None → spline-only fallback

        # v1.4.0 — naming_kind="Forest" tells the namer to produce
        # `Forest_Pine_NE_001` / `Forest_Deciduous_SW_004` style names
        # instead of the legacy `ForestArea_<idx>` sequence. The OSM
        # `forest_type` property is added to feature properties below.
        for feature in (self.forest_features or {}).get("features", []) or []:
            props = feature.setdefault("properties", {})
            if "forest_type" not in props:
                props["forest_type"] = forest_type_from_osm(props)

        # v1.4.4 — collapse duplicate / overlapping forests via shapely
        # unary_union BEFORE projection (issues #93, #88). Way+relation
        # versions of the same wood merge; adjacent touching forests
        # become one continuous spline.
        # Only forests of one type merge (#398): scrub touching a conifer
        # wood stays scrub instead of being planted as conifer forest.
        cleaned_forests = self._normalized_polygon_collection(
            self.forest_features, "forest", group_by="forest_type"
        )

        body = self._polygon_features_to_splines(
            cleaned_forests,
            entity_prefix="ForestArea",
            empty_message="// No forest polygons found in this area.\n",
            child_prefab_fn=_forest_child,
            naming_kind="Forest",
        )
        pieces = self._plant_forests(body)
        header = self._vegetation_header()
        # #740: the same layer without its trees, for the importer's swap
        # once it has built them into Worlds/<map>.wst.
        self.vegetation_without_trees = (
            header + self._WITHOUT_TREES_NOTE + self._treeless_body
            if self._treeless_body is not None else None
        )
        self._treeless_body = None
        return [header, *pieces]

    _WITHOUT_TREES_NOTE = (
        "// THIS COPY HOLDS NO TREES (#740). The Map Importer builds the trees\n"
        "// into Worlds/<map>.wst and then puts this file in place of\n"
        "// vegetation.layer, so they are not loaded twice.\n"
    )

    _TREE_TOKEN = re.compile(r"^ *(@@TREES:\d+@@)\n", re.M)

    def _vegetation_header(self) -> str:
        """The layer's header comment. It says whether the trees are in
        the file, from the count that was written: never a promise."""
        head = (
            "// Vegetation layer: one closed spline per forest polygon, with the\n"
            "// forest generator for its type as a child (config/forests.py).\n"
        )
        if self.tree_count:
            planted = sum(1 for f in self.forest_splines if f.get("tree_count"))
            head += (
                f"// {self.tree_count} trees and bushes are planted in {planted} forest(s),\n"
                "// written under each generator the way Workbench saves a built\n"
                "// forest, clear of the roads, buildings and water of this map.\n"
            )
            lines = sum(int(r["tree_count"]) for r in self.tree_lines)
            fruit = sum(int(r["tree_count"]) for r in self.orchards)
            if lines or self.single_tree_count or fruit:
                head += (
                    f"// Of these, {lines} stand in {len(self.tree_lines)} tree row(s)\n"
                    f"// and hedge(s), {self.single_tree_count} are mapped single trees\n"
                    f"// and {fruit} stand in {len(self.orchards)} orchard(s).\n"
                )
            if self.edge_shrub_count:
                head += (
                    f"// {self.edge_shrub_count} shrubs stand in front of {self.edge_forests} forest(s),\n"
                    f"// along {self.edge_length_m / 1000:.1f} km of edge that faces open ground.\n"
                )
            if self.tree_density_factor < 1.0:
                head += (
                    f"// Thinned to {self.tree_density_factor:.0%} of the usual density to stay\n"
                    f"// under {TREE_MAX_OBJECTS} objects.\n"
                )
        else:
            head += (
                "// THE TREES ARE NOT IN THIS FILE. A generator loads empty and plants\n"
                "// its forest when Workbench rebuilds it: see SETUP_GUIDE.md, Phase 7.\n"
            )
        return head + (
            "// Source data: Reference/osm_forests.geojson and features.json.\n"
        )

    def _terrain_heights(self):
        """The ground as Enfusion will build it from the heightmap, or None
        (with the reason recorded for the trees) when it cannot be known."""
        heights, reason = self._built_ground()
        if heights is None:
            self.trees_not_planted_reason = reason
        return heights

    def _built_ground(self):
        """``(TerrainHeights, None)``: the ground as Enfusion will build it
        from the heightmap; ``(None, reason)`` when it cannot be known.

        Worked out once per elevation raster: some twenty layers ask for it,
        and each answer encodes the whole raster again (a 32 km map: 268 M
        cells, several whole-map temporaries, every time).
        """
        grid = self.elevation_array
        key = (id(grid), None if grid is None else tuple(grid.shape),
               self.vertex_count_x, self.vertex_count_z, self.cell_size)
        cached = self.__dict__.get("_built_ground_cache")
        if cached is not None and cached[0] == key:
            return cached[1]
        answer = self._encode_built_ground()
        self._built_ground_cache = (key, answer)
        return answer

    def _encode_built_ground(self):
        from services.forest_planter import TerrainHeights

        grid = self.elevation_array
        if grid is None:
            return None, "no_elevation"
        expected = (self.vertex_count_z, self.vertex_count_x)
        if tuple(grid.shape) != expected:
            # Tree heights are only right on the grid the terrain is
            # built from. A raster of another shape is a different ground.
            logger.warning(
                f"Elevation raster is {grid.shape[1]}x{grid.shape[0]}, the "
                f"terrain is {expected[1]}x{expected[0]} vertices"
            )
            return None, "elevation_shape"
        finite = np.isfinite(np.asarray(grid, dtype=np.float64))
        if not finite.any():
            return None, "elevation_empty"
        # The heightmap file holds 16-bit steps between the lowest and the
        # highest cell. Stand the trees on the heights the file holds: the
        # function that encodes it, then the .asc writer's own arithmetic
        # (heightmap_generator.save_heightmap_asc). Recomputing the steps
        # here in float64 landed one step off on some cells.
        from services.heightmap_generator import generate_heightmap_from_array

        encoded, info = generate_heightmap_from_array(
            grid, nodata=None if finite.all() else -9999.0,
        )
        ground = (
            encoded.astype(np.float32) * info["height_scale"] + info["height_offset"]
        ).astype(np.float64)
        return TerrainHeights(np.where(finite, ground, np.nan), self.cell_size), None

    def _plant_forests(self, body: str) -> list[str]:
        """The body with each forest's token line replaced by its trees, in
        pieces: a map may hold 4 million trees, and the text joined is one
        more copy of them all (#851).

        Runs after roads, water and buildings are written, so the ground
        the trees keep off is what those layers hold. Any failure leaves
        the generators empty and says why: a map without trees is still a
        map.
        """
        pending = self._pending_forests
        if (not pending and not self._tree_extras_wanted() and not self._gardens_wanted()
                and not self._yards_wanted() and not self._shrub_lines_wanted()):
            self._treeless_body = self._TREE_TOKEN.sub("", body)
            return [body]
        planted: dict[str, str] = {}
        try:
            planted = self._plant_pending(pending)
        except Exception as exc:  # noqa: BLE001 - never lose the layer
            logger.warning(f"Forests were not planted: {exc}", exc_info=True)
            self.trees_not_planted_reason = "planting_failed"
            self.tree_count = 0
            self.tree_density_factor = 1.0
            self._reset_forest_decor()
            self._reset_forest_stands()
            self.power_corridor_stats = {}
            for forest in pending:
                if forest.get("record") is not None:
                    forest["record"]["tree_count"] = 0
            planted = {}

        from services.tree_storage import strip_trees

        parts = self._TREE_TOKEN.split(body)
        out: list[str] = []
        bare: list[str] = []
        for i, part in enumerate(parts):
            if i % 2 == 0:
                out.append(part)
                bare.append(part)
                continue
            text = planted.get(part)
            if text:
                out += (text, "\n")
        if self._extras_text:
            out.append(self._extras_text)
            # The forests' blocks are left out above by token; the rows,
            # single trees, gardens and the rest are stripped from their
            # text (#740).
            bare.append(strip_trees(self._extras_text))
        self._treeless_body = "".join(bare)
        return out

    def _forest_failed(self, forest: dict, step: str) -> None:
        """Log a forest whose planting raised and count it once (#394): it
        stays an empty generator, the others are planted."""
        token = forest.get("token")
        logger.warning(
            f"Forest {forest.get('name') or token} was skipped ({step} failed)",
            exc_info=True,
        )
        if token not in self._failed_tokens:
            self._failed_tokens.add(token)
            self.forests_failed += 1
        if forest.get("record") is not None:
            forest["record"]["tree_count"] = 0

    def _plant_pending(self, pending: list[dict]) -> dict[str, str]:
        from shapely import STRtree
        from shapely.geometry import Polygon, box

        from services.forest_planter import (
            forest_seed, plant_forest, plantable_area, render_trees,
        )

        heights = self._terrain_heights()
        if heights is None:
            logger.warning(
                f"Forests were not planted: {self.trees_not_planted_reason}"
            )
            return {}
        self._keep_clear_mapped_water()
        self._keep_clear_railways()
        self._keep_clear_aprons()
        water_beds = self._water_beds()

        inset = TREE_TERRAIN_INSET_M
        terrain = box(
            inset, inset, self.terrain_width - inset, self.terrain_depth - inset,
        )
        clear = self._clear_ground
        index = STRtree(clear) if clear else None

        # #316: rows, hedges and single trees are planted first and are
        # never thinned (a hedge at half density is a broken hedge); the
        # forests share what is left of the budget.
        self._extras_text, extra_count = self._plant_outside_forests(
            heights, terrain, clear, index, water_beds,
        )
        # #392: the shrub band in front of each forest's open-facing edge.
        # Planted with the extras (never thinned); the forests share what
        # is left of the budget.
        edges = self._plant_forest_edges(
            pending, heights, terrain, clear, index, water_beds,
        )
        extra_count += len(edges)
        # #480: shrub lines along roads, ponds and railways and at the foot
        # of poles, planted with the extras (never thinned).
        shrub_lines = self._plant_shrub_lines(pending, heights, terrain, clear, water_beds)
        extra_count += len(shrub_lines)
        # #636: what grows in a power line's corridor where it crosses a
        # forest, planted with the extras (never thinned).
        corridors = self._plant_power_corridors(pending, heights, terrain, clear, water_beds)
        extra_count += len(corridors)
        # #466: gardens round houses, planted with the extras (never
        # thinned) and written after the forests, off their trees.
        gardens = self._plant_gardens(heights, terrain, clear, index, water_beds)
        garden_planned = sum(len(p) for _, p, _ in gardens["plants"]) + gardens["hedge_count"]
        extra_count += garden_planned
        # #479: round farm buildings and works, the same way as the gardens.
        yards = self._plant_yards(heights, clear, index, water_beds)
        yard_planned = sum(len(p) for _, p, _ in yards)
        extra_count += yard_planned

        wanted = 0.0
        for forest in pending:
            forest["area"] = None
            try:
                polygon = Polygon(forest["ring"], [h for h in forest["holes"] if len(h) >= 4])
                if not polygon.is_valid:
                    polygon = polygon.buffer(0)
                polygon = polygon.intersection(terrain)
                near = (
                    [clear[i] for i in index.query(polygon)]
                    if index is not None and not polygon.is_empty else []
                )
                forest["area"] = plantable_area(polygon, near)
                forest["stands"] = self._stands_for(forest)
                wanted += self._forest_objects_per_ha(forest) * forest["area"].area / 1e4
            except Exception:  # noqa: BLE001 - one bad forest must not cost the map
                forest["area"] = None
                self._forest_failed(forest, "area")

        room = max(TREE_MAX_OBJECTS - extra_count, 0)
        self.tree_density_factor = (
            min(1.0, room / wanted) if wanted > 0 else 1.0
        )

        self._prepare_forest_decor(pending)
        # token -> that forest's block as one string. A list of lines per
        # tree costs several times the layer's size on a large map.
        planted: dict[str, str] = {}
        total = 0
        stands: list[np.ndarray] = []
        for forest in pending:
            if forest.get("area") is None:
                continue
            try:
                trees = plant_forest(
                    forest["area"], forest["recipe"], heights,
                    forest_seed(forest.get("name") or forest["token"], self.map_name),
                    self.tree_density_factor,
                    keep_off=water_beds,
                    stands=forest.get("stands"),
                )
                trees = self._keep_trees_off_stones(trees)
                trees = self._keep_tall_trees_off_walls(trees, forest["recipe"].species)
                trees, recipe = self._decorate(forest, trees, heights, water_beds,
                                               self.tree_density_factor)
                if not len(trees):
                    continue
                text = "\n".join(render_trees(
                    trees, recipe, forest["origin"], TREE_ENTITY_CLASS,
                    indent="   ",
                ))
            except Exception:  # noqa: BLE001 - one bad forest must not cost the map
                self._forest_failed(forest, "trees")
                continue
            stands.append(np.column_stack([trees.x, trees.z]))
            planted[forest["token"]] = text
            total += len(trees)
            if forest.get("record") is not None:
                forest["record"]["tree_count"] = len(trees)
        if pending and self.forests_failed >= len(pending):
            # Not one forest planted: the whole step failed, as before.
            raise RuntimeError(f"all {len(pending)} forest(s) failed to plant")
        # #480 before #392's: no line grows in a forest's edge band.
        shrub_line_count = self._write_shrub_lines(shrub_lines, stands)
        corridor_count = self._write_power_corridors(corridors, stands)
        edge_count = self._write_forest_edges(edges, stands)
        garden_count = self._write_gardens(gardens, stands)
        yard_count = self._write_yard_planting(yards, stands)
        self.tree_count = (total + extra_count - len(edges) + edge_count
                           - len(shrub_lines) + shrub_line_count
                           - len(corridors) + corridor_count
                           - garden_planned + garden_count - yard_planned + yard_count)
        logger.info(
            f"Planted {total} trees and bushes in {len(planted)} of "
            f"{len(pending)} forest(s) (density x{self.tree_density_factor:.2f}, "
            f"{len(clear)} clear-ground shape(s), {self.trees_kept_off_walls} "
            f"tall tree(s) kept off walls)"
        )
        return planted

    def _edge_closed_land(self, skip: tuple = ()) -> list:
        """Land use the forest-edge band does not grow into (#392), as
        polygons in terrain metres; types in ``skip`` left out."""
        from shapely.geometry import shape

        out = []
        if not self.transformer:
            return out
        for feature in (self.land_use_features or {}).get("features", []) or []:
            kind = (feature.get("properties") or {}).get("type")
            if kind not in EDGE_BAND_NO_LAND_USE or kind in skip:
                continue
            if (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
                continue
            try:
                local = self._local_polygon(shape(feature["geometry"]))
            except Exception:  # noqa: BLE001 - one bad outline must not cost the band
                logger.warning("Could not read a land use outline for the forest edges",
                               exc_info=True)
                continue
            if local is not None and not local.is_empty:
                out.append(local)
        return out

    def _crop_fields_local(self) -> list:
        """The crop fields as the masks paint them (#430), as polygons in
        terrain metres: a crop parcel, a crop block where no parcel is, and
        the mapped farmland where neither is (``field_surfaces``' order)."""
        import shapely
        from shapely.geometry import shape

        from config.jordbruksverket import FIELD_CLASSES, FIELD_LEVELS, field_type
        from config.surfaces import land_cover_types_for

        if not self.transformer:
            return []

        def polygons(collection, types) -> list:
            out = []
            for feature in (collection or {}).get("features", []) or []:
                if (feature.get("properties") or {}).get("type") not in types:
                    continue
                if (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
                    continue
                try:
                    local = self._local_polygon(shape(feature["geometry"]))
                except Exception:  # noqa: BLE001 - one bad outline must not cost the rest
                    logger.warning("Could not read a field outline for the forest edges",
                                   exc_info=True)
                    continue
                if local is not None and not local.is_empty:
                    out.append(local)
            return out

        crop_types = ("crop", "row_crop")
        crops, claimed = [], None
        for level in FIELD_LEVELS:
            mine = polygons(self.field_features, {field_type(level, c) for c in crop_types})
            if claimed is not None:
                mine = [p.difference(claimed) for p in mine]
            crops += mine
            every = polygons(self.field_features, {field_type(level, c) for c in FIELD_CLASSES})
            if every:
                every = shapely.union_all(every)
                claimed = every if claimed is None else claimed.union(every)
        farmland = polygons(self.land_use_features, set(land_cover_types_for("crop")))
        if claimed is not None:
            farmland = [p.difference(claimed) for p in farmland]
        return [p for p in crops + farmland if not p.is_empty]

    @staticmethod
    def _crop_beyond_margin(forest, crops, crop_index, around, zone=None) -> list:
        """The crop near ``forest`` that lies past its field margin (#430).
        With ``zone``, each field is first cut to it (#755)."""
        from config.surfaces import FIELD_MARGIN_FOREST_M

        if crop_index is None:
            return []
        near = [crops[j] for j in crop_index.query(around)]
        if zone is not None:
            near = _clip_to_zone(near, zone)
        if not near:
            return []
        strip = forest.buffer(FIELD_MARGIN_FOREST_M)
        return [g for g in (p.difference(strip) for p in near) if not g.is_empty]

    def _plant_forest_edges(self, pending, heights, terrain, clear, index, water_beds):
        """Plant the shrub band in front of every planted forest where it
        meets open ground (#392). Returns the shrubs of all forests as one
        ``PlantedForest``; they are written by ``_write_forest_edges``."""
        import shapely
        from shapely import STRtree
        from shapely.geometry import Polygon, box

        from services.forest_planter import _EMPTY, forest_seed, plant_edge_band

        self.edge_shrub_count = 0
        self.edge_length_m = 0.0
        self.edge_forests = 0
        if not pending or not EDGE_SHRUB_SPECIES or EDGE_SHRUBS_PER_100M <= 0:
            return _EMPTY
        polys = []
        for forest in pending:
            polygon = Polygon(forest["ring"], [h for h in forest["holes"] if len(h) >= 4])
            if not polygon.is_valid:
                polygon = shapely.make_valid(polygon)
            polys.append(polygon)
        banded = [i for i, f in enumerate(pending) if f.get("generator") in EDGE_FOREST_GENERATORS]
        if not banded:
            return _EMPTY
        # Every forest, scrub and heath outline closes the ground to the
        # band, and so does built-up and planted land.
        closed = polys + self._edge_closed_land()
        closed_index = STRtree(closed)
        # #430: a crop field is open ground, but only its grass strip along
        # the forest is: past FIELD_MARGIN_FOREST_M the band stops.
        crops = self._crop_fields_local()
        crop_index = STRtree(crops) if crops else None
        rival_index = STRtree([polys[i] for i in banded])
        reach = EDGE_BAND_WIDTH_M + 1.0

        def union(shapes):
            return shapely.union_all(shapes) if shapes else None

        bands = []
        for n, i in enumerate(banded):
            forest = polys[i]
            if forest.is_empty:
                continue
            minx, minz, maxx, maxz = forest.bounds
            around = box(minx - reach, minz - reach, maxx + reach, maxz + reach)
            try:
                # #755: the band lies within EDGE_BAND_WIDTH_M of the forest,
                # so only that corridor of each shape can cut it. A big
                # forest's box holds most of the map, and the union of every
                # whole shape in it cost hours on a 32 km map. A rival counts
                # where it is nearer a shrub than the forest is, so within
                # twice the width.
                near = forest.buffer(reach)
                far = forest.buffer(2.0 * EDGE_BAND_WIDTH_M + 1.0)
                band = plant_edge_band(
                    forest, EDGE_SHRUB_SPECIES, heights,
                    forest_seed(pending[i].get("name") or pending[i]["token"],
                                f"{self.map_name}|edge"),
                    width_m=EDGE_BAND_WIDTH_M,
                    per_100m=EDGE_SHRUBS_PER_100M,
                    grain_m=EDGE_PATCH_M,
                    gap_share=EDGE_GAP_SHARE,
                    closed=union(
                        _clip_to_zone([closed[j] for j in closed_index.query(around) if j != i], near)
                        + self._crop_beyond_margin(forest, crops, crop_index, around, near)
                    ),
                    blocked=union(
                        _clip_to_zone([clear[j] for j in index.query(around)], near)
                        if index is not None else []
                    ),
                    rivals=union(_clip_to_zone(
                        [polys[banded[j]] for j in rival_index.query(around) if j != n], far
                    )),
                    terrain=terrain,
                    keep_off=water_beds,
                )
            except Exception:  # noqa: BLE001 - one bad forest must not cost the map
                # Only its shrub band is lost; the forest itself is planted.
                logger.warning(
                    f"The edge band of forest {pending[i].get('name') or pending[i]['token']} "
                    "was skipped", exc_info=True,
                )
                continue
            self.edge_length_m += band.edge_m
            if len(band.shrubs):
                bands.append(band.shrubs)
                self.edge_forests += 1
        return _concat_planted(bands)

    def _gardens_wanted(self) -> bool:
        """Whether a house on this map gets a garden to plant (#466)."""
        plan = self._garden_plan_for_map()
        return bool(self.plant_trees and plan is not None and plan.plots)

    def _garden_plan_for_map(self):
        """The plots, fences and hedges of the map's house gardens (#466),
        made once (the barriers layer asks first, the trees after), or None.
        The hedges are kept clear so no stone or forest tree stands in them."""
        if self._garden_planned:
            return self._garden_plan
        self._garden_planned = True
        buildings = (self.building_data or {}).get("buildings") or []
        if not self.plant_gardens or not buildings or self.transformer is None:
            return None
        try:
            import shapely
            from shapely.geometry import LineString, Polygon

            from config.barriers import BARRIER_TREE_CLEARANCE_M
            from config.gardens import GARDEN_EDGES_ENABLED
            from services.barriers import _local_line
            from services.building_pads import place_building
            from services.building_yards import building_box_ring, yard_of
            from services.gardens import GardenPlan, garden_plots, plot_edges

            roads = self._barrier_roads()
            cut_parts = [line.buffer(half + 1.0) for line, half in roads]
            cut_parts += self._barrier_keep_out()
            yards = []
            for building in buildings:
                prefab = building.get("enfusion_prefab")
                if not prefab:
                    continue
                placed = place_building(building, self.transformer)
                if placed is None:
                    continue
                box = Polygon(building_box_ring(placed, prefab))
                cut_parts.append(box.buffer(1.5))
                yard = yard_of(building)
                if yard is not None and yard[0] != "lawn":
                    yards.append(box.buffer(yard[1]))
            # #567: an outline the landmarks claimed (a tank, a silo) is
            # still no garden's: the fences keep off it as off a building.
            for feature in (self.landmark_features or {}).get("features", []) or []:
                ring = (feature.get("properties") or {}).get("claimed_outline")
                if ring and len(ring) >= 4:
                    local = _local_line(ring, self.transformer)
                    if len(local) >= 4:
                        cut_parts.append(Polygon(local).buffer(1.5))
            if self.prepared_ground is not None:
                cut_parts += list(self.prepared_ground.aprons.values())
            self._garden_yards = shapely.union_all(yards) if yards else None
            # #755: each plot takes only the yards near it. Joining the whole
            # map's yards again for every plot cost minutes on a big map.
            self._garden_yard_parts = (
                [g for g in getattr(self._garden_yards, "geoms", [self._garden_yards]) if not g.is_empty]
                if self._garden_yards is not None else []
            )
            self._garden_yard_tree = (
                shapely.STRtree(self._garden_yard_parts) if self._garden_yard_parts else None
            )
            existing = []
            for collection in (self.barrier_features, self.tree_features):
                for feature in (collection or {}).get("features", []) or []:
                    g = feature.get("geometry") or {}
                    if g.get("type") != "LineString":
                        continue
                    pts = _local_line(g.get("coordinates") or [], self.transformer)
                    if len(pts) >= 2:
                        existing.append(LineString(pts))
            plots = garden_plots(buildings, self.transformer, roads)
            edges = []
            if GARDEN_EDGES_ENABLED and plots:
                # #739: the pieces, not their union: each outline is cut by
                # the pieces it meets (services.gardens._parts_near).
                edges = plot_edges(plots, cut_parts + yards or None, existing or None)
            plan = GardenPlan(plots, edges)
            for hedge in plan.hedges:
                ground = hedge.line.buffer(BARRIER_TREE_CLEARANCE_M)
                self._garden_hedge_ids.add(id(ground))
                self._keep_clear(ground)
            self._garden_plan = plan
            del cut_parts, yards
            give_back()
            logger.info(
                f"Gardens (#466): {len(plots)} plot(s), {len(plan.fences)} fence and "
                f"{len(plan.hedges)} hedge stretch(es)"
            )
        except Exception:  # noqa: BLE001 - gardens must never cost the map
            logger.warning("Planning the gardens failed", exc_info=True)
            self._garden_plan = None
        return self._garden_plan

    def _industrial_fences_for_map(self):
        """The industrial sites and the fence or wall round some of them
        (#562, ``services.industrial_fences``), made once, or None. Laid by
        the barriers layer with the OSM barriers and the garden fences."""
        if self._industrial_planned:
            return self._industrial_plan
        self._industrial_planned = True
        buildings = (self.building_data or {}).get("buildings") or []
        if not self.industrial_fences or not buildings or self.transformer is None:
            return None
        try:
            import shapely
            from shapely.geometry import LineString, Polygon

            from config.industrial_fences import (
                INDUSTRIAL_FENCE_BUILDING_CLEARANCE_M,
                INDUSTRIAL_FENCES_ENABLED,
            )
            from services.barriers import _local_line
            from services.building_pads import place_building
            from services.building_yards import building_box_ring
            from services.industrial_fences import SitePlan, industrial_sites, site_fences

            if not INDUSTRIAL_FENCES_ENABLED:
                return None
            sites = industrial_sites(buildings, self.transformer)
            if not any(site.family for site in sites):
                self._industrial_plan = SitePlan(sites, [])
                return self._industrial_plan
            cut_parts = list(self._barrier_keep_out())
            for building in buildings:
                prefab = building.get("enfusion_prefab")
                placed = place_building(building, self.transformer) if prefab else None
                if placed is not None:
                    cut_parts.append(Polygon(building_box_ring(placed, prefab)).buffer(
                        INDUSTRIAL_FENCE_BUILDING_CLEARANCE_M))
            mapped, existing = [], []
            for collection in (self.barrier_features, self.tree_features):
                for feature in (collection or {}).get("features", []) or []:
                    g = feature.get("geometry") or {}
                    if g.get("type") != "LineString":
                        continue
                    pts = _local_line(g.get("coordinates") or [], self.transformer)
                    if len(pts) < 2:
                        continue
                    existing.append(LineString(pts))
                    if collection is self.barrier_features and (
                            feature.get("properties") or {}).get("type") in ("fence", "wall"):
                        mapped.append(existing[-1])
            gardens = self._garden_plan_for_map()
            plots = [p.whole_edge for p in (gardens.plots if gardens is not None else [])
                     if p.whole_edge is not None]
            fences = site_fences(
                sites, self._barrier_roads(),
                cut=shapely.union_all(cut_parts) if cut_parts else None,
                mapped=shapely.union_all(mapped) if mapped else None,
                existing=shapely.union_all(existing) if existing else None,
                plots=shapely.union_all(plots) if plots else None,
            )
            self._industrial_plan = SitePlan(sites, fences)
            counts = self._industrial_plan.counts()
            logger.info(
                f"Industrial sites (#562): {counts['sites']} site(s), {counts['fenced']} with a "
                f"fence or wall, {counts['already_fenced']} left to a mapped one"
            )
        except Exception:  # noqa: BLE001 - the fences must never cost the map
            logger.warning("Planning the industrial fences failed", exc_info=True)
            self._industrial_plan = None
        return self._industrial_plan

    def _plant_gardens(self, heights, terrain, clear, index, water_beds) -> dict:
        """Plant every house garden (#466): the hedges along the plot edges
        and what grows in each plot. Written by ``_write_gardens``.

        A hedge is clipped to ``terrain`` like a tree row: a plot that reaches
        past the terrain's edge has no ground there, and its points would be
        written with a NaN height (#745)."""
        out = {"plants": [], "hedge_blocks": [], "hedge_count": 0}
        plan = self._garden_plan_for_map() if self.plant_trees else None
        if plan is None or not plan.plots:
            return out
        try:
            import shapely

            from services.forest_planter import forest_seed, plant_line, render_trees
            from services.gardens import plant_garden, stand_planting

            def near(geometry, skip=frozenset()):
                hits = [clear[i] for i in index.query(geometry)] if index is not None else []
                hits = [g for g in hits if id(g) not in skip]
                # #755: only what lies within 1 m of ``geometry`` can matter.
                hits = _clip_to_zone(hits, geometry.buffer(1.0))
                return shapely.union_all(hits) if hits else None

            yard_parts = getattr(self, "_garden_yard_parts", None) or []
            yard_tree = getattr(self, "_garden_yard_tree", None)

            def yards_near(geometry):
                if yard_tree is None:
                    return None
                hits = [yard_parts[i] for i in yard_tree.query(geometry)]
                return shapely.union_all(hits) if hits else None

            path = TREE_LINE_PREFABS.get("hedge")
            recipe = TREE_LINE_RECIPES.get(path or "")
            guid = TREE_LINE_PREFAB_GUIDS.get(path or "")
            for n, hedge in enumerate(plan.hedges if recipe and guid else []):
                clipped = hedge.line.intersection(terrain) if terrain is not None else hedge.line
                parts = [
                    g for g in getattr(clipped, "geoms", [clipped])
                    if not g.is_empty and g.geom_type == "LineString" and g.length >= 1.0
                ]
                for k, line in enumerate(parts):
                    start = line.coords[0]
                    name = self._namer.make_name(
                        "GardenHedge", properties={}, x_local=start[0], z_local=start[1],
                    ) if self._namer is not None else f"GardenHedge_{n}"
                    # The first part keeps the seed it always had.
                    seed_key = f"garden hedge {hedge.key} {n}" + (f" {k}" if k else "")
                    row = plant_line(
                        line, recipe, heights, forest_seed(seed_key, self.map_name),
                        blocked=near(line.buffer(recipe.offset_m + 1.0), self._garden_hedge_ids),
                        keep_off=water_beds,
                    )
                    if len(row):
                        out["hedge_blocks"].append(self._tree_line_block(
                            name, line, heights, path, guid, row, recipe, render_trees,
                        ))
                        out["hedge_count"] += len(row)
            # The lawns are clear ground for the forests (#428), not for the
            # garden in them. Every other building (a shed, a barn) keeps its
            # own clear ring round its walls; the house's own walls are kept
            # in the plot.
            skip = self._lawn_ground_ids | self._garden_hedge_ids
            for plot in plan.plots:
                if plot.lawn is None or plot.lawn.is_empty:
                    continue
                parts = [g for g in [near(plot.lawn, skip), yards_near(plot.lawn)] if g is not None]
                blocked = shapely.union_all(parts) if parts else None
                seed = forest_seed(f"garden {plot.key}", self.map_name)
                rng = np.random.default_rng(seed + 1)
                for planting in plant_garden(plot, blocked, seed):
                    planted = stand_planting(planting, heights, rng)
                    if water_beds is not None and len(planted):
                        planted = _subset_planted(planted, ~water_beds.touches(planted.x, planted.z))
                    if len(planted):
                        out["plants"].append((planting.species, planted, planting.group))
        except Exception:  # noqa: BLE001 - gardens must never cost the map
            logger.warning("Planting the gardens failed", exc_info=True)
            return {"plants": [], "hedge_blocks": [], "hedge_count": 0}
        return out

    def _write_gardens(self, gardens: dict, stands) -> int:
        """Write the gardens (#466) after the forests: a plant that stands
        too close to a forest tree or on a stone is dropped. Returns how
        many objects were written."""
        plan = self._garden_plan
        counts = {
            "plots": len(plan.plots) if plan is not None else 0,
            "fenced_plots": len({e.key for e in plan.fences}) if plan is not None else 0,
            "hedged_plots": len({e.key for e in plan.hedges}) if plan is not None else 0,
            "hedge_bushes": int(gardens.get("hedge_count", 0)),
            "fruit_trees": 0, "bushes": 0, "yard_trees": 0, "nettles": 0, "vegetables": 0,
        }
        blocks = list(gardens.get("hedge_blocks") or [])
        written = int(gardens.get("hedge_count", 0))
        forest = None
        if stands:
            from scipy.spatial import cKDTree

            from config.forest_trees import TREE_MIN_SPACING_M

            trees = np.concatenate(stands)
            if trees.size:
                forest = (cKDTree(trees), TREE_MIN_SPACING_M)
        for species, planted, group in gardens.get("plants") or []:
            planted = self._keep_trees_off_stones(planted)
            if forest is not None and len(planted):
                d = forest[0].query(np.column_stack([planted.x, planted.z]), k=1,
                                    distance_upper_bound=forest[1])[0]
                planted = _subset_planted(planted, ~np.isfinite(d))
            if not len(planted):
                continue
            blocks.append(self._single_tree_blocks(planted, species))
            counts[group] = counts.get(group, 0) + len(planted)
            written += len(planted)
        self.garden_counts = counts if counts["plots"] else {}
        if blocks:
            self._extras_text += (
                "\n// Gardens round houses (#466): fruit trees, bushes, a birch or rowan,\n"
                "// nettles by the walls and kitchen-garden beds in each house's lawn,\n"
                "// and the hedges round the plots (the fences are in the barriers layer).\n"
                + "\n".join(blocks) + "\n"
            )
        return written

    def _yard_sites_for_map(self) -> list:
        """The planting rings round the map's farm buildings and works
        (#479), made once, or []."""
        if self._yard_sites is not None:
            return self._yard_sites
        self._yard_sites = []
        buildings = (self.building_data or {}).get("buildings") or []
        if not self.plant_yards or not buildings or self.transformer is None:
            return self._yard_sites
        try:
            from services.yard_planting import yard_sites

            self._yard_sites = yard_sites(buildings, self.transformer, self._barrier_roads())
            logger.info(f"Yard planting (#479): {len(self._yard_sites)} farm building(s) and works")
        except Exception:  # noqa: BLE001 - the planting must never cost the map
            logger.warning("Planning the yard planting failed", exc_info=True)
            self._yard_sites = []
        return self._yard_sites

    def _yards_wanted(self) -> bool:
        """Whether a farm building or works on this map gets planting (#479)."""
        return bool(self.plant_trees and self._yard_sites_for_map())

    def _plant_yards(self, heights, clear, index, water_beds) -> list:
        """Plant round every farm building and works (#479): ``(species,
        planted, group)`` per planting. Nothing grows on the generator's
        clear ground (roads, buildings and their yards and lawns, water,
        hedges) or on a crop field. Written by ``_write_yard_planting``."""
        sites = self._yard_sites_for_map() if self.plant_trees else []
        if not sites:
            return []
        out = []
        try:
            import shapely

            from services.forest_planter import forest_seed
            from services.gardens import stand_planting
            from services.yard_planting import plant_yard, site_seed

            crops = self._crop_fields_local()
            crop_index = shapely.STRtree(crops) if crops else None
            for site in sites:
                if site.zone is None or site.zone.is_empty:
                    continue
                hits = [clear[i] for i in index.query(site.zone)] if index is not None else []
                hits += [crops[i] for i in crop_index.query(site.zone)] if crop_index is not None else []
                blocked = shapely.union_all(hits) if hits else None
                seed = forest_seed(site_seed(site), self.map_name)
                rng = np.random.default_rng(seed + 1)
                for planting in plant_yard(site, blocked, seed):
                    planted = stand_planting(planting, heights, rng)
                    if water_beds is not None and len(planted):
                        planted = _subset_planted(planted, ~water_beds.touches(planted.x, planted.z))
                    if len(planted):
                        out.append((planting.species, planted, planting.group))
        except Exception:  # noqa: BLE001 - the planting must never cost the map
            logger.warning("Planting round the farms and works failed", exc_info=True)
            return []
        return out

    def _write_yard_planting(self, plants: list, stands) -> int:
        """Write the planting round farms and works (#479) after the
        forests: an object too close to a forest tree or on a stone is
        dropped. Returns how many were written."""
        sites = getattr(self, "_yard_sites", None) or []
        counts = {"farm_buildings": sum(s.cls == "farm" for s in sites),
                  "works": sum(s.cls == "industrial" for s in sites),
                  "trees": 0, "bushes": 0, "fruit_trees": 0, "plants": 0}
        forest = None
        if stands:
            from scipy.spatial import cKDTree

            from config.forest_trees import TREE_MIN_SPACING_M

            trees = np.concatenate(stands)
            if trees.size:
                forest = (cKDTree(trees), TREE_MIN_SPACING_M)
        blocks, written = [], 0
        for species, planted, group in plants:
            planted = self._keep_trees_off_stones(planted)
            if forest is not None and len(planted):
                d = forest[0].query(np.column_stack([planted.x, planted.z]), k=1,
                                    distance_upper_bound=forest[1])[0]
                planted = _subset_planted(planted, ~np.isfinite(d))
            if not len(planted):
                continue
            blocks.append(self._single_tree_blocks(planted, species))
            counts[group] = counts.get(group, 0) + len(planted)
            written += len(planted)
        self.yard_planting_counts = counts if sites else {}
        if blocks:
            self._extras_text += (
                "\n// Planting round farm buildings and works (#479): trees, bushes,\n"
                "// fruit trees and nettles at the base game's density, alone or in\n"
                "// small clumps, with the side facing the road left open.\n"
                + "\n".join(blocks) + "\n"
            )
        return written

    def _write_forest_edges(self, edges, stands) -> int:
        """Drop the edge shrubs that stand too close to a planted tree, then
        write the rest as top-level trees (y 0: height above the ground,
        the form measured for single trees, #316). Returns how many."""
        if not len(edges):
            return 0
        edges = self._keep_trees_off_stones(edges)     # #422
        keep = np.ones(len(edges), dtype=bool)
        if stands:
            from scipy.spatial import cKDTree

            from config.forest_trees import TREE_MIN_SPACING_M

            trees = np.concatenate(stands)
            if trees.size:
                near = cKDTree(trees).query(
                    np.column_stack([edges.x, edges.z]), k=1,
                    distance_upper_bound=TREE_MIN_SPACING_M,
                )[0]
                keep = ~np.isfinite(near)
        shrubs = _subset_planted(edges, keep)
        if not len(shrubs):
            return 0
        self.edge_shrub_count = len(shrubs)
        self._extras_text += (
            "\n// Forest edges (#392): shrubs in front of each forest where it meets\n"
            "// open ground, in clumps with gaps, thinning out away from the trees.\n"
            + self._single_tree_blocks(shrubs, EDGE_SHRUB_SPECIES) + "\n"
        )
        return len(shrubs)

    def _tree_extras_wanted(self) -> bool:
        """Whether the map has a single tree, a tree row or a hedge that a
        recipe says how to plant (#316)."""
        if not self.plant_trees:
            return False
        for feature in (self.tree_features or {}).get("features", []) or []:
            kind = (feature.get("properties") or {}).get("type")
            if kind == "tree" and SINGLE_TREE_SPECIES:
                return True
            path = TREE_LINE_PREFABS.get(kind or "")
            if path and path in TREE_LINE_RECIPES and path in TREE_LINE_PREFAB_GUIDS:
                return True
        return bool(ORCHARD_SPECIES) and any(
            True for _ in self._orchard_features()
        )

    def _orchard_features(self):
        """The land use areas tagged orchard, as GeoJSON features."""
        for feature in (self.land_use_features or {}).get("features", []) or []:
            if (feature.get("properties") or {}).get("type") != "orchard":
                continue
            if (feature.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon"):
                yield feature

    def _plant_outside_forests(self, heights, terrain, clear, index, water_beds):
        """Plant the map's tree rows, hedges and single trees (#316).

        Returns ``(layer text, objects planted)``. Rows and hedges become a
        PolylineShapeEntity each, with the vanilla line generator as a child
        and the objects inside it, the form Workbench saves a built line
        generator in. Clear ground is the forests' own.
        """
        import shapely
        from shapely.geometry import LineString

        from services.forest_planter import forest_seed, plant_line, plant_points, render_trees

        self.tree_lines = []
        self.single_tree_count = 0
        self.orchards = []
        if not self._tree_extras_wanted() or not self.transformer:
            return "", 0

        def near(geometry):
            if index is None or geometry.is_empty:
                return None
            hits = [clear[i] for i in index.query(geometry)]
            return shapely.union_all(hits) if hits else None

        blocks: list[str] = []
        count = 0
        # (x, z, needle-leaved) per mapped single tree.
        points: list[tuple[float, float, bool]] = []
        for feature in (self.tree_features or {}).get("features", []) or []:
            props = feature.get("properties") or {}
            geometry = feature.get("geometry") or {}
            kind = props.get("type")
            coords = geometry.get("coordinates") or []
            if kind == "tree" and geometry.get("type") == "Point" and len(coords) >= 2:
                local = self.transformer.transform_points(
                    [{"x": float(coords[0]), "y": float(coords[1])}]
                )
                if local:
                    points.append((local[0]["x"], local[0]["z"], _is_needleleaved(props)))
                continue
            path = TREE_LINE_PREFABS.get(kind or "")
            recipe = TREE_LINE_RECIPES.get(path or "")
            guid = TREE_LINE_PREFAB_GUIDS.get(path or "")
            if not (recipe and guid) or geometry.get("type") != "LineString":
                continue
            local = self.transformer.transform_points(
                [{"x": float(c[0]), "y": float(c[1])} for c in coords if len(c) >= 2]
            )
            if len(local) < 2:
                continue
            line = LineString([(p["x"], p["z"]) for p in local]).intersection(terrain)
            for part in getattr(line, "geoms", [line]):
                if part.is_empty or part.geom_type != "LineString" or part.length < 1.0:
                    continue
                name = self._namer.make_name(
                    "TreeRow" if kind == "tree_row" else "Hedge",
                    properties=props,
                    x_local=part.coords[0][0],
                    z_local=part.coords[0][1],
                ) if self._namer is not None else f"{kind}_{len(self.tree_lines)}"
                row = plant_line(
                    part, recipe, heights, forest_seed(name, self.map_name),
                    blocked=near(part.buffer(recipe.offset_m + 1.0)),
                    keep_off=water_beds,
                )
                if not len(row):
                    continue
                blocks.append(self._tree_line_block(
                    name, part, heights, path, guid, row, recipe, render_trees,
                ))
                self.tree_lines.append({
                    "entity": name, "layer": "vegetation", "kind": kind,
                    "generator_fq": f"{{{guid}}}{path}", "tree_count": len(row),
                })
                count += len(row)

        # Owner 2026-12-08: a single tree is a birch, or a spruce or pine
        # when OSM says it is needle-leaved.
        for needle, species in (
            (False, SINGLE_TREE_SPECIES),
            (True, SINGLE_TREE_SPECIES_NEEDLELEAVED or SINGLE_TREE_SPECIES),
        ):
            group = [p for p in points if p[2] == needle]
            if not group or not species:
                continue
            xs = np.array([p[0] for p in group])
            zs = np.array([p[1] for p in group])
            inside = shapely.contains_xy(terrain, xs, zs)
            xs, zs = xs[inside], zs[inside]
            area = shapely.MultiPoint(list(zip(xs, zs))).buffer(1.0) if xs.size else None
            trees = plant_points(
                xs, zs, species, heights,
                forest_seed("needle-leaved trees" if needle else "single trees", self.map_name),
                blocked=near(area) if area is not None else None,
                keep_off=water_beds,
            )
            if len(trees):
                blocks.append(self._single_tree_blocks(trees, species))
                self.single_tree_count += len(trees)
                count += len(trees)

        count += self._plant_orchards(blocks, heights, terrain, clear, index, water_beds)

        if not blocks:
            return "", 0
        header = (
            "\n// Tree rows, hedges, single trees and orchards (#316): each row is\n"
            "// a line with the vanilla line generator as a child, planted as\n"
            "// Workbench saves a built one; single and orchard trees stand alone.\n"
        )
        return header + "\n".join(blocks) + "\n", count

    def _tree_line_block(self, name, line, heights, path, guid, row, recipe, render_trees) -> str:
        """One tree row or hedge as layer text."""
        pts = list(line.coords)
        ys = heights.at([p[0] for p in pts], [p[1] for p in pts])
        if not np.all(np.isfinite(ys)):
            # A point off the terrain has no ground (#745). The callers clip
            # to the terrain; a point a rounding error outside takes the
            # height at the nearest edge, so no NaN ever reaches the layer.
            ys = heights.at(
                np.clip([p[0] for p in pts], 0.0, heights.width_m),
                np.clip([p[1] for p in pts], 0.0, heights.depth_m),
            )
        x0, z0 = pts[0]
        y0 = float(ys[0])
        origin = tuple(float(f"{v:.3f}") for v in (x0, y0, z0))
        point_defs = "\n".join(
            f"   ShapePoint sp_{j} {{\n"
            f"    Position {px - origin[0]:.3f} {float(py) - origin[1]:.3f} {pz - origin[2]:.3f}\n"
            f"   }}"
            for j, ((px, pz), py) in enumerate(zip(pts, ys))
        )
        trees = "\n".join(render_trees(
            row, ForestRecipe(objects_per_ha=0, species=recipe.species),
            origin, TREE_ENTITY_CLASS, indent="   ",
        ))
        return (
            f"PolylineShapeEntity {name} {{\n"
            f" coords {origin[0]:.3f} {origin[1]:.3f} {origin[2]:.3f}\n"
            f" Points {{\n{point_defs}\n }}\n"
            f" {{\n"
            f'  {LINE_GENERATOR_CLASS} : "{{{guid}}}{path}" {{\n'
            f"   coords 0.000 0.000 0.000\n"
            f"{trees}\n"
            f"  }}\n"
            f" }}\n"
            f"}}"
        )

    def _plant_orchards(self, blocks, heights, terrain, clear, index, water_beds) -> int:
        """Plant each orchard in rows along its long side (#316, owner
        2026-12-08), as top-level trees like the mapped single ones: no
        vanilla generator plants an orchard. The ground stays painted as
        farmland. Returns the objects planted; appends to ``blocks``."""
        from shapely.geometry import shape

        from services.forest_planter import forest_seed, plant_rows, plantable_area

        if not ORCHARD_SPECIES:
            return 0
        count = 0
        for n, feature in enumerate(self._orchard_features()):
            local = self._local_polygon(shape(feature["geometry"]))
            if local is None:
                continue
            local = local.intersection(terrain)
            if local.is_empty or local.area < 1.0:
                continue
            near = [clear[i] for i in index.query(local)] if index is not None else []
            props = feature.get("properties") or {}
            key = f"orchard {props.get('osm_id') or n}"
            trees = plant_rows(
                plantable_area(local, near), ORCHARD_SPECIES,
                ORCHARD_ROW_GAP_M, ORCHARD_TREE_GAP_M, ORCHARD_JITTER_M,
                heights, forest_seed(key, self.map_name), keep_off=water_beds,
            )
            if not len(trees):
                continue
            blocks.append(self._single_tree_blocks(trees, ORCHARD_SPECIES))
            self.orchards.append({
                "osm_id": props.get("osm_id"),
                "area_ha": round(local.area / 1e4, 3),
                "tree_count": len(trees),
            })
            count += len(trees)
        return count

    def _local_polygon(self, geometry):
        """A lon/lat (Multi)Polygon in terrain metres (x, z), or None."""
        from shapely.geometry import MultiPolygon, Polygon

        def ring(coords):
            pts = self.transformer.transform_points(
                [{"x": float(c[0]), "y": float(c[1])} for c in coords]
            )
            return [(p["x"], p["z"]) for p in pts]

        parts = []
        for poly in getattr(geometry, "geoms", [geometry]):
            if poly.geom_type != "Polygon":
                continue
            shell = ring(poly.exterior.coords)
            if len(shell) < 4:
                continue
            holes = [h for h in (ring(i.coords) for i in poly.interiors) if len(h) >= 4]
            p = Polygon(shell, holes)
            parts.append(p if p.is_valid else p.buffer(0))
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else MultiPolygon(
            [g for p in parts for g in getattr(p, "geoms", [p])]
        ).buffer(0)

    def _single_tree_blocks(self, trees, species) -> str:
        """Single trees as top-level entities, one block each.

        A top-level Tree's written height is read as height ABOVE THE
        GROUND (measured #316: written at the ground height it stood at
        twice that; written at 0 it stood on the ground to the mm). So the
        height written is 0, unlike a tree inside a generator's block.
        """
        out = []
        for i in range(len(trees)):
            kind = species[int(trees.kind[i])]
            out.append(
                f'{TREE_ENTITY_CLASS} : "{kind.reference}" {{\n'
                f" coords {trees.x[i]:.3f} 0.000 {trees.z[i]:.3f}\n"
                f" angles {trees.pitch[i]:.3f} {trees.yaw[i]:.3f} {trees.roll[i]:.3f}\n"
                f" scale {trees.scale[i]:.3f}\n"
                f"}}"
            )
        return "\n".join(out)

    def _generate_water_layer(self) -> str:
        """
        Emit closed SplineShapeEntity per lake/pond/reservoir polygon AND open
        SplineShapeEntity per river/stream LineString.

        Lakes: when config.lakes.KNOWN_LAKE_PREFABS has a confirmed LG_*.et
        path for the water_type, a LakeGeneratorEntity child is auto-attached.
        Rivers (#569): each wet stretch of a stream, river or canal is an
        open spline at the water surface with a RiverEntity child
        (``_generate_river_water``); a river area carved flat is a closed
        spline with a Lake Generator (``_generate_river_area_lakes``); the
        dry lines (ditches, drains, intermittent) stay bare open splines.

        The lake catalog ships empty (same pattern as forests/buildings).
        """
        header = (
            "// Water layer — lakes/ponds/reservoirs as closed splines,\n"
            "// rivers/streams/canals as open splines.\n"
            "// Every lake spline lies flat, %.1f m under the level the heightmap\n"
            "// shaped its shore to, with an LG_Lake_01 Lake Generator child (#492):\n"
            % LAKE_SURFACE_BELOW_LEVEL_M +
            "// water in game, and water on the in-game map.\n"
            "// Streams, rivers and canals hold water where the carved channel\n"
            "// does: an R_RiverMedium_01 RiverEntity child on a spline at the\n"
            "// water surface (#569). A river area carved flat has a Lake\n"
            "// Generator. Ditches, drains and intermittent waterways are dry.\n"
            "// Source data: Reference/osm_water.geojson and features.json.\n"
        )

        def _lake_child(feature: dict) -> Optional[str]:
            water_type = (feature.get("properties", {}) or {}).get("water_type", "")
            return validate_lake_prefab(water_type)  # None → spline-only fallback

        # v1.4.4 — dedup/union lake polygons before projection (issues #93,
        # #88). Coastlines + rivers pass through unchanged; polygon water
        # features (lake / pond / reservoir / water) get merged.
        # Only standing water goes into the union: a lake that touches a
        # wetland or a river area was merged with it, took its properties
        # and lost its spline (9 of 50 lakes on an 8 km Lillehammer map, #318).
        self._lake_sheets = lake_sheets.Sheets()
        self._river_ends = None
        standing_values = ("lake", "pond", "reservoir", "water")
        water_in = self.water_features
        if water_in and water_in.get("features"):
            water_in = {
                "type": "FeatureCollection",
                "features": [
                    f for f in water_in["features"]
                    if ((f.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"))
                    or (f.get("properties") or {}).get("water_type") in standing_values
                ],
            }
        cleaned_water = self._normalized_polygon_collection(water_in, "lake")

        lake_body = self._polygon_features_to_splines(
            cleaned_water,
            entity_prefix="Water",
            filter_property="water_type",
            filter_values=("lake", "pond", "reservoir", "water"),
            empty_message="// No standing-water polygons found in this area.\n",
            child_prefab_fn=_lake_child,
            naming_kind="Lake",
            # #622: a cell and a metre out of the source shoreline, where
            # the carved shore is (it was 5 m, #160, and flooded the low
            # ground beside the lake).
            ring_buffer_m=lake_ring_buffer_m(self.cell_size),
            # A thin tongue of land between two stretches of the ring is
            # under it (the 3 m ring left a spit as a hole in the sheet).
            ring_close_m=LAKE_RING_CLOSE_M,
        )
        area_body = self._generate_river_area_lakes()
        river_body = ""
        if self.river_stretches is not None:
            river_body = self._generate_river_water()
        river_body += self._generate_river_splines(
            skip_wet=self.river_stretches is not None,
        )
        return header + lake_body + area_body + river_body

    def _generate_river_water(self) -> str:
        """#569: one open spline per wet stretch, at the water surface, with
        an ``R_RiverMedium_01`` RiverEntity child: water ``Width`` metres wide
        along the carved channel. The child is written as Workbench saves
        it (GRAD Zuhak, GITFur): ``coords 0 0 0``, ``Width``,
        ``SplineOffsetUp`` and a ``GUID`` of its own, which names the flow
        map a Workbench build writes for it."""
        import hashlib

        from config.rivers import (
            RIVER_GENERATOR_CLASS,
            RIVER_GENERATOR_PATH,
            RIVER_PREFAB_GUIDS,
            RIVER_POINT_DATA_ID,
            RIVER_SPLINE_OFFSET_UP,
        )

        if not self.river_stretches:
            return ""
        prefab_guid = RIVER_PREFAB_GUIDS[RIVER_GENERATOR_PATH]
        entities: list[str] = []
        for stretch in self.river_stretches:
            if len(stretch.points) < 2:
                continue
            # #599: a RiverEntity's water flows from the spline's last point
            # to its first (Workbench-saved GRAD Zuhak and GITFur: every
            # spline drawn source first carries ReverseFlow 1, every one drawn
            # mouth first the default; Bad Orb's are all mouth first). The
            # stretch runs downstream, so the spline is written mouth first.
            pts = [
                {"x": float(x), "y": float(y), "z": float(z)}
                for x, y, z in reversed(stretch.points)
            ]
            origin = pts[0]
            namer_props = {"name": stretch.name, "water_type": stretch.water_type}
            entity_name = self._namer.make_name(
                "River", properties=namer_props,
                x_local=origin["x"], z_local=origin["z"],
            )
            widths = getattr(stretch, "widths", None)
            if widths is not None and len(widths) != len(pts):
                widths = None
            if widths is not None:
                widths = list(reversed(widths))
            # #308: no tree in the water as it is written here (its widest
            # point, for a river across an area).
            widest = max(widths) if widths else stretch.width_m
            self._keep_clear_line(pts, widest / 2.0 + TREE_WATER_CLEARANCE_M)
            # The wet channel is painted as the gravel bed (no grass).
            self._record_surface(entity_name, "gravel")
            river_guid = hashlib.sha1(
                f"{self.project_guid}:{entity_name}".encode("utf-8")
            ).hexdigest()[:16].upper()
            def _point_data(j):
                # Step 2: a river across an area has a width at every point,
                # the ends included (an end point without one takes the
                # river's base Width).
                if widths is None:
                    return ""
                return (
                    "    Data {\n"
                    f'     RiverPointData "{RIVER_POINT_DATA_ID}" {{\n'
                    "      WidthOverride Fixed\n"
                    f"      FixedWidth {widths[j]:g}\n"
                    "     }\n"
                    "    }\n"
                )

            point_defs = "\n".join(
                f"   ShapePoint sp_{j} {{\n"
                f"    Position {p['x'] - origin['x']:.3f} {p['y'] - origin['y']:.3f} "
                f"{p['z'] - origin['z']:.3f}\n"
                f"{_point_data(j)}"
                f"   }}"
                for j, p in enumerate(pts)
            )
            child = self._render_prefab_instance(
                cls=RIVER_GENERATOR_CLASS, guid=prefab_guid, path=RIVER_GENERATOR_PATH,
                extra_lines=[
                    f" Width {stretch.width_m:g}",
                    f" SplineOffsetUp {RIVER_SPLINE_OFFSET_UP:g}",
                    f' GUID "{river_guid}"',
                ],
            )
            child_block = (
                " {\n" + "".join(f"  {line}\n" for line in child.splitlines()) + " }\n"
            )
            label = stretch.name or stretch.water_type
            size = (
                f"{min(widths):.0f}-{max(widths):.0f}m across its area" if widths
                else f"~{stretch.width_m:.0f}m"
            )
            entities.append(
                f"SplineShapeEntity {entity_name} {{ // {label} ({size})"
                f" | water | paints: gravel\n"
                f" coords {origin['x']:.3f} {origin['y']:.3f} {origin['z']:.3f}\n"
                f" Points {{\n{point_defs}\n }}\n"
                f"{child_block}"
                f"}}"
            )
            if widths:
                self.river_stats["across_areas"] = self.river_stats.get("across_areas", 0) + 1
            self.generator_children[RIVER_GENERATOR_CLASS] = (
                self.generator_children.get(RIVER_GENERATOR_CLASS, 0) + 1
            )
            self.river_stats["with_water"] += 1
        logger.info(
            f"River water: {self.river_stats['with_water']} stretch(es) with an "
            f"R_RiverMedium_01 RiverEntity"
        )
        if not entities:
            return ""
        return (
            "\n// River / stream / canal water (#569): one spline per wet stretch,\n"
            "// at the water surface, with a RiverEntity child.\n"
            + "\n".join(entities) + "\n"
        )

    def _generate_river_area_lakes(self) -> str:
        """#569: a river drawn as an area (``water=river|canal|stream|
        rapids``) that the heightmap carved flat gets a closed spline at
        that level with an ``LG_Lake_01`` Lake Generator, as a lake does.
        A sloping one has no single level and is not written as a lake: its
        water is the river line's own RiverEntity, as wide as the area at
        every point (step 2, ``plan_river_water``); it is counted in
        ``no_level``."""
        from config.rivers import RIVER_AREA_RING_BUFFER_M
        from services.heightmap_generator import FLOWING_AREA_TYPES

        if not self.transformer or not self.water_features:
            return ""
        areas = [
            f for f in (self.water_features.get("features") or [])
            if ((f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon"))
            and (f.get("properties") or {}).get("water_type") in FLOWING_AREA_TYPES
        ]
        if not areas:
            return ""
        if self.river_area_level is None:
            # None carved flat (or the carve failed): every area slopes.
            self.river_area_stats["no_level"] += len(areas)
            return ""
        cleaned = self._normalized_polygon_collection(
            {"type": "FeatureCollection", "features": areas}, "lake",
        )
        saved = self.lake_stats
        self.lake_stats = self.river_area_stats
        self._drop_unlevelled_rings = True
        self._ring_level_source = self.river_area_level
        try:
            body = self._polygon_features_to_splines(
                cleaned,
                entity_prefix="RiverArea",
                filter_property="water_type",
                filter_values=FLOWING_AREA_TYPES,
                empty_message="",
                child_prefab_fn=lambda _f: validate_lake_prefab("lake"),
                naming_kind="Lake",
                # #633: not the lakes' 5 m. The area's own carved shore is
                # where its water ends; a ring pushed out over lower land
                # stood as a sheet of water above the grass.
                ring_buffer_m=RIVER_AREA_RING_BUFFER_M + float(self.cell_size),
            )
        finally:
            self.lake_stats = saved
            self._drop_unlevelled_rings = False
            self._ring_level_source = None
        if "SplineShapeEntity" not in body:
            return ""
        return (
            "\n// River areas (#569): carved flat, so a Lake Generator at that level.\n"
            + body
        )

    def _generate_river_splines(self, skip_wet: bool = False) -> str:
        """
        Emit one open SplineShapeEntity per river/stream/canal LineString.

        Rivers are open (not closed) so they don't need to form a polygon.
        A width comment shows the OSM-derived estimate in metres. These carry
        no generator: they mark the dry lines.

        ``skip_wet`` (#569): the lines that get water (a stream, river or
        canal that is not intermittent) are written by
        ``_generate_river_water`` instead, along their wet stretches; only
        ditches, drains and intermittent waterways are written here.
        """
        if not self.transformer or not self.water_features:
            return ""

        features = self.water_features.get("features", []) or []
        from services.stream_crossings import is_covered

        from config.rivers import WET_WATER_TYPES
        from services.heightmap_generator import is_intermittent

        river_features = [
            f for f in features
            if (f.get("properties", {}) or {}).get("water_type", "") in _RIVER_WIDTH_M
            and (f.get("geometry", {}) or {}).get("type") == "LineString"
            # #336: a stretch OSM puts under ground is a pipe, not a river.
            and not is_covered(f.get("properties", {}) or {})
            and not (
                skip_wet
                and (f.get("properties") or {}).get("water_type") in WET_WATER_TYPES
                and not is_intermittent(f.get("properties") or {})
            )
        ]
        if not river_features:
            return ""

        # v1.4.4 — drop hairpin (>150° near-reversal in <20 m) vertices on
        # rivers BEFORE projection. This kills the spiral / loop artefact
        # reported in #93 (e.g. the "crazy looped spline" screenshot).
        river_features = normalize_polylines(
            river_features, "river", clip_bounds=self._wgs84_bounds()
        )
        if not river_features:
            return ""

        section_header = (
            "\n// River / stream splines — open SplineShapeEntity per waterway.\n"
            "// Width estimate (metres) shown in the entity comment.\n"
            "// Add a river generator child manually if your project uses one.\n"
        )

        entities: list[str] = []
        skipped = 0

        for i, feature in enumerate(river_features):
            props = (feature.get("properties", {}) or {})
            geom = (feature.get("geometry", {}) or {})
            coords = geom.get("coordinates", []) or []

            wgs_points = [
                {"x": float(c[0]), "y": float(c[1])}
                for c in coords if len(c) >= 2
            ]
            if len(wgs_points) < 2:
                skipped += 1
                continue

            local_points = self.transformer.transform_points(
                wgs_points,
                elevation_array=self.elevation_array,
            )

            margin = 1.0
            in_bounds = [
                pt for pt in local_points
                if -margin <= pt["x"] <= self.terrain_width + margin
                and -margin <= pt["z"] <= self.terrain_depth + margin
            ]
            if len(in_bounds) < 2:
                skipped += 1
                continue

            in_bounds = self._simplify_local_polyline(in_bounds)

            origin = in_bounds[0]
            point_defs = []
            for j, pt in enumerate(in_bounds):
                rel_x = pt["x"] - origin["x"]
                rel_y = pt["y"] - origin["y"]
                rel_z = pt["z"] - origin["z"]
                point_defs.append(
                    f'   ShapePoint sp_{j} {{\n'
                    f'    Position {rel_x:.3f} {rel_y:.3f} {rel_z:.3f}\n'
                    f'   }}'
                )

            water_type = props.get("water_type", "river")
            width_m = _RIVER_WIDTH_M.get(water_type, 5.0)
            # #308: no tree in the stream as it is written here. This line
            # is not the source's: hairpins are dropped and it is
            # simplified, by metres on a long river. The source line is
            # kept clear as well (_keep_clear_mapped_water).
            self._keep_clear_line(in_bounds, width_m / 2.0 + TREE_WATER_CLEARANCE_M)
            name = props.get("name", "") or ""

            namer_props = {"name": name, "water_type": water_type}
            entity_name = self._namer.make_name(
                "River",
                properties=namer_props,
                x_local=origin["x"],
                z_local=origin["z"],
            )
            paints = expected_surface("River", namer_props)
            self._record_surface(entity_name, paints)

            label = name if name else water_type
            comment_parts = [f"{label} (~{width_m:.0f}m)"]
            if paints:
                comment_parts.append(f"paints: {paints}")
            comment = " // " + " | ".join(comment_parts)

            entities.append(
                f'SplineShapeEntity {entity_name} {{{comment}\n'
                f' coords {origin["x"]:.3f} {origin["y"]:.3f} {origin["z"]:.3f}\n'
                f' Points {{\n'
                + "\n".join(point_defs) + "\n"
                f' }}\n'
                f'}}'
            )

        if skipped:
            logger.info(
                f"River splines: skipped {skipped} segment(s) — "
                f"< 2 in-bounds points after clipping"
            )
        logger.info(f"River splines: emitted {len(entities)} open spline(s)")

        if not entities:
            return ""
        return section_header + "\n".join(entities) + "\n"

    # -----------------------------------------------------------------------
    # Buildings layer (Phase 2 / task A2 + L12)
    # -----------------------------------------------------------------------

    def _road_built_widths(self) -> dict:
        """OSM way id -> the width its road is built at (#323), for the
        signs. A way the network stitched into a longer road is listed under
        that road's ``osm_ids``; a way split at junctions keeps the widest."""
        widths: dict = {}
        for road in (self.road_data or {}).get("roads") or []:
            built = road.get("built_width_m")
            if built is None:
                continue
            ids = road.get("osm_ids") or [road.get("osm_id")]
            for way_id in ids:
                if way_id is not None:
                    widths[way_id] = max(float(built), widths.get(way_id, 0.0))
        return widths

    def _generate_props_layer(self) -> str:
        """Road signs where OSM marks a stop, a level crossing, a marked
        pedestrian crossing or a change of speed limit (#311,
        services.road_signs). Empty but for the header on a map without
        them; the pack is a dependency only when a sign is written."""
        from config.road_signs import SIGN_PACK_KEY
        from services.road_signs import sign_entities

        header = (
            "// Props layer: road signs from the SFP Objects pack, placed where\n"
            "// OpenStreetMap has highway=stop, railway=level_crossing, a marked\n"
            "// highway=crossing, or two road ways meeting with a different maxspeed\n"
            "// (services/road_signs.py, config/road_signs.py, issue #311), and the\n"
            "// base game's give-way triangle where a minor road meets a major one\n"
            "// or OSM has highway=give_way (#377). Each is\n"
            "// an absolute-Y GenericEntity: coords Y is the terrain altitude.\n"
        )
        self.object_pack_sign_usage = {}
        self.sign_counts = {}
        bales = self._hay_bale_lines()
        if bales:
            header += (
                "// And big square hay bales in rows on three in four cut stubble\n"
                "// fields (services/hay_bales.py, issue #481).\n"
            )
        sites = self._land_use_site_lines()
        if sites:
            header += (
                "// And graves with headstones in rows and trees along the wall in the\n"
                "// cemeteries, sheds and vegetable beds on the allotment plots, and\n"
                "// play equipment on the playgrounds (services/land_use_sites.py,\n"
                "// issue #566); their walls and fences are in the barriers layer.\n"
            )
            if self.land_use_site_counts.get("goal"):
                header += (
                    "// And the goals of the football pitches, one on each short side\n"
                    "// (services/football_pitches.py, issue #736).\n"
                )
        bales = bales + sites
        if not self.road_signs:
            return header + "".join(line + "\n" for line in bales)
        heights = self._built_ground()[0]
        entities = sign_entities(
            self.road_signs, heights, (self.terrain_width, self.terrain_depth),
            built_widths=self._road_built_widths(),
            road_lines=[(coords, half, road.get("osm_ids") or [road.get("osm_id")])
                        for road, coords, half in self._written_roads()],
        )
        lines = []
        for ent in entities:
            label = ent["kind"] + (f" {ent['value']}" if ent["value"] else "")
            yaw = ent["yaw"]
            lines.append(self._render_prefab_instance(
                cls=ent["cls"], guid=ent["guid"], path=ent["path"],
                coords=ent["coords"],
                inline_comment=f"Sign | {label} | osm node {ent['osm_node']}",
                extra_lines=[f" angles 0 {yaw:.2f} 0"] if yaw else None,
            ).rstrip("\n"))
            self.sign_counts[label] = self.sign_counts.get(label, 0) + 1
        # A base-game sign (the give-way triangle, #377) needs no addon.
        from config.road_signs import SIGN_BASE_GAME
        from_pack = sum(1 for ent in entities if ent["path"] not in SIGN_BASE_GAME)
        if from_pack:
            self.object_pack_sign_usage[SIGN_PACK_KEY] = from_pack
        lines += bales
        return header + "\n".join(lines) + ("\n" if lines else "")

    def _cut_fields(self) -> list:
        """``(key, polygon)`` per cut stubble field (services.crop_stage), in
        terrain metres: Jordbruksverket's crop parcels, then its blocks where
        no parcel is, then the mapped farmland where neither is (the order of
        ``field_surfaces``)."""
        import shapely
        from shapely.geometry import shape

        from config.jordbruksverket import FIELD_CLASSES, FIELD_LEVELS, field_type
        from config.surfaces import CROP_STAGE_LAND_USE
        from services.crop_stage import CUT, field_key, stage

        if not self.transformer:
            return []

        def polygons(collection, types, cut_only=True) -> list:
            out = []
            for feature in (collection or {}).get("features", []) or []:
                if (feature.get("properties") or {}).get("type") not in types:
                    continue
                if (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
                    continue
                if cut_only and stage(feature) != CUT:
                    continue
                try:
                    local = self._local_polygon(shape(feature["geometry"]))
                except Exception:  # noqa: BLE001 - one bad outline must not cost the rest
                    continue
                if local is not None and not local.is_empty:
                    out.append((field_key(feature), local))
            return out

        fields, claimed = [], None
        for level in FIELD_LEVELS:
            mine = polygons(self.field_features, {field_type(level, "crop")})
            if claimed is not None:
                mine = [(k, p.difference(claimed)) for k, p in mine]
            fields += mine
            every = [p for _, p in polygons(
                self.field_features, {field_type(level, c) for c in FIELD_CLASSES}, cut_only=False)]
            if every:
                every = shapely.union_all(every)
                claimed = every if claimed is None else claimed.union(every)
        farmland = polygons(self.land_use_features, set(CROP_STAGE_LAND_USE))
        if claimed is not None:
            farmland = [(k, p.difference(claimed)) for k, p in farmland]
        # On the map only, and no sliver a finer level left of a block.
        from shapely.geometry import box

        on_map = box(0.0, 0.0, float(self.terrain_width), float(self.terrain_depth))
        out = []
        for k, p in fields + farmland:
            p = p.intersection(on_map)
            if not p.is_empty and p.area >= 1.0:
                out.append((k, p))
        return out

    def _hay_bale_lines(self) -> list[str]:
        """#481 B: the hay bales' entity blocks for props.layer (services.hay_bales),
        clear of the roads with their ditches, the buildings and the water.
        Their footprints join the clear ground, so the trees, the stones and
        the landmarks written later keep off them."""
        from shapely.geometry import LineString, Polygon

        from config.hay_bales import BALE_OTHER_CLEAR_M, BALE_ROAD_CLEAR_M
        from services.hay_bales import bale_entities, footprint, plan_bales

        self.bale_counts = {}
        self.bale_stats = {}
        if not self.plant_hay_bales:
            return []
        try:
            fields = self._cut_fields()
            if not fields:
                return []
            keep_out = [LineString(coords).buffer(half + BALE_ROAD_CLEAR_M)
                        for _, coords, half in self._written_roads()]
            keep_out += [g.buffer(BALE_OTHER_CLEAR_M) for g in self._clear_ground]
            keep_out += [Polygon(r).buffer(BALE_OTHER_CLEAR_M) for r in self._building_boxes
                         if len(r) >= 3]
            stats: dict = {}
            spots = plan_bales(fields, keep_out, stats)
            entities = bale_entities(spots, self._built_ground()[0])
        except Exception:  # noqa: BLE001 - a map without bales is still a map
            logger.warning("Hay bales were not placed", exc_info=True)
            self.bale_stats = {"failed": 1}
            return []
        self.bale_stats = stats
        lines = []
        for ent in entities:
            spot = ent["spot"]
            self.bale_counts[spot.prefab] = self.bale_counts.get(spot.prefab, 0) + 1
            self._keep_clear(footprint(spot))
            lines.append(self._render_prefab_instance(
                cls=ent["cls"], guid=ent["guid"], path=ent["path"], coords=ent["coords"],
                inline_comment=f"Hay bale | {spot.prefab} | field {spot.field}",
                extra_lines=[f" angles 0 {ent['yaw']:.2f} 0"] if ent["yaw"] else None,
            ).rstrip("\n"))
        return lines

    def _hold_claimed_buildings(self) -> None:
        """#567: hold back the buildings that are a landmark's claimed
        outline (services.landmarks.hold_claimed_buildings): every layer
        sees the map without them until the landmarks are placed."""
        feats = (self.landmark_features or {}).get("features") or []
        buildings = (self.building_data or {}).get("buildings") or []
        if not feats or not buildings:
            return
        from services.landmarks import hold_claimed_buildings

        try:
            held, kept = hold_claimed_buildings(feats, buildings)
        except Exception:  # noqa: BLE001 - then the buildings stay, as before #567
            logger.warning("Buildings claimed by landmarks were not matched", exc_info=True)
            return
        if held:
            self._held_buildings = held
            self.building_data = {**self.building_data, "buildings": kept}

    def _restore_left_out_buildings(self) -> str:
        """#567: the buildings-layer entities of the held buildings whose
        landmark was not placed (no room, in water, on a road), or "". They
        join ``building_data``, so the later layers (lights, trees) keep off
        them as off any building."""
        held, self._held_buildings = self._held_buildings, {}
        back = [b for owner, bs in held.items()
                if owner not in self._landmark_placed_ids for b in bs]
        if not back:
            return ""
        data = self.building_data or {}
        usage = dict(self.object_pack_usage)
        ruin_tally = self._building_ruin_tally
        self.building_data = {**data, "buildings": back}
        try:
            text = self._generate_buildings_layer()
        except Exception:  # noqa: BLE001 - a map short of a house is still a map
            logger.warning("Buildings of left-out landmarks were not placed", exc_info=True)
            text = ""
        finally:
            for key, n in self.object_pack_usage.items():
                usage[key] = usage.get(key, 0) + n
            self.object_pack_usage = usage
            self._building_ruin_tally = _merge_ruin_tally(ruin_tally, self._building_ruin_tally)
            self.building_data = {**data, "buildings": list(data.get("buildings") or []) + back}
        lines = text.splitlines()
        while lines and lines[0].startswith("//"):
            lines.pop(0)
        if not lines:
            return ""
        logger.info(f"Landmarks: {len(back)} building(s) placed where their landmark was left out")
        return "// #567: buildings whose tower, chimney, silo or tank was left out\n" + "\n".join(lines) + "\n"

    def _land_use_site_plans(self) -> list:
        """The map's cemeteries, allotments, playgrounds and football pitches
        (#736), planned once (#566, services.land_use_sites), or []. Off the buildings (their
        OSM outlines and the placed boxes), the roads as built, standing
        water, the railway beds and the bridge decks; no wall where a
        mapped barrier or hedge already runs."""
        if self._site_plans is not None:
            return self._site_plans
        self._site_plans = []
        if (not self.plant_land_use_sites or self.transformer is None
                or not (self.land_use_features or {}).get("features")):
            return self._site_plans
        try:
            import shapely
            from shapely.geometry import LineString, Polygon, shape

            from services.barriers import _local_line
            from services.football_pitches import football_pitches
            from services.land_use_sites import plan_sites, site_areas

            areas = site_areas(self.land_use_features, self._local_polygon,
                               (self.terrain_width, self.terrain_depth))
            pitches, pitch_stats = football_pitches(
                self.land_use_features, self._local_polygon,
                (self.terrain_width, self.terrain_depth))
            areas += pitches
            if not areas:
                if pitch_stats["considered"]:
                    self.land_use_site_stats = {"football": pitch_stats}
                return self._site_plans
            boxes = [Polygon(r) for r in self._building_boxes if len(r) >= 3]
            for building in (self.building_data or {}).get("buildings") or []:
                if not building.get("geometry"):
                    continue
                try:
                    local = self._local_polygon(shape(building["geometry"]))
                except Exception:  # noqa: BLE001 - one bad footprint costs nothing
                    local = None
                if local is not None and not local.is_empty:
                    boxes.append(local)
            existing = []
            for collection in (self.barrier_features, self.tree_features):
                for feature in (collection or {}).get("features", []) or []:
                    g = feature.get("geometry") or {}
                    if g.get("type") != "LineString":
                        continue
                    pts = _local_line(g.get("coordinates") or [], self.transformer)
                    if len(pts) >= 2:
                        existing.append(LineString(pts))
            keep_out = self._barrier_keep_out()
            plans, stats = plan_sites(
                areas, self._barrier_roads(), boxes,
                self._barrier_keep_out_joined(keep_out),
                shapely.union_all(existing) if existing else None,
                **self._pack_playground(), level=self._level_enough,
                poles=self._mapped_power_poles() if pitches else (),
            )
            if pitch_stats["considered"]:
                stats["football"] = pitch_stats
            self._site_plans = plans
            self.land_use_site_stats = stats
            logger.info(f"Cemeteries, allotments, playgrounds (#566) and football pitches (#736): {stats}")
        except Exception:  # noqa: BLE001 - they must never cost the map
            logger.warning("Planning the cemeteries, allotments and playgrounds failed",
                           exc_info=True)
            self._site_plans = []
            self.land_use_site_stats = {"failed": 1}
        return self._site_plans

    def _pack_playground(self) -> dict:
        """#766: the ``whole_play`` argument of ``plan_sites``: the pack's
        whole playground."""
        from config.scandi_landmarks import PACK_PLAYGROUND

        whole = next((PACK_PLAYGROUND[k] for k in self.object_packs if k in PACK_PLAYGROUND), None)
        return {} if whole is None else {"whole_play": whole}

    def _mapped_power_poles(self) -> list:
        """The power poles and towers the map's data has, as Points (#784)."""
        if not self.power_lines or not (self.power_features or {}).get("features"):
            return []
        from shapely.geometry import Point

        from services.power_lines import _local_ways

        return [Point(p) for _, pts, supports in _local_ways(self.power_features, self.transformer)
                for p, mapped in zip(pts, supports) if mapped]

    def _goal_zones(self) -> list:
        """The football goals and the ground in front of each (#784): no
        added power pole and no fence there."""
        from services.football_pitches import goal_zone

        return [goal_zone(o) for plan in self._land_use_site_plans() for o in plan.of_kind("goal")]

    def _level_enough(self, obj) -> bool:
        """Whether a site's object can stand on the ground as built there."""
        from services.land_use_sites import object_height

        return object_height(obj, self._built_ground()[0]) is not None

    def _land_use_site_lines(self) -> list[str]:
        """#566: the graves, headstones, sheds, play equipment and goals
        (#736), and the trees and vegetables of the sites, as props.layer blocks. Their
        ground joins the clear ground, so the trees, stones and lights
        written later keep off them."""
        self.land_use_site_counts = {}
        self._pack_object_usage.pop("sites", None)
        plans = self._land_use_site_plans()
        if not plans:
            return []
        try:
            from shapely.geometry import MultiPoint

            from services.forest_planter import forest_seed
            from services.gardens import stand_planting
            from config.scandi_landmarks import PACK_PLAYGROUND
            from services.land_use_sites import site_entities

            pack_play = {p.path for p in PACK_PLAYGROUND.values()}

            heights = self._built_ground()[0]
            labels = {"grave": "Grave", "headstone": "Headstone", "shed": "Shed",
                      "play": "Playground", "goal": "Goal"}
            counts: dict[str, int] = {}
            for plan in plans:
                counts[plan.kind] = counts.get(plan.kind, 0) + 1
                if plan.kind == "allotments":
                    counts["plots"] = counts.get("plots", 0) + int(plan.stats.get("plots", 0))
            lines = []
            for ent in site_entities(plans, heights):
                obj = ent["object"]
                self._keep_clear(obj.footprint(0.3))
                counts[obj.kind] = counts.get(obj.kind, 0) + 1
                if obj.kind == "play" and obj.prefab.path in pack_play:
                    counts["whole_playgrounds"] = counts.get("whole_playgrounds", 0) + 1
                    self._pack_object_usage["sites"] = counts["whole_playgrounds"]
                lines.append(self._render_prefab_instance(
                    cls=ent["cls"], guid=ent["guid"], path=ent["path"], coords=ent["coords"],
                    inline_comment=f"{labels[obj.kind]} | {obj.prefab.name} | {obj.site}",
                    extra_lines=[f" angles 0 {ent['yaw']:.2f} 0"] if ent["yaw"] else None,
                ).rstrip("\n"))
            water_beds = None
            try:
                water_beds = self._water_beds()
            except Exception:  # noqa: BLE001 - the beds only refine
                logger.warning("No water beds for the sites' plants", exc_info=True)
            for plan in plans:
                for n, planting in enumerate(plan.plantings):
                    rng = np.random.default_rng(
                        forest_seed(f"site {plan.key} {planting.group} {n}", self.map_name))
                    planted = stand_planting(planting, heights, rng)
                    if water_beds is not None and len(planted):
                        planted = _subset_planted(planted, ~water_beds.touches(planted.x, planted.z))
                    if not len(planted):
                        continue
                    reach = 1.5 if planting.group == "cemetery_trees" else 0.5
                    self._keep_clear(MultiPoint(list(zip(planted.x, planted.z))).buffer(reach))
                    lines.append(self._single_tree_blocks(planted, planting.species))
                    counts[planting.group] = counts.get(planting.group, 0) + len(planted)
            self.land_use_site_counts = counts
            return lines
        except Exception:  # noqa: BLE001 - a map without them is still a map
            logger.warning("The cemeteries, allotments and playgrounds were not written",
                           exc_info=True)
            self.land_use_site_stats = {**self.land_use_site_stats, "failed_writing": 1}
            self.land_use_site_counts = {}
            return []

    def _generate_landmarks_layer(self) -> Optional[str]:
        """Masts, communication towers and boulders where OSM maps them
        (#390, services.landmarks), as base-game prefabs, clear of the
        buildings, roads and water already written. ``None`` when none is
        placed: a map without them is what it was."""
        self.landmark_counts = {}
        self.landmark_stats = {}
        self._landmark_placed_ids = set()
        self._landmark_roadside = []
        self._pack_object_usage.pop("landmarks", None)
        if not (self.landmark_features or {}).get("features") or self.transformer is None:
            return None
        from config.scandi_landmarks import PLANT_CLEARANCE_M, SCANDI_LANDMARKS, STREET_OBJECTS
        from config.scandi_objects import SCANDI_PACK_KEY
        from services.landmarks import (
            footprint, keep_off_taken_ground, landmark_entities, plan_landmarks,
        )

        try:
            spots, stats = plan_landmarks(
                self.landmark_features, self.transformer,
                (self.terrain_width, self.terrain_depth),
                forest_furniture=self.forest_furniture,
            )
            if SCANDI_PACK_KEY in self.object_packs:
                from services.street_objects import town_test, use_pack

                town = town_test([np.mean(np.asarray(ring, dtype=float)[:4, :2], axis=0)
                                  for ring in self._building_boxes if len(ring) >= 4])
                spots = use_pack(spots, town, self.country)
            self._keep_clear_mapped_water()
            self._keep_clear_railways()
            self._keep_clear_aprons()
            if not self.rock_groups:
                spots = [s for s in spots if s.kind != "spring"]
            springs = [s for s in spots if s.kind == "spring"]
            # #567: the new kinds keep off the roads as built, not the trees'
            # verges, and off the buildings' boxes, not their yards.
            from config.landmarks import LANDMARK_ROADSIDE_KINDS
            by_road = set(LANDMARK_ROADSIDE_KINDS) | set(STREET_OBJECTS)
            roadside = [s for s in spots if s.kind in by_road]
            spots = [s for s in spots if s.kind not in by_road]
            spots = keep_off_taken_ground([s for s in spots if s.kind != "spring"],
                                          list(self._clear_ground), stats)
            if roadside:
                spots = spots + self._place_roadside_landmarks(roadside, spots, stats)
                for apron in self._used_aprons(spots):
                    self._keep_clear(apron.buffer(PLANT_CLEARANCE_M))
            if springs:
                # A spring is where a stream starts: the water's clear
                # ground does not push it out, but it never stands in a lake,
                # the sea or a ditch.
                water_ids = {id(g) for g in self._water_ground} | self._water_layer_ids
                springs = keep_off_taken_ground(
                    springs, [g for g in self._clear_ground if id(g) not in water_ids], stats)
                beds = self._water_beds()
                if beds is not None and springs:
                    wet = beds.touches(np.array([s.x for s in springs]),
                                       np.array([s.z for s in springs]))
                    if wet.any():
                        stats["spring_in_water"] = int(wet.sum())
                    springs = [s for s, w in zip(springs, wet) if not w]
                spots = spots + springs
            entities = landmark_entities(spots, self._built_ground()[0])
            self._landmark_placed_ids = {(e["spot"].osm_type, e["spot"].osm_id) for e in entities}
            self._landmark_stone_xz = [(e["spot"].x, e["spot"].z) for e in entities
                                       if e["spot"].kind == "stone"]
            self._landmark_stone_ids = set()
        except Exception:  # noqa: BLE001 - a map without them is still a map
            logger.warning("Masts, towers, bus stops and other landmarks were not placed", exc_info=True)
            self.landmark_stats = {"failed": 1}
            return None
        self.landmark_stats = stats
        if not entities:
            return None
        lines = [
            "// Landmarks layer: masts and communication towers (man_made=mast,",
            "// man_made=tower with tower:type=communication) and boulders",
            "// (natural=stone) from OpenStreetMap, and in Sweden the masts of",
            "// Lantmäteriet Topografi 50 that OpenStreetMap lacks (issue #629),",
            "// as base-game prefabs",
            "// (services/landmarks.py, config/landmarks.py, issue #390); bus stops,",
            "// water towers, lighthouses, chimneys, silos, tanks, wayside crosses",
            "// and wells (issue #567).",
        ]
        for ent in entities:
            spot = ent["spot"]
            label = spot.prefab
            self.landmark_counts[label] = self.landmark_counts.get(label, 0) + 1
            if label in SCANDI_LANDMARKS:
                self._pack_object_usage["landmarks"] = self._pack_object_usage.get("landmarks", 0) + 1
            lines.append(self._render_prefab_instance(
                cls=ent["cls"], guid=ent["guid"], path=ent["path"],
                coords=ent["coords"],
                inline_comment=f"{spot.kind} | {label} | osm {spot.osm_type} {spot.osm_id}",
                extra_lines=[f" angles 0 {ent['yaw']:.2f} 0"] if ent["yaw"] else None,
            ).rstrip("\n"))
            before = len(self._clear_ground)
            self._keep_clear(footprint(
                spot, PLANT_CLEARANCE_M if label in SCANDI_LANDMARKS else 0.0))
            if spot.kind == "stone" and len(self._clear_ground) > before:
                self._landmark_stone_ids.add(id(self._clear_ground[-1]))
        return "\n".join(lines) + "\n"

    def _place_roadside_landmarks(self, roadside: list, placed: list, stats: dict) -> list:
        """#567: bus stops beside their road, crosses facing it, and the
        towers, chimneys, silos, tanks and wells clear of the roads as built,
        the buildings' boxes, the water and what is already placed. A
        lighthouse in the water is left out."""
        from shapely.geometry import LineString, Polygon

        from services.landmarks import StopRoad, footprint, place_by_roads

        roads = [StopRoad(LineString(coords), half, road.get("highway_type") or "",
                          bool(road.get("is_bridge")), bool(road.get("is_tunnel")))
                 for road, coords, half in self._written_roads()]
        # Not the trees' verges and yards, nor the power lines' forest cuts:
        # what keeps the trees back, not what stands there.
        skip = (self._road_ground_ids | self._building_ground_ids
                | self._power_corridor_ids)
        water_ids = {id(g) for g in self._water_ground} | self._water_layer_ids
        ground = [("water" if id(g) in water_ids else "ground", g)
                  for g in self._clear_ground if id(g) not in skip]
        ground += [("building", Polygon(r)) for r in self._building_boxes if len(r) >= 3]
        ground += [("placed", footprint(s)) for s in placed]
        # The sea and standing water only: a lighthouse may stand by a ditch.
        beds = self._terrain_mask(self.water_bed_mask, "Water-bed")
        lights = [s for s in roadside if s.kind == "lighthouse"]
        if beds is not None and beds.any() and lights:
            from services.forest_planter import GroundMask

            beds = GroundMask(beds, self.cell_size)
            wet = beds.touches(np.array([s.x for s in lights]), np.array([s.z for s in lights]))
            if wet.any():
                stats["lighthouse_in_water"] = int(wet.sum())
            gone = {id(s) for s, w in zip(lights, wet) if w}
            roadside = [s for s in roadside if id(s) not in gone]
        ready, roadside = self._prepared_landmarks(roadside, roads, ground)
        ground += [("placed", g) for g in [footprint(s) for s in ready] + self._used_aprons(ready)]
        kept = ready + place_by_roads(roadside, roads, ground, self._built_ground()[0], stats)
        # Nor a lamp or a reflector post on the drive into a petrol station.
        self._landmark_roadside = [footprint(s) for s in kept] + self._used_aprons(kept)
        return kept

    def _prepared_landmarks(self, roadside: list, roads: list, ground: list) -> tuple[list, list]:
        """``(ready, rest)``: the objects the heightmap step placed and
        levelled the ground for (#766), where nothing it did not know of (a
        railway, a dam) is in their way, and the spots still to be placed."""
        groups = getattr(self.prepared_ground, "groups", None)
        if not groups:
            return [], roadside
        from services.landmarks import _Taken, footprint
        from services.prepared_ground import spot_key

        taken = _Taken(ground, [])
        ready, rest = [], []
        for spot in roadside:
            group = groups.get(spot_key(spot))
            if group and not any(taken.hits(footprint(s)) for s in group):
                ready += group
            else:
                rest.append(spot)
        return ready, rest

    def _used_aprons(self, spots: list) -> list:
        """The paved ground of those of ``spots`` that have some."""
        aprons = getattr(self.prepared_ground, "aprons", None)
        if not aprons:
            return []
        from services.prepared_ground import spot_key

        return [aprons[key] for key in dict.fromkeys(map(spot_key, spots)) if key in aprons]

    def _generate_locations_layer(self) -> Optional[str]:
        """The place names (#490, services.place_names): one base-game
        location entity per name, as Everon and Arland name theirs, so the
        name shows on the in-game map and in Game Master. ``None`` when no
        name is written."""
        self.place_counts = {}
        self.place_stats = {}
        if not self.place_names or self.transformer is None:
            return None
        from config.place_names import LOCATION_Y_ABOVE_GROUND
        from services.place_names import location_entity_text, plan_place_names

        try:
            plan = plan_place_names(
                self.place_names, self.transformer,
                (self.terrain_width, self.terrain_depth),
            )
            heights = self._built_ground()[0]
            lines = [
                "// Locations layer: place names for the in-game map and Game Master,",
                "// as base-game location prefabs with the name set (services/place_names.py,",
                "// config/place_names.py, issue #490).",
            ]
            import numpy as np

            for placed in plan.placed:
                y = LOCATION_Y_ABOVE_GROUND
                if heights is not None:
                    ground = float(heights.at(np.array([placed.x]), np.array([placed.z]))[0])
                    if math.isfinite(ground):
                        y += max(ground, 0.0)
                lines.append(location_entity_text(placed, y))
                kind = placed.place.kind
                self.place_counts[kind] = self.place_counts.get(kind, 0) + 1
        except Exception:  # noqa: BLE001 - a map without names is still a map
            logger.warning("Place names were not written", exc_info=True)
            self.place_counts = {}
            self.place_stats = {"failed": 1}
            return None
        self.place_stats = {k: v for k, v in plan.stats.items() if not k.startswith("placed_")}
        if not plan.placed:
            return None
        return "\n".join(lines) + "\n"

    def _generate_stones_layer(self) -> Optional[str]:
        """Granite stones scattered by land class (#422, services.stones):
        forest, fell, heath, scrub, bare rock, uncultivated grass, the shore
        band, and Lantmäteriet's Blockig mark where the operator supplied it.
        Clear of the roads, buildings, landmarks, railways and water already
        written (a shore stone may lie at the water line). ``None`` when no
        stone is placed."""
        self._reset_stone_state_counts()
        from config.stones import STONE_PREFABS, STONE_RECIPES

        if self.transformer is None or not STONE_PREFABS or not STONE_RECIPES:
            return None
        from config.stones import STONE_CLASS_CODES, STONE_MAX_OBJECTS, STONE_PAINT_ORDER
        from services.stones import (
            budget, build_class_raster, collect_land, concat_stones, drop_on_clear_ground, follow_ground,
            inside_terrain,
            local_geometry_fn, raster_cell, render_stones, resample_vertex_mask,
            scatter, space_out, stone_seed,
        )
        from services.forest_planter import GroundMask

        names = {code: name for name, code in STONE_CLASS_CODES.items()}
        try:
            width, depth = float(self.terrain_width), float(self.terrain_depth)
            self._keep_clear_mapped_water()
            self._keep_clear_railways()
            to_local = local_geometry_fn(self.transformer, width, depth)
            land, no_land, water_shapes, unknown = collect_land(
                to_local, self.forest_features, self.land_use_features,
                self.field_features, self.water_features,
            )
            self.stone_unknown_types = unknown
            if self.bare_rock_polygons:
                land = dict(land)
                land["rock"] = list(land.get("rock") or ()) + self.bare_rock_polygons
            cell = raster_cell(width, depth, self.cell_size)
            shape = (int(math.ceil(depth / cell)), int(math.ceil(width / cell)))
            beds = self._terrain_mask(self.water_bed_mask, "Water-bed")
            water = (
                resample_vertex_mask(beds, cell, self.cell_size, shape)
                if beds is not None else None
            )
            raster = build_class_raster(
                width, depth, cell, land, no_land, water, water_shapes,
                self.blockig_polygons, STONE_PAINT_ORDER,
            )
            recipes = {STONE_CLASS_CODES[k]: r for k, r in STONE_RECIPES.items()}
            groups, off_map = inside_terrain(self._rock_groups(raster), width, depth,
                                             TREE_TERRAIN_INSET_M)
            self.rock_group_stats["dropped_off_terrain"] = off_map
            banks = self._ditch_bank_stones(STONE_MAX_OBJECTS - len(groups))
            wanted, factor = budget(raster, recipes, STONE_MAX_OBJECTS - len(groups) - len(banks))
            stones = scatter(
                raster, recipes, stone_seed(self.map_name), factor,
                inset_m=TREE_TERRAIN_INSET_M,
            )
            # The groups first: of two stones too close, space_out drops the
            # later one, so a scattered stone gives way to a group.
            # Then the ditch banks' (#544), laid along their ditches.
            stones = space_out(concat_stones(groups, banks, stones))
            water_ids = {id(g) for g in self._water_ground} | self._water_layer_ids
            beds = self._terrain_mask(self.water_bed_mask, "Water-bed")
            stones, dropped = drop_on_clear_ground(
                stones, self._stone_clear_ground(land), water_ids, keep_off=self._water_beds(),
                group_ids=frozenset(self._landmark_stone_ids),
                bank_keep_off=(GroundMask(beds, self.cell_size)
                               if beds is not None and beds.any() else None),
            )
            stones = self._clusters_follow_ground(stones, follow_ground)
        except Exception:  # noqa: BLE001 - a map without stones is still a map
            logger.warning("Stones were not scattered", exc_info=True)
            self.stones_failed = True
            return None
        self.stones = stones
        self.stone_wanted = {names[c]: round(v, 1) for c, v in wanted.items()}
        self.stone_factor = {names[c]: round(v, 4) for c, v in factor.items()}
        self.stone_dropped_clear_ground = dropped
        for code in stones.cls:
            key = names[int(code)]
            self.stone_counts[key] = self.stone_counts.get(key, 0) + 1
        for p in stones.prefab:
            self.stone_prefab_counts[p] = self.stone_prefab_counts.get(p, 0) + 1
        self.rock_group_stats["stones_kept"] = int((stones.cls == STONE_CLASS_CODES["group"]).sum())
        if not len(stones):
            return None
        header = [
            "// Stones layer: granite stones scattered by land class (issue #422,",
            "// services/stones.py, config/stones.py): forest, fell, heath, scrub,",
            "// bare rock, uncultivated grass, the shore band, and Lantmateriet's",
            "// Blockig mark where its file was supplied. None on cropland or ley.",
            "// coords Y is the height above the terrain (RELATIVE_Y).",
            f"// {len(stones)} stones.",
        ]
        return "\n".join(header + render_stones(stones, names)) + "\n"

    def _ditch_bank_stones(self, room: int):
        """#544: stones on the banks of the ditches between fields and of
        the road ditches next to fields (services.ditch_bank_stones). On its
        own guard: a failure costs these stones only."""
        from services.ditch_bank_stones import ditch_bank_stones
        from services.stones import empty_stones

        try:
            stones, stats = ditch_bank_stones(self, room)
        except Exception:  # noqa: BLE001 - the other stones still lie
            logger.warning("Stones on the ditch banks were not laid (#544)", exc_info=True)
            self.ditch_bank_stats = {"failed": True}
            return empty_stones()
        self.ditch_bank_stats = stats
        return stones

    def _clusters_follow_ground(self, stones, follow_ground):
        """Clusters lie along the ground (#529). On its own guard: if it
        fails, the stones stay as scattered (clusters leaned about the
        level, as before #529) and ``clusters_ground_follow_failed`` counts
        the clusters left so; the layer is still written."""
        from config.stones import STONE_GROUND_FOLLOW_PREFABS

        try:
            heights, _ = self._built_ground()
            if heights is None:
                return stones
            return follow_ground(stones, heights)
        except Exception:  # noqa: BLE001 - leaned clusters beat no stones
            logger.warning("Clusters were not laid along the ground (#529)", exc_info=True)
            self.clusters_ground_follow_failed = int(
                np.isin(stones.prefab, list(STONE_GROUND_FOLLOW_PREFABS)).sum())
            return stones

    def _reset_stone_state_counts(self) -> None:
        self.stones = None
        self.stone_counts = {}
        self.stone_prefab_counts = {}
        self.stone_wanted = {}
        self.stone_factor = {}
        self.stone_dropped_clear_ground = 0
        self.stone_unknown_types = {}
        self.stones_failed = False
        self.clusters_ground_follow_failed = 0
        self.rock_group_stats = {}
        self.ditch_bank_stats = {}
        self.__dict__.pop("_large_stones_cache", None)
        self.__dict__.pop("_stone_core_cache", None)
        self.__dict__.pop("_stone_index_cache", None)

    def _rock_groups(self, raster):
        """Forest decoration phase 3: rock groups (services.stones.build_groups)
        as Arland has them (config.stones, rock groups): a large group round
        each OSM boulder landmarks.layer placed and at each named stone of the
        gazetteers, and by rule at Arland's density by the distance from
        exposed rock. Within ROCK_GROUP_MAX_SHARE of the stone cap: the rule
        groups are thinned first."""
        from config.stones import (
            ROCK_GROUP_CENTRE_SHARE, ROCK_GROUP_MAX_SHARE, ROCK_GROUP_MEMBER_COUNTS,
            ROCK_GROUP_NAMED_DEDUPE_M, ROCK_GROUP_SLOPE_SAMPLE_M, ROCK_GROUP_SLOPE_SMOOTH_M,
            STONE_MAX_OBJECTS,
        )
        from services.stones import (
            GROUP_BAND, GROUP_FAR, GROUP_NEAR, GROUP_OUTER, build_groups, concat_stones,
            empty_stones, group_seed, rule_group_centres, rule_group_rates, slope_cells,
            trim_whole_groups,
        )

        stats = self.rock_group_stats
        if not self.rock_groups:
            stats["enabled"] = False
            return empty_stones()
        stats["enabled"] = True
        seed = group_seed(self.map_name)
        mapped_xz = np.array(self._landmark_stone_xz, dtype=np.float64).reshape(-1, 2)
        mapped = build_groups(mapped_xz, np.zeros(len(mapped_xz), dtype=bool), seed,
                              large=np.ones(len(mapped_xz), dtype=bool))
        named_xz, named_dup, named_merged = self._named_stone_spots(
            mapped_xz, ROCK_GROUP_NAMED_DEDUPE_M)
        named = build_groups(named_xz, np.ones(len(named_xz), dtype=bool), seed,
                             large=np.ones(len(named_xz), dtype=bool))
        slope = None
        if self.elevation_array is not None:
            slope = slope_cells(self.elevation_array, self.cell_size, raster.codes.shape,
                                raster.cell_m, ROCK_GROUP_SLOPE_SMOOTH_M,
                                sample_m=ROCK_GROUP_SLOPE_SAMPLE_M)
        rate, label, outcrop = rule_group_rates(raster, slope)
        centres_per_ha = rate * ROCK_GROUP_CENTRE_SHARE
        area_ha = raster.cell_area_m2() / 1e4
        stats["exposed_rock_ha"] = round(float(outcrop.sum()) * area_ha, 1)
        stats["near_exposed_rock_ha"] = round(
            float(((label == GROUP_NEAR) & (rate > 0)).sum()) * area_ha, 1)
        # The rule groups' expected size, against what is left of their share.
        counts = np.asarray(ROCK_GROUP_MEMBER_COUNTS, dtype=np.float64)
        mean_size = 1.0 + float((np.arange(len(counts)) * counts).sum() / counts.sum())
        expected = float(centres_per_ha.sum()) * area_ha
        room = ROCK_GROUP_MAX_SHARE * STONE_MAX_OBJECTS - len(mapped) - len(named)
        share = 1.0 if expected * mean_size <= room else max(0.0, room / (expected * mean_size))
        stats["rule_share"] = round(share, 4)
        xz, where = rule_group_centres(raster, centres_per_ha, label, seed, share,
                                       inset_m=TREE_TERRAIN_INSET_M)
        rule, gidx = build_groups(xz, np.ones(len(xz), dtype=bool), seed, with_index=True)
        # Poisson draws can overshoot the expectation: never past the share.
        # Whole groups go, in a seeded random order.
        keep = trim_whole_groups(gidx, len(xz), room, seed)
        stats["rule_stones_trimmed"] = 0
        if not keep.all():
            kept = keep[gidx]
            stats["rule_stones_trimmed"] = int((~kept).sum())
            rule, where = rule.take(kept), where[keep]
        stats["groups_osm_boulder"] = int(len(mapped_xz))
        stats["groups_named_stone"] = int(len(named_xz))
        stats["named_stones_on_osm_boulder"] = int(named_dup)
        stats["named_stones_merged"] = int(named_merged)
        for key, code in (("groups_near_exposed_rock", GROUP_NEAR), ("groups_24_50m", GROUP_BAND),
                          ("groups_50_100m", GROUP_OUTER), ("groups_far", GROUP_FAR)):
            stats[key] = int((where == code).sum())
        stats["stones_drawn"] = int(len(mapped) + len(named) + len(rule))
        return concat_stones(mapped, named, rule)

    def _named_stone_spots(self, mapped_xz: np.ndarray, dedupe_m: float):
        """``(xz, on_osm_boulder, merged)``: the named stones
        (PlaceName.stone) on the terrain, without those within ``dedupe_m`` of
        an OSM boulder (that boulder is the stone) or of a named stone kept
        before it. They are taken in (lon, lat, name) order, so the one kept
        does not hang on the order the sources answered in."""
        if not self.named_stones or self.transformer is None:
            return np.zeros((0, 2)), 0, 0
        stones = sorted(self.named_stones, key=lambda p: (p.lon, p.lat, p.name))
        lons = np.array([p.lon for p in stones], dtype=float)
        lats = np.array([p.lat for p in stones], dtype=float)
        xs, zs = self.transformer.wgs84_to_local_arrays(lons, lats)
        width, depth = float(self.terrain_width), float(self.terrain_depth)
        kept: list[tuple[float, float]] = []
        dup = merged = 0
        for x, z in zip(np.asarray(xs, float), np.asarray(zs, float)):
            if not (math.isfinite(x) and math.isfinite(z)) or not (0 <= x <= width and 0 <= z <= depth):
                continue
            if any(math.hypot(x - mx, z - mz) < dedupe_m for mx, mz in mapped_xz):
                dup += 1
                continue
            if any(math.hypot(x - kx, z - kz) < dedupe_m for kx, kz in kept):
                merged += 1
                continue
            kept.append((float(x), float(z)))
        return np.array(kept, dtype=np.float64).reshape(-1, 2), dup, merged

    def stone_summary(self) -> dict:
        """What stones.layer holds, for metadata.json. Valid after
        ``generate_all``."""
        from config.stones import STONE_MAX_OBJECTS

        count = len(self.stones) if self.stones is not None else 0
        return {
            "stone_count": int(count),
            "by_class": dict(sorted(self.stone_counts.items())),
            "by_prefab": dict(sorted(self.stone_prefab_counts.items())),
            "wanted_by_class": dict(sorted(self.stone_wanted.items())),
            "factor_by_class": dict(sorted(self.stone_factor.items())),
            "thinned": any(v < 1.0 for v in self.stone_factor.values()),
            "max_objects": STONE_MAX_OBJECTS,
            "dropped_on_clear_ground": int(self.stone_dropped_clear_ground),
            "trees_kept_off_stones": int(self.trees_kept_off_stones),
            "unknown_land_types": dict(sorted(self.stone_unknown_types.items())),
            "blockig_polygons_on_map": len(self.blockig_polygons),
            "bare_rock_polygons_on_map": len(self.bare_rock_polygons),
            "rock_groups": dict(self.rock_group_stats),
            "ditch_banks": dict(self.ditch_bank_stats),
            "failed": bool(self.stones_failed),
            "clusters_ground_follow_failed": int(self.clusters_ground_follow_failed),
        }

    def _large_stone_index(self):
        """``(xz, radius, KD-tree of xz)`` of the stones a tree keeps off,
        built once per export: the checks that use it run once per garden,
        yard, forest and decor pass. The tree is None without such stones."""
        from config.stones import STONE_TREE_KEEP_OFF_RADIUS_M
        from services.stones import large_stones, stone_index

        if not hasattr(self, "_large_stones_cache"):
            self._large_stones_cache = large_stones(self.stones, STONE_TREE_KEEP_OFF_RADIUS_M)
        xz, radius = self._large_stones_cache
        if not hasattr(self, "_stone_index_cache"):
            self._stone_index_cache = stone_index(xz)
        return xz, radius, self._stone_index_cache

    def _near_a_wall(self, trees, species) -> np.ndarray:
        """Which of ``trees`` (a PlantedForest of ``species``) are medium or
        grown and stand within TALL_TREE_BUILDING_CLEARANCE_M of a building's
        placed box (#861)."""
        import shapely

        from services.forest_stands import is_tall_tree

        near = np.zeros(len(trees), dtype=bool)
        tall = np.array([is_tall_tree(k) for k in species], dtype=bool)
        rows = np.flatnonzero(tall[trees.kind]) if len(trees) and tall.any() else near.nonzero()[0]
        boxes = [r for r in self._building_boxes if len(r) >= 3]
        if not rows.size or not boxes:
            return near
        if self._wall_index is None or self._wall_index[0] != len(boxes):
            self._wall_index = (len(boxes), shapely.STRtree([shapely.Polygon(r) for r in boxes]))
        hit = self._wall_index[1].query(
            shapely.points(trees.x[rows], trees.z[rows]), predicate="dwithin",
            distance=TALL_TREE_BUILDING_CLEARANCE_M,
        )[0]
        near[rows[np.unique(hit)]] = True
        return near

    def _keep_tall_trees_off_walls(self, trees, species):
        """``trees`` without those whose crown would reach a roof (#861)."""
        from services.forest_planter import PlantedForest

        near = self._near_a_wall(trees, species)
        if not near.any():
            return trees
        self.trees_kept_off_walls += int(near.sum())
        return PlantedForest(*(getattr(trees, f)[~near] for f in (
            "kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")))

    def _keep_trees_off_stones(self, trees):
        """``trees`` (a PlantedForest) without the trees that stand on a
        large stone (#422)."""
        if self.stones is None or not len(self.stones) or not len(trees):
            return trees
        from config.stones import STONE_TREE_CLEARANCE_M, STONE_TREE_CORE_SHARE
        from services.forest_planter import PlantedForest
        from services.stones import trees_clear_of_stones

        xz, radius, index = self._large_stone_index()
        if not hasattr(self, "_stone_core_cache"):
            self._stone_core_cache = radius * STONE_TREE_CORE_SHARE
        ok = trees_clear_of_stones(trees.x, trees.z, xz, self._stone_core_cache,
                                   STONE_TREE_CLEARANCE_M, index=index)
        if ok.all():
            return trees
        self.trees_kept_off_stones += int((~ok).sum())
        return PlantedForest(*(getattr(trees, f)[ok] for f in (
            "kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")))

    def _generate_forest_furniture_layer(self) -> Optional[str]:
        """Deer stands, feed racks, anthills, bark-beetle traps and timber
        stacks (forest decoration phase 2, services.forest_furniture). Their
        ground joins the clear ground, so the stones and trees keep off.
        ``None`` when nothing is placed."""
        self.furniture_plan = None
        self.furniture_failed = False
        if not self.forest_furniture or self.transformer is None or not self.forest_features:
            return None
        from services.forest_furniture import (
            FurnitureInputs, Road, collect_forests, collect_open_land, furniture_seed,
            osm_hunting_stands, plan_forest_furniture, render_layer,
        )
        from services.stones import local_geometry_fn

        try:
            heights, _ = self._built_ground()
            if heights is None:
                return None
            width, depth = float(self.terrain_width), float(self.terrain_depth)
            self._keep_clear_mapped_water()
            self._keep_clear_railways()
            self._keep_clear_aprons()
            to_local = local_geometry_fn(self.transformer, width, depth)
            roads = [
                Road(tuple(coords), float(half), str(road.get("highway_type") or ""),
                     str(road.get("surface") or ""))
                for road, coords, half in self._written_roads()
            ]
            plan = plan_forest_furniture(FurnitureInputs(
                width_m=width, depth_m=depth, heights=heights,
                forests=collect_forests(to_local, self.forest_features),
                open_land=collect_open_land(to_local, self.land_use_features,
                                            self.field_features, self.water_features),
                roads=roads, clear=list(self._clear_ground),
                water_beds=self._water_beds(),
                osm_stands=osm_hunting_stands(self.transformer, self.landmark_features),
                seed=furniture_seed(self.map_name),
                inset_m=TREE_TERRAIN_INSET_M + 1.0,
            ))
        except Exception:  # noqa: BLE001 - a map without forest furniture is still a map
            logger.warning("Forest furniture was not placed", exc_info=True)
            self.furniture_failed = True
            return None
        self.furniture_plan = plan
        self._clear_ground.extend(plan.footprints)
        if not plan.objects:
            return None
        counts = plan.counts()
        header = [
            "// Forest furniture layer (forest decoration phase 2,",
            "// services/forest_furniture.py, config/forest_furniture.py): deer stands",
            "// facing open land, feed racks, anthills, bark-beetle traps and timber",
            "// stacks along forest tracks. coords Y is absolute, except for the deer",
            "// stand (RELATIVE_Y: the height above the ground).",
            "// " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ".",
        ]
        return "\n".join(header + render_layer(plan)) + "\n"

    def forest_furniture_summary(self) -> dict:
        """What forest_furniture.layer holds, for metadata.json. Valid after
        ``generate_all``."""
        plan = self.furniture_plan
        return {
            "enabled": bool(self.forest_furniture),
            "placed": plan.counts() if plan is not None else {},
            "by_prefab": plan.prefab_counts() if plan is not None else {},
            "object_count": len(plan.objects) if plan is not None else 0,
            "stats": dict(plan.stats) if plan is not None else {},
            "failed": bool(self.furniture_failed),
        }

    def _generate_airfield_layer(self) -> Optional[str]:
        """Runway markings and lights (#425, services.runway_furniture):
        threshold lights, piano keys, the designator, the centre line and
        the edge lights, on every runway roads.layer wrote, as the base
        game's runways carry them; and (#462) the worn edge band round the
        paved airfield (services.runway_borders), the white edge line down
        each runway's sides and the skid marks (services.runway_furniture). ``None`` when no runway
        or taxiway is written."""
        self.airfield_counts = {}
        # Every road generator this layer carries, by spline name: the import
        # manifest's `airfield` block, so the importer knows how many roads
        # Workbench builds beyond roads.layer's (importer #21).
        self.airfield_road_generators = []
        self.runway_border_counts = {}
        self.skid_mark_counts = {}
        self.edge_line_counts = {}
        written = getattr(self, "_road_lines_written", [])
        runways = [
            (points, float(road.get("built_width_m") or road.get("width_m") or 40.0),
             road.get("runway_ref"))
            for road, points in written
            if road.get("highway_type") == "runway"
        ]
        paved_lines = [
            (points, float(road.get("built_width_m") or road.get("width_m")
                           or (40.0 if road.get("highway_type") == "runway" else 20.0)),
             road.get("highway_type") == "runway")
            for road, points in written
            if road.get("highway_type") in ("runway", "taxiway")
        ]
        if not paved_lines:
            return None
        # #462: the paved ground, for paved_mask.png (the colour map's alpha).
        try:
            from services.runway_borders import paved_area
            self.paved_geometry = paved_area(
                paved_lines, self._local_aprons(), (self.terrain_width, self.terrain_depth),
            )
        except Exception:  # noqa: BLE001 - a map without the mask is still a map
            logger.warning("Paved area for paved_mask.png not built", exc_info=True)
        from services.runway_furniture import furniture_entities, plan_runway_furniture

        heights = self._built_ground()[0]
        entities = []
        if runways:
            try:
                items, stats = plan_runway_furniture(
                    runways, (self.terrain_width, self.terrain_depth),
                )
                entities = furniture_entities(items, heights)
                self.airfield_counts = stats
            except Exception:  # noqa: BLE001 - a map without them is still a map
                logger.warning("Runway markings and lights were not placed", exc_info=True)
                self.airfield_counts = {"failed": 1}
        borders = self._runway_border_blocks(paved_lines, heights)
        borders += self._edge_line_blocks([r[:2] for r in runways], heights)
        borders += self._skid_mark_blocks([r[:2] for r in runways], heights)
        if not entities and not borders:
            self.airfield_road_generators = []
            return None
        lines = [
            "// Airfield layer: runway markings and lights (issue #425,",
            "// services/runway_furniture.py, config/runway_furniture.py),",
            "// laid as the base game's own runways carry them; the edge band round",
            "// the paved ground, the white edge line and the skid marks (issue #462).",
        ]
        for ent in entities:
            item = ent["item"]
            lines.append(self._render_prefab_instance(
                cls=item.cls, guid=item.guid, path=item.path, coords=ent["coords"],
                inline_comment=item.kind,
                extra_lines=[f" angles 0 {item.yaw:.2f} 0"] if round(item.yaw, 2) else None,
            ).rstrip("\n"))
        lines.extend(borders)
        return "\n".join(lines) + "\n"

    def _local_aprons(self) -> list:
        """The paved aprons as shapely polygons in terrain-local metres."""
        from shapely.geometry import Polygon

        if not (self.apron_features or {}).get("features") or self.transformer is None:
            return []

        def local(ring) -> list[tuple[float, float]]:
            points = [{"x": float(p[0]), "y": float(p[1])} for p in ring or [] if len(p) >= 2]
            return [(q["x"], q["z"]) for q in self.transformer.transform_points(points)] if points else []

        out = []
        for feature in self.apron_features["features"]:
            geometry = feature.get("geometry") or {}
            coords = geometry.get("coordinates") or []
            try:
                for rings in ([coords] if geometry.get("type") == "Polygon" else coords):
                    shell = local(rings[0]) if rings else []
                    if len(shell) >= 3:
                        out.append(Polygon(shell, [h for h in map(local, rings[1:]) if len(h) >= 3]))
            except Exception:  # noqa: BLE001 - one bad apron must not cost the lines
                logger.warning("Could not read an apron for the edge lines", exc_info=True)
        return out

    def _runway_border_blocks(self, paved_lines, heights) -> list[str]:
        """The worn edge band round the paved airfield (#462) as spline blocks:
        a SplineShapeEntity per piece of outline with an RG_RunwayBorder_01
        generator under it, its RoadEntity written built (as the roads are,
        ENFUSION_CONTRACT 11.41) at the line's Width, and RoadWidth set to the
        same so a rebuild (OnShapeChanged, the importer's) keeps it (11.37.1).
        AdjustHeightMap 0: a painted line never levels the ground."""
        from config import runway_furniture as rf
        from services.runway_borders import plan_runway_borders

        if heights is None:
            self.runway_border_counts = {"no_ground": 1}
            return []
        try:
            pieces, stats = plan_runway_borders(
                paved_lines, self._local_aprons(),
                (self.terrain_width, self.terrain_depth), max_points=MAX_SPLINE_POINTS,
            )
        except Exception:  # noqa: BLE001 - a map without them is still a map
            logger.warning("Runway edge lines were not laid", exc_info=True)
            self.runway_border_counts = {"failed": 1}
            return []
        blocks = []
        child = (rf.RUNWAY_BORDER_CHILD_ID, rf.RUNWAY_BORDER_POINT_NAMES)
        for piece in pieces:
            block = self._spline_decal_block(
                piece.points, heights, rf.RUNWAY_BORDER_CLASS, rf.RUNWAY_BORDER_GUID,
                rf.RUNWAY_BORDER_PATH, child, piece.width, "RunwayBorder",
                f"RG_RunwayBorder_01 | {'runway' if piece.on_runway else 'taxiway/apron'} edge band",
            )
            if block is None:
                stats["off_ground"] = stats.get("off_ground", 0) + 1
            else:
                blocks.append(block)
        stats["written"] = len(blocks)
        self.runway_border_counts = stats
        return blocks

    def _spline_decal_block(self, points, heights, cls, guid, path, child, width,
                            name_kind, comment) -> Optional[str]:
        """A spline decal generator (#462) as a layer block: a SplineShapeEntity
        on ``points`` (terrain-local (x, z), on the built ground) with the
        generator under it, its RoadEntity written built at ``width`` with
        RoadWidth the same (a rebuild keeps it, ENFUSION_CONTRACT 11.37.1) and
        AdjustHeightMap 0 (a decal never levels the ground). ``None`` when a
        point is off the ground."""
        import numpy as np

        from config.roads import built_road_entity_lines

        xs = np.array([p[0] for p in points], dtype=float)
        zs = np.array([p[1] for p in points], dtype=float)
        ys = heights.at(xs, zs)
        if not np.all(np.isfinite(ys)):
            return None
        # #589: fitted like a road's, so the decal draws no red fans. A decal
        # keeps to its line (DECAL_FIT_TOLERANCE_M): a bend that cannot be
        # opened up that close splits it there.
        pieces = self._fit_spline_pieces(
            [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in zip(xs, ys, zs)],
            float(width), tolerance_m=DECAL_FIT_TOLERANCE_M, stats=self.spline_fit_stats,
        )
        blocks = []
        for piece in pieces:
            ox, oy, oz = piece[0]["x"], piece[0]["y"], piece[0]["z"]
            positions = [f"{p['x'] - ox:.3f} {p['y'] - oy:.3f} {p['z'] - oz:.3f}" for p in piece]
            tangents = [_tangent_text(p) for p in piece]
            name = self._namer.make_name(name_kind, properties={}, x_local=ox, z_local=oz)
            self._check_spline(name, "airfield", piece, float(width))
            entity_lines = built_road_entity_lines(child, positions, width, name, tangents)
            extra = [" AdjustHeightMap 0", f" RoadWidth {width:g}"]
            extra += [f" {line}" for line in entity_lines or []]
            instance = self._render_prefab_instance(cls=cls, guid=guid, path=path, extra_lines=extra)
            if cls == "RoadGeneratorEntity":
                self.airfield_road_generators.append({
                    "entity": name,
                    "prefab": Path(path).stem,
                    "prefab_fq": f"{{{guid}}}{path}",
                })
            shape_points = "\n".join(
                _shape_point_block(j, pos, tan)
                for j, (pos, tan) in enumerate(zip(positions, tangents))
            )
            blocks.append(
                f"SplineShapeEntity {name} {{ // {comment}\n"
                f" coords {ox:.3f} {oy:.3f} {oz:.3f}\n"
                f" Points {{\n{shape_points}\n }}\n"
                " {\n" + "".join(f"  {line}\n" for line in instance.splitlines()) + " }\n"
                "}"
            )
        return "\n".join(blocks)

    def _edge_line_blocks(self, runways, heights) -> list[str]:
        """The white edge line down both sides of every runway (#462, as
        on Everon: RG_Runway_Line80_01 just inside the concrete's edge), as
        spline decal blocks."""
        from config import runway_furniture as rf
        from services.runway_furniture import plan_edge_lines

        self.edge_line_counts = {}
        if heights is None or not runways:
            return []
        try:
            lines, stats = plan_edge_lines(runways, (self.terrain_width, self.terrain_depth))
        except Exception:  # noqa: BLE001 - a map without them is still a map
            logger.warning("Runway edge lines were not laid", exc_info=True)
            self.edge_line_counts = {"failed": 1}
            return []
        blocks = []
        child = (rf.RUNWAY_EDGE_LINE_CHILD_ID, rf.RUNWAY_EDGE_LINE_POINT_NAMES)
        for points in lines:
            block = self._spline_decal_block(
                points, heights, rf.RUNWAY_EDGE_LINE_CLASS, rf.RUNWAY_EDGE_LINE_GUID,
                rf.RUNWAY_EDGE_LINE_PATH, child, rf.RUNWAY_EDGE_LINE_WIDTH_M, "RunwayEdgeLine",
                "RG_Runway_Line80_01 | runway edge line",
            )
            if block is None:
                stats["off_ground"] = stats.get("off_ground", 0) + 1
            else:
                blocks.append(block)
        stats["written"] = len(blocks)
        self.edge_line_counts = stats
        return blocks

    def _skid_mark_blocks(self, runways, heights) -> list[str]:
        """Touchdown-zone skid marks (#462, the owner's choice: light and
        dark, as on Everon) on every runway, as spline decal blocks."""
        from config import runway_furniture as rf
        from services.runway_furniture import plan_skid_marks

        self.skid_mark_counts = {}
        if heights is None or not runways:
            return []
        try:
            zones, stats = plan_skid_marks(runways, (self.terrain_width, self.terrain_depth))
        except Exception:  # noqa: BLE001 - a map without them is still a map
            logger.warning("Runway skid marks were not laid", exc_info=True)
            self.skid_mark_counts = {"failed": 1}
            return []
        blocks = []
        for zone in zones:
            path, guid, child_id, names = rf.SKID_MARKS_PREFABS[zone.kind]
            block = self._spline_decal_block(
                zone.points, heights, rf.SKID_MARKS_CLASS, guid, path, (child_id, names),
                zone.width, "SkidMarks", f"{Path(path).stem} | touchdown zone",
            )
            if block is None:
                stats["off_ground"] = stats.get("off_ground", 0) + 1
            else:
                blocks.append(block)
        stats["written"] = len(blocks)
        self.skid_mark_counts = stats
        return blocks

    def _generate_railways_layer(self) -> Optional[str]:
        """Rail Enfusion Redux track along the OSM main lines (#355 step 2,
        ``services.rail_track``), or ``None`` when no piece is laid (track
        off, no main line, no ground). Each piece is an absolute-Y
        ``GenericEntity`` written "pitch yaw roll"; nothing in this layer
        is a generator, so nothing rebuilds or moves the pieces."""
        from config.rail_track import RAIL_PIECE_CLASS
        from services.rail_track import plan_track

        from config import rail_track as rail_cfg
        from services.rail_track import disused_ruins

        self.rail_track_result = None
        self.rail_piece_count = 0
        self.rer_entity_count = 0
        self.rail_ruins = []
        if not (self.rail_features or {}).get("features") or self.transformer is None:
            return None
        heights = self._built_ground()[0]
        if heights is None:
            return None
        bounds = (self.terrain_width, self.terrain_depth)
        # #357, the owner's choice: ruined base-game track on disused lines is
        # laid whatever the Railway track switch says; it needs no mod.
        if rail_cfg.RAIL_DISUSED_TRACK == "ruin":
            try:
                self.rail_ruins = disused_ruins(self.rail_features, self.transformer, heights, bounds)
            except Exception:  # noqa: BLE001 - ruins must never cost the map
                logger.warning("Laying the disused-line ruins failed", exc_info=True)
        ruins = self.rail_ruins
        result = {"entities": [], "summary": {}}
        if self.rail_track:
            try:
                result = plan_track(
                    self.rail_features, self.transformer, self.rail_crossings, heights, bounds,
                )
            except Exception:  # noqa: BLE001 - track must never cost the map
                logger.warning("Laying the railway track failed", exc_info=True)
                result = {"failed": True, "entities": [], "summary": {}}
            self.rail_track_result = result
        entities = result["entities"]
        self._keep_clear_sidings(entities)
        portals = result.get("portals") or []
        masts = result.get("masts") or []
        wires = result.get("wires") or []
        if not (entities or portals or masts or wires or ruins):
            return None
        header = (
            "// Railways layer: Rail Enfusion Redux track pieces chained along the\n"
            "// OpenStreetMap main lines (services/rail_track.py, config/rail_track.py,\n"
            "// issue #355). Each is an absolute-Y GenericEntity, angles are\n"
            "// pitch yaw roll; no generator, so nothing rebuilds them. Then the\n"
            "// tunnel portals, catenary masts and wires, then the base-game ruins (#357).\n"
        )
        lines = []
        for n, ent in enumerate(entities):
            x, y, z = ent["coords"]
            label = ent["key"] + (f" ({ent['anchor']})" if ent["anchor"] else "")
            if "siding" in ent:
                label += f" (siding {ent['siding'] + 1})"
            lines.append(self._render_prefab_instance(
                cls=RAIL_PIECE_CLASS, guid=ent["guid"], path=ent["path"],
                coords=(x, y, z),
                inline_comment=f"Rail_{ent['line'] + 1:02d}_{n + 1:04d} | {label} | station {ent['s']:.0f} m",
                extra_lines=[f" angles {ent['pitch']:.3f} {ent['yaw']:.3f} 0"],
            ).rstrip("\n"))
        from config.rail_track import RAIL_MAST, RAIL_PORTAL, RAIL_WIRE_CABLE_ID_BASE, RAIL_WIRE_MATERIAL
        from services.powerline_writer import wire_entity_text

        for prop, items, label in ((RAIL_PORTAL, portals, "Portal"), (RAIL_MAST, masts, "Mast")):
            for n, ent in enumerate(items):
                x, y, z = ent["coords"]
                if prop.relative_y:
                    y -= ent["ground"]
                lines.append(self._render_prefab_instance(
                    cls=prop.cls, guid=prop.guid, path=prop.path, coords=(x, y, z),
                    inline_comment=f"{label}_{ent['line'] + 1:02d}_{n + 1:04d} | station {ent['s']:.0f} m",
                    extra_lines=[f" angleY {ent['yaw']:.3f}"],
                ).rstrip("\n"))
        for n, ent in enumerate(ruins):
            lines.append(self._render_prefab_instance(
                cls=ent["cls"], guid=ent["guid"], path=ent["path"], coords=ent["coords"],
                inline_comment=f"Ruin_{ent['line'] + 1:02d}_{n + 1:04d} | station {ent['s']:.0f} m",
                extra_lines=[f" angles {ent['pitch']:.3f} {ent['yaw']:.3f} 0"],
            ).rstrip("\n"))
        for n, w in enumerate(wires):
            lines.append(wire_entity_text(
                f"Wire_{w['line'] + 1:02d}_{n + 1:04d}", w["coords"], w["cables"],
                span=n, id_base=RAIL_WIRE_CABLE_ID_BASE, material=RAIL_WIRE_MATERIAL))
        self.rail_piece_count = len(entities)
        self.rer_entity_count = len(entities) + len(portals) + len(masts) + len(wires)
        return header + "\n".join(lines) + "\n"

    def _keep_clear_sidings(self, entities: list[dict]) -> None:
        """Trees and poles keep off the sidings as laid (#360): a siding may
        lie metres off its OSM line, which is all ``_keep_clear_railways``
        knows of."""
        from config.railways import RAIL_CLEARANCE_YARD_M

        runs: dict = {}
        for e in entities:
            if "siding" in e:
                runs.setdefault(e["siding"], []).append(e)
        if not runs:
            return
        try:
            from shapely.geometry import LineString

            for run in runs.values():
                pts = [(run[0]["start3"][0], run[0]["start3"][2])] + [(e["end3"][0], e["end3"][2]) for e in run]
                self._keep_clear(LineString(pts).buffer(RAIL_CLEARANCE_YARD_M))
        except Exception:  # noqa: BLE001 - the trees are planted all the same
            logger.warning("Could not keep the trees off the sidings", exc_info=True)

    def _barrier_roads(self) -> list:
        """``(LineString, half width)`` per road as built (#389), in terrain
        metres: the carriageway is as wide as the generator builds it or as
        OSM says, whichever is wider, as the trees reckon it (#308)."""
        from shapely.geometry import LineString

        def half(road: dict) -> float:
            return max(
                float(road.get("width_m") or 4.0),
                float(road.get("built_width_m") or 0.0),
            ) / 2.0

        out = []
        for road in (self.road_data or {}).get("roads") or []:
            points = road.get("spline_points") or []
            if len(points) < 2:
                continue
            local = self.transformer.transform_points(points)
            coords = [(p["x"], p["z"]) for p in local]
            if len(coords) < 2:
                continue
            out.append((LineString(coords), half(road)))
        # The road as written is simplified and can run a metre off the OSM
        # line on a bend (Lillehammer, Skoletorget): the built road follows
        # the written spline, so a barrier keeps off that too.
        for road, coords in self._road_lines_written:
            if len(coords) >= 2:
                out.append((LineString(coords), half(road)))
        return out

    def _kept_shapes(self) -> dict:
        """What the barrier, lamp and delineator layers keep of the shapes
        they each worked out again, for this transformer: a building's
        footprint in terrain metres by its lon/lat outline (``local``), and
        what ``_barrier_keep_out`` grows (``grown``, ``ring``, ``shape``).
        The same coordinates give the same shape, so the kept one is it."""
        kept = self.__dict__.get("_barrier_shapes_kept")
        if kept is None or kept[0] is not self.transformer:
            kept = self._barrier_shapes_kept = (
                self.transformer, {"local": {}, "grown": {}, "ring": {}, "shape": {}})
        return kept[1]

    def _forget_kept_shapes(self) -> None:
        """Let go of ``_kept_shapes`` and the joined keep-out once the last
        layer that asks is written (the delineators): the trees are planted
        after it, and a large map has no memory to spare for a footprint per
        building that nobody asks again. Asked again all the same, they are
        worked out again."""
        self.__dict__.pop("_barrier_shapes_kept", None)
        self.__dict__.pop("_barrier_keep_out_join", None)

    @staticmethod
    def _outline_key(geometry):
        """A GeoJSON outline's type and coordinates as a dictionary key, or
        None where they cannot be one (the shape is then worked out as
        before, every time)."""
        def frozen(value):
            return tuple(map(frozen, value)) if isinstance(value, (list, tuple)) else value

        if type(geometry) is not dict or set(geometry) != {"type", "coordinates"}:
            return None
        try:
            key = (geometry["type"], frozen(geometry["coordinates"]))
            hash(key)
        except TypeError:
            return None
        return key

    def _local_footprint(self, geometry):
        """``self._local_polygon(shape(geometry))`` for a building's outline
        (None where that fails), projected once per outline: the barriers'
        keep-out, the lamps and the delineators each projected every
        building of the map."""
        from shapely.geometry import shape

        by_outline = self._kept_shapes()["local"]
        key = self._outline_key(geometry)
        if key is not None and key in by_outline:
            return by_outline[key]
        try:
            local = self._local_polygon(shape(geometry))
        except Exception:  # noqa: BLE001 - one bad footprint costs nothing
            local = None
        if key is not None:
            by_outline[key] = local
        return local

    def _barrier_keep_out(self) -> list:
        """What a barrier never stands on (#389): the placed buildings'
        footprints, standing water (not wetland), the railway beds and the
        bridge decks, each grown by ``BARRIER_KEEP_OFF_M``."""
        from shapely.geometry import Polygon

        from config.barriers import BARRIER_KEEP_OFF_M

        # Six layers ask (the gardens, the industrial fences, the sites, the
        # barriers, the lamps, the delineators), and each time every building
        # was projected and grown again: 6 s a time on a 16 km map. A
        # footprint grown once is kept by the outline it was made from, a
        # box by its ring: the same coordinates give the same shape.
        kept = self._kept_shapes()
        by_outline, by_ring, by_shape = kept["grown"], kept["ring"], kept["shape"]

        def frozen(value):
            return tuple(map(frozen, value)) if isinstance(value, (list, tuple)) else value

        def grown_footprint(geometry):
            local = self._local_footprint(geometry)
            if local is not None and not local.is_empty:
                return local.buffer(BARRIER_KEEP_OFF_M)
            return None

        def grown_shape(geometry, reach):
            """A rail bed or a deck grown by its reach: the same shape (to
            the bit) is the same object every time, so a keep-out with
            nothing new in it is the same list of objects."""
            key = (geometry.wkb, reach)
            grown = by_shape.get(key)
            if grown is None:
                grown = by_shape[key] = geometry.buffer(reach)
            return grown

        out = []
        for building in (self.building_data or {}).get("buildings") or []:
            if not building.get("enfusion_prefab") or not building.get("geometry"):
                continue
            geometry = building["geometry"]
            key = self._outline_key(geometry)
            if key is None:
                grown = grown_footprint(geometry)
            elif (key, BARRIER_KEEP_OFF_M) in by_outline:
                grown = by_outline[key, BARRIER_KEEP_OFF_M]
            else:
                grown = by_outline[key, BARRIER_KEEP_OFF_M] = grown_footprint(geometry)
            if grown is not None:
                out.append(grown)
        # The prefab as placed is not the OSM footprint: its measured box,
        # turned as written (Hamar: a stone wall ran into a barn's base).
        for ring in self._building_boxes:
            try:
                key = (frozen(ring), BARRIER_KEEP_OFF_M)
                grown = by_ring.get(key)
            except TypeError:
                key = grown = None
            if grown is None:
                grown = Polygon(ring).buffer(BARRIER_KEEP_OFF_M)
                if key is not None:
                    by_ring[key] = grown
            out.append(grown)
        self._keep_clear_mapped_water()
        out.extend(g for g in self._water_ground if id(g) not in self._wetland_ids)
        if (self.rail_features or {}).get("features"):
            try:
                from services.railways import keep_clear_lines

                for line, reach in keep_clear_lines(self.rail_features, self.transformer):
                    out.append(grown_shape(line, reach))
            except Exception:  # noqa: BLE001
                logger.warning("Could not keep the barriers off the railways", exc_info=True)
        if self.road_bridges:
            from services.road_bridges import _footprint

            out.extend(
                grown_shape(_footprint(p), BARRIER_KEEP_OFF_M)
                for p in self.road_bridges if p.height_a is not None
            )
        return out

    def _barrier_keep_out_joined(self, keep_out: list):
        """``shapely.union_all(keep_out)``, or None for an empty list.

        The sites, the barriers and the carriageway rails each joined the
        whole map's keep-out (8 s a time on a 16 km map), and while no
        building, water or deck came in between it is the same shapes in the
        same order: ``_barrier_keep_out`` hands out the very same objects.
        Joined once for them; any other list is joined afresh."""
        import shapely

        if not keep_out:
            return None
        key = tuple(map(id, keep_out))
        held = self.__dict__.get("_barrier_keep_out_join")
        if held is None or held[0] != key:
            # The list is held with its union: an id stays a shape's own
            # for as long as the shape lives.
            held = self._barrier_keep_out_join = (key, list(keep_out), shapely.union_all(list(keep_out)))
            # The join leaves more freed memory behind than it holds (#851).
            give_back()
        return held[2]

    def _generate_barriers_layer(self) -> Optional[str]:
        """Fences, walls, retaining walls and guard rails along the OSM
        barriers (#389, ``services.barriers``), or ``None`` when no piece is
        laid. Each run is a PolylineShapeEntity with the vanilla wall
        generator as a child and its pieces built inside it, the form
        Workbench saves a built wall generator in."""
        from services.barriers import plan_barriers

        from config.bar_gates import BAR_GATE_FENCE_CLEAR_M
        from config.barriers import FAMILIES

        self.barrier_result = None
        if self.transformer is None:
            return None
        plan = self._garden_plan_for_map()
        fences = [
            (edge.line, "garden_fence", FAMILIES.get(edge.family), f"garden {edge.key}")
            for edge in (plan.fences if plan is not None else [])
        ]
        # #562: the fences and walls round industrial sites, laid the same way.
        works = self._industrial_fences_for_map()
        fences += [
            (edge.line, "industrial_fence", FAMILIES.get(edge.family), f"works {edge.key}")
            for edge in (works.fences if works is not None else [])
        ]
        fences += self._military_fences()      # plan 5 C
        # #566: the cemetery walls and allotment fences.
        site_plans = self._land_use_site_plans()
        if site_plans:
            from services.land_use_sites import fence_lines

            fences += fence_lines(site_plans)
        has_osm = bool((self.barrier_features or {}).get("features")) or bool(fences)
        carriageways = self._carriageway_roads()
        if not has_osm and not carriageways:
            return None
        heights = self._built_ground()[0]
        if heights is None:
            return None
        keep_out = self._barrier_keep_out()
        result = {"runs": [], "stats": {}}
        if has_osm:
            joined = self._barrier_keep_out_joined(keep_out)
            goals = self._goal_zones()      # #784: no fence through a goal
            if goals:
                import shapely

                joined = shapely.union_all([*goals, *([joined] if joined is not None else [])])
            try:
                result = plan_barriers(
                    self.barrier_features, self.transformer, heights,
                    (self.terrain_width, self.terrain_depth),
                    roads=self._barrier_roads(), keep_out=keep_out + goals,
                    salt=self.map_name, extra=fences, joined_keep_out=joined,
                    gates=(self._bar_gate_ground(BAR_GATE_FENCE_CLEAR_M)
                           + self._edge_barrier_ground(EDGE_BARRIER_OBJECT_CLEAR_M)),   # #893
                )
            except Exception:  # noqa: BLE001 - barriers must never cost the map
                logger.warning("Planning the barriers failed", exc_info=True)
                result = {"failed": True, "runs": [], "stats": {}}
        # #467: guard rails along the outer edges of the dual carriageways.
        if carriageways:
            try:
                rails = self._plan_carriageway_rails(carriageways, heights, keep_out, result["runs"])
                result["runs"] = list(result["runs"]) + rails["runs"]
                result["carriageway"] = rails["stats"]
            except Exception:  # noqa: BLE001 - nor must the rails
                logger.warning("Planning the carriageway guard rails failed", exc_info=True)
                result["carriageway"] = {"failed": True}
        # The sites, the barriers and the rails were the join's readers: it is
        # the whole map's keep-out once more, and its index, to carry no further.
        self.__dict__.pop("_barrier_keep_out_join", None)
        self.barrier_result = result
        runs = result["runs"]
        if not runs:
            return None
        header = (
            "// Barriers layer: fences, walls, retaining walls and guard rails along\n"
            "// the OpenStreetMap barrier ways (services/barriers.py,\n"
            "// config/barriers.py, issue #389), and guard rails along the outer\n"
            "// edges of the dual carriageways (#467). Each is a line with the vanilla\n"
            "// wall generator as a child and its pieces built inside it, laid as the\n"
            "// generator lays them; gaps where a road, path or gate crosses.\n"
            "// GardenFence runs enclose house plots, with a gate towards the road\n"
            "// (services/gardens.py, issue #466). IndustrialFence runs enclose some\n"
            "// industrial sites: a net fence with barbed wire or a wall just outside\n"
            "// the works' asphalt (services/industrial_fences.py, issue #562).\n"
        )
        if any(run.kind in ("cemetery_wall", "allotment_fence") for run in runs):
            header += (
                "// CemeteryWall and AllotmentFence runs enclose the cemeteries and\n"
                "// allotments, with a gate towards the road (services/land_use_sites.py,\n"
                "// issue #566).\n"
            )
        blocks = []
        for run in runs:
            label = "".join(w.capitalize() for w in run.kind.split("_"))
            name = self._namer.make_name(
                label, properties={},
                x_local=run.points[0][0], z_local=run.points[0][2],
            ) if self._namer is not None else f"Barrier_{len(blocks)}"
            blocks.append(self._barrier_block(name, run))
            # #389: no tree stands in a wall or a fence.
            try:
                from shapely.geometry import LineString

                from config.barriers import BARRIER_TREE_CLEARANCE_M

                self._keep_clear(LineString([(p[0], p[2]) for p in run.points]).buffer(
                    BARRIER_TREE_CLEARANCE_M))
            except Exception:  # noqa: BLE001
                logger.warning("Could not keep the trees off a barrier", exc_info=True)
        return header + "\n".join(blocks) + "\n"

    def _barrier_block(self, name: str, run) -> str:
        """One barrier run as layer text (#389)."""
        o = tuple(float(f"{v:.3f}") for v in run.points[0])
        point_defs = "\n".join(
            f"   ShapePoint sp_{j} {{\n"
            f"    Position {x - o[0]:.3f} {y - o[1]:.3f} {z - o[2]:.3f}\n"
            f"   }}"
            for j, (x, y, z) in enumerate(run.points)
        )
        fam = run.family
        children = []
        for piece in run.pieces:
            # Relative to the generator, which sits on the line's first
            # point: the run's frame, printed against the rounded origin.
            px = piece.x + run.points[0][0] - o[0]
            py = piece.y + run.points[0][1] - o[1]
            pz = piece.z + run.points[0][2] - o[2]
            children.append(
                f'    {piece.piece.cls} : "{{{piece.piece.guid}}}{piece.piece.path}" {{\n'
                f"     coords {px:.3f} {py:.3f} {pz:.3f}\n"
                f"     angles {piece.pitch:.3f} {piece.yaw:.3f} 0\n"
                f"    }}"
            )
        source = (str(run.osm_id)                                            # #466, #562, 5 C, #566
                  if str(run.osm_id).startswith(("garden ", "works ", "military ", "cemetery ", "allotments "))
                  else f"osm way {run.osm_id}")
        return (
            f"PolylineShapeEntity {name} {{ // {source} | {run.kind}\n"
            f" coords {o[0]:.3f} {o[1]:.3f} {o[2]:.3f}\n"
            f" Points {{\n{point_defs}\n }}\n"
            f" {{\n"
            f'  WallGeneratorEntity : "{{{fam.generator_guid}}}{fam.generator_path}" {{\n'
            f"   coords 0.000 0.000 0.000\n"
            f"   {{\n" + "\n".join(children) + "\n   }\n"
            f"  }}\n"
            f" }}\n"
            f"}}"
        )

    def lakes_block(self) -> dict:
        """#492: the ``lakes`` block of the metadata and the import manifest:
        the standing-water splines that got a Lake Generator (flat at their
        carved level) and those that got none (no levelled ground under
        them)."""
        from config.lakes import LAKE_GENERATOR_PATH, LAKE_PREFAB_GUIDS
        stats = (self.lake_stats, self.river_area_stats)
        return {
            "generator_entity_class": LAKE_GENERATOR_CLASS,
            "generator_fq": (
                f"{{{LAKE_PREFAB_GUIDS[LAKE_GENERATOR_PATH]}}}{LAKE_GENERATOR_PATH}"
            ),
            "layer": f"Worlds/{self.map_name}_Layers/water.layer",
            "with_generator": int(self.lake_stats.get("with_generator", 0)),
            "without_level": int(self.lake_stats.get("no_level", 0)),
            # #903: the water stands this far under the level its shore was
            # shaped to; stream ends a lake's or a flat river area's sheet
            # reaches out to; ring area taken away because it lay under
            # another Lake Generator's ring.
            "surface_below_level_m": LAKE_SURFACE_BELOW_LEVEL_M,
            "mouths": int(self.lake_stats.get("mouths", 0))
            + int(self.river_area_stats.get("mouths", 0)),
            "overlap_removed_m2": round(
                float(self.lake_stats.get("overlap_m2", 0.0))
                + float(self.river_area_stats.get("overlap_m2", 0.0)), 1,
            ),
            # #906: a Lake Generator builds no water from a spline of more
            # points than this, closing point counted. Rings that had to be
            # written in fewer points than their tongues and grading asked
            # for, stream ends that got no tongue for it, and rings the
            # writer itself had to shorten (0 unless something upstream
            # went wrong).
            "ring_max_points": LAKE_GENERATOR_MAX_WRITTEN_POINTS,
            "rings_fitted": sum(int(d.get("fitted", 0)) for d in stats),
            "mouths_left_out": sum(int(d.get("mouths_left_out", 0)) for d in stats),
            "rings_capped": sum(int(d.get("capped", 0)) for d in stats),
            # #905: a Lake Generator lays exactly its ring's water only
            # when each side of the ring runs strictly one way in x. So a
            # sheet is written as pieces that do, one spline and one Lake
            # Generator a piece: `splines` of them in all (lakes and river
            # areas; `with_generator` still counts the sheets), from
            # `rings_split` sheets that needed a cut. `points_parted` ring
            # points were moved a centimetre in x off a neighbour's x, and
            # `pieces_turning` pieces still turn back in x because no cut
            # was found (0 unless something went wrong).
            "splines": sum(int(d.get("splines", 0)) for d in stats),
            "rings_split": sum(int(d.get("split", 0)) for d in stats),
            "points_parted": sum(int(d.get("parted", 0)) for d in stats),
            "pieces_turning": sum(int(d.get("turning", 0)) for d in stats),
            # #911: a Lake Generator lays water twice, and outside its
            # ring, where the ring has a hollow corner; dark triangles
            # then show on the lake from some views. So the pieces have
            # none. `pieces_hollow` pieces have one all the same (0 unless
            # a ring could not be cut that way).
            "pieces_hollow": sum(int(d.get("hollow", 0)) for d in stats),
        }

    def _industrial_sites_block(self, runs) -> dict:
        """#562: the industrial sites, how many were chosen, and how many
        have a line laid, by wall family."""
        if self._industrial_plan is None:
            return {}
        counts = self._industrial_plan.counts()
        laid = {str(run.osm_id): run.family.key for run in runs if run.kind == "industrial_fence"}
        families: dict[str, int] = {}
        for family in laid.values():
            families[family] = families.get(family, 0) + 1
        counts["fenced"], counts["families"] = len(laid), families
        return counts

    def rivers_block(self) -> dict:
        """#569: the ``rivers`` block of the metadata and the import
        manifest: the wet stretches written with a RiverEntity, what the
        plan found, and the river areas given a Lake Generator."""
        from config.rivers import (
            RIVER_GENERATOR_CLASS,
            RIVER_GENERATOR_PATH,
            RIVER_PREFAB_GUIDS,
        )

        plan = self.river_plan_stats or {}
        return {
            "generator_entity_class": RIVER_GENERATOR_CLASS,
            "generator_fq": (
                f"{{{RIVER_PREFAB_GUIDS[RIVER_GENERATOR_PATH]}}}{RIVER_GENERATOR_PATH}"
            ),
            "layer": f"Worlds/{self.map_name}_Layers/water.layer",
            "planned": self.river_stretches is not None,
            "with_water": int(self.river_stats.get("with_water", 0)),
            "wet_km": float(plan.get("wet_km", 0.0)),
            "lines": int(plan.get("lines", 0)),
            "lines_wet": int(plan.get("lines_wet", 0)),
            "lines_dry_type": int(plan.get("lines_dry_type", 0)),
            "lines_intermittent": int(plan.get("lines_intermittent", 0)),
            "dry_km": dict(plan.get("dry_km") or {}),
            "short_stretches_dropped": int(plan.get("short_stretches_dropped", 0)),
            "areas_with_generator": int(self.river_area_stats.get("with_generator", 0)),
            "areas_without_level": int(self.river_area_stats.get("no_level", 0)),
            # #633: flat areas whose shore does not hold their water (no
            # generator; they are counted in areas_without_level too).
            "areas_not_contained": int(self.river_area_stats.get("not_contained", 0)),
            # Step 2: water across sloping river areas, a width per point.
            "across_areas": int(self.river_stats.get("across_areas", 0)),
            "area_km": float(plan.get("area_km", 0.0)),
            "area_max_width_m": float(plan.get("area_max_width_m", 0.0)),
            # #628: where a barrier in the ground higher than the carve cuts
            # bars a line (local x, z and the rise): dry there, worth a look.
            "barriers": list(plan.get("barriers") or []),
        }

    def barriers_block(self) -> dict:
        """The ``barriers`` block of the metadata and the import manifest."""
        result = self.barrier_result or {}
        stats = dict(result.get("stats") or {})
        runs = result.get("runs") or []
        families: dict[str, int] = {}
        for run in runs:
            families[run.family.key] = families.get(run.family.key, 0) + len(run.pieces)
        cw = dict(result.get("carriageway") or {})
        return {
            "failed": bool(result.get("failed")),
            "runs": len(runs),
            "pieces": sum(len(r.pieces) for r in runs),
            "families": families,
            "stats": stats,
            # #562: the industrial sites and how many got a fence or wall
            # (counted from the lines laid, not from those planned).
            "industrial_sites": self._industrial_sites_block(runs),
            # #467: the guard rails along the dual carriageways.
            "carriageway_rails": {
                "failed": bool(cw.get("failed")),
                "carriageways": int(cw.get("carriageways") or 0),
                "runs": int(cw.get("runs") or 0),
                "pieces": int(cw.get("pieces") or 0),
                "length_m": float(cw.get("length_m") or 0.0),
                "cut_by_junctions": int(cw.get("cut_by_junctions") or 0),
                "cut_by_decks": int(cw.get("cut_by_decks") or 0),
                "cut_by_osm_rails": int(cw.get("cut_by_osm_rails") or 0),
            },
        }

    # ------------------------------------------------------------------
    # #467: street lights, yard lights, guard rails along dual carriageways
    # ------------------------------------------------------------------

    def _road_tag(self, road: dict, key: str) -> str:
        """An OSM tag of a written road (#467), from the ways it was built
        from: ``lit`` is ``yes`` when any way says so and ``no`` when every
        one does; ``oneway`` holds when every way says the same."""
        ids = [i for i in (road.get("osm_ids") or [road.get("osm_id")]) if i is not None]
        values = [str((self.road_tags.get(i) or self.road_tags.get(str(i)) or {}).get(key) or "")
                  for i in ids]
        if not values:
            return ""
        if key == "lit":
            if "yes" in values:
                return "yes"
            return "no" if all(v == "no" for v in values) else ""
        return values[0] if all(v == values[0] for v in values) else ""

    def _written_roads(self) -> list[tuple[dict, list[tuple[float, float]], float]]:
        """``(road, centre line as written, half built width)`` per road,
        in terrain metres: what Workbench builds (#389's reckoning of the
        width)."""
        out = []
        for road, coords in self._road_lines_written:
            if len(coords) < 2:
                continue
            half = max(float(road.get("width_m") or 4.0), float(road.get("built_width_m") or 0.0)) / 2.0
            out.append((road, coords, half))
        return out

    def _carriageway_roads(self) -> list:
        """The roads that may be a dual carriageway's (#467), as
        ``services.barriers.CarriagewayRoad``."""
        from shapely.geometry import LineString

        from services.barriers import CarriagewayRoad, is_carriageway_candidate

        out = []
        for road, coords, half in self._written_roads():
            if road.get("is_tunnel"):
                continue
            cw = CarriagewayRoad(LineString(coords), half, road.get("highway_type") or "",
                                 self._road_tag(road, "oneway"), road.get("osm_id"))
            if is_carriageway_candidate(cw):
                out.append(cw)
        return out

    def _plan_carriageway_rails(self, carriageways: list, heights, keep_out: list, osm_runs: list) -> dict:
        from shapely.geometry import LineString

        from services.barriers import plan_carriageway_rails

        all_roads = [(LineString(coords), half, road.get("highway_type") or "")
                     for road, coords, half in self._written_roads()]
        decks = []
        if self.road_bridges:
            from services.road_bridges import _footprint

            decks = [_footprint(p) for p in self.road_bridges if p.height_a is not None]
        osm_rails = [LineString([(p[0], p[2]) for p in r.points]) for r in osm_runs
                     if r.kind == "guard_rail" and len(r.points) >= 2]
        return plan_carriageway_rails(
            carriageways, heights, (self.terrain_width, self.terrain_depth),
            all_roads=all_roads, keep_out=keep_out, decks=decks, osm_rails=osm_rails,
            salt=self.map_name, joined_keep_out=self._barrier_keep_out_joined(keep_out),
        )

    def _light_inputs(self) -> tuple[list, list, list, list]:
        """Roads, buildings, land use and what no lamp stands on, for
        ``services.street_lights`` (#467), in terrain metres."""
        from shapely.geometry import LineString, Point, Polygon, shape

        from config.street_lights import (
            LAMP_BARRIER_CLEAR_M, LAMP_BUILDING_CLEAR_M, LAMP_DECK_CLEAR_M, LAMP_POLE_CLEAR_M,
        )
        from services.street_lights import LightBuilding, LightRoad

        roads = [
            LightRoad(LineString(coords), half, road.get("highway_type") or "",
                      self._road_tag(road, "lit"), self._road_tag(road, "oneway"),
                      road.get("osm_id"), bool(road.get("is_tunnel")))
            for road, coords, half in self._written_roads()
        ]
        buildings = []
        for b in (self.building_data or {}).get("buildings") or []:
            if not b.get("enfusion_prefab") or not b.get("geometry"):
                continue
            local = self._local_footprint(b["geometry"])
            if local is None or local.is_empty:
                continue
            if local.geom_type != "Polygon":
                local = max(getattr(local, "geoms", [local]), key=lambda g: g.area)
            buildings.append(LightBuilding(
                local, str(b.get("building_type") or ""), str(b.get("lm_purpose") or ""),
                float(b.get("footprint_area_m2") or local.area)))
        land_use = []
        for f in (self.land_use_features or {}).get("features") or []:
            props = f.get("properties") or {}
            kind = props.get("type") or props.get("landuse") or ""
            if not kind or not f.get("geometry"):
                continue
            try:
                local = self._local_polygon(shape(f["geometry"]))
            except Exception:  # noqa: BLE001
                local = None
            if local is not None and not local.is_empty:
                land_use.append((local, kind))
        keep_out = [b.poly.buffer(LAMP_BUILDING_CLEAR_M) for b in buildings]
        keep_out += [Polygon(ring).buffer(LAMP_BUILDING_CLEAR_M) for ring in self._building_boxes]
        for run in (self.barrier_result or {}).get("runs") or []:
            if len(run.points) >= 2:
                keep_out.append(LineString([(p[0], p[2]) for p in run.points]).buffer(LAMP_BARRIER_CLEAR_M))
        for pole in (self.power_result or {}).get("poles") or []:
            x, _, z = pole["coords"]
            keep_out.append(Point(x, z).buffer(LAMP_POLE_CLEAR_M))
        if self.road_bridges:
            from services.road_bridges import _footprint

            keep_out += [_footprint(p).buffer(LAMP_DECK_CLEAR_M)
                         for p in self.road_bridges if p.height_a is not None]
        # Standing water, the railway beds and the decks, as the barriers
        # keep off them.
        keep_out += self._barrier_keep_out()
        # #784: the football pitches with goals.
        keep_out += [plan.area for plan in self._land_use_site_plans() if plan.of_kind("goal")]
        # #567: the bus sheds and signs, and the other roadside landmarks.
        keep_out += [g.buffer(LAMP_BUILDING_CLEAR_M) for g in self._landmark_roadside]
        keep_out += self._bar_gate_ground(LAMP_BARRIER_CLEAR_M)      # #765
        keep_out += self._edge_barrier_ground(EDGE_BARRIER_OBJECT_CLEAR_M)   # #893
        return roads, buildings, land_use, keep_out

    def _generate_lights_layer(self) -> Optional[str]:
        """Street lights where the houses are and a light on each farm's
        yard (#467, ``services.street_lights``), or ``None`` when no lamp is
        placed. Every lamp is a RELATIVE_Y base-game ``GenericEntity``
        written at y 0 with ``angleY``, its arm over the road (or the
        yard)."""
        self.light_result = None
        if self.transformer is None or not self._road_lines_written:
            return None
        from config.street_lights import LAMP_TREE_CLEARANCE_M
        from services.street_lights import plan_lights

        try:
            roads, buildings, land_use, keep_out = self._light_inputs()
            result = plan_lights(roads, buildings, land_use, keep_out,
                                 (self.terrain_width, self.terrain_depth))
        except Exception:  # noqa: BLE001 - lights must never cost the map
            logger.warning("Planning the street lights failed", exc_info=True)
            self.light_result = {"failed": True, "lamps": [], "stats": {}}
            return None
        self.light_result = result
        lamps = result["lamps"]
        if not lamps:
            return None
        header = (
            "// Lights layer: street lights along the streets with houses and in\n"
            "// villages, and a light on each farm's yard (services/street_lights.py,\n"
            "// config/street_lights.py, issue #467). Base-game lamps, RELATIVE_Y\n"
            "// (y = height above the ground) and turned with angleY, the arm over\n"
            "// the road. No generator: nothing rebuilds or moves them.\n"
        )
        lines = []
        from shapely.geometry import Point

        for n, lamp in enumerate(lamps):
            label = (f"Lamp_{n + 1:05d} | {lamp.kind} | {lamp.prefab.key}"
                     + (f" | osm way {lamp.osm_id}" if lamp.osm_id is not None else ""))
            lines.append(self._render_prefab_instance(
                cls=lamp.prefab.cls, guid=lamp.prefab.guid, path=lamp.prefab.path,
                coords=(lamp.x, 0.0, lamp.z), inline_comment=label,
                extra_lines=[f" angleY {lamp.yaw:.3f}"],
            ).rstrip("\n"))
            self._keep_clear(Point(lamp.x, lamp.z).buffer(LAMP_TREE_CLEARANCE_M))
        return header + "\n".join(lines) + "\n"

    def lights_block(self) -> dict:
        """The ``street_lights`` block of the metadata and the import
        manifest (#467)."""
        result = self.light_result or {}
        stats = dict(result.get("stats") or {})
        lamps = result.get("lamps") or []
        return {
            "failed": bool(result.get("failed")),
            "lamps": len(lamps),
            "street_lamps": sum(1 for lamp in lamps if lamp.kind == "street"),
            "yard_lamps": sum(1 for lamp in lamps if lamp.kind == "yard"),
            "stats": stats,
        }

    # ------------------------------------------------------------------
    # #590: white edge posts along the major roads
    # ------------------------------------------------------------------

    def _delineator_inputs(self) -> tuple[list, list]:
        """Every written road and what no edge post stands on, for
        ``services.road_delineators`` (#590), in terrain metres: the
        lamps' keep-out (buildings, barriers, poles, decks, water, railway
        beds, roadside landmarks), the decks and tunnel mouths grown to
        their clear distance, the guard rails and the lamps placed."""
        from shapely.geometry import LineString, Point, Polygon

        from config.road_delineators import (
            DELINEATOR_BUILDING_CLEAR_M, DELINEATOR_DECK_CLEAR_M, DELINEATOR_LAMP_CLEAR_M,
            DELINEATOR_POLE_CLEAR_M, DELINEATOR_RAIL_CLEAR_M, DELINEATOR_TUNNEL_CLEAR_M,
        )
        from services.road_delineators import DelineatorRoad

        roads = []
        for road, coords, half in self._written_roads():
            roads.append(DelineatorRoad(
                LineString(coords), half, road.get("highway_type") or "",
                self._road_tag(road, "lit"), self._road_tag(road, "oneway"),
                road.get("osm_id"), bool(road.get("is_tunnel")),
                bridge=bool(road.get("is_bridge")),
                motorroad=self._road_tag(road, "motorroad"),
                ref=self._road_tag(road, "ref"),
            ))
        keep_out = []
        for b in (self.building_data or {}).get("buildings") or []:
            if not b.get("enfusion_prefab") or not b.get("geometry"):
                continue
            local = self._local_footprint(b["geometry"])
            if local is not None and not local.is_empty:
                keep_out.append(local.buffer(DELINEATOR_BUILDING_CLEAR_M))
        keep_out += [Polygon(ring).buffer(DELINEATOR_BUILDING_CLEAR_M) for ring in self._building_boxes]
        # A guard rail has its own reflectors: no post along it, OSM's or
        # the carriageway rails the generator lays (#467; owner, #603).
        for run in (self.barrier_result or {}).get("runs") or []:
            if len(run.points) >= 2:
                keep_out.append(LineString([(p[0], p[2]) for p in run.points])
                                .buffer(DELINEATOR_RAIL_CLEAR_M))
        for pole in (self.power_result or {}).get("poles") or []:
            x, _, z = pole["coords"]
            keep_out.append(Point(x, z).buffer(DELINEATOR_POLE_CLEAR_M))
        for lamp in (self.light_result or {}).get("lamps") or []:
            keep_out.append(Point(lamp.x, lamp.z).buffer(DELINEATOR_LAMP_CLEAR_M))
        if self.road_bridges:
            from services.road_bridges import _footprint

            keep_out += [_footprint(p).buffer(DELINEATOR_DECK_CLEAR_M)
                         for p in self.road_bridges if p.height_a is not None]
        # A tunnel's mouths: the ends of every tunnel way.
        for road in roads:
            if road.tunnel and len(road.line.coords) >= 2:
                for end in (road.line.coords[0], road.line.coords[-1]):
                    keep_out.append(Point(end).buffer(road.half + DELINEATOR_TUNNEL_CLEAR_M))
        # Standing water, the railway beds and the decks, as the barriers
        # keep off them; the bus sheds, signs and other roadside landmarks.
        keep_out += self._barrier_keep_out()
        keep_out += [g.buffer(DELINEATOR_BUILDING_CLEAR_M) for g in self._landmark_roadside]
        keep_out += self._bar_gate_ground(DELINEATOR_RAIL_CLEAR_M)   # #765
        keep_out += self._edge_barrier_ground(EDGE_BARRIER_OBJECT_CLEAR_M)   # #893
        self._forget_kept_shapes()          # the last layer to ask
        return roads, keep_out

    def _generate_delineators_layer(self) -> Optional[str]:
        """White edge posts along the motorways, trunk and primary roads
        (#590, ``services.road_delineators``), or ``None`` when no post is
        placed. Each is the base-game ``PlasticVergePost_01``, absolute Y
        (the built ground's height), turned with ``angleY``."""
        self.delineator_result = None
        if self.transformer is None or not self._road_lines_written:
            self._forget_kept_shapes()
            return None
        from config.road_delineators import (
            DELINEATOR_NUMBERED_COUNTRIES, DELINEATOR_PREFAB, DELINEATOR_TREE_CLEARANCE_M,
        )
        from services.road_delineators import plan_delineators, wants_posts

        try:
            roads, keep_out = self._delineator_inputs()
            # #603: on a Swedish map every numbered road, too.
            by_number = bool(DELINEATOR_NUMBERED_COUNTRIES & {c.upper() for c in self.country_codes})
            if not any(wants_posts(r, by_number) for r in roads):
                self.delineator_result = {"posts": [], "stats": {}}
                return None
            result = plan_delineators(roads, keep_out, (self.terrain_width, self.terrain_depth),
                                      by_number=by_number)
        except Exception:  # noqa: BLE001 - edge posts must never cost the map
            logger.warning("Planning the edge posts failed", exc_info=True)
            self.delineator_result = {"failed": True, "posts": [], "stats": {}}
            self._forget_kept_shapes()
            return None
        posts = result["posts"]
        heights = None
        if posts and not DELINEATOR_PREFAB.relative_y:
            heights = self._built_ground()[0]
            if heights is None:
                logger.warning("No built ground: the edge posts (absolute Y) are left out")
                result["stats"]["no_ground"] = len(posts)
                posts = []
        lines = []
        kept = []
        from shapely.geometry import Point

        for post in posts:
            y = 0.0
            if heights is not None:
                y = float(heights.at(np.array([post.x]), np.array([post.z]))[0])
                if not math.isfinite(y):
                    continue
            kept.append(post)
            label = (f"EdgePost_{len(kept):05d}"
                     + (f" | osm way {post.osm_id}" if post.osm_id is not None else "")
                     + (" | left" if post.side > 0 else " | right"))
            lines.append(self._render_prefab_instance(
                cls=post.prefab.cls, guid=post.prefab.guid, path=post.prefab.path,
                coords=(post.x, y, post.z), inline_comment=label,
                extra_lines=[f" angleY {post.yaw:.3f}"],
            ).rstrip("\n"))
            self._keep_clear(Point(post.x, post.z).buffer(DELINEATOR_TREE_CLEARANCE_M))
        result["posts"] = kept
        self.delineator_result = result
        if not kept:
            return None
        header = (
            "// Delineators layer: white edge posts along the motorways, trunk and\n"
            "// primary roads and, on a Swedish map, every numbered road\n"
            "// (services/road_delineators.py, config/road_delineators.py,\n"
            "// issues #590, #603). Base-game PlasticVergePost_01, absolute Y (the\n"
            "// ground's\n"
            "// height) and turned with angleY. No generator: nothing rebuilds them.\n"
        )
        return header + "\n".join(lines) + "\n"

    def delineators_block(self) -> dict:
        """The ``road_delineators`` block of the metadata and the import
        manifest (#590)."""
        result = self.delineator_result or {}
        posts = result.get("posts") or []
        return {
            "failed": bool(result.get("failed")),
            "posts": len(posts),
            "stats": dict(result.get("stats") or {}),
        }

    def _generate_powerlines_layer(self) -> Optional[str]:
        """Base-game poles and wires along the OSM power lines (#361,
        ``services.power_lines``), or ``None`` when nothing is placed (power
        lines off, none on the map, no ground). A pole is a RELATIVE_Y
        ``SCR_PowerPole`` written at y 0 with ``angleY``; a wire is the
        vanilla ``Powerline.et`` at its first pole, cables relative to it.
        Nothing here is a generator, so nothing rebuilds or moves them. The
        lines' corridors are added to the clear ground, so no tree is
        planted under the wires."""
        from config.power_lines import CABLE_ID_BASE
        from services.power_lines import plan_power
        from services.powerline_writer import wire_entity_text

        self.power_result = None
        if not self.power_lines or not (self.power_features or {}).get("features"):
            return None
        if self.transformer is None:
            return None
        heights = self._built_ground()[0]
        if heights is None:
            return None
        # What a pole must not stand on: roads, buildings and lakes as their
        # layers were written, the railways' beds, and the mapped water.
        self._keep_clear_mapped_water()
        self._keep_clear_railways()
        self._keep_clear_aprons()
        water_ids = {id(g) for g in self._water_ground}
        keep_out = [g for g in self._clear_ground if id(g) not in water_ids]
        water = [g for g in self._water_ground if id(g) not in self._wetland_ids]
        from config.land_use_sites import GOAL_POLE_CLEARANCE_M

        keep_out += [zone.buffer(GOAL_POLE_CLEARANCE_M) for zone in self._goal_zones()]
        try:
            result = plan_power(
                self.power_features, self.transformer, heights,
                (self.terrain_width, self.terrain_depth), keep_out=keep_out, water=water,
            )
            if self.power_feeders:
                result = self._plan_with_feeders(result, heights, keep_out, water)
        except Exception:  # noqa: BLE001 - power lines must never cost the map
            logger.warning("Planning the power lines failed", exc_info=True)
            self.power_result = {"failed": True, "poles": [], "wires": [], "corridors": [], "stats": {}}
            return None
        self.power_result = result
        corridor_area = 0.0
        if result["corridors"]:
            try:
                from shapely.ops import unary_union

                cuts = [line.buffer(half) for line, half in result["corridors"]]
                for cut in cuts:
                    self._keep_clear(cut)
                # #480: the shrubs at a pole's foot stand in its corridor.
                self._power_corridor_ids = {id(cut) for cut in cuts}
                # #636: a line's cut is dressed where it crosses forest.
                self._power_line_cut_ids = {
                    id(cut) for cut, (geom, _) in zip(cuts, result["corridors"])
                    if geom.geom_type == "LineString"
                }
                corridor_area = unary_union(cuts).area
            except Exception:  # noqa: BLE001
                logger.warning("Could not record the power line corridors", exc_info=True)
        result["stats"]["corridor_ha"] = round(corridor_area / 1e4, 2)
        poles, wires = result["poles"], result["wires"]
        if not poles:
            return None
        header = (
            "// Power lines layer: base-game poles and wires along the OpenStreetMap\n"
            "// power lines (services/power_lines.py, config/power_lines.py, issue #361).\n"
            "// Poles are RELATIVE_Y (y = height above the ground) and turned with\n"
            "// angleY; each wire is the vanilla Powerline.et at its first pole, its\n"
            "// cables running slot to slot. No generator: nothing rebuilds them.\n"
        )
        lines = []
        n_pole = n_station = 0
        for pole in poles:
            prefab = pole["prefab"]
            x, _, z = pole["coords"]
            if pole.get("station"):
                # A substation's kiosk or 110 kV yard (#369), also RELATIVE_Y.
                n_station += 1
                label = f"Substation_{n_station:03d} | {prefab.key} | {pole['family']}"
            else:
                n_pole += 1
                label = (f"Pole_{n_pole:05d} | {pole['family']}"
                         + (f" | {prefab.key}" if prefab.cls == "SCR_JunctionPowerPole" or prefab.key == "TransformerSubstation_01" else "")
                         + (" | OSM support" if pole["mapped"] else ""))
            lines.append(self._render_prefab_instance(
                cls=prefab.cls, guid=prefab.guid, path=prefab.path, coords=(x, 0.0, z),
                inline_comment=label,
                extra_lines=[f" angleY {pole['yaw']:.3f}"],
            ).rstrip("\n"))
        for n, w in enumerate(wires):
            lines.append(wire_entity_text(
                f"Wire_{n + 1:05d} | {w['family']} | {w['span_m']:.0f} m",
                w["coords"], w["cables"], span=n, id_base=CABLE_ID_BASE, material=w["material"]))
        return header + "\n".join(lines) + "\n"

    def _feeder_inputs(self) -> tuple[list, list]:
        """Roads ``(coords, highway type, half built width)`` and building
        centres, in terrain metres, for the feeders (#369)."""
        roads, buildings = [], []
        w, d = self.terrain_width, self.terrain_depth
        for road in (self.road_data or {}).get("roads") or []:
            pts = road.get("spline_points") or []
            # No feeder follows a bridge (its poles would stand in the water)
            # or a tunnel (over the hill instead).
            if len(pts) < 2 or road.get("is_bridge") or road.get("is_tunnel"):
                continue
            local = [self.transformer.wgs84_to_local(p["x"], p["y"]) for p in pts]
            half = float(road.get("built_width_m") or road.get("width_m") or 4.0) / 2.0
            roads.append(([(float(x), float(z)) for x, z in local], road.get("highway_type", ""), half))
        for b in (self.building_data or {}).get("buildings") or []:
            c = b.get("center")
            if not c or len(c) < 2:
                continue
            x, z = self.transformer.wgs84_to_local(float(c[0]), float(c[1]))
            if 0.0 <= x <= w and 0.0 <= z <= d:
                buildings.append((float(x), float(z)))
        return roads, buildings

    def _plan_with_feeders(self, result: dict, heights, keep_out, water) -> dict:
        """Plan again with the invented feeders (#369) when any village
        gets one; ``stats.feeders`` says what was done either way."""
        from services.power_feeders import plan_feeders
        from services.power_lines import plan_power

        roads, buildings = self._feeder_inputs()
        ways, fstats = plan_feeders(result, roads, buildings)
        if ways:
            result = plan_power(
                self.power_features, self.transformer, heights,
                (self.terrain_width, self.terrain_depth), keep_out=keep_out, water=water,
                extra_ways=ways,
            )
        result["stats"]["feeders"] = fstats
        return result

    def power_lines_block(self) -> dict:
        """The numbers of the power lines written (#361): the ``poles``,
        ``wires``, ``lines`` and ``gaps`` of the ``powerlines`` block."""
        result = self.power_result or {}
        stats = dict(result.get("stats") or {})
        if result.get("failed"):
            return {"failed": True}
        return {
            "lines": {
                "count": stats.get("lines", 0),
                "transmission_km": (stats.get("km") or {}).get("transmission", 0.0),
                "distribution_km": (stats.get("km") or {}).get("distribution", 0.0),
                "lv_km": (stats.get("km") or {}).get("lv", 0.0),
                "by_family": stats.get("by_family", {}),
            },
            "poles": {k: stats.get(k, 0) for k in (
                "placed", "from_osm", "filled", "moved", "dropped", "blocked_kept",
                "clearance_poles", "shared")},
            "wires": {
                "spans": stats.get("spans", 0),
                "cables": stats.get("cables", 0),
                "longest_span_m": stats.get("longest_span_m", 0.0),
            },
            "corridor_ha": stats.get("corridor_ha", 0.0),
            "gaps": stats.get("gaps", {"water": 0, "ground_clearance": 0, "too_long": 0}),
            # Step 2 (#369).
            "substations": stats.get("substations", {}),
            "transformers_mapped": stats.get("transformers_mapped", 0),
            "junctions": stats.get("junctions", {}),
            "step_downs": stats.get("step_downs", {}),
            "feeders": stats.get("feeders") or {"option": "off"},
            # Step 3 (#370): per national source, km it had and filled.
            "national": stats.get("national", {}),
        }

    def rail_track_block(self) -> dict:
        """The ``track`` part of the ``railways`` block (#355 step 2): the
        numbers and every piece written, in chain order."""
        from config.rail_track import RER_ADDON_GUID, RER_MEASURED_VERSION

        result = self.rail_track_result or {"entities": [], "summary": {}}
        summary = dict(result.get("summary") or {})
        block = {
            "enabled": bool(self.rail_track),
            "addon_guid": RER_ADDON_GUID,
            "measured_version": RER_MEASURED_VERSION,
            "pieces": len(result.get("entities") or []),
            "track_km": summary.get("track_km", 0.0),
            "lines": summary.get("lines", 0),
            "level_crossings": summary.get("level_crossings", {"on_main_lines": 0, "laid": 0}),
            "bridges": summary.get("bridges", {"on_main_lines": 0, "spans_laid": 0}),
        }
        if result.get("failed"):
            block["failed"] = True
        # #357: every Rail Enfusion Redux object written (pieces, portals,
        # masts, wires); the dependency hangs on this, not on pieces alone.
        block["rer_objects"] = int(getattr(self, "rer_entity_count", 0) or 0)
        for key in ("line_km", "by_piece", "tunnels", "tunnels_straight", "tunnels_curved",
                    "double_track_pieces_dropped", "gaps",
                    "error_m", "pieces_off_terrain", "pieces_too_steep", "pieces_off_ground",
                    "base_vs_ground_p95_m", "base_vs_ground_max_m", "portals", "catenary", "sidings"):
            if key in summary:
                block[key] = summary[key]
        block["chain"] = [
            {
                "piece": e["key"], "line": e["line"], "station_m": e["s"],
                "x": round(e["coords"][0], 3), "y": round(e["coords"][1], 3),
                "z": round(e["coords"][2], 3), "yaw": e["yaw"], "pitch": e["pitch"],
                "error_m": e["error_m"], **({"anchor": e["anchor"]} if e["anchor"] else {}),
                **({"siding": e["siding"]} if "siding" in e else {}),
            }
            for e in result.get("entities") or []
        ]
        return block

    def _generate_buildings_layer(self) -> str:
        """
        Emit one entity per extracted building.

        Two emission modes per building, decided by whether
        ``config.buildings.KNOWN_BUILDING_PREFABS`` has a verified Enfusion
        prefab path for the building's category:

        * **Validated prefab** → emit a positioned prefab instance in the
          same ``<Class> : "{guid}path/to/prefab.et" { coords X Y Z }`` form
          the managers layer uses, via ``_render_prefab_instance``.

          Until v1.15.3 this emitted ``${<addon GUID>}<path>`` instead. That
          form does not resolve in a ``.layer`` — Workbench loads the world,
          creates no entity, and logs nothing — so every building of every
          generated map was silently dropped (issue #198; a 7.9 km test lost
          all 5,991). The GUID must be the ``.et`` file's own resource GUID
          and an entity class is required; see ``config.buildings``
          ``BUILDING_PREFAB_GUIDS`` for the values and their provenance.
        * **No validated prefab** (the default until the user confirms paths
          for a stock Reforger install) → emit a closed-spline footprint
          marker on the building's exterior ring. The user sees the actual
          building outline in the World Editor and drags a prefab onto it.

        Buildings whose centroid falls inside the asphalt-road exclusion
        zone (half road width + 1.5 m safety) are dropped (audit task L12)
        — placing buildings on top of a generated road would produce visible
        Z-fighting and block traffic.
        """
        header = (
            "// Buildings layer — one positioned prefab instance per OSM building.\n"
            "// Each entity is a `<Class> : \"{GUID}<path>.et\"` prefab\n"
            "// instance built from config/buildings.py:\n"
            "//   KNOWN_BUILDING_PREFABS (category -> path)\n"
            "//   BUILDING_SIZE_CLASSES  (category -> prefabs by footprint size)\n"
            "//   BUILDING_PREFAB_GUIDS  (path -> per-file resource GUID)\n"
            "//   BUILDING_PREFAB_CLASS  (path -> entity class)\n"
            "//   BUILDING_PREFAB_ADDON  (path -> Workshop addon, when the prefab\n"
            "//     is not the base game's; that addon is then a dependency in\n"
            "//     addon.gproj and must be installed before the project opens)\n"
            "// and is rotated by `angles 0 <yaw> 0` (a compass bearing) so the\n"
            "// prefab's own long axis lies along the long side of the OSM\n"
            "// footprint's oriented bounding box, with the prefab's box\n"
            "// centre (not its origin) on the footprint centroid. `coords` Y\n"
            "// is 0 for a RELATIVE_Y prefab (the engine reads it as a height\n"
            "// above the terrain) and the terrain altitude for an absolute\n"
            "// one: BUILDING_PREFAB_RELATIVE_Y, issue #306. A house whose\n"
            "// door has no steps is set that much lower, until its sill is\n"
            "// a step up (BUILDING_PREFAB_SINK_M, #541), and a house with a\n"
            "// measured entrance takes the half turn that faces it to its\n"
            "// road (#542). Buildings\n"
            "// with an uncatalogued category are logged and skipped (the\n"
            "// previous spline-footprint fallback was removed in v1.4.6\n"
            "// because nested-child syntax inside SplineShapeEntity has\n"
            "// hung Workbench at 4% on world load — see issue #85).\n"
            "// Buildings overlapping asphalt roads are dropped (L12).\n"
            + (
                "// RUINS ONLY (#883): each building is written as its ruin, the\n"
                "// prefab the game leaves when that building collapses\n"
                "// (config/building_ruins.py), at the building's own origin and\n"
                "// yaw. A ruin is a StaticModelEntity without RELATIVE_Y: its\n"
                "// `coords` Y is an altitude, the ground under its origin plus\n"
                "// what its building would stand above the ground.\n"
                if self.ruins_only else ""
            ) +
            "// Source data: Reference/osm_buildings.geojson and features.json.\n"
        )

        self.object_pack_usage = {}
        self._building_ruin_tally = {}
        if not self.transformer:
            return header + "// (Coordinate transformer unavailable — buildings cannot be placed.)\n"
        if not self.building_data:
            return header + "// No building data available.\n"

        buildings = self.building_data.get("buildings", [])
        if not buildings:
            return header + "// No buildings found in this area.\n"

        exclusion_zone = self._build_road_exclusion_zone()

        entities: list[str] = []
        skipped_road_overlap = 0
        skipped_out_of_bounds = 0
        prefab_count = 0
        marker_count = 0

        from services.building_pads import place_building

        for building in buildings:
            center_lonlat = building.get("center")
            if not center_lonlat or len(center_lonlat) < 2:
                continue
            lon, lat = float(center_lonlat[0]), float(center_lonlat[1])

            # L12 — drop buildings that would sit on top of an asphalt road.
            # Not one whose whole box has been put clear of them (#843).
            if (exclusion_zone is not None and not building.get("off_roads")
                    and self._point_inside_geometry(lon, lat, exclusion_zone)):
                skipped_road_overlap += 1
                continue

            # Transform the centroid to terrain-local coords (with elevation
            # sampling) for positioning the entity.
            # `place_building` is shared with the pad leveller (#309), so
            # the ground is flattened exactly where the building is put.
            placed = place_building(
                building, self.transformer, elevation_array=self.elevation_array,
            )
            if placed is None:
                skipped_out_of_bounds += 1
                continue
            origin = {"x": placed.centre_x, "y": placed.ground_y, "z": placed.centre_z}
            margin = 1.0
            if not (
                -margin <= origin["x"] <= self.terrain_width + margin
                and -margin <= origin["z"] <= self.terrain_depth + margin
            ):
                skipped_out_of_bounds += 1
                continue

            prefab_path = building.get("enfusion_prefab")
            building_name_raw = building.get("name", "") or ""
            building_name = building_name_raw.replace('"', "'")
            building_type = building.get("building_type", "yes")

            namer_props = {"name": building_name, "building_type": building_type}
            entity_name = self._namer.make_name(
                "Building",
                properties=namer_props,
                x_local=origin["x"],
                z_local=origin["z"],
            )
            # `_render_prefab_instance` adds the `// ` itself.
            comment = (
                f'{entity_name} | {building_name} ({building_type})'
                if building_name
                else f'{entity_name} | {building_type}'
            )

            prefab_ref = building_prefab_reference(prefab_path)
            if prefab_ref:
                entity_class, prefab_guid = prefab_ref
                # #302: a prefab's origin is not the centre of its box (the
                # long cowshed's is 10 m from it). Shift the origin so the
                # box centre lands on the footprint centroid, rotating the
                # offset by the same yaw the entity gets (terrain x = east,
                # z = north).
                coord_x, coord_z = placed.origin
                written_path, written_yaw = prefab_path, placed.yaw_deg
                pack_key = BUILDING_PREFAB_ADDON.get(prefab_path)
                # #306: `coords` Y is a height above the terrain for a
                # RELATIVE_Y prefab (most of them) and an altitude for the
                # rest. Writing the altitude for all of them put every
                # RELATIVE_Y building one terrain height up in the air. An
                # absolute prefab keeps the centroid's elevation: that is
                # the ground under the building's centre once it is there.
                layer_y = building_layer_y(prefab_path, origin["y"])
                # #883: "Ruins only". The building has been chosen, turned
                # and given its ground as ever; only what is written
                # changes, to the ruin the game leaves of it.
                # A model without a ruin of its own draws from two, by
                # where the house stands: the same on every run and pass.
                ruin = building_ruin(prefab_path, zlib.crc32(
                    f"{placed.centre_x:.1f}|{placed.centre_z:.1f}".encode()
                )) if self.ruins_only else None
                if self.ruins_only:
                    self._tally_ruin(prefab_path, ruin)
                if ruin is not None:
                    entity_class, prefab_guid = ruin.entity_class, ruin.guid
                    written_path, pack_key = ruin.path, ruin.addon
                    written_yaw, (coord_x, coord_z) = ruin_placement(
                        ruin, prefab_path, placed.yaw_deg, placed.origin,
                        (placed.centre_x, placed.centre_z))
                    layer_y = ruin_layer_y(
                        ruin, self._ground_altitude(coord_x, coord_z, origin["y"]))
                    comment += " | ruin of another model" if ruin.stand_in else " | ruin"
                # `angles 0 <yaw> 0` form verified against shipped community
                # building layers (DarcMods town01.layer, Overthrow, Coalition).
                # Skip the line for cardinal-aligned buildings to match the
                # convention in those files — keeps the output diff-friendly.
                # The yaw is `written_yaw_deg`: 0 within 0.05 degrees.
                extra_lines = (
                    [f' angles 0 {written_yaw:.2f} 0']
                    if written_yaw
                    else None
                )
                # #308: no tree inside the house. The measured box, turned
                # as the building is, plus a strip of clear ground.
                box_w, box_d = BUILDING_PREFAB_FOOTPRINT_M.get(prefab_path, (12.0, 12.0))
                box_ring = [
                    (
                        placed.centre_x + east,
                        placed.centre_z + north,
                    )
                    for east, north in (
                        local_to_world(sx * box_w / 2.0, sz * box_d / 2.0, placed.yaw_deg)
                        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))
                    )
                ]
                # #428: nor on its lawn or yard, which the masks paint to the
                # same reach from the same box.
                from services.building_yards import yard_of
                yard = yard_of(building)
                first = len(self._clear_ground)
                self._keep_clear_ring(
                    box_ring,
                    max(TREE_BUILDING_CLEARANCE_M, yard[1] if yard else 0.0),
                )
                self._building_ground_ids.update(id(g) for g in self._clear_ground[first:])
                if yard is not None and yard[0] == "lawn":
                    # #466: a garden is planted in the lawn the forest keeps off.
                    self._lawn_ground_ids.update(id(g) for g in self._clear_ground[first:])
                # #389: the prefab's own box, which can reach past the OSM
                # footprint: no fence or wall runs into the house.
                self._building_boxes.append(box_ring)
                # The dependency follows what is written: a pack's house
                # whose ruin is the base game's asks for no addon.
                if pack_key:
                    self.object_pack_usage[pack_key] = (
                        self.object_pack_usage.get(pack_key, 0) + 1
                    )
                entities.append(
                    self._render_prefab_instance(
                        cls=entity_class,
                        guid=prefab_guid,
                        path=written_path,
                        coords=(coord_x, layer_y, coord_z),
                        inline_comment=comment,
                        extra_lines=extra_lines,
                    ).rstrip("\n")
                )
                prefab_count += 1
            else:
                # Should be unreachable: every category extractor produces has
                # a KNOWN_BUILDING_PREFABS entry, and Building_Generic catches
                # building=yes. If this fires, the catalog and extractor have
                # diverged — fix config/buildings.py rather than emit a
                # SplineShapeEntity. Nested-child syntax inside one caused
                # Workbench to hang at 4% on world load in v1.1.0 (reverted
                # in v1.2.3) so we never re-arm that footgun.
                logger.warning(
                    f"Building category {building.get('prefab_category')!r} "
                    f"(path {prefab_path!r}) has no verified prefab reference "
                    f"— skipping osm_id={building.get('osm_id')}. Add the "
                    f"category to KNOWN_BUILDING_PREFABS and its real "
                    f"resource GUID to BUILDING_PREFAB_GUIDS in "
                    f"config/buildings.py to fix. Emitting it with the addon "
                    f"GUID instead is issue #198 — Workbench drops such an "
                    f"entity silently."
                )
                marker_count += 1
                continue

        if skipped_road_overlap:
            logger.info(
                f"Buildings: dropped {skipped_road_overlap} that overlapped "
                f"asphalt roads (L12 de-conflict)"
            )
        if skipped_out_of_bounds:
            logger.info(
                f"Buildings: dropped {skipped_out_of_bounds} that were "
                f"outside terrain bounds or had no usable footprint"
            )
        logger.info(
            f"Buildings layer: {prefab_count} auto-placed prefab instance(s), "
            f"{marker_count} footprint marker(s)"
        )

        if not entities:
            return header + "// No buildings remained after L12 filtering.\n"
        return header + "\n".join(entities) + "\n"

    def _ground_altitude(self, x: float, z: float, fallback: float) -> float:
        """The ground at local ``(x, z)`` as Enfusion builds it from the
        heightmap, or ``fallback`` where that is not known. For an entity
        whose layer Y is an altitude and whose origin is not the point the
        fallback was read at (#883: a ruin's origin is its building's, up to
        10 m from the footprint's centre)."""
        heights, _reason = self._built_ground()
        if heights is None:
            return fallback
        try:
            value = float(np.asarray(heights.at(x, z)).reshape(-1)[0])
        except Exception:  # noqa: BLE001 - then the centre's height, as before
            return fallback
        return value if math.isfinite(value) else fallback

    def _tally_ruin(self, prefab_path: str, ruin) -> None:
        """Count one building of a "Ruins only" map (#883): written as its
        own ruin, as another model's (a stand-in), or left standing."""
        tally = self._building_ruin_tally
        if ruin is None:
            tally["kept"] = tally.get("kept", 0) + 1
            return
        tally["ruins"] = tally.get("ruins", 0) + 1
        if ruin.stand_in:
            tally["stand_ins"] = tally.get("stand_ins", 0) + 1
        by_prefab = tally.setdefault("by_prefab", {})
        name = ruin.path.rsplit("/", 1)[-1][:-len(".et")]
        by_prefab[name] = by_prefab.get(name, 0) + 1

    def building_ruins_summary(self) -> dict:
        """The ``building_ruins`` block of the metadata and the manifest
        (#883): whether "Ruins only" was on, and what the last
        buildings.layer written holds because of it."""
        tally = self._building_ruin_tally
        if not self.ruins_only:
            return {"enabled": False}
        return {
            "enabled": True,
            "ruins": int(tally.get("ruins", 0)),
            "stand_ins": int(tally.get("stand_ins", 0)),
            "kept": int(tally.get("kept", 0)),
            "by_prefab": dict(sorted((tally.get("by_prefab") or {}).items())),
        }

    def _build_road_exclusion_zone(self):
        """
        Build a single shapely geometry covering all asphalt road centerlines
        buffered by half the road width plus a 1.5 m safety margin (L12).

        Returns ``None`` if shapely is unavailable, no road data is provided,
        or there are no asphalt roads in the area.
        """
        if not self.road_data:
            return None
        try:
            from shapely.geometry import LineString
            from shapely.ops import unary_union
        except ImportError:  # pragma: no cover - shapely is a hard dep
            logger.warning(
                "shapely not available — skipping building/road L12 de-conflict"
            )
            return None

        # Convert meter buffer widths to degrees using the area centroid's
        # latitude. Errs on the larger-buffer side by dividing by the smaller
        # m_per_deg value (longitude shrinks toward the poles).
        bbox = self.metadata.get("input", {}).get("bbox", {}) or {}
        center_lat = (bbox.get("south", 0) + bbox.get("north", 0)) / 2
        m_per_deg_lat = 110540.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat or 0.0))
        smaller_m_per_deg = min(m_per_deg_lat, max(m_per_deg_lon, 1.0))
        deg_per_m = 1.0 / smaller_m_per_deg

        safety_margin_m = 1.5
        buffered: list = []
        for road in self.road_data.get("roads", []) or []:
            if road.get("surface") != "asphalt":
                continue
            pts = road.get("spline_points", [])
            if len(pts) < 2:
                continue
            try:
                line = LineString([(float(p["x"]), float(p["y"])) for p in pts])
            except (KeyError, ValueError, TypeError):
                continue
            try:
                width_m = float(road.get("width_m", 4))
            except (TypeError, ValueError):
                width_m = 4.0
            half_width_deg = (width_m / 2 + safety_margin_m) * deg_per_m
            buffered.append(line.buffer(half_width_deg))

        if not buffered:
            return None
        return unary_union(buffered)

    @staticmethod
    def _point_inside_geometry(lon: float, lat: float, geometry) -> bool:
        """Cheap point-in-geometry test using shapely."""
        try:
            from shapely.geometry import Point
        except ImportError:  # pragma: no cover
            return False
        try:
            return geometry.contains(Point(lon, lat))
        except Exception:  # pragma: no cover - defensive
            return False

    def _normalized_polygon_collection(
        self,
        features: Optional[dict],
        kind: str,
        group_by: Optional[str] = None,
    ) -> Optional[dict]:
        """
        Run :func:`spline_cleanup.normalize_polygons` over a FeatureCollection,
        returning a new FeatureCollection with the same shape.

        Non-polygon members (e.g. river LineStrings inside the water feature
        set) pass through unchanged. ``None`` / empty input is returned as-is
        so callers can keep their existing empty-message handling.

        The map's WGS84 bbox is handed down so the cleanup can discard the
        out-of-map bulk of each OSM way/relation before unioning (#170).
        """
        if not features or not features.get("features"):
            return features
        cleaned = normalize_polygons(
            features["features"], kind, clip_bounds=self._wgs84_bounds(),
            group_by=group_by,
        )
        return {"type": "FeatureCollection", "features": cleaned}

    def _wgs84_bounds(self) -> Optional[tuple[float, float, float, float]]:
        """
        A WGS84 ``(west, south, east, north)`` rectangle that provably contains
        the whole terrain, for the spline-cleanup pre-clip (#170). ``None`` when
        neither the transformer nor the metadata can supply a bbox.

        This is deliberately *not* just the drawn bbox. The terrain grid is
        snapped to the nearest 128-face tile, so ``terrain_width`` can overhang
        the drawn square; clipping flush to the bbox would then cut geometry the
        terrain still covers, turning an optimisation into a visible change.
        :meth:`_expand_to_terrain` measures the overhang through the actual
        transformer rather than assuming a metres-per-degree constant.
        """
        t = self.transformer
        base: Optional[tuple[float, float, float, float]] = None
        if t is not None and all(
            isinstance(getattr(t, a, None), (int, float))
            for a in ("west", "south", "east", "north")
        ):
            base = (float(t.west), float(t.south), float(t.east), float(t.north))
        else:
            bbox = (self.metadata.get("input", {}) or {}).get("bbox") or {}
            try:
                base = (
                    float(bbox["west"]),
                    float(bbox["south"]),
                    float(bbox["east"]),
                    float(bbox["north"]),
                )
            except (KeyError, TypeError, ValueError):
                return None

        return self._expand_to_terrain(base)

    def _expand_to_terrain(
        self, base: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        """
        Grow *base* until it covers the terrain rectangle with room to spare.

        The scale is measured by projecting the bbox corners through the live
        transformer, so this stays correct whatever projection is in play — the
        thing that must never happen is a clip rectangle narrower than the
        terrain the splines are eventually cut to.

        A transformer that cannot answer leaves the bounds untouched; the
        module-level ``CLIP_PAD_M`` collar in :mod:`services.spline_cleanup`
        still applies on top.
        """
        west, south, east, north = base
        span_lon = east - west
        span_lat = north - south
        if self.transformer is None or span_lon <= 0 or span_lat <= 0:
            return base

        try:
            corners = self.transformer.transform_points(
                [{"x": west, "y": south}, {"x": east, "y": north}]
            )
            width_m = abs(corners[1]["x"] - corners[0]["x"])
            depth_m = abs(corners[1]["z"] - corners[0]["z"])
        except Exception:  # noqa: BLE001 - never let a margin calc lose a lake
            return base
        if width_m <= 0 or depth_m <= 0:
            return base

        m_per_deg_lon = width_m / span_lon
        m_per_deg_lat = depth_m / span_lat
        # The terrain is anchored at the bbox SW corner, so any overhang is on
        # the N/E sides — but pad every side, the cost is nil and it keeps this
        # robust if the anchoring ever changes.
        pad_lon = (max(0.0, self.terrain_width - width_m) + CLIP_PAD_M) / m_per_deg_lon
        pad_lat = (max(0.0, self.terrain_depth - depth_m) + CLIP_PAD_M) / m_per_deg_lat
        return (west - pad_lon, south - pad_lat, east + pad_lon, north + pad_lat)

    def _polygon_features_to_splines(
        self,
        features: Optional[dict],
        entity_prefix: str,
        empty_message: str,
        filter_property: Optional[str] = None,
        filter_values: tuple[str, ...] = (),
        child_prefab_fn=None,
        naming_kind: Optional[str] = None,
        ring_buffer_m: float = 0.0,
        ring_close_m: float = 0.0,
    ) -> str:
        """
        Convert GeoJSON polygon features into closed SplineShapeEntity blocks.

        Each Polygon emits one entity from its exterior ring; each MultiPolygon
        emits one entity per sub-polygon's exterior ring. Interior rings (holes)
        are dropped — closed splines can't represent them, and the user can
        manually mask out island areas if needed.

        Points are projected from WGS84 to local terrain coordinates via the
        same transformer + elevation_array path used for road splines, then
        clipped to the terrain bounds. A polygon is skipped if fewer than 3
        in-bounds points remain (degenerate / fully outside).

        Args:
            features: GeoJSON FeatureCollection or None.
            entity_prefix: Per-entity name prefix, e.g. "ForestArea" → ForestArea_0.
            empty_message: Comment to emit when there's nothing to write.
            filter_property: Optional GeoJSON property name to filter on.
            filter_values: Allowed values for filter_property (case-sensitive).
            child_prefab_fn: Optional callable(feature) → str|None. When it
                returns a non-None path, a generator child entity is added to
                the spline using the ${guid}path.et { coords 0 0 0 } syntax.

        Returns:
            Multi-line string suitable for appending to a .layer file.
        """
        if not self.transformer:
            return "// (Coordinate transformer unavailable — splines cannot be projected.)\n"
        if not features or not features.get("features"):
            return empty_message

        entities: list[str] = []
        skipped_outside = 0
        skipped_clipped = 0
        skipped_filtered = 0

        for feature in features["features"]:
            if filter_property:
                value = feature.get("properties", {}).get(filter_property, "")
                if value not in filter_values:
                    skipped_filtered += 1
                    continue

            child_prefab = child_prefab_fn(feature) if child_prefab_fn else None

            geom = feature.get("geometry", {}) or {}
            geom_type = geom.get("type", "")
            coords = geom.get("coordinates", []) or []

            # Collect every exterior ring this feature contributes, each
            # with its interior rings. A spline cannot show a hole, but
            # the trees planted inside it can leave the clearing open.
            exterior_rings: list[list[list[float]]] = []
            ring_holes: list[list[list[list[float]]]] = []
            if geom_type == "Polygon" and coords:
                exterior_rings.append(coords[0])
                ring_holes.append(list(coords[1:]))
            elif geom_type == "MultiPolygon" and coords:
                for polygon in coords:
                    if polygon:
                        exterior_rings.append(polygon[0])
                        ring_holes.append(list(polygon[1:]))
            else:
                continue  # Lines / points etc. — not handled here

            feature_props = feature.get("properties", {}) or {}
            for ring, holes in zip(exterior_rings, ring_holes):
                outcome: dict = {}
                pieces = self._closed_spline_entities_from_ring(
                    ring, entity_prefix, len(entities),
                    outcome=outcome,
                    child_prefab=child_prefab,
                    naming_kind=naming_kind,
                    feature_properties=feature_props,
                    ring_buffer_m=ring_buffer_m,
                    ring_close_m=ring_close_m,
                    holes=holes,
                )
                if not pieces:
                    if outcome.get("outside"):
                        skipped_outside += 1
                    else:
                        skipped_clipped += 1
                    continue
                entities.extend(pieces)

        if skipped_outside:
            logger.info(
                f"{entity_prefix}: {skipped_outside} polygon(s) lie wholly "
                f"outside the terrain"
            )
        # A polygon that reaches the terrain but yields no spline is lost
        # from the map (#398): that is a warning, never folded in with the
        # harmless out-of-map ones above.
        if skipped_clipped:
            logger.warning(
                f"{entity_prefix}: dropped {skipped_clipped} polygon(s) that "
                f"reach the terrain but could not be made into a valid spline"
            )
        if skipped_filtered:
            logger.info(
                f"{entity_prefix}: filtered out {skipped_filtered} feature(s) "
                f"by {filter_property}"
            )
        logger.info(
            f"{entity_prefix}: emitted {len(entities)} closed spline entit(y/ies)"
        )

        if not entities:
            return empty_message
        return "\n".join(entities) + "\n"

    @staticmethod
    def _simplify_local_ring(
        pts: list[dict],
        max_pts: int = MAX_SPLINE_POINTS_NATURAL,
    ) -> list[dict]:
        """
        Reduce a local-coordinate ring to at most *max_pts* points using
        Ramer-Douglas-Peucker in the XZ plane, falling back to uniform
        decimation if shapely is unavailable or all tolerances fail.

        *pts* is a list of {"x":…, "y":…, "z":…} dicts (local metres, no
        closing duplicate).  The returned list has the same dict structure.

        v1.4.4 — simplification ALWAYS runs (previously bypassed for any ring
        ≤200 pts, which left most OSM rings over-detailed at 50–200 vertices).
        An :func:`adaptive_tolerance` scaled to the bbox diagonal is tried
        first; ``preserve_topology=True`` rules out self-intersecting outputs.
        """
        if len(pts) < 4:
            return pts

        def _rdp(points, tol):
            if len(points) <= 2:
                return list(points)
            ax, az = points[0]["x"], points[0]["z"]
            bx, bz = points[-1]["x"], points[-1]["z"]
            dx, dz = bx - ax, bz - az
            seg_len_sq = dx * dx + dz * dz

            def _perp(p):
                if seg_len_sq == 0:
                    return math.hypot(p["x"] - ax, p["z"] - az)
                t = max(0.0, min(1.0, ((p["x"] - ax) * dx + (p["z"] - az) * dz) / seg_len_sq))
                return math.hypot(p["x"] - (ax + t * dx), p["z"] - (az + t * dz))

            max_d, idx = 0.0, 0
            for i in range(1, len(points) - 1):
                d = _perp(points[i])
                if d > max_d:
                    max_d, idx = d, i
            if max_d > tol:
                return _rdp(points[:idx + 1], tol)[:-1] + _rdp(points[idx:], tol)
            return [points[0], points[-1]]

        # Build an adaptive tolerance schedule that starts at the size-scaled
        # value and escalates only as a safety net for pathological rings.
        base_tol = adaptive_tolerance(pts)
        tol_schedule = [base_tol]
        for extra in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
            if extra > base_tol:
                tol_schedule.append(extra)
        # A forest that covers most of the map can still have more than
        # max_pts points at 50 m. Uniform decimation of such a ring cuts
        # across itself and the whole forest was dropped (#398), so the
        # topology-preserving simplify keeps going, raising the tolerance by half
        # up to the ring's own size, before anything falls back.
        span = max(
            max(p["x"] for p in pts) - min(p["x"] for p in pts),
            max(p["z"] for p in pts) - min(p["z"] for p in pts),
        )
        tol_shapely = list(tol_schedule)
        while tol_shapely[-1] < span:
            tol_shapely.append(tol_shapely[-1] * 1.5)

        # Try shapely first for best quality, then pure-Python RDP, then decimation.
        try:
            from shapely.geometry import Polygon
            coords_2d = [(p["x"], p["z"]) for p in pts] + [(pts[0]["x"], pts[0]["z"])]
            poly = Polygon(coords_2d)
            if not poly.is_valid:
                poly = poly.buffer(0)
            for tol in tol_shapely:
                s = poly.simplify(tol, preserve_topology=True)
                if s.is_empty or not hasattr(s, "exterior") or s.exterior is None:
                    continue
                s_coords = list(s.exterior.coords)[:-1]  # drop closing dup
                if 3 <= len(s_coords) <= max_pts:
                    # RDP keeps original vertices, so this is an O(1) dict hit
                    # per point rather than the old full scan of `pts` (#170).
                    index = ElevationIndex(pts)
                    return [
                        {"x": cx, "y": index.y(cx, cz), "z": cz}
                        for cx, cz in s_coords
                    ]
        except Exception:
            pass

        # Pure-Python RDP with escalating tolerance
        for tol in tol_schedule:
            closed = pts + [pts[0]]
            s = _rdp(closed, tol)
            if len(s) >= 2 and s[-1]["x"] == s[0]["x"] and s[-1]["z"] == s[0]["z"]:
                s = s[:-1]
            if 3 <= len(s) <= max_pts:
                return s

        # Last resort: uniform decimation
        step = max(1, math.ceil(len(pts) / max_pts))
        return pts[::step][:max_pts]

    @staticmethod
    def _simplify_road_polyline(
        pts: list[dict],
        max_pts: int = MAX_SPLINE_POINTS,
        h_tol: float = ROAD_HORIZONTAL_TOLERANCE_M,
        v_tol: float = ROAD_VERTICAL_TOLERANCE_M,
    ) -> list[dict]:
        """
        Simplify a road polyline on **horizontal and vertical** error (#161).

        The general :py:meth:`_simplify_local_polyline` measures deviation in
        the XZ plane only, so it happily drops the point at the top of a rise:
        the plan view barely changes, but Enfusion then interpolates a straight
        line through the hill and the road cuts into the ground (or flies over
        the dip on the other side). Here a point survives if *either* its
        horizontal deviation exceeds ``h_tol`` **or** its height deviates from
        the chord by more than ``v_tol``.

        Tolerances escalate together if the result still exceeds ``max_pts``;
        callers chunk anything that remains too long rather than decimating it.
        """
        if len(pts) < 3:
            return pts

        def _rdp(points, ht, vt):
            if len(points) <= 2:
                return list(points)
            ax, ay, az = points[0]["x"], points[0]["y"], points[0]["z"]
            bx, by, bz = points[-1]["x"], points[-1]["y"], points[-1]["z"]
            dx, dz = bx - ax, bz - az
            seg_len_sq = dx * dx + dz * dz

            worst_ratio, idx = 0.0, 0
            for i in range(1, len(points) - 1):
                p = points[i]
                if seg_len_sq == 0:
                    t = 0.0
                    h_dev = math.hypot(p["x"] - ax, p["z"] - az)
                else:
                    t = max(0.0, min(1.0, (
                        (p["x"] - ax) * dx + (p["z"] - az) * dz
                    ) / seg_len_sq))
                    h_dev = math.hypot(
                        p["x"] - (ax + t * dx), p["z"] - (az + t * dz)
                    )
                v_dev = abs(p["y"] - (ay + t * (by - ay)))
                # Normalise both errors so one RDP pass honours both budgets.
                ratio = max(h_dev / ht if ht > 0 else 0.0,
                            v_dev / vt if vt > 0 else 0.0)
                if ratio > worst_ratio:
                    worst_ratio, idx = ratio, i
            if worst_ratio > 1.0:
                return (_rdp(points[:idx + 1], ht, vt)[:-1]
                        + _rdp(points[idx:], ht, vt))
            return [points[0], points[-1]]

        result = _rdp(pts, h_tol, v_tol)
        scale = 2.0
        while len(result) > max_pts and scale <= 32.0:
            result = _rdp(pts, h_tol * scale, v_tol * scale)
            scale *= 2.0
        return result

    # --- #662: heights near a junction ---------------------------------------

    @staticmethod
    def _junction_key(point: dict) -> tuple[float, float]:
        return (round(float(point["x"]), 7), round(float(point["y"]), 7))

    @classmethod
    def _road_junction_keys(cls, roads: list[dict]) -> set:
        """The WGS84 points two or more roads share (the network gives roads
        that meet one coordinate there, as ``road_bed`` reads it too). A
        bridge way is left out: its end is a deck's, not a bed's."""
        seen: dict[tuple[float, float], int] = {}
        shared = set()
        for index, road in enumerate(roads):
            if road.get("is_bridge"):
                continue
            for point in road.get("spline_points") or []:
                key = cls._junction_key(point)
                if seen.setdefault(key, index) != index:
                    shared.add(key)
        return shared

    def _sample_near_junctions(self, points: list[dict], local_points: list[dict],
                               junctions: set) -> list[dict]:
        """``local_points`` (``points`` in local metres, heights read) with
        the terrain's height read every ``ROAD_JUNCTION_SAMPLE_STEP_M`` along
        the road within ``ROAD_JUNCTION_SAMPLE_REACH_M`` of each of its
        points in ``junctions`` (#662). The road's own points are kept as
        they are, in order; the new ones lie on the straight line between
        two of them. Returns the list itself where there is nothing to add."""
        if self.elevation_array is None or not junctions or len(local_points) < 2:
            return local_points
        at = [i for i, p in enumerate(points) if self._junction_key(p) in junctions]
        if not at:
            return local_points
        x = np.array([p["x"] for p in local_points], dtype=np.float64)
        z = np.array([p["z"] for p in local_points], dtype=np.float64)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
        nodes = s[at]
        step, reach = ROAD_JUNCTION_SAMPLE_STEP_M, ROAD_JUNCTION_SAMPLE_REACH_M
        after: list[int] = []           # the point each new one follows
        new_s: list[float] = []
        for i in range(len(s) - 1):
            a, b = float(s[i]), float(s[i + 1])
            if b - a <= step * 1.5 or np.min(np.maximum(np.maximum(a - nodes, nodes - b), 0.0)) > reach:
                continue
            count = int(math.ceil((b - a) / step))
            for k in range(1, count):
                station = a + (b - a) * k / count
                if np.min(np.abs(nodes - station)) <= reach:
                    after.append(i)
                    new_s.append(station)
        if not new_s:
            return local_points
        nx, nz = np.interp(new_s, s, x), np.interp(new_s, s, z)
        ny = self.transformer.local_heights(self.elevation_array, nx, nz)
        out: list[dict] = []
        k = 0
        for i, point in enumerate(local_points):
            out.append(point)
            while k < len(after) and after[k] == i:
                out.append({
                    "x": round(float(nx[k]), 3), "y": round(float(ny[k]), 3),
                    "z": round(float(nz[k]), 3),
                })
                k += 1
        return out

    # --- #589: splines the engine builds without invalid segments -------------

    def _reset_spline_check(self) -> None:
        self.spline_fit_stats = {
            "roads_split": 0, "splits": 0, "points_dropped": 0, "points_moved": 0,
        }
        self._spline_check = {"splines": 0, "expected_invalid": []}

    @staticmethod
    def _fit_spline_pieces(points: list[dict], width_m: float, fixed=None,
                           tolerance_m: Optional[float] = None,
                           stats: Optional[dict] = None) -> list[list[dict]]:
        """``points`` fitted by ``services.road_spline_fit.fit_road_pieces``:
        one list of points per piece, each point carrying its explicit
        tangents as ``tin`` / ``tout``."""
        from services.road_spline_fit import fit_road_pieces

        fits = fit_road_pieces(points, width_m, fixed, tolerance_m)
        if stats is not None:
            stats["points_dropped"] += sum(f.points_dropped for f in fits)
            stats["points_moved"] += sum(f.points_moved for f in fits)
        return [
            [{"x": p[0], "y": p[1], "z": p[2], "tin": t[0], "tout": t[1]}
             for p, t in zip(f.points, f.tangents)]
            for f in fits
        ]

    def _fit_road(self, points, width_m, fixed=None):
        return self._fit_spline_pieces(points, width_m, fixed, stats=self.spline_fit_stats)

    @staticmethod
    def _deck_fixed(points: list[dict], deck_ground) -> Optional[list[bool]]:
        """Per point: on or beside a bridge deck (#375), where the fit must
        not move it (``hold_on_decks`` put the deck edges there)."""
        if deck_ground is None:
            return None
        from shapely.geometry import Point

        return [
            len(deck_ground.query(Point(p["x"], p["z"]), predicate="dwithin",
                                  distance=DECK_FIXED_DISTANCE_M)) > 0
            for p in points
        ]

    def _check_spline(self, entity: str, layer: str, points: list[dict], width_m: float) -> None:
        """Count a spline as written for ``road_spline_check`` (#589): its
        segments the engine is expected to build invalid."""
        from services.road_spline_fit import expected_invalid_segments

        tangents = None
        if points and all("tin" in p for p in points):
            tangents = [(p["tin"], p["tout"]) for p in points]
        segments = expected_invalid_segments(points, tangents, width_m)
        self._spline_check["splines"] += 1
        if segments:
            first = points[segments[0]]
            self._spline_check["expected_invalid"].append({
                "entity": entity,
                "layer": layer,
                "segments": len(segments),
                "width_m": width_m,
                "x": round(float(first["x"]), 1),
                "z": round(float(first["z"]), 1),
            })

    def spline_check_summary(self) -> dict:
        """``import_manifest.json``'s ``road_spline_check`` (#589): how many
        road and decal splines were written, how many the engine is expected
        to build with invalid segments (the red fans), and which."""
        bad = self._spline_check["expected_invalid"]
        return {
            "splines_checked": self._spline_check["splines"],
            "splines_expected_invalid": len(bad),
            "segments_expected_invalid": sum(b["segments"] for b in bad),
            "splines": bad,
            **self.spline_fit_stats,
        }

    @staticmethod
    def _chunk_polyline(
        pts: list[dict], max_pts: int = MAX_SPLINE_POINTS
    ) -> list[list[dict]]:
        """
        Split an over-long road into consecutive splines that **share their
        boundary vertex** (#161).

        The point cap exists because long splines choke the Workbench loader,
        but a naive split leaves a visible gap. Repeating the boundary point as
        the last vertex of one chunk and the first of the next means the two
        splines meet exactly, with no seam to clean up by hand.
        """
        if len(pts) <= max_pts:
            return [pts]
        chunks: list[list[dict]] = []
        start = 0
        while start < len(pts) - 1:
            end = min(start + max_pts, len(pts))
            chunks.append(pts[start:end])
            if end >= len(pts):
                break
            start = end - 1  # shared vertex
        return chunks

    @staticmethod
    def _simplify_local_polyline(
        pts: list[dict],
        max_pts: int = MAX_SPLINE_POINTS_NATURAL,
    ) -> list[dict]:
        """
        Reduce a local-coordinate open polyline to at most *max_pts* points
        using Ramer-Douglas-Peucker in the XZ plane, falling back to uniform
        decimation if shapely is unavailable or all tolerances fail.

        Both endpoints are always preserved (unlike :py:meth:`_simplify_local_ring`,
        which closes the loop). *pts* is a list of {"x":…, "y":…, "z":…} dicts
        in local metres.

        v1.4.4 — simplification ALWAYS runs (previously bypassed for any line
        ≤200 pts). Tolerance is :func:`adaptive_tolerance` scaled to the bbox
        diagonal; shapely simplify uses ``preserve_topology=True`` to avoid
        the self-intersecting "spiral" output reported in #93.
        """
        if len(pts) < 3:
            return pts

        def _rdp(points, tol):
            if len(points) <= 2:
                return list(points)
            ax, az = points[0]["x"], points[0]["z"]
            bx, bz = points[-1]["x"], points[-1]["z"]
            dx, dz = bx - ax, bz - az
            seg_len_sq = dx * dx + dz * dz

            def _perp(p):
                if seg_len_sq == 0:
                    return math.hypot(p["x"] - ax, p["z"] - az)
                t = max(0.0, min(1.0, ((p["x"] - ax) * dx + (p["z"] - az) * dz) / seg_len_sq))
                return math.hypot(p["x"] - (ax + t * dx), p["z"] - (az + t * dz))

            max_d, idx = 0.0, 0
            for i in range(1, len(points) - 1):
                d = _perp(points[i])
                if d > max_d:
                    max_d, idx = d, i
            if max_d > tol:
                return _rdp(points[:idx + 1], tol)[:-1] + _rdp(points[idx:], tol)
            return [points[0], points[-1]]

        base_tol = adaptive_tolerance(pts)
        tol_schedule = [base_tol]
        for extra in (1.0, 2.0, 5.0, 10.0, 20.0):
            if extra > base_tol:
                tol_schedule.append(extra)

        # Try shapely first for best quality, then pure-Python RDP, then decimation.
        try:
            from shapely.geometry import LineString
            coords_2d = [(p["x"], p["z"]) for p in pts]
            line = LineString(coords_2d)
            for tol in tol_schedule:
                s = line.simplify(tol, preserve_topology=True)
                if s.is_empty:
                    continue
                s_coords = list(s.coords)
                if 2 <= len(s_coords) <= max_pts:
                    index = ElevationIndex(pts)  # #170 — was a scan per point
                    result = [
                        {"x": cx, "y": index.y(cx, cz), "z": cz}
                        for cx, cz in s_coords
                    ]
                    # Always preserve true endpoints (snap-to-nearest could
                    # have drifted the first/last vertex slightly).
                    if result:
                        result[0] = {"x": pts[0]["x"], "y": pts[0]["y"], "z": pts[0]["z"]}
                        result[-1] = {"x": pts[-1]["x"], "y": pts[-1]["y"], "z": pts[-1]["z"]}
                    return result
        except Exception:
            pass

        # Pure-Python RDP with escalating tolerance — open polyline, do not close.
        for tol in tol_schedule:
            s = _rdp(pts, tol)
            if 2 <= len(s) <= max_pts:
                return s

        # Last resort: uniform decimation, but always keep first + last.
        step = max(1, math.ceil(len(pts) / max_pts))
        decimated = pts[::step][:max_pts]
        if decimated and decimated[-1] is not pts[-1]:
            if len(decimated) >= max_pts:
                decimated[-1] = pts[-1]
            else:
                decimated.append(pts[-1])
        return decimated

    def _closed_spline_entities_from_ring(
        self,
        ring: list[list[float]],
        entity_prefix: str,
        index: int,
        comment_suffix: str = "",
        child_prefab: Optional[str] = None,
        naming_kind: Optional[str] = None,
        feature_properties: Optional[dict] = None,
        ring_buffer_m: float = 0.0,
        ring_close_m: float = 0.0,
        holes: Optional[list] = None,
        outcome: Optional[dict] = None,
    ) -> list[str]:
        """
        Project a single GeoJSON ring (list of [lon, lat] pairs) to one or more
        closed SplineShapeEntity blocks. Returns an empty list if nothing
        usable survives clipping.

        ``ring_buffer_m`` (issue #160) dilates the ring outward by that many
        metres before clipping — used for standing water so the Lake Generator
        has margin to work with. Buffering happens in projected local metres so
        the distance is exact, and *before* clipping so a dilated ring can never
        escape the terrain rectangle.

        The ring is projected to local terrain XZ, then **clipped to the terrain
        rectangle as a polygon** (shapely intersection). A forest that crosses
        the terrain edge therefore follows the edge and may split into several
        in-bounds pieces — instead of the old behaviour, which point-filtered to
        in-bounds vertices and re-closed by joining the last kept vertex straight
        back to the first, drawing a chord across the map (the diagonal artefact
        in issue #139). Every emitted ring is simplified and validated; a piece
        that cannot be made into a simple (non-self-intersecting) polygon is
        dropped rather than emitted (prevents the Forest Generator from spraying
        trees outside the patch — issue #105).

        ``child_prefab``: when not None and it has a measured resource
        GUID, the generator is written as a child of the spline in the
        form Workbench saves (see ``_render_closed_spline``).

        ``holes``: the polygon's interior rings as [lon, lat] lists. Used
        only to keep planted trees out of a clearing.

        ``outcome``: when given, ``outcome["outside"]`` is set True if the
        ring lies wholly outside the terrain, so the caller can tell that
        harmless case from a ring that reached the map and was lost.
        """
        if len(ring) < 3:
            return []

        # GeoJSON rings are typically explicitly closed (first==last). Drop the
        # duplicate last point before projection; we'll re-close the spline below.
        if len(ring) >= 2 and ring[0] == ring[-1]:
            ring = ring[:-1]

        wgs_points = [{"x": float(p[0]), "y": float(p[1])} for p in ring if len(p) >= 2]
        if len(wgs_points) < 3:
            return []

        local_points = self.transformer.transform_points(
            wgs_points,
            elevation_array=self.elevation_array,
        )

        if ring_buffer_m:
            local_points = self._buffer_local_ring(
                local_points, ring_buffer_m, ring_close_m,
            )
            if len(local_points) < 3:
                return []

        pieces = self._clip_ring_to_terrain(local_points)
        if not pieces and outcome is not None:
            outcome["outside"] = self._ring_misses_terrain(local_points)

        holes_local: list[list[tuple[float, float]]] = []
        if holes and naming_kind in ("Forest", "Lake") and pieces:
            for hole in holes:
                pts = [{"x": float(p[0]), "y": float(p[1])} for p in hole if len(p) >= 2]
                if len(pts) < 4:
                    continue
                projected = self.transformer.transform_points(pts)
                holes_local.append([(p["x"], p["z"]) for p in projected])

        entities: list[str] = []
        for piece in pieces:
            simplified = self._simplify_local_ring(piece)
            simplified = self._ensure_simple_ring(simplified)
            if simplified is None or len(simplified) < 3:
                continue
            if naming_kind == "Forest":
                # #555: the in-game map fills a forest from the curve
                # Enfusion draws through its outline (closing point
                # included). Where that curve crosses itself a wedge of
                # forest can drop out of the map raster, so no forest
                # outline may cross itself as drawn.
                simplified = untangle_closed_ring(
                    simplified, MAX_SPLINE_POINTS_NATURAL,
                    name=f"{entity_prefix}_{index + len(entities)}",
                )
            piece_child = child_prefab
            if naming_kind == "Lake" and child_prefab:
                # #492: the spline lies flat, so the generator's water sits
                # on it. No levelled ground under the ring, no generator.
                level = self._lake_level_for_ring(simplified)
                if (
                    level is not None and self._ring_level_source is not None
                    and not self._ring_holds_water(simplified, level)
                ):
                    # #633: the shore does not hold this water.
                    level = None
                    self.lake_stats["not_contained"] = (
                        self.lake_stats.get("not_contained", 0) + 1
                    )
                if level is None:
                    piece_child = None
                    self.lake_stats["no_level"] += 1
                    if self._drop_unlevelled_rings:
                        # #569: a river area with no single level is not
                        # written at all, as before: an outline marks nothing
                        # its carved bed does not show already.
                        continue
                else:
                    # #903: LAKE_SURFACE_BELOW_LEVEL_M under the level the
                    # shore is shaped to and held at (the test above reads
                    # the shore against the level itself); the heightmap's
                    # bed lies deeper by as much, a lake's and a flat river
                    # area's alike.
                    water = round(level - LAKE_SURFACE_BELOW_LEVEL_M, 3)
                    simplified = [{**p, "y": water} for p in simplified]
                    sheets = self._lake_sheet_rings(
                        simplified, water, f"{entity_prefix}_{index + len(entities)}",
                    )
                    for sheet in sheets:
                        self.lake_stats["with_generator"] += 1
                        entities.extend(
                            self._render_lake_sheet(
                                sheet,
                                entity_prefix,
                                index + len(entities),
                                comment_suffix=comment_suffix,
                                child_prefab=piece_child,
                                naming_kind=naming_kind,
                                feature_properties=feature_properties,
                                holes_local=holes_local,
                            )
                        )
                    continue
            entities.append(
                self._render_closed_spline(
                    simplified,
                    entity_prefix,
                    index + len(entities),
                    comment_suffix=comment_suffix,
                    child_prefab=piece_child,
                    naming_kind=naming_kind,
                    feature_properties=feature_properties,
                    holes_local=holes_local,
                )
            )
        return entities

    def _render_lake_sheet(
        self, ring_pts: list[dict], entity_prefix: str, index: int, **spline,
    ) -> list[str]:
        """#905, #911: one sheet of lake water as the splines it is written
        with, a Lake Generator under each: the ring's neighbours parted in
        x and the ring cut into pieces with no hollow corner, each of
        which runs strictly one way in x (``lake_monotone``). That is the
        only kind of ring a Lake Generator lays exactly and once. Every
        piece is written from one origin, so a point two pieces share is
        the same text in both; the first piece has the lake's name, the
        others that name and ``_pNN``.

        Counted in ``lake_stats``: ``splines`` (pieces written),
        ``split`` (sheets written as more than one), ``parted`` (points
        moved in x), ``turning`` (pieces that still turn back in x) and
        ``hollow`` (pieces that still have a hollow corner). A ring that
        cannot be cut is written whole, as before."""
        stats = self.lake_stats
        try:
            pieces = lake_monotone.monotone_pieces(
                ring_pts, name=f"{entity_prefix}_{index}",
            )
        except Exception as exc:  # noqa: BLE001 - the ring as it was is a valid lake
            logger.warning(
                f"{entity_prefix}_{index}: lake ring written whole, not as "
                f"pieces ({exc})"
            )
            stats["turning"] = stats.get("turning", 0) + 1
            stats["hollow"] = stats.get("hollow", 0) + 1
            stats["splines"] = stats.get("splines", 0) + 1
            return [self._render_closed_spline(ring_pts, entity_prefix, index, **spline)]
        stats["splines"] = stats.get("splines", 0) + len(pieces.rings)
        stats["parted"] = stats.get("parted", 0) + pieces.parted
        stats["turning"] = stats.get("turning", 0) + pieces.turning
        stats["hollow"] = stats.get("hollow", 0) + pieces.hollow
        if len(pieces.rings) > 1:
            stats["split"] = stats.get("split", 0) + 1
        out: list[str] = []
        first_name = None
        for k, ring in enumerate(pieces.rings):
            out.append(
                self._render_closed_spline(
                    ring, entity_prefix, index + k, origin=pieces.origin,
                    entity_name=None if k == 0 else f"{first_name}_p{k + 1:02d}",
                    # No tree in the water: the whole sheet once, with the
                    # lake's islands, not piece by piece.
                    keep_clear_ring=ring_pts if k == 0 else [],
                    **spline,
                )
            )
            if k == 0:
                first_name = self._last_spline_name
        return out

    def _lake_sheet_rings(self, ring_pts: list[dict], water: float, name: str) -> list[list[dict]]:
        """#903: the ring of one Lake Generator as it is written, in one or
        more pieces:

        - without what lies under a ring already written (no sheet of water
          over another, but for a seam);
        - with a tongue out to the end of every stream that meets this
          water (no bare bed between the two);
        - with points enough that the curve the spline is drawn as does
          not cross itself (the water lies inside the straight lines
          between the points either way).

        A ring none of this touches comes back as it is. Counted in
        ``lake_stats``: ``mouths`` and ``overlap_m2``, and for #906 ``fitted``
        (rings written in fewer points to fit the Lake Generator's limit)
        and ``mouths_left_out``."""
        try:
            from shapely.geometry import Polygon

            poly = Polygon([(p["x"], p["z"]) for p in ring_pts])
            if not poly.is_valid or poly.is_empty:
                return [ring_pts]
            parts, overlap = lake_sheets.clear_of(poly, self._lake_sheets)
            if self._river_ends is None:
                self._river_ends = lake_sheets.stretch_ends(self.river_stretches)
            out: list[list[dict]] = []
            for part in parts:
                # #906: tongues, graded points and untangling points all
                # count against the Lake Generator's limit; over it the lake
                # has no water. The ring is built to fit (written_ring).
                ring = lake_sheets.written_ring(
                    part, water, self._river_ends, self._lake_sheets,
                    LAKE_RING_MAX_POINTS,
                    untouched=ring_pts if part is poly else None, name=name,
                )
                pts, mouths, grown = ring.points, ring.mouths, ring.polygon
                if len(pts) < 3:
                    continue
                if ring.fitted:
                    self.lake_stats["fitted"] = self.lake_stats.get("fitted", 0) + 1
                if ring.mouths_left_out:
                    self.lake_stats["mouths_left_out"] = (
                        self.lake_stats.get("mouths_left_out", 0) + ring.mouths_left_out
                    )
                out.append(pts)
                # What a later ring gives way to is this water as the Lake
                # Generator lays it: inside the straight lines between the
                # points written, not inside the curve the spline is drawn
                # as (seen in Workbench: a ring cut to the curve left a
                # wedge of bare bed 0.7 m wide along a 15 m edge).
                self._lake_sheets.append(lake_sheets.sheet_polygon(pts) or grown)
                if mouths:
                    self.lake_stats["mouths"] = self.lake_stats.get("mouths", 0) + mouths
            if overlap > 0.0:
                self.lake_stats["overlap_m2"] = (
                    self.lake_stats.get("overlap_m2", 0.0) + overlap
                )
            return out
        except Exception as exc:  # noqa: BLE001 - the ring as it was is a valid lake
            logger.warning(f"{name}: lake sheet left as its ring ({exc})")
            return [lake_sheets.capped_ring(ring_pts, LAKE_RING_MAX_POINTS)]

    def _ring_holds_water(self, ring_pts: list[dict], level: float) -> bool:
        """#633: whether the finished ground along a river area's ring holds
        water at ``level``: False when the ground lies more than
        ``RIVER_AREA_FLOAT_TOLERANCE_M`` below it along more than
        ``RIVER_AREA_MAX_FLOATING_SHARE`` of the ring (read every metre).
        There the Lake Generator's sheet would end in the air. True when
        there is no heightmap to read."""
        from config.rivers import (
            RIVER_AREA_FLOAT_TOLERANCE_M,
            RIVER_AREA_MAX_FLOATING_SHARE,
        )
        from services.utils.terrain_surface import sample_surface

        elevation = self.elevation_array
        if elevation is None or len(ring_pts) < 3:
            return True
        elevation = np.asarray(elevation)
        h, w = elevation.shape
        xs = np.array([p["x"] for p in ring_pts] + [ring_pts[0]["x"]], dtype=np.float64)
        zs = np.array([p["z"] for p in ring_pts] + [ring_pts[0]["z"]], dtype=np.float64)
        along = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(zs)))))
        if along[-1] <= 0:
            return True
        s = np.arange(0.0, along[-1], 1.0)
        cols = np.interp(s, along, xs) / self.terrain_width * (w - 1)
        rows = (h - 1) - np.interp(s, along, zs) / self.terrain_depth * (h - 1)
        ground = sample_surface(elevation, cols, rows)
        floating = float(np.mean(ground < level - RIVER_AREA_FLOAT_TOLERANCE_M))
        return floating <= RIVER_AREA_MAX_FLOATING_SHARE

    def _lake_level_for_ring(self, ring_pts: list[dict]) -> Optional[float]:
        """The water level under a lake ring (#492): the median of the
        heightmap's per-pixel lake levels at the vertices inside the ring.
        None when there is no level raster, or no levelled vertex inside.

        #569: while the river areas are written (``_ring_level_source``),
        it reads their own flat-area levels instead, and only when at least
        ``RIVER_AREA_MIN_LEVEL_COVERAGE`` of the vertices inside have one:
        a sloping river area that touches a lake must not take the lake's
        level from the few vertices of the buffered ring that reach it."""
        levels = self.lake_level
        min_coverage = 0.0
        if self._ring_level_source is not None:
            from config.rivers import RIVER_AREA_MIN_LEVEL_COVERAGE

            levels = self._ring_level_source
            min_coverage = RIVER_AREA_MIN_LEVEL_COVERAGE
        if levels is None or not ring_pts:
            return None
        levels = np.asarray(levels)
        if levels.shape != (self.vertex_count_z, self.vertex_count_x):
            return None
        h, w = levels.shape
        xs = np.array([p["x"] for p in ring_pts], dtype=np.float64)
        zs = np.array([p["z"] for p in ring_pts], dtype=np.float64)
        cols = xs / self.terrain_width * (w - 1)
        rows = (h - 1) - zs / self.terrain_depth * (h - 1)
        c0 = max(int(np.floor(cols.min())), 0)
        c1 = min(int(np.ceil(cols.max())), w - 1)
        r0 = max(int(np.floor(rows.min())), 0)
        r1 = min(int(np.ceil(rows.max())), h - 1)
        if c1 < c0 or r1 < r0:
            return None
        # A big lake: step through the box so the candidates stay bounded.
        span = (c1 - c0 + 1) * (r1 - r0 + 1)
        step = max(1, int(np.ceil(np.sqrt(span / (LAKE_LEVEL_MAX_SAMPLES * 4)))))
        cc, rr = np.meshgrid(
            np.arange(c0, c1 + 1, step), np.arange(r0, r1 + 1, step),
        )
        cc = cc.ravel()
        rr = rr.ravel()
        import shapely
        ring = shapely.Polygon(np.column_stack([cols, rows]))
        if not ring.is_valid:
            ring = ring.buffer(0)
        inside = shapely.contains_xy(ring, cc.astype(np.float64), rr.astype(np.float64))
        vals = levels[rr[inside], cc[inside]]
        n_inside = vals.size
        vals = vals[np.isfinite(vals)]
        if vals.size == 0 or vals.size < min_coverage * n_inside:
            return None
        return round(float(np.median(vals)), 3)

    @staticmethod
    def _buffer_local_ring(
        local_points: list[dict], buffer_m: float, close_m: float = 0.0,
    ) -> list[dict]:
        """
        Dilate a projected ring outward by *buffer_m* metres in the XZ plane
        (issue #160 — lake splines were flush with the OSM shoreline, leaving
        no margin for the Lake Generator).

        Elevation for each new vertex is taken from the nearest source vertex:
        the shoreline is at a near-constant level by definition, and the
        bathymetry pass owns the bed below it, so re-sampling the DEM outside
        the original ring would only pull in bank terrain that the water
        surface should sit below.

        A buffer that fails or degenerates returns the input unchanged — the
        margin is a nicety, never a reason to lose the lake.

        ``close_m`` (#622): a tongue of land less than twice that wide
        between two stretches of the grown ring is inside it
        (``building_water.grown_ring``).
        """
        if buffer_m <= 0 or len(local_points) < 3:
            return local_points
        try:
            from shapely.geometry import Polygon
        except ImportError:  # pragma: no cover - shapely is a hard dep
            return local_points
        try:
            poly = Polygon([(p["x"], p["z"]) for p in local_points])
            if not poly.is_valid:
                poly = poly.buffer(0)
            from services.building_water import grown_ring
            grown = grown_ring(poly, buffer_m, close_m)  # mitre — keeps shape
            if grown.is_empty:
                return local_points
            # A buffer can merge a ring into a MultiPolygon-free single shape;
            # take the largest exterior if shapely hands back a collection.
            if grown.geom_type == "MultiPolygon":
                grown = max(grown.geoms, key=lambda g: g.area)
            if not hasattr(grown, "exterior") or grown.exterior is None:
                return local_points
            coords = list(grown.exterior.coords)[:-1]  # drop closing duplicate
            if len(coords) < 3:
                return local_points
            # A buffer invents coordinates, so most of these miss the exact-hit
            # dict and land on the KD-tree — still vastly cheaper than the
            # per-point linear scan this replaced (#170).
            index = ElevationIndex(local_points)
            return [
                {"x": cx, "y": index.y(cx, cz), "z": cz} for cx, cz in coords
            ]
        except Exception:  # pragma: no cover - defensive
            logger.warning("Lake ring buffer failed; emitting unbuffered ring")
            return local_points

    def _ring_misses_terrain(self, local_points: list[dict]) -> bool:
        """True when the ring does not overlap the terrain rectangle at all
        (a forest beyond the map edge that the padded WGS84 pre-clip let
        through). A clip that fails on a ring that does overlap is a loss,
        and is reported as one."""
        try:
            from shapely.geometry import Polygon, box
            from shapely.validation import make_valid
        except ImportError:  # pragma: no cover - shapely is a hard dep
            return False
        if len(local_points) < 3:
            return False
        poly = Polygon([(p["x"], p["z"]) for p in local_points])
        if not poly.is_valid:
            poly = make_valid(poly)
        terrain = box(0.0, 0.0, self.terrain_width, self.terrain_depth)
        return not poly.intersects(terrain) or poly.intersection(terrain).area == 0

    def _clip_ring_to_terrain(
        self, local_points: list[dict]
    ) -> list[list[dict]]:
        """
        Clip a projected ring (list of ``{x,y,z}`` local-metre dicts) to the
        terrain rectangle, returning a list of valid closed rings (no closing
        duplicate). Uses shapely polygon intersection so boundary crossings
        follow the terrain edge instead of producing a chord across the map.

        Falls back to the legacy in-bounds point filter when shapely is
        unavailable.
        """
        margin = 1.0
        try:
            from shapely.geometry import Polygon, box, MultiPolygon
            from shapely.validation import make_valid
        except ImportError:
            in_bounds = [
                pt for pt in local_points
                if -margin <= pt["x"] <= self.terrain_width + margin
                and -margin <= pt["z"] <= self.terrain_depth + margin
            ]
            return [in_bounds] if len(in_bounds) >= 3 else []

        if len(local_points) < 3:
            return []

        poly = Polygon([(p["x"], p["z"]) for p in local_points])
        if not poly.is_valid:
            poly = make_valid(poly)
        clip_box = box(-margin, -margin,
                       self.terrain_width + margin, self.terrain_depth + margin)
        try:
            clipped = poly.intersection(clip_box)
        except Exception:  # noqa: BLE001 - geometry op blew up; drop the ring
            return []
        if clipped.is_empty:
            return []

        if isinstance(clipped, Polygon):
            polys = [clipped]
        elif isinstance(clipped, MultiPolygon):
            polys = list(clipped.geoms)
        elif hasattr(clipped, "geoms"):  # GeometryCollection
            polys = [g for g in clipped.geoms if isinstance(g, Polygon)]
        else:
            return []

        # Build the elevation index once for the whole ring rather than
        # rescanning `local_points` for every clipped coordinate (#170): a
        # clip reuses source vertices except where the ring crosses the
        # terrain edge, so almost every lookup is an exact dict hit.
        index = ElevationIndex(local_points)
        rings: list[list[dict]] = []
        for part in polys:
            if part.is_empty or part.exterior is None:
                continue
            coords = list(part.exterior.coords)[:-1]  # drop closing dup
            if len(coords) < 3:
                continue
            rings.append([
                {"x": cx, "y": index.y(cx, cz), "z": cz}
                for cx, cz in coords
            ])
        return rings

    @staticmethod
    def _nearest_y(points: list[dict], x: float, z: float) -> float:
        """
        Elevation of the original projected point nearest ``(x, z)``.

        Kept for single-shot callers; anything answering more than a couple of
        queries against the same point list should build an
        :class:`~services.spline_cleanup.ElevationIndex` instead.
        """
        if not points:
            return 0.0
        nearest = min(
            points, key=lambda p: (p["x"] - x) ** 2 + (p["z"] - z) ** 2
        )
        return nearest["y"]

    @staticmethod
    def _ensure_simple_ring(pts: Optional[list[dict]]) -> Optional[list[dict]]:
        """
        Guarantee the ring is a valid, simple (non-self-intersecting) polygon.

        Returns the (possibly buffer(0)-repaired) ring, or ``None`` if it cannot
        be made simple. Without shapely the ring is returned unchanged.
        """
        if not pts or len(pts) < 3:
            return None
        try:
            from shapely.geometry import Polygon
        except ImportError:
            return pts
        poly = Polygon([(p["x"], p["z"]) for p in pts])
        if poly.is_valid:
            return pts
        repaired = poly.buffer(0)
        if repaired.is_empty or getattr(repaired, "geom_type", "") != "Polygon":
            return None
        coords = list(repaired.exterior.coords)[:-1]
        if len(coords) < 3:
            return None
        index = ElevationIndex(pts)  # #170 — was a scan of `pts` per coordinate
        return [
            {"x": cx, "y": index.y(cx, cz), "z": cz}
            for cx, cz in coords
        ]

    def _render_closed_spline(
        self,
        ring_pts: list[dict],
        entity_prefix: str,
        index: int,
        comment_suffix: str = "",
        child_prefab: Optional[str] = None,
        naming_kind: Optional[str] = None,
        feature_properties: Optional[dict] = None,
        holes_local: Optional[list] = None,
        origin: Optional[dict] = None,
        entity_name: Optional[str] = None,
        keep_clear_ring: Optional[list[dict]] = None,
    ) -> str:
        """Render a closed SplineShapeEntity from a local-metre ring.

        ``origin`` is where the entity is written (the ring's first point
        when None); ``entity_name`` names it outright; ``keep_clear_ring``
        is the ring trees keep clear of when it is not ``ring_pts`` itself
        (empty for none). The three are for a lake written as several
        pieces (#905, ``_render_lake_sheet``)."""
        reference = generator_child_reference(child_prefab) if child_prefab else None
        if (
            reference and reference[0] == LAKE_GENERATOR_CLASS
            and len(ring_pts) + 1 > LAKE_GENERATOR_MAX_WRITTEN_POINTS
        ):
            # #906: one point over the limit and the lake has no water. No
            # ring should come here that long (written_ring builds them to
            # fit); this is the net under every path that writes one.
            logger.warning(
                f"{entity_prefix}_{index}: lake ring of {len(ring_pts)} points "
                f"simplified to fit the Lake Generator (#906)"
            )
            ring_pts = lake_sheets.capped_ring(
                ring_pts, LAKE_GENERATOR_MAX_WRITTEN_POINTS - 1,
            )
            self.lake_stats["capped"] = self.lake_stats.get("capped", 0) + 1
        # Close the spline: append a final ShapePoint that repeats the origin
        local_points = ring_pts + [ring_pts[0]]

        if origin is None:
            origin = local_points[0]
        point_defs = []
        for j, pt in enumerate(local_points):
            rel_x = pt["x"] - origin["x"]
            rel_y = pt["y"] - origin["y"]
            rel_z = pt["z"] - origin["z"]
            point_defs.append(
                f'   ShapePoint sp_{j} {{\n'
                f'    Position {rel_x:.3f} {rel_y:.3f} {rel_z:.3f}\n'
                f'   }}'
            )

        child_block = ""
        if reference:
            # The generator hangs under its shape in an anonymous child
            # block, in the form Workbench itself saves (contract §11.22):
            #
            #   SplineShapeEntity Forest_x {
            #    coords …
            #    Points { … }
            #    {
            #     ForestGeneratorEntity : "{GUID}Prefabs/WEGenerators/…et" {
            #      coords 0 0 0
            #     }
            #    }
            #   }
            #
            # Measured on 94 forests written this way (#308): every one
            # loads as a live generator under its spline. It loads EMPTY:
            # a generator builds only when Workbench calls OnShapeChanged.
            cls, guid = reference
            # #308: a forest with a recipe is planted once every layer is
            # known (_plant_forests). Its place is held by a token line
            # inside the generator's block.
            pending = None
            recipe = FOREST_RECIPES.get(child_prefab)
            if self.plant_trees and naming_kind == "Forest" and recipe:
                pending = {
                    "token": f"@@TREES:{len(self._pending_forests)}@@",
                    "ring": [(p["x"], p["z"]) for p in ring_pts],
                    "holes": list(holes_local or []),
                    # As printed below: tree coordinates are relative to
                    # the generator, which sits on the spline's origin.
                    "origin": tuple(
                        float(f"{origin[axis]:.3f}") for axis in ("x", "y", "z")
                    ),
                    "recipe": recipe,
                    "generator": child_prefab,
                }
                self._pending_forests.append(pending)
            instance = self._render_prefab_instance(
                cls=cls, guid=guid, path=child_prefab,
                extra_lines=[pending["token"]] if pending else None,
            )
            child_block = (
                " {\n"
                + "".join(f"  {line}\n" for line in instance.splitlines())
                + " }\n"
            )
            self.generator_children[cls] = self.generator_children.get(cls, 0) + 1
        elif child_prefab:
            # issue #198: this used to emit
            # ``${<addon GUID>}<path> { coords 0 0 0 }``. That reference
            # does not resolve in a .layer — Workbench creates no entity
            # and logs nothing — which is exactly how every building in
            # every generated map was lost. A catalogue entry without a
            # per-file resource GUID (config/forests.py has them; the lake
            # catalogue has none yet) is refused loudly rather than
            # written as an unresolvable reference.
            logger.error(
                "Child prefab %r requested for a closed spline, but "
                "generator child prefabs have no verified resource GUID "
                "yet — omitting the child block rather than emitting an "
                "unresolvable addon-GUID reference (issue #198). The "
                "spline footprint is still written; wire the generator "
                "onto it in World Editor.",
                child_prefab,
            )

        # Pick a descriptive entity name when the caller has supplied a
        # naming_kind. Otherwise fall back to the legacy sequential ID
        # so callers that haven't migrated still get a valid file.
        comment_extra = comment_suffix or ""
        if naming_kind and self._namer is not None:
            if entity_name is None:
                entity_name = self._namer.make_name(
                    naming_kind,
                    properties=feature_properties or {},
                    x_local=origin["x"],
                    z_local=origin["z"],
                )
            paints = expected_surface(naming_kind, feature_properties or {})
            if paints:
                self._record_surface(entity_name, paints)
                paints_token = f" // paints: {paints}"
                comment_extra = (
                    comment_extra + paints_token if comment_extra
                    else paints_token
                )
        elif entity_name is None:
            entity_name = f"{entity_prefix}_{index}"
        self._last_spline_name = entity_name

        if naming_kind == "Lake":
            # #308: no tree in the water.
            clear = ring_pts if keep_clear_ring is None else keep_clear_ring
            if clear:
                self._keep_clear_ring(
                    [(p["x"], p["z"]) for p in clear], TREE_WATER_CLEARANCE_M,
                    holes=holes_local,
                )

        if naming_kind == "Forest":
            # For import_manifest.json. `generator_fq` is null for a type
            # without a generator: the spline is an outline.
            self.forest_splines.append({
                "entity": entity_name,
                "layer": "vegetation",
                "forest_type": (feature_properties or {}).get("forest_type"),
                "generator_fq": (
                    f"{{{reference[1]}}}{child_prefab}" if reference else None
                ),
                "point_count": len(local_points),
                # Filled by _plant_forests.
                "tree_count": 0,
            })
            if child_block and self._pending_forests and \
                    self._pending_forests[-1].get("name") is None and \
                    self._pending_forests[-1]["token"] in child_block:
                self._pending_forests[-1]["name"] = entity_name
                self._pending_forests[-1]["record"] = self.forest_splines[-1]

        return (
            f'SplineShapeEntity {entity_name} {{{comment_extra}\n'
            f' coords {origin["x"]:.3f} {origin["y"]:.3f} {origin["z"]:.3f}\n'
            f' Points {{\n'
            + "\n".join(point_defs) + "\n"
            f' }}\n'
            + child_block
            + f'}}'
        )

    def _mission_image_lines(self) -> str:
        """The header's picture fields (#658), as vanilla headers name them;
        nothing when no picture was written (a dangling reference is worse
        than none)."""
        from services.mission_preview import MISSION_IMAGE_FIELDS

        if not self.preview:
            return ""
        ref = f'{{{self.preview_guid}}}{self.preview["edds"]}'
        return "".join(f' {field} "{ref}"\n' for field in MISSION_IMAGE_FIELDS)

    def _generate_mission_conf(self) -> str:
        """Mission header: names the scenario world, as vanilla GM headers do.

        It pointed at the base world until #319; Bohemia's plugin and every
        vanilla Game Master header point at the scenario sub-scene. Fields
        are the plugin template's plus ``SystemsConfig``, which every vanilla
        GM header carries: it loads the persistence system, without which a
        server cannot save what a Game Master places.
        """
        return f'''SCR_MissionHeader {{
 World "{{{self.scenario_ent_guid}}}Worlds/{self.scenario_name}.ent"
 SystemsConfig "{{{SCENARIO_SYSTEMS_CONFIG_GUID}}}{SCENARIO_SYSTEMS_CONFIG}"
 m_sName "{self.map_name}"
{self._mission_image_lines()} m_sGameMode "{SCENARIO_GAME_MODE_NAME}"
 m_iPlayerCount {SCENARIO_PLAYER_COUNT}
}}
'''


def _clip_to_zone(shapes, zone) -> list:
    """``shapes`` cut to ``zone`` (#755): what lies outside is dropped, a
    polygon wholly inside is kept as it is. Only the area of a cut polygon
    is kept, never the stray line or point where it grazes the zone's edge.
    Anything that is not a polygon is kept whole."""
    import shapely

    if not shapes:
        return []
    shapely.prepare(zone)
    out = []
    for shape in shapes:
        if shape is None or shape.is_empty:
            continue
        if shape.geom_type not in ("Polygon", "MultiPolygon"):
            out.append(shape)
            continue
        if zone.contains(shape):
            out.append(shape)
            continue
        if not zone.intersects(shape):
            continue
        cut = shape.intersection(zone)
        parts = [
            g for g in getattr(cut, "geoms", [cut])
            if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty
        ]
        out.extend(parts)
    return out


def _concat_planted(parts):
    """Several ``PlantedForest`` as one (the empty one for none)."""
    from services.forest_planter import _EMPTY, PlantedForest

    parts = [p for p in parts if len(p)]
    if not parts:
        return _EMPTY
    fields = ("kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")
    return PlantedForest(**{f: np.concatenate([getattr(p, f) for p in parts]) for f in fields})


def _subset_planted(planted, keep):
    """The objects of ``planted`` where ``keep`` is true."""
    from services.forest_planter import PlantedForest

    fields = ("kind", "x", "y", "z", "pitch", "yaw", "roll", "scale")
    return PlantedForest(**{f: getattr(planted, f)[keep] for f in fields})
