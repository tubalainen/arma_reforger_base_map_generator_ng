"""
import_manifest.json — the machine-readable import contract.

``SETUP_GUIDE.md`` tells a human how to import a generated map. This module
states the same facts for a program: every value a tool needs to drive the
Workbench import, in one versioned file at the project root.

Design rules, all of them load-bearing:

* **Derived, never hand-maintained.** Every number comes from ``metadata`` (the
  same dict ``SETUP_GUIDE.md`` is rendered from) or from ``webapp/config/``.
  Nothing downstream may re-derive a value this file can state — the rule that
  makes ``/api/detect-countries`` return the authoritative grid instead of
  letting the browser estimate it.
* **Guide and manifest share their sources.** Mask order comes from
  ``mask_import_order()`` and axis parsing from ``parse_grid_string()``,
  both used by the guide generator too. Two files drifting apart is the
  failure mode here, and this project has been bitten by it before, so
  ``tests/test_import_manifest.py`` asserts the manifest agrees with the
  guide text for the same job.
* **Per-axis everywhere.** Terrain is one rectangle; anything that reduces it
  to a single number is a regression (issue #197).
* **Paths are root-relative to the packaged ZIP** (``Sourcefiles/heightmap.asc``),
  not the flat pre-``organize_export_structure`` names that
  ``metadata["enfusion_import"]`` carries.
* **No invented resource references.** A prefab is quoted as ``{GUID}path``
  only where config already has the GUID; otherwise ``null``, because a bare
  path silently resolves to nothing in Workbench. Surface materials carry
  both: ``material_path`` (the Resource Browser path) and, since #305,
  ``material_resource`` (``{GUID}path.emat`` as a terrain's material list
  stores it), ``null`` when config has no GUID for the material.

A consumer must check ``schema_version`` and refuse a major version it does
not know.
"""

import logging
from pathlib import Path
from typing import Any, Optional

from config.enfusion import (
    APP_VERSION,
    ARMA_REFORGER_GUID,
    IMPORT_MANIFEST_FILENAME,
    IMPORT_MANIFEST_SCHEMA_VERSION,
    MAP_BACKGROUND_PROPERTY,
    MAP_DATA_DIR,
    MAP_GEOMETRY_PROPERTY,
    MAX_SURFACES_PER_BLOCK,
    NAVMESH_PROJECTS,
    SCENARIO_PREFAB_CLASS,
    SCENARIO_PREFAB_GUIDS,
    SCENARIO_PREFABS,
    SCENARIO_WORLD_PREFIX,
    SURFACE_BASE,
    SURFACE_LAYER_WEIGHT_BITS,
    SURFACE_MATERIAL_MAP,
    surface_material_resource,
    ZERO_HEIGHT_TO_ENTITY_FRACTION,
    navmesh_map_max_y,
    navmesh_files,
    mask_import_order,
    parse_grid_string,
)
from services.entity_naming import terrain_entity_name
from config.terrain import (
    BLOCKS_PER_TILE,
    DEFAULT_GRID_CELL_SIZE,
    DEFAULT_HEIGHT_SCALE,
    TERRAIN_TILE_FACES,
)

logger = logging.getLogger(__name__)

# Where the packaged ZIP keeps each kind of file; mirrors
# services.export_service.organize_export_structure.
SOURCEFILES_DIR = "Sourcefiles"
REFERENCE_DIR = "Reference"


def _in_sourcefiles(filename: Optional[str]) -> Optional[str]:
    """``"satellite_map.png"`` -> ``"Sourcefiles/satellite_map.png"``.

    Any directory part already present is dropped: metadata records the flat
    pre-move name, and some fields have carried a full path historically.
    """
    if not filename:
        return None
    return f"{SOURCEFILES_DIR}/{Path(str(filename)).name}"


def _coverage_percent(coverage_per_surface: dict, surface: str) -> Optional[float]:
    """Mask coverage as a float percentage, or None when not recorded."""
    entry = coverage_per_surface.get(surface) or {}
    try:
        return round(float(entry.get("percentage")), 4)
    except (TypeError, ValueError):
        return None


def _forests_wst(map_name: str, forest_trees: dict) -> dict:
    """``forests.wst`` (#740): how the importer builds the trees into
    ``Worlds/<map>.wst``.

    On a build copy of the project whose layers folder holds only
    ``build_layers``, it runs Workbench ``-builddata PC <tmp> -metaFiles``
    (no ``-exitAfterInit``), checks that the log's ``streamable <bytes>
    <N>`` shows N == ``expected_streamable``, copies the ``.wst`` next to
    ``Worlds/<map>.ent`` and puts ``replacement`` in place of
    ``replace_layer``. ``build`` is false when no tree reached the layer.
    """
    wst = forest_trees.get("wst") or {}
    build = bool(wst.get("build"))
    layers = f"Worlds/{map_name}_Layers"
    return {
        "build": build,
        "build_layers": ["default.layer", "vegetation.layer"],
        "expected_streamable": int(wst.get("expected_streamable") or 0),
        "wst_file": f"Worlds/{map_name}.wst",
        "replace_layer": f"{layers}/vegetation.layer",
        "replacement": wst.get("replacement") if build else None,
        "streaming_block": wst.get("streaming_block"),
        "world_bounds": wst.get("world_bounds"),
    }


def build_import_manifest(
    map_name: str,
    metadata: dict,
    road_splines: Optional[list] = None,
    forest_splines: Optional[list] = None,
) -> dict:
    """
    Build the import manifest for one generated map.

    Pure: no file IO, no clock, no config mutation — the same inputs always
    give the same dict, which is what makes it cheap to test. ``generated_at``
    is reused from ``metadata`` rather than read from the clock so the
    manifest and ``metadata.json`` always carry the same timestamp.

    Args:
        map_name: Sanitized project name (the ``<MapName>`` of the ZIP).
        metadata: The full metadata dict, as written to ``metadata.json`` and
            handed to ``SetupGuideGenerator``.
        road_splines: ``EnfusionProjectGenerator.road_splines`` — one entry per
            ``SplineShapeEntity`` actually written to ``roads.layer``. Omitted
            or empty means no road splines were emitted, which is a legitimate
            outcome for an area with no mapped roads.
        forest_splines: ``EnfusionProjectGenerator.forest_splines`` — one
            entry per forest spline written to ``vegetation.layer``, with
            the generator it carries (or null).

    Returns:
        The manifest as a JSON-serialisable dict.
    """
    hm = metadata.get("heightmap", {}) or {}
    elev = metadata.get("elevation", {}) or {}
    surf = metadata.get("surface_masks", {}) or {}
    roads_meta = metadata.get("roads", {}) or {}
    satellite = metadata.get("satellite", {}) or {}
    enfusion = metadata.get("enfusion_import", {}) or {}
    settings = enfusion.get("recommended_settings", {}) or {}
    coverage = surf.get("coverage", {}) or {}
    coverage_per_surface = coverage.get("per_surface", {}) or {}

    # --- terrain geometry, per axis -------------------------------------
    # Heightmap rasters are (N+1)^2 vertices; the terrain grid is N faces.
    # Prefer the explicit grid string and fall back to vertices-minus-one.
    vertex_x, vertex_z = parse_grid_string(hm.get("dimensions"))
    faces_x, faces_z = parse_grid_string(
        hm.get("terrain_grid_size") or settings.get("terrain_grid_size")
    )
    if not faces_x and vertex_x:
        faces_x, faces_z = max(vertex_x - 1, 0), max(vertex_z - 1, 0)

    size_x, size_z = parse_grid_string(
        hm.get("terrain_size_m") or settings.get("terrain_size")
    )
    cell_size = hm.get("grid_cell_size_m", settings.get("grid_cell_size", DEFAULT_GRID_CELL_SIZE))
    height_scale = elev.get("dialog_height_scale", settings.get("height_scale", DEFAULT_HEIGHT_SCALE))

    terrain_name = terrain_entity_name(map_name)
    terrain = {
        # #531: the terrain entity's name in default.layer. Workbench finds
        # the terrain data by it, relative to the world's folder, so the
        # importer writes the terrain to `data_dir` (Worlds/<name>/<name>.terr,
        # tiles in .Data/<name>_<i>.ttile). A package without this field used
        # the fixed name "Terrain".
        "entity_name": terrain_name,
        "data_dir": f"Worlds/{terrain_name}",
        "terr": f"Worlds/{terrain_name}/{terrain_name}.terr",
        # What the user types into the New Terrain dialog, per axis.
        "grid_size_faces": {"x": faces_x, "z": faces_z},
        "is_square": faces_x == faces_z,
        "cell_size_m": cell_size,
        "blocks_per_tile": BLOCKS_PER_TILE,
        "tile_size_faces": TERRAIN_TILE_FACES,
        "height_scale": height_scale,
        "height_scale_is_engine_default": height_scale == DEFAULT_HEIGHT_SCALE,
        "zero_height_to_entity_percent": round(ZERO_HEIGHT_TO_ENTITY_FRACTION * 100),
        "surface_layer_weight_bits": SURFACE_LAYER_WEIGHT_BITS,
        "max_surfaces_per_block": MAX_SURFACES_PER_BLOCK,
        # Derived, stated so nothing downstream multiplies it out again.
        "size_m": {"x": size_x, "z": size_z},
        "tiles": {
            "x": faces_x // TERRAIN_TILE_FACES if faces_x else 0,
            "z": faces_z // TERRAIN_TILE_FACES if faces_z else 0,
        },
        "heightmap_vertices": {"x": vertex_x, "z": vertex_z},
    }

    # --- heightmap -------------------------------------------------------
    heightmap = {
        "asc": _in_sourcefiles(enfusion.get("heightmap_file") or "heightmap.asc"),
        "png": _in_sourcefiles(enfusion.get("heightmap_png") or "heightmap.png"),
        "format": hm.get("format"),
        # Editor-space metres. A coastal map keeps sea level at world Y=0
        # (land_datum_m == 0, absolute heights, #193); an inland map is
        # re-datumed so its lowest LAND point is world Y=0 and the values are
        # relative to land_datum_m (#165, #269). Water beds go negative.
        "min_elevation_m": elev.get("min_elevation_m"),
        "max_elevation_m": elev.get("max_elevation_m"),
        "land_datum_m": elev.get("land_datum_m"),
        "absolute_min_elevation_m": elev.get("absolute_min_elevation_m"),
        "absolute_max_elevation_m": elev.get("absolute_max_elevation_m"),
        "is_coastal_map": elev.get("is_coastal_map"),
        "source": elev.get("source"),
        # Import dialog switches. `resample_heights` MUST stay false: the .asc
        # already holds metres, and resampling with the field
        # defaults flattens the map into a 0-1 m strip (issue #120).
        "invert_x_axis": settings.get("invert_x_axis", False),
        "invert_z_axis": settings.get("invert_z_axis", True),
        "resample_heights": False,
    }

    # --- surfaces --------------------------------------------------------
    surfaces_present = surf.get("surfaces_present") or surf.get("surfaces") or []
    default_surface = coverage.get("recommended_default", SURFACE_BASE)
    # Same call the guide's Step 3.4 table makes: most specific first, every
    # surface whose PNG was written, and never the filled default layer — so
    # `default_layer` + `masks` is exactly the set of mask files shipped (#267).
    mask_order = mask_import_order(surfaces_present, default_surface=default_surface)

    masks = []
    for order, surface in enumerate(mask_order, start=1):
        masks.append({
            "order": order,
            "surface": surface,
            # The Resource Browser path, and the {GUID}path reference a
            # terrain's material list needs (#305).
            "material_path": SURFACE_MATERIAL_MAP.get(surface),
            "material_resource": surface_material_resource(
                SURFACE_MATERIAL_MAP.get(surface)
            ),
            "mask": _in_sourcefiles(f"surface_{surface}.png"),
            "coverage_percent": _coverage_percent(coverage_per_surface, surface),
        })

    default_material = SURFACE_MATERIAL_MAP.get(
        default_surface, coverage.get("recommended_default_material")
    )
    surfaces = {
        # Covers 100% of the terrain, applied with "Fill surface layer"
        # (SETUP_GUIDE Step 3.2). It is NOT one of `masks`: painting it from a
        # mask would duplicate the base layer, and the Atlas 2 rule is that
        # the dirt-type surfaces composite on top of it.
        "default_layer": {
            "surface": default_surface,
            "material_path": default_material,
            "material_resource": surface_material_resource(default_material),
            "mask": _in_sourcefiles(f"surface_{default_surface}.png"),
            "coverage_percent": _coverage_percent(coverage_per_surface, default_surface),
        },
        "mask_format": surf.get("format"),
        "masks": masks,
        # Present in the surface list but no mask was written (empty or
        # below threshold), so nothing to import.
        "skipped_surfaces": surf.get("skipped_surfaces") or [],
    }

    # --- satellite -------------------------------------------------------
    sat_dims = parse_grid_string(satellite.get("dimensions"))
    satellite_block = None
    if satellite:
        satellite_block = {
            "file": _in_sourcefiles(satellite.get("file") or enfusion.get("satellite_map")),
            "dimensions": {"x": sat_dims[0], "z": sat_dims[1]},
            "source": satellite.get("source"),
            "format": satellite.get("format"),
        }

    # --- paved airfield (#462) -------------------------------------------
    # Optional: present only when an airfield was paved. 255 = paved; the
    # importer sets the colour map's alpha to 255 - value there, which the
    # runway concrete and edge-line materials need (UseAlphaMulSatmap).
    paved_mask = metadata.get("paved_mask") or {}
    paved_block = None
    if paved_mask.get("file"):
        paved_block = {
            "mask": _in_sourcefiles(paved_mask["file"]),
            "dimensions": paved_mask.get("dimensions"),
            "metres_per_pixel": paved_mask.get("metres_per_pixel"),
            "row_0": "north",
            "meaning": "255 = paved runway, taxiway or apron: colour-map alpha 0",
            "paved_m2": paved_mask.get("paved_m2"),
        }

    # --- colours over the surfaces' (#630) -------------------------------
    # Optional: present only when a place has a colour of its own (a golf
    # course). An importer that paints the colour map from the surface
    # layers blends it in (services.colour_overlay states the arithmetic);
    # colour_map.png has it already.
    overlay = surf.get("colour_overlay") or {}
    overlay_block = None
    if overlay.get("file"):
        overlay_block = {
            "file": _in_sourcefiles(overlay["file"]),
            "dimensions": overlay.get("dimensions"),
            "row_0": "north",
            "format": "8-bit RGBA PNG, sRGB, straight alpha",
            "noise_scale": overlay.get("noise_scale"),
            "meaning": (
                "colour = surfaces * (1 - a) + rgb * a, a = alpha / 255; the "
                "colour map's variation factor f becomes "
                "1 + (f - 1) * (1 - a * (1 - noise_scale))"
            ),
        }

    # --- airfield road generators (importer #21) ---------------------------
    # The edge band, edge lines and skid marks are RoadGeneratorEntity
    # splines in airfield.layer, not in roads.layer. An importer that builds
    # every road generator builds these too, so their count and names are
    # stated here; it expects roads.spline_count + road_generator_count.
    # null when airfield.layer carries none.
    airfield_gens = list(metadata.get("airfield_road_generators") or [])
    airfield_block = None
    if airfield_gens:
        airfield_block = {
            "layer": f"Worlds/{map_name}_Layers/airfield.layer",
            "generator_entity_class": "RoadGeneratorEntity",
            "road_generator_count": len(airfield_gens),
            "road_generators": airfield_gens,
        }

    # --- roads -----------------------------------------------------------
    splines = list(road_splines or [])
    # #314: each spline whose prefab has a known GUID carries its
    # RoadGeneratorEntity in the layer already (`generator_in_layer` per
    # spline); an importer attaches one only where that is false. The
    # generators load empty unless their road is written under them too
    # (#353, `road_in_layer` per spline). `roads_built_in_layer` is true only
    # when every generator carries its road: then nothing needs a rebuild.
    generator_count = sum(1 for s in splines if s.get("generator_in_layer"))
    road_count = sum(
        1 for s in splines if s.get("generator_in_layer") and s.get("road_in_layer")
    )
    roads = {
        "generator_entity_class": "RoadGeneratorEntity",
        "generators_in_layer": generator_count > 0,
        "generator_count": generator_count,
        "road_count": road_count,
        # Generators written empty because their prefab's road child is not
        # known (never a guessed ID): they build only in Workbench.
        "generators_without_road": generator_count - road_count,
        "roads_built_in_layer": generator_count > 0 and road_count == generator_count,
        "layer": f"Worlds/{map_name}_Layers/roads.layer",
        "spline_count": len(splines),
        "segment_count": roads_meta.get("total_segments"),
        "by_surface": roads_meta.get("by_surface") or {},
        "reference_csv": f"{REFERENCE_DIR}/roads_reference.csv",
        "splines": splines,
    }

    # --- forests (#308) ----------------------------------------------------
    # A forest spline carries its generator, and since #308 the trees too,
    # written under the generator the way Workbench saves a built forest.
    # `trees_in_layer` and `tree_count` come from the count that reached
    # the layer, never from the intention: a run whose planting step did
    # not run says false and 0, and its generators are empty.
    forest_list = list(forest_splines or [])
    forest_trees = metadata.get("forest_trees") or {}
    # #316: tree rows, hedges and single trees are in the same layer.
    tree_lines = list(forest_trees.get("tree_lines") or [])
    single_trees = int(forest_trees.get("single_tree_count") or 0)
    orchards = list(forest_trees.get("orchards") or [])
    # #392: the shrubs in front of the forests' open-facing edges.
    edge_shrubs = int(forest_trees.get("edge_shrub_count") or 0)
    tree_count = (
        sum(int(f.get("tree_count") or 0) for f in forest_list)
        + sum(int(r.get("tree_count") or 0) for r in tree_lines)
        + single_trees
        + sum(int(r.get("tree_count") or 0) for r in orchards)
        + edge_shrubs
    )
    forests = {
        "generator_entity_class": "ForestGeneratorEntity",
        "layer": f"Worlds/{map_name}_Layers/vegetation.layer",
        "spline_count": len(forest_list),
        "generator_count": sum(1 for f in forest_list if f.get("generator_fq")),
        "trees_in_layer": tree_count > 0,
        "tree_entity_class": forest_trees.get("entity_class") or "Tree",
        "tree_count": tree_count,
        "tree_density_factor": forest_trees.get("density_factor", 1.0),
        "splines": forest_list,
        "tree_lines": tree_lines,
        "single_tree_count": single_trees,
        "orchards": orchards,
        "edge_shrub_count": edge_shrubs,
        "edge_length_m": forest_trees.get("edge_length_m", 0.0),
        "wst": _forests_wst(map_name, forest_trees),
    }

    # --- Workshop addons the project needs (#309) --------------------------
    # Filled by the pipeline from what the project generator wrote. An
    # importer must have each of these installed before it opens the
    # project: Workbench refuses a project whose dependency it cannot find.
    required_addons = [
        {
            "name": dep.get("name"),
            "addon_id": dep.get("addon_id"),
            "addon_guid": dep.get("addon_guid"),
            "measured_version": dep.get("measured_version"),
            "buildings": dep.get("buildings"),
            # #355 step 2: Rail Enfusion Redux, for its track pieces.
            **({"rail_pieces": dep["rail_pieces"]} if dep.get("rail_pieces") else {}),
        }
        for dep in ((metadata.get("object_pack") or {}).get("dependencies") or [])
        if dep.get("addon_guid")
    ]

    # --- verification ----------------------------------------------------
    # Plain facts a tool can re-read after importing and compare. Deliberately
    # not named after any Workbench API's field names.
    verification = {
        "terrain_grid_faces": {"x": faces_x, "z": faces_z},
        "terrain_size_m": {"x": size_x, "z": size_z},
        "cell_size_m": cell_size,
        "heightmap_vertices": {"x": vertex_x, "z": vertex_z},
        # Masks to import, NOT mask files: the default layer's PNG ships too
        # but is filled, so the PNG count on disk is this plus one.
        "expected_mask_count": len(masks),
        "expected_road_spline_count": len(splines),
        "expected_forest_spline_count": forests["spline_count"],
        "expected_forest_generator_count": forests["generator_count"],
        "expected_tree_count": tree_count,
        "min_elevation_m": elev.get("min_elevation_m"),
        "max_elevation_m": elev.get("max_elevation_m"),
    }

    # --- navmesh -----------------------------------------------------------
    # The AI world is in the scenario; its navmesh is built in Workbench.
    # `map_max_y` is the ceiling the scenario's SCR_AIWorld already carries
    # (raised from the prefab's 1000 m when the ground needs it, #319).
    # `files` (#496): the file each project's NavmeshWorldComponent names,
    # whose `.nmn.meta` (that GUID, no `.nmn`) the package carries. A
    # headless `NavmeshGeneratorMain -autogenerate` saves each project there.
    navmesh = {
        "map_max_y": navmesh_map_max_y(elev.get("max_elevation_m")),
        "projects": [project for project, _component, _settings in NAVMESH_PROJECTS],
        "files": [
            {"project": f["project"], "nmn": f["nmn"], "guid": f["guid"]}
            for f in navmesh_files(map_name)
        ],
    }

    lakes = metadata.get("lakes") or {"with_generator": 0, "without_level": 0}

    manifest = {
        "schema_version": IMPORT_MANIFEST_SCHEMA_VERSION,
        "generator": {
            "name": metadata.get("generator", "Arma Reforger Base Map Generator"),
            "app_version": APP_VERSION,
            "generated_at": metadata.get("generated_at"),
        },
        "project": {
            "map_name": map_name,
            "addon_gproj": "addon.gproj",
            # The base world: terrain, roads, buildings. Open this one for
            # terrain work.
            "world": f"Worlds/{map_name}.ent",
            "layers_dir": f"Worlds/{map_name}_Layers",
            # The Game Master scenario, a sub-scene of `world` (#319): game
            # mode and AI world. The mission header names this one; open it
            # to play and to build the navmesh.
            "scenario_world": f"Worlds/{SCENARIO_WORLD_PREFIX}{map_name}.ent",
            "scenario_layers_dir": f"Worlds/{SCENARIO_WORLD_PREFIX}{map_name}_Layers",
            "setup_guide": "SETUP_GUIDE.md",
            # #658: the scenario's preview picture ({"edds", "source",
            # "size"}), named by the mission header's m_sIcon,
            # m_sLoadingScreen and m_sPreviewImage; its .tif source sits
            # beside it (e.g. for the Workshop publish dialog). None when the
            # map had no satellite or colour map to make it from.
            "mission_preview": metadata.get("mission_preview"),
            # The base game, plus the addon of every object pack whose
            # prefabs the layers contain (#309) -- the same list addon.gproj
            # carries. `required_addons` says what each extra GUID is.
            "depends_on": [ARMA_REFORGER_GUID] + [
                dep["addon_guid"] for dep in required_addons
            ],
            "required_addons": required_addons,
        },
        "terrain": terrain,
        "heightmap": heightmap,
        "surfaces": surfaces,
        "satellite": satellite_block,
        "paved": paved_block,
        "colour_overlay": overlay_block,
        "roads": roads,
        # #589: the road and decal splines the engine is expected to build
        # with "invalid segments" (Workbench's red fans): their curve bends
        # tighter than half the road's width. 0 is the goal; the generator
        # fits every spline for it. Absent counts mean the check did not run.
        "road_spline_check": metadata.get("road_spline_check") or {"splines_checked": 0},
        "airfield": airfield_block,
        "forests": forests,
        "verification": verification,
        "navmesh": navmesh,
        # #355: the railways the map was given a track bed for (step 1: the
        # bed and its ballast, no rails). Always present, so
        # `{"detected": false}` positively states a map without rail.
        "railways": metadata.get("railways") or {"detected": False},
        # #361: the power lines placed (base game). Always present, like
        # `railways`: `{"detected": false}` states a map without lines, and
        # `fetched: false` that OSM was never had for them.
        "powerlines": metadata.get("powerlines") or {"detected": False},
        # #492: the lake splines given a Lake Generator. Its water is
        # drawn once the generator is built (OnShapeChanged), like a forest.
        "lakes": lakes,
        # #569: the streams, rivers and canals given water, one spline per
        # wet stretch with a RiverEntity (`with_water`), and the river areas
        # carved flat given a Lake Generator. Always present:
        # `{"detected": false}` states a map without flowing water planned.
        "rivers": _rivers(metadata.get("rivers")),
        # #492: the in-game map, exported by Workbench from the scenario.
        "in_game_map": _in_game_map(map_name, lakes),
        # #389: the fences, walls and guard rails laid (base game), each a
        # line with its wall generator and its pieces built.
        "barriers": metadata.get("barriers") or {"detected": False},
        # #390: runways and taxiways built, masts, towers and boulders placed.
        "landmarks": _landmarks(metadata.get("landmarks")),
        # #375: the road bridges' decks, and the ground cut under them.
        "road_bridges": _road_bridges(metadata.get("bridges")),
        # #422: the stones scattered over the land (base game).
        "stones": _stones(metadata.get("stones")),
        # #883: "Ruins only": the buildings written as ruins.
        "building_ruins": _building_ruins(metadata.get("building_ruins")),
        # Forest decoration, phase 1: stumps, snags, fallen trees and bushes
        # under the forest generators (in their tree_count), logs and branch
        # piles in forest_decor.layer (base game).
        "forest_decor": _forest_decor(metadata.get("forest_decor"), map_name),
        # Forest decoration phase 2: hunting gear, anthills, bark-beetle traps
        # and timber stacks in forest_furniture.layer (base game).
        "forest_furniture": _forest_furniture(metadata.get("forest_furniture")),
        # #467: the street lights and farm yard lights placed (base game).
        "street_lights": _street_lights(metadata.get("street_lights")),
        # #590: the white edge posts along the major roads (base game).
        "road_delineators": _road_delineators(metadata.get("road_delineators")),
        # #490: the place names in locations.layer (base game), and their
        # source. Always present: `{"detected": false}` states a map without.
        "place_names": _place_names(metadata.get("place_names")),
    }
    # Plan 5 C: the military areas' fences (in barriers.layer), gates, guard
    # posts, bunkers and range posts (military.layer, base game). Only on a
    # map with a military area: any other manifest is what it was.
    if metadata.get("military"):
        manifest["military"] = {"detected": bool(metadata["military"].get("bases")
                                                 or metadata["military"].get("placed")),
                                **metadata["military"]}
    # #765: the bar gates across the roads (bar_gates.layer, base game). Only
    # on a map with a mapped road barrier.
    if metadata.get("bar_gates"):
        manifest["bar_gates"] = dict(metadata["bar_gates"])
    # #893: the cliffs across the roads that leave the map
    # (edge_barriers.layer, base game). Only on a map a road leaves.
    if metadata.get("edge_barriers"):
        manifest["edge_barriers"] = dict(metadata["edge_barriers"])
    return manifest


def _place_names(block: Optional[dict]) -> dict:
    """#490: ``detected`` is true when locations.layer holds a name."""
    block = dict(block or {})
    return {"detected": bool(sum((block.get("placed") or {}).values())), **block}


def _rivers(block: Optional[dict]) -> dict:
    """#569: ``detected`` is true when the water layer has river water: a
    RiverEntity on a stretch, or a Lake Generator on a river area. A
    RiverEntity draws its water straight from the layer (measured in the
    World Editor, Tools 1.9.0.42); its flow map is a Workbench build
    (``WorldEditorAPI.RegenerateFlowMaps``), named after its ``GUID``."""
    block = dict(block or {})
    detected = bool(block.get("with_water") or block.get("areas_with_generator"))
    return {"detected": detected, **block}


def _in_game_map(map_name: str, lakes: dict) -> dict:
    """#492: where the map exporter runs, what it writes, and what to set."""
    scenario = f"{SCENARIO_WORLD_PREFIX}{map_name}"
    return {
        "export_world": f"Worlds/{scenario}.ent",
        "map_entity": {
            "class": SCENARIO_PREFAB_CLASS["map"],
            "layer": f"Worlds/{scenario}_Layers/default.layer",
            "prefab_fq": f"{{{SCENARIO_PREFAB_GUIDS['map']}}}{SCENARIO_PREFABS['map']}",
        },
        "geometry_file": f"{MAP_DATA_DIR}/{scenario}.topo",
        "raster_file": f"{MAP_DATA_DIR}/{scenario}.tga",
        "properties": {
            "geometry": MAP_GEOMETRY_PROPERTY,
            "background": MAP_BACKGROUND_PROPERTY,
        },
        "water_expected": bool(lakes.get("with_generator")),
    }


def _street_lights(block: Optional[dict]) -> dict:
    """#467: ``detected`` is true when lights.layer holds a lamp."""
    block = dict(block or {})
    return {"detected": bool(block.get("lamps")), **block}


def _road_delineators(block: Optional[dict]) -> dict:
    """#590: ``detected`` is true when delineators.layer holds a post; the
    posts are base-game, so no addon dependency."""
    block = dict(block or {})
    return {"detected": bool(block.get("posts")), "addon": None, **block}


def _stones(block: Optional[dict]) -> dict:
    """#422: ``detected`` is true when stones.layer holds a stone."""
    block = dict(block or {})
    return {"detected": bool(block.get("stone_count")), **block}


def _building_ruins(block: Optional[dict]) -> dict:
    """``detected`` is true when a building was written as a ruin (#883)."""
    block = dict(block or {})
    return {"detected": bool(block.get("ruins")), **block}


def _forest_decor(block: Optional[dict], map_name: str) -> dict:
    """``detected`` is true when a decoration object was written."""
    block = dict(block or {})
    if block.get("layer"):
        block["layer"] = f"Worlds/{map_name}_Layers/{block['layer']}"
    return {**block, "detected": bool(block.get("tree_objects") or block.get("debris_count"))}


def _forest_furniture(block: Optional[dict]) -> dict:
    """Forest decoration phase 2: ``detected`` is true when
    forest_furniture.layer holds an object; ``placed`` counts per kind (a
    timber stack once), ``by_prefab`` the entities on disk per prefab."""
    block = dict(block or {})
    return {"detected": bool(block.get("object_count")), "layer": "forest_furniture.layer",
            **block}


def _landmarks(block: Optional[dict]) -> dict:
    """#390: ``detected`` is true when a runway or taxiway was built or a
    mast, tower or boulder placed."""
    block = dict(block or {})
    air = block.get("aeroways") or {}
    built = int(air.get("runway") or 0) + int(air.get("taxiway") or 0)
    return {"detected": bool(built or block.get("placed")), **block}


def _road_bridges(bridges: Optional[dict]) -> dict:
    if not bridges or not (bridges.get("bridge_ways") or bridges.get("failed")):
        return {"detected": False}
    return {"detected": True, **bridges}


def write_import_manifest(
    output_dir: Path,
    map_name: str,
    metadata: dict,
    road_splines: Optional[list] = None,
    forest_splines: Optional[list] = None,
) -> Optional[Path]:
    """
    Write ``import_manifest.json`` to the project root.

    Non-fatal by contract (CLAUDE.md: every service failure is non-fatal) —
    a manifest we failed to build must not cost the user a map that generated
    fine, so this logs a warning and returns None.

    Returns the written path, or None on failure.
    """
    import json

    try:
        manifest = build_import_manifest(
            map_name, metadata, road_splines, forest_splines,
        )
        path = Path(output_dir) / IMPORT_MANIFEST_FILENAME
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, ensure_ascii=False)
        return path
    except Exception as exc:  # noqa: BLE001 - never abort a finished generation
        logger.warning(f"import_manifest.json not written: {exc}", exc_info=True)
        return None
