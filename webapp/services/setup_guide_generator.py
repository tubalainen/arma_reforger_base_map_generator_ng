"""
Comprehensive Enfusion Workbench setup guide generator.

Generates a personalised, step-by-step SETUP_GUIDE.md with:
- Pre-computed terrain values (no calculations for the user)
- Exact UI paths in Enfusion Workbench
- Verification checkpoints after each phase
- Contextual warnings (save+reload, block saturation, etc.)
- Coverage statistics and recommended defaults
- Troubleshooting section

Replaces the previous bare-bones IMPORT_GUIDE.md.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path

from services.entity_naming import terrain_entity_name
from config.roads import ROAD_DITCH_DEPTH_M, ROAD_DITCH_DEPTH_RANGE_M
from config.lakes import (
    LAKE_GENERATOR_MAX_WRITTEN_POINTS,
    LAKE_RING_MAX_POINTS,
    LAKE_SURFACE_BELOW_LEVEL_M,
)
from config.buildings import (
    BUILDING_STREAM_GAP_MIN_AREA_M2,
    building_catalogue,
    select_building_prefab,
)
from services.river_water import stream_water_half_width_m as stream_gap_margin_m
from config.object_packs import SCANDI_OBJECTS
from config.forests import FOREST_GENERATOR_MEASURED, KNOWN_FOREST_PREFABS
from config.forest_trees import (
    FOREST_RECIPES,
    TALL_TREE_BUILDING_CLEARANCE_M,
    TREE_BUILDING_CLEARANCE_M,
    TREE_NOT_PLANTED_REASONS,
    TREE_ROAD_CLEARANCE_M,
    TREE_WATER_CLEARANCE_M,
)

from config.enfusion import (
    APP_VERSION,
    SURFACE_MATERIAL_MAP,
    SURFACE_MATERIAL_ALTERNATIVES,
    SURFACE_MATERIAL_VERIFIED,
    SURFACE_IMPORT_ORDER,
    SURFACE_BASE,
    IMPORT_MANIFEST_FILENAME,
    mask_import_order,
    parse_grid_string,
    DEFAULT_ADDON_DIR,
    MANDATORY_BOOTSTRAP_KEYS,
    SCENARIO_WORLD_PREFIX,
    SOUND_MAP_PROPERTY,
    NAVMESH_DEFAULT_MAP_MAX_Y,
    navmesh_map_max_y,
    navmesh_files,
    scenario_ent_guid,
    WORLD_PREFABS,
    resolve_ambient_prefab,
)

logger = logging.getLogger(__name__)

# The OSM tags that land in each size-classed building category, for the
# Step 6.3 table. The mapping itself is services.feature_extractor's; the
# prefabs and the size cuts come from config.buildings (#214).
BUILDING_SIZE_CLASS_TAGS = {
    "Building_House": "`house` / `detached`",
    "Building_Residential": "`residential`",
    "Building_Generic": "`yes` (no detail)",
    # #397: Lantmäteriet's outbuildings, farm buildings and other small
    # structures on Swedish maps.
    "Building_Outbuilding": "`outbuilding` / `cowshed` / `stable` / `sty` / `farm_auxiliary` (Sweden: Lantmäteriet outbuildings)",
    "Building_Barn": "`barn`",
    # #564: the church ladder and the technical buildings.
    "Building_Church": "`church` / `chapel` / `cathedral`",
    "Building_Service": "`service` / `transformer_tower`",
    # Plan 5 C (#572): tagged military buildings and those inside a base.
    "Building_Military": "`military` / `barracks` (and buildings inside a military area)",
    "Building_Bunker": "`bunker`",
}


def _prefab_name(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".et")


def building_size_cuts(
    category: str, pack: str | Sequence[str] | None = None,
) -> list[tuple[str, str, float]]:
    """``(smaller, larger, cut_m2)`` for each neighbouring pair in a size class.

    Found by bisecting ``select_building_prefab`` itself between the two
    footprints, so the guide quotes whatever the selector actually does rather
    than a re-derivation of it that could drift. ``pack`` is the object pack
    or packs the map was generated with (#309, #766); their catalogue is then
    the one quoted.
    """
    from config.buildings import prefab_footprint_m2

    ladder = building_catalogue(pack)[1].get(category, ())
    cuts = []
    for small, large in zip(ladder, ladder[1:]):
        lo, hi = math.log(prefab_footprint_m2(small)), math.log(prefab_footprint_m2(large))
        for _ in range(60):
            mid = (lo + hi) / 2
            if select_building_prefab(category, math.exp(mid), pack=pack) == small:
                lo = mid
            else:
                hi = mid
        cuts.append((small, large, math.exp((lo + hi) / 2)))
    return cuts


def building_size_class_cell(category: str, pack: str | Sequence[str] | None = None) -> str:
    """``Shed_01` under ~35 m², `House_Village_E_1I01` ~35–161 m², …``."""
    cuts = building_size_cuts(category, pack)
    if not cuts:
        return ""
    parts = []
    lower = None
    for small, _large, cut in cuts:
        name = f"`{_prefab_name(small)}`"
        parts.append(
            f"{name} under ~{cut:.0f} m²" if lower is None
            else f"{name} ~{lower:.0f}–{cut:.0f} m²"
        )
        lower = cut
    parts.append(f"`{_prefab_name(cuts[-1][1])}` from ~{lower:.0f} m²")
    return ", ".join(parts)


# #565: what the golf courses, car parks and sports grounds add to each
# surface, appended to the guide's import checks and its file table.
SITE_GUIDE_VERIFICATION: dict[str, str] = {
    "asphalt": "; so should car parks, pedestrian squares, hard courts and running tracks",
    "gravel": "; so should gravel car parks and courts, and golf cart paths",
    "dirt": "; so should clay courts and horse tracks",
    "sand": "; golf bunkers and beach-volleyball courts are sand too",
    "fell": "; so should a golf course's rough",
    "lawn": "; golf fairways, greens and tees and grass sports pitches are lawn too, and their ground is level; the rest of a golf course, outside its woods and its rough, is lawn as well",
}
SITE_GUIDE_MASKS: dict[str, str] = {
    "asphalt": ", car parks, pedestrian squares, hard courts",
    "gravel": ", gravel car parks, golf cart paths",
    "dirt": ", clay courts",
    "sand": ", golf bunkers",
    "fell": ", golf rough",
    "lawn": ", golf courses (fairways, greens, tees and the unmapped rest), grass pitches",
}


class SetupGuideGenerator:
    """
    Generates a comprehensive, context-aware SETUP_GUIDE.md.

    All values in the guide are pre-computed from generation metadata —
    the user never needs to calculate anything themselves.
    """

    def __init__(self, map_name: str, metadata: dict):
        """
        Initialize the guide generator.

        Args:
            map_name: Sanitized map/project name.
            metadata: Full generation metadata dict (same as metadata.json).
        """
        self.map_name = map_name
        self.metadata = metadata

        # Extract commonly used values
        self.hm = metadata.get("heightmap", {})
        self.elev = metadata.get("elevation", {})
        self.surf = metadata.get("surface_masks", {})
        self.roads = metadata.get("roads", {})
        # #314: road generators written under the road splines, from the
        # count the roads layer wrote. Absent (older metadata, tests): none.
        road_generators = metadata.get("road_generators") or {}
        self.road_spline_count = int(road_generators.get("splines") or 0)
        self.road_generator_count = int(road_generators.get("generators") or 0)
        # #353: of those, the generators written with their road built.
        self.road_built_count = int(road_generators.get("roads_built") or 0)
        self.features = metadata.get("features", {})
        self.satellite = metadata.get("satellite", {})
        self.input_data = metadata.get("input", {})
        self.enfusion = metadata.get("enfusion_import", {})
        self.settings = self.enfusion.get("recommended_settings", {})
        self.coord_info = metadata.get("coordinate_transform", {})
        self.feature_sources = metadata.get("feature_sources", {})
        self.raster_validation = metadata.get("raster_validation", {})
        # Configured sources that failed and fell back (services.degraded_run).
        self.degraded_run = metadata.get("degraded_run") or []
        self.degraded_keys = {d.get("key") for d in self.degraded_run}
        # #308: what the project generator planted, from the count it
        # wrote. Absent (older metadata, tests) means no trees.
        self.forest_trees = metadata.get("forest_trees") or {}
        # #375: the decks over the bridge ways (map_generator.note_bridges).
        self.bridges = metadata.get("bridges") or {}
        # #334: the pipes under the ditch entrances (map_generator.note_culverts).
        self.culverts = metadata.get("culverts") or {}
        self.tree_count = int(self.forest_trees.get("tree_count") or 0)
        # #309: the object pack the buildings were chosen from, and the
        # Workshop addons the written project actually depends on.
        object_pack = metadata.get("object_pack") or {}
        # #766: several packs, in order; `selected` alone in older metadata.
        self.object_pack_keys = tuple(
            object_pack.get("packs")
            or ([object_pack["selected"]] if object_pack.get("selected") else [])
        )
        self.object_pack_reason = object_pack.get("reason")
        self.required_addons = list(object_pack.get("dependencies") or [])

        # Coverage data
        self.coverage = self.surf.get("coverage", {})
        self.coverage_per_surface = self.coverage.get("per_surface", {})
        self.recommended_default = self.coverage.get("recommended_default", "grass")
        self.default_material = self.coverage.get(
            "recommended_default_material",
            SURFACE_MATERIAL_MAP.get("grass", "Grass_02.emat"),
        )

        # Only surfaces actually generated (non-empty masks)
        # Falls back to full SURFACE_IMPORT_ORDER for backwards compatibility
        self.surfaces_present = set(
            self.surf.get("surfaces_present", ["grass"] + list(SURFACE_IMPORT_ORDER))
        )

        # Terrain grid, per axis. Enfusion's TerrainEntity supports non-square
        # terrain — the New Terrain dialog takes a grid size for X and one for
        # Z — so every section reads these instead of assuming X == Z, which
        # used to print "1280 x 1280" for a 1281x641 heightmap and walk the
        # user into a terrain that did not match their rasters (issue #197).
        self.vertex_x, self.vertex_z = self._parse_dimensions()
        self.face_x = self.vertex_x - 1 if self.vertex_x > 0 else 0
        self.face_z = self.vertex_z - 1 if self.vertex_z > 0 else 0
        self.is_square = self.face_x == self.face_z

    def _parse_dimensions(self) -> tuple[int, int]:
        """Parse ``heightmap.dimensions`` ("WxH") into vertex counts.

        Delegates to ``config.enfusion.parse_grid_string`` so the guide and
        ``import_manifest.json`` cannot disagree about which axis is which.
        """
        return parse_grid_string(self.hm.get("dimensions"))

    @property
    def grid_size_str(self) -> str:
        """``"1280 x 1280"`` / ``"10240 x 6272"`` — always both axes."""
        if not self.face_x:
            return "?"
        return f"{self.face_x} × {self.face_z}"

    @property
    def satellite_void_note(self) -> str:
        """Warn about a hole in the imagery, if the raster contract found one.

        A lost tile in a tiled fetch composites as solid black rather than
        failing, so the user can otherwise only discover it by importing the
        map and looking at it (SE_59N_14E shipped 7% black).
        """
        sat = (self.raster_validation or {}).get("satellite") or {}
        void = sat.get("nodata_fraction") or 0
        if void <= 0.005:
            return ""
        return f"""
> **⚠ This map's satellite image has a gap.** {void:.0%} of
> `satellite_map.png` is solid black — no imagery source covered that part of
> the area. The picture is only a reference now (the import below takes
> `colour_map.png`), so nothing in game is black, and the terrain, surfaces
> and roads are unaffected. Shift or shrink your selection if you want the
> reference picture whole.
"""

    @property
    def shape_note(self) -> str:
        """One-line reminder when the terrain is not square.

        The dialog has separate width and height inputs plus a sync button,
        tooltip *"Synchronize width and height to create square terrain"*,
        which is **on** by default. Square is the opt-in toggle, not a rule.
        The tooltip is quoted verbatim rather than described, because naming a
        Workbench control from memory is how the guide starts lying — see
        docs/ENFUSION_CONTRACT.md. (Strings confirmed by OrcVole against
        Tools 1.8.0.13, issue #197.)
        """
        if self.is_square:
            return ""
        return (
            " — **rectangular terrain**: the width and height inputs are "
            "synchronised by default. Turn off the sync button (tooltip: "
            '*"Synchronize width and height to create square terrain"*) '
            "before entering the second value"
        )

    # -----------------------------------------------------------------------
    # What world height 0 means (#269)
    # -----------------------------------------------------------------------
    # The exported heights are re-datumed before export (heightmap_generator
    # step 5b). On a coastal map the datum is 0, so the .asc holds absolute
    # metres and sea level is world 0, on the engine's ocean plane (#193). On
    # an inland map the lowest land point becomes world 0 (#165), so the .asc
    # holds metres relative to it and a real altitude is datum + world height.
    # The guide used to state the coastal rule everywhere. Branch on the
    # numeric datum, not the coastal flag: the datum is what the numbers in
    # the .asc are actually relative to.

    @property
    def land_datum_m(self) -> float:
        try:
            return float(self.elev.get("land_datum_m") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    @property
    def heights_are_absolute(self) -> bool:
        return abs(self.land_datum_m) < 0.05

    @property
    def datum_altitude(self) -> str:
        """``"22.4 m above sea level"`` / ``"3.0 m below sea level"``."""
        d = self.land_datum_m
        side = "above" if d >= 0 else "below"
        return f"{abs(d):.1f} m {side} sea level"

    @property
    def height_units(self) -> str:
        """What the numbers in the .asc are, for tables and notes."""
        if self.heights_are_absolute:
            return "**absolute metres above sea level** (sea level = world 0)"
        return (
            "**metres relative to the land datum** (world 0 = the lowest land "
            f"point, {self.datum_altitude})"
        )

    @property
    def height_range_note(self) -> str:
        if self.heights_are_absolute:
            return "absolute, sea level = 0"
        return f"relative to the land datum; world 0 = {self.datum_altitude}"

    @property
    def world_zero_note(self) -> str:
        """The Height scale note's sentence on what world 0 is (a "> " quote)."""
        if self.heights_are_absolute:
            below = (
                "the carved seabed goes below it"
                if self.elev.get("is_coastal_map")
                else "anything below sea level goes below it"
            )
            return (
                "the heightmap is imported as **absolute\n"
                "> metres above sea level** — sea level is world **0**, land "
                f"rises above it and\n> {below}."
            )
        return (
            "the heightmap is imported as **metres\n"
            "> relative to the land datum** — this is an inland map, so its "
            "lowest land\n"
            f"> point ({self.datum_altitude}) is world **0**, land rises above "
            "it and\n> carved lake and river beds go below it. Add "
            f"**{self.land_datum_m:.1f} m** to an\n> editor height to get "
            "the real altitude above sea level."
        )

    def generate(self, output_dir: Path) -> Path:
        """
        Generate the full SETUP_GUIDE.md.

        Args:
            output_dir: Directory to write the guide into.

        Returns:
            Path to the generated guide file.
        """
        sections = [
            self._header(),
            self._required_addons_banner(),
            self._degraded_run_banner(),
            self._for_experts(),
            self._quick_reference(),
            self._quick_path(),
            self._prerequisites(),
            self._phase_project_setup(),
            self._phase_terrain_creation(),
            self._phase_bootstrap_entities(),
            self._phase_surface_painting(),
            self._phase_satellite_map(),
            self._phase_roads(),
            self._phase_vegetation_water(),
            self._phase_testing(),
            self._phase_navmesh(),
            self._phase_ingame_map(),
            self._known_limitations(),
            self._appendix_files(),
            self._appendix_parameters(),
            self._appendix_troubleshooting(),
            self._appendix_data_sources(),
            self._appendix_next_steps(),
        ]

        content = "\n\n".join(s for s in sections if s)

        guide_path = output_dir / "SETUP_GUIDE.md"
        with open(guide_path, "w", encoding="utf-8") as f:
            f.write(content)

        logger.info(f"Generated SETUP_GUIDE.md: {guide_path}")
        return guide_path

    # -----------------------------------------------------------------------
    # Section generators
    # -----------------------------------------------------------------------

    def _header(self) -> str:
        return f"# {self.map_name} — Enfusion Workbench Setup Guide"

    def _required_addons_banner(self) -> str:
        """Name the Workshop addons the project needs before anything else.

        A project whose dependency Workbench cannot find does not open at
        all, so this cannot wait until the buildings section (#309).
        """
        if not self.required_addons:
            return ""
        def uses(dep) -> str:
            if dep.get("rail_pieces"):
                return f"{dep['rail_pieces']} railway track piece(s) in this map use it"
            parts = [f"{dep[key]} {what}" for key, what in (
                ("buildings", "building(s)"), ("objects", "other object(s)"),
                ("signs", "road sign(s)")) if dep.get(key)]
            return f"{', '.join(parts) or 'nothing'} in this map use it"

        items = "\n".join(
            f"> - **{dep.get('name')}** — Workshop ID `{dep.get('addon_guid')}` "
            f"({uses(dep)}; its "
            f"prefabs were measured on version {dep.get('measured_version')})"
            for dep in self.required_addons
        )
        off = []
        if any(not dep.get("rail_pieces") for dep in self.required_addons):
            if SCANDI_OBJECTS.key in self.object_pack_keys:
                off.append(
                    "To generate the same map without\n> Swedish Objects, untick its "
                    "switch on the generator page (API:\n> `\"scandi_objects\": \"none\"`); without "
                    "SFP Objects, untick **Regional\n> buildings** (API: `\"object_pack\": "
                    "\"none\"`). With both off the map has the\n> base game's buildings only."
                )
            else:
                off.append(
                    "To generate the same map with the\n> base game's buildings only, untick "
                    "**Regional buildings** on the generator\n> page (API: `\"object_pack\": \"none\"`)."
                )
        if any(dep.get("rail_pieces") for dep in self.required_addons):
            off.append(
                "To generate it without the railway\n> track (the track bed only, base game), "
                "send `\"features\": {\"rail_track\": false}`."
            )
        off_text = " ".join(off)
        several = len(self.required_addons) > 1
        need = ("Workshop addons. Get them" if several else "a Workshop addon. Get it")
        return f"""> **This project needs {need} before you open the project.**
>
{items}
>
> Download {"each" if several else "it"} from the Arma Reforger Workshop (search for the name in the
> game's Workshop browser). Workbench must be able to find the downloaded
> addon: without it the project **does not open**, and the log says
> `Addon '{self.map_name}' dependency '<ID>' can't be added`. This was tested on
> Tools 1.9.0.42 with the addon in the game's addon download folder and
> Workbench started with `-addonsDir` naming that folder.
>
> Anyone who plays the finished map needs the addon too; publishing the map
> to the Workshop lists it as a dependency. {off_text}"""

    def _degraded_run_banner(self) -> str:
        """Say up front that this map is missing data it was meant to have.

        Without it a failed download reads exactly like a clean run: the
        roads phase used to say "No roads were found in the selected area"
        after every Overpass mirror had failed (#281), and a 30 m fallback
        heightmap was only visible in Appendix D's source line (#279).
        """
        if not self.degraded_run:
            return ""
        items = "\n".join(
            f"> - **{d.get('title', '')}.** {d.get('detail', '')}"
            for d in self.degraded_run
        )
        return f"""> **⚠ This map was generated with missing or substitute data.** A
> data source failed, fell back to a substitute, or could only be used in part,
> and the map was finished as it stood. Everything below still works, but the
> map is not what this area should produce:
>
{items}"""

    def _for_experts(self) -> str:
        """Expert section (issue #156).

        Goal: a Reforger-map veteran can take this addon all the way through
        Workbench without reading the step-by-step phases below. Pure
        information — no how-to. Values, paths, dialog flags, gotchas.
        """
        dims = self.hm.get("dimensions", "unknown")
        cell_size = self.hm.get("grid_cell_size_m", 2.0)
        terrain_size = self.hm.get("terrain_size_m", "unknown")
        height_scale = self.elev.get("dialog_height_scale", 0.03125)
        min_elev = self.elev.get("min_elevation_m", 0.0)
        max_elev = self.elev.get("max_elevation_m", 0.0)
        is_default_scale = abs(height_scale - 0.03125) < 1e-9

        country_codes = self.input_data.get("countries", []) or []
        countries = ", ".join(country_codes) or "Unknown"
        crs = self.input_data.get("crs", "Unknown")
        ambient_prefab = resolve_ambient_prefab(country_codes).split("/")[-1]

        road_count = self.roads.get("total_segments", 0)
        by_surface = self.roads.get("by_surface", {})
        road_surface_str = (
            ", ".join(f"{k}: {v}" for k, v in by_surface.items()) if by_surface else "none"
        )

        lakes = self.features.get("lakes", 0)
        rivers = self.features.get("rivers", 0)
        forests = self.features.get("forest_areas", 0)
        buildings = self.features.get("buildings", 0)

        block_violations = self.surf.get("block_saturation", {}).get("violations", 0)
        total_blocks = self.surf.get("block_saturation", {}).get("total_blocks", 0)

        # Material table — only surfaces actually generated for this area.
        # "Surfaces present" — every generated mask plus the filled base
        # layer. NOT the mask import order (that is mask_import_order(),
        # which excludes the base surface); this list answers "what did the
        # generator produce for this map".
        present_ordered = [SURFACE_BASE] + [
            s for s in SURFACE_IMPORT_ORDER
            if s in self.surfaces_present and s != SURFACE_BASE
        ]
        mat_rows = []
        for surface_name in present_ordered:
            material = SURFACE_MATERIAL_MAP.get(surface_name, "Unknown.emat")
            material_short = material.split("/")[-1]
            pct = self.coverage_per_surface.get(surface_name, {}).get("percentage", "?")
            mark = " *(base layer — Fill Surface Layer (clear others))*" if surface_name == self.recommended_default else ""
            mat_rows.append(
                f"| `Sourcefiles/surface_{surface_name}.png` | `{material_short}` | {pct}%{mark} |"
            )
        mat_table = "\n".join(mat_rows)

        # #448: the colour map, never the photo (it turns grass white in game).
        sat_line = (
            "`Sourcefiles/colour_map.png` — the terrain's colour map, painted from the "
            "surfaces (not `satellite_map.png`: a photo turns grass and wheat white in game)"
            if self.surf.get("colour_map")
            else "*no colour map for this map — skip this import*"
        )

        height_scale_note = (
            "engine default — leave as-is"
            if is_default_scale
            else "non-default — this map's elevation span needs the larger value"
        )

        return f"""## For Experts

Everything you need to take this addon through Workbench without reading the
phases below. All numeric values are pre-computed for **this** generation.

### Map facts

| Property | Value |
|----------|-------|
| Project name / addon dir | `{self.map_name}` |
| Region | {countries} ({crs}) |
| Terrain grid size (faces) | **{self.grid_size_str}**{' (square)' if self.is_square else ' (rectangular)'} |
| Grid cell size | **{cell_size} m** |
| Terrain size | {terrain_size} |
| Heightmap dimensions | {dims} px (faces+1, 16-bit) |
| Heightmap units | {self.height_units} |
| Min / max elevation | **{min_elev:.1f} m** / **{max_elev:.1f} m** |
| Default surface | **{self.recommended_default}** → `{self.default_material.split('/')[-1]}` |
| Surface masks present | {len(present_ordered)} (`{', '.join(present_ordered)}`) |
| Block saturation violations | {block_violations} / {total_blocks} blocks |
| Road segments | {road_count} ({road_surface_str}) |
| Forests / lakes / rivers / buildings | {forests} / {lakes} / {rivers} / {buildings} |
| Bootstrap entities | auto-wired in `managers.layer` ({len(MANDATORY_BOOTSTRAP_KEYS)} + ambient `{ambient_prefab}`) |

### Dialog values that aren't the default

**New Terrain** (right-click `Terrain` entity → *Create new terrain…*)
- Terrain grid size X: **{self.face_x}**, Z: **{self.face_z}**{self.shape_note}
- Grid cell size: **{cell_size} m**
- Height scale: **{height_scale:.6g}** — {height_scale_note}
- Everything else: defaults

**Import Height Map** (Terrain Tool → Manage → *Import height map...*)
- File: `Sourcefiles/heightmap.asc`
- **Invert in Z axis: CHECK** (rows run N→S in source; importer reads S→N)
- **Resample heights: UNCHECK** (the .asc already carries heights in metres — do not rescale)
- *Lowest / Highest source height* fields are greyed out while Resample is off; ignore them
- **OK** → if **Nonundoable action** asks: **Yes** (the undo history is cleared)
- **Generate Normal/Vegetation Map** then opens by itself: **OK** (defaults). No separate normal-map click is needed after an import

**Import Satellite Map** (Terrain Tool → Manage → *Import satellite map...*)
- File: {sat_line}
- **Linear Color Space: OFF** (PNG is already sRGB)

### Mandatory `File > Save World` + reopen

After **both** the heightmap import *and* the satellite map import:
1. `File > Save World` (Ctrl+S) — **not** the Terrain Tool's Save button (that only writes `.terr`)
2. Close and reopen the world (double-click the `.ent` again)

Skipping either has been the documented root cause of NVTT crashes on reopen / first paint stroke (issues #120, #122, Atlas 2 p.8).

### Surface mask → material mapping

| Source mask | World Editor material | Coverage |
|-------------|-----------------------|----------|
{mat_table}

Import order is in `surface_assignments.json` (`surface_import_order`). Per Atlas 2, dirt-type surfaces are imported **before** grass-type surfaces. Add each material by dragging its `.emat` from the Resource Browser into the Paint tab's surface layer list, then apply its mask via right-click on that layer → *Priority Surface Mask Import from...*. For the base surface, right-click its layer → *Fill Surface Layer (clear others)* — never *Change Layer's Material...* on the default layer (NVTT crash trigger, issue #151).

### Roads

- One `SplineShapeEntity` per OSM segment in `Worlds/{self.map_name}_Layers/roads.layer`.
- {self._road_generator_quick_line()}
- Each spline header carries `// prefab: <name> | fq: {{GUID}}path.et`, the same prefab, for reference (a Workbench save drops `//` comments; `Reference/roads_reference.csv` keeps them).
- The heightmap is already level under the roads, across the width each suggested prefab builds (`built_width_m` per spline in `import_manifest.json`), and each spline takes its heights from that heightmap. Not levelled: bridges, tunnels, a road at the water's edge, and the ground a building stands on. A wider prefab than the suggested one reaches past the levelled strip, and so does a narrow asphalt road whose `RoadWidth` line is removed from its generator: it is then built at the prefab's 8 m.
- Optional: enable **Adjust Height Map** on the generator to carve roads into the terrain.

### Vegetation, water, buildings

{self._vegetation_quick_line()}
- `water.layer` — closed splines for lakes (`Lake_<name|quadrant>_NNN`), each flat at its water level with an `LG_Lake_01` Lake Generator; open splines for streams, rivers and canals, each wet stretch at its water surface with an `R_RiverMedium_01` river generator (water at once), the dry ones (ditches, drains, intermittent) bare.
- `buildings.layer` — every building footprint (OpenStreetMap; in Sweden Lantmäteriet Byggnader) is **already placed** as a stock Reforger prefab (`House_Village_E_1I01`, `ChurchSmall_E_01`, etc.). Buildings whose centroid landed on an asphalt road have been dropped (L12 de-conflict). Override per-category in `webapp/config/buildings.py::KNOWN_BUILDING_PREFABS`.
- `props.layer` — road signs from the SFP Objects pack on Swedish maps, where OSM marks a stop, a level crossing, a marked pedestrian crossing or a change of speed limit, and give-way triangles where a minor road meets a major one. No signs on other maps. On any map, the graves, headstones, sheds, vegetables and play equipment of the cemeteries, allotments and playgrounds (#566), and the goals of the football pitches (#736).{self._road_signs_note()}

### Files you'll actually touch

| File | Purpose |
|------|---------|
| `addon.gproj` | Add via Workbench → *Add Existing Project* |
| `Worlds/{self.map_name}.ent` | Open this world for all terrain work |
| `Worlds/{SCENARIO_WORLD_PREFIX}{self.map_name}.ent` | The Game Master scenario on top of it: open this one to play and to build the navmesh |
| `Sourcefiles/heightmap.asc` | Heightmap import (16-bit `.png` alternative present) |
| `Sourcefiles/colour_map.png` | Sat map import (the terrain's colour map) |
| `Sourcefiles/satellite_map.png` | Reference picture only, never imported |
| `Sourcefiles/surface_*.png` | Per-material masks |
| `Sourcefiles/heightmap_preview.png` | Visual sanity-check before/after import |
| `surface_assignments.json` | Mask → material map + Atlas 2 import order |
| `Reference/roads_reference.csv` | Per-segment road prefab list |
| `Reference/metadata.json` | Full per-generation data-source record |
| `{IMPORT_MANIFEST_FILENAME}` | Machine-readable import contract — every value in this guide, for tooling |

### Gotchas worth re-reading

- **Do not put the project inside OneDrive** — it fails to load.
- **Do not use *Change Layer's Material...* on the default surface layer** — NVTT crash on save/reopen (issue #151). Drag the `.emat` into the surface layer list and use *Fill Surface Layer (clear others)* on that layer.
- **Do not enable *Resample heights*** on `.asc` import — the default Lowest/Highest fields rescale the map to a 0–1 m strip and have crashed Workbench on reopen (issue #120).
- **`File > Save World`, not the Terrain Tool's Save button** — the latter only writes `.terr` and leaves the world unpersisted.
- **Block saturation**: if any block exceeds 5 surfaces, *Info & Diags* → Ctrl+X in the viewport shows red 3×3 indicators. Use *Merge* to reduce. Current violations: **{block_violations} / {total_blocks}**.
- **Sky / atmosphere** comes from the `GenericWorldEntity world {{ … }}` block written at the top of `default.layer` (v1.5.7+). Ocean materials are intentionally not shipped. On a map with sea, set them and build the shore map by hand (Step 6.2, *Sea and shore*), or the sea has no waves against the shore.
- **Do not run *World Editor Plugins → World Setup → Entities Setup* on this project** (new in Reforger 1.8). That plugin populates a *fresh* terrain with the basic world entities from `Configs/Workbench/WorldEditor/WorldSetupPlugin/1_BaseWorldSetup.conf`. This project already ships those entities in `default.layer` and `managers.layer`, so running it would duplicate them.
- **Normal map now feeds Far Hide (1.8)** — its alpha channel carries the grass coverage mask, so a stale normal map breaks long-range concealment as well as lighting. Regenerate via *Terrain Tool → Manage → Generate normal/vegetation map...* after any change to terrain height.
- **Arma Reforger 1.9 changes nothing in this project's format** — a map generated before 1.9 loads as it is. Two things are new for terrain makers. World Editor plugins that sculpt or paint through script may have stopped working, because 1.9 removed `WorldEditorAPI.ModifyHeightMap` and `ModifyLayers`; the built-in imports this guide uses are unaffected. And the reworked vehicle simulation takes grip, dust and mud from the surface under each wheel, so the road surface masks now change how a road drives, not only how it looks — do not skip painting them.

If anything in this section is unclear, the step-by-step phases below have the longer form with screenshots references. Otherwise, you're done with this section — open the project and go."""

    def _quick_reference(self) -> str:
        terrain_size = self.hm.get("terrain_size_m", "unknown")
        dims = self.hm.get("dimensions", "unknown")
        cell_size = self.hm.get("grid_cell_size_m", 2.0)
        min_elev = self.elev.get("min_elevation_m", 0)
        max_elev = self.elev.get("max_elevation_m", 0)
        height_scale = self.elev.get("dialog_height_scale", 0.03125)
        mask_count = self.surf.get("count", 5)
        road_count = self.roads.get("total_segments", 0)
        country_codes = self.input_data.get("countries", []) or []
        countries = ", ".join(country_codes) or "Unknown"
        crs = self.input_data.get("crs", "Unknown")

        block_violations = self.surf.get("block_saturation", {}).get("violations", 0)
        total_blocks = self.surf.get("block_saturation", {}).get("total_blocks", 0)
        ambient_prefab = resolve_ambient_prefab(country_codes).split("/")[-1]

        return f"""## Quick Reference Card

| Property | Value |
|----------|-------|
| **Terrain Size** | {terrain_size} |
| **Heightmap** | {dims} pixels |
| **Grid Cell Size** | {cell_size}m |
| **Height Range** | {min_elev:.1f}m to {max_elev:.1f}m ({self.height_range_note}) |
| **Height Scale** | {height_scale:.6g} (New Terrain dialog — default) |
| **Surface Masks** | {mask_count} included |
| **Recommended Default** | {self.recommended_default} ({self.default_material}) |
| **Block Violations** | {block_violations}/{total_blocks} blocks |
| **Road Segments** | {road_count} |
| **Region** | {countries} ({crs}) |
| **Bootstrap Entities** | {len(MANDATORY_BOOTSTRAP_KEYS)} + 1 ambient auto-wired |
| **Ambient Sound** | {ambient_prefab} |
| **Estimated Setup Time** | ~20-30 minutes |"""

    def _quick_path(self) -> str:
        """Compact 9-step summary for experienced World Editor creators."""
        cell_size = self.hm.get("grid_cell_size_m", 2.0)
        height_scale = self.elev.get("dialog_height_scale", 0.03125)

        return f"""## Quick Path (experienced users)

> Skip straight to the number you need. Every value is pre-computed — nothing to calculate.

1. **Copy** `{self.map_name}/` from the ZIP → `{DEFAULT_ADDON_DIR}\\`
2. **Add project** in Workbench launcher → `{self.map_name}\\addon.gproj` → open `{self.map_name}.ent`
3. **Create terrain** (right-click **Terrain** in hierarchy): grid `{self.face_x}×{self.face_z}`{'' if self.is_square else ' (turn off the width/height sync button first — this terrain is rectangular)'}, cell `{cell_size}m`, height scale `{height_scale:.6g}` (default)
4. **Import heightmap**: `Sourcefiles/heightmap.asc` — ✓ Invert Z axis, ✗ Resample heights, leave Disable blocks under height → **OK** → **Nonundoable action** (if asked): **Yes** → **Generate Normal/Vegetation Map** opens by itself: **OK** → **File > Save World** → reopen
5. **Paint surfaces** (Terrain Tool → Paint tab): drag each surface's `.emat` from the Resource Browser into the surface layer list; right-click the base surface's layer → **Fill Surface Layer (clear others)**; for every other surface right-click its layer → **Priority Surface Mask Import from...** → pick `Sourcefiles/surface_<name>.png`
6. **Import colour map**: Manage tab → **Import satellite map...** → `Sourcefiles/colour_map.png` (not the satellite photo: it turns grass white in game) — turn **off** Linear Color Space → **File > Save World** → reopen
7. **Roads**: {self._roads_overview_line()}
8. **Play**: save, open `Worlds/{SCENARIO_WORLD_PREFIX}{self.map_name}.ent` (the Game Master scenario), press F5
9. **Navmesh** (last, in the scenario): **Navmesh Tool** → `Generate` → Soldiers, BTRlike, LowRes → `Save Navmesh` → `Other`, into `Worlds/Navmeshes/` of this project under the names Phase 9 gives (the dialog opens in the game folder). `SCR_AIWorld` already names those files

> Full step-by-step instructions with screenshots references start at **Phase 1** below."""

    def _prerequisites(self) -> str:
        return """## Prerequisites

- **Arma Reforger Tools** installed via Steam (free DLC). Every prefab and
  material this project references is checked against **Arma Reforger
  1.9.0.37**; the Workbench menu and dialog names quoted in this guide were
  last confirmed on Tools 1.8.0.13
- At least **8 GB RAM** recommended for terrain operations
- **Do NOT** place the project folder inside a OneDrive directory — it will fail to load""" + "".join(
            f"\n- The Workshop addon **{dep.get('name')}** (`{dep.get('addon_guid')}`), "
            "downloaded before the project is opened — see the note at the top of this guide"
            for dep in self.required_addons
        )

    def _phase_project_setup(self) -> str:
        return f"""## Phase 1: Project Setup (5 minutes)

### Step 1.1: Copy Project Folder

Copy the entire **`{self.map_name}/`** folder from this ZIP to your Arma Reforger Workbench addons directory:

```
{DEFAULT_ADDON_DIR}\\{self.map_name}\\
```

You should see this structure inside:
```
{self.map_name}/
  addon.gproj
  Worlds/
  Missions/
  Sourcefiles/
  Reference/
  SETUP_GUIDE.md    (this file)
```

### Step 1.2: Open in Enfusion Workbench

1. Launch **Arma Reforger Tools** from Steam
2. In the Workbench launcher, click **Add Project** > **Add Existing Project**
3. Navigate to `{DEFAULT_ADDON_DIR}\\{self.map_name}\\addon.gproj`
4. Click **Open**
5. The project should appear in the Projects list with the name **"{self.map_name}"**

### Step 1.3: Open the World

1. In the **Resource Browser** (bottom panel), navigate to `Worlds/`
2. Double-click **`{self.map_name}.ent`** to open the world
3. The World Editor should open without errors

> **Two worlds, one terrain.** `{self.map_name}.ent` is the base world: terrain, roads,
> buildings. `{SCENARIO_WORLD_PREFIX}{self.map_name}.ent` is the **Game Master scenario**, a
> sub-scene that loads the base world and adds the game mode and the AI world
> (Bohemia's own layout: game modes never go in the base world). Do every phase
> up to Phase 8 in `{self.map_name}.ent`; the navmesh (Phase 9) is built in the scenario.
> With the scenario open, anything you place is saved into the scenario, not the base world.

> **Note**: The world does not contain a terrain yet — you will create it in the next phase.
> You should see an empty world with sky and lighting. If you see error messages, check
> that ArmaReforger is listed as a dependency in the Projects panel."""

    def _phase_terrain_creation(self) -> str:
        face_x = self.face_x
        face_z = self.face_z
        cell_size = self.hm.get("grid_cell_size_m", 2.0)
        height_scale = self.elev.get("dialog_height_scale", 0.03125)
        min_elev = self.elev.get("min_elevation_m", 0.0)
        max_elev = self.elev.get("max_elevation_m", 1.0)
        is_default_scale = abs(height_scale - 0.03125) < 1e-9

        return f"""## Phase 2: Terrain Creation (10 minutes)

### Step 2.1: Create New Terrain

1. In the World Editor, select the **{terrain_entity_name(self.map_name)}** entity in the hierarchy
   (its class type is `GenericTerrainEntity` — should be at position 0, 0, 0)
2. Right-click the **{terrain_entity_name(self.map_name)}** entity > **Create new terrain...**
3. In the **New Terrain** dialog, enter these **exact** values:

| Parameter | Value |
|-----------|-------|
| **Name** | **{self.map_name}** |
| **Terrain grid size** | X **{face_x}**, Z **{face_z}**{' (width and height are synchronised by default, which is what you want here)' if self.is_square else ' — **turn off the width/height sync button first** (tooltip: "Synchronize width and height to create square terrain"); it is on by default'} |
| **Blocks per tile** | **4** (default) |
| **Grid cell size (meters)** | **{cell_size}** |
| **Height scale (meters)** | **{height_scale:.6g}** {'(leave at the **default** — do not change it)' if is_default_scale else '(this map needs a larger-than-default scale — see note below)'} |
| **"Zero" height to entity coord** | **10%** (default) |
| **Surface layer weight bits** | **8 bits (5 surfaces)** (default) |

4. Verify the summary at the bottom of the dialog shows the expected terrain size
5. Click **Create**
6. Wait for the terrain to generate (may take a few seconds)

> **About Height scale (issue #142):** {self.world_zero_note} With *Resample heights* left **off** (Step 2.2),
> Workbench reads those metres directly, so **Height scale only sets the vertical
> precision/range, not the data**. The engine default **0.03125** represents
> roughly **-205 m to +1843 m**, which covers this map (range
> **{min_elev:.1f} m to {max_elev:.1f} m**){'' if is_default_scale else f', except its span needs the larger value **{height_scale:.6g}** shown above'}.
> Do **not** type the old computed fraction (e.g. `0.000185247`) — that value
> was unnecessary and could not be entered in the dialog.

### Step 2.2: Import Heightmap

1. With the terrain entity selected, select the **Terrain Tool** or press _(Ctrl+T)_ to open the **Terrain Tool** panel
2. Go to the **Manage** tab
3. Click **Import height map...** — the **Import Height Map** dialog opens
4. Click **...** next to the file name and, in the **Import heightmap** file dialog, pick
   `{self.map_name}/Sourcefiles/heightmap.asc`. **Imported width** and **Imported height** then
   show the file's size.
5. Settings — **use these exact values** (the labels below match the Workbench dialog verbatim):

   | Field | Value |
   |-------|-------|
   | **Invert in X axis** | unchecked (default) |
   | **Invert in Z axis** | **checked** |
   | **Disable blocks under height** | `0` (shown on a new project — leave as-is) |
   | **Resample heights** | **UNCHECKED** (default — do **not** enable for .asc imports) |
   | **Lowest source height is** | *(disabled, ignored)* — would be **{min_elev:.3f}** if you ever resample |
   | **Highest source height is** | *(disabled, ignored)* — would be **{max_elev:.3f}** if you ever resample |

   > **Why this matters:** the `.asc` file already contains height values in metres ({self.height_range_note}), so leaving **Resample heights** unchecked tells Workbench to use those metres directly. Enabling **Resample heights** *and* accepting the field defaults (`Lowest = 0`, `Highest = 1`) rescales the whole map into a 0–1 m strip, producing a paper-flat terrain and an inconsistent project state that has crashed Workbench on the subsequent reload (issue #120). The `Lowest`/`Highest` values shown above come from this map's editor height range in `Reference/metadata.json` — only relevant if you deliberately re-enable Resample.

   > **About Disable blocks under height (issue #349):** on Tools 1.9.0.42, with an `.asc`
   > file and **Resample heights** off, importing a test map that reaches 14.9 m below sea
   > level with this field at `0`, `-1000` and `30` saved byte-identical terrain, so the
   > ground below 0 m is kept. Leave the field as it is.
   >
   > **On a re-import**, Workbench fills the file name and this field from the project's
   > last import (`Worlds/{terrain_entity_name(self.map_name)}/.EditorData/HeightMap.desc`), so check the file and the
   > boxes again before clicking **OK**.

6. Click **OK**
7. If a dialog titled **Nonundoable action** asks first: *"This action cannot be undone. The undo
   stack has to be cleared before (i.e. you won't be able to undo any actions done until now).
   Do you want to continue?"* Click **Yes**. The import starts only after this answer.
8. A progress window, **Importing height map**, shows while it runs. Before it closes, the
   **Generate Normal/Vegetation Map** dialog opens by itself — see Step 2.3.

> **About Invert in Z axis:** real-world `.asc` rows run north→south, but
> Workbench's importer reads them south→north, so we leave **Invert in Z axis
> checked** to keep north at the top. If your terrain looks mirrored against
> `heightmap_preview.png` after import, re-import with this box **unchecked** —
> Atlas 2 notes the correct setting can vary by data source.

### Step 2.3: Generate the Normal Map

The import asks for the normal map itself, so lighting and the paint tool have
valid surface normals to work with:

1. The **Generate Normal/Vegetation Map** dialog opens by itself at the end of the import
   (Step 2.2). Leave the defaults and click **OK**.
2. That is all after an import: you do **not** need to click the Terrain Tool button as well.
   Measured on a 1152 × 1152 map: with only this **OK**, the save in Step 2.4 wrote a normal
   map tile (`Terrain_<n>_normal.edds`) for every one of the 81 terrain tiles.
3. **Generate normal/vegetation map...** (Terrain Tool → **Manage** tab) opens the same dialog.
   Use it if you clicked **Cancel** there, and again after any later change to the terrain's
   heights (sculpting).

> The dialog and button labels in Steps 2.2 and 2.3 were read off Arma Reforger Tools 1.9.0.42.

> **Why this matters:** Atlas 2 lists this as a required post-import step, and a
> missing/stale normal map is the documented cause of the "big square over part
> of the terrain" artifact — regenerating the normal map fixes it.
>
> **New in Arma Reforger 1.8:** the normal map now also carries the **grass
> coverage mask in its alpha channel**, which drives the new **Far Hide**
> system (concealing distant characters lying in grass). The 1.8 changelog
> states plainly that "terrain makers need to compile normal maps". On 1.8 a
> missing or stale normal map therefore breaks long-range concealment across
> the whole terrain, on top of the lighting artifact above. Do not skip this
> step, and re-run it after any change that alters terrain height.

### Step 2.4: Save and Reopen

> **CRITICAL**: After import, you **MUST** save the *world* (not just the terrain) and reopen it:
> 1. **File > Save World** (Ctrl+S) — *not* the Terrain Tool's Save button, which only writes the .terr file
> 2. Wait for the save to complete (watch the progress bar in the upper right corner)
> 3. Close and reopen the world (double-click the .ent file again in the Resource Browser)

### Step 2.5: Verify Terrain Shape

After reopening, you should see your terrain with real-world elevation:
- Mountains/hills at the correct positions
- Valleys and flat areas

> **Tip**: Use the **heightmap_preview.png** in Sourcefiles/ as a visual reference
> to verify the terrain shape matches expectations. You may need to navigate the
> camera to see the terrain — try pressing **F** to focus on the selected entity."""

    def _phase_bootstrap_entities(self) -> str:
        """
        Phase 3: Bootstrap entities — explains what the generator pre-wired
        in the managers layer and what (if anything) the user still has to
        add manually. v1.4.0 — Atlas 2 alignment, addresses issue #81.
        """
        countries = self.input_data.get("countries", []) or []
        ambient = resolve_ambient_prefab(countries)
        rows = []
        for key in MANDATORY_BOOTSTRAP_KEYS:
            path = WORLD_PREFABS.get(key, "(unknown)")
            short = path.split("/")[-1]
            rows.append(f"| `{key}` | `{short}` | auto-wired in managers layer |")
        rows.append(
            f"| `ambient_sounds` | `{ambient.split('/')[-1]}` | "
            f"auto-wired (biome-matched for {', '.join(countries) or 'default'}) |"
        )
        table = "\n".join(rows)

        return f"""## Phase 3: Bootstrap Entities (v1.4.0 — Atlas 2 alignment)

These entities make the world load to a fully functional Game-Master-ready
state. The generator now writes them into `Worlds/{self.map_name}_Layers/managers.layer`
automatically, so a freshly-imported world plays without any manual entity
drags — resolving issue #81. The list below is for verification only.

| Entity key | Prefab | Status |
|------------|--------|--------|
{table}

> **What if one is missing in Workbench?** A handful of paths may differ
> between Reforger versions. If Workbench logs "resource not registered"
> for a specific entry, open the Resource Browser, search for the short
> name in the table above, and drag the result into the managers layer.
> Then update `webapp/config/enfusion.py::WORLD_PREFABS` so subsequent
> generations use the correct path.

> **Critical**: never rename the `default` layer. Several Reforger
> subsystems hard-code its name (this is the only naming rule Atlas 2
> explicitly calls out)."""

    def _phase_surface_painting(self) -> str:
        lines = [f"""## Phase 4: Surface Painting (15 minutes)

> **Atlas 2 rule:** import **dirt-type surfaces first**, then **grass-type**
> surfaces. The parallax map composites in the order the masks are applied,
> so reversing this washes out the rougher textures. The
> `surface_assignments.json` file at the project root lists the exact
> import order (`surface_import_order` array).

This is the most important phase. Your terrain currently has a default grey surface.
We'll import pre-generated surface masks to paint it with realistic materials.

### Step 3.1: Open Paint Tool

1. With the terrain entity selected, open the **Terrain Tool** _(Ctrl+T)_
2. Switch to the **Paint** tab
3. You'll see a surface layer list on the right side

### Step 3.2: Set Default Surface

The default surface covers 100% of your terrain as the base layer.

> ⚠️ **Do NOT use "Change Layer's Material..." on the first (default) layer.** That action
> has triggered Workbench NVTT crashes on multiple reports. Add the material as its own layer and fill it instead:

1. In the **Resource Browser**, navigate to `ArmaReforger/Terrains/Common/Surfaces/`
2. Find **`{self.default_material.split("/")[-1]}`** (search by name if needed)
3. Drag it into the Paint tab's surface layer list: it appears as a new layer below **default**
4. Right-click that new layer → **Fill Surface Layer (clear others)**
5. If Workbench first asks to **Init Surface Map** (a terrain that was never painted), confirm it

> **Why {self.recommended_default}?** Your terrain is {self.coverage_per_surface.get(self.recommended_default, {}).get('percentage', 'N/A')}% {self.recommended_default},
> making it the optimal default surface."""]

        # Step 3.3: Add surface materials — one entry per mask PNG that was
        # written, minus the filled default layer. mask_import_order() is the
        # one list import_manifest.json, metadata.json and
        # surface_assignments.json read too, so none of them can name a file
        # the ZIP lacks or skip one it ships (#267).
        present_ordered = mask_import_order(
            self.surfaces_present, default_surface=self.recommended_default
        )

        lines.append(f"""### Step 3.3: Add Surface Materials

{len(present_ordered)} surface mask(s) were generated for this area. Add the corresponding materials to the Paint panel:""")

        for i, surface_name in enumerate(present_ordered, 1):
            material = SURFACE_MATERIAL_MAP.get(surface_name, "Unknown.emat")
            material_short = material.split("/")[-1]
            verified = surface_name in SURFACE_MATERIAL_VERIFIED
            alternatives = SURFACE_MATERIAL_ALTERNATIVES.get(surface_name, [])
            alt_str = f" (alternatives: {', '.join(a.split('/')[-1] for a in alternatives)})" if alternatives else ""

            if verified:
                lines.append(f"""
{i}. Drag **`{material_short}`** from the Resource Browser into the surface layer list{alt_str}""")
            else:
                lines.append(f"""
{i}. In the Resource Browser navigate to `ArmaReforger/Terrains/Common/Surfaces/` and find the **{surface_name.replace('_', ' ')}** material (suggested name: `{material_short}` — verify it exists in your install){alt_str}. Drag it into the surface layer list.""")

        # Step 3.4: Import masks
        lines.append("""
### Step 3.4: Import Surface Masks

Import masks in this specific order (most specific surfaces first).

> **Mask file → material reference (issue #103):** the generated PNG file names
> describe the *surface class*, while the Paint panel shows the *material* name.
> They map like this:

| Source mask file | World Editor material (.emat) |
|------------------|-------------------------------|""")

        for surface_name in present_ordered:
            material = SURFACE_MATERIAL_MAP.get(surface_name, "Unknown.emat")
            material_short = material.split("/")[-1]
            lines.append(f"| `surface_{surface_name}.png` | `{material_short}` |")

        lines.append("""
> **Batch Import Option**: Right-click in the surface list > **Batch import surface masks**
> to import all masks at once. If using batch import, ensure files are named to match
> the surface materials. Otherwise, import individually:""")

        verification_text = {
            "rock": "Mountain peaks and steep slopes should now show rock texture",
            "pine_floor": "Coniferous forest areas should show pine needle/bark texture, with a grass verge along the roads (past the road bed and ditch, then 2 m); trails run through the forest floor",
            "forest_floor": "Deciduous forest areas should show dark earth/leaf litter texture, with the same grass verge along the roads",
            "asphalt": "Roads, and the yards round shops and works, should show paved surface",
            "gravel": "Gravel roads and tracks should show gravel texture",
            "dirt": "Dirt roads and paths, and the yard round a barn, should show bare earth texture",
            "sand": "Beaches and the shores of lakes and the sea should show sand texture",
            "water_edge": "Near-water transition zones should show wet/muddy texture",
            "wetland": "Bogs, marshes and mires should show tall wild grass",
            "heath": "Heath should show heather",
            "fell": "Open fell above the forest, and dry south-facing hillsides, should show mountain grass",
            "meadow": "Meadows, hay fields and scattered patches of the open ground should show taller grass (Grass_03) than the rest (Grass_02)",
            "clearing": "Clear-cuts felled in the last years should show brown ground with litter",
            "lawn": "Houses should stand on a short lawn reaching 5-12 m from the walls",
            "crop": "About seven in ten cereal, oilseed and pulse fields should show standing wheat (the first field texture), stopping short of forests (4 m) and roads (past the road bed and ditch, then 2 m) with a strip of grass between",
            "row_crop": "Potato, beet, vegetable, orchard and energy-wood fields, and the other three in ten grain fields (harvested), should show stubble (the second field texture), with the same grass strip as the crop fields",
        }
        # #565: golf courses, car parks and sports grounds paint these too.
        for surface_name, more in SITE_GUIDE_VERIFICATION.items():
            verification_text[surface_name] += more

        for i, surface_name in enumerate(present_ordered, 1):
            material = SURFACE_MATERIAL_MAP.get(surface_name, "Unknown.emat")
            material_short = material.split("/")[-1].replace(".emat", "")
            verification = verification_text.get(surface_name, "Surface should be visible in the expected areas")

            lines.append(f"""
#### Step 3.4.{i}: Import {surface_name.replace('_', ' ').title()} ({self._coverage_label(surface_name)})

1. In the Paint tab, right-click **{material_short}** in the surface list
2. Select **Priority Surface Mask Import from...**
3. Navigate to: `{self.map_name}/Sourcefiles/surface_{surface_name}.png`
4. Click **Open** — the mask will be applied
5. Verify: {verification}""")

        # Block saturation check
        block_violations = self.surf.get("block_saturation", {}).get("violations", 0)
        total_blocks = self.surf.get("block_saturation", {}).get("total_blocks", 0)

        lines.append("""
After importing all masks, **File > Save World** (Ctrl+S).""")

        lines.append(f"""
### Step 3.5: Verify Block Surface Limits

Your terrain has **{block_violations}** block saturation violations out of {total_blocks} total blocks.

{"All blocks are within the 5-surface limit. No action needed." if block_violations == 0 else f"There are {block_violations} blocks exceeding the 5-surface limit. Use the **Info & Diags** tab to identify and fix them."}

To check manually:
1. Switch to the **Info & Diags** tab in the Terrain Tool
2. Press **Ctrl+X** in the viewport to visualise surface layers
3. The **3x3 grid indicator** shows: Green = free slot, Yellow = selected, Red = limit reached
4. Use **Merge** to combine surfaces in saturated blocks""")

        return "\n".join(lines)

    def _coverage_label(self, surface: str) -> str:
        """``"6.9% coverage"``, or the painted share for a thin linear mask.

        A shoreline or track can have a mask worth importing whose dominant
        coverage rounds to 0.0% (#217/#218). "0.0% coverage" on an import step
        reads as "skip this", so say what is actually painted instead.
        """
        entry = self.coverage_per_surface.get(surface, {}) or {}
        pct = entry.get("percentage", "?")
        if pct == 0 or pct == 0.0:
            any_pct = entry.get("any_coverage_pct")
            if any_pct:
                return f"thin linear mask, painted on {any_pct}% of the terrain"
        return f"{pct}% coverage"

    def _phase_satellite_map(self) -> str:
        """Phase 5: import the colour map, not the photo (#448).

        Enfusion tints the surfaces' plants and the distant ground with the
        map this dialog imports; vanilla paints it per surface, and a photo
        there renders grass and wheat grey-white and shows its shapes in game.
        """
        if not self.surf.get("colour_map"):
            return """## Phase 5: Colour Map (Skipped)

No colour map was generated for this map. Do **not** import
`satellite_map.png` in its place: the game tints grass, wheat and the distant
ground with whatever this import holds, and a photo turns grass grey-white."""

        reference = ""
        if self.satellite.get("file"):
            reference = f"""
> `Sourcefiles/satellite_map.png` ({self.satellite.get('source', 'Sentinel-2 Cloudless')},
> {self.satellite.get('dimensions', 'unknown')} pixels) is a reference picture only, for
> checking the surfaces and roads against reality. Do not import it here."""

        return f"""## Phase 5: Colour Map (5 minutes)
{self.satellite_void_note}
### Step 4.1: Import the Colour Map

1. With the terrain entity selected, open the **Terrain Tool** _(Ctrl+T)_
2. Go to the **Manage** tab
3. Click **Import satellite map...**
4. Navigate to: `{self.map_name}/Sourcefiles/colour_map.png`
5. **Turn OFF "Linear Color Space"** — the PNG is already in sRGB, so leaving
   this on darkens it.
6. Click **Import**

> **Why not the satellite photo?** The game tints every surface's grass blades
> and wheat, and the ground in the distance, with the map this dialog imports.
> The vanilla maps paint it as one muted colour per surface, and so does
> `colour_map.png` (painted from the same surface masks you imported). A
> satellite photo there turns grass and wheat grey-white, forest-floor plants
> blue-grey, and shows the photo's field and lawn shapes in game.
{reference}

> **CRITICAL — Save and reopen before doing anything else:** Atlas 2 (p.8)
> requires this after a satellite import.
> 1. **File > Save World** (Ctrl+S)
> 2. Close and reopen the world (double-click the .ent file in the Resource Browser)
>
> Do **not** start painting surfaces on the freshly-imported, not-yet-reopened
> satellite state — re-baking the terrain in that state has been a source of
> Workbench crashes on the first paint stroke.

### Step 4.2: Verify

Seen from above, the terrain should show muted green grass, darker forest
floors and tan fields, in the same shapes as the surface masks."""

    def _phase_roads(self) -> str:
        road_count = self.roads.get("total_segments", 0)

        if road_count == 0:
            if "roads_unavailable" in self.degraded_keys:
                return """## Phase 6: Roads (Skipped — download failed)

**Roads could not be downloaded for this map.** Every OpenStreetMap mirror
failed for the road query, so there are no road splines — this does not mean
the area has no roads. Regenerate the map to try again.""" + self._stones_section()
            return """## Phase 6: Roads (Skipped)

No roads were found in the selected area.
""" + self._unlisted_bridge_note() + self._stones_section()

        by_surface = self.roads.get("by_surface", {})
        surface_str = ", ".join(f"{k}: {v}" for k, v in by_surface.items())

        built_here = (
            self.road_generator_count
            and self.road_built_count == self.road_generator_count
        )
        title = (
            "generators and roads in place" if built_here
            else "generators in place, built in Workbench"
        )
        step = "Check the Roads" if built_here else "Build the Roads"
        return f"""## Phase 6: Roads ({title})

Your terrain has **{road_count}** road segments ({surface_str}).
{self._road_flatten_off_note()}{self._unlisted_bridge_note()}
The roads layer (`Worlds/{self.map_name}_Layers/roads.layer`) carries one
**SplineShapeEntity** per road segment, projected to Enfusion local
coordinates and following terrain elevation.

**v1.4.0 — Atlas 2 alignment:** splines are no longer named
`Road_0..N`. The generator now derives a descriptive name from OSM tags
(falling back to surface + quadrant for anonymous ways) so the hierarchy
panel tells you what each road is at a glance:

```
SplineShapeEntity Road_E4_Asphalt   {{ // E4 | prefab: RG_Road_Asphalt_E_03 | paints: asphalt | fq: {{8B67F44381CD2216}}PrefabLibrary/DefaultLibrary/Generators/Roads/Asphalt/RG_Road_Asphalt_E_03.et
SplineShapeEntity Road_Storgatan_Asphalt {{ // Storgatan | prefab: RG_Road_Asphalt_E_01_DashedLine | paints: asphalt | fq: {{5E336AEB0923963F}}PrefabLibrary/DefaultLibrary/Generators/Roads/Asphalt/RG_Road_Asphalt_E_01_DashedLine.et
SplineShapeEntity Road_Asphalt_NE_001 {{ // prefab: RG_Road_Asphalt_E_01_Narrow | paints: asphalt | fq: {{31086BE1AF790FC5}}PrefabLibrary/DefaultLibrary/Generators/Roads/Asphalt/RG_Road_Asphalt_E_01_Narrow.et
```

The `fq:` token in each comment is the fully-qualified `{{guid}}path.et`
of the generator written under that spline. The prefab names are the ones Atlas 2 lists in its
`SCR_SHPPrefabDataList` ([`docs/Atlas2.pdf`](../docs/Atlas2.pdf) p. 12);
each GUID and path is checked against the game's own resource database
(Arma Reforger 1.9.0.37).

Prefab names are the **Atlas 2 canonical set** (`RG_Road_Asphalt_E_01..03`,
`RG_Road_Asphalt_E_01_DashedLine`, `RG_Road_Asphalt_E_01_Narrow`,
`RG_Road_Dirt_01`, `RG_Road_Dirt_02`, `RG_Road_Forest_01`,
`RG_Road_Cobblestone_01`, `RG_TrailDirt_01`, `RG_TrailGravel_01`) —
all under `PrefabLibrary/DefaultLibrary/Generators/Roads/{{Asphalt|Cobblestone|Dirt}}/`.
(Guides and layers from before 2026 write this without `DefaultLibrary/`;
Bohemia moved the files and kept the GUIDs, so both spellings resolve.)

{self._road_generators_section()}

### Step 5.1: Verify Splines Loaded

1. In the World Editor hierarchy, expand the **roads** layer
2. Make sure the layer's visibility checkbox is enabled (eye icon)
3. You should see one **SplineShapeEntity** per road segment, with a `//`
   comment listing the road name and the suggested prefab name
4. Splines include elevation data so they follow the terrain surface.
   The heightmap is already level under the roads, across the width each
   suggested prefab builds, so a road lies on the ground and not in it.
   Bridges, tunnels, roads at the water's edge and the ground under
   buildings are left as they are. A wider prefab than the suggested
   one reaches past the levelled strip.
{self._ditch_note()}{self._stream_crossing_note()}{self._bridge_note()}{self._railways_section()}{self._powerlines_section()}{self._barriers_section()}{self._landmarks_section()}{self._military_section()}{self._bar_gates_section()}{self._edge_barriers_section()}{self._place_names_section()}{self._stones_section()}{self._forest_furniture_section()}{self._lights_section()}{self._delineators_section()}
### Step 5.2: {step}

{self._road_build_steps()}

### Step 5.3: Reference Data

- `Reference/roads_reference.csv` — road index, type, surface, width, and
  the suggested known-good prefab
- `Reference/roads_enfusion.geojson` — road data with local coordinates
- `Reference/roads_splines.csv` — spline control points in local metres

> **Note**: These road generators are in the World Editor prefab library,
> under `PrefabLibrary/DefaultLibrary/Generators/Roads/` in the ArmaReforger
> data. `Prefabs/WEGenerators/Roads/` holds generators with the same names
> but **different GUIDs**, so if you attach one by hand, paste the `fq:`
> value as written rather than retyping the path."""

    # ------------------------------------------------------------------
    # #314: road generators. Every sentence is chosen by the count the
    # roads layer wrote, never by what it was asked to do.
    # ------------------------------------------------------------------

    def _road_generator_quick_line(self) -> str:
        n, total = self.road_generator_count, self.road_spline_count
        if not n:
            return (
                "No `RoadGeneratorEntity` is written under the splines of this "
                "map: attach one per spline, with the prefab from "
                "`Reference/roads_reference.csv`."
            )
        rest = "" if n == total else (
            f" The other {total - n} have no known prefab GUID and need one "
            "attached by hand."
        )
        built = self.road_built_count
        if built == n:
            state = (
                "**with the road already built** under each one (a "
                "`RoadEntity`, as Workbench saves it after a build): nothing "
                "to build."
            )
        elif built:
            state = (
                f"{built} of them with the road already built. **The other "
                f"{n - built} load empty:** their road is built when Workbench "
                "rebuilds them (Phase 6)."
            )
        else:
            state = (
                "**A generator loads empty:** the road surface is built when "
                "Workbench rebuilds it (Phase 6)."
            )
        return (
            f"{n} of {total} splines carry their `RoadGeneratorEntity` in the "
            f"layer already, {state}{rest}"
        )

    def _road_generators_section(self) -> str:
        n, total = self.road_generator_count, self.road_spline_count
        if not n:
            return (
                "**No road generator is written into this map's layer**, so "
                "each spline needs a `RoadGeneratorEntity` child attached by "
                "hand: select the spline, add the child, and set its prefab to "
                "the spline's `fq:` value."
            )
        rest = "" if n == total else (
            f"\n\nThe other {total - n} spline(s) have no known prefab GUID: "
            "the layer file's header says so, and each needs a generator "
            "attached by hand, with its prefab from "
            "`Reference/roads_reference.csv`."
        )
        return f"""**{n} of {total} road splines carry their `RoadGeneratorEntity`
already**, written under the spline the way Workbench saves it:

```
SplineShapeEntity Road_Storgatan_Asphalt {{
 coords …
 Points {{ … }}
 {{
  RoadGeneratorEntity : "{{5E336AEB0923963F}}PrefabLibrary/DefaultLibrary/Generators/Roads/Asphalt/RG_Road_Asphalt_E_01_DashedLine.et" {{
   coords 0.000 0.000 0.000{self._road_flatter_line()}
   {{
    RoadEntity {{
     ID "556C6556FAB8EA7A"
     SplinePoints {{ … the spline's points … }}
     IsClosedSpline 0
     Width 8
    }}
   }}
  }}
 }}
}}
```

{self._road_flatter_paragraph()}{self._road_built_paragraph()}{rest}"""

    def _heightmap_has_road_bed(self) -> bool:
        """#632: False when the heightmap was made without the road bed
        ("Flatten terrain along roads" off, or the bed step failed): the road
        generators then keep their prefab's AdjustHeightMap."""
        if self.elev.get("road_flatten", True) is False:
            return False
        return not ("road_bed" in self.elev and self.elev["road_bed"] is None)

    def _road_flatter_line(self) -> str:
        """The AdjustHeightMap line of the sample generator block (#632)."""
        return "\n   AdjustHeightMap 0" if self._heightmap_has_road_bed() else ""

    def _road_flatter_paragraph(self) -> str:
        """#632: why the road generators carry AdjustHeightMap 0, and when
        to switch it on. Empty on a map whose heightmap has no road bed."""
        if not self._heightmap_has_road_bed():
            return ""
        return (
            "The road generators carry `AdjustHeightMap 0` (the generator's"
            " **Adjust Height Map**, category Terrain, off; only a road bridge"
            " that got no deck keeps its prefab's setting, `adjust_height_map`"
            " per spline in `import_manifest.json` says which; a path bridge is"
            " built on the ground, as a ford where it crosses a small stream,"
            " and carries it off like the rest). The heightmap in"
            " this ZIP already has each road's bed in it; with the setting on,"
            " building the roads moved that ground again (measured: up to 17 cm"
            " along a main road where a smaller road joins it, 3 to 5 cm"
            " elsewhere along the road). **If you move a road by hand, or lay a"
            " new one, switch Adjust Height Map on for that road**, so Workbench"
            " levels the ground to its new line; a generator you attach yourself"
            " has it on already, the prefab's own setting. The exception is a"
            " road on a bridge deck or ending within about 10 m of one: keep it"
            " off there, or rebuilding the road fills the ground under the deck"
            " up to the road.\n\n"
        )

    def _roads_overview_line(self) -> str:
        n, built = self.road_generator_count, self.road_built_count
        if n and built == n:
            return (
                "every road spline already carries its **RoadGeneratorEntity** "
                "with the road built under it: nothing to build (Phase 6)"
            )
        return (
            "every road spline already carries its **RoadGeneratorEntity**; "
            "the road surface appears when Workbench rebuilds the generators "
            "(Phase 6)"
        )

    def _road_built_paragraph(self) -> str:
        n, built = self.road_generator_count, self.road_built_count
        empty = (
            "The road itself (a `RoadEntity` under each generator, the surface "
            "you drive on) exists only once Workbench rebuilds the generator, "
            "and is then saved into `roads.layer`. Until then the hierarchy "
            "shows the generators and the ground shows the painted road "
            "surface, but there is no road mesh."
        )
        if not built:
            return f"**A generator loads empty.** {empty}"
        done = (
            "The `RoadEntity` under each generator is the road itself, the "
            "surface you drive on, written the way Workbench saves it after "
            "it has built the road: the spline's points, the width built, and "
            "the `ID` of the road inside the generator's prefab, from which it "
            "takes its material. It loads as a built road."
        )
        if built == n:
            return f"**The roads are built in the layer.** {done}"
        return (
            f"**{built} of the {n} roads are built in the layer.** {done} "
            f"The other {n - built} generators were written without one "
            f"(their prefab's road is not known to the generator). {empty}"
        )

    def _road_build_steps(self) -> str:
        if not self.road_generator_count:
            return (
                "Once each spline has its generator, the road is built when "
                "the generator is rebuilt: see below."
            )
        if self.road_built_count == self.road_generator_count:
            return self._roads_come_built()
        return self._roads_to_build()

    def _roads_come_built(self) -> str:
        return """**Nothing to build: the roads are already in `roads.layer`.** Each road
generator is written with the road it builds, in the form Workbench saves
after a build. What has been measured, on Workbench 1.9.0.42, on two
generated maps (2 494 and 280 roads):

- **The map opens with every road built**: one `RoadEntity` under each
  generator, as many as an engine build gives, with the prefab's own
  material. From street level the asphalt, lane markings and trails look
  the same as the same map built by the engine.
- **Saving keeps them** as they are, and **rebuilding** a generator (the
  engine's `OnShapeChanged`, what moving a spline in the editor calls)
  rebuilds that road in place: still one road under the generator, not two.
- **A road is as wide as its prefab builds** (the `built_width_m` of each
  spline in `import_manifest.json`); an asphalt road narrower than its
  prefab's 8 m carries its own width as `RoadWidth` on its generator and
  the same `Width` on its road (`road_width_m` in the manifest).
""" + self._road_spline_note() + """- **Not measured:** whether a road already in the layer follows the ground
  when you import the heightmap in the editor (Phase 2) after it is loaded.
  The heightmap the roads were written for is the one in this ZIP, so
  import it before you change anything else, and look along one road from
  the ground afterwards."""

    def _roads_to_build(self) -> str:
        return """What has been measured, on Workbench 1.9.0.42, on two generated maps
(2 496 and 280 roads):

- **A script that asks every generator to rebuild** (the engine's
  `OnShapeChanged` on each `RoadGeneratorEntity`, then a save) built every
  road: as many `RoadEntity` as splines, each as wide as its prefab builds
  (the `built_width_m` of each spline in `import_manifest.json`), in about
  2.5 s for 2 496 roads. An asphalt road narrower than its prefab's 8 m
  carries its own width as `RoadWidth` on its generator (`road_width_m` in
  the manifest); on the two maps, 1 751 and 219 such roads were built 3.5
  to 7 m wide with the prefab's own asphalt. Looked at from street level, the roads are there:
  asphalt with lane markings, narrow asphalt, dirt trails.
- **In the editor, moving one road spline** (by as little as 1 cm) rebuilt
  that road, on an earlier test map. A click path that rebuilds every road
  at once has not been walked through, so none is written here. A map whose
  every generator is written with its road built needs none of this.
- **That build left the terrain as it was**: no terrain tile changed. The
  heightmap is already level under the roads (Step 5.1), so this is what you
  want; moving a spline by hand in the editor did reshape the ground under
  that one road.
""" + self._road_spline_note()

    def _road_spline_note(self) -> str:
        """#589: every road and runway-marking spline is written with its own
        tangents, so the engine builds it without "invalid segments" (the red
        fans Workbench draws). Shared by both road paths so they never disagree."""
        check = self.metadata.get("road_spline_check") or {}
        left = int(check.get("splines_expected_invalid") or 0)
        splits = int(check.get("roads_split") or 0)
        text = """- **Every road spline carries its own tangents** (`InTangent` and
  `OutTangent` on each point, in the spline and in its road), fitted so that
  no road bends tighter than three quarters of its built width. Without them the
  engine rounds each point itself, overshoots where a short stretch meets a
  long one, and logs "There are N invalid segments on the road of …" there,
  with red fans at the bend in the editor. On Workbench 1.9.0.42 the 90 roads
  of a test map that logged 745 such segments logged none once written this
  way. `road_spline_check` in `import_manifest.json` counts the splines still
  expected to log it: """ + ("none on this map." if not left else f"{left} on this map, listed there by name and position.") + """
"""
        if splits:
            text += f"""- **{splits} road(s) bend too sharply to round within their width** (a
  hairpin or a right-angle corner on a short stretch); each is written as
  two or more roads that meet at the bend.
"""
        return text


    # ------------------------------------------------------------------
    # #308: forests. Every sentence below is chosen by the number of trees
    # the project generator wrote, never by what it was asked to do.
    # ------------------------------------------------------------------

    def _tree_count_text(self) -> str:
        return f"{self.tree_count:,}".replace(",", " ")

    def _vegetation_quick_line(self) -> str:
        head = (
            "- `vegetation.layer` — one closed spline per forest area "
            "(`Forest_<species>_<quadrant>_<NNN>`), each with the forest "
            "generator for its type"
        )
        if self.tree_count:
            return (
                f"{head} and **its trees already planted** "
                f"({self._tree_count_text()} trees and bushes). Nothing to "
                "build: they stand on the ground once Phase 2 is done, "
                "its save and reopen included (Phase 7)."
            )
        return (
            f"{head}. **The trees are not in the project**: a generator "
            "loads empty until Workbench rebuilds it (Phase 7)."
        )

    def _vegetation_file_note(self) -> str:
        if self.tree_count:
            return (
                "Forest outlines, their generators and "
                f"{self._tree_count_text()} planted trees and bushes"
            )
        return "Forest outlines with their generators (no trees until built)"

    def _forest_edge_sentence(self) -> str:
        """#392: said only when the layer holds edge shrubs."""
        count = int(self.forest_trees.get("edge_shrub_count") or 0)
        if not count:
            return ""
        km = float(self.forest_trees.get("edge_length_m") or 0.0) / 1000.0
        return (
            f"\n\nWhere a forest meets open ground, {count} shrubs (hazel, grey willow,\n"
            f"raspberry, dog rose, elder) stand in a loose band up to 8 m in front of\n"
            f"the trees, in clumps with gaps, along {km:.1f} km of edge. They are\n"
            "top-level trees in `vegetation.layer`; no generator rebuilds them."
        )

    def _garden_sentence(self) -> str:
        """#466: said only when houses got gardens."""
        g = self.forest_trees.get("gardens") or {}
        if not g.get("plots"):
            return ""
        return (
            f"\n\n{g['plots']} houses have a garden in their lawn: {g.get('fruit_trees', 0)} apple and\n"
            f"plum trees, {g.get('bushes', 0)} bushes, {g.get('yard_trees', 0)} birches and rowans, "
            f"{g.get('nettles', 0)} nettles\nby the walls and {g.get('vegetables', 0)} kitchen-garden plants. "
            f"{g.get('fenced_plots', 0)} plots are fenced\n(in `barriers.layer`) and {g.get('hedged_plots', 0)} "
            "hedged, with a gate gap towards the road.\nThey are top-level trees in `vegetation.layer`; "
            "no generator rebuilds them."
        )

    def _land_use_site_sentence(self) -> str:
        """#566, #736: said only when a cemetery, allotment, playground or
        football pitch got something."""
        from services.land_use_sites import sites_summary

        placed = (self.metadata.get("land_use_sites") or {}).get("placed") or {}
        summary = sites_summary(placed)
        if not summary:
            return ""
        return (
            f"\n\nThe map has {summary}. The graves, headstones, sheds, play\n"
            "equipment and goals are in `props.layer` with the cemeteries' trees and the plots'\n"
            "vegetables; the walls and fences, with a gate towards the road, are in\n"
            "`barriers.layer`."
        )

    def _vegetation_next_step(self) -> str:
        if self.tree_count:
            return (
                "**Vegetation detail**: forests, scrub, heath, mapped tree "
                "rows, hedges, single trees and orchards are planted. Add "
                "bushes and trees where the map has none mapped"
            )
        return (
            "**Vegetation density**: Use Forest Generator to add tree cover "
            "matching your surface masks"
        )

    def _forest_preamble(self) -> str:
        if self.tree_count:
            return (
                "each forest's generator and its trees are already in the\n"
                ">   layer (Step 6.1)."
            )
        return (
            "the generator for each forest's type is already in the\n"
            ">   layer (Step 6.1)."
        )

    @staticmethod
    def _recipe_densities(level: bool = False) -> str:
        """'coniferous 495, deciduous 437, mixed 404' from config; with
        ``level`` what a forest in stands is planted at instead."""
        from services.forest_stands import level_objects_per_ha

        parts = []
        for forest_type, path in KNOWN_FOREST_PREFABS.items():
            recipe = FOREST_RECIPES.get(path)
            if recipe and not level:
                parts.append(f"{forest_type} {recipe.objects_per_ha:g}")
            elif recipe and level_objects_per_ha(recipe) < recipe.objects_per_ha:
                parts.append(f"{forest_type} {level_objects_per_ha(recipe):.0f}")
        return ", ".join(parts)

    def _forest_stands_text(self) -> str:
        """How the forests in stands differ from the generators' own build;
        empty when no forest was planted in stands."""
        from config.forest_stands import (
            FELLED_CLEARCUT_MAX_YEARS,
            FELLED_YOUNG_MAX_YEARS,
            FOREST_LIVE_TREES_PER_HA,
            REAL_STAGE_MIN_PATCH_HA,
            YOUNG_BUILDING_CLEAR_M,
        )

        if not int(self.forest_trees.get("forests_in_stands") or 0):
            return ""
        small = "A wood under 3 ha has no young or\n  clear-felled stand. "
        origin = (
            "The stands are made up, not read from data: they follow the ground's\n"
            "  coordinates, so the same place gets the same stand on every map."
        )
        real = self.forest_trees.get("real_stages")
        if real:
            # #750
            total = max(sum(float(v) for v in real.values()), 1e-9)
            small = ""
            origin = (
                "The clear-felled and the young stands are real: ground felled in the last\n"
                f"  {FELLED_CLEARCUT_MAX_YEARS} years is clear-felled, ground felled in the last "
                f"{FELLED_YOUNG_MAX_YEARS} years or mapped as\n"
                "  temporarily without forest is young (Skogsstyrelsen's fellings and\n"
                "  Naturvårdsverket's land cover). Of this map's forest "
                f"{100 * real['clear_felled_ha'] / total:.0f}% is clear-felled and\n"
                f"  {100 * real['young_ha'] / total:.0f}% young. An open patch under "
                f"{REAL_STAGE_MIN_PATCH_HA:g} ha is left as grown forest, and no young stand\n"
                f"  stands within {YOUNG_BUILDING_CLEAR_M:g} m of a building. Which grown forest is "
                "thinned is made up."
            )
        types = self.forest_trees.get("real_types")
        if types:
            # #749
            total = max(sum(float(v) for v in types.values()), 1e-9)
            held = ", ".join(
                f"{name} {100 * types[key] / total:.0f}%" for key, name in (
                    ("pine_ha", "pine"), ("spruce_ha", "spruce"),
                    ("conifer_mix_ha", "spruce and pine"), ("mixed_ha", "birch and spruce"),
                    ("broadleaf_ha", "birch"), ("by_outline_ha", "as outlined")))
            origin += (
                "\n- **Kinds of forest.** What a forest is made of is real too, and changes inside\n"
                "  one outline: Naturvårdsverket's land cover says at each spot which mix is\n"
                f"  planted and which forest floor lies there. Here: {held}.\n"
                "  Birch stands in for oak and beech, which the game does not have. The\n"
                "  generator under a forest's spline is still the outline's own: rebuilding it\n"
                "  in Workbench gives one mix throughout."
            )
        return f"""
- **Stands.** A forest is not one even carpet. The spruce and pine forests
  keep the canopy of the generators' own build, which is that of a stand of
  grown trees on Everon, with fewer saplings under it (about
  {FOREST_LIVE_TREES_PER_HA:g} live trees per hectare on average; with bushes and stumps:
  {self._recipe_densities(level=True)}), and stand in stands of a few
  hectares that differ: grown forest, thinning forest, a thicket of young
  forest and now and then a clear-felled stand with stumps, raspberry and a
  few seed trees. Each stand
  keeps the generator's species and takes more of its small or its grown
  trees. Mapped bare rock in a forest carries sparse pine, a wooded wetland a
  thin stand of birch and pine. {small}The young and the clear-felled stands stand on grass
  (the grass surface, with its patches of tall grass), the others on the
  forest floor. Bushes stand thickest in the outer 20 m of a forest.
  {origin}
"""

    def _unlisted_bridge_note(self) -> str:
        """#570: the bridges OpenStreetMap has on ways the road query does
        not build, with their OSM ids; empty when there are none (or only
        values left out on purpose)."""
        from services.osm_service import unlisted_bridge_text

        block = self.roads.get("unlisted_bridges") or {}
        ways = int(block.get("ways") or 0)
        if not ways:
            return ""
        return f"""
> **{ways} bridge(s) in OpenStreetMap were not built.** Each is on a way whose
> `highway` value the generator does not build as a road or path, so the
> road or path on either side may stop at the bank with no deck between:
> {unlisted_bridge_text(block)}. Look each one up at
> `https://www.openstreetmap.org/way/<id>`; lay a road over the gap by hand
> where one is needed, and report the value so it can be added.
"""

    def _road_flatten_off_note(self) -> str:
        """#324: the note for a map made with "Flatten terrain along roads"
        switched off; empty otherwise."""
        if self.elev.get("road_flatten", True) is not False:
            return ""
        return """
> **Flatten terrain along roads was off for this map.** The heightmap is
> the ground as measured, not levelled under the roads, and there are no
> ditches and no pipes beside them, and no bridge decks: a road on a bridge
> lies on the ground under it. Where this guide says the ground is
> level under a road, it is not on this map: enable **Adjust Height Map**
> on a road's generator to level it in Workbench.
"""

    def _ditch_note(self) -> str:
        """Step 5.1's note on the ditches and the pipes under their
        entrances (#332, #334); empty when the map has none."""
        if not self.culverts.get("entrances") and not self.culverts.get("failed"):
            return ""
        # #627: since the drawn entrances are off, a ditch is crossed only
        # where a mapped way's bed fills it; the counts say which this was.
        ways = self.culverts.get("way_crossings")
        drawn = ways is None or int(self.culverts.get("entrances") or 0) > int(ways)
        if drawn:
            crossing = "crossed every 80-250 m by a filled entrance to the fields\n   or the forest."
            where = "entrances"
        else:
            crossing = (
                "crossed only where a mapped way (a driveway, a track, a side road)\n"
                "   leaves or crosses the road: its bed fills the ditch."
            )
            where = "places where a way crosses a ditch"
        if self.culverts.get("failed"):
            pipes = "Laying pipes under the entrances failed on this run, so they have none."
        else:
            pipes = (
                f"{int(self.culverts.get('pipes') or 0) - int(self.culverts.get('stream_pipes') or 0)} concrete pipes "
                f"(`ConcretePipe_01_Long`, in the roads layer) lie under "
                f"{int(self.culverts.get('with_pipes') or 0)} of the "
                f"{int(self.culverts.get('entrances') or 0)} {where}, one at each "
                "end of the fill; one with no ditch beyond it, or no room for the\n"
                "   pipe under the fill, gets none."
            )
        lo, hi = ROAD_DITCH_DEPTH_RANGE_M
        return f"""5. Rural roads have a ditch on each side, cut into the heightmap, about
   {ROAD_DITCH_DEPTH_M:g} m deep ({lo:g}-{hi:g} m: deeper in hollows, shallower on crests and
   steep grades), {crossing}
   {pipes}
   Whether a generator with **Adjust Height Map** fills a ditch back in
   has not been measured: check one before enabling it on every road.
"""

    def _railways_section(self) -> str:
        """#355, step 1: the track bed under the map's railways. Empty on a
        map without rail, which gets the guide it always got."""
        rail = self.metadata.get("railways") or {}
        if not rail.get("detected"):
            return ""
        from config.railways import (
            RAIL_BED_SIDE_SLOPE, RAIL_BED_WIDTH_M, RAIL_CLEARANCE_LINE_M,
            RAIL_CLEARANCE_YARD_M,
        )

        bed = rail.get("bed") or {}
        if bed:
            ground = (
                f"Along {bed.get('km', 0):g} km the heightmap carries a level track bed, "
                f"{RAIL_BED_WIDTH_M:g} m across the top for one track, with "
                f"1:{RAIL_BED_SIDE_SLOPE:g} embankments and cuttings back to the ground "
                f"(largest cut {float(bed.get('max_cut_m') or 0):.1f} m, largest fill "
                f"{float(bed.get('max_fill_m') or 0):.1f} m, steepest grade "
                f"{float(bed.get('max_grade') or 0) * 100:.1f} %)."
            )
        else:
            ground = (
                "**No track bed was laid on this map** (terrain levelling was "
                "off, or the bed failed): the ground under the railways is as "
                "measured."
            )
        gaps = int(bed.get("water_gaps") or 0)
        if gaps:
            ground += (
                f" Where water crosses the line with no bridge mapped ({gaps} on this "
                "map) the bed keeps off it, so the embankment has a gap: a culvert "
                "or a small bridge goes there."
            )
        crossings = int(rail.get("level_crossings") or 0)
        crossing_line = (
            f" Where a road crosses the line on the level ({crossings} on this map) "
            "the road is brought to the track's height."
            if crossings else ""
        )
        structures = []
        if rail.get("bridges"):
            structures.append(f"{rail['bridges']} bridge way(s)")
        if rail.get("tunnels"):
            structures.append(f"{rail['tunnels']} tunnel way(s)")
        structure_line = (
            f" {' and '.join(structures)} are left as the ground is: no bed is "
            "laid on them and nothing is built."
            if structures else ""
        )
        dropped = int(rail.get("buildings_dropped") or 0)
        dropped_line = (
            f" {dropped} building(s) that OpenStreetMap puts on the track were not placed."
            if dropped else ""
        )
        track = rail.get("track") or {}
        laid = int(track.get("pieces") or 0)
        ruins = int(rail.get("disused_ruins") or 0)
        ruin_line = (
            f" The disused lines carry {ruins} ruined track pieces\n"
            "(`RailwayTrackRuin_01_20m`, base game: no mod needed)."
            if ruins else ""
        )
        title = (
            "track bed, and Rail Enfusion Redux track on the main lines"
            if laid else "track bed only, no rails"
        )
        intro = (
            "This version builds the ground the track lies on, and lays the track on\n"
            "the main lines:"
            if laid else "This version builds the ground a track lies on, not the track:"
        )
        return f"""
### Step 5.1b: Railways ({title})

This map has **{rail.get('ways', 0)}** railway ways ({rail.get('km', 0):g} km on the
terrain). {intro}
{ground}{crossing_line}
The top of the bed is painted with the gravel surface
(`{rail.get('ballast_material') or 'Pebbles_01.emat'}`), trees, scrub and
hedges keep {RAIL_CLEARANCE_LINE_M:g} m from a running line and
{RAIL_CLEARANCE_YARD_M:g} m from yard track, and an abandoned line keeps only its
bed.{ruin_line}{structure_line}{dropped_line}

{self._rail_track_note(track, ruins)}
"""

    def _barriers_section(self) -> str:
        """#389: the fences, walls, retaining walls and guard rails laid
        from OpenStreetMap. Empty on a map without any."""
        block = self.metadata.get("barriers") or {}
        if not block.get("detected"):
            return ""
        if block.get("failed") or not block.get("pieces"):
            return f"""
### Step 5.1d: Fences and walls (none laid)

OpenStreetMap maps {block.get('ways', 0)} fence, wall or guard rail way(s) here, but none
could be laid (planning failed, or nothing lies on the terrain clear of the roads).
"""
        stats = block.get("stats") or {}
        rows = "\n".join(
            f"| {k.replace('_', ' ')} | {v['runs']} | {v['pieces']} | {v['length_m']:g} |"
            for k, v in sorted((stats.get("by_kind") or {}).items())
        )
        rails = block.get("carriageway_rails") or {}
        if rails.get("runs"):
            # #467: the guard rails along the dual carriageways.
            rows = (rows + "\n" if rows else "") + (
                f"| guard rail, dual carriageway | {rails['runs']} | {rails['pieces']} | "
                f"{rails['length_m']:g} |")
        rail_note = (
            f"\n* Guard rails run along the outer edges of the {rails['carriageways']} "
            "dual-carriageway way(s), 0.5 m outside the built edge, with gaps where a road or "
            "slip road meets them and at the bridge decks (their own railings). There is none "
            "in the median: vanilla has no dual carriageway to copy one from (#467)."
            if rails.get("runs") else "")
        works = block.get("industrial_sites") or {}
        works_note = (
            f"\n* {works['fenced']} of the map's {works['sites']} industrial site(s) have a fence "
            "or wall round them (the `IndustrialFence` lines): a net fence with barbed wire, or "
            "a concrete or brick wall, just outside the works' asphalt and along the edge of a "
            "road that passes the site. It is open where a road ends in the site, or has an 8 m "
            "gate towards the nearest road. These are not from OpenStreetMap; delete a line to "
            "open a site (#562)."
            if works.get("fenced") else "")
        return f"""
### Step 5.1d: Fences, walls and guard rails

`barriers.layer` holds **{block['runs']}** lines with **{block['pieces']}** base-game wall
pieces along the OpenStreetMap barriers and the dual carriageways. Each line is a `PolylineShapeEntity` with the
vanilla wall generator (`WallGeneratorEntity`, `Prefabs/WEGenerators/Walls/...`) as a child
and its pieces already built inside it: there is nothing to do. Moving a point of a line
makes Workbench build that line again with the same generator.

| Kind | Lines | Pieces | Metres |
|---|---|---|---|
{rows}

* A road, track or path crossing a barrier leaves a gap; so does a mapped gate or stile
  ({stats.get('openings', 0)} on this map).
* No piece stands on a road, a railway bed, a building, standing water or a bridge deck.
* {stats.get('guard_rails_pushed', 0)} guard rail(s) mapped on the carriageway were moved
  out to the road's edge.{rail_note}{works_note}
"""

    def _lights_section(self) -> str:
        """#467: the street lights and farm yard lights. Empty on a map
        without any."""
        block = self.metadata.get("street_lights") or {}
        if not block.get("lamps"):
            return ""
        stats = block.get("stats") or {}
        prefabs = ", ".join(f"`{k}` {v}" for k, v in sorted((stats.get("by_prefab") or {}).items()))
        return f"""
### Step 5.1g: Street lights and yard lights (base game)

`lights.layer` holds **{block['street_lamps']}** street lamps along
{stats.get('roads_lit', 0)} street(s) with houses ({stats.get('lit_m', 0) / 1000:.1f} km lit;
{prefabs or 'none'}) and **{block['yard_lamps']}** yard lights on {stats.get('farms_lit', 0)}
of {stats.get('farms', 0)} farm(s). There is nothing to do: each is a plain base-game lamp,
not a generator.

* A street is lit where OSM says `lit=yes`, in residential land use, along a residential
  street with houses, and on any other road where four or more houses stand within 60 m
  along it. `lit=no` is never lit; tracks and paths never are.
* The lamps stand on one side, the side with more houses, about 1 m outside the road's
  edge, 26 m apart on village streets and 36 m on through roads (vanilla's spacing), with
  their arms over the road. None stands at a junction or a driveway, on a building, a fence,
  a power pole or a bridge deck; {stats.get('street_skipped', 0)} had no room and were left out.
* A farm (a house with farm buildings by its fields) gets a light beside the yard end of its
  driveway, and a big yard a second one; vanilla has no yard lights, so these are ours.
"""

    def _delineators_section(self) -> str:
        """#590: the white edge posts along the major roads. Empty on a map
        without any."""
        from config.road_delineators import (
            DELINEATOR_EDGE_OFFSET_M, DELINEATOR_JUNCTION_CLEAR_M, DELINEATOR_SPACING_M,
        )

        block = self.metadata.get("road_delineators") or {}
        if not block.get("posts"):
            return ""
        stats = block.get("stats") or {}
        classes = ", ".join(f"`{k}` {v}" for k, v in sorted((stats.get("by_class") or {}).items()))
        return f"""
### Step 5.1h: Edge posts (base game)

`delineators.layer` holds **{block['posts']}** white edge posts (`PlasticVergePost_01`)
along {stats.get('roads', 0)} motorway, trunk and primary way(s) and, on a Swedish map, every
numbered road (Europaväg, riksväg, länsväg: {stats.get('by_number', 0)} way(s) by number alone)
({stats.get('lined_m', 0) / 1000:.1f} km; {classes or 'none'}). There is nothing to do: each is
a plain base-game prop, not a generator.

* The posts stand {DELINEATOR_EDGE_OFFSET_M:g} m outside the road's built edge,
  {DELINEATOR_SPACING_M:g} m apart, in curves too (as vanilla); a one-way
  carriageway gets its outer edge only.
* None stands within {DELINEATOR_JUNCTION_CLEAR_M:g} m of a junction, on or beside a bridge
  deck, in a tunnel or at its mouth, along a guard rail (also those laid along a dual
  carriageway: a rail has its own reflectors) or by a lamp;
  {stats.get('skipped', 0)} had no room and were left out.
"""

    def _powerlines_section(self) -> str:
        """#361, step 1: the power lines placed from OpenStreetMap, base game.
        Empty on a map without lines, which gets the guide it always got."""
        power = self.metadata.get("powerlines") or {}
        if not power.get("detected"):
            return ""
        if power.get("option") == "off":
            return f"""
### Step 5.1c: Power lines (switched off)

OpenStreetMap maps {power.get('ways', 0)} power line way(s) here, but **Power lines
(base game)** was switched off for this run: no pole or wire was placed and the
forests were not cut for them. Generate again with the option on to have them.
"""
        if power.get("failed"):
            return """
### Step 5.1c: Power lines (not placed)

OpenStreetMap maps power lines here, but planning them failed, so none was placed.
The server log has the reason.
"""
        poles = power.get("poles") or {}
        placed = int(poles.get("placed") or 0)
        if not placed:
            return """
### Step 5.1c: Power lines (none on the terrain)

OpenStreetMap maps power lines near this area, but none lies on the terrain.
"""
        lines = power.get("lines") or {}
        wires = power.get("wires") or {}
        gaps = power.get("gaps") or {}
        from config.power_lines import FAMILIES, SPAN_CAP_FACTOR

        caps = ", ".join(
            f"{name} {FAMILIES[key].max_span_m:g} m" for key, name in (
                ("ehv", "pylons over 220 kV"), ("hv", "metal poles"),
                ("distribution", "wooden poles"), ("lv", "low-voltage poles"))
        )
        gap_lines = []
        if gaps.get("water"):
            gap_lines.append(
                f"* {gaps['water']} line(s) stop at the water's edge: a crossing too long for "
                "one wire and no dry ground for a pole.")
        if gaps.get("ground_clearance"):
            gap_lines.append(
                f"* {gaps['ground_clearance']} span(s) pass lower over the ground than a real "
                "line would; look at them from street level.")
        if poles.get("blocked_kept"):
            gap_lines.append(
                f"* {poles['blocked_kept']} pole(s) could not be moved off a road, railway, "
                "building or sports ground and stand on it: move them by hand.")
        gaps_text = ("\n" + "\n".join(gap_lines) + "\n") if gap_lines else ""
        # Step 2 (#369): stations, junctions and step-downs.
        subs = power.get("substations") or {}
        junctions = power.get("junctions") or {}
        steps = power.get("step_downs") or {}
        extra = []
        n_yard, n_kiosk = int(subs.get("stations_110kv") or 0), int(subs.get("kiosks") or 0)
        if n_yard or n_kiosk:
            extra.append(
                f"* {n_yard + n_kiosk} substation(s) got a station: {n_yard} 110 kV yard(s) "
                f"where a transmission line ends and {n_kiosk} transformer kiosk(s) where a "
                f"distribution line ends; {int(subs.get('lines_connected') or 0)} line end(s) "
                "are wired to them. A yard on a slope may show a gap under one side: level "
                "the ground under it, or move it.")
        if subs.get("blocked"):
            extra.append(
                f"* {subs['blocked']} substation(s) got no station because one would stand "
                "on a road or building; their lines end on a pole.")
        n_junction = int(junctions.get("distribution") or 0) + int(junctions.get("lv") or 0)
        if n_junction:
            extra.append(f"* {n_junction} junction pole(s) stand where three or more lines meet.")
        n_step = sum(int(steps.get(k) or 0) for k in ("end_pole", "kiosk", "substation"))
        if n_step:
            extra.append(
                f"* {n_step} low-voltage line(s) are fed from the distribution line they start "
                f"at: {int(steps.get('end_pole') or 0)} from a step-down end pole, "
                f"{int(steps.get('kiosk') or 0)} from a kiosk the line passes through, "
                f"{int(steps.get('substation') or 0)} from a substation's kiosk.")
        names = {"nve": "NVE (the Norwegian grid register)",
                 "lantmateriet": "Lantmäteriet Topografi 50"}
        for src, nat in sorted((power.get("national") or {}).items()):
            if float(nat.get("km_filled") or 0) > 0:
                extra.append(
                    f"* {float(nat['km_filled']):g} km of line OpenStreetMap does not map came from "
                    f"{names.get(src, src)}; where both have a line, OpenStreetMap's was used.")
        for src, st in sorted((power.get("sources") or {}).items()):
            if src != "osm" and not st.get("fetched") and st.get("reason") == "request failed":
                extra.append(f"* {names.get(src, src)} could not be reached, so only "
                             "OpenStreetMap's lines are here.")
        feeders = power.get("feeders") or {}
        if feeders.get("option") == "on":
            fed = int(feeders.get("fed") or 0)
            extra.append(
                f"* **Invented feeders:** {fed} village(s) got a low-voltage line "
                f"({float(feeders.get('km') or 0):g} km in all) along the roads from the nearest "
                "distribution line. OpenStreetMap maps no line there: they were made up because "
                "the option was on. "
                f"{int(feeders.get('too_far') or 0)} village(s) had no distribution line within "
                "2 km by road and got none.")
        extra_text = ("\n".join(extra) + "\n") if extra else ""
        return f"""
### Step 5.1c: Power lines (base game)

`powerlines.layer` holds **{placed}** poles and **{wires.get('spans', 0)}** wire
spans along the power lines mapped here (OpenStreetMap, and a national
register where OpenStreetMap has none)
({float(lines.get('transmission_km') or 0):g} km of transmission line,
{float(lines.get('distribution_km') or 0):g} km of distribution and
{float(lines.get('lv_km') or 0):g} km of low voltage). Everything is base game: no mod
is needed.

* {int(poles.get('from_osm') or 0)} poles stand on a mapped tower or pole (OpenStreetMap's, or a national
  register's mast);
  {int(poles.get('filled') or 0)} were added between them. No span is longer than
  {SPAN_CAP_FACTOR:g} times what Bohemia's own lines use ({caps}).
* {int(poles.get('moved') or 0)} poles were moved a few metres along their line to get
  off a road, a railway, a building or water.
* A cut {float(power.get('corridor_ha') or 0):g} ha in all runs through the forests under
  the transmission and distribution lines.
{extra_text}{gaps_text}
The poles and wires are plain entities, not a generator: nothing rebuilds them.
A pole can be moved, but its wires stay where they were: after moving one,
delete the wires on either side of it and draw them again, or replace the line
with one of Bohemia's `PG_PowerLine_*` generators
(`Prefabs/WEGenerators/Powerline/`).
"""

    def _landmarks_section(self) -> str:
        """#390: the runways, masts, towers and boulders placed from
        OpenStreetMap. Empty on a map without any."""
        block = self.metadata.get("landmarks") or {}
        air = block.get("aeroways") or {}
        placed = block.get("placed") or {}
        built = int(air.get("runway") or 0) + int(air.get("taxiway") or 0)
        if not built and not placed:
            return ""
        lines = []
        if built:
            lines.append(
                f"* **{int(air.get('runway') or 0)}** runway and "
                f"**{int(air.get('taxiway') or 0)}** taxiway way(s) are `RG_Runway_*` "
                "concrete road generators in `roads.layer`, levelled smoother than a "
                "road. Grass strips and runways drawn as outlines were left out.")
        if placed:
            detail = ", ".join(f"{n} `{name}`" for name, n in sorted(placed.items()))
            # #629: say masts and boulders only when the map has them.
            from config.landmarks import LANDMARK_STONES, LANDMARK_TOWER_LADDER
            towers = sum(int(placed.get(p) or 0) for p in LANDMARK_TOWER_LADDER)
            what = []
            if towers:
                what.append("the transmitter towers are masts and communication towers, "
                            "chosen by their mapped height (the small one where none is "
                            "mapped)")
            if set(placed) & set(LANDMARK_STONES):
                what.append("the boulders are `natural=stone`")
            lines.append(
                f"* `landmarks.layer` holds {detail}"
                + (": " + ", and ".join(what) if what else "")
                + ". They keep off buildings, roads and water, and the trees keep off them.")
            lm_masts = block.get("lantmateriet_masts") or {}
            added = int(lm_masts.get("added") or 0)
            if added:
                lines.append(
                    f"* **{added}** mast(s) came from Lantmäteriet's "
                    f"{lm_masts.get('product') or 'Topografi 50'} (`byggnadsverk_sverige`, "
                    "the user geodata folder): masts OpenStreetMap does not map. One "
                    "within 30 m of an OpenStreetMap mast is that mast. Topografi 50 "
                    "gives almost no mast a height; one without is the small tower.")
            if not towers:
                lines.append(
                    "* No mast or communication tower was placed: "
                    + ("neither OpenStreetMap nor Lantmäteriet's Topografi 50 has one "
                       "here that could be placed."
                       if lm_masts.get("status") == "ok" else
                       "OpenStreetMap maps none here that could be placed. "
                       "Lantmäteriet's `byggnadsverk_sverige` file in the user "
                       "geodata folder could not be read: download it again."
                       if lm_masts.get("status") == "unreadable" else
                       "OpenStreetMap maps none here that could be placed."
                       + (" Lantmäteriet's Topografi 50 often has masts OpenStreetMap "
                          "lacks: put `byggnadsverk_sverige.zip` in the user geodata "
                          "folder (docs/setup.md) and generate again."
                          if lm_masts else "")))
        from config.landmarks import POINT_OBJECT_PREFABS
        if set(placed) & POINT_OBJECT_PREFABS:
            lines.append(
                "* Bus stops (`highway=bus_stop`, or a `public_transport=platform` node "
                "with `bus=yes`) are a `SignBusStop_01` beside the road; one tagged "
                "`shelter=yes` also gets a `BusShed_E_01`, its open side to the road, "
                "unless it has no room or the ground falls away. Water towers, lighthouses and "
                "chimneys are chosen by their mapped `height`, silos and tanks by the size "
                "of their outline; one mapped as a building is that prefab, not a house. "
                "Wayside crosses and shrines face the nearest road; wells "
                "(`man_made=water_well`) stand where mapped. A lighthouse in the water and "
                "a chimney inside a larger building are left out.")
        from config.scandi_landmarks import SCANDI_LANDMARKS
        if set(placed) & set(SCANDI_LANDMARKS):
            lines.append(
                "* The `SO_` prefabs are Swedish Objects'. They stand in for the base "
                "game's bus shelter (glass where buildings stand close, wood elsewhere), stop "
                "sign (Swedish maps) and water tower (the mushroom from a 15 m wide outline, else brick; the "
                "base game's on a slope). From OpenStreetMap also: `amenity=fuel` (a mapped "
                "canopy gets the canopy with pumps and the shop its shop, with a price sign at "
                "the road; a station without mapped buildings is one prefab, where it has room), "
                "`amenity=recycling` with containers, `amenity=post_box`, `amenity=telephone`, "
                "`information=board`, `man_made=flagpole` and a `leisure=playground` point. "
                "Each faces the nearest road and may stand up to 4 m from its mapped place "
                "(a petrol station 8 m) to be clear of roads and buildings. The heightmap is "
                "already level under petrol stations, price signs and bus shelters, with the "
                "road ditch filled in, and the asphalt mask covers their forecourts.")
        left = block.get("left_out") or {}
        if left:
            lines.append("* Left out: " + ", ".join(
                f"{n} ({why.replace('_', ' ')})" for why, n in sorted(left.items())) + ".")
        return ("\n### Step 5.1e: Airfields, masts, bus stops and other landmarks\n\n"
                + "\n".join(lines) + "\n")

    def _military_section(self) -> str:
        """Plan 5 C: the military areas' fences, gates, guard posts, bunkers
        and firing-range buildings. Empty on a map without a military area."""
        block = self.metadata.get("military") or {}
        if not block:
            return ""
        if block.get("failed"):
            return (
                "\n### Step 5.1k: Military areas (not placed)\n\n"
                "OpenStreetMap maps military areas here, but planning their fences and gates "
                "failed; the map is otherwise complete.\n"
            )
        placed = block.get("placed") or {}
        if not block.get("bases") and not placed:
            return ""
        lines = []
        if block.get("bases"):
            fams = ", ".join(f"`{k}`" for k in sorted(block.get("fence_families") or {}))
            lines.append(
                f"* **{block['bases']}** military area(s) (`landuse=military`): "
                f"{block.get('fenced', 0)} enclosed by {block.get('fence_runs', 0)} fence or wall "
                f"line(s) in `barriers.layer`" + (f" ({fams})" if fams else "")
                + ", with an opening where each road goes in. Where OpenStreetMap already "
                "maps a fence or wall along an edge, that edge is left to it.")
            if block.get("too_large_to_fence"):
                lines.append(
                    f"* {block['too_large_to_fence']} area(s) are too large to fence (a garrison "
                    "or training ground): only the gate and guard post are placed.")
            lines.append(
                "* A bar gate (`BarGate_01`) stands across the main road just inside each "
                "area, with a guard box (`GuardBox_01`) beside it, off the carriageway; a road "
                "wider than the gate gets none. Buildings inside an area become military "
                "buildings by size (`ShedMilitary_E_01`, `GuardHouse_01`/`_02`, "
                "`ClubMilitary_E_01`, `Barracks_01`, `Barracks_E_02`, `Cafeteria_E_01`, "
                "`GarageMilitary_E_01`); a church, school or the airfield's own buildings "
                "keep theirs.")
        if placed:
            detail = ", ".join(f"{n} `{name}`" for name, n in sorted(placed.items()))
            lines.append(f"* `military.layer` holds {detail}. The trees keep off them.")
        skipped = block.get("skipped") or {}
        if skipped:
            lines.append("* Left out: " + ", ".join(
                f"{n} ({why.replace('_', ' ')})" for why, n in sorted(skipped.items())) + ".")
        lines.append(
            "* Training areas, danger areas and military airfields are left as the other "
            "layers make them.")
        return "\n### Step 5.1k: Military areas (base game)\n\n" + "\n".join(lines) + "\n"

    def _edge_barriers_section(self) -> str:
        """#893: the cliffs across the roads that leave the map. Empty
        without."""
        block = self.metadata.get("edge_barriers") or {}
        if block.get("failed"):
            return (
                "\n### Step 5.1m: Map-edge barriers (not placed)\n\n"
                "Planning the barriers where roads leave the map failed; the map is "
                "otherwise complete, but a road can be followed off the terrain.\n"
            )
        if not block.get("pieces"):
            return ""
        kinds = ", ".join(f"{count} {name}" for name, count in sorted((block.get("by_class") or {}).items()))
        left = block.get("left_out") or {}
        notes = []
        if block.get("at_road_end"):
            notes.append(
                f"* {block['at_road_end']} run(s) stand across a road that stops short of the edge: "
                "the terrain is a little larger than the area you drew, and the road data ends "
                "in that margin. A real dead end there gets a barrier too.")
        if left.get("foot_or_cycle_path"):
            notes.append(
                f"* Foot and cycle paths are left open ({left['foot_or_cycle_path']} here): "
                "nobody arrives on one at speed.")
        if left.get("bridge"):
            notes.append(f"* A road on a bridge deck gets none ({left['bridge']} here).")
        if left.get("occupied") or left.get("off_the_terrain") or left.get("no_ground"):
            gaps = sum(left.get(key, 0) for key in ("occupied", "off_the_terrain", "no_ground"))
            notes.append(
                f"* {gaps} piece(s) beside a road were left out where a building, water or a railway "
                "is in the way, or where the piece would not stand on the terrain: a driver could "
                "steer round the barrier there. Look at those runs.")
        if block.get("kept_on_the_road"):
            notes.append(
                f"* {block['kept_on_the_road']} piece(s) stand in water or against a building or a "
                "railway: they are on a road that crosses the edge and were kept, since without "
                "them the road is open. Look at them and move what is in the way.")
        notes.append(
            "* Each run reaches about 20 m past the road on both sides. It stops a vehicle that "
            "follows the road; it does not fence the map, and the ground beside it is open.")
        notes.append(
            "* Do not want them? Delete the layer, or generate with "
            "`\"features\": {\"edge_barriers\": false}`.")
        notes_text = "\n".join(notes)
        return f"""
### Step 5.1m: Barriers where roads leave the map (base game)

`edge_barriers.layer` holds **{block['pieces']}** granite cliff(s) (`GraniteCliff_01`-`03`,
about 22 m tall) in **{block['runs']}** run(s), across the **{block['roads']}** road(s) that leave
the map ({kinds}), so a vehicle cannot follow a road off the terrain. There is nothing to do.

{notes_text}
"""

    def _bar_gates_section(self) -> str:
        """#765: the bar gates at the mapped road barriers. Empty without."""
        block = self.metadata.get("bar_gates") or {}
        if block.get("failed"):
            return (
                "\n### Step 5.1l: Bar gates (not placed)\n\n"
                "Planning the bar gates at the mapped road barriers failed; the map is "
                "otherwise complete.\n"
            )
        if not block.get("placed"):
            return ""
        by = block["by_source"]
        return f"""
### Step 5.1l: Bar gates across the roads (base game)

`bar_gates.layer` holds **{block['placed']}** bar gate(s) (`BarGate_01`), each across the road
where a road barrier is mapped and turned with the road: {by['national']} from the national
source (Lantmäteriet Topografi 50, Sweden) and {by['osm']} from OpenStreetMap
(`barrier=lift_gate`, `barrier=swing_gate`). There is nothing to do.

* Forest roads and tracks, service roads and unclassified roads get a gate; larger public
  roads, residential streets and paths do not, nor does a road wider than the gate.
* None stands in a junction, on a bridge deck or in a ford: it is moved along its road
  ({block['moved']} here), or left out where there is no room.
* The bar is the prefab's own, which opens like a door. Where you do not want a road
  closed, delete the gate or open it.
"""

    def _place_names_section(self) -> str:
        """#490: the place names on the in-game map. Empty when none."""
        block = self.metadata.get("place_names") or {}
        placed = block.get("placed") or {}
        total = sum(int(v) for v in placed.values())
        if not total:
            return ""
        names = {
            "osm": "OpenStreetMap (`place=*`, named peaks, lakes, bays, islands, woods)",
            "topografi50": "Lantmäteriet Topografi 50, text theme",
            "kartverket": "Kartverket Stedsnavn",
            "nls": "the National Land Survey of Finland's geographic names",
        }
        detail = ", ".join(f"{n} {kind.replace('_', ' ')}" for kind, n in
                           sorted(placed.items(), key=lambda kv: -kv[1]))
        lines = [
            f"* `locations.layer` holds **{total}** place name(s) from "
            f"{names.get(block.get('source'), block.get('source'))}: {detail}.",
            "* Each is a base-game location prefab "
            "(`Prefabs/World/Locations/Common/...`) with its name set in "
            "`SCR_MapDescriptorComponent.DisplayName` (the in-game map) and in the "
            "Game Master label, the way Everon and Arland name theirs. The kind sets "
            "the font, colour and the zoom level the name shows from.",
            "* At most as many of each kind per km² as Everon or Arland have; the "
            "biggest places are kept first.",
        ]
        if block.get("national_source") and block.get("source") == "osm":
            lines.append(
                f"* The national gazetteer ({block['national_source']}) gave no names "
                f"({block.get('national_status')}); OpenStreetMap's were used.")
        if block.get("attribution"):
            lines.append(f"* Source: {block['attribution']}.")
        lines.append(
            "* To rename or move one, select it in the World Editor (it is a "
            "`GenericEntity` in the `locations` layer) and edit `DisplayName` and the "
            "Game Master `Name`; delete it to drop the label.")
        return "\n### Step 5.1h: Place names (base game)\n\n" + "\n".join(lines) + "\n"

    def _stones_section(self) -> str:
        """#422: the stones scattered over the land, and Lantmäteriet's
        Blockig mark when the operator supplied it. Empty on a map without
        stones."""
        block = self.metadata.get("stones") or {}
        count = int(block.get("stone_count") or 0)
        lines = []
        if count:
            labels = {
                "forest_coniferous": "coniferous forest", "forest_deciduous": "deciduous forest",
                "forest_mixed": "mixed forest", "fell": "fell, heath and scrub",
                "rock": "bare rock and scree", "grass": "meadow and grassland",
                "shore": "the shore band", "blockig": "block fields (Blockig mark)",
                "group": "rock groups", "ditch_bank": "ditch banks beside fields",
            }
            by = block.get("by_class") or {}
            detail = ", ".join(
                f"{n} in {labels.get(name, name)}" for name, n in sorted(by.items()) if n
            )
            lines.append(
                f"* `stones.layer` holds **{count}** granite stones (base game): {detail}. "
                "None on cropland, ley or built-up land. They lie on the ground "
                "(height above terrain), keep off roads, buildings and water, and the "
                "trees keep off the large ones.")
            if block.get("thinned"):
                lines.append(
                    "* The land would hold more stones than a project is given "
                    f"({int(block.get('max_objects') or 0)}), so they were thinned, the "
                    "block fields first.")
        groups = block.get("rock_groups") or {}
        n_rule = sum(int(groups.get(k) or 0) for k in (
            "groups_near_exposed_rock", "groups_24_50m", "groups_50_100m", "groups_far"))
        n_groups = n_rule + sum(int(groups.get(k) or 0) for k in (
            "groups_osm_boulder", "groups_named_stone"))
        if n_groups:
            lines.append(
                f"* **{n_groups}** rock groups: a boulder with stones round it, as the "
                f"base game's Arland has them: round each OSM boulder "
                f"({int(groups.get('groups_osm_boulder') or 0)}) and each named stone of "
                f"the place-name source ({int(groups.get('groups_named_stone') or 0)}), "
                f"and {n_rule} more, thickest on and near exposed rock (mapped bare rock, "
                f"block fields, steep ground: "
                f"{int(groups.get('groups_near_exposed_rock') or 0)}). Turn them off "
                "with `\"features\": {\"rock_groups\": false}`.")
        blockig = block.get("blockig_mark") or {}
        if blockig.get("used"):
            lines.append(
                f"* Lantmäteriet's Blockig mark (Topografi 50, CC0) gave "
                f"{int(blockig.get('polygons') or 0)} block field(s) on this map.")
        elif blockig.get("status") in ("missing", "invalid", "unreadable"):
            lines.append(
                "* Lantmäteriet's Blockig mark file was not usable "
                f"({blockig.get('status')}): no dense block fields. See docs/setup.md.")
        if not lines:
            return self._forest_decor_section()
        return ("\n### Step 5.1f: Stones (base game)\n\n" + "\n".join(lines) + "\n"
                + self._forest_decor_section())

    def _forest_decor_section(self) -> str:
        """Forest decoration, phase 1: the dead wood and understory in the
        planted forests. Empty when none was placed."""
        block = self.metadata.get("forest_decor") or {}
        trees = int(block.get("tree_objects") or 0)
        debris = int(block.get("debris_count") or 0)
        if not (trees or debris):
            return ""
        placed = block.get("placed") or {}
        stumps = int(placed.get("patch_stumps", 0)) + int(placed.get("scattered_stumps", 0))
        lines = [
            f"* The forests carry **{trees}** extra objects under their generators: about "
            f"{stumps} stumps ({int(block.get('thinning_patches') or 0)} thinning patches, where part "
            f"of the stand was cut), {int(placed.get('standing_dead', 0))} standing dead trees, "
            f"{int(placed.get('fallen_trees', 0))} fallen trees and hazel and raspberry bushes.",
        ]
        felled = int(placed.get("clearcut_stumps", 0))
        if felled:
            lines.append(
                f"* The clear-felled stands carry another {felled} stumps and "
                f"{int(placed.get('clearcut_raspberry', 0))} raspberry bushes.")
        if debris:
            lines.append(
                f"* `forest_decor.layer` holds **{debris}** fallen logs and branch piles (base game), "
                "each laid along the ground between its two ends. Delete the layer to remove them.")
        return "\n### Step 5.1i: Dead wood and understory (base game)\n\n" + "\n".join(lines) + "\n"

    def _forest_furniture_section(self) -> str:
        """Forest decoration phase 2: deer stands, feed racks, anthills,
        bark-beetle traps and timber stacks. Empty when none was placed."""
        block = self.metadata.get("forest_furniture") or {}
        placed = {k: int(v) for k, v in (block.get("placed") or {}).items() if v}
        if not placed:
            if block.get("failed"):
                return ("\n### Step 5.1j: Forest furniture (base game)\n\n"
                        "* The forest furniture step failed: no deer stands, feed racks, "
                        "anthills, traps or timber stacks. Regenerate to try again.\n")
            return ""
        names = {"deer_stand": "deer stands", "feed_rack": "feed racks",
                 "anthill": "anthills", "beetle_trap": "bark-beetle traps",
                 "timber_stack": "timber stacks"}
        detail = ", ".join(f"{v} {names.get(k, k)}" for k, v in placed.items())
        stats = block.get("stats") or {}
        osm = int(stats.get("deer_stand_osm_placed") or 0)
        lines = [
            f"* `forest_furniture.layer` holds {detail} (base game, "
            f"{int(block.get('object_count') or 0)} entities). Deer stands stand in the "
            "forest edge facing open land"
            + (f" ({osm} of them from OpenStreetMap hunting stands)" if osm else "")
            + "; feed racks near them beside a forest track; anthills in coniferous "
            "forest; bark-beetle traps beside forest tracks in spruce forest; timber "
            "stacks of wood-pile pieces at the dead ends and junctions of forest tracks. "
            "No tree or stone stands on any of them. A deer stand is a building: "
            "rebuild the navmesh after moving one.",
        ]
        return "\n### Step 5.1j: Forest furniture (base game)\n\n" + "\n".join(lines) + "\n"

    def _rail_track_note(self, track: dict, ruins: int = 0) -> str:
        """#355 step 2: what was laid of Rail Enfusion Redux track, or why
        nothing was."""
        laid = int(track.get("pieces") or 0)
        if not track.get("enabled"):
            return (
                "No rails were laid: railway track was switched off for this run, so\n"
                "the project depends on the base game only. Place track prefabs along the\n"
                "bed by hand, or generate again with `\"features\": {\"rail_track\": true}`."
            )
        if not laid:
            return (
                "No rails were laid: no standard-gauge main line on this map could take\n"
                "Rail Enfusion Redux track (yards, sidings, old and narrow-gauge lines get\n"
                "the bed only), so the project does not depend on the mod."
            )
        crossings = track.get("level_crossings") or {}
        bridges = track.get("bridges") or {}
        gaps = track.get("gaps") or {}
        parts = [
            f"**{laid}** Rail Enfusion Redux track pieces ({track.get('track_km', 0):g} km) lie on "
            f"the {track.get('lines', 0)} main line(s), chained along the OpenStreetMap line by "
            "the generator itself (`railways.layer`). They are plain prefabs: the mod's Railway "
            "Generator is not used, so nothing rebuilds or moves them when the world is opened. "
            "Each piece sits on the bed, its far end raised or lowered with the grade."
        ]
        if crossings.get("laid"):
            plates = int(crossings.get("plates") or 0)
            parts.append(
                f"At {crossings['laid']} level crossing(s) the track drops to the piece with road "
                "plates and rises again after it"
                + (f" ({plates} piece(s): a road and the cycleways beside it share one)."
                   if plates and plates < int(crossings["laid"]) else ".")
            )
        missed = int(crossings.get("on_main_lines") or 0) - int(crossings.get("laid") or 0)
        if missed > 0:
            parts.append(f"{missed} level crossing(s) have no road plates: the crossing piece does not fit there. "
                         "The road crosses the rail bed at the bed's own height.")
        if bridges.get("spans_laid"):
            parts.append(
                f"{bridges['spans_laid']} 40 m bridge span(s) carry the line over the "
                f"{bridges.get('on_main_lines', 0)} bridge(s) OpenStreetMap marks on it"
                + (f" and over {bridges['underpasses']} road(s) or stream(s) that pass under "
                   "the line without one." if bridges.get("underpasses") else ".")
                + (f" On a curve the spans turn at their joints, by up to "
                   f"{bridges['max_joint_deg']:g} degrees." if (bridges.get("max_joint_deg") or 0) >= 0.5 else "")
            )
        if track.get("tunnels"):
            placed = int((track.get("portals") or {}).get("placed") or 0)
            if placed:
                parts.append(
                    f"The track runs on through the {track['tunnels']} tunnel(s), on a straight "
                    f"grade under the hill between the mouths; {placed} Rail Enfusion Redux tunnel "
                    "portal(s) stand at the mouths, each a 25 m stub with its own cover mound. The "
                    "bore beyond it is not built: the hill is solid ground, so the track is seen "
                    "running on into the dark, but nobody can pass through."
                )
            else:
                parts.append(f"The track runs on under the hill through the {track['tunnels']} "
                             "tunnel(s): no portal could be placed.")
        catenary = track.get("catenary") or {}
        if catenary.get("masts"):
            parts.append(
                f"The {catenary.get('electrified_lines', 0)} electrified line(s) carry overhead "
                f"catenary: {catenary['masts']} masts beside the track and "
                f"{catenary.get('wire_spans', 0)} wire spans between them, none on a bridge or "
                "beside a level crossing."
            )
        if track.get("double_track_pieces_dropped"):
            parts.append(
                "Where a line has two tracks side by side only one is laid: the pieces are "
                "wider than the space between them. The other track has its bed."
            )
        if (gaps.get("off_line") or gaps.get("bridge_missed") or gaps.get("crossing_missed")
                or gaps.get("off_ground")):
            parts.append("A few short stretches where the pieces could not follow the line have no track.")
        sidings = track.get("sidings") or {}
        if sidings.get("laid"):
            offset = sidings.get("offset_m") or {}
            parts.append(
                f"{sidings['laid']} siding(s) ({sidings.get('track_km', 0):g} km) leave the main "
                "lines on Rail Enfusion Redux turnouts. The mod's turnout branches at 20 degrees, "
                "much more sharply than real yard track, so each siding is brought back beside "
                "the main line at the nearest spacing the pieces allow and then follows its "
                "OpenStreetMap line as closely as they can: the sidings lie "
                f"{offset.get('median')} m (median) and at most {offset.get('max')} m from where "
                "OpenStreetMap draws them. The import manifest lists each one "
                "(`railways.track.sidings`)."
            )
            if sidings.get("far_ends_open"):
                parts.append(
                    f"{sidings['far_ends_open']} passing loop(s) get a turnout at one end only; the "
                    "other end stops short of the main line."
                )
            if sidings.get("ends_at_road"):
                parts.append(
                    f"{sidings['ends_at_road']} siding(s) end before a road that crosses them: "
                    "the plain pieces have no road plates."
                )
        not_laid = sum((sidings.get("not_laid") or {}).values())
        rest = "Abandoned lines keep the bed only. " if ruins else "Disused and abandoned lines keep the bed only. "
        if not_laid:
            rest = (f"{not_laid} yard track(s) keep the bed only: they do not leave a main line, "
                    "or a turnout has no straight main track or no room there. ") + rest
        elif not sidings.get("laid"):
            rest = "Yards and sidings keep the bed only. " + rest
        parts.append(
            rest + "**The project "
            "needs Rail Enfusion Redux**: see the note at the top of this guide."
        )
        import textwrap

        return "\n".join(textwrap.wrap(" ".join(parts), 78))

    def _stream_crossing_note(self) -> str:
        """Step 5.1's note on the roads over small streams (#336); empty when
        the map has none."""
        crossings = int(self.culverts.get("crossings") or 0)
        if not crossings:
            return ""
        number = 6 if self._ditch_note() else 5
        if self.culverts.get("failed"):
            pipes = "Laying the pipes failed on this run, so these crossings have none."
        else:
            large = int(self.culverts.get("large_pipes") or 0)
            pipes = (
                f"{int(self.culverts.get('stream_pipes') or 0)} concrete pipes "
                "(`ConcretePipe_01_Long`, in the roads layer) lie end to end under "
                "them along the stream, from mouth to mouth; an end on level "
                "ground, where OSM has the stream piped on under ground, is buried."
            )
            if large:
                # #634: the 2 m pipe under a real road over a stream.
                # #725: one chain may lie under two (a motorway's carriageways).
                roads = sum(int(self.culverts.get(k) or 0) for k in ("large_chains", "large_joined"))
                pipes += (
                    f" Under {roads} real roads over a "
                    f"stream they are {large} of the 2 m `ConcretePipe_01_Large`, set into "
                    "the stream's bed; where the road leaves no room for one "
                    f"({int(self.culverts.get('large_no_room') or 0)} roads), the small pipe."
                )
        return f"""{number}. Where a road crosses a ditch, a drain or a stream ({crossings} on this
   map), the heightmap carries the road on over it on a low embankment
   instead of dipping into the stream's bed. {pipes}
   A river or a canal that OSM does not put the road on a bridge over is
   still crossed at the ground's own height: it needs a bridge or a ford.
"""

    def _bridge_note(self) -> str:
        """Step 5.1's note on the decks over the bridge ways (#375); empty
        on a map without one."""
        ways = int(self.bridges.get("bridge_ways") or 0)
        if not ways and not self.bridges.get("failed"):
            return ""
        number = 5 + bool(self._ditch_note()) + bool(self._stream_crossing_note())
        if self.bridges.get("failed"):
            return f"""{number}. Laying the concrete decks over the {ways} bridge way(s) failed on
   this run: those roads have no bridge. Regenerate the map.
"""
        lifted = int(self.bridges.get("lifted") or 0)
        lift = (
            f" {lifted} deck(s) stand higher than the roads meeting them, up to "
            f"{float(self.bridges.get('max_lift_m') or 0):g} m, to clear the road or the "
            "railway (and its wires) under them; the approaches climb to them."
            if lifted else ""
        )
        not_laid = sum(int(self.bridges.get(k) or 0) for k in ("off_terrain", "unseated", "too_curved", "unconnected", "footpaths"))
        skipped = f" {not_laid} bridge way(s) got no deck." if not_laid else ""
        footpaths = int(self.bridges.get("footpaths") or 0)
        unconnected = int(self.bridges.get("unconnected") or 0)
        if footpaths:
            skipped += (
                f" {footpaths} of them are path, footway, steps or bridleway bridges: the base game has no"
                " footbridge, and a road deck is far too big for a path, so the path"
                " crosses as the ground lies."
            )
        if unconnected:
            skipped += (
                f" {unconnected} of them no road or path meets at either end (a lone"
                " bridge in OSM)."
            )
        cut_cells = int(self.bridges.get("ground_cut_cells") or 0)
        if cut_cells:
            skipped += (
                f" Where the ground stood up through a deck it was cut down under it,"
                f" with a 1:1.5 slope round it, and a road passing under a deck has its"
                f" full width and shoulders clear to the slope: {cut_cells} heightmap vertices, up to"
                f" {float(self.bridges.get('max_ground_cut_m') or 0):g} m. Raise it"
                " again under a deck only if you move or remove the deck."
            )
        relaid = int(self.bridges.get("relaid_for_water") or 0)
        wet_pillars = int(self.bridges.get("pillars_in_water") or 0)
        if relaid or wet_pillars:
            # #625: said by the counts the bridge step wrote.
            skipped += (
                f" The pillars stand under the joints between the spans. On {relaid} deck(s)"
                " the spans were laid so that no pillar stands in the water (the 13 m span"
                " moved, the chain slid along the road, or one more span)."
                if relaid else " The pillars stand under the joints between the spans."
            )
            if wet_pillars:
                skipped += (
                    f" {wet_pillars} pillar(s) still stand in water: a river wider than one"
                    " 26 m span keeps one, about mid-river."
                )
        junction = int(self.bridges.get("junction_spans") or 0)
        if junction:
            skipped += (
                f" Where two bridges meet, {junction} span(s) are the railless"
                " `ConcreteBridge_01_*_Base` deck, and the railing is laid again beside"
                f" them in {int(self.bridges.get('railings') or 0)} piece(s) of"
                " `BridgeRailingMetal_01`, left open where the joining road drives through."
            )
        unflattened = int(self.bridges.get("roads_unflattened") or 0)
        if unflattened:
            skipped += (
                f" The {unflattened} road(s) on or beside the decks have their"
                " generator's `AdjustHeightMap` (category Terrain) off: left on,"
                " rebuilding such a road would level the ground under the deck up to"
                " the road and bury its pillars. Keep it off on any road you lay over"
                " a deck or end within about 10 m of one."
            )
        pairs = int(self.bridges.get("carriageway_pairs") or 0)
        if pairs:
            skipped += (
                f" Where a road's two carriageways cross on a deck each ({pairs} crossing(s)),"
                " the two decks are set to the same height and lifted together."
            )
        steep = int(self.bridges.get("decks_too_steep") or 0)
        if steep:
            skipped += (
                f" {steep} road deck(s) are steeper than 4 degrees (steepest"
                f" {float(self.bridges.get('max_deck_slope_deg') or 0):g}): check them"
                " and the roads meeting them in the roads layer."
            )
        ends_off = int(self.bridges.get("ends_off") or 0)
        if ends_off:
            water = int(self.bridges.get("ends_off_water") or 0)
            no_road = int(self.bridges.get("ends_off_no_road") or 0)
            why = (
                f" ({water} over water, {no_road} with no road meeting them)"
                if water or no_road else " (usually short footway and cycleway bridges)"
            )
            skipped += (
                f" {ends_off} deck end(s) lie more than 0.35 m off the ground under them"
                f"{why}: the metadata's bridges entry counts them; smooth the step"
                " with the terrain tool."
            )
        return f"""{number}. Each road on a bridge ({ways} way(s) on this map) is carried by a
   chain of concrete spans (`ConcreteBridge_01`, in the roads layer):
   {int(self.bridges.get('spans') or 0)} span(s) on {int(self.bridges.get('decks') or 0)} deck(s), with
   {int(self.bridges.get('pillars') or 0)} pillar(s) under the joints. The road spline runs on
   over the deck, just under its surface; the deck's own asphalt is what
   you see.{lift}{skipped}
"""

    def _forest_trees_section(self) -> str:
        if not self.tree_count:
            return self._forest_no_trees_section()

        planted = int(self.forest_trees.get("forests_planted") or 0)
        factor = self.forest_trees.get("density_factor")
        factor = 1.0 if factor is None else float(factor)      # #754: 0.0 is thinned
        thinned = ""
        if factor <= 0.0 and int(self.forest_trees.get("forests_with_generator") or 0):
            limit = f"{int(self.forest_trees.get('max_objects') or 0):,}".replace(",", " ")
            thinned = (
                "\n\n**The forests have no trees.** This map's hedges, gardens, "
                "farm yards, forest edges and shrub lines, which are never "
                f"thinned, take all of the {limit} trees and bushes a generated "
                "project is given, so the forests keep their outlines and "
                "generators but nothing is planted in them. A smaller area "
                "plants its forests."
            )
        elif factor < 1.0:
            limit = f"{int(self.forest_trees.get('max_objects') or 0):,}".replace(",", " ")
            thinned = (
                f"\n\n**Thinned to {factor:.0%}.** At full density this map's "
                f"forests would hold more than {limit} trees and bushes, the "
                "most a generated project is given, so every forest was "
                "planted at that share of its usual density. A smaller area "
                "is planted in full."
            )
        return f"""**The trees are in the project: {self._tree_count_text()} trees and bushes in {planted} forest(s).**
They are written under each generator in the form Workbench saves a built
forest. There is nothing to build.{thinned}

{self._tree_storage_text()}

How they were placed:

- **Species and density** follow what each generator planted when it was
  built in Workbench 1.9 on a test map (the table above). Per hectare of
  ground that can be planted: {self._recipe_densities()}. The stones and
  fallen trunks the engine adds are left out.{self._forest_stands_text().rstrip()}
- **Clear ground.** No tree stands on a road, in a building, in water, in
  a clearing mapped inside the forest, or outside the terrain. Water is
  every lake, pond and river area in the map data (also those this
  project has no spline for), a river or stream line at its nominal
  width, and the sea and lake beds carved into the heightmap. Mapped
  wetland is ground and is planted. That ground is cut out before
  anything is planted, with
  {TREE_ROAD_CLEARANCE_M:g} m to spare beside a road, {TREE_BUILDING_CLEARANCE_M:g} m around a building
  ({TALL_TREE_BUILDING_CLEARANCE_M:g} m for a forest's medium and grown trees) and
  {TREE_WATER_CLEARANCE_M:g} m at the water. (The engine's own build put about 4 % of its
  trees and bushes on roads on the same map.)
- **Height.** Each tree is written at the ground height of this map's
  heightmap at its position.

**The trees are in the world before its terrain is, and Phase 2 does not
disturb them.** A tree in a layer stands at the height written in the
file: it is not moved onto the terrain when the world loads, and importing
the heightmap does not move it. Measured in Workbench 1.9 on a 2 km test
map by following Phase 2 as it is written here (new terrain, heightmap
import, save, reopen): after the reopen every one of 10 805 trees stood
within 3 cm of the imported terrain, and a `vegetation.layer` saved in the
same session held every tree at the position it was generated with.

Before the import the trees hang in the air where the ground will be; that
is expected. What the viewport shows between the import and the reopen was
not checked, so judge the trees after Step 2.4 (save and reopen), not
before. And the trees do not follow the ground: change the terrain under
a forest afterwards (sculpting, a road generator that adjusts the height
map, a different heightmap imported over this one) and expect the trees
there to keep the height they were written with. Those three cases have
**not** been measured.

A forest generator does not need to be rebuilt. What a rebuild in the
editor does to trees that are already in the layer has not been measured:
a scripted rebuild of three planted forests left their tree counts
unchanged, and whether they were the same trees was not checked."""

    def _treeless_file_row(self) -> str:
        if not self.tree_count:
            return ""
        return (
            "| `Reference/vegetation_without_trees.layer` | The vegetation layer"
            " without its trees, for the Map Importer once the trees are in"
            f" `Worlds/{self.map_name}.wst`. No world loads it |\n"
        )

    def _tree_storage_text(self) -> str:
        """How the trees are loaded (#740): text for a manual import, a
        ``.wst`` streaming file after the Map Importer."""
        n = self.tree_count
        # Measured on Workbench 1.9.0.42 (docs/plans/TREE_STORAGE_740.md):
        # 0.86 KiB and about 15 microseconds per entity to open as text.
        gib = n * 0.86 / 2**20
        text = (
            "**The Map Importer moves these trees into a streaming file**,\n"
            f"`Worlds/{self.map_name}.wst`, the way the base game stores Everon's\n"
            "vegetation: it builds the file with Workbench, checks the count\n"
            "against `import_manifest.json` (`forests.wst`) and puts\n"
            "`Reference/vegetation_without_trees.layer` in place of\n"
            "`vegetation.layer`. The World Editor then draws the trees without\n"
            "loading them as entities, so the world opens as fast as one\n"
            "without trees. A dedicated server still loads every tree, about\n"
            "0.6 KiB each."
        )
        if n >= 1_000_000:
            minutes = max(1, round(n * 15e-6 / 60))
            text += (
                "\n\n**A manual import keeps them as text.** Following this guide\n"
                f"without the Map Importer, the World Editor loads all {self._tree_count_text()}\n"
                f"as entities: expect about {gib:.1f} GiB more memory and at least\n"
                f"{minutes} minute(s) more each time the world opens."
            )
        return text

    def _forest_no_trees_section(self) -> str:
        why = ""
        reason = TREE_NOT_PLANTED_REASONS.get(
            self.forest_trees.get("not_planted_reason") or ""
        )
        if reason:
            why = (
                f"\n\n> **This map should have had its trees planted and has not:**\n"
                f"> {reason}. Regenerate to try again."
            )
        return f"""**The trees are not in the project yet.** A generator written into a layer
loads empty. It plants its forest when Workbench rebuilds it, and the
built trees are then saved into `vegetation.layer` (about 130 bytes each).
This was measured with a Workbench script that asks each generator to
rebuild (the engine's `OnShapeChanged`), on Workbench 1.9; the click path
that does the same in the editor has not been walked through, so none is
written here.{why}

Measured on a test map, worth knowing before you build:

- Save the world once in Workbench first. In a world that has never been
  saved the same build took about 17 ms per tree; after one save, 0.24 ms.
- About 4 % of the planted trees and bushes stood on a road, with or
  without the generator's `m_bAvoidRoads` set. Look along the roads that
  cross a forest."""

    @staticmethod
    def _forest_generator_table() -> str:
        """Forest type -> generator, with what that generator was measured
        to plant. Built from config so the guide cannot name a generator
        the layer does not use."""
        rows = [
            "| Forest type | Generator | Measured: objects per hectare | What it plants |",
            "|---|---|---|---|",
        ]
        for forest_type, path in KNOWN_FOREST_PREFABS.items():
            name = path.rsplit("/", 1)[-1].removesuffix(".et")
            per_ha, mix = FOREST_GENERATOR_MEASURED.get(path, (None, None))
            rows.append(
                f"| {forest_type} | `{name}` | "
                f"{per_ha or 'not measured'} | "
                f"{mix or 'not measured'} |"
            )
        return "\n".join(rows)

    def _phase_vegetation_water(self) -> str:
        lakes = self.features.get("lakes", 0)
        rivers = self.features.get("rivers", 0)
        forests = self.features.get("forest_areas", 0)

        return f"""## Phase 7: Vegetation & Water (Generators)

> **v1.4.0 — Atlas 2 alignment:** vegetation and water splines now use
> descriptive names derived from OSM tags. Forests are
> `Forest_<species>_<quadrant>_<NNN>` (`Forest_Pine_NE_001`,
> `Forest_Deciduous_SW_004`). Lakes use the OSM name when present
> (`Lake_Vanern`, `Lake_Storsjon`) and fall back to `Lake_<quadrant>_<NNN>`.
> Rivers use the OSM name (`River_Dalalven`) or `River_<quadrant>_<NNN>`
> for anonymous waterways.
>
> Reference prefabs Atlas 2 calls out by name
> ([`docs/Atlas2.pdf`](../docs/Atlas2.pdf)):
>
> - Rivers: `R_RiverMedium_01.et`
>   (`ArmaReforger > Prefabs > WEGenerators > Water > River`). Every wet
>   stretch of a stream, river or canal already carries one (Step 6.2).
> - Forests: {self._forest_preamble()}

The vegetation and water layers contain pre-drawn splines projected to
Enfusion local coordinates and clipped to the terrain. Every coniferous,
deciduous or mixed forest spline carries the forest generator for its
type. Every lake, pond and reservoir spline carries a Lake Generator, and
every wet stretch of a stream, river or canal a river generator (Step 6.2).

### Step 6.1: Forests

Your terrain has **{forests}** forest areas identified from OpenStreetMap.
They are closed `SplineShapeEntity` outlines in the vegetation layer
(touching areas are merged, so the layer can hold fewer splines than
that; `import_manifest.json` lists every one under `forests`). Each
coniferous, deciduous, mixed, scrub or heath polygon has a
`ForestGeneratorEntity` child chosen by its type:

{self._forest_generator_table()}

{self._forest_trees_section()}

Mapped tree rows and hedges are lines with a vanilla line generator
(`PrefabGeneratorEntity`) and their plants inside it. Mapped single trees
and orchard trees stand on their own; orchards are planted in rows and the
ground under them stays painted as farmland. Bogs, fens, marshes, reed
beds, wet meadows and salt marshes are kept free of trees.{self._forest_edge_sentence()}{self._garden_sentence()}{self._land_use_site_sentence()}

> The table lives in `webapp/config/forests.py`: `KNOWN_FOREST_PREFABS`
> maps a forest type to a generator, and `FOREST_PREFAB_GUIDS` holds each
> generator file's resource GUID. A path without its GUID is refused, since
> Workbench silently creates nothing for a wrong one. The `leaf_type` in
> `Reference/osm_forests.geojson` shows which type applies to each polygon.

### Step 6.2: Water Bodies

Your terrain has **{lakes}** lakes/ponds/reservoirs and **{rivers}** rivers/streams.

**Lakes (closed splines)**: The water layer contains one closed `SplineShapeEntity`
per lake/pond/reservoir. Each lies **flat, {LAKE_SURFACE_BELOW_LEVEL_M:g} m under the level the
heightmap shaped that lake's shore to** (the bank hides the water's edge, and
the bed is carved deeper by as much), and carries an `LG_Lake_01` Lake Generator child
(`LakeGeneratorEntity`), so the lake has water in game and on the in-game map
(Phase 10). Like a forest generator, it is built when Workbench calls
`OnShapeChanged`: move one point of the spline a little and back, or let the
importer build it. A lake whose ring has no levelled ground under it (a sliver
smaller than the heightmap's cells) stays an outline: the water would float
above the shore. `import_manifest.json` counts both under `lakes`.

Where a stream or river ends at a lake, the lake's spline reaches out over the
stream's end, so one water meets the other with no bare bed between them, and
no lake spline lies over another lake's: the later one stops at the first
(`lakes.mouths` and `lakes.overlap_removed_m2` in the manifest). A stream's
water sinks to the lake's over its last metres.

> A Lake Generator builds no water from a spline of more than
> **{LAKE_GENERATOR_MAX_WRITTEN_POINTS} points** (the repeated closing point counted): Workbench logs
> `Too many points to generate, terminating` and the bed lies bare. Every
> lake spline here is written with at most {LAKE_RING_MAX_POINTS + 1} (`lakes.rings_fitted` in the
> manifest counts those that had to give up points for it). If you add
> points to a lake's spline by hand, keep it under that.

> **One lake is several splines.** Where a lake's spline has a hollow
> (inward) corner, a Lake Generator lays water twice over, and over the
> land in the corner: dark, straight-edged bands then show on the lake
> from some views. Where two neighbouring points have the same x it
> leaves water out. So a lake is written as pieces with no hollow corner
> that meet along straight cuts, each with its own Lake Generator, named
> after the lake with `_p02`, `_p03` and so on (`lakes.splines` and
> `lakes.rings_split` in the manifest). The pieces share the points
> along a cut. If you reshape a shore, move a shared point in both
> pieces, and give no piece a hollow corner.

> Keep the spline flat. The water surface follows the spline's height, and
> the bed below it is already carved into the heightmap. The spline is the
> water's edge: it lies one terrain cell and a metre outside the mapped
> shoreline, where the carved bank is, and every bit of ground inside it that
> is lower than the level is under water. Pull a point outward only where you
> want the water to reach.

**Rivers, streams and canals (open splines)**: every stretch where the
heightmap's carved channel holds water is one open `SplineShapeEntity`,
written **at the water surface**, with an `R_RiverMedium_01` river generator
child (`RiverEntity`, base game). Its `Width` is the water's width (a stream
3 m, a canal 8 m, a river 15 m), `SplineOffsetUp` is 0, and it carries a
`GUID` of its own. The water shows as soon as the world loads: no build step.
The water breaks where a road crosses on its embankment over a culvert, where
the stream runs into a lake or the sea, and wherever it would not stand in
its channel; it runs on under a bridge. The wet channel is painted as gravel,
so no grass grows up through it. Ditches, drains and waterways mapped as
intermittent stay dry, as plain open splines. A river drawn as an area that
the heightmap carved flat gets a closed spline with an `LG_Lake_01` Lake
Generator at that level, as a lake does. A river drawn as an area that
slopes gets its centre line's river
water spread across the area: every point of that spline carries its own
width (`RiverPointData` in the layer file, `WidthOverride Fixed` with a
`FixedWidth`), measured from bank to
bank, and the line is moved to the middle between the banks. The engine
takes at most 100 m, so a river wider than that stays dry for now
(`dry_km.too_wide`), and so does a stretch where the ground beside the area
is lower than the water (`dry_km.unbanked`). `import_manifest.json` counts
all of this under `rivers` (`across_areas`, `area_km`, `area_max_width_m`). Where the
ground bars a stream higher than its channel is cut (an old mill dam or a
causeway that no map data knows), the water stops in front of it and starts
again behind it; `rivers.barriers` lists each such place (local x, z and the
height of the rise), so you can open a gap there by hand. A stream drawn
through a large building (a footprint of {BUILDING_STREAM_GAP_MIN_AREA_M2:.0f} m² or more) is not cut and has
no water under the building and {stream_gap_margin_m(float(self.hm.get('grid_cell_size_m', 2.0))):.0f} m round it (`dry_km.building`): the
building stays, and the stream ends on each side of it.

> Keep each river spline where it is. Its points follow the carved channel
> and its height is the water level the channel was cut below. Moving a
> point up or down moves the water with it.

> The flow map (how the water moves) is not in the package. Workbench builds
> one per river, named after its `GUID` (`.Rivers/<GUID>_flow.edds` beside
> the world), with the `GenerateFlowMaps` plugin, from the command line:
> `-wbmodule=ResourceManager -plugin=GenerateFlowMaps -run -world="worlds/<map>.ent"`.
> Not yet tried on a generated map: until it is built, expect the water to
> stand still.
{self._sea_shore_section()}
### Step 6.3: Buildings

Your terrain has **{self.features.get('buildings', 0)}** building footprints
extracted from OpenStreetMap. As of v1.4.1, the buildings layer
(`Worlds/{self.map_name}_Layers/buildings.layer`) auto-places every building as a
positioned `Prefabs/Structures/.../Building_*.et` instance — no manual
prefab-dropping needed.

OSM `building=<type>` tags are mapped to verified stock Reforger prefabs:

| OSM building type        | Reforger prefab |
|--------------------------|-----------------|
| {BUILDING_SIZE_CLASS_TAGS["Building_House"]} | by size: {building_size_class_cell("Building_House", self.object_pack_keys)} |
| {BUILDING_SIZE_CLASS_TAGS["Building_Residential"]} | by size: {building_size_class_cell("Building_Residential", self.object_pack_keys)} |
| `apartments` / `dormitory` | {self._pack_cell("Building_Apartments", "`Villa_E_2I01`")} |
| `terrace` / `semidetached_house` / `bungalow` / `cabin` / `hut` / `allotment_house` | the house ladder; a terrace longer than two houses is a row of them (below) |
| {BUILDING_SIZE_CLASS_TAGS["Building_Church"]} | by size: {building_size_class_cell("Building_Church", self.object_pack_keys)} |
| `commercial` / `retail` / `office` / `supermarket` / `kiosk` / `hotel` / `pub` / `restaurant` | `ShopModern_E_01` (a large shop: a hall, below) |
| `school` / `kindergarten` / `college` / `university` | {self._pack_cell("Building_School", "`MunicipalOffice_E_01_school` (or `_school_v2`)")} |
| `hospital` / `civic` / `public` / `government` / `townhall` / `train_station` / `prison` / `courthouse` / `library` / `community_centre` / `post_office` / `clinic` / `doctors` / `religious` (a mosque, a temple, a synagogue) | `MunicipalOffice_E_01` (or `_beige`) |
| `fire_station`           | `FireStation_E_01` (or `_white`) |
| `police` (Sweden: Lantmäteriet Polisstation) | `Villa_E_2I01_Police`, at any size |
| `industrial` / `warehouse` / `factory` / `manufacture` | {self._pack_cell("Building_Industrial", "`Office_E_01`")}; over twice the office's size a closed hall, a small one `HouseAddon_Garage_E_01` or `Shed_01` |
| `garage` / `garages`     | {self._pack_cell("Building_Garage", "`HouseAddon_Garage_E_01`")} |
| `farm` (the farmhouse)   | {self._farmhouse_cell()} |
| `barn`                   | {self._barn_cell()} |
| `shed` / `boathouse` | {self._pack_cell("Building_Shed", "`Shed_01`")} |
| {BUILDING_SIZE_CLASS_TAGS["Building_Outbuilding"]} | by size: {building_size_class_cell("Building_Outbuilding", self.object_pack_keys)} |
| {BUILDING_SIZE_CLASS_TAGS["Building_Service"]} | by size: {building_size_class_cell("Building_Service", self.object_pack_keys)} |
| `roof` / `carport`       | not placed: a roof on posts has no prefab of its size |
| `toilets` / `parking` / `tower` / `silo` / `storage_tank` | small: as `outbuilding` or `service`, never a farm building; larger: `HouseAddon_Garage_E_01`, `Office_E_01` or a closed hall |
| `greenhouse` / `ruins` / `grandstand` / `stadium` / `slurry_tank` / `proposed` | not placed: no prefab stands for them |
| {BUILDING_SIZE_CLASS_TAGS["Building_Military"]} | by size: {building_size_class_cell("Building_Military", self.object_pack_keys)} |
| {BUILDING_SIZE_CLASS_TAGS["Building_Bunker"]} | by size: {building_size_class_cell("Building_Bunker", self.object_pack_keys)} |
| {BUILDING_SIZE_CLASS_TAGS["Building_Generic"]} | by size: {building_size_class_cell("Building_Generic", self.object_pack_keys)} |

In Sweden the type comes from the building's purpose in Lantmäteriet's register
(issue #397): a house, flats, a school, a shop, or an `outbuilding`; a business or
industrial building far from the shop's or office's size takes the `yes` ladder.
A shop over twice `ShopModern_E_01`'s size (`retail`, `commercial`,
`supermarket` or a `shop=*` on `building=yes`; in Sweden a large business
building) is a closed hall instead: `Gym_E_02`, the warehouse or
`FactoryHall_E_01`, by shape (issue #564).
Sizes are the building's oriented bounding box, matched against each prefab's
measured footprint (issue #214). Only an untagged `building=yes` can become a
shed: a small `house` or `residential` is far more often a cottage. A
`building=yes` takes the use of an amenity drawn on the same outline (a school,
a hospital, a fire station, a police station, a library, a post office...). A
police station is always the police villa, whatever its size. A school, civic building, fire station or
shop under half its prefab's size is a kiosk or a shelter, not the
building, and is sized like `building=yes` instead. A church is sized on its
own ladder, from the wayside chapel (`Chapel_01`) to the large church
(`Church_01`, 41 m tower), turned so its tower stands at the west end
(issue #564). A `terrace` or `semidetached_house` (in Sweden Lantmäteriet's
radhus and kedjehus) longer than two houses is laid as a row of
`House_Town_E_2I01` houses wall to wall along its long side, alternating with
the orange one; their gables are bare walls. Where a terrace is drawn one
unit at a time (Lantmäteriet always does; OpenStreetMap sometimes), the units
that share a wall are first merged into one row, which is laid across their
party walls with as many of those houses as fit in its length; a row bent at
an angle becomes two rows (issue #574). Buildings drawn in OpenStreetMap as multipolygon
relations (a block round a courtyard, a building of several wings) are placed
too, one prefab per outline (issue #388).
{self._object_pack_note()}{self._building_ruins_note()}{self._building_pads_note()}
Every path **and its resource GUID** was read off a Workbench-saved
`.layer` file in public Reforger mod source on GitHub — see the docstring at
[`webapp/config/buildings.py`](../webapp/config/buildings.py) for the sourcing
methodology and the per-entry provenance count.

> **Check your buildings actually appeared.** Releases up to and including
> v1.15.3 referenced building prefabs by the *addon* GUID instead of each
> `.et` file's own resource GUID. Workbench resolves nothing for that form,
> creates no entity, and **logs nothing at all** — so every building in every
> map generated by those versions was dropped without a single error message
> (issue #198). Terrain, surfaces and satellite imagery were unaffected, which
> is what made it easy to miss. It is fixed here, but the failure mode is
> invisible, so verify it once: open the world, select
> `buildings.layer` in the Layers panel, and confirm the entity count matches
> the number above. An empty layer with a non-zero count means the references
> did not resolve — file an issue with your Workbench version.

Buildings whose centroid would have fallen on top of an asphalt road have
been dropped automatically (so traffic/pathing isn't broken — known as the
"L12 de-conflict" step).
{self._terrace_rows_note()}{self._building_overlaps_note()}{self._buildings_in_water_note()}

**To swap a variant** (e.g. use a wooden house instead of `House_Village_E_1I01`
for `Building_House`): edit `webapp/config/buildings.py` and change **both**
the path in `KNOWN_BUILDING_PREFABS` and its GUID in `BUILDING_PREFAB_GUIDS`.
A path without a matching GUID entry is refused at startup rather than shipped
— changing the path alone would silently drop every building of that category,
which is exactly what issue #198 was.

Get the GUID by right-clicking the `.et` in the Workbench Resource Browser →
*Copy Resource GUID*, or by dragging the prefab into an empty world, saving,
and reading the `<Class> : "{{GUID}}<path>"` line out of the resulting
`<world>_Layers/default.layer`. GUIDs differ per file — even between variants
of one building — and are version-specific.

**To go back to footprint-marker mode** for a category: remove its entry from
`KNOWN_BUILDING_PREFABS` (and its GUID).

> Source data: `Reference/osm_buildings.geojson` and `features.json`
> (look for the `buildings` array)."""

    def _farmhouse_cell(self) -> str:
        """The farmhouse row: the base game's farmhouse, or the pack's house
        ladder where a pack is used (#388)."""
        cell = building_size_class_cell("Building_Farmhouse", self.object_pack_keys)
        return f"by size: {cell}" if cell else "`FarmHouse_E_1L01`"

    def _barn_cell(self) -> str:
        """The barn row: the base game's barn and cowsheds (#880), or a
        pack's own barns (#309), by size."""
        return f"by size: {building_size_class_cell('Building_Barn', self.object_pack_keys)}"

    def _pack_cell(self, category: str, base_text: str) -> str:
        """A row whose base-game cell is ``base_text``: the packs' prefabs
        for ``category`` where one of them has any (#766)."""
        from config.buildings import PACK_BUILDING_PREFABS

        if not any(category in PACK_BUILDING_PREFABS.get(k, {}) for k in self.object_pack_keys):
            return base_text
        known, _ladders, large = building_catalogue(self.object_pack_keys)
        cell = building_size_class_cell(category, self.object_pack_keys)
        text = f"by size: {cell}" if cell else f"`{_prefab_name(known[category])}`"
        if category in large:
            text += "; a large one by shape: " + ", ".join(
                f"`{_prefab_name(p)}`" for p in large[category])
        return text

    def _object_pack_note(self) -> str:
        """What the object packs changed in the table above (#309, #766)."""
        return "".join(self._one_pack_note(key) for key in self.object_pack_keys)

    def _one_pack_note(self, key: str) -> str:
        from config.buildings import BUILDING_PREFAB_ADDON, BUILDING_PREFAB_VARIANTS
        from config.object_packs import OBJECT_PACKS

        pack = OBJECT_PACKS.get(key)
        if pack is None:
            return ""
        why = (
            "the default for this map's country"
            if self.object_pack_reason == "default" else "requested for this map"
        )
        models = sorted(
            {_prefab_name(p) for p, owner in BUILDING_PREFAB_ADDON.items() if owner == pack.key}
        )
        coloured = sorted(
            _prefab_name(rep) for rep, variants in BUILDING_PREFAB_VARIANTS.items()
            if BUILDING_PREFAB_ADDON.get(rep) == pack.key and len(set(variants)) > 1
        )
        used = next(
            (d.get("buildings") for d in self.required_addons if d.get("key") == pack.key), 0,
        )
        if pack.key == SCANDI_OBJECTS.key:
            what = f"""The table's `SO_` buildings come from the
Workshop addon **{pack.name}** (`{pack.addon_guid}`). It is asked first; a kind
or size it has nothing for is taken from the next pack, if the map has one, and
then from the base game. Beyond the table, a `carport` up to a double one is
`SO_Carport_01`, a `farm_auxiliary` is sized as an `outbuilding`, a small
`toilets` is `SO_Dass_01`, a large enough `train_station`
the station, a food shop from the foodstore's size `SO_Lanthandel_01`, a kiosk or
snack bar `SO_Korvkiosk_01`, a petrol station's shop `SO_Bensinstation_Butik`,
a `boathouse` `SO_Sjobod_01` with its front to the water (one that would stand in
the water is left out), and a terrace long enough one or more `SO_Radhus_4`
(four homes each).
Get version {pack.measured_version} or later of the addon: in an older one
many of these buildings stand back to front."""
        elif len(self.object_pack_keys) > 1:
            what = f"""Where the first pack has nothing of that
kind and size, houses come from the Workshop addon **{pack.name}**
(`{pack.addon_guid}`)."""
        else:
            what = f"""The houses and the large barn in the
table come from the Workshop addon **{pack.name}** (`{pack.addon_guid}`), not
from the base game; every other row is the base game's."""
        return f"""
**Object pack: {pack.name}** ({why}). {what} {used} building(s) of
this map use it. Where the table names {" or ".join(f"`{n}`" for n in coloured)},
each building gets one of that model's colour variants, picked from its OSM id,
so the same map always comes out the same. The pack's prefabs in use:
{", ".join(f"`{n}`" for n in models)}. Each was measured in Workbench (GUID,
class, box, foundation) on addon version {pack.measured_version}; a later
version of the addon that renames one will leave those buildings missing
without an error, so check the entity count as described below.
"""

    def _terrace_rows_note(self) -> str:
        """How many terrace units were merged into rows (#574)."""
        rows = self.features.get("terrace_rows") or {}
        if not rows.get("rows"):
            return ""
        return f"""
**{rows['units_merged']} of {rows['units']} terrace units that share a wall
were merged into {rows['rows']} rows of {rows['row_houses']} row houses.** A
short row holds one house; the houses stand over the units they replace, not
one per unit, so count rows, not units, when you compare with the map.
"""

    def _building_overlaps_note(self) -> str:
        """How many buildings were skipped for standing inside another (#310)."""
        overlaps = self.features.get("building_overlaps") or {}
        dropped = overlaps.get("dropped") or 0
        if not dropped:
            return ""
        share = overlaps.get("max_share") or 0.0
        return f"""
**{dropped} building(s) were skipped because their prefab would have stood
inside another one.** Every OSM footprint gets one whole catalogue prefab, so
a terrace mapped one unit at a time, or a house with its garage mapped as a
second building, became houses standing inside each other. Where two placed
prefabs would share more than {share:.0%} of the smaller one, the building
with a real `building=*` type or a name was kept, then the one with the
larger OSM footprint; the kept ones are placed exactly as before. Drag in a
prefab by hand where you want a gap filled.
"""

    def _buildings_in_water_note(self) -> str:
        """How many buildings were skipped for standing in water (#622)."""
        wet = self.features.get("buildings_in_water") or {}
        dropped = wet.get("dropped") or 0
        if not dropped:
            return ""
        share = wet.get("max_share") or 0.0
        readmitted = wet.get("readmitted") or 0
        back = (
            f"{readmitted} building(s) that had been skipped for standing inside one "
            "of them are placed after all. " if readmitted else ""
        )
        return f"""
**{dropped} building(s) were skipped because their prefab would have stood in
water.** A catalogue prefab is often wider than the footprint it stands for,
and the water reaches a little past the mapped shoreline, so a shed or a
boathouse on the bank ended up in the lake or across the stream. Where more
than {share:.0%} of a placed prefab would stand on ground below the water of a
lake, a river or a stream, the building is left out, with its yard, garden
and fence; a building at the water's edge on dry ground stays. {back}Drag in a
prefab by hand where you want one at the water.
"""

    def _road_signs_note(self) -> str:
        """What props.layer holds (#311)."""
        counts = self.metadata.get("road_signs") or {}
        total = sum(counts.values())
        if not total:
            return ""
        parts = ", ".join(f"{n} {kind}" for kind, n in sorted(counts.items()))
        return (
            f" This map has **{total}** ({parts}). Stops, crossings and speed "
            "limits are signed where OpenStreetMap marks them. A give-way "
            "triangle (the base game's own, no addon) stands where OSM has "
            "`highway=give_way` and on each approach of a minor road to a "
            "junction with a tertiary or larger road, or into a roundabout, "
            "unless OSM puts a stop or traffic signals there. The pack has no "
            "place-name sign, so town names are not signed."
        )

    def _building_ruins_note(self) -> str:
        """What "Ruins only" did to the buildings layer (#883), or ""."""
        block = self.metadata.get("building_ruins") or {}
        if not block.get("enabled"):
            return ""
        ruins = int(block.get("ruins") or 0)
        stand_ins = int(block.get("stand_ins") or 0)
        kept = int(block.get("kept") or 0)
        text = f"""
**Ruins only: {ruins} building(s) are written as ruins.** The option was on
for this map, so the table above says what each building *was*: the layer
holds its ruin instead, the prefab the game itself leaves when that building
collapses (`.../Dst/<building>_Ruin.et`), on the same spot and turned the
same way. A ruin is a `StaticModelEntity`: it cannot be destroyed again, has
no doors or rooms, and its `coords` Y is an altitude, not a height above the
terrain: a ruin you move in the World Editor does not follow the ground by
itself. The ground was levelled, the yards painted and the fences laid as
for the standing buildings. Towers, chimneys, silos and tanks placed as
landmarks still stand."""
        if stand_ins:
            text += (
                f" {stand_ins} of the ruins are another model's: the "
                "building's own model has no ruin in the game (or names one "
                "of a different size), so it got the ruin of the nearest "
                "model of its kind, centred on its footprint."
            )
        if kept:
            text += (
                f" {kept} building(s) are left standing: a concrete bunker "
                "has no ruin in the game."
            )
        return text + "\n"

    def _building_pads_note(self) -> str:
        """How much ground was moved to seat buildings (#309)."""
        pads = self.elev.get("building_pads") or {}
        levelled = pads.get("levelled") or 0
        fell_back = pads.get("fell_back") or 0
        still_open = pads.get("still_open") or 0
        if not (levelled or fell_back):
            return ""
        text = f"""
**The ground was levelled under {levelled} building(s).** A building stands
with its origin on the terrain, and each prefab's foundation reaches a
measured depth below that. Where the ground inside a building's footprint
fell further than its foundation reaches, the heightmap was flattened under
it (largest cut {pads.get('max_cut_m', 0):.1f} m, largest fill
{pads.get('max_fill_m', 0):.1f} m) with a bank back to the natural ground.
Streets and water were not touched; a driveway or a path is levelled with
the plot it leads to."""
        if fell_back:
            text += (
                f" {fell_back} plot(s) could not be levelled for the object "
                "pack's house (too steep, or a street or water under it) and "
                "got the base game's building for that footprint instead."
            )
        if still_open:
            text += (
                f" {still_open} building(s) still stand over ground lower "
                "than their foundation reaches (a cliff, a carved stream, a "
                "quay): look at those from street level."
            )
        return text + "\n"

    def _sea_shore_section(self) -> str:
        """Step 6.2's sea-and-shore block, on a map with sea only (#721).

        The package sets no ocean or shore material (contract §4) and cannot
        hold a shore map: Workbench builds that from the imported terrain.
        Without it the sea has no waves against the shore. The dialog labels
        are the ones the #721 reporter used, not yet checked by us.
        """
        if not self.elev.get("is_coastal_map"):
            return ""
        return """
#### Sea and shore (this map has sea)

The package sets no ocean or shore material and has no shore map, so the
sea shows **no waves against the shore** until the shore map is built.
**The map importer (v0.11.0 or later) does all of this for you** on a map with
sea. Without it, do these steps once, after the terrain is imported and the
world saved:

1. Select `GenericWorldEntity world` and open its **Environment** section.
2. Set all three water slots:
   - **Ocean material**: `Terrains/Common/Water/Ocean/ocean.emat`
   - **Ocean simulation**: `Terrains/Common/Water/Ocean/Simulation/oceanSimIsland.emat`
   - **Shore simulation**: `Terrains/Common/Water/Ocean/Simulation/ShoreSim_base.emat`

   The shore simulation is required. Without it *Build Shore map* builds
   nothing, and says so only in the log ("there is no shore simulation in
   the world").
3. In the **Terrain Tool**, click **Build Shore map**.
4. **File > Save World**. The save writes `<world>.smd` and
   `<world>_SMD.conf` beside the world file, and a `.Shore` folder.

Saved, the world block in `default.layer` reads:

```
 OceanMaterial "{5BD82BC098CB7A2C}Terrains/Common/Water/Ocean/ocean.emat"
 OceanSimulation "{824449EC2DE478DD}Terrains/Common/Water/Ocean/Simulation/oceanSimIsland.emat"
 ShoreSimulation "{FF44213235FE9E4C}Terrains/Common/Water/Ocean/Simulation/ShoreSim_base.emat"
```

> The field labels are the ones reported in issue #721. Rebuild the shore map
> after you change the terrain along the coast.
"""

    def _phase_testing(self) -> str:
        return f"""## Phase 8: Testing (5 minutes)

### Step 7.1: Save Everything

1. **File > Save World** (Ctrl+S)
2. Ensure no unsaved changes in any layer

### Step 7.2: Play in Editor

1. Open **`Worlds/{SCENARIO_WORLD_PREFIX}{self.map_name}.ent`** — the Game Master scenario. The base
   world has no game mode on purpose, so Play there has nothing to start.
2. Click the **Play** button in the toolbar (or press F5)
3. You should spawn in **Game Master** mode
3. Use Game Master controls to fly around and inspect:
   - Terrain elevation and shape
   - Surface materials and transitions
   - Road placement (if applicable)
   - Lighting and atmosphere

### Step 7.3: Verify Checklist

- [ ] Terrain shape matches expected topography
- [ ] Surface materials look natural (grass, rock, forest floor visible)
- [ ] No obvious visual glitches or missing textures
- [ ] Roads follow correct paths (if placed)
- [ ] Sky, lighting, and fog look correct"""

    def _navmesh_ceiling_note(self) -> str:
        """The `MapMaxY` advice: printed only when this terrain needs the raise (#320)."""
        max_ground = self.elev.get("max_elevation_m")
        max_y = navmesh_map_max_y(max_ground)
        if max_y == NAVMESH_DEFAULT_MAP_MAX_Y:
            return ""
        return f"""
> **The navmesh ceiling is already raised.** The highest ground on this map is
> {float(max_ground):.0f} m. The AI world prefab stops the navmesh at `MapMaxY {NAVMESH_DEFAULT_MAP_MAX_Y}`, so the
> scenario's `SCR_AIWorld` already carries `MapMaxY {max_y}` on all three navmesh projects.
> Leave it as it is. A navmesh built under the {NAVMESH_DEFAULT_MAP_MAX_Y} m ceiling has nothing above it, and AI
> cannot walk on that ground.
"""

    def _phase_navmesh(self) -> str:
        scenario = f"{SCENARIO_WORLD_PREFIX}{self.map_name}"
        return f"""## Phase 9: AI Navmesh (build it last)

AI can only move where a navmesh has been built. The ZIP cannot carry one, because Workbench
builds it from the finished map. Without it the map loads and plays, but AI stands still.

> The labels below were read off the running Navmesh Tool on **Arma Reforger Tools 1.9.0.42**.

### Step 9.1: Build last, in the scenario

1. First finish everything that changes where one can walk: roads, buildings, trees and terrain edits.
   The navmesh is static. **Build it again after any later edit of that kind.**
2. Open **`Worlds/{scenario}.ent`**, the Game Master scenario. Its `default` layer holds the
   `SCR_AIWorld` the navmesh belongs to. It has three navmesh projects: **Soldiers**, **BTRlike**
   (vehicles) and **LowRes**.
{self._navmesh_ceiling_note()}
### Step 9.2: Build and save each of the three navmeshes

1. Click the **Navmesh Tool** toggle on the World Editor toolbar. A panel opens with `Vertical Offset`,
   `Navmesh`, `Show`, the tabs `Generate` / `View`, and the buttons `Generate`,
   `Stop Generation` and `Save Navmesh`.
2. Click **Generate**. A dialog titled **Connect** asks for `Navmesh types:`. Pick **Soldiers**
   and click **OK**. This choice decides what is built; the `Navmesh` list in the panel only
   decides what is shown.
3. A dialog titled **Generator area** follows (tabs `Index` / `Position`, `From` / `To`,
   `Tile x:` / `Tile y:`). It is already filled in with the whole map. Click **OK** to start.
4. Progress shows as `n / N (ETA: …)`. The log reports `Generation starts on area: …`, and
   `Generation finished! Total time: …` when it is done.
5. Click **Save Navmesh**. A dialog titled **Choose Navmesh** opens. Its list stays empty until a navmesh
   file exists. Click **Other**.
6. A save dialog titled `Choose navmesh` opens (type `Navmesh files (*.nmn)`).
   **It starts in the game's own `addons/data` folder, not in this project**, so pressing Save
   there writes into the game install. Instead, browse to
   `{DEFAULT_ADDON_DIR}\\{self.map_name}\\Worlds\\Navmeshes\\` and save under exactly these names.
   The folder already holds a `.nmn.meta` for each, and `SCR_AIWorld` already names them:

{self._navmesh_file_table()}

7. Repeat steps 2 to 6 for **BTRlike** and **LowRes**.

Each save writes `X.nmn` and a folder `.NavData/X/` next to the `X.nmn.meta`, and keeps that
`.meta`. Keep all of them.

### Step 9.3: The files are already named in `SCR_AIWorld`

The scenario's `SCR_AIWorld` already names the three files above in each project's `NavmeshFile`,
so **there is nothing to set**: save under those names and the map uses the navmesh the next time
the scenario opens. If you save under another name, set that project's `NavmeshFile` to it and
**File > Save World**.

**Until the navmesh is built, `(E)` lines in the log are expected and harmless.** Each time the
scenario opens, every project logs `metafile without corresponding resource`,
`Wrong GUID for resource … in property "NavmeshFile"`, `Unable to open navmesh file` and
`Failed to load Navmesh from file!`, because the `.nmn` does not exist yet. The world loads and
the build goes on. Once a file is built and saved they stop for that project.

### Step 9.4 (optional): build all three without the dialogs

Instead of Step 9.2, Workbench can build and save all three in one run, with no window to click.
Save your work and close Workbench first, then run from a command prompt in the Tools' `Workbench`
folder (`<game>` is the Arma Reforger install, `<mods>` the folder holding the Workshop mods this
project depends on; leave `<mods>,` out if it has none). This is the form that was measured:

```
ArmaReforgerWorkbenchSteamDiag.exe -noThrow -gproj "{DEFAULT_ADDON_DIR}\\{self.map_name}\\addon.gproj" -addonsDir "<game>\\addons,<mods>,{DEFAULT_ADDON_DIR}" -wbModule=NavmeshGeneratorMain -run -autogenerate "{{{scenario_ent_guid(self.map_name)}}}Worlds/{scenario}.ent"
```

It opens the scenario, builds Soldiers, BTRlike and LowRes one after the other, saves each to the
file named above and exits by itself. The log ends with `Navmesh autogeneration is finished.`
(measured on Tools 1.9.0.42: 2 min 52 s from start to exit for a 2 048 x 2 048 m map).

To check after the build, read the log when the scenario opens. A project whose file loads logs
nothing. `No navmesh file specified! Will initialize empty navmesh world.` means a project has no
file named, and AI that uses it will not move.

### What to expect

Measured on a generated 2 048 x 2 048 m map (2 496 roads, 1 772 buildings, **no trees**),
on 12 cores, with peak memory at 2.8 GB:

| Navmesh | Tiles | Time | Size |
|---|---|---|---|
| LowRes | 100 | 2 s | 0.1 MB |
| BTRlike | 7 225 | 19 s | 12.8 MB |
| Soldiers | 7 225 | 1 min 36 s | 26.0 MB |

**Larger maps and maps with trees are not measured.** Time and size grow at least with the
area, so expect a long build on a big map.

AI walks on it: on a generated 2 km map with the files pre-wired, a US fire team spawned in Play
walked 66 to 78 m to a move waypoint in 30 seconds.

> **Not checked yet:** whether a packed or published addon includes the `.NavData` folders, and
> whether **Generator area** can rebuild part of a map after an edit."""

    def _navmesh_file_table(self) -> str:
        """The three files `SCR_AIWorld` names, from the one table (#496)."""
        label = {"Soldiers": "Soldiers", "BTRlike": "BTRlike (vehicles)", "LowRes": "LowRes"}
        rows = ["   | Navmesh type | Save as |", "   |---|---|"]
        rows += [
            f"   | {label.get(f['project'], f['project'])} | `{f['nmn']}` |"
            for f in navmesh_files(self.map_name)
        ]
        return "\n".join(rows)

    def _phase_ingame_map(self) -> str:
        scenario = f"{SCENARIO_WORLD_PREFIX}{self.map_name}"
        return f"""## Phase 10: The in-game map (export it last)

The map players open in game (and in Game Master) needs two files that only Workbench can make
from the finished world: the map's vector data (`.topo`: roads, buildings, areas, water, hills)
and its background picture (relief with forest and water). The scenario already has the map
entity, `SCR_MapEntity` in `Worlds/{scenario}_Layers/default.layer`; until both files are set
on it, the in-game map has no data.

Do this after everything else that changes the world (roads, buildings, trees, lakes, place
names), and again after any later edit of that kind.

### Step 10.1: Export

1. Open **`Worlds/{scenario}.ent`**, the scenario. Export from it, not from `Worlds/{self.map_name}.ent`:
   the base world has no map entity, and the exporter refuses it ("Map Entity not found").
2. Open the World Editor tool **Export Map data** (Bohemia's own, in the game's scripts).
3. Set its destination folder (tooltip: "Folder where the file will be saved") to a folder in
   this project, e.g. `MapData/`. A folder outside the project is refused
   ("Could not open output file").
4. Export twice, once per export type:
   - `GEOMETRY_2D` writes `{scenario}.topo`;
   - `RASTERIZATION` writes `{scenario}.tga`, a 4096 x 4096 picture.
   Click **Export** after choosing each.

### Step 10.2: Wire them up

1. Import `{scenario}.tga` as a texture, so it becomes an `.edds`.
2. Select `SCR_MapEntity` in the scenario's `default` layer and set:
   - `Map Geometry Data` to `MapData/{scenario}.topo`;
   - `Satellite background image` to the imported picture.
   These are the property names Bohemia's own map prefabs store
   (`Prefabs/World/Game/Arland/MapEntity_Arland.et`).
3. **File > Save World**.

### What comes out

Measured on a generated 5.4 km map (Workbench 1.9.0.42): roads, buildings, forest and other
areas, hills and lakes go into the `.topo`. **Power lines do not**: the exporter writes no power
line from poles and wires, which is how vanilla lines are built too (Arland's own export gives
none either). **Rivers do not** unless a river generator is added by hand.

> **Not checked yet:** how the map looks in game (alignment, the cost of a big forest area
> chunk), and the picture on a rectangular map.

### Step 10.3: The sound map (forest, lake and town ambience)

The insects, distant birds and background sound come with the ambient-sound entity the
managers layer already places, but they pick forest, meadow, town or lake from the world's
**sound map**. Without one, every spot counts as meadow: butterflies and the meadow sound in
the forest, and no mosquitoes over lakes at night. The same exporter makes it.

1. Open **`Worlds/{self.map_name}.ent`**, the base world: its `SoundWorld` entity (managers layer)
   is the one the sound map belongs to. No map entity is needed for this export.
2. In **Export Map data**, set the destination folder to `Worlds/` and the export type to
   `SOUNDMAP`, then click **Export**. It writes `{self.map_name}.smap`, named after the world.
3. Select the `SoundWorld` entity in the `managers` layer and set its sound map property
   (stored as `{SOUND_MAP_PROPERTY}`, as in Bohemia's `SoundWorld_Arland.et`) to
   `Worlds/{self.map_name}.smap`.
4. **File > Save World**. Export again after later changes to trees, buildings or lakes.

Measured on a copy of a generated 5.1 km map (Workbench 1.9.0.42, Play mode): without a sound
map 1 024 of 1 024 sample points read meadow; with it, 561 forest, 458 meadow, 4 town, and a
forest point switched its insects and background sound from meadow to forest. The export took
about 12 s. The number of insects did not change, only which kind appears where.

> **Not checked:** this step through the **Export Map data** dialog itself (the measurement
> called the same exporter function from a script), and a sea coast."""

    def _known_limitations(self) -> str:
        crs = self.input_data.get("crs", "Unknown")
        countries = self.input_data.get("countries", [])
        elev_source = self.elev.get("source", "Unknown")
        elev_res = self.elev.get("resolution_m", "Unknown")

        border_note = ""
        if len(countries) > 1:
            border_note = (
                f"\n- **Border area**: Your terrain spans {', '.join(countries)}. "
                f"Settings are optimised for the primary country. "
                f"Surfaces near the border may need minor adjustment."
            )

        return f"""## Known Limitations & Tips

### Data Accuracy
- **Elevation resolution**: Source data is {elev_source} ({elev_res}m resolution).
  Terrain features smaller than {elev_res}m may not be represented.
- **Map features**: Roads, forests, and buildings come from OpenStreetMap volunteer mapping.
  Coverage quality varies by region.{border_note}

### Enfusion Workbench Behaviour
- **Save after imports**: Always save your world (Ctrl+S) after importing heightmaps and
  surface masks. After the heightmap import, close and reopen the world to see the changes.
- **Performance**: Large terrains (4096+ faces) may take longer to load and edit.
  Consider reducing detail settings in the Workbench if performance is poor.

### Coordinate System
- Coordinates: **{crs}**
- All reference data uses Enfusion local metres (origin at terrain SW corner)."""

    def _surface_mask_file_table(self) -> str:
        """Return markdown table rows for surface masks present in this generation."""
        descriptions = {
            "forest_floor": "Surface mask: deciduous forest floor",
            "pine_floor": "Surface mask: coniferous forest floor",
            "asphalt": "Surface mask: paved areas",
            "gravel": "Surface mask: gravel roads",
            "dirt": "Surface mask: dirt roads, paths and barn yards",
            "rock": "Surface mask: rock/slopes",
            "sand": "Surface mask: sand (beaches, lake and sea shores)",
            "water_edge": "Surface mask: water edge/mud",
            "wetland": "Surface mask: wetland (tall wild grass)",
            "heath": "Surface mask: heath (heather)",
            "fell": "Surface mask: fell (mountain grass)",
            "meadow": "Surface mask: meadow grass",
            "clearing": "Surface mask: fresh clear-cuts",
            "lawn": "Surface mask: lawn round the houses (Grass_01)",
            "crop": "Surface mask: crop fields (Crop_Field_01)",
            "row_crop": "Surface mask: row crops, vegetables, orchards (Crop_Field_02)",
        }
        # #565
        for surface_name, more in SITE_GUIDE_MASKS.items():
            descriptions[surface_name] += more
        rows = []
        for name in SURFACE_IMPORT_ORDER:
            if name in self.surfaces_present:
                desc = descriptions.get(name, f"Surface mask: {name.replace('_', ' ')}")
                rows.append(f"| `Sourcefiles/surface_{name}.png` | {desc} |")
        return "\n".join(rows) + ("\n" if rows else "")

    def _appendix_files(self) -> str:
        return f"""## Appendix A: File Reference

### Project Files
| File | Purpose |
|------|---------|
| `addon.gproj` | Enfusion project definition |
| `Worlds/{self.map_name}.ent` | Base world (empty file — the content is in its layers) |
| `Worlds/{self.map_name}_Layers/default.layer` | Terrain entity + atmosphere prefabs |
| `Worlds/{self.map_name}_Layers/managers.layer` | Camera, weather, audio, destruction managers |
| `Worlds/{self.map_name}_Layers/gamemode.layer` | Empty on purpose: the game mode is in the scenario |
| `Worlds/{self.map_name}_Layers/roads.layer` | Pre-generated road entities |
| `Worlds/{self.map_name}_Layers/vegetation.layer` | {self._vegetation_file_note()} |
{self._treeless_file_row()}| `Worlds/{self.map_name}_Layers/water.layer` | Placeholder for water entities |
| `Worlds/{self.map_name}_Layers/buildings.layer` | OSM-detected building entities |
| `Worlds/{self.map_name}_Layers/props.layer` | Road signs (Swedish maps with the SFP Objects pack), hay bales, and the graves, sheds, vegetables, play equipment and goals of cemeteries, allotments, playgrounds and football pitches |
| `Worlds/{SCENARIO_WORLD_PREFIX}{self.map_name}.ent` | Game Master scenario: a sub-scene of the base world |
| `Worlds/{SCENARIO_WORLD_PREFIX}{self.map_name}_Layers/default.layer` | Game mode, AI world (navmesh), perception manager, map |
| `Missions/{self.map_name}.conf` | Mission header — names the scenario, so it is listed in the game |

### Source Files (for import into Workbench)
| File | Purpose |
|------|---------|
| `Sourcefiles/heightmap.asc` | Primary heightmap (ESRI ASCII Grid) — **use this** |
| `Sourcefiles/heightmap.png` | Alternative heightmap (16-bit PNG) |
| `Sourcefiles/heightmap_preview.png` | Visual preview of elevation |
| `Sourcefiles/colour_map.png` | Terrain colour map painted from the surfaces: the satellite-map import |
| `Sourcefiles/satellite_map.png` | {self.satellite.get('source', 'Sentinel-2')} satellite imagery, a reference picture |
| `Sourcefiles/surface_grass.png` | Surface mask: grass/meadow (always present) |
{self._surface_mask_file_table()}| `Sourcefiles/surface_preview.png` | Combined surface preview |

### Reference Files (for manual placement)
| File | Purpose |
|------|---------|
| `Reference/roads_enfusion.geojson` | Road data with local coordinates |
| `Reference/roads_splines.csv` | Road spline points (local metres) |
| `Reference/roads_reference.csv` | Road type/surface/width for manual prefab setup |
| `Reference/features.json` | Lakes, rivers, forests, buildings |
| `Reference/metadata.json` | Full generation metadata |
| `{IMPORT_MANIFEST_FILENAME}` | Machine-readable import contract (schema-versioned) |
| `Reference/osm_*.geojson` | Raw OpenStreetMap data |
| `surface_assignments.json` | Spline → surface mask mapping + Atlas 2 import order (v1.4.0) |"""

    def _appendix_parameters(self) -> str:
        settings = self.settings
        face_x = self.face_x
        face_z = self.face_z
        dims = self.hm.get("dimensions", "unknown")

        return f"""## Appendix B: Terrain Parameters Reference

All values are pre-computed and ready to use:

```
Terrain Grid Size X:    {face_x}
Terrain Grid Size Z:    {face_z}
Grid Cell Size:         {self.hm.get('grid_cell_size_m', 2.0)}m
Terrain Size:           {self.hm.get('terrain_size_m', 'unknown')}
Height Scale:           {self.elev.get('dialog_height_scale', 0.03125):.6g}  (New Terrain dialog value — leave at default)
Min Elevation:          {self.elev.get('min_elevation_m', 0):.1f}m  (editor Y; negative = water bed)
Max Elevation:          {self.elev.get('max_elevation_m', 0):.1f}m
Elevation Range:        {self.elev.get('max_elevation_m', 0) - self.elev.get('min_elevation_m', 0):.1f}m
World Y=0 equals:       {'sea level (heights are absolute)' if self.heights_are_absolute else self.datum_altitude + ' (lowest land)'}
Real-world Range:       {self.elev.get('absolute_min_elevation_m', 0):.1f}m - {self.elev.get('absolute_max_elevation_m', 0):.1f}m

Heightmap Dimensions:   {dims} pixels
Heightmap Format:       ESRI ASCII Grid (.asc) — recommended
                        16-bit PNG (.png) — alternative

Invert in X axis:       unchecked
Invert in Z axis:       checked
Resample heights:       unchecked (use raw metres from .asc)

Default Surface:        {self.recommended_default} ({self.default_material})
Surface Masks:          {self.surf.get('count', 5)} masks
Block Violations:       {self.surf.get('block_saturation', {}).get('violations', 0)}

Coordinate System:      {self.input_data.get('crs', 'Unknown')}
Countries:              {', '.join(self.input_data.get('countries', ['Unknown']))}
```"""

    def _appendix_troubleshooting(self) -> str:
        return """## Appendix C: Troubleshooting

### World crashes when reopening after surface painting (issue #151)
Symptom: surface painting works normally, but the next time you double-click the world
`.ent` to reopen, Workbench crashes.

Most likely cause: one or more materials in the Paint panel do not exist in your
Resource Browser. Workbench silently saves a reference to the missing path; on reload
NVTT fails to resolve it and crashes. This can happen if you followed an older guide
that mentioned `ForestFloor_01.emat` or `Mud_01.emat` — those names do not exist in all
Reforger installs.

Fix:
1. Open the project in Workbench (if it won't open, create a new empty world first to get
   access to the Resource Browser)
2. In the Resource Browser, confirm every material listed in your Paint panel exists under
   `ArmaReforger/Terrains/Common/Surfaces/`
3. Remove any unrecognised materials from the Paint panel before saving
4. Use **Fill Surface Layer (clear others)** on a layer you dragged in, rather than
   "Change Layer's Material..." on the default layer — the latter has been a crash trigger

If the world will not open at all, restore from a backup before the surface painting
step, or regenerate the map and follow the updated Step 3.2 instructions.

### Workbench crashes the instant you brush any surface paint (issue #111)
Look in `error.log` for lines like:
```
RESOURCES (E): Wrong GUID/name for resource @"{58D0FB3206B6F859}Prefabs/..."
WORLD     (E): Unknown keyword/data 'TerrainGridSizeX' at offset ...
```
If those appear, the map was generated by a pre-1.5 build (≤ v1.4.10). The
generator was emitting every world prefab with the addon-level GUID instead
of the per-prefab GUID Workbench's resource DB requires, so the terrain
entity loaded broken and NVTT crashed on the first brush stroke
(`nvtt::CubeSurface::toGamma` access violation). **Regenerate the map with
v1.5.0 or newer** — the fix re-wires every world prefab with its real
verified GUID and drops the inline terrain-grid properties (those belong in
`tileMap.conf`, not the layer file). No manual workaround in Workbench.

### World hangs at a low percentage when opening
This is caused by SplineShapeEntities (forest or water areas) with too many
vertices for the Workbench renderer — raw OSM polygon boundaries can exceed
1,500 vertices per entity. The generator now caps splines at 200 points using
Ramer-Douglas-Peucker simplification, so this should not occur for newly
generated maps. If you have an older generated map, regenerate it from the
webapp to get simplified layers.

### Workbench crashes on world reopen after heightmap import (issue #120)
Symptom: you complete `Import Height Map…`, then double-click the world `.ent`
file to reopen, and Workbench crashes a few milliseconds after `WORLD: CreateEntities`.
`crash.log` shows `nvtt::CubeSurface::toGamma` with an access violation reading `0x8`
(a null-pointer dereference inside the cubemap baker).

Root cause: maps generated by **v1.5.6 or earlier** omit the
`GenericWorldEntity world { SkyPreset…; PlanetPreset {…}; CloudsRenderer…;
CloudsPreset…; LensFlaresConfig… }` block at the top of `default.layer`. The
v1.5.0 fix for issue #111 dropped that block while removing inline terrain
properties; restoring it correctly was the v1.5.7 fix for issue #122. Without
those material references, NVTT's cubemap bake at world load has no source
materials and dereferences a null `CubeSurface*` on reopen.

Check the version banner on line 1 of `Worlds/<MapName>_Layers/default.layer`.
If it reads `v1.5.6` or earlier, **regenerate the map with v1.5.7 or newer**.
There is no manual Workbench workaround — the missing material references must
be present before the first reload, and Workbench will not synthesize them.

After regenerating, follow the new Step 2.2 verbatim: leave **Resample heights**
unchecked (it's unchecked by default — do not enable it), and after Import use
**File > Save World** (Ctrl+S), *not* the Terrain Tool's Save button. The
Terrain Tool's Save writes the `.terr` file but does not persist world-level
changes, which is a separate hazard documented in Step 2.2.

### Project won't open
- Ensure the folder is in the correct addons directory (NOT inside OneDrive)
- Verify ArmaReforger is listed as a dependency in your Projects panel
- Try removing and re-adding the project

### Terrain is flat after heightmap import
- Did you **Save** and reopen the world after import? This is required.
- Check that you imported `heightmap.asc` (not the preview PNG)
- Make sure **Resample heights** was left **unchecked** — enabling it with the
  default Lowest/Highest fields rescales the whole map into a 0–1 m strip
- Leave **Height scale** at the dialog default (0.03125). It does **not** rescale
  an `.asc` imported with Resample off, so a non-default value is not the cause

### Surface masks look wrong
- Did you import in the correct order? (rock -> forest -> asphalt -> sand/dirt)
- Did you **Save** after importing all masks?
- Check the **Info & Diags** tab for block saturation issues
- Try re-importing: right-click surface > Priority Surface Mask Import from...

### Blocky artifacts on terrain
- Check block saturation: Info & Diags > Ctrl+X in viewport
- If blocks show Red in the 3x3 grid, use **Merge** to combine surfaces
- Consider reducing to 3-4 surface types in dense areas

### Roads not visible
- Ensure the **roads** layer is **enabled** (eye icon checked) in the hierarchy
- Each road spline carries its `RoadGeneratorEntity`, and (on a map from
  this version on) the road built under it. A generator written without its
  road loads empty: the road mesh exists only after Workbench has rebuilt it
  (Phase 6, Step 5.2), and until then the spline shows the painted road
  surface on the ground and no road. `import_manifest.json` says which
  (`road_in_layer` per spline).
- Splines without a generator render as a thin debug line only

### "resource not registered" warnings for Reference/ files
Workbench may print warnings such as:
```
resource not registered: Reference/features.json
resource not registered: Reference/metadata.json
```
These are **expected and harmless**. The `Reference/` folder contains helper
files for you (building locations, road list, generation metadata) — they are
not Enfusion resources. Workbench scans the entire addon directory and warns
about any file it does not recognise. You can safely ignore these warnings.

### No sky/atmosphere
- v1.5.7+ authors the `GenericWorldEntity world { SkyPreset …; PlanetPreset {…};
  CloudsRenderer …; CloudsPreset …; LensFlaresConfig … }` block at the top of
  `default.layer`. After **File > Save World** and reopen the sky should appear.
- Verify `Lighting_Default.et` is present in the default layer and enabled.
- Open the Environment tab on `GenericWorldEntity world` and confirm the
  sky / planets / clouds slots are populated. Ocean material slots are
  intentionally empty: on a map with sea, fill them and build the shore
  map as Step 6.2 (*Sea and shore*) describes.
- If you regenerated against an old build (≤ v1.5.6), see the "Workbench
  crashes on world reopen after heightmap import" entry above — those bundles
  also lack the env materials and will crash on reopen, not just render dark.

### Performance issues
- Large terrains (4096+ faces) may be slow in the editor
- Reduce World Editor quality settings
- Close unnecessary panels
- Consider working with a smaller terrain first"""

    def _appendix_data_sources(self) -> str:
        """Appendix D — concrete record of which APIs/datasets supplied
        this specific generation (issue #75). Pulls live source strings out
        of metadata for elevation, satellite, and per-feature-category vector
        providers, then renders fixed attribution lines."""
        elev_source = self.elev.get("source", "Unknown")
        elev_res = self.elev.get("resolution_m")
        elev_line = f"- **Elevation:** {elev_source}"
        if elev_res is not None:
            elev_line += f" ({elev_res} m resolution)"

        sat_lines = []
        if self.satellite:
            sat_source = self.satellite.get("source", "Sentinel-2 Cloudless (EOX)")
            sat_dims = self.satellite.get("dimensions", "")
            sat_line = f"- **Satellite imagery:** {sat_source}"
            if sat_dims:
                sat_line += f" ({sat_dims})"
            sat_lines.append(sat_line)
        else:
            sat_lines.append("- **Satellite imagery:** not generated")

        countries = self.input_data.get("countries") or []
        if not countries:
            countries = [self.input_data.get("primary_country", "UNKNOWN")]

        feature_rows = []
        if self.feature_sources:
            for category in ("roads", "buildings", "water", "forests", "land_use", "fields",
                             "land_cover_fill", "forest_stages", "forest_types", "trees"):
                src = self.feature_sources.get(category)
                if src:
                    feature_rows.append(f"| {category.replace('_', ' ').title():<10} | {src} |")
        if not feature_rows:
            feature_rows.append("| (no per-category source info recorded) | |")
        feature_table = "\n".join(feature_rows)

        attribution_lines = []
        sources_seen = set()
        sources_seen.add(elev_source)
        if self.satellite:
            sources_seen.add(self.satellite.get("source", ""))
        for v in self.feature_sources.values():
            sources_seen.add(v)

        def _matches(needle: str) -> bool:
            return any(needle.lower() in s.lower() for s in sources_seen if s)

        if _matches("OpenStreetMap"):
            attribution_lines.append(
                "- **OpenStreetMap:** © OpenStreetMap contributors, "
                "licensed under the [Open Database License (ODbL)]"
                "(https://www.openstreetmap.org/copyright)."
            )
        if _matches("Lantmäteriet") or _matches("Hydrografi") or _matches("Marktäcke") or _matches("STAC"):
            attribution_lines.append(
                "- **Lantmäteriet** (STAC Höjd / STAC Bild / Hydrografi / Marktäcke): "
                "open data under [CC0 1.0]"
                "(https://creativecommons.org/publicdomain/zero/1.0/) "
                "via the Lantmäteriet open data programme."
            )
        if _matches("ESA WorldCover"):
            attribution_lines.append(
                "- **ESA WorldCover 10 m 2021 v200** (land cover where OpenStreetMap has none): "
                "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data "
                "(2021) processed by ESA WorldCover consortium, licensed under "
                "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
            )
        if _matches("Jordbruksverket"):
            attribution_lines.append(
                "- **Jordbruksverket** (Sweden: field blocks, crop parcels, the meadow and "
                "pasture inventory): open data from the Swedish Board of Agriculture's "
                "INSPIRE services."
            )
        if _matches("Naturvårdsverket"):
            attribution_lines.append(
                "- **Naturvårdsverket** (Nationella Marktäckedata, NMD2023 and NMD2018) and "
                "**Skogsstyrelsen** (Utförda avverkningar): where Sweden's clear-cuts and young "
                "forest are, and what its forests are made of; open data under [CC0 1.0]"
                "(https://creativecommons.org/publicdomain/zero/1.0/)."
            )
        if _matches("Sentinel-2") or _matches("EOX"):
            attribution_lines.append(
                "- **Sentinel-2 Cloudless** (EOX): Contains modified Copernicus "
                "Sentinel data 2024, processed by EOX IT Services GmbH."
            )
        if _matches("Copernicus DEM") or _matches("COP30") or _matches("AWS"):
            attribution_lines.append(
                "- **Copernicus DEM GLO-30:** © DLR e.V. 2010-2014 and "
                "© Airbus Defence and Space GmbH 2014-2018, provided under "
                "the [Copernicus Data License]"
                "(https://spacedata.copernicus.eu/web/cscda/data-access/cop-dem)."
            )
        if _matches("OpenTopography"):
            attribution_lines.append(
                "- **OpenTopography:** SRTM / COP30 access via "
                "[OpenTopography.org](https://opentopography.org/)."
            )
        if _matches("ALOS"):
            attribution_lines.append(
                "- **ALOS World 3D 30 m (AW3D30):** © JAXA, distributed via the "
                "[JAXA Earth Observation Research Center]"
                "(https://www.eorc.jaxa.jp/ALOS/en/dataset/aw3d30/aw3d30_e.htm)."
            )
        if _matches("Kartverket"):
            attribution_lines.append(
                "- **Kartverket** (Norway): open data under "
                "[NLOD 2.0](https://data.norge.no/nlod/en/2.0/)."
            )
        if _matches("Topografi 50"):
            attribution_lines.append(
                "- **Lantmäteriet Topografi 50** (Sweden: power lines, place names): open data under "
                "[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)."
            )
        if _matches("Stedsnavn"):
            attribution_lines.append(
                "- **Kartverket Stedsnavn** (Norway, place names): © Kartverket, licensed "
                "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
            )
        if _matches("NLS geographic names"):
            attribution_lines.append(
                "- **National Land Survey of Finland, geographic names** (place names): "
                "© Maanmittauslaitos, licensed under "
                "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
            )
        if _matches("Byggnader") and not _matches("Byggnader unavailable"):
            attribution_lines.append(
                "- **Lantmäteriet Byggnader** (Sweden, building footprints and "
                "purpose): © Lantmäteriet, licensed under "
                "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
            )
        if _matches("NVE"):
            attribution_lines.append(
                "- **NVE** (Norwegian Water Resources and Energy Directorate, "
                "power lines): open data under "
                "[NLOD 2.0](https://data.norge.no/nlod/en/2.0/)."
            )
        if _matches("Maa-amet"):
            attribution_lines.append(
                "- **Maa-amet** (Estonia): open data, "
                "[Maa-amet open data terms](https://geoportaal.maaamet.ee/eng/)."
            )
        if _matches("NLS"):
            attribution_lines.append(
                "- **NLS Finland:** open data under the "
                "[NLS open data licence]"
                "(https://www.maanmittauslaitos.fi/en/opendata-licence-version1)."
            )
        if _matches("Datafordeler"):
            attribution_lines.append(
                "- **Klimadatastyrelsen DHM** (Denmark): open data via "
                "[Datafordeleren](https://datafordeler.dk/)."
            )
        if _matches("GUGiK"):
            attribution_lines.append(
                "- **GUGiK** (Poland): open data via "
                "[GUGiK Geoportal](https://www.geoportal.gov.pl/)."
            )
        # Country detection is always Natural Earth.
        attribution_lines.append(
            "- **Country detection:** [Natural Earth 10m Admin 0 Countries]"
            "(https://www.naturalearthdata.com/) — public domain."
        )

        attribution_block = "\n".join(attribution_lines)
        country_str = ", ".join(countries)

        return f"""## Appendix D: Data Sources

This map was generated using the following sources. Source selection is
automatic per area — the table below records exactly what was used for
**this** generation.

### Per-layer providers

{elev_line}
{chr(10).join(sat_lines)}
- **Country detection:** Natural Earth 10m Admin 0 Countries (public domain)
- **Covered countries:** {country_str}

| Feature    | Provider |
|------------|----------|
{feature_table}

### Attribution & licences

{attribution_block}

If you republish or redistribute the generated map (e.g. as a Workshop
upload), please preserve the attribution above so each upstream dataset
is properly credited."""

    def _appendix_next_steps(self) -> str:
        return f"""## Appendix E: Next Steps

Once your basic terrain is set up, consider:

1. {self._vegetation_next_step()}
2. **Building placement**: Reference `features.json` for building locations and types
3. **NavMesh generation**: AI cannot move without it. Build it last, in the scenario: see **Phase 9**.
4. **Additional detail**: Add power lines, fences, rocks, and other environmental objects
5. **Lighting refinement**: Adjust sun angle, fog density, and time of day
6. **Ocean setup**: If your terrain has sea, set the ocean and shore slots on the WorldEntity and build the shore map (Step 6.2, *Sea and shore*)
7. **Publishing**: When ready, use Workbench > Publish Addon to share your map

---

*Generated by [Arma Reforger Base Map Generator](https://github.com/tubalainen/arma_reforger_base_map_generator_ng) **v{APP_VERSION}***"""
