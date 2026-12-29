# Output Files

The generated ZIP package is organized into an Enfusion-ready project structure:

## Enfusion Project Files

| File | Format | Purpose |
|------|--------|---------|
| `addon.gproj` | Enfusion project | Workbench project file (open this in Enfusion Workbench) |
| `*.ent` | Enfusion entity | World entity with pre-configured terrain settings |
| `*_default.layer` | Enfusion layer | Layer index for the world |
| `*_managers.layer` | Enfusion layer | Game managers (camera, weather, sounds, map, etc.) |
| `*_gamemode.layer` | Enfusion layer | GameMode entry point |
| `*_roads.layer` | Enfusion layer | Road spline entities (one `SplineShapeEntity` per road segment) |
| `*_vegetation.layer` | Enfusion layer | One closed `SplineShapeEntity` per forest polygon — drag a Forest Generator (`FG_*`) prefab onto each. Also the gardens round houses (#466): fruit trees, bushes, a birch or rowan, nettles by the walls and kitchen-garden beds in each house's lawn as top-level trees, and the hazel hedges round a quarter of the plots. Every building drawn as a house gets one, whatever its tag (#479). Round barns, cowsheds, haylofts and industrial buildings (#479): birch, hornbeam, hazel, elder, a fruit tree and nettles at the base game's measured density, alone or in small clumps, with the side facing the road left open |
| `Reference/vegetation_without_trees.layer` | Enfusion layer | The vegetation layer without its trees (#740), outside the layers folder so no world loads it. The Map Importer builds the trees into `Worlds/<Map>.wst` with Workbench's `-builddata` (the world block carries `streamingBlock` and `boundMins`/`boundMaxs` for it), checks the count against `import_manifest.json` → `forests.wst.expected_streamable` and puts this file in place of `vegetation.layer`. Only when a tree is planted |
| `*_water.layer` | Enfusion layer | One closed `SplineShapeEntity` per lake/pond/reservoir — drag a Lake Generator (`LG_*`) prefab onto each |
| `*_railways.layer` | Enfusion layer | Rail Enfusion Redux track pieces chained along the main lines (#355 step 2), seated on the track bed, plus tunnel portals, catenary masts and wires on electrified lines, and ruined base-game track on disused lines (#357); only when something is written. The project depends on Rail Enfusion Redux only when a Rail Enfusion Redux object is written |
| `*_powerlines.layer` | Enfusion layer | Base-game power poles (`SCR_PowerPole`, RELATIVE_Y, written at y 0 with `angleY`) and one vanilla `Powerline.et` wire per span, its cables running slot to slot, along the OpenStreetMap power lines (#361); junction and step-down poles, transformer kiosks and 110 kV yards where lines meet, step down or end at a substation (#369); only when a pole is written. No generator: nothing rebuilds them. No mod needed |
| `*_barriers.layer` | Enfusion layer | Fences, walls, retaining walls and guard rails along the OpenStreetMap `barrier=fence/wall/retaining_wall/guard_rail` ways (#389), and the fence round each house plot with a gate gap towards the road (`garden_fence`, #466): each run a `PolylineShapeEntity` with the vanilla wall generator (`Prefabs/WEGenerators/Walls/WG_*.et`) as a child and its pieces (`SCR_DestructibleEntity`, origin on the ground) already built inside it. Gaps where a road crosses and at mapped gates; kept off buildings, water, railways and bridge decks; guard rails on the carriageway moved to its edge, beam towards the road. The fence or wall round each military area (`military_fence`, plan 5 C) is laid the same way. Only when a piece is laid. No mod needed |
| `*_military.layer` | Enfusion layer | Military areas (plan 5 C): `BarGate_01` across the main road just inside each `landuse=military` area with a guard post beside it, bunkers (`military=bunker`, `Bunker_01_*` / `ShelterMilitary_E_01`) and the range building `WatchtowerRange_USSR_01` behind the firing line of a `military=range` whose firing end a road marks; base-game RELATIVE_Y prefabs turned with `angles`. Only on a map with one of them. No mod needed |
| `*_bar_gates.layer` | Enfusion layer | Bar gates at mapped road barriers (#765): `BarGate_01` across the road, turned with it, on forest roads and tracks, service and unclassified roads. From Lantmäteriet Topografi 50 in Sweden (`vagpunkt`, objekttyp 2203, when `kommunikation_sverige` is supplied), then OpenStreetMap `barrier=lift_gate/swing_gate`; an OpenStreetMap node within 30 m of a national one on the same road is the same barrier. None in a junction, on a bridge deck, in a ford or where a military gate stands; base-game RELATIVE_Y prefabs turned with `angles`. Only when a gate is placed |
| `*_edge_barriers.layer` | Enfusion layer | Granite cliffs across every road that leaves the map (#893), so a vehicle cannot follow a road off the terrain: `GraniteCliff_01`-`03` (base game, `SCR_IndestructibleEnvironmentalEntity`, not RELATIVE_Y, written at the lowest ground under the piece, turned with `angles`). A run lies along the terrain's edge where the road crosses it and across the road where it stops short of the edge, about 20 m past the road on both sides. Foot and cycle paths are left open. Only on a map a road leaves; off with `"features": {"edge_barriers": false}` |
| `*_stones.layer` | Enfusion layer | Granite stones (`SCR_IndestructibleEnvironmentalEntity`, `Prefabs/Rocks/Granite/`, RELATIVE_Y, written at y 0) scattered by land class (#422): forest, fell/heath/scrub, bare rock and scree, meadow and grassland, an 8 m band along shores, and Lantmäteriet's Blockig mark in Sweden when its file is supplied. None on cropland, ley or built-up land; kept off roads, buildings, landmarks, railways and water; the trees keep off the large ones. At most 250 000 stones, block fields thinned first. Only when a stone is placed. No mod needed |
| `*_buildings.layer` | Enfusion layer | One positioned `Building_*.et` prefab instance per OSM building (rotation-aligned to longest wall) — no spline wiring needed. Shops at a base-game shop's size are that shop (#578): `ShopHouse_E_2I01t_*` for food, clothes, pharmacy, household and shoe shops whose short side faces their road (its shop front is the gable, #588), `PubVillage_E_*` for pubs and restaurants, `MountainHotel_01_*` for hotels and `NewspaperBooth_E_01_*` for kiosks, also a booth beside the road for a free-standing kiosk point; all `SCR_DestructibleBuildingEntity`, RELATIVE_Y. With *Ruins only* on (#883, off by default) each building is written as its ruin instead: the prefab the game itself leaves when that building collapses (`…/Dst/<building>_Ruin.et`, a `StaticModelEntity`), at the same origin and yaw, with an absolute `coords` Y (a ruin has no RELATIVE_Y): the ground under its origin. A model without a ruin of its own (the SFP villa, three small Swedish Objects sheds) gets another model's ruin, centred on its footprint; a concrete bunker stays |
| `Worlds/Navmeshes/GM_*.nmn.meta` | Enfusion metadata | The three navmesh files of the Game Master scenario (`GM_<Map>.nmn` soldiers, `GM_<Map>_vehicles.nmn`, `GM_<Map>_LowRes.nmn`), written ahead with their GUIDs and no `.nmn` (#496). The scenario's `SCR_AIWorld` names them, so building the navmesh saves each project to its own file. Until it is built, opening the scenario logs `(E)` lines about them; they are harmless |
| `*.conf` | Enfusion config | Mission configuration |
| `*.meta` | Enfusion metadata | Resource metadata for each asset |
| `SETUP_GUIDE.md` | Markdown | Personalized step-by-step Workbench import guide |
| `import_manifest.json` | JSON | The same values as the guide, machine-readable — see below |

## Sourcefiles (for Import)

| File | Format | Purpose |
|------|--------|---------|
| `heightmap.asc` | ESRI ASCII Grid | Enfusion heightmap import (preferred, lossless) |
| `heightmap.png` | 16-bit PNG | Enfusion heightmap import (alternative format) |
| `heightmap_preview.png` | 8-bit PNG | Visual preview of elevation |
| `surface_grass.png` | 8-bit grayscale PNG | Default grass/meadow surface (always present) |
| `surface_forest_floor.png` | 8-bit grayscale PNG | Deciduous forest floor (only if present in area) |
| `surface_pine_floor.png` | 8-bit grayscale PNG | Coniferous forest floor (only if present in area) |
| `surface_clearing.png` | 8-bit grayscale PNG | Fresh clear-cuts, felled in the last three years (Sweden, only if present in area) |
| `surface_rock.png` | 8-bit grayscale PNG | Bedrock and alpine surface: natural walls that are steep in the source elevation (they win over forest floor and other land cover, down to the shore; roads win over them), steep slopes elsewhere, OSM bare rock and scree, Lantmäteriet's Berg i dagen in Sweden when its file is supplied (as patches), and ground above the treeline (#878) |
| `surface_asphalt.png` | 8-bit grayscale PNG | Paved roads + urban areas |
| `surface_gravel.png` | 8-bit grayscale PNG | Gravel/unpaved roads |
| `surface_dirt.png` | 8-bit grayscale PNG | Farmland and dirt paths |
| `surface_sand.png` | 8-bit grayscale PNG | Shoreline transition zone (skipped on landlocked maps) |
| `surface_water_edge.png` | 8-bit grayscale PNG | Outer transition ring around water polygons |
| `surface_preview.png` | RGB PNG | Combined surface preview visualization |
| `colour_map.png` | RGB PNG | The terrain colour map, painted from the surfaces: what Import Satellite Map takes |
| `colour_overlay.png` | RGBA PNG | Only on a map with a golf course: the course's own colours (greens and tees lighter than the fairways, bunkers sand), already in `colour_map.png`; an importer that paints the colour map itself blends it in (`colour_overlay` in `import_manifest.json`) |
| `satellite_map.png` | PNG | Satellite photo, a reference picture only (never imported) |

> Surfaces with no meaningful coverage are auto-omitted from the ZIP — a desert map won't ship a `surface_pine_floor.png`, a landlocked map won't ship `surface_sand.png`, etc.

## Reference Data

| File | Format | Purpose |
|------|--------|---------|
| `roads_enfusion.geojson` | GeoJSON | Roads with Enfusion prefab mapping |
| `roads_local.geojson` | GeoJSON | Roads in Enfusion local metre coordinates |
| `roads_splines.csv` | CSV | Road spline control points for World Editor |
| `osm_roads.geojson` | GeoJSON | Raw OSM road data with full tags |
| `osm_water.geojson` | GeoJSON | Raw OSM water features |
| `osm_forests.geojson` | GeoJSON | Raw OSM forest/woodland areas |
| `osm_buildings.geojson` | GeoJSON | Raw OSM building footprints |
| `osm_land_use.geojson` | GeoJSON | Raw OSM land use polygons |
| `osm_shops.geojson` | GeoJSON | Raw OSM shop and amenity points (`shop=*`, `amenity=bar/cafe/fast_food/ice_cream/pharmacy/pub/restaurant`) with their `group` (#578): a point inside a building outline names what that shop is, a free-standing kiosk or snack bar gets a booth. Only on a map with one |
| `osm_railways.geojson` | GeoJSON | Raw OSM railway ways (only on a map with rail, #355) |
| `osm_power.geojson` | GeoJSON | Raw OSM power lines (`power=line|minor_line`, overhead only), with `supports`: per vertex, whether OSM maps a tower or pole there (only on a map with lines, #361); also substations (fence polygons or points) and transformers (points, #369) |
| `national_power.geojson` | GeoJSON | National power lines that fill OSM's gaps (#370): in Norway NVE's overhead lines (open data, NLOD), with `voltage` in volts, `national_source` and `supports` (a vertex on an NVE mast); in Sweden Lantmäteriet's Topografi 50 lines (CC0, bundled), with a class voltage from the line type and `lm_objekttypnr`. The planner drops them where OSM has a line within 30 m (50 m for Topografi 50). Only on a Norwegian or Swedish map with lines |
| `lantmateriet_trails.geojson` | GeoJSON | The paths and tractor roads from Lantmäteriet's Topografi 50 that were added to the roads (#635): the pieces of `ovrig_vag` with no OpenStreetMap way within 15 m, each a `highway=path` with `source`, `lm_type` (`traktorvag`, `gangstig`, `vandringsled`, `elljusspar`, `parkvag`) and a negative `osm_id`. Only on a Swedish map whose operator supplied `kommunikation_sverige` and where it added something |
| `features.json` | JSON | Processed feature data (water, forests, buildings with metadata) |
| `metadata.json` | JSON | Complete generation metadata + Enfusion import settings |

`metadata.json` → `roads.unlisted_bridges` (#570) lists the bridges that OpenStreetMap maps on a way
whose `highway` value the generator does not build (`steps`, `busway`, …). None of them
is built, so the road or path may stop at each bank. A pedestrian street is built as a road since #584
(`RG_Road_Asphalt_E_01_Narrow`, 6 m unless tagged, its bridges with a deck); a pedestrian square
(`highway=pedestrian` + `area=yes`, or a multipolygon) is not: it is painted as paved ground by its
`surface` tag, like a car park, and a square on a bridge is still listed under `pedestrian`. `by_value` counts them per value, and `osm_ids` lists
up to 20 way ids per value. The same list goes to the activity log as a warning and into a note in
`SETUP_GUIDE.md` Phase 6. `left_out_on_purpose` only counts the values that are not worth a warning:
`proposed`, `construction`, `abandoned`, `disused`, `razed`, `raceway`, `platform`, `corridor` and `elevator`.
`{"fetched": false}` says no road query landed, which is not the same as none.

---

## `import_manifest.json` — the import contract

`SETUP_GUIDE.md` tells a person how to import the map. `import_manifest.json`, at the root of the
package, states the same facts for a program: terrain grid per axis, cell size, height scale and
the rest of the New Terrain dialog; the heightmap path and its import switches; the surface masks
in import order with their `.emat` material and coverage; the satellite image; and one entry per
road spline naming its `RoadGeneratorEntity` prefab and whether that generator is already written
under the spline in `roads.layer` (`generator_in_layer`; it is, for every prefab with a known GUID),
with the width it builds (`built_width_m`) and, for an asphalt road narrower than its prefab's 8 m,
the `RoadWidth` written on that generator (`road_width_m`).
Each generator is written with its road built (`road_in_layer`, #353): a `RoadEntity` in the form
Workbench saves after a build, so the roads load built and `roads_built_in_layer` is true (`road_count`
of them). A generator written without one loads empty and builds only when Workbench rebuilds it.

It exists so a tool never has to parse the guide's prose or re-derive a number the generator
already knows. Notes for anyone writing such a tool:

- **Check `schema_version` and refuse a major version you do not know.** It is bumped only on a
  breaking change (a key removed or renamed, a meaning or unit changed); new optional keys do not
  bump it. The schema itself ships at
  [`webapp/schemas/import_manifest.schema.json`](../webapp/schemas/import_manifest.schema.json).
- **Paths are relative to the package root** (`Sourcefiles/heightmap.asc`), with forward slashes.
- **Every axis is separate.** Terrain is one rectangle; `{"x": …, "z": …}` pairs are never
  equal by assumption.
- **`heightmap.resample_heights` is always `false`.** The `.asc` holds absolute metres; resampling
  with the dialog defaults flattens the map to a 0–1 m strip.
- **`surfaces.default_layer` is not one of `surfaces.masks`.** It is the base surface, applied with
  *Fill surface layer*; the masks paint on top of it.
- **`prefab_fq` is `null` when the prefab's GUID is not catalogued.** A bare resource path silently
  resolves to nothing in Workbench, so fall back to a Resource Browser search rather than pasting a
  path that will fail quietly.
- **`airfield` lists the road generators that are not roads** (importer #21). The runway edge band,
  edge lines and skid marks are `RoadGeneratorEntity` splines in `airfield.layer`, outside
  `roads.splines`. A tool that builds or counts every road generator in the world finds
  `roads.spline_count` + `airfield.road_generator_count` of them; `airfield.road_generators` names
  each one's spline (`entity`) and prefab. `null` when `airfield.layer` carries none.
- **`navmesh.files` names the navmesh file of each project** (#496; missing on older packages):
  `{project, nmn, guid}` per entry, in the order of `navmesh.projects`. `nmn` is package-relative
  (`Worlds/Navmeshes/GM_<Map>_vehicles.nmn`) and `guid` is the 16-hex GUID of the `.nmn.meta` the
  package carries. The GUIDs are derived per map: read them here, never guess them. Workbench
  builds and saves all three headless with
  `-wbModule=NavmeshGeneratorMain -run -autogenerate "{<scenario .ent.meta GUID>}Worlds/GM_<Map>.ent"`.
- **`building_ruins` says whether the buildings are ruins** (#883). `{"detected": false, "enabled": false}` on an ordinary map. With *Ruins only* on: `ruins` (buildings written as a ruin), `stand_ins` (how many of those are another model's ruin), `kept` (buildings left standing: no ruin exists) and `by_prefab` (count per ruin prefab). The ruins are in `buildings.layer` already; nothing is left for a tool to do.
- **`railways` is always present.** `{"detected": false}` on a map without rail. On a map with
  rail it lists the ways and kilometres on the terrain, the bridges and tunnels left to you, the
  level crossings, the ballast mask and material, and the track bed's numbers. Step 1 of #355 lays
  the bed and its ballast only: no rails. Step 2 adds `railways.track`: the Rail Enfusion Redux
  pieces laid on the main lines (count, kilometres, level crossings and bridge spans laid, gaps,
  chain error) and `chain`, one entry per piece with its position, yaw, pitch and error. The
  sidebar's *Railway track* switch (`features.rail_track`, on by default) turns it off; then the
  map gets the bed only and no dependency. `required_addons` lists the mod with `rail_pieces`
  and `rail_objects`. #357 adds to `railways.track`: `portals` (tunnel ends, portals placed),
  `catenary` (electrified lines, masts, wire spans, longest span) and `rer_objects`, the count
  the dependency hangs on. #360 adds `sidings`: yard, siding and spur ways that leave a main
  line get Rail Enfusion Redux's 20° turnout on the main track and a siding chained along their
  OSM line, moved sideways where the pieces cannot follow it (the owner's "approximate sidings").
  It gives turnouts and sidings laid, their km, `offset_m` (median and largest distance of the
  sidings from their OSM lines), `switch_slide_m` (how far a turnout moved along the main line),
  `not_laid` (each branch left without track, by reason), `ends_at_road` (sidings that stop
  before a level crossing: plain pieces carry no road plates) and `records`, one per siding. `chain`
  entries of siding pieces carry `siding`. `railways.disused_ruins` counts the ruined base-game track pieces
  (`RailwayTrackRuin_01_20m`) laid on disused lines, with or without the track switch: they need
  no mod. #357: `level_crossings.laid` counts the road crossings that lie on a crossing piece
  (one piece can carry a road and the cycleways beside it; `plates` counts the pieces), and
  `bridges` adds `max_joint_deg` and `max_error_m`: a run of bridge spans bends at its span
  joints to follow a curve, and a curve too tight for that is a `bridge_missed` gap.
- **`powerlines` is always present** (#361). `{"detected": false}` on a map without power lines;
  `fetched: false` when the OpenStreetMap query for them failed, so "none" was never known. On a
  map with lines: `ways`, `option` (`off` when the sidebar's *Power lines (base game)* switch,
  `features.power_lines`, was off: nothing placed, no forest cut), `lines` (km of transmission,
  distribution and low voltage, and by pole family), `poles` (`placed`, `from_osm` on a mapped
  tower or pole, `filled` between them, `moved` off a road, railway, building or water (a
  pole on a national line may move as far as its source's buffer, along or across the line,
  within the span cap; the forest is then cut under its wires; a filled-in pole may move as far as
  the span cap allows, together with its filled-in neighbours, #784),
  `dropped`, `blocked_kept`, `clearance_poles` added where a wire came too close to the ground,
  `shared` where lines meet), `wires` (`spans`, `cables`, `longest_span_m`), `corridor_ha` (the
  forest cut under the lines) and `gaps` (`water`: lines broken over water too wide for one
  span; `ground_clearance`; `too_long`). No span is longer than 1.5 times the vanilla span of its
  pole family. Step 2 (#369) adds `substations` (`mapped` in OSM; `stations_110kv` and `kiosks`
  placed where a transmission or distribution line ends at one; `lines_connected`; `blocked`,
  not placed because the station would stand on a road or building), `transformers_mapped`,
  `junctions` (`distribution`, `lv`: junction poles where three or more lines meet) and
  `step_downs` (`end_pole`, `kiosk`, `substation`: low-voltage lines fed from a distribution
  line's end pole, a kiosk on a line passing by, or a substation's kiosk; `skipped`). `feeders`
  is `{"option": "off"}` unless the sidebar's *Low-voltage feeders to villages* switch
  (`features.power_feeders`, off by default) was on: then `villages` (5+ buildings, each within
  60 m of another), `served` (a wire within 150 m), `fed`, `branched` (off another village's
  feeder), `too_far` (no distribution pole or kiosk within 2 km by road), `no_road` and `km`.
  Feeders are invented: OpenStreetMap maps no line there. Step 3 (#370) adds national line data
  where OpenStreetMap has none. `sources` holds per source `{fetched, reason?, ways?, masts?, version?}`:
  `osm` always; `nve` on a Norwegian map (NVE's open grid register); `lantmateriet` on a Swedish
  map (Topografi 50, bundled in the image, with its product `version`; Kraftledning stam, region,
  and fördelning in the mountains only, so Swedish distribution lines elsewhere are OpenStreetMap's).
  `national` holds per source `ways`, `km`, `km_filled` (placed where
  OSM has no line within 30 m, 50 m for Topografi 50), `km_osm_has` (dropped: OSM maps it) and `km_duplicate` (dropped:
  the source stores it twice). OSM wins wherever both have a line. A failed source is a warning
  and a degraded-run note, and the map keeps OSM's lines alone. `detected` is true when either
  source has a line, and `ways` counts OSM's.
- **`barriers` is always present** (#389). `{"detected": false}` on a map without a mapped fence, wall, retaining wall or guard rail; otherwise the OSM ways, the lines and pieces laid, the pieces per wall family, and the stats (by kind, gaps cut by roads and gates, guard rails moved). `failed: true`: planning raised and nothing was laid. `industrial_sites` (#562): the works' sites, how many were chosen for a fence or wall, how many of those a mapped fence encloses already, how many got one, by wall family.
- `verification` holds plain post-import facts (face counts, tile counts, expected mask and spline
  counts) to compare against the imported world.

---

[← Back to the README](../README.md)
