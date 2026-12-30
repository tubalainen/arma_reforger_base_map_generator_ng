<img src="webapp/static/images/logo-512.png" width="112" alt="Arma Reforger Base Map Generator logo">

# Arma Reforger Base Map Generator

**Draw an area on a map, get an Enfusion-ready terrain package.** This tool builds realistic
terrain from real-world geodata, replacing hours of manual work in the
[Arma Reforger World Editor](https://community.bistudio.com/wiki/Arma_Reforger:World_Editor) —
sourcing elevation, painting surface masks, and placing roads one by one.

Out comes a heightmap, nine surface masks, road/water/forest splines, satellite imagery, and a
structured Enfusion project with a `SETUP_GUIDE.md` written for your specific map.

<img width="1920" height="1152" alt="The generator's map view" src="https://github.com/user-attachments/assets/31b9a3de-3581-47aa-b060-ee56fbcf73f6" />

> Checked against **Arma Reforger 1.9.0.37**: every prefab and material the generated project
> references is verified against that build's resource database. The project layout, heightmap
> `.asc`, surface masks and `.layer`/`.ent`/`.gproj` format are unchanged since 1.7, so a map
> generated before 1.9 still loads.

## Quick start

Needs [Docker and Docker Compose](docs/setup.md#docker-installation). Nothing else — worldwide
30 m elevation streams from AWS Open Data with no API key.

```bash
git clone https://github.com/tubalainen/arma_reforger_base_map_generator_ng.git
cd arma_reforger_base_map_generator_ng
cp .env.example .env        # optional — only needed for high-res national data
docker compose up -d
```

Open **[http://localhost:8080](http://localhost:8080)**, draw a **square** or a **rectangle**,
name your map, hit Generate, and download the ZIP when the pipeline finishes.

The terrain grid is derived from the shape you drew — cell size is fixed at 2 m and each axis snaps
independently to a whole number of 128-face tiles, up to 16384 faces (32.768 km) **per axis**.
There is nothing to pick.

The terrain is measured in your country's own map projection, so it comes out a little larger than
the box you drew (typically 50-100 m per side) and always contains it. That surplus is margin, not
stretch: one metre on the ground is one metre in game on both axes.

Square is the default and what most maps want. Reach for the rectangle when the region itself is
oblong: Enfusion supports non-square terrain (the New Terrain dialog takes a grid size per axis,
with no ratio restriction), and squaring off a 20.5 x 12.5 km region pulls in 63% more terrain —
elevation, imagery and OSM features fetched and processed for ground the map never uses.

Full walkthrough, upgrades and image tags: **[docs/setup.md](docs/setup.md)**.

## What you get

- **Elevation** — national LiDAR at 0.4–2 m for six countries, Copernicus DEM 30 m worldwide,
  with an automatic fallback chain and no API key required for the global path.
- **Heightmap** — 16-bit `.asc` and PNG, with level ground under the roads, water levelling and bathymetry.
- **Nine surface masks** — grass, deciduous and coniferous forest floor, rock, asphalt, gravel,
  dirt, sand and water edge. Masks with no meaningful coverage are omitted from the ZIP.
- **Roads** — full OSM classification mapped to `RG_Road_*` generators, emitted as spline
  entities with country-specific surface inference where OSM is silent.
- **Water and forests** — closed splines, one per lake and one per forest polygon. Each
  coniferous, deciduous or mixed forest carries the Forest Generator for its type **and its
  trees**: they are planted by the generator, clear of the map's roads, buildings and water,
  and written into the ZIP, so no forest generator has to be built in Workbench. In Sweden the
  clear-cuts (brown ground on the fresh ones) and the young forest are where they really are, and pine, spruce, mixed and birch
  forest are told apart inside one outline. Every lake carries its Lake Generator
  (`LG_Lake_01`) and every stream and river its river water; a lake's water lies half a
  metre under its shore and meets the stream's with no gap.
- **Buildings** — one positioned prefab per OSM footprint, chosen by footprint size and
  rotation-aligned to the longest wall. Where a building's foundation is shallower than the
  slope under it, the heightmap is levelled under it so no wall hangs in the air.
- **Swedish buildings from the national register** — in Sweden the footprints and each
  building's registered purpose (house, flats, school, shop, outbuilding …) come from
  Lantmäteriet **Byggnad Nedladdning, vektor** (CC BY 4.0), which picks the prefab. The product
  must be ordered for your API user on Geotorget; without it the map uses OpenStreetMap buildings
  and the results panel says so.
- **Scandinavian buildings** — maps of Sweden, Norway and Denmark use two Workshop addons by
  default: **Swedish Objects** (`4011137F1A614505`: houses, flats, terraces, garages,
  sheds, boathouses, churches, schools, farm and industrial buildings, and beside them petrol
  stations, water towers, bus shelters, playgrounds, recycling stations, post boxes, telephone
  boxes, notice boards and flagpoles) first, then **SFP Objects**
  (`5D54C511D0AF8D9B`: cottages and villas, and Sweden's road signs) where the first has nothing
  of the size, then the base game. The project depends on each addon something was placed from and
  **does not open without it**; the setup guide says so first. Each has its own switch: untick
  *Swedish Objects* (or send `"scandi_objects": "none"`) or *Regional buildings*
  (`"object_pack": "none"`). `"object_pack": "none"` on its own still means base-game buildings only.
- **Ruins only** (off by default) — for a war-zone map. Every building is written as its
  ruin: the prefab the game itself leaves when that building collapses, on the same spot and
  turned the same way, so nothing has to be torn down by hand. Works with the base game's
  buildings and with Swedish Objects, which has ruins of its own; a model without a ruin (the
  SFP villa, a carport) gets the ruin of the nearest model of its kind, and concrete bunkers
  stay. Tick *Ruins only* or send `"features": {"ruins_only": true}`.
- **Satellite imagery** — Sentinel-2 worldwide, Lantmäteriet orthophotos at 0.16 m/px in Sweden.
- **National power lines** — where OpenStreetMap maps no line, Norway's come from NVE (NLOD 2.0,
  fetched live) and Sweden's from Lantmäteriet Topografi 50, version 2026.05 (CC0), bundled in
  the image: no key or order needed. Provenance in
  [webapp/data/README.md](webapp/data/README.md).
- **Stones** — granite stones scattered over forest, fell, heath, bare rock, meadow and the
  shore, none on cropland or ley (base game, `stones.layer`). In Sweden, Lantmäteriet's Blockig
  mark adds dense block fields when you put its free file in a folder on the server:
  [setup](docs/setup.md#optional-swedish-block-fields-of-stones-lantmäteriet-blockig-mark).
- **Multi-user ready** — per-session job isolation, rate limiting, and a live activity log.

## Supported countries

Designed around the Nordics and Baltics, which have country-specific high-resolution APIs. It
works worldwide through the global fallbacks.

| Country | Primary source | Resolution | Auth |
|---|---|---|---|
| Norway | Kartverket WCS (NHM-DTM) | 1 m | None |
| Estonia | Maa-amet WCS | 1 m | None |
| Poland | GUGiK Geoportal WCS | 1 m | None |
| Sweden | Lantmäteriet STAC Höjd | 1 m | Free account |
| Finland | NLS WCS (korkeusmalli_2m) | 2 m | Free API key |
| Denmark | Datafordeleren WCS (DHM) | 0.4 m | Free API key |
| **Everywhere else** | AWS COP30 (Copernicus Open Data) | 30 m | **None** |

Every country falls back to AWS COP30, then OpenTopography, SRTM and ALOS. Registration links,
environment variables and the Sweden-specific extras are in
**[docs/data-sources.md](docs/data-sources.md)**.

## Importing into Enfusion World Editor

The ZIP is a pre-configured Enfusion project. The high-level workflow:

1. Copy the addon folder into your Workbench addons directory (for a Scandinavian map, get the
   **Swedish Objects** and **SFP Objects** addons from the Workshop first; the setup
   guide names those the map uses)
2. Open the `.gproj` — the terrain entity and world layers are already configured
3. Import `heightmap.asc` via Terrain Tools → Import Heightmap
4. Batch-import the `surface_*.png` masks via Terrain Tools → Import Surface Mask
5. Import `colour_map.png` via Terrain Tools → Import Satellite Map (not `satellite_map.png`:
   the game tints grass and wheat with that map, and a photo turns them white)
6. Build the lake water: each lake spline already carries its Lake Generator, which draws its
   water once built (move one point a little and back). Every road spline already carries its
   road generator with the road built under it, so the roads are there when the map opens (see
   the guide, Phase 6). The forests are already planted and stand on the ground once the
   heightmap is imported and the world saved and reopened (see the guide, Phase 7)

The **`SETUP_GUIDE.md` inside the ZIP** has exact steps with pre-computed values for your
terrain. For everything the ZIP contains, see **[docs/output-files.md](docs/output-files.md)**.

The generator follows *The Atlas 2: Arma Reforger Terrain Creation Guide* by Jakerod, the
community-standard manual workflow, for entity names, prefab paths and surface paint ordering.

## Architecture

The whole system on one page — how a drawn area becomes an Enfusion project ZIP.

[![Architecture overview](docs/architecture-preview.png)](https://htmlpreview.github.io/?https://github.com/tubalainen/arma_reforger_base_map_generator_ng/blob/main/docs/architecture.html)

**[Open the interactive diagram →](https://htmlpreview.github.io/?https://github.com/tubalainen/arma_reforger_base_map_generator_ng/blob/main/docs/architecture.html)**
(or download [`docs/architecture.html`](docs/architecture.html) — one self-contained file, no
server or build step).

Hit **Play story** to walk the three guided chapters, or **Live** to animate data flowing along
every arrow. Click any box for its upstream/downstream neighbours and a shareable deep link;
**PATH** traces a route between two components, **LENS** compares component kinds, and **Export**
gives you PNG, SVG, an animated WebM or a share card. Generated from
[`docs/architecture.archify.json`](docs/architecture.archify.json) with
[Archify](https://github.com/tt-a1i/archify) — edit that and re-render rather than touching the HTML.

## Documentation

| Guide | What's in it |
|---|---|
| [Installation & setup](docs/setup.md) | Docker on Linux and WSL2, `.env`, first map, upgrading, image tags |
| [Data sources & API keys](docs/data-sources.md) | Per-country sources, free registrations, fallback chains, Sweden extras |
| [Output files](docs/output-files.md) | Every file in the ZIP: project files, masks, GeoJSON, metadata |
| [Production deployment](docs/deployment.md) | Security settings, nginx + Cloudflare, LAN access |
| [Self-hosted OSM data](docs/local-overpass.md) | Optional local Overpass sidecar — one country self-updating, or several merged and rebuilt monthly |

## Tech stack

- **Backend** — Python 3.14, FastAPI, Uvicorn
- **GIS** — GDAL, rasterio, shapely, pyproj, numpy, scipy, Pillow
- **Frontend** — Leaflet.js, Leaflet.Draw, Bootstrap 5
- **Container** — Docker, multi-stage build, non-root user
- **CI/CD** — GitHub Actions → GHCR.io, published on every push to `main`
- **Security** — sessions, rate limiting, CORS, security headers, SRI, input validation

Feature data comes from a pool of OpenStreetMap Overpass mirrors with health probing and
failover — one merged query per generation, cached on disk. Geocoding is Nominatim.
