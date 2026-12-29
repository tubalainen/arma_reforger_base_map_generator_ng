# Installation & Setup

Docker prerequisites, configuration, and how to upgrade an existing deployment.

# Prerequisites

## Docker Installation

This application requires Docker and Docker Compose to run. Follow the instructions below for your operating system.

### Linux

For most Linux distributions, you can install Docker using the official convenience script:

```bash
# Download and run the Docker installation script
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Add your user to the docker group (to run Docker without sudo)
sudo usermod -aG docker $USER

# Activate the changes to groups
newgrp docker

# Verify installation
docker --version
docker compose version
```

**Note:** You may need to log out and log back in for the group changes to take effect.

For detailed instructions and alternative installation methods, see the [official Docker documentation](https://docs.docker.com/engine/install/).

### Windows with WSL2

Docker Desktop for Windows with WSL2 backend provides the best performance and compatibility.

**Prerequisites:**
- Windows 10 version 2004 or higher (Build 19041 or higher), or Windows 11
- WSL2 installed and configured

**Steps:**

1. **Install WSL2** (if not already installed):
   ```powershell
   # Run in PowerShell as Administrator
   wsl --install
   ```
   Restart your computer when prompted.

2. **Download and Install Docker Desktop:**
   - Download Docker Desktop from [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop)
   - Run the installer and follow the installation wizard
   - Ensure "Use WSL2 instead of Hyper-V" is selected during installation

3. **Configure Docker Desktop:**
   - Start Docker Desktop
   - Go to Settings → General
   - Ensure "Use the WSL2 based engine" is checked
   - Go to Settings → Resources → WSL Integration
   - Enable integration with your WSL2 distro (e.g., Ubuntu)
   - Click "Apply & Restart"

4. **Verify Installation in WSL2:**
   ```bash
   # Open your WSL2 terminal (e.g., Ubuntu)
   docker --version
   docker compose version
   ```

For more information, see the [Docker Desktop WSL2 backend documentation](https://docs.docker.com/desktop/wsl/).

# Quick Start Guide

## 1. Clone & Configure

```bash
git clone https://github.com/tubalainen/arma_reforger_base_map_generator_ng.git
cd arma_reforger_base_map_generator_ng

# Copy the example environment file
cp .env.example .env
```

The `.env` file is **optional for basic global use** — worldwide 30 m elevation
streams from AWS Open Data with no key required. Add credentials only for the
country APIs you want to use at higher resolution, or to set your timezone:

```bash
# Optional: backup elevation source if AWS Open Data is unavailable
OPENTOPOGRAPHY_API_KEY=your_key_here

# Optional: country-specific high-res elevation (see API Keys section)
LANTMATERIET_USERNAME=
LANTMATERIET_PASSWORD=
DATAFORDELER_API_KEY=
NLS_FINLAND_API_KEY=

# Optional: container timezone so server logs match the browser UI
# (defaults to UTC). Examples: Europe/Stockholm, America/New_York
TZ=Europe/Stockholm
```

## 2. Run

The application is published as a Docker image on GitHub Container Registry. Simply run:

```bash
docker compose up -d
```

Docker will automatically pull the latest image from `ghcr.io/tubalainen/arma_reforger_base_map_generator_ng:latest` and start the container. Then open **[http://localhost:8080](http://localhost:8080)** in your browser.

> **Building locally:** If you prefer to build from source instead of pulling the pre-built image, edit `docker-compose.yml`: comment out the `image:` line and uncomment the `build:` section, then run `docker compose up --build -d`.

## 3. Generate Your First Map

1. **Select an area** on the interactive map using the tools in the top-left: the **1:1 square**
   tool, or the **rectangle** tool below it for a free aspect ratio. Enfusion supports square and
   rectangular terrain — the New Terrain dialog takes a grid size per axis, with no ratio
   restriction. Square is the default; the rectangle is worth reaching for when the region is
   oblong, since squaring it off means fetching and processing terrain the map never uses.
2. **Set options** in the sidebar:
   - **Map Name** — letters, numbers, underscores (used as the Enfusion project folder name)
   - **Features** — toggle roads, water, forests, buildings and surface masks, plus road
     flattening and water levelling
   - **Ruins only** (off by default) — for a war-zone map: every building is written as the
     ruin the game itself leaves when that building collapses, on the same spot. Needs
     Buildings on
   - The terrain grid is **derived from the shape you drew** — cell size is fixed at 2 m
     (the Arma Reforger standard) and each axis snaps independently to a whole number of
     128-face tiles, up to 16384 faces (32.768 km) **per axis**. There is nothing to pick.
   - The terrain is measured in your country's own map projection, so it comes out slightly
     larger than the box you drew (typically 50-100 m per side) and always contains it. That
     surplus is margin, not stretch — one metre on the ground is one metre in game.
3. **Click Generate** and watch the 13-step pipeline progress in real-time
4. **Download the ZIP** when complete

## 4. Import into Enfusion Workbench

The ZIP contains a ready-to-use Enfusion project structure with pre-configured `.gproj`, world files, layers, and a comprehensive **SETUP_GUIDE.md** with step-by-step Workbench import instructions tailored to your generated map.

See [Output Files](output-files.md) for the full file listing.

## Optional: Swedish block fields of stones (Lantmäteriet Blockig mark)

Every map gets scattered stones from its land cover: forest, fell, heath, bare
rock, meadow and the shore, and none on cropland or ley. In Sweden one file
adds more: Lantmäteriet's **Blockig mark** (bouldery ground), the dense block
fields of Topografi 50. The file is free (CC0) but too large to ship in the
image, so you download it once and put it in a folder the app reads. Without it
nothing breaks: the stones follow the land cover alone, and the Activity Log
says so in one line.

1. **Order the file.** Open
   [Topografi 50 Nedladdning, vektor](https://geotorget.lantmateriet.se/geodataprodukter/topografi-50-nedladdning-vektor)
   on Geotorget and place a free order for **Sverige** in **GeoPackage**
   format. You need a free Geotorget account. When the order is ready, download
   **`mark_sverige.zip`** (about 2.5 GB). It is the theme *Mark*; the other
   themes are not used.
2. **Put it in the folder.** By default the folder is `user-geodata` next to
   `docker-compose.yml`:

   ```bash
   mkdir -p user-geodata
   mv ~/Downloads/mark_sverige.zip user-geodata/
   chmod a+r user-geodata/mark_sverige.zip   # the app runs as a non-root user
   ```

   To keep the file somewhere else, set `USER_GEODATA_HOST_DIR` in `.env` to
   that folder. You may also unpack the zip and put `mark_sverige.gpkg` there
   instead; the app uses the GeoPackage first if both are present. Keep the
   file names as Lantmäteriet gives them.
3. **Restart the container** so it mounts the folder:

   ```bash
   docker compose up -d
   ```

   The folder is mounted read-only at `/app/user_geodata`
   (`docker-compose.yml`). This needs the `docker-compose.yml` of v1.38.0 or
   later; see [Upgrading](#upgrading-an-existing-deployment).
4. **Generate a Swedish map and check.** The first Swedish map after adding
   the file unpacks it once and builds a small cache (about 20 MB, under
   `.user_geodata_cache` in the output volume). This takes about half a
   minute for the zip, a few seconds for the GeoPackage, and needs about
   6 GB of free space in the output volume while it unpacks. Later maps read
   the cache in a fraction of a second. A new file (another size or date)
   rebuilds the cache by itself. The Activity Log then shows:

   ```
   Block fields (Lantmäteriet Blockig mark): 31 polygon(s) on this map from mark_sverige.zip (cache built from it now)
   ```

   `0 polygon(s)` is correct where the map has no block fields. In the
   downloaded project, `metadata.json` has the same under
   `stones.blockig_mark` (`"status": "ok"`), and `stones.by_class.blockig`
   counts the stones placed in them. `SETUP_GUIDE.md` names them too.

If the log says the file was **not found**, **not the expected file**, or
**could not be read**, see [Troubleshooting](../TROUBLESHOOTING.md#issue-swedish-block-fields-blockig-mark-not-used).
Outside Sweden the file is never opened.

Without Docker, set `USER_GEODATA_DIR` to the folder itself.

**Paths and tractor roads (optional, same folder).** OpenStreetMap is the
source of trails on every map. With Topografi 50's
`kommunikation_sverige.zip` (or `.gpkg`, theme *Kommunikation*, about 520 MB,
1.4 GB unpacked) in the folder, the footpaths, hiking trails, lit tracks,
park paths and tractor roads of its table `ovrig_vag` are added where
OpenStreetMap has no way within 15 m. Each becomes a dirt trail like an
OpenStreetMap path: no ditch, and a ford where it meets a stream. Cycleways
and winter trails are left out. Topografi 50 is drawn for 1:50,000, so
expect tractor roads more than footpaths: on a 6 x 6 km test map it added
6.8 km of tractor road and under 1 km of path. The first Swedish map builds
a cache of about 130 MB from it (about 20 s for the GeoPackage, longer for
the zip). The Activity Log shows
`Paths and tractor roads (Lantmäteriet Topografi 50): 7.7 km in 20 piece(s) that OSM does not have`,
`metadata.json` records it under `roads.lantmateriet_trails`, and the lines
added are in `Reference/lantmateriet_trails.geojson`. Without the file the
map has OpenStreetMap's trails alone.

**Springs (optional, same folder).** Lantmäteriet's named springs (*Källa* in
`naturvardspunkt`) become `Spring_01` in the forest, together with OSM
`natural=spring`. The app reads Topografi 10 first: put its *Naturvård*
GeoPackages or zips (any name starting `naturvard`) in a subfolder
`user-geodata/topografi10/`. Without them it reads Topografi 50's
`naturvard_sverige.zip` (or `.gpkg`) from the folder itself. Topografi 50
maps no single boulders (nor, by its product description, does Topografi 10), so the rock groups come from OSM `natural=stone`, named stones
of the place-name source (Topografi 50's "-stenen", Kartverket's "Stein",
NLS "Kivi", OSM localities named so; never a rune stone, standing stone or
other cultural-heritage monument; with rock groups off they stay map names),
and by rule, as Arland places its
boulders: thickest on and within 24 m of exposed rock (OSM bare rock and
scree, Topografi 50's *Berg i dagen* and Blockig mark from
`mark_sverige.zip`, or steep ground where none is mapped), thin beyond.
`metadata.json` records what was used under
`landmarks.lantmateriet_springs` and `stones.rock_groups`.
`"features": {"rock_groups": false}` turns the rock groups, springs and
*Berg i dagen* off.

**Masts (optional, same folder).** OpenStreetMap lacks many Swedish masts.
With Topografi 50's `byggnadsverk_sverige.zip` (or `.gpkg`, theme
*Byggnadsverk*, about 340 MB unpacked) in the folder, its masts (*Mast* in
`byggnadsanlaggningspunkt`) join the OpenStreetMap masts and communication
towers; one within 30 m of an OpenStreetMap mast is that mast and is not
placed twice. Topografi 50 gives almost no mast a height; one without is the
small transmitter tower (23 m). The Activity Log shows
`Masts (Lantmäteriet Topografi 50): 3 on this map`, and `metadata.json`
records it under `landmarks.lantmateriet_masts`. Without the file the map is
built from OpenStreetMap's masts alone.

**Road barriers (optional, same folder).** The `kommunikation_sverige.zip`
(or `.gpkg`) the trails are read from also holds the locked gates and bars on
Swedish roads (*Väghinder* in `vagpunkt`). Each on a forest road, track,
service or unclassified road becomes a bar gate across it, and so does an
OpenStreetMap `barrier=lift_gate` or `swing_gate` that Topografi 50 lacks. The
Activity Log shows `Road barriers (Lantmäteriet Topografi 50): 9 on this map`
and what was placed; `metadata.json` records it under `bar_gates`. Without the
file, and outside Sweden, OpenStreetMap's barriers are used alone.

# Upgrading an existing deployment

Pulling a new image is not always enough: `docker-compose.yml` and `.env` live in
your working copy, so changes to them have to be picked up by hand.

```bash
git pull
docker compose pull
docker compose up -d
```

If you keep a customised `docker-compose.yml`, compare it against this
repository's version after upgrading. Changes that need merging:

| Version | Change to `docker-compose.yml` |
|---|---|
| v1.10.0 | Adds `overpass-local` and `overpass-local-init` services (profile `local-osm`), the `overpass_db` and `overpass_meta` volumes, and an `overpass_meta:/overpass_meta:ro` mount on the existing `arma-map-generator` service. All are inert unless you enable the profile — but without the mount on `arma-map-generator`, the UI cannot detect a country change. |
| v1.10.1 | `restart: on-failure:3` on `overpass-local` (was `unless-stopped`). Recommended, not required: a failed import leaves no database and the sidecar re-downloads the whole extract on each restart, so the old policy could loop. The PBF→bzip2 conversion this release adds needs **no** compose change — it ships in the app image. |
| v1.38.0 | Stones (#422): a read-only mount `${USER_GEODATA_HOST_DIR:-./user-geodata}:/app/user_geodata:ro` and `USER_GEODATA_DIR=/app/user_geodata` under `environment` on `arma-map-generator`. Only needed for the optional Swedish block fields; without them every map still gets its stones. |

Also re-check `.env.example` after upgrading; new optional settings are added
there with comments explaining them.

# Docker Image

The application is published to GitHub Container Registry and automatically built on every push to `main`.

```bash
# Pull the latest image
docker pull ghcr.io/tubalainen/arma_reforger_base_map_generator_ng:latest

# Or use a specific version tag
docker pull ghcr.io/tubalainen/arma_reforger_base_map_generator_ng:v1.7.0
```

The `docker-compose.yml` is pre-configured to use the GHCR.io image. See the [Quick Start Guide](#quick-start-guide) for setup instructions.

---

[← Back to the README](../README.md)
