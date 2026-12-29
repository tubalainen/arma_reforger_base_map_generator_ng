# Data Sources & API Keys

Which elevation, imagery and vector sources are used per country, and which of
them need a (free) registration.

# Supported Countries

This application has been designed with the Nordics + Baltics in mind. There are country specific API´s for this countries to get a higher detail resolution. The application should work world wide with the fallback global API´s.

The application uses a **smart fallback system**: it tries the country-specific high-resolution API first, then falls back to OpenTopography's global Copernicus DEM (30m) if the country API is unavailable or requires an unconfigured API key.

| Country | Primary Source | Resolution | Auth Required | Fallback |
|---------|---------------|-----------|---------------|----------|
| Norway | Kartverket WCS (NHM-DTM) | 1 m | No | AWS COP30 (30m) |
| Estonia | Maa-amet WCS | 1 m | No | AWS COP30 (30m) |
| Finland | NLS WCS (korkeusmalli_2m) | 2 m | Free API key | AWS COP30 (30m) |
| Denmark | Datafordeleren WCS (DHM) | 0.4 m | Free API key | AWS COP30 (30m) |
| Sweden | Lantmäteriet STAC Höjd | 1 m | Free (basic auth) | AWS COP30 (30m) |
| Poland | GUGiK Geoportal WCS | 1 m | No | AWS COP30 (30m) |
| Latvia | (no national WCS yet) | — | — | AWS COP30 (30m) |
| Lithuania | (no national WCS yet) | — | — | AWS COP30 (30m) |
| **All other areas** | AWS COP30 (Copernicus DEM Open Data) | 30 m | **None — direct S3 read** | OpenTopography → SRTM → ALOS |

> **No API key needed for worldwide elevation.** As of v1.0.3, COP30 30 m is read directly from the AWS Open Data bucket (`copernicus-dem-30m`) — no `OPENTOPOGRAPHY_API_KEY` registration required. The OpenTopography path is kept as a same-data backup if AWS is unavailable.

> **Note:** Some country APIs have per-request area limits (e.g. Finland NLS limits elevation queries to 10 × 10 km). The application automatically splits large areas into tiles and merges the results — no user action required.

> **Sweden enhanced data:** With Lantmäteriet credentials, Swedish maps use the STAC Bild API to fetch near-current aerial orthophotos (2007–2025, 0.16 m/px) instead of Sentinel-2's 2021 imagery. Tiles are Cloud-Optimised GeoTIFFs streamed via HTTP range requests, so only the pixels needed for your area are downloaded. If STAC Bild is unavailable, the application falls back to the legacy WMS 2005 colour layer, then Sentinel-2. Map features (roads, water, buildings) always come from OpenStreetMap. If Lantmäteriet credentials are not configured, the application falls back to Sentinel-2 for imagery and OpenTopography for elevation.

# API Keys

## Worldwide elevation needs no API key

Global 30 m elevation (Copernicus DEM) is read directly from the AWS Open
Data bucket `copernicus-dem-30m` — anonymous reads, no rate limit, no
registration. This is the default for every country except the six with
high-resolution national APIs below.

That bucket has no tile for 25 one-degree cells of land over Armenia and
Azerbaijan. A map there reads the same 30 m model from OpenTopography's open
bucket (`opentopography.s3.sdsc.edu`), also without a key, and only the part
of each tile that the map needs. The elevation source in the generated files
then names OpenTopography.

## Optional backup: OpenTopography

Used only if AWS Open Data is unavailable. Same Copernicus DEM 30m data
served from a different host. Also exposes SRTM 30 m (<60°N) and
ALOS World 3D 30 m as additional fallbacks.

**Registration:** [portal.opentopography.org](https://portal.opentopography.org/) (free)
**Env Variable:** `OPENTOPOGRAPHY_API_KEY`

## Optional: Country-Specific High-Resolution Sources

Norway, Estonia, and Poland require **no API keys** — full 1 m elevation
data is freely available through open data policies.

For other countries, register for free API keys to access high-resolution
elevation data:

| Country | Registration URL | Env Variable |
|---------|-----------------|-------------|
| Finland | [maanmittauslaitos.fi](https://www.maanmittauslaitos.fi/en/rajapinnat/api-avaimen-ohje) | `NLS_FINLAND_API_KEY` |
| Denmark | [portal.datafordeler.dk](https://portal.datafordeler.dk/): user → IT-system → API-Keys → Opret | `DATAFORDELER_API_KEY` |
| Sweden | [apimanager.lantmateriet.se](https://apimanager.lantmateriet.se/) | `LANTMATERIET_USERNAME` + `LANTMATERIET_PASSWORD` |

> **Sweden bonus**: Lantmäteriet credentials also unlock orthophotos
> (STAC Bild, 0.16 m/px, 2007–2025) and OGC API Features for vector
> water and landcover (Hydrografi, Marktäcke).

### Clear-cuts and young forest in Sweden

Two keyless services, both CC0, say where Sweden's forest is felled or young:

| Source | What is read |
|--------|--------------|
| Skogsstyrelsen, *Utförda avverkningar* (REST) | Regeneration fellings with their date |
| Naturvårdsverket, *Nationella Marktäckedata* (WMS, 10 m) | "Temporarily not forest", NMD2023, and NMD2018 where NMD2023 has no data (much of the northern mountains) |

Ground felled in the last 7 years is clear-felled; ground felled in the last 20 years, or
temporarily not forest, is young. Open patches under 0.5 ha stay grown forest, and no young
stand is planted within 50 m of a building. The limits are in `webapp/config/forest_stands.py`.
If either service fails, the map keeps the made-up stands every other country has, and the
results panel says so.

### Pine, spruce, mixed and birch forest in Sweden

Marktäcke draws the forests' outlines but has one class for all conifer and mixed forest. The
same NMD raster says what stands at each spot inside them. Each 10 m cell takes the commonest
class of the 50 m around it; where NMD2023 has no forest class (felled ground, much of the
northern mountains) NMD2018's is used.

| NMD class | Planted as |
|-----------|------------|
| Pine (111, 121) | The spruce-pine mix, shifted to about 88 % pine |
| Spruce (112, 122) | The same mix, about 89 % spruce |
| Conifer mix (113, 123) | The same mix, about half of each |
| Conifer and broadleaf (114, 124) | Birch and spruce |
| Broadleaf, oak and beech (115-117, 125-127) | Birch (the game has no oak or beech) |

The forest floor, stumps and bushes follow the same raster. The table is in
`webapp/config/forest_types.py`. If the service fails, every forest is planted as Marktäcke
outlines it, and the results panel says so.

### Power lines from national registers

OpenStreetMap's power lines come first. Where OpenStreetMap has no line, a national register
fills the gap:

| Country | Source | Licence | Setup |
|---------|--------|---------|-------|
| Norway | NVE Nettanlegg (overhead lines with voltage, and masts) | NLOD 2.0 | None |
| Sweden | Lantmäteriet Topografi 50 Nedladdning, vektor (layer `ledningslinje`: stam, region, and fördelning in the mountains only) | CC0 | None: bundled in the image (`webapp/data/topografi50_power_lines.json.gz`) |

The Swedish file is built from the Geotorget download by `webapp/scripts/build_topografi50_power.py`.
Its provenance (product version, download date) is in `webapp/data/README.md` and inside the
file. Outside the mountains Topografi 50 has no distribution lines, so those still come from
OpenStreetMap alone (and the opt-in village feeders).

### Stones and Lantmäteriet's Blockig mark (optional file)

Stones are scattered from the land cover the map already has (#422). In Sweden one more
source can be added by hand:

| Country | Source | Licence | Setup |
|---------|--------|---------|-------|
| Sweden | Lantmäteriet Topografi 50 Nedladdning, vektor, theme Mark (`mark_sverige.zip`): the areas of `markframkomlighet` with objekttyp 1573 *Blockig mark* (EPSG:3006) | CC0 | You download it and put it in the user geodata folder: [setup](setup.md#optional-swedish-block-fields-of-stones-lantmäteriet-blockig-mark) |

Its coverage is partial by nature: there are block fields only where Lantmäteriet mapped
bouldery ground, so many maps get none from it. Without the file, nothing changes but the dense
block fields.

---

[← Back to the README](../README.md)
