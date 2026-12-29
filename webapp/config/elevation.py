"""Elevation API configurations and API keys."""

import os
from dataclasses import dataclass, field


@dataclass
class CountryElevationConfig:
    """Configuration for a country's elevation data WCS/WMS API."""
    name: str
    api_type: str          # "wcs", "stac", "overpass_fallback"
    endpoint: str
    version: str = ""      # WCS version: "1.0.0", "1.1.1", "2.0.1"
    coverage_id: str = ""
    native_crs: str = ""
    resolution_m: float = 1.0
    auth_type: str = "none"  # "none", "token", "api_key", "basic"
    auth_env_var: str = ""
    # Query-parameter name the credential is sent as. Empty means the auth_type
    # default ("token" for token, "api-key" for api_key).
    auth_param: str = ""
    supports_scalesize: bool = True  # Whether WCS 2.0.1 server supports SCALESIZE parameter
    max_request_size: int = 8192  # Maximum raster width/height the API can handle
    max_area_m: int = 0  # Maximum SUBSET area per axis in metres (0 = no limit). Requests exceeding this are chunked.
    format: str = "image/tiff"  # WCS FORMAT parameter (e.g., "image/tiff", "GeoTIFF", "GTiff")
    # (min_x, min_y, max_x, max_y) in native_crs that the service has data for.
    # A request past it is cut to it (#741, services/elevation_coverage.py).
    # Every value below is the envelope DescribeCoverage gave on 2026-12-23,
    # not the country's outline. None = never cut.
    coverage_extent: tuple[float, float, float, float] | None = None
    # What the service writes, untagged, where it has no height (#775, #776).
    # 0.0 is also its sea, so those cells are only read as "no height" on a
    # neighbour's land. None = nothing seen: Norway had real heights across
    # three borders (2026-12-23), and Sweden tags its nodata.
    nil_value: float | None = None
    # The service also writes ``nil_value`` in slits inside the country (#798),
    # so it is looked for on every map and not only near a border.
    nil_inland: bool = False
    # A map too large for one request gets a raster as fine as the terrain grid
    # (#836). False: the whole raster stays within max_request_size, for a
    # service that does not deliver the larger tiles reliably.
    fine_large_maps: bool = True
    extra_params: dict = field(default_factory=dict)


ELEVATION_CONFIGS: dict[str, CountryElevationConfig] = {
    "NO": CountryElevationConfig(
        name="Norway",
        api_type="wcs",
        endpoint="https://wcs.geonorge.no/skwms1/wcs.hoyde-dtm-nhm-25833",
        version="1.0.0",
        coverage_id="NHM_DTM_25833",
        native_crs="EPSG:25833",
        resolution_m=1.0,
        auth_type="none",
        max_request_size=3840,  # DescribeCoverage dimensionLimit: 3840 columns x 2160 rows
        max_area_m=2000,  # Conservative: dimensionLimit 2160 rows at 1m = ~2.2 km per axis
        format="GeoTIFF",  # Norwegian API requires "GeoTIFF" instead of "image/tiff"
        # The reply calls the coverage nhm_dtm_topo_25833, its new name.
        coverage_extent=(-100275.0, 6399725.0, 1150255.0, 8000275.0),
    ),
    "EE": CountryElevationConfig(
        name="Estonia",
        api_type="wcs",
        endpoint="https://teenus.maaamet.ee/ows/wcs-dtm",
        version="2.0.1",
        coverage_id="dtm-1",
        native_crs="EPSG:3301",
        resolution_m=1.0,
        auth_type="none",
        max_request_size=4096,  # Estonian API has lower size limits than others
        max_area_m=4000,  # Conservative limit; server MAXSIZE likely 4096px at 1m = ~4 km
        # The envelope lists northing first ("y x"); easting first here.
        coverage_extent=(365000.0, 6375000.0, 740000.0, 6635000.0),
        nil_value=0.0,
    ),
    "FI": CountryElevationConfig(
        name="Finland",
        api_type="wcs",
        endpoint="https://avoin-karttakuva.maanmittauslaitos.fi/ortokuvat-ja-korkeusmallit/wcs/v2",
        version="2.0.1",
        coverage_id="korkeusmalli_2m",
        native_crs="EPSG:3067",
        resolution_m=2.0,
        auth_type="api_key",
        auth_env_var="NLS_FINLAND_API_KEY",
        supports_scalesize=True,  # Verified: NLS docs confirm SCALESIZE, SCALEFACTOR, SCALEAXIS all supported
        max_request_size=5000,  # NLS docs: elevation model max 5000 px width/height
        max_area_m=10000,  # NLS docs: elevation model max 10000 x 10000 m per request
        coverage_extent=(44000.0, 6594000.0, 740000.0, 7782000.0),
        nil_value=-9999.0,  # DescribeCoverage nilValue
    ),
    "DK": CountryElevationConfig(
        name="Denmark",
        api_type="wcs",
        # Datafordeleren's DHM WCS. Dataforsyningen's dhm_wcs_DAF closed in the
        # 2026-11-30 platform move (#279) and the old token no longer works.
        # Verified 2026-12-05 by DescribeCoverage: dhm_terraen, 0.4 m grid,
        # EPSG:25832 native and response CRS, GTiff the only format.
        endpoint="https://wcs.datafordeler.dk/DHMNedboer/dhm_wcs/1.0.0/WCS",
        version="1.0.0",
        coverage_id="dhm_terraen",
        native_crs="EPSG:25832",
        resolution_m=0.4,
        auth_type="api_key",
        auth_env_var="DATAFORDELER_API_KEY",
        auth_param="apikey",  # Datafordeler API key, sent as ?apikey=
        format="GTiff",  # Only format DescribeCoverage lists (not "image/tiff")
        max_request_size=8192,  # Conservative limit for 0.4m data; 8192px = ~3.2km per axis
        # The response is uncompressed float32: a 3.2 km native tile is 256 MB
        # and took 73 s on 2026-12-05. The old Dataforsyningen proxy also cut
        # requests at ~10 s (#42). Chunk to 2 km per axis (~100 MB, ~30 s) so
        # each tile stays well inside the 120 s client timeout.
        max_area_m=2000,
        coverage_extent=(441000.0, 6049000.0, 894000.0, 6403000.0),
        nil_value=0.0,
    ),
    "SE": CountryElevationConfig(
        name="Sweden",
        api_type="stac",
        endpoint="https://api.lantmateriet.se/stac-hojd/v1/",
        native_crs="EPSG:3006",
        resolution_m=1.0,
        auth_type="basic",
        auth_env_var="LANTMATERIET_USERNAME",
        extra_params={
            "password_env_var": "LANTMATERIET_PASSWORD",
        },
    ),
    "PL": CountryElevationConfig(
        name="Poland",
        api_type="wcs",
        endpoint="https://mapy.geoportal.gov.pl/wss/service/PZGIK/NMT/GRID1/WCS/DigitalTerrainModelFormatTIFF",
        version="2.0.1",
        coverage_id="DTM_PL-KRON86-NH_TIFF",  # Verified from GetCapabilities
        native_crs="EPSG:2180",  # PUWG 1992 (Polish national grid)
        resolution_m=1.0,
        auth_type="none",  # No API key or registration required - open data (verified: Fees=none, AccessConstraints=none)
        max_request_size=4096,  # Conservative estimate, similar to Estonia
        format="image/tiff",
        supports_scalesize=True,  # Verified: service declares WCS scaling extension support
        max_area_m=5000,  # Polish geoportal silently truncates responses for large areas; observed limit ~5.5 km
        # The envelope lists northing first ("y x"); easting first here.
        coverage_extent=(160828.34326572, 98928.8977745594, 876029.97009323, 796521.669409553),
        nil_value=0.0,
        # Lines one cell wide where the service scales its data down: at 4 m a
        # 160 m long trench, 220 m deep, in Kraków; none at 1.7 m (2026-12-23).
        nil_inland=True,
        # Kraków, 18 km, 2026-12-23: 2 of 3 fetches at 2 m lost the national
        # model to a tile that timed out, none of 2 at 4.6 m.
        fine_large_maps=False,
    ),
    # Latvia: No WCS config - lvmgeoserver.lvm.lv only provides WMS (not WCS) for elevation.
    # The system will automatically fall back to OpenTopography Copernicus DEM 30m.
    # Lithuania: No WCS config - geoportal.lt only provides WMS (not WCS) for elevation.
    # The system will automatically fall back to OpenTopography Copernicus DEM 30m.
}

# EU-DEM fallback for countries without direct WCS raster access
EU_DEM_CONFIG = CountryElevationConfig(
    name="EU-DEM (Copernicus fallback)",
    api_type="wcs",
    endpoint="https://copernicus-dem-30m.s3.amazonaws.com",
    version="",
    native_crs="EPSG:4326",
    resolution_m=25.0,
    auth_type="none",
)

# The DEM is fetched over the whole terrain rectangle (snap-up margin included),
# grown by this much on every side so the cubic warp has real neighbours at the
# border: two source pixels of the coarsest source (COP30, 30 m) plus slack.
# Without it the margin was nearest-filled from the DEM edge (#274).
ELEVATION_FETCH_PAD_M = 100.0
# The least the fetched box must reach past the terrain (#829): what the cubic
# warp reads there, in metres and in pixels of the raster asked for.
ELEVATION_MIN_PAD_M = 10.0
ELEVATION_MIN_PAD_PX = 4

# Copernicus GLO-30: the land tiles the AWS bucket does not have (#884).
# The bucket holds the first public release, which left out 25 one-degree cells
# over Armenia and Azerbaijan; Copernicus released them in version 2023_1. A
# missing tile reads as open ocean, so these cells are named here and read from
# OpenTopography's open copy of that version instead. (lat, lon) of each cell's
# south-west corner. Measured 2026-12-29: the bucket's tileList.txt has 26 450
# tiles and the 90 m bucket's, which lacks none, 26 475; all 25 answered 404 on
# AWS and 200 on OpenTopography.
COP30_TILES_NOT_ON_AWS = frozenset(
    [(38, lon) for lon in (45, 46, 48, 49)]
    + [(39, lon) for lon in range(44, 50)]
    + [(40, lon) for lon in range(43, 51)]
    + [(41, lon) for lon in range(43, 50)]
)
# One flat folder, no key. The same pixels as the AWS tile where both have one
# (difference 0.0 m on N40 E042), on the same grid with one more row to the
# south and one more column to the east. Its terms ask that OpenTopography is
# named beside the data source, which the elevation source label does.
COP30_OPENTOPOGRAPHY_BASE = "https://opentopography.s3.sdsc.edu/raster/COP30/COP30_hh"

# Where a national model has no heights the map takes them from Copernicus
# (services/elevation_border.py, #775 and #776).
# How far from the bundled border another country's land may start: it is off by
# up to 2.5 km (measured at Flensburg, 2026-12-23). A map further inside the
# country than this is not looked at.
BORDER_SEARCH_M = 2500.0
# A 0 m cell is land when Copernicus is further than this from 0 m, and its area
# is a neighbour's land when it is wider than BORDER_SLIVER_M. A narrower strip
# is a shore where the 30 m cells reach over the water.
COPERNICUS_LAND_M = 1.0
BORDER_SLIVER_M = 90.0
# Exact zeros are a hole in the national data when the ground beside them is more
# than this above them. Lower, and they may be a real ditch near sea level. Within
# BORDER_SEARCH_M of the border COPERNICUS_LAND_M is enough.
HOLE_DEPTH_M = 5.0
# Copernicus is shifted to meet the national model at the seam; the shift fades
# to nothing over this distance.
BORDER_BLEND_M = 600.0
# Sweden, when Copernicus does not answer: the national model is kept, its edge
# drawn out over the neighbour's land, while less than this share of the map is
# without heights; else the 30 m fallback is the better map. Mean error on land,
# 2026-12-23: 3.4 against 4.6 m at 17 % missing (Svinesund) and 0.9 against 1.8 m
# at 21 % (Haparanda), but 30.8 against 0.7 m at 79 % (Dalarna).
UNFILLED_MAX_SHARE = 0.5

# API keys (from environment)
OPENTOPOGRAPHY_API_KEY = os.getenv("OPENTOPOGRAPHY_API_KEY", "")
DATAFORDELER_API_KEY = os.getenv("DATAFORDELER_API_KEY", "")
NLS_FINLAND_API_KEY = os.getenv("NLS_FINLAND_API_KEY", "")
# Note: Lantmäteriet uses basic auth (username/password) — see config/lantmateriet.py
