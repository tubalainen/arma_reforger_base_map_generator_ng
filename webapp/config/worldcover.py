"""ESA WorldCover 10 m 2021 v200 (#394, G5): land cover in the gaps OSM leaves.

Public cloud-optimised GeoTIFFs on S3, no key, CC BY 4.0 (WorldCover PUM v2.0, 5.1). 3 x 3
degree tiles named after their south-west corner, EPSG:4326, 1/12000 degree pixels, 0 = no
data. A tile over open ocean does not exist (404): that is sea, not a failure.
"""

WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)
WORLDCOVER_SOURCE = "ESA WorldCover 2021 v200"
WORLDCOVER_TILE_DEG = 3
WORLDCOVER_RES_DEG = 1.0 / 12000.0

# Where WorldCover fills in: everywhere outside the Nordics (coordinator, 2026-12-12). Sweden
# has Marktäcke and Jordbruksverket, the other Nordic countries their own land cover plans.
WORLDCOVER_EXCLUDED_COUNTRIES = frozenset({"SE", "NO", "DK", "FI", "IS"})

# Legend (PUM v2.0). Each class becomes a feature of an existing type, so LAND_COVER_SURFACES
# decides its surface and the planter treats it like OSM (owner, 2026-12-12: trees are
# forest, planted; the uncertain classes paint as the matching OSM type). None = nothing is
# added: grass is the default surface, and OSM/the national water sources draw the water.
WORLDCOVER_CLASSES: dict[int, tuple[str, dict] | None] = {
    10: ("forests", {"type": "forest"}),                     # tree cover
    20: ("forests", {"type": "scrub"}),                      # shrubland
    # grassland: paints the base grass as before; as a feature it carries the
    # sparse stones of uncultivated grass (#422, owner 2026-12-13).
    30: ("land_use", {"type": "grassland"}),
    40: ("land_use", {"type": "farmland"}),                  # cropland
    50: None,                                                # built-up: grass, as OSM residential
    60: ("land_use", {"type": "bare_rock"}),                 # bare / sparse vegetation
    70: ("land_use", {"type": "bare_rock"}),                 # snow and ice: no snow surface
    80: None,                                                # permanent water bodies
    90: ("water", {"water_type": "wetland", "wetland": "marsh"}),  # herbaceous wetland: open
    95: ("water", {"water_type": "wetland", "wetland": "mangrove"}),  # mangroves: wooded
    100: ("land_use", {"type": "fell"}),                     # moss and lichen
}

# Patches smaller than this are merged into their neighbour before vectorising (owner: 0.5 ha,
# so gardens and tree rows do not become forest); what is left after OSM is cut out must be
# at least this big too.
WORLDCOVER_MIN_PATCH_M2 = 5000.0

WORLDCOVER_TIMEOUT_S = 30
WORLDCOVER_WATCHDOG_S = 240
# A drawn map is at most a few tens of km; this stops a runaway read.
WORLDCOVER_MAX_PX = 6000 * 6000
