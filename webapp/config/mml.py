"""
Maanmittauslaitos (National Land Survey of Finland) orthophoto WMTS (#394, G4a).

Measured against the live service on 2026-12-12 with the project's NLS_FINLAND_API_KEY:
layer ``ortokuva``, JPEG 256 x 256 tiles in ETRS-TM35FIN (EPSG:3067), about 0.1 s and
23 KB each. The WCS route to the same imagery caps a request at 4000 px a side and
rejects SCALESIZE, so a 10 km map would be 25 requests and 1.2 GB; the tiles come at the
resolution we need. Licence CC BY 4.0 (the setup guide credits the NLS).

No-coverage tiles come back as 200: a palette PNG of index 0 outside the imagery, or a
plain white JPEG. Both count as "no imagery here", not as failures.
"""

MML_ORTHO_TILE_URL = (
    "https://avoin-karttakuva.maanmittauslaitos.fi/avoin/wmts/1.0.0/ortokuva/default/"
    "ETRS-TM35FIN/{z}/{row}/{col}.jpg"
)
MML_ORTHO_CRS = "EPSG:3067"
# Top-left corner of the ETRS-TM35FIN tile matrix set (from the capabilities).
MML_TILE_ORIGIN = (-548576.0, 8388608.0)
MML_TILE_PX = 256
# Level -> metres per pixel (ScaleDenominator x 0.00028). Level 15 (0.25 m) is upsampled
# from 0.5 m imagery, so it is not offered.
MML_LEVEL_RES_M: dict[int, float] = {10: 8.0, 11: 4.0, 12: 2.0, 13: 1.0, 14: 0.5}
# More tiles than this and a coarser level is used. 6400 = a 10 x 10 km map at 0.5 m.
MML_MAX_TILES = 6400
MML_CONCURRENCY = 8
MML_TIMEOUT_S = 30.0
# Whole fetch, both phases. 6400 tiles at 8 in flight and 0.1 s each is ~80 s.
MML_WATCHDOG_S = 600.0
# Share of the map without imagery above which the map is treated as not covered and
# Sentinel-2 is used whole (a map that only touches Finland at an edge).
MML_MIN_COVERAGE = 0.05
# A tile at the edge of the imagery is padded with white inside the tile. A pixel with all
# channels at or above this is white (JPEG rounds the pad to 250-255); a white patch that
# survives an opening of MML_GAP_OPEN_PX is a gap, grown by MML_GAP_GROW_PX for the fringe.
MML_WHITE_MIN = 250
MML_GAP_OPEN_PX = 4
MML_GAP_GROW_PX = 3
# A white patch smaller than this (pixels) is imagery, however white: the pad at the edge of
# the coverage is hundreds of pixels across, a bright roof a few hundred pixels in all.
MML_GAP_MIN_PX = 2500
