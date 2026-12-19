"""Paths and tractor roads from Lantmäteriet Topografi 50 (#635).

OSM is the trail source everywhere. In Sweden the operator may also have
Lantmäteriet's Topografi 50 Nedladdning, vektor (CC0, from Geotorget by
hand) in the user geodata folder (``config.user_geodata``). Its theme
``kommunikation`` (transport) holds table ``ovrig_vag``: the ways that are
not roads. Counted in the owner's Sverige download (2026-12-17), by
``objekttypnr``:

    1623 Cykelväg 109,526        1624 Gångstig 150,803
    1625 Elljusspår 14,743       1628 Traktorväg 202,593
    1842 Parkväg 2,174           1846 Vandringsled 23,831
    1847 Vandrings- och vinterled 1,985      1848 Vinterled 7,863

Measured on SE_59N_15E (5.9 x 5.9 km, Örebro county): OSM holds about 18
times the footpath length of Topografi 50, which is drawn for 1:50,000. What
the file adds is the tractor roads: 6.8 km there that no OSM way follows,
against 0.4 km of footpath and 0.6 km of park path.

Rules (owner, 2026-12-19: "go ahead with the trails"):

* a line is used only where no OSM way of any class runs within
  ``LM_TRAILS_NEAR_OSM_M`` of it. A line OSM follows for part of its length
  is cut there, and the piece that is left is joined to the OSM way it left;
* every type becomes a ``highway=path``: a dirt trail (RG_TrailDirt_01),
  no ditch, no pipe (a ford, #628), no bridge deck (#601). A tractor road is
  not a #465 forest road: a 4.5 m road with ditches for every tractor road
  would cut ditches through forest and fields that have none. Since #637
  (owner, 2026-12-19) it is the forest road's generator narrowed to 3 m
  (``config.roads.ROAD_KIND_TRACTOR``, read off ``lm_type``), still a path
  in every other respect;
* cycleways are left out (97 % of them are in OSM, and cycleways beside
  roads are #637); so is a winter trail, which is no path in summer;
* no file, or a folder without the theme: nothing is added and the run is
  clean. A file that cannot be read: nothing is added and the run is marked
  degraded (the #422 rule).
"""

# Only Swedish maps open the file.
LM_TRAILS_COUNTRY = "SE"

# The names the Geotorget download arrives as, in USER_GEODATA_DIR. The
# GeoPackage wins when both are there (no unpacking).
LM_TRAILS_GPKG_NAME = "kommunikation_sverige.gpkg"
LM_TRAILS_ZIP_NAME = "kommunikation_sverige.zip"

LM_TRAILS_PRODUCT = "Topografi 50"
LM_TRAILS_TABLE = "ovrig_vag"
LM_TRAILS_TYPE_COLUMN = "objekttypnr"
LM_TRAILS_EXECUTION_COLUMN = "vagutforande"
LM_TRAILS_SRS_ID = 3006             # SWEREF 99 TM
LM_TRAILS_CRS = "EPSG:3006"

# objekttypnr -> the name written on the feature (``lm_type``). Every one is
# built as a path (module docstring).
LM_TRAIL_TYPES: dict[int, str] = {
    1624: "gangstig",
    1625: "elljusspar",
    1628: "traktorvag",
    1842: "parkvag",
    1846: "vandringsled",
    1847: "vandrings_och_vinterled",
}
# The ``lm_type`` of a tractor road (#637: built as a narrowed forest road).
LM_TRAILS_TRACTOR_TYPE = "traktorvag"
# In the table, left out on purpose.
LM_TRAIL_TYPES_LEFT_OUT: dict[int, str] = {
    1623: "cykelvag",       # #637
    1848: "vinterled",
}

# ``vagutforande``: how the way is carried. A bridge is a path bridge (built
# on the ground, #601); an underpass or a tunnel is left out like any road in
# a tunnel (#396).
LM_TRAILS_BRIDGE_VALUES = frozenset({"Bro", "Sommarbro"})
LM_TRAILS_TUNNEL_VALUES = frozenset({"Underfart", "Tunnel"})

# The class and surface every kept line gets.
LM_TRAILS_HIGHWAY = "path"
LM_TRAILS_SURFACE = "dirt"
# The ``source`` property of a road feature from this file. OSM ways have
# none; it is one of the keys ways are stitched by (ROAD_MERGE_KEY_PROPS), so
# a Lantmäteriet piece is never welded into an OSM way.
LM_TRAILS_SOURCE = "lantmateriet_topografi50"

# A line within this distance of any OSM way is that way (owner's brief on
# #635). Topografi 50 is generalised for 1:50,000: the same path lies up to
# ~10 m from its OSM line on the test map.
LM_TRAILS_NEAR_OSM_M = 15.0
# A piece left between two OSM ways shorter than this is dropped: it is the
# slack between two drawings of one way, not a path.
LM_TRAILS_MIN_PIECE_M = 30.0
# A piece cut where it comes near an OSM way is joined to that way when the
# way is within this distance of the cut (the cut is LM_TRAILS_NEAR_OSM_M
# from it by construction; the margin is for rounding).
LM_TRAILS_JOIN_M = LM_TRAILS_NEAR_OSM_M + 1.0

# The small cache built from the source once (a hidden folder of OUTPUT_DIR,
# config.user_geodata.BLOCKIG_CACHE_DIRNAME), rebuilt when the source's size
# or modification time changes.
LM_TRAILS_CACHE_NAME = "lm_trails.sqlite"
LM_TRAILS_CACHE_VERSION = 1

# Topografi 50 is drawn for 1:50 000: a line can clip a house or a lake shore
# that OSM has exactly. A line is cut this far from a building's footprint
# (half a trail's painted strip), and at open water (polygons) unless
# Lantmäteriet marks it as a bridge. Measured on the SE_59N_15E test map:
# 1 of 20 added pieces crossed a building, 1 ran 3 m into a lake.
LM_TRAILS_BUILDING_CLEAR_M = 2.0

# A cut end is not carried on to these, nor to a way on a bridge or in a
# tunnel: the path passes under or over there.
LM_TRAILS_NO_JOIN_HIGHWAYS = ("motorway", "motorway_link", "trunk", "trunk_link")
