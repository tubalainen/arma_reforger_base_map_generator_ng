"""Golf courses, car parks and sports grounds: their own surfaces (#565).

OSM maps the parts of a golf course (``golf=*``), car parks (``amenity=parking``)
and sports pitches and tracks (``leisure=pitch|track``) as areas. They are
fetched in every country by the ``sites`` Overpass category
(``services.osm_service``) and merged into the land use
(``services.sites.merge_sites``): on a Swedish map the rest of the land use is
Lantmäteriet Marktäcke, which has no such areas.

Every surface here is a base-game material already on the map's surface list
(``config.enfusion.SURFACE_MATERIAL_MAP``). The choices are the owner's to
change; the defaults below were picked by the #565 session (2026-12-16) and
listed in its PR.
"""

# --- What is fetched, and the land-use ``type`` it gets ---------------------

# ``golf=*`` areas -> land-use type. Prefixed, so a bunker is not the ``sand``
# of a beach.
GOLF_AREA_TYPES: dict[str, str] = {
    "fairway": "golf_fairway",
    "green": "golf_green",
    "tee": "golf_tee",
    "rough": "golf_rough",
    "bunker": "golf_bunker",
}
# Water hazards become water (a pond), like a small OSM lake.
GOLF_WATER_VALUES: tuple[str, ...] = ("water_hazard", "lateral_water_hazard")
# A cart path with no ``highway`` tag is built as a gravel path. One that has
# one is a road already.
GOLF_CARTPATH = "cartpath"
GOLF_CARTPATH_HIGHWAY = "path"
GOLF_CARTPATH_SURFACE = "gravel"

# ``amenity=*`` areas -> land-use type. A grave yard (a churchyard) is a
# cemetery in everything it paints and plants.
AMENITY_AREA_TYPES: dict[str, str] = {
    "parking": "parking",
    "grave_yard": "cemetery",
}
# Car parks with nothing on the ground: under it, in a building, on a roof.
PARKING_NOT_ON_GROUND: tuple[str, ...] = ("underground", "multi-storey", "rooftop")

# #584: a pedestrian square, ``highway=pedestrian`` drawn as an area (a way
# with ``area=yes``, or a multipolygon relation). Its streets are built as
# roads (config.roads.ROAD_LINE_ONLY_CLASSES); the square itself is paved
# ground, painted by its ``surface`` tag like a car park, asphalt without
# one. Central Stockholm (59.30-59.34 N, 18.02-18.10 E): 136 ways and 50
# relations, Stureplan, Norrmalmstorg and Medborgarplatsen among them.
PEDESTRIAN_AREA_HIGHWAY = "pedestrian"
PEDESTRIAN_AREA_TYPE = "pedestrian_area"
PEDESTRIAN_AREA_DEFAULT_SURFACE = "asphalt"

# ``leisure=*`` and ``landuse=*`` the category fetches besides. All are
# fetched by ``land_use`` too outside Sweden; the merge drops the second
# copy. On a Swedish map they reach the land use only this way: cemeteries,
# allotments and playgrounds for #566's gardens, typed and painted as they
# are everywhere else (allotments: crop; playground: grass).
SITE_LEISURE_VALUES: tuple[str, ...] = ("golf_course", "pitch", "track", "playground")
SITE_LANDUSE_VALUES: tuple[str, ...] = ("cemetery", "allotments")

# The land-use types this module adds. ``golf_course``, ``pitch`` and
# ``cemetery`` were fetched before #565.
SITE_TYPES: frozenset[str] = frozenset({
    *GOLF_AREA_TYPES.values(), "parking", "pitch", "track", PEDESTRIAN_AREA_TYPE,
})

# --- What each paints ---------------------------------------------------------

# Golf. Fairway, green and tee: the mown lawn (Grass_01). Rough: the tall
# grass (MountainGrass_01, the fell surface), and the only part of a course
# where trees may stand. Bunker: sand.
GOLF_SURFACES: dict[str, str] = {
    "golf_fairway": "lawn",
    "golf_green": "lawn",
    "golf_tee": "lawn",
    "golf_rough": "fell",
    "golf_bunker": "sand",
}

# #606: the golf course outline (``leisure=golf_course``) itself. Most
# courses map few of their parts or none (Lanna Lodge, 58 ha, 18 holes: one
# tee, fairway, green and bunker in OSM), and the rest was the base grass, a
# meadow to the eye. The rest of the outline is mown lawn instead, where
# nothing more specific is mapped: not over a mapped part (a tagged rough
# stays the tall grass), a wood, water, a field or mapped land cover (a bog,
# a heath). Trees and stones keep their own rules there, as before: the
# outline is not a keep-clear site.
GOLF_COURSE_TYPE = "golf_course"

# #630: the colour a course gets in the terrain's colour map. The lawn of a
# course is Grass_01, the lawn of every garden, and the base game draws it
# with the base grass's ground texture, in practically the base grass's
# colour ((59, 65, 40) against (57, 65, 39), config.enfusion
# SURFACE_COLOUR_SRGB): from the air a course had no edge. A surface has one
# colour, so a course's own colour is painted over the colour map where the
# course is (services.colour_overlay), on the lawn and the sand it already
# has: no new surface, no new layer in any block.
#
# The hue is measured, the strength is chosen. On Lantmäteriet's orthophoto
# of Lanna Lodge (SE_59N_15E, 2026-12-19) mown turf has the green of the
# ordinary grass round the course but less red and blue: fairway 0.89, 1.00,
# 0.90 of the grass (R, G, B), green 0.89, 1.07, 0.90; the bunker is 1.9
# times as bright and almost neutral. Carried over as measured, a fairway
# would be (51, 65, 35): the colour map's own variation takes the grass's
# green up to 75, and the course would still have no edge. So the shift is
# made stronger than measured. How much is set by the eye, in Workbench: the
# game shows the colour map far stronger than the file does (it is blended
# into the ground and tints every grass blade). Three tries, the owner's
# verdicts of 2026-12-19:
#   1. fairway (50, 86, 34), green (56, 98, 38): artificial turf, from the air
#      and on the ground;
#   2. halfway from the lawn's own (59, 65, 40) to the first, in linear light,
#      (55, 76, 37) and (58, 83, 39): grass, but the edge barely shows from
#      the air;
#   3. a quarter of the way back from the second to the first: fairway
#      (54, 79, 36), green (58, 87, 39). Approved.
# In an imported course (importer v0.12.0, 2026-12-23) that green could not be
# told from the fairway round it: 4, 8 and 3 levels apart here, about 4, 10
# and 2 on the screen. Green and tee are now lighter and more yellow, not a
# purer green (that way lies try 1's artificial turf): 18, 13 and 8 levels
# from the fairway. The importer lays the overlay on at full strength.
# The rough has no entry: it keeps the colour of its tall grass.
GOLF_COLOUR_SRGB: dict[str, tuple[int, int, int]] = {
    "golf_fairway": (54, 79, 36),
    "golf_tee": (72, 92, 44),
    "golf_course": (54, 79, 36),        # the unmapped rest of the outline (#606)
    "golf_green": (72, 92, 44),
    # Sand: a yellow tan, 1.3 times as bright as BeachGrass_01's own (79, 76,
    # 58) and with less blue. A paler, more neutral colour (126, 120, 92)
    # bleached the blades of the beach grass to cream; this one is golden sand
    # in Workbench (owner, 2026-12-19).
    "golf_bunker": (108, 96, 64),
}
# Where two parts overlap, the first here wins its colour, as its surface
# wins the ground (SITE_PAINT_PRIORITY: sand before lawn).
GOLF_COLOUR_PRIORITY: tuple[str, ...] = (
    "golf_bunker", "golf_green", "golf_tee", "golf_fairway", "golf_course",
)
# Mown turf is even: this share of the colour map's soft variation
# (services.colour_map.variation) is left on a course.
GOLF_COLOUR_NOISE_SCALE = 0.3

# ``surface=*`` of a car park, a pitch or a track -> the surface painted.
# Grass in any form is the lawn; clay is dirt (the base game has no red
# clay); a running track's tartan and a court's acrylic are asphalt (no
# rubber surface either).
SITE_SURFACE_TAGS: dict[str, str] = {
    **{v: "lawn" for v in ("grass", "artificial_turf", "artificial_grass", "grass_paver")},
    **{v: "asphalt" for v in (
        "asphalt", "paved", "concrete", "concrete:plates", "concrete:lanes",
        "paving_stones", "sett", "cobblestone", "tartan", "acrylic", "rubber",
        "carpet", "metal", "wood",
    )},
    **{v: "gravel" for v in (
        "gravel", "fine_gravel", "compacted", "pebblestone", "unpaved",
    )},
    **{v: "dirt" for v in ("clay", "dirt", "earth", "ground", "mud", "woodchips")},
    "sand": "sand",
}
# No ``surface`` tag: a car park is asphalt; a pitch is grass unless its
# sport is played on a hard court or on sand; a track is asphalt (tartan),
# a horse track dirt.
PARKING_DEFAULT_SURFACE = "asphalt"
PITCH_DEFAULT_SURFACE = "lawn"
PITCH_SPORT_SURFACES: dict[str, str] = {
    **{v: "asphalt" for v in (
        "tennis", "basketball", "multi", "skateboard", "padel", "streetball",
        "table_tennis", "roller_skating", "netball", "futsal",
    )},
    **{v: "sand" for v in ("beachvolleyball", "beach_volleyball", "beach_soccer", "boules", "petanque")},
}
TRACK_DEFAULT_SURFACE = "asphalt"
TRACK_SPORT_SURFACES: dict[str, str] = {
    "horse_racing": "dirt", "equestrian": "dirt", "harness_racing": "dirt",
}

# Where two of these overlap (a bunker in a fairway in the rough), the
# first in this list wins its ground.
SITE_PAINT_PRIORITY: tuple[str, ...] = ("sand", "asphalt", "gravel", "dirt", "lawn", "fell")

# The painted sites trees and stones keep off: all but the rough.
SITE_KEEP_CLEAR_SURFACES: frozenset[str] = frozenset(SITE_PAINT_PRIORITY) - {"fell"}

# --- Level ground under pitches and tracks --------------------------------
# Like a building's pad (services.building_pads): flat at the median height
# of the natural ground inside, returning to the natural terrain over a ring
# outside. Buildings, streets, rail beds, bridge decks and water keep their
# ground, so no building ends with more open ground under it than before.
SITE_PAD_TYPES: tuple[str, ...] = ("pitch", "track")
# A pad that would move the ground more than this anywhere inside is not cut.
SITE_PAD_MAX_CHANGE_M = 3.0
# The ring: this wide, or this many metres per metre of the largest cut or
# fill when that is more. 3 m per m is an 18 degree bank, under the 25
# degrees where slope rock starts (surface_mask_generator).
SITE_PAD_RING_M = 4.0
SITE_PAD_RING_PER_M = 3.0
# A football pitch is about 7 000 m2, an athletics stadium's oval 18 000 m2.
# Larger areas (a horse track, a whole sports park) are not levelled.
SITE_PAD_MAX_AREA_M2 = 25_000.0
# Sports whose ground is not flat by nature.
SITE_PAD_SKIP_SPORTS: frozenset[str] = frozenset({
    "motor", "motocross", "karting", "rc_car", "horse_racing", "equestrian",
    "harness_racing", "skiing", "ski_jumping", "biathlon", "bmx", "cycling",
    "mtb", "golf", "shooting", "archery",
})
