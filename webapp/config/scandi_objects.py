"""
Buildings of the object pack Arma Scandinavian Objects (issue #766).

Swedish buildings from the Workshop addon **Arma Scandinavian Objects**
(``config.object_packs.SCANDI_OBJECTS``): the kinds SFP Objects has none of
(a block of flats, a terrace, a church, a school, garages and a carport,
sheds, a cowshed, industrial halls, a grocery, a station, a hot-dog kiosk)
and houses. This module holds the measured rows only; which category and
size gets which of them is the catalogue in ``config.buildings``, as for
every other pack.

Provenance, addon versions 1.0.0 and 1.0.6, Tools and game 1.9: path, GUID, class,
RELATIVE_Y and box from the addon's own object list of 2026-12-22
(``tests/fixtures/object_pack_scandi_objects.json``), which
``test_object_pack_scandi.py`` holds every number here to. Floors were
measured in Workbench the same day by the #540 method (straight down inside
the box). The church, the factory hall and the cottage are the base game's
models in Swedish colours and came back with the catalogued floors of those.
Notes on single floors:

* the farmhouse: 0.09 is the base game's catalogued value for the same
  model. The addon's measurement gave 0.28 in the dwelling and 0.18 in the
  barn; the lower value is kept, because a floor given too low only keeps
  the ground a little further under it, and one given too high lets the
  grass through;
* the 1960s villas: two levels, 0.00 is the lower (the garage), 0.19 the rest;
* the machine halls: -0.13 is the catalogued value of the base game's
  Warehouse_01, the same model (the ramps); the median is 0.02;
* the carport and the wood shed are open to the ground.

Entrances: the side that faces the road, and whether steps lead up to the
door. Where the list does not say whether there are steps (``None`` below),
the building is not set into the ground (#541): for the sills within a step
of the ground it makes no difference, and the terrace (0.30 m) and the
station (0.53 m) were walked into in the addon's own play test.

Version 1.0.6 of the addon turned the models whose front was on local -Z half
a turn about their origin, so that the front is on +Z, where the editor's
arrow points. Their rows here and in ``config.scandi_landmarks`` are the 1.0.0
measurements turned the same way. Paths and GUIDs are unchanged, so a project
opened with an older version of the addon has those buildings back to front.
Not turned: the 1960s villas (entrances on both long sides) and the shed,
which is built on the base game's own model. So is the wood shed, a roof on
four posts, open all round: only what stands in it was turned.
"""

from __future__ import annotations

SCANDI_PACK_KEY = "scandi_objects"

_HOUSES = "Prefabs/Structures/Houses/Nordic/"
_SMALL = _HOUSES + "Smahus/"
_COMMERCIAL = "Prefabs/Structures/Commercial/Nordic/"
_STATION = "Prefabs/Structures/Infrastructure/Nordic/Station/"
_INDUSTRIAL = "Prefabs/Structures/Industrial/Nordic/"

COTTAGE = _HOUSES + "SO_House_Wooden_E_1I01_Falu.et"
FARMHOUSE = _HOUSES + "SO_FarmHouse_E_1L01_Falu.et"
VILLA_BRICK = _HOUSES + "Villa60/SO_Villa60_TegelRod.et"
VILLA_BROWN = _HOUSES + "Villa60/SO_Villa60_PanelBrun.et"
VILLA_YELLOW = _HOUSES + "Villa60/SO_Villa60_PanelGul.et"
FLATS = _HOUSES + "SO_Lamellhus_3van.et"
TERRACE = _HOUSES + "Radhus/SO_Radhus_4.et"
GARAGE_WHITE = _SMALL + "SO_Garage_Vit.et"
GARAGE_YELLOW = _SMALL + "SO_Garage_Gul.et"
CARPORT = _SMALL + "SO_Carport_01.et"
CABIN = _SMALL + "SO_Friggebod_Falu.et"
SHED = _SMALL + "SO_Forrad_Falu.et"
SHED_SMALL = _SMALL + "SO_Forrad_Liten_Falu.et"
WOOD_SHED = _SMALL + "SO_Vedbod_Falu.et"
COWSHED = "Prefabs/Structures/Agriculture/Nordic/Ladugard/SO_Ladugard_01.et"
HALL_RED = _INDUSTRIAL + "Maskinhall/SO_Maskinhall_Falu.et"
HALL_GREY = _INDUSTRIAL + "Maskinhall/SO_Maskinhall_Ljusgra.et"
FACTORY = _INDUSTRIAL + "Fabrik/SO_Fabrik.et"
CHURCH = "Prefabs/Structures/Cultural/Nordic/SO_Kyrka_Landsort.et"
SCHOOL = _HOUSES + "SO_Skola_Tegel.et"
GROCERY = _COMMERCIAL + "SO_Lanthandel_01.et"
STATION = _STATION + "SO_Station_01.et"
STATION_RED = _STATION + "SO_Station_01_Rod.et"
KIOSK = _COMMERCIAL + "SO_Korvkiosk_01.et"
OUTHOUSE = _HOUSES + "Dass/SO_Dass_01.et"
_QUAY = "Prefabs/Structures/Infrastructure/Nordic/Sjobod/"
BOATHOUSE_RED = _QUAY + "SO_Sjobod_01.et"
BOATHOUSE_YELLOW = _QUAY + "SO_Sjobod_01_Gul.et"
BOATHOUSE_GREY = _QUAY + "SO_Sjobod_01_Gra.et"
BOATHOUSE_WHITE = _QUAY + "SO_Sjobod_01_Vit.et"
# SO_Bathus_01 (red, grey) is not here: its origin is the water's surface and
# it stands half in the lake, where the owner's rule of #622 allows no
# building.
FUEL_SHOP = _COMMERCIAL + "SO_Bensinstation_Butik.et"

BUILDING_CLASS = "SCR_DestructibleBuildingEntity"      # all 30

# path: (GUID, (width X, depth Z), (box centre x, z), foundation, floor); metres.
ROWS: dict[str, tuple[str, tuple[float, float], tuple[float, float], float, float]] = {
    COTTAGE: ("A18AEA5F5DA4A39C", (13.5, 7.1), (0.86, -0.03), 1.93, 1.16),
    FARMHOUSE: ("77A8DF4F6E76EB29", (16.2, 21.2), (-2.22, 1.07), 4.50, 0.09),
    VILLA_BRICK: ("A4B9C0AAA313755E", (20.1, 11.1), (-0.53, -0.17), 5.05, 0.00),
    VILLA_BROWN: ("B7C31F3E19B06706", (21.1, 11.1), (-0.02, -0.17), 5.05, 0.00),
    VILLA_YELLOW: ("68FB207482759D6D", (21.1, 11.1), (-0.02, -0.17), 5.05, 0.00),
    FLATS: ("F812A0AD63E4A48A", (25.0, 13.5), (0.00, -0.35), 0.50, 0.45),
    TERRACE: ("1B3F8776164164AA", (27.4, 17.1), (0.00, -0.62), 0.60, 0.30),
    GARAGE_WHITE: ("93E6A88CE0F9BFA4", (4.9, 9.9), (0.01, 0.56), 1.21, 0.00),
    GARAGE_YELLOW: ("B27CDD3B44BE5CF1", (4.9, 9.9), (0.01, 0.56), 1.21, 0.00),
    CARPORT: ("8E0972EA7C9F9901", (4.2, 6.6), (0.00, 0.00), 0.30, 0.00),
    CABIN: ("1B05FD65F1D04163", (4.4, 3.7), (0.02, -0.02), 1.88, 0.10),
    SHED: ("B514AEC87CC1CFB2", (3.5, 2.6), (-0.01, -0.01), 1.87, 0.11),
    SHED_SMALL: ("318B247608829855", (3.6, 2.7), (0.08, -0.06), 1.42, 0.03),
    WOOD_SHED: ("3515DA87B3274E18", (6.8, 3.9), (0.00, 0.00), 1.02, 0.00),
    COWSHED: ("774F86EF952F39EB", (27.9, 14.5), (0.58, 0.00), 0.50, 0.15),
    HALL_RED: ("249B16DA5CD44EE5", (41.3, 19.2), (0.17, 1.34), 3.95, -0.13),
    HALL_GREY: ("9A5B6402C5BE54E6", (41.3, 19.2), (0.17, 1.34), 3.95, -0.13),
    FACTORY: ("9E523441E4539C22", (39.3, 26.2), (-0.35, 5.25), 3.90, 0.10),
    CHURCH: ("CB21B3CCDE70A55C", (15.5, 22.3), (0.00, -1.64), 1.94, 0.19),
    SCHOOL: ("562A77BEFF50A5F9", (53.7, 17.7), (0.13, 1.11), 6.02, 0.18),
    GROCERY: ("1987DCCD622E0AC2", (23.2, 19.4), (0.00, 0.90), 1.00, 0.16),
    STATION: ("49B10C32EF765876", (40.0, 16.6), (0.00, -1.21), 0.80, 0.53),
    STATION_RED: ("F3F8D8EBC0E694D8", (40.0, 16.6), (0.00, -1.21), 0.80, 0.53),
    KIOSK: ("CDE788908E08EECF", (6.0, 4.2), (-0.55, 0.58), 0.50, 0.15),
    OUTHOUSE: ("A24C427DE1FF027F", (2.0, 2.4), (0.00, 0.11), 0.40, 0.22),
    BOATHOUSE_RED: ("27C6B551D1388454", (5.7, 10.2), (0.00, 0.80), 3.20, 0.16),
    BOATHOUSE_YELLOW: ("715375215A044190", (5.7, 10.2), (0.00, 0.80), 3.20, 0.16),
    BOATHOUSE_GREY: ("830B751A70973D59", (5.7, 10.2), (0.00, 0.80), 3.20, 0.16),
    BOATHOUSE_WHITE: ("49F3C7564C3634A6", (5.7, 10.2), (0.00, 0.80), 3.20, 0.16),
    FUEL_SHOP: ("DF53ECD63C6C54A6", (16.1, 14.3), (-0.16, 0.15), 0.50, 0.15),
}

# The one prefab here placed at an altitude rather than above the ground,
# like the base game's factory hall it is made from (#306).
ABSOLUTE_Y: frozenset[str] = frozenset({FACTORY})

# path -> (compass bearing of the entrance side in the prefab's own frame,
# steps up to the door: True, False or None when the list does not say).
# The church is not here: its tower decides which way it is turned (#564).
FRONTS: dict[str, tuple[float, bool | None]] = {
    COTTAGE: (0.0, True),
    FARMHOUSE: (0.0, True),
    # Entrances with steps and garage doors on both long sides.
    VILLA_BRICK: (180.0, True),
    VILLA_BROWN: (180.0, True),
    VILLA_YELLOW: (180.0, True),
    FLATS: (0.0, True),
    TERRACE: (0.0, None),
    GARAGE_WHITE: (0.0, False),
    GARAGE_YELLOW: (0.0, False),
    CARPORT: (0.0, False),
    CABIN: (0.0, None),
    SHED: (270.0, None),
    SHED_SMALL: (0.0, None),
    WOOD_SHED: (0.0, False),
    COWSHED: (0.0, False),
    HALL_RED: (0.0, None),
    HALL_GREY: (0.0, None),
    FACTORY: (0.0, None),
    SCHOOL: (0.0, None),
    GROCERY: (0.0, None),
    # The street side; the track is on the other.
    STATION: (0.0, None),
    STATION_RED: (0.0, None),
    KIOSK: (0.0, None),
    OUTHOUSE: (0.0, None),
    # The side towards the water.
    BOATHOUSE_RED: (0.0, None),
    BOATHOUSE_YELLOW: (0.0, None),
    BOATHOUSE_GREY: (0.0, None),
    BOATHOUSE_WHITE: (0.0, None),
    FUEL_SHOP: (0.0, None),
}

# What the garden fence leaves open before the front, besides its gate (#466),
# as (from, to) along local X from the origin (for the villas +X is to the right
# for someone facing the front): every door of the terrace, and the villas' garage and
# front doors. The villas' door frames were measured in all three variants
# (#773): the garage 4.43 to 8.51, the front door -4.8 to -3.2. The openings
# reach 0.4 m or more past them, as a fence's last piece may stand 0.3 m past
# its line (BARRIER_END_TOLERANCE_M); the front door's runs in to the gate, which
# is 4 m wide at the middle of the wall.
_VILLA_OPENINGS = ((-5.2, -2.0), (4.0, 9.0))
FRONT_OPENINGS_M: dict[str, tuple[tuple[float, float], ...]] = {
    TERRACE: ((-14.7, 14.7),),
    VILLA_BRICK: _VILLA_OPENINGS,
    VILLA_BROWN: _VILLA_OPENINGS,
    VILLA_YELLOW: _VILLA_OPENINGS,
}
# The prefabs that are a whole row of homes: where two of them stand side by
# side, turned the same way to within this, the fence is open before both and
# before the gap between them.
OPEN_ROW_PREFABS: frozenset[str] = frozenset({TERRACE})
OPEN_ROW_MAX_TURN_DEG = 30.0

# Whose front turns to something else than the road, when it is within reach
# (services.building_fronts): a boathouse's to the water, and a station's away
# from the track, which runs behind it.
FRONT_TO_WATER: frozenset[str] = frozenset({
    BOATHOUSE_RED, BOATHOUSE_YELLOW, BOATHOUSE_GREY, BOATHOUSE_WHITE})
FRONT_FROM_TRACK: frozenset[str] = frozenset({STATION, STATION_RED})
FRONT_WATER_REACH_M = 60.0
FRONT_TRACK_REACH_M = 100.0

# The church's tower end, as config.buildings.CHURCH_TOWER_LOCAL_BEARING.
CHURCH_TOWER_BEARING = {CHURCH: 0.0}
