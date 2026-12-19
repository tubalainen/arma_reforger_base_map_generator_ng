"""Place names on the in-game map and in Game Master (#490).

Vanilla census (contract §11.59, 2026-12-14, Arma Reforger 1.9): Everon and
Arland name their towns, villages, hills, lakes and bays with one entity per
name. Each is a ``GenericEntity`` from a prefab under
``Prefabs/World/Locations/`` whose chain ends in ``Common/LocationBase.et``.
That base carries the two components that do the work:

* ``SCR_MapDescriptorComponent``: ``DisplayName`` is the text the 2D map
  draws, ``MainType`` the descriptor type that sets font size, style, colour
  and the zoom level the name appears at (``Configs/Map/MapDescriptorDefaults.conf``
  and ``MapDescriptorVisibilityDefault.conf``).
* ``SCR_EditableCommentComponent``: ``m_UIInfo.Name`` is the label Game
  Master shows, ``m_fSizeCoef`` / ``m_bBold`` / ``m_bItalic`` / ``m_sColor``
  its style.

Every named place on both maps inherits from one of thirteen ``Common``
bases (or a ``LocationUrbanGeneric_*`` variant whose name is a fixed
localised word such as "Farm"). The per-place prefabs only set the two names
to a ``#AR-MapLocation_*`` string key. The generator places the ``Common``
bases and sets both names to the literal place name.

Paths and GUIDs: the game's ``resourceDatabase.rdb``, checked by
tests/test_vanilla_resources.py. Descriptor types and their styles: read
from the base prefabs and the two configs in ``data007.pak``.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- The base prefabs --------------------------------------------------------

LOCATION_ENTITY_CLASS = "GenericEntity"

# The component IDs every location prefab shares with LocationBase.et; a
# layer instance that overrides a component names it by class and this ID,
# the way the prefabs themselves do.
MAP_DESCRIPTOR_COMPONENT = "SCR_MapDescriptorComponent"
MAP_DESCRIPTOR_COMPONENT_ID = "527892B6ED748CEB"
EDITABLE_COMMENT_COMPONENT = "SCR_EditableCommentComponent"
EDITABLE_COMMENT_COMPONENT_ID = "529AB059519FE609"
EDITABLE_COMMENT_UIINFO_CLASS = "SCR_EditableCommentUIInfo"
EDITABLE_COMMENT_UIINFO_ID = "5298E609432D192D"


@dataclass(frozen=True)
class LocationPrefab:
    path: str
    guid: str
    # The descriptor type the prefab sets (MapDescriptorVisibilityDefault:
    # the view layer it appears from; lower shows only when zoomed in).
    main_type: str
    view_layer: int
    # Draw order when names compete: higher is kept first.
    priority: int
    # A MainType the place sets over the prefab's, as the game's own
    # per-place prefabs do (Arland_Ridge_01: "Name Ridge"); "" keeps it.
    main_type_override: str = ""


_BASE = "Prefabs/World/Locations/Common/"

LOCATION_PREFABS: dict[str, LocationPrefab] = {
    # Urban: dark grey/black text, bold for city, town and generic.
    "city": LocationPrefab(_BASE + "Urban/LocationUrbanCity.et", "740FEE2A86051AFA",
                           "MDT_NAME_CITY", 6, 100),
    "town": LocationPrefab(_BASE + "Urban/LocationUrbanTown.et", "7FE30F5687748FDA",
                           "MDT_NAME_TOWN", 5, 90),
    "village": LocationPrefab(_BASE + "Urban/LocationUrbanVillage.et", "97CA105CBFA5884E",
                              "MDT_NAME_VILLAGE", 4, 80),
    "settlement": LocationPrefab(_BASE + "Urban/LocationUrbanSettlement.et", "A32CF2CDFDC85277",
                                 "MDT_NAME_SETTLEMENT", 3, 60),
    # A farm, a works, a single named building group (Everon names its farms,
    # sawmills and harbours with this base).
    "farm": LocationPrefab(_BASE + "Urban/LocationUrbanGeneric.et", "911C459456637ABA",
                           "MDT_NAME_GENERIC", 2, 30),
    # Natural: brown text.
    "major": LocationPrefab(_BASE + "Natural/LocationNaturalMajor.et", "A3CF425C1BE37485",
                            "MDT_NAME_ISLAND", 4, 70),
    # A ridge or an esker: NaturalMajor drawn as a ridge (Roboto 40 bold),
    # the way Arland_Ridge_01/02 and Cain's ridges are.
    "ridge": LocationPrefab(_BASE + "Natural/LocationNaturalMajor.et", "A3CF425C1BE37485",
                            "MDT_NAME_RIDGE", 3, 55, main_type_override="Name Ridge"),
    "island": LocationPrefab(_BASE + "Natural/LocationNaturalIsland.et", "33F43490C9704AC1",
                             "MDT_NAME_ISLAND", 4, 50),
    "hill": LocationPrefab(_BASE + "Natural/LocationNaturalHill.et", "494EFB40103D8B0D",
                           "MDT_NAME_HILL", 2, 40),
    # Fields, woods, bogs, points, capes: italic.
    "local": LocationPrefab(_BASE + "Natural/LocationNaturalGeneric.et", "94C044AE16EC805B",
                            "MDT_NAME_LOCAL", 3, 20),
    # Aquatic: blue italic text.
    "lake_major": LocationPrefab(_BASE + "Aquatic/LocationAquaticFreshMajor.et", "3AA30075D24715D0",
                                 "MDT_NAME_WATER_MAJOR", 4, 65),
    "lake": LocationPrefab(_BASE + "Aquatic/LocationAquaticFreshMinor.et", "DF251D54E828762C",
                           "MDT_NAME_WATER_MINOR", 2, 35),
    "sea_major": LocationPrefab(_BASE + "Aquatic/LocationAquaticSeaMajor.et", "0E009E942E9485D1",
                                "MDT_NAME_SEA_MAJOR", 4, 66),
    "sea": LocationPrefab(_BASE + "Aquatic/LocationAquaticSeaMinor.et", "EB8683B514FBE62D",
                          "MDT_NAME_SEA_MINOR", 3, 45),
}

PLACE_KINDS: tuple[str, ...] = tuple(LOCATION_PREFABS)

# Vanilla's location entities stand on the ground: their world Y is the
# terrain height under them (census; sea level for a bay). The layer is
# written with absolute Y at the ground, plus this.
LOCATION_Y_ABOVE_GROUND = 0.0

# --- How many -----------------------------------------------------------------

# Vanilla's names per km² of LAND, per kind (census, contract §11.59): land
# is ground above 0.5 m, sampled every 25 m: Everon 51.2 km², 170 names;
# Arland 6.3 km², 29 names. Everon's density, or Arland's where Arland has
# at least three of the kind, whichever is higher. A cap is a ceiling, not a
# target: a quiet countryside keeps fewer. The terrain's whole area counts
# (a generated map is mostly land; sea is a small share of a coastal one).
PLACE_DENSITY_PER_KM2: dict[str, float] = {
    "city": 0.02,        # Everon 1
    "town": 0.08,        # Everon 4
    "village": 0.30,     # Everon 15
    "settlement": 0.14,  # Everon 7
    "farm": 0.66,        # Everon 34 urban generic (farms, works, harbours, military)
    "major": 0.06,       # Everon 3 NaturalMajor drawn as valleys (MainType 71)
    "ridge": 0.16,       # Everon 8 NaturalMajor drawn as ridges (MainType 70; Arland 2)
    "island": 0.10,      # Everon 5
    "hill": 0.48,        # Arland 3 (Everon 18: 0.35)
    "local": 1.60,       # Arland 10 (Everon 31: 0.61)
    "lake_major": 0.02,  # Everon 1
    "lake": 0.37,        # Everon 19
    "sea_major": 0.06,   # Everon 3
    "sea": 0.48,         # Arland 3 (Everon 21: 0.41)
}

# Every kind may keep at least this many on a small map (a 2 x 2 km map
# still shows its village and its lake).
PLACE_MIN_PER_KIND = 2

# Two names of the same kind and spelling closer than this are one place
# (OSM maps a village as a node and as an area; Topografi 50 writes a long
# lake name twice along the shore).
PLACE_DEDUPE_RADIUS_M: dict[str, float] = {
    "city": 3000.0, "town": 2000.0, "village": 1200.0, "settlement": 600.0,
    "farm": 300.0, "major": 2000.0, "ridge": 1500.0, "island": 600.0, "hill": 400.0,
    "local": 400.0, "lake_major": 2000.0, "lake": 600.0, "sea_major": 3000.0,
    "sea": 800.0,
}

# Any two names, of whatever kind, closer than this: only the higher-ranked
# one is kept, so labels do not print over each other at the zoom where both
# show.
PLACE_MIN_SPACING_M = 120.0

# A name is written into a quoted layer string: at most this many characters
# (the longest vanilla name is 22).
PLACE_NAME_MAX_LEN = 40

# --- OpenStreetMap --------------------------------------------------------------

# place=* values fetched (nodes; islands also as areas) and their kind.
# population, when tagged, promotes a village to a town and a town to a city
# (PLACE_POPULATION_*).
OSM_PLACE_KINDS: dict[str, str] = {
    "city": "city",
    "town": "town",
    "village": "village",
    "suburb": "settlement",
    "quarter": "settlement",
    "neighbourhood": "settlement",
    "hamlet": "settlement",
    "isolated_dwelling": "farm",
    "farm": "farm",
    "locality": "local",
    "island": "island",
    "islet": "island",
    "archipelago": "major",
}

# natural=* values fetched when named, and their kind. Water areas are
# lakes, or sea for the bays, straits and coastal water OSM tags as such.
OSM_NATURAL_KINDS: dict[str, str] = {
    "peak": "hill",
    "hill": "hill",
    "volcano": "hill",
    "ridge": "ridge",
    "valley": "local",
    "saddle": "local",
    "cape": "local",
    "peninsula": "local",
    "bay": "sea",
    "strait": "sea",
    "water": "lake",
    "wood": "local",
    "heath": "local",
    "wetland": "local",
    "grassland": "local",
}

# landuse=* values whose name is a place on the map (Arland's "Highfield").
OSM_LANDUSE_KINDS: dict[str, str] = {
    "forest": "local",
    "meadow": "local",
    "farmland": "local",
}

# A named area of these kinds smaller than this is left out (a pond in a
# garden, a named copse).
OSM_MIN_AREA_M2: dict[str, float] = {
    "lake": 5_000.0, "sea": 50_000.0, "local": 50_000.0, "island": 2_000.0,
    "major": 200_000.0,
}

# A lake this large is a major lake (bold, shown from further out).
LAKE_MAJOR_AREA_M2 = 5_000_000.0

PLACE_POPULATION_TOWN = 2_000
PLACE_POPULATION_CITY = 50_000

# --- Sweden: Lantmäteriet Topografi 50, text theme ------------------------------

# The operator's download (#422 folder, config.user_geodata). Licence CC0.
TOPOGRAFI_TEXT_GPKG_NAME = "text_sverige.gpkg"
TOPOGRAFI_TEXT_ZIP_NAME = "text_sverige.zip"
TOPOGRAFI_TEXT_TABLE = "textpunkt"
TOPOGRAFI_TEXT_CRS = "EPSG:3006"

# textkategori -> kind. Hydrografi and Terrängnamn are split further by
# the name's last part (TOPOGRAFI_SUFFIX_KINDS). Left out: Upplysningstext
# (map notes such as "Naturreservat"), Fjällupplysningstext, Skyddad natur,
# Kyrka, Kulturhistorisk lämning and Anläggningsområde (codes like "Rr 197A").
TOPOGRAFI_CATEGORY_KINDS: dict[str, str] = {
    "Tätort": "town",
    "Bebyggelse": "settlement",
    "Hydrografi": "lake",
    "Terrängnamn": "local",
}

# textstorleksklass (1 smallest .. 10 largest): how a Tätort or Bebyggelse
# name is printed on the 1:50 000 map, which follows the size of the place.
TOPOGRAFI_TATORT_CITY_MIN_CLASS = 9
TOPOGRAFI_BEBYGGELSE_VILLAGE_MIN_CLASS = 4
# Below this a Bebyggelse name is a farm or a croft (size class 2): the
# urban generic label, as Everon names its farms.
TOPOGRAFI_BEBYGGELSE_SETTLEMENT_MIN_CLASS = 3
TOPOGRAFI_HYDRO_MAJOR_MIN_CLASS = 6

# Swedish name endings and what they name. Longest ending first wins.
TOPOGRAFI_SUFFIX_KINDS: dict[str, str] = {
    # hills
    "berget": "hill", "berg": "hill", "backen": "hill", "backarna": "hill",
    "höjden": "hill", "kullen": "hill", "kulle": "hill", "toppen": "hill",
    "klinten": "hill", "knallen": "hill", "hammaren": "hill", "fjället": "hill",
    "åsen": "ridge", "åsarna": "ridge",
    # islands
    "ön": "island", "öarna": "island", "holmen": "island", "holmarna": "island",
    "skäret": "island", "skären": "island", "grundet": "local",
    # points and capes
    "udden": "local", "näset": "local", "huvudet": "local",
    # sea
    "fjärden": "sea", "sundet": "sea", "viken": "sea", "bukten": "sea",
    "havet": "sea_major",
}

# --- Named stones (owner answer 5 on #510, 2026-12-15) ------------------------
#
# A gazetteer's name of a single stone ("Jättestenen", "Storstenen") is no map
# name: the record gets kind "stone" and the generator puts a large rock group
# there (config.stones, rock groups). By type where the gazetteer has one
# (Kartverket "Stein", NLS placeType 1030105 "Kivi", checked live
# 2026-12-15: Karhunkivi, Linnakivi, Sikakivi, ...); by the name where it has
# none (Topografi 50 text, OSM place=locality).
#
# Topografi 50 (measured 2026-12-15, the owner's text_sverige.gpkg): names
# ending -stenen / -stenarna are Terrängnamn (105 + 67), Kulturhistorisk
# lämning (26 + 8: Jättastenen, Tingsstenen, Trollstenen; monuments, left
# out) and Skyddad natur (1). Bare "-sten" is mostly farms (Bebyggelse: Klockesten), lakes
# (Hydrografi: Visten) and rune stones (Upplysningstext: Runsten): left out.
# Kulturhistorisk lämning is left out: those are monuments (rune stones,
# standing stones, Tingsstenen), not granite boulders (coordinator review of
# #514).
TOPOGRAFI_STONE_CATEGORIES: frozenset[str] = frozenset({"Terrängnamn", "Skyddad natur"})
# The last word of the name, casefolded, ends with one of these: the definite
# forms of "stone" (Swedish, Danish, Norwegian), Finnish/Estonian "kivi",
# German "Findling" and its folk names, Dutch "zwerfsteen".
STONE_NAME_ENDINGS: tuple[str, ...] = (
    "stenen", "stenarna", "stenene",
    "steinen", "steinane", "steinan", "steinene",
    "kivi",
    "findling", "teufelsstein", "hünenstein", "riesenstein",
    "zwerfsteen",
)
# Never a name with a word starting with one of these: rune stones and
# standing stones (Runstenen, Bautastenen, Runestein, riimukivi), monuments.
STONE_NAME_MONUMENT_PREFIXES: tuple[str, ...] = (
    "runsten", "runstein", "runestein", "runesten", "bauta", "riimukivi", "menhir",
)
# Or a word of the name is one of these: Polish "głaz", Czech/Slovak
# "balvan", Latvian "akmens", Lithuanian "akmuo", English "boulder".
STONE_NAME_WORDS: frozenset[str] = frozenset({
    "głaz", "glaz", "balvan", "akmens", "akmuo", "boulder",
})

# --- Norway: Kartverket Stedsnavn (CC BY 4.0, no key) -----------------------------

KARTVERKET_STEDSNAVN_URL = "https://api.kartverket.no/stedsnavn/v1/punkt"
# The API answers a point and a radius, nothing else, at most 5000 m.
KARTVERKET_RADIUS_M = 5000
KARTVERKET_PAGE_SIZE = 500
KARTVERKET_MAX_PAGES = 10   # the API returns at most 5000 hits per query
KARTVERKET_MAX_QUERIES = 64
# navneobjekttype (as the API names it) -> kind
KARTVERKET_TYPE_KINDS: dict[str, str] = {
    "By": "city", "Tettsted": "town", "Bydel": "settlement",
    "Tettbebyggelse": "village", "Grend": "settlement", "Bygdelag (bygd)": "settlement",
    "Gard": "farm", "Bruk": "farm", "Seter/støl": "farm",
    "Fjell": "hill", "Topp": "hill", "Haug": "hill", "Høyde": "hill", "Berg": "hill",
    "Ås": "ridge", "Rygg": "ridge", "Hei": "major",
    "Innsjø": "lake", "Vann": "lake", "Tjern": "lake",
    "Fjord": "sea_major", "Vik i sjø": "sea", "Våg i sjø": "sea", "Sund i sjø": "sea",
    "Vik": "lake",
    "Nes i sjø": "local", "Nes": "local", "Halvøy i sjø": "local", "Halvøy": "local",
    "Øy i sjø": "island", "Øy": "island", "Holme i sjø": "island", "Holme": "island",
    "Øygruppe i sjø": "major",
    "Skog": "local", "Myr": "local", "Dal": "local", "Li": "local", "Mo": "local",
    "Slette": "local", "Eng": "local",
    # A single named stone: a rock group, not a map name.
    "Stein": "stone",
}

# --- Finland: NLS geographic names (CC BY 4.0, free key NLS_FINLAND_API_KEY) ------

NLS_PLACENAMES_URL = (
    "https://avoin-paikkatieto.maanmittauslaitos.fi/geographic-names/features/v1/"
    "collections/placenames_simple/items"
)
NLS_PAGE_SIZE = 1000
NLS_MAX_PAGES = 20
# The languages whose spelling is printed, in order (Finnish, then Swedish).
NLS_LANGUAGES: tuple[str, ...] = ("fin", "swe")
# A place on one of these territories (raw Natural Earth code, see
# COUNTRY_ALIASES) takes its name in this order instead. Åland is
# Swedish-speaking: "Mariehamn", not "Maarianhamina" (#644). Decided per place,
# so a map over Åland and the mainland gets Swedish names only on Åland.
NLS_TERRITORY_LANGUAGES: dict[str, tuple[str, ...]] = {
    "AX": ("swe", "fin"),
}
# placeType -> kind (Paikannimirekisterin paikkaluokitus, 2022).
NLS_TYPE_KINDS: dict[int, str] = {
    3010105: "town", 3020105: "settlement", 3010110: "village", 3030105: "farm",
    1010210: "hill", 1010205: "major",
    2010210: "lake", 2010205: "lake_major",
    2010110: "sea", 2010215: "lake",
    1010120: "local", 1010125: "local",
    1010110: "island", 1010105: "major",
    1020105: "local", 1020205: "local", 1020305: "local", 1020405: "local",
    1010305: "local",
    # "Kivi": a single named stone, a rock group, not a map name.
    1030105: "stone",
}
# scaleRelevance at or above this: printed on a 1:250 000 map, so a major
# place of its kind (a large lake, a town rather than a village).
NLS_MAJOR_SCALE = 250_000

# --- Which source a country gets ---------------------------------------------------

# A national source replaces OSM's names when it answers with at least one;
# anything else (no file, no key, a failure, nothing in the box) falls back
# to OSM. Denmark: Dataforsyningen's names service (stednavne2) needs a
# token since its move on 2026-11-30, not integrated; OSM.
NATIONAL_PLACE_SOURCES: dict[str, str] = {
    "SE": "topografi50",
    "NO": "kartverket",
    "FI": "nls",
}

PLACE_SOURCE_ATTRIBUTION: dict[str, str] = {
    "osm": "© OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)",
    "topografi50": "Lantmäteriet, Topografi 50 (CC0)",
    "kartverket": "© Kartverket, Stedsnavn (CC BY 4.0)",
    "nls": "© National Land Survey of Finland, Geographic names (CC BY 4.0)",
}
