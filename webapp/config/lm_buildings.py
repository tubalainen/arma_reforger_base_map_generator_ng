"""Lantmäteriet Byggnader: the building register as the footprint source in Sweden (#397).

Product: *Byggnad Nedladdning, vektor*, ordered on Geotorget for the API user
2026-12-12. STAC collection ``byggnader`` on ``stac-vektor``, one item per
municipality (id = kommunkod), each a zipped GeoPackage on dl1 with one table
``byggnad`` in EPSG:3006, MultiPolygon, updated daily, CC BY 4.0.

Owner's decisions 2026-12-12:
  * LM is the footprint source in Sweden. OSM buildings are used outside
    Sweden on a border map, and everywhere when the LM fetch fails (flagged).
  * LM's purpose wins over an OSM tag.
  * Outbuildings (Komplementbyggnad) get a ladder of their own, shed |
    garage | barn | large stock, so an outbuilding never becomes a house.
  * A Samfund (religious community) building is a church only when its
    name says so or OSM tags it a church; otherwise the municipal office.

The purpose is mapped to an OSM ``building=*`` value, not to a prefab. The
feature extractor's one ``building_type -> category`` table (#388) then picks
the prefab, so Swedish and OSM buildings share one purpose -> prefab table.

Value lists measured on Uppsala (0380, 129 568 buildings) and Knivsta (0330)
2026-12-12: ``objekttypnr`` 2061-2067 and the ``andamal1`` strings below
("Main;Detail"). A value not in these tables is not guessed: it becomes
``yes`` (the generic ladder) and is counted in the stats as unknown.
"""

from __future__ import annotations

import re

LM_BUILDINGS_COLLECTION = "byggnader"
LM_BUILDINGS_TABLE = "byggnad"
LM_BUILDINGS_SRID = 3006

# Columns the fetcher reads. A file without them is not the product we know:
# the run falls back to OSM rather than reading the wrong thing.
LM_BUILDINGS_REQUIRED_COLUMNS = (
    "geometri", "objektidentitet", "objekttypnr", "andamal1", "byggnadsnamn1",
)

# Municipality files are cached on disk by (kommunkod, item `updated`): a new
# daily version replaces the old one. Hidden folder under output/, like the
# Overpass cache, so the job sweep never touches it.
LM_BUILDINGS_CACHE_DIRNAME = ".lm_byggnader_cache"
LM_BUILDINGS_CACHE_MAX_MB = 4096
# Downloads in flight at once (phase 1); failures get one serial retry each.
LM_BUILDINGS_PARALLEL = 3
LM_BUILDINGS_TIMEOUT_S = 300.0

# Footprints smaller than this are bicycle shelters, bin stores and the like
# (Uppsala: 10 % of "Övrig byggnad" is under 4 m²). The smallest building
# prefab, Shed_01, is 9.6 m².
LM_MIN_BUILDING_M2 = 4.0

# objekttypnr -> OSM building value, for the main class.
LM_OBJEKTTYP_BUILDING_TYPE: dict[int, str] = {
    2061: "residential",   # Bostad (detail below decides)
    2062: "industrial",    # Industri
    2063: "public",        # Samhällsfunktion (detail below decides)
    2064: "commercial",    # Verksamhet
    2065: "outbuilding",   # Ekonomibyggnad: farm buildings, median 243 m²
    2066: "outbuilding",   # Komplementbyggnad: sheds, garages, median 30 m²
    2067: "outbuilding",   # Övrig byggnad: pump houses, kiosks, median 19 m²
}

# andamal ("Main;Detail") -> OSM building value, where the detail says more
# than the main class. Keys are the exact strings LM writes.
LM_ANDAMAL_BUILDING_TYPE: dict[str, str] = {
    "Bostad;Småhus friliggande": "detached",
    # #564: a terrace (and a row of linked houses) is laid as a row of
    # houses wall to wall when its box holds more than two of them.
    "Bostad;Småhus kedjehus": "terrace",
    "Bostad;Småhus radhus": "terrace",
    "Bostad;Småhus med flera lägenheter": "residential",
    "Bostad;Flerfamiljshus": "apartments",
    "Bostad;Ospecificerad": "residential",
    "Industri;Ospecificerad": "industrial",
    "Industri;Tillverkning": "industrial",
    "Samhällsfunktion;Skola": "school",
    "Samhällsfunktion;Universitet": "university",
    "Samhällsfunktion;Högskola": "university",
    "Samhällsfunktion;Sjukhus": "hospital",
    "Samhällsfunktion;Vårdcentral": "hospital",
    "Samhällsfunktion;Brandstation": "fire_station",
    "Samhällsfunktion;Kommunhus": "townhall",
    "Samhällsfunktion;Polisstation": "police",          # #564
    "Samhällsfunktion;Kulturbyggnad": "public",
    "Samhällsfunktion;Djursjukhus": "public",
    "Samhällsfunktion;Ospecificerad": "public",
    # #413: sports halls, ice rinks, arenas, riding halls and baths are
    # halls (config.buildings Building_Hall), not cowsheds.
    "Samhällsfunktion;Sporthall": "sports_hall",
    "Samhällsfunktion;Ishall": "sports_hall",
    "Samhällsfunktion;Badhus": "sports_hall",
    "Samhällsfunktion;Multiarena": "sports_hall",
    "Samhällsfunktion;Ridhus": "sports_hall",
    # #564: a station building is a public building (the municipal office).
    "Samhällsfunktion;Järnvägsstation": "train_station",
    "Samhällsfunktion;Busstation": "train_station",       # #880
    # Samfund: see LM_CHURCH_NAME_RE.
    "Samhällsfunktion;Samfund": "public",
    "Verksamhet;": "commercial",
    "Ekonomibyggnad;": "outbuilding",
    "Komplementbyggnad;": "outbuilding",
    "Övrig byggnad;": "outbuilding",
}

# A Samfund building is a church when its name says so ("Domkyrkan",
# "Vaksala kyrka", "Stillhetens kapell"), or when an OSM building over it is
# a church or chapel. Uppsala: 197 Samfund buildings, ~45 named so.
LM_SAMFUND = "Samhällsfunktion;Samfund"
LM_CHURCH_NAME_RE = re.compile(r"kyrk|kapell", re.IGNORECASE)
OSM_CHURCH_TYPES = frozenset({"church", "chapel", "cathedral"})

# #424: Lantmäteriet registers an airfield's hangars as outbuildings
# (Komplementbyggnad) and its terminal as a public building (Karlstad
# Airport); only OSM knows what they are. An OSM building over an LM one
# lends it these types, whatever the LM purpose says.
OSM_AIRFIELD_TYPES = frozenset({"hangar", "terminal", "control_tower"})

# #812: an OSM building=roof is kept for the petrol stations when it shares at
# most this part of the smaller outline with a Lantmäteriet building. A canopy
# is often drawn touching the shop.
OSM_ROOF_MAX_OVERLAP = 0.1
# Lantmäteriet also registers some canopies as business buildings. When the
# two outlines share at least this part of their union they are one thing, and
# it is the roof OSM says it is (measured in Eskilstuna: 0.76 and 0.85).
OSM_ROOF_SAME_OUTLINE = 0.6

# #578: Lantmäteriet's purpose for a shop, a pub or a hotel is Verksamhet
# (business), with no detail; only the OSM outline over it says what it
# sells. It lends these tags (config.buildings.shop_group_of reads them) and
# these building types (as ``osm_building_type``): a kiosk, a hotel or a
# supermarket drawn as such. A business building drawn as building=retail
# becomes retail, the same shop as before, sized by the same rules.
OSM_SHOP_TAGS = ("shop", "amenity", "tourism")
OSM_SHOP_BUILDING_TYPES = frozenset({
    "retail", "supermarket", "kiosk", "hotel", "pub", "restaurant"})
LM_RETAIL_FROM_OSM_TYPES = frozenset({"commercial"})
