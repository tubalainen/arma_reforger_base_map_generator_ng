"""What OpenStreetMap calls a building -> the building type the generator uses (#880).

``config.buildings`` has the rows ``building type -> category -> prefab``. OSM
has thousands of ``building=*`` values, and most of the world's buildings are
``building=yes`` with their use in another tag. This module turns both into
one of the types that has a row, so the size ladders, the yards, the street
lights and the gardens, which all read the type, need no list of spellings.

Every value used at least 1 000 times worldwide (taginfo, 2026-12-29; the
snapshot is tests/fixtures/osm_building_values.json) has a decision here or in
``BUILDING_TYPE_CATEGORY``, held by tests/test_building_types_880.py:

* a row of its own (``config.buildings``);
* ``BUILDING_TYPE_ALIASES``: another word for a type that has one;
* ``BUILDING_SKIP_REASONS``: no building is placed, and why;
* ``BUILDING_GENERIC_ON_PURPOSE``: sized as ``building=yes``, and why.

Constants and pure functions only; imports nothing from ``config.buildings``.
"""

from __future__ import annotations

import re


def _words(target: str, values: str) -> dict[str, str]:
    return dict.fromkeys(values.split(), target)


# Another word for a type that has a row. Keys are in ``normalise_value``'s
# form: lower case, words joined by ``_``.
BUILDING_TYPE_ALIASES: dict[str, str] = {
    # --- dwellings
    **_words("house", "gatehouse dwelling_house dwelling residence villa manor_house townhouse_detached "
                      "presbytery parsonage rectory vicarage parish houses family_house"),
    **_words("detached", "detached_house single_family_house tiny_house"),
    **_words("semidetached_house", "semi semi_detached semidetached duplex double_house twin_house "
                                   "semidetached_bungalow maisonette tridetached_house"),
    **_words("terrace", "terraced_house terraced townhouse townhome row_house mews back_to_back "
                        "link_detached"),
    **_words("bungalow", "bunglows bungalows"),
    **_words("cabin", "cottage chalet summer_cottage summer_house summerhouse holiday_home "
                      "holiday_house lodge log_cabin shieling_hut"),
    **_words("farm", "farmhouse farm_house"),
    **_words("apartments", "flats flat apartment condominium tower_block tulou officetel unit block "
                           "residential_block housing_colony"),
    **_words("dormitory", "hall_of_residence student_housing student_residence"),
    # --- sheds and other small structures
    **_words("shed", "ger ail yurt tent static_tent tipi trullo pajaru beach_hut beach_cabin container "
                     "containers kitchen sheds shack garden_house garden_hut garden_shed garbage_shed "
                     "trash_shed bicycle_shed tool_shed woodshed cot bathroom sauna storage_locker "
                     "poolhouse doghouse kennel playhouse porta_potties changing_rooms"),
    **_words("outbuilding", "annexe annex coachhouse carriage_shed guardhouse security_booth "
                            "security checkpoint toll_booth reception wine_cellar cellar wine_press_house "
                            "bakehouse dovecote windmill watermill mill smithy lavoir kiln gauge_house"),
    **_words("garages", "car_repair car_wash car_port_row"),
    **_words("carport", "car_port"),
    **_words("toilets", "toilet restroom latrine outhouse sanitary"),
    # --- the farm
    **_words("cowshed", "livestock poultry_house chicken_coop chicken_shed henhouse mink_shed goat_shed "
                        "sheepfold pigsty piggery pig_house cafo aviary"),
    **_words("stable", "stables horsewalker kraal"),
    **_words("barn", "granary hay_barn barchessa quonset_hut romney"),
    **_words("farm_auxiliary", "agricultural agricultural_building farm_auxilliary agricutural "
                               "farm_building farm_shed hayrack drying_shed"),
    # --- works, stores, technical
    **_words("industrial", "works workshop brewery sawmill power_plant"),
    **_words("factory", "manufactory"),
    **_words("warehouse", "storage storage_rental self_storage depot storage_tunnel data_center data_centre "
                          "bus_garage"),
    **_words("service", "power power_substation substation sub_station transformer transformer_house "
                        "transformer_kiosk electricity utility utilities tech_cab pumping_station "
                        "pump_house signal_box street_cabinet telephone_exchange central_office "
                        "heat_station ventilation_shaft ventilation_kiosk air_shaft mechanical_lifts "
                        "railway"),
    # --- round and tall ones: services.landmarks puts the object there
    **_words("storage_tank", "digester gasometer tank water_tank storage_tanks fuel_tank gas_tank"),
    **_words("silo", "silos grain_silo"),
    **_words("tower", "watchtower fire_lookout lifeguard_tower clock_tower cooling_tower "
                      "observation_tower water_tower lighthouse chimney"),
    # --- public
    **_words("school", "education educational classroom portable_classroom music_school"),
    **_words("kindergarten", "childcare nursery"),
    **_words("hospital", "sanatorium"),
    **_words("clinic", "healthcare health medical policlinic polyclinic health_post doctor dentist "
                       "veterinary laboratory"),
    **_words("government", "government_office administrative village_office subdistrict_office "
                           "community_group_office embassy official customs"),
    **_words("public", "public_building museum theatre theater cinema cultural auditorium "
                       "exhibition_hall castle palace manor mansion fort heritage hall "
                       "conference_centre research observatory amenity"),
    **_words("civic", "social_facility social_care nursing_home retirement_home funeral_hall "
                      "crematorium mortuary community pavilion"),
    **_words("community_centre", "clubhouse club_house club parish_hall church_hall village_hall "
                                 "youth_centre events_venue"),
    **_words("fire_station", "ambulance_station rescue_station"),
    **_words("police", "police_station"),
    **_words("prison", "jail"),
    **_words("train_station", "transportation station railway_station bus_station public_transport "
                              "airport airport_terminal ferry_terminal"),
    **_words("sports_hall", "riding_hall gymnasium gym sport sports sport_hall leisure recreation "
                            "recreational swimming_pool swimming_hall ice_rink bath air_supported"),
    # --- worship. A place of worship that is not Christian is ``religious``.
    **_words("church", "parish_church"),
    **_words("cathedral", "basilica"),
    **_words("chapel", "wayside_chapel wayside_shrine bell_tower campanile oratory"),
    **_words("religious", "mosque temple synagogue shrine pagoda stupa gurdwara musalla monastery "
                          "convent cloister kingdom_hall lieudeculte religious_building "
                          "place_of_worship sanctuary"),
    **_words("tomb", "mausoleum columbarium ossuary crypt"),
    # --- trade
    **_words("retail", "shop store stores mall marketplace market strip_mall shopping "
                       "shopping_centre convenience bakery wholesale country_store pharmacy "
                       "petrol_station gas_station fuel"),
    **_words("commercial", "bank mixed_use mixed shophouse business company services"),
    **_words("office", "office_building offices"),
    **_words("hotel", "motel hostel guest_house inn"),
    **_words("pub", "bar"),
    **_words("restaurant", "cafe canteen fast_food"),
    # --- military
    **_words("barracks", "barrack"),
    **_words("bunker", "pillbox dugout blockhouse"),
    # --- parking in several storeys
    **_words("parking", "parking_garage multi_storey_parking garage_multi"),
    # --- open roofs
    **_words("roof", "canopy shelter gazebo marquee palapa bandstand pergola arbor bus_shelter "
                     "picnic_shelter bicycle_parking cover umbrella"),
    # --- no longer or not yet a building
    **_words("ruins", "ruin collapsed destroyed demolished razed derelict"),
    **_words("proposed", "planned foundation basement foundaction"),
    **_words("construction", "under_construction constructions incomplete costruction"),
    # --- glass and plastic houses
    **_words("greenhouse", "glasshouse greenhouse_horticulture polytunnel serre hothouse"),
    # --- seats round a pitch
    **_words("grandstand", "stands bleachers tribune"),
    # --- afloat
    **_words("houseboat", "ship boat riverboat"),
    # --- a part of a building, or a structure that is none
    **_words("building_part", "conservatory veranda balcony porch deck patio elevator elevator_housing "
                              "staircase stairs steps stairwell entrance parking_entrance corridor "
                              "passage window wall column pillar gate portal"),
    **_words("structure", "bridge dam viaduct skywalk walkway platform pier weir barrier fence "
                          "city_wall arch city_gate triumphal_arch monument tunnel ramp path pedestal "
                          "stage tree_house"),
    **_words("slurry_tank", "reservoir basin reservoir_covered"),
    "mobile_home": "static_caravan",
    "caravan": "static_caravan",
    "trailer": "static_caravan",
    "park_home": "static_caravan",
}

# Rows for the types that had none. The categories and their prefabs are
# ``config.buildings``'s; nothing here is a new prefab.
BUILDING_TYPE_ROWS: dict[str, str] = {
    "dormitory": "Building_Apartments",
    # Farm buildings from a hen-house to a machine hall: the outbuilding
    # ladder, which a map with Swedish Objects already used. One Shed_01
    # (9.6 m2) stood for them all, 2.4 million worldwide.
    "farm_auxiliary": "Building_Outbuilding",
    "manufacture": "Building_Industrial",
    "factory": "Building_Industrial",
    # A closed hall by shape; a small one is sized as building=yes.
    "parking": "Building_Hall",
    # Never a house.
    "toilets": "Building_Outbuilding",
    "tomb": "Building_Outbuilding",
    "tower": "Building_Service",
    "silo": "Building_Service",
    "storage_tank": "Building_Service",
    # The base game has churches only. A mosque, a temple or a synagogue is
    # the municipal office, as the owner chose for a Swedish Samfund building
    # that is no church (config.lm_buildings).
    "religious": "Building_Civic",
    "pub": "Building_Commercial",
    "restaurant": "Building_Commercial",
}

# No farm building stands for these, though the ladder their row names holds a
# barn: over the garage's size they are sized as a works (a garage, an
# office, a closed hall). ``config.buildings.not_a_farm_category``.
BUILDING_NEVER_A_BARN = frozenset({"toilets", "parking", "tower", "silo", "storage_tank"})

# No building is placed for these. ``roof`` and ``carport`` are
# ``BUILDING_SKIP_TYPES`` of config.buildings (#564).
BUILDING_SKIP_REASONS: dict[str, str] = {
    "greenhouse": "glass or plastic; as a large generic building it was a cowshed. The base "
                  "game's Greenhouse_01 (3.8 x 4.2 m) has no measured floor yet",
    "ruins": "no whole house stands there; the base game's ruins have no measured floor yet",
    "proposed": "not built",
    "no": "the mapper says there is no building",
    "grandstand": "an open stand; the base game has none",
    "stadium": "its outline holds the pitch: a hall would stand on it",
    "houseboat": "afloat; no building stands in water (#622)",
    "building_part": "a part of a building that is mapped on its own",
    "structure": "not a building (a bridge, a wall, a platform)",
    "slurry_tank": "an open or buried basin",
}

# Sized as ``building=yes``: shed, village house, town house, large stock.
BUILDING_GENERIC_ON_PURPOSE: dict[str, str] = {
    "yes": "no detail",
    "static_caravan": "about 40 m2; the base game's PortableCabin_E_01 has no measured floor yet",
    "stilt_house": "no house on stilts; a house by size",
    "construction": "often finished since it was mapped; construction=* says what it becomes",
    "abandoned": "still standing, use unknown",
    "damaged": "still standing, use unknown",
    "historic": "says its age, not its use",
    "other": "no detail",
    "maybe": "no detail",
}

# --- building=yes: the use is in another tag ------------------------------------
# (key, value) -> type, tried in this order after the airfield and military
# tags. ``*`` is any value but ``no``. The amenity, leisure, hotel, shop and
# office rows of #388, #413, #564 and #578 come first and are unchanged.
_AMENITY = {
    "school": "school", "kindergarten": "kindergarten", "college": "college",
    "university": "university", "hospital": "hospital", "townhall": "townhall",
    "fire_station": "fire_station", "police": "police", "prison": "prison",
    "courthouse": "courthouse", "library": "library", "community_centre": "community_centre",
    "post_office": "post_office", "clinic": "clinic", "doctors": "doctors",
}
_AMENITY_MORE = {
    "childcare": "kindergarten", "music_school": "school", "language_school": "school",
    "driving_school": "school", "training": "school", "research_institute": "university",
    "dentist": "clinic", "veterinary": "clinic", "social_facility": "civic",
    "nursing_home": "civic", "social_centre": "community_centre", "events_venue": "community_centre",
    "public_building": "public", "theatre": "public", "cinema": "public", "arts_centre": "public",
    "conference_centre": "public", "exhibition_centre": "public", "casino": "public",
    "ranger_station": "public", "monastery": "religious", "crematorium": "civic",
    "funeral_hall": "civic", "mortuary": "civic", "public_bath": "sports_hall",
    "bank": "commercial", "marketplace": "retail", "fuel": "retail", "nightclub": "commercial",
    "food_court": "commercial", "studio": "commercial", "internet_cafe": "commercial",
    "bureau_de_change": "commercial", "money_transfer": "commercial", "car_rental": "commercial",
    "biergarten": "pub", "canteen": "restaurant",
    "bus_station": "train_station", "ferry_terminal": "train_station",
    "toilets": "toilets", "shower": "toilets", "car_wash": "garages", "vehicle_inspection": "garages",
    "parking": "parking", "bicycle_parking": "roof", "recycling": "outbuilding",
    "embassy": "government", "customs": "government", "animal_boarding": "stable",
    "stables": "stable", "kitchen": "shed",
}
_LEISURE = {
    "sports_hall": "sports_hall", "sports_centre": "sports_hall", "ice_rink": "sports_hall",
    "swimming_pool": "sports_hall", "water_park": "sports_hall",
}
_LEISURE_MORE = {
    "fitness_centre": "sports_hall", "horse_riding": "sports_hall", "bowling_alley": "sports_hall",
    "indoor_play": "sports_hall", "stadium": "stadium", "bandstand": "roof", "sauna": "shed",
    "dance": "community_centre", "adult_gaming_centre": "commercial",
    "amusement_arcade": "commercial", "social_club": "community_centre",
    "beach_resort": "hotel",
}
_TOURISM = {
    "motel": "hotel", "hostel": "hotel", "guest_house": "house", "apartment": "apartments",
    "chalet": "cabin", "alpine_hut": "hut", "wilderness_hut": "hut", "museum": "public",
    "gallery": "public", "aquarium": "public",
}
_MAN_MADE = {
    "works": "industrial", "water_works": "industrial", "wastewater_plant": "industrial",
    "storage_tank": "storage_tank", "gasometer": "storage_tank", "silo": "silo",
    "tower": "tower", "water_tower": "tower", "communications_tower": "tower",
    "cooling_tower": "tower", "lighthouse": "tower", "chimney": "tower",
    "pumping_station": "service", "street_cabinet": "service", "telephone_exchange": "service",
    "monitoring_station": "service", "windmill": "outbuilding", "watermill": "outbuilding",
    "kiln": "outbuilding", "reservoir_covered": "slurry_tank", "bunker_silo": "slurry_tank",
    "bridge": "structure",
}
_HISTORIC = {
    "castle": "public", "manor": "public", "palace": "public", "fort": "public",
    "monastery": "religious", "church": "church", "chapel": "chapel",
    "wayside_shrine": "chapel", "tomb": "tomb", "tower": "tower", "city_gate": "structure",
    "farm": "farm", "bunker": "bunker",
}
_BUILDING_USE = {
    "residential": "residential", "apartments": "apartments", "commercial": "commercial",
    "retail": "retail", "industrial": "industrial", "office": "office", "public": "public",
    "government": "government", "school": "school", "education": "school",
    "agricultural": "farm_auxiliary", "farm": "farm_auxiliary", "warehouse": "warehouse",
    "storage": "warehouse", "garage": "garage", "religious": "religious", "hotel": "hotel",
}
_FIRST: tuple[tuple[str, dict[str, str]], ...] = (("amenity", _AMENITY), ("leisure", _LEISURE))
_THEN: tuple[tuple[str, dict[str, str]], ...] = (
    ("amenity", _AMENITY_MORE),
    ("office", {"government": "government", "diplomatic": "government", "*": "office"}),
    ("tourism", _TOURISM),
    ("leisure", _LEISURE_MORE),
    ("healthcare", {"hospital": "hospital", "*": "clinic"}),
    ("emergency", {"ambulance_station": "fire_station", "mountain_rescue": "fire_station",
                   "water_rescue": "fire_station", "fire_service": "fire_station"}),
    ("railway", {"station": "train_station", "halt": "train_station", "signal_box": "service",
                 "workshop": "industrial", "engine_shed": "warehouse"}),
    ("public_transport", {"station": "train_station"}),
    ("power", {"substation": "service", "transformer": "service", "plant": "industrial"}),
    ("man_made", _MAN_MADE),
    ("historic", _HISTORIC),
    ("craft", {"sawmill": "industrial", "brewery": "industrial", "winery": "industrial",
               "distillery": "industrial", "*": "commercial"}),
    ("industrial", {"warehouse": "warehouse", "*": "industrial"}),
    ("building:use", _BUILDING_USE),
)
# A shop on building=yes that is more a store room than a shop.
_SHOP_STORES = {"storage_rental": "warehouse"}
# A public building that says no more than that takes these from its amenity.
_VAGUE_PUBLIC = frozenset({"public", "civic"})
# ``amenity=shelter`` with walls: a hut in the wild, or not told. The other
# shelter types (at a bus stop, over a picnic table) are roofs on posts.
_SHELTER_OPEN = frozenset({"public_transport", "picnic_shelter", "gazebo", "sun_shelter", "canopy",
                           "pavilion", "parclose", "changing_rooms_open"})
# Christian places of worship are churches, and so is one whose religion
# nobody told (as before #880).
_CHURCH_RELIGIONS = frozenset({"", "christian"})
# Generators that sit on a building or beside it and say nothing of its use.
_GENERATOR_NOT_A_HOUSE_USE = frozenset({"", "solar", "wind"})

_SPLIT = re.compile(r"[;,]")
_JOIN = re.compile(r"[\s\-_]+")


def normalise_value(value: object) -> str:
    """One ``building=*`` value in the tables' form; of several
    (``yes;house``) the first that is more than ``yes``."""
    parts = [_JOIN.sub("_", p.strip().lower()).strip("_") for p in _SPLIT.split(str(value or ""))]
    parts = [p for p in parts if p]
    return next((p for p in parts if p != "yes"), "yes")


def canonical_type(value: object) -> str:
    """The type of a ``building=*`` value: its alias, else itself."""
    value = normalise_value(value)
    return BUILDING_TYPE_ALIASES.get(value, value)


def _lookup(tags: dict, table: tuple[tuple[str, dict[str, str]], ...]) -> str | None:
    for key, values in table:
        value = str(tags.get(key) or "").strip().lower()
        if not value or value == "no":
            continue
        found = values.get(value) or values.get("*")
        if found:
            return found
    return None


def _worship(tags: dict) -> str:
    religion = str(tags.get("religion") or "").strip().lower()
    return "church" if religion in _CHURCH_RELIGIONS else "religious"


def _use_of_yes(tags: dict, shop_amenities) -> str:
    """The type of ``building=yes`` from the outline's other tags."""
    amenity = str(tags.get("amenity") or "")
    if tags.get("military") in ("barracks", "bunker"):
        return tags["military"]
    if amenity == "place_of_worship":
        return _worship(tags)
    found = _lookup(tags, _FIRST)
    if found:
        return found
    if amenity in shop_amenities:
        return "commercial"            # #578: its shop group chooses the model
    if tags.get("tourism") == "hotel":
        return "hotel"
    shop = str(tags.get("shop") or "")
    if shop and shop not in ("no", "vacant"):
        return _SHOP_STORES.get(shop, "commercial")
    if amenity == "shelter":
        return "roof" if tags.get("shelter_type") in _SHELTER_OPEN else "shed"
    if tags.get("tower:type") == "pagoda":
        return "religious"
    if tags.get("man_made") == "tower" and tags.get("tower:type") in ("bell_tower", "campanile"):
        return "chapel"
    found = _lookup(tags, _THEN)
    if found:
        return found
    if (tags.get("power") == "generator"
            and str(tags.get("generator:source") or "") not in _GENERATOR_NOT_A_HOUSE_USE):
        return "service"
    return "yes"


def building_type_of(tags: dict, shop_amenities=()) -> str:
    """The building type of an OSM outline from all its tags (#880).

    ``shop_amenities``: the amenities that are a shop
    (``config.buildings.SHOP_GROUP_FROM_AMENITY``)."""
    kind = _type_of(tags, shop_amenities)
    # A wayside shrine or a bell tower is a chapel only where it is Christian
    # or nobody told: a shinto one of 2 x 2 m is a small outbuilding.
    if (kind == "chapel" and normalise_value(tags.get("building")) != "chapel"
            and _worship(tags) != "church"):
        return "tomb"
    return kind


def _type_of(tags: dict, shop_amenities) -> str:
    kind = canonical_type(tags.get("building", "yes"))
    if str(tags.get("ruins") or "") == "yes" or tags.get("historic") == "ruins":
        return "ruins"
    if kind == "construction":
        future = canonical_type(tags.get("construction") or "yes")
        # ``construction=yes|minor`` says nothing of what it becomes.
        from config.buildings import BUILDING_TYPE_CATEGORY  # it imports this module

        known = future in set(BUILDING_TYPE_CATEGORY) - {"yes"} or (
            future in BUILDING_SKIP_REASONS and future not in ("no", "proposed"))
        kind = future if known else "construction"
    if kind == "yes":
        return _use_of_yes(tags, shop_amenities)
    if kind == "religious" and normalise_value(tags.get("building")) in (
            "religious", "religious_building", "place_of_worship", "lieudeculte") and (
            str(tags.get("religion") or "").lower() == "christian"):
        return "church"
    if kind in _VAGUE_PUBLIC:
        if tags.get("amenity") == "place_of_worship":
            return _worship(tags)
        return _lookup(tags, (("amenity", _AMENITY),)) or kind
    return kind
