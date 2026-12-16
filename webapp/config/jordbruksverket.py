"""
Jordbruksverket (Swedish Board of Agriculture) field data: endpoint, layers and crop groups.

Measured against the live service on 2026-12-12 (issue #394, track G1). Keyless WFS 2.0.0,
GeoServer behind it: ``outputFormat=application/json`` works although the capabilities only
advertise GML, and the GeoJSON is lon/lat whatever CRS is asked for. Licence: the INSPIRE
record for Jordbruksskiften says no restriction on public access but "conditions for access
and use unknown", so the setup guide credits Jordbruksverket and promises nothing more.
"""

SJV_WFS_URL = "https://epub.sjv.se/inspire/inspire/wfs"

# Our name -> WFS typeName. "senaste" = the newest yearly layer (2025 on 2026-12-12).
SJV_LAYERS: dict[str, str] = {
    # Every field block in the block database, with its land type (agoslag).
    "block": "inspire:senaste_arslager_block",
    # Parcels someone applied for support on, with a crop code. Not every block has one.
    "parcel": "inspire:senaste_arslager_skifte",
    # The meadow and pasture inventory (TUVA): semi-natural grassland with a Natura code.
    "meadow": "inspire:HB.Angs-och_betesmarksinventeringen_naturtyper",
}

SJV_TIMEOUT_S = 60.0
# Whole-run ceiling (both phases). 16 x 16 km of parcels took 0.4 s; this only stops a hang.
SJV_WATCHDOG_S = 180.0
# Asked of the server as ``count``. A map holds a few thousand; more than this means the
# answer was cut, and a part is never passed off as the whole (numberMatched is compared).
SJV_MAX_FEATURES = 100_000

# agoslag (block land type), verbatim as the service answers -> our land type.
# Seen south of Uppsala: "Åker", "Bete", "Åkermark - permanent gräsmark",
# "Åkermark - permanenta grödor". Anything else is "unknown" and counted.
SJV_LAND_TYPES: dict[str, str] = {
    "Åker": "arable",
    "Bete": "pasture",
    "Åkermark - permanent gräsmark": "permanent_grass",
    "Åkermark - permanenta grödor": "permanent_crop",
    # Seen on Söderslätt (#394 C2 run): wetland blocks. Not a field.
    "Våtmark": "wetland",
}

# Crop code (grdkod_mar) -> crop group. Codes and names are from Jordbruksverket,
# "Statistikens framställning JO0114 2025", Bilaga 1 "Grödkoder som används av
# kontrollorganen". That is the control bodies' list, not the full support-application list:
# code 74 is in the 2025 data but not in it; "Statistikens framställning JO0104 2025" names it
# Grönsaksodling (köksväxter), with 24 sub-codes in grdkod_und (Pumpa 123, Majs 9 ...).
# A code missing here is "unknown" and counted, never guessed. Ambiguous entries (6, whose
# name is cut off in the source, and the non-crop codes 64, 73, 83, 86-88, 310, 314) are
# left out on purpose.
CROP_GROUPS: dict[str, tuple[int, ...]] = {
    # Höstkorn, Vårkorn, Havre, Höst-/Vårvete, Rågvete, Råg, Majs, Bovete, Spannmålsförsök,
    # Blandsäd, Kanariefrö, Hirs, Stråsäd till grönfoder, Rågvete (vår), Quinoa, Speltvete,
    # Blandsäd (höst), Vete/Råg (flerårigt)
    "cereal": (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 29,
               306, 307, 315, 316, 317),
    # Höst-/Vårraps, Höst-/Vårrybs, Solros, Oljeväxtförsök, Högerukaraps, Vitsenap,
    # Oljerättika, Sojabönor (oljeväxt), Oljelin, Spånadslin, Hampa
    "oilseed": (20, 21, 22, 23, 24, 25, 26, 27, 28, 38, 40, 41, 42),
    # Ärter, Konservärt, Åkerböna, Sötlupiner, Proteingrödsblandningar, Brun böna, Vicker,
    # Kikärter, Sojabönor (foderväxt), Bönor övriga
    "pulse": (30, 31, 32, 33, 34, 35, 36, 37, 39, 43),
    # Row and fodder crops: Potatis, Stärkelsepotatis, Sockerbetor, Foderbetor, Fodermärgkål,
    # Cikoria, Färskpotatis
    "row_crop": (45, 46, 47, 48, 300, 303, 311),
    # Vall on arable land: Slåtter- och betesvall (49, 50), Slåttervall (kontrakt),
    # Gräsfrövall, Klöverfrövall, Energigräs, Grönfoder, Gröngödsling, Westerwoldiskt rajgräs,
    # Lusern, Gräsmatteodling, Sötväppling
    "ley": (49, 50, 57, 58, 59, 62, 63, 80, 81, 301, 302, 304, 308),
    # Träda, Anpassade skyddszoner, Skyddszon mot vattenområden, Blommande åker och fältkanter
    "fallow": (60, 66, 77, 318),
    # Betesmark (ej åker), Skogsbete, Fäbodbete, Alvarbete, Mosaikbetesmarker,
    # Gräsfattiga marker, Betesmark och slåtteräng under restaurering
    "pasture": (52, 54, 55, 56, 61, 89, 90, 95),
    # Slåtteräng (ej åker)
    "meadow": (53,),
    # Salix, Poppel, Hybridasp
    "energy_wood": (65, 67, 68),
    # Jordgubbar, bär, frukt
    "orchard": (700, 710, 711, 712, 713, 714, 715, 716, 717, 720, 721, 722, 723),
    # Humle, Tobak, Sparris, Övriga trädgårdsväxter, Morot, Lök, Vitkål, Sallad, Gurka,
    # Rödbetor, Pepparrot, Kryddväxter, Blommor
    # 74 Grönsaksodling (köksväxter), from JO0104 2025.
    "horticulture": (74, 305, 309, 312, 730, 731, 732, 733, 734, 735, 736, 737, 738, 739),
    # Not a field: 82 Våtmark, a wetland applied for in the same register (Söderslätt had 6).
    # Like a Våtmark block it claims no ground (NON_FIELD_GROUPS).
    "wetland": (82,),
}

# Groups the base game can only show as grass (two field materials, then grass): what C2 needs.
GRASS_CROP_GROUPS = frozenset({"ley", "fallow", "pasture", "meadow"})

CROP_GROUP_BY_CODE: dict[int, str] = {
    code: group for group, codes in CROP_GROUPS.items() for code in codes
}

# --- C2: what each group paints (owner, 2026-12-12) --------------------------------------
# Two field materials and grass: Crop_Field_01 ("crop") for cereal, oilseed and pulses,
# Crop_Field_02 ("row_crop") for row crops, horticulture, orchards and energy wood, and the
# base grass (Grass_02 since #428) for ley, fallow, pasture and meadow. A crop code that is not in the
# list ("unknown") paints the generic field, crop, and is counted in metadata.json.
ROW_CROP_GROUPS = frozenset({"row_crop", "horticulture", "orchard", "energy_wood"})

# Field-block land type (ägoslag) -> class, for the parts of a block no parcel covers.
# Permanent crops are orchards and berries, so row_crop. A wetland block or one whose land
# type is unknown ("Okänt" on Söderslätt) claims nothing: Marktäcke/Hydrografi say what is
# there, and nothing is guessed into a field.
BLOCK_LAND_CLASS: dict[str, str | None] = {
    "arable": "crop",
    "permanent_crop": "row_crop",
    "pasture": "grass",
    "permanent_grass": "grass",
    "wetland": None,
    "unknown": None,
}

FIELD_CLASSES = ("crop", "row_crop", "grass")
# Precedence, most specific first: a crop parcel, then its field block. The meadow and
# pasture inventory (TUVA) is semi-natural grassland and ranks as a block. Anything SJV
# does not cover keeps what Marktäcke or OSM says.
FIELD_LEVELS = ("parcel", "block")


def field_type(level: str, field_class: str) -> str:
    """The ``type`` of a field feature, e.g. ``sjv_parcel_row_crop``."""
    return f"sjv_{level}_{field_class}"


FIELD_TYPES: frozenset[str] = frozenset(
    field_type(level, cls) for level in FIELD_LEVELS for cls in FIELD_CLASSES
)


# Groups that are no field at all: the parcel paints nothing and claims no ground.
NON_FIELD_GROUPS = frozenset({"wetland"})


def parcel_class(group: str) -> str | None:
    """``crop``, ``row_crop`` or ``grass`` for a crop group, ``None`` for a group that is no
    field (``NON_FIELD_GROUPS``); unknown is the generic field."""
    if group in NON_FIELD_GROUPS:
        return None
    if group in GRASS_CROP_GROUPS:
        return "grass"
    if group in ROW_CROP_GROUPS:
        return "row_crop"
    return "crop"


# #449 (owner, 2026-12-13): meadow (slåtteräng) and ley, the hay fields, are tall grass:
# the fell surface, MountainGrass_01 (#543; was the meadow surface, Grass_03). Pasture, the grazed grass, keeps the base (Grass_02).
# Fallow and the meadow inventory (TUVA, mostly pasture) keep the base too.
TALL_GRASS_CROP_GROUPS = frozenset({"ley", "meadow"})
