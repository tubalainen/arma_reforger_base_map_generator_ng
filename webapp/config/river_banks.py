"""
River banks (#600): the ground and the plants along the water of streams,
rivers and canals (#569).

Before #600 the wet channel was painted as gravel on its 2 m mask cells with
no fade, and the land cover (grass, crop, forest floor) ran straight up to
it: a hard, canal-like edge both in forest and between crop fields, and not
a reed or a willow along the water.

Measured 2026-12-17 on the base game's own rivers (output/tmp/600 on the dev
host): every R_RiverMedium_01 spline of Everon (25 of its 28 RiverEntity
splines, 11.8 km) and of Arland (one, 0.5 km), from the #480 census.

Surfaces (the dominant surface of every ~1 m terrain sample, decoded from
the islands' TMAT as for #428), by distance from the river's centre line;
the prefab's water is 5 m wide, so the water's edge is at about 2.5 m:

    m from centre   0-1  1-2  2-3  3-4  4-5  5-6  6-8  8-10  40-80
    Everon stony     70   59   39   23   19   14    9     5      5
    Everon Grass_03  10   21   38   49   57   63   67    69     53
    Arland stony     78   54   29   18   18   16   17    18     23
    Arland Grass_03   8   23   40   50   56   61   60    58     54

"Stony" is Pebbles_01/02, Debris_Rock_01, Dirt_01 and Dirt_02. The bed's
stones thin out over about three metres past the water's edge, mixed with
the tall wild grass (Grass_03), which then stands above its background
level along the bank. Vanilla has no straight edge there.

Plants, per hectare by distance from the water's edge (half the prefab's
width from the centre line), excess over the same ground 40-80 m from the
centre line; open ground (fewer than four grown trees within 12 m):

    m              0-1  1-2  2-3  3-4  4-6  6-8  8-10 10-15 15-20
    reed            58   53   39   25   12    9    7     5     4    (-1..0 m: 59)
    bushes          67   76   83   70   75   63   41    29    14
    young trees    -11   14   15   16   24   23   14    11     8
    grown trees      7   17   11   16   11    7    4     1    -1

Inside forest the reeds are gone (under 10 per hectare) and the bushes
stand 35-135 per hectare above the forest's own, 0-10 m from the water.
Reed is b_phragmites_australis (Everon's PG_StreamStones generator mixes it
with beach stones along its streams); the woody plants are grey willow,
hazel and alder above all.
"""

from __future__ import annotations

from config.forest_trees import TreeKind
from config.shrub_lines import EdgeProfile

# Off: the channel is painted and planted as before #600.
RIVER_BANKS_ENABLED = True

# --- Surfaces --------------------------------------------------------------
#
# The gravel bed (#569) keeps full weight under the water and
# RIVER_BED_MARGIN_M past it (grass must not stand up through the water).
# Past that it reaches out a further 0 to RIVER_BED_FRINGE_M, by a smooth
# random field of wavelength RIVER_BANK_NOISE_M along the bank, and fades
# out over RIVER_BED_FADE_M: an irregular edge, not a ruled line.
RIVER_BED_FRINGE_M = 2.0
RIVER_BED_FADE_M = 2.0
# #677: those were measured along vanilla rivers 5 m and more wide; a stream
# 1.5-3 m wide got a grey band two to four times its water's width. Water
# at least RIVER_BED_FULL_WIDTH_M wide (the stretch's median width) gets the
# full fringe and fade; narrower water gets them in proportion, so the
# fringe and fade together reach at most two thirds of the water's width
# past the bed (1.3 m for a 2 m stream). Owner, 2026-12-20: 6 m, the
# standard carved stream since #718, so every such stream keeps vanilla's
# full fringe; only narrower water (the 1.5 m minimum, tapered ends) thins.
RIVER_BED_FULL_WIDTH_M = 6.0
RIVER_BANK_NOISE_M = 12.0
# A second, finer field breaks the edge up at the scale of the mask cells.
RIVER_BANK_DETAIL_M = 4.0
RIVER_BANK_DETAIL_WEIGHT = 0.35

# Then the tall wild grass (Grass_03, the meadow surface): up to
# RIVER_BANK_GRASS_WEIGHT of the ground from the bed's edge out to
# RIVER_BANK_GRASS_M (plus up to RIVER_BANK_GRASS_NOISE_M where the field is
# high), fading over RIVER_BANK_GRASS_FADE_M. It shares the ground with the
# land cover there (the forest floor keeps its share), but a crop field
# stops RIVER_BANK_CROP_FREE_M short of the bed: no wheat to the water.
RIVER_BANK_GRASS_WEIGHT = 0.75
RIVER_BANK_GRASS_M = 6.0
RIVER_BANK_GRASS_NOISE_M = 3.0
RIVER_BANK_GRASS_FADE_M = 3.0
RIVER_BANK_CROP_FREE_M = 4.0

RIVER_BANK_SEED = "river-banks-600"

# --- Plants ----------------------------------------------------------------
#
# The measured profiles, distances from the water's edge. On the owner's
# maps vanilla density read too sparse along roads and ditches (#480, 3x)
# and ponds (2x); the banks are planted at RIVER_BANK_DENSITY_FACTOR times
# what was measured, the measured shape kept.
RIVER_BANK_DENSITY_FACTOR = 3.0

# Land use the #392 edge-band list keeps closed but a river bank opens:
# OSM's residential outline often covers the open meadows a stream runs
# through in a village, and closing it left those banks bare. Houses,
# their surround and every other closed land use stay closed.
RIVER_BANK_OPEN_LAND_USE: tuple[str, ...] = ("residential",)

# Reeds at the water's edge: from RIVER_REED_IN_WATER_M inside the water
# (they stand in the shallows) out over the bank. Open ground only.
RIVER_REED_IN_WATER_M = 0.75
RIVER_REED_MEASURED_BANDS = (
    (0.0, 1.0, 58.0), (1.0, 2.0, 53.0), (2.0, 3.0, 39.0), (3.0, 4.0, 25.0),
    (4.0, 6.0, 12.0), (6.0, 8.0, 9.0),
)
# Reed stands in clumps: a finer grain than the woody line, most of the
# bank empty between them.
RIVER_REED_PROFILE = EdgeProfile(
    bands=tuple((a, b, d * RIVER_BANK_DENSITY_FACTOR) for a, b, d in RIVER_REED_MEASURED_BANDS),
    grain_m=10.0, gap_share=0.65,
)

# Bushes, young and grown trees on open ground, summed per band.
RIVER_BANK_MEASURED_BANDS = (
    (0.5, 1.0, 63.0), (1.0, 2.0, 107.0), (2.0, 3.0, 109.0), (3.0, 4.0, 102.0),
    (4.0, 6.0, 110.0), (6.0, 8.0, 93.0), (8.0, 10.0, 59.0), (10.0, 15.0, 41.0),
    (15.0, 20.0, 21.0),
)
RIVER_BANK_PROFILE = EdgeProfile(
    bands=tuple((a, b, d * RIVER_BANK_DENSITY_FACTOR) for a, b, d in RIVER_BANK_MEASURED_BANDS),
    grain_m=18.0, gap_share=0.6,
)

# Inside a planted forest: the bushes' and young trees' excess there (the
# forest's own grown trees already stand to the bed). Planted like the #487
# forest-road band (``planted_profile``), not scaled: the forest is dense.
RIVER_FOREST_BANK_PROFILE = EdgeProfile(
    bands=(
        (0.5, 1.0, 22.0), (1.0, 2.0, 73.0), (2.0, 3.0, 93.0), (3.0, 4.0, 135.0),
        (4.0, 6.0, 105.0), (6.0, 8.0, 90.0), (8.0, 10.0, 90.0), (10.0, 15.0, 48.0),
    ),
    grain_m=18.0, gap_share=0.6,
)

# What the bank adds, per prefab: its density within 1 m inside to 8 m
# outside the water's edge less its density 40-80 m from the centre line,
# as a share of the whole woody excess; 5th to 95th percentile scale there.
# Everon's static file (the PrefabLibrary paths its prefab table spells);
# Arland's own copies of the same plants are left out. Under 0.8 % left out.
RIVER_REED_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("516D7C7E2AB8D436", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_phragmites_australis_1b.et", 77.5, 0.81, 1.19),
    TreeKind("077C695F02F4312C", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_phragmites_australis_1.et", 22.5, 0.57, 1.19),
)
RIVER_BANK_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("932E56F57F6F0C9A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1w.et", 19.1, 0.77, 1.23),
    TreeKind("79545A04A5051E53", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_0.et", 8.2, 0.78, 1.23),
    TreeKind("CF0A210B7AC7B329", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et", 7.5, 0.67, 1.13),
    TreeKind("D255E35F1D5D8DB4", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_alnus_glutinosa_2f.et", 5.7, 0.82, 1.18),
    TreeKind("A35E15EBC6033C07", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et", 5.4, 0.73, 1.20),
    TreeKind("DA7492F3E6B63251", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et", 5.0, 0.70, 1.15),
    TreeKind("61D918F6575A3231", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_alnus_glutinosa_2s.et", 4.9, 0.82, 1.18),
    TreeKind("2A1012C2B5B4F1FA", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et", 3.9, 0.81, 1.18),
    TreeKind("053196EF2505964A", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_0.et", 3.3, 0.72, 1.29),
    TreeKind("16D3707EA3F8DD41", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_alnus_glutinosa_3s.et", 2.6, 0.81, 1.18),
    TreeKind("B1062DFA6850D829", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_2w.et", 2.6, 0.87, 1.23),
    TreeKind("C8E68C4C6AF159DA", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2sw.et", 2.0, 0.80, 1.20),
    TreeKind("7D5C8883A0DF9D96", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_1f.et", 2.0, 0.66, 1.15),
    TreeKind("5D765B912A33A615", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_salix_fragilis_2s.et", 1.7, 0.77, 1.14),
    TreeKind("5D1A7A4A41161E8A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et", 1.6, 0.83, 1.18),
    TreeKind("B48B7DD4E1C5FE40", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et", 1.5, 0.43, 0.70),
    TreeKind("960EA50FD57CD7D5", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et", 1.4, 0.80, 1.25),
    TreeKind("9C6CE0F73E3AED80", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_1f.et", 1.3, 0.62, 1.15),
    TreeKind("E67DFD8937BD07B1", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2t.et", 1.3, 0.75, 1.17),
    TreeKind("68C5231808D63103", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2f.et", 1.3, 0.73, 1.14),
    TreeKind("9CC816FDA9E08938", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1.et", 1.1, 0.76, 1.17),
    TreeKind("6602D9CC7BFE340D", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_1.et", 1.0, 0.80, 1.15),
)
