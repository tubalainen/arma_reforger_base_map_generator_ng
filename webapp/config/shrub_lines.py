"""
Shrub lines along roads, ponds, railways and power-line poles (#480).

Open ground in a generated map ran straight to the road, the pond and the
track with nothing on it (the owner's E2E of v1.40.0 on SE_59N_13E). Vanilla
does not: bushes and young trees gather along its edges. Every number here
was measured on the base game's own islands, never guessed; the owner chose
vanilla density, not more (2026-12-14).

How it was measured (output/tmp/480 on the dev host): every static object of
Everon (worlds/Eden/Eden.wst, 1.11 M objects, read headless as for #392) and
every vegetation entity of Arland (a read-only Workbench dump), against the
islands' road centre lines (RoadEntity points and widths), lake outlines and
power poles. Only open ground counts: not forest (or within 15 m of it), not
the coast, not within 40 m of a garden crop or an orchard tree (a village).
Densities are bushes plus young trees (growth stage 0 or 1) per hectare, by
distance from the edge; the "excess" is that minus the same ground's density
30 to 40 m away, which is what the edge adds. The control (every road moved
200 m) is flat: 26 to 40 per hectare in every band.

Vanilla writes none of this as a generator: Everon's are baked single
objects in the static file, and Arland's 120 667 vegetation entities all
stand alone, with no generator over them (the #480 census; contract
§11.58). So they are written as single trees, like the #392 forest-edge
shrubs.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.forest_trees import TreeKind

# Off: no shrub lines anywhere (the map is as before #480).
SHRUB_LINES_ENABLED = True


@dataclass(frozen=True)
class EdgeProfile:
    """How many shrubs stand at each distance outside an edge.

    ``bands`` are ``(from_m, to_m, per_ha)``: the excess density between
    those distances from the edge, per hectare of that ground. The line is
    then broken into clumps and gaps by a smooth random field of grain
    ``grain_m`` that leaves ``gap_share`` of it empty (the count is kept).
    """
    bands: tuple[tuple[float, float, float], ...]
    grain_m: float
    gap_share: float

    @property
    def reach_m(self) -> float:
        return max(b[1] for b in self.bands)

    @property
    def per_100m(self) -> float:
        """Shrubs per 100 m of edge, on one side."""
        return sum((b - a) * d for a, b, d in self.bands) / 100.0


# --- Roads ------------------------------------------------------------------
#
# Excess bushes and young trees per hectare by distance from the carriageway
# edge (the generator's width). Eden asphalt (78.6 km of road on open
# ground), Eden dirt roads (135.7 km), Arland dirt roads (26.1 km):
#
#   m        1-2  2-3  3-4  4-5  5-6  6-8  8-10 10-12 12-15 15-20 20-25
#   Eden A    38  100  138  133  109   73   62    38    26    19     8
#   Eden D    30   74   98   91   79   55   36    30    21    12     9
#   Arland D  93  141  170  137  105   70   47    33    22     3    13
#
# 10.8, 7.8 and 10.9 per 100 m of road per side. The profile is their mean.
# Nothing in the first metre (0 to 2 per hectare).
#
# Clumps: windows 10 m along the road, 5 m round a point 4.5 m outside the
# edge, hold 0.83 shrubs on average (Eden asphalt) and 71 % of them none,
# where shrubs scattered at random would leave 43 % empty. Eden dirt 0.72 and
# 72 % (49 %), Arland 0.56 to 1.09 and 60 to 81 %. The grain and gap share
# below give the same on a straight test road (tests/test_shrub_lines.py).
ROAD_PROFILE = EdgeProfile(
    bands=(
        (1.0, 2.0, 54.0),
        (2.0, 3.0, 105.0),
        (3.0, 4.0, 135.0),
        (4.0, 5.0, 120.0),
        (5.0, 6.0, 98.0),
        (6.0, 8.0, 66.0),
        (8.0, 10.0, 48.0),
        (10.0, 12.0, 34.0),
        (12.0, 15.0, 23.0),
        (15.0, 20.0, 11.0),
        (20.0, 25.0, 10.0),
    ),
    grain_m=18.0,
    gap_share=0.6,
)

# Trails (RG_Trail*: paths, footways, tracks built as trails). Eden 129.3 km,
# Arland 11.1 km; both 3.6 per 100 m per side.
#
#   m        2-3  3-4  4-5  5-6  6-8  8-10 10-12 12-15 15-20
#   Eden      49   61   46   31   21   18    15    11     4
#   Arland     8   58   67   49   31    5    19    10     5
TRAIL_PROFILE = EdgeProfile(
    bands=(
        (1.0, 2.0, 3.0),
        (2.0, 3.0, 29.0),
        (3.0, 4.0, 60.0),
        (4.0, 5.0, 57.0),
        (5.0, 6.0, 40.0),
        (6.0, 8.0, 26.0),
        (8.0, 10.0, 12.0),
        (10.0, 12.0, 17.0),
        (12.0, 15.0, 11.0),
        (15.0, 20.0, 5.0),
    ),
    grain_m=18.0,
    gap_share=0.6,
)

# A prefab whose name has this in it is a trail.
TRAIL_PREFAB_MARK = "Trail"

# Where a road runs between ditches (#332) vanilla has no counterpart: its
# roads have none. The edge is then the ditch's outer side, so the bottom
# stays clear and the line stands along the ditch's top, as along Swedish
# roads. A ditch is the ground the heightmap cut, read off its mask; the
# line looks this far out from the carriageway edge for it.
ROAD_DITCH_SEARCH_M = 12.0

# Owner 2026-12-14: where a crop field runs along a road, the #430 grass
# strip between them (FIELD_MARGIN_ROAD_M past the bed or the ditch) gets a
# line too, never the crop. The strip is 2 m wide, too narrow for the road
# profile's 1 to 20 m: the line there is the road's own clumped pattern with
# the count of its first five metres (the verge's peak) gathered into the
# strip, its middle 1.4 m.
FIELD_STRIP_LINES_ENABLED = True
FIELD_STRIP_PROFILE = EdgeProfile(
    bands=((0.3, 1.7, sum((b - a) * d for a, b, d in ROAD_PROFILE.bands if b <= 6.0) / 1.4),),
    grain_m=ROAD_PROFILE.grain_m, gap_share=ROAD_PROFILE.gap_share,
)

# E2E 2026-12-14 (owner, ESOK2): "markedly more" bushes, young trees and
# plants along the roads and in the ditches between fields than vanilla's
# density, which the owner had chosen for #480. The measured profiles above
# stay as measured; the lines on open ground (roads, trails, the field
# strips and the field ditches) are planted at this many times their count.
# Forest roads (#487), ponds and railways are not changed.
OPEN_EDGE_DENSITY_FACTOR = 3.0


def scaled(profile: EdgeProfile, factor: float) -> EdgeProfile:
    """``profile`` with every band's density times ``factor``."""
    return EdgeProfile(bands=tuple((a, b, d * factor) for a, b, d in profile.bands),
                       grain_m=profile.grain_m, gap_share=profile.gap_share)


# Roads that get no line: on a deck or in a tunnel there is no verge, and a
# runway is not a road.
NO_LINE_HIGHWAYS: tuple[str, ...] = ("runway", "taxiway", "apron")

# Grass parcels cut for hay or silage (Jordbruksverket crop group): mown
# to the edge, so the line stops there. Pasture, meadow and fallow stay open.
MOWN_GRASS_GROUPS = ("ley",)

# Bushes and young trees within 1 to 12 m of Eden's roads on open ground
# (10 689 objects), with their 5th to 95th percentile scale. GUIDs and paths
# as the static file's prefab table spells them; every one is in the game's
# resource database (tests/test_vanilla_resources.py). Under 1 % left out.
ROAD_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("A35E15EBC6033C07", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et", 10.3, 0.70, 1.20),
    TreeKind("DA7492F3E6B63251", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et", 9.3, 0.70, 1.15),
    TreeKind("CF0A210B7AC7B329", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et", 8.2, 0.66, 1.20),
    TreeKind("6602D9CC7BFE340D", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_1.et", 8.0, 0.80, 1.15),
    TreeKind("932E56F57F6F0C9A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1w.et", 7.4, 0.68, 1.21),
    TreeKind("B48B7DD4E1C5FE40", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et", 5.9, 0.41, 0.70),
    TreeKind("0A56ED2CC73ABB23", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_2.et", 5.8, 0.75, 1.25),
    TreeKind("1F1980176A5052DC", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_0s.et", 4.5, 0.91, 1.24),
    TreeKind("407A7B6D0444D05B", "PrefabLibrary/DefaultLibrary/Vegetation/Plants/b_urtica_dioica_0s.et", 4.3, 0.87, 1.27),
    TreeKind("79BC4FC331405E37", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_0.et", 3.7, 0.79, 1.20),
    TreeKind("AD7EFA7B1214DD21", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0l.et", 3.6, 0.45, 0.70),
    TreeKind("5D51E831072581F3", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_0s.et", 3.5, 0.75, 1.20),
    TreeKind("79545A04A5051E53", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_0.et", 3.1, 0.78, 1.23),
    TreeKind("839E9535771BA366", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_0.et", 2.9, 0.86, 1.15),
    TreeKind("2A1012C2B5B4F1FA", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et", 2.5, 0.81, 1.28),
    TreeKind("6813E89F9EF2BDAC", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_1s.et", 2.2, 0.80, 1.25),
    TreeKind("9CC816FDA9E08938", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1.et", 1.9, 0.77, 1.18),
    TreeKind("CED0732AEAD82213", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_1s.et", 1.6, 0.66, 1.17),
    TreeKind("425761285F36BF16", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et", 1.5, 0.67, 1.15),
    TreeKind("5D1A7A4A41161E8A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et", 1.3, 0.83, 1.19),
    TreeKind("053196EF2505964A", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_0.et", 1.3, 0.69, 1.20),
    TreeKind("531BB93086610CA1", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et", 1.2, 0.64, 1.30),
    TreeKind("960EA50FD57CD7D5", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et", 1.2, 0.80, 1.25),
    TreeKind("B1062DFA6850D829", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_2w.et", 1.1, 0.80, 1.20),
    TreeKind("7D5C8883A0DF9D96", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_1f.et", 0.8, 0.64, 1.21),
)


# --- Roads through forest (#487) ----------------------------------------------
#
# Vanilla's roads through forest have a band of bushes and young trees inside
# the trees, denser than the forest further in. Measured 2026-12-14
# (output/tmp/487): Everon's static file and #480's Workbench dump of Arland,
# against the same road centre lines, on ground INSIDE forest (at least four
# grown trees within 12 m, patches of 0.5 ha or more, closed across the road;
# not the coast, not villages). Bushes plus young trees (growth stage 0 or 1)
# per hectare by distance from the carriageway edge, each object counted for
# its nearest road; the excess is that minus the same forest 30 to 40 m in:
#
#   m           1-2  2-3  3-4  4-5  5-6  6-8  8-10 10-12 12-15 15-20  30-40 (base)
#   Eden A       27   31   21   75  109  158  132   143   109    51    125
#   Eden D      -66   -9   60  103  129  127  124    81    55    21    149
#   Arland D    -47  -17   28   56   46   72   47    17     3     1     95
#   Arland A    -54    4   39   32   25   34   46     6    -7     0    115
#
# (Eden asphalt 78.6 km, dirt 135.7 km; Arland dirt 26.1 km, asphalt 9.2 km.)
# The control, every road moved 200 m, is flat inside forest (Eden 140 to
# 200, Arland 90 to 130 per hectare in every band). Grown trees thin out
# towards the road the same way (Eden dirt 67 per hectare at 1-2 m, 170 at
# 30-40 m); that is not copied here (#487 is the shrubs).
#
# The profile is the mean of the same three roads as ROAD_PROFILE (Eden
# asphalt, Eden dirt, Arland dirt), negative bands as nothing: the forest
# keeps its own density there. 11.0 per 100 m per side.
#
# Where the road has a ditch (#332) its cut is kept free of forest trees, so
# the forest starts at the ditch's top: the band is measured from there, as
# the open-ground line is.
FOREST_ROAD_LINES_ENABLED = True
FOREST_ROAD_PROFILE = EdgeProfile(
    bands=(
        (2.0, 3.0, 2.0),
        (3.0, 4.0, 36.0),
        (4.0, 5.0, 78.0),
        (5.0, 6.0, 95.0),
        (6.0, 8.0, 119.0),
        (8.0, 10.0, 101.0),
        (10.0, 12.0, 80.0),
        (12.0, 15.0, 56.0),
        (15.0, 20.0, 24.0),
    ),
    grain_m=18.0,
    gap_share=0.6,
)

# Trails through forest (Eden 129.3 km, Arland 11.1 km), the same way; their
# band lies nearer the path. The mean of the two; 4.7 per 100 m per side.
#
#   m           1-2  2-3  3-4  4-5  5-6  6-8  8-10 10-12   30-40 (base)
#   Eden         55  106   98   66   87   61   41     7     165
#   Arland      -17   84   76   33   73   28   12   -17     111
FOREST_TRAIL_PROFILE = EdgeProfile(
    bands=(
        (1.0, 2.0, 19.0),
        (2.0, 3.0, 95.0),
        (3.0, 4.0, 87.0),
        (4.0, 5.0, 50.0),
        (5.0, 6.0, 80.0),
        (6.0, 8.0, 44.0),
        (8.0, 10.0, 26.0),
    ),
    grain_m=18.0,
    gap_share=0.6,
)

# The band stands among the forest's own trees, and a shrub within
# TREE_MIN_SPACING_M of one is dropped when the lines are written. On Karlstad
# (SE_59N_13E, 476 objects per hectare in its forests) that is 21 % of the
# band (roads 21.7 %, trails 20.9 %; a random scatter would lose 19 %). The
# profiles above are what the band should ADD, so it is planted that much
# denser.
# Owner 2026-12-14 (#487, option b): beside a ditch the band starts at the
# ditch's outer edge as the mask has it, not one terrain cell past it as the
# #480 open line does; the keep-off of the ditch mask (one cell) still holds
# both the band and the forest trees back, so the band meets the tree line.
FOREST_ROAD_DITCH_EXACT = True

FOREST_TREE_SPACING_LOSS = 0.21


def planted_profile(profile: EdgeProfile, loss: float = FOREST_TREE_SPACING_LOSS) -> EdgeProfile:
    """``profile`` planted so that ``1 - loss`` of it is what stays."""
    return EdgeProfile(
        bands=tuple((a, b, d / (1.0 - loss)) for a, b, d in profile.bands),
        grain_m=profile.grain_m, gap_share=profile.gap_share,
    )


# What the band adds: per prefab, its density 2 to 15 m from Eden's roads in
# forest less its density 25 to 40 m in (1 to 10 m for trails), as a share of
# the whole excess (102 per hectare for roads, 81 for trails); 5th to 95th
# percentile scale of those in the band. Hazel leads, then young birch and
# hornbeam; elder, which leads on open ground (ROAD_SPECIES), is 2 % here.
# Arland's excess has the same order (hazel 61 %, young birch 20 %). Under
# 1 % left out.
FOREST_ROAD_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("DA7492F3E6B63251", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et", 25.6, 0.78, 1.18),
    TreeKind("CF0A210B7AC7B329", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et", 11.9, 0.80, 1.18),
    TreeKind("A35E15EBC6033C07", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et", 10.9, 0.78, 1.19),
    TreeKind("425761285F36BF16", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et", 9.3, 0.71, 1.17),
    TreeKind("79BC4FC331405E37", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_0.et", 7.0, 0.73, 1.20),
    TreeKind("960EA50FD57CD7D5", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et", 6.1, 0.82, 1.18),
    TreeKind("99D77B10B980D106", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_1f.et", 4.6, 0.66, 1.34),
    TreeKind("F1DB9A8115310093", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1f.et", 3.7, 0.81, 1.18),
    TreeKind("B48B7DD4E1C5FE40", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et", 3.1, 0.48, 1.16),
    TreeKind("531BB93086610CA1", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et", 2.5, 0.81, 1.19),
    TreeKind("2A1012C2B5B4F1FA", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et", 2.3, 0.79, 1.24),
    TreeKind("168F4536FBB8FC36", "Prefabs/Vegetation/Tree/t_carpinus_betulus/t_carpinus_betulus_0s.et", 2.3, 0.82, 1.16),
    TreeKind("5D1A7A4A41161E8A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et", 2.0, 0.83, 1.18),
    TreeKind("AD7EFA7B1214DD21", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0l.et", 1.9, 0.61, 1.16),
    TreeKind("0A56ED2CC73ABB23", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_2.et", 1.7, 0.78, 1.25),
    TreeKind("79545A04A5051E53", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_0.et", 1.1, 0.83, 1.20),
)
FOREST_TRAIL_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("DA7492F3E6B63251", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et", 29.8, 0.78, 1.18),
    TreeKind("2A1012C2B5B4F1FA", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et", 11.1, 0.90, 1.27),
    TreeKind("960EA50FD57CD7D5", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et", 8.9, 0.81, 1.18),
    TreeKind("CF0A210B7AC7B329", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et", 8.3, 0.81, 1.18),
    TreeKind("A35E15EBC6033C07", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et", 8.0, 0.81, 1.18),
    TreeKind("F1DB9A8115310093", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1f.et", 7.4, 0.79, 1.17),
    TreeKind("B48B7DD4E1C5FE40", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et", 7.3, 0.45, 1.12),
    TreeKind("425761285F36BF16", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et", 4.4, 0.66, 1.16),
    TreeKind("531BB93086610CA1", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et", 4.0, 0.81, 1.20),
    TreeKind("2FE01B5E743D5205", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_1s.et", 3.9, 0.73, 1.17),
    TreeKind("AD7EFA7B1214DD21", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0l.et", 2.5, 0.81, 1.18),
    TreeKind("5D1A7A4A41161E8A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et", 1.1, 0.86, 1.17),
)


# --- Railways ----------------------------------------------------------------
#
# Neither Everon nor Arland has a railway (rail survey, docs/plans/
# RAILWAY_PLAN.md), so there is nothing to measure. The rule, until the
# owner says otherwise: the road profile and species, its edge the track's
# clear ground (RAIL_CLEARANCE_LINE_M from the centre line, which keeps the
# catenary masts and the rail clearance free), and nothing on ground steeper
# than RAIL_SLOPE_MAX_DEG: the embankment's own sides are 1:1.5 (34 degrees),
# so the line stands at its foot, outside it.
RAIL_LINES_ENABLED = True
RAIL_PROFILE = ROAD_PROFILE
RAIL_SLOPE_MAX_DEG = 25.0


# --- Power-line poles ----------------------------------------------------------
#
# 200 of Everon's poles stand on open ground more than 30 m from a road (all
# families). Bushes and young trees per hectare by distance from the pole:
#
#   m      0-1  1-2  2-3  3-4  4-6  6-10 10-20 20-40
#           64   30   70   60   60   50    42    31
#
# 12 % of the poles have one within 3 m (0.18 on average). Vanilla plants no
# clump at a pole's foot: the excess over the background, 1 to 6 m out, is
# about one shrub for every three poles. No grown tree stands within 6 m of a
# pole (0 to 3 per hectare): the wires stay clear. That is the rule here:
# bushes and young trees only (ROAD_SPECIES), POLE_SHRUBS_PER_POLE of them on
# average between the two radii.
POLE_SHRUBS_PER_POLE = 0.33
POLE_RADIUS_M: tuple[float, float] = (1.0, 6.0)


# --- Ponds and small lakes -------------------------------------------------------
#
# Measured round every closed lake shape of both islands (a lake generator
# under it: Everon 59, Arland 22, the census in output/tmp/480/census) of at
# most 1 ha: Everon 55 lakes with 7.4 km of shore, Arland 21 with 3.8 km.
# Open ground only, excess over the same ground 30 to 40 m out, weighted by
# shore length, per hectare by distance from the shore (m):
#   0-1 59, 1-2 31, 2-3 51, 3-4 39, 4-6 23, 6-8 25, 8-10 22, 10-12 5, past 12 under 6.
# The water keeps 1 m of clear ground, so the bands below are those moved
# 1 m out from the shore. Bigger lakes (1 to 21 ha, Everon 4) show no line above
# the background, so the rule stops at 1 ha. Reed (phragmites) is not placed:
# the issue asks for bushes and small trees.
POND_LINES_ENABLED = True
POND_MAX_AREA_M2 = 10_000.0
# The terrain's lake bed (the water-bed mask) reaches 2 to 3.5 m past a
# pond's outline on Karlstad (median 2, 90th percentile 3.5). Vanilla's
# shore is the bank's top, so the line starts where the bed ends, the way a
# road's line starts at its ditch's top; it looks this far out for the bed.
POND_BED_SEARCH_M = 8.0
# Owner decision 2026-12-14: ponds get twice the measured density, about
# Everon's best-shrubbed ponds (vanilla density read too sparse in the
# Karlstad capture). The measured shape is kept; every band is doubled.
POND_DENSITY_FACTOR = 2.0
POND_MEASURED_BANDS = ((1.0, 2.0, 59.0), (2.0, 3.0, 31.0), (3.0, 4.0, 51.0), (4.0, 5.0, 39.0),
                       (5.0, 7.0, 23.0), (7.0, 9.0, 25.0), (9.0, 11.0, 22.0), (11.0, 13.0, 5.0))
POND_PROFILE = EdgeProfile(
    bands=tuple((a, b, d * POND_DENSITY_FACTOR) for a, b, d in POND_MEASURED_BANDS),
    grain_m=18.0, gap_share=0.6,
)
# Within 8 m of those shores on open ground (697 objects; the 95 % most
# common), with their 5th to 95th percentile scale. Grey willow leads.
POND_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("932E56F57F6F0C9A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1w.et", 20.4, 0.73, 1.20),
    TreeKind("79545A04A5051E53", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_0.et", 12.6, 0.80, 1.18),
    TreeKind("B1062DFA6850D829", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_2w.et", 7.0, 0.80, 1.23),
    TreeKind("A35E15EBC6033C07", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et", 6.3, 0.53, 1.20),
    TreeKind("3B137DBFF3AF57C6", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_0.et", 6.3, 0.85, 1.19),
    TreeKind("CF0A210B7AC7B329", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et", 5.6, 0.65, 1.10),
    TreeKind("DA7492F3E6B63251", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et", 5.5, 0.78, 1.15),
    TreeKind("9CC816FDA9E08938", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1.et", 5.2, 0.80, 1.18),
    TreeKind("407A7B6D0444D05B", "PrefabLibrary/DefaultLibrary/Vegetation/Plants/b_urtica_dioica_0s.et", 4.4, 0.88, 1.22),
    TreeKind("B48B7DD4E1C5FE40", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et", 4.3, 0.41, 0.67),
    TreeKind("1F1980176A5052DC", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_0s.et", 3.0, 0.90, 1.20),
    TreeKind("6813E89F9EF2BDAC", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_1s.et", 2.3, 0.78, 1.24),
    TreeKind("425761285F36BF16", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et", 1.9, 0.72, 1.15),
    TreeKind("AD7EFA7B1214DD21", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0l.et", 1.7, 0.47, 0.71),
    TreeKind("5D1A7A4A41161E8A", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et", 1.7, 0.89, 1.33),
    TreeKind("2A1012C2B5B4F1FA", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et", 1.6, 0.91, 1.27),
    TreeKind("960EA50FD57CD7D5", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et", 1.4, 0.91, 1.24),
    TreeKind("053196EF2505964A", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_0.et", 1.3, 0.82, 1.17),
    TreeKind("0A56ED2CC73ABB23", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_2.et", 0.9, 0.73, 1.23),
    TreeKind("7D5C8883A0DF9D96", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_1f.et", 0.7, 0.68, 1.10),
    TreeKind("99D77B10B980D106", "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_1f.et", 0.7, 0.67, 0.91),
    TreeKind("797885BBBC1FEFA0", "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_1s.et", 0.7, 0.76, 1.17),
)


# Land use the lines do not grow into: the forest edge's list (#392), which
# also keeps them out of towns, gardens, yards and fields' own crops.
SHRUB_LINE_SEED = "shrub-lines-480"
