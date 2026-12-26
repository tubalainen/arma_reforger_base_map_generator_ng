"""
The trees a forest polygon is planted with (issue #308).

A forest generator written into a layer loads empty: Workbench plants it only
when it rebuilds the generator, and that build puts about 4 % of its trees on
roads. So the map generator plants the forest itself and writes the trees
under each generator, in the form Workbench saves a built forest in.

What to plant is not invented here. Each recipe is what the engine's own
generator placed when it was built headless on a real map (Lillehammer,
Workbench 1.9.0.42, two builds pooled): the prefabs with their resource GUIDs
as Workbench wrote them, each one's share, and the range its scale fell in
(5th to 95th percentile). Every GUID is checked against the game's resource
database by ``tests/test_vanilla_resources.py``.

Left out on purpose: prefabs under 0.5 % of a generator's objects, and the
granite stones and trunk debris the generators scatter (other entity classes,
free rotation). Only ``Tree`` entities are written.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.forests import _BL, _FG

TREE_ENTITY_CLASS = "Tree"


@dataclass(frozen=True)
class TreeKind:
    guid: str           # the prefab file's own resource GUID
    path: str
    weight: float       # share of the generator's objects, percent
    scale_min: float
    scale_max: float

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


@dataclass(frozen=True)
class ForestRecipe:
    objects_per_ha: int
    species: tuple[TreeKind, ...]


@dataclass(frozen=True)
class LineRecipe:
    """A row of objects along a line (a tree row, a hedge), as a vanilla
    line generator plants it."""
    gap_m: float          # distance between neighbours along the line
    gap_jitter: float     # each gap is drawn within this share of gap_m
    offset_m: float       # set off the line sideways by up to this much
    species: tuple[TreeKind, ...]


# generator prefab path -> what it plants.
FOREST_RECIPES: dict[str, ForestRecipe] = {
    # coniferous: read from 17 built polygons, 5.46 ha, 2702 objects.
    _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et": ForestRecipe(
        objects_per_ha=495,
        species=(
            TreeKind("AA7A0604B96151CC",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_0sw.et",
                     19.4, 0.78, 1.17),
            TreeKind("F4922F4706ECDFC3",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_3sw.et",
                     13.5, 0.81, 1.15),
            TreeKind("727831E6D77F3360",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_3f.et",
                     11.7, 0.81, 1.09),
            TreeKind("59EDDDB5D3B5241F",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_piceaabies_3f.et",
                     10.7, 0.81, 0.98),
            TreeKind("5E72419CB4BC39B8",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_1sw.et",
                     7.5, 0.76, 1.19),
            TreeKind("9C6CE0F73E3AED80",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_1f.et",
                     4.9, 0.92, 1.26),
            TreeKind("A731773B6C68C311",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_1dw.et",
                     4.6, 0.83, 1.18),
            TreeKind("009A68DF0B31B7B7",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_2sw.et",
                     4.4, 0.84, 1.18),
            TreeKind("B6FEA2C769DA6395",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_2s.et",
                     3.7, 0.62, 1.17),
            TreeKind("2FE01B5E743D5205",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_1s.et",
                     3.5, 0.83, 1.17),
            TreeKind("4925A62A852D1DF1",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_1fw.et",
                     1.9, 0.82, 1.17),
            TreeKind("F9D95E78D3E54D1E",
                     "PrefabLibrary/CainLibrary/Vegetation/Trees/t_picea_abies_2dw.et",
                     1.7, 0.77, 1.19),
            TreeKind("425761285F36BF16",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et",
                     1.4, 0.56, 1.04),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     1.3, 0.70, 1.15),
            TreeKind("531BB93086610CA1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et",
                     1.3, 0.83, 1.25),
            TreeKind("960EA50FD57CD7D5",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et",
                     0.8, 0.73, 1.18),
            TreeKind("DA7492F3E6B63251",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
                     0.7, 0.82, 1.14),
            TreeKind("F1DB9A8115310093",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1f.et",
                     0.6, 0.71, 1.17),
            TreeKind("603BCB377D9AF8A8",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_stump_01_forest.et",
                     0.6, 0.68, 1.15),
            TreeKind("86FE6FFC07B02673",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_3x.et",
                     0.6, 0.81, 0.97),
            TreeKind("1FCF4B90FC74DE73",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3f.et",
                     0.5, 0.85, 1.18),
        ),
    ),
    # deciduous: read from 28 built polygons, 6.76 ha, 2954 objects.
    _FG + "FG_Forest_Birch.et": ForestRecipe(
        objects_per_ha=437,
        species=(
            TreeKind("DB49D8B142D18E86",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2s.et",
                     16.4, 0.72, 1.07),
            TreeKind("AC43B039B67361F6",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3s.et",
                     12.9, 0.82, 1.12),
            TreeKind("1FCF4B90FC74DE73",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3f.et",
                     9.0, 0.76, 0.98),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     7.6, 0.82, 1.17),
            TreeKind("B48B7DD4E1C5FE40",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et",
                     7.5, 0.81, 1.16),
            TreeKind("DA7492F3E6B63251",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
                     7.0, 0.81, 1.18),
            TreeKind("AD7EFA7B1214DD21",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0l.et",
                     6.9, 0.84, 1.17),
            TreeKind("531BB93086610CA1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et",
                     6.7, 0.77, 1.19),
            TreeKind("F1DB9A8115310093",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1f.et",
                     6.4, 0.67, 1.18),
            TreeKind("425761285F36BF16",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et",
                     6.1, 0.64, 1.18),
            TreeKind("70692C116A6B4177",
                     "Prefabs/Vegetation/Tree/t_betula_pendula/t_betula_pendula_1sw.et",
                     5.4, 0.76, 1.16),
            TreeKind("68C5231808D63103",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2f.et",
                     3.4, 0.91, 1.17),
            TreeKind("CF0A210B7AC7B329",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et",
                     2.2, 0.81, 1.17),
            TreeKind("E67DFD8937BD07B1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2t.et",
                     2.1, 0.91, 1.17),
        ),
    ),
    # mixed: read from 71 built polygons, 38.87 ha, 15702 objects.
    _FG + "FG_Forest_Pioneer_BirchSpruce1.et": ForestRecipe(
        objects_per_ha=404,
        species=(
            TreeKind("531BB93086610CA1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et",
                     15.9, 0.81, 1.18),
            TreeKind("425761285F36BF16",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et",
                     14.7, 0.72, 1.18),
            TreeKind("960EA50FD57CD7D5",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et",
                     14.6, 0.81, 1.18),
            TreeKind("CED0732AEAD82213",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_1s.et",
                     9.2, 0.82, 1.17),
            TreeKind("053196EF2505964A",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_0.et",
                     9.2, 0.82, 1.18),
            TreeKind("AC43B039B67361F6",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3s.et",
                     8.9, 0.82, 1.18),
            TreeKind("C8E68C4C6AF159DA",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2sw.et",
                     7.1, 0.82, 1.18),
            TreeKind("DB49D8B142D18E86",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2s.et",
                     4.5, 0.81, 1.17),
            TreeKind("9D6B4E946D1074EA",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_piceaabies_2s.et",
                     2.5, 0.75, 1.03),
            TreeKind("59EDDDB5D3B5241F",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_piceaabies_3f.et",
                     2.4, 0.81, 0.99),
            TreeKind("1FCF4B90FC74DE73",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3f.et",
                     1.9, 0.91, 1.19),
            TreeKind("779DF03FAB7A131E",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_stump_01.et",
                     1.2, 0.81, 1.16),
            TreeKind("DA7492F3E6B63251",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
                     1.1, 0.74, 1.16),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     1.1, 0.75, 1.17),
            TreeKind("E67DFD8937BD07B1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2t.et",
                     1.0, 0.81, 1.17),
            TreeKind("7D5C8883A0DF9D96",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_1f.et",
                     0.9, 0.83, 1.16),
            TreeKind("68C5231808D63103",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2f.et",
                     0.8, 0.94, 1.22),
            TreeKind("B2CF1BEA5DA54CAB",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3sw.et",
                     0.8, 0.84, 1.18),
            TreeKind("20C4A23B039DFCF3",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_picea_abies_3s.et",
                     0.6, 0.66, 0.87),
            TreeKind("CF0A210B7AC7B329",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et",
                     0.6, 0.74, 1.16),
        ),
    ),
    # --- #316: scrub and heath, chosen by the owner 2026-12-08 ------------
    # Built twice headless on 2 km Lillehammer (Workbench 1.9.0.42), about
    # 8 polygons per bake, pooled. Only Tree objects (granite stones are
    # another class and are not written).
    # scrub: read from 8 built polygons, 8.75 ha, 1913 trees.
    _BL + "FG_Brushland_Sparse.et": ForestRecipe(
        objects_per_ha=219,
        species=(
            TreeKind("5D1A7A4A41161E8A",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et",
                     37.7, 0.82, 1.18),
            TreeKind("2A1012C2B5B4F1FA",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et",
                     28.5, 0.82, 1.17),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     5.8, 0.42, 0.85),
            TreeKind("DA7492F3E6B63251",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
                     4.9, 0.52, 0.92),
            TreeKind("1F1980176A5052DC",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_0s.et",
                     4.7, 0.81, 1.18),
            TreeKind("9C6CE0F73E3AED80",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_1f.et",
                     4.5, 0.43, 0.96),
            TreeKind("6813E89F9EF2BDAC",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_1s.et",
                     3.5, 0.84, 1.32),
            TreeKind("531BB93086610CA1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et",
                     2.6, 0.59, 0.99),
            TreeKind("960EA50FD57CD7D5",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et",
                     2.2, 0.64, 0.99),
            TreeKind("425761285F36BF16",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et",
                     2.1, 0.61, 0.88),
            TreeKind("CF0A210B7AC7B329",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et",
                     1.5, 0.52, 0.75),
            TreeKind("C8E68C4C6AF159DA",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2sw.et",
                     1.3, 0.55, 0.94),
        ),
    ),
    # heath: read from 8 built polygons, 1.59 ha, 302 trees (a small sample).
    _FG + "FG_Brushland_JuniperusPinusWeathered_2.et": ForestRecipe(
        objects_per_ha=190,
        species=(
            TreeKind("B1062DFA6850D829",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_2w.et",
                     29.8, 0.83, 1.17),
            TreeKind("531BB93086610CA1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et",
                     17.9, 0.82, 1.19),
            TreeKind("3B137DBFF3AF57C6",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_0.et",
                     11.3, 0.81, 0.99),
            TreeKind("D174C13435C394FF",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_0s.et",
                     10.6, 0.82, 1.15),
            TreeKind("797885BBBC1FEFA0",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_1s.et",
                     8.9, 0.55, 1.54),
            TreeKind("9C6CE0F73E3AED80",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_pinus_sylvestris_1f.et",
                     7.0, 0.70, 1.21),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     7.0, 0.87, 1.18),
            TreeKind("6813E89F9EF2BDAC",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_1s.et",
                     5.0, 0.91, 1.20),
            TreeKind("C8E68C4C6AF159DA",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2sw.et",
                     2.3, 0.87, 1.06),
        ),
    ),
}

# --- Trees that are not a forest (#316) ------------------------------------
#
# A tree row or a hedge is written the way Workbench saves a built line
# generator: a PolylineShapeEntity with a PrefabGeneratorEntity child (the
# vanilla line generator, by its own GUID) holding the objects. The recipe
# is what that generator planted when it was built headless (filled from
# measurement; an OSM kind with no entry is not planted).
LINE_GENERATOR_CLASS = "PrefabGeneratorEntity"

# OSM kind ("tree_row", "hedge") -> vanilla line generator path. Chosen by
# the owner 2026-12-08.
_PG = "Prefabs/WEGenerators/Bushline/"
TREE_LINE_PREFABS: dict[str, str] = {
    "hedge": _PG + "PG_Bushline_Corylus_01.et",
    "tree_row": _PG + "PG_Treeline_Birch_02.et",
}

# line generator path -> its own resource GUID (game 1.9.0.42).
TREE_LINE_PREFAB_GUIDS: dict[str, str] = {
    _PG + "PG_Bushline_Corylus_01.et": "59B839313DD31D8C",
    _PG + "PG_Treeline_Birch_02.et": "5622EEF89F020410",
}

# line generator path -> what it plants along a line. Built twice headless
# on 2 km Lillehammer (about 20 lines per bake, pooled, Tree objects only).
# The engine sets its objects on fixed slots (2.0 m for the hedge, 3.0 m
# for the row) and leaves some empty; written here as an even spacing at
# the measured density, each gap within 25 %, with the measured sideways
# spread (95th percentile).
TREE_LINE_RECIPES: dict[str, LineRecipe] = {
    # 21 lines, 3167 m, 1231 objects: 38.9 per 100 m, offset p95 1.18 m.
    _PG + "PG_Bushline_Corylus_01.et": LineRecipe(
        gap_m=2.57,
        gap_jitter=0.25,
        offset_m=1.18,
        species=(
            TreeKind("DA7492F3E6B63251",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
                     14.8, 0.70, 1.15),
            TreeKind("0A56ED2CC73ABB23",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_2.et",
                     14.7, 0.75, 1.25),
            TreeKind("5D51E831072581F3",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_0s.et",
                     14.5, 0.75, 1.20),
            TreeKind("79BC4FC331405E37",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_carpinus_betulus_0.et",
                     14.1, 0.75, 1.20),
            TreeKind("6602D9CC7BFE340D",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_1.et",
                     14.1, 0.80, 1.15),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     14.1, 0.70, 1.20),
            TreeKind("CF0A210B7AC7B329",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et",
                     13.8, 0.79, 1.00),
        ),
    ),
    # 20 lines, 2806 m, 708 objects: 25.2 per 100 m, offset p95 0.96 m.
    _PG + "PG_Treeline_Birch_02.et": LineRecipe(
        gap_m=3.97,
        gap_jitter=0.25,
        offset_m=0.96,
        species=(
            TreeKind("DA7492F3E6B63251",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
                     15.1, 0.70, 1.15),
            TreeKind("B48B7DD4E1C5FE40",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et",
                     12.1, 0.46, 0.70),
            TreeKind("CF0A210B7AC7B329",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et",
                     11.7, 0.65, 1.00),
            TreeKind("0A56ED2CC73ABB23",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_2.et",
                     11.3, 0.75, 1.25),
            TreeKind("A35E15EBC6033C07",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
                     10.9, 0.70, 1.20),
            TreeKind("6602D9CC7BFE340D",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_1.et",
                     10.5, 0.80, 1.15),
            TreeKind("AC43B039B67361F6",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_3s.et",
                     6.6, 0.83, 1.20),
            TreeKind("425761285F36BF16",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1s.et",
                     5.1, 0.79, 1.20),
            TreeKind("960EA50FD57CD7D5",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1sw.et",
                     4.0, 0.80, 1.25),
            TreeKind("DB49D8B142D18E86",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2s.et",
                     3.4, 0.92, 1.20),
            TreeKind("C8E68C4C6AF159DA",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_2sw.et",
                     3.2, 1.03, 1.20),
            TreeKind("F1DB9A8115310093",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_1f.et",
                     3.2, 0.75, 1.20),
            TreeKind("531BB93086610CA1",
                     "PrefabLibrary/DefaultLibrary/Vegetation/Trees/t_betula_pendula_0.et",
                     2.8, 1.19, 1.30),
        ),
    ),
}

# What a mapped single tree (natural=tree) is planted as (owner 2026-12-08):
# the trees, not the bushes, of the measured deciduous forest recipe; the
# spruce and pine of the coniferous one when OSM says the tree is
# needle-leaved (leaf_type=needleleaved, or genus Picea or Pinus).
SINGLE_TREE_SPECIES: tuple[TreeKind, ...] = tuple(
    k for k in FOREST_RECIPES[_FG + "FG_Forest_Birch.et"].species
    if "/Trees/" in k.path
)
SINGLE_TREE_SPECIES_NEEDLELEAVED: tuple[TreeKind, ...] = tuple(
    k for k in FOREST_RECIPES[
        _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et"].species
    if ("picea" in k.path or "pinus" in k.path) and "stump" not in k.path
)
NEEDLELEAVED_GENERA = ("picea", "pinus", "abies", "larix", "juniperus")

# Orchards (landuse=orchard), owner 2026-12-08: apple and plum in rows along
# the orchard's long side. Species, shares and scale are what Arland stands
# in its 9 orchards (157 fruit trees, 1.20 ha, 131/ha, nearest neighbour
# about 6.5 m; 587 apple and plum trees on the whole map). One reference
# map only: Everon's world shows no vegetation when opened headless.
ORCHARD_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("1C6F9AD2669C17F9",
             "Prefabs/Vegetation/Tree/t_malus_domestica/t_malus_domestica_2s.et",
             90.0, 0.81, 1.24),
    TreeKind("CEFEBF266E7040A9",
             "Prefabs/Vegetation/Tree/t_prunus_domestica/t_prunus_domestica_2s.et",
             10.0, 0.81, 1.24),
)
ORCHARD_TREE_GAP_M = 6.5      # between trees in a row
ORCHARD_ROW_GAP_M = 11.7      # between rows: 6.5 x 11.7 m = 131 per hectare
# Each tree moved up to this far in x and z (uniform, sd 0.58 m). The six
# most regular Arland orchards stand 0.3 to 0.9 m (sd) off their row line.
ORCHARD_JITTER_M = 1.0


# --- Forest edges (#392) ---------------------------------------------------
#
# In front of a forest that meets open ground stands a loose band of shrubs:
# clumps with gaps between them, thinning out away from the trees. Measured
# on Everon, read headless from the game's own static vegetation file
# (worlds/Eden/Eden.wst, 1.11 M objects), over 212 km of forest edge facing
# open ground (more than 1 ha of it, away from the beach). Relative to the
# outermost trunks, shrubs per hectare (open-ground background about 40):
#
#     0-2 m 132    2-4 m 100    4-6 m 71    6-8 m 53    8-10 m 45
#
# Forest interior about 70. In the band (0 to 8 m beyond the trunks): 89 per
# hectare, 7.1 per 100 m of edge; 57 % of spots 8 m across along the edge
# hold no shrub, the busiest 1 % hold 7 or more (Poisson would leave 37 %
# empty: they stand in clumps). The trees of a generated forest are planted
# up to its outline, so the outline is the trunk line.
#
# Species and scale (5th to 95th percentile) of the 15 171 shrubs in that
# band, GUIDs and paths as the file's prefab table spells them. Under 0.5 %
# left out (two juniper variants).
EDGE_SHRUB_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("DA7492F3E6B63251",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1l.et",
             27.5, 0.78, 1.17),
    TreeKind("A35E15EBC6033C07",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_1.et",
             18.7, 0.78, 1.20),
    TreeKind("CF0A210B7AC7B329",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_2.et",
             12.1, 0.76, 1.18),
    TreeKind("932E56F57F6F0C9A",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1w.et",
             9.5, 0.76, 1.23),
    TreeKind("2A1012C2B5B4F1FA",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_1s.et",
             5.3, 0.82, 1.24),
    TreeKind("5D1A7A4A41161E8A",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rubus_idaeus_0s.et",
             4.3, 0.83, 1.18),
    TreeKind("B48B7DD4E1C5FE40",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0.et",
             4.2, 0.42, 1.16),
    TreeKind("AD7EFA7B1214DD21",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_corylus_avellana_0l.et",
             3.4, 0.46, 1.16),
    TreeKind("6813E89F9EF2BDAC",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_1s.et",
             2.9, 0.81, 1.28),
    TreeKind("1F1980176A5052DC",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_rosa_canina_0s.et",
             2.9, 0.86, 1.22),
    TreeKind("0A56ED2CC73ABB23",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_2.et",
             2.2, 0.76, 1.25),
    TreeKind("79545A04A5051E53",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_0.et",
             1.9, 0.80, 1.23),
    TreeKind("6602D9CC7BFE340D",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_1.et",
             1.8, 0.80, 1.15),
    TreeKind("B1062DFA6850D829",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_juniperus_communis_2w.et",
             1.1, 0.83, 1.21),
    TreeKind("9CC816FDA9E08938",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_salix_cinerea_1.et",
             1.0, 0.76, 1.16),
    TreeKind("839E9535771BA366",
             "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/b_sambucus_nigra_0.et",
             0.9, 0.80, 1.15),
)

# Which forests get a band: those planted with trees (coniferous, deciduous,
# mixed). Scrub and heath are shrubland already.
EDGE_FOREST_GENERATORS: tuple[str, ...] = (
    _FG + "FG_Forest_Spruce_1/FG_Forest_Spruce_Pine_Mix_50.et",
    _FG + "FG_Forest_Birch.et",
    _FG + "FG_Forest_Pioneer_BirchSpruce1.et",
)

# The band reaches this far out from the outline (the trunk line); the
# density falls off linearly to nothing at its outer side.
EDGE_BAND_WIDTH_M = 8.0
# Shrubs per 100 m of edge that faces open ground.
EDGE_SHRUBS_PER_100M = 7.1
# Clumps and gaps: a smooth random field with this grain, and this share of
# the band left without a shrub.
EDGE_PATCH_M = 16.0
EDGE_GAP_SHARE = 0.5

# Land use the band does not grow into (owner 2026-12-12: everything else,
# mapped or not, counts as open ground). Built-up land, planted land, bare
# ground. Water, forests, roads, ditches, railways, buildings and open mire
# are kept clear by the trees' own rules.
EDGE_BAND_NO_LAND_USE: tuple[str, ...] = (
    "residential", "industrial", "commercial", "retail", "farmyard",
    "cemetery", "allotments", "military", "quarry", "orchard", "vineyard",
    "park", "garden", "pitch", "playground", "golf_course",
    "beach", "sand", "bare_rock", "scree", "forest", "wood", "scrub",
    # #565: car parks, tracks, and a golf course's mown parts and bunkers.
    # The rough is inside the golf course outline above.
    "parking", "track", "golf_fairway", "golf_green", "golf_tee", "golf_bunker",
    # #584: a pedestrian square.
    "pedestrian_area",
)


# --- Placement rules -------------------------------------------------------

# Off: forests carry their generator and no trees.
FOREST_PLANT_TREES = True

# No two planted objects closer than this. The engine's own forests have 5 %
# of their objects closer than 1.2 to 1.4 m to a neighbour.
TREE_MIN_SPACING_M = 1.2

# Clear ground kept around what else is on the map, measured from the edge
# of the thing: the carriageway (half the road's width from its centre line),
# the building's measured box, the water outline.
TREE_ROAD_CLEARANCE_M = 1.5
TREE_BUILDING_CLEARANCE_M = 2.0
# #861: a medium or grown tree of a forest (growth stage TALL_TREE_STAGE or
# more, standing dead ones too) keeps this far from a wall, so its crown does
# not reach over the roof. Saplings and bushes keep the clearance above.
TALL_TREE_BUILDING_CLEARANCE_M = 5.0
TALL_TREE_STAGE = 2
TREE_WATER_CLEARANCE_M = 1.0

# Mapped wetland whose OSM ``wetland=*`` subtag is listed here is kept free
# of trees (#316): an open mire, where the data says so. OSM's own wooded
# wetland is ``swamp``; it, and wetland with no subtag, are planted like
# the forest around them. Decided by the owner 2026-12-08.
WETLAND_KEPT_OPEN: tuple[str, ...] = (
    "bog", "fen", "marsh", "reedbed", "wet_meadow", "saltmarsh",
)

# Nothing is planted closer than this to the terrain's edge. The engine's
# build put 46 objects at x = -1, y = -256: outside the terrain, where there
# is no ground.
TREE_TERRAIN_INSET_M = 1.0

# The engine leans each tree a little, unrelated to the slope it stands on:
# half of them under 1.3 degrees per axis, 99 % under 4.
TREE_MAX_TILT_DEG = 2.7

# Above this many planted objects in one map every forest is thinned by the
# same factor, and the run says so (a degraded run, with the factor).
#
# 8 million, the owner's choice for #740 (2026-12-21), one cap for every
# import. The Map Importer moves the trees into a `.wst` streaming file
# (import_manifest.json, forests.wst), so the World Editor no longer loads
# them as entities. Measured on Workbench / game 1.9.0.42
# (docs/plans/TREE_STORAGE_740.md):
#   dedicated server, trees from a .wst   ~1 GiB + 0.6 KiB per tree
#                                         (3.83 M: ready in 39 s, 3.3 GiB)
#   World Editor, trees as layer text     0.86 KiB and ~15 us per entity
#                                         (3.87 M: 62 s, 4.5 GiB)
# At 8 M a server needs about 5.6 GiB. A manual import keeps the trees as
# text: about 7.5 GiB and minutes to open, which SETUP_GUIDE says.
TREE_MAX_OBJECTS = 8_000_000

# The world's streaming cell size, written into GenericWorldEntity so the
# importer's `-builddata` writes Worlds/<map>.wst (#740). 512 m, as the
# measured builds; Everon uses 350.
WORLD_STREAMING_BLOCK_M = 512

# The world bounds written with it. -builddata keeps only objects inside
# them; without bounds it used about +-1 km and dropped the rest. Margins
# round the terrain and above its highest ground (the tallest tree is under
# 50 m).
WORLD_BOUNDS_MARGIN_M = 100.0
WORLD_BOUNDS_BELOW_M = 50.0
WORLD_BOUNDS_ABOVE_M = 200.0

# vegetation.layer without its trees, relative to the project root, outside
# the layers folder so no world loads it (#740). The importer puts it in
# place of vegetation.layer once the trees are in Worlds/<map>.wst.
VEGETATION_WITHOUT_TREES = "Reference/vegetation_without_trees.layer"


# Why a map's forests were not planted, by the key the project generator
# records. Fixed sentences: exception text never reaches a guide or a
# manifest (it can carry paths).
TREE_NOT_PLANTED_REASONS: dict[str, str] = {
    "no_elevation": "the project generator was given no elevation data",
    "elevation_shape": (
        "the elevation raster is not the terrain's vertex grid, so the "
        "ground height under a tree could not be known"
    ),
    "elevation_empty": "the elevation raster has no valid cell",
    "planting_failed": "the planting step failed (the server log has the error)",
}
