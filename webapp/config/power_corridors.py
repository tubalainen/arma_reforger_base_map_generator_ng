"""
Power-line corridors through forest: what grows under the wires (#636).

The forest is cut along a line (``PowerFamily.corridor_half_width_m``,
#361). The cut used to be bare forest floor. Vanilla never clears to bare
ground: on Everon only the grown trees go, within 6 to 10 m of the line,
and bushes and young trees carry on under the wires (30 to 116 bushes and
20 to 114 young trees per hectare, measured 2026-12-17, issue #636). A
Swedish corridor is cleared every 8 to 12 years and fills with birch,
spruce and pine regrowth, sallow, rowan and juniper in between (Svenska
kraftnät, "Skötsel av kraftledningsgator").

Owner, 2026-12-17: the dressing goes ONLY where the corridor crosses forest
land. Open ground under a line (fields, meadows, yards) stays as it was.

Working assumptions, 2026-12-19 (the coordinator's recommended answers to
the issue's six questions; the owner's answers replace them):
vanilla's density is the floor and the eye decides; the 12 m / 20 m cuts
stay; the floor is tall grass with heather patches in coniferous forest;
only growth stage 0 under the wires, stage 1 from the middle zone out;
distribution lines get bushes and stage 0 only.

Every prefab below was measured in Workbench 1.9.0.42 with the prefab probe
(gate G1, 2026-12-19, ``output/tmp/636fix/probe``): all are RELATIVE_Y
``Tree`` entities, written as single top-level trees at y 0 (contract
§11.26). ``top_m`` and ``half_m`` are the measured local box: its highest
point above the foot and its widest reach from the origin, unscaled.

Left out after the probe: blueberry, bracken and male fern
(``c_vaccinium_myrtillus_01``, ``c_pteridium_aquilinum_01``,
``c_dryopteris_filix-mas_01``) are ``StaticModelEntity``, not ``Tree``;
no layer of ours writes that class as vegetation yet. Hazel ``_2`` (6.2 m)
and juniper ``_2s`` (7.4 m) are grown bushes, not regrowth.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.forest_decor import CONIFEROUS, DECIDUOUS, MIXED, STUMP_SPECIES
from config.forest_trees import TreeKind

POWER_CORRIDOR_DRESSING_ENABLED = True

# The forests whose corridors are dressed, by generator: the planted forest
# types. Scrub and heath are shrubland already.
CORRIDOR_FOREST_GENERATORS: tuple[str, ...] = (CONIFEROUS, DECIDUOUS, MIXED)

CORRIDOR_SEED = "power-corridor-636"

# --- Zones --------------------------------------------------------------------
# By distance from the line's centre as a share of the family's half-width W
# (HV 12 m, EHV 20 m, distribution 6 m). Densities are objects per hectare of
# corridor in forest, as a mean over the zone: the planting is patchy, so a
# clump is denser and a glade is empty.


@dataclass(frozen=True)
class CorridorZone:
    key: str
    lo: float               # share of W, inclusive
    hi: float               # share of W, exclusive (the edge zone: inclusive)
    bushes_per_ha: float
    young_per_ha: float
    # Growth stages of the young trees, and each stage's share.
    stages: tuple[tuple[int, float], ...]


CORRIDOR_ZONES: tuple[CorridorZone, ...] = (
    CorridorZone("wire", 0.0, 0.5, 60.0, 40.0, ((0, 1.0),)),
    CorridorZone("mid", 0.5, 0.8, 60.0, 80.0, ((0, 0.5), (1, 0.5))),
    CorridorZone("edge", 0.8, 1.0, 80.0, 120.0, ((1, 1.0),)),
)

# Distribution lines (wooden poles, 6 m each side): bushes as above, young
# trees of stage 0 only, at the wire zone's density in every zone.
STAGE0_ONLY_FAMILIES: tuple[str, ...] = ("distribution",)
STAGE0_ONLY_YOUNG_PER_HA = 40.0

# No young tree of a later stage is ever planted in a corridor.
CORRIDOR_MAX_STAGE = 1

# Clumps and glades: a smooth random field of this grain; the share of the
# ground below its threshold stays open (as EDGE_PATCH_M / EDGE_GAP_SHARE).
CORRIDOR_PATCH_M = 14.0
CORRIDOR_GAP_SHARE = 0.4

# Tall-grass tufts and dwarf birch between the bushes, in clumps of their
# own (a second field), every zone.
CORRIDOR_TUFTS_PER_HA = 60.0
CORRIDOR_TUFT_PATCH_M = 9.0
CORRIDOR_TUFT_GAP_SHARE = 0.5

# A cleared strip has stumps: about this many per hectare, spread evenly.
# The cut stumps measured for the forest decoration (config.forest_decor).
CORRIDOR_STUMPS_PER_HA = 10.0
CORRIDOR_STUMP_SPECIES = STUMP_SPECIES

# --- Clearances -----------------------------------------------------------------
# Nothing in a corridor reaches higher than the family's ground clearance
# (PowerFamily.min_clearance_m) less this, under the wires or beside them:
# 5 m on a transmission line, 4 m on a distribution line. The largest scale
# of each prefab below keeps it under 5 m, so a transmission line loses
# nothing to the rule; two "stage 1" prefabs cannot be scaled to it and are
# left out (t_betula_pendula_1s, 6.9 m, and t_picea_abies_1f, 8.6 m).
WIRE_CLEARANCE_MARGIN_M = 2.0
# The wires hang inside the stage-0 zone with this much to spare, sideways.
WIRE_SIDE_MARGIN_M = 2.0
# Nothing within the pole's measured footprint grown by this (the same as
# STATION_CLEAR_M), and only bushes and tufts within POLE_BUSH_ONLY_M of a
# pole (#480: no tree stands within 6 m of a vanilla pole).
POLE_FOOT_CLEAR_M = 2.0
POLE_BUSH_ONLY_M = 6.0


# --- Prefabs --------------------------------------------------------------------

@dataclass(frozen=True)
class CorridorKind:
    """One prefab of the corridor. ``group``: "bush", "young", "tuft" or
    "stump". ``stage`` is the growth stage in the prefab's name (0 or 1 for
    young trees; bushes carry theirs for the record only: a bush is judged
    by its height). ``top_m`` / ``half_m``: the measured box, unscaled."""

    kind: TreeKind
    group: str
    stage: int
    top_m: float
    half_m: float


_BUSH = "PrefabLibrary/DefaultLibrary/Vegetation/Bushes/"
_TREE = "PrefabLibrary/DefaultLibrary/Vegetation/Trees/"
_RAW_BUSH = "Prefabs/Vegetation/Bush/"


def _k(group, stage, guid, path, top, half, smin, smax) -> CorridorKind:
    return CorridorKind(TreeKind(guid, path, 0.0, smin, smax), group, stage, top, half)


# Scales are the 5th to 95th percentile of the same prefab along Everon's
# roads (config.shrub_lines) where it was measured there, else 0.8 to 1.2.
RASPBERRY_0 = _k("bush", 0, "5D1A7A4A41161E8A", _BUSH + "b_rubus_idaeus_0s.et", 0.86, 0.90, 0.83, 1.19)
RASPBERRY_1 = _k("bush", 1, "2A1012C2B5B4F1FA", _BUSH + "b_rubus_idaeus_1s.et", 1.22, 1.54, 0.81, 1.28)
HAZEL_0 = _k("bush", 0, "B48B7DD4E1C5FE40", _BUSH + "b_corylus_avellana_0.et", 3.36, 2.08, 0.41, 0.70)
HAZEL_0L = _k("bush", 0, "AD7EFA7B1214DD21", _BUSH + "b_corylus_avellana_0l.et", 3.95, 3.17, 0.45, 0.70)
HAZEL_1 = _k("bush", 1, "A35E15EBC6033C07", _BUSH + "b_corylus_avellana_1.et", 3.36, 2.08, 0.70, 1.20)
HAZEL_1L = _k("bush", 1, "DA7492F3E6B63251", _BUSH + "b_corylus_avellana_1l.et", 3.95, 3.17, 0.70, 1.15)
SALLOW_0 = _k("bush", 0, "79545A04A5051E53", _BUSH + "b_salix_cinerea_0.et", 1.35, 1.09, 0.78, 1.23)
SALLOW_1 = _k("bush", 1, "9CC816FDA9E08938", _BUSH + "b_salix_cinerea_1.et", 3.77, 2.81, 0.77, 1.18)
SALLOW_1W = _k("bush", 1, "932E56F57F6F0C9A", _BUSH + "b_salix_cinerea_1w.et", 3.02, 3.81, 0.68, 1.21)
JUNIPER_0 = _k("bush", 0, "3B137DBFF3AF57C6", _BUSH + "b_juniperus_communis_0.et", 1.23, 1.25, 0.85, 1.19)
JUNIPER_1S = _k("bush", 1, "797885BBBC1FEFA0", _BUSH + "b_juniperus_communis_1s.et", 4.47, 2.05, 0.76, 1.11)
JUNIPER_2W = _k("bush", 2, "B1062DFA6850D829", _BUSH + "b_juniperus_communis_2w.et", 1.79, 2.81, 0.80, 1.20)
ROSE_0 = _k("bush", 0, "1F1980176A5052DC", _BUSH + "b_rosa_canina_0s.et", 0.94, 1.03, 0.91, 1.24)
ROSE_1 = _k("bush", 1, "6813E89F9EF2BDAC", _BUSH + "b_rosa_canina_1s.et", 1.80, 1.24, 0.80, 1.25)

BIRCH_0 = _k("young", 0, "531BB93086610CA1", _TREE + "t_betula_pendula_0.et", 1.49, 0.58, 0.64, 1.30)
SPRUCE_0 = _k("young", 0, "053196EF2505964A", _TREE + "t_picea_abies_0.et", 2.14, 1.03, 0.69, 1.20)
PINE_0F = _k("young", 0, "62F83A9D7FC42B7A", _TREE + "t_pinus_sylvestris_0f.et", 2.53, 1.07, 0.80, 1.20)
PINE_0S = _k("young", 0, "D174C13435C394FF", _TREE + "t_pinus_sylvestris_0s.et", 2.44, 0.99, 0.80, 1.20)
HORNBEAM_0 = _k("young", 0, "79BC4FC331405E37", _TREE + "t_carpinus_betulus_0.et", 1.57, 0.51, 0.79, 1.20)
BIRCH_1SW = _k("young", 1, "960EA50FD57CD7D5", _TREE + "t_betula_pendula_1sw.et", 4.19, 1.62, 0.80, 1.19)
BIRCH_1F = _k("young", 1, "F1DB9A8115310093", _TREE + "t_betula_pendula_1f.et", 5.22, 1.50, 0.81, 0.95)
SPRUCE_1S = _k("young", 1, "CED0732AEAD82213", _TREE + "t_picea_abies_1s.et", 4.49, 2.26, 0.66, 1.11)
PINE_1F = _k("young", 1, "9C6CE0F73E3AED80", _TREE + "t_pinus_sylvestris_1f.et", 4.06, 1.37, 0.80, 1.20)
PINE_1S = _k("young", 1, "2FE01B5E743D5205", _TREE + "t_pinus_sylvestris_1s.et", 2.69, 1.19, 0.73, 1.17)
ROWAN_1W = _k("young", 1, "3475D26BFBAD50D5", _TREE + "t_sorbus_aucuparia_1w.et", 4.37, 2.22, 0.80, 1.14)

# Wood small-reed (bergrör), the grass of Swedish clearings, and dwarf
# birch. Only the base folder holds them (no PrefabLibrary twin).
REED_GRASS_1 = _k("tuft", 1, "F10E2D0423AC5D19",
                  _RAW_BUSH + "Calamagrostis_epigejos/B_Calamagrostis_epigejos_1.et", 0.99, 0.97, 0.80, 1.20)
REED_GRASS_2 = _k("tuft", 2, "9D5A19E49F68D237",
                  _RAW_BUSH + "Calamagrostis_epigejos/B_Calamagrostis_epigejos_2.et", 1.62, 1.84, 0.80, 1.20)
DWARF_BIRCH_0 = _k("tuft", 0, "75CEDC0C3B9CCE14",
                   _RAW_BUSH + "Betula_Nana/b_betula_nana_0.et", 0.66, 1.01, 0.80, 1.20)
DWARF_BIRCH_1 = _k("tuft", 1, "905290F53779597F",
                   _RAW_BUSH + "Betula_Nana/b_betula_nana_1.et", 0.92, 1.84, 0.80, 1.20)

# --- The mix, by the forest the corridor cuts -------------------------------------
# (prefab, weight) per group. Coniferous: juniper, pine and spruce regrowth;
# birch and mixed forest: birch, sallow, hazel and rowan. Raspberry leads
# everywhere, as on Everon's HV_02 spans.
_Mix = tuple[tuple[CorridorKind, float], ...]

_BUSHES_CONIFEROUS: _Mix = (
    (RASPBERRY_0, 16), (RASPBERRY_1, 14), (JUNIPER_0, 14), (JUNIPER_2W, 10), (JUNIPER_1S, 6),
    (SALLOW_0, 10), (SALLOW_1, 4), (SALLOW_1W, 4), (HAZEL_0, 6), (HAZEL_0L, 4), (HAZEL_1, 3),
    (HAZEL_1L, 3), (ROSE_0, 3), (ROSE_1, 3),
)
_BUSHES_LEAFY: _Mix = (
    (RASPBERRY_0, 14), (RASPBERRY_1, 14), (HAZEL_0, 10), (HAZEL_0L, 8), (HAZEL_1, 8),
    (HAZEL_1L, 8), (SALLOW_0, 12), (SALLOW_1, 6), (SALLOW_1W, 6), (JUNIPER_0, 4),
    (JUNIPER_2W, 3), (ROSE_0, 4), (ROSE_1, 3),
)
_TUFTS: _Mix = ((REED_GRASS_1, 45), (REED_GRASS_2, 35), (DWARF_BIRCH_0, 10), (DWARF_BIRCH_1, 10))
_TUFTS_LEAFY: _Mix = ((REED_GRASS_1, 55), (REED_GRASS_2, 45))

CORRIDOR_MIX: dict[str, dict[str, _Mix]] = {
    CONIFEROUS: {
        "bush": _BUSHES_CONIFEROUS,
        "young0": ((SPRUCE_0, 35), (PINE_0F, 20), (PINE_0S, 20), (BIRCH_0, 25)),
        "young1": ((SPRUCE_1S, 33), (PINE_1F, 20), (PINE_1S, 20), (BIRCH_1SW, 14), (BIRCH_1F, 8),
                   (ROWAN_1W, 5)),
        "tuft": _TUFTS,
    },
    MIXED: {
        "bush": _BUSHES_LEAFY,
        "young0": ((BIRCH_0, 45), (SPRUCE_0, 35), (PINE_0F, 10), (PINE_0S, 10)),
        "young1": ((BIRCH_1SW, 29), (BIRCH_1F, 26), (SPRUCE_1S, 30),
                   (PINE_1S, 5), (ROWAN_1W, 10)),
        "tuft": _TUFTS,
    },
    DECIDUOUS: {
        "bush": _BUSHES_LEAFY,
        "young0": ((BIRCH_0, 70), (SPRUCE_0, 20), (HORNBEAM_0, 10)),
        "young1": ((BIRCH_1SW, 40), (BIRCH_1F, 40), (ROWAN_1W, 12), (SPRUCE_1S, 8)),
        "tuft": _TUFTS_LEAFY,
    },
}


def _all_kinds() -> tuple[CorridorKind, ...]:
    seen: dict[str, CorridorKind] = {}
    for mixes in CORRIDOR_MIX.values():
        for mix in mixes.values():
            for kind, _ in mix:
                seen.setdefault(kind.kind.guid, kind)
    return tuple(seen.values())


# Every prefab the corridor plants, in a fixed order (a planted object's
# ``kind`` indexes CORRIDOR_SPECIES), then the stumps.
CORRIDOR_KINDS: tuple[CorridorKind, ...] = _all_kinds()


def _stump_kinds() -> tuple[TreeKind, ...]:
    seen: dict[str, TreeKind] = {}
    for species in CORRIDOR_STUMP_SPECIES.values():
        for kind in species:
            seen.setdefault(kind.guid, kind)
    return tuple(seen.values())


CORRIDOR_STUMP_KINDS: tuple[TreeKind, ...] = _stump_kinds()
CORRIDOR_SPECIES: tuple[TreeKind, ...] = tuple(k.kind for k in CORRIDOR_KINDS) + CORRIDOR_STUMP_KINDS

# --- The corridor's floor (surface masks) ------------------------------------------
# Tall wild grass (the meadow surface, Grass_03) instead of forest floor,
# with heather (the heath surface) in patches where the forest is
# coniferous. Painted only inside the forest outlines, and only in a block
# that has room for the surface (MAX_SURFACES_PER_BLOCK): where there is
# none the forest floor stays.
CORRIDOR_SURFACE_ENABLED = True
CORRIDOR_HEATH_SHARE = 0.35         # of the corridor in coniferous forest
CORRIDOR_HEATH_PATCH_M = 30.0
CORRIDOR_HEATH_SEED = 636
# The floor fades over this at the corridor's side, like a forest's edge.
CORRIDOR_SURFACE_EDGE_M = 4.0
