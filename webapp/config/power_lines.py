"""Power lines (#361, step 1): OpenStreetMap lines with base-game poles and wires.

Every prefab below was measured on Workbench 1.9.0.42 (lane H, 2026-12-08;
``docs/plans/POWERLINE_PLAN.md`` §2.3 and §5.1):

* path and GUID come from the game's ``resourceDatabase.rdb``;
* the wire slots (local x, y, z, +Y up) come from each pole's ``.et``
  (``m_aSlots``), grouped by cable type;
* every pole is ``SCR_PowerPole`` with the inherited flags ``0x80403``, which
  include RELATIVE_Y: a pole written at y 10 came back at 10 m above the
  terrain, so the layer gives the height above the built ground (0);
* the wire materials are the ones the vanilla ``PG_*`` generator prefabs use
  (``Prefabs/WEGenerators/Powerline/``);
* the vanilla span is that generator's ``m_fDistance``. The census of
  Everon, Arland and Cain found every family's pole spacing p90 at exactly
  that value: Bohemia never ships a span over 130 m.

The owner's decision D3 (2026-12-09): real tower positions, every span capped
at 1.5 x the family's vanilla span; longer spans get evenly spaced extra
poles, and a stretch without mapped towers is filled at the vanilla span.
The wire's sag is the engine's (``PowerlineEntity`` has no sag or tension
setting), so the cap is the only lever on how a span looks.
"""

from __future__ import annotations

from dataclasses import dataclass

Slot = tuple[float, float, float]


@dataclass(frozen=True)
class PolePrefab:
    """A measured base-game pole. ``slots`` are the wire ends of one cable
    group, in the prefab's own order (slot i joins slot i)."""
    key: str
    path: str
    guid: str
    cls: str
    slots: tuple[Slot, ...]
    # Measured local bounds (mins, maxs), metres. The foot is at y 0.
    bounds_min: Slot
    bounds_max: Slot


@dataclass(frozen=True)
class PowerFamily:
    """One kind of line: its poles, its wire and its rules."""
    key: str
    pole: PolePrefab
    # The pole at a real end of a line (a dead end inside the map). None:
    # the family's normal pole stands there too.
    end_pole: PolePrefab | None
    wire_material: str
    # Vanilla span (the generator's m_fDistance) and the D3 cap.
    vanilla_span_m: float
    max_span_m: float
    # Half-width of the cut through the forest (decision D6).
    corridor_half_width_m: float
    # The lowest wire must stay this high above the built ground along the
    # straight line between the slots.
    min_clearance_m: float
    # How far a pole may slide along its line to get off a road, a railway,
    # a building or water (plan §3.3).
    nudge_m: float


_POWER = "Prefabs/Structures/Infrastructure/Power/Powerlines"

EHV_01_POLE = PolePrefab(
    "EHV_01_pole", f"{_POWER}/PowerLine_EHV_01/PowerLine_EHV_01_pole.et",
    "EF15854B7FFDCD2B", "SCR_PowerPole",
    ((2.54, 20.06, 0.0), (3.35, 16.5, 0.0), (2.55, 12.98, 0.0),
     (-2.54, 20.06, 0.0), (-3.35, 16.5, 0.0), (-2.55, 12.98, 0.0)),
    (-3.675, -2.012, -1.477), (3.675, 25.453, 1.477),
)
EHV_01_HALFPOLE = PolePrefab(
    "EHV_01_halfpole", f"{_POWER}/PowerLine_EHV_01/PowerLine_EHV_01_halfpole.et",
    "DF1D2B1939A798B8", "SCR_PowerPole",
    ((2.54, 20.06, 0.0), (2.55, 14.8, 0.0), (-3.35, 17.45, 0.0)),
    (-3.675, -2.012, -1.477), (2.865, 25.453, 1.477),
)
# Two groups of six slots, 0.1 m apart in z (one per side of the arm). The
# first group is used at both ends of a span: the wire end lands within
# 0.1 m of the group the vanilla generator would pick.
HV_02_POLE = PolePrefab(
    "HV_02_pole", f"{_POWER}/PowerLine_HV_02/PowerLine_HV_02_pole.et",
    "BA6809BF385C961A", "SCR_PowerPole",
    ((1.69, 14.59, -0.05), (2.22, 11.86, -0.05), (1.69, 9.13, -0.05),
     (-1.69, 14.59, -0.05), (-2.22, 11.86, -0.05), (-1.69, 9.13, -0.05)),
    (-2.336, -1.223, -0.695), (2.336, 15.444, 0.695),
)
HV_03_POLE = PolePrefab(
    "HV_03_pole", f"{_POWER}/PowerLine_HV_03/PowerLine_HV_03_pole.et",
    "7A54E4814FBE393B", "SCR_PowerPole",
    ((-1.38, 9.0, 0.0), (0.0, 11.0, 0.0), (1.35, 9.05, 0.05)),
    (-1.455, -1.66, -0.179), (1.429, 11.02, 0.176),
)
# The end pole's slots sit 1.108 m to its local +Z: it is turned to face the
# line it ends.
HV_03_POLE_END = PolePrefab(
    "HV_03_pole_end", f"{_POWER}/PowerLine_HV_03/PowerLine_HV_03_pole_end.et",
    "D8D4DDE6F377BAEA", "SCR_PowerPole",
    ((-1.409, 8.808, 1.108), (0.0, 8.808, 1.108), (1.379, 8.808, 1.108)),
    (-1.514, -0.683, -1.568), (1.488, 9.032, 1.44),
)
LV_01_POLE = PolePrefab(
    "PowerLine_01_pole_small_hook", f"{_POWER}/PowerLine_01/PowerLine_01_pole_small_hook.et",
    "64EDA881A2C6291C", "SCR_PowerPole",
    ((0.25, 7.9, 0.0),),
    (-0.178, -1.645, -0.133), (0.352, 8.071, 0.133),
)
LV_01_POLE_END = PolePrefab(
    "PowerLine_01_pole_small_hook_end", f"{_POWER}/PowerLine_01/PowerLine_01_pole_small_hook_end.et",
    "BA7C46B956A247A1", "SCR_PowerPole",
    ((0.0, 7.75, 0.0),),
    (-0.205, -1.645, -0.206), (0.352, 8.071, 0.31),
)

_WIRE = "Assets/Structures/Infrastructure/Power/Powerlines/data"
EHV_WIRE = f"{{AA7D53B131495BB1}}{_WIRE}/EHV_powerline_wire.emat"
HV_02_WIRE = f"{{65F9E303C0BAB226}}{_WIRE}/HV_02_powerline_wire.emat"
HV_03_WIRE = f"{{DBCB509A5CEE0488}}{_WIRE}/HV_03_powerline_wire.emat"
LV_WIRE = f"{{DEA1487EB64DB0C9}}{_WIRE}/WoodenSmall_01_powerline.emat"

# The wire entity every vanilla world uses (census: all 2 257 wires on
# Everon): Powerline.et -> Powerline_Base.et, which adds the wire's
# destruction phases. A bare PowerlineEntity has none.
WIRE_CLASS = "PowerlineEntity"
WIRE_PREFAB = "{613763D114E7CD1C}Prefabs/WEGenerators/Powerline/Powerline.et"
# Cable ids of the power layer; the rail catenary uses 0x5A1E....
CABLE_ID_BASE = 0x50E1000000000000

# The cap on a span (decision D3) is this times the vanilla span.
SPAN_CAP_FACTOR = 1.5
# The generator script skips a cable longer than this (MAX_CABLE_LENGTH).
MAX_CABLE_LENGTH_M = 500.0


def _family(key, pole, end_pole, wire, vanilla, corridor, clearance, nudge) -> PowerFamily:
    return PowerFamily(key, pole, end_pole, wire, vanilla, round(vanilla * SPAN_CAP_FACTOR, 1),
                       corridor, clearance, nudge)


FAMILIES: dict[str, PowerFamily] = {
    # >= 220 kV: the lattice EHV pylon (two circuits, six wires).
    "ehv": _family("ehv", EHV_01_POLE, None, EHV_WIRE, 130.0, 20.0, 7.0, 15.0),
    # The same pylon with one circuit (circuits=1 or cables=3).
    "ehv_half": _family("ehv_half", EHV_01_HALFPOLE, None, EHV_WIRE, 130.0, 20.0, 7.0, 15.0),
    # 45-150 kV, and a `line` without a voltage: the metal lattice pole.
    "hv": _family("hv", HV_02_POLE, None, HV_02_WIRE, 80.0, 12.0, 7.0, 15.0),
    # Distribution: < 45 kV, a `minor_line` with a voltage, or a long-spaced
    # `minor_line` without one. The wooden three-wire pole.
    "distribution": _family("distribution", HV_03_POLE, HV_03_POLE_END, HV_03_WIRE, 50.0, 6.0, 6.0, 8.0),
    # Low voltage: a short-spaced `minor_line` without a voltage. One wire;
    # no corridor, it follows the roads.
    "lv": _family("lv", LV_01_POLE, LV_01_POLE_END, LV_WIRE, 35.0, 0.0, 5.0, 8.0),
}

# Voltage bands, volts (plan §3.4).
EHV_MIN_V = 220_000
HV_MIN_V = 45_000
DISTRIBUTION_MIN_V = 6_000
# A `minor_line` without a voltage is distribution when the median spacing
# of its mapped poles is at least this, else low voltage. Measured on
# Lillehammer against NVE: 22 kV ways have a median of 78 m, the ways NVE
# does not hold (below 1 kV) 40 m.
MINOR_LINE_SPAN_SPLIT_M = 55.0

# A way where at least this share of the vertices are mapped supports uses
# every vertex as a support; otherwise only the mapped ones, plus a pole at
# every bend sharper than BEND_DEG.
ALL_VERTICES_SUPPORT_SHARE = 0.8
BEND_DEG = 15.0
# Ways of the same family closer than this end to end are one line.
MERGE_GAP_M = 1.0
# Poles of the same family this close are one pole (a line that ends on
# another one's pole).
SHARED_POLE_M = 3.0
# No pole within this of the terrain's edge; a line cut there ends on a
# normal pole.
EDGE_M = 2.0
# Sampling of the straight line between two slots against the ground.
CLEARANCE_STEP_M = 5.0
# At most this many poles are added inside one span for ground clearance.
CLEARANCE_MAX_EXTRA = 3

# OSM values.
LINE_VALUES = ("line", "minor_line")
SUPPORT_VALUES = ("tower", "pole", "portal", "terminal")
# `line=*` sub-tags that are substation internals, not a line.
EXCLUDED_LINE_TAGS = ("bay", "busbar")
EXCLUDED_LOCATIONS = ("underground", "underwater")
