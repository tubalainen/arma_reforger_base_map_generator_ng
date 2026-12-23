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

# --- Step 2 (#369): junction, step-down and substation prefabs -------------
# Paths and GUIDs from the game rdb; slot groups from each .et
# (m_aCableSlotGroups, with the cable type and connectivity); bounds measured
# on Workbench 1.9.0.42 (plan §2.3). All are RELATIVE_Y: the pole classes
# inherit 0x80403, and the kiosk and the 110 kV station came back at
# 10 m + terrain when created at y 10.

# Where three or more distribution lines meet. The SAME_LINE group is the
# normal pole's (the line passes along local Z); the two OTHER_LINE groups
# take branches leaving to local -X and +X.
HV_03_POLE_JUNCTION = PolePrefab(
    "HV_03_pole_junction", f"{_POWER}/PowerLine_HV_03/PowerLine_HV_03_pole_junction.et",
    "616CB4661FC446AE", "SCR_JunctionPowerPole",
    ((-1.387, 9.036, 0.0), (-0.002, 10.891, 0.0), (1.353, 9.081, 0.054)),
    (-1.462, -1.66, -1.169), (1.429, 11.02, 1.269),
)
HV_03_JUNCTION_LEFT: tuple[Slot, ...] = ((-0.825, 7.317, -1.079), (-0.825, 7.357, 0.0), (-0.795, 7.397, 1.122))
HV_03_JUNCTION_RIGHT: tuple[Slot, ...] = ((1.135, 7.21, 1.171), (1.135, 7.322, -0.018), (1.135, 7.297, -1.005))
# A distribution line ending where a low-voltage line starts: the end pole's
# three HV slots (to its +Z, so it faces its line) and one LV slot behind.
HV_03_POLE_END_STEP_DOWN = PolePrefab(
    "HV_03_pole_end_step_down", f"{_POWER}/PowerLine_HV_03/PowerLine_HV_03_pole_end_step_down.et",
    "B21943E3EF11015C", "SCR_JunctionPowerPole",
    ((-1.409, 8.808, 1.108), (0.0, 8.808, 1.108), (1.379, 8.808, 1.108)),
    (-1.514, -0.683, -1.568), (1.488, 9.032, 1.44),
)
HV_03_STEP_DOWN_LV: tuple[Slot, ...] = ((-0.488, 8.98, -1.515),)
# Where three or more low-voltage lines meet: one slot takes them all.
LV_01_POLE_JUNCTION = PolePrefab(
    "PowerLine_01_pole_small_hook_junction",
    f"{_POWER}/PowerLine_01/PowerLine_01_pole_small_hook_junction.et",
    "69E72A5198467474", "SCR_JunctionPowerPole",
    ((0.0, 7.8, 0.0),),
    (-0.205, -1.645, -0.206), (0.352, 8.071, 0.203),
)

_STATIONS = "Prefabs/Structures/Infrastructure/Power"
# The kiosk transformer: a distribution line in on its +Z face (the upper row
# of its six HV slots), out again on its -Z face (OTHER_LINE), and one LV
# slot on the -Z face. A substation at a distribution line's end, and the
# step-down where a low-voltage line leaves a distribution line that goes on.
KIOSK = PolePrefab(
    "TransformerSubstation_01", f"{_STATIONS}/TransformerSubstation_01/TransformerSubstation_01.et",
    "A54F6416C3A6A4D7", "SCR_DestructibleBuildingEntity",
    ((-0.352, 6.661, 2.25), (0.293, 6.66, 2.25), (0.78, 6.682, 2.264)),
    (-1.931, -3.0, -2.292), (2.161, 8.211, 2.328),
)
KIOSK_HV_OUT: tuple[Slot, ...] = ((-0.618, 6.029, -2.21), (-0.26, 6.01, -2.21), (0.276, 5.979, -2.221))
KIOSK_LV: tuple[Slot, ...] = ((0.27, 5.999, -2.22),)
# The 110 kV yard: three EHV slots on its gantry at the -Z edge, 10.15 m up.
# Where a transmission line ends at a substation.
STATION_110KV = PolePrefab(
    "TransformerStation110kV_E_01_simple_v1",
    f"{_STATIONS}/TransformerStation110kV_E_01/TransformerStation110kV_E_01_simple_v1.et",
    "BE3D31D8919CA073", "SCR_DestructibleBuildingEntity",
    ((-3.5, 10.15, -11.65), (0.1, 10.15, -11.65), (3.52, 10.15, -11.65)),
    (-6.444, -1.33, -11.734), (6.558, 16.262, 9.736),
)

# A line end this close to a substation's fence (or to a substation node)
# ends at the substation.
SUBSTATION_SNAP_M = 15.0
SUBSTATION_NODE_SNAP_M = 30.0
# A second transmission line into a substation that already has its 110 kV
# yard reaches the same gantry only if it comes in within this angle of the
# gantry's facing; otherwise it ends on its own pole outside the yard.
STATION_SHARED_MAX_DEG = 60.0
# Poles of a line ending at a station are dropped inside the station's
# footprint grown by this.
STATION_CLEAR_M = 2.0
# A low-voltage line end this close to a distribution pole steps down there.
STEP_DOWN_SNAP_M = 5.0

# --- Step 2 (#369): invented low-voltage feeders, owner decision D5 = A ----
# Off by default (``features.power_feeders``). Villages only: a cluster of
# buildings no mapped line serves gets one low-voltage line along the roads
# from the nearest distribution pole or kiosk. Nothing at high voltage is
# ever invented, and no wire goes to a house.

@dataclass(frozen=True)
class FeederRules:
    min_buildings: int = 5          # a village has this many buildings or more
    link_m: float = 60.0            # ...each within this of another in it
    served_m: float = 150.0         # a wire this close to any of them serves it
    max_road_m: float = 2000.0      # the feed point at most this far by road
    reach_m: float = 40.0           # a road point this close to a source is fed from it
    road_offset_m: float = 4.0      # poles this far beyond the road's edge
    densify_m: float = 20.0         # road graph step (sources near a long edge)
    voltage: str = "400"            # what the invented line is tagged
    skip_highways: tuple[str, ...] = (
        "footway", "path", "cycleway", "steps", "pedestrian", "bridleway", "corridor",
    )


FEEDERS = FeederRules()

# --- Step 3 (#370): national line data fills OSM's gaps ---------------------
# OSM wins: a national line within this of an OSM power line is dropped
# there; what is left must be at least NATIONAL_MIN_M long. A cut end within
# NATIONAL_JOIN_M of a kept line's end is joined to it; a source with a
# wider buffer (NATIONAL_GAP_BUFFER_BY_SOURCE) joins as much further, since
# its cut ends lie that much further out.
NATIONAL_GAP_BUFFER_M = 30.0
NATIONAL_MIN_M = 40.0
NATIONAL_JOIN_M = 45.0
# Inside the buffer, a national line more than this off the kept line's
# direction crosses it rather than running along it, and is not cut.
NATIONAL_CROSS_DEG = 30.0
# Where along the piece that is judged (shares of its length), and how far
# either way the direction of each line is read there. Three places and the
# majority: a piece that follows a kept line round a bend is not a crossing,
# whatever its two ends do (#674).
NATIONAL_CROSS_SAMPLES = (0.25, 0.5, 0.75)
NATIONAL_CROSS_WINDOW_M = 5.0

# Norway: NVE Nettanlegg4 (open ArcGIS service, no key).
NVE_QUERY_URL = "https://kart.nve.no/enterprise/rest/services/Nettanlegg4/MapServer/{layer}/query"
# Overhead-line layers: id -> name. Sea cables (3) are not overhead.
NVE_LAYERS = {0: "Transmisjonsnett luftledning", 1: "Regionalnett luftledning", 2: "Distribusjonsnett"}
NVE_MAST_LAYER = 4          # "Master og stolper"
# A line with no spenning_kv takes its grid level's usual voltage.
NVE_DEFAULT_V = {0: 300000, 1: 66000, 2: 22000}
# A line vertex this close to an NVE mast is a support.
NVE_MAST_SNAP_M = 3.0

# A source's own buffer where its lines sit farther from OSM's than NVE's
# do (Topografi 50 is generalised for 1:50 000).
NATIONAL_GAP_BUFFER_BY_SOURCE = {"lantmateriet": 50.0}
# A pole on a national line that stands on a road, railway, building or
# water, and cannot slide off it within the family's nudge, may move up to
# that source's buffer along or across the line: the source places its
# lines tens of metres off anyway. Searched on a grid of this step, the
# smallest move first, never past the family's span cap.
NATIONAL_POLE_STEP_M = 2.0

# Sweden: Lantmäteriet Topografi 50, layer ledningslinje, by objekttypnr.
# No voltage figure in the product: each type gets a nominal one, and the
# class follows from it as for an OSM line (family_for). Telefonledning
# (1707) is not a power line and is skipped.
TOPOGRAFI_TYPES = {
    1702: {"name": "Kraftledning stam", "voltage": 400000, "cables": 3},     # > 200 kV
    1703: {"name": "Kraftledning region", "voltage": 130000, "cables": 3},   # 25-200 kV
    1704: {"name": "Kraftledning fördelning", "voltage": 20000, "cables": 3},  # 6-24 kV, mountains only
}

_WIRE = "Assets/Structures/Infrastructure/Power/Powerlines/data"
EHV_WIRE = f"{{AA7D53B131495BB1}}{_WIRE}/EHV_powerline_wire.emat"
HV_02_WIRE = f"{{65F9E303C0BAB226}}{_WIRE}/HV_02_powerline_wire.emat"
HV_03_WIRE = f"{{DBCB509A5CEE0488}}{_WIRE}/HV_03_powerline_wire.emat"
LV_WIRE = f"{{DEA1487EB64DB0C9}}{_WIRE}/WoodenSmall_01_powerline.emat"

# The wire prefab is shared with the rail catenary: config/powerline.py and
# services/powerline_writer.py (#365).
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
# #784: an added pole on blocked ground (a road, a building, a pitch, water)
# that its family's nudge cannot free is set again along the line, with up to
# this many added neighbours on each side, or with one more pole. No span
# passes the family's cap, or gets shorter than this share of the vanilla span.
RESPACE_NEIGHBOURS = 3
RESPACE_STEP_M = 2.0
RESPACE_MIN_SPAN_SHARE = 0.3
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
# Step 2 (#369): where lines end or step down. A substation is a closed way
# (its fence) or a node; a transformer is a node, usually on a pole.
SUBSTATION_VALUE = "substation"
TRANSFORMER_VALUE = "transformer"
# `line=*` sub-tags that are substation internals, not a line.
EXCLUDED_LINE_TAGS = ("bay", "busbar")
EXCLUDED_LOCATIONS = ("underground", "underwater")
