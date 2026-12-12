"""Fences, walls, retaining walls and guard rails along OSM barriers (#389).

Owner's decisions, 2026-12-12: the four kinds below are laid (hedges are
#316's); each line is a PolylineShapeEntity with a vanilla wall generator
(``WallGeneratorEntity``) as a child and the pieces built inside it, the form
Workbench saves a built wall generator in; a guard rail mapped on or at the
carriageway is pushed out to the road's edge. Families, chosen from
Workbench captures of Everon: a plain fence is PoleFence_01 (fence_type
picks net, pipe railing or picket), a plain wall StoneWall_01 (material
picks brick or concrete), a retaining wall StoneWall_01 too (vanilla has no
generator for StoneRetainingWall_01), a guard rail CrashBarrier_01.

Constants only. The generator families, their pieces and the measured
lengths are below; the layout is ``services.barriers``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# OSM ``barrier=*`` values laid as lines.
BARRIER_WAY_VALUES: tuple[str, ...] = ("fence", "wall", "retaining_wall", "guard_rail")

# OSM ``barrier=*`` values of a node that is an opening in a line: the line
# is cut there (a gate, a stile). A way crossing the line opens it too,
# mapped node or not.
BARRIER_OPENING_VALUES: tuple[str, ...] = (
    "gate", "lift_gate", "swing_gate", "sliding_gate", "kissing_gate",
    "hampshire_gate", "wicket_gate", "bump_gate", "stile", "entrance",
    "cattle_grid", "turnstile", "full-height_turnstile", "chain",
    "motorcycle_barrier",
)


# --- Layout -----------------------------------------------------------------

# Clear of a road's built edge (half its built width from the centre line):
# a barrier crossing a road is cut there, which is also the opening a road
# makes in a fence.
BARRIER_ROAD_CLEARANCE_M = 0.5
# Half the gap cut round a mapped gate or stile node: a 3 m opening.
BARRIER_OPENING_HALF_M = 1.5
# Margin round buildings, standing water and bridge decks.
BARRIER_KEEP_OFF_M = 0.3
# Trees keep this far from a barrier's line.
BARRIER_TREE_CLEARANCE_M = 0.75
# Runs shorter than this (or than the family's shortest piece) are not laid.
BARRIER_MIN_RUN_M = 2.0
# A line's last piece may reach this far past its end (the generator's last
# object overshoots a short line); further, it is dropped.
BARRIER_END_TOLERANCE_M = 0.3
# Kept this far inside the terrain's edge.
BARRIER_TERRAIN_INSET_M = 1.0
# Longest straight segment of a run's line: the generator lays its pieces
# along straight 3D segments between ground heights. Longer than the
# longest piece (12.2 m), or the generator only finds room for its short
# ones: a piece must fit what is left of its segment. The pieces we write stand
# with their origin on the ground, as every loose piece on Everon and Arland
# does, whatever the chord.
BARRIER_DENSIFY_M = 12.5
# A guard rail vertex closer than half width + this to a road is a guard
# rail of that road ...
GUARD_RAIL_SNAP_M = 3.0
# ... and stands this far outside the built edge (owner, 2026-12-12).
GUARD_RAIL_EDGE_M = 0.5


# --- Families -----------------------------------------------------------------

@dataclass(frozen=True)
class WallPiece:
    """A wall piece prefab as the generator measures it: ``length`` is its
    local box along X (``MeasureEntity``, UseXAsForward), measured in
    Workbench 1.9.0.42; ``cls`` is its entity class."""

    path: str
    guid: str
    cls: str
    length: float
    weight: float = 1.0
    pre: float = 0.0
    post: float = 0.0

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


@dataclass(frozen=True)
class WallGroup:
    """A ``WallLengthGroup``: pieces picked by weight; its length is the
    longest piece's."""

    pieces: tuple

    @property
    def length(self) -> float:
        return max(p.length for p in self.pieces)

    def pick(self, u: float) -> WallPiece:
        total = sum(p.weight for p in self.pieces)
        if total <= 0:
            return self.pieces[0]
        acc = 0.0
        for p in self.pieces:
            acc += p.weight / total
            if u < acc:
                return p
        return self.pieces[-1]


@dataclass(frozen=True)
class WallFamily:
    """A vanilla wall generator prefab and what it lays, from its .et
    (defaults from WallGeneratorEntity.c where the .et sets nothing)."""

    key: str
    generator_path: str
    generator_guid: str
    groups: tuple                       # WallGroup, ascending length
    first: Optional[WallPiece] = None
    first_pre: float = 0.0
    first_post: float = 0.0
    first_offset_right: float = 0.0
    first_offset_up: float = 0.0
    last: Optional[WallPiece] = None
    last_pre: float = 0.0
    last_offset_right: float = 0.0
    last_offset_up: float = 0.0
    pre_padding: float = 0.0
    post_padding: float = 0.0
    overshoot: float = 0.5
    pre_pad_first: bool = True
    use_x_forward: bool = True
    rotate180: bool = False
    # Ours, not the generator's: tilt each piece along its segment.
    pitch_along: bool = False

    def group_under(self, remaining: float) -> Optional[WallGroup]:
        """The longest group strictly shorter than ``remaining``
        (``SCR_WallGroupContainer.GetRandomWall``)."""
        for group in reversed(self.groups):
            if group.length < remaining:
                return group
        return None


# The vanilla wall generators (Prefabs/WEGenerators/Walls) and the pieces
# they lay, written from the .et files by workbench/barrier389/emit.py; the
# lengths are the pieces' local X boxes probed in Workbench 1.9.0.42, the
# GUIDs checked against the game's resourceDatabase.rdb. Every piece is an
# SCR_DestructibleEntity whose height is above the ground (RELATIVE_Y).
FAMILIES: dict[str, WallFamily] = {
    "wooden_fence_01": WallFamily(
        "wooden_fence_01", "Prefabs/WEGenerators/Walls/Wooden/WG_WoodenFence_01.et", "1A61D6F828325773",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_01_2m.et", "62FAEE07088DB6C5", "SCR_DestructibleEntity", 2.057),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_01_4m.et", "12377CDE9AA9E376", "SCR_DestructibleEntity", 4.038),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_01_8m.et", "F3AC596DBEE14810", "SCR_DestructibleEntity", 8.038), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_01_4m_D.et", "6BF9F725B127D808", "SCR_DestructibleEntity", 4.042, weight=0.08),)),
        ),
        last=WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_01_Pole.et", "8D66287EE8B4C914", "SCR_DestructibleEntity", 0.083), last_pre=-0.065,
        pre_padding=0, post_padding=-0.095, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "wooden_fence_02": WallFamily(
        "wooden_fence_02", "Prefabs/WEGenerators/Walls/Wooden/WG_WoodenFence_02.et", "3D01BACFAD3B1797",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_02_2m.et", "685FBE4ABE9D4542", "SCR_DestructibleEntity", 2.561),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_02_4m.et", "18922C932CB910F1", "SCR_DestructibleEntity", 4.561),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_02_8m.et", "F909092008F1BB97", "SCR_DestructibleEntity", 9.011), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_02_4m_D.et", "65E7B36D8CD0D7D2", "SCR_DestructibleEntity", 4.938, weight=0.2, post=-0.37),)),
        ),
        last=WallPiece("PrefabLibrary/DefaultLibrary/Walls/Wooden/WoodenFence_02_Pole.et", "83786C36D543C6CE", "SCR_DestructibleEntity", 0.502), last_pre=-0.228,
        pre_padding=-0.248, post_padding=0.105, overshoot=0, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "pole_fence_01": WallFamily(
        "pole_fence_01", "Prefabs/WEGenerators/Walls/Pole/WG_PoleFence_01.et", "5B6E89F5F31C58DE",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_3m.et", "90681E1C28473DA8", "SCR_DestructibleEntity", 3.239),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_6m.et", "79BB355CA784598B", "SCR_DestructibleEntity", 6.270, weight=0.3), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_6m_A.et", "369C528573EF9512", "SCR_DestructibleEntity", 6.270, weight=0.3), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_6m_B.et", "5AC86665CF2B1A3C", "SCR_DestructibleEntity", 6.244, weight=0.3), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_D.et", "66A81F198B1F2D11", "SCR_DestructibleEntity", 2.530, weight=0.1, post=3.013), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_Pole.et", "312BE6887A00B8A9", "SCR_DestructibleEntity", 0.169, weight=0.1, post=3),)),
        ),
        last=WallPiece("PrefabLibrary/DefaultLibrary/Walls/Pole/PoleFence_01_3m_End.et", "0568EFE48849C7A8", "SCR_DestructibleEntity", 3.310), last_pre=-0.027,
        pre_padding=-0.083, post_padding=-0.154, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "net_fence_03": WallFamily(
        "net_fence_03", "Prefabs/WEGenerators/Walls/Net/WG_NetFence_03.et", "F16DA17D77523514",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Net/NetFence_03_2m.et", "664176B900CE86B2", "SCR_DestructibleEntity", 2.100),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Net/NetFence_03_4m.et", "168CE46092EAD301", "SCR_DestructibleEntity", 4.100),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Net/NetFence_03_8m.et", "F717C1D3B6A27867", "SCR_DestructibleEntity", 8.100), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Net/NetFence_03_4m_D.et", "C378176AB614B1FD", "SCR_DestructibleEntity", 4.100, weight=0.1), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Net/NetFence_03_D.et", "4ED2904BF79D37CC", "SCR_DestructibleEntity", 0.906, weight=0.1, post=4.5),)),
        ),
        last=WallPiece("PrefabLibrary/DefaultLibrary/Walls/Net/NetFence_03_Pole.et", "25E7C831EF87A0E1", "SCR_DestructibleEntity", 0.182), last_pre=0,
        pre_padding=0, post_padding=-0.09, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "pipe_railing_01": WallFamily(
        "pipe_railing_01", "Prefabs/WEGenerators/Walls/Pipe/WG_PipeRailing_01.et", "38FC6E018489D071",
        groups=(
            WallGroup((WallPiece("Prefabs/Structures/Walls/Pipe/PipeRailing_01/PipeRailing_01_3m.et", "3E76CAB74D4C2F0C", "SCR_DestructibleEntity", 3.020), WallPiece("Prefabs/Structures/Walls/Pipe/PipeRailing_01/PipeRailing_01_3m_Old.et", "D7770DA9643FC21C", "SCR_DestructibleEntity", 3.022, weight=0.5),)),
            WallGroup((WallPiece("Prefabs/Structures/Walls/Pipe/PipeRailing_01/PipeRailing_01_6m.et", "15BE3A6617F91789", "SCR_DestructibleEntity", 6.020), WallPiece("Prefabs/Structures/Walls/Pipe/PipeRailing_01/PipeRailing_01_6m_Old.et", "C555C1712226D272", "SCR_DestructibleEntity", 6.020, weight=0.5), WallPiece("Prefabs/Structures/Walls/Pipe/PipeRailing_01/PipeRailing_01_D.et", "00BB072FED5A1EAF", "SCR_DestructibleEntity", 0.456, weight=0.05, post=4.7),)),
        ),
        last=WallPiece("Prefabs/Structures/Walls/Pipe/PipeRailing_01/PipeRailing_01_Pole.et", "AAD15873D7C6A4F5", "SCR_DestructibleEntity", 0.100), last_pre=-0.036,
        pre_padding=-0.032, post_padding=0, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "stone_wall_01": WallFamily(
        "stone_wall_01", "Prefabs/WEGenerators/Walls/Stone/WG_StoneWall_01.et", "AFBC8775A67A25AB",
        groups=(
            WallGroup((WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_01/StoneWall_01_4m_A.et", "20304FC74D23C37F", "SCR_DestructibleEntity", 4.273), WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_01/StoneWall_01_4m_B.et", "781EA3F923020334", "SCR_DestructibleEntity", 4.317), WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_01/StoneWall_01_4m_D.et", "A0B6CA385A8B1D68", "SCR_DestructibleEntity", 4.270, weight=0.05),)),
        ),
        first=WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_01/StoneWall_01_start.et", "9A7FC9D9A8206B74", "SCR_DestructibleEntity", 2.353), first_pre=0, first_post=-0.5,
        last=WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_01/StoneWall_01_end.et", "3E1FF1C56363D645", "SCR_DestructibleEntity", 2.769), last_pre=-0.125,
        pre_padding=-0.175, post_padding=-0.373, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "stone_wall_02": WallFamily(
        "stone_wall_02", "Prefabs/WEGenerators/Walls/Stone/WG_StoneWall_02.et", "750314043E7EA87C",
        groups=(
            WallGroup((WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_02/StoneWall_02_4m_v1.et", "6B08AEEC99A1CFE8", "SCR_DestructibleEntity", 4.058, post=-0.2), WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_02/StoneWall_02_4m_v2.et", "1BF9335AB2008B33", "SCR_DestructibleEntity", 4.078, weight=0.25), WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_02/StoneWall_02_4m_v3.et", "FE657FA3BEE51C58", "SCR_DestructibleEntity", 4.058, weight=0.25), WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_02/StoneWall_02_d.et", "85D69C0818E79907", "SCR_DestructibleEntity", 4.212, weight=0.05),)),
        ),
        first=WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_02/StoneWall_02_end.et", "D84A36F4699A8743", "SCR_DestructibleEntity", 1.788), first_pre=0, first_post=-1.824,
        last=WallPiece("Prefabs/Structures/Walls/Stone/StoneWall_02/StoneWall_02_start.et", "AA29DDBF1CD8EE47", "SCR_DestructibleEntity", 1.873), last_pre=0,
        pre_padding=-0.035, post_padding=-0.2, overshoot=0.5, pre_pad_first=False, use_x_forward=True, rotate180=False,
    ),
    "brick_wall_02": WallFamily(
        "brick_wall_02", "Prefabs/WEGenerators/Walls/Brick/WG_BrickWall_02.et", "7100CD51E9E2CC67",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Brick/BrickWall_02_2m.et", "4546AD2CC984193B", "SCR_DestructibleEntity", 2.059),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Brick/BrickWall_02_4m.et", "358B3FF55BA04C88", "SCR_DestructibleEntity", 4.098),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Brick/BrickWall_02_8m.et", "D4101A467FE8E7EE", "SCR_DestructibleEntity", 8.044), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Brick/BrickWall_02_4m_D.et", "A86BB734C60AEF9C", "SCR_DestructibleEntity", 4.058, weight=0.1, post=2.761),)),
        ),
        last=WallPiece("PrefabLibrary/DefaultLibrary/Walls/Brick/BrickWall_02_Pole.et", "4EF4686F9F99FE80", "SCR_DestructibleEntity", 0.510), last_pre=-0.261,
        pre_padding=-0.217, post_padding=0, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "concrete_wall_01": WallFamily(
        "concrete_wall_01", "Prefabs/WEGenerators/Walls/Concrete/WG_ConcreteWall_01.et", "E00BA421CC399343",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_3m.et", "CAFF4B51059A0F81", "SCR_DestructibleEntity", 3.000),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_6m_A.et", "350B1D05E8446B1C", "SCR_DestructibleEntity", 6.005), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_6m_B.et", "595F29E55480E432", "SCR_DestructibleEntity", 6.017), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_6m_D_A.et", "2BA5C7F599779832", "SCR_DestructibleEntity", 6.005, weight=0.1), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_6m_D_B.et", "47F1F31525B3171C", "SCR_DestructibleEntity", 6.010, weight=0.1), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_D.et", "D242B6296793D56E", "SCR_DestructibleEntity", 3.012, weight=0.1, post=3), WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_Pole.et", "95A1D31077D47BEA", "SCR_DestructibleEntity", 0.208, weight=0.01, post=3),)),
        ),
        last=WallPiece("PrefabLibrary/DefaultLibrary/Walls/Concrete/ConcreteWall_01_Pole.et", "95A1D31077D47BEA", "SCR_DestructibleEntity", 0.208), last_pre=-0.099,
        pre_padding=-0.108, post_padding=0.026, overshoot=0.5, pre_pad_first=True, use_x_forward=True, rotate180=False,
    ),
    "crash_barrier_01": WallFamily(
        "crash_barrier_01", "Prefabs/WEGenerators/Walls/Crashbarrier/WG_CrashBarrier_01A.et", "D6BDCB7A8BDCB610",
        groups=(
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Infrastructure/Roads/CrashBarrier_01_4m_V1.et", "4A1FAB7E3F610EA9", "SCR_DestructibleEntity", 4.000), WallPiece("PrefabLibrary/DefaultLibrary/Infrastructure/Roads/CrashBarrier_01_4m_V2.et", "264B9F9E83A58187", "SCR_DestructibleEntity", 4.000),)),
            WallGroup((WallPiece("PrefabLibrary/DefaultLibrary/Infrastructure/Roads/CrashBarrier_01_8m_V1.et", "04A36304123DADEF", "SCR_DestructibleEntity", 8.000), WallPiece("PrefabLibrary/DefaultLibrary/Infrastructure/Roads/CrashBarrier_01_8m_V2.et", "68F757E4AEF922C1", "SCR_DestructibleEntity", 8.000),)),
        ),
        first=WallPiece("PrefabLibrary/DefaultLibrary/Infrastructure/Roads/CrashBarrier_01_Start.et", "979B717B2D7DE4F3", "SCR_DestructibleEntity", 0.291), first_pre=0, first_post=0,
        last=WallPiece("PrefabLibrary/DefaultLibrary/Infrastructure/Roads/CrashBarrier_01_End.et", "B62582848252DF2B", "SCR_DestructibleEntity", 0.657), last_pre=0,
        pre_padding=-0.05, post_padding=0, overshoot=0, pre_pad_first=False, use_x_forward=True, rotate180=False,
    ),
    "crash_barrier_e_01": WallFamily(
        "crash_barrier_e_01", "Prefabs/WEGenerators/Walls/Crashbarrier/WG_CrashBarrier_E_01.et", "3058725A52981080",
        groups=(
            WallGroup((WallPiece("Prefabs/Structures/Infrastructure/Barriers/CrashBarrier_E_01/CrashBarrier_E_01_3m.et", "F24ABA1DC86025DB", "SCR_DestructibleEntity", 3.202),)),
            WallGroup((WallPiece("Prefabs/Structures/Infrastructure/Barriers/CrashBarrier_E_01/CrashBarrier_E_01_6m.et", "3E32CCC5E9979C47", "SCR_DestructibleEntity", 6.205),)),
            WallGroup((WallPiece("Prefabs/Structures/Infrastructure/Barriers/CrashBarrier_E_01/CrashBarrier_E_01_12m.et", "B7CF685E88661983", "SCR_DestructibleEntity", 12.200),)),
        ),
        first=WallPiece("Prefabs/Structures/Infrastructure/Barriers/CrashBarrier_E_01/CrashBarrier_E_01_start.et", "47BFA5816C1D52F2", "SCR_DestructibleEntity", 3.536), first_pre=0, first_post=-0.49,
        last=WallPiece("Prefabs/Structures/Infrastructure/Barriers/CrashBarrier_E_01/CrashBarrier_E_01_end.et", "AEF58C5DB49ED596", "SCR_DestructibleEntity", 3.536), last_pre=-0.06,
        pre_padding=-0.05, post_padding=-0.13, overshoot=0, pre_pad_first=False, use_x_forward=True, rotate180=False,
    ),
}

# fence_type values (OSM) and the family each is laid with.
_FENCE_BY_TYPE: dict[str, str] = {
    "chain_link": "net_fence_03", "metal": "net_fence_03", "mesh": "net_fence_03",
    "wire": "net_fence_03", "barbed_wire": "net_fence_03", "electric": "net_fence_03",
    "railing": "pipe_railing_01", "metal_bars": "pipe_railing_01", "pipe": "pipe_railing_01",
    "picket": "wooden_fence_01", "wood": "pole_fence_01", "split_rail": "pole_fence_01",
    "pole": "pole_fence_01", "rail": "pole_fence_01",
}
_FENCE_DEFAULT = "pole_fence_01"
# wall=* / material=* values and the family each is laid with.
_WALL_BY_MATERIAL: dict[str, str] = {
    "brick": "brick_wall_02", "concrete": "concrete_wall_01",
    "concrete_panel": "concrete_wall_01", "reinforced_concrete": "concrete_wall_01",
    "noise_barrier": "concrete_wall_01", "stone": "stone_wall_01",
    "dry_stone": "stone_wall_01",
}
_WALL_DEFAULT = "stone_wall_01"
_RETAINING_DEFAULT = "stone_wall_01"
_GUARD_RAIL = "crash_barrier_01"


def family_key(props: dict) -> Optional[str]:
    """The FAMILIES key an OSM barrier way is laid with, or None."""
    kind = props.get("type") or ""
    if kind == "fence":
        return _FENCE_BY_TYPE.get((props.get("fence_type") or "").lower(), _FENCE_DEFAULT)
    if kind in ("wall", "retaining_wall"):
        for tag in ("wall", "material"):
            key = _WALL_BY_MATERIAL.get((props.get(tag) or "").lower())
            if key:
                return key
        return _WALL_DEFAULT if kind == "wall" else _RETAINING_DEFAULT
    if kind == "guard_rail":
        return _GUARD_RAIL
    return None


def family_for(props: dict) -> Optional[WallFamily]:
    """The wall family an OSM barrier way is laid with, or None."""
    key = family_key(props)
    return FAMILIES.get(key) if key else None
