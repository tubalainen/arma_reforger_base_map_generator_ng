"""A solid barrier where a road leaves the map (#893).

The terrain ends at its rectangle and a road that goes on in the real world
is cut there. Nothing stood at the cut, so a vehicle following the road at
speed drove off the terrain. A run of granite cliffs now stands across every
such road.

Why cliffs, and not a wall
--------------------------
Every wall family the generator lays (config.barriers) is an
``SCR_DestructibleEntity``: a vehicle breaks it. What stops a vehicle was
settled by a crash test, not by reading classes (issue #893, 2026-12-29,
game 1.9.0.42, dedicated server at 30 fps on GM_Arland). Each candidate was
stood across a flat strip and three vehicles were pushed into it: a UAZ-469
at 36 m/s (130 km/h), a Ural-4320 at 50 m/s and a BTR-70 at 60 m/s (216 km/h,
well above what either drives). With no barrier they ran on 59, 96 and 127 m.

* **GraniteCliff_01/02/03**: all nine runs stopped dead. The nose got 0.7 to
  2.7 m into the piece's box (the box is larger than the rock), the vehicle
  rose at most 0.4 m and stood still at the end. Chosen.
* GraniteRock_01 (7 m tall), the two concrete retaining walls (4 m) and the
  castle's outer wall also stopped all three. Not chosen: the cliffs are
  three times as tall, of a class that cannot be destroyed, and Arland
  already models exposed rock with them (config.stones, the census note).
* BlastCover_E_01 and Dragontooth_01 are ramps: they threw the vehicles up
  to 51 m into the air, and eight of the nine runs ended beyond the piece.
  Granite_Cluster_Large_01 is 0.7 m tall and was driven over.
* The breakwater stacks stopped most runs, but the Ural climbed 12 m up two
  of them and the BTR went over the sloped one.
* The generator's own concrete wall, stone wall and crash barrier let the
  Ural and the BTR through as if nothing stood there.

Paths and GUIDs: the game's ``resourceDatabase.rdb`` (1.9.0.42), checked by
tests/test_vanilla_resources.py. Class, box and RELATIVE_Y: measured in the
same run (``GetBounds`` and ``GetFlags`` on the spawned entity), which gave
for Granite_Boulder_01 the box the Workbench probe gave (config.landmarks).
None of the three is RELATIVE_Y: ``coords`` Y is a height above sea level.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EdgeBarrierPiece:
    """One piece of the barrier. It is laid with its local X along the run
    and its local -Z side toward the map: the side the test vehicles hit."""

    key: str
    path: str
    guid: str
    cls: str
    # coords Y is a height above the terrain (EntityFlags.RELATIVE_Y).
    relative_y: bool
    # Measured box (local metres): extent along X (the run) and Z (across).
    size_x: float
    size_z: float
    # The box centre's offset from the origin, in local X and Z.
    centre_x: float
    centre_z: float
    # Top and bottom of the box above the origin.
    top: float
    bottom: float
    # How often it is picked, against the others.
    weight: float = 1.0

    @property
    def reference(self) -> str:
        return "{" + self.guid + "}" + self.path


_GRANITE = "Prefabs/Rocks/Granite/"
_ROCK_CLASS = "SCR_IndestructibleEnvironmentalEntity"

EDGE_BARRIER_PIECES: tuple[EdgeBarrierPiece, ...] = (
    # mins (-7.916, -1.303, -3.352), maxs (8.964, 21.796, 5.450)
    EdgeBarrierPiece(
        key="GraniteCliff_01", path=_GRANITE + "GraniteCliff_01.et",
        guid="3F68EE5DCB004B10", cls=_ROCK_CLASS, relative_y=False,
        size_x=16.880, size_z=8.802, centre_x=0.524, centre_z=1.049,
        top=21.796, bottom=-1.303),
    # mins (-9.907, -2.321, -2.715), maxs (11.318, 21.838, 7.857)
    EdgeBarrierPiece(
        key="GraniteCliff_02", path=_GRANITE + "GraniteCliff_02.et",
        guid="533CDABD77C4C43E", cls=_ROCK_CLASS, relative_y=False,
        size_x=21.225, size_z=10.571, centre_x=0.705, centre_z=2.571,
        top=21.838, bottom=-2.321),
    # mins (-12.684, -1.603, -6.008), maxs (13.504, 22.372, 8.405)
    EdgeBarrierPiece(
        key="GraniteCliff_03", path=_GRANITE + "GraniteCliff_03.et",
        guid="B6A096447B215355", cls=_ROCK_CLASS, relative_y=False,
        size_x=26.187, size_z=14.413, centre_x=0.410, centre_z=1.199,
        top=22.372, bottom=-1.603),
)

# --- Which roads ------------------------------------------------------------
#
# Every road a vehicle is driven on, whatever its class: a forest track is
# driven fast too. Foot and cycle paths are left open (nobody arrives on one
# at speed, and a cliff across every trail end is a lot of rock). A tractor
# road counts as a road even where it arrives as a `highway=path`
# (Lantmäteriet's Traktorväg, #635): it is told by its road kind, never by
# its class. Open owner decision in #893.
EDGE_BARRIER_FOOT_CLASSES: frozenset[str] = frozenset({
    "path", "footway", "cycleway", "bridleway", "steps",
})

# --- Where the pieces stand --------------------------------------------------
#
# Where a road crosses the terrain's edge, the run lies PARALLEL TO THE EDGE,
# not square to the road: it is then inside the terrain whatever the road's
# angle, and neighbouring roads' runs join into one. The deepest piece's outer
# side is this far inside the terrain.
EDGE_BARRIER_INSET_M: float = 1.0
# A run never comes closer than this to the end of its side (the corner).
EDGE_BARRIER_END_INSET_M: float = 1.0
# How far the run reaches past the road's built width on each side, so a
# driver cannot simply steer round it. Open owner decision in #893.
EDGE_BARRIER_FLANK_M: float = 20.0
# A road meeting the edge at a flat angle crosses the barrier's line well
# before it crosses the edge. The run covers both places; the shift is capped
# at this many metres along the side per metre in from the edge (72 degrees
# off square).
EDGE_BARRIER_MAX_SKEW: float = 3.0
# Where a road stops short of the edge (config.roads ROAD_EDGE_*), the run
# stands ACROSS THE ROAD just past its end: such a road may run along the
# edge, and a barrier at the edge would then be hundreds of metres on. The
# deepest piece's near side is this far past the road's last point.
EDGE_BARRIER_ROAD_END_GAP_M: float = 3.0
# ... unless the road is heading for the edge and stops this close to it.
# Then there is no room for a run past its end (gap + the deepest piece + the
# inset is 18.4 m, more at an angle), and the road is treated as crossing the
# edge where its own line reaches it. Found on the first real map (a 1.8 km
# box at Garphyttan, margin 41 to 62 m): a track stopped 3 m inside the north
# edge and a service road 18 m inside the east one, and both runs lost their
# pieces as off the terrain.
EDGE_BARRIER_END_TO_EDGE_M: float = 30.0

# Neighbouring pieces overlap by this much along the run. Two boxes that
# touch are not two rocks that touch: the rock is smaller than its box.
# Tested (second run, same day): every ordered pair of the three cliffs side
# by side at this overlap, the UAZ at 36 m/s at the joint and 1.5 m to either
# side of it, the UAZ at 12 m/s and the BTR at 60 m/s. 45 of 45 stopped, the
# deepest nose 3.9 m into a 14.4 m box. Three pairs with no overlap also held
# (15 of 15, deepest 5.2 m); the overlap is margin, not a need found.
EDGE_BARRIER_OVERLAP_M: float = 3.0

# A piece stands with its origin on the LOWEST ground under its box, so no
# end of it hangs over a slope; the ground is read every this many metres.
EDGE_BARRIER_GROUND_STEP_M: float = 2.0
# Ground kept free of trees, shrubs and stones round each piece.
EDGE_BARRIER_TREE_CLEAR_M: float = 1.0
# ... and of lamps, edge posts and guard rails.
EDGE_BARRIER_OBJECT_CLEAR_M: float = 0.5
