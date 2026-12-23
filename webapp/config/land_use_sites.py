"""Cemeteries, allotments, playgrounds (#566) and football pitches (#736):
walls, graves, plots, play equipment and goals inside the land-use areas OpenStreetMap maps as
``landuse=cemetery`` (and ``amenity=grave_yard``), ``landuse=allotments``
and ``leisure=playground``.

Prefabs: path and GUID from the game's resourceDatabase.rdb (1.9.0.42);
class, RELATIVE_Y and box from the feature-mapping probe (Workbench
1.9.0.42, 2026-12-16), copied to tests/fixtures/land_use_sites_566_measured.jsonl
and checked against it. The shed is the one config.buildings already
measured (Shed_01).

Layouts come from a census of how the base game places the same objects:
the 2026-12-15 entity dumps of Everon (Eden) and Arland
(workbench/crossing/run_<World>_ARBMG_ForestDecoCensusPlugin, every editor
entity with prefab, position, yaw and scale), analysed by
output/tmp/566/census*.py on the dev host. Everon: 381 grave frames and 313
headstones in 11 cemeteries, 29 playground pieces (5 sites of 3 or more).
Arland: 36 frames and 39 headstones in 2 cemeteries, no playground.
Where the census has nothing to say, the value is the owner's default and
says so.
"""

from __future__ import annotations

from dataclasses import dataclass

from config.forest_trees import TreeKind


@dataclass(frozen=True)
class SitePrefab:
    """A measured prefab: its box is the root entity's local AABB."""

    path: str
    guid: str
    cls: str
    relative_y: bool          # EntityFlags.RELATIVE_Y: coords Y is height above terrain
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1][:-3]

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


_DB = "SCR_DestructibleBuildingEntity"
_GRAVES = "Prefabs/Structures/Cultural/Cemeteries/Graves/"
_STONES = "Prefabs/Structures/Cultural/Cemeteries/Tombstones/"
_PLAY = "Prefabs/Structures/Civilian/SportGrounds/"

# --- Graves: the frame (or cover) on the ground --------------------------------
GRAVE_FRAMES: dict[str, SitePrefab] = {p.name: p for p in (
    SitePrefab(_GRAVES + "Grave_E_01_Covered.et", "E17539BAD367C48C", _DB, True,
               (-0.707, -0.175, -1.227), (0.613, 0.275, 1.416)),
    SitePrefab(_GRAVES + "Grave_E_01_CoveredDouble.et", "617D7CE9A6B13AD8", _DB, True,
               (-1.195, -0.175, -1.335), (1.206, 0.277, 1.306)),
    SitePrefab(_GRAVES + "Grave_E_01_Frame.et", "2EE11A7DE2CC2F30", _DB, True,
               (-0.575, -0.175, -1.327), (0.567, 0.156, 1.256)),
    SitePrefab(_GRAVES + "Grave_E_01_FrameSquare.et", "6F484AF38ACEEE1D", _DB, True,
               (-1.012, -0.175, -1.204), (0.968, 0.185, 1.257)),
    SitePrefab(_GRAVES + "GraveFence_E_01.et", "9FD047CA2FF24481", _DB, True,
               (-0.683, -0.175, -1.178), (0.588, 0.586, 1.230)),
    SitePrefab(_GRAVES + "GraveFence_E_02.et", "F384732A9336CBAF", _DB, True,
               (-0.675, -0.182, -1.168), (0.580, 0.594, 1.226)),
)}

# --- Headstones ------------------------------------------------------------------
GRAVE_STONES: dict[str, SitePrefab] = {p.name: p for p in (
    SitePrefab(_STONES + "GraveStone_E_01_A.et", "90582DA173C00605", _DB, True,
               (-0.413, 0.001, -0.127), (0.438, 0.606, 0.127)),
    SitePrefab(_STONES + "GraveStone_E_01_B.et", "FC0C1941CF04892B", _DB, True,
               (-0.652, 0.001, -0.159), (0.662, 0.751, 0.168)),
    SitePrefab(_STONES + "GraveStone_E_01_C.et", "199055B8C3E11E40", _DB, True,
               (-0.443, 0.001, -0.159), (0.418, 1.183, 0.165)),
    SitePrefab(_STONES + "GraveStone_E_01_D.et", "24A47080B68D9777", _DB, True,
               (-0.637, 0.000, -0.154), (0.658, 1.226, 0.154)),
    SitePrefab(_STONES + "GraveStone_E_02_A.et", "CEB004E2CC4D880A", _DB, True,
               (-0.520, 0.000, -0.094), (0.520, 0.819, 0.094)),
    SitePrefab(_STONES + "GraveStone_E_02_B.et", "A2E4300270890724", _DB, True,
               (-0.163, -0.000, -0.094), (0.163, 0.634, 0.095)),
    SitePrefab(_STONES + "GraveStone_E_02_C.et", "47787CFB7C6C904F", _DB, True,
               (-0.310, 0.000, -0.089), (0.310, 0.849, 0.089)),
    SitePrefab(_STONES + "GraveStone_E_02_D.et", "7A4C59C309001978", _DB, True,
               (-0.156, 0.000, -0.088), (0.156, 0.841, 0.088)),
)}
# CrossSmall_E_01 (measured, StaticModelEntity) is left out: the census
# finds it in no grave row, only alone (5 in both worlds, none within 15 m
# of a grave).

# --- Play equipment -------------------------------------------------------------
# GenericEntity without RELATIVE_Y: coords Y is the altitude. Everon stands
# every piece with its origin on the ground (y - terrain p5/50/95:
# -0.07/0.00/0.04 m), so the origin is written at the ground's height.
PLAY_PIECES: dict[str, SitePrefab] = {p.name: p for p in (
    SitePrefab(_PLAY + "PlaygroundClimber_01.et", "03E5BE9B8EB2FB2C", "GenericEntity", False,
               (-1.224, -0.053, -0.607), (1.226, 1.328, 1.085)),
    SitePrefab(_PLAY + "PlaygroundClimber_02.et", "6FB18A7B32767402", "GenericEntity", False,
               (-0.027, -0.177, -1.947), (0.027, 1.569, 1.746)),
    SitePrefab(_PLAY + "PlaygroundSlide_01.et", "3532649D6B93B0D9", "GenericEntity", False,
               (-0.488, -0.138, -1.366), (0.460, 2.188, 2.670)),
    SitePrefab(_PLAY + "PlaygroundSphere_01.et", "67545F06412AA7E4", "GenericEntity", False,
               (-0.988, -0.158, -1.020), (0.988, 2.264, 1.020)),
    SitePrefab(_PLAY + "PlaygroundSwing_01.et", "1E20A8400CBEF3A9", "GenericEntity", False,
               (-0.853, -0.102, -1.972), (0.853, 1.204, 1.963)),
)}


def _shed() -> SitePrefab:
    """Shed_01 as config.buildings measured it (#214): class, RELATIVE_Y,
    footprint and the box centre's offset from the origin."""
    from config.buildings import (
        BUILDING_PREFAB_CENTRE_M, BUILDING_PREFAB_CLASS, BUILDING_PREFAB_FOOTPRINT_M,
        BUILDING_PREFAB_GUIDS, BUILDING_PREFAB_RELATIVE_Y,
    )

    path = "Prefabs/Structures/Houses/Shed/Shed_01/Shed_01.et"
    (w, d), (cx, cz) = BUILDING_PREFAB_FOOTPRINT_M[path], BUILDING_PREFAB_CENTRE_M[path]
    return SitePrefab(path, BUILDING_PREFAB_GUIDS[path], BUILDING_PREFAB_CLASS[path],
                      bool(BUILDING_PREFAB_RELATIVE_Y[path]),
                      (cx - w / 2.0, 0.0, cz - d / 2.0), (cx + w / 2.0, 0.0, cz + d / 2.0))


SHED = _shed()

# =============================================================================
# Cemeteries
# =============================================================================
CEMETERY_TYPES: frozenset[str] = frozenset({"cemetery", "grave_yard"})

# The wall: WG_StoneWall_01 (the task). Owner decision: vanilla walls its
# cemeteries in brick (BrickWall_01/02, BrickWallOld_01) and once a wooden
# fence; the stone wall reads Swedish.
CEMETERY_WALL_FAMILY = "stone_wall_01"
# The wall stands this far inside the mapped outline.
CEMETERY_WALL_INSET_M = 0.5
# The gate gap towards the nearest road (none when a road already crosses
# the outline: the barrier chain opens the wall there).
CEMETERY_GATE_WIDTH_M = 4.0
# The nearest road counts within this distance of the outline.
CEMETERY_ROAD_REACH_M = 150.0

# Rows. The graves stand side by side along the cemetery's long side, each
# grave's long axis (local Z, 2.6 m) across the row. Census (Everon, Arland):
# * along a row, centre to centre, p10/25/50/75/90 Everon 1.5/1.9/2.3/2.8/3.3
#   m, Arland 2.1/2.35/2.7/3.1/3.8 m; drawn from Everon's quantiles, never
#   less than the two graves' half widths plus GRAVE_SIDE_GAP_M.
# * row to row, centre to centre, median 5.9 m (p10 3.3, p90 8.8), the same
#   whichever way the rows face.
# * all graves in a row face one way (yaw spread about 3 degrees); the rows'
#   facing alternates in 5 of Everon's 11 cemeteries and both of Arland's
#   (-+-+), so it alternates here.
GRAVE_PITCH_QUANTILES: tuple[tuple[float, float], ...] = (
    (0.0, 1.4), (0.10, 1.5), (0.25, 1.9), (0.50, 2.3), (0.75, 2.8), (0.90, 3.3), (1.0, 3.8),
)
GRAVE_SIDE_GAP_M = 0.25
GRAVE_ROW_PITCH_M = 5.9
GRAVE_ROW_PITCH_JITTER_M = 0.4
GRAVE_YAW_JITTER_DEG = 1.5
# An empty plot in a row: Everon's rows have one gap of 4-6 m in about 12
# graves (the 0.9 quantile of the spacing above is 3.3 m).
GRAVE_EMPTY_SHARE = 0.08
# A cross path through every row: Everon's longest rows (77 m) break once
# in the middle, 12-13 m. Owner default: a 3 m path every 35 m.
GRAVE_CROSS_PATH_EVERY_M = 35.0
GRAVE_CROSS_PATH_WIDTH_M = 3.0
# The graves keep this far from the wall line, from a building's box (the
# church), from a road's edge and from mapped water. Owner defaults.
GRAVE_WALL_CLEARANCE_M = 4.0
GRAVE_BUILDING_CLEARANCE_M = 3.0
GRAVE_ROAD_CLEARANCE_M = 1.5

# Which grave: Everon and Arland together (417 frames).
GRAVE_FRAME_WEIGHTS: dict[str, float] = {
    "Grave_E_01_FrameSquare": 106, "Grave_E_01_CoveredDouble": 101,
    "Grave_E_01_Covered": 95, "Grave_E_01_Frame": 80,
    "GraveFence_E_01": 19, "GraveFence_E_02": 16,
}
# How many graves of each kind carry a headstone (frames with one / all).
GRAVE_STONE_SHARE: dict[str, float] = {
    "Grave_E_01_FrameSquare": 88 / 106, "Grave_E_01_CoveredDouble": 97 / 101,
    "Grave_E_01_Covered": 71 / 95, "Grave_E_01_Frame": 61 / 80,
    "GraveFence_E_01": 8 / 19, "GraveFence_E_02": 16 / 16,
}
# Which headstone on which grave: the stones within 2.5 m of each kind of
# frame, Everon and Arland together (a double grave mostly takes a wide one).
GRAVE_STONE_WEIGHTS: dict[str, dict[str, float]] = {
    "Grave_E_01_Frame": {"GraveStone_E_01_C": 15, "GraveStone_E_02_B": 14, "GraveStone_E_01_A": 11,
                         "GraveStone_E_02_C": 10, "GraveStone_E_02_D": 6, "GraveStone_E_02_A": 3,
                         "GraveStone_E_01_B": 2},
    "Grave_E_01_Covered": {"GraveStone_E_01_C": 18, "GraveStone_E_01_A": 17, "GraveStone_E_02_B": 10,
                           "GraveStone_E_02_C": 9, "GraveStone_E_02_D": 7, "GraveStone_E_01_D": 5,
                           "GraveStone_E_01_B": 4, "GraveStone_E_02_A": 1},
    "Grave_E_01_CoveredDouble": {"GraveStone_E_01_B": 27, "GraveStone_E_01_D": 26, "GraveStone_E_02_A": 20,
                                 "GraveStone_E_01_A": 8, "GraveStone_E_01_C": 5, "GraveStone_E_02_D": 5,
                                 "GraveStone_E_02_C": 4, "GraveStone_E_02_B": 2},
    "Grave_E_01_FrameSquare": {"GraveStone_E_01_B": 16, "GraveStone_E_01_C": 15, "GraveStone_E_01_A": 13,
                               "GraveStone_E_02_C": 11, "GraveStone_E_01_D": 10, "GraveStone_E_02_A": 10,
                               "GraveStone_E_02_D": 8, "GraveStone_E_02_B": 5},
    "GraveFence_E_01": {"GraveStone_E_01_A": 3, "GraveStone_E_02_D": 2, "GraveStone_E_01_C": 1,
                        "GraveStone_E_01_D": 1, "GraveStone_E_02_B": 1, "GraveStone_E_01_B": 1},
    "GraveFence_E_02": {"GraveStone_E_01_A": 10, "GraveStone_E_01_C": 3, "GraveStone_E_01_B": 2,
                        "GraveStone_E_02_D": 1},
}
# Where the headstone stands, in the frame's own frame: on its local +Z
# axis (x within 0.1 m), this far from the origin (median per kind), turned
# 180 degrees from the frame (all of Arland's, 9 in 10 of Everon's).
GRAVE_STONE_Z_M: dict[str, float] = {
    "Grave_E_01_Frame": 1.07, "Grave_E_01_Covered": 1.24, "Grave_E_01_CoveredDouble": 1.13,
    "Grave_E_01_FrameSquare": 1.09, "GraveFence_E_01": 1.34, "GraveFence_E_02": 1.24,
}
GRAVE_STONE_YAW_DEG = 180.0
# Everon's graves are 2.4-4.7 per 100 m2 of the ground they cover (hull of
# the frames + 4 m); Arland's 3.0-3.1. Checked by the tests.
GRAVE_DENSITY_PER_100M2: tuple[float, float] = (2.4, 4.7)

# Caps (owner defaults). A big city cemetery at vanilla density is several
# thousand graves (Uppsala gamla kyrkogård: about 14 ha). A cemetery keeps
# its rows nearest its middle, whole rows only, up to the per-site cap; once
# the map's cap is reached later cemeteries (in key order) get walls only.
GRAVE_MAX_PER_SITE = 400
GRAVE_MAX_PER_MAP = 3000

# Trees. Arland stands no tree within 4 m of a grave; its trees ring the
# cemetery 5.6-6.8 m from the nearest grave (25 trees within 12 m of the
# frames' hull, nearest tree to tree about 4 m): birch, black poplar and
# hornbeam. Owner default: one every CEMETERY_TREE_GAP_M along the inside
# of the wall, a share of the spots left empty; small-leaved lime added
# (Arland stands three, the usual Swedish cemetery tree).
CEMETERY_TREE_WALL_M = 2.0
CEMETERY_TREE_GAP_M = 10.0
CEMETERY_TREE_SHARE = 0.6
CEMETERY_TREE_GRAVE_CLEARANCE_M = 2.5
_T = "Prefabs/Vegetation/Tree/"
# Scale p5-p95 of Arland's own objects of each prefab.
CEMETERY_TREE_SPECIES: tuple[TreeKind, ...] = (
    TreeKind("C46F2709EDF643D4", _T + "t_tilia_cordata/t_tilia_cordata_3s.et", 30.0, 0.80, 0.89),
    TreeKind("2B532EC12F7FB1DE", _T + "t_betula_pendula/t_betula_pendula_3s.et", 25.0, 0.79, 1.22),
    TreeKind("EFD5BDE091DAE12B", _T + "t_betula_pendula/t_betula_pendula_2f.et", 15.0, 0.79, 1.22),
    TreeKind("63DC62906A5917F3", _T + "t_populus_nigra/t_populus_nigra_3s.et", 15.0, 0.60, 0.77),
    TreeKind("9FDBC6DD8E57C895", _T + "t_carpinus_betulus/t_carpinus_betulus_0.et", 8.0, 0.83, 1.20),
    TreeKind("168F4536FBB8FC36", _T + "t_carpinus_betulus/t_carpinus_betulus_0s.et", 7.0, 0.77, 1.20),
)

# =============================================================================
# Allotments
# =============================================================================
ALLOTMENT_TYPES: frozenset[str] = frozenset({"allotments"})

# The fence round the whole area (the task), with a gate towards the nearest
# road: WG_WoodenFence_01.
ALLOTMENT_FENCE_FAMILY = "wooden_fence_01"
ALLOTMENT_FENCE_INSET_M = 0.5
ALLOTMENT_GATE_WIDTH_M = 3.0
ALLOTMENT_ROAD_REACH_M = 150.0

# The plots: a grid along the area's long side. Vanilla has no allotments
# to count (Everon's vegetable beds are in house gardens, #466), so these
# are the owner's defaults: a Swedish odlingslott of 10 x 10 m with 1.5 m
# grass paths between, one shed in the back corner, two or three beds in
# front. A plot must lie this far inside the fence.
ALLOTMENT_PLOT_M: tuple[float, float] = (10.0, 10.0)      # along the row, across
ALLOTMENT_PATH_M = 1.5
ALLOTMENT_FENCE_CLEARANCE_M = 1.0
# A plot is kept when this share of it is clear ground (not a building,
# water or a road); its beds and shed keep off the rest.
ALLOTMENT_PLOT_MIN_CLEAR = 0.6
ALLOTMENT_ROAD_CLEARANCE_M = 1.0
# The shed: in the plot's back corner, this far from its edges. No shed on
# a plot where OSM maps a building (an allotment cottage).
ALLOTMENT_SHED_EDGE_M = 0.6
# Beds: #466's bed (config.gardens: 2 x 4 m, rows 0.9 m apart, one
# vegetable per bed, Everon's vegetables), beds this far apart, the first
# this far from the plot's front edge. They keep off a building's box by
# ALLOTMENT_BED_BUILDING_M.
ALLOTMENT_BEDS: tuple[int, ...] = (2, 3, 3)
ALLOTMENT_BED_GAP_M = 0.8
ALLOTMENT_BED_FRONT_M = 1.0
ALLOTMENT_BED_BUILDING_M = 1.5
# Cap (owner default): plots nearest each area's middle first, then by key.
ALLOTMENT_MAX_PLOTS = 2000
# Cap on the vegetables in allotment beds per map (owner, 2026-12-16: "Tak på
# 20 000"). They are top-level entities outside the tree budget. Plots are
# planted nearest each area's middle first, in key order; a plot whose beds
# would pass the cap keeps its shed and gets no plants.
ALLOTMENT_MAX_VEGETABLES = 20_000

# =============================================================================
# Playgrounds
# =============================================================================
PLAYGROUND_TYPES: frozenset[str] = frozenset({"playground"})

# How many pieces: Everon's five sites of 3 or more hold 5, 4, 4, 3, 3.
PLAY_COUNT_WEIGHTS: dict[int, float] = {3: 2.0, 4: 2.0, 5: 1.0}
# Which: Everon's 29 pieces (slide 9, sphere 7, climber 5, swing 4, rope
# climber 4), drawn without repeats (one repeat in Everon's five sites).
PLAY_PIECE_WEIGHTS: dict[str, float] = {
    "PlaygroundSlide_01": 9, "PlaygroundSphere_01": 7, "PlaygroundClimber_01": 5,
    "PlaygroundSwing_01": 4, "PlaygroundClimber_02": 4,
}
# Spacing: nearest piece centre to centre on Everon 2.8-5.3 m (median 4),
# the pieces' hull 8-63 m2. Two pieces' boxes keep PLAY_CLEARANCE_M apart;
# the next piece is tried PLAY_STEP_M from one placed.
PLAY_CLEARANCE_M = 0.6
PLAY_STEP_M: tuple[float, float] = (3.0, 5.5)
# Yaw: any (Everon's yaws show no rule).
# Off the area's edge, a building's box and a road's edge (owner defaults).
PLAY_EDGE_M = 1.0
PLAY_BUILDING_CLEARANCE_M = 2.0
PLAY_ROAD_CLEARANCE_M = 3.0
# A piece whose box corners lie more than this above or below its origin's
# ground is not placed (its origin is written on the ground).
PLAY_MAX_DROP_M = 0.35

# =============================================================================
# Football pitches (#736)
# =============================================================================
# ``leisure=pitch`` with football among its ``sport`` values (a list such as
# "soccer;ice_skating" counts). OSM is the only source with a shape:
# Lantmäteriet Topografi 50 has the pitches as points.
PITCH_TYPES: frozenset[str] = frozenset({"pitch"})
FOOTBALL_SPORTS: frozenset[str] = frozenset({"soccer"})

# The goal: probed in Workbench 1.9.0.42 (2026-12-16), row in
# tests/fixtures/football_736_measured.jsonl. Origin on the ground, full size
# (7.3 m wide; the base game has no smaller one), the net on local -Z and the
# pitch on local +Z: on Everon the +Z of all 8 goals points at the other goal
# of the pitch (cosine 0.999 or more, census 2026-12-15).
GOAL_POST = SitePrefab(_PLAY + "GoalPost_01.et", "777E723C6902DB47", "GenericEntity", False,
                       (-3.673, -0.012, -1.092), (3.671, 2.472, 0.359))

# Which pitches get goals: roughly rectangular ones of this size (owner,
# 2026-12-23). The three numbers below the size are the #736 session's.
# Measured on the 5 177 football pitches OSM maps round Uppsala, Göteborg,
# Oslo, Tampere and in east Jutland (2026-12-21): 2 453 are within the size.
PITCH_MIN_AREA_M2 = 2_000.0
PITCH_MAX_AREA_M2 = 12_000.0
# Close to a rectangle: the share of its minimum rotated rectangle the
# outline fills. 0.90 keeps 97.3 % of the 2 453 (0.95 would keep 95.0 %);
# below it are ovals, triangles and pitches with a corner cut off.
PITCH_MIN_FILL = 0.90
# Long side over short side. A squarer pitch has no short side to speak of,
# and its long axis is chance. 1st percentile of the 2 453: 1.11; median 1.57.
PITCH_MIN_ASPECT = 1.1
# A pitch with more than this share inside a larger one gets no goals: the
# small pitches marked across a big one (10 of the 2 453).
PITCH_MAX_OVERLAP = 0.10

# The goal's origin, this far inside the outline: its net (1.09 m deep) then
# ends just inside, on the pitch's level ground and clear of trees.
GOAL_INSET_M = 1.2
# With something in the way it moves in by steps, at most this far; a pitch
# where either goal still does not fit gets none.
GOAL_SHIFT_STEP_M = 0.5
GOAL_MAX_SHIFT_M = 4.0
# The goal's zone: its box and the ground in front of it, this far from its
# origin (the depth of a goal area). It keeps this far off a road's edge (a
# lamp and a sign stand 1 m off it, as for the playgrounds), a building's box
# and a mapped fence, wall or hedge.
GOAL_FRONT_M = 5.5
GOAL_ROAD_CLEARANCE_M = 3.0
GOAL_BUILDING_CLEARANCE_M = 1.0
GOAL_FENCE_CLEARANCE_M = 0.5
# A power pole's foot, mapped or added, keeps this far off the zone (#784):
# the widest pole reaches 3.7 m from its middle.
GOAL_POLE_CLEARANCE_M = 4.0

# Not placed until their boxes are measured (owner, 2026-12-23): the ball net
# (Walls/Net/FootballNetFence_01/FootballNetFence_01_15m.et) and the stand
# bench (Props/Furniture/BenchStadium_01.et). Everon's layout, for when they
# are: one net behind each of the 8 goals, 1.9-5.4 m from the goal's origin
# (median 3.2), centred on it within 0.35 m, its +Z away from the pitch behind
# 6 and into it behind 2; benches at 2 of the 4 pitches, in pairs 4.1 m apart,
# 24-27 m from the long axis along one side, their +Z towards the pitch.

SITES_SEED = "land-use-sites-566"
