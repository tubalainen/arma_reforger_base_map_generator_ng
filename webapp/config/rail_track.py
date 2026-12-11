"""
Railway track pieces from Rail Enfusion Redux (#355, step 2).

The owner allowed Rail Enfusion Redux (RER, ``5DE612963E4B005A``, with its
Railway Generator ``5F0D245931200FD1``) as the second Workshop dependency,
after SFP Objects (decision 2026-12-08, CLAUDE.md). We lay its pieces
ourselves along the OSM line (``services.rail_track``); the mod's own
generator is never written, because its ``Generate()`` deletes every child
and re-chains greedily (metres off the line, RAILWAY_PLAN §3.1).

Nothing here is from memory:

* path and GUID: RER 1.0.12's own ``resourceDatabase.rdb``
  (``tests.vanilla_resources.parse_rdb_entries``);
* connection points: each prefab's ``RER_PointsComponent``
  (``startPosition`` / ``endPosition`` / ``startRotation`` /
  ``endRotation``), read from the unpacked ``data.pak``; the ``New``
  prefabs inherit them from ``Old`` (same geometry, fresher materials);
* class: the prefabs are ``GenericEntity``;
* bounds: Workbench 1.9, ``ARBMG_RailProbePlugin`` and the step 2 spike.

``tests/fixtures/rer_pieces.json`` pins all of it, and
``tests/test_rail_track.py`` compares it with the addon when
``RER_DIR`` / ``RER_UNPACKED_DIR`` point at a copy.
"""

from __future__ import annotations

from dataclasses import dataclass

RER_ADDON_ID = "RailEnfusionRedux"
RER_ADDON_GUID = "5DE612963E4B005A"
RER_ADDON_NAME = "Rail Enfusion Redux"
RER_MEASURED_VERSION = "1.0.12"
# RER's own addon.gproj lists the base game and its Railway Generator; a
# project that depends on RER gets the generator through it.
RER_GENERATOR_GUID = "5F0D245931200FD1"

RAIL_PIECE_CLASS = "GenericEntity"
_NEW = "Prefabs/Structures/Infrastructure/Rail/New/"


@dataclass(frozen=True)
class RailPiece:
    key: str
    path: str
    guid: str
    # Local connection points (x, y, z) and the yaw of the rail there, in
    # degrees relative to the prefab's +Z: what RER_PointsComponent holds.
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    start_rot: float = 0.0
    end_rot: float = 0.0

    @property
    def turn_deg(self) -> float:
        """How far the line turns over the piece (negative: to the left)."""
        return self.start_rot + self.end_rot

    @property
    def length_m(self) -> float:
        dx = self.end[0] - self.start[0]
        dz = self.end[2] - self.start[2]
        return (dx * dx + dz * dz) ** 0.5


def _piece(key, name, guid, start, end, start_rot=0.0, end_rot=0.0):
    return RailPiece(key, _NEW + name, guid, start, end, start_rot, end_rot)


# The High set (rails 0.752 m above the origin): what a line is chained from.
RAIL_PIECES: dict[str, RailPiece] = {p.key: p for p in (
    _piece("straight_25", "railsN_25_new.et", "83A56A2E7E84243E",
           (0.0, 0.752, -2.447), (0.0, 0.752, 22.553)),
    _piece("straight_40", "railsN_40_new.et", "0A10C4684C6659B1",
           (0.0, 0.752, -2.447), (0.0, 0.752, 37.553)),
    _piece("curve_L25_5", "railsN_curve_L25_5_new.et", "AE2830245CC56A76",
           (0.025, 0.752, -2.438), (-0.081, 0.752, 22.543), -2.5, -2.5),
    _piece("curve_R25_5", "railsN_curve_R25_5_new.et", "639CC5BB071E4933",
           (0.175, 0.752, -2.447), (0.281, 0.752, 22.543), 2.5, 2.5),
    _piece("curve_L25_10", "railsN_curve_L25_10_new.et", "475DBFCF9E060E7F",
           (0.055, 0.752, -2.435), (-0.158, 0.752, 22.536), -5.0, -5.0),
    _piece("curve_R25_10", "railsN_curve_R25_10_new.et", "46F28C6569561D6F",
           (0.331, 0.752, -2.469), (0.545, 0.752, 22.536), 5.0, 5.0),
    _piece("curve_L30_20", "railsN_curve_L30_20_new.et", "A3C9F8F6A0363667",
           (0.434, 0.752, -9.986), (-0.438, 0.752, 9.987), -5.0, -5.0),
    _piece("curve_R30_20", "railsN_curve_R30_20_new.et", "A266CB5C57662577",
           (-0.434, 0.752, -9.986), (0.438, 0.752, 9.987), 5.0, 5.0),
    # A level crossing: down to the low set, the piece with the road plates
    # (it exists only low, rails 0.20 m above the origin), and up again.
    _piece("ramp_down_25", "rails_down_25_new.et", "2D12F9CE3DFDD4F4",
           (0.0, 0.752, -2.447), (0.0, 0.2, 22.553)),
    _piece("crossing_25", "rails_passing_25_new.et", "2B09853F25AE934D",
           (0.0, 0.2, -2.447), (0.0, 0.2, 22.553)),
    _piece("ramp_up_25", "rails_up_25_new.et", "9CA937425E550EB5",
           (0.0, 0.2, -2.447), (0.0, 0.752, 22.553)),
    # A bridge span: the origin is mid-span.
    _piece("bridge_40", "rails_bridge_40_new.et", "E6CFA24C34FC0D63",
           (0.0, 0.752, -19.999), (0.0, 0.752, 20.0)),
)}

# What the chain is built from between anchors.
RAIL_CHAIN_KEYS: tuple[str, ...] = (
    "straight_25", "straight_40", "curve_L25_5", "curve_R25_5",
    "curve_L25_10", "curve_R25_10", "curve_L30_20", "curve_R30_20",
)
RAIL_CROSSING_KEYS: tuple[str, ...] = ("ramp_down_25", "crossing_25", "ramp_up_25")
RAIL_BRIDGE_KEY = "bridge_40"

# Local bounds of the High pieces, measured in Workbench (x, y): the
# embankment skirt is 9.5 m wide and reaches 1.19 m below the origin.
RAIL_PIECE_HALF_WIDTH_M = 4.75
RAIL_PIECE_SKIRT_DEPTH_M = 1.19

# Only standard-gauge main lines get track: RER is a 1435 mm set.
RAIL_TRACK_GAUGE_MM = 1435
# A track within this distance of one already laid is the second track of a
# double line (4.3-4.4 m apart at Hamar and Abisko): the skirts would sit
# inside each other and a chain error of ~1 m could make the rails touch.
# The first track is laid; the second gets its bed only.
RAIL_TRACK_MIN_SPACING_M = 7.0
# The bed stays centred on the OSM line (so a level crossing still shares
# the road's point, as step 1 needs), and is widened under a line that gets
# track: a level top of 10 / 2 + 0.5 = 5.5 m each side. A piece up to
# ``RAIL_CHAIN_MAX_ERROR_M`` off the line then has its skirt edge
# (4.75 m) at most 0.75 m past the top; on a 1:1.5 fill that is 0.5 m of
# drop, inside the 1.19 m skirt.
RAIL_TRACK_BED_WIDTH_M = 10.0

# ---------------------------------------------------------------------------
# Phase 3 (#357): tunnel portals and catenary, also from RER 1.0.12.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RailProp:
    """An RER prefab that is not track: placed, not chained."""
    key: str
    path: str
    guid: str
    cls: str
    # The layer's Y is the height above the terrain (the entity has
    # RELATIVE_Y), not the absolute height the track pieces are written at.
    relative_y: bool


# The portal (with its own terrain cover mesh; ``_NoTerrain`` has none).
RAIL_PORTAL = RailProp(
    "tunnel_portal",
    "Prefabs/Structures/Infrastructure/Rail/Other/RailwayTunnelPortal/RailwayTunnelPortal.et",
    "25C8430C9EFB0CA9", "SCR_DestructibleBuildingEntity", True)

# A single-track catenary mast. Its two wire slots, from the prefab's
# ``m_aSlots`` (local x, y, z): the messenger wire above, the contact wire
# 1.71 m below it. The slots hang 2.95 m to the mast's local -X: the mast
# stands beside the track and its arm reaches over it.
RAIL_MAST = RailProp(
    "catenary_mast",
    "Prefabs/Structures/Infrastructure/Rail/Other/Catenary/Catenary_01_SingleNew.et",
    "173EC5AC86761994", "SCR_PowerPole", True)
RAIL_MAST_SLOTS: tuple[tuple[float, float, float], ...] = ((-2.95, 7.62, -0.01), (-2.95, 5.91, -0.01))
# The wire: the base-game Powerline.et prefab like every vanilla wire (#365,
# written by services/powerline_writer.py), with the catenary material RER's
# own generator (PG_Catenary_base.et) uses. Cable ids start at this base.
RAIL_WIRE_CABLE_ID_BASE = 0x5A1E000000000000
RAIL_WIRE_MATERIAL = "{E04805CCCB109E42}Assets/Structures/Infrastructure/Power/Powerlines/data/Catenary_01_wire.emat"
# Masts at most this far apart (RER's generator: ``m_fDistance 60``), and
# closer on a curve: a straight wire between two masts may pass at most
# ``RAIL_WIRE_MAX_OFFSET_M`` from the track's centre (a real contact wire
# zig-zags +-0.3 m).
RAIL_MAST_MAX_SPACING_M = 60.0
# A mast between two bridge spans stands on the deck, this far below the
# rail top (#357). Measured in Workbench 1.9.0.42 by tracing down across a
# bridge_40 span: the deck is flat at +0.66 m over the origin from local
# x -3.5 to +3.5 (the rail top is +0.752), with the truss walls at +-4.0.
# The mast's pole stands 2.95 m out (+-0.5 m), so it is on the deck, inside
# the truss.
RAIL_MAST_DECK_BELOW_RAIL_M = 0.092
RAIL_WIRE_MAX_OFFSET_M = 0.4

# Disused lines (``railway=disused``): what they get is the owner's choice
# (#357): "bed" (step 1 only), "ruin" (base-game ruined track, no
# dependency) or "rer" (RER track like a main line).
RAIL_DISUSED_TRACK = "ruin"

# The base game's ruined track (``RailwayTrackRuin_01``, from the game's
# resourceDatabase.rdb): a StaticModelEntity with absolute Y (its base
# prefab clears Railway_Base's RELATIVE_Y flag), origin mid-piece, 20 m long.
RUIN_PIECE = RailProp(
    "ruin_20",
    "Prefabs/Structures/Infrastructure/Railways/RailwayTrackRuin_01/RailwayTrackRuin_01_20m.et",
    "BAE2D44D39BA8DF9", "StaticModelEntity", False)
RUIN_PIECE_LENGTH_M = 20.0

# Beam search (RAILWAY_PLAN §3.1: strict joints, p95 0.66 m inside a way).
RAIL_CHAIN_BEAM_WIDTH = 40
# A piece of the chain is written only while the line is within this of it;
# a larger miss ends the run of track there (recorded as a gap).
RAIL_CHAIN_MAX_ERROR_M = 1.5
# A run of bridge spans on a curve bends at each span joint (a pier) by at
# most this much, so it follows the line instead of running off it on a
# chord (#357, the owner's choice). A curve that needs more is too tight for
# 40 m spans: the run is not laid (a bridge_missed gap) rather than laid
# metres off the line.
RAIL_BRIDGE_MAX_JOINT_DEG = 3.0
# Lines shorter than this get no track (a stub between two switches).
RAIL_TRACK_MIN_LINE_M = 100.0

# ---------------------------------------------------------------------------
# Turnouts and sidings (#360). OWNER DECISION 2026-12-11, "Approximate
# sidings": RER's 20 degree turnout is used as it is; a siding that cannot
# follow its OSM line is moved sideways to fit, and the offset is reported.
# ---------------------------------------------------------------------------

# The turnouts, from RER 1.0.12's rdb (path, GUID) and the parent prefabs'
# two ``RER_PointsComponent``s (``Old/railsN_turnout_L.et`` / ``_R.et``).
# The first is the straight (main) leg, which is what ``RailPiece`` holds,
# so a turnout chains and seats like a 25 m straight; the second is the
# diverging leg: same start, its end 3.456 m to the side, 20 degrees off.
# Measured in Workbench 1.9.0.42 (CreateEntity + GetBounds, 2026-12-11):
# GenericEntity, absolute Y (no RELATIVE_Y), origin at the base; bounds
# L x -8.005..4.747, R x -4.747..7.995, y -1.194..1.446, z -2.448..22.84
# (L) / 22.88 (R). The diverging side reaches 8.0 m out (the sleepers).
RAIL_TURNOUT_KEYS = {"L": "turnout_L", "R": "turnout_R"}
RAIL_PIECES["turnout_L"] = _piece(
    "turnout_L", "railsN_turnout_L_new.et", "1BA87B43288CD0FC",
    (0.0, 0.752, -2.446), (0.0, 0.752, 22.552))
RAIL_PIECES["turnout_R"] = _piece(
    "turnout_R", "railsN_turnout_R_new.et", "A18F8F8A649BC7D3",
    (0.0, 0.752, -2.446), (0.0, 0.752, 22.553))
RAIL_TURNOUT_DIVERGE: dict[str, RailPiece] = {
    "L": RailPiece("turnout_L_div", RAIL_PIECES["turnout_L"].path, "1BA87B43288CD0FC",
                   (0.0, 0.752, -2.446), (-3.456, 0.752, 22.149), 0.0, -20.0),
    "R": RailPiece("turnout_R_div", RAIL_PIECES["turnout_R"].path, "A18F8F8A649BC7D3",
                   (0.0, 0.752, -2.446), (3.456, 0.752, 22.149), 0.0, 20.0),
}
# The pieces that bring the diverging leg back parallel to the main line:
# the tightest return the set has (2 x 10 degrees over 20 m), which leaves
# the siding 10.37 m from the main track, 64 m past the switch.
RAIL_TURNOUT_RETURN = {"L": ("curve_R30_20", "curve_R30_20"), "R": ("curve_L30_20", "curve_L30_20")}
# Which OSM ways are sidings (``railway=rail`` + ``service``). A crossover
# joins the two tracks of a double line, of which only one is laid.
RAIL_SIDING_SERVICES = ("yard", "siding", "spur")
# An OSM branch counts as leaving a main line when its end lies this close
# to laid main-line track (the junction may be on the unlaid second track
# of a double line, 4.3-4.4 m away).
RAIL_SIDING_JUNCTION_M = 6.0
# The switch may move this far along the main line from the OSM junction
# to a straight stretch that can take it (reported as ``switch_slide_m``).
RAIL_SWITCH_SLIDE_MAX_M = 75.0
# After the lead-out the siding follows its OSM line, pushed out to at least
# this far from every other laid track (the legal minimum plus the chain's
# error), and stops where it would come closer than the minimum.
RAIL_SIDING_SPACING_M = RAIL_TRACK_MIN_SPACING_M + RAIL_CHAIN_MAX_ERROR_M
# Branches shorter than this get no turnout (the lead-out alone is 64 m).
RAIL_SIDING_MIN_M = 60.0
# A siding piece further than this from its OSM line ends the siding.
RAIL_SIDING_MAX_OFFSET_M = 15.0
