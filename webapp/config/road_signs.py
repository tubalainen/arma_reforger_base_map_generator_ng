"""Road sign prefabs from the SFP Objects pack (issue #311).

Every row was measured, not remembered (contract §11.23-11.25): the GUID read
from the addon's own ``resourceDatabase.rdb`` (SFP Objects 0.0.17,
``5D54C511D0AF8D9B``), and class, RELATIVE_Y and bounds from Workbench
(Tools 1.9.0.42, 2026-12-08, ``workbench/sfp/probe.py``: one instance of each
created headless with ``WorldEditorAPI.CreateEntity`` at yaw 0, read back,
deleted, nothing saved).

What the measurement said, and what follows from it:

* All 26 sign prefabs probed are ``GenericEntity`` with RELATIVE_Y off, so
  ``coords`` Y is the terrain altitude at the sign (the trap of #306 the
  other way round: a 0 there would bury the sign at the world's datum).
* The plain variants (``Sign_stop.et``, ``SignMaxSpeed50_01.et``, ...) are
  the plate alone, hanging 1.6-2.5 m above the origin with no pole. The
  ``_pole`` variants are a pole from 0.78 m below the origin to 2.33 m above
  it, with the plate as a child entity. Only ``_pole`` variants are used.
* The plate is thin along the prefab's local Z (-0.034 .. 0.076 m), so it
  faces along Z. Which side is the front was seen in Workbench pictures
  (2026-12-08, camera 4 m out on local +Z looking back): the faces of the
  stop, speed 50, both pedestrian and both railway signs look along local
  +Z, and the stop sign seen from -Z shows its bare back, so
  ``SIGN_FRONT_LOCAL_Z`` is +1.
* The same pictures fixed which plate is which: ``Sign_railroad_cont_pole``
  is the Swedish A35 (a gate: crossing with barriers),
  ``Sign_railroad_uncont_pole`` the A36 (a steam train: without barriers),
  ``SignCross_Ped_pole`` the blue square B11 that stands at a marked
  crossing, and ``Sign_pedcross_pole`` the A20 triangle warning of one ahead.

The give-way triangle (#377) is the base game's ``SignGiveWay_01_pole``: the
pack has none. GUID from the game's own ``resourceDatabase.rdb`` (1.9.0.37),
class, RELATIVE_Y and bounds from the same probe (2026-12-11,
``workbench/sfp/signs377``): ``GenericEntity``, RELATIVE_Y off, pole and
plate together -0.453 .. 0.451 m across. Its face looks along local +Z like
the pack's (pictures from +Z and -Z, same folder). It is base game, so it
counts for no pack dependency. The pack's ``Sign_crossing_pole`` is the A5
crossroads warning, not a railway cross, and neither the pack nor the base
game has a St Andrew's cross: a level crossing keeps its A35/A36 warnings.
"""

from __future__ import annotations

SIGN_PACK_KEY = "sfp_objects"

# path -> GUID. Read from the pack's resourceDatabase.rdb.
_P = "Prefabs/Structures/Signs/Warnings/"
SIGN_PREFAB_GUIDS: dict[str, str] = {
    _P + "Sign_stop_pole.et": "55C220A1931284D4",
    _P + "Sign_railroad_cont_pole.et": "DDEB4F682CB7978F",
    _P + "Sign_railroad_uncont_pole.et": "20458997D45F483E",
    _P + "Sign_pedcross_pole.et": "BD50D44DCD0121C4",
    _P + "SignCross_Ped_pole.et": "FDF147523A88272B",
    _P + "Speed/SignMaxSpeed30_pole.et": "001E0F57CB9240BF",
    _P + "Speed/SignMaxSpeed50_pole.et": "C6B3624D43121DD1",
    _P + "Speed/SignMaxSpeed70_pole.et": "7843032D005CF3DA",
    _P + "Speed/SignMaxSpeed90_pole.et": "87830730328A225E",
    _P + "Speed/SignMaxSpeed110_pole.et": "0F45056ECE07DE16",
}
SIGN_PREFAB_CLASS: dict[str, str] = {path: "GenericEntity" for path in SIGN_PREFAB_GUIDS}
SIGN_PREFAB_RELATIVE_Y: dict[str, bool] = {path: False for path in SIGN_PREFAB_GUIDS}
# Width of the whole sign (plate included) across the road, metres; the
# tree bounds of the measurement, X axis.
SIGN_PREFAB_WIDTH_M: dict[str, float] = {
    _P + "Sign_stop_pole.et": 0.90,
    _P + "Sign_railroad_cont_pole.et": 0.84,
    _P + "Sign_railroad_uncont_pole.et": 0.84,
    _P + "Sign_pedcross_pole.et": 0.84,
    _P + "SignCross_Ped_pole.et": 0.60,
    **{_P + f"Speed/SignMaxSpeed{v}_pole.et": 0.60 for v in (30, 50, 70, 90, 110)},
}

# The give-way triangle, from the base game (#377).
_V = "Prefabs/Structures/Signs/Warnings/"
SIGN_PREFAB_GUIDS[_V + "SignGiveWay_01_pole.et"] = "55F1B5546EFC9D08"
SIGN_PREFAB_WIDTH_M[_V + "SignGiveWay_01_pole.et"] = 0.90
# Signs that are the base game's, not the pack's: no addon dependency.
SIGN_BASE_GAME: frozenset = frozenset({_V + "SignGiveWay_01_pole.et"})
SIGN_PREFAB_CLASS[_V + "SignGiveWay_01_pole.et"] = "GenericEntity"
SIGN_PREFAB_RELATIVE_Y[_V + "SignGiveWay_01_pole.et"] = False

# Which sign each kind of spot (services.road_signs.SignSpot.kind) gets.
SIGN_FOR_KIND: dict[str, str] = {
    "stop": _P + "Sign_stop_pole.et",
    "give_way": _V + "SignGiveWay_01_pole.et",
    "rail_barrier": _P + "Sign_railroad_cont_pole.et",
    "rail": _P + "Sign_railroad_uncont_pole.et",
    # The blue square B11 that stands at a Swedish marked crossing; the pack's
    # Sign_pedcross_pole is the A20 warning triangle for one ahead.
    "pedestrian": _P + "SignCross_Ped_pole.et",
}
SIGN_FOR_SPEED: dict[int, str] = {
    v: _P + f"Speed/SignMaxSpeed{v}_pole.et" for v in (30, 50, 70, 90, 110)
}

# +1 when the face of the plate looks along the prefab's local +Z, -1 when
# along -Z. Seen in Workbench pictures (see the module docstring): +Z.
SIGN_FRONT_LOCAL_Z = +1

# Clear ground between the road's built edge and the pole, metres.
SIGN_EDGE_CLEARANCE_M = 1.0

for _table in (SIGN_PREFAB_CLASS, SIGN_PREFAB_RELATIVE_Y, SIGN_PREFAB_WIDTH_M):
    if set(_table) != set(SIGN_PREFAB_GUIDS):  # pragma: no cover - import-time invariant
        raise RuntimeError("config.road_signs: every sign needs its whole measured row")
for _path in (*SIGN_FOR_KIND.values(), *SIGN_FOR_SPEED.values()):
    if _path not in SIGN_PREFAB_GUIDS:  # pragma: no cover
        raise RuntimeError(f"config.road_signs: {_path} has no measured row")
del _table, _path
