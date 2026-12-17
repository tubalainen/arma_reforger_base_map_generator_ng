"""White edge posts (kantstolpar) along the major roads (#590).

Constants only; the layout is ``services.road_delineators``.

Measured on Everon (2026-12-17, offline: a read-only Workbench census of
every placed verge post, 1.9.0.42, ``output/tmp/590/wrapper``
``ARBMG_VergeCensusPlugin``, against the road centre lines of the #336
crossing survey and the #428 structure census; ``output/tmp/590/analyse.py``,
``junc.py``):

* Everon places 962 ``PlasticVergePost_01``, the white plastic post with
  reflectors, and 2 402 stone posts and 496 wooden snow poles. The stone
  posts (``StoneVergePost_01`` and its broken ``_D_V1``/``_D_V2``) stand
  4 m apart in short rows at village corners and on dirt roads, the snow
  poles 15 m apart along dirt roads and tracks: neither is an edge post of
  a major road. Arland has no plastic post.
* 915 of the 962 plastic posts line ``RG_Road_Asphalt_E_01_DashedLine``
  (12 m wide), Everon's widest road: 15.8 of its 18.1 km are lined. A
  handful stand by an 8 m asphalt or a dirt road; none along the 56 km of
  ``RG_Road_Asphalt_E_02``/``_E_03``. ``config.roads`` builds a motorway
  and a trunk road with that generator, a primary road with
  ``RG_Road_Asphalt_E_01_Narrow``, which neither vanilla map has: the
  primary roads keep the issue's class table (Swedish riksvägar are often
  primary), with the main road's numbers.
* Spacing in rows of three or more along one road and side: 29.9 m (p25
  29.6, p75 30.2), the same on the straight and in curves (median 29.9 m
  for R >= 1000, 500, 250-500, 125-250 and < 125 m): vanilla does not set
  them closer in a curve.
* Both sides, in pairs: 582 of 962 have a partner on the other side within
  3 m along the road; the next post along the road stands on the other
  side 687 times, on the same 215.
* 0.28 m outside the road's built edge (median; p25 -0.36, p75 0.93),
  measured from the road entity's ``Width``, the edge the lamps are
  measured from (``config.street_lights``).
* The post's local +Z points at the road (Z . outward normal -1.00, 916 of
  962), its local X along it.
* Exceptions: of 334 guard-rail pieces along the main road, 25 have a post
  within 8 m (a rail carries its own reflectors). No post stands within
  6.9 m of a lamp, nor within 6 m of a bridge piece. 95 % stand 4.3 m or
  more from another road's built edge (p1 0.3 m, p10 6.8 m): vanilla keeps
  only a short gap at a junction.

Prefab, from the game's resourceDatabase.rdb (1.9.0.42) and the census:
``Prefabs/Structures/Signs/Traffic/VergePost/PlasticVergePost_01.et``,
``SCR_DestructibleEntity`` from ``Prefabs/Structures/Signs/Signs_Base.et``,
whose ``Flags 0x403`` lack RELATIVE_Y (the lamps' ``Lamps_Base.et`` has
``0x80403``): absolute Y, and every census post's y equals the ground's
(median 0.000 m, p5 -0.010, p95 0.018). Bounds x -0.058..0.058, y
-0.297..1.037, z -0.064..0.075: 1.04 m tall, the origin at the foot and
the middle of a 0.12 x 0.14 m post.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DelineatorPrefab:
    key: str
    path: str
    guid: str
    cls: str
    relative_y: bool

    @property
    def reference(self) -> str:
        return f"{{{self.guid}}}{self.path}"


DELINEATOR_PREFAB = DelineatorPrefab(
    "PlasticVergePost_01",
    "Prefabs/Structures/Signs/Traffic/VergePost/PlasticVergePost_01.et",
    "91F76899E60C7F41",
    "SCR_DestructibleEntity",
    relative_y=False,
)

# --- Which roads ---------------------------------------------------------------

# The OSM classes built like vanilla's 12 m main road. Swedish OSM tags a
# riksväg trunk or primary, a motortrafikled trunk + motorroad=yes. Slip
# roads (*_link) get none for now: short and full of junctions.
DELINEATOR_CLASSES: frozenset = frozenset({"motorway", "trunk", "primary"})

# #603, owner 2026-12-17: "Alla Europavägar, riksvägar och länsvägar ska
# få pinnar." On a map in one of these countries a road also gets posts by
# its road number (OSM ``ref``), whatever its class: SE_59N_15E's road 204
# (a primär länsväg) is ``secondary``, its T 562 ... T 728 (övriga
# länsvägar) ``tertiary``. Swedish refs: ``E 18`` (Europaväg), ``1``-``99``
# (riksväg), ``100``+ (primär länsväg), a county letter or two and a
# number (``T 562``, ``AC 123``: övrig länsväg). Elsewhere the numbers mean
# other things (a German ``K`` road is a district road, a Norwegian ``Fv``
# a county road) and the class rule above stands alone.
DELINEATOR_NUMBERED_COUNTRIES: frozenset = frozenset({"SE"})
DELINEATOR_REF_PATTERN = r"^(?:E ?\d+|\d+|[A-Z]{1,2} ?\d+)$"
# A numbered road of these classes gets none: a rest area or a lay-by
# carries the road's ref (SE_59N_15E: a service way tagged E 18), a path
# or a track never has edge posts. Slip roads (*_link) none, as above.
DELINEATOR_NUMBERED_EXCLUDED: frozenset = frozenset({
    "service", "track", "path", "footway", "cycleway", "bridleway", "steps",
    "pedestrian", "living_street", "busway", "construction", "proposed",
})

# --- Where along the road --------------------------------------------------------

# Vanilla's spacing, the same in a curve.
DELINEATOR_SPACING_M = 30.0
# Outside the road's built edge.
DELINEATOR_EDGE_OFFSET_M = 0.3

# --- Where not ---------------------------------------------------------------------

# Clear of another road's built edge (vanilla's p5); footways and paths do
# not count (``config.street_lights.LAMP_PATH_CLASSES``).
DELINEATOR_JUNCTION_CLEAR_M = 4.5
# Clear of a guard rail's line, a lamp, a power pole, a building's box.
# Every guard rail: OSM's and those the generator lays along a dual
# carriageway's outer edge (#467). Owner, #603: "Vi stuntar i pinnar när vi
# har satt ut räcken": a rail carries its own reflectors, as on Everon.
DELINEATOR_RAIL_CLEAR_M = 1.5
DELINEATOR_LAMP_CLEAR_M = 3.0
DELINEATOR_POLE_CLEAR_M = 2.0
DELINEATOR_BUILDING_CLEAR_M = 1.0
# Off a bridge deck's footprint and this far beyond it; the same past a
# tunnel's mouth.
DELINEATOR_DECK_CLEAR_M = 10.0
DELINEATOR_TUNNEL_CLEAR_M = 10.0
# Two posts (of any road) never stand closer than this.
DELINEATOR_MIN_GAP_M = 2.0
# A blocked post slides along the road up to this share of the spacing, in
# steps of DELINEATOR_SLIDE_STEP_M, never to the other side.
DELINEATOR_SLIDE_SHARE = 0.3
DELINEATOR_SLIDE_STEP_M = 1.0
# Trees keep this far from a post.
DELINEATOR_TREE_CLEARANCE_M = 1.0
