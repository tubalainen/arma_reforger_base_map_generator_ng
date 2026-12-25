"""
Road bridges (#375): base-game concrete decks over the OSM ways tagged as a
bridge, with the road held on them.

Before this a bridge way got no bed (``road_bed`` leaves it out, rightly: a
bed there is a dam across the valley) and no structure, and its spline read
its heights from the terrain, so the road dipped into the gully or the
railway cutting under it.

How vanilla does it (contract §11.48, ``config.bridges``): ``ConcreteBridge_01``
spans of 13 or 26 m chained end to end, each pitched to meet both its ends,
the ground of the approaches level with the deck's ends, pillars under the
joints. This module does the same in three steps, each called where its
inputs exist:

1. :func:`plan_bridges` (heightmap step, before the stream crossings): the
   spans' places in plan. The OSM bridge plus ``BRIDGE_END_MARGIN_M`` at each
   end is covered by 26 m spans and at most one 13 m one, centred on the
   bridge; the joints are walked along the way, so a curved bridge bends at
   its joints. Where a joint's pillar would stand in water the spans are
   laid another way (#625, :func:`_dry_layout`). A way lying mostly on a deck already planned (a cycleway
   beside the road, two OSM ways drawn over one bridge) shares that deck.
2. :func:`seat_bridges` (inside ``road_bed.build_road_bed``, after the
   junctions are joined): the deck's heights. Each end takes the height of
   the road that arrives there (its bed profile), the deck runs straight
   between them, and it is lifted as a whole where a railway or a road under
   it would not clear it (owner, Q1). The approaches are then held on the
   deck's line under its overhang and eased back to their own height beyond
   it, at no more than ``BRIDGE_RAMP_GRADE``, so the bed laid next meets the
   deck without a step.
3. :func:`hold_on_decks` and :func:`place_bridges` (roads layer): every
   spline point on a deck is held ``BRIDGE_ROAD_BELOW_DECK_M`` under its
   drive surface (owner, Q3), and the spans and the pillars under their
   joints (owner, Q4) are written.

Water is not touched: the bed keeps off water and its banks as it always
has, and the deck passes over. The pillars keep out of it where the spans
allow (#625). No stream culvert is laid under a deck
(:func:`drop_crossings_under`).
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config.bridges import (
    BRIDGE_ABUTMENT_M,
    BRIDGE_BARE_GROUND_EDGE_CELLS,
    BRIDGE_BARE_GROUND_WITHIN_M,
    BRIDGE_CUT_END_RISE,
    BRIDGE_CUT_REACH_M,
    BRIDGE_CUT_SIDE_SLOPE,
    BRIDGE_DECK_BASE,
    BridgeDeck,
    BRIDGE_DECK_DEPTH_M,
    BRIDGE_JUNCTION_GAP_M,
    BRIDGE_RAILING_CLASS,
    BRIDGE_RAILING_END_INSET_M,
    BRIDGE_RAILING_GAP_CLEAR_M,
    BRIDGE_RAILING_GUID,
    BRIDGE_RAILING_OFFSET_M,
    BRIDGE_RAILING_PATH,
    BRIDGE_RAILING_POST_CLASS,
    BRIDGE_RAILING_POST_GUID,
    BRIDGE_RAILING_POST_PATH,
    BRIDGE_RAILING_POST_PITCH_M,
    BRIDGE_RAILING_Y_M,
    BRIDGE_GROUND_UNDER_DECK_M,
    BRIDGE_LAYER_M,
    BRIDGE_MAX_DECK_SLOPE_DEG,
    BRIDGE_UNCAPPED_CLASSES,
    BRIDGE_PAIR_CLASSES,
    BRIDGE_PAIR_LEVEL_OK_M,
    BRIDGE_PAIR_MAX_GAP_M,
    BRIDGE_PAIR_MIN_LENGTH_SHARE,
    BRIDGE_SEAT_READ_FROM_M,
    BRIDGE_SEAT_READ_LEN_M,
    BRIDGE_DECK_NARROW_13,
    BRIDGE_DECK_NARROW_26,
    BRIDGE_DECK_WIDE_26,
    BRIDGE_END_MARGIN_M,
    BRIDGE_NOT_A_DECK,
    BRIDGE_PATH_MAX_GRADE,
    BRIDGE_PILLAR_BELOW_DECK_M,
    BRIDGE_PILLAR_BOTTOM_M,
    BRIDGE_PILLAR_CENTRE_X_M,
    BRIDGE_PILLAR_CLEAR_M,
    BRIDGE_PILLAR_HALF_LENGTH_M,
    BRIDGE_PILLAR_WATER_CLEAR_M,
    BRIDGE_WATER_EDGE_M,
    BRIDGE_WATER_EXTRA_M,
    BRIDGE_WATER_SLIDE_STEP_M,
    BRIDGE_PILLAR_HEIGHT_M,
    BRIDGE_PILLAR_MAX_STACK,
    BRIDGE_PILLAR_MIN_DROP_M,
    BRIDGE_PILLAR_NARROW,
    BRIDGE_PILLAR_WIDE,
    BRIDGE_RAIL_CLEARANCE_M,
    BRIDGE_RAMP_GRADE,
    BRIDGE_ROAD_BELOW_DECK_M,
    BRIDGE_ROAD_CLEARANCE_M,
    BRIDGE_ROAD_MAX_GRADE,
    BRIDGE_ROAD_STEP_OK_M,
    BRIDGE_SHARED_MARGIN_M,
    BRIDGE_DUPLICATE_M,
    BRIDGE_END_STEP_OK_M,
    BRIDGE_MAX_JOINT_TURN_DEG,
    BRIDGE_NO_DECK_CLASSES,
    BRIDGE_SHARED_PATH_CLASSES,
    BRIDGE_SHARED_SHARE,
    BRIDGE_PAIR_IN_STEP_M,
    BRIDGE_TWIN_GAP_M,
    BRIDGE_TWIN_MAX_ANGLE_DEG,
    BRIDGE_TWIN_MERGE_MAX_M,
    BRIDGE_WIDE_MIN_BUILT_M,
)

logger = logging.getLogger(__name__)

_DECKS = {d.key: d for d in (BRIDGE_DECK_NARROW_13, BRIDGE_DECK_NARROW_26, BRIDGE_DECK_WIDE_26)}
# A spline point within this of the deck's level (after the approaches were
# held on it) is on the deck; a road passing under it is metres below.
_ON_DECK_TOLERANCE_M = 1.0
# A point is put on the deck's end, and one this far inside it, where a
# spline enters a deck: the road dips under the drive surface there, not
# half a segment before it.
# E2E 2026-12-14 (ESOK2, road 61): 0.5 m made a 0.5 m segment beside the
# original point 0.97 m before the edge, between segments of 70-137 m, and
# that spline alone crashed Workbench (access violation while streaming,
# 4 of 5 starts; 0 of 5 with the two short points gone). Spline points are
# now never closer than _MIN_POINT_GAP_M (an original point that near an
# edge or inner point goes), and the inner point is that far inside.
# #598: 2 m is not safe on its own either: a 2 m edge/inner pair between
# 13 m and 7 m segments crashed Workbench the same way. The roads writer
# grades the spacing afterwards (services.spline_spacing).
_MIN_POINT_GAP_M = 2.0
_INSIDE_STEP_M = _MIN_POINT_GAP_M
# A road this near a bridge way's end meets it there (a junction), and does
# not pass under it.
_JUNCTION_M = 1.0
# #447: how far along an approach past the deck's overhang a junction is
# looked for; a lifted deck's ramp is done well within it.
_RAMP_SEARCH_M = 100.0
# #849: a bridge the elevation model still has stands this much over the road
# under it at least; read this far beside the deck, and followed out to where
# the road is down again, at most this far.
_BUMP_MIN_M = 0.5
_BUMP_BESIDE_M = 4.0
_BUMP_REACH_M = 25.0
# Less than this under the bridge nobody passes: what stands there is the
# bridge. Lower rises are also looked for in the ground this far aside.
_BUMP_HEADROOM_M = 2.5
_BUMP_ASIDE_M = 8.0
# #601: a bridge way's end is met by another way that shares its end node
# or passes this near it (an approach drawn a hair off the bridge's node).
_END_MET_M = 1.5


def is_deck_bridge(props: dict) -> bool:
    """A way on a bridge that gets a deck: any ``bridge=*`` that is a
    structure over a gap (not a boardwalk or a ford), and not in a tunnel.
    One predicate for the road processor, the masks and this module."""
    value = props.get("bridge")
    if value in (None, "", False):
        return False
    if str(value).strip().lower() in BRIDGE_NOT_A_DECK:
        return False
    tunnel = props.get("tunnel")
    return tunnel in (None, "", "no", False)


def _node_key(coord) -> tuple[float, float]:
    return (round(float(coord[0]), 7), round(float(coord[1]), 7))


@dataclass
class BridgePlan:
    """One deck: a run of spans over one OSM bridge way."""

    osm_ids: list
    highway: str
    built_width_m: float
    wide: bool
    node_a: tuple
    node_b: tuple
    line: np.ndarray                  # the OSM way, local (x, z), A -> B
    length_m: float
    spans: list                       # deck keys, in order
    joints: np.ndarray                # (n + 1, 2) local x, z
    joint_s: np.ndarray               # along the way from A (negative before A)
    max_joint_deg: float = 0.0
    shared_ids: list = field(default_factory=list)
    # The drive surface at the first and the last joint (set by
    # seat_bridges, on the terrain's own datum afterwards).
    height_a: Optional[float] = None
    height_b: Optional[float] = None
    lift_m: float = 0.0
    seated_a: bool = False
    seated_b: bool = False
    under: list = field(default_factory=list)   # [{"s", "half_m", "kind"}]
    # Sideways shift of the spans off the way, (x, z): twin decks pushed
    # apart (_part_twins).
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))
    # #447: whether a road meets each end (an approach, or a road through
    # it), and whether it lies over water (set by seat_bridges and
    # mark_ends_on_water): what an end off the ground is counted as.
    end_roads: tuple = (True, True)
    end_water: tuple = (False, False)
    # #625: the stretches of the way over water, ``(s0, s1)`` along it from A
    # (the water as ``water_shapes`` gives it, across the deck's width), and
    # whether the spans were laid afresh to keep the pillars out of it.
    wet: list = field(default_factory=list)
    relaid_for_water: bool = False
    # #641: the ends of a twin way merged onto this deck (_merge_twins), as
    # ``(node, s, side)``: its OSM end node, where that lies along this way,
    # and which way its approach leaves the deck ("a": towards A).
    # Their approaches are held on the deck like this way's own.
    merged_ends: list = field(default_factory=list)
    # Whether a twin carriageway was merged onto this deck (_merge_twins).
    twin_merged: bool = False
    # #849: the OSM end nodes of the other roads (no paths) on this deck.
    shared_nodes: set = field(default_factory=set)

    @property
    def half_width_m(self) -> float:
        return _DECKS[self.spans[0]].half_width_m

    def deck_y(self, s) -> np.ndarray:
        """Drive surface height at ``s`` along the way: a straight line from
        ``height_a`` at the deck's first joint to ``height_b`` at its last.
        The heights the roads arrive at are put at the deck's ends, not at
        the way's nodes: a 4 m way under a 13 m span would otherwise tilt
        the span by its ends' difference over 4 m."""
        s = np.asarray(s, dtype=np.float64)
        s0, s1 = float(self.joint_s[0]), float(self.joint_s[-1])
        return self.height_a + (self.height_b - self.height_a) * (s - s0) / (s1 - s0)

    def joint_heights(self) -> np.ndarray:
        return self.deck_y(self.joint_s)


def _span_keys(length_m: float, wide: bool) -> list[str]:
    """Spans covering ``length_m``: 26 m ones and at most one 13 m (Narrow
    only; the Wide deck has no 13 m span)."""
    if wide:
        return ["wide_26"] * max(1, math.ceil(length_m / 26.0 - 1e-9))
    n26 = int(length_m // 26.0)
    rest = length_m - 26.0 * n26
    keys = ["narrow_26"] * n26
    if rest > 1e-6 or not keys:
        keys.append("narrow_13" if rest <= 13.0 else "narrow_26")
    return keys


def _walk(path: np.ndarray, start: np.ndarray, from_seg: int, from_t: float, chord: float):
    """The first point on ``path`` after (segment ``from_seg``, fraction
    ``from_t``) whose straight distance from ``start`` is ``chord``; the
    path's last point when none is that far. Returns ``(point, seg, t)``."""
    for seg in range(from_seg, len(path) - 1):
        a, b = path[seg], path[seg + 1]
        t0 = from_t if seg == from_seg else 0.0
        d = b - a
        f = a - start
        # |f + t d| = chord, the larger root after t0
        qa = float(d @ d)
        if qa < 1e-12:
            continue
        qb = 2.0 * float(f @ d)
        qc = float(f @ f) - chord * chord
        disc = qb * qb - 4.0 * qa * qc
        if disc < 0.0:
            continue
        t = (-qb + math.sqrt(disc)) / (2.0 * qa)
        if t0 - 1e-9 <= t <= 1.0 + 1e-9:
            return a + d * t, seg, t
    return path[-1].copy(), len(path) - 2, 1.0


def _arc_s(path: np.ndarray, seg: int, t: float) -> float:
    lengths = np.hypot(*np.diff(path, axis=0).T)
    return float(lengths[:seg].sum() + lengths[seg] * t)


def _tangent(line: np.ndarray, at_start: bool, reach: float = 5.0) -> np.ndarray:
    """Unit direction of the way at an end, A -> B, read over ``reach``."""
    pts = line if at_start else line[::-1]
    acc = 0.0
    far = pts[1]
    for k in range(1, len(pts)):
        acc += float(np.hypot(*(pts[k] - pts[k - 1])))
        far = pts[k]
        if acc >= reach:
            break
    d = far - pts[0]
    n = float(np.hypot(*d)) or 1.0
    return d / n if at_start else -d / n


def _layout(line: np.ndarray, length_m: float, wide: bool, keys: Optional[list] = None,
            over: Optional[float] = None):
    """Spans and joints over ``line``: the bridge plus the end margins,
    centred (or starting ``over`` metres before the way's first node), the
    joints walked along the way."""
    if keys is None:
        keys = _span_keys(length_m + 2.0 * BRIDGE_END_MARGIN_M, wide)
    total = sum(_DECKS[k].length_m for k in keys)
    if over is None:
        over = (total - length_m) / 2.0
    ta = _tangent(line, True)
    tb = _tangent(line, False)
    # The far end runs on past the overhang: on a curved way the chords
    # cover less ground than the arc, and the last span must not be cut
    # short where the path would end.
    path = np.vstack([line[0] - ta * over, line,
                      line[-1] + tb * (max(total - length_m - over, 0.0) + total)])
    joints = [path[0].copy()]
    seg, t = 0, 0.0
    s_on_path = [0.0]
    for key in keys:
        point, seg, t = _walk(path, joints[-1], seg, t, _DECKS[key].length_m)
        joints.append(point)
        s_on_path.append(_arc_s(path, seg, t))
    joints = np.asarray(joints)
    joint_s = np.asarray(s_on_path) - over
    turn = 0.0
    for k in range(1, len(joints) - 1):
        d0 = joints[k] - joints[k - 1]
        d1 = joints[k + 1] - joints[k]
        c = float(d0 @ d1) / max(1e-9, float(np.hypot(*d0) * np.hypot(*d1)))
        turn = max(turn, math.degrees(math.acos(max(-1.0, min(1.0, c)))))
    return keys, joints, joint_s, turn

def _project(polyline: np.ndarray, x: float, z: float) -> tuple[float, float]:
    """``(s, distance)`` of the nearest point of ``polyline`` to (x, z)."""
    a = polyline[:-1]
    d = np.diff(polyline, axis=0)
    ll = np.maximum((d * d).sum(axis=1), 1e-12)
    t = np.clip(((x - a[:, 0]) * d[:, 0] + (z - a[:, 1]) * d[:, 1]) / ll, 0.0, 1.0)
    px = a[:, 0] + d[:, 0] * t
    pz = a[:, 1] + d[:, 1] * t
    dist = np.hypot(px - x, pz - z)
    k = int(np.argmin(dist))
    seg_len = np.sqrt(ll)
    s = float(seg_len[:k].sum() + seg_len[k] * t[k])
    return s, float(dist[k])


def _project_many(polyline: np.ndarray, xs: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``_project`` for many points at once: ``(s, distance)`` arrays, the
    same values point by point. #418: one call per sample point (296 539 on
    Lillehammer) kept a worker thread in 12 s of tiny numpy calls, and the
    web server's event loop could not get the GIL for seconds meanwhile."""
    a = polyline[:-1]
    d = np.diff(polyline, axis=0)
    ll = np.maximum((d * d).sum(axis=1), 1e-12)
    x = np.asarray(xs, dtype=float)[:, None]
    z = np.asarray(zs, dtype=float)[:, None]
    t = np.clip(((x - a[:, 0]) * d[:, 0] + (z - a[:, 1]) * d[:, 1]) / ll, 0.0, 1.0)
    px = a[:, 0] + d[:, 0] * t
    pz = a[:, 1] + d[:, 1] * t
    dist = np.hypot(px - x, pz - z)
    k = np.argmin(dist, axis=1)
    seg_len = np.sqrt(ll)
    # The prefix sums exactly as _project takes them (seg_len[:k].sum()).
    prefix = np.array([seg_len[:i].sum() for i in range(len(seg_len))])
    rows = np.arange(len(k))
    return prefix[k] + seg_len[k] * t[rows, k], dist[rows, k]


def _run_projection(plan: BridgePlan, x: float, z: float) -> tuple[float, float]:
    """``(s along the way from A, distance from the spans' centre line)``."""
    s_run, dist = _project(plan.joints, x, z)
    return s_run + float(plan.joint_s[0]), dist


# --- #625: the pillars and the water ---------------------------------------

# The weights the layouts are compared by. A pillar in the water outweighs
# everything; among layouts that must keep one (a river wider than a span) it
# stands as near mid-river as they allow. More deck than the way needs is
# taken only to get a pillar out of the water, never for the clearance alone
# (owner, D5: a rule of thumb). Decks side by side keep their joints in step.
_COST_WET = 1000.0
_COST_OFF_MIDDLE_PER_M = 5.0
_COST_NEAR_EDGE_PER_M = 10.0
_COST_EXTRA_PER_M = 60.0 / 13.0
_COST_OUT_OF_STEP_PER_M = 2.0
_COST_SLIDE_PER_M = 0.1
# The 13 m span moved to the chain's other end, or in between two 26 m spans
# (a short span in the middle of a long bridge is the odd one out).
_COST_ORDER_END = 1.0
_COST_ORDER_BETWEEN = 15.0
# The wet stretches are read this far beyond the way's ends (a joint of a
# long overhang lies there).
_WATER_REACH_M = 40.0
# How many of the best layouts are walked along the way before the first
# that the way's bends allow is taken.
_LAYOUT_TRIES = 12


def water_shapes(water_features: Optional[dict], transformer):
    """The open water the pillars keep out of (#625), as a ``shapely.STRtree``
    of local (x, z) polygons; ``None`` when there is none. ``water_features``:
    the map's water as WGS84 GeoJSON, as the heightmap step has it. Every
    flowing line the carve cuts (not the stretches OSM puts under ground) at
    its nominal width, every river area and every standing water, each grown
    by ``BRIDGE_WATER_EDGE_M``."""
    import shapely
    from shapely.geometry import shape

    from services.feature_extractor import _estimate_river_width
    from services.heightmap_generator import (
        FLOWING_AREA_TYPES, STANDING_WATER_TAGS, _RIVER_WATER_TYPES,
    )
    from services.stream_crossings import is_covered

    if not water_features or transformer is None:
        return None

    def to_local(coords):
        x, z = transformer.wgs84_to_local_arrays(coords[:, 0], coords[:, 1])
        return np.column_stack([x, z])

    standing = set(STANDING_WATER_TAGS["water_type"])
    shapes = []
    for feature in water_features.get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        kind = geom.get("type")
        water_type = props.get("water_type", "")
        if kind in ("LineString", "MultiLineString"):
            if water_type not in _RIVER_WATER_TYPES or is_covered(props):
                continue
            grow = _estimate_river_width(water_type) / 2.0 + BRIDGE_WATER_EDGE_M
        elif kind in ("Polygon", "MultiPolygon"):
            if not (water_type in FLOWING_AREA_TYPES or water_type in standing
                    or props.get("natural") in STANDING_WATER_TAGS["natural"]):
                continue
            grow = BRIDGE_WATER_EDGE_M
        else:
            continue
        try:
            local = shapely.transform(shape(geom), to_local)
            if kind.endswith("Polygon") and not local.is_valid:
                local = local.buffer(0)
            grown = local.buffer(grow)
        except Exception:  # noqa: BLE001 - one broken shape is not the map's water
            continue
        if not grown.is_empty:
            shapes.append(grown)
    return shapely.STRtree(shapes) if shapes else None


def _wet_stretches(line: np.ndarray, half_width_m: float, water) -> list[tuple[float, float]]:
    """Where the way lies over water: ``(s0, s1)`` along it from A, for
    every piece of ``water`` under a strip ``half_width_m`` to each side of
    the way (the pillar is as wide as the deck), read ``_WATER_REACH_M``
    beyond each end, overlapping pieces as one."""
    import shapely
    from shapely.geometry import LineString

    if water is None:
        return []
    path = LineString(np.vstack([
        line[0] - _tangent(line, True) * _WATER_REACH_M, line,
        line[-1] + _tangent(line, False) * _WATER_REACH_M,
    ]))
    strip = path.buffer(half_width_m, cap_style=2)
    found = []
    for i in water.query(strip, predicate="intersects"):
        part = water.geometries[int(i)].intersection(strip)
        for piece in getattr(part, "geoms", [part]):
            if piece.is_empty or piece.geom_type != "Polygon":
                continue
            s = shapely.line_locate_point(path, shapely.points(np.asarray(piece.exterior.coords)))
            found.append((float(s.min()) - _WATER_REACH_M, float(s.max()) - _WATER_REACH_M))
    found.sort()
    merged: list[tuple[float, float]] = []
    for s0, s1 in found:
        if merged and s0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
        else:
            merged.append((s0, s1))
    return merged


def _pillar_in_water(s: float, wet: list) -> bool:
    """Whether the pillar under a joint at ``s`` meets a wet stretch."""
    return any(s0 - BRIDGE_PILLAR_HALF_LENGTH_M < s < s1 + BRIDGE_PILLAR_HALF_LENGTH_M
               for s0, s1 in wet)


def _water_cost(interior: np.ndarray, wet: list, in_step: tuple = ()) -> tuple[float, int]:
    """What a layout's interior joints (``s`` along the way) cost against
    the water, and how many of their pillars stand in it. ``in_step``: the
    joints of the deck beside this one, on this way's ``s``."""
    cost, in_water = 0.0, 0
    for s in interior:
        for s0, s1 in wet:
            gap = max(s0 - s, s - s1)        # from the water's edge out to the joint
            if gap < BRIDGE_PILLAR_HALF_LENGTH_M:
                in_water += 1
                cost += _COST_WET + _COST_OFF_MIDDLE_PER_M * abs(s - (s0 + s1) / 2.0)
                break
            near = BRIDGE_PILLAR_HALF_LENGTH_M + BRIDGE_PILLAR_WATER_CLEAR_M - gap
            if near > 0.0:
                cost += _COST_NEAR_EDGE_PER_M * near
        if len(in_step):
            cost += _COST_OUT_OF_STEP_PER_M * float(np.min(np.abs(np.asarray(in_step) - s)))
    return cost, in_water


def _keys_for(total_m: float, wide: bool) -> list[str]:
    return _span_keys(total_m - 1e-6, wide)


def _orders(keys: list) -> list[list]:
    """The orders the spans can lie in: the one 13 m span at each place,
    the order given first."""
    out = [list(keys)]
    if "narrow_13" in keys and len(keys) > 1:
        rest = [k for k in keys if k != "narrow_13"]
        for at in range(len(keys) - 1, -1, -1):
            order = rest[:at] + ["narrow_13"] + rest[at:]
            if order not in out:
                out.append(order)
    return out


def _interior(keys: list, over: float) -> np.ndarray:
    """The interior joints' ``s`` on a straight way."""
    return np.cumsum([_DECKS[k].length_m for k in keys])[:-1] - over


def _dry_layouts(length_m: float, wide: bool, wet: list, keys: list,
                 over: Optional[float] = None, in_step: tuple = ()) -> list[tuple]:
    """The layouts of a deck that cost less against the water than
    ``keys`` laid as today (centred, or ``over`` before A), best first:
    ``(cost, pillars in water, keys, over)``. Empty when today's layout has
    no pillar in the water (it is then kept as it is, the clearance being a
    rule of thumb), or when nothing is better.

    Tried: the 13 m span at each place (Narrow only); the chain slid along
    the way, ``BRIDGE_WATER_SLIDE_STEP_M`` at a time, never less than
    ``BRIDGE_END_MARGIN_M`` over an end; then up to ``BRIDGE_WATER_EXTRA_M``
    more deck. With ``over`` given (a deck held at one end only, whose other
    end stops at the way's node) only the order is tried."""
    total = sum(_DECKS[k].length_m for k in keys)
    start = over if over is not None else (total - length_m) / 2.0
    today, today_wet = _water_cost(_interior(keys, start), wet, in_step)
    if not today_wet:
        return []
    return [c for c in _all_layouts(length_m, wide, wet, keys, over, in_step) if c[0] < today - 1e-9]


def _all_layouts(length_m: float, wide: bool, wet: list, keys: list,
                 over: Optional[float] = None, in_step: tuple = ()) -> list[tuple]:
    """Every layout :func:`_dry_layouts` weighs, today's included, best
    first: ``(cost, pillars in water, keys, over)``."""
    fixed = over is not None
    total = sum(_DECKS[k].length_m for k in keys)
    found = []
    step = 26.0 if wide else 13.0
    extras = [0.0] if fixed else [step * k for k in range(int(BRIDGE_WATER_EXTRA_M // step) + 1)]
    for extra in extras:
        chain = list(keys) if not extra else _keys_for(total + extra, wide)
        chain_total = sum(_DECKS[k].length_m for k in chain)
        centred = over if fixed else (chain_total - length_m) / 2.0
        slack = 0.0 if fixed else centred - BRIDGE_END_MARGIN_M
        slides = [0.0]
        n = int(max(slack, 0.0) // BRIDGE_WATER_SLIDE_STEP_M)
        for k in range(1, n + 1):
            slides += [k * BRIDGE_WATER_SLIDE_STEP_M, -k * BRIDGE_WATER_SLIDE_STEP_M]
        for index, order in enumerate(_orders(chain)):
            moved = 0.0 if not index else (
                _COST_ORDER_END if "narrow_13" in (order[0], order[-1]) else _COST_ORDER_BETWEEN)
            for slide in slides:
                cost, in_water = _water_cost(_interior(order, centred + slide), wet, in_step)
                cost += _COST_EXTRA_PER_M * extra + _COST_SLIDE_PER_M * abs(slide) + moved
                found.append((cost, in_water, order, centred + slide))
    found.sort(key=lambda c: c[0])
    return found


def _lay_spans(line: np.ndarray, length_m: float, wide: bool, wet: list,
               in_step: tuple = (), keys: Optional[list] = None, over: Optional[float] = None):
    """``_layout`` with the pillars kept out of the water (#625): today's
    layout where none of its pillars meets ``wet``, else the best of
    ``_dry_layouts`` that the way's bends allow. Returns ``(keys, joints,
    joint_s, turn, relaid)``."""
    base = _layout(line, length_m, wide, keys, over)
    if not wet:
        return (*base, False)
    for _cost, _n, order, start in _dry_layouts(
            length_m, wide, wet, base[0], over, in_step)[:_LAYOUT_TRIES]:
        laid = _layout(line, length_m, wide, order, start)
        if laid[3] <= max(BRIDGE_MAX_JOINT_TURN_DEG, base[3]):
            return (*laid, True)
    return (*base, False)


def _off_the_way_m(line: np.ndarray, joints: np.ndarray) -> float:
    """How far the way ``line`` gets from the spans laid for it, at most.

    #849: on a ramp that turns back on itself no point lies a span's length
    from its start, and the spans went on straight ahead: a 70 m loop in
    Bergen had its deck 78 m out over the ground, 25 m off the way."""
    from shapely import distance, linestrings, points, segmentize

    way = segmentize(linestrings(np.asarray(line, dtype=np.float64)), 1.0)
    xy = np.asarray(way.coords)
    return float(distance(linestrings(np.asarray(joints, dtype=np.float64)), points(xy[:, 0], xy[:, 1])).max())


def _beside(line: np.ndarray, length_m: float, plan: BridgePlan) -> bool:
    """Whether ``plan``'s deck lies beside the way ``line`` (the other
    carriageway): parallel within ``BRIDGE_TWIN_MAX_ANGLE_DEG``, within
    ``BRIDGE_PAIR_MAX_GAP_M``, of comparable length, its middle beside this
    way."""
    from shapely.geometry import LineString

    if min(length_m, plan.length_m) < BRIDGE_PAIR_MIN_LENGTH_SHARE * max(length_m, plan.length_m):
        return False
    d = line[-1] - line[0]
    dp = plan.line[-1] - plan.line[0]
    cos = abs(float(d @ dp)) / max(1e-9, float(np.hypot(*d) * np.hypot(*dp)))
    if cos < math.cos(math.radians(BRIDGE_TWIN_MAX_ANGLE_DEG)):
        return False
    if LineString(line).distance(LineString(plan.line)) > BRIDGE_PAIR_MAX_GAP_M:
        return False
    mid = (plan.line[0] + plan.line[-1]) / 2.0
    s_mid, _ = _project(line, float(mid[0]), float(mid[1]))
    return 0.0 < s_mid < length_m


def _s_on_way(line: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``s`` along the way ``line`` from A of each point, the way run on
    straight past its ends (a joint of the deck beside it may lie beside this
    one's overhang)."""
    ta, tb = _tangent(line, True), _tangent(line, False)
    path = np.vstack([line[0] - ta * _WATER_REACH_M, line, line[-1] + tb * _WATER_REACH_M])
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not len(points):
        return np.zeros(0)
    s, _ = _project_many(path, points[:, 0], points[:, 1])
    return np.asarray(s) - _WATER_REACH_M


def _point_on_way(line: np.ndarray, s: float) -> np.ndarray:
    """The point at ``s`` along the way ``line``, the way run on straight
    past its ends (the inverse of :func:`_s_on_way`)."""
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    if s < 0.0:
        return line[0] + _tangent(line, True) * s
    if s > cum[-1]:
        return line[-1] + _tangent(line, False) * (s - cum[-1])
    return np.array([np.interp(s, cum, line[:, 0]), np.interp(s, cum, line[:, 1])])


def _joints_beside(plans: list[BridgePlan], line: np.ndarray, length_m: float) -> tuple:
    """The interior joints of a deck already planned that lies beside this
    way (:func:`_beside`), as ``s`` along this way: its pillars are kept in
    step with them. Empty when there is none."""
    for plan in plans:
        if len(plan.joints) < 3 or not _beside(line, length_m, plan):
            continue
        return tuple(float(v) for v in _s_on_way(line, (plan.joints - plan.offset)[1:-1]))
    return ()


# --- #643: the layouts of two decks side by side, chosen together ----------

# How many of a deck's layouts (the fewest pillars in water, cheapest first)
# are tried against the other deck's.
_PAIR_TRIES = 60


@dataclass
class _Laid:
    cost: float
    wet: int
    keys: list
    joints: np.ndarray            # on the way's own line (no offset)
    joint_s: np.ndarray
    turn: float


def _candidates(plan: BridgePlan, keys: Optional[list] = None,
                over: Optional[float] = None) -> list[_Laid]:
    """The layouts a deck may take, against its own water: those with the
    fewest pillars in it, cheapest first, that the way's bends allow
    (as :func:`_lay_spans`). ``keys``/``over``: a deck held at one end
    (``seat_bridges``), only the order of ``keys`` tried."""
    if keys is None:
        keys = _span_keys(plan.length_m + 2.0 * BRIDGE_END_MARGIN_M, plan.wide)
    base = _layout(plan.line, plan.length_m, plan.wide, keys, over)
    every = _all_layouts(plan.length_m, plan.wide, plan.wet, base[0], over)
    if not every:
        return []
    fewest = min(c[1] for c in every)
    out = []
    for cost, n, order, start in every:
        if n != fewest:
            continue
        laid = _layout(plan.line, plan.length_m, plan.wide, order, start)
        if laid[3] > max(BRIDGE_MAX_JOINT_TURN_DEG, base[3]):
            continue
        out.append(_Laid(cost, n, laid[0], laid[1], laid[2], laid[3]))
        if len(out) >= _PAIR_TRIES:
            break
    return out


def _out_of_step(s_a: np.ndarray, s_b: np.ndarray) -> Optional[float]:
    """How far out of step two decks' interior joints stand (``s`` along one
    way): the summed distance from each joint of the deck with fewer to the
    nearest of the other's. ``None`` when not in step: one of them farther
    than ``BRIDGE_PAIR_IN_STEP_M``. 0 when either has no interior joint."""
    few, many = (s_a, s_b) if len(s_a) <= len(s_b) else (s_b, s_a)
    if not len(few):
        return 0.0
    gaps = np.min(np.abs(np.asarray(few)[:, None] - np.asarray(many)[None, :]), axis=1)
    if float(gaps.max()) > BRIDGE_PAIR_IN_STEP_M + 1e-6:
        return None
    return float(gaps.sum())


def _set_layout(plan: BridgePlan, laid: _Laid) -> None:
    plan.spans = list(laid.keys)
    plan.joints = laid.joints + plan.offset
    plan.joint_s = laid.joint_s
    plan.max_joint_deg = laid.turn
    plan.relaid_for_water = True


def _pair_layouts(plans: list[BridgePlan]) -> int:
    """#643 (owner's rule, 2026-12-18): two decks side by side (the
    carriageways of one road, :func:`_beside`) over the same water choose
    their layouts together. 1. no pillar in the water where the spans can
    avoid it; 2. among those layouts the pair takes one whose joints stand
    side by side (:func:`_out_of_step`), the cheapest of them; 3. when no
    such pair of dry layouts exists, each deck keeps its own; 4. never in
    step at the cost of a wet pillar. A pair already in step is left as it
    is. Returns the number of pairs laid afresh."""
    done = 0
    for i, a in enumerate(plans):
        for b in plans[i + 1:]:
            if not (a.wet or b.wet) or not _beside(a.line, a.length_m, b):
                continue
            now = _out_of_step(a.joint_s[1:-1], _s_on_way(a.line, (b.joints - b.offset)[1:-1]))
            if now is not None:
                continue
            best = None
            cands_a, cands_b = _candidates(a), _candidates(b)
            if not cands_a or not cands_b:
                continue
            on_a = [_s_on_way(a.line, cb.joints[1:-1]) for cb in cands_b]
            for ca in cands_a:
                for cb, sb in zip(cands_b, on_a):
                    gap = _out_of_step(ca.joint_s[1:-1], sb)
                    if gap is None:
                        continue
                    score = ca.cost + cb.cost + _COST_OUT_OF_STEP_PER_M * gap
                    if best is None or score < best[0]:
                        best = (score, ca, cb)
            if best is None:
                continue                      # rule 3: each keeps its own
            _set_layout(a, best[1])
            _set_layout(b, best[2])
            done += 1
    return done


def _in_step_relay(plan: BridgePlan, plans: list[BridgePlan], keys: list, over: float):
    """#643: a deck of a pair laid again from a held end (``seat_bridges``):
    the cheapest of its layouts with the fewest pillars in the water whose
    joints stand in step with the deck beside it. Read after the deck was
    laid on its own (``plan.joint_s``); ``None`` when that layout is in step
    already, when there is no
    deck beside it over the same water, or none of those layouts is in step
    (the deck then takes its own layout, :func:`_lay_spans`)."""
    for other in plans:
        if other is plan:
            continue
        if not (plan.wet or other.wet) or not _beside(plan.line, plan.length_m, other):
            continue
        beside = _s_on_way(plan.line, (other.joints - other.offset)[1:-1])
        if _out_of_step(plan.joint_s[1:-1], beside) is not None:
            return None                       # its own layout is in step already
        best = None
        for cand in _candidates(plan, keys, over):
            gap = _out_of_step(cand.joint_s[1:-1], beside)
            if gap is None:
                continue
            score = cand.cost + _COST_OUT_OF_STEP_PER_M * gap
            if best is None or score < best[0]:
                best = (score, cand)
        return None if best is None else best[1]
    return None


# --- #641: twins close enough for one wide deck -----------------------------

def _twin_fit(a: BridgePlan, b: BridgePlan) -> Optional[tuple[float, float]]:
    """Whether ``b`` is ``a``'s twin (parallel, mapped closer than their two
    decks are wide, lying alongside ``a`` for most of its length) whose road
    fits beside ``a``'s on one wide deck: ``(centre, width)``, the deck's
    centre line sideways off ``a``'s way (along its left normal) and the
    width of road it carries; ``None`` otherwise."""
    if a.twin_merged or b.twin_merged:
        return None
    da, db = a.line[-1] - a.line[0], b.line[-1] - b.line[0]
    la, lb = float(np.hypot(*da)), float(np.hypot(*db))
    if la < 1e-6 or lb < 1e-6:
        return None
    if abs(float(da @ db)) / (la * lb) < math.cos(math.radians(BRIDGE_TWIN_MAX_ANGLE_DEG)):
        return None
    # b's way, a point a metre, located along and beside a's.
    seg = np.hypot(*np.diff(b.line, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, b.length_m, max(2, int(math.ceil(b.length_m)) + 1))
    pts = np.column_stack([np.interp(s, cum, b.line[:, 0]), np.interp(s, cum, b.line[:, 1])])
    along = _s_on_way(a.line, pts)
    inside = (along >= -BRIDGE_END_MARGIN_M) & (along <= a.length_m + BRIDGE_END_MARGIN_M)
    if np.count_nonzero(inside) / len(pts) < BRIDGE_SHARED_SHARE:
        return None
    na = np.array([-da[1], da[0]]) / la
    # Sideways: from the nearest point of a's way, along a's normal.
    _, dist = _project_many(a.line, pts[inside, 0], pts[inside, 1])
    sign = np.sign(((pts[inside] - a.line[0]) @ na))
    off = float(np.median(dist * np.where(sign == 0.0, 1.0, sign)))
    if abs(off) >= a.half_width_m + b.half_width_m + BRIDGE_TWIN_GAP_M:
        return None                          # their own decks fit side by side
    wa, wb = float(a.built_width_m), float(b.built_width_m)
    lo = min(-wa / 2.0, off - wb / 2.0)
    hi = max(wa / 2.0, off + wb / 2.0)
    if hi - lo > BRIDGE_TWIN_MERGE_MAX_M + 1e-6:
        return None
    return (lo + hi) / 2.0, hi - lo


def _ends_on(line: np.ndarray, other: np.ndarray, node_a: tuple, node_b: tuple) -> list[tuple]:
    """``BridgePlan.merged_ends`` of the way ``other`` (its end nodes
    ``node_a``, ``node_b``) on the deck of the way ``line``."""
    ends_s = _s_on_way(line, np.array([other[0], other[-1]]))
    # The side by the pair, not by the half of the length each end lies in:
    # a ramp shorter than the deck's way and shifted along it has both ends
    # in one half (Lanna: -3.7 and +3.2 m on an 8.6 m way).
    first = 0 if ends_s[0] <= ends_s[1] else 1
    return [(node_a, float(ends_s[0]), "a" if first == 0 else "b"),
            (node_b, float(ends_s[1]), "b" if first == 0 else "a")]


def _merge_twins(plans: list[BridgePlan], water) -> int:
    """#641 (owner, 2026-12-18): twin decks mapped closer than their two
    decks are wide, whose roads fit on one wide deck (:func:`_twin_fit`),
    become that one deck: the earlier (higher-ranked) way's, laid on the wide
    spans, its centre line moved sideways to the middle of the two roads;
    the other way rides on it (``shared_ids``) and its approaches are held on
    it (``merged_ends``). Returns the number of ways merged."""
    merged = 0
    i = 0
    while i < len(plans):
        a = plans[i]
        j = i + 1
        while j < len(plans):
            b = plans[j]
            fit = _twin_fit(a, b)
            if fit is None:
                j += 1
                continue
            centre, _width = fit
            d = a.line[-1] - a.line[0]
            na = np.array([-d[1], d[0]]) / float(np.hypot(*d))
            a.wide = True
            a.offset = na * centre
            a.wet = _wet_stretches(a.line + a.offset, _DECKS["wide_26"].half_width_m, water)
            keys, joints, joint_s, turn, relaid = _lay_spans(a.line, a.length_m, True, a.wet)
            a.spans, a.joints, a.joint_s, a.max_joint_deg = keys, joints + a.offset, joint_s, turn
            a.relaid_for_water = relaid
            a.shared_ids.extend(x for x in b.osm_ids + b.shared_ids if x is not None)
            a.shared_nodes |= {b.node_a, b.node_b} | b.shared_nodes
            # A way that rode on b's deck (#849) rides on this one now.
            ends = _ends_on(a.line, b.line, b.node_a, b.node_b)
            same_way = ends[0][2] == "a"
            a.merged_ends.extend(ends)
            for node, at, side in b.merged_ends:
                on_a = float(_s_on_way(a.line, _point_on_way(b.line, at))[0])
                a.merged_ends.append((node, on_a, side if same_way else "ba"["ab".index(side)]))
            a.twin_merged = True
            del plans[j]
            merged += 1
        i += 1
    return merged


def _ends_met(features: list, transformer) -> dict[int, tuple[bool, bool]]:
    """#601: for each deck bridge way (by index into ``features``), whether
    another way meets its first and its last point. A bridge no way meets at
    either end is a lone structure in OSM (SE_59N_15E: way 305437861, a
    15 m path bridge over a forest stream, joined to nothing): a deck there
    is a road bridge in the forest with no road on or near it."""
    lines = []
    for feature in features:
        geom = feature.get("geometry") or {}
        coords = (geom.get("coordinates") or []) if geom.get("type") == "LineString" else []
        lines.append([tuple(c[:2]) for c in coords] if len(coords) >= 2 else None)
    nodes: dict[tuple, set] = {}
    for i, coords in enumerate(lines):
        for c in coords or ():
            nodes.setdefault(_node_key(c), set()).add(i)
    local: dict[int, np.ndarray] = {}

    def local_line(i):
        if i not in local:
            arr = np.asarray(lines[i], dtype=np.float64)
            vx, vz = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
            local[i] = np.column_stack([vx, vz])
        return local[i]

    def near(i, point) -> bool:
        p = np.asarray(transformer.wgs84_to_local_arrays(
            np.array([point[0]]), np.array([point[1]])), dtype=np.float64).ravel()
        for j, coords in enumerate(lines):
            if j == i or coords is None:
                continue
            line = local_line(j)
            lo, hi = line.min(axis=0) - _END_MET_M, line.max(axis=0) + _END_MET_M
            if (p < lo).any() or (p > hi).any():
                continue
            a, b = line[:-1], line[1:]
            d = b - a
            t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-12), 0.0, 1.0)
            if np.hypot(*(a + d * t[:, None] - p).T).min() <= _END_MET_M:
                return True
        return False

    out = {}
    for i, feature in enumerate(features):
        if lines[i] is None or not is_deck_bridge(feature.get("properties") or {}):
            continue
        out[i] = tuple(
            len(nodes.get(_node_key(end), ()) - {i}) > 0 or near(i, end)
            for end in (lines[i][0], lines[i][-1])
        )
    return out


def plan_bridges(road_features: Optional[dict], transformer,
                 water_features: Optional[dict] = None) -> tuple[list[BridgePlan], dict]:
    """Where the decks go, in plan (step 1). Returns ``(plans, stats)``.

    ``water_features`` (#625): the map's water, WGS84 GeoJSON. With it the
    spans are laid so that no pillar stands in water where they can avoid it
    (:func:`_lay_spans`); without it every deck is laid as before."""
    from services.road_processor import feature_built_width_m
    from services.road_topology import road_rank

    stats = {"ways": 0, "decks": 0, "shared": 0, "off_terrain": 0, "too_curved": 0, "spans": 0,
             "unconnected": 0, "footpaths": 0, "over_water": 0, "relaid_for_water": 0}
    size = getattr(transformer, "terrain_size_m", None)
    if not size or not road_features:
        return [], stats
    try:
        water = water_shapes(water_features, transformer)
    except Exception:  # noqa: BLE001 - the decks are laid all the same, as before #625
        logger.warning("Reading the water under the bridges failed", exc_info=True)
        water = None
    width_m, depth_m = size
    features = road_features.get("features") or []
    ends_met = _ends_met(features, transformer)
    candidates = []
    for index, feature in enumerate(features):
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if geom.get("type") != "LineString" or not is_deck_bridge(props):
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        stats["ways"] += 1
        arr = np.asarray([c[:2] for c in coords], dtype=np.float64)
        vx, vz = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
        line = np.column_stack([vx, vz])
        keep = np.concatenate([[True], np.hypot(*np.diff(line, axis=0).T) > 1e-3])
        line = line[keep]
        if len(line) < 2:
            continue
        inside = (vx >= 0) & (vx <= width_m) & (vz >= 0) & (vz <= depth_m)
        if not inside.all():
            # A deck half off the map has nothing to stand on there.
            stats["off_terrain"] += 1
            continue
        try:
            built = float(feature_built_width_m(feature))
        except (KeyError, TypeError, ValueError):
            built = 4.0
        length = float(np.hypot(*np.diff(line, axis=0).T).sum())
        if length <= 0.0:
            continue
        ids = list(props.get("osm_ids") or [props.get("osm_id")])
        candidates.append((
            road_rank(props.get("highway")), -built, -length, ids, props, built, line, length,
            _node_key(coords[0]), _node_key(coords[-1]), ends_met.get(index, (True, True)),
        ))
    candidates.sort(key=lambda c: c[:3])

    plans: list[BridgePlan] = []
    for _, _, _, ids, props, built, line, length, node_a, node_b, met in candidates:
        # A path beside a road bridge rides on its deck (Q2, #601); any other way
        # only when it is the same structure mapped twice. Two carriageways
        # side by side get a deck each, pushed apart (_part_twins).
        path_like = (props.get("highway") or "") in BRIDGE_SHARED_PATH_CLASSES
        host = _shared_host(plans, line, length, None if path_like else BRIDGE_DUPLICATE_M)
        if host is not None:
            host.shared_ids.extend(i for i in ids if i is not None)
            if (props.get("highway") or "") not in BRIDGE_UNCAPPED_CLASSES:
                # #849: the lanes of one road, mapped as two bridges on one
                # line: the road to the other lane is held on this deck too.
                # Not a path: it is not held, so it keeps its clearance.
                host.shared_nodes |= {node_a, node_b}
                host.merged_ends.extend(_ends_on(host.line, line, node_a, node_b))
            stats["shared"] += 1
            continue
        if not any(met):
            # #601: no way meets the bridge at either end, so no road leads
            # onto a deck here: it would stand alone in the field or forest.
            # Left as the ground is (the way itself is still built).
            stats["unconnected"] += 1
            continue
        if (props.get("highway") or "") in BRIDGE_NO_DECK_CLASSES:
            # #601 (owner, 2026-12-17): no deck for a path, footway, steps or
            # bridleway bridge; the road deck is far too big and there is no
            # vanilla footbridge.
            stats["footpaths"] += 1
            continue
        wide = built >= BRIDGE_WIDE_MIN_BUILT_M
        half_width = _DECKS["wide_26" if wide else "narrow_26"].half_width_m
        wet = _wet_stretches(line, half_width, water)
        keys, joints, joint_s, turn, relaid = _lay_spans(
            line, length, wide, wet,
            _joints_beside(plans, line, length) if wet else ())
        if turn > BRIDGE_MAX_JOINT_TURN_DEG or _off_the_way_m(line, joints) > half_width:
            # Straight spans cannot follow a bend this tight: the chain
            # would gape at its joints, or (#849: a ramp that turns back on
            # itself) leave the way. Left as the ground is.
            stats["too_curved"] += 1
            continue
        plans.append(BridgePlan(
            osm_ids=[i for i in ids if i is not None],
            highway=props.get("highway") or "",
            built_width_m=built, wide=wide, node_a=node_a, node_b=node_b,
            line=line, length_m=length, spans=keys, joints=joints, joint_s=joint_s,
            max_joint_deg=turn, wet=wet, relaid_for_water=relaid,
        ))
        stats["over_water"] += int(bool(wet))
        stats["relaid_for_water"] += int(relaid)
    # #641: twins that fit on one wide deck get it; #643: decks side by side
    # over the same water lay their pillars in step; the twins left are
    # pushed apart.
    stats["twins_merged"] = _merge_twins(plans, water)
    stats["pairs_in_step"] = _pair_layouts(plans)
    stats["twins_parted"] = _part_twins(plans)
    stats["decks"] = len(plans)
    stats["spans"] = sum(len(p.spans) for p in plans)
    return plans, stats


def _part_twins(plans: list[BridgePlan]) -> int:
    """Push apart, sideways, decks that lie side by side and overlap (the
    two carriageways of a road, mapped closer than two decks are wide)
    until ``BRIDGE_TWIN_GAP_M`` is left between them. Each road stays on
    its OSM line, on its own deck (owner decision, 2026-12-11). Returns
    the number of pairs moved."""
    from shapely.geometry import LineString

    moved = 0
    for i, a in enumerate(plans):
        for b in plans[i + 1:]:
            la, lb = LineString(a.joints), LineString(b.joints)
            need = a.half_width_m + b.half_width_m + BRIDGE_TWIN_GAP_M
            if la.distance(lb) >= need:
                continue
            da, db = a.joints[-1] - a.joints[0], b.joints[-1] - b.joints[0]
            cos = abs(float(da @ db)) / max(1e-9, float(np.hypot(*da) * np.hypot(*db)))
            if cos < math.cos(math.radians(BRIDGE_TWIN_MAX_ANGLE_DEG)):
                continue                     # one crosses the other: not twins
            # How far apart they are where they lie side by side, and on
            # which side of ``a`` ``b`` lies.
            na = np.array([-da[1], da[0]]) / np.hypot(*da)
            side, gaps = [], []
            for x, z in a.joints:
                p = lb.interpolate(lb.project(_point(x, z)))
                off = np.array([p.x - x, p.y - z])
                if abs(float(off @ (da / np.hypot(*da)))) > 1.0:
                    continue                 # past b's end
                side.append(float(off @ na))
                gaps.append(float(np.hypot(*off)))
            if not gaps:
                continue
            gap = float(np.min(gaps))
            if gap >= need:
                continue
            sign = 1.0 if np.median(side) >= 0.0 else -1.0
            push = (need - gap) / 2.0
            nb = np.array([-db[1], db[0]]) / np.hypot(*db)
            nb = nb if float(nb @ na) * sign > 0 else -nb
            a.offset = a.offset - na * sign * push
            b.offset = b.offset + nb * push
            a.joints = a.joints - na * sign * push
            b.joints = b.joints + nb * push
            moved += 1
    return moved


def _point(x, z):
    from shapely.geometry import Point

    return Point(float(x), float(z))


def _shared_host(plans: list[BridgePlan], line: np.ndarray, length: float,
                 reach_m: Optional[float] = None) -> Optional[BridgePlan]:
    """The deck this way lies on for ``BRIDGE_SHARED_SHARE`` of its length:
    within its half width + ``BRIDGE_SHARED_MARGIN_M``, or ``reach_m``."""
    if not plans:
        return None
    n = max(2, int(math.ceil(length)) + 1)
    seg = np.hypot(*np.diff(line, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.linspace(0.0, length, n)
    xs = np.interp(s, cum, line[:, 0])
    zs = np.interp(s, cum, line[:, 1])
    for plan in plans:
        reach = plan.half_width_m + BRIDGE_SHARED_MARGIN_M if reach_m is None else reach_m
        run = float(np.hypot(*np.diff(plan.joints, axis=0).T).sum())
        s_run, dist = _project_many(plan.joints, xs, zs)
        on = int(np.count_nonzero((dist <= reach) & (s_run >= -0.5) & (s_run <= run + 0.5)))
        if on / n >= BRIDGE_SHARED_SHARE:
            return plan
    return None


def drop_crossings_under(crossings: list, plans: list[BridgePlan]) -> tuple[list, int]:
    """The stream crossings that are not under a deck (#375: no pipe chain
    under a bridge). Returns ``(kept, dropped)``."""
    if not plans or not crossings:
        return crossings, 0
    xs = np.array([float(c["x"]) for c in crossings])
    zs = np.array([float(c["z"]) for c in crossings])
    under = np.zeros(len(crossings), dtype=bool)
    for plan in plans:
        s, dist = _project_many(plan.joints, xs, zs)
        s = s + float(plan.joint_s[0])
        under |= (
            (dist <= plan.half_width_m + 2.0)
            & (s >= plan.joint_s[0] - 2.0) & (s <= plan.joint_s[-1] + 2.0)
        )
    kept = [c for c, u in zip(crossings, under) if not u]
    return kept, len(crossings) - len(kept)


def under_a_deck(plans: list[BridgePlan], x: float, z: float, margin_m: float = 0.5) -> bool:
    """Whether (x, z) lies under a seated deck (its footprint + ``margin_m``)."""
    from shapely.geometry import LineString, Point

    x, z = float(x), float(z)
    for plan in plans:
        if plan.height_a is None:
            continue
        # #393: the footprint is built once per deck, not once per pipe and
        # deck (4 883 pipes on Lillehammer). Cached against the joints array,
        # which is only ever replaced, never written in place.
        cached = plan.__dict__.get("_under_foot")
        if cached is not None and cached[0] is plan.joints and cached[1] == margin_m:
            foot, bounds = cached[2], cached[3]
        else:
            # Flat ends: a pipe beyond the deck's end is not under it.
            foot = LineString(plan.joints).buffer(plan.half_width_m + margin_m, cap_style=2)
            bounds = foot.bounds
            plan.__dict__["_under_foot"] = (plan.joints, margin_m, foot, bounds)
        # A point outside the footprint's box is outside the footprint.
        if not (bounds[0] <= x <= bounds[2] and bounds[1] <= z <= bounds[3]):
            continue
        if foot.contains(Point(x, z)):
            return True
    return False


# #729: a change of a road's height smaller than this is not passed on to the
# roads that meet it (the terrain's height step is 3 cm).
_RAMP_ON_MIN_M = 0.02
# Two roads run along beside each other within this angle.
_BESIDE_MAX_ANGLE_DEG = 30.0
# #818: how far along the paths a deck is looked for: a 12 m lift at the
# ramp's grade.
_PATH_REACH_M = 200.0
# #832: what is taken for a roundabout: a closed road at most this long, and
# this near a circle (1.0: 4 pi area / length^2).
_RING_MAX_LENGTH_M = 300.0
_RING_MIN_ROUNDNESS = 0.6
# #832: roads that are never moved for another.
_MOTORWAYS = frozenset({"motorway", "motorway_link"})


# --- step 2: heights -------------------------------------------------------

def _piece_line(piece) -> np.ndarray:
    return np.column_stack([piece.x, piece.z])


def _piece_boxes(pieces: list) -> np.ndarray:
    """``(west, south, east, north)`` of each piece's line, one row per
    piece. A deck asks every road of the map whether it crosses or passes
    it (one LineString built per road and deck); a road whose box is clear
    of the deck cannot, so the boxes sort out all but a few first."""
    boxes = np.empty((len(pieces), 4), dtype=np.float64)
    for index, piece in enumerate(pieces):
        x, z = np.asarray(piece.x, dtype=np.float64), np.asarray(piece.z, dtype=np.float64)
        if x.size and np.isfinite(x).all() and np.isfinite(z).all():
            boxes[index] = (x.min(), z.min(), x.max(), z.max())
        else:
            # Nothing to say about it: never sorted out.
            boxes[index] = (-np.inf, -np.inf, np.inf, np.inf)
    return boxes


def _boxes_near(boxes: np.ndarray, west, south, east, north, reach: float = 0.0) -> np.ndarray:
    """Rows of ``boxes`` within ``reach`` of the box given, in order. A
    hair's width is added, so a line touching the box is never lost."""
    reach = float(reach) + 1e-6
    return np.flatnonzero(
        (boxes[:, 0] <= east + reach) & (boxes[:, 2] >= west - reach)
        & (boxes[:, 1] <= north + reach) & (boxes[:, 3] >= south - reach)
    )


def _end_height(piece, at_start: bool, read_gap: bool = True) -> Optional[float]:
    """The bed's height where ``piece`` ends at the bridge: at its nearest
    station with a height. Near water the bed has none on the bank, and the
    road's level short of it is the one to carry on to the deck (the
    approach is then laid up to it, ``_hold_approach``). ``None`` where it
    has none within ``BRIDGE_ABUTMENT_M``: the ground is read instead.

    #427: never lower than the road's own ground further out
    (:func:`_beyond_the_gap`) carried back to that station. The elevation
    model has the bridge taken out, and its hole can reach past the OSM
    bridge's end: the approach's first metres then run down the side of the
    cutting, and the deck would be seated in it at that end only. Not for
    a footbridge (``read_gap`` False): a path often drops down a steep
    bank to its bridge, which the elevation model cannot tell from a
    hole."""
    valid = np.flatnonzero(piece.valid)
    if valid.size == 0:
        return None
    k = valid[0] if at_start else valid[-1]
    gap = float(piece.s[k]) if at_start else float(piece.s[-1] - piece.s[k])
    if gap > BRIDGE_ABUTMENT_M:
        return None
    height = float(piece.profile[k])
    if not read_gap:
        return height
    far = _beyond_the_gap(piece, at_start, gap)
    # Only a hole: the end well under the road's own line (a step a vehicle
    # notices), and that line no steeper than an approach may climb. A
    # road climbing a hillside away from its bridge is not a hole.
    if far is not None and far > height + BRIDGE_END_STEP_OK_M:
        return far
    return height


def _beyond_the_gap(piece, at_start: bool, at_m: float) -> Optional[float]:
    """The approach's natural ground ``BRIDGE_SEAT_READ_FROM_M`` to
    ``+ BRIDGE_SEAT_READ_LEN_M`` from the bridge, as a straight line, at
    ``at_m`` from it: the road's own level and grade, clear of the hole
    the bridge leaves in the elevation model. ``None`` with fewer than
    three stations with a bed there, or where that line is steeper than
    ``BRIDGE_RAMP_GRADE``."""
    natural = getattr(piece, "natural", None)
    if natural is None:
        return None
    s = np.asarray(piece.s, dtype=np.float64)
    t = s if at_start else float(s[-1]) - s
    pick = (np.asarray(piece.valid, dtype=bool) & (t >= BRIDGE_SEAT_READ_FROM_M)
            & (t <= BRIDGE_SEAT_READ_FROM_M + BRIDGE_SEAT_READ_LEN_M))
    if int(pick.sum()) < 3:
        return None
    grade, level = np.polyfit(t[pick], np.asarray(natural, dtype=np.float64)[pick], 1)
    if abs(grade) > BRIDGE_RAMP_GRADE:
        return None
    return float(level + grade * at_m)


def _deck_run(plan: BridgePlan) -> float:
    return float(np.hypot(*np.diff(plan.joints, axis=0).T).sum())


def deck_slope_deg(plan: BridgePlan) -> float:
    """The steepest span of a seated deck, in degrees (the ``roll`` its
    spans are written with)."""
    ys = plan.joint_heights()
    worst = 0.0
    for k in range(len(plan.joints) - 1):
        horizontal = float(np.hypot(*(plan.joints[k + 1] - plan.joints[k]))) or 1.0
        worst = max(worst, abs(math.degrees(math.atan2(float(ys[k + 1] - ys[k]), horizontal))))
    return worst


def _taken_over(other) -> float:
    """How far from its centre line a road's bed is laid over a lesser
    road's (#447): its level part and the first half of its shoulder, where
    it has the greater part of the height (``road_bed`` blends the
    shoulder back to what lies under it)."""
    from config.roads import ROAD_BED_MARGIN_M, ROAD_BED_SHOULDER_M

    return other.width / 2.0 + ROAD_BED_MARGIN_M + ROAD_BED_SHOULDER_M / 2.0


def _rank(piece) -> tuple:
    """The order ``road_bed`` lays the beds in: a higher one is laid later,
    over the lower."""
    return (piece.level, piece.street, piece.width)


def _ramp_limit(arriving: list, over: float, others: list) -> Optional[float]:
    """The highest an end may sit for every approach arriving there
    (``arriving``, as ``seat_bridges`` reads them) to come down from the
    deck's overhang (``over`` metres past the way's end), on a ramp of
    ``BRIDGE_RAMP_GRADE``, to the first road it meets that is laid over it
    (#447, owner: option 2): a road of its rank or above whose centre line
    comes within ``_JUNCTION_M`` of the approach's. The ramp must reach that
    road's height before its bed takes the ground over
    (:func:`_taken_over`), unless it meets the approach's own profile first. ``others``: ``(piece,
    bounds, line)`` of every road. ``None`` where no such road is met."""
    import shapely

    limit = None
    for _, _, piece, at_start in arriving:
        mine = _rank(piece)
        t = np.asarray(piece.s if at_start else float(piece.s[-1]) - piece.s, dtype=np.float64)
        order = np.argsort(t)
        t = t[order]
        profile = np.asarray(piece.profile, dtype=np.float64)[order]
        x = np.asarray(piece.x, dtype=np.float64)[order]
        z = np.asarray(piece.z, dtype=np.float64)[order]
        near = t <= over + _RAMP_SEARCH_M
        if not near.any():
            continue
        x0, x1 = float(x[near].min()) - _JUNCTION_M, float(x[near].max()) + _JUNCTION_M
        z0, z1 = float(z[near].min()) - _JUNCTION_M, float(z[near].max()) + _JUNCTION_M
        points = shapely.points(x[near], z[near])
        for other, (bx0, bz0, bx1, bz1), line in others:
            if other is piece or _rank(other) < mine:
                continue
            if bx1 < x0 or bx0 > x1 or bz1 < z0 or bz0 > z1:
                continue
            hit = np.flatnonzero(shapely.distance(line, points) <= _JUNCTION_M)
            if hit.size == 0:
                continue
            k = int(hit[0])
            if t[k] <= 1e-6:
                continue            # at the bridge's own node: another approach
            at = float(line.project(shapely.points(x[k], z[k])))
            if float(np.interp(at, other.s, other.valid.astype(np.float64))) < 0.5:
                continue            # no bed there: it holds no height
            h = float(np.interp(at, other.s, other.profile))
            free = float(t[k]) - _taken_over(other)       # where its bed takes over
            h += BRIDGE_RAMP_GRADE * max(free - over, 0.0)
            # The ramp meets the approach's own profile short of that road
            # (a road steeper than the ramp by itself): the room is there,
            # and the junction asks nothing of the deck.
            run = (t >= over) & (t <= free)
            if run.any() and float(np.max(profile[run] + BRIDGE_RAMP_GRADE * (t[run] - over))) >= h:
                continue
            limit = h if limit is None else min(limit, h)
    return limit


def _overhang_limit(plan: BridgePlan, side: str, over: float, arriving: list,
                    others: list) -> Optional[float]:
    """The height of the lowest road whose bed takes over the ground under
    the deck's end at ``side`` (#447): a road with a bed, of the rank of the
    roads ``arriving`` there or above, within :func:`_taken_over` of the
    deck's end joint, past an overhang of ``over`` metres (an approach that
    turns away at the bridge leaves the overhang over the road it meets).
    ``None`` where none does."""
    import shapely

    if over <= 0.0:
        return None
    own = {id(a[2]) for a in arriving}
    mine = max((_rank(a[2]) for a in arriving), default=None)
    end = plan.joints[0] if side == "a" else plan.joints[-1]
    x, z = np.array([float(end[0])]), np.array([float(end[1])])
    points = shapely.points(x, z)
    low = None
    for other, (bx0, bz0, bx1, bz1), line in others:
        if id(other) in own or (mine is not None and _rank(other) < mine):
            continue
        reach = _taken_over(other)
        if (bx1 < float(x.min()) - reach or bx0 > float(x.max()) + reach
                or bz1 < float(z.min()) - reach or bz0 > float(z.max()) + reach):
            continue
        d = shapely.distance(line, points)
        k = int(np.argmin(d))
        if float(d[k]) > reach:
            continue
        at = float(line.project(points[k]))
        if float(np.interp(at, other.s, other.valid.astype(np.float64))) < 0.5:
            continue
        h = float(np.interp(at, other.s, other.profile))
        low = h if low is None else min(low, h)
    return low


def _cap_slope(plan: BridgePlan, held_a: bool = True, held_b: bool = True) -> bool:
    """Bring a deck steeper than ``BRIDGE_MAX_DECK_SLOPE_DEG`` to the cap
    (#427), moving only an end a road meets (``held_a``/``held_b``: an
    approach or a road through it follows the end): the lower end raised;
    where no road meets the lower end (it would float), the higher end
    lowered instead, its approach ramping down to it. Run before the lift
    for clearance, which raises the deck as a whole. With neither end held
    the deck keeps its slope and is counted. A footbridge
    (``BRIDGE_UNCAPPED_CLASSES``) keeps its slope. Returns whether it
    moved."""
    if plan.highway in BRIDGE_UNCAPPED_CLASSES:
        return False
    rise = math.tan(math.radians(BRIDGE_MAX_DECK_SLOPE_DEG)) * _deck_run(plan)
    if plan.height_b - plan.height_a > rise + 1e-9:
        if held_a:
            plan.height_a = plan.height_b - rise
            return True
        if held_b:
            plan.height_b = plan.height_a + rise
            return True
    elif plan.height_a - plan.height_b > rise + 1e-9:
        if held_b:
            plan.height_b = plan.height_a - rise
            return True
        if held_a:
            plan.height_a = plan.height_b + rise
            return True
    return False


def carriageway_pairs(plans: list[BridgePlan]) -> list[list[tuple[BridgePlan, bool]]]:
    """The decks of one crossing, the carriageways of one road side by side
    (#427): a main road (``BRIDGE_PAIR_CLASSES``), parallel within
    ``BRIDGE_TWIN_MAX_ANGLE_DEG``, the same road class, of comparable
    length (``BRIDGE_PAIR_MIN_LENGTH_SHARE``), centre lines at most
    ``BRIDGE_PAIR_MAX_GAP_M`` apart and overlapping along their length. Returns groups of ``(plan, flipped)``,
    ``flipped`` when its A end lies beside the group's first deck's B end
    (one-way carriageways are drawn in opposite directions)."""
    from shapely.geometry import LineString

    seated = [p for p in plans if p.height_a is not None and p.highway in BRIDGE_PAIR_CLASSES]
    parent = list(range(len(seated)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(seated):
        da = a.joints[-1] - a.joints[0]
        la = float(np.hypot(*da)) or 1.0
        for j in range(i + 1, len(seated)):
            b = seated[j]
            if b.highway != a.highway:
                continue
            if min(a.length_m, b.length_m) < BRIDGE_PAIR_MIN_LENGTH_SHARE * max(a.length_m, b.length_m):
                continue
            db = b.joints[-1] - b.joints[0]
            lb = float(np.hypot(*db)) or 1.0
            cos = abs(float(da @ db)) / (la * lb)
            if cos < math.cos(math.radians(BRIDGE_TWIN_MAX_ANGLE_DEG)):
                continue
            if LineString(a.joints).distance(LineString(b.joints)) > BRIDGE_PAIR_MAX_GAP_M:
                continue
            # Side by side: b's middle lies within a's length.
            mid = (b.joints[0] + b.joints[-1]) / 2.0
            along = float((mid - a.joints[0]) @ (da / la))
            if not (0.0 <= along <= la):
                continue
            parent[root(j)] = root(i)
    groups: dict[int, list] = {}
    for i, plan in enumerate(seated):
        groups.setdefault(root(i), []).append(plan)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        first = members[0]
        group = [(first, False)]
        for plan in members[1:]:
            straight = (np.hypot(*(plan.joints[0] - first.joints[0]))
                        + np.hypot(*(plan.joints[-1] - first.joints[-1])))
            crossed = (np.hypot(*(plan.joints[0] - first.joints[-1]))
                       + np.hypot(*(plan.joints[-1] - first.joints[0])))
            group.append((plan, bool(crossed < straight)))
        out.append(group)
    return out


def _level_pair(group: list[tuple[BridgePlan, bool]]) -> None:
    """The decks of one crossing to one height: each end the highest of
    the ends beside it."""
    def ends(plan, flipped):
        return (plan.height_b, plan.height_a) if flipped else (plan.height_a, plan.height_b)

    first = max(ends(p, f)[0] for p, f in group)
    last = max(ends(p, f)[1] for p, f in group)
    for plan, flipped in group:
        if flipped:
            plan.height_a, plan.height_b = last, first
        else:
            plan.height_a, plan.height_b = first, last


def _level_capped(group: list[tuple[BridgePlan, bool]], held: dict) -> None:
    """One crossing to one height, no deck of it steeper than the cap. A
    shorter twin takes the longer one's rise over less run: it is capped
    again (at the ends a road meets, ``held[id(plan)]``), and the pair
    levelled on the capped heights."""
    _level_pair(group)
    if any([_cap_slope(p, *held.get(id(p), (True, True))) for p, _ in group]):
        _level_pair(group)


def pair_step_m(group: list[tuple[BridgePlan, bool]]) -> float:
    """How far apart in height the ends of one crossing's decks lie."""
    firsts, lasts = [], []
    for plan, flipped in group:
        a, b = plan.height_a, plan.height_b
        firsts.append(b if flipped else a)
        lasts.append(a if flipped else b)
    return max(max(firsts) - min(firsts), max(lasts) - min(lasts))


def seat_bridges(plans: list[BridgePlan], pieces: list, elevation, size, rail_kind_bed: str,
                 cell_size_m: Optional[float] = None) -> dict:
    """The decks' heights, and the approaches held on them (step 2).

    ``pieces`` are ``road_bed._Piece`` objects, their junctions already
    joined. Changes the approaches' ``profile`` in place.

    One deck after another, in order: each end's height from the roads
    arriving there (read past the DEM's bridge hole, #427); a deck steeper
    than ``BRIDGE_MAX_DECK_SLOPE_DEG`` has its lower end raised where a road
    meets it (#427); the deck lifted as a whole to clear what passes under
    it; then the approaches held on it, before the next deck reads its ends.
    #447: an end of a road deck whose approach has no room to ramp down to
    the road it meets first (:func:`_ramp_limit`), or whose overhang lies on
    a road (:func:`_overhang_limit`), comes down to that road's height and
    is not held, so the cap lowers the other end to it; not a footbridge, a
    deck one end of which no road meets, an end whose approach an earlier
    deck holds, or a deck lifted to clear what passes under it.
    Then the carriageways of one crossing are set to one height (#427): each
    end raised to the higher of the two, capped again, lifted together, and
    their approaches held again.

    #849: an end over water that no road meets is no lower than the other end
    (:func:`_raise_open_end`). A bridge the elevation model still has is first
    taken out of the roads under the decks (:func:`_take_bridges_out`). A road
    deck is lifted the most at the end whose approach has room to come down
    (:func:`_room_at_end`, :func:`_lift_where_there_is_room`); its clearance
    comes first, so with too little room at both ends the whole deck goes up
    and the approach keeps a step.

    #729: with ``cell_size_m`` (the terrain's) the ramps then go on past
    the approaches (:func:`_carry_ramps_on`)."""
    from services.utils.terrain_surface import sample_surface_local

    stats = {"lifted": 0, "max_lift_m": 0.0, "unseated_ends": 0, "ends_off_the_water": 0, "over_rail": 0, "over_road": 0,
             "slope_capped": 0, "carriageway_pairs": 0, "ends_to_junction": 0, "lifted_at_one_end": 0}
    if not plans:
        return stats
    boxes = _piece_boxes(pieces)
    stats["bridges_out_of_roads"] = _take_bridges_out(
        plans, pieces, boxes, lambda x, z: sample_surface_local(elevation, x, z, size))
    unseated = [np.array(piece.profile, dtype=np.float64) for piece in pieces]
    ends: dict[tuple, list] = {}
    for piece in pieces:
        if piece.rail:
            continue
        coords = piece.feature["geometry"]["coordinates"]
        ends.setdefault(_node_key(coords[0]), []).append((piece, True))
        ends.setdefault(_node_key(coords[-1]), []).append((piece, False))

    def need(plan):
        """How far the deck must rise to clear what passes under it."""
        lift = 0.0
        for u in plan.under:
            if "below_m" not in u:
                continue
            clearance = BRIDGE_RAIL_CLEARANCE_M if u["kind"] == "rail" else BRIDGE_ROAD_CLEARANCE_M
            u["deck_m"] = float(plan.deck_y(u["s"]))
            lift = max(lift, u["below_m"] + clearance + BRIDGE_DECK_DEPTH_M - u["deck_m"])
        return lift

    def hold(plan, heights):
        """The approaches: on the deck's line under its overhang, eased back
        to their own height beyond it; a road through an end climbs to it."""
        for (_, arriving, _, through), side in ((heights[0], "a"), (heights[1], "b")):
            over = -float(plan.joint_s[0]) if side == "a" else float(plan.joint_s[-1]) - plan.length_m
            for _, _, piece, at_start in arriving:
                _hold_approach(plan, piece, at_start, side, max(over, 0.0))
                taken[id(piece)] = plan
            if through is None:
                continue
            piece, station = through
            edge = float(plan.deck_y(plan.joint_s[0] if side == "a" else plan.joint_s[-1]))
            if edge > float(np.interp(station, piece.s, piece.profile)) + 1e-6:
                # The road through the end climbs to the deck (lifted, or
                # raised to its pair or its slope cap) both ways, on the
                # same ramp.
                profile = np.array(piece.profile, dtype=np.float64)
                for way in (piece.s >= station, piece.s < station):
                    if way.any():
                        t = np.abs(piece.s[way] - station)
                        profile[way] = _ramped(profile[way], edge, t)
                piece.profile = profile
        # #641: the approaches of a twin merged onto this deck.
        read_gap = plan.highway not in BRIDGE_UNCAPPED_CLASSES
        for node, at_s, side in plan.merged_ends:
            over = (at_s - float(plan.joint_s[0])) if side == "a" else (float(plan.joint_s[-1]) - at_s)
            for piece, at_start in ends.get(node, []):
                if taken.get(id(piece), plan) is not plan:
                    continue
                if _end_height(piece, at_start, read_gap) is None:
                    continue
                _hold_approach(plan, piece, at_start, side, max(over, 0.0), at_s=at_s)
                taken[id(piece)] = plan

    import shapely
    from shapely.geometry import LineString

    others = []
    for piece in pieces:
        if piece.rail or len(piece.s) < 2:
            continue
        line = LineString(_piece_line(piece))
        shapely.prepare(line)
        others.append((piece, line.bounds, line))

    # One deck after another: an approach between two bridges is held by
    # the first before the second reads its end from it.
    held = {}
    taken = {}      # the approaches held so far, and on which deck
    joints = _deck_joints(plans, ends)
    road_nodes = _road_nodes(pieces)
    # --- the ends, and what passes under ---------------------------------
    seats = {}
    for plan in plans:
        # The bed is laid again round the buildings it would harm, on the
        # same plans: every height is set afresh.
        plan.lift_m = 0.0
        heights = []
        read_gap = plan.highway not in BRIDGE_UNCAPPED_CLASSES
        for node, at_s in ((plan.node_a, 0.0), (plan.node_b, plan.length_m)):
            arriving = [
                (piece.level, _end_height(piece, at_start, read_gap), piece, at_start)
                for piece, at_start in ends.get(node, [])
            ]
            arriving = [a for a in arriving if a[1] is not None]
            end = plan.line[0] if at_s == 0.0 else plan.line[-1]
            if arriving:
                top = max(a[0] for a in arriving)
                heights.append((float(np.mean([a[1] for a in arriving if a[0] == top])), arriving, True, None))
                continue
            # The network snaps a side road's end onto the middle of the road
            # it meets: a road passing through the end seats the deck there,
            # and keeps its own profile (it is not an approach).
            through = None if node in joints else _passing_height(pieces, end, boxes)
            if node in joints:
                heights.append((joints[node], [], True, None))
            elif through is not None:
                heights.append((through[0], [], "through", through[1:]))
            else:
                # A road that arrives with no bed at the node (at the water,
                # by a building) meets the deck on the ground as it is.
                h = float(sample_surface_local(elevation, [end[0]], [end[1]], size)[0])
                heights.append((h, [], bool(ends.get(node)), None))
        if read_gap:
            stats["ends_off_the_water"] += _raise_open_end(plan, heights)
        held_a, held_b = bool(heights[0][1]), bool(heights[1][1])
        if held_a != held_b:
            # Only an approach is held on the deck's overhang. With none at
            # one end (a road running on through it, or no road at all) the
            # deck stops at that end, and the length the spans have over the
            # way overhangs the other, onto its approach.
            total = sum(_DECKS[k].length_m for k in plan.spans)
            over = total - plan.length_m if held_a else 0.0
            # #625: the spans in the order that keeps the pillars out of the
            # water with the overhang where it has to be.
            keys = plan.spans
            plan.spans, plan.joints, plan.joint_s, plan.max_joint_deg, _ = _lay_spans(
                plan.line, plan.length_m, plan.wide, plan.wet, keys=keys, over=over)
            # #643: in step with the deck beside it where a dry layout allows.
            stepped = _in_step_relay(plan, plans, keys, over)
            if stepped is not None:
                plan.spans, plan.joints, plan.joint_s, plan.max_joint_deg = (
                    list(stepped.keys), stepped.joints, stepped.joint_s, stepped.turn)
            plan.joints = plan.joints + plan.offset
        plan.height_a, plan.height_b = heights[0][0], heights[1][0]
        plan.seated_a, plan.seated_b = bool(heights[0][2]), bool(heights[1][2])
        stats["unseated_ends"] += int(not plan.seated_a) + int(not plan.seated_b)
        seats[id(plan)] = heights

        own = {id(a[2]) for a in heights[0][1]} | {id(a[2]) for a in heights[1][1]}
        plan.under = []
        run_len = _deck_run(plan)
        # Only a road whose box meets the deck's can cross it.
        run = np.asarray(plan.joints, dtype=np.float64)
        for index in _boxes_near(boxes, run[:, 0].min(), run[:, 1].min(),
                                 run[:, 0].max(), run[:, 1].max()):
            piece = pieces[index]
            if id(piece) in own:
                continue
            props = piece.feature.get("properties") or {}
            if piece.rail and props.get("rail_kind") == rail_kind_bed:
                continue
            hit = _crossing(plan.joints, _piece_line(piece))
            if hit is None:
                continue
            s_run, s_piece = hit
            if not (0.0 < s_run < run_len):
                continue
            if _arrives_there(plan, piece, s_piece):
                continue
            s = s_run + float(plan.joint_s[0])
            if not (_JUNCTION_M <= s <= plan.length_m - _JUNCTION_M):
                # At the way's end: a junction on the deck's level, not a
                # road under it.
                continue
            valid = piece.valid.astype(np.float64)
            if float(np.interp(s_piece, piece.s, valid)) < 0.5:
                # No bed there (a road at the water's edge): it lifts
                # nothing, but no pillar stands on it.
                plan.under.append({"s": s, "half_m": piece.width / 2.0,
                                   "kind": "rail" if piece.rail else "road", "lifts": False})
                continue
            plan.under.append({
                "s": s, "half_m": piece.width / 2.0, "kind": "rail" if piece.rail else "road",
                "below_m": float(np.interp(s_piece, piece.s, piece.profile)),
                "piece": piece,
            })
            stats["over_rail" if piece.rail else "over_road"] += 1

        # --- no deck steeper than the cap, raised at an end a road meets
        held_a = bool(heights[0][1]) or heights[0][3] is not None
        held_b = bool(heights[1][1]) or heights[1][3] is not None
        plan.end_roads = (held_a, held_b)
        seat = (plan.height_a, plan.height_b, held_a, held_b)
        lowered = 0
        if plan.highway not in BRIDGE_UNCAPPED_CLASSES and held_a and held_b:
            # #447 (owner, option 2): an end whose approach has no room to
            # ramp down to the first road it meets, or whose overhang lies
            # on a road, comes down to where it can, and is not held: the
            # cap lowers the other end to it rather than raise this one
            # again. A footbridge keeps its seat, and so does a deck one
            # end of which no road meets: let down, it has nothing to come
            # down to at that end, and its approach is all that holds it.
            for k, side in ((0, "a"), (1, "b")):
                over = max(-float(plan.joint_s[0]) if side == "a"
                           else float(plan.joint_s[-1]) - plan.length_m, 0.0)
                own_ids = {id(a[2]) for a in heights[k][1]}
                if any(taken.get(i, plan) is not plan for i in own_ids):
                    # An approach another deck already holds (a short road
                    # between two bridges): letting this one down would
                    # pull it out from under the other's end.
                    continue
                limits = [v for v in (_ramp_limit(heights[k][1], over, others),
                                      _overhang_limit(plan, side, over, heights[k][1], others))
                          if v is not None]
                attr = "height_a" if side == "a" else "height_b"
                if limits and getattr(plan, attr) > min(limits) + 1e-6:
                    setattr(plan, attr, min(limits))
                    lowered += 1
                    if side == "a":
                        held_a = False
                    else:
                        held_b = False
        room = [(-math.inf, math.inf)] * 2
        if plan.highway not in BRIDGE_UNCAPPED_CLASSES:
            overs = (max(-float(plan.joint_s[0]), 0.0), max(float(plan.joint_s[-1]) - plan.length_m, 0.0))
            under = {id(u["piece"]) for u in plan.under if "piece" in u}
            room = [_room_at_end(heights[k][1], overs[k], pieces, road_nodes, under) for k in (0, 1)]
            # #849: an end too low for its short approach comes up to it.
            plan.height_a = max(plan.height_a, room[0][0])
            plan.height_b = max(plan.height_b, room[1][0])
        capped = _cap_slope(plan, held_a, held_b)
        # --- lifted as a whole to clear what passes under
        lift = need(plan)
        if lowered and lift > 0.0:
            # Lifted to clear a road under it, the deck is not let down at
            # an end: it would only be lifted further at the other.
            plan.height_a, plan.height_b, held_a, held_b = seat
            lowered = 0
            capped = _cap_slope(plan, held_a, held_b)
            lift = need(plan)
        held[id(plan)] = (held_a, held_b)
        stats["slope_capped"] += int(capped)
        stats["ends_to_junction"] += lowered
        plan.lift_m = max(lift, 0.0)      # set afresh: the bed is laid more than once
        if lift > 0.0:
            up_a, up_b = _lift_where_there_is_room(plan, lift, room[0][1], room[1][1])
            plan.height_a += up_a
            plan.height_b += up_b
            stats["lifted_at_one_end"] += int(abs(up_a - up_b) > 1e-6)
            rest = need(plan)
            if rest > 1e-9:
                plan.height_a += rest
                plan.height_b += rest
            plan.lift_m = max(up_a, up_b) + max(rest, 0.0)
        hold(plan, heights)

    # --- one crossing, one height: the carriageways' decks raised to the
    # higher of each end, lifted together, their approaches held again.
    groups = carriageway_pairs(plans)
    stats["carriageway_pairs"] = len(groups)
    for group in groups:
        before = [(p.height_a, p.height_b) for p, _ in group]
        _level_capped(group, held)
        extra = max(need(p) for p, _ in group)
        for plan, _ in group:
            if extra > 0.0:
                plan.lift_m += extra
                plan.height_a += extra
                plan.height_b += extra
        for (plan, _), (ha, hb) in zip(group, before):
            if abs(plan.height_a - ha) > 1e-9 or abs(plan.height_b - hb) > 1e-9:
                hold(plan, seats[id(plan)])

    # --- the decks that meet on a bridge (#832), at the highest of them.
    stats["deck_joints"] = len(joints)
    for plan in _level_joints(plans, joints, groups):
        hold(plan, seats[id(plan)])

    for plan in plans:
        if plan.height_a is None:
            continue
        need(plan)          # the decks' heights over what passes under, as built
        if plan.lift_m > 0.0:
            stats["lifted"] += 1
            stats["max_lift_m"] = max(stats["max_lift_m"], plan.lift_m)
        heights = seats[id(plan)]
        plan._seated_from = [(heights[0][1], plan.height_a), (heights[1][1], plan.height_b)]

    # A later deck's approach may be an earlier deck's too (a short piece
    # between two bridges): re-read every end against the profile it was
    # read from, and count how far they drifted.
    drift = 0.0
    for plan in plans:
        read_gap = plan.highway not in BRIDGE_UNCAPPED_CLASSES
        for arriving, seat in getattr(plan, "_seated_from", []):
            for _, _, piece, at_start in arriving:
                h = _end_height(piece, at_start, read_gap)
                if h is not None:
                    drift = max(drift, abs(h - seat))
        plan.__dict__.pop("_seated_from", None)
    stats["max_end_drift_m"] = drift
    stats["decks_layered"] = _layer_meeting_decks(plans, need)
    # #832: a deck of a joint set under another there keeps its clearance:
    # the decks that meet are all raised by what it lacks.
    met = _joint_decks(plans)
    for node in joints:
        here = [plan for plan, _ in met[node]]
        extra = max(need(plan) for plan in here)
        if extra > 1e-6:
            for plan in here:
                plan.height_a += extra
                plan.height_b += extra
                hold(plan, seats[id(plan)])
                need(plan)

    # #729: the roads that go on from an approach, and beside one.
    if cell_size_m:
        stats["ramps_carried_on"] = _carry_ramps_on(plans, pieces, unseated, cell_size_m)

    # What passes under, as it was laid: its line and its height along it,
    # for the cut under the deck (cut_under_decks). The piece itself is
    # not kept on the plan.
    for plan in plans:
        for u in plan.under:
            piece = u.pop("piece", None)
            if piece is not None:
                u["line"] = _piece_line(piece).copy()
                u["line_s"] = np.asarray(piece.s, dtype=np.float64).copy()
                u["profile"] = np.asarray(piece.profile, dtype=np.float64).copy()
    stats.update(_slope_and_pair_stats(plans))
    return stats


def _joint_decks(plans: list[BridgePlan]) -> dict[tuple, list[tuple[BridgePlan, str]]]:
    """``node -> [(plan, "a" or "b")]`` of the road decks with an end there.
    Not the footbridges', which keep their own height where they meet a
    road's."""
    met: dict[tuple, list[tuple[BridgePlan, str]]] = {}
    for plan in plans:
        for node, side in ((plan.node_a, "a"), (plan.node_b, "b")):
            met.setdefault(node, []).append((plan, side))
    met = {node: [(p, side) for p, side in here if p.highway not in BRIDGE_UNCAPPED_CLASSES]
           for node, here in met.items()}
    return {node: here for node, here in met.items() if len(here) > 1}


def _deck_joints(plans: list[BridgePlan], ends: dict) -> dict[tuple, float]:
    """#832: the height of every point where road decks meet and no road does.

    OSM splits one bridge in two ways. Each deck then read its end there from
    the ground under the bridge: the E16 at Voss sagged 9 m to the river in
    the middle, and the roads at its ends were cut down to it. The point lies
    on the line between the bridge's outer ends instead, the nearer ones
    (over the decks) counting for more. ``ends``: the roads by their end
    points, as ``seat_bridges`` has them. A bridge with no road at any end
    is left out."""
    joints = {node: here for node, here in _joint_decks(plans).items() if not ends.get(node)}

    def outer(plan, node):
        read_gap = plan.highway not in BRIDGE_UNCAPPED_CLASSES
        here = [(piece.level, _end_height(piece, at_start, read_gap)) for piece, at_start in ends.get(node, [])]
        here = [(level, h) for level, h in here if h is not None]
        top = max((level for level, _ in here), default=None)
        return float(np.mean([h for level, h in here if level == top])) if here else None

    known: dict[tuple, float] = {}
    spans = {}
    for node, here in joints.items():
        spans[node] = []
        for plan, side in here:
            far = plan.node_b if side == "a" else plan.node_a
            spans[node].append((far, 1.0 / max(plan.length_m, 1.0)))
            if far not in joints and (h := outer(plan, far)) is not None:
                known[far] = h
    found: dict[tuple, float] = {}
    # Each the mean of its neighbours, again and again: a few joints at most.
    for _ in range(200):
        for node, near in spans.items():
            seen = [(found.get(far, known.get(far)), w) for far, w in near]
            seen = [(h, w) for h, w in seen if h is not None]
            if seen:
                found[node] = sum(h * w for h, w in seen) / sum(w for _, w in seen)
    return found


def _level_joints(plans: list[BridgePlan], joints: dict, groups: list) -> list[BridgePlan]:
    """The decks that meet at one of ``joints`` set to the highest of them
    there (one may have been lifted to clear a road), none steeper than the
    cap, and the carriageways beside each other (``groups``) kept level.
    Decks are only raised. Returns those that were."""
    was = {id(p): (p.height_a, p.height_b) for p in plans}
    meet = {node: here for node, here in _joint_decks(plans).items() if node in joints}
    raised = {id(p) for here in meet.values() for p, _ in here}
    for _ in range(20):
        moved = False
        for here in meet.values():
            top = max(getattr(p, f"height_{side}") for p, side in here)
            for plan, side in here:
                if top - getattr(plan, f"height_{side}") > 1e-6:
                    setattr(plan, f"height_{side}", top)
                    moved = True
                # Both ends may be raised here: the next joint follows it.
                moved |= _cap_slope(plan)
        for group in groups:
            if raised & {id(p) for p, _ in group}:
                level = [(p.height_a, p.height_b) for p, _ in group]
                _level_capped(group, {})
                moved |= any(abs(p.height_a - a) > 1e-6 or abs(p.height_b - b) > 1e-6
                             for (p, _), (a, b) in zip(group, level))
        if not moved:
            break
    return [p for p in plans if p.height_a is not None
            and max(abs(p.height_a - was[id(p)][0]), abs(p.height_b - was[id(p)][1])) > 1e-9]


def _arrives_there(plan: BridgePlan, piece, at: float) -> bool:
    """#849: whether a road that meets the deck at its station ``at`` ends
    there, at the end of another way that rides on the same deck. It comes
    onto the deck and is nothing to be cleared: Ulsmågvegen in Bergen was
    lifted 5.6 m over its own other lane."""
    coords = piece.feature["geometry"]["coordinates"]
    return any(abs(at - end) <= plan.half_width_m and _node_key(coord) in plan.shared_nodes
               for coord, end in ((coords[0], 0.0), (coords[-1], float(piece.s[-1]))))


def _take_bridges_out(plans: list[BridgePlan], pieces: list, boxes: np.ndarray, ground) -> int:
    """#849: the bridge taken out of the height of the roads under it.

    The elevation model still has some bridges in it, or a part of one. The
    road below then went up over the bridge: 4.4 m in 10 m on a main road at
    Storeklubben in Bergen, and the deck was lifted to clear that. Under the
    deck, and beside it as long as the road comes down steeper than
    ``BRIDGE_RAMP_GRADE``, the road is laid straight between the ground on
    either side. Only where it stands more than ``_BUMP_MIN_M`` over that
    line, rises ``BRIDGE_ROAD_MAX_GRADE`` steeper than it, and meets no other
    road or bridge there; and where it is no crest of the ground's own
    (:func:`_own_crest`, ``ground``: heights at local x, z). A road is only
    lowered. Returns the number of places."""
    near: dict[int, np.ndarray] = {}
    level: dict[int, float] = {}        # the lowest end of the bridges over it
    for plan in plans:
        run = np.asarray(plan.joints, dtype=np.float64)
        reach = plan.half_width_m + _BUMP_BESIDE_M
        for index in _boxes_near(boxes, run[:, 0].min(), run[:, 1].min(), run[:, 0].max(), run[:, 1].max()):
            piece = pieces[index]
            if piece.rail or len(piece.s) < 3 or _crossing(run, _piece_line(piece)) is None:
                continue
            near[index] = near.get(index, False) | _near_line(piece, run, reach)
            ends = np.asarray(ground(plan.line[[0, -1], 0], plan.line[[0, -1], 1]), dtype=np.float64)
            level[index] = min(level.get(index, math.inf), float(ends.min()))
    nodes = _road_nodes(pieces) if near else {}
    bridge_ends = {node for plan in plans for node in (plan.node_a, plan.node_b)}
    found = 0
    for index in sorted(near):
        piece = pieces[index]
        s, y = np.asarray(piece.s, dtype=np.float64), np.array(piece.profile, dtype=np.float64)
        under = np.flatnonzero(near[index])
        if not under.size:
            continue
        # Decks side by side are one bridge.
        parts = np.split(under, np.flatnonzero(np.diff(s[under]) > _BUMP_BESIDE_M * 2.0) + 1)
        met = [at for coord, at in zip(piece.feature["geometry"]["coordinates"], piece.vertex_s)
               if _node_key(coord) in bridge_ends or any(i != index for i, _ in nodes[_node_key(coord)])]
        for part in parts:
            first, last = int(part[0]), int(part[-1])
            lo, hi = first, last
            while lo > 0 and s[first] - s[lo] < _BUMP_REACH_M and y[lo] - y[lo - 1] > BRIDGE_RAMP_GRADE * (s[lo] - s[lo - 1]):
                lo -= 1
            while (hi < len(s) - 1 and s[hi] - s[last] < _BUMP_REACH_M
                   and y[hi] - y[hi + 1] > BRIDGE_RAMP_GRADE * (s[hi + 1] - s[hi])):
                hi += 1
            if lo == 0 or hi == len(s) - 1 or not piece.valid[lo:hi + 1].all():
                continue            # no ground beyond the bridge to go by
            if any(s[lo] < at < s[hi] for at in met):
                continue
            line = np.interp(s[lo:hi + 1], [s[lo], s[hi]], [y[lo], y[hi]])
            over = y[lo:hi + 1] - line
            rise = np.abs(np.diff(over)) / np.maximum(np.diff(s[lo:hi + 1]), 1e-6)
            if over.max() <= _BUMP_MIN_M or rise.max() <= BRIDGE_ROAD_MAX_GRADE:
                continue
            if _own_crest(piece, lo, hi, lo + int(over.argmax()), level[index], ground):
                continue
            y[lo:hi + 1] = np.minimum(y[lo:hi + 1], line)
            found += 1
            logger.debug("Bridges: way %s lowered by up to %.1f m under a bridge the elevation model still has (#849)",
                         (piece.feature.get("properties") or {}).get("osm_id"), float(over.max()))
        piece.profile = y
    return found


def _own_crest(piece, lo: int, hi: int, top: int, bridge_y: float, ground) -> bool:
    """Whether the rise of a road between its points ``lo`` and ``hi`` is the
    ground's own: its ``top`` has headroom under the bridge (``bridge_y``),
    and the ground on both sides of the road rises there too, half as much at
    least. A bridge's remains end at its abutment on one side or the other,
    or reach its level."""
    if bridge_y - float(piece.profile[top]) < _BUMP_HEADROOM_M:
        return False
    a, b = max(top - 1, 0), min(top + 1, len(piece.s) - 1)
    along = np.array([piece.x[b] - piece.x[a], piece.z[b] - piece.z[a]], dtype=np.float64)
    aside = np.array([-along[1], along[0]]) / max(float(np.hypot(*along)), 1e-9) * _BUMP_ASIDE_M
    at, s = [lo, top, hi], piece.s
    share = (s[top] - s[lo]) / (s[hi] - s[lo])

    def rise(first, crest, last) -> float:
        return float(crest - (first + (last - first) * share))

    least = rise(*np.asarray(piece.profile, dtype=np.float64)[at]) / 2.0
    for sign in (1.0, -1.0):
        heights = ground(np.asarray(piece.x)[at] + sign * aside[0], np.asarray(piece.z)[at] + sign * aside[1])
        if rise(*np.asarray(heights, dtype=np.float64)) < least:
            return False
    return True


def _room_at_end(arriving: list, over: float, pieces: list, nodes: dict,
                 under: set) -> tuple[float, float]:
    """#849: the lowest and the highest a deck's end may lie for the roads
    ``arriving`` there to reach what stays where it is, at
    ``BRIDGE_ROAD_MAX_GRADE`` over the length they have past the deck's
    overhang (``over``): a more important road, or one that passes under this
    deck (``under``, their ids). The way there may go on over roads of the
    approach's own rank or less, which go up with it (:func:`_ramps_carried`).
    The lowest only by the roads the approach itself meets."""
    low, high = -math.inf, math.inf
    for _, _, piece, at_start in arriving:
        if not _is_vehicle_road(piece):
            continue
        begin = 0.0 if at_start else float(piece.s[-1])
        heap: list[tuple[float, int, float]] = [(0.0, id(piece), begin)]
        roads, seen = {id(piece): piece}, set()
        while heap:
            t, key, at = heapq.heappop(heap)
            if (key, at) in seen:
                continue
            seen.add((key, at))
            road = roads[key]
            for coord, station in zip(road.feature["geometry"]["coordinates"], road.vertex_s):
                far = t + abs(float(station) - at)
                if far <= 1e-6 or far > over + _RAMP_SEARCH_M:
                    continue
                for index, other_at in nodes.get(_node_key(coord), ()):
                    other = pieces[index]
                    if other is road or not _is_vehicle_road(other) or float(
                            np.interp(other_at, other.s, other.valid.astype(np.float64))) < 0.5:
                        continue
                    if other.level <= piece.level and id(other) not in under:
                        roads[id(other)] = other
                        heapq.heappush(heap, (far, id(other), float(other_at)))
                        continue
                    climb = BRIDGE_ROAD_MAX_GRADE * max(far - over, 0.0)
                    height = _height_at(other, other_at)
                    high = min(high, height + climb)
                    if road is piece:
                        low = max(low, height - climb)
    return (low, high) if low <= high else (-math.inf, high)


def _lift_where_there_is_room(plan: BridgePlan, lift: float, high_a: float, high_b: float) -> tuple[float, float]:
    """#849: how far each end of a deck goes up to clear what passes under
    it. By ``lift``, both, where the approaches have the room (``high_a``,
    ``high_b``, :func:`_room_at_end`). An end with less stays at what its
    approach can come down from, and the other goes up the further, as long
    as the deck is no steeper than ``BRIDGE_MAX_DECK_SLOPE_DEG``. What is
    then left to clear (:func:`seat_bridges`) lifts the whole deck."""
    room = [max(high_a - plan.height_a, 0.0), max(high_b - plan.height_b, 0.0)]
    short = [r < lift - 1e-6 for r in room]
    if short[0] == short[1] or plan.highway in BRIDGE_UNCAPPED_CLASSES:
        return lift, lift
    k = 0 if short[0] else 1            # the end with less room
    s0, s1 = float(plan.joint_s[0]), float(plan.joint_s[-1])
    want = 0.0
    for u in plan.under:
        if "below_m" not in u:
            continue
        clearance = BRIDGE_RAIL_CLEARANCE_M if u["kind"] == "rail" else BRIDGE_ROAD_CLEARANCE_M
        lack = u["below_m"] + clearance + BRIDGE_DECK_DEPTH_M - float(plan.deck_y(u["s"]))
        f = (u["s"] - s0) / (s1 - s0)
        f = f if k == 0 else 1.0 - f    # the share the other end has there
        want = max(want, (lack - (1.0 - f) * room[k]) / max(f, 1e-6))
    ends = [plan.height_a, plan.height_b]
    rise = math.tan(math.radians(BRIDGE_MAX_DECK_SLOPE_DEG)) * _deck_run(plan)
    top = ends[k] + room[k]
    steepest = max(top + rise - ends[1 - k], 0.0)
    lowest = max(top - rise - ends[1 - k], 0.0)
    up = [0.0, 0.0]
    up[k] = room[k]
    up[1 - k] = max(min(want, steepest, room[1 - k]), lowest)
    return up[0], up[1]


def _raise_open_end(plan: BridgePlan, heights: list) -> int:
    """#849: the end of a road deck that no road meets, over water, is laid no
    lower than its other end; ``heights`` is changed in place. Returns how
    many ends were moved.

    OSM often ends a bridge over the river, and the few metres of road beyond
    it are too short to be a road here. The deck then read the river for its
    height there: Elvavegen in Bergen went down 13 m into the gorge and took
    its road along. An end on dry ground stands on real ground (a quay, a
    tunnel's mouth), and is left on it."""
    open_a, open_b = not heights[0][2], not heights[1][2]
    if open_a == open_b:
        return 0
    k = 0 if open_a else 1
    at, other = (0.0 if open_a else plan.length_m), heights[1 - k][0]
    if heights[k][0] >= other or not any(s0 <= at <= s1 for s0, s1 in plan.wet):
        return 0
    logger.debug("Bridges: end %s of way %s (%s, %.0f m) raised %.1f -> %.1f m off the water (#849)",
                 "ab"[k], plan.osm_ids[0], plan.highway, plan.length_m, heights[k][0], other)
    heights[k] = (other,) + tuple(heights[k][1:])
    return 1


def _slope_and_pair_stats(plans: list[BridgePlan]) -> dict:
    """The decks' slopes and the crossings' levels as finally seated
    (#427): what flags a bad deck in the metadata and the job log."""
    seated = [p for p in plans if p.height_a is not None]
    slopes = [(deck_slope_deg(p), p.highway in BRIDGE_UNCAPPED_CLASSES) for p in seated]
    groups = carriageway_pairs(plans)
    steps = [pair_step_m(g) for g in groups]
    over = BRIDGE_MAX_DECK_SLOPE_DEG + 0.05
    return {
        "max_deck_slope_deg": max((s for s, foot in slopes if not foot), default=0.0),
        "decks_too_steep": sum(s > over for s, foot in slopes if not foot),
        "path_decks_over_cap": sum(s > over for s, foot in slopes if foot),
        "max_pair_step_m": max(steps, default=0.0),
        "pairs_unlevel": sum(s > BRIDGE_PAIR_LEVEL_OK_M for s in steps),
    }


def _deck_cells(plans: list[BridgePlan], shape, size, reach_m: float, widen_cells: float = 1.5):
    """Per span of every seated deck, the raster window round it: yields
    ``(plan, window, s, d, past)``, with ``window`` the ``(rows, cols)``
    slices; per cell in it ``s``, the way's length coordinate of its
    nearest point on the span; ``d``, its distance from the span's
    footprint (``<= 0`` inside), the deck 1.5 cells wider than it is, the
    diagonal of the cells a point on its edge is read from; and ``past``,
    how far it lies on beyond the deck's own end, along the road, less
    the 1.5 cells. ``widen_cells``: that widening, for a caller that wants
    another (#631)."""
    import shapely
    from shapely.geometry import LineString

    rows, cols = shape
    width_m, depth_m = size
    cell = width_m / (cols - 1)
    for plan in plans:
        if plan.height_a is None:
            continue
        # Span by span: at a joint each span's corner is on its own
        # surface, not on the one the whole chain's nearest point gives.
        last = len(plan.joints) - 2
        for k in range(last + 1):
            a, b = plan.joints[k], plan.joints[k + 1]
            length = max(float(np.hypot(*(b - a))), 1e-9)
            u = (b - a) / length
            # One cell on past an inner joint covers the wedge on its
            # outer side; never past the deck's own ends.
            pre = cell if k > 0 else 0.0
            post = cell if k < last else 0.0
            span = LineString([a - u * pre, b + u * post])
            foot = span.buffer(plan.half_width_m + widen_cells * cell, cap_style=2)
            x0, z0, x1, z1 = foot.buffer(reach_m).bounds if reach_m > 0 else foot.bounds
            c0 = max(int(math.floor(x0 / width_m * (cols - 1))), 0)
            c1 = min(int(math.ceil(x1 / width_m * (cols - 1))), cols - 1)
            r0 = max(int(math.floor((rows - 1) - z1 / depth_m * (rows - 1))), 0)
            r1 = min(int(math.ceil((rows - 1) - z0 / depth_m * (rows - 1))), rows - 1)
            if c1 < c0 or r1 < r0:
                continue
            rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
            x = cc * (width_m / (cols - 1))
            z = ((rows - 1) - rr) * (depth_m / (rows - 1))
            points = shapely.points(x.ravel(), z.ravel())
            s = (shapely.line_locate_point(span, points) - pre + float(plan.joint_s[k])).reshape(x.shape)
            d = shapely.distance(foot, points).reshape(x.shape)
            along = (x - a[0]) * u[0] + (z - a[1]) * u[1]
            past = np.zeros(x.shape)
            if k == 0:
                past = np.maximum(past, -along)
            if k == last:
                past = np.maximum(past, along - length)
            # From 1.5 cells on: the ground the deck's end is read from is
            # cut as beside it.
            past = np.maximum(past - widen_cells * cell, 0.0)
            yield plan, (slice(r0, r1 + 1), slice(c0, c1 + 1)), s, d, past


def deck_footprints(plans: list[BridgePlan], shape, size) -> np.ndarray:
    """The cells under the seated decks (1.5 cells wider than them), as
    :func:`cut_under_decks` keeps them: the building plots levelled after
    the bed leave them as they are (#375)."""
    mask = np.zeros(shape, dtype=bool)
    for _plan, window, _s, d, _past in _deck_cells(plans, shape, size, 0.0):
        mask[window] |= d <= 0.0
    return mask


def bare_ground_under_decks(plans: list[BridgePlan], ground, size) -> np.ndarray:
    """#631: the cells of ``ground`` (the built terrain, on the decks' own
    datum) that lie under a seated deck, out to
    ``BRIDGE_BARE_GROUND_EDGE_CELLS`` beyond its edge, and no more than
    ``BRIDGE_BARE_GROUND_WITHIN_M`` under its drive surface (or above it).
    The surface masks paint them as bare gravel: the deck hides nothing
    that grows under it, and at an end on land its drive surface is 0.1 m
    over the ground (:func:`cut_under_decks`), so grass rooted there stood
    up through the asphalt. Ground further down keeps its surface."""
    ground = np.asarray(ground)
    mask = np.zeros(ground.shape, dtype=bool)
    for plan, window, s, d, _past in _deck_cells(plans, ground.shape, size, 0.0,
                                                 widen_cells=BRIDGE_BARE_GROUND_EDGE_CELLS):
        gap = plan.deck_y(s) - ground[window]
        mask[window] |= (d <= 0.0) & (gap <= BRIDGE_BARE_GROUND_WITHIN_M)
    return mask


def decked_way_ids(plans: list[BridgePlan]) -> frozenset:
    """#631: the OSM ids of the bridge ways that lie on a seated deck, their
    own or one they share. Any other bridge way is built on the ground."""
    ids = set()
    for plan in plans or ():
        if plan.height_a is None:
            continue
        ids.update(plan.osm_ids)
        ids.update(plan.shared_ids)
    return frozenset(ids)


def mark_ends_on_water(plans: list[BridgePlan], protect_mask, size) -> None:
    """Set each seated deck's ``end_water`` (#447): whether a water cell
    (``protect_mask``, where no bed is laid) is among the cells round its
    end, those its height on the ground is read from and the ring round
    them."""
    if protect_mask is None:
        return
    mask = np.asarray(protect_mask, dtype=bool)
    if not mask.any():
        return
    rows, cols = mask.shape
    width_m, depth_m = size
    for plan in plans:
        if plan.height_a is None:
            continue
        wet = []
        for end in (plan.joints[0], plan.joints[-1]):
            c = float(end[0]) / width_m * (cols - 1)
            r = (rows - 1) - float(end[1]) / depth_m * (rows - 1)
            r0, c0 = int(math.floor(r)) - 1, int(math.floor(c)) - 1
            window = mask[max(r0, 0):max(r0 + 4, 0), max(c0, 0):max(c0 + 4, 0)]
            wet.append(bool(window.any()))
        plan.end_water = tuple(wet)


def cut_under_decks(ground: np.ndarray, plans: list[BridgePlan], beds: np.ndarray, size,
                    natural: Optional[np.ndarray] = None,
                    geometry: Optional[dict] = None) -> dict:
    """Lower ``ground`` (in place) so none stands up through a deck (owner,
    2026-12-11): under each seated deck (:func:`deck_footprints`) at most
    ``BRIDGE_GROUND_UNDER_DECK_M`` under its drive surface; round it, a
    side slope of 1 in ``BRIDGE_CUT_SIDE_SLOPE`` up from there, out to
    ``BRIDGE_CUT_REACH_M``, except on a road's or railway's bed and a
    building's plot (``beds``), which keep their height. Past a deck's end
    the slope rises ``BRIDGE_CUT_END_RISE`` m more per metre along the
    road: an approach higher than the deck's end (an end off the ground)
    is not left on a ridge between cut ground, and outside the decks the
    cut stays above a 1 in ``BRIDGE_CUT_SIDE_SLOPE`` embankment down from
    every kept bed and plot. Only lowers. The approaches
    meet the deck at its drive surface, so at a seated end the ground under
    it is never more than ``BRIDGE_GROUND_UNDER_DECK_M`` below the road it
    runs on to.

    ``geometry``: a dict of the caller's, for a ground cut again under the
    same decks (the road bed laid again, ``road_bed.BedRelay.decks``): see
    :func:`_cut_for_what_passes_under`.

    Returns ``{"cut_cells", "max_cut_m"}``."""
    from services.utils.tiles import grey_dilation_at

    limit = np.full(ground.shape, np.inf, dtype=np.float32)
    foot = np.zeros(ground.shape, dtype=bool)
    for plan, window, s, d, past in _deck_cells(plans, ground.shape, size, BRIDGE_CUT_REACH_M):
        cap = (plan.deck_y(s) - BRIDGE_GROUND_UNDER_DECK_M + d / BRIDGE_CUT_SIDE_SLOPE
               + past * BRIDGE_CUT_END_RISE)
        apply = d <= BRIDGE_CUT_REACH_M
        part = limit[window]
        part[apply] = np.minimum(part[apply], cap[apply])
        foot[window] |= d <= 0.0
        _cut_for_what_passes_under(part, plan, window, d <= 0.0, s, ground.shape, size,
                                   None if natural is None else natural[window], geometry)
    # Only the cells where ground stands over a limit are read from here on:
    # a few round each deck, out of the whole map.
    at = np.flatnonzero(ground > limit)
    if not at.size:
        return {"cut_cells": 0, "max_cut_m": 0.0}
    rr, cc = np.divmod(at, ground.shape[1])
    lim = limit[rr, cc]
    outside = ~foot[rr, cc]
    if outside.any():
        # Outside the decks a bed or a plot keeps its height, and is not
        # left standing on a ridge: the cut stays above a 1 in
        # BRIDGE_CUT_SIDE_SLOPE embankment down from its edge. The floor
        # that gives is read at those cells alone (the whole box of every
        # bridge of the map was 20 s of an 8 km map's heightmap, the whole
        # tiles round them 12 s of a 16 km map's).
        cell = size[0] / (ground.shape[1] - 1)
        r = int(math.ceil(BRIDGE_CUT_REACH_M / cell))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        drop = (np.hypot(yy, xx) * cell / BRIDGE_CUT_SIDE_SLOPE).astype(np.float32)
        drop[np.hypot(yy, xx) > r] = np.inf

        def kept(rs, cs):
            return np.where(beds[rs, cs], ground[rs, cs], -np.inf).astype(np.float32)

        floor = grey_dilation_at(kept, ground.shape, -drop, rr[outside], cc[outside])
        lim[outside] = np.maximum(lim[outside], floor)
    was = ground[rr, cc]
    over = was > lim
    if not over.any():
        return {"cut_cells": 0, "max_cut_m": 0.0}
    cut = float(np.max(was[over] - lim[over]))
    ground[rr[over], cc[over]] = lim[over].astype(ground.dtype)
    return {"cut_cells": int(over.sum()), "max_cut_m": cut}


def _cut_for_what_passes_under(part: np.ndarray, plan: BridgePlan, window, under_deck: np.ndarray,
                               s_way: np.ndarray, shape, size,
                               natural: Optional[np.ndarray] = None,
                               geometry: Optional[dict] = None) -> None:
    """#427: under a deck, the road or railway passing under it keeps its
    whole bed: the ground is at most its height out to its built half width
    plus ``ROAD_BED_MARGIN_M`` (the bed's level part). Beyond that it may
    rise at 1 in ``BRIDGE_CUT_SIDE_SLOPE``, and it keeps what stands above
    that where it is the elevation model's own ground (``natural``) or an
    abutment: level with the deck's underside under its overhang, where the
    approaches are held on it, and sloping down from the bridge way's ends
    at 1 in ``BRIDGE_CUT_SIDE_SLOPE``. #638: the level part reaches no
    further from what passes under than the bridge way's end does on that
    side; from there out the ground is the abutment (a wall under the deck,
    as an underpass has). Without it the approaches' beds, laid over the lesser
    road under them up to the deck's height, left it a notch narrower than
    itself. ``part`` is the window's limit, lowered in place on the cells
    under the deck; ``s_way`` the cells' length coordinate on the way.

    ``geometry`` (a dict of the caller's, read and filled): where each cell
    under the deck lies against what passes under it (its distance from
    that line, its place along it, and the bridge way's end on its side).
    That is the cells and the two lines and nothing else, and it is kept
    under exactly those: the cells' rows and columns, the line's
    coordinates and the bridge way's two ends, as bytes. A deck that is
    laid otherwise the next time, or a line that is another, is another
    key. The heights are read every time."""
    import shapely
    from shapely.geometry import LineString

    from config.roads import ROAD_BED_MARGIN_M

    roads = [u for u in plan.under if "line" in u and len(u["line"]) >= 2]
    if not roads or not under_deck.any():
        return
    rows, cols = shape
    width_m, depth_m = size
    sub_r, sub_c = np.nonzero(under_deck)
    rr = sub_r + window[0].start
    cc = sub_c + window[1].start
    s = s_way[sub_r, sub_c]
    # Inside the deck's overhang the approaches are held on it, so the
    # abutment is level with its underside out to the way's own ends.
    inward = np.minimum(np.maximum(s, 0.0), np.maximum(plan.length_m - s, 0.0))
    floor = plan.deck_y(s) - BRIDGE_GROUND_UNDER_DECK_M - inward / BRIDGE_CUT_SIDE_SLOPE
    if natural is not None:
        floor = np.maximum(floor, natural[sub_r, sub_c])
    # #638: the abutment, where an approach is held on the deck: level with
    # the deck's underside (and the elevation model's ground where higher).
    abutment = plan.deck_y(s) - BRIDGE_GROUND_UNDER_DECK_M
    if natural is not None:
        abutment = np.maximum(abutment, natural[sub_r, sub_c])
    cells = None
    if geometry is not None:
        ends = np.ascontiguousarray(np.asarray(plan.line)[[0, -1]])
        cells = (
            tuple(shape), tuple(float(v) for v in size), window[0].start, window[1].start,
            sub_r.tobytes(), sub_c.tobytes(), ends.dtype.str, ends.tobytes(),
        )
    points = None
    for u in roads:
        key = held = None
        if cells is not None:
            coords = np.ascontiguousarray(u["line"])
            key = (cells, coords.dtype.str, coords.shape, coords.tobytes())
            held = geometry.get(key)
        if held is None:
            if points is None:
                points = shapely.points(
                    cc * (width_m / (cols - 1)), ((rows - 1) - rr) * (depth_m / (rows - 1)))
                px, pz = shapely.get_x(points), shapely.get_y(points)
            line = LineString(u["line"])
            dist = shapely.distance(line, points)
            along = shapely.line_locate_point(line, points)
            # #638: what passes under is cleared no further out than the
            # bridge way's own end on that side, measured from its line: the
            # opening's wall stands where the bridge ends, parallel to what
            # passes under. A path crossing at 45 degrees under a 9 m bridge
            # (E18 at Lanna) had its 3.75 m strip reach past the way's ends,
            # 2.9-4.7 m from its line, and the approaches' last metres lay in
            # the trench. Never narrower than the road that is built there.
            reach = _reach_to_way_ends(plan, line, px, pz)
            if key is not None:
                for array in (dist, along, reach):
                    if array is not None:
                        array.setflags(write=False)
                geometry[key] = (dist, along, reach)
        else:
            dist, along, reach = held
        height = np.interp(along, u["line_s"], u["profile"])
        level = np.full(len(dist), u["half_m"] + ROAD_BED_MARGIN_M)
        if reach is not None:
            level = np.minimum(level, np.maximum(reach, u["half_m"]))
        bank = dist > level
        cap = height + np.maximum(dist - level, 0.0) / BRIDGE_CUT_SIDE_SLOPE
        cap[bank] = np.maximum(cap[bank], floor[bank])
        if reach is not None:
            beyond = bank & (dist >= reach)
            cap[beyond] = np.maximum(cap[beyond], abutment[beyond])
        part[sub_r, sub_c] = np.minimum(part[sub_r, sub_c], cap.astype(np.float32))


def _reach_to_way_ends(plan: BridgePlan, line, px: np.ndarray, pz: np.ndarray) -> Optional[np.ndarray]:
    """Per point, how far from ``line`` (what passes under ``plan``) the
    bridge way's end on the point's side of it lies. ``None`` where the
    line does not pass between the way's two ends."""
    from shapely.geometry import Point

    a, b = plan.line[0], plan.line[-1]
    mid = line.project(Point(*((a + b) / 2.0)))
    p0 = line.interpolate(max(mid - 1.0, 0.0))
    p1 = line.interpolate(min(mid + 1.0, line.length))
    tx, tz = p1.x - p0.x, p1.y - p0.y
    if math.hypot(tx, tz) < 1e-6:
        return None

    def side(x, z):
        return tx * (z - p0.y) - tz * (x - p0.x)

    side_a, side_b = side(float(a[0]), float(a[1])), side(float(b[0]), float(b[1]))
    if side_a * side_b >= 0.0:
        return None
    reach_a = line.distance(Point(*a))
    reach_b = line.distance(Point(*b))
    return np.where(side(px, pz) * side_a >= 0.0, reach_a, reach_b)


def _layer_meeting_decks(plans: list[BridgePlan], need=None) -> int:
    """Two bridge ways meeting on a bridge (a slip road joining it, a path
    leaving its end) give two decks overlapping at an angle. Where they lie
    at about one height the two surfaces would fight for the same pixels:
    the lesser road's deck is set ``BRIDGE_LAYER_M`` under the other's
    there, a step of no more than that onto it. Returns the decks moved.

    #849: a lesser deck that would lose its clearance by it (``need``: how far
    a deck must rise to clear what passes under it) is set over the other
    instead."""
    from shapely.geometry import LineString

    from services.road_topology import road_rank

    seated = [p for p in plans if p.height_a is not None]
    moved = 0
    for i, a in enumerate(seated):
        for b in seated[i + 1:]:
            fa = LineString(a.joints).buffer(a.half_width_m, cap_style=2)
            fb = LineString(b.joints).buffer(b.half_width_m, cap_style=2)
            if not fa.intersects(fb):
                continue
            meet = fa.intersection(fb)
            if meet.area < 0.5:
                continue
            c = meet.centroid
            top, low = (a, b) if (road_rank(a.highway), -a.length_m) <= (road_rank(b.highway), -b.length_m) else (b, a)
            def surface(plan):
                run = LineString(plan.joints)
                return float(plan.deck_y(run.project(c) + float(plan.joint_s[0])))
            gap = surface(top) - surface(low)
            if abs(gap) < BRIDGE_LAYER_M:
                drop = BRIDGE_LAYER_M - gap
                low.height_a -= drop
                low.height_b -= drop
                if need is not None and need(low) > 1e-6:
                    low.height_a += 2.0 * BRIDGE_LAYER_M
                    low.height_b += 2.0 * BRIDGE_LAYER_M
                    need(low)
                moved += 1
    return moved


def _passing_height(pieces: list, point, boxes: Optional[np.ndarray] = None) -> Optional[tuple]:
    """``(height, piece, station)`` where a road (not a railway) passes
    within ``_JUNCTION_M`` of ``point``; the highest-ranked one.
    ``boxes``: ``_piece_boxes(pieces)``, to ask only the roads near it."""
    from shapely.geometry import LineString, Point

    best = None
    if boxes is not None:
        px, pz = float(point[0]), float(point[1])
        pieces = [pieces[i] for i in _boxes_near(boxes, px, pz, px, pz, _JUNCTION_M)]
    for piece in pieces:
        if piece.rail:
            continue
        line = LineString(_piece_line(piece))
        if line.distance(Point(point)) > _JUNCTION_M:
            continue
        station = line.project(Point(point))
        valid = float(np.interp(station, piece.s, piece.valid.astype(np.float64)))
        if valid < 0.5:
            continue
        h = float(np.interp(station, piece.s, piece.profile))
        if best is None or piece.level > best[0]:
            best = (piece.level, h, piece, station)
    return None if best is None else best[1:]


def _left_of_the_step(gap: np.ndarray, t: np.ndarray) -> np.ndarray:
    """How far the road may still be moved at each ``t`` (ascending, metres
    past the deck's end), from ``gap``, how far the ramp lies off its own
    profile (#807). All of it over the first ``BRIDGE_ABUTMENT_M``; beyond,
    it shrinks where the ramp closes in on the road, and never grows where
    the road falls (or climbs) away from the ramp faster than it: there the
    road keeps its own grade. So no approach is steeper than the ramp or
    than its own ground."""
    near = int(np.searchsorted(t, BRIDGE_ABUTMENT_M, side="right"))
    left = gap.copy()
    if near < len(t):
        k = max(near - 1, 0)
        left[k:] = gap[k] + np.concatenate([[0.0], np.cumsum(np.minimum(np.diff(gap[k:]), 0.0))])
    return np.maximum(left, 0.0)


def _ramped(profile: np.ndarray, edge: float, t: np.ndarray) -> np.ndarray:
    """``profile`` brought to the height ``edge`` at ``t`` 0 on a ramp of
    ``BRIDGE_RAMP_GRADE`` (``t``: metres past the deck's end, one way along
    the road).

    #807: only as far as :func:`_left_of_the_step` allows. The ramp alone
    never meets a road that falls faster than it: a footway down a hillside
    ended 9.7 m over the ground, 197 m from its bridge."""
    order = np.argsort(t, kind="stable")
    t, own = t[order], profile[order]
    run = BRIDGE_RAMP_GRADE * np.maximum(t, 0.0)
    raised = _left_of_the_step(edge - run - own, t)
    cut = _left_of_the_step(own - edge - run, t)
    new = np.empty(len(t))
    new[order] = own + raised - cut
    return new


def _hold_approach(plan: BridgePlan, piece, at_start: bool, side: str, over: float,
                   at_s: Optional[float] = None) -> None:
    """Hold an approach on the deck's line under the overhang, then on a
    ramp of ``BRIDGE_RAMP_GRADE`` from the deck's end until it meets the
    road's own profile: climbing to a lifted deck, or cut down to one below
    the road. Where the road's own profile is already as near the deck, it
    keeps it. No further out than the ramp needs (:func:`_ramped`).
    ``at_s``: where along the way the approach arrives (#641, the end of a
    twin merged onto the deck); the way's own end by default."""
    if at_s is None:
        at_s = 0.0 if side == "a" else plan.length_m
    length = float(piece.s[-1])
    t = piece.s if at_start else length - piece.s      # distance from the bridge's end
    s_on_way = at_s - t if side == "a" else at_s + t
    target = plan.deck_y(s_on_way)
    edge = float(plan.deck_y(at_s - over if side == "a" else at_s + over))
    profile = np.asarray(piece.profile, dtype=np.float64)
    on = t <= over
    new = _ramped(profile, edge, t - over)
    new[on] = target[on]
    piece.profile = new
    # The bed is laid in full here, banks included: the abutment.
    near = t <= over + BRIDGE_ABUTMENT_M
    piece.valid = piece.valid | near
    piece.abutment = near if getattr(piece, "abutment", None) is None else piece.abutment | near


def _parallel_beside(piece, other, gap_m: float):
    """Where ``other`` runs along beside ``piece`` with less than ``gap_m``
    of ground between the two carriageways: ``(stations of other, the
    station of piece abreast of each)``, ``None`` when nowhere. Along: the
    two lines within ``_BESIDE_MAX_ANGLE_DEG`` of each other there."""
    from scipy.spatial import cKDTree

    if len(piece.s) < 2 or len(other.s) < 2:
        return None
    reach = (piece.width + other.width) / 2.0 + gap_m
    dist, at = cKDTree(np.column_stack([piece.x, piece.z])).query(
        np.column_stack([other.x, other.z]), distance_upper_bound=reach)
    hit = np.flatnonzero(np.isfinite(dist))
    if not hit.size:
        return None
    at = at[hit]
    ax, az = np.gradient(piece.x)[at], np.gradient(piece.z)[at]
    bx, bz = np.gradient(other.x)[hit], np.gradient(other.z)[hit]
    norm = np.hypot(ax, az) * np.hypot(bx, bz)
    cos = np.abs(ax * bx + az * bz) / np.maximum(norm, 1e-12)
    along = cos >= math.cos(math.radians(_BESIDE_MAX_ANGLE_DEG))
    return (hit[along], at[along]) if along.any() else None


def _carry_ramps_on(plans: list[BridgePlan], pieces: list, before: list, gap_m: float) -> int:
    """#729: the ramps from the decks go on past the approach.

    The junctions are joined before the decks are seated. An approach held
    on a deck (``_hold_approach``) that is shorter than its ramp then ends
    at a junction still above (or below) the other roads there, in a step,
    and a carriageway beside it stays down where it climbs. So a road that
    shares a point with one the decks moved takes its height there and goes
    on from it at ``BRIDGE_RAMP_GRADE`` until it meets its own profile, moved
    by less with every metre, on through the next junction if need be; and a
    road that runs along beside
    a raised one with less than ``gap_m`` (a cell of the terrain) between
    the carriageways is raised with it, by no more than that one was: the
    terrain holds no step there.

    A more important road (a footbridge's path meets a street), a station
    another deck holds, and a road that passes under a deck, unless the
    ramp ends before the deck (which has its clearance over the road), are
    left as they are. So is a closed road that one arm would lift and another
    lower (#811: a 3.9 m step in the ring at Sandvika).

    #832: a roundabout the ramps reach gets one height (:func:`_ring_height`)
    and its arms go on from that. A road that still ends in a step at a more
    important one takes ``BRIDGE_ROAD_MAX_GRADE`` (a path
    ``BRIDGE_PATH_MAX_GRADE``, #818), over all the length it has
    (:func:`_lesser_roads_use_their_length`). ``before``: each piece's
    profile before the decks were seated. Returns the number of roads
    moved."""
    start = [np.array(piece.profile) for piece in pieces]
    rings: set[int] = set()
    nodes = _road_nodes(pieces)
    round_ones = _roundabouts(pieces, nodes)
    level: dict[int, float] = {}
    while True:
        moved, torn = _ramps_carried(plans, pieces, before, gap_m, rings, set(level))
        if torn is None:
            reached = [i for i in round_ones if i not in level and i not in rings
                       and _ring_is_off(i, pieces, before, nodes)]
        else:
            reached = [torn] if torn in round_ones else []
            rings |= {torn} - set(reached)
        if torn is None and not reached:
            break
        for index in reached:
            height = _ring_height(index, plans, pieces, start, before, nodes, gap_m)
            if height is None:
                rings.add(index)
            else:
                level[index] = height
        for index, (piece, profile) in enumerate(zip(pieces, start)):
            piece.profile = np.array(profile)
            if index in level:
                piece.profile = np.where(piece.valid, level[index], piece.profile)
    _paths_down_to_roads(plans, pieces, before, gap_m, vehicles=True, rings=set(level))
    _lesser_roads_use_their_length(plans, pieces, before, gap_m, rings, set(level))
    _paths_down_to_roads(plans, pieces, before, gap_m)
    return moved


def _is_vehicle_road(piece) -> bool:
    return not piece.rail and (piece.feature.get("properties") or {}).get("highway") not in BRIDGE_UNCAPPED_CLASSES


def _is_motorway(piece) -> bool:
    return (piece.feature.get("properties") or {}).get("highway") in _MOTORWAYS


def _roundabouts(pieces: list, nodes: dict) -> set[int]:
    """The closed roads for vehicles that are round, at most
    ``_RING_MAX_LENGTH_M`` about and met by two others or more: not a
    turning loop, nor the lanes of a car park."""
    from shapely.geometry import Polygon

    found = set()
    for index, piece in enumerate(pieces):
        if not _is_vehicle_road(piece) or _is_motorway(piece) or float(piece.s[-1]) > _RING_MAX_LENGTH_M:
            continue
        keys = [_node_key(c) for c in piece.feature["geometry"]["coordinates"]]
        if len(keys) < 5 or keys[0] != keys[-1]:
            continue
        area = Polygon(_piece_line(piece)).area
        if 4.0 * math.pi * area < _RING_MIN_ROUNDNESS * float(piece.s[-1]) ** 2:
            continue
        if len({i for key in keys for i, _ in nodes[key] if i != index and _is_vehicle_road(pieces[i])}) >= 2:
            found.add(index)
    return found


def _height_at(piece, at: float) -> float:
    return float(np.interp(at, piece.s, piece.profile))


def _ring_is_off(ring: int, pieces: list, before: list, nodes: dict) -> bool:
    """Whether the ramps moved a roundabout, or left a step at an arm of it."""
    piece = pieces[ring]
    if np.abs(piece.profile - before[ring]).max(initial=0.0) > BRIDGE_ROAD_STEP_OK_M:
        return True
    for coord, at in zip(piece.feature["geometry"]["coordinates"], piece.vertex_s):
        for index, other_at in nodes[_node_key(coord)]:
            arm = pieces[index]
            if index == ring or not _is_vehicle_road(arm) or (
                    np.abs(arm.profile - before[index]).max(initial=0.0) <= _RAMP_ON_MIN_M):
                continue
            if abs(_height_at(arm, other_at) - _height_at(piece, at)) > BRIDGE_ROAD_STEP_OK_M:
                return True
    return False


def _ring_height(ring: int, plans: list[BridgePlan], pieces: list, seated: list, before: list,
                 nodes: dict, gap_m: float) -> Optional[float]:
    """#832: the one height of a roundabout that leaves the smallest largest
    step at its arms.

    What holds an arm is a deck's edge, a road under a deck and a motorway,
    ``d`` metres away over the roads: the ring can lie within the arm's grade
    times ``d`` of it. At ``BRIDGE_RAMP_GRADE`` if every arm can, at
    ``BRIDGE_ROAD_MAX_GRADE`` else, and of the heights that do equally well
    the one nearest the ring's own. ``None`` for a ring that is held itself.
    ``seated``: every profile as the decks left it."""
    under, overhangs = _under_decks(plans, gap_m), _on_overhangs(plans, pieces)
    piece = pieces[ring]
    if (id(piece) in under and under[id(piece)].any()) or ring in overhangs:
        return None
    own = float(np.mean(before[ring][piece.valid])) if piece.valid.any() else None
    if own is None:
        return None
    ends = {}
    for plan in plans:
        if plan.height_a is not None:
            ends[plan.node_a] = ends[plan.node_b] = True
    holds: list[tuple[float, float]] = []       # (height, metres to it)
    far: dict[tuple, float] = {}
    heap = [(0.0, _node_key(c)) for c in piece.feature["geometry"]["coordinates"]]
    heapq.heapify(heap)
    while heap:
        t, key = heapq.heappop(heap)
        if key in far:
            continue
        far[key] = t
        for index, at in nodes[key]:
            road = pieces[index]
            if index == ring or not _is_vehicle_road(road):
                continue
            if _is_motorway(road):
                holds.append((float(np.interp(at, road.s, before[index])), t))
                continue
            stop_lo, stop_hi = -math.inf, math.inf
            fixed = [(edge, float(np.interp(edge, road.s, seated[index]))) for node_at, edge in overhangs.get(index, ())]
            here = under.get(id(road))
            if here is not None and here.any():
                for s in (float(road.s[here].min()), float(road.s[here].max())):
                    fixed.append((s, float(np.interp(s, road.s, before[index]))))
            for s, height in fixed:
                if t + abs(s - at) <= _PATH_REACH_M:
                    holds.append((height, t + abs(s - at)))
                if s <= at:
                    stop_lo = max(stop_lo, s)
                if s >= at:
                    stop_hi = min(stop_hi, s)
            for coord, other_at in zip(road.feature["geometry"]["coordinates"], road.vertex_s):
                other = _node_key(coord)
                reach = t + abs(float(other_at) - at)
                if (other not in far and stop_lo <= other_at <= stop_hi and reach <= _PATH_REACH_M
                        and len(nodes[other]) > 1 and other not in ends):
                    heapq.heappush(heap, (reach, other))
    if not holds:
        return own
    height, step = own, math.inf
    for grade in (BRIDGE_RAMP_GRADE, BRIDGE_ROAD_MAX_GRADE):
        low = max(h - grade * d for h, d in holds)
        high = min(h + grade * d for h, d in holds)
        step = max((low - high) / 2.0, 0.0)
        height = (low + high) / 2.0 if step > 0.0 else min(max(own, low), high)
        if step == 0.0:
            break
    return height


def _lesser_roads_use_their_length(plans: list[BridgePlan], pieces: list, before: list, gap_m: float,
                        rings: set[int], level: set[int]) -> int:
    """#832: where a road from a bridge still ends more than
    ``BRIDGE_ROAD_STEP_OK_M`` over (or under) the more important road it
    meets, it uses all the length it has to its deck, at up to
    ``BRIDGE_ROAD_MAX_GRADE``. The more important road is not moved (#447,
    owner: no ramp onto the other street). Returns the number of steps left,
    and logs them."""
    under, overhangs, nodes = _under_decks(plans, gap_m), _on_overhangs(plans, pieces), _road_nodes(pieces)
    decks = {key for plan in plans if plan.height_a is not None for key in (plan.node_a, plan.node_b)}

    def steps():
        for key, members in nodes.items():
            if key in decks:
                continue
            arms = [(i, at) for i, at in members if _is_vehicle_road(pieces[i])
                    and float(np.interp(at, pieces[i].s, pieces[i].valid.astype(float))) >= 0.5]
            if len(arms) < 2:
                continue
            top = max(arms, key=lambda arm: (pieces[arm[0]].level, -arm[0]))
            height = _height_at(pieces[top[0]], top[1])
            own = float(np.interp(top[1], pieces[top[0]].s, before[top[0]]))
            for i, at in arms:
                by = _height_at(pieces[i], at) - height
                was = float(np.interp(at, pieces[i].s, before[i])) - own
                if abs(by) > BRIDGE_ROAD_STEP_OK_M and abs(by) > abs(was) + BRIDGE_ROAD_STEP_OK_M:
                    yield key, top, by, (i, at)

    def held_at(index):
        """The stations of a road that may not be moved."""
        road = pieces[index]
        held = ~road.valid
        if id(road) in under:
            held = held | under[id(road)]
        for a, e in overhangs.get(index, ()):
            held = held | ((road.s >= min(a, e)) & (road.s <= max(a, e)))
        return held

    def put(index, new):
        """``new`` for a road, and on from it; not if that tears a ring."""
        saved = [p.profile for p in pieces]
        pieces[index].profile = new
        if _ramps_carried(plans, pieces, before, gap_m, rings, level, start=[index])[1] is None:
            return True
        for piece, profile in zip(pieces, saved):
            piece.profile = profile
        return False

    # A ramp that begins past the abutment had too little length.
    for key, (index, at), by, (other, other_at) in sorted(steps(), key=lambda s: (-abs(s[2]), s[0])):
        road = pieces[other]
        if _is_motorway(road) or other in level or other in rings:
            continue
        held, t, up = held_at(other), np.abs(road.s - other_at), -math.copysign(1.0, by)
        height, own = _height_at(pieces[index], at), _height_at(road, other_at)
        if abs(height - own) <= BRIDGE_ROAD_STEP_OK_M:
            continue
        # As if climbing (``up`` turns a fall into one).
        profile, goal, grade = up * road.profile, up * height, BRIDGE_RAMP_GRADE
        if held.any():
            goal = min(goal, float((profile[held] + BRIDGE_ROAD_MAX_GRADE * t[held]).min()))
            far = held & (t > 0.0)
            if far.any():
                grade = min(max(grade, float(((goal - profile[far]) / t[far]).max())), BRIDGE_ROAD_MAX_GRADE)
        if goal > up * own + _RAMP_ON_MIN_M:
            put(other, np.where(held, road.profile, up * np.maximum(profile, goal - grade * t)))

    left = [abs(by) for _, _, by, _ in steps()]
    if left:
        logger.info("Bridges: %d steps over %.1f m left between roads, the largest %.1f m (#832)",
                    len(left), BRIDGE_ROAD_STEP_OK_M, max(left))
    return len(left)


def _ramps_carried(plans: list[BridgePlan], pieces: list, before: list, gap_m: float,
                   rings: set[int], flat: frozenset = frozenset(),
                   start: Optional[list[int]] = None) -> tuple[int, Optional[int]]:
    """One pass of :func:`_carry_ramps_on`, the pieces ``rings`` left as they
    are: ``(roads moved, None)``, or ``(0, index)`` when a closed road was
    drawn both up and down. ``flat``: the roundabouts that have been given
    their height; they keep it, and every arm but a motorway goes on from it.
    ``start``: only on from these roads."""
    under = _under_decks(plans, gap_m)
    nodes = _road_nodes(pieces)
    nodes_of: dict[int, list[tuple]] = {}
    for key, members in nodes.items():
        if len(members) > 1:
            for index, at in members:
                nodes_of.setdefault(index, []).append((key, at))
    boxes = _piece_boxes(pieces)
    queue = [i for i, (piece, was) in enumerate(zip(pieces, before))
             if not piece.rail and np.abs(piece.profile - was).max(initial=0.0) > _RAMP_ON_MIN_M]
    if start is not None:
        queue = list(start)
    from_deck = set(queue)
    moved: set[int] = set()
    torn: list[int] = []

    def free(index):
        """The stations of a road the ramps may move."""
        piece = pieces[index]
        if piece.rail or index in rings or index in flat:
            return None
        ok = piece.valid if piece.abutment is None else piece.valid & ~piece.abutment
        return ok if ok.any() else None

    def held_beside(index):
        """``[(station, height)]`` where a road meets one of its rank or above
        that is held on a deck's approach there."""
        found = []
        for key, at in nodes_of.get(index, ()):
            for other, other_at in nodes[key]:
                road = pieces[other]
                if (other != index and road.abutment is not None and road.level >= pieces[index].level
                        and road.abutment[int(np.abs(road.s - other_at).argmin())]):
                    found.append((at, float(np.interp(other_at, road.s, road.profile))))
        return found

    def lay(index, new, beside=False):
        piece, ok = pieces[index], free(index)
        new = np.where(ok, new, piece.profile)
        # On from what is held at a deck on the ramp's grade too: a road
        # raised beside another started there with a step (#832).
        held = [] if piece.abutment is None else [
            (piece.s[k], piece.profile[k]) for k in np.flatnonzero(piece.abutment & piece.valid)]
        if beside:
            held += held_beside(index)
        if held:
            at, height = np.array(held, dtype=np.float64).T
            room = BRIDGE_RAMP_GRADE * np.abs(piece.s[:, None] - at[None, :])
            top = (height[None, :] + room).min(axis=1)
            low = (height[None, :] - room).max(axis=1)
            new = np.clip(new, np.minimum(low, piece.profile), np.maximum(top, piece.profile))
        change = np.abs(new - piece.profile)
        if change.max() <= _RAMP_ON_MIN_M:
            return
        if id(piece) in under and change[under[id(piece)]].max(initial=0.0) > _RAMP_ON_MIN_M:
            return
        lift = new - before[index]
        coords = piece.feature["geometry"]["coordinates"]
        if (_node_key(coords[0]) == _node_key(coords[-1])
                and min(lift.max(), -lift.min()) > BRIDGE_PAIR_LEVEL_OK_M):
            torn.append(index)
            return
        piece.profile = new
        moved.add(index)
        queue.append(index)

    # A road is only ever moved further the same way, by less each time it
    # is passed on; the count is a stop for a network that does not settle.
    for _ in range(20 * len(pieces)):
        if torn:
            return 0, torn[0]
        if not queue:
            break
        index = queue.pop(0)
        piece, was = pieces[index], before[index]
        lift = piece.profile - was
        for key, at in nodes_of.get(index, ()):
            by = float(np.interp(at, piece.s, lift))
            if abs(by) <= _RAMP_ON_MIN_M:
                continue
            height = float(np.interp(at, piece.s, piece.profile))
            for other, other_at in nodes[key]:
                road = pieces[other]
                # (A ring's two ends are one point: it is carried on to itself.)
                if (other == index and other_at == at) or free(other) is None or (
                        _is_motorway(road) if index in flat and _is_vehicle_road(road)
                        else road.level > piece.level):
                    continue
                own = float(np.interp(other_at, road.s, road.profile))
                if (height - own) * by <= 0.0:
                    continue
                if index in flat and by * (own - float(np.interp(other_at, road.s, before[other]))) < -1e-6:
                    # A deck holds this arm the other way: it comes to the
                    # ring at the grade it needs (_paths_down_to_roads).
                    continue
                # On the ramp's grade, and by less with every metre: down a
                # street steeper than the ramp it would never land.
                fall = BRIDGE_RAMP_GRADE * np.abs(road.s - other_at)
                # From its height before the decks: a road moved twice is
                # moved as far as the further of the two, not by both.
                base = before[other]
                step = height - float(np.interp(other_at, road.s, base))
                if by > 0.0:
                    lay(other, np.maximum(road.profile, np.minimum(height, base + step) - fall))
                else:
                    lay(other, np.minimum(road.profile, np.maximum(height, base + step) + fall))
        up = lift > _RAMP_ON_MIN_M
        if not up.any():
            continue
        x, z = piece.x[up], piece.z[up]
        for other in _boxes_near(boxes, x.min(), z.min(), x.max(), z.max(), piece.width + gap_m + 10.0):
            road = pieces[other]
            if other == index or road.level > piece.level or free(other) is None:
                continue
            pair = _parallel_beside(piece, road, gap_m)
            if pair is None:
                continue
            there, abreast = pair
            base = before[other]
            by = np.zeros(len(road.s))
            by[there] = np.clip(piece.profile[abreast] - base[there], 0.0, np.maximum(lift[abreast], 0.0))
            # Down from it on the ramp's grade where the two part, in height
            # as at a junction above: a footway that starts 4 m below the
            # street beside it was carried up its own bank with the whole
            # raise of its low end, over the street and the deck (#811).
            level = np.where(by > 0.0, base + by, -np.inf)
            lay(other, np.maximum(road.profile, np.minimum(base + _eased_down(road.s, by),
                                                           _eased_down(road.s, level))), beside=True)
    return len(moved - from_deck), None


def _on_overhangs(plans: list[BridgePlan], pieces: list) -> dict[int, list[tuple[float, float]]]:
    """``index -> [(its station at a deck's node, its station at the deck's
    edge)]``: a deck reaches past the way's end, and the road under that
    overhang lies on the deck's line."""
    over: dict[tuple, float] = {}
    for plan in plans:
        if plan.height_a is None:
            continue
        first, last = float(plan.joint_s[0]), float(plan.joint_s[-1])
        for node, past in [(plan.node_a, -first), (plan.node_b, last - plan.length_m)] + [
                (node, at_s - first if side == "a" else last - at_s)
                for node, at_s, side in plan.merged_ends]:
            over[node] = max(over.get(node, 0.0), past)
    found: dict[int, list[tuple[float, float]]] = {}
    for index, piece in enumerate(pieces):
        if piece.rail:
            continue
        coords, length = piece.feature["geometry"]["coordinates"], float(piece.s[-1])
        for node, at, way in ((_node_key(coords[0]), 0.0, 1.0), (_node_key(coords[-1]), length, -1.0)):
            if node in over:
                found.setdefault(index, []).append((at, at + way * min(over[node], length)))
    return found


def _under_decks(plans: list[BridgePlan], gap_m: float) -> dict[int, np.ndarray]:
    """``id(piece) -> its stations under a deck`` for what passes under."""
    under: dict[int, np.ndarray] = {}
    for plan in plans:
        for u in plan.under:
            piece = u.get("piece")
            if piece is not None:
                there = _near_line(piece, plan.joints, plan.half_width_m + gap_m)
                under[id(piece)] = under.get(id(piece), False) | there
    return under


def _road_nodes(pieces: list) -> dict[tuple, list[tuple[int, float]]]:
    """``point -> [(road, its station there)]`` for every point of the roads."""
    nodes: dict[tuple, list[tuple[int, float]]] = {}
    for index, piece in enumerate(pieces):
        if piece.rail:
            continue
        for coord, at in zip(piece.feature["geometry"]["coordinates"], piece.vertex_s):
            nodes.setdefault(_node_key(coord), []).append((index, float(at)))
    return nodes


def _paths_down_to_roads(plans: list[BridgePlan], pieces: list, before: list, gap_m: float,
                         vehicles: bool = False, rings: frozenset = frozenset()) -> int:
    """#818: a path the decks moved comes down (or up) to the road it meets.

    A more important road is not moved for a path (#447), nor one that lies
    under a deck, so a path too short for its ramp ended in a step of up to
    2.6 m at the street. It keeps the deck's height at the deck and takes the
    road's at the road, evenly over the paths between the two, at
    ``BRIDGE_RAMP_GRADE`` where that is enough and at
    ``BRIDGE_PATH_MAX_GRADE`` at most; what is then left stays a step at the
    road. A path only gives up what the decks moved it by, so it never
    leaves its own ground the other way. Returns the number of places.

    ``vehicles`` (#832): the same for the roads for vehicles, motorways left
    out, at ``BRIDGE_ROAD_MAX_GRADE`` at most, where they meet a more
    important road or one of ``rings`` (the roundabouts at one height)."""
    max_grade = BRIDGE_ROAD_MAX_GRADE if vehicles else BRIDGE_PATH_MAX_GRADE
    nodes, under = _road_nodes(pieces), _under_decks(plans, gap_m)
    decks = {key for plan in plans if plan.height_a is not None for key in (plan.node_a, plan.node_b)}
    overhangs = _on_overhangs(plans, pieces)
    paths = set()
    for index, piece in enumerate(pieces):
        if piece.rail or _is_vehicle_road(piece) != vehicles or index in rings or (
                vehicles and _is_motorway(piece)):
            continue
        lift = np.abs(piece.profile - before[index])
        if lift.max(initial=0.0) > _RAMP_ON_MIN_M and not (
                id(piece) in under and lift[under[id(piece)]].max(initial=0.0) > _RAMP_ON_MIN_M):
            paths.add(index)

    def height(index, at):
        return float(np.interp(at, pieces[index].s, pieces[index].profile))

    def moved_by(index, at):
        return height(index, at) - float(np.interp(at, pieces[index].s, before[index]))

    # The points that hold the paths: the decks, and the other roads (a path
    # moved under a deck too, which has its clearance over it).
    stops: dict[int, list[tuple[float, tuple]]] = {}
    held: dict[tuple, float] = {}
    for key, members in nodes.items():
        on = [arm for arm in members if arm[0] in paths]
        others = [arm for arm in members if arm[0] not in paths]
        if vehicles:
            # Only a road at least as important holds one, or a roundabout.
            least = min((pieces[i].level for i, _ in on), default=0)
            others = [(i, at) for i, at in others if _is_vehicle_road(pieces[i]) and (
                i in rings or pieces[i].level >= least)]
            others = [arm for arm in others if arm[0] in rings] or others
        if not on or (key not in decks and len(members) < 2):
            continue
        for index, at in on:
            # From the deck's edge: the way under its overhang is the deck's.
            edge = next((e for a, e in overhangs.get(index, ()) if abs(a - at) < 1e-6), at) if key in decks else at
            stops.setdefault(index, []).append((edge, key))
        if key in decks:
            index, at = on[0]
            held[key] = height(index, next((e for a, e in overhangs.get(index, ()) if abs(a - at) < 1e-6), at))
        elif any(min(a, e) - 1e-6 <= at <= max(a, e) + 1e-6 for index, at in on for a, e in overhangs.get(index, ())):
            # A junction under a deck's overhang is the deck's too.
            decks.add(key)
            held[key] = next(height(index, at) for index, at in on for a, e in overhangs.get(index, ())
                             if min(a, e) - 1e-6 <= at <= max(a, e) + 1e-6)
        else:
            # Where only moved paths meet, a real step is the lesser one's;
            # #849: of equals, the one the decks moved the furthest gives way
            # (the other passes under a deck, or keeps to its street). Only
            # among those with a bed there: the others have no height to meet.
            laid = [(i, at) for i, at in on
                    if float(np.interp(at, pieces[i].s, pieces[i].valid.astype(np.float64))) >= 0.5]
            top = max(others or laid or on, key=lambda arm: (pieces[arm[0]].level, -abs(moved_by(*arm))))
            if others or any(abs(height(*arm) - height(*top)) > BRIDGE_END_STEP_OK_M for arm in laid):
                held[key] = height(*top)

    # Where a path runs beside a raised road it is not joined to, it stays up
    # with it (as :func:`_carry_ramps_on` laid it) and comes down after that.
    # The road it ends at comes first: nothing is left there for this.
    beside: set[tuple] = set()
    kept: dict[int, np.ndarray] = {}
    boxes = _piece_boxes(pieces)
    joined: dict[int, set[int]] = {}
    for members in nodes.values():
        for index, _ in members:
            joined.setdefault(index, set()).update(i for i, _ in members)
    for index in sorted(paths):
        piece = pieces[index]
        for other in _boxes_near(boxes, piece.x.min(), piece.z.min(), piece.x.max(), piece.z.max(),
                                 piece.width + gap_m + 10.0):
            road = pieces[other]
            if road.rail or other in joined[index] or (road.profile - before[other]).max() <= _RAMP_ON_MIN_M:
                continue
            pair = _parallel_beside(road, piece, gap_m)
            if pair is None:
                continue
            up = pair[0][(piece.profile[pair[0]] - before[index][pair[0]] > _RAMP_ON_MIN_M)
                         & (road.profile[pair[1]] - before[other][pair[1]] > _RAMP_ON_MIN_M)]
            if up.size:
                kept.setdefault(index, np.zeros(len(piece.s), dtype=bool))[up.min():up.max() + 1] = True
            for k in ({int(up.min()), int(up.max())} if up.size else ()):
                key, at = (math.inf, index, k), float(piece.s[k])
                if key not in beside:
                    beside.add(key)
                    nodes[key] = [(index, at)]
                    held[key] = height(index, at)
                    stops.setdefault(index, []).append((at, key))

    # The other paths from a junction on such a stretch keep its height there.
    on_stretch: dict[tuple, float] = {}
    for index in sorted(kept):
        for at, key in stops[index]:
            if key not in held and kept[index][int(np.abs(pieces[index].s - at).argmin())]:
                on_stretch[key] = height(index, at)

    # Along one path nothing reaches past a road or a deck that holds it.
    walls = {index: sorted({at for at, key in stops[index] if key in held and key not in beside}) for index in stops}

    spots: dict[tuple, list[tuple[int, float]]] = {}
    for index, points in stops.items():
        for at, key in points:
            spots.setdefault(key, []).append((index, at))

    def reach(index, at):
        """The stretch of a path between the holding points round ``at``."""
        return (max((w for w in walls[index] if w < at - 1e-6), default=-math.inf),
                min((w for w in walls[index] if w > at + 1e-6), default=math.inf))

    def along(key):
        """How far along the paths every point is, out to the next that hold."""
        far: dict[tuple, float] = {}
        heap = [(0.0, key)]
        while heap:
            t, point = heapq.heappop(heap)
            if point in far:
                continue
            far[point] = t
            if point != key and point in held:
                continue
            for index, at in spots[point]:
                first, last = reach(index, at)
                for other_at, other in stops[index]:
                    if other not in far and first <= other_at <= last and t + abs(other_at - at) <= _PATH_REACH_M:
                        heapq.heappush(heap, (t + abs(other_at - at), other))
        return far

    def away(index, far, key):
        """The same for a path's stations, not past a point that holds."""
        t = np.full(len(pieces[index].s), np.inf)
        for at, point in stops[index]:
            if point == key or (point in far and point not in held):
                first, last = reach(index, at)
                s = pieces[index].s
                t = np.minimum(t, np.where((s >= first) & (s <= last), far[point] + np.abs(s - at), np.inf))
        return t

    met, most = 0, 0.0
    for key in sorted(held.keys() - decks - beside):
        road = held[key]
        step = max(abs(height(i, at) - road) for i, at in nodes[key] if i in paths)
        if step <= _RAMP_ON_MIN_M:
            continue
        far = along(key)
        # Each other point that holds: its height, and the grade there is
        # room for from it. Only the way to it is that steep.
        left, steep = 0.0, []
        for point in sorted(far.keys() & held.keys() - {key}):
            gap = abs(held[point] - road)
            if far[point] > 0.0 and gap > BRIDGE_RAMP_GRADE * far[point]:
                if point not in beside:
                    left = max(left, gap - max_grade * far[point])
                room = max_grade * far[point]
                level = float(np.clip(held[point], road - room, road + room)) if point in beside else held[point]
                steep.append((point, level, min(gap / far[point], max_grade), along(point)))
        for point in sorted(far.keys() & on_stretch.keys()):
            room = left + max_grade * far[point]
            level = float(np.clip(on_stretch[point], road - room, road + room))
            if far[point] > 0.0 and abs(level - road) > BRIDGE_RAMP_GRADE * far[point]:
                steep.append((point, level, min(abs(level - road) / far[point], max_grade), along(point)))
        for index in sorted({i for point in far for i, _ in nodes[point] if i in paths}):
            piece = pieces[index]
            t = away(index, far, key)
            top, low = road + left + BRIDGE_RAMP_GRADE * t, road - left - BRIDGE_RAMP_GRADE * t
            if index in kept:
                room = left + max_grade * t
                level = np.clip(piece.profile, road - room, road + room)
                top = np.where(kept[index], np.maximum(top, level), top)
                low = np.where(kept[index], np.minimum(low, level), low)
            for point, level, grade, near in steep:
                t = away(index, near, point)
                top, low = np.maximum(top, level - grade * t), np.minimum(low, level + grade * t)
            new = np.clip(piece.profile, low, top)
            low, top = np.minimum(before[index], piece.profile), np.maximum(before[index], piece.profile)
            if vehicles:
                # A ring has one height, not the arm's own there: that much
                # of its own ground the arm gives up too.
                t = away(index, far, key)
                for at in (at for at, point in stops[index] if point == key):
                    off = road - float(np.interp(at, piece.s, before[index]))
                    low = np.minimum(low, before[index] - np.maximum(-off - BRIDGE_RAMP_GRADE * t, 0.0))
                    top = np.maximum(top, before[index] + np.maximum(off - BRIDGE_RAMP_GRADE * t, 0.0))
            new = np.clip(new, low, top)
            free = piece.valid.copy()
            for at, edge in overhangs.get(index, ()):
                free &= ~((piece.s >= min(at, edge) - 1e-6) & (piece.s <= max(at, edge) + 1e-6))
            piece.profile = np.where(free, new, piece.profile)
        met += 1
        most = max(most, left)
    if met:
        logger.info("Bridges: %s brought to the road they meet at %d places, largest step left %.1f m",
                    "roads" if vehicles else "paths", met, most)
    return met


def _near_line(piece, line: np.ndarray, reach_m: float) -> np.ndarray:
    """The stations of ``piece`` within ``reach_m`` of the polyline ``line``."""
    from shapely import distance, linestrings, points

    return distance(linestrings(np.asarray(line, dtype=np.float64)), points(piece.x, piece.z)) <= reach_m


def _eased_down(s: np.ndarray, by: np.ndarray) -> np.ndarray:
    """``by`` (a raise per station, 0 and up) eased out to either side of
    every station at ``BRIDGE_RAMP_GRADE``."""
    along = np.maximum.accumulate(by + BRIDGE_RAMP_GRADE * s) - BRIDGE_RAMP_GRADE * s
    back = np.maximum.accumulate((by - BRIDGE_RAMP_GRADE * s)[::-1])[::-1] + BRIDGE_RAMP_GRADE * s
    return np.maximum(along, back)


def _crossing(run: np.ndarray, other: np.ndarray) -> Optional[tuple[float, float]]:
    """Where polyline ``other`` crosses ``run``: ``(s on run, s on other)``,
    the first crossing; ``None`` when they do not cross."""
    from shapely.geometry import LineString, Point

    a = LineString(run)
    b = LineString(other)
    if not a.intersects(b):
        return None
    hit = a.intersection(b)
    point = hit if isinstance(hit, Point) else (
        next(iter(getattr(hit, "geoms", [])), None) if hasattr(hit, "geoms") else None
    )
    if point is None:
        point = hit.representative_point()
    if not isinstance(point, Point):
        point = point.representative_point()
    return float(a.project(point)), float(b.project(point))


def shift_datum(plans: list[BridgePlan], datum: float) -> None:
    """The heights on the terrain's final datum (``land_datum``)."""
    if not datum:
        return
    for plan in plans:
        if plan.height_a is not None:
            plan.height_a -= datum
            plan.height_b -= datum


# --- step 3: the roads layer ----------------------------------------------

def _deck_at(plans: list[BridgePlan], x: float, z: float, y: Optional[float], own: Optional[BridgePlan]):
    """The plan whose deck (x, z) is on, and the drive surface there."""
    for plan in ([own] if own is not None else []) + [p for p in plans if p is not own]:
        if plan.height_a is None:
            continue
        s, dist = _run_projection(plan, x, z)
        if dist > plan.half_width_m or s < plan.joint_s[0] or s > plan.joint_s[-1]:
            continue
        surface = float(plan.deck_y(s))
        if plan is own or (y is not None and abs(y - surface) <= _ON_DECK_TOLERANCE_M):
            return plan, surface
    return None, None


def _approached_ends(plans: list[BridgePlan], points: list[dict],
                     own: Optional[BridgePlan]) -> list[tuple[BridgePlan, str]]:
    """#638: the deck ends this spline arrives at, ``(plan, "a" | "b")``: an
    end of the spline lies on the bridge way's end node (within
    ``_JUNCTION_M``). Such a road is that deck's approach whatever height
    the ground gave its points: under a short bridge the strip cleared for
    the path below reaches the way's end, and at a river the bank does, so
    the approach's last point read 2-6 m under the deck and was taken for a
    road passing under it (SE_59N_15E: 10 splines dived under their deck's
    end)."""
    out = []
    for plan in plans:
        if plan is own or plan.height_a is None:
            continue
        for side, node in (("a", plan.line[0]), ("b", plan.line[-1])):
            if any(math.hypot(p["x"] - float(node[0]), p["z"] - float(node[1])) <= _JUNCTION_M
                   for p in (points[0], points[-1])):
                out.append((plan, side))
    return out


def _on_overhang(approached: list[tuple[BridgePlan, str]], x: float, z: float):
    """The deck whose overhang (x, z) lies under, among the ends the spline
    arrives at, and the drive surface there: from the deck's end to the
    bridge way's node, the stretch :func:`seat_bridges` holds an approach
    on."""
    for plan, side in approached:
        s, dist = _run_projection(plan, x, z)
        if dist > plan.half_width_m:
            continue
        # Not on past the deck's own end (the projection stops there).
        k = 0 if side == "a" else len(plan.joints) - 2
        end = plan.joints[0] if side == "a" else plan.joints[-1]
        along = plan.joints[k + 1] - plan.joints[k]
        ahead = (x - float(end[0])) * float(along[0]) + (z - float(end[1])) * float(along[1])
        if side == "a":
            on = ahead >= 0.0 and s <= _JUNCTION_M
        else:
            on = ahead <= 0.0 and s >= plan.length_m - _JUNCTION_M
        if on:
            return plan, float(plan.deck_y(s))
    return None, None


def _plans_near(plans: list[BridgePlan], points: list[dict]) -> list[BridgePlan]:
    """The seated plans whose deck could hold a point on the polyline
    through ``points``, in their order: a deck holds (x, z) only within
    ``half_width_m`` of its joints, so its joints' box grown by that (and a
    metre to spare) must overlap the polyline's box (#393)."""
    xs = [p["x"] for p in points]
    zs = [p["z"] for p in points]
    x0, x1, z0, z1 = min(xs), max(xs), min(zs), max(zs)
    near = []
    for plan in plans:
        if plan.height_a is None:
            continue
        # Cached on the plan against its joints array, which is only ever
        # replaced (twins parted, spans offset), never written in place.
        cached = plan.__dict__.get("_near_box")
        if cached is not None and cached[0] is plan.joints:
            box = cached[1]
        else:
            j = np.asarray(plan.joints, dtype=np.float64)
            grow = plan.half_width_m + 1.0
            box = (float(j[:, 0].min()) - grow, float(j[:, 0].max()) + grow,
                   float(j[:, 1].min()) - grow, float(j[:, 1].max()) + grow)
            plan.__dict__["_near_box"] = (plan.joints, box)
        if box[1] < x0 or box[0] > x1 or box[3] < z0 or box[2] > z1:
            continue
        near.append(plan)
    return near


def plan_for_road(plans: list[BridgePlan], osm_ids) -> Optional[BridgePlan]:
    """The deck a bridge way's road runs on (its own, or the one it shares)."""
    ids = {i for i in (osm_ids or []) if i is not None}
    if not ids:
        return None
    for plan in plans:
        if ids & set(plan.osm_ids) or ids & set(plan.shared_ids):
            return plan
    return None


def hold_on_decks(points: list[dict], plans: list[BridgePlan], own: Optional[BridgePlan] = None) -> tuple[list[dict], int]:
    """A spline's points with every point on a deck held
    ``BRIDGE_ROAD_BELOW_DECK_M`` under its drive surface (Q3).

    ``own``: the deck of a bridge way's own road, which is held on it
    whatever the terrain under it says. Any other road is held where it
    lies on a deck's level already (an approach, held there by
    :func:`seat_bridges`): a road passing under a bridge is metres below it.
    #638: a road that ends on the bridge way's end node is its approach by
    that alone, and is held under that end's overhang whatever the ground
    there reads (:func:`_approached_ends`).
    Where a spline enters or leaves a deck a point is put on the deck's edge
    and one ``_INSIDE_STEP_M`` inside, so the road goes under the surface at
    the deck's end. Returns ``(points, points held)``."""
    if not plans or len(points) < 2:
        return points, 0
    # #393: only the decks near this spline. Every point tested is on one
    # of its segments (bisection points too), so a deck whose footprint box
    # misses the spline's box cannot hold any of them; the order of the rest
    # is kept, so the first match is the same deck as before.
    plans = _plans_near(plans, points)
    approached = _approached_ends(plans, points, own)

    def status(p):
        """``(plan, surface, by node)``: the last set where the point is on
        the deck as an approach's (#638), its own height far off the deck."""
        plan, surface = _deck_at(plans, p["x"], p["z"], p["y"], own)
        if plan is None and approached:
            plan, surface = _on_overhang(approached, p["x"], p["z"])
            return plan, surface, plan is not None
        return plan, surface, False

    marks = [status(p) for p in points]
    out: list[dict] = []
    fixed: list[bool] = []     # an edge, inner or held point: never dropped
    held = 0
    for k, p in enumerate(points):
        plan, surface, _by_node = marks[k]
        if k > 0 and (marks[k - 1][0] is None) != (plan is None):
            # Crossing a deck edge between k-1 and k: bisect for it.
            a, b = points[k - 1], p
            inside_b = plan is not None
            # #638: an approach held by its node may lie metres under the
            # deck; the edge point is then read towards its held height,
            # not towards the ground under the overhang.
            if inside_b and marks[k][2]:
                b = dict(b, y=surface - BRIDGE_ROAD_BELOW_DECK_M)
            elif not inside_b and marks[k - 1][2]:
                a = dict(a, y=marks[k - 1][1] - BRIDGE_ROAD_BELOW_DECK_M)
            lo, hi = 0.0, 1.0
            for _ in range(24):
                mid = (lo + hi) / 2.0
                q = _lerp(a, b, mid)
                if (status(q)[0] is not None) == inside_b:
                    hi = mid
                else:
                    lo = mid
            seg = math.hypot(b["x"] - a["x"], b["z"] - a["z"]) or 1.0
            edge = _lerp(a, b, hi)
            step = _INSIDE_STEP_M / seg
            inner = _lerp(a, b, min(1.0, hi + step) if inside_b else max(0.0, hi - step))
            inner_plan, inner_surface, _ = status(inner)
            extra = [edge]
            if inner_plan is not None and 0.0 < (hi + step if inside_b else hi - step) < 1.0:
                inner = dict(inner, y=inner_surface - BRIDGE_ROAD_BELOW_DECK_M)
                held += 1
                extra = [edge, inner] if inside_b else [inner, edge]
            out.extend(extra)
            fixed.extend([True] * len(extra))
        if plan is not None:
            p = dict(p, y=surface - BRIDGE_ROAD_BELOW_DECK_M)
            held += 1
        out.append(p)
        fixed.append(False)       # a held original may go if it crowds an edge point
    if held == 0 and len(out) == len(points):
        return out, held
    return _spaced(out, fixed), held


def _spaced(points: list[dict], fixed: list[bool]) -> list[dict]:
    """``points`` less every point that is not ``fixed`` (and not an end of
    the spline) closer than ``_MIN_POINT_GAP_M`` to the point kept before it
    or the next fixed one after it."""
    n = len(points)
    keep = [True] * n
    keep_fixed = [fixed[i] or i in (0, n - 1) for i in range(n)]

    def gap(a, b):
        return math.hypot(b["x"] - a["x"], b["z"] - a["z"])

    last = 0
    for i in range(1, n):
        if keep_fixed[i]:
            last = i
            continue
        nxt = next((j for j in range(i + 1, n) if keep_fixed[j]), None)
        if gap(points[last], points[i]) < _MIN_POINT_GAP_M or (
                nxt is not None and gap(points[i], points[nxt]) < _MIN_POINT_GAP_M):
            keep[i] = False
        else:
            last = i
    return [p for p, k in zip(points, keep) if k]


def _lerp(a: dict, b: dict, t: float) -> dict:
    return {
        "x": a["x"] + (b["x"] - a["x"]) * t,
        "y": a["y"] + (b["y"] - a["y"]) * t,
        "z": a["z"] + (b["z"] - a["z"]) * t,
    }


def _footprint(plan: BridgePlan):
    from shapely.geometry import LineString

    return LineString(plan.joints).buffer(plan.half_width_m, cap_style=2)


def _deck_junctions(plans: list[BridgePlan]) -> dict[int, list]:
    """Two bridge ways meeting on a bridge (#385): for each deck, the
    footprints of the decks overlapping it at about its height
    (``BRIDGE_JUNCTION_GAP_M``). Further apart, one passes over the other
    and neither railing is in the way."""
    from shapely.geometry import LineString

    seated = [p for p in plans if p.height_a is not None]
    prints = {id(p): _footprint(p) for p in seated}
    out: dict[int, list] = {}
    for i, a in enumerate(seated):
        for b in seated[i + 1:]:
            fa, fb = prints[id(a)], prints[id(b)]
            if not fa.intersects(fb):
                continue
            meet = fa.intersection(fb)
            if meet.area < 0.5:
                continue
            c = meet.centroid

            def surface(plan):
                return float(plan.deck_y(LineString(plan.joints).project(c) + float(plan.joint_s[0])))

            if abs(surface(a) - surface(b)) > BRIDGE_JUNCTION_GAP_M:
                continue
            out.setdefault(id(a), []).append(fb)
            out.setdefault(id(b), []).append(fa)
    return out


def _railings(plan: BridgePlan, k: int, deck: BridgeDeck, ys, others: list) -> tuple[list[dict], int]:
    """The railing of span ``k`` laid again (a ``_Base`` span has none) as
    the ``_PillarSmall`` decks build theirs: BridgeRailingConcrete_01_pole_small
    posts about ``BRIDGE_RAILING_POST_PITCH_M`` apart along both edges, the
    first and last ``BRIDGE_RAILING_END_INSET_M`` in from the span's ends,
    and a BridgeRailingMetal_01 tube between each two. A tube that comes
    within ``BRIDGE_RAILING_GAP_CLEAR_M`` of a deck joining it is left out:
    the road drives through there. A post stands only at the end of a tube
    that is laid, so every run is closed by a post at both ends and none
    stands in the opening. Returns (posts and tubes, tubes left out)."""
    from shapely.geometry import LineString

    (x0, z0), (x1, z1) = plan.joints[k], plan.joints[k + 1]
    dx, dz, dy = x1 - x0, z1 - z0, float(ys[k + 1] - ys[k])
    horizontal = math.hypot(dx, dz) or 1.0
    ux, uz = dx / horizontal, dz / horizontal
    off = BRIDGE_RAILING_OFFSET_M["wide" if plan.wide else "narrow"]
    yaw = math.degrees(math.atan2(-dz, dx))
    roll = -math.degrees(math.atan2(dy, horizontal))
    run = deck.length_m - 2.0 * BRIDGE_RAILING_END_INSET_M
    n = max(1, round(run / BRIDGE_RAILING_POST_PITCH_M))
    stations = [(BRIDGE_RAILING_END_INSET_M + run * j / n) / deck.length_m for j in range(n + 1)]

    def at(t, nx, nz, path, guid, cls):
        return {
            "path": path, "guid": guid, "cls": cls, "role": "railing",
            "x": float(x0 + dx * t + nx),
            "y": float(ys[k]) + dy * t + BRIDGE_RAILING_Y_M,
            "z": float(z0 + dz * t + nz),
            "pitch": 0.0, "yaw": yaw, "roll": roll,
        }

    out, dropped = [], 0
    for side in (-1.0, 1.0):
        nx, nz = -uz * side * off, ux * side * off
        points = [(x0 + dx * t + nx, z0 + dz * t + nz) for t in stations]
        laid = []
        for i in range(n):
            tube = LineString([points[i], points[i + 1]])
            clear = not any(tube.distance(o) < BRIDGE_RAILING_GAP_CLEAR_M for o in others)
            laid.append(clear)
            if clear:
                out.append(at((stations[i] + stations[i + 1]) / 2.0, nx, nz,
                              BRIDGE_RAILING_PATH, BRIDGE_RAILING_GUID, BRIDGE_RAILING_CLASS))
            else:
                dropped += 1
        for j, t in enumerate(stations):
            if (j > 0 and laid[j - 1]) or (j < n and laid[j]):
                out.append(at(t, nx, nz, BRIDGE_RAILING_POST_PATH, BRIDGE_RAILING_POST_GUID,
                              BRIDGE_RAILING_POST_CLASS))
    return out, dropped


def place_bridges(plans: list[BridgePlan], ground) -> tuple[list[dict], dict]:
    """The spans and the pillars under their joints, as prefab instances:
    ``{"path", "guid", "role", "x", "y", "z", "pitch", "yaw", "roll"}``
    (``"cls"`` too where it is not ``BRIDGE_DECK_CLASS``).
    ``ground``: ``forest_planter.TerrainHeights`` of the built terrain.

    #385: a span another deck joins at about its height is the ``_Base``
    deck, with no railing, and its railing is laid again in pieces except
    across the joining road."""
    from shapely.geometry import LineString

    out: list[dict] = []
    stats = {"decks": 0, "spans": 0, "pillars": 0, "pillar_joints": 0, "pillars_in_water": 0,
             "max_end_step_m": 0.0, "ends_off": 0, "ends_off_water": 0, "ends_off_no_road": 0,
             "junction_spans": 0, "railings": 0, "railings_left_out": 0,
             "max_slope_deg": 0.0, "decks_too_steep": 0, "path_decks_over_cap": 0}
    junctions = _deck_junctions(plans)
    for plan in plans:
        if plan.height_a is None:
            continue
        ys = plan.joint_heights()
        stats["decks"] += 1
        # #427: the deck's slope as its spans are written (their roll).
        # A footbridge keeps its slope: counted apart, not flagged.
        slope = deck_slope_deg(plan)
        steep = slope > BRIDGE_MAX_DECK_SLOPE_DEG + 0.05
        if plan.highway in BRIDGE_UNCAPPED_CLASSES:
            stats["path_decks_over_cap"] += int(steep)
        else:
            stats["max_slope_deg"] = max(stats["max_slope_deg"], slope)
            stats["decks_too_steep"] += int(steep)
        pillar = BRIDGE_PILLAR_WIDE if plan.wide else BRIDGE_PILLAR_NARROW
        meeting = junctions.get(id(plan), [])
        for k, key in enumerate(plan.spans):
            deck = _DECKS[key]
            (x0, z0), (x1, z1) = plan.joints[k], plan.joints[k + 1]
            dx, dz, dy = x1 - x0, z1 - z0, float(ys[k + 1] - ys[k])
            horizontal = math.hypot(dx, dz)
            span_print = LineString([plan.joints[k], plan.joints[k + 1]]).buffer(
                plan.half_width_m, cap_style=2)
            others = [o for o in meeting if span_print.intersection(o).area >= 0.5]
            if others:
                deck = BRIDGE_DECK_BASE[key]
                stats["junction_spans"] += 1
            out.append({
                "path": deck.path, "guid": deck.guid, "role": "span",
                "x": float(x0), "y": float(ys[k]), "z": float(z0),
                "pitch": 0.0,
                "yaw": math.degrees(math.atan2(-dz, dx)),
                "roll": -math.degrees(math.atan2(dy, horizontal)),
            })
            stats["spans"] += 1
            if others:
                rails, dropped = _railings(plan, k, deck, ys, others)
                out.extend(rails)
                stats["railings"] += sum(p["path"] == BRIDGE_RAILING_PATH for p in rails)
                stats["railings_left_out"] += dropped
        for k, end, y in ((0, plan.joints[0], ys[0]), (1, plan.joints[-1], ys[-1])):
            g = float(np.asarray(ground.at(np.array([end[0]]), np.array([end[1]])))[0])
            if math.isfinite(g):
                stats["max_end_step_m"] = max(stats["max_end_step_m"], abs(g - float(y)))
                off = abs(g - float(y)) > BRIDGE_END_STEP_OK_M
                stats["ends_off"] += int(off)
                # #447: of those, the ends over water (no bed is laid there)
                # and the ends no road meets (nothing holds the ground).
                if off and plan.end_water[k]:
                    stats["ends_off_water"] += 1
                elif off and not plan.end_roads[k]:
                    stats["ends_off_no_road"] += 1
        # A pillar under every joint between two spans (Q4), stacked down to
        # the ground; none on what passes under, none buried whole.
        for k in range(1, len(plan.joints) - 1):
            s = float(plan.joint_s[k])
            if any(abs(s - u["s"]) < u["half_m"] + BRIDGE_PILLAR_CLEAR_M for u in plan.under):
                continue
            before = plan.joints[k] - plan.joints[k - 1]
            after = plan.joints[k + 1] - plan.joints[k]
            d = before / (np.hypot(*before) or 1.0) + after / (np.hypot(*after) or 1.0)
            d = d / (np.hypot(*d) or 1.0)
            # The pillar's middle under the joint.
            ox = float(plan.joints[k][0] - d[0] * BRIDGE_PILLAR_CENTRE_X_M)
            oz = float(plan.joints[k][1] - d[1] * BRIDGE_PILLAR_CENTRE_X_M)
            g = float(np.asarray(ground.at(np.array([ox]), np.array([oz])))[0])
            if not math.isfinite(g):
                continue
            y = float(ys[k]) - BRIDGE_PILLAR_BELOW_DECK_M
            top = y + BRIDGE_PILLAR_HEIGHT_M + BRIDGE_PILLAR_BOTTOM_M
            if top - g < BRIDGE_PILLAR_MIN_DROP_M:
                continue
            stats["pillar_joints"] += 1
            # #625: a pillar that still stands in the water (a river wider
            # than one span keeps one, about mid-river).
            stats["pillars_in_water"] += int(_pillar_in_water(s, plan.wet))
            for _ in range(BRIDGE_PILLAR_MAX_STACK):
                out.append({
                    "path": pillar.path, "guid": pillar.guid, "role": "pillar",
                    "x": ox, "y": y, "z": oz, "pitch": 0.0,
                    "yaw": math.degrees(math.atan2(-d[1], d[0])), "roll": 0.0,
                })
                stats["pillars"] += 1
                if y + BRIDGE_PILLAR_BOTTOM_M <= g:
                    break
                y -= BRIDGE_PILLAR_HEIGHT_M
    return out, stats


def bridge_summary(plans: list[BridgePlan], plan_stats: dict, seat_stats: dict, place_stats: dict) -> dict:
    """The numbers for the metadata, the log and SETUP_GUIDE."""
    by_kind: dict[str, int] = {}
    for plan in plans:
        for key in plan.spans:
            by_kind[key] = by_kind.get(key, 0) + 1
    return {
        "bridge_ways": plan_stats.get("ways", 0),
        "decks": len(plans),
        "shared_ways": plan_stats.get("shared", 0),
        "off_terrain": plan_stats.get("off_terrain", 0),
        "too_curved": plan_stats.get("too_curved", 0),
        "unconnected": plan_stats.get("unconnected", 0),
        "footpaths": plan_stats.get("footpaths", 0),
        "spans": sum(by_kind.values()),
        "spans_by_kind": by_kind,
        "pillars": place_stats.get("pillars", 0),
        # #625: the decks over water, those whose spans were laid afresh to
        # keep their pillars out of it, and the joints whose pillar still
        # stands in it.
        "decks_over_water": plan_stats.get("over_water", 0),
        "relaid_for_water": plan_stats.get("relaid_for_water", 0),
        # #641: twin ways put on one wide deck with their twin; #643: pairs
        # over water whose layouts were chosen together to stand in step.
        "twins_merged": plan_stats.get("twins_merged", 0),
        "pairs_in_step": plan_stats.get("pairs_in_step", 0),
        "pillars_in_water": place_stats.get("pillars_in_water", 0),
        "lifted": seat_stats.get("lifted", 0),
        "max_lift_m": round(float(seat_stats.get("max_lift_m", 0.0)), 2),
        "over_rail": seat_stats.get("over_rail", 0),
        "over_road": seat_stats.get("over_road", 0),
        "unseated_ends": seat_stats.get("unseated_ends", 0),
        "max_joint_deg": round(max((p.max_joint_deg for p in plans), default=0.0), 1),
        "max_end_step_m": round(float(place_stats.get("max_end_step_m", 0.0)), 2),
        "ends_off": place_stats.get("ends_off", 0),
        # #447: of ends_off, those over water and those no road meets.
        "ends_off_water": place_stats.get("ends_off_water", 0),
        "ends_off_no_road": place_stats.get("ends_off_no_road", 0),
        # #447: deck ends let down to the road their approach meets.
        "ends_to_junction": seat_stats.get("ends_to_junction", 0),
        "max_end_drift_m": round(float(seat_stats.get("max_end_drift_m", 0.0)), 2),
        "decks_layered": seat_stats.get("decks_layered", 0),
        "junction_spans": place_stats.get("junction_spans", 0),
        "railings": place_stats.get("railings", 0),
        "ground_cut_cells": seat_stats.get("cut_cells", 0),
        "max_ground_cut_m": round(float(seat_stats.get("max_cut_m", 0.0)), 2),
        # #427: the steepest road deck, and the road decks over
        # BRIDGE_MAX_DECK_SLOPE_DEG (footbridges over it apart);
        # the decks raised at their lower end to meet it; the crossings whose
        # carriageways have a deck each, and how level they are.
        "max_deck_slope_deg": round(float(place_stats.get(
            "max_slope_deg", seat_stats.get("max_deck_slope_deg", 0.0))), 1),
        "decks_too_steep": place_stats.get("decks_too_steep", seat_stats.get("decks_too_steep", 0)),
        "path_decks_over_cap": place_stats.get(
            "path_decks_over_cap", seat_stats.get("path_decks_over_cap", 0)),
        "slope_capped": seat_stats.get("slope_capped", 0),
        "carriageway_pairs": seat_stats.get("carriageway_pairs", 0),
        "max_pair_step_m": round(float(seat_stats.get("max_pair_step_m", 0.0)), 2),
        "pairs_unlevel": seat_stats.get("pairs_unlevel", 0),
        "longest_m": round(max((p.length_m for p in plans), default=0.0), 1),
    }
