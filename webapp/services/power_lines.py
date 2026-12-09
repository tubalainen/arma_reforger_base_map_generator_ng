"""Power lines (#361, step 1): poles and wires along the OpenStreetMap lines.

The web app computes what Bohemia's ``SCR_PowerlineGeneratorEntity`` would
leave behind when built, and the project generator writes it flat into
``powerlines.layer``: one base-game pole per support (``SCR_PowerPole``,
RELATIVE_Y), and per span one ``PowerlineEntity`` (the vanilla
``Powerline.et`` prefab) whose cables run slot to slot. Nothing in the layer
is a generator, so nothing rebuilds or moves it.

The rules (``docs/plans/POWERLINE_PLAN.md``, owner decisions D1-D9):

* each way is given a family (``config.power_lines.FAMILIES``) from its
  ``power`` value, its voltage and, for a ``minor_line`` without one, the
  spacing of its mapped poles;
* ways of one family that meet end to end are one line; the line is cut to
  the terrain;
* the poles stand on the mapped towers and poles. A way mapped mostly with
  supports uses every vertex; otherwise its mapped supports, its ends and
  every sharp bend. A span longer than the family's cap (1.5 x the vanilla
  span) between two mapped supports is split evenly; a stretch without
  mapped supports is filled at the vanilla span (decision D3);
* a pole on a road, railway, building or water slides along its line, up to
  the family's ``nudge_m``. Where it cannot, a pole that was filled in, or
  one whose neighbours stay within the cap without it, is dropped; else it
  is kept and counted. A pole in water that can neither move nor go breaks
  the line there (``gaps.water``);
* the lowest wire must clear the built ground (along the straight line
  between its slots) by the family's minimum; a pole is added at the worst
  point, up to ``CLEARANCE_MAX_EXTRA`` times per span (``gaps.ground_clearance``
  counts the spans still too low);
* a pole turns like the generator's: the bisector of its two spans; an end
  pole faces its line;
* wire ends lie exactly on the slots (``SCR_PowerPole`` drops the wires
  found at its slots when destroyed); slot i joins slot i, or the order is
  flipped when that is shorter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from config.power_lines import (
    ALL_VERTICES_SUPPORT_SHARE,
    BEND_DEG,
    CLEARANCE_MAX_EXTRA,
    CLEARANCE_STEP_M,
    DISTRIBUTION_MIN_V,
    EDGE_M,
    EHV_MIN_V,
    FAMILIES,
    HV_MIN_V,
    MAX_CABLE_LENGTH_M,
    MERGE_GAP_M,
    MINOR_LINE_SPAN_SPLIT_M,
    SHARED_POLE_M,
    PolePrefab,
    PowerFamily,
)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def voltage_v(value) -> Optional[int]:
    """The highest voltage in an OSM ``voltage`` value ("132000;66000"),
    volts, or ``None`` when it has no number."""
    best = None
    for part in str(value or "").replace(",", ";").split(";"):
        part = part.strip().lower().replace(" ", "")
        if not part:
            continue
        scale = 1
        if part.endswith("kv"):
            part, scale = part[:-2], 1000
        elif part.endswith("v"):
            part = part[:-1]
        try:
            volts = int(float(part) * scale)
        except ValueError:
            continue
        if volts > 0 and (best is None or volts > best):
            best = volts
    return best


def _int_tag(value) -> Optional[int]:
    try:
        return int(str(value).split(";")[0].strip())
    except (TypeError, ValueError):
        return None


def family_for(props: dict, support_spacing_m: Optional[float]) -> tuple[str, int]:
    """``(family key, number of wires)`` for one way.

    ``support_spacing_m`` is the median distance between the way's
    consecutive mapped supports, or ``None`` when it has fewer than two."""
    power = props.get("power", "")
    volts = voltage_v(props.get("voltage"))
    cables = _int_tag(props.get("cables"))
    circuits = _int_tag(props.get("circuits"))
    if power == "line":
        if volts is not None and volts >= EHV_MIN_V:
            if circuits == 1 or cables == 3:
                return "ehv_half", 3
            return "ehv", 6
        if volts is not None and volts < HV_MIN_V:
            return "distribution", 3
        # 45-150 kV, or no voltage: the metal lattice pole.
        two = (cables is not None and cables >= 6) or (circuits is not None and circuits >= 2)
        return "hv", 6 if two else 3
    # minor_line
    if volts is not None:
        return ("distribution", 3) if volts >= DISTRIBUTION_MIN_V else ("lv", 1)
    if support_spacing_m is not None and support_spacing_m >= MINOR_LINE_SPAN_SPLIT_M:
        return "distribution", 3
    return "lv", 1


TRANSMISSION = ("ehv", "ehv_half", "hv")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _rot(yaw_deg: float, x: float, z: float) -> tuple[float, float]:
    """A local (x, z) turned by a compass yaw (the local +Z to the bearing);
    the convention the rail catenary's masts are written with (§11.40)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return x * c + z * s, -x * s + z * c


def _heading(a, b) -> float:
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360.0


def _unit(a, b):
    d = math.dist(a, b)
    return ((b[0] - a[0]) / d, (b[1] - a[1]) / d) if d > 0 else (0.0, 0.0)


def _bend_deg(p, a, b) -> float:
    """Deflection at ``p`` between the segments from ``a`` and to ``b``."""
    h1, h2 = _heading(a, p), _heading(p, b)
    d = abs(h2 - h1) % 360.0
    return min(d, 360.0 - d)


def _key(x: float, z: float) -> tuple[int, int]:
    return round(x * 100), round(z * 100)


def _median(values: list[float]) -> Optional[float]:
    if not values:
        return None
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

@dataclass
class _Pole:
    x: float
    z: float
    s: float                 # station along its line piece
    mapped: bool             # stands on an OSM support
    filled: bool = False     # added between supports
    edge: bool = False       # an end cut by the terrain's edge
    ground: float = 0.0
    yaw: float = 0.0
    prefab: Optional[PolePrefab] = None
    id: int = -1


@dataclass
class _Piece:
    family: PowerFamily
    cables: int
    coords: list
    supports: list           # per vertex: a mapped support
    poles: list = field(default_factory=list)
    breaks: set = field(default_factory=set)   # id() of the poles after which no wire runs


class _Line:
    """A polyline with stations."""

    def __init__(self, coords):
        self.p = [(float(x), float(z)) for x, z in coords]
        self.cum = [0.0]
        for a, b in zip(self.p, self.p[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))
        self.length = self.cum[-1]

    def at(self, s: float) -> tuple[float, float]:
        s = min(max(s, 0.0), self.length)
        for i in range(1, len(self.cum)):
            if self.cum[i] >= s:
                seg = self.cum[i] - self.cum[i - 1]
                t = 0.0 if seg <= 0 else (s - self.cum[i - 1]) / seg
                a, b = self.p[i - 1], self.p[i]
                return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        return self.p[-1]


def _local_ways(features, transformer):
    """Every usable way in terrain metres: ``(props, coords, supports)``."""
    import numpy as np

    out = []
    for f in (features or {}).get("features") or []:
        geom = f.get("geometry") or {}
        if geom.get("type") != "LineString":
            continue
        props = f.get("properties") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        c = np.asarray([p[:2] for p in coords], dtype=np.float64)
        x, z = transformer.wgs84_to_local_arrays(c[:, 0], c[:, 1])
        pts = list(zip(np.asarray(x, dtype=float).tolist(), np.asarray(z, dtype=float).tolist()))
        supports = list(props.get("supports") or [])
        supports = (supports + [False] * len(pts))[: len(pts)]
        out.append((props, pts, supports))
    return out


def _snap_ends(ways: list) -> None:
    """Ends of ways of one family closer than ``MERGE_GAP_M`` become one
    point, so that they merge (OSM usually shares the node already)."""
    ends = []
    for wi, (_, pts, _) in enumerate(ways):
        ends.append((wi, 0))
        ends.append((wi, len(pts) - 1))
    for i in range(len(ends)):
        wi, vi = ends[i]
        p = ways[wi][1][vi]
        for j in range(i + 1, len(ends)):
            wj, vj = ends[j]
            q = ways[wj][1][vj]
            if q != p and math.dist(p, q) <= MERGE_GAP_M:
                ways[wj][1][vj] = p


def _merge(ways: list) -> list:
    """Chains of ways meeting end to end (only where exactly two ends meet,
    so a junction stays a junction): ``[(coords, supports)]``."""
    from collections import defaultdict

    at = defaultdict(list)
    for wi, (_, pts, _) in enumerate(ways):
        at[_key(*pts[0])].append((wi, 0))
        at[_key(*pts[-1])].append((wi, -1))
    used = [False] * len(ways)
    chains = []

    def extend(coords, sups, end_key, came_from):
        while True:
            nxt = [(w, e) for w, e in at[end_key] if w != came_from and not used[w]]
            if len(at[end_key]) != 2 or not nxt:
                return coords, sups
            w, e = nxt[0]
            used[w] = True
            pts, sp = ways[w][1], ways[w][2]
            if e == -1:
                pts, sp = pts[::-1], sp[::-1]
            coords = coords + pts[1:]
            sups = sups[:-1] + [sups[-1] or sp[0]] + sp[1:]
            end_key, came_from = _key(*coords[-1]), w

    for wi in range(len(ways)):
        if used[wi]:
            continue
        used[wi] = True
        coords, sups = list(ways[wi][1]), list(ways[wi][2])
        coords, sups = extend(coords, sups, _key(*coords[-1]), wi)
        rc, rs = extend(coords[::-1], sups[::-1], _key(*coords[0]), wi)
        chains.append((rc[::-1], rs[::-1]))
    return chains


def _clip(coords, supports, bounds):
    """The parts of the chain inside the terrain (less ``EDGE_M``), each with
    its supports and which of its ends were cut by the edge."""
    from shapely.geometry import LineString, Point, box

    terrain = box(EDGE_M, EDGE_M, bounds[0] - EDGE_M, bounds[1] - EDGE_M)
    line = LineString(coords)
    if terrain.contains(line):
        return [(coords, supports, False, False)]
    support_at = {_key(*c): s for c, s in zip(coords, supports)}
    clipped = line.intersection(terrain)
    parts = [g for g in getattr(clipped, "geoms", [clipped]) if g.geom_type == "LineString"]
    edge = terrain.exterior
    out = []
    for g in parts:
        pts = [(float(x), float(z)) for x, z in g.coords]
        if len(pts) < 2:
            continue
        sups = [support_at.get(_key(*p), False) for p in pts]
        out.append((pts, sups, edge.distance(Point(pts[0])) < 0.01, edge.distance(Point(pts[-1])) < 0.01))
    return out


def _anchors(piece: _Piece, cut0: bool, cut1: bool) -> list[_Pole]:
    """The poles a piece must have: its supports (or every vertex), its ends
    and its bends."""
    pts, sups = piece.coords, piece.supports
    line = _Line(pts)
    inner = sups[1:-1] if len(sups) > 2 else sups
    share = (sum(inner) / len(inner)) if inner else 0.0
    every = share >= ALL_VERTICES_SUPPORT_SHARE
    poles = []
    for i, p in enumerate(pts):
        end = i in (0, len(pts) - 1)
        bend = 0 < i < len(pts) - 1 and _bend_deg(p, pts[i - 1], pts[i + 1]) > BEND_DEG
        if end or every or sups[i] or bend:
            poles.append(_Pole(p[0], p[1], line.cum[i], mapped=bool(sups[i]),
                               edge=(i == 0 and cut0) or (i == len(pts) - 1 and cut1)))
    return poles


def _fill(piece: _Piece, anchors: list[_Pole]) -> list[_Pole]:
    """Poles between the anchors (decision D3)."""
    fam = piece.family
    line = _Line(piece.coords)
    out = [anchors[0]]
    for a, b in zip(anchors, anchors[1:]):
        span = b.s - a.s
        if span > fam.max_span_m:
            step = fam.max_span_m if (a.mapped and b.mapped) else fam.vanilla_span_m
            n = max(1, math.ceil(span / step - 1e-9))
            for k in range(1, n):
                s = a.s + span * k / n
                x, z = line.at(s)
                out.append(_Pole(x, z, s, mapped=False, filled=True))
        out.append(b)
    return out


class _Blocked:
    """What a pole must not stand on: ``keep_out`` (roads, railways,
    buildings) and ``water``, both shapely geometries in terrain metres."""

    def __init__(self, keep_out, water):
        from shapely.strtree import STRtree

        self.keep = [g for g in (keep_out or []) if g is not None and not g.is_empty]
        self.water = [g for g in (water or []) if g is not None and not g.is_empty]
        self._k = STRtree(self.keep) if self.keep else None
        self._w = STRtree(self.water) if self.water else None

    def _hit(self, tree, x, z) -> bool:
        if tree is None:
            return False
        from shapely.geometry import Point

        return len(tree.query(Point(x, z), predicate="intersects")) > 0

    def in_water(self, x, z) -> bool:
        return self._hit(self._w, x, z)

    def blocked(self, x, z) -> bool:
        return self._hit(self._k, x, z) or self.in_water(x, z)


def _keep_off(piece: _Piece, poles: list[_Pole], blocked: _Blocked, stats: dict) -> list[_Pole]:
    """Slide, drop or keep each pole that stands on blocked ground."""
    fam = piece.family
    line = _Line(piece.coords)
    out = list(poles)
    i = 0
    while i < len(out):
        p = out[i]
        if p.edge or not blocked.blocked(p.x, p.z):
            i += 1
            continue
        lo = out[i - 1].s + 1.0 if i > 0 else 0.0
        hi = out[i + 1].s - 1.0 if i + 1 < len(out) else line.length
        moved = False
        for d in range(1, int(fam.nudge_m) + 1):
            for s in (p.s + d, p.s - d):
                if lo <= s <= hi:
                    x, z = line.at(s)
                    if not blocked.blocked(x, z):
                        p.x, p.z, p.s = x, z, s
                        moved = True
                        break
            if moved:
                break
        if moved:
            stats["moved"] += 1
            i += 1
            continue
        inner = 0 < i < len(out) - 1
        if inner and out[i + 1].s - out[i - 1].s <= fam.max_span_m:
            stats["dropped"] += 1
            out.pop(i)
            continue
        if blocked.in_water(p.x, p.z) and inner:
            # No pole may stand here and its neighbours are too far apart:
            # the line is broken over the water.
            stats["dropped"] += 1
            stats["gaps"]["water"] += 1
            piece.breaks.add(id(out[i - 1]))
            out.pop(i)
            continue
        stats["blocked_kept"] += 1
        i += 1
    return out


def _ground(heights, x: float, z: float) -> float:
    import numpy as np

    return float(np.asarray(heights.at(np.array([x]), np.array([z])))[0])


def _lowest_slot(fam: PowerFamily) -> float:
    return min(s[1] for s in fam.pole.slots)


def _clearance(piece: _Piece, a: _Pole, b: _Pole, heights) -> tuple[float, float]:
    """``(lowest clearance, station of it)`` of the straight line between the
    lowest slots of ``a`` and ``b`` over the built ground."""
    low = _lowest_slot(piece.family)
    span = math.dist((a.x, a.z), (b.x, b.z))
    n = max(1, int(span // CLEARANCE_STEP_M))
    worst, worst_t = float("inf"), 0.5
    ya, yb = a.ground + low, b.ground + low
    for k in range(1, n):
        t = k / n
        x, z = a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t
        c = ya + (yb - ya) * t - _ground(heights, x, z)
        if c < worst:
            worst, worst_t = c, t
    return worst, a.s + (b.s - a.s) * worst_t


def _clear_spans(piece: _Piece, poles: list[_Pole], heights, blocked: _Blocked, stats: dict) -> list[_Pole]:
    """Add a pole where a wire would come too close to the ground."""
    fam = piece.family
    line = _Line(piece.coords)
    for p in poles:
        p.ground = _ground(heights, p.x, p.z)
    out = [poles[0]]
    for b in poles[1:]:
        a = out[-1]
        if id(a) in piece.breaks:
            out.append(b)
            continue
        added = 0
        while True:
            worst, s = _clearance(piece, a, b, heights)
            if worst >= fam.min_clearance_m:
                break
            if added >= CLEARANCE_MAX_EXTRA or not (a.s + 2.0 < s < b.s - 2.0):
                stats["gaps"]["ground_clearance"] += 1
                break
            x, z = line.at(s)
            if blocked.blocked(x, z):
                stats["gaps"]["ground_clearance"] += 1
                break
            mid = _Pole(x, z, s, mapped=False, filled=True, ground=_ground(heights, x, z))
            out.append(mid)
            stats["clearance_poles"] += 1
            added += 1
            a = mid
        out.append(b)
    return out


def _orient(piece: _Piece, poles: list[_Pole]) -> None:
    """Prefab and yaw of every pole of a piece (the generator's bisector)."""
    fam = piece.family
    n = len(poles)
    for i, p in enumerate(poles):
        here = (p.x, p.z)
        prev = (poles[i - 1].x, poles[i - 1].z) if i > 0 else None
        nxt = (poles[i + 1].x, poles[i + 1].z) if i + 1 < n else None
        real_end = (i in (0, n - 1)) and not p.edge
        if prev is not None and nxt is not None:
            u1, u2 = _unit(here, nxt), _unit(here, prev)
            bx, bz = u1[0] - u2[0], u1[1] - u2[1]
            p.yaw = (math.degrees(math.atan2(bx, bz)) % 360.0) if (bx or bz) else _heading(prev, nxt)
        elif nxt is not None:
            p.yaw = _heading(here, nxt)
        elif prev is not None:
            # An end pole faces the line it ends (its slots sit to its +Z).
            p.yaw = _heading(here, prev) if (real_end and fam.end_pole) else _heading(prev, here)
        p.prefab = fam.end_pole if (real_end and fam.end_pole) else fam.pole


def _slots(p: _Pole, count: int) -> list[tuple[float, float, float]]:
    """World positions (x, absolute y, z) of the first ``count`` slots."""
    out = []
    for sx, sy, sz in p.prefab.slots[:count]:
        wx, wz = _rot(p.yaw, sx, sz)
        out.append((p.x + wx, p.ground + sy, p.z + wz))
    return out


def _wire(a: _Pole, b: _Pole, count: int) -> Optional[dict]:
    """One span: slot i to slot i, or reversed when that is shorter."""
    sa = _slots(a, count)
    sb = _slots(b, count)
    k = min(len(sa), len(sb))
    if k == 0:
        return None
    sa, sb = sa[:k], sb[:k]
    straight = sum(math.dist(p, q) for p, q in zip(sa, sb))
    crossed = sum(math.dist(p, q) for p, q in zip(sa, sb[::-1]))
    if crossed < straight:
        sb = sb[::-1]
    origin = (a.x, a.ground, a.z)
    return {
        "coords": origin,
        "cables": [
            (tuple(v - o for v, o in zip(p, origin)), tuple(v - o for v, o in zip(q, origin)))
            for p, q in zip(sa, sb)
        ],
        "span_m": round(math.dist((a.x, a.z), (b.x, b.z)), 1),
    }


def _empty_stats() -> dict:
    return {
        "lines": 0,
        "km": {"transmission": 0.0, "distribution": 0.0, "lv": 0.0},
        "by_family": {},
        "placed": 0, "from_osm": 0, "filled": 0, "moved": 0, "dropped": 0,
        "blocked_kept": 0, "clearance_poles": 0, "shared": 0,
        "spans": 0, "cables": 0, "longest_span_m": 0.0,
        "gaps": {"water": 0, "ground_clearance": 0, "too_long": 0},
    }


def plan_power(features, transformer, heights, bounds, keep_out=None, water=None) -> dict:
    """Poles and wires for the map's power lines.

    ``features``: the ``power`` category (WGS84); ``heights``: the built
    ground (``forest_planter.TerrainHeights``); ``bounds``: (width, depth) of
    the terrain, metres; ``keep_out`` / ``water``: geometries a pole must not
    stand on. Returns ``{"poles", "wires", "corridors", "stats"}``; poles
    carry ``prefab``, ``coords`` (x, ground, z), ``yaw`` and ``family``;
    wires ``coords`` (absolute), ``cables`` (relative), ``material``;
    corridors ``(LineString, half_width_m)``."""
    from collections import defaultdict

    stats = _empty_stats()
    ways = _local_ways(features, transformer)
    if not ways:
        return {"poles": [], "wires": [], "corridors": [], "stats": stats}
    groups = defaultdict(list)
    for props, pts, sups in ways:
        spacing = []
        last = None
        for p, s in zip(pts, sups):
            if s:
                if last is not None:
                    spacing.append(math.dist(p, last))
                last = p
        key, cables = family_for(props, _median(spacing))
        groups[(key, cables)].append((props, pts, sups))

    blocked = _Blocked(keep_out, water)
    pieces: list[_Piece] = []
    for (key, cables), members in sorted(groups.items()):
        fam = FAMILIES[key]
        _snap_ends(members)
        for coords, sups in _merge(members):
            for pts, sp, cut0, cut1 in _clip(coords, sups, bounds):
                if _Line(pts).length < 1.0:
                    continue
                piece = _Piece(fam, cables, pts, sp)
                poles = _fill(piece, _anchors(piece, cut0, cut1))
                poles = _keep_off(piece, poles, blocked, stats)
                if len(poles) < 2:
                    continue
                poles = _clear_spans(piece, poles, heights, blocked, stats)
                _orient(piece, poles)
                piece.poles = poles
                pieces.append(piece)
                stats["lines"] += 1
                km = _Line(pts).length / 1000.0
                band = "transmission" if key in TRANSMISSION else key if key == "lv" else "distribution"
                stats["km"][band] += km
                fb = stats["by_family"].setdefault(key, {"km": 0.0, "poles": 0, "spans": 0})
                fb["km"] += km

    # One pole where lines of a family meet (a line ending on another's
    # pole): the first one placed stands, the others' wires reach it.
    placed: list[_Pole] = []
    by_family = defaultdict(list)
    for piece in pieces:
        for p in piece.poles:
            twin = next((q for q in by_family[piece.family.key]
                         if math.dist((q.x, q.z), (p.x, p.z)) <= SHARED_POLE_M), None)
            if twin is not None and not p.edge:
                p.id = twin.id
                # A line passing through keeps a normal pole there, not the
                # end pole of the line that stops.
                fam = piece.family
                if fam.end_pole is not None and twin.prefab is fam.end_pole and p.prefab is fam.pole:
                    twin.prefab, twin.yaw = p.prefab, p.yaw
                stats["shared"] += 1
                continue
            p.id = len(placed)
            placed.append(p)
            by_family[piece.family.key].append(p)

    poles_out = []
    family_of = {}
    for piece in pieces:
        for p in piece.poles:
            if p.id in family_of:
                continue
            family_of[p.id] = piece.family.key
    for p in placed:
        poles_out.append({
            "prefab": p.prefab, "coords": (p.x, p.ground, p.z), "ground": p.ground,
            "yaw": round(p.yaw % 360.0, 3), "family": family_of[p.id],
            "mapped": p.mapped, "filled": p.filled,
        })
        stats["placed"] += 1
        stats["from_osm"] += int(p.mapped)
        stats["filled"] += int(p.filled)
        stats["by_family"][family_of[p.id]]["poles"] += 1

    wires = []
    corridors = []
    for piece in pieces:
        fam = piece.family
        if fam.corridor_half_width_m > 0:
            from shapely.geometry import LineString

            corridors.append((LineString(piece.coords), fam.corridor_half_width_m))
        for i, (a, b) in enumerate(zip(piece.poles, piece.poles[1:])):
            if id(a) in piece.breaks or a.id == b.id:
                continue
            a_pole, b_pole = placed[a.id], placed[b.id]
            if math.dist((a_pole.x, a_pole.z), (b_pole.x, b_pole.z)) > MAX_CABLE_LENGTH_M:
                stats["gaps"]["too_long"] += 1
                continue
            w = _wire(a_pole, b_pole, piece.cables)
            if w is None:
                continue
            w["material"] = fam.wire_material
            w["family"] = fam.key
            wires.append(w)
            stats["spans"] += 1
            stats["cables"] += len(w["cables"])
            stats["longest_span_m"] = max(stats["longest_span_m"], w["span_m"])
            stats["by_family"][fam.key]["spans"] += 1

    stats["km"] = {k: round(v, 2) for k, v in stats["km"].items()}
    for fb in stats["by_family"].values():
        fb["km"] = round(fb["km"], 2)
    return {"poles": poles_out, "wires": wires, "corridors": corridors, "stats": stats}
