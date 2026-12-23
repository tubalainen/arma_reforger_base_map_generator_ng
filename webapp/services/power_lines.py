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
  the family's ``nudge_m``. A pole that was filled in and still stands there
  is set again further along the line, with its filled neighbours or one
  more pole where the span cap asks for it (#784, ``_respace``). Where that
  cannot be done either, a pole that was filled in, or one whose neighbours stay within the cap without it, is dropped; else it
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
    HV_03_JUNCTION_LEFT,
    HV_03_JUNCTION_RIGHT,
    HV_03_POLE_END_STEP_DOWN,
    HV_03_POLE_JUNCTION,
    HV_03_STEP_DOWN_LV,
    KIOSK,
    KIOSK_HV_OUT,
    KIOSK_LV,
    LV_01_POLE_JUNCTION,
    MINOR_LINE_SPAN_SPLIT_M,
    NATIONAL_CROSS_DEG,
    NATIONAL_CROSS_SAMPLES,
    NATIONAL_CROSS_WINDOW_M,
    NATIONAL_GAP_BUFFER_BY_SOURCE,
    NATIONAL_GAP_BUFFER_M,
    NATIONAL_JOIN_M,
    NATIONAL_POLE_STEP_M,
    NATIONAL_MIN_M,
    SHARED_POLE_M,
    STATION_110KV,
    STATION_CLEAR_M,
    STATION_SHARED_MAX_DEG,
    STEP_DOWN_SNAP_M,
    SUBSTATION_NODE_SNAP_M,
    SUBSTATION_SNAP_M,
    SUBSTATION_VALUE,
    TRANSFORMER_VALUE,
    RESPACE_MIN_SPAN_SHARE,
    RESPACE_NEIGHBOURS,
    RESPACE_STEP_M,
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
    # A substation's kiosk or 110 kV yard (#369): its prefab and yaw are set
    # where it is placed, and the lines' last poles turn toward ``aim``
    # (the point the wires come to) rather than toward its origin.
    station: bool = False
    aim: Optional[tuple] = None


@dataclass
class _Piece:
    family: PowerFamily
    cables: int
    coords: list
    supports: list           # per vertex: a mapped support
    poles: list = field(default_factory=list)
    breaks: set = field(default_factory=set)   # id() of the poles after which no wire runs
    shifted: bool = False    # a pole was moved off the line (#370): clear along the poles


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


def _merge(ways: list, stop=None) -> list:
    """Chains of ways meeting end to end (only where exactly two ends meet,
    so a junction stays a junction, and not where ``stop(x, z)`` holds: two
    lines ending at a substation end there): ``[(coords, supports)]``."""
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
            if len(at[end_key]) != 2 or not nxt or (stop is not None and stop(*coords[-1])):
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


class _National:
    """Where the national lines are (#370): a pole standing on one, and on
    no OSM line, may move as far as its source's buffer to get off blocked
    ground."""

    def __init__(self, ways):
        from shapely.geometry import LineString
        from shapely.strtree import STRtree

        nat, osm = [], []
        for props, pts, _ in ways:
            if len(pts) < 2:
                continue
            g = LineString(pts)
            if _is_national(props):
                src = props.get("national_source")
                nat.append((g, NATIONAL_GAP_BUFFER_BY_SOURCE.get(src, NATIONAL_GAP_BUFFER_M)))
            else:
                osm.append(g)
        self.nat = nat
        self._n = STRtree([g for g, _ in nat]) if nat else None
        self._o = STRtree(osm) if osm else None

    def radius(self, x: float, z: float) -> float:
        if self._n is None:
            return 0.0
        from shapely.geometry import Point

        pt = Point(x, z)
        if self._o is not None and len(self._o.query(pt, predicate="dwithin", distance=0.5)):
            return 0.0
        hits = self._n.query(pt, predicate="dwithin", distance=0.5)
        return max((self.nat[int(k)][1] for k in hits), default=0.0)


def _move_far(piece: _Piece, line: "_Line", out: list, i: int, lo: float, hi: float,
              radius: float, blocked: _Blocked) -> bool:
    """Move pole ``out[i]`` of a national line to the nearest free point
    within ``radius`` along or across the line, keeping both its spans
    within the family's cap."""
    p = out[i]
    fam = piece.family
    prev = out[i - 1] if i > 0 else None
    nxt = out[i + 1] if i + 1 < len(out) else None
    step = NATIONAL_POLE_STEP_M
    n = int(radius // step)
    cands = []
    for a in range(-n, n + 1):
        s = p.s + a * step
        if not lo <= s <= hi:
            continue
        x0, z0 = line.at(s)
        (ax, az), (bx, bz) = line.at(s - 1.0), line.at(s + 1.0)
        t = math.hypot(bx - ax, bz - az)
        if t <= 0:
            continue
        nx, nz = -(bz - az) / t, (bx - ax) / t
        for b in range(-n, n + 1):
            d = math.hypot(a, b) * step
            if d <= radius:
                cands.append((d, b, s, x0 + nx * b * step, z0 + nz * b * step))
    cands.sort(key=lambda c: c[0])
    for _, b, s, x, z in cands:
        if blocked.blocked(x, z):
            continue
        if prev is not None and math.dist((prev.x, prev.z), (x, z)) > fam.max_span_m:
            continue
        if nxt is not None and math.dist((nxt.x, nxt.z), (x, z)) > fam.max_span_m:
            continue
        p.x, p.z, p.s = x, z, s
        if b:
            piece.shifted = True
        return True
    return False


def _respace(piece: _Piece, line: "_Line", out: list, i: int, blocked: _Blocked) -> bool:
    """Set the added pole ``out[i]`` and up to ``RESPACE_NEIGHBOURS`` added
    neighbours on each side again (#784), on free ground between the two
    poles that stay, every span within the family's cap. As many poles, moved
    as little as possible (least squares); one more where that cannot be done.
    ``False``, and nothing changed, when neither can."""
    import numpy as np

    fam = piece.family
    first = last = i
    while first > 1 and i - first < RESPACE_NEIGHBOURS and out[first - 1].filled:
        first -= 1
    while last < len(out) - 2 and last - i < RESPACE_NEIGHBOURS and out[last + 1].filled:
        last += 1
    if any(id(p) in piece.breaks for p in out[first - 1:last + 1]):
        return False
    s0, s1 = out[first - 1].s, out[last + 1].s
    least, cap = fam.vanilla_span_m * RESPACE_MIN_SPAN_SHARE, fam.max_span_m
    old = [p.s for p in out[first:last + 1]]
    grid = np.union1d(np.arange(s0 + least, s1 - least, RESPACE_STEP_M), old)
    s = np.array([v for v in grid if not blocked.blocked(*line.at(float(v)))])
    if not len(s):
        return False
    n = len(old) + 2
    for want in (old, [s0 + (s1 - s0) * k / n for k in range(1, n)]):
        # cost[m]: the least cost of the poles so far, the latest at s[m].
        cost = np.where((s - s0 >= least) & (s - s0 <= cap), (s - want[0]) ** 2, np.inf)
        back = []
        for target in want[1:]:
            lo, hi = np.searchsorted(s, s - cap - 1e-9), np.searchsorted(s, s - least, side="right")
            best = np.array([a + int(np.argmin(cost[a:b])) if b > a else -1 for a, b in zip(lo, hi)])
            cost = np.where(best >= 0, cost[best], np.inf) + (s - target) ** 2
            back.append(best)
        cost = np.where((s1 - s >= least) & (s1 - s <= cap), cost, np.inf)
        m = int(np.argmin(cost))
        if not np.isfinite(cost[m]):
            continue
        chosen = [m]
        for best in reversed(back):
            chosen.append(int(best[chosen[-1]]))
        out[first:last + 1] = [
            _Pole(*line.at(float(s[k])), float(s[k]), mapped=False, filled=True) for k in reversed(chosen)]
        return True
    return False


def _keep_off(piece: _Piece, poles: list[_Pole], blocked: _Blocked, stats: dict,
              national: Optional[_National] = None) -> list[_Pole]:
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
        if inner and p.filled and _respace(piece, line, out, i, blocked):
            stats["moved"] += 1
            i += 1
            continue
        if inner and out[i + 1].s - out[i - 1].s <= fam.max_span_m:
            stats["dropped"] += 1
            out.pop(i)
            continue
        radius = national.radius(p.x, p.z) if national is not None else 0.0
        if radius > 0 and _move_far(piece, line, out, i, lo, hi, radius, blocked):
            stats["moved"] += 1
            i += 1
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

    def at(q: _Pole):
        return q.aim if q.aim is not None else (q.x, q.z)

    for i, p in enumerate(poles):
        if p.station:
            continue
        here = (p.x, p.z)
        prev = at(poles[i - 1]) if i > 0 else None
        nxt = at(poles[i + 1]) if i + 1 < n else None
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


def _slots(p: _Pole, count: int, group=None) -> list[tuple[float, float, float]]:
    """World positions (x, absolute y, z) of the first ``count`` slots of
    ``group`` (local slots; default: the prefab's main group)."""
    out = []
    for sx, sy, sz in (group if group is not None else p.prefab.slots)[:count]:
        wx, wz = _rot(p.yaw, sx, sz)
        out.append((p.x + wx, p.ground + sy, p.z + wz))
    return out


def _wire(a: _Pole, b: _Pole, count: int, group_a=None, group_b=None) -> Optional[dict]:
    """One span: slot i to slot i, or reversed when that is shorter. A
    junction, step-down or kiosk gives the slot group facing this span."""
    sa = _slots(a, count, group_a)
    sb = _slots(b, count, group_b)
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


# ---------------------------------------------------------------------------
# Step 2 (#369): substations, step-downs and junctions
# ---------------------------------------------------------------------------

def _local_stations(features, transformer):
    """``(substations, transformers)`` in terrain metres: shapely geometries
    (a fence polygon or a point) and transformer points."""
    import numpy as np
    from shapely.geometry import Point, Polygon

    subs, trafos = [], []
    for f in (features or {}).get("features") or []:
        props = f.get("properties") or {}
        power = props.get("power", "")
        if power not in (SUBSTATION_VALUE, TRANSFORMER_VALUE):
            continue
        geom = f.get("geometry") or {}
        if geom.get("type") == "Point":
            lon, lat = geom.get("coordinates")[:2]
            x, z = transformer.wgs84_to_local_arrays(np.array([lon]), np.array([lat]))
            g = Point(float(np.asarray(x)[0]), float(np.asarray(z)[0]))
        elif geom.get("type") == "Polygon" and power == SUBSTATION_VALUE:
            ring = np.asarray([p[:2] for p in geom["coordinates"][0]], dtype=np.float64)
            x, z = transformer.wgs84_to_local_arrays(ring[:, 0], ring[:, 1])
            g = Polygon(list(zip(np.asarray(x, dtype=float).tolist(), np.asarray(z, dtype=float).tolist())))
            if not g.is_valid:
                g = g.buffer(0)
            if g.is_empty:
                continue
        else:
            continue
        (subs if power == SUBSTATION_VALUE else trafos).append(g)
    return subs, trafos


def _substation_at(x: float, z: float, subs) -> Optional[int]:
    """The substation a line end at (x, z) ends at, or ``None``."""
    from shapely.geometry import Point

    pt = Point(x, z)
    best, best_d = None, float("inf")
    for i, g in enumerate(subs):
        d = g.distance(pt)
        limit = SUBSTATION_NODE_SNAP_M if g.geom_type == "Point" else SUBSTATION_SNAP_M
        if d <= limit and d < best_d:
            best, best_d = i, d
    return best


def _footprint(prefab: PolePrefab, x: float, z: float, yaw: float, grow: float = 0.0):
    """A prefab's measured ground rectangle, turned and placed (shapely)."""
    from shapely.geometry import Polygon

    (x0, _, z0), (x1, _, z1) = prefab.bounds_min, prefab.bounds_max
    corners = [(x0 - grow, z0 - grow), (x1 + grow, z0 - grow), (x1 + grow, z1 + grow), (x0 - grow, z1 + grow)]
    return Polygon([(x + dx, z + dz) for dx, dz in (_rot(yaw, cx, cz) for cx, cz in corners)])


def _face_point(prefab: PolePrefab, group) -> tuple[float, float]:
    """The local (x, z) middle of a slot group: where its wires arrive."""
    return (sum(s[0] for s in group) / len(group), sum(s[2] for s in group) / len(group))


def _new_station(prefab: PolePrefab, end: tuple, back: tuple, heights) -> _Pole:
    """A kiosk or 110 kV yard placed so that its in-face is on the line's end
    point and faces the line. The kiosk's in-face is its +Z, the yard's
    gantry its -Z."""
    fx, fz = _face_point(prefab, prefab.slots)
    yaw = _heading(end, back) if fz > 0 else _heading(back, end)
    dx, dz = _rot(yaw, fx, fz)
    p = _Pole(end[0] - dx, end[1] - dz, 0.0, mapped=False, station=True, aim=end)
    p.prefab, p.yaw = prefab, yaw
    p.ground = _ground(heights, p.x, p.z)
    return p


def _approach_ok(st: _Pole, back: tuple) -> bool:
    """Does a line coming from ``back`` reach the station's in-face within
    ``STATION_SHARED_MAX_DEG`` of the way it faces?"""
    fx, fz = _face_point(st.prefab, st.prefab.slots)
    out = _rot(st.yaw, 0.0, 1.0 if fz > 0 else -1.0)
    come = _unit(st.aim, back)
    cos = max(-1.0, min(1.0, out[0] * come[0] + out[1] * come[1]))
    return math.degrees(math.acos(cos)) <= STATION_SHARED_MAX_DEG


def _fit_station(prefab: PolePrefab, fence, toward: tuple, heights) -> Optional[_Pole]:
    """The station laid inside a substation's fence: its depth along the
    fence's long axis, centred on it, the in-face at the end toward
    ``toward`` (the line's end)."""
    rect = fence.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    c = list(rect.exterior.coords)
    e1 = (c[1][0] - c[0][0], c[1][1] - c[0][1])
    e2 = (c[2][0] - c[1][0], c[2][1] - c[1][1])
    ax = e1 if math.hypot(*e1) >= math.hypot(*e2) else e2
    n = math.hypot(*ax)
    if n < 1e-6:
        return None
    u = (ax[0] / n, ax[1] / n)
    mid = fence.centroid
    if u[0] * (toward[0] - mid.x) + u[1] * (toward[1] - mid.y) < 0:
        u = (-u[0], -u[1])
    fx, fz = _face_point(prefab, prefab.slots)
    # The in-face's local Z (+ for the kiosk, - for the yard) points along u.
    yaw = math.degrees(math.atan2(u[0], u[1])) % 360.0
    if fz < 0:
        yaw = (yaw + 180.0) % 360.0
    (x0, _, z0), (x1, _, z1) = prefab.bounds_min, prefab.bounds_max
    cx, cz = _rot(yaw, (x0 + x1) / 2.0, (z0 + z1) / 2.0)
    p = _Pole(mid.x - cx, mid.y - cz, 0.0, mapped=False, station=True)
    p.prefab, p.yaw = prefab, yaw
    ax_, az_ = _rot(yaw, fx, fz)
    p.aim = (p.x + ax_, p.z + az_)
    p.ground = _ground(heights, p.x, p.z)
    return p


def _end_at_station(piece: _Piece, first: bool, sub: int, stations: dict, heights,
                    blocked: "_Blocked", stats: dict, fence=None) -> None:
    """End a line at its substation: the first line of a class there places
    the station (the 110 kV yard for a transmission line, the kiosk for a
    distribution line); a later one reaches the same in-face when it comes in
    from that side. Poles inside the station are dropped either way."""
    poles = piece.poles
    end = poles[0] if first else poles[-1]
    line = _Line(piece.coords)
    s_back = end.s + 30.0 if first else end.s - 30.0
    back = line.at(s_back)
    if math.dist(back, (end.x, end.z)) < 1.0:
        return
    fam = piece.family
    kind = STATION_110KV if fam.key in TRANSMISSION else KIOSK if fam.key == "distribution" else None
    if kind is None:
        return
    st = stations.get(sub)
    joined = False
    if st is None:
        # Inside the fence first (the line comes in within the shared angle),
        # else with its in-face on the line's end.
        tries = []
        if fence is not None and fence.geom_type == "Polygon":
            fit = _fit_station(kind, fence, (end.x, end.z), heights)
            if fit is not None and _approach_ok(fit, back):
                tries.append(fit)
        tries.append(_new_station(kind, (end.x, end.z), back, heights))
        st = next((t for t in tries
                   if blocked._k is None
                   or not len(blocked._k.query(_footprint(kind, t.x, t.z, t.yaw), predicate="intersects"))),
                  None)
        if st is None:
            stats["substations"]["blocked"] += 1
            return
        stations[sub] = st
        stats["substations"]["stations_110kv" if kind is STATION_110KV else "kiosks"] += 1
        joined = True
    elif st.prefab is kind and _approach_ok(st, back):
        joined = True
    # Drop this line's poles inside the station (an OSM portal in the yard).
    fp = _footprint(st.prefab, st.x, st.z, st.yaw, STATION_CLEAR_M)
    from shapely.geometry import Point

    inner = poles[1:] if first else poles[:-1]
    keep = [q for q in inner if not fp.contains(Point(q.x, q.z))]
    if joined:
        piece.poles = ([st] + keep) if first else (keep + [st])
        stats["substations"]["lines_connected"] += 1
    else:
        # The line ends on its own pole outside the station.
        piece.poles = keep if len(keep) >= 2 else poles


def _step_downs(placed: list, removed: set, family_of: dict, conn: dict, groups: dict,
                pieces: list, blocked: "_Blocked", stats: dict) -> None:
    """Where a low-voltage line ends at a distribution pole (or at a
    substation's kiosk), the LV wire leaves from that pole's LV slot: a
    distribution end pole becomes ``HV_03_pole_end_step_down``, a pole the
    distribution line passes becomes the kiosk; elsewhere the LV line keeps its
    own end pole (``step_downs.skipped``)."""
    def dist_nbrs(pid):
        return [n for n, f in conn[pid] if f == "distribution"]

    for qi, q in enumerate(placed):
        if qi in removed or q.station or family_of.get(qi) != "lv":
            continue
        lv_nbrs = [n for n, f in conn[qi] if f == "lv"]
        if len(set(lv_nbrs)) != 1:
            continue
        near = [di for di, d in enumerate(placed)
                if di not in removed and di != qi
                and (family_of.get(di) == "distribution" or (d.station and d.prefab is KIOSK))
                and math.dist((d.x, d.z), (q.x, q.z)) <= STEP_DOWN_SNAP_M
                + (math.dist((0, 0), _face_point(KIOSK, KIOSK_LV)) if d.station else 0.0)]
        if not near:
            continue
        di = min(near, key=lambda k: math.dist((placed[k].x, placed[k].z), (q.x, q.z)))
        d = placed[di]
        nd = list(dict.fromkeys(dist_nbrs(di)))
        if d.station:
            lv_group, kind = KIOSK_LV, "substation"
        elif len(nd) == 1:
            d.prefab = HV_03_POLE_END_STEP_DOWN
            lv_group, kind = HV_03_STEP_DOWN_LV, "end_pole"
        elif len(nd) == 2:
            a, b = nd
            # The kiosk's +Z (HV in) faces one neighbour, its -Z (HV out) the other.
            yaw = _heading((d.x, d.z), (placed[a].x, placed[a].z))
            if blocked._k is not None and len(blocked._k.query(_footprint(KIOSK, d.x, d.z, yaw),
                                                               predicate="intersects")):
                stats["step_downs"]["skipped"] += 1
                continue
            d.prefab, d.yaw = KIOSK, yaw
            groups[(di, b)] = KIOSK_HV_OUT
            lv_group, kind = KIOSK_LV, "kiosk"
        else:
            stats["step_downs"]["skipped"] += 1
            continue
        # The LV line's end pole goes; its wire leaves from d's LV slot.
        removed.add(qi)
        for piece in pieces:
            for p in piece.poles:
                if p.id == qi:
                    p.id = di
        for n in lv_nbrs:
            groups[(di, n)] = lv_group
            conn[n] = [(di if m == qi else m, f) for m, f in conn[n]]
            conn[di].append((n, "lv"))
        stats["step_downs"][kind] += 1


def _junctions(placed: list, removed: set, family_of: dict, conn: dict, groups: dict,
               stats: dict) -> None:
    """Where three or more lines of a family meet at one pole, that pole is
    the family's junction pole. For distribution the two most opposite
    directions pass through (local Z), the others leave from the side groups;
    a low-voltage junction takes every wire on its one slot. Transmission
    keeps its normal pole, as Bohemia's generators do."""
    for pid, p in enumerate(placed):
        fam = family_of.get(pid)
        if pid in removed or p.station or fam not in ("distribution", "lv"):
            continue
        if p.prefab in (KIOSK, HV_03_POLE_END_STEP_DOWN):
            continue
        nbrs = list(dict.fromkeys(n for n, f in conn[pid] if f == fam))
        if len(nbrs) < 3:
            continue
        stats["junctions"][fam] += 1
        if fam == "lv":
            p.prefab = LV_01_POLE_JUNCTION
            continue
        here = (p.x, p.z)
        dirs = {n: _unit(here, (placed[n].x, placed[n].z)) for n in nbrs}
        i, j = min(((a, b) for k, a in enumerate(nbrs) for b in nbrs[k + 1:]),
                   key=lambda ab: dirs[ab[0]][0] * dirs[ab[1]][0] + dirs[ab[0]][1] * dirs[ab[1]][1])
        bx, bz = dirs[j][0] - dirs[i][0], dirs[j][1] - dirs[i][1]
        p.prefab = HV_03_POLE_JUNCTION
        p.yaw = math.degrees(math.atan2(bx, bz)) % 360.0
        c, s = math.cos(math.radians(p.yaw)), math.sin(math.radians(p.yaw))
        for n in nbrs:
            if n in (i, j):
                continue
            dx, dz = dirs[n]
            local_x = dx * c - dz * s
            groups[(pid, n)] = HV_03_JUNCTION_RIGHT if local_x >= 0 else HV_03_JUNCTION_LEFT


def _is_national(props: dict) -> bool:
    return bool(props.get("national_source"))


def _crossing(piece, near_lines) -> bool:
    """A piece of a national line inside the buffer that crosses the kept
    line instead of running along it: its direction differs from the kept
    line's by more than ``NATIONAL_CROSS_DEG``.

    Judged where the two lines are, at ``NATIONAL_CROSS_SAMPLES`` along the
    piece, each over ``NATIONAL_CROSS_WINDOW_M`` either way on both lines;
    it crosses when most of them say so. Not from the piece's first point
    to its last (#674): a piece that follows the kept line round a bend
    has a chord that points somewhere else, and was kept whole as a second
    line a few metres beside the mapped one. More than one place, because
    one alone can fall on a corner the two lines turn a few metres apart."""
    length = piece.length
    if length < 1e-6:
        return False
    w = NATIONAL_CROSS_WINDOW_M
    votes = 0
    for share in NATIONAL_CROSS_SAMPLES:
        s = length * share
        p0 = piece.interpolate(max(0.0, s - w))
        p1 = piece.interpolate(min(length, s + w))
        at = piece.interpolate(s)
        best = min(near_lines, key=lambda g: g.distance(at))
        t = best.project(at)
        a = best.interpolate(max(0.0, t - w))
        c = best.interpolate(min(best.length, t + w))
        if p0.distance(p1) < 1e-6 or a.distance(c) < 1e-6:
            continue
        d1 = math.atan2(p1.y - p0.y, p1.x - p0.x)
        d2 = math.atan2(c.y - a.y, c.x - a.x)
        diff = abs((d1 - d2 + math.pi / 2) % math.pi - math.pi / 2)
        votes += math.degrees(diff) > NATIONAL_CROSS_DEG
    return votes * 2 > len(NATIONAL_CROSS_SAMPLES)


def _gap_fill(ways: list, stats: dict, bounds=None) -> list:
    """OSM wins (#370). A national way (``national_source`` set) is cut away
    where it runs within ``NATIONAL_GAP_BUFFER_M`` of an OSM power line, or of
    a national line already kept (NVE stores some lines twice, once per
    circuit); longest line first. Where it only crosses a kept line it is
    left whole. Pieces shorter than ``NATIONAL_MIN_M`` are dropped. A cut end
    within ``NATIONAL_JOIN_M`` (plus however much the source's buffer exceeds
    the default) of a kept line's end is carried on to that end,
    so the piece continues the line it was cut from; any other cut end stays
    where it is."""
    from shapely.geometry import LineString, Point
    from shapely.ops import substring, unary_union

    osm = [w for w in ways if not _is_national(w[0])]
    national = [w for w in ways if _is_national(w[0]) and len(w[1]) >= 2]
    if not national:
        return ways
    if bounds is not None:
        # A national source answers with whole lines: only the map counts.
        from shapely.geometry import box

        area = box(0.0, 0.0, float(bounds[0]), float(bounds[1]))
        clipped = []
        for props, pts, sups in national:
            sup_at = {(round(x, 2), round(z, 2)): bool(sp) for (x, z), sp in zip(pts, sups)}
            inside = LineString(pts).intersection(area)
            for g in getattr(inside, "geoms", [inside]):
                if g.geom_type == "LineString" and not g.is_empty and g.length > 0:
                    c = [tuple(v) for v in g.coords]
                    clipped.append((props, c, [sup_at.get((round(x, 2), round(z, 2)), False) for x, z in c]))
        national = clipped
        if not national:
            return osm
    nat = stats["national"]
    kept = [(LineString(pts), True) for _, pts, _ in osm if len(pts) >= 2]   # (line, is_osm)
    out = list(osm)
    for props, pts, sups in sorted(national, key=lambda w: -LineString(w[1]).length):
        src = props.get("national_source")
        by = nat.setdefault(src, {"ways": 0, "km": 0.0, "km_filled": 0.0,
                                  "km_osm_has": 0.0, "km_duplicate": 0.0})
        line = LineString(pts)
        by["ways"] += 1
        by["km"] += line.length / 1000.0
        x0, z0, x1, z1 = line.bounds
        m = NATIONAL_GAP_BUFFER_BY_SOURCE.get(src, NATIONAL_GAP_BUFFER_M)
        # A cut end lies m from the kept line, so the join reaches as much
        # further as this source's buffer is wider than the default.
        join = NATIONAL_JOIN_M + (m - NATIONAL_GAP_BUFFER_M)
        near = [(g, o) for g, o in kept
                if g.bounds[0] <= x1 + m and g.bounds[2] >= x0 - m
                and g.bounds[1] <= z1 + m and g.bounds[3] >= z0 - m]
        cuts = []            # (s0, s1, is_osm) along the line
        if near:
            zone = unary_union([g for g, _ in near]).buffer(m)
            inside = line.intersection(zone)
            for piece in getattr(inside, "geoms", [inside]):
                if piece.is_empty or piece.geom_type != "LineString" or piece.length < 1e-6:
                    continue
                if _crossing(piece, [g for g, _ in near]):
                    continue
                mid = piece.interpolate(0.5, normalized=True)
                by_osm = min(near, key=lambda go: go[0].distance(mid))[1]
                s0 = line.project(Point(piece.coords[0]))
                s1 = line.project(Point(piece.coords[-1]))
                cuts.append((min(s0, s1), max(s0, s1), by_osm))
        cuts.sort()
        spans, at = [], 0.0
        for s0, s1, _ in cuts:
            if s0 > at:
                spans.append((at, s0))
            at = max(at, s1)
        if at < line.length:
            spans.append((at, line.length))
        sup_at = {(round(x, 2), round(z, 2)): bool(sp) for (x, z), sp in zip(pts, sups)}
        ends = [pt for g, _ in kept for pt in (g.coords[0], g.coords[-1])]
        filled = 0.0
        for s0, s1 in spans:
            g = substring(line, s0, s1)
            if g.geom_type != "LineString" or g.length < NATIONAL_MIN_M:
                continue
            coords = [tuple(c) for c in g.coords]
            psups = [sup_at.get((round(x, 2), round(z, 2)), False) for x, z in coords]
            for first, cut_end in ((True, s0 > 1e-6), (False, s1 < line.length - 1e-6)):
                if not cut_end:
                    continue  # the line's own end
                end = coords[0] if first else coords[-1]
                to = min(ends, key=lambda e: math.dist(e, end), default=None)
                if to is not None and math.dist(to, end) <= join:
                    if first:
                        coords.insert(0, tuple(to))
                        psups.insert(0, False)
                    else:
                        coords.append(tuple(to))
                        psups.append(False)
            piece = LineString(coords)
            filled += piece.length
            kept.append((piece, False))
            out.append((dict(props), coords, psups))
        by["km_filled"] += filled / 1000.0
        by["km_osm_has"] += sum(s1 - s0 for s0, s1, o in cuts if o) / 1000.0
        by["km_duplicate"] += sum(s1 - s0 for s0, s1, o in cuts if not o) / 1000.0
    for by in nat.values():
        for k in ("km", "km_filled", "km_osm_has", "km_duplicate"):
            by[k] = round(by[k], 2)
    return out


def _empty_stats() -> dict:
    return {
        "lines": 0,
        "km": {"transmission": 0.0, "distribution": 0.0, "lv": 0.0},
        "by_family": {},
        "placed": 0, "from_osm": 0, "filled": 0, "moved": 0, "dropped": 0,
        "blocked_kept": 0, "clearance_poles": 0, "shared": 0,
        "spans": 0, "cables": 0, "longest_span_m": 0.0,
        "gaps": {"water": 0, "ground_clearance": 0, "too_long": 0},
        "substations": {"mapped": 0, "stations_110kv": 0, "kiosks": 0,
                        "lines_connected": 0, "blocked": 0},
        "transformers_mapped": 0,
        "junctions": {"distribution": 0, "lv": 0},
        "step_downs": {"end_pole": 0, "kiosk": 0, "substation": 0, "skipped": 0},
        # Step 3 (#370): per national source, what it had and what it filled.
        "national": {},
    }


def _way_family(props: dict, pts, sups) -> tuple[str, int]:
    """``family_for`` one way, from the spacing of its mapped supports."""
    spacing = []
    last = None
    for p, s in zip(pts, sups):
        if s:
            if last is not None:
                spacing.append(math.dist(p, last))
            last = p
    return family_for(props, _median(spacing))


def mapped_corridors(features, transformer, bounds=None) -> list[tuple[list, float, str]]:
    """The corridors of the mapped lines, before any pole is planned (#636):
    ``(coords, half_width_m, family key)`` per way, terrain metres. What the
    surface masks paint as the corridor's floor; they are made before the
    poles are placed.

    The cut made later (``plan_power``'s corridors) follows these lines but
    for three cases: a national line whose pole was moved sideways off it
    (the cut follows the poles there), a piece too short to carry two poles
    (no cut) and an invented feeder (no mapped line)."""
    ways = _gap_fill(_local_ways(features, transformer), _empty_stats(), bounds)
    out = []
    for props, pts, sups in ways:
        key, _ = _way_family(props, pts, sups)
        half = FAMILIES[key].corridor_half_width_m
        if half > 0 and len(pts) >= 2:
            out.append((list(pts), half, key))
    return out


def plan_power(features, transformer, heights, bounds, keep_out=None, water=None,
               extra_ways=None) -> dict:
    """Poles and wires for the map's power lines.

    ``features``: the ``power`` category (WGS84); ``heights``: the built
    ground (``forest_planter.TerrainHeights``); ``bounds``: (width, depth) of
    the terrain, metres; ``keep_out`` / ``water``: geometries a pole must not
    stand on. Returns ``{"poles", "wires", "corridors", "stats"}``; poles
    carry ``prefab``, ``coords`` (x, ground, z), ``yaw`` and ``family``;
    wires ``coords`` (absolute), ``cables`` (relative), ``material``;
    corridors ``(geometry, half_width_m)`` (a line, or a station's footprint);
    ``corridor_lines`` the lines among them as ``(line, half_width_m, family
    key)`` (#636)."""
    from collections import defaultdict

    stats = _empty_stats()
    ways = _local_ways(features, transformer)
    # Invented feeders (#369, ``services.power_feeders``), already in metres.
    ways += [(dict(p), list(c), list(s)) for p, c, s in (extra_ways or [])]
    ways = _gap_fill(ways, stats, bounds)
    subs, trafos = _local_stations(features, transformer)
    stats["substations"]["mapped"] = len(subs)
    stats["transformers_mapped"] = len(trafos)
    if not ways:
        return {"poles": [], "wires": [], "corridors": [], "stats": stats}
    groups = defaultdict(list)
    for props, pts, sups in ways:
        key, cables = _way_family(props, pts, sups)
        groups[(key, cables)].append((props, pts, sups))

    blocked = _Blocked(keep_out, water)
    national = _National(ways) if any(_is_national(w[0]) for w in ways) else None
    pieces: list[_Piece] = []
    for (key, cables), members in sorted(groups.items()):
        fam = FAMILIES[key]
        _snap_ends(members)
        stop = (lambda x, z: _substation_at(x, z, subs) is not None) if subs else None
        for coords, sups in _merge(members, stop):
            for pts, sp, cut0, cut1 in _clip(coords, sups, bounds):
                if _Line(pts).length < 1.0:
                    continue
                piece = _Piece(fam, cables, pts, sp)
                poles = _fill(piece, _anchors(piece, cut0, cut1))
                poles = _keep_off(piece, poles, blocked, stats, national)
                if len(poles) < 2:
                    continue
                poles = _clear_spans(piece, poles, heights, blocked, stats)
                piece.poles = poles
                pieces.append(piece)
                stats["lines"] += 1
                km = _Line(pts).length / 1000.0
                band = "transmission" if key in TRANSMISSION else key if key == "lv" else "distribution"
                stats["km"][band] += km
                fb = stats["by_family"].setdefault(key, {"km": 0.0, "poles": 0, "spans": 0})
                fb["km"] += km

    # Lines that end at a substation end at its station (#369): the
    # transmission lines first, so a substation with both gets the yard.
    stations: dict = {}
    if subs:
        rank = {"ehv": 0, "ehv_half": 1, "hv": 2, "distribution": 3, "lv": 4}
        for piece in sorted(pieces, key=lambda pc: rank.get(pc.family.key, 9)):
            for first in (True, False):
                end = piece.poles[0] if first else piece.poles[-1]
                if end.edge or end.station:
                    continue
                sub = _substation_at(end.x, end.z, subs)
                if sub is not None:
                    _end_at_station(piece, first, sub, stations, heights, blocked, stats, subs[sub])
    for piece in pieces:
        _orient(piece, piece.poles)

    # One pole where lines of a family meet (a line ending on another's
    # pole): the first one placed stands, the others' wires reach it.
    placed: list[_Pole] = []
    by_family = defaultdict(list)
    for piece in pieces:
        for p in piece.poles:
            if p.station:
                if p.id < 0:
                    p.id = len(placed)
                    placed.append(p)
                continue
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

    family_of = {}
    for piece in pieces:
        for p in piece.poles:
            if p.id in family_of:
                continue
            family_of[p.id] = piece.family.key

    # Who is wired to whom, then the step-downs and junctions (#369). A
    # junction, step-down or kiosk takes a span on the slot group facing it
    # (``groups[(pole, neighbour)]``).
    conn = defaultdict(list)
    for piece in pieces:
        for a, b in zip(piece.poles, piece.poles[1:]):
            if id(a) in piece.breaks or a.id == b.id:
                continue
            conn[a.id].append((b.id, piece.family.key))
            conn[b.id].append((a.id, piece.family.key))
    groups: dict = {}
    removed: set = set()
    _step_downs(placed, removed, family_of, conn, groups, pieces, blocked, stats)
    _junctions(placed, removed, family_of, conn, groups, stats)

    poles_out = []
    # A pole's index in ``placed`` is its identity: a step-down re-points the
    # LV end pole's ``id`` at the pole that feeds it.
    for idx, p in enumerate(placed):
        if idx in removed:
            continue
        poles_out.append({
            "prefab": p.prefab, "coords": (p.x, p.ground, p.z), "ground": p.ground,
            "yaw": round(p.yaw % 360.0, 3), "family": family_of[idx],
            "mapped": p.mapped, "filled": p.filled, "station": p.station,
        })
        if p.station:
            # A substation's kiosk or yard: counted under ``substations``.
            continue
        stats["placed"] += 1
        stats["from_osm"] += int(p.mapped)
        stats["filled"] += int(p.filled)
        stats["by_family"][family_of[idx]]["poles"] += 1

    wires = []
    corridors = []
    corridor_lines = []
    for piece in pieces:
        fam = piece.family
        if fam.corridor_half_width_m > 0:
            from shapely.geometry import LineString

            # Wires run pole to pole: where a pole left the line, the trees
            # are cleared under the wires.
            path = [(q.x, q.z) for q in piece.poles] if piece.shifted else piece.coords
            corridors.append((LineString(path), fam.corridor_half_width_m))
            # #636: the same line with its family, for what grows under it.
            corridor_lines.append((corridors[-1][0], fam.corridor_half_width_m, fam.key))
    # A station's ground is kept clear of trees too (#369): its footprint,
    # grown by ``STATION_CLEAR_M`` (a cut is a geometry and a buffer).
    for p in placed:
        if p.station:
            corridors.append((_footprint(p.prefab, p.x, p.z, p.yaw), STATION_CLEAR_M))
    for piece in pieces:
        fam = piece.family
        for i, (a, b) in enumerate(zip(piece.poles, piece.poles[1:])):
            if id(a) in piece.breaks or a.id == b.id:
                continue
            a_pole, b_pole = placed[a.id], placed[b.id]
            if math.dist((a_pole.x, a_pole.z), (b_pole.x, b_pole.z)) > MAX_CABLE_LENGTH_M:
                stats["gaps"]["too_long"] += 1
                continue
            w = _wire(a_pole, b_pole, piece.cables,
                      groups.get((a.id, b.id)), groups.get((b.id, a.id)))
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
    return {"poles": poles_out, "wires": wires, "corridors": corridors,
            "corridor_lines": corridor_lines, "stats": stats}
