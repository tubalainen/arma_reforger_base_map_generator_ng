"""
Railway track from Rail Enfusion Redux pieces, laid along OSM main lines
(#355, step 2).

Step 1 (``services.railways``, ``road_bed``) grades a bed under every
railway. This module chains RER's rigid pieces (25/40 m straights, 5 and
10 degree curves, config/rail_track.py) along the main lines and seats them
on that bed. The mod's own generator is not used: it rebuilds its children
greedily and lands metres off the line (RAILWAY_PLAN §3.1).

* **Which lines.** ``railway=rail`` without ``service`` (rail_kind
  ``line``), standard gauge. Disused and abandoned lines, light rail and
  narrow gauge keep the bed only. A yard, siding or spur way that leaves a
  main line gets a turnout there and a siding approximately on its line
  (#360, "Turnouts and sidings" below); other yard track keeps the bed only.
* **Chaining.** The main-line ways are joined into continuous lines and cut
  to the terrain. A beam search over the High set keeps the pieces on the
  line (strict joints: every piece starts exactly where the last one
  ended, with the same heading). Straight where the line is straight
  (#376): a curve costs extra where the line does not bend its way, a
  curve the other way from the last costs more, and on a straight stretch
  a straight piece may be trimmed at its start joint by at most 2.5
  degrees instead of a left-right pair of 5 degree curves.
* **Anchors.** Fixed runs the search must place:

  * a **level crossing** is a down ramp, the 25 m piece with road plates
    (only in the low set), and an up ramp, 75 m straight, placed so the
    plates lie on the road;
  * a **bridge** is a run of 40 m bridge spans covering the OSM bridge.
    Each span is straight; on a curve the run bends at the span joints
    (the piers), at most ``RAIL_BRIDGE_MAX_JOINT_DEG`` at each, so it
    follows the line instead of leaving it on a chord (#357).

  Several level-crossing nodes that fit on one plate (a road with a
  cycleway each side) are one anchor. An anchor run that would lie more
  than twice ``RAIL_CHAIN_MAX_ERROR_M`` off the line is not laid: it is a
  gap, not track metres off its bed.

  Anchors too close for a run each share one (#805): plates in a row, or a
  bridge span that runs straight into the plates.

  A run of track that cannot reach an anchor is ended before it and begun
  again after it; the gap is recorded.
* **Tunnels** end the track at the portal, with a gap (portals are a later
  phase).
* **Double track.** A second track closer than ``RAIL_TRACK_MIN_SPACING_M``
  to one already laid gets no pieces there (recorded).
* **Heights.** Every joint is one point at the bed height plus the rail
  height of the pieces meeting there; each piece's height and pitch follow
  from its two joints, so no joint has a step. Over a bridge the joints
  follow the straight deck between the bridge's ends.

Pure functions; the layer text is written by ``EnfusionProjectGenerator``.
"""

from __future__ import annotations

import logging
import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Optional

from config.rail_track import (
    RAIL_BRIDGE_KEY,
    RAIL_BRIDGE_MAX_JOINT_DEG,
    RAIL_CHAIN_BEAM_WIDTH,
    RAIL_CHAIN_KEYS,
    RAIL_CHAIN_MAX_ERROR_M,
    RAIL_CROSSING_KEYS,
    RAIL_PIECES,
    RAIL_TRACK_GAUGE_MM,
    RAIL_TRACK_MIN_LINE_M,
    RAIL_TRACK_MIN_SPACING_M,
    RAIL_MAST,
    RAIL_MAST_DECK_BELOW_RAIL_M,
    RAIL_MAST_MAX_SPACING_M,
    RAIL_MAST_SLOTS,
    RAIL_PORTAL,
    RAIL_WIRE_MAX_OFFSET_M,
    RailPiece,
)
from config.railways import RAIL_KIND_LINE

logger = logging.getLogger(__name__)

# How the written angles turn a piece (measured in Workbench, see
# config/rail_track.py): yaw is the compass bearing of the local +Z, and a
# positive pitch raises the far end. ``angles`` is written "pitch yaw roll".
PITCH_RAISES_END = True

_CROSSING_COVER_M = 3.0      # the plates must cover the road this far either side
_CROSSING_SLACK_M = 8.0      # how far the plates' middle may sit from the road
# On the last stretch before a crossing the beam keeps the best states of every
# station they stand at (#785): the cheapest ones all came along the same row of
# pieces and reached the crossing at one station, with no other place for the plate.
_PLATE_APPROACH_M = 150.0
_BEAM_PER_STATION = 2
# A plate that leaves one of its roads less than this inside its end costs the
# search like track off its line (#785): laid only where no other plate fits,
# because without one the line has a gap there.
_PLATE_EDGE_M = 1.0
_MAX_PLATES = 3             # in a row, for crossings close together (#805)
_JOINED_WINDOW_M = 10.0     # as wide a window as a joined run asks for
_JOINED_MIN = 1.0           # and the narrowest it is tried with
_BRIDGE_MARGIN_M = 2.0       # bridge spans reach this far onto land at each end
_BRIDGE_WINDOW_M = 10.0      # stations a run of spans may start from
# A gap one span covers gets one with this much window (the chain's joints fall
# every 5 m): at 10 m the 27 m gap at Reimegrend got a second span, 40 m of
# bridge on solid ground (#733).
_BRIDGE_ONE_SPAN_WINDOW_M = 8.0
_SAMPLES_PER_PIECE = 5
_MEDIAN_JOINTS = 7           # joints in the running median of the ground (~175 m)
_DIP_M = 0.3                 # a joint further than this off it is spanned
_MAX_PITCH_DEG = 3.0         # steeper (5 %) is not a main line: the piece is left out
# A tunnel's straight grade steeper than this is eased at its two ends
# (#708), each moved at most ``_MOUTH_EASE_M`` (inside the off-ground
# backstop): below the pitch limit, so the pieces' own rail heights leave
# a margin.
_TUNNEL_GRADE_DEG = 2.8
_MOUTH_EASE_M = 0.9
_EDGE_M = 5.0                # the track keeps this far inside the terrain
_DONE_SLACK_M = 5.0
_LINE_END_M = 0.5           # a piece may end this far past the line's end
_DEAD_END_SKIP_M = 20.0      # where no piece can carry on, restart this far on
_BEAM_PER_ANCHOR = 10        # beam states kept for each anchor index, whatever their cost
# A pier kink costs like this many metres of error per degree, so the beam
# arrives at a bridge already turned along it: the kinks stay small.
_KINK_COST_M = 1.0
_MISSED_FAR_M = 60.0         # a beam that dies further than this before an anchor did not miss it
# Straight where the line is straight (#376). RER's curves turn in whole
# 5 degree steps, so after a curve the track's heading is up to 2.5 degrees
# off a straight line that follows it, and a beam that only scores the
# distance to the line corrected that with left/right/left curves: on
# SE_60N_13E 19 reversals per km. Three terms stop it:
# * a curve piece where the line under it does not bend its way (by
#   ``_BEND_MIN_DEG``, headings taken over ``_TURN_SPAN_M`` so OSM's
#   digitising noise is no bend) costs the square of its turn;
# * a curve that turns the other way from the last one costs extra;
# * on a straight stretch a straight piece may be trimmed at its start
#   joint by at most ``_TRIM_MAX_DEG`` (half the smallest curve) towards
#   the line, like a bridge pier kink, instead of a pair of curves.
_TURN_SPAN_M = 30.0
_TURN_COST = 2.0             # per degree squared of curve where the line does not bend
_BEND_MIN_DEG = 0.25         # the line bends under a piece (~R 3 km on 25 m)
_REVERSAL_COST = 40.0        # a curve the other way from the last
_TRIM_MAX_DEG = 2.5
_TRIM_COST = 1.0             # per degree squared of trim
_TRIM_REACH_M = 100.0        # a trim aims at the line this far ahead
_STRAIGHT_DEG = 1.0          # the line turns less than this over the reach: straight
_OFF_LINE_COST = 1000.0      # a plain piece further off the line than the limit
# Underpasses. A road or stream that crosses under a main line without a
# bridge tag on the rail keeps its own level bed, so the built bed has a
# notch there (Lillehammer: Moavegen 3.3 m, a cycleway in a tunnel). A
# stretch of the line where the ground is this far below its running
# median, and no wider than a bridge needs, gets a bridge run like an OSM
# bridge.
_NOTCH_M = 1.0
_NOTCH_MEDIAN_M = 61.0       # running-median window along the line
_NOTCH_MIN_M = 2.0           # narrower is a cell of noise, spanned anyway
_NOTCH_MAX_M = 30.0          # wider is a valley the bed already follows
# The backstop: a piece whose base is further than this off the built
# ground along this much of its length is not written (a gap instead).
_OFF_GROUND_M = 1.0
_OFF_GROUND_RUN_M = 3.0


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _rot(yaw_deg: float, x: float, z: float) -> tuple[float, float]:
    """A local (x, z) turned by a compass yaw (the local +Z to the bearing)."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return x * c + z * s, -x * s + z * c


def step(pos: tuple[float, float], heading: float, piece: RailPiece):
    """Lay ``piece`` at the joint ``pos``, the line running on at
    ``heading`` there. Returns ``(end, heading at the end, origin, yaw)``:
    the yaw the piece is written with and its origin (x, z).

    The mod's own step (``RER_RailGeneratorEntity``), not a rigid fit of
    start point to end point: the start offset is turned by the incoming
    heading, the piece by that plus ``startRotation``. Checked against the
    chain RER saved in its test world (tests/test_rail_track.py)."""
    yaw = heading + piece.start_rot
    ox, oz = _rot(heading, -piece.start[0], -piece.start[2])
    origin = (pos[0] + ox, pos[1] + oz)
    ex, ez = _rot(yaw, piece.end[0], piece.end[2])
    return (origin[0] + ex, origin[1] + ez), yaw + piece.end_rot, origin, yaw


def arc_points(pos, heading, end, heading_end, k: int = _SAMPLES_PER_PIECE):
    """``k`` points on the circular arc from ``pos`` to ``end`` (the last is
    ``end``)."""
    out = []
    d = math.dist(pos, end)
    turn = math.radians(heading_end - heading)
    # Asked for every piece the chaining search tries: what does not change
    # from one point to the next is worked out once (the same values).
    h0 = math.radians(heading)
    straight = abs(turn) < 1e-9
    half = 0.0 if straight else math.sin(turn / 2.0)
    x0, z0 = pos[0], pos[1]
    sin, cos = math.sin, math.cos
    for i in range(1, k + 1):
        t = i / k
        h = h0 + turn * t / 2.0
        length = d * t if straight else d * sin(turn * t / 2.0) / half
        out.append((x0 + length * sin(h), z0 + length * cos(h)))
    return out


class _Line:
    """A polyline in terrain metres with stations, and a windowed nearest
    point search."""

    def __init__(self, coords):
        import numpy as np

        self.p = np.asarray(coords, dtype=np.float64)
        seg = np.hypot(*np.diff(self.p, axis=0).T)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.cum[-1])
        # ``at`` is asked millions of times while the pieces are chained
        # (23 s of an 8 km export in two np.interp calls per point): plain
        # lists and a bisection give np.interp's answer without its call cost.
        self._cum = self.cum.tolist()
        self._x = self.p[:, 0].tolist()
        self._z = self.p[:, 1].tolist()

    def at(self, s: float) -> tuple[float, float]:
        """The point at station ``s``: np.interp over the stations, to the
        last bit (the same slope-times-offset arithmetic, in the same order)."""
        s = min(max(s, 0.0), self.length)
        cum, xs, zs = self._cum, self._x, self._z
        j = bisect_right(cum, s) - 1
        if j >= len(cum) - 1:
            return xs[-1], zs[-1]
        c0 = cum[j]
        if c0 == s:
            return xs[j], zs[j]
        span, off = cum[j + 1] - c0, s - c0
        x0, z0 = xs[j], zs[j]
        return ((xs[j + 1] - x0) / span) * off + x0, ((zs[j + 1] - z0) / span) * off + z0

    def heading(self, s: float, span: float = 10.0) -> float:
        a, b = self.at(s - span), self.at(s + span)
        return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))

    def nearest(self, pts, s_hint: float, back: float = 60.0, ahead: float = 120.0):
        """``(distances, stations)`` of ``pts`` to the line, searching the
        segments within ``[s_hint - back, s_hint + ahead]``."""
        import numpy as np

        q = np.asarray(pts, dtype=np.float64)
        return self._nearest_xz(q[:, 0], q[:, 1], s_hint, back, ahead)

    def _segments(self):
        """Per segment, what every search of it needs: its start, its vector,
        its squared length (at least 1e-12) and its length along the line.
        Worked out once; a search slices its window out of them."""
        import numpy as np

        seg = self.__dict__.get("_seg")
        if seg is None:
            a, ab = self.p[:-1], self.p[1:] - self.p[:-1]
            seg = self._seg = (
                np.ascontiguousarray(a[:, 0]), np.ascontiguousarray(a[:, 1]),
                np.ascontiguousarray(ab[:, 0]), np.ascontiguousarray(ab[:, 1]),
                np.maximum((ab * ab).sum(1), 1e-12),
                self.cum[1:] - self.cum[:-1],
            )
        return seg

    def _nearest_xz(self, qx, qz, s_hint: float, back: float = 60.0, ahead: float = 120.0):
        """``nearest`` for points given as two arrays. The chaining search
        asks for every piece it tries (1.2 M times on a 16 km map, a dozen
        small array operations each): the segments' own figures are kept, the
        window is found by bisection, and one call takes the points of every
        piece tried from one joint. Each point's arithmetic is what it was:
        the same operations on the same values, one point and one segment at
        a time, so the distances, the segment chosen and the stations are the
        same floats."""
        import numpy as np

        cum = self._cum
        lo = max(bisect_left(cum, s_hint - back) - 1, 0)
        hi = min(bisect_left(cum, s_hint + ahead) + 1, len(cum) - 1)
        ax, az, abx, abz, den, length = self._segments()
        ax, az, abx, abz = ax[lo:hi], az[lo:hi], abx[lo:hi], abz[lo:hi]
        qx, qz = qx[:, None], qz[:, None]
        t = (((qx - ax) * abx + (qz - az) * abz) / den[lo:hi]).clip(0.0, 1.0)
        d = np.hypot(qx - (ax + t * abx), qz - (az + t * abz))
        i = d.argmin(1)
        rows = np.arange(len(i))
        at = lo + i
        return d[rows, i], self.cum[at] + t[rows, i] * length[at]


# ---------------------------------------------------------------------------
# Which lines, and their anchors
# ---------------------------------------------------------------------------

def is_track_way(props: dict) -> bool:
    """A way that gets RER track: a standard-gauge main line."""
    from config import rail_track as cfg

    railway = props.get("railway") or ""
    if railway == "disused" and cfg.RAIL_DISUSED_TRACK == "rer":
        pass                       # the owner's choice for disused lines (#357)
    elif railway != "rail":
        return False
    elif (props.get("rail_kind") or RAIL_KIND_LINE) != RAIL_KIND_LINE or props.get("service"):
        return False
    gauge = str(props.get("gauge") or "").split(";")[0].strip()
    return gauge in ("", str(RAIL_TRACK_GAUGE_MM))


def _structure(props: dict) -> Optional[str]:
    for key in ("tunnel", "bridge"):
        value = str(props.get(key) or "no").lower()
        if value not in ("no", "", "false", "0"):
            return key
    return None


@dataclass
class TrackLine:
    """One continuous main line, in terrain metres."""
    line: object                                   # _Line
    bridges: list = field(default_factory=list)    # [(s0, s1)]
    tunnels: list = field(default_factory=list)    # [(s0, s1)]
    crossings: list = field(default_factory=list)  # [s]
    electrified: list = field(default_factory=list)  # [(s0, s1)] under a contact line
    # The tunnels bored straight mouth to mouth (#680), as spans of ``line``.
    straight: list = field(default_factory=list)
    curved_tunnels: int = 0          # tunnels left on their OSM course


def track_lines(railways: Optional[dict], transformer, crossings_wgs84=()) -> list[TrackLine]:
    """The main lines that get track, joined across bridges and tunnels and
    cut to the terrain, longest first."""
    import numpy as np
    from shapely.geometry import LineString, MultiLineString, box
    from shapely.ops import linemerge

    feats = [f for f in (railways or {}).get("features") or []
             if is_track_way(f.get("properties") or {})
             and (f.get("geometry") or {}).get("type") == "LineString"]
    if not feats:
        return []
    local, structures, wired = [], [], []
    for f in feats:
        c = np.asarray([p[:2] for p in f["geometry"]["coordinates"]], dtype=np.float64)
        x, z = transformer.wgs84_to_local_arrays(c[:, 0], c[:, 1])
        ls = LineString(list(zip(x.tolist(), z.tolist())))
        if ls.length <= 0:
            continue
        local.append(ls)
        kind = _structure(f.get("properties") or {})
        if kind:
            structures.append((kind, ls))
        if str((f.get("properties") or {}).get("electrified") or "").lower() == "contact_line":
            wired.append(ls)
    merged = linemerge(MultiLineString(local)) if len(local) > 1 else local[0]
    parts = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    size = getattr(transformer, "terrain_size_m", None)
    terrain = box(_EDGE_M, _EDGE_M, float(size[0]) - _EDGE_M, float(size[1]) - _EDGE_M) if size else None
    cross_local = []
    for lon, lat in crossings_wgs84 or ():
        cross_local.append(transformer.wgs84_to_local(lon, lat))
    out = []
    for part in parts:
        pieces = [part]
        if terrain is not None:
            clipped = part.intersection(terrain)
            pieces = [g for g in getattr(clipped, "geoms", [clipped]) if g.geom_type == "LineString"]
        for geom in pieces:
            if geom.length < RAIL_TRACK_MIN_LINE_M:
                continue
            line = _Line(list(geom.coords))
            tl = TrackLine(line=line)
            for kind, ls in structures:
                if ls.distance(geom) > 0.5:
                    continue
                a = geom.project(ls.interpolate(0.0))
                b = geom.project(ls.interpolate(ls.length))
                s0, s1 = min(a, b), max(a, b)
                if s1 - s0 <= 0.5:
                    continue
                (tl.tunnels if kind == "tunnel" else tl.bridges).append((s0, s1))
            for ls in wired:
                if ls.distance(geom) > 0.5:
                    continue
                a = geom.project(ls.interpolate(0.0))
                b = geom.project(ls.interpolate(ls.length))
                if abs(b - a) > 0.5:
                    tl.electrified.append((min(a, b), max(a, b)))
            from shapely.geometry import Point
            for x, z in cross_local:
                if geom.distance(Point(x, z)) <= 0.5:
                    tl.crossings.append(float(geom.project(Point(x, z))))
            tl.bridges.sort()
            # A tunnel mapped as several ways is one tunnel: one portal at
            # each of its ends, none where two of its ways meet.
            tl.tunnels = _merged(tl.tunnels, 1.0)
            tl.electrified = _merged(tl.electrified, 1.0)
            tl.crossings.sort()
            out.append(tl)
    out.sort(key=lambda t: -t.line.length)
    return out


# The corner where the line meets a straight bore is rounded with this
# radius (RER's tightest curve, 20 m at 5 degrees, is ~115 m): a kink there
# is more than the 5-degree pieces can follow (Raundalen: 32 degrees).
_BORE_FILLET_R_M = 150.0
_BORE_FILLET_MAX_M = 100.0     # tangent length at most this, and 40 % of the bore
_BORE_FILLET_MIN_DEG = 2.0
# A new gap this close to a straight bore's mouths is that bore's doing.
_BORE_GAP_REACH_M = 300.0


def _bore(a, into, b, out) -> list:
    """The course of a straight bore from mouth ``a`` to mouth ``b``. It goes
    in along ``into`` and comes out along ``out`` (bearings of the line
    outside): a corner of ``_BORE_FILLET_MIN_DEG`` or more is rounded just
    inside the mouth. Rounded across the mouth (until #804) it took the track
    up to 9 m off its bed outside, up the side of the cutting."""
    def ahead(p, bearing, d):
        r = math.radians(bearing)
        return (p[0] + d * math.sin(r), p[1] + d * math.cos(r))

    most = min(_BORE_FILLET_MAX_M, 0.4 * math.dist(a, b))
    ta = tb = 0.0                  # tangent lengths
    for _ in range(8):             # the chord turns as its ends move inside
        p, q = ahead(a, into, ta), ahead(b, out, -tb)
        chord = math.degrees(math.atan2(q[0] - p[0], q[1] - p[1]))
        ta, tb = (0.0 if turn < _BORE_FILLET_MIN_DEG else
                  min(_BORE_FILLET_R_M * math.tan(math.radians(min(turn, 170.0)) / 2.0), most)
                  for turn in (abs(_wrap(chord - into)), abs(_wrap(out - chord))))
    p, q = ahead(a, into, ta), ahead(b, out, -tb)
    chord = math.degrees(math.atan2(q[0] - p[0], q[1] - p[1]))

    def rounded(p0, c, p1, length):
        # A quadratic curve, the corner its control point (tangent to both legs).
        n = max(4, int(length))
        return [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * c[0] + u * u * p1[0],
                 (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * c[1] + u * u * p1[1])
                for u in (k / n for k in range(n + 1))]

    pts = rounded(a, p, ahead(p, chord, ta), ta) if ta else [a]
    return pts + (rounded(ahead(q, chord, -tb), q, b, tb) if tb else [b])


def _straighten_tunnels(tl: TrackLine, only=None) -> None:
    """The bore runs straight from mouth to mouth (#680, owner 2026-12-20):
    inside each tunnel the OSM line is replaced by :func:`_bore`, the chord
    between its two mouths with the corners rounded inside so the pieces can
    follow, and every station on the line (bridges, tunnels, crossings,
    contact line) moved to the new line. Outside the tunnels the line stays
    as it is, on its bed. A tunnel that runs off the line's end keeps its own
    course (it has one mouth)."""
    import numpy as np

    line = tl.line
    tunnels = [(t0, t1) for k, (t0, t1) in enumerate(tl.tunnels)
               if 0.0 < t0 and t1 < line.length and t1 - t0 > 1.0 and (only is None or k in only)]
    if not tunnels:
        return
    pts: list = [line.at(0.0)]
    old, new = [0.0], [0.0]        # the same place on the old line and the new
    prev = 0.0
    for t0, t1 in tunnels:
        keep = (line.cum > prev + 1e-6) & (line.cum < t0 - 1e-6)
        pts.extend(map(tuple, line.p[keep]))
        a, b = line.at(t0), line.at(t1)
        bore = _dedup(_bore(a, line.heading(t0 - 15.0, 15.0), b, line.heading(t1 + 15.0, 15.0)))
        pts.extend(bore)
        old += [t0, t1]
        new.append(new[-1] + t0 - prev)
        new.append(new[-1] + sum(math.dist(p, q) for p, q in zip(bore, bore[1:])))
        prev = t1
    pts.extend(map(tuple, line.p[line.cum > prev + 1e-6]))
    old.append(line.length)
    new.append(new[-1] + line.length - prev)

    def move(st: float) -> float:
        return float(np.interp(st, old, new))

    tl.line = _Line(_dedup(pts))
    tl.straight = [(move(a), move(b)) for a, b in tunnels]
    tl.bridges = [(move(a), move(b)) for a, b in tl.bridges]
    tl.tunnels = [(move(a), move(b)) for a, b in tl.tunnels]
    tl.electrified = [(move(a), move(b)) for a, b in tl.electrified]
    tl.crossings = [move(c) for c in tl.crossings]


def _dedup(pts) -> list:
    clean = [tuple(pts[0])]
    for q in pts[1:]:
        if math.dist(q, clean[-1]) > 1e-3:
            clean.append(tuple(q))
    return clean


def _merged(spans, gap: float) -> list:
    out = []
    for s0, s1 in sorted(spans):
        if out and s0 <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], s1))
        else:
            out.append((s0, s1))
    return out


# ---------------------------------------------------------------------------
# Chaining
# ---------------------------------------------------------------------------

@dataclass
class Placed:
    key: str
    origin: tuple            # (x, z)
    yaw: float
    heading: float           # of the line at the start joint (``step``)
    start: tuple             # (x, z) start joint
    end: tuple               # (x, z) end joint
    s0: float
    s1: float
    error_m: float           # largest distance of the piece's rail from the line
    anchor: Optional[str] = None
    kink_deg: float = 0.0    # turn at the start joint (a bridge span on a curve)
    # A 25 m straight that becomes a turnout once seated (#360): its hand
    # ("L"/"R", seen along the turnout) and whether it faces against the
    # chain (its switch point is then the piece's end joint).
    switch: Optional[str] = None
    switch_reversed: bool = False
    # Any part of it inside a tunnel (#680): seated on the straight grade
    # between the two mouths, not on the hill above.
    tunnel: bool = False


@dataclass
class _Anchor:
    kind: str                # "crossing" | "bridge"
    lo: float                # the search may start the run with its start station in [lo, hi]
    hi: float
    cover: tuple             # the stations the run must cover; nothing else may
    keys: tuple              # pieces of the run, in order
    centre: float = 0.0
    # The stretch each road crossing needs a plate under.
    plates: tuple = ()
    # A run that covers several anchors too close for one each (#805): those,
    # in order. Where it cannot be laid they are placed one by one.
    parts: tuple = ()


def _notches(line: _Line, heights) -> list[tuple[float, float]]:
    """Stretches ``(s0, s1)`` where the built ground on the line drops more
    than ``_NOTCH_M`` below its running median, ``_NOTCH_MIN_M`` to
    ``_NOTCH_MAX_M`` long: something crosses under the line there."""
    import numpy as np

    if line.length < _NOTCH_MEDIAN_M:
        return []
    st = np.arange(0.0, line.length, 1.0)
    x = np.interp(st, line.cum, line.p[:, 0])
    z = np.interp(st, line.cum, line.p[:, 1])
    g = np.asarray(heights.at(x, z), dtype=np.float64)
    if np.isnan(g).all():
        return []
    half = int(_NOTCH_MEDIAN_M // 2)
    pad = np.pad(g, half, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1)
    med = np.nanmedian(win, axis=1)
    low = (med - g) > _NOTCH_M
    out = []
    i = 0
    while i < len(st):
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(st) and low[j + 1]:
            j += 1
        width = st[j] - st[i] + 1.0
        if _NOTCH_MIN_M <= width <= _NOTCH_MAX_M:
            out.append((float(st[i]), float(st[j]) + 1.0))
        i = j + 1
    return out


def add_underpasses(tl: TrackLine, heights) -> int:
    """Add every notch under ``tl`` to its bridges, merged with an OSM
    bridge it touches. Returns how many notches were new."""
    new = 0
    spans = list(tl.bridges)
    for a, b in _notches(tl.line, heights):
        if any(t0 - 5.0 <= b and a <= t1 + 5.0 for t0, t1 in tl.tunnels):
            continue
        if any(abs(c - (a + b) / 2.0) < 15.0 for c in tl.crossings):
            continue
        hit = [k for k, (s0, s1) in enumerate(spans) if a <= s1 + 5.0 and s0 - 5.0 <= b]
        if hit:
            for k in hit:
                s0, s1 = spans[k]
                spans[k] = (min(s0, a), max(s1, b))
        else:
            spans.append((a, b))
            new += 1
    spans.sort()
    merged = []
    for s0, s1 in spans:
        if merged and s0 <= merged[-1][1] + 5.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], s1))
        else:
            merged.append((s0, s1))
    tl.bridges = merged
    return new


def crossing_groups(stations) -> list[list[float]]:
    """Level-crossing stations of one line in groups that one plate
    covers, each with ``_CROSSING_COVER_M`` to spare at both ends."""
    plate = RAIL_PIECES[RAIL_CROSSING_KEYS[1]].length_m
    groups: list[list[float]] = []
    for c in sorted(stations):
        if groups and c - groups[-1][0] + 2 * _CROSSING_COVER_M <= plate:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def _anchors(tl: TrackLine, apart: tuple = ()) -> list[_Anchor]:
    out = []
    bridge = RAIL_PIECES[RAIL_BRIDGE_KEY]
    for s0, s1 in tl.bridges:
        # Long enough that the run may start anywhere in a window of at
        # least ``_BRIDGE_WINDOW_M`` and still cover the bridge with margin.
        n = max(1, math.ceil((s1 - s0 + 2 * _BRIDGE_MARGIN_M + _BRIDGE_WINDOW_M) / bridge.length_m))
        if s1 - s0 + 2 * _BRIDGE_MARGIN_M + _BRIDGE_ONE_SPAN_WINDOW_M <= bridge.length_m:
            n = 1
        run = n * bridge.length_m
        out.append(_Anchor("bridge", s1 + _BRIDGE_MARGIN_M - run, s0 - _BRIDGE_MARGIN_M,
                           (s0, s1), (RAIL_BRIDGE_KEY,) * n, (s0 + s1) / 2.0))
    trio = [RAIL_PIECES[k] for k in RAIL_CROSSING_KEYS]
    to_middle = trio[0].length_m + trio[1].length_m / 2.0
    for group in crossing_groups(tl.crossings):
        # One plate for every node that fits on it (a road and the cycleways
        # beside it): centred on the group, not on its first node, which
        # left the others on the ramps by chance (#357).
        c = (group[0] + group[-1]) / 2.0
        out.append(_Anchor("crossing", c - to_middle - _CROSSING_SLACK_M, c - to_middle + _CROSSING_SLACK_M,
                           (group[0] - _CROSSING_COVER_M, group[-1] + _CROSSING_COVER_M), RAIL_CROSSING_KEYS, c,
                           ((group[0] - _CROSSING_COVER_M, group[-1] + _CROSSING_COVER_M),)))
    out.sort(key=lambda a: a.cover[0])
    # Two anchors closer than a run apart cannot both be placed: one run for
    # both where the pieces allow it (#805; not for those in ``apart``), else
    # the first alone, or the bridge: a road can cross without plates.
    kept = []
    for a in out:
        last = kept[-1] if kept else None
        clash = last is not None and a.lo < last.cover[1] + 5.0
        # The ramps after a crossing run past where a bridge has to start.
        if clash or last is not None and last.lo + sum(RAIL_PIECES[k].length_m for k in last.keys) + 5.0 > a.hi:
            parts = (last.parts or (last,)) + (a,)
            joined = None if any(p in apart for p in parts) else _joined(parts)
            if joined is not None:
                kept[-1] = joined
                continue
            if clash:
                if a.kind == "bridge" and last.kind == "crossing" and not last.parts:
                    kept[-1] = a
                continue
        kept.append(a)
    return kept


def _joined(parts: tuple) -> Optional[_Anchor]:
    """One run over the crossings and bridges ``parts`` (in order along the
    line), or ``None``. Crossings next to each other share a row of plates
    between two ramps. Between a bridge and a plate there is a ramp where it
    fits; nearer than that the span runs straight into the plate, its end let
    down to the plate's rails (``seat``)."""
    from itertools import product

    blocks: list = []                # [kind, first station, last]
    for a in parts:
        s0, s1 = a.cover if a.kind == "bridge" else (a.cover[0] + _CROSSING_COVER_M, a.cover[1] - _CROSSING_COVER_M)
        if blocks and blocks[-1][0] == a.kind:
            if a.kind == "bridge":
                return None
            blocks[-1][2] = s1
        else:
            blocks.append([a.kind, s0, s1])
    if all(b[0] == "bridge" for b in blocks):
        return None
    down, plate, up = RAIL_CROSSING_KEYS
    choices = []
    for kind, s0, s1 in blocks:
        key, spare = (RAIL_BRIDGE_KEY, _BRIDGE_MARGIN_M) if kind == "bridge" else (plate, _PLATE_EDGE_M)
        n = max(1, math.ceil((s1 - s0 + 2 * spare) / RAIL_PIECES[key].length_m))
        if kind == "crossing" and n > _MAX_PLATES:
            return None
        choices.append([(key, m, s0 - spare, s1 + spare) for m in (n, n + 1)
                        if kind == "bridge" or m <= _MAX_PLATES])
    best = None
    for pick in product(*choices):
        for ramps in product((True, False), repeat=len(blocks) - 1):
            keys: list = [down] if blocks[0][0] == "crossing" else []
            lo, hi = -math.inf, math.inf
            for k, (key, m, need0, need1) in enumerate(pick):
                if k and ramps[k - 1]:
                    keys.append(up if key == RAIL_BRIDGE_KEY else down)
                at = sum(RAIL_PIECES[q].length_m for q in keys)
                hi = min(hi, need0 - at)
                lo = max(lo, need1 - at - m * RAIL_PIECES[key].length_m)
                keys += [key] * m
            if blocks[-1][0] == "crossing":
                keys.append(up)
            # The widest window for the chain's joints (they fall every 5 m),
            # then the fewest pieces.
            rank = (min(hi - lo, _JOINED_WINDOW_M), -len(keys))
            if hi - lo >= _JOINED_MIN and (best is None or rank > best[0]):
                best = (rank, lo, hi, tuple(keys))
    if best is None:
        return None
    _, lo, hi, keys = best
    return _Anchor("crossing", lo, hi, (parts[0].cover[0], max(a.cover[1] for a in parts)), keys,
                   (parts[0].cover[0] + parts[-1].cover[1]) / 2.0,
                   tuple(c for a in parts for c in a.plates), parts)


def _off_plate(run: list, anchor: _Anchor) -> bool:
    """Whether a crossing of ``anchor`` has a road less than
    ``_PLATE_EDGE_M`` inside the end of the plates laid in ``run``."""
    rows: list = []
    for p in run:
        if p.key != RAIL_CROSSING_KEYS[1]:
            continue
        if rows and p.s0 - rows[-1][1] < 0.5:
            rows[-1][1] = p.s1
        else:
            rows.append([p.s0, p.s1])
    inset = _CROSSING_COVER_M - _PLATE_EDGE_M
    return any(not any(a <= c0 + inset and b >= c1 - inset for a, b in rows) for c0, c1 in anchor.plates)


def _aim(line: _Line, pos, s: float, reach: float) -> float:
    """The bearing from ``pos`` to the point of the line ``reach`` metres
    away (straight), searched ahead of station ``s``."""
    t = s + reach
    for _ in range(4):
        t += reach - math.dist(pos, line.at(t))
    q = line.at(t)
    return math.degrees(math.atan2(q[0] - pos[0], q[1] - pos[1]))


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _line_turn(line: _Line, s0: float, s1: float) -> float:
    """How far the line turns between two stations, measured on headings
    taken over ``_TURN_SPAN_M`` (noise is not a turn)."""
    return _wrap(line.heading(s1, _TURN_SPAN_M) - line.heading(s0, _TURN_SPAN_M))


def _lay(line: _Line, pos, heading, s, keys, anchor=None, trim: float = 0.0):
    """Lay ``keys`` in order from ``pos``. Returns ``(placed list, pos,
    heading, s, sum of squared errors, worst error)``.

    A bridge run bends: each span turns at its start joint (a pier) towards
    the line 40 m on, by at most ``RAIL_BRIDGE_MAX_JOINT_DEG``. ``trim``
    turns the first piece at its start joint by that many degrees (#376)."""
    placed, sse, worst = [], 0.0, 0.0
    for key in keys:
        piece = RAIL_PIECES[key]
        kink = trim
        heading = heading + trim
        trim = 0.0
        if anchor is not None:       # a run may hold both (#805)
            anchor = "bridge" if key == RAIL_BRIDGE_KEY else "crossing"
        if anchor == "bridge":
            want = _aim(line, pos, s, piece.length_m)
            kink = (want - heading + 180.0) % 360.0 - 180.0
            kink = max(-RAIL_BRIDGE_MAX_JOINT_DEG, min(RAIL_BRIDGE_MAX_JOINT_DEG, kink))
            heading = heading + kink
        end, h2, origin, yaw = step(pos, heading, piece)
        pts = arc_points(pos, heading, end, h2)
        d, st = line.nearest(pts, s)
        e = float(d.max())
        placed.append(Placed(key, origin, yaw, heading, pos, end, s, float(st[-1]), e, anchor, round(kink, 2)))
        if anchor == "bridge":
            sse += len(d) * (kink * _KINK_COST_M) ** 2
        else:
            sse += kink * kink * _TRIM_COST
        sse += float((d * d).sum())
        worst = max(worst, e)
        pos, heading, s = end, h2, float(st[-1])
    return placed, pos, heading, s, sse, worst


def _lay_each(line: _Line, pos, heading, s, options) -> list:
    """``_lay`` for every one of ``options`` (``(keys, anchor kind, trim)``)
    from the same joint, in their order.

    The single pieces, which are all but an anchor's run, start at the same
    station and so search the same stretch of the line: their sample points
    go to the line in one call (``_Line._nearest_xz``), not one call each.
    What is worked out per piece is ``_lay``'s own arithmetic on the same
    values in the same order; a run of several pieces, and a bridge span
    (which aims before it is laid), go through ``_lay`` itself."""
    import numpy as np

    out: list = [None] * len(options)
    single = []
    xs, zs = [], []
    for n, (keys, kind, trim) in enumerate(options):
        if len(keys) != 1 or kind == "bridge":
            out[n] = _lay(line, pos, heading, s, keys, kind, trim)
            continue
        h1 = heading + trim
        end, h2, origin, yaw = step(pos, h1, RAIL_PIECES[keys[0]])
        for x, z in arc_points(pos, h1, end, h2):
            xs.append(x)
            zs.append(z)
        single.append((n, keys[0], kind, trim, h1, end, h2, origin, yaw))
    if not single:
        return out
    d, st = line._nearest_xz(np.array(xs, dtype=np.float64), np.array(zs, dtype=np.float64), s)
    dd = d * d
    d, st = d.tolist(), st.tolist()
    k = _SAMPLES_PER_PIECE
    for j, (n, key, kind, trim, h1, end, h2, origin, yaw) in enumerate(single):
        squares = float(dd[j * k:(j + 1) * k].sum())
        # The largest of the piece's distances (NaN if any is, as ndarray.max).
        e = max(d[j * k:(j + 1) * k]) if squares == squares else math.nan
        s1 = st[(j + 1) * k - 1]
        sse = 0.0
        sse += trim * trim * _TRIM_COST
        sse += squares
        out[n] = ([Placed(key, origin, yaw, h1, pos, end, s, s1, e, kind, round(trim, 2))],
                  end, h2, s1, sse, max(0.0, e))
    return out


def _chain_segment(line: _Line, s_from: float, s_to: float, anchors: list[_Anchor], hard_end: bool = False):
    """Chain from station ``s_from`` towards ``s_to``. Returns ``(placed,
    s_reached, missed anchor or None)``. ``hard_end``: ``s_to`` is a tunnel
    mouth, and no piece may run on into the tunnel (#357: the portal stands
    on the track's end)."""
    pos = line.at(s_from)
    heading = line.heading(s_from + 5.0, 5.0)
    W = RAIL_CHAIN_BEAM_WIDTH
    # state: (cost, pos, heading, s, placed tuple, next anchor index,
    # the sign of the last curve's turn)
    states = [(0.0, pos, heading, s_from, (), 0, 0)]
    finished = []
    best_dead = None
    while states:
        nxt = []
        for cost, pos, heading, s, placed, ai, last_turn in states:
            anchor = anchors[ai] if ai < len(anchors) else None
            options = []
            if anchor is not None and anchor.lo <= s <= anchor.hi:
                options.append((anchor.keys, anchor.kind, 0.0))
            for key in RAIL_CHAIN_KEYS:
                options.append(((key,), None, 0.0))
            # On a straight stretch a straight piece may be trimmed towards
            # the line instead of a left-right pair of curves (#376).
            if abs(_line_turn(line, s, s + _TRIM_REACH_M)) < _STRAIGHT_DEG:
                trim = _wrap(_aim(line, pos, s, _TRIM_REACH_M) - heading)
                trim = max(-_TRIM_MAX_DEG, min(_TRIM_MAX_DEG, trim))
                if abs(trim) > 0.05:
                    for key in RAIL_CHAIN_KEYS:
                        if not key.startswith("curve_"):
                            options.append(((key,), None, trim))
            for (keys, kind, trim), laid in zip(options, _lay_each(line, pos, heading, s, options)):
                run, p2, h2, s2, sse, worst = laid
                if s2 <= s + 1.0:
                    continue
                # Nothing runs on past the end of the line: a piece that
                # overshoots it is "off the line" by the overshoot and was
                # dropped as such, a gap where no track is missing.
                if s2 >= line.length - 1e-6 and math.dist(p2, line.at(line.length)) > _LINE_END_M:
                    continue
                if hard_end and s2 > s_to + _LINE_END_M:
                    continue
                if kind is None and anchor is not None and s2 > anchor.cover[0]:
                    continue  # a plain piece may not run onto an anchor
                if kind == "crossing" and _off_plate(run, anchor):
                    sse += _OFF_LINE_COST
                ai2 = ai + 1 if kind is not None else ai
                turn2 = last_turn
                if kind is None and keys[0].startswith("curve_"):
                    # A curve where the line does not turn, or the other
                    # way from the last curve, is a snake (#376).
                    turned = _wrap(h2 - heading)
                    sign = 1 if turned > 0 else -1
                    bend = _line_turn(line, s, s2)
                    if bend * sign < _BEND_MIN_DEG:
                        sse += _TURN_COST * turned * turned
                    if last_turn and sign != last_turn:
                        sse += _REVERSAL_COST
                    turn2 = sign
                # Plain pieces and anchor runs alike: a crossing or bridge
                # further off than this is not laid (#357: SE_60N_13E had a
                # crossing 12 m off its bed, Lillehammer a bridge 10 m off).
                if worst > RAIL_CHAIN_MAX_ERROR_M * 2:
                    continue
                if kind is None and worst > RAIL_CHAIN_MAX_ERROR_M:
                    # Passed so the search can carry on, but it is a gap:
                    # never cheaper than a curve (#376).
                    sse += _OFF_LINE_COST
                st = (cost + sse, p2, h2, s2, placed + tuple(run), ai2, turn2)
                done = s2 >= s_to - _DONE_SLACK_M
                # Mid-line the search may pass a piece up to twice the
                # limit so it can carry on (the piece becomes an off_line
                # gap); a piece that ends the line has nothing to carry on
                # to, so it must be within the limit or not be laid.
                if done and kind is None and worst > RAIL_CHAIN_MAX_ERROR_M:
                    continue
                (finished if done else nxt).append(st)
        if not nxt and not finished:
            best_dead = min(states, key=lambda x: -x[3])
            break
        nxt.sort(key=lambda x: x[0] / max(x[3] - s_from, 1.0))
        # The same pieces in another order end at the same joint: keep the
        # best of each, or the beam fills with copies of one state and never
        # reaches an anchor's window far down the line.
        seen, uniq = set(), []
        for st in nxt:
            key = (round(st[1][0], 1), round(st[1][1], 1), round(st[2], 2), st[5])
            if key not in seen:
                seen.add(key)
                uniq.append(st)
        # The states that have just laid an anchor run carry its error over
        # 75-240 m and rank below cheap states that have already passed the
        # anchor's window and can never lay it: keep the best few of every
        # anchor index as well, or the beam fills with dead ends (#357).
        states = uniq[:W]
        per_anchor: dict[int, int] = {}
        for st in states:
            per_anchor[st[5]] = per_anchor.get(st[5], 0) + 1
        for st in uniq[W:]:
            if per_anchor.get(st[5], 0) < _BEAM_PER_ANCHOR:
                per_anchor[st[5]] = per_anchor.get(st[5], 0) + 1
                states.append(st)
        held = {id(st) for st in states}
        per_station: dict[tuple[int, int], int] = {}
        for st in uniq:
            anchor = anchors[st[5]] if st[5] < len(anchors) else None
            if anchor is None or anchor.kind != "crossing" or not (
                    anchor.lo - _PLATE_APPROACH_M <= st[3] <= anchor.hi):
                continue
            at = (st[5], round(st[3]))
            per_station[at] = per_station.get(at, 0) + 1
            if per_station[at] <= _BEAM_PER_STATION and id(st) not in held:
                states.append(st)
        if len(finished) >= W:
            break
    if finished:
        best = min(finished, key=lambda x: x[0] / max(x[3] - s_from, 1.0))
        return list(best[4]), best[3], None
    if best_dead is None:
        return [], s_from, None
    _, _, _, s, placed, ai, _ = best_dead
    return list(placed), s, (anchors[ai] if ai < len(anchors) else None)


@dataclass
class LineTrack:
    pieces: list
    gaps: list               # [(s0, s1, reason)]
    length_m: float


def _bad_gaps(track: "LineTrack") -> int:
    return sum(1 for _, _, r in track.gaps if r != "tunnel")


def chain_line_bored(tl: TrackLine) -> LineTrack:
    """``chain_line`` with each tunnel bored straight from mouth to mouth
    (#680, owner 2026-12-20) where the pieces can lay it: a tunnel whose
    straight bore leaves more of the line without track (a bridge or a tight
    curve at its mouth, Raundalen) keeps its OSM course and is counted in
    ``tl.curved_tunnels``. ``tl`` ends up as the line that was chained."""
    import copy

    base = chain_line(tl)
    pristine = copy.deepcopy(tl)
    inner = [k for k, (t0, t1) in enumerate(pristine.tunnels)
             if 0.0 < t0 and t1 < pristine.line.length and t1 - t0 > 1.0]
    chosen = set(inner)
    best, best_tl = base, None
    for _ in range(3):
        if not chosen:
            break
        trial = copy.deepcopy(pristine)
        _straighten_tunnels(trial, only=chosen)
        track = chain_line(trial)
        if _bad_gaps(track) <= _bad_gaps(base):
            best, best_tl = track, trial
            break
        # Give up the straight bore of every tunnel with a new gap within
        # reach of its mouths, and try the rest again.
        order = sorted(chosen)
        near = {k for k, (a0, a1) in zip(order, trial.straight)
                for g0, g1, r in track.gaps if r != "tunnel"
                and a0 - _BORE_GAP_REACH_M <= g1 and g0 <= a1 + _BORE_GAP_REACH_M}
        chosen -= near or chosen
    if best_tl is not None:
        for name in ("line", "bridges", "tunnels", "electrified", "crossings", "straight"):
            setattr(tl, name, getattr(best_tl, name))
    tl.curved_tunnels = len(inner) - len(tl.straight)
    return best


def _in_tunnel(p: Placed, tl: TrackLine) -> bool:
    return any(p.s0 < t1 and t0 < p.s1 for t0, t1 in tl.tunnels)


def chain_line(tl: TrackLine) -> LineTrack:
    """Chain one line, around its anchors, straight through its tunnels
    (#680: until then the track stopped at each portal, a few metres into
    its mouth). A piece with any part in a tunnel is marked: ``seat`` lays
    it on the grade between the mouths, under the hill."""
    anchors = _anchors(tl)
    track = _chain(tl, anchors)
    # A joined run (#805) the line is too crooked for: its parts are taken
    # apart again. Track with no plate beats no track.
    failed = [a for a in anchors if a.parts and any(
        g0 < a.cover[1] and a.lo < g1 for g0, g1, _ in track.gaps)]
    if failed:
        plain = _chain(tl, _anchors(tl, tuple(p for a in failed for p in a.parts)))

        def lost(t):
            return len(t.gaps), sum(b - a for a, b, _ in t.gaps)

        if lost(plain) < lost(track):
            return plain
    return track


def _chain(tl: TrackLine, anchors_all: list[_Anchor]) -> LineTrack:
    line = tl.line
    gaps: list = []
    cuts = [(0.0, line.length, False)]
    placed: list = []
    for a, b, into_tunnel in cuts:
        start = a
        while b - start >= RAIL_TRACK_MIN_LINE_M / 2:
            anchors = [x for x in anchors_all if x.cover[0] >= start and x.cover[1] <= b]
            run, reached, missed = _chain_segment(line, start, b, anchors, hard_end=into_tunnel)
            placed.extend(run)
            if missed is None:
                if reached >= b - _DONE_SLACK_M or b - reached < RAIL_TRACK_MIN_LINE_M / 2:
                    break
                # A dead end with no anchor ahead (a kink no piece can follow):
                # until #357 the rest of the line was dropped here without a
                # word. It is a gap, and the track starts again past it.
                gaps.append((reached, reached + _DEAD_END_SKIP_M, "off_line"))
                start = max(reached, start) + _DEAD_END_SKIP_M
                continue
            if missed.lo - reached > _MISSED_FAR_M:
                # The track died long before the anchor (#357: 430 m before
                # a bridge on SE_60N_13E): a dead end, not a missed anchor.
                gaps.append((reached, reached + _DEAD_END_SKIP_M, "off_line"))
                start = max(reached, start) + _DEAD_END_SKIP_M
                continue
            gaps.append((reached, missed.cover[1], f"{missed.kind}_missed"))
            start = missed.cover[1] + 1.0
    # A piece that strays from the line ends the track there.
    kept = []
    for p in placed:
        if p.anchor is None and p.error_m > RAIL_CHAIN_MAX_ERROR_M:
            gaps.append((p.s0, p.s1, "off_line"))
            continue
        p.tunnel = _in_tunnel(p, tl)
        kept.append(p)
    return LineTrack(kept, gaps, line.length)


def drop_double_track(tracks: list[LineTrack]) -> int:
    """Take off a later line's pieces that lie within
    ``RAIL_TRACK_MIN_SPACING_M`` of an earlier line's. Returns how many."""
    from shapely.geometry import LineString, MultiLineString

    laid = []
    dropped = 0
    for track in tracks:
        if laid:
            near = MultiLineString(laid)
            kept = []
            for p in track.pieces:
                mid = ((p.start[0] + p.end[0]) / 2.0, (p.start[1] + p.end[1]) / 2.0)
                if near.distance(LineString([p.start, mid, p.end])) < RAIL_TRACK_MIN_SPACING_M:
                    dropped += 1
                    track.gaps.append((p.s0, p.s1, "double_track"))
                    continue
                kept.append(p)
            track.pieces = kept
        laid.extend(LineString([p.start, p.end]) for p in track.pieces)
    return dropped


# ---------------------------------------------------------------------------
# Heights
# ---------------------------------------------------------------------------

def _pitched(piece: RailPiece, yaw: float, heading: float, start3, end_height: float):
    """The pose that puts ``piece``'s start joint on ``start3`` (x, y, z) and
    its end rail at ``end_height``, the start offset turned by ``heading``
    as in ``step``. Returns ``(origin (x, y, z), pitch, end (x, y, z))``;
    pitch positive raises the far end."""
    vy = piece.end[1] - piece.start[1]
    vz = piece.end[2] - piece.start[2]
    rise = end_height - start3[1]
    r = math.hypot(vy, vz)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, rise / r))) - math.atan2(vy, vz))
    origin = _local_to_world(piece, heading, pitch, start3, piece.start, inverse=True)
    end = _local_to_world(piece, yaw, pitch, origin, piece.end)
    return origin, pitch, end


def _local_to_world(piece, yaw, pitch, at, local, inverse=False):
    """World point of ``local`` for an entity at ``at`` (or, ``inverse``:
    the origin that puts ``local`` on ``at``)."""
    x, y, z = local
    p = math.radians(pitch if PITCH_RAISES_END else -pitch)
    y2 = y * math.cos(p) + z * math.sin(p)
    z2 = -y * math.sin(p) + z * math.cos(p)
    wx, wz = _rot(yaw, x, z2)
    if inverse:
        return (at[0] - wx, at[1] - y2, at[2] - wz)
    return (at[0] + wx, at[1] + y2, at[2] + wz)


def _longest_run(mask) -> int:
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def seat(tracks: list[LineTrack], heights, bounds, line0: int = 0,
         start3: Optional[dict] = None) -> tuple[list[dict], dict]:
    """3D poses for every piece, on the built ground ``heights``
    (``TerrainHeights``). A piece with any part off the terrain ``bounds``
    is left out. Returns ``(entities, stats)``.

    ``line0`` numbers the tracks from there (sidings follow the main lines,
    #360); ``start3`` gives a track's first rail joint as a fixed (x, y, z)
    (a siding starts on its turnout's diverging leg, not on its own ground)."""
    import numpy as np

    entities: list[dict] = []
    off_terrain = 0
    too_steep = 0
    float_err = []
    off_ground = 0
    for li, track in enumerate(tracks, start=line0):
        runs = _runs(track.pieces)
        for ri, run in enumerate(runs):
            ground = _joint_ground(run, heights)
            prev_end = None
            if ri == 0 and start3 and li in start3:
                prev_end = tuple(start3[li])
            for i, p in enumerate(run):
                piece = RAIL_PIECES[p.key]
                g0, g1 = ground[i], ground[i + 1]
                # A span that runs straight into a plate meets its low rails (#805).
                rail1 = min(piece.end[1], RAIL_PIECES[run[i + 1].key].start[1]) if i + 1 < len(run) else piece.end[1]
                start3 = prev_end if prev_end is not None else (p.start[0], g0 + piece.start[1], p.start[1])
                origin, pitch, end3 = _pitched(piece, p.yaw, p.heading, start3, g1 + rail1)
                prev_end = end3
                if abs(pitch) > _MAX_PITCH_DEG:
                    too_steep += 1
                    prev_end = None
                    continue
                corners = [_local_to_world(piece, p.yaw, pitch, origin, (sx, 0.0, sz))
                           for sx in (-1.0, 1.0) for sz in (piece.start[2], piece.end[2])]
                if not all(0.0 <= c[0] <= bounds[0] and 0.0 <= c[2] <= bounds[1] for c in corners):
                    off_terrain += 1
                    continue
                if p.anchor != "bridge" and not p.tunnel:
                    k = max(2, int(math.ceil(piece.length_m)) + 1)     # every metre
                    zs = np.linspace(piece.start[2], piece.end[2], k)
                    xs = np.linspace(piece.start[0], piece.end[0], k)
                    base = [_local_to_world(piece, p.yaw, pitch, origin, (x, 0.0, z)) for x, z in zip(xs, zs)]
                    gy = heights.at(np.array([b[0] for b in base]), np.array([b[2] for b in base]))
                    dev = np.array([b[1] for b in base]) - gy
                    step_m = piece.length_m / (k - 1)
                    if _longest_run(np.abs(dev) > _OFF_GROUND_M) * step_m >= _OFF_GROUND_RUN_M:
                        off_ground += 1
                        prev_end = None
                        continue
                    float_err.extend(dev.tolist())
                entities.append({
                    "key": p.key, "path": piece.path, "guid": piece.guid,
                    "coords": origin, "yaw": round(p.yaw % 360.0, 3), "pitch": round(pitch, 3),
                    "line": li, "s": round(p.s0, 1), "error_m": round(p.error_m, 2),
                    "anchor": p.anchor,
                    # Not written: the rail joints in 3D, and the stations,
                    # for the portals and the catenary.
                    "start3": start3, "end3": end3, "s1": p.s1,
                    "heading0": p.heading, "heading1": p.yaw + piece.end_rot,
                    "kink_deg": p.kink_deg,
                    **({"tunnel": True} if p.tunnel else {}),
                    **({"switch": p.switch, "switch_reversed": p.switch_reversed} if p.switch else {}),
                })
    fe = np.abs(np.asarray(float_err)) if float_err else np.zeros(1)
    stats = {
        "pieces_off_terrain": off_terrain,
        "pieces_too_steep": too_steep,
        "pieces_off_ground": off_ground,
        "base_vs_ground_p95_m": round(float(np.percentile(fe, 95)), 3),
        "base_vs_ground_max_m": round(float(fe.max()), 3),
    }
    return entities, stats


def _runs(pieces: list[Placed]) -> list[list[Placed]]:
    """Split a line's pieces into runs of joined track."""
    runs, cur = [], []
    for p in pieces:
        if cur and math.dist(cur[-1].end, p.start) > 1e-6:
            runs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        runs.append(cur)
    return runs


def _joint_ground(run: list[Placed], heights) -> list[float]:
    """The ground height at every joint of ``run`` (n pieces, n + 1 joints);
    across a run of bridge spans, the straight deck between its two ends."""
    import numpy as np

    pts = [run[0].start] + [p.end for p in run]
    raw = heights.at(np.array([p[0] for p in pts]), np.array([p[1] for p in pts])).astype(float)
    # Inside a tunnel the ground is the hill above it (#680): the joints
    # there take the straight grade between the mouths, before the median
    # below, so the hill never lifts a mouth either.
    # A bridge's piers stand in the valley (#733): their joints are on the
    # deck before the median too. Two of them low put the median a joint
    # further down a grade, and the deck's end with it, 0.8 m off its bank.
    raw = np.asarray(_deck_grade(run, _tunnel_grade(run, raw.tolist())), dtype=float)
    # A narrow dip or bump under the line (a road kept at its own level in
    # an underpass, a stream the bed leaves open, a spike in the model) is
    # spanned, not followed: a joint more than ``_DIP_M`` off the running
    # median of its neighbours takes the median.
    half = _MEDIAN_JOINTS // 2
    padded = np.pad(raw, half, mode="edge")
    med = np.array([np.median(padded[k:k + _MEDIAN_JOINTS]) for k in range(len(raw))])
    g = np.where(np.abs(raw - med) > _DIP_M, med, raw)
    # The joints where a run of tunnel pieces meets open track are the foot
    # of the hill, not a spike (#708, Bergensbanen 2026-12-20): the median
    # put one 1.3 m below the ground at a mouth, the track on the approach
    # into the hill face, and the approach piece was dropped as off the
    # ground. They keep the ground the track meets there.
    for k in _mouth_joints(run):
        g[k] = raw[k]
    g = _deck_grade(run, g.tolist())
    return _tunnel_grade(run, g, ease=True)


def _deck_grade(run: list[Placed], g: list[float]) -> list[float]:
    """``g`` (joint heights) with every joint inside a run of bridge spans on
    the straight deck between the joints at its two ends."""
    g = list(g)
    i = 0
    while i < len(run):
        if run[i].anchor != "bridge":
            i += 1
            continue
        j = i
        while j < len(run) and run[j].anchor == "bridge":
            j += 1
        a, b = g[i], g[j]
        n = j - i
        for k in range(1, n):
            g[i + k] = a + (b - a) * k / n
        i = j
    return g


def _mouth_joints(run: list[Placed]) -> list[int]:
    """The joints of ``run`` where tunnel pieces meet open track."""
    return [k for k in range(1, len(run)) if run[k - 1].tunnel != run[k].tunnel]


def _tunnel_grade(run: list[Placed], g: list[float], ease: bool = False) -> list[float]:
    """``g`` (joint heights) with every joint inside a run of tunnel pieces
    on the straight line between the joints at its two ends. A tunnel run
    that starts or ends the run (the tunnel runs off the terrain, or no
    track was laid beyond it) stays level with its one open end.

    With ``ease``, a grade steeper than ``_TUNNEL_GRADE_DEG`` is eased by
    moving its two end joints towards each other, each by at most
    ``_MOUTH_EASE_M`` (#708: across an 80 m tunnel on Bergensbanen the
    ground either side fell 5.7 m, 3.1 degrees, and the piece at the mouth
    was dropped as too steep; it needed 0.27 m at each end). A grade the
    ease cannot bring under the limit is left as it is."""
    g = list(g)
    i = 0
    while i < len(run):
        if not run[i].tunnel:
            i += 1
            continue
        j = i
        while j < len(run) and run[j].tunnel:
            j += 1
        # A bridge that starts in the mouth is one line with the tunnel
        # (#804, Ringebu): the grade runs on to the bridge's far end, not to
        # a pier in the valley.
        while 0 < j < len(run) and run[j - 1].anchor == "bridge" == run[j].anchor:
            j += 1
        while i > 0 and run[i].anchor == "bridge" == run[i - 1].anchor:
            i -= 1
        a = g[i] if i > 0 else None
        b = g[j] if j < len(run) else None
        if a is None and b is None:
            a = b = min(g[i], g[j])
        a = b if a is None else a
        b = a if b is None else b
        lengths = [RAIL_PIECES[run[k].key].length_m for k in range(i, j)]
        total = sum(lengths) or 1.0
        if ease and 0 < i and j < len(run):
            excess = abs(b - a) - total * math.tan(math.radians(_TUNNEL_GRADE_DEG))
            # Past what the ease can take the pieces are too steep anyway:
            # the approaches keep their ground.
            if 0.0 < excess <= 2.0 * _MOUTH_EASE_M:
                shift = excess / 2.0 * (1.0 if b > a else -1.0)
                a, b = a + shift, b - shift
                g[i], g[j] = a, b
        n = j - i
        done = 0.0
        for k in range(0, n + 1):
            if (k > 0 or i == 0) and (k < n or j == len(run)):
                g[i + k] = a + (b - a) * done / total
            if k < n:
                done += lengths[k]
        i = j
    return g


# ---------------------------------------------------------------------------
# Tunnel portals and catenary (#357)
# ---------------------------------------------------------------------------

# A tunnel piece needs this much ground over its rails (#680). A tunnel the
# ground does not cover (cut-and-cover under a town, a short one the
# elevation model smooths away) would put the track on the surface through
# houses and trees, where tunnel ways get no bed and no clearance: such a
# piece is left out, a "tunnel" gap as before #680, except within the
# portal's own stub of the mouth (RER's portal: 25 m deep, its cave probe at
# 12.5 m), which the portal covers.
_TUNNEL_COVER_M = 1.0
_PORTAL_STUB_M = 25.0


def bare_tunnel_pieces(lines: list[TrackLine], entities: list[dict], heights) -> tuple[list[dict], int]:
    """``entities`` less the tunnel pieces of the main lines with less than
    ``_TUNNEL_COVER_M`` of ground over the rail anywhere along them, past
    the portal stubs. Returns ``(kept, dropped)``."""
    import numpy as np

    kept, dropped = [], 0
    for e in entities:
        li = e["line"]
        if not e.get("tunnel") or li >= len(lines) or "siding" in e:
            kept.append(e)
            continue
        mid = (e["s"] + e["s1"]) / 2.0
        inner = [min(mid - t0, t1 - mid) for t0, t1 in lines[li].tunnels if t0 - 1e-6 <= mid <= t1 + 1e-6]
        if not inner or max(inner) <= _PORTAL_STUB_M:
            kept.append(e)
            continue
        a, b = e["start3"], e["end3"]
        t = np.linspace(0.0, 1.0, 5)
        x, y, z = (a[i] + (b[i] - a[i]) * t for i in range(3))    # along the rail
        cover = np.asarray(heights.at(x, z), dtype=float) - y
        if float(np.nanmin(cover)) < _TUNNEL_COVER_M:
            dropped += 1
            continue
        kept.append(e)
    return kept, dropped


# A track end this close (along the line) to a tunnel's end is where the
# portal stands; with no track there the portal stands on the line itself.
_PORTAL_SEARCH_M = 15.0


def _in(s: float, spans) -> bool:
    return any(a - 1e-6 <= s <= b + 1e-6 for a, b in spans)


def _line_runs(entities: list[dict], li: int) -> list[list[dict]]:
    """The pieces of line ``li`` in runs of joined track, in chain order."""
    runs, cur = [], []
    for e in entities:
        if e["line"] != li:
            continue
        if cur and math.dist(cur[-1]["end3"], e["start3"]) > 0.05:
            runs.append(cur)
            cur = []
        cur.append(e)
    if cur:
        runs.append(cur)
    return runs


def _on_track(entities: list[dict], s: float):
    """The point of the laid track at station ``s`` of its line: ``((x, y,
    z) on the rail, heading along the chain, the piece's rail height above
    its origin there)``, or None where no piece covers ``s``."""
    for e in entities:
        if e.get("anchor") == "bridge" or not (e["s"] - 1e-6 <= s <= e["s1"] + 1e-6) or e["s1"] <= e["s"]:
            continue
        piece = RAIL_PIECES[e["key"]]
        t = (s - e["s"]) / (e["s1"] - e["s"])
        a, b = e["start3"], e["end3"]
        h0, h1 = e["heading0"], e["heading1"]
        turn = math.radians(h1 - h0)
        d = math.dist((a[0], a[2]), (b[0], b[2]))
        h = math.radians(h0) + turn * t / 2.0
        length = d * t if abs(turn) < 1e-9 else d * math.sin(turn * t / 2.0) / math.sin(turn / 2.0)
        x, z = a[0] + length * math.sin(h), a[2] + length * math.cos(h)
        y = a[1] + (b[1] - a[1]) * t
        rail_y = piece.start[1] + (piece.end[1] - piece.start[1]) * t
        return (x, y, z), h0 + (h1 - h0) * t, rail_y
    return None


# The portal's opening stands where the ground meets the track (#708): from
# the OSM mouth it slides out along the track, at most ``_PORTAL_SLIDE_M``,
# to the first station where the ground is within ``_PORTAL_FACE_M`` of the
# rail's foot (else the nearest to it). Bergensbanen's mouths had the
# opening 1.7-3.2 m deep in the hill face, the track running into the earth
# in front of it; an eased grade can leave one standing on air. It faces the track ``_PORTAL_AIM_M`` in: the
# middle of RER's 25 m stub (its cave probe).
_PORTAL_SLIDE_M = 15.0
_PORTAL_FACE_M = 0.5
_PORTAL_AIM_M = 12.5


def _portal_face(entities: list[dict], heights, s_end: float, inward: int, on):
    """``(station, _on_track there)`` for the portal of the mouth at
    ``s_end``: ``on`` (the track at ``s_end``) slid out of the hill face."""
    import numpy as np

    def cover(q) -> float:
        (x, y, z), _, rail_y = q
        return abs(float(np.asarray(heights.at(np.array([x]), np.array([z])))[0]) - (y - rail_y))

    best = (cover(on), s_end, on)
    if best[0] <= _PORTAL_FACE_M:
        return s_end, on
    d = 1.0
    while d <= _PORTAL_SLIDE_M + 1e-6:
        s = s_end - inward * d
        q = _on_track(entities, s)
        if q is None:
            break
        c = cover(q)
        if c <= _PORTAL_FACE_M:
            return s, q
        if c < best[0]:
            best = (c, s, q)
        d += 1.0
    return best[1], best[2]


def tunnel_portals(lines: list[TrackLine], entities: list[dict], heights, bounds) -> tuple[list[dict], dict]:
    """A portal at each end of each tunnel that lies inside the terrain,
    facing out of the tunnel, its mouth on the end of the track. Returns
    ``(portals, stats)``."""
    import numpy as np

    portals: list[dict] = []
    stats = {"tunnel_ends": 0, "placed": 0, "on_line": 0, "off_terrain": 0}
    for li, tl in enumerate(lines):
        line = tl.line
        mine = [e for e in entities if e["line"] == li]
        for t0, t1 in tl.tunnels:
            for s_end, inward in ((t0, 1), (t1, -1)):
                if not (_EDGE_M < s_end < line.length - _EDGE_M):
                    continue        # the tunnel runs on past the terrain
                stats["tunnel_ends"] += 1
                # The track runs through (#680): the portal stands on it at
                # the mouth's station.
                on = _on_track(mine, s_end)
                best = None
                for e in ([] if on else mine):
                    st, pt, h, joint = ((e["s1"], e["end3"], e["heading1"], RAIL_PIECES[e["key"]].end)
                                        if inward > 0 else
                                        (e["s"], e["start3"], e["heading0"] + 180.0, RAIL_PIECES[e["key"]].start))
                    d = abs(st - s_end)
                    if d <= _PORTAL_SEARCH_M and (best is None or d < best[0]):
                        best = (d, pt, h, joint)
                if on is not None:
                    s_at, on = _portal_face(mine, heights, s_end, inward, on)
                    pt, h, rail_y = on
                    x, z = pt[0], pt[2]
                    # Facing along the track it stands on, across its stub
                    # (#708): where a straight bore meets a curved line the
                    # corner is rounded across the mouth, and a portal
                    # facing the bore stood up to 25 degrees across the
                    # track (Bergensbanen 2026-12-20).
                    inner = _on_track(mine, s_at + inward * _PORTAL_AIM_M)
                    if inner is not None:        # into the tunnel
                        q = inner[0]
                        heading = math.degrees(math.atan2(q[0] - x, q[2] - z))
                    else:
                        heading = h + (0.0 if inward > 0 else 180.0)
                    base = pt[1] - rail_y
                elif best is not None:
                    _, pt, heading, joint = best
                    x, z = pt[0], pt[2]
                    base = pt[1] - joint[1]
                else:
                    x, z = line.at(s_end)
                    heading = line.heading(s_end) + (0.0 if inward > 0 else 180.0)
                    base = float(np.asarray(heights.at(np.array([x]), np.array([z])))[0])
                    stats["on_line"] += 1
                if not (0.0 <= x <= bounds[0] and 0.0 <= z <= bounds[1]):
                    stats["off_terrain"] += 1
                    continue
                ground = float(np.asarray(heights.at(np.array([x]), np.array([z])))[0])
                portals.append({
                    "key": RAIL_PORTAL.key, "path": RAIL_PORTAL.path, "guid": RAIL_PORTAL.guid,
                    "cls": RAIL_PORTAL.cls, "coords": (x, base, z), "ground": ground,
                    "yaw": round(heading % 360.0, 3), "line": li, "s": round(s_end, 1),
                })
                stats["placed"] += 1
    return portals, stats


_RAMP_KEYS = (RAIL_CROSSING_KEYS[0], RAIL_CROSSING_KEYS[2])


def _joints(run: list[dict]) -> list[dict]:
    """Every joint of a run: rail point (x, y, z), heading, station, whether
    a mast may stand there, and whether it stands on a bridge deck. The
    middle of each crossing ramp is a place for a mast too, so the wire over
    a crossing spans 50 m, not the 75 m from ramp end to ramp end (#357)."""
    out = []
    for k in range(len(run) + 1):
        before = run[k - 1] if k > 0 else None
        after = run[k] if k < len(run) else None
        if after is not None:
            pt, h, st = after["start3"], after["heading0"], after["s"]
        else:
            pt, h, st = before["end3"], before["heading1"], before["s1"]
        keys = {e["key"] for e in (before, after) if e is not None}
        # The mast stands right of the chain: not where a turnout's diverging
        # leg ends on that side, 3.46 m out (#360).
        diverge_here = ((before is not None and before.get("diverge_right") and not before.get("switch_reversed"))
                        or (after is not None and after.get("diverge_right") and after.get("switch_reversed")))
        deck = before is not None and after is not None and before["anchor"] == after["anchor"] == "bridge"
        out.append({"pt": pt, "h": h, "s": st, "deck": deck,
                    "mast_ok": RAIL_CROSSING_KEYS[1] not in keys and not diverge_here})
        if after is not None and after["key"] in _RAMP_KEYS:
            a, b = after["start3"], after["end3"]
            out.append({"pt": tuple((p + q) / 2.0 for p, q in zip(a, b)), "h": after["heading0"],
                        "s": (after["s"] + after["s1"]) / 2.0, "deck": False, "mast_ok": True})
    return out


def _centre(run: list[dict]) -> list[tuple[float, float]]:
    """Points on the rail centre line of a run, a few per piece."""
    pts = [(run[0]["start3"][0], run[0]["start3"][2])]
    for e in run:
        a = (e["start3"][0], e["start3"][2])
        b = (e["end3"][0], e["end3"][2])
        pts.extend(arc_points(a, e["heading0"], b, e["heading1"], k=8))
    return pts


def _mast_pose(joint: dict, heights):
    """The mast that hangs its wires over ``joint``: (origin (x, y, z), yaw,
    ground under the foot). It stands on the built ground beside the track,
    or on a bridge, on the deck: the rail height less
    ``RAIL_MAST_DECK_BELOW_RAIL_M``, whatever is under the bridge."""
    import numpy as np

    sx = RAIL_MAST_SLOTS[0][0]
    h = joint["h"]
    dx, dz = _rot(h, -sx, 0.0)          # from the wire to the mast foot
    x, z = joint["pt"][0] + dx, joint["pt"][2] + dz
    ground = float(np.asarray(heights.at(np.array([x]), np.array([z])))[0])
    y = joint["pt"][1] - RAIL_MAST_DECK_BELOW_RAIL_M if joint.get("deck") else ground
    return (x, y, z), h, ground


def _slot(origin, yaw, slot):
    wx, wz = _rot(yaw, slot[0], slot[2])
    return (origin[0] + wx, origin[1] + slot[1], origin[2] + wz)


def catenary(lines: list[TrackLine], entities: list[dict], heights, bounds) -> tuple[list[dict], list[dict], dict]:
    """Masts and wires over the laid track of every line under a contact
    line (``electrified=contact_line``). Masts stand at joints (on the deck
    between bridge spans, never beside the crossing plates; mid-ramp at a
    crossing), at most
    ``RAIL_MAST_MAX_SPACING_M`` apart and close enough that the straight
    wire stays within ``RAIL_WIRE_MAX_OFFSET_M`` of the track. Returns
    ``(masts, wires, stats)``."""
    from shapely.geometry import LineString, Point

    masts: list[dict] = []
    wires: list[dict] = []
    stats = {"masts": 0, "wire_spans": 0, "longest_span_m": 0.0}
    for li, tl in enumerate(lines):
        if not tl.electrified:
            continue
        for run in _line_runs(entities, li):
            joints = _joints(run)
            centre = LineString(_centre(run))
            # No mast in a tunnel, and no wire across one: the track runs
            # through under the hill (#680), the wire stops at the portals.
            hill = [any(t0 < j["s"] < t1 for t0, t1 in tl.tunnels) for j in joints]
            ok = [j["mast_ok"] and _in(j["s"], tl.electrified) and not hill[k] for k, j in enumerate(joints)]
            i = next((k for k, v in enumerate(ok) if v), None)
            prev = None                  # (mast origin, yaw, joint index)
            while i is not None:
                origin, yaw, ground = _mast_pose(joints[i], heights)
                if not (0.0 <= origin[0] <= bounds[0] and 0.0 <= origin[2] <= bounds[1]):
                    prev = None
                else:
                    masts.append({"key": RAIL_MAST.key, "path": RAIL_MAST.path, "guid": RAIL_MAST.guid,
                                  "cls": RAIL_MAST.cls, "coords": origin, "ground": ground,
                                  "yaw": round(yaw % 360.0, 3), "line": li, "s": round(joints[i]["s"], 1)})
                    if prev is not None:
                        a = [_slot(prev[0], prev[1], sl) for sl in RAIL_MAST_SLOTS]
                        b = [_slot(origin, yaw, sl) for sl in RAIL_MAST_SLOTS]
                        wires.append({"coords": a[0], "cables": [
                            (tuple(p - q for p, q in zip(a[k], a[0])), tuple(p - q for p, q in zip(b[k], a[0])))
                            for k in range(len(RAIL_MAST_SLOTS))], "line": li})
                        stats["wire_spans"] += 1
                        stats["longest_span_m"] = max(stats["longest_span_m"], round(math.dist(
                            (a[0][0], a[0][2]), (b[0][0], b[0][2])), 1))
                    prev = (origin, yaw, i)
                # The farthest next joint the wire can reach.
                nxt = None
                for k in range(i + 1, len(joints)):
                    if not _in(joints[k]["s"], tl.electrified) or hill[k]:
                        break
                    if not ok[k]:
                        continue
                    p, q = joints[i]["pt"], joints[k]["pt"]
                    span = math.dist((p[0], p[2]), (q[0], q[2]))
                    if span > RAIL_MAST_MAX_SPACING_M and nxt is not None:
                        break
                    chord = LineString([(p[0], p[2]), (q[0], q[2])])
                    s_a = centre.project(Point(p[0], p[2]))
                    s_b = centre.project(Point(q[0], q[2]))
                    n = max(2, int((s_b - s_a) / 2.0))
                    off = max(chord.distance(centre.interpolate(s_a + (s_b - s_a) * t / n)) for t in range(n + 1))
                    if off > RAIL_WIRE_MAX_OFFSET_M and nxt is not None:
                        break
                    nxt = k
                    if span > RAIL_MAST_MAX_SPACING_M or off > RAIL_WIRE_MAX_OFFSET_M:
                        break        # the next joint itself is past the limit: take it anyway
                if nxt is None:
                    # No wire on from here: start again at the next joint a
                    # mast may stand on (after a stretch with no contact line).
                    prev = None
                    nxt = next((k for k in range(i + 1, len(joints)) if ok[k]), None)
                i = nxt
    stats["masts"] = len(masts)
    return masts, wires, stats


def disused_ruins(railways: Optional[dict], transformer, heights, bounds) -> list[dict]:
    """Base-game ruined track along every ``railway=disused`` way: 20 m
    pieces laid as chords of the line, each on the built ground."""
    import numpy as np
    from shapely.geometry import LineString, MultiLineString, box
    from shapely.ops import linemerge

    from config.rail_track import RUIN_PIECE, RUIN_PIECE_LENGTH_M

    local = []
    for f in (railways or {}).get("features") or []:
        props = f.get("properties") or {}
        if props.get("railway") != "disused" or _structure(props):
            continue
        if (f.get("geometry") or {}).get("type") != "LineString":
            continue
        c = np.asarray([p[:2] for p in f["geometry"]["coordinates"]], dtype=np.float64)
        x, z = transformer.wgs84_to_local_arrays(c[:, 0], c[:, 1])
        ls = LineString(list(zip(x.tolist(), z.tolist())))
        if ls.length > 0:
            local.append(ls)
    if not local:
        return []
    merged = linemerge(MultiLineString(local)) if len(local) > 1 else local[0]
    terrain = box(_EDGE_M, _EDGE_M, float(bounds[0]) - _EDGE_M, float(bounds[1]) - _EDGE_M)
    out = []
    for li, part in enumerate(getattr(merged, "geoms", [merged])):
        clipped = part.intersection(terrain)
        for geom in getattr(clipped, "geoms", [clipped]):
            if geom.geom_type != "LineString" or geom.length < RUIN_PIECE_LENGTH_M:
                continue
            n = int(geom.length // RUIN_PIECE_LENGTH_M)
            s0 = (geom.length - n * RUIN_PIECE_LENGTH_M) / 2.0
            for k in range(n):
                a = geom.interpolate(s0 + k * RUIN_PIECE_LENGTH_M)
                b = geom.interpolate(s0 + (k + 1) * RUIN_PIECE_LENGTH_M)
                g = np.asarray(heights.at(np.array([a.x, (a.x + b.x) / 2, b.x]),
                                          np.array([a.y, (a.y + b.y) / 2, b.y])), dtype=float)
                yaw = math.degrees(math.atan2(b.x - a.x, b.y - a.y))
                pitch = math.degrees(math.atan2(g[2] - g[0], RUIN_PIECE_LENGTH_M))
                out.append({"key": RUIN_PIECE.key, "path": RUIN_PIECE.path, "guid": RUIN_PIECE.guid,
                            "cls": RUIN_PIECE.cls, "coords": ((a.x + b.x) / 2, float(g.mean()), (a.y + b.y) / 2),
                            "ground": float(g[1]), "yaw": round(yaw % 360.0, 3), "pitch": round(pitch, 3),
                            "line": li, "s": round(s0 + k * RUIN_PIECE_LENGTH_M, 1)})
    return out


# ---------------------------------------------------------------------------
# Turnouts and sidings (#360)
# ---------------------------------------------------------------------------
#
# OWNER DECISION 2026-12-11, "Approximate sidings". RER's only turnout leaves
# the main track at 20 degrees (3.46 m off after 25 m); OSM yard tracks leave
# at about 5 degrees and run 4-5 m from the main track, closer than two
# pieces can lie (``RAIL_TRACK_MIN_SPACING_M``). So the turnout is laid on
# the main line where the OSM branch leaves it, the diverging leg is brought
# back parallel with the tightest return the set has (10.37 m out), and the
# siding then follows its OSM line pushed out to a legal spacing. How far
# each siding lies from its OSM line is measured and reported; a branch that
# cannot be laid is counted with its reason, never dropped silently.

_STRAIGHT_KEYS = ("straight_25", "straight_40")
_SIDING_TARGET_LEAD_M = 10.0   # the target runs straight on from the lead-out this far
_SIDING_TARGET_STEP_M = 5.0
_SIDING_PROBE_M = 30.0         # how far along a branch its direction is read
_LOOP_END_M = 2.0              # a branch whose far end lies this close to main track is a loop
# A siding ends this far before a level crossing on its line (half a wide
# road and a margin): a plain piece across a road would stand on it.
_SIDING_ROAD_CLEAR_M = 6.0
_SIDING_LEAD_WINDOW_M = 200.0  # the lead-out ends this far along the branch at most (switch slide + 64 m)


# A siding of which the ground leaves less than this share is tried from its
# other end (#833).
_SIDING_OTHER_END_SHARE = 0.5


@dataclass
class SidingTrack(LineTrack):
    """A siding: its own chain, starting on a turnout's diverging leg."""
    parent: int = 0                     # the main track it leaves
    switch_piece: object = None         # the Placed that becomes the turnout
    osm: object = None                  # the raw OSM branch (LineString, from the junction)
    record: dict = field(default_factory=dict)
    branch: int = 0                     # which of ``_branch_lines`` it is laid for


def _is_siding_way(props: dict) -> bool:
    from config.rail_track import RAIL_SIDING_SERVICES

    if props.get("railway") != "rail" or props.get("service") not in RAIL_SIDING_SERVICES:
        return False
    gauge = str(props.get("gauge") or "").split(";")[0].strip()
    return gauge in ("", str(RAIL_TRACK_GAUGE_MM))


def _branch_lines(railways, transformer, size) -> tuple[list, dict]:
    """The yard, siding and spur ways as merged lines in terrain metres,
    clipped like the main lines; and counts of what is left out."""
    import numpy as np
    from shapely.geometry import LineString, MultiLineString, box
    from shapely.ops import linemerge

    local, skipped = [], {"crossover": 0, "structure": 0}
    for f in (railways or {}).get("features") or []:
        props = f.get("properties") or {}
        if (f.get("geometry") or {}).get("type") != "LineString":
            continue
        if props.get("railway") == "rail" and props.get("service") == "crossover":
            skipped["crossover"] += 1
            continue
        if not _is_siding_way(props):
            continue
        if _structure(props):
            skipped["structure"] += 1
            continue
        c = np.asarray([p[:2] for p in f["geometry"]["coordinates"]], dtype=np.float64)
        x, z = transformer.wgs84_to_local_arrays(c[:, 0], c[:, 1])
        ls = LineString(list(zip(x.tolist(), z.tolist())))
        if ls.length > 0:
            local.append(ls)
    if not local:
        return [], skipped
    merged = linemerge(MultiLineString(local)) if len(local) > 1 else local[0]
    terrain = box(_EDGE_M, _EDGE_M, float(size[0]) - _EDGE_M, float(size[1]) - _EDGE_M) if size else None
    out = []
    for part in getattr(merged, "geoms", [merged]):
        pieces = [part]
        if terrain is not None:
            clipped = part.intersection(terrain)
            pieces = [g for g in getattr(clipped, "geoms", [clipped]) if g.geom_type == "LineString"]
        out.extend(g for g in pieces if g.length > 0)
    out.sort(key=lambda g: -g.length)
    return out, skipped


def _piece_points(p: Placed, k: int = 8) -> list:
    """Points on a placed piece's rail centre, its start joint first."""
    return [p.start] + arc_points(p.start, p.heading, p.end, p.heading + RAIL_PIECES[p.key].turn_deg, k=k)


def _geom(pieces) -> object:
    from shapely.geometry import LineString, MultiLineString

    return MultiLineString([LineString(_piece_points(p)) for p in pieces]) if pieces else None


def _straight_runs(pieces: list) -> list[tuple[int, int]]:
    """``(first, last + 1)`` index ranges of joined plain straights."""
    out, i = [], 0
    while i < len(pieces):
        if pieces[i].key not in _STRAIGHT_KEYS or pieces[i].anchor or pieces[i].switch:
            i += 1
            continue
        j = i + 1
        while (j < len(pieces) and pieces[j].key in _STRAIGHT_KEYS and not pieces[j].anchor
               and not pieces[j].switch and math.dist(pieces[j - 1].end, pieces[j].start) < 1e-6
               # one heading: a straight trimmed at its joint (#376) starts a new run
               and abs(pieces[j].heading - pieces[j - 1].heading) < 1e-9):
            j += 1
        out.append((i, j))
        i = j
    return out


def _switch_slots(pieces: list, run: tuple[int, int], reversed_: bool):
    """Every place a 25 m piece can take in a straight run once its pieces
    are put in another order (5 x 40 m may be cut as 8 x 25 m): ``(switch
    point, order)``. The run's ends do not move."""
    a, b = run
    first = pieces[a]
    n25 = sum(1 for p in pieces[a:b] if p.key == "straight_25")
    n40 = (b - a) - n25
    dx, dz = math.sin(math.radians(first.heading)), math.cos(math.radians(first.heading))
    for k in range(n40 // 5 + 1):
        m25, m40 = n25 + 8 * k, n40 - 5 * k
        if m25 < 1:
            continue
        for i in range(m25):
            for j in range(m40 + 1):
                o = 25.0 * i + 40.0 * j + (25.0 if reversed_ else 0.0)
                order = (["straight_25"] * i + ["straight_40"] * j + ["switch"]
                         + ["straight_25"] * (m25 - 1 - i) + ["straight_40"] * (m40 - j))
                yield (first.start[0] + dx * o, first.start[1] + dz * o), order


def _place(keys, pos, heading, s=0.0) -> tuple[list, tuple, float]:
    """Pieces laid one after the other with RER's step, no line to follow."""
    out = []
    for key in keys:
        end, h2, origin, yaw = step(pos, heading, RAIL_PIECES[key])
        out.append(Placed(key, origin, yaw, heading, pos, end, s, s, 0.0))
        pos, heading = end, h2
    return out, pos, heading


def _target(osm, start, heading, laid, side_normal) -> Optional[_Line]:
    """The line a siding chain follows: straight on from the lead-out end
    ``start`` for ``_SIDING_TARGET_LEAD_M``, then the OSM branch, every point
    pushed out to ``RAIL_SIDING_SPACING_M`` from the laid track."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points

    from config.rail_track import RAIL_SIDING_SPACING_M

    hx, hz = math.sin(math.radians(heading)), math.cos(math.radians(heading))
    lead = (start[0] + hx * _SIDING_TARGET_LEAD_M, start[1] + hz * _SIDING_TARGET_LEAD_M)
    # The lead-out ends within the branch's first stretch (a looped branch
    # comes back to its own start, and projecting on all of it finds the
    # wrong end).
    from shapely.ops import substring

    s_from = substring(osm, 0.0, min(osm.length, _SIDING_LEAD_WINDOW_M)).project(Point(lead))
    pts = [start, lead]
    s = s_from + _SIDING_TARGET_STEP_M
    while s <= osm.length + 1e-6:
        q = osm.interpolate(min(s, osm.length))
        p = (q.x, q.y)
        if laid is not None:
            d = laid.distance(q)
            if d < RAIL_SIDING_SPACING_M:
                if d > 0.5:
                    near = nearest_points(laid, q)[0]
                    ux, uz = (p[0] - near.x) / d, (p[1] - near.y) / d
                    p = (near.x + ux * RAIL_SIDING_SPACING_M, near.y + uz * RAIL_SIDING_SPACING_M)
                else:
                    p = (p[0] + side_normal[0] * RAIL_SIDING_SPACING_M, p[1] + side_normal[1] * RAIL_SIDING_SPACING_M)
        # Only points ahead of the last: a push can fold the line back.
        ahead = (p[0] - pts[-1][0]) * hx + (p[1] - pts[-1][1]) * hz
        if ahead > 1.0:
            d = math.dist(p, pts[-1])
            hx, hz = (p[0] - pts[-1][0]) / d, (p[1] - pts[-1][1]) / d
            pts.append(p)
        s += _SIDING_TARGET_STEP_M
    return _Line(pts) if len(pts) >= 2 else None


def _offsets(pieces, osm) -> list[float]:
    from shapely.geometry import Point

    return [osm.distance(Point(q)) for p in pieces for q in _piece_points(p)[1:]]


def lay_sidings(railways, transformer, lines: list[TrackLine], tracks: list[LineTrack],
                size, crossings_wgs84=(), other_end=frozenset()) -> tuple[list[SidingTrack], dict]:
    """Turnouts on the laid main lines and a siding from each, for every OSM
    yard, siding or spur way that leaves a main line (#360). The main
    tracks' straight runs are put in a new order where a turnout goes (their
    ends do not move). Returns ``(sidings, stats)``; ``stats["not_laid"]``
    counts every branch left without track, by reason. A siding ends before
    its first level crossing: a plain piece must not lie across a road.

    A branch leaves the main line at the end that lies closest to one; those
    in ``other_end`` (numbers of branches) at their other end (#833)."""
    import numpy as np
    from shapely.geometry import Point
    from shapely.ops import unary_union

    from config.rail_track import (
        RAIL_SIDING_JUNCTION_M,
        RAIL_SIDING_MAX_OFFSET_M,
        RAIL_SIDING_MIN_M,
        RAIL_SIDING_SPACING_M,
        RAIL_SWITCH_SLIDE_MAX_M,
        RAIL_TURNOUT_DIVERGE,
        RAIL_TURNOUT_RETURN,
    )

    branches, skipped = _branch_lines(railways, transformer, size)
    stats: dict = {"branches": 0, "not_laid": {}, "skipped": skipped, "yard_lines": len(branches)}
    sidings: list[SidingTrack] = []
    if not branches or not any(t.pieces for t in tracks):
        if branches:
            stats["not_laid"] = {"no_main_track": len(branches)}
        return sidings, stats

    def fail(reason):
        stats["not_laid"][reason] = stats["not_laid"].get(reason, 0) + 1

    main_geoms = [_geom(t.pieces) for t in tracks]
    roads = unary_union([Point(transformer.wgs84_to_local(lon, lat)) for lon, lat in crossings_wgs84 or ()])
    for branch, osm in enumerate(branches):
        laid_all = unary_union([g for g in main_geoms if g is not None] + [_geom(sd.pieces) for sd in sidings
                                                                           if sd.pieces])
        # Which end leaves a main line, and which line.
        best, at_end = None, [None, None]
        for end in (0, 1):
            q = Point(osm.coords[0] if end == 0 else osm.coords[-1])
            for ti, g in enumerate(main_geoms):
                if g is None:
                    continue
                d = g.distance(q)
                if d <= RAIL_SIDING_JUNCTION_M and (at_end[end] is None or d < at_end[end][0]):
                    at_end[end] = (d, end, ti)
            if at_end[end] is not None and (best is None or at_end[end][0] < best[0]):
                best = at_end[end]
        if best is not None and branch in other_end:
            # Only an end that joins the line, not a stub's that stops beside it.
            best = at_end[1 - best[1]]
            if best is not None and best[0] > _LOOP_END_M:
                best = None
        if best is None:
            fail("not_off_main_line")
            continue
        stats["branches"] += 1
        _, end, ti = best
        if end == 1:
            from shapely.geometry import LineString

            osm = LineString(list(osm.coords)[::-1])
        if osm.length < RAIL_SIDING_MIN_M:
            fail("too_short")
            continue
        track, tl = tracks[ti], lines[ti]
        junction = Point(osm.coords[0])
        # The main track's piece at the junction, and the branch's direction.
        k_near = min(range(len(track.pieces)),
                     key=lambda k: main_geoms[ti].geoms[k].distance(junction))
        near = track.pieces[k_near]
        jpt = main_geoms[ti].geoms[k_near].interpolate(main_geoms[ti].geoms[k_near].project(junction))
        probe = osm.interpolate(min(_SIDING_PROBE_M, osm.length))
        h = near.heading + RAIL_PIECES[near.key].turn_deg / 2.0
        fx, fz = math.sin(math.radians(h)), math.cos(math.radians(h))
        vx, vz = probe.x - jpt.x, probe.y - jpt.y
        reversed_ = vx * fx + vz * fz < 0.0
        # Seen along the turnout (against the chain when reversed), which side.
        tx, tz = (-fx, -fz) if reversed_ else (fx, fz)
        side = "R" if vx * tz - vz * tx > 0.0 else "L"
        # The nearest straight slot.
        slot = None
        for run in _straight_runs(track.pieces):
            for pt, order in _switch_slots(track.pieces, run, reversed_):
                d = math.dist(pt, (jpt.x, jpt.y))
                if d <= RAIL_SWITCH_SLIDE_MAX_M and (slot is None or d < slot[0]):
                    slot = (d, run, order, pt)
        if slot is None:
            fail("no_straight_track")
            continue
        slide, run, order, spt = slot
        run_heading = track.pieces[run[0]].heading
        h_t = run_heading + (180.0 if reversed_ else 0.0)
        # The lead-out: the diverging leg, then two, one or no return curves
        # (two bring it back parallel, 10.37 m out; a spur that leaves at a
        # wide angle keeps more of the turnout's 20 degrees). Each must end
        # at a legal spacing; the one whose siding lies closest to its OSM
        # line is laid.
        from shapely.geometry import LineString

        dend, h_d, _, _ = step(spt, h_t, RAIL_TURNOUT_DIVERGE[side])
        others = unary_union([g for i, g in enumerate(main_geoms) if g is not None and i != ti]
                             + [_geom(sd.pieces) for sd in sidings if sd.pieces])
        nx, nz = (tz, -tx) if side == "R" else (-tz, tx)
        leg = LineString([spt, dend])
        best_try = None
        blocked_all = True
        for n_ret in (2, 1, 0):
            lead, lend, h_e = _place(RAIL_TURNOUT_RETURN[side][:n_ret], dend, h_d)
            lead_geom = unary_union([leg] + ([_geom(lead)] if lead else []))
            if main_geoms[ti].distance(Point(lend)) < RAIL_TRACK_MIN_SPACING_M:
                continue
            if not others.is_empty and others.distance(lead_geom) < RAIL_TRACK_MIN_SPACING_M:
                continue
            if not roads.is_empty and roads.distance(lead_geom) < _SIDING_ROAD_CLEAR_M:
                continue
            blocked_all = False
            # The siding beyond: the OSM branch pushed out to a legal spacing.
            target = _target(osm, lend, h_e, laid_all, (nx, nz))
            chain: list = []
            if target is not None and target.length > 1.0:
                chain, _, _ = _chain_segment(target, 0.0, target.length, [])
            # Cut the chain at the first piece that comes too close to other
            # track or lies too far from its OSM line. (Off its target by
            # more than twice the chain limit it was never laid.)
            kept, at_road = [], False
            for p in chain:
                if laid_all.distance(_geom([p])) < RAIL_TRACK_MIN_SPACING_M - 1e-6:
                    break
                if not roads.is_empty and roads.distance(_geom([p])) < _SIDING_ROAD_CLEAR_M:
                    at_road = True
                    break       # a road crosses here: the siding ends before it
                if max(_offsets([p], osm)) > RAIL_SIDING_MAX_OFFSET_M:
                    break
                kept.append(p)
            if not lead and not kept:
                continue
            offs = _offsets(lead + kept, osm)
            if max(offs) > RAIL_SIDING_MAX_OFFSET_M:
                continue        # the lead-out itself runs off (a spur leaving at a wide angle)
            score = (float(np.median(offs)), -n_ret)
            if best_try is None or score < best_try[0]:
                best_try = (score, lead, kept, at_road)
            if max(offs) <= RAIL_SIDING_SPACING_M:
                break           # close enough: a sharper lead-out cannot do much better
        if best_try is None:
            fail("blocked" if blocked_all else "cannot_follow")
            continue
        _, lead, kept, at_road = best_try
        # Commit: the main run in its new order, the turnout in it.
        a, b = run
        new, pos, heading = [], track.pieces[a].start, run_heading
        s = track.pieces[a].s0
        for key in order:
            piece_key = "straight_25" if key == "switch" else key
            placed, pos, heading, s, _, _ = _lay(tl.line, pos, heading, s, (piece_key,))
            if key == "switch":
                placed[0].switch, placed[0].switch_reversed = side, reversed_
                switch_piece = placed[0]
            new.extend(placed)
        assert math.dist(pos, track.pieces[b - 1].end) < 1e-6
        new[0].kink_deg = track.pieces[a].kink_deg
        for p in new:                 # laid anew: still in its tunnel (#804)
            p.tunnel = _in_tunnel(p, lines[ti])
        track.pieces[a:b] = new
        main_geoms[ti] = _geom(track.pieces)
        pieces = lead + kept
        offs = _offsets(pieces, osm)
        laid_m = sum(RAIL_PIECES[p.key].length_m for p in pieces) + RAIL_PIECES["straight_25"].length_m
        far = Point(osm.coords[-1])
        record = {
            "osm_length_m": round(osm.length, 1),
            "laid_m": round(laid_m, 1),
            "pieces": len(pieces) + 1,
            "side": side,
            "switch_slide_m": round(slide, 1),
            "offset_median_m": round(float(np.median(offs)), 2),
            "offset_max_m": round(float(np.max(offs)), 2),
            "x": round(spt[0], 1), "z": round(spt[1], 1),
            # A passing loop: the far end joins a main line too. Only the near
            # end gets a turnout; the far end stops short of the main track.
            "far_end_open": any(g is not None and g.distance(far) <= _LOOP_END_M for g in main_geoms),
            "ends_at_road": at_road,
        }
        sidings.append(SidingTrack(pieces, [], osm.length, parent=ti, switch_piece=switch_piece,
                                   osm=osm, record=record, branch=branch))
    return sidings, stats


def _turnout_pose(e: dict) -> tuple:
    """Turn a seated placeholder straight into its turnout, in place, and
    return the diverging leg's end ``(x, y, z)`` and heading."""
    from config.rail_track import RAIL_TURNOUT_DIVERGE, RAIL_TURNOUT_KEYS

    side, rev = e["switch"], e["switch_reversed"]
    piece = RAIL_PIECES[RAIL_TURNOUT_KEYS[side]]
    yaw = e["yaw"] + (180.0 if rev else 0.0)
    pitch = -e["pitch"] if rev else e["pitch"]
    at = e["end3"] if rev else e["start3"]
    origin = _local_to_world(piece, yaw, pitch, at, piece.start, inverse=True)
    div = RAIL_TURNOUT_DIVERGE[side]
    dend = _local_to_world(div, yaw, pitch, origin, div.end)
    # Which side of the chain the diverging leg lies on (the masts stand right).
    e["diverge_right"] = (side == "R") != rev
    e.update({"key": piece.key, "path": piece.path, "guid": piece.guid, "coords": origin,
              "yaw": round(yaw % 360.0, 3), "pitch": round(pitch, 3)})
    return dend, yaw + div.end_rot


def _seat_sidings(sidings: list[SidingTrack], entities: list[dict], heights, bounds, line0: int,
                  stats: dict) -> tuple[list[dict], dict]:
    """Make the seated placeholder straights turnouts, and seat each siding
    from its turnout's diverging leg. A siding whose turnout was not written
    is not written either; a siding ends at its first piece not written."""
    import numpy as np

    out: list[dict] = []
    seat_stats: dict = {}
    records = []
    written: dict[int, float] = {}
    for k, sd in enumerate(sidings):
        li = line0 + k
        e = next((x for x in entities if x.get("switch") and x["line"] == sd.parent
                  and x["s1"] == sd.switch_piece.s1 and x["s"] == round(sd.switch_piece.s0, 1)), None)
        if e is None:
            stats["not_laid"]["switch_not_written"] = stats["not_laid"].get("switch_not_written", 0) + 1
            continue
        turnout = dict(e)
        dend, _ = _turnout_pose(turnout)
        ents, st = seat([sd], heights, bounds, line0=li, start3={li: dend})
        for key, v in st.items():
            seat_stats[key] = max(seat_stats.get(key, 0), v) if key.endswith("_m") else seat_stats.get(key, 0) + v
        # Only the part joined to the turnout.
        kept, at = [], dend
        for x in ents:
            if math.dist(at, x["start3"]) > 0.05:
                break
            x["siding"] = k
            kept.append(x)
            at = x["end3"]
        if not kept:
            # Nothing of the siding stands: the placeholder stays a plain
            # straight on the main line, and the branch is a gap.
            stats["not_laid"]["off_ground"] = stats["not_laid"].get("off_ground", 0) + 1
            e.pop("switch", None)
            e.pop("switch_reversed", None)
            continue
        e.update(turnout)
        out.extend(kept)
        rec = dict(sd.record)
        # How far the pieces written lie from the OSM line (the ground may
        # have ended the siding early): they are the planned ones, in order.
        offs = _offsets(sd.pieces[:len(kept)], sd.osm)
        rec["offset_median_m"] = round(float(np.median(offs)), 2)
        rec["offset_max_m"] = round(float(np.max(offs)), 2)
        rec["pieces"] = len(kept) + 1
        # Pieces the ground took off (too steep, off the ground or terrain):
        # the siding ends before the first of them.
        rec["pieces_dropped"] = len(sd.pieces) - len(kept)
        rec["laid_m"] = round(RAIL_PIECES["straight_25"].length_m
                              + sum(RAIL_PIECES[x["key"]].length_m for x in kept), 1)
        rec["line"] = li
        records.append(rec)
        written[sd.branch] = rec["laid_m"]
    stats["records"] = records
    stats["seat"] = seat_stats
    stats["written_m"] = written
    return out, stats


def _sidings_on_ground(railways, transformer, lines: list[TrackLine], tracks: list[LineTrack], heights,
                       bounds, crossings_wgs84) -> tuple[list[LineTrack], list[dict], dict, dict]:
    """The main lines and their sidings, seated. Returns ``(tracks, entities,
    seat stats of the main lines, siding stats)``.

    A siding ends at its first piece the ground cannot carry. One that lost
    more than half its length to that is tried from its other end, where that
    end meets a main line too, and the longer of the two is kept, as long as
    no other siding gets shorter for it and no main line loses a piece
    (#833). The main line is not laid anew for it: an end without straight
    track for a turnout stays unused."""
    from dataclasses import replace

    def lay(other_end):
        mine = [replace(t, pieces=list(t.pieces)) for t in tracks]
        sidings, stats = lay_sidings(railways, transformer, lines, mine, bounds, crossings_wgs84, other_end)
        entities, seat_stats = seat(mine, heights, bounds)
        written, planned = {}, {sd.branch: sd.record["laid_m"] for sd in sidings}
        if sidings:
            more, stats = _seat_sidings(sidings, entities, heights, bounds, len(mine), stats)
            # The main-line seat figures stay the main lines' own: what the
            # ground took off a siding is its record's ``pieces_dropped``.
            stats.pop("seat", None)
            written = stats.pop("written_m")
            entities = entities + more
        return (mine, entities, seat_stats, stats), written, planned

    def lost(result):
        return sum(result[2].get(k, 0) for k in ("pieces_too_steep", "pieces_off_ground"))

    best, written, planned = lay(frozenset())
    short = {b for b, m in planned.items() if written.get(b, 0.0) < _SIDING_OTHER_END_SHARE * m}
    if not short:
        return best
    # All of them turned round at once shows which are worth a run of their own.
    _, turned, _ = lay(frozenset(short))
    chosen: frozenset = frozenset()
    for b in sorted(b for b in short if turned.get(b, 0.0) > written.get(b, 0.0)):
        result, now, _ = lay(chosen | {b})
        if (now.get(b, 0.0) > written.get(b, 0.0) and lost(result) <= lost(best)
                and all(now.get(k, 0.0) >= m - 0.1 for k, m in written.items())):
            best, written, chosen = result, now, chosen | {b}
    return best


def _siding_summary(stats: dict) -> dict:
    """The ``sidings`` block of the track summary: how many turnouts and
    sidings, how far the sidings lie from their OSM lines, and every branch
    left without track by reason."""
    import numpy as np

    recs = stats.get("records") or []
    med = [r["offset_median_m"] for r in recs]
    mx = [r["offset_max_m"] for r in recs]
    slide = [r["switch_slide_m"] for r in recs]
    return {
        "yard_lines": int(stats.get("yard_lines") or 0),
        "branches": int(stats.get("branches") or 0),
        "turnouts": len(recs),
        "laid": len(recs),
        "track_km": round(sum(r["laid_m"] for r in recs) / 1000.0, 2),
        "osm_km": round(sum(r["osm_length_m"] for r in recs) / 1000.0, 2),
        "offset_m": {
            "median": round(float(np.median(med)), 2) if med else None,
            "max": round(float(max(mx)), 2) if mx else None,
        },
        "switch_slide_m": {
            "median": round(float(np.median(slide)), 1) if slide else None,
            "max": round(float(max(slide)), 1) if slide else None,
        },
        "far_ends_open": sum(1 for r in recs if r.get("far_end_open")),
        "ends_at_road": sum(1 for r in recs if r.get("ends_at_road")),
        "pieces_dropped": sum(int(r.get("pieces_dropped") or 0) for r in recs),
        "not_laid": dict(sorted((stats.get("not_laid") or {}).items())),
        "crossovers": int((stats.get("skipped") or {}).get("crossover") or 0),
        "on_structures": int((stats.get("skipped") or {}).get("structure") or 0),
        "records": recs,
    }


# ---------------------------------------------------------------------------
# All of it
# ---------------------------------------------------------------------------

def plan_track(railways, transformer, crossings_wgs84, heights, bounds) -> dict:
    """Chain and seat track along every main line. Returns ``{"entities":
    [...], "summary": {...}}``; ``entities`` is empty when nothing could be
    laid (and then nothing depends on RER)."""
    import numpy as np

    lines = track_lines(railways, transformer, crossings_wgs84)
    osm_bridges = sum(len(tl.bridges) for tl in lines)
    underpasses = sum(add_underpasses(tl, heights) for tl in lines) if heights is not None else 0
    tracks = [chain_line_bored(tl) for tl in lines]
    doubled = drop_double_track(tracks)
    if heights is None:
        _, siding_stats = lay_sidings(railways, transformer, lines, tracks, bounds, crossings_wgs84)
        entities, seat_stats = [], {}
    else:
        tracks, entities, seat_stats, siding_stats = _sidings_on_ground(
            railways, transformer, lines, tracks, heights, bounds, crossings_wgs84)
    bare_tunnel = 0
    if heights is not None:
        entities, bare_tunnel = bare_tunnel_pieces(lines, entities, heights)
    portals, portal_stats = tunnel_portals(lines, entities, heights, bounds) if heights is not None else ([], {})
    if not entities and portals:
        # A portal alone would make the project depend on the mod for no track:
        # without a single piece laid, no RER object is written at all (#357).
        portal_stats = {**portal_stats, "placed": 0, "on_line": 0, "no_track": len(portals)}
        portals = []
    masts, wires, wire_stats = catenary(lines, entities, heights, bounds) if heights is not None else ([], [], {})
    from config import rail_track as cfg

    errs = (np.asarray([e["error_m"] for e in entities if e["anchor"] is None and e["line"] < len(tracks)])
            if entities else np.zeros(0))
    by_key: dict[str, int] = {}
    for e in entities:
        by_key[e["key"]] = by_key.get(e["key"], 0) + 1
    plates = [e for e in entities if e["key"] == RAIL_CROSSING_KEYS[1]]
    on_plate = [any(e["line"] == li and e["s"] - 0.1 <= c <= e["s1"] + 0.1 for e in plates)
                for li, tl in enumerate(lines) for c in tl.crossings]
    spans = [e for e in entities if e["key"] == RAIL_BRIDGE_KEY]
    gaps: dict[str, int] = {}
    for t in tracks:
        for _, _, reason in t.gaps:
            gaps[reason] = gaps.get(reason, 0) + 1
    if seat_stats.get("pieces_off_ground"):
        gaps["off_ground"] = seat_stats["pieces_off_ground"]
    if bare_tunnel:
        gaps["tunnel"] = bare_tunnel
    # A yard branch that got no track is a gap like any other (#360).
    for reason, n in (siding_stats.get("not_laid") or {}).items():
        gaps[f"siding_{reason}"] = n
    summary = {
        "lines": len(lines),
        "line_km": round(sum(t.length_m for t in tracks) / 1000.0, 2),
        "pieces": len(entities),
        "track_km": round(sum(RAIL_PIECES[e["key"]].length_m for e in entities) / 1000.0, 2),
        "by_piece": dict(sorted(by_key.items())),
        # A road crossing counts as laid when its node lies on a plate: one
        # plate can carry a road and the cycleways beside it (#357).
        # The rest have none, whatever the reason (#805).
        "level_crossings": {
            "on_main_lines": len(on_plate),
            "laid": sum(on_plate),
            "without_plate": len(on_plate) - sum(on_plate),
            "plates": len(plates),
        },
        "bridges": {
            "on_main_lines": osm_bridges,
            "underpasses": underpasses,
            "spans_laid": by_key.get(RAIL_BRIDGE_KEY, 0),
            "max_joint_deg": round(max((abs(e["kink_deg"]) for e in spans), default=0.0), 2),
            "max_error_m": round(max((e["error_m"] for e in spans), default=0.0), 2),
        },
        "tunnels": sum(len(tl.tunnels) for tl in lines),
        # #680: bored straight mouth to mouth, or left on the OSM course
        # where a straight bore could not be laid (a bridge or tight curve
        # at a mouth).
        "tunnels_straight": sum(len(tl.straight) for tl in lines),
        "tunnels_curved": sum(tl.curved_tunnels for tl in lines),
        "portals": portal_stats,
        "catenary": {"electrified_lines": sum(1 for tl in lines if tl.electrified), **wire_stats},
        "double_track_pieces_dropped": doubled,
        "sidings": _siding_summary(siding_stats),
        "gaps": dict(sorted(gaps.items())),
        "error_m": {
            "p50": round(float(np.percentile(errs, 50)), 2) if errs.size else None,
            "p95": round(float(np.percentile(errs, 95)), 2) if errs.size else None,
            "max": round(float(errs.max()), 2) if errs.size else None,
        },
        **seat_stats,
    }
    return {"entities": entities, "portals": portals, "masts": masts, "wires": wires,
            "summary": summary}
