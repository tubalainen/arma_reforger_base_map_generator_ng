"""Runway markings and lights (#425), as base-game prefabs.

``plan_runway_furniture`` lays the threshold lights, piano keys, designator
digits, centre-line dashes and edge lights along each runway the roads layer
wrote, the way the base game's own runways carry them
(config.runway_furniture). Pure: the project generator supplies the runways
(terrain-local metres) and the built ground.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from config import runway_furniture as cfg


@dataclass
class FurnitureItem:
    kind: str          # a key of RUNWAY_FURNITURE, or "digit"
    path: str
    guid: str
    cls: str
    x: float           # terrain-local metres, east
    z: float           # terrain-local metres, north
    yaw: float         # compass bearing of local +Z, degrees in [0, 360)
    lift: float        # metres above the built ground


class _Line:
    """A polyline in (east, north) metres, walked by arc length."""

    def __init__(self, points):
        self.points = [(float(x), float(z)) for x, z in points]
        self.cum = [0.0]
        for (x0, z0), (x1, z1) in zip(self.points, self.points[1:]):
            self.cum.append(self.cum[-1] + math.hypot(x1 - x0, z1 - z0))
        self.length = self.cum[-1]

    def at(self, s: float) -> tuple[float, float, float, float]:
        """``(x, z, ux, uz)``: the point at arc length ``s`` and the unit
        direction of travel there."""
        s = min(max(s, 0.0), self.length)
        last = None
        for i in range(1, len(self.points)):
            seg = self.cum[i] - self.cum[i - 1]
            if seg <= 0:
                continue
            (x0, z0), (x1, z1) = self.points[i - 1], self.points[i]
            last = (i, seg, x0, z0, x1, z1)
            if s <= self.cum[i]:
                break
        i, seg, x0, z0, x1, z1 = last  # type: ignore[misc]
        t = (s - self.cum[i - 1]) / seg
        return x0 + (x1 - x0) * t, z0 + (z1 - z0) * t, (x1 - x0) / seg, (z1 - z0) / seg


def bearing_deg(ux: float, uz: float) -> float:
    """Compass bearing (clockwise from north) of the direction (east, north)."""
    return math.degrees(math.atan2(ux, uz)) % 360.0


def designator(heading_deg: float) -> str:
    """The runway number painted at the end aircraft land from on
    ``heading_deg``: the heading in tens of degrees, "01" to "36"."""
    number = int(math.floor(heading_deg / 10.0 + 0.5)) % 36
    return f"{number or 36:02d}"


def _ref_numbers(ref) -> list[int]:
    """The runway numbers in an OSM ``ref`` ("08/26", "14L/32R", "09")."""
    import re
    return [int(n) for n in re.findall(r"(\d{1,2})\s*[LCR]?", str(ref or ""))
            if 1 <= int(n) <= 36]


def end_number(heading_deg: float, ref=None) -> str:
    """The number painted at an end landed on at ``heading_deg``: the one in
    ``ref`` that agrees with the heading, else the heading's own."""
    own = int(designator(heading_deg))
    best = None
    for n in _ref_numbers(ref):
        diff = min((n - own) % 36, (own - n) % 36)
        if diff <= cfg.RUNWAY_REF_TOLERANCE and (best is None or diff < best[0]):
            best = (diff, n)
    return f"{best[1]:02d}" if best else f"{own:02d}"


def _item(kind: str, x: float, z: float, yaw: float, lift: float, prefab=None) -> FurnitureItem:
    p = prefab or cfg.RUNWAY_FURNITURE[kind]
    return FurnitureItem(kind, p.path, p.guid, p.cls, x, z, yaw % 360.0, lift)


def _left(ux: float, uz: float, c: float) -> tuple[float, float]:
    """The offset ``c`` metres to the left of travel along (ux, uz)."""
    return -uz * c, ux * c


def _end_reason(point, other_ends, width, bounds) -> str:
    """"" when ``point`` is a runway's real end, else why not."""
    x, z = point
    if min(x, z, bounds[0] - x, bounds[1] - z) < cfg.RUNWAY_CUT_END_M:
        return "cut_end"
    for ox, oz in other_ends:
        if math.hypot(ox - x, oz - z) < max(width / 2.0, 1.0):
            return "joined_end"
    return ""


def plan_runway_furniture(runways, bounds) -> tuple[list[FurnitureItem], dict]:
    """The furniture for ``runways`` (each ``(centre line, built width)`` or
    ``(centre line, built width, OSM ref)``, the line as ``[(x, z), ...]`` in
    terrain-local metres), and counts of what was laid and of the ends left
    without a threshold, and why."""
    stats: dict[str, int] = {}

    def count(key: str, n: int = 1) -> None:
        stats[key] = stats.get(key, 0) + n

    lines = [(_Line(r[0]), float(r[1]), r[2] if len(r) > 2 else None)
             for r in runways if len(r[0]) >= 2]
    lines = [entry for entry in lines if entry[0].length > 0]
    items: list[FurnitureItem] = []
    for index, (line, width, ref) in enumerate(lines):
        half = width / 2.0
        count("runways")
        marked = line.length >= cfg.RUNWAY_MARKED_MIN_LENGTH_M
        if not marked:
            count("short")

        # Edge lights along both sides, end to end, evenly spaced.
        n = max(1, round(line.length / cfg.RUNWAY_EDGE_LIGHT_PITCH_M))
        across = half + cfg.RUNWAY_EDGE_LIGHT_OUTSIDE_M
        for k in range(n + 1):
            x, z, ux, uz = line.at(line.length * k / n)
            for side in (1.0, -1.0):
                dx, dz = _left(ux, uz, across * side)
                items.append(_item("edge_light", x + dx, z + dz, bearing_deg(ux, uz),
                                   cfg.RUNWAY_LIGHT_LIFT_M))
                count("edge_light")
        if not marked:
            continue

        # Centre-line dashes between the two designators, centred.
        span = line.length - 2.0 * cfg.RUNWAY_DASH_FROM_M
        if span >= 0:
            n = int(span // cfg.RUNWAY_DASH_PITCH_M)
            first = (line.length - n * cfg.RUNWAY_DASH_PITCH_M) / 2.0
            for k in range(n + 1):
                x, z, ux, uz = line.at(first + k * cfg.RUNWAY_DASH_PITCH_M)
                # Long along local X: this yaw lays X along the line.
                items.append(_item("dash", x, z, bearing_deg(ux, uz) - 90.0,
                                   cfg.RUNWAY_DECAL_LIFT_M))
                count("dash")

        other_ends = [
            pt for j, (other, _, _) in enumerate(lines) if j != index
            for pt in (other.points[0], other.points[-1])
        ]
        for s0, sign in ((0.0, 1.0), (line.length, -1.0)):
            end = line.points[0] if sign > 0 else line.points[-1]
            reason = _end_reason(end, other_ends, width, bounds)
            if reason:
                count(reason)
                continue
            count("threshold")

            def at(d: float, s0=s0, sign=sign):
                x, z, ux, uz = line.at(s0 + sign * d)
                return x, z, ux * sign, uz * sign   # the direction of landing

            # Threshold lights across the end.
            x, z, ux, uz = at(0.0)
            reach = max(0.0, half - cfg.RUNWAY_THRESHOLD_LIGHT_INSIDE_M)
            n = int(2 * reach // cfg.RUNWAY_THRESHOLD_LIGHT_PITCH_M)
            for k in range(n + 1):
                c = -reach + (2 * reach * k / n if n else reach)
                dx, dz = _left(ux, uz, c)
                items.append(_item("threshold_light", x + dx, z + dz, bearing_deg(ux, uz),
                                   cfg.RUNWAY_LIGHT_LIFT_M))
                count("threshold_light")

            # Piano keys: a pair on a runway wide enough, one on a narrower one.
            x, z, ux, uz = at(cfg.RUNWAY_KEYS_AT_M)
            keys_w = cfg.RUNWAY_FURNITURE["keys"].size_z
            if width >= cfg.RUNWAY_KEYS_PAIR_MIN_WIDTH_M:
                offsets = (cfg.RUNWAY_KEYS_ACROSS_SHARE * half,
                           -cfg.RUNWAY_KEYS_ACROSS_SHARE * half)
            elif keys_w <= width:
                offsets = (0.0,)
            else:
                offsets = ()
            for c in offsets:
                dx, dz = _left(ux, uz, c)
                items.append(_item("keys", x + dx, z + dz, bearing_deg(ux, uz) - 90.0,
                                   cfg.RUNWAY_DECAL_LIFT_M))
                count("keys")

            # The designator: tens on the pilot's left, units on the right,
            # both read along the landing direction (local +Z).
            x, z, ux, uz = at(cfg.RUNWAY_DIGITS_AT_M)
            heading = bearing_deg(ux, uz)
            number = end_number(heading, ref)
            for digit, c in ((number[0], cfg.RUNWAY_DIGIT_ACROSS_M),
                             (number[1], -cfg.RUNWAY_DIGIT_ACROSS_M)):
                dx, dz = _left(ux, uz, c)
                items.append(_item("digit", x + dx, z + dz, heading,
                                   cfg.RUNWAY_DECAL_LIFT_M, cfg.RUNWAY_DIGITS[int(digit)]))
                count("digit")
    return items, stats


def furniture_entities(items: list[FurnitureItem], heights) -> list[dict]:
    """``{"item", "coords"}`` per item that stands on the built ground. None
    of these prefabs is RELATIVE_Y, so without ``heights`` none is placed."""
    import numpy as np

    if heights is None or not items:
        return []
    ys = heights.at(np.array([i.x for i in items]), np.array([i.z for i in items]))
    out = []
    for item, y in zip(items, ys):
        y = float(y)
        if math.isfinite(y):
            out.append({"item": item, "coords": (item.x, y + item.lift, item.z)})
    return out


@dataclass
class SkidZone:
    kind: str                          # "light" or "dark" (config SKID_MARKS_PREFABS)
    points: list[tuple[float, float]]  # centre line of the zone, terrain-local metres, from the end inwards
    width: float                       # the runway's built width


def _section(line: _Line, s0: float, s1: float) -> list[tuple[float, float]]:
    """The centre line between arc lengths ``s0`` and ``s1`` (either order),
    with the line's own vertices in between."""
    a, b = sorted((s0, s1))
    pts = [line.at(a)[:2]]
    pts += [p for p, s in zip(line.points, line.cum) if a < s < b]
    pts.append(line.at(b)[:2])
    return pts if s0 <= s1 else pts[::-1]


def plan_skid_marks(runways, bounds) -> tuple[list[SkidZone], dict]:
    """Touchdown-zone skid marks (#462) on ``runways`` (as for
    ``plan_runway_furniture``): at every real end a zone ``SKID_MARKS_FIRST_ZONE_M``
    in from it, dark at the end landed on heading north and light at the
    other, as Everon pairs them; a second light zone further in on a runway
    as long as Arland's. A short strip, and an end cut by the map or joined
    to another runway, gets none."""
    stats: dict[str, int] = {}
    lines = [(_Line(r[0]), float(r[1])) for r in runways if len(r[0]) >= 2]
    lines = [entry for entry in lines if entry[0].length > 0]
    zones: list[SkidZone] = []
    lo, hi = cfg.SKID_MARKS_DARK_LANDING_DEG
    for index, (line, width) in enumerate(lines):
        far = max(cfg.SKID_MARKS_ZONE_M[1], cfg.SKID_MARKS_SECOND_ZONE_M[1])
        if line.length < cfg.RUNWAY_MARKED_MIN_LENGTH_M or line.length < 2 * cfg.SKID_MARKS_ZONE_M[1]:
            stats["short"] = stats.get("short", 0) + 1
            continue
        second = (line.length >= cfg.SKID_MARKS_SECOND_MIN_LENGTH_M and line.length >= 2 * far)
        other_ends = [
            pt for j, (other, _) in enumerate(lines) if j != index
            for pt in (other.points[0], other.points[-1])
        ]
        for s0, sign in ((0.0, 1.0), (line.length, -1.0)):
            end = line.points[0] if sign > 0 else line.points[-1]
            if _end_reason(end, other_ends, width, bounds):
                stats["no_threshold"] = stats.get("no_threshold", 0) + 1
                continue
            _, _, ux, uz = line.at(s0)
            landing = bearing_deg(ux * sign, uz * sign)
            inside = (lo <= landing < hi) if lo <= hi else (landing >= lo or landing < hi)
            kind = "dark" if inside else "light"
            spans = [(cfg.SKID_MARKS_FIRST_ZONE_M[kind], kind)]
            if second:
                spans.append((cfg.SKID_MARKS_SECOND_ZONE_M, "light"))
            for (a, b), k in spans:
                zones.append(SkidZone(k, _section(line, s0 + sign * a, s0 + sign * b),
                                      round(width * cfg.SKID_MARKS_WIDTH_SHARE[k], 2)))
                stats[k] = stats.get(k, 0) + 1
    return zones, stats


def plan_edge_lines(runways, bounds) -> tuple[list[list[tuple[float, float]]], dict]:
    """The white edge line down both sides of every runway (#462, as on
    Everon): RG_Runway_Line80_01 ``RUNWAY_EDGE_LINE_INSET_M`` inside the
    edge of the BUILT concrete, over the whole length, a point at least every
    ``RUNWAY_BORDER_MAX_SEGMENT_M``; ``runways`` as for
    ``plan_runway_furniture`` ((centre line, built width, ...)). Clipped to
    the terrain ``bounds`` (width, depth); a runway narrower than twice the
    inset gets none."""
    from shapely.geometry import LineString, MultiLineString, box

    stats: dict[str, int] = {}
    area = box(0.0, 0.0, float(bounds[0]), float(bounds[1]))
    out: list[list[tuple[float, float]]] = []
    for runway in runways:
        points, width = runway[0], float(runway[1])
        offset = width / 2.0 - cfg.RUNWAY_EDGE_LINE_INSET_M
        if len(points) < 2 or offset <= 0:
            stats["skipped"] = stats.get("skipped", 0) + 1
            continue
        centre = LineString([(float(p[0]), float(p[1])) for p in points])
        if centre.length <= 0:
            stats["skipped"] = stats.get("skipped", 0) + 1
            continue
        for side in (offset, -offset):
            line = centre.offset_curve(side, join_style="mitre", mitre_limit=2.0)
            line = line.intersection(area)
            parts = list(line.geoms) if isinstance(line, MultiLineString) else [line]
            for part in parts:
                if part.is_empty or part.geom_type != "LineString" or part.length < 2.0:
                    continue
                coords = [(x, z) for x, z in part.coords]
                dense = [coords[0]]
                for a, b in zip(coords, coords[1:]):
                    n = int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1])
                                      / cfg.RUNWAY_BORDER_MAX_SEGMENT_M))
                    dense += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
                              for k in range(1, n)] + [b]
                out.append(dense)
                stats["lines"] = stats.get("lines", 0) + 1
                stats["length_m"] = stats.get("length_m", 0) + round(part.length)
    return out, stats
