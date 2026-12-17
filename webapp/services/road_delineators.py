"""White edge posts (kantstolpar) along the major roads (#590).

Owner's request, 2026-12-17: the white reflector posts that line Swedish
motorways, trunk roads and the primary and secondary roads (#603: a
primär länsväg such as road 204 is ``secondary`` in Swedish OSM), placed the way Everon
and Arland place theirs. The vanilla measurements behind every number are in
``config.road_delineators``.

A post stands at stations along the centre line ``DELINEATOR_SPACING_M``
apart, in a curve too (vanilla does not set them closer), just outside the
built edge, its local +Z at the road as vanilla turns it. A two-way road
gets a pair, one on each side; a one-way carriageway (half of a motorway)
its right, outer edge only. None
stands at a junction (another road's built edge), on or beside a bridge
deck, in a tunnel or at its mouth, along an OSM-mapped guard rail (it has
its own reflectors), by a lamp, on a building, a pole, water or a railway
bed. Along the rails the generator lays itself on a dual carriageway's
outer edge (#467), which run along nearly all of a motorway, the post
stands just behind the rail instead (#603). A
blocked post slides along the road, never to the other side (the pairs
would go lopsided), and is left out when it finds no room.

Pure geometry in terrain metres (x east, z north): the project generator
gathers the inputs and writes the layer. The road and ground helpers are
the street lights' (#467).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence

from config.road_delineators import (
    DELINEATOR_BEHIND_RAIL_M,
    DELINEATOR_BEHIND_RAIL_STEPS_M,
    DELINEATOR_CLASSES,
    DELINEATOR_EDGE_OFFSET_M,
    DELINEATOR_JUNCTION_CLEAR_M,
    DELINEATOR_MIN_GAP_M,
    DELINEATOR_PREFAB,
    DELINEATOR_RAIL_CLEAR_M,
    DELINEATOR_SLIDE_SHARE,
    DELINEATOR_SLIDE_STEP_M,
    DELINEATOR_SPACING_M,
    DelineatorPrefab,
)
from services.street_lights import LightRoad, _Ground, _Spots, _tangent, _yaw_towards

logger = logging.getLogger(__name__)


@dataclass
class DelineatorRoad(LightRoad):
    """A written road (``LightRoad``) with what the edge posts also read:
    whether it is a bridge, and the OSM ``motorroad`` and ``ref`` tags."""

    bridge: bool = False
    motorroad: str = ""
    ref: str = ""


@dataclass
class Delineator:
    """A post to write: prefab, where (terrain x, z), its yaw (Enfusion
    angle Y), the OSM way it lines and its side (+1 left of the way's
    direction, -1 right)."""

    prefab: DelineatorPrefab
    x: float
    z: float
    yaw: float
    osm_id: Optional[int] = None
    side: int = 1


# Why a post was left out (#603), as the stats count them: off the terrain,
# on something in keep_out, too close to another road's built edge, too
# close to another post, or too close to a carriageway rail even behind it.
SKIP_REASONS = ("terrain", "keep_out", "junction", "spacing", "rail")


def _empty_stats() -> dict:
    return {
        "roads": 0, "lined_m": 0.0, "posts": 0, "skipped": 0,
        "skipped_by": {}, "behind_rail": 0,
        "by_class": {}, "motorroads": 0, "refs": [],
    }


class _Rails:
    """The generator's carriageway rails (#467) as lines, for the posts that
    stand behind them (#603)."""

    def __init__(self, rails: Sequence = ()):
        import shapely

        self.lines = [r for r in rails if r is not None and not r.is_empty]
        self.tree = shapely.STRtree(self.lines) if self.lines else None

    def nearest(self, p, reach: float) -> float:
        """The distance from ``p`` to the nearest rail, ``inf`` past ``reach``."""
        if self.tree is None:
            return math.inf
        best = math.inf
        for i in self.tree.query(p.buffer(reach)):
            best = min(best, self.lines[i].distance(p))
        return best


def wants_posts(road: LightRoad) -> bool:
    """Whether ``road`` gets edge posts at all: its class is one of
    ``DELINEATOR_CLASSES`` (not a slip road), and it is no bridge or tunnel."""
    if road.highway not in DELINEATOR_CLASSES or road.highway.endswith("_link"):
        return False
    if road.tunnel or getattr(road, "bridge", False):
        return False
    return road.line is not None and not road.line.is_empty and road.line.length > 0.0


def stations(length: float, step: float = DELINEATOR_SPACING_M) -> list[float]:
    """The posts' stations along a road ``length`` long: the length divided
    evenly into ``round(length / step)`` steps, a post in the middle of
    each, so two ways that meet end to end keep about ``step`` across the
    joint (as the street lamps divide a stretch)."""
    if length <= 0.0:
        return []
    count = max(1, int(round(length / step)))
    gap = length / count
    return [gap * (k + 0.5) for k in range(count)]


def _sides(road: LightRoad) -> tuple[int, ...]:
    """+1 left of the way's direction, -1 right. A one-way carriageway gets
    its right (outer) edge only; ``oneway=-1`` runs against the way. A
    motorway is one-way unless OSM says ``oneway=no`` (OSM's implied
    oneway, as ``services.barriers.is_carriageway_candidate`` reads it)."""
    oneway = road.oneway
    if road.highway == "motorway" and oneway not in ("no", "-1"):
        oneway = "yes"
    if oneway in ("yes", "true", "1"):
        return (-1,)
    if oneway == "-1":
        return (1,)
    return (1, -1)


def _place(road: LightRoad, s: float, side: int, step: float, ground: _Ground,
           spots: _Spots, rails: Optional[_Rails] = None
           ) -> tuple[Optional[tuple[float, float, float, bool]], str]:
    """Where the post at station ``s`` on ``side`` stands, sliding along
    the road up to ``DELINEATOR_SLIDE_SHARE`` of the step, and whether it
    stands behind a carriageway rail; ``(None, reason)`` when there is no
    room, the reason (``SKIP_REASONS``) the unshifted spot failed for.
    Never the other side."""
    from config.barriers import GUARD_RAIL_EDGE_M
    from shapely.geometry import Point

    rails = rails or _Rails()
    line = road.line
    shifts = [0.0]
    d = DELINEATOR_SLIDE_STEP_M
    while d <= DELINEATOR_SLIDE_SHARE * step + 1e-6:
        shifts += [d, -d]
        d += DELINEATOR_SLIDE_STEP_M
    edge = road.half + DELINEATOR_EDGE_OFFSET_M
    behind = road.half + GUARD_RAIL_EDGE_M + DELINEATOR_BEHIND_RAIL_M
    first = ""
    for shift in shifts:
        t = s + shift
        if t < 0.0 or t > line.length:
            continue
        (tx, tz), foot = _tangent(line, t)
        nx, nz = -tz * side, tx * side          # left of the way for side = +1
        x, z = foot.x + nx * edge, foot.y + nz * edge
        p = Point(x, z)
        on_rail = rails.nearest(p, DELINEATOR_RAIL_CLEAR_M) < DELINEATOR_RAIL_CLEAR_M
        rail_ok = True
        if on_rail:
            # #603: the carriageway's own rail runs here; stand behind it,
            # a little further out where a curve or a joint of the rail's
            # chords brings it closer to the road than its built edge says.
            rail_ok = False
            for extra in DELINEATOR_BEHIND_RAIL_STEPS_M:
                x, z = foot.x + nx * (behind + extra), foot.y + nz * (behind + extra)
                p = Point(x, z)
                if rails.nearest(p, DELINEATOR_BEHIND_RAIL_M) >= DELINEATOR_BEHIND_RAIL_M - 0.1:
                    rail_ok = True
                    break
        reason = ""
        if not ground.inside.contains(p):
            reason = "terrain"
        elif not rail_ok:
            reason = "rail"
        elif ground.blocked(p):
            reason = "keep_out"
        elif not ground.road_clear(p, road, DELINEATOR_JUNCTION_CLEAR_M,
                                   DELINEATOR_EDGE_OFFSET_M - 0.05):
            reason = "junction"
        elif spots.near(x, z, DELINEATOR_MIN_GAP_M):
            reason = "spacing"
        if reason:
            first = first or reason
            continue
        # Local +Z at the road, as vanilla turns it.
        return (x, z, _yaw_towards(-nx, -nz), on_rail), ""
    return None, first or "terrain"


def _line_road(road: LightRoad, ground: _Ground, spots: _Spots,
               rails: Optional[_Rails] = None) -> tuple[list, dict, int]:
    """The posts along one road, the stations that found no room by reason,
    and how many posts stand behind a carriageway rail."""
    placed: list[Delineator] = []
    skipped: dict = {}
    behind = 0
    for t in stations(road.line.length):
        for side in _sides(road):
            spot, reason = _place(road, t, side, DELINEATOR_SPACING_M, ground, spots, rails)
            if spot is None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            x, z, yaw, on_rail = spot
            behind += on_rail
            spots.add(x, z)
            placed.append(Delineator(DELINEATOR_PREFAB, x, z, yaw, road.osm_id, side))
    return placed, skipped, behind


def plan_delineators(roads: Sequence[LightRoad], keep_out: Sequence = (), bounds=(0.0, 0.0),
                     spots: Optional[_Spots] = None, rails: Sequence = ()) -> dict:
    """The edge posts along every road of ``DELINEATOR_CLASSES``.
    ``roads``: every written road (the others are the junctions to keep
    clear of). ``keep_out``: geometries no post stands on, grown by their
    margins (bridge decks, tunnel mouths, OSM guard rails, lamps,
    buildings, poles, water, railway beds). ``rails``: the lines of the
    carriageway rails the generator laid (#467); a post stands behind one
    (#603). ``{"posts": [Delineator], "stats": {...}}``; the stats'
    ``skipped_by`` counts the left-out posts by ``SKIP_REASONS``."""
    stats = _empty_stats()
    spots = spots if spots is not None else _Spots(DELINEATOR_MIN_GAP_M)
    ground = _Ground(roads, keep_out, bounds)
    rail_lines = _Rails(rails)
    posts: list[Delineator] = []
    refs: set = set()
    for road in ground.roads:
        if not wants_posts(road):
            continue
        try:
            placed, skipped, behind = _line_road(road, ground, spots, rail_lines)
        except Exception:  # noqa: BLE001 - one road must not cost the rest
            logger.warning("Could not line road %s with edge posts", road.osm_id, exc_info=True)
            continue
        stats["roads"] += 1
        stats["lined_m"] += road.line.length
        stats["skipped"] += sum(skipped.values())
        for reason, n in skipped.items():
            stats["skipped_by"][reason] = stats["skipped_by"].get(reason, 0) + n
        stats["behind_rail"] += behind
        stats["posts"] += len(placed)
        stats["by_class"][road.highway] = stats["by_class"].get(road.highway, 0) + len(placed)
        if getattr(road, "motorroad", "") == "yes":
            stats["motorroads"] += 1
        if getattr(road, "ref", ""):
            refs.add(road.ref)
        posts += placed
    stats["lined_m"] = round(stats["lined_m"], 1)
    stats["refs"] = sorted(refs)[:20]
    return {"posts": posts, "stats": stats}
