"""White edge posts (kantstolpar) along the major roads (#590).

Owner's request, 2026-12-17: the white reflector posts that line Swedish
motorways, trunk roads and the bigger primary roads, and (#603) on a
Swedish map every numbered road: Europaväg, riksväg and länsväg, placed the way Everon
and Arland place theirs. The vanilla measurements behind every number are in
``config.road_delineators``.

A post stands at stations along the centre line ``DELINEATOR_SPACING_M``
apart, in a curve too (vanilla does not set them closer), just outside the
built edge, its local +Z at the road as vanilla turns it. A two-way road
gets a pair, one on each side; a one-way carriageway (half of a motorway)
its right, outer edge only. None
stands at a junction (another road's built edge), on or beside a bridge
deck, in a tunnel or at its mouth, along a guard rail (it has its own
reflectors), by a lamp, on a building, a pole, water or a railway bed. A
blocked post slides along the road, never to the other side (the pairs
would go lopsided), and is left out when it finds no room.

Pure geometry in terrain metres (x east, z north): the project generator
gathers the inputs and writes the layer. The road and ground helpers are
the street lights' (#467).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from config.road_delineators import (
    DELINEATOR_CLASSES,
    DELINEATOR_EDGE_OFFSET_M,
    DELINEATOR_JUNCTION_CLEAR_M,
    DELINEATOR_MIN_GAP_M,
    DELINEATOR_NUMBERED_EXCLUDED,
    DELINEATOR_PREFAB,
    DELINEATOR_REF_PATTERN,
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
# on something in keep_out (a guard rail, a lamp, a building ...), too close
# to another road's built edge, or too close to another post.
SKIP_REASONS = ("terrain", "keep_out", "junction", "spacing")

_REF = re.compile(DELINEATOR_REF_PATTERN)


def _empty_stats() -> dict:
    return {
        "roads": 0, "lined_m": 0.0, "posts": 0, "skipped": 0, "skipped_by": {},
        "by_class": {}, "by_number": 0, "motorroads": 0, "refs": [],
    }


def numbered(road: LightRoad) -> bool:
    """#603: whether ``road`` carries a Swedish road number (``ref``, one of
    several split by ``;``) and is a road a post lines (not a service way,
    path, track or slip road)."""
    hw = road.highway or ""
    if hw in DELINEATOR_NUMBERED_EXCLUDED or hw.endswith("_link"):
        return False
    refs = [r.strip() for r in (getattr(road, "ref", "") or "").split(";")]
    return any(_REF.match(r) for r in refs if r)


def wants_posts(road: LightRoad, by_number: bool = False) -> bool:
    """Whether ``road`` gets edge posts at all: its class is one of
    ``DELINEATOR_CLASSES`` (not a slip road), or (``by_number``, a map in
    ``DELINEATOR_NUMBERED_COUNTRIES``) it carries a road number (#603); and
    it is no bridge or tunnel."""
    by_class = road.highway in DELINEATOR_CLASSES and not road.highway.endswith("_link")
    if not by_class and not (by_number and numbered(road)):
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
           spots: _Spots) -> tuple[Optional[tuple[float, float, float]], str]:
    """Where the post at station ``s`` on ``side`` stands, sliding along
    the road up to ``DELINEATOR_SLIDE_SHARE`` of the step; ``(None,
    reason)`` when there is no room, the reason (``SKIP_REASONS``) the
    unshifted spot failed for. Never the other side."""
    from shapely.geometry import Point

    line = road.line
    shifts = [0.0]
    d = DELINEATOR_SLIDE_STEP_M
    while d <= DELINEATOR_SLIDE_SHARE * step + 1e-6:
        shifts += [d, -d]
        d += DELINEATOR_SLIDE_STEP_M
    reach = road.half + DELINEATOR_EDGE_OFFSET_M
    first = ""
    for shift in shifts:
        t = s + shift
        if t < 0.0 or t > line.length:
            continue
        (tx, tz), foot = _tangent(line, t)
        nx, nz = -tz * side, tx * side          # left of the way for side = +1
        x, z = foot.x + nx * reach, foot.y + nz * reach
        p = Point(x, z)
        reason = ""
        if not ground.inside.contains(p):
            reason = "terrain"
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
        return (x, z, _yaw_towards(-nx, -nz)), ""
    return None, first or "terrain"


def _line_road(road: LightRoad, ground: _Ground, spots: _Spots) -> tuple[list, dict]:
    """The posts along one road, and the stations that found no room by
    reason."""
    placed: list[Delineator] = []
    skipped: dict = {}
    for t in stations(road.line.length):
        for side in _sides(road):
            spot, reason = _place(road, t, side, DELINEATOR_SPACING_M, ground, spots)
            if spot is None:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            x, z, yaw = spot
            spots.add(x, z)
            placed.append(Delineator(DELINEATOR_PREFAB, x, z, yaw, road.osm_id, side))
    return placed, skipped


def plan_delineators(roads: Sequence[LightRoad], keep_out: Sequence = (), bounds=(0.0, 0.0),
                     spots: Optional[_Spots] = None, by_number: bool = False) -> dict:
    """The edge posts along every road of ``DELINEATOR_CLASSES`` and, with
    ``by_number`` (a Swedish map, #603), every numbered road.
    ``roads``: every written road (the others are the junctions to keep
    clear of). ``keep_out``: geometries no post stands on, grown by their
    margins (bridge decks, tunnel mouths, guard rails, lamps, buildings,
    poles, water, railway beds). ``{"posts": [Delineator], "stats": {...}}``;
    the stats' ``skipped_by`` counts the left-out posts by ``SKIP_REASONS``,
    ``by_number`` the roads lined for their number alone."""
    stats = _empty_stats()
    spots = spots if spots is not None else _Spots(DELINEATOR_MIN_GAP_M)
    ground = _Ground(roads, keep_out, bounds)
    posts: list[Delineator] = []
    refs: set = set()
    for road in ground.roads:
        if not wants_posts(road, by_number):
            continue
        try:
            placed, skipped = _line_road(road, ground, spots)
        except Exception:  # noqa: BLE001 - one road must not cost the rest
            logger.warning("Could not line road %s with edge posts", road.osm_id, exc_info=True)
            continue
        stats["roads"] += 1
        stats["lined_m"] += road.line.length
        stats["skipped"] += sum(skipped.values())
        for reason, n in skipped.items():
            stats["skipped_by"][reason] = stats["skipped_by"].get(reason, 0) + n
        if road.highway not in DELINEATOR_CLASSES:
            stats["by_number"] += 1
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
