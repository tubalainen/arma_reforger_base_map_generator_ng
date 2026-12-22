"""A playground (#566): three to five pieces of play equipment, a few metres
apart, clear of each other, the area's edge, buildings and roads. Numbers
and their source: config.land_use_sites.
"""

from __future__ import annotations

import math

from config.land_use_sites import (
    PLAY_BUILDING_CLEARANCE_M,
    PLAY_CLEARANCE_M,
    PLAY_COUNT_WEIGHTS,
    PLAY_EDGE_M,
    PLAY_PIECE_WEIGHTS,
    PLAY_PIECES,
    PLAY_ROAD_CLEARANCE_M,
    PLAY_STEP_M,
)
from services.land_use_sites import (
    PLAYGROUND,
    SiteObject,
    SitePlan,
    long_side_bearing,
    rng_for,
    road_cut,
    union,
    weighted,
)

_TRIES = 60


def play_ground(area, roads=(), boxes=(), blocked=None):
    """Where a piece may stand: ``PLAY_EDGE_M`` inside the area, off
    buildings, roads and ``blocked``."""
    zone = area.buffer(-PLAY_EDGE_M, join_style="mitre")
    if zone.is_empty:
        return zone
    cut = union([b.buffer(PLAY_BUILDING_CLEARANCE_M, join_style="mitre") for b in boxes]
                + [road_cut(roads, PLAY_ROAD_CLEARANCE_M), blocked])
    return zone.difference(cut) if cut is not None else zone


def _whole_playground(key: str, whole, zone, middle, level):
    """The pack's whole playground (#766) at ``middle`` or, where it does not
    fit there, a few metres off, along the area or across it; or None."""
    from shapely.prepared import prep

    inside = prep(zone)
    bearing = long_side_bearing(zone)
    spots = [(0.0, 0.0)] + [(d * math.sin(a), d * math.cos(a)) for d in (1.5, 3.0, 5.0)
                            for a in (math.radians(b) for b in range(0, 360, 45))]
    for dx, dz in spots:
        for yaw in (bearing - 90.0, bearing):        # its long side is local X
            obj = SiteObject(whole, middle.x + dx, middle.y + dz, yaw, key, "play")
            if inside.contains(obj.footprint()) and (level is None or level(obj)):
                return obj
    return None


def plan_playground(key: str, area, roads=(), boxes=(), blocked=None,
                    whole=None, level=None) -> SitePlan:
    """The pieces of one playground: the first as near the area's middle as
    it fits, each next a step of ``PLAY_STEP_M`` from one already placed. ``whole``: a
    pack's playground in one prefab, which takes the place of the pieces
    where it has room and ``level(object)`` ground."""
    from shapely.ops import polylabel
    from shapely.prepared import prep

    plan = SitePlan(PLAYGROUND, key, area)
    zone = play_ground(area, roads, boxes, blocked)
    rng = rng_for(key, "play")
    want = int(weighted(rng, PLAY_COUNT_WEIGHTS))
    pool = dict(PLAY_PIECE_WEIGHTS)
    names = []
    for _ in range(min(want, len(pool))):
        name = weighted(rng, pool)
        names.append(name)
        del pool[name]
    plan.stats = {"wanted": want, "pieces": 0}
    if zone.is_empty or zone.area < 1.0:
        return plan
    inside = prep(zone)
    biggest = max(getattr(zone, "geoms", [zone]), key=lambda g: g.area)
    try:
        start = polylabel(biggest, tolerance=0.5)
    except Exception:  # noqa: BLE001 - a degenerate outline: its point on surface
        start = biggest.representative_point()
    if whole is not None:
        placed = _whole_playground(key, whole, biggest, start, level)
        if placed is not None:
            plan.objects.append(placed)
            plan.stats = {"wanted": 1, "pieces": 1}
            return plan
    x0, z0, x1, z1 = zone.bounds
    taken = []        # grown footprints
    for name in names:
        prefab = PLAY_PIECES[name]
        for attempt in range(_TRIES):
            yaw = float(rng.uniform(-180.0, 180.0))
            if not plan.objects:
                if attempt == 0:
                    x, z = start.x, start.y
                else:
                    x, z = float(rng.uniform(x0, x1)), float(rng.uniform(z0, z1))
            else:
                base = plan.objects[int(rng.integers(len(plan.objects)))]
                d = float(rng.uniform(*PLAY_STEP_M))
                a = float(rng.uniform(0.0, 2.0 * math.pi))
                x, z = base.x + d * math.sin(a), base.z + d * math.cos(a)
            obj = SiteObject(prefab, x, z, yaw, key, "play")
            if not inside.contains(obj.footprint()):
                continue
            grown = obj.footprint(PLAY_CLEARANCE_M / 2.0)
            if any(grown.intersects(t) for t in taken):
                continue
            plan.objects.append(obj)
            taken.append(grown)
            break
    plan.stats["pieces"] = len(plan.objects)
    return plan
