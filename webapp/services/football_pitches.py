"""Football pitches (#736): a goal in the middle of each short side, facing
into the pitch. Numbers and their source: config.land_use_sites.

``football_pitches`` finds the pitches; unlike the other sites two that touch
stay two, so ``services.land_use_sites.site_areas`` is not used for them.
``plan_football_pitch`` places the two goals of one.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace

from config.land_use_sites import (
    FOOTBALL_SPORTS,
    GOAL_BUILDING_CLEARANCE_M,
    GOAL_FENCE_CLEARANCE_M,
    GOAL_FRONT_M,
    GOAL_INSET_M,
    GOAL_MAX_SHIFT_M,
    GOAL_POLE_CLEARANCE_M,
    GOAL_POST,
    GOAL_ROAD_CLEARANCE_M,
    GOAL_SHIFT_STEP_M,
    PITCH_MAX_AREA_M2,
    PITCH_MAX_OVERLAP,
    PITCH_MIN_AREA_M2,
    PITCH_MIN_ASPECT,
    PITCH_MIN_FILL,
    PITCH_TYPES,
)
from services.land_use_sites import (
    FOOTBALL,
    SiteObject,
    SitePlan,
    footprint,
    long_side_bearing,
    road_cut,
    union,
)

logger = logging.getLogger(__name__)


def is_football(props: dict) -> bool:
    """A pitch whose ``sport`` names football, alone or among others
    (``soccer;ice_skating``)."""
    if props.get("type") not in PITCH_TYPES:
        return False
    sports = {s.strip().lower() for s in (props.get("sport") or "").split(";")}
    return bool(sports & FOOTBALL_SPORTS)


def pitch_shape(poly) -> tuple[float, float]:
    """``(fill, aspect)``: the share of its minimum rotated rectangle the
    outline fills, and that rectangle's long side over its short one."""
    rect = poly.minimum_rotated_rectangle
    if rect.geom_type != "Polygon" or rect.area <= 0.0:
        return 0.0, 0.0
    c = list(rect.exterior.coords)
    a, b = math.dist(c[0], c[1]), math.dist(c[1], c[2])
    return poly.area / rect.area, max(a, b) / max(min(a, b), 1e-9)


def football_pitches(land_use_features, local_polygon, bounds=None) -> tuple[list, dict]:
    """``([(FOOTBALL, key, polygon)], stats)``: the pitches that get goals,
    in terrain metres, sorted by key. Left out, each counted in ``stats``:
    one of another size (``size``) or shape (``shape``), one the terrain's
    edge cuts (``edge``), and one mostly inside a larger one (``overlap``: a
    small pitch marked across a big one)."""
    import shapely
    from shapely.geometry import box, shape

    stats = {"considered": 0, "size": 0, "shape": 0, "edge": 0, "overlap": 0}
    terrain = box(0.0, 0.0, bounds[0], bounds[1]) if bounds else None
    found = []
    for n, feature in enumerate((land_use_features or {}).get("features") or []):
        props = feature.get("properties") or {}
        if (not is_football(props)
                or (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon")):
            continue
        try:
            local = local_polygon(shape(feature["geometry"]))
        except Exception:  # noqa: BLE001 - one bad outline must not cost the rest
            logger.warning("Could not read a football pitch outline", exc_info=True)
            continue
        ident = props.get("osm_id")
        ident = str(ident) if ident is not None else f"n{n}"
        parts = [] if local is None else [
            p for p in getattr(local, "geoms", [local]) if p.geom_type == "Polygon" and not p.is_empty]
        for k, part in enumerate(parts):
            if terrain is not None and not terrain.intersects(part):
                continue
            stats["considered"] += 1
            if not PITCH_MIN_AREA_M2 <= part.area <= PITCH_MAX_AREA_M2:
                stats["size"] += 1
                continue
            fill, aspect = pitch_shape(part)
            if fill < PITCH_MIN_FILL or aspect < PITCH_MIN_ASPECT:
                stats["shape"] += 1
                continue
            if terrain is not None and not terrain.contains(part):
                stats["edge"] += 1
                continue
            found.append((f"{FOOTBALL} {ident}" + (f".{k + 1}" if k else ""), part))

    # The largest first; the key settles a tie (one pitch mapped twice).
    found.sort(key=lambda t: (-t[1].area, t[0]))
    tree = shapely.STRtree([p for _, p in found]) if found else None
    kept: set[int] = set()
    for i, (_, part) in enumerate(found):
        if any(j in kept and found[j][1].intersection(part).area > PITCH_MAX_OVERLAP * part.area
               for j in tree.query(part)):
            stats["overlap"] += 1
            continue
        kept.add(i)
    return sorted((FOOTBALL, *found[i]) for i in kept), stats


def goal_zone(goal: SiteObject):
    """The ground nothing may stand on for ``goal``: its box, and
    ``GOAL_FRONT_M`` in front of it."""
    x1, y1, _ = goal.prefab.maxs
    return footprint(replace(goal.prefab, maxs=(x1, y1, GOAL_FRONT_M)), goal.x, goal.z, goal.yaw)


def plan_football_pitch(key: str, area, roads=(), boxes=(), blocked=None, existing=None,
                        others=(), level=None, poles=()) -> SitePlan:
    """The two goals of one pitch, or none: a goal alone is no pitch.

    Each stands on the pitch's long axis, ``GOAL_INSET_M`` inside the
    outline, its whole box on the pitch. Where a road, a building, a mapped
    fence or hedge (``existing``) or power pole (``poles``, Points),
    ``blocked`` ground, another pitch (``others``) or uneven ground
    (``level(object)`` is false) is in its zone (``goal_zone``), it moves in
    by steps, at most ``GOAL_MAX_SHIFT_M``."""
    from shapely.geometry import LineString
    from shapely.prepared import prep

    plan = SitePlan(FOOTBALL, key, area)
    plan.stats = {"goals": 0}
    cut = union([b.buffer(GOAL_BUILDING_CLEARANCE_M, join_style="mitre") for b in boxes]
                + [road_cut(roads, GOAL_ROAD_CLEARANCE_M), blocked, *others]
                + [p.buffer(GOAL_POLE_CLEARANCE_M) for p in poles]
                + [existing.buffer(GOAL_FENCE_CLEARANCE_M) if existing is not None else None])
    inside = prep(area.difference(cut) if cut is not None else area)
    bearing = long_side_bearing(area)
    middle = area.minimum_rotated_rectangle.centroid
    s, c = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
    reach = area.length
    goals = []
    for sign in (1.0, -1.0):
        ray = LineString([(middle.x, middle.y),
                          (middle.x + sign * s * reach, middle.y + sign * c * reach)])
        # How far the outline is from the middle, this way.
        end = max((math.dist((middle.x, middle.y), p)
                   for g in _parts(ray.intersection(area)) for p in g.coords), default=0.0)
        yaw = bearing + (180.0 if sign > 0 else 0.0)      # local +Z back to the middle
        for step in range(int(round(GOAL_MAX_SHIFT_M / GOAL_SHIFT_STEP_M)) + 1):
            d = sign * (end - GOAL_INSET_M - step * GOAL_SHIFT_STEP_M)
            obj = SiteObject(GOAL_POST, middle.x + d * s, middle.y + d * c, yaw % 360.0, key, "goal")
            if inside.contains(goal_zone(obj)) and (level is None or level(obj)):
                goals.append(obj)
                break
    if len(goals) == 2:
        plan.objects = goals
        plan.stats["goals"] = 2
    return plan


def _parts(geometry) -> list:
    return [g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type == "LineString" and not g.is_empty]
