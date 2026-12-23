"""Cemeteries, allotments, playgrounds (#566) and football pitches (#736):
what stands inside the land-use areas, planned once per map (config.land_use_sites).

Each area becomes a ``SitePlan``: its prefabs (graves and headstones, sheds,
play equipment, goals), what grows in it (trees round a cemetery, beds in the
allotment plots) and the stretches of its wall or fence, with a gate gap
towards the nearest road. ``services.cemeteries``, ``services.allotments``,
``services.playgrounds`` and ``services.football_pitches`` plan one area each; this module finds the
areas, shares the enclosure and the geometry, applies the map's caps and
turns the plans into entities. The generator writes the prefabs and plants
into props.layer and lays the walls and fences through the barrier chain
(``services.barriers.plan_barriers(extra=...)``), so a wall opens where a
road crosses it and keeps off buildings and water as any OSM wall does.

Everything is in terrain-local metres (x east, z north). Yaw is the compass
bearing of the prefab's local +Z, clockwise.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from config.land_use_sites import (
    ALLOTMENT_TYPES,
    CEMETERY_TYPES,
    GRAVE_MAX_PER_MAP,
    ALLOTMENT_MAX_PLOTS,
    ALLOTMENT_MAX_VEGETABLES,
    PLAY_MAX_DROP_M,
    PLAYGROUND_TYPES,
    SITES_SEED,
    SitePrefab,
)

logger = logging.getLogger(__name__)

CEMETERY, ALLOTMENTS, PLAYGROUND = "cemetery", "allotments", "playground"
FOOTBALL = "football_pitch"      # found by services.football_pitches, not site_areas

# The barrier kind of each enclosure, as the barriers block counts it.
FENCE_KIND = {CEMETERY: "cemetery_wall", ALLOTMENTS: "allotment_fence"}
# A barrier run's key starts with one of these (``_barrier_block`` writes it
# in place of an OSM way id).
SITE_KEY_PREFIXES: tuple[str, ...] = (f"{CEMETERY} ", f"{ALLOTMENTS} ")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def local_to_world(cx: float, cz: float, yaw: float, lx, lz):
    """Terrain coordinates of local offsets ``(lx, lz)`` of an entity at
    ``(cx, cz)`` turned by ``yaw``: local +Z goes to (sin, cos), local +X to
    (cos, -sin) (the rotation config.buildings measured)."""
    a = math.radians(yaw)
    s, c = math.sin(a), math.cos(a)
    return cx + lx * c + lz * s, cz - lx * s + lz * c


def footprint(prefab: SitePrefab, x: float, z: float, yaw: float, grow_m: float = 0.0):
    """The prefab's measured box on the ground (shapely Polygon), turned by
    ``yaw`` and grown by ``grow_m`` on every side."""
    from shapely.geometry import Polygon

    x0, x1 = prefab.mins[0] - grow_m, prefab.maxs[0] + grow_m
    z0, z1 = prefab.mins[2] - grow_m, prefab.maxs[2] + grow_m
    return Polygon([local_to_world(x, z, yaw, lx, lz)
                    for lx, lz in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))])


def long_side_bearing(poly) -> float:
    """The compass bearing (0..180) of ``poly``'s long side, from its
    minimum rotated rectangle (as the hay bale rows, #481)."""
    from services.hay_bales import _row_bearing

    return _row_bearing(poly)


def axes(bearing: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors (east, north) along ``bearing`` and 90 degrees clockwise
    of it."""
    b = math.radians(bearing)
    along = np.array([math.sin(b), math.cos(b)])
    return along, np.array([along[1], -along[0]])


def unit(key: str, what: str) -> float:
    """A number in [0, 1) fixed by the site and what it is for."""
    digest = hashlib.sha256(f"{SITES_SEED}:{what}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def rng_for(key: str, what: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{SITES_SEED}:{what}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def weighted(rng: np.random.Generator, weights: dict):
    """A key of ``weights`` drawn by its weight (keys in sorted order, so
    the draw is the same every run)."""
    keys = sorted(weights)
    p = np.array([float(weights[k]) for k in keys])
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def union(geoms) -> object:
    import shapely

    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return shapely.union_all(geoms) if geoms else None


def near_roads(roads, geom, reach: float):
    """The ``(line, half)`` of ``roads`` within ``reach`` of ``geom``."""
    return [(line, half) for line, half in roads if line.distance(geom) <= reach]


def road_cut(roads, clearance: float):
    """The ground ``roads`` cover, each grown by its half width plus
    ``clearance``."""
    return union(line.buffer(half + clearance) for line, half in roads)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

@dataclass
class SiteObject:
    """One prefab of a site."""

    prefab: SitePrefab
    x: float
    z: float
    yaw: float
    site: str
    kind: str          # "grave", "headstone", "shed", "play", "goal"

    def footprint(self, grow_m: float = 0.0):
        return footprint(self.prefab, self.x, self.z, self.yaw, grow_m)


@dataclass
class SitePlan:
    """What one land-use area gets."""

    kind: str
    key: str
    area: object
    objects: list[SiteObject] = field(default_factory=list)
    plantings: list = field(default_factory=list)     # services.gardens.Planting
    fence: list = field(default_factory=list)         # LineStrings
    family: Optional[str] = None
    gate: object = None                               # shapely Point or None
    stats: dict = field(default_factory=dict)

    def of_kind(self, kind: str) -> list[SiteObject]:
        return [o for o in self.objects if o.kind == kind]


def enclosure(area, inset: float, roads, gate_width: float, reach: float, existing=None,
              existing_m: float = 3.0):
    """The wall or fence round ``area``, ``inset`` inside its outline:
    ``(stretches, gate)``. The gate is a gap of ``gate_width`` where the
    outline comes nearest the nearest road within ``reach``; no gate when a
    road already crosses the outline (the barrier chain opens the wall
    there) or none is near. Where a mapped barrier or hedge (``existing``)
    runs within ``existing_m`` of the outline, it encloses the area already
    and no stretch is laid there."""
    import shapely
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points

    inner = area.buffer(-inset, join_style="mitre")
    if inner.is_empty:
        return [], None
    rings = [p.exterior for p in getattr(inner, "geoms", [inner])
             if p.geom_type == "Polygon" and p.area > 1.0]
    if not rings:
        return [], None
    outline = shapely.union_all(rings)
    near = near_roads(roads, area, reach)
    gate = None
    crossed = any(line.buffer(half).intersects(outline) for line, half in near)
    if near and not crossed:
        # Where the way from the area's middle to the nearest road leaves
        # the outline: the middle of the side facing the road, not the
        # corner that happens to come nearest.
        middle = area.representative_point()
        line = min(near, key=lambda r: r[0].distance(middle))[0]
        target = nearest_points(middle, line)[1]
        hits = LineString([(middle.x, middle.y), (target.x, target.y)]).intersection(outline)
        points = [g for g in getattr(hits, "geoms", [hits]) if g.geom_type == "Point"]
        gate = (min(points, key=lambda p: p.distance(target)) if points
                else nearest_points(outline, line)[0])
    stretches = outline
    if gate is not None:
        stretches = stretches.difference(Point(gate.x, gate.y).buffer(gate_width / 2.0))
    if existing is not None and not existing.is_empty:
        stretches = stretches.difference(existing.buffer(existing_m))
    if stretches.is_empty:
        return [], gate
    if stretches.geom_type == "MultiLineString":
        stretches = shapely.line_merge(stretches)
    parts = [p for p in getattr(stretches, "geoms", [stretches])
             if p.geom_type in ("LineString", "LinearRing") and p.length > 0.0]
    return [LineString(p.coords) for p in parts], gate


# ---------------------------------------------------------------------------
# The map's areas
# ---------------------------------------------------------------------------

def site_kind(land_use_type: Optional[str]) -> Optional[str]:
    if land_use_type in CEMETERY_TYPES:
        return CEMETERY
    if land_use_type in ALLOTMENT_TYPES:
        return ALLOTMENTS
    if land_use_type in PLAYGROUND_TYPES:
        return PLAYGROUND
    return None


def site_areas(land_use_features, local_polygon, bounds=None) -> list[tuple[str, str, object]]:
    """``(kind, key, polygon)`` per area, in terrain metres, sorted by key.
    Overlapping areas of one kind are one site (a ``landuse=cemetery``
    round an ``amenity=grave_yard``), keyed by the lowest OSM id among
    them; each is cut to the terrain (``bounds`` = width, depth)."""
    from shapely.geometry import box, shape

    by_kind: dict[str, list[tuple[str, object]]] = {}
    for n, feature in enumerate((land_use_features or {}).get("features") or []):
        props = feature.get("properties") or {}
        kind = site_kind(props.get("type"))
        if kind is None or (feature.get("geometry") or {}).get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            local = local_polygon(shape(feature["geometry"]))
        except Exception:  # noqa: BLE001 - one bad outline must not cost the rest
            logger.warning("Could not read a %s outline", kind, exc_info=True)
            continue
        if local is None or local.is_empty:
            continue
        ident = props.get("osm_id")
        by_kind.setdefault(kind, []).append((str(ident) if ident is not None else f"n{n}", local))
    terrain = box(1.0, 1.0, bounds[0] - 1.0, bounds[1] - 1.0) if bounds else None
    out = []
    for kind, items in by_kind.items():
        merged = union(p for _, p in items)
        if merged is None:
            continue
        if terrain is not None:
            merged = merged.intersection(terrain)
        for part in getattr(merged, "geoms", [merged]):
            if part.geom_type != "Polygon" or part.area < 1.0:
                continue
            ids = sorted((i for i, p in items if p.intersects(part)),
                         key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
            out.append((kind, f"{kind} {ids[0] if ids else len(out)}", part))
    # Two parts of one feature (a cut by the terrain edge) get the same id.
    seen: dict[str, int] = {}
    keyed = []
    for kind, key, part in sorted(out, key=lambda t: (t[1], t[2].centroid.x, t[2].centroid.y)):
        seen[key] = seen.get(key, 0) + 1
        keyed.append((kind, key if seen[key] == 1 else f"{key}.{seen[key]}", part))
    return keyed


def plan_sites(areas, roads=(), boxes=(), blocked=None, existing=None,
               whole_play=None, level=None, poles=()) -> tuple[list[SitePlan], dict]:
    """Plan every area of ``site_areas`` and ``football_pitches``.

    ``roads``: ``(LineString, half width)`` per road as built. ``boxes``:
    the placed buildings' boxes (Polygons). ``blocked``: one geometry
    nothing stands on (water, railway beds, bridge decks, buildings) or
    None. ``existing``: the mapped barriers and hedges (one geometry or
    None). ``whole_play``: a pack's whole playground
    (``services.playgrounds.plan_playground``). ``level(object)``: whether the
    ground is level enough for it. ``poles``: the mapped power poles
    (Points), which a football goal keeps off. The caps apply in key order.
    Returns ``(plans, stats)``."""
    import shapely

    from services.allotments import plan_allotments
    from services.cemeteries import plan_cemetery
    from services.football_pitches import plan_football_pitch
    from services.playgrounds import plan_playground

    roads = [(line, float(half)) for line, half in roads if line is not None and not line.is_empty]
    road_tree = shapely.STRtree([line for line, _ in roads]) if roads else None
    boxes = [b for b in boxes if b is not None and not b.is_empty]
    box_tree = shapely.STRtree(boxes) if boxes else None
    blocked_parts = [g for g in (getattr(blocked, "geoms", None) or ([blocked] if blocked is not None else []))
                     if g is not None and not g.is_empty]
    blocked_tree = shapely.STRtree(blocked_parts) if blocked_parts else None

    pitches = [(key, area) for kind, key, area in areas if kind == FOOTBALL]
    pitch_tree = shapely.STRtree([a for _, a in pitches]) if pitches else None

    def local(area, reach):
        zone = area.buffer(reach)
        r = [roads[i] for i in road_tree.query(zone)] if road_tree is not None else []
        b = [boxes[i] for i in box_tree.query(zone)] if box_tree is not None else []
        k = union(blocked_parts[i] for i in blocked_tree.query(zone)) if blocked_tree is not None else None
        return r, b, k

    stats = {"cemeteries": 0, "allotments": 0, "playgrounds": 0, "failed": 0,
             "capped_graves": 0, "capped_plots": 0, "capped_vegetables": 0}
    if pitches:
        stats.update(football_pitches=0, football_no_room=0)
    plans: list[SitePlan] = []
    graves_left, plots_left = GRAVE_MAX_PER_MAP, ALLOTMENT_MAX_PLOTS
    vegetables_left = ALLOTMENT_MAX_VEGETABLES
    for kind, key, area in areas:
        try:
            if kind == CEMETERY:
                r, b, k = local(area, 160.0)
                plan = plan_cemetery(key, area, r, b, k, existing, max_graves=graves_left)
                graves_left -= len(plan.of_kind("grave"))
                stats["capped_graves"] += int(plan.stats.get("capped", 0))
                stats["cemeteries"] += 1
            elif kind == ALLOTMENTS:
                r, b, k = local(area, 160.0)
                plan = plan_allotments(key, area, r, b, k, existing, max_plots=plots_left,
                                       max_vegetables=vegetables_left)
                plots_left -= int(plan.stats.get("plots", 0))
                vegetables_left -= int(plan.stats.get("vegetables", 0))
                stats["capped_plots"] += int(plan.stats.get("capped", 0))
                stats["capped_vegetables"] += int(plan.stats.get("capped_vegetables", 0))
                stats["allotments"] += 1
            elif kind == FOOTBALL:
                r, b, k = local(area, 10.0)
                x0, z0, x1, z1 = area.bounds
                near = (shapely.clip_by_rect(existing, x0 - 5.0, z0 - 5.0, x1 + 5.0, z1 + 5.0)
                        if existing is not None else None)
                others = [pitches[i][1] for i in pitch_tree.query(area) if pitches[i][0] != key]
                posts = [p for p in poles if p.distance(area) < 10.0]
                plan = plan_football_pitch(key, area, r, b, k, near, others, level, posts)
                stats["football_pitches" if plan.objects else "football_no_room"] += 1
                if not plan.objects:
                    continue
            else:
                r, b, k = local(area, 10.0)
                plan = plan_playground(key, area, r, b, k, whole=whole_play, level=level)
                stats["playgrounds"] += 1
        except Exception:  # noqa: BLE001 - one bad site must not cost the map
            logger.warning("Planning %s failed", key, exc_info=True)
            stats["failed"] += 1
            continue
        plans.append(plan)
    return plans, stats


# ---------------------------------------------------------------------------
# Entities, fences, counts
# ---------------------------------------------------------------------------

def object_height(obj: SiteObject, heights) -> Optional[float]:
    """The ``coords`` Y of ``obj``: 0 for a RELATIVE_Y prefab (height above
    the terrain); the ground's height at its origin otherwise, or None when
    the ground is unknown there or its box's corners lie more than
    ``PLAY_MAX_DROP_M`` above or below it."""
    if obj.prefab.relative_y:
        return 0.0
    if heights is None:
        return None
    xs, zs = obj.footprint().exterior.coords.xy
    ys = heights.at(np.append(np.asarray(xs[:4]), obj.x), np.append(np.asarray(zs[:4]), obj.z))
    if not np.all(np.isfinite(ys)):
        return None
    y = float(ys[-1])
    if float(np.max(np.abs(ys[:-1] - y))) > PLAY_MAX_DROP_M:
        return None
    return y


def site_entities(plans: Sequence[SitePlan], heights) -> list[dict]:
    """``{"path", "guid", "cls", "coords", "yaw", "object"}`` per prefab
    that can stand (``object_height``)."""
    out = []
    for plan in plans:
        for obj in plan.objects:
            y = object_height(obj, heights)
            if y is None:
                continue
            yaw = ((obj.yaw + 180.0) % 360.0) - 180.0
            out.append({"path": obj.prefab.path, "guid": obj.prefab.guid, "cls": obj.prefab.cls,
                        "coords": (obj.x, y, obj.z), "yaw": round(yaw, 2), "object": obj})
    return out


def fence_lines(plans: Sequence[SitePlan]) -> list[tuple[object, str, str, str]]:
    """``(line, barrier kind, WallFamily, run key)`` per stretch of wall
    or fence, for ``plan_barriers(extra=...)``."""
    from config.barriers import FAMILIES

    out = []
    for plan in plans:
        kind = FENCE_KIND.get(plan.kind)
        if kind is None or plan.family is None:
            continue
        for n, line in enumerate(plan.fence):
            out.append((line, kind, FAMILIES[plan.family], plan.key if n == 0 else f"{plan.key}.{n}"))
    return out


def sites_summary(counts: dict) -> str:
    """One sentence on what the sites got, from the generator's
    ``land_use_site_counts``, or "" when nothing was placed."""

    def n(key: str) -> int:
        return int(counts.get(key, 0) or 0)

    def plural(k: int, one: str, many: str) -> str:
        return f"{k} {one if k == 1 else many}"

    parts = []
    if n(CEMETERY):
        parts.append(
            f"{plural(n(CEMETERY), 'cemetery', 'cemeteries')} with {n('grave')} graves "
            f"({n('headstone')} headstones) and {n('cemetery_trees')} trees inside a stone wall")
    if n(ALLOTMENTS):
        parts.append(
            f"{plural(n(ALLOTMENTS), 'allotment area', 'allotment areas')} of {n('plots')} plots "
            f"with {n('shed')} sheds and {n('vegetables')} vegetables inside a wooden fence")
    if n(PLAYGROUND):
        parts.append(
            f"{plural(n(PLAYGROUND), 'playground', 'playgrounds')} with "
            f"{plural(n('play'), 'piece', 'pieces')} of play equipment")
    if n(FOOTBALL):
        parts.append(
            f"{plural(n(FOOTBALL), 'football pitch', 'football pitches')} with {n('goal')} goals")
    if not parts:
        return ""
    return "; ".join(parts)
