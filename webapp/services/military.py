"""Military areas (plan FEATURE_MAPPING_PLAN.md 5 C): what a base looks like.

Three parts, each usable without the next, all decided in ``config.military``:

1. **Perimeter.** Round every base (``landuse=military``, touching areas
   taken together) a fence or wall, laid by ``services.barriers`` like the
   OSM barriers (#389) and the fences round house plots (#466) and works
   (#562), open where a road goes through. At the opening on the best road a
   bar gate across the road and a guard post beside it. A stretch a mapped
   fence or wall already runs along is left out; a base too large to fence
   gets only its gate.
2. **Buildings.** ``mark_military_buildings`` retags, before the buildings
   are extracted, every building of unspecified use inside a base as
   ``building=military``; ``config.buildings`` gives that type the military
   size ladder. Civilian-tagged buildings (a church, a school) keep theirs,
   and an airfield's buildings stay the airfield's (#424).
3. **Points.** ``military=bunker`` nodes and small ways become bunkers;
   ``military=range`` the range building (``WatchtowerRange_USSR_01``; the
   base game has no control post building) behind its firing line, when the
   geometry says which end fires.

Everything after the buildings is in terrain-local metres (x east, z north).
Pure geometry: no layer text here.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from config.military import (
    BAR_GATE,
    BAR_GATE_POST_INNER_X,
    BAR_GATE_REST_INNER_X,
    BAR_GATE_SPAN_M,
    MILITARY_AREA_SKIPPED,
    MILITARY_FENCE_FAMILIES,
    MILITARY_FENCE_MAX_AREA_M2,
    MILITARY_GATE_EDGE_M,
    MILITARY_GATE_INSET_M,
    MILITARY_GATE_ROAD_RANK,
    MILITARY_JOIN_M,
    MILITARY_MAPPED_BARRIER_M,
    MILITARY_MIN_AREA_M2,
    MILITARY_MIN_RUN_M,
    MILITARY_ROAD_OPENING_M,
    MILITARY_SEED,
    MilitaryPrefab,
)

logger = logging.getLogger(__name__)


def _unit(key: str, what: str) -> float:
    """A number in [0, 1) fixed by ``key`` and what it is for."""
    digest = hashlib.sha256(f"{MILITARY_SEED}:{what}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _weighted(choices: dict, u: float):
    names = sorted(choices)
    total = float(sum(choices[n] for n in names))
    acc = 0.0
    for name in names:
        acc += choices[name] / total
        if u < acc:
            return name
    return names[-1]


def is_base(props: dict) -> bool:
    """A ``military`` feature that is a base: a landuse=military area that is
    not a training ground, danger area, airfield or range."""
    return props.get("kind") == "base" and (props.get("military") or "") not in MILITARY_AREA_SKIPPED


def base_polygons_wgs84(collection: Optional[dict]) -> list:
    """The bases of ``collection`` (osm_service ``military``) as shapely
    polygons in WGS84 (lon, lat)."""
    from shapely.geometry import shape

    out = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if not is_base(props) or geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            poly = shape(geom)
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception:  # noqa: BLE001 - a broken outline is no base
            continue
        if not poly.is_empty:
            out.append(poly)
    return out


# ---------------------------------------------------------------------------
# 2. Buildings
# ---------------------------------------------------------------------------

def mark_military_buildings(osm_data: dict, job=None) -> dict:
    """Decide the military buildings of ``osm_data["buildings"]``, in place,
    before they are extracted, and return counts.

    * A building tagged ``building=military|barracks|bunker`` (or
      ``military=barracks|bunker``, which osm_service turns into the
      building type) is military wherever it stands: config.buildings maps
      those types.
    * A building whose representative point lies inside a base, of a type in
      ``MILITARY_RETAG_TYPES``, becomes ``building=military``; its own type is
      kept as ``building_type_osm``. Any other type keeps its own (a church,
      a school), and so does a building on an aerodrome (``in_aerodrome``,
      #424: the airfield's rules decide its hangars).
    A map without a base or a military tag is left exactly as it was.
    """
    from shapely.geometry import shape
    from shapely.strtree import STRtree

    from config.military import MILITARY_BUILDING_TYPES, MILITARY_RETAG_TYPES

    stats = {"bases": 0, "tagged": 0, "inside": 0, "retagged": 0,
             "kept_civilian": 0, "kept_airfield": 0}
    buildings = (osm_data.get("buildings") or {}).get("features") or []
    bases = base_polygons_wgs84(osm_data.get("military"))
    stats["bases"] = len(bases)
    if not buildings:
        return stats
    index = STRtree(bases) if bases else None
    for feature in buildings:
        props = feature.setdefault("properties", {})
        btype = props.get("building_type") or "yes"
        if btype in MILITARY_BUILDING_TYPES:
            stats["tagged"] += 1
            continue
        if index is None:
            continue
        try:
            point = shape(feature["geometry"]).representative_point()
        except Exception:  # noqa: BLE001
            continue
        if not len(index.query(point, predicate="within")):
            continue
        stats["inside"] += 1
        if props.get("in_aerodrome"):
            stats["kept_airfield"] += 1
            continue
        # #880: or the mapper's own word for it (transportation, storage).
        if (btype not in MILITARY_RETAG_TYPES
                and props.get("osm_building_value") not in MILITARY_RETAG_TYPES):
            stats["kept_civilian"] += 1
            continue
        props["building_type_osm"] = btype
        props["building_type"] = "military"
        stats["retagged"] += 1
    if stats["tagged"] or stats["inside"]:
        message = (
            f"Military areas: {stats['bases']} base(s); {stats['retagged']} building(s) inside "
            f"become military, {stats['tagged']} tagged military, {stats['kept_civilian']} keep "
            f"their civilian use, {stats['kept_airfield']} are the airfield's"
        )
        logger.info(message)
        if job is not None:
            job.add_log(message, "info")
    return stats


# ---------------------------------------------------------------------------
# 1. Perimeter, gate and guard post
# ---------------------------------------------------------------------------

@dataclass
class Base:
    """One base in terrain metres: touching landuse=military areas taken
    together."""

    key: str
    osm_ids: tuple
    ground: object               # shapely Polygon (holes dropped)
    area_m2: float
    family: Optional[str]        # what it is enclosed with; None: too large
    fenced: bool = False         # a run was planned round it
    mapped_m: float = 0.0        # outline left to a mapped fence or wall


@dataclass
class Placement:
    """A prefab to stand on the ground: origin (x, z), yaw (compass bearing
    of local +Z), what it is for and which base or OSM object."""

    prefab: MilitaryPrefab
    x: float
    z: float
    yaw: float
    kind: str
    source: str

    @classmethod
    def centred(cls, prefab: "MilitaryPrefab", cx: float, cz: float, yaw: float,
                kind: str, source: str) -> "Placement":
        """The placement whose measured box is centred on (cx, cz)."""
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ox = prefab.centre_x * c + prefab.centre_z * s
        oz = -prefab.centre_x * s + prefab.centre_z * c
        return cls(prefab, cx - ox, cz - oz, yaw, kind, source)

    def footprint(self, grow_m: float = 0.0):
        from shapely import affinity
        from shapely.geometry import box

        p = self.prefab
        hx, hz = p.size_x / 2.0 + grow_m, p.size_z / 2.0 + grow_m
        local = box(p.centre_x - hx, p.centre_z - hz, p.centre_x + hx, p.centre_z + hz)
        turned = affinity.rotate(local, -self.yaw, origin=(0.0, 0.0))
        return affinity.translate(turned, self.x, self.z)


@dataclass
class Fence:
    key: str
    family: str
    line: object


@dataclass
class MilitaryPlan:
    bases: list = field(default_factory=list)
    fences: list = field(default_factory=list)
    placements: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def counts(self) -> dict:
        fam: dict[str, int] = {}
        for f in self.fences:
            fam[f.family] = fam.get(f.family, 0) + 1
        kinds: dict[str, int] = {}
        for p in self.placements:
            kinds[p.kind] = kinds.get(p.kind, 0) + 1
        return {
            "bases": len(self.bases),
            "fenced": sum(1 for b in self.bases if b.fenced),
            "too_large": sum(1 for b in self.bases if b.family is None),
            "fence_runs": len(self.fences),
            "families": fam,
            "placed": kinds,
            **{k: v for k, v in self.stats.items() if v},
        }


def _to_local(rings, transformer):
    pts = [{"x": float(c[0]), "y": float(c[1])} for c in rings]
    return [(p["x"], p["z"]) for p in transformer.transform_points(pts)]


def local_bases(collection: Optional[dict], transformer) -> list[Base]:
    """Every base of ``collection`` in terrain metres, touching ones joined,
    smallest key first."""
    import shapely
    from shapely.geometry import Polygon

    parts = []
    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        geom = feature.get("geometry") or {}
        if not is_base(props):
            continue
        polys = ([geom.get("coordinates") or []] if geom.get("type") == "Polygon"
                 else geom.get("coordinates") or [] if geom.get("type") == "MultiPolygon" else [])
        for rings in polys:
            if not rings or len(rings[0]) < 4:
                continue
            try:
                poly = Polygon(_to_local(rings[0], transformer),
                               [_to_local(r, transformer) for r in rings[1:] if len(r) >= 4])
                if not poly.is_valid:
                    poly = poly.buffer(0)
            except Exception:  # noqa: BLE001
                continue
            if not poly.is_empty:
                parts.append((str(props.get("osm_id")), poly))
    if not parts:
        return []
    joined = shapely.union_all([p for _, p in parts]).buffer(MILITARY_JOIN_M, join_style="mitre")
    joined = joined.buffer(-MILITARY_JOIN_M, join_style="mitre")
    bases = []
    for part in getattr(joined, "geoms", [joined]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        ids = sorted({k for k, p in parts if p.intersects(part)}, key=lambda s: (len(s), s))
        if not ids:
            continue
        ground = Polygon(part.exterior)
        area = ground.area
        family = (_weighted(MILITARY_FENCE_FAMILIES, _unit(ids[0], "family"))
                  if area <= MILITARY_FENCE_MAX_AREA_M2 else None)
        bases.append(Base(ids[0], tuple(ids), ground, area, family))
    bases.sort(key=lambda b: (len(b.key), b.key))
    return bases


@dataclass
class Road:
    """A road as written: centre line (terrain metres), half its built
    width, its OSM class."""

    line: object
    half: float
    highway: str
    osm_id: object = None


def _bearing(dx: float, dz: float) -> float:
    return math.degrees(math.atan2(dx, dz)) % 360.0


def _road_rank(road: Road) -> Optional[int]:
    try:
        return MILITARY_GATE_ROAD_RANK.index(road.highway)
    except ValueError:
        return None


def _crossings(base: Base, roads: Sequence[Road]):
    """``(road, station on the road, inward sign)`` where a road crosses the
    base's outline. The inward sign is +1 when the road runs into the base
    with growing station."""
    from shapely.geometry import LineString

    outline = LineString(base.ground.exterior.coords)
    out = []
    for road in roads:
        if road.line.length < 1.0 or not road.line.intersects(outline):
            continue
        hit = road.line.intersection(outline)
        points = [g for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Point"]
        for pt in points:
            s = road.line.project(pt)
            ahead = road.line.interpolate(min(road.line.length, s + MILITARY_GATE_INSET_M))
            behind = road.line.interpolate(max(0.0, s - MILITARY_GATE_INSET_M))
            if base.ground.contains(ahead) and not base.ground.contains(behind):
                out.append((road, s, 1))
            elif base.ground.contains(behind) and not base.ground.contains(ahead):
                out.append((road, s, -1))
    return out


def plan_gate(base: Base, roads: Sequence[Road], stats: Optional[dict] = None) -> Optional[tuple]:
    """``(gate Placement, road, station of the bar, inward sign, inward unit
    direction (x, z))`` at the opening on
    the best road into ``base``, or None when no road of a gate's class goes
    in. Best: class (``MILITARY_GATE_ROAD_RANK``), then built width, then
    the road's id and station, so the same gate every run. A road wider
    than the gap between the gate's posts (``BAR_GATE_SPAN_M``) takes no
    gate; the next best road may (counted in ``stats["gate_road_too_wide"]``
    when none is left)."""
    best = None
    too_wide = False
    for road, s, sign in _crossings(base, roads):
        rank = _road_rank(road)
        if rank is None:
            continue
        if 2.0 * road.half > BAR_GATE_SPAN_M:
            too_wide = True
            continue
        key = (rank, -road.half, str(road.osm_id), round(s, 1))
        if best is None or key < best[0]:
            best = (key, road, s, sign)
    if best is None:
        if too_wide and stats is not None:
            stats["gate_road_too_wide"] = stats.get("gate_road_too_wide", 0) + 1
        return None
    _, road, s, sign = best
    at_s = min(road.line.length, max(0.0, s + sign * MILITARY_GATE_INSET_M))
    at = road.line.interpolate(at_s)
    a = road.line.interpolate(max(0.0, at_s - 1.0))
    b = road.line.interpolate(min(road.line.length, at_s + 1.0))
    tx, tz = (b.x - a.x) * sign, (b.y - a.y) * sign
    n = math.hypot(tx, tz) or 1.0
    tx, tz = tx / n, tz / n
    # Local +Z runs along the road, inward; local +X is then the right of an
    # incoming driver (yaw + 90). The hinge post stands left, the rest post
    # right, the gap between them centred on the road.
    offset = -(BAR_GATE_POST_INNER_X + BAR_GATE_REST_INNER_X) / 2.0
    rx, rz = tz, -tx                       # right of the direction (x east, z north)
    gate = Placement(BAR_GATE, at.x + rx * offset, at.y + rz * offset, _bearing(tx, tz),
                     "gate", f"base {base.key}")
    return gate, road, at_s, sign, (tx, tz)


def plan_guard_post(base: Base, road: Road, at_s: float, direction, taken=None) -> Optional[Placement]:
    """The guard post beside the gate: on the right of an incoming driver,
    off the built edge, a little inside the bar, turned with its front
    (``GUARD_POST_FRONT_YAW``) to the road. None when it would stand
    outside the base or on taken ground."""
    from config.military import GUARD_POST, GUARD_POST_BACK_M, GUARD_POST_FRONT_YAW

    tx, tz = direction
    rx, rz = tz, -tx
    at = road.line.interpolate(at_s)
    # Its depth across the road: the box side its front faces along.
    depth = GUARD_POST.size_z if round(GUARD_POST_FRONT_YAW) % 180 == 0 else GUARD_POST.size_x
    side = road.half + MILITARY_GATE_EDGE_M + depth / 2.0
    # Box centre where it should stand, then the origin from the measured
    # box centre (turned with the prefab).
    cx = at.x + rx * side + tx * GUARD_POST_BACK_M
    cz = at.y + rz * side + tz * GUARD_POST_BACK_M
    # The front faces the road: towards -right.
    yaw = (_bearing(-rx, -rz) - GUARD_POST_FRONT_YAW) % 360.0
    post = Placement.centred(GUARD_POST, cx, cz, yaw, "guard_post", f"base {base.key}")
    shape = post.footprint()
    if not base.ground.buffer(MILITARY_GATE_EDGE_M).contains(shape):
        return None
    if taken is not None and not taken.is_empty and shape.intersects(taken):
        return None
    return post


def plan_military(collection: Optional[dict], transformer, roads: Sequence[Road] = (),
                  mapped=None, taken=None) -> MilitaryPlan:
    """The fences, gates and guard posts of every base.

    ``roads``: the roads as written (``Road``). ``mapped``: the mapped
    fences and walls (a shapely geometry or None): a stretch of the outline
    within ``MILITARY_MAPPED_BARRIER_M`` of one is left out. ``taken``:
    ground a guard post may not stand on (buildings, water), or None.
    """
    import shapely
    from shapely.geometry import LineString

    plan = MilitaryPlan(stats={"small": 0, "no_gate": 0, "gate_road_too_wide": 0,
                               "no_guard_post": 0})
    near_mapped = (mapped.buffer(MILITARY_MAPPED_BARRIER_M)
                   if mapped is not None and not mapped.is_empty else None)
    road_cut = shapely.union_all(
        [r.line.buffer(r.half + MILITARY_ROAD_OPENING_M) for r in roads]) if roads else None
    for base in local_bases(collection, transformer):
        if base.area_m2 < MILITARY_MIN_AREA_M2:
            plan.stats["small"] += 1
            continue
        plan.bases.append(base)
        gate = plan_gate(base, roads, plan.stats)
        keep = []
        if gate is None:
            plan.stats["no_gate"] += 1
        else:
            bar, road, at_s, _sign, direction = gate
            plan.placements.append(bar)
            keep.append(bar.footprint(1.0))
            post = plan_guard_post(base, road, at_s, direction, taken)
            if post is None:
                plan.stats["no_guard_post"] += 1
            else:
                plan.placements.append(post)
                keep.append(post.footprint(1.0))
        if base.family is None:
            continue
        outline = LineString(base.ground.exterior.coords)
        if near_mapped is not None and outline.intersects(near_mapped):
            before = outline.length
            outline = outline.difference(near_mapped)
            base.mapped_m = round(before - outline.length, 1)
        for area in ([road_cut] if road_cut is not None else []) + keep:
            if not outline.is_empty and outline.intersects(area):
                outline = outline.difference(area)
        if outline.is_empty:
            continue
        if outline.geom_type in ("MultiLineString", "GeometryCollection"):
            lines = [g for g in outline.geoms if g.geom_type == "LineString"]
            outline = shapely.line_merge(shapely.MultiLineString(lines)) if lines else None
        if outline is None or outline.is_empty:
            continue
        for part in getattr(outline, "geoms", [outline]):
            if part.geom_type == "LineString" and part.length >= MILITARY_MIN_RUN_M:
                plan.fences.append(Fence(base.key, base.family, part))
                base.fenced = True
    return plan


# ---------------------------------------------------------------------------
# 3. Bunkers and firing ranges
# ---------------------------------------------------------------------------

def _min_rect(poly):
    """``(long side, short side, bearing of the long side, centre)``."""
    rect = poly.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return 0.0, 0.0, 0.0, poly.centroid
    xs, zs = rect.exterior.coords.xy
    e = [(xs[i + 1] - xs[i], zs[i + 1] - zs[i]) for i in range(2)]
    la, lb = math.hypot(*e[0]), math.hypot(*e[1])
    long_e = e[0] if la >= lb else e[1]
    return max(la, lb), min(la, lb), _bearing(*long_e) % 180.0, rect.centroid


def plan_points(collection: Optional[dict], transformer, bounds, roads: Sequence[Road] = (),
                taken=None) -> tuple[list[Placement], dict]:
    """Bunkers and range objects of ``collection``. ``taken``: placed
    buildings and other objects (a shapely geometry): a bunker drawn as a
    building is the buildings layer's, so a bunker point on one is left
    out."""
    from shapely.geometry import LineString, Point, Polygon, box, shape

    from config.military import (
        BUNKER_LADDER, BUNKER_MAX_WAY_M2, BUNKER_POINT_PREFABS, RANGE_MIN_ASPECT,
        RANGE_MIN_LENGTH_M, RANGE_ROAD_REACH_M, RANGE_TOWER, RANGE_TOWER_FRONT_YAW,
        RANGE_TOWER_INSET_M,
    )

    stats = {"bunker_points": 0, "bunker_ways": 0, "bunker_on_building": 0,
             "bunker_too_large": 0, "ranges": 0, "range_no_firing_end": 0, "outside": 0}
    out: list[Placement] = []
    width, depth = bounds
    terrain = box(1.0, 1.0, width - 1.0, depth - 1.0)
    road_lines = [r.line for r in roads]

    def local_geom(geom):
        kind = geom.get("type")
        if kind == "Point":
            return Point(_to_local([geom["coordinates"]], transformer)[0])
        if kind == "LineString":
            return LineString(_to_local(geom["coordinates"], transformer))
        if kind in ("Polygon", "MultiPolygon"):
            g = shape(geom)
            polys = [g] if g.geom_type == "Polygon" else list(g.geoms)
            big = max(polys, key=lambda p: p.area)
            return Polygon(_to_local(list(big.exterior.coords), transformer))
        return None

    def near_road(pt) -> float:
        return min((line.distance(pt) for line in road_lines), default=math.inf)

    for feature in (collection or {}).get("features") or []:
        props = feature.get("properties") or {}
        kind = props.get("military") or ""
        if kind not in ("bunker", "range"):
            continue
        try:
            geom = local_geom(feature.get("geometry") or {})
        except Exception:  # noqa: BLE001
            geom = None
        if geom is None or geom.is_empty:
            continue
        key = f"{props.get('osm_type', 'way')} {props.get('osm_id')}"
        if kind == "bunker":
            if props.get("building"):
                continue          # a building: the buildings layer places it
            if geom.geom_type == "Point":
                prefab = BUNKER_POINT_PREFABS[int(_unit(key, "bunker") * len(BUNKER_POINT_PREFABS))]
                place = Placement(prefab, geom.x, geom.y, round(_unit(key, "yaw") * 360.0, 1),
                                  "bunker", key)
                stats["bunker_points"] += 1
            else:
                poly = geom if geom.geom_type == "Polygon" else geom.buffer(1.0)
                if poly.area > BUNKER_MAX_WAY_M2:
                    stats["bunker_too_large"] += 1
                    continue
                long_s, short_s, bearing, centre = _min_rect(poly)
                rung = min(BUNKER_LADDER, key=lambda r: abs(
                    math.log(max(long_s * short_s, 1.0) / (r[0].size_x * r[0].size_z))))
                prefab = rung[int(_unit(key, "bunker") * len(rung))]
                yaw = bearing if prefab.size_z >= prefab.size_x else (bearing - 90.0) % 360.0
                place = Placement.centred(prefab, centre.x, centre.y, yaw, "bunker", key)
                stats["bunker_ways"] += 1
            if taken is not None and not taken.is_empty and place.footprint().intersects(taken):
                stats["bunker_on_building"] += 1
                continue
            if not terrain.contains(place.footprint()):
                stats["outside"] += 1
                continue
            out.append(place)
            continue
        # A firing range: its two ends, the firing end the one a road reaches.
        stats["ranges"] += 1
        if geom.geom_type == "LineString":
            a, b = Point(geom.coords[0]), Point(geom.coords[-1])
            length, aspect_ok = geom.length, True
        elif geom.geom_type == "Polygon":
            long_s, short_s, bearing, centre = _min_rect(geom)
            dx, dz = math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
            reach = long_s / 2.0
            a = Point(centre.x - dx * reach, centre.y - dz * reach)
            b = Point(centre.x + dx * reach, centre.y + dz * reach)
            length = long_s
            aspect_ok = short_s > 0 and long_s / short_s >= RANGE_MIN_ASPECT
        else:
            continue
        da, db = near_road(a), near_road(b)
        firing = None
        if aspect_ok and length >= RANGE_MIN_LENGTH_M:
            if da <= RANGE_ROAD_REACH_M < db:
                firing, target = a, b
            elif db <= RANGE_ROAD_REACH_M < da:
                firing, target = b, a
        if firing is None:
            stats["range_no_firing_end"] += 1
            continue
        tx, tz = target.x - firing.x, target.y - firing.y
        n = math.hypot(tx, tz) or 1.0
        tx, tz = tx / n, tz / n
        # The building's door side (FRONT_YAW) faces back, away from the
        # targets; its depth along the range is the box side that front
        # faces along.
        back = _bearing(-tx, -tz)
        yaw = (back - RANGE_TOWER_FRONT_YAW) % 360.0
        depth = RANGE_TOWER.size_z if round(RANGE_TOWER_FRONT_YAW) % 180 == 0 else RANGE_TOWER.size_x
        inset = RANGE_TOWER_INSET_M + depth / 2.0
        tower = Placement.centred(RANGE_TOWER, firing.x + tx * inset, firing.y + tz * inset,
                                  yaw, "range_tower", key)
        shape_ = tower.footprint()
        if not terrain.contains(shape_) or (taken is not None and not taken.is_empty
                                            and shape_.intersects(taken)):
            stats["outside"] += 1
            continue
        out.append(tower)
    return out, stats
