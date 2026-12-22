"""Street lights where the houses are, and a yard light on every farm (#467).

Owner's request, 2026-12-13: street lights along the streets that have
housing and in villages and towns, not along rural roads without houses nor
along tracks; and one or two lights per farm at the farmyard end of its
driveway. The vanilla measurements behind every number are in
``config.street_lights``.

A road is lit station by station: where OSM says ``lit=yes``, where it runs
through residential land use, or where enough dwellings stand along it
(``LIT_MIN_DWELLINGS`` within ``LIT_DWELLING_REACH_M`` of the centre line
and ``LIT_WINDOW_M`` along it). ``lit=no`` is never lit. The lamps of a lit
stretch stand on one side, the side with more houses, at the vanilla
spacing, on the level road bed just outside the built edge, their arms over
the road. A lamp that would stand at a junction or a driveway, on a
building, a fence, a power pole or a bridge deck slides along the road,
then tries the other side, and is left out when neither has room.

A farm is a yard of buildings with a dwelling and a farm building, by
fields, outside a village. Its light stands beside the end of the driveway
that reaches the yard, clear of the buildings and the driveway; a big yard
gets a second one on its far side.

Pure geometry in terrain metres (x east, z north): the project generator
gathers the inputs and writes the layer.
"""

from __future__ import annotations

import bisect
import logging
import math
from dataclasses import dataclass
from typing import Optional, Sequence

from config.street_lights import (
    DWELLING_TYPES,
    LIT_BUILDING_TYPES,
    LAMP_PATH_CLASSES,
    LAMP_PATH_CLEAR_M,
    FARM_BIG_OUTBUILDING_M2,
    FARM_BUILDING_TYPES,
    FARM_CLUSTER_GAP_M,
    FARM_DRIVEWAY_CLASSES,
    FARM_DRIVEWAY_END_REACH_M,
    FARM_FIELD_LAND_USE,
    FARM_FIELD_REACH_M,
    FARM_LIGHT_BUILDING_CLEAR_M,
    FARM_LIGHT_ROAD_CLEAR_M,
    FARM_LIGHT_SEARCH_M,
    FARM_LM_PURPOSE,
    FARM_MAX_NEIGHBOUR_DWELLINGS,
    FARM_NEIGHBOUR_REACH_M,
    FARM_SECOND_LIGHT_BUILDINGS,
    FARM_SECOND_LIGHT_GAP_M,
    LAMP_BY_CLASS,
    LAMP_PATH_SHARE_ROAD_M,
    LAMP_SHARING_CLASSES,
    LAMP_EDGE_OFFSET_M,
    LAMP_JUNCTION_CLEAR_M,
    LAMP_MIN_GAP_M,
    LAMP_SLIDE_SHARE,
    LAMP_SLIDE_STEP_M,
    LAMP_TERRAIN_INSET_M,
    LAMP_YARD,
    LIT_CLASSES,
    LIT_DWELLING_REACH_M,
    LIT_LAND_USE,
    LIT_MIN_DWELLINGS,
    LIT_MIN_STRETCH_M,
    LIT_STATION_STEP_M,
    LIT_STREET_CLASSES,
    LIT_STREET_MIN_DWELLINGS,
    LIT_TAG_ONLY_CLASSES,
    LIT_WINDOW_M,
    LampPrefab,
)

logger = logging.getLogger(__name__)


@dataclass
class LightRoad:
    """A road as written: its centre line in terrain metres, half its built
    width, its OSM class and tags."""

    line: object                 # shapely LineString
    half: float
    highway: str
    lit: str = ""
    oneway: str = ""
    osm_id: Optional[int] = None
    tunnel: bool = False


@dataclass
class LightBuilding:
    """A placed building: its footprint (or placed box) in terrain metres."""

    poly: object                 # shapely Polygon
    building_type: str = ""
    lm_purpose: str = ""
    area_m2: float = 0.0

    @property
    def dwelling(self) -> bool:
        return self.building_type in DWELLING_TYPES

    @property
    def farm_building(self) -> bool:
        if self.building_type in FARM_BUILDING_TYPES:
            return True
        if (self.lm_purpose or "").startswith(FARM_LM_PURPOSE):
            return True
        return self.building_type == "outbuilding" and self.area_m2 >= FARM_BIG_OUTBUILDING_M2


@dataclass
class Lamp:
    """A lamp to write: prefab, where (terrain x, z), its yaw (Enfusion
    angle Y, its arm along +Z turned this way), why (``street`` or
    ``yard``) and the OSM way it lights (or the farm's first building)."""

    prefab: LampPrefab
    x: float
    z: float
    yaw: float
    kind: str
    osm_id: Optional[int] = None


def _yaw_towards(dx: float, dz: float) -> float:
    """Enfusion yaw that turns local +Z along (dx, dz): atan2(dx, dz)."""
    return (math.degrees(math.atan2(dx, dz)) + 180.0) % 360.0 - 180.0


def _empty_stats() -> dict:
    return {
        "paths_sharing_road_lamps": 0, "shared_m": 0.0,
        "roads_lit": 0, "lit_m": 0.0, "lit_by_tag": 0, "lit_by_houses": 0,
        "lit_by_land_use": 0, "street_lamps": 0, "street_skipped": 0,
        "by_prefab": {}, "farms": 0, "farms_lit": 0, "farms_no_driveway": 0,
        "farms_no_room": 0, "yard_lamps": 0,
    }


class _Spots:
    """The lamps placed so far, for the LAMP_MIN_GAP_M rule."""

    def __init__(self, cell: float = LAMP_MIN_GAP_M):
        self.cell = cell
        self.grid: dict = {}

    def near(self, x: float, z: float, gap: float) -> bool:
        cx, cz = int(math.floor(x / self.cell)), int(math.floor(z / self.cell))
        reach = int(math.ceil(gap / self.cell))
        for i in range(cx - reach, cx + reach + 1):
            for j in range(cz - reach, cz + reach + 1):
                for px, pz in self.grid.get((i, j), ()):
                    if math.hypot(px - x, pz - z) < gap:
                        return True
        return False

    def add(self, x: float, z: float) -> None:
        key = (int(math.floor(x / self.cell)), int(math.floor(z / self.cell)))
        self.grid.setdefault(key, []).append((x, z))


class _Ground:
    """What a lamp must keep off: the given geometries (already grown by
    their margins) and every road's carriageway."""

    def __init__(self, roads: Sequence[LightRoad], keep_out: Sequence, bounds):
        import shapely
        from shapely.geometry import box

        self.roads = [r for r in roads if r.line is not None and not r.line.is_empty]
        self.road_tree = shapely.STRtree([r.line for r in self.roads]) if self.roads else None
        geoms = [g for g in keep_out if g is not None and not g.is_empty]
        self.keep_tree = shapely.STRtree(geoms) if geoms else None
        self.keep = geoms
        w, d = bounds
        self.inside = box(LAMP_TERRAIN_INSET_M, LAMP_TERRAIN_INSET_M,
                          w - LAMP_TERRAIN_INSET_M, d - LAMP_TERRAIN_INSET_M)

    def blocked(self, p) -> bool:
        if not self.inside.contains(p):
            return True
        if self.keep_tree is not None:
            for i in self.keep_tree.query(p):
                if self.keep[i].intersects(p):
                    return True
        return False

    def road_clear(self, p, own: Optional[LightRoad], clear_other: float, clear_own: float) -> bool:
        """``p`` is ``clear_other`` past every other road's built edge and
        ``clear_own`` past its own."""
        if self.road_tree is None:
            return True
        reach = max(clear_other, clear_own) + 30.0
        for i in self.road_tree.query(p.buffer(reach)):
            road = self.roads[i]
            d = road.line.distance(p)
            if road is own:
                if d < road.half + clear_own:
                    return False
            elif d < road.half + (LAMP_PATH_CLEAR_M if road.highway in LAMP_PATH_CLASSES
                                  else clear_other):
                return False
        return True


# ---------------------------------------------------------------------------
# Street lights
# ---------------------------------------------------------------------------

def _lit_stretches(road: LightRoad, dwellings, dwelling_tree, residential) -> tuple[list, str, dict]:
    """``([(s0, s1, side)], reason, per-side counts)`` along ``road``:
    the lit stretches and the side with more houses for each."""
    from shapely.geometry import Point

    line = road.line
    length = line.length
    n = max(2, int(math.ceil(length / LIT_STATION_STEP_M)) + 1)
    stations = [length * k / (n - 1) for k in range(n)]
    if road.lit == "yes":
        return [(0.0, length, _side_of_houses(road, dwellings, dwelling_tree, 0.0, length))], "tag", {}
    if road.highway in LIT_TAG_ONLY_CLASSES or road.highway not in LIT_CLASSES:
        return [], "", {}
    near = []
    if dwelling_tree is not None:
        for i in dwelling_tree.query(line.buffer(LIT_DWELLING_REACH_M)):
            p = dwellings[i]
            if line.distance(p) <= LIT_DWELLING_REACH_M:
                near.append(line.project(p))
    near.sort()
    need = LIT_STREET_MIN_DWELLINGS if road.highway in LIT_STREET_CLASSES else LIT_MIN_DWELLINGS
    lit = []
    reasons = set()
    for s in stations:
        on = False
        if residential is not None:
            pt = line.interpolate(s)
            if residential.contains(Point(pt.x, pt.y)):
                on = True
                reasons.add("land_use")
        if not on and len(near) >= need:
            lo = bisect.bisect_left(near, s - LIT_WINDOW_M)
            hi = bisect.bisect_right(near, s + LIT_WINDOW_M)
            if hi - lo >= need:
                on = True
                reasons.add("houses")
        lit.append(on)
    out = []
    k = 0
    while k < len(stations):
        if not lit[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(stations) and lit[j + 1]:
            j += 1
        s0, s1 = stations[k], stations[j]
        if s1 - s0 >= LIT_MIN_STRETCH_M or (s0 <= 0.0 and s1 >= length - 1e-6):
            out.append((s0, s1, _side_of_houses(road, dwellings, dwelling_tree, s0, s1)))
        k = j + 1
    reason = "land_use" if reasons == {"land_use"} else ("houses" if reasons else "")
    return out, reason, {}


def _not_shared(road: LightRoad, stretches: list, lit_roads: list, min_m: float) -> tuple[list, float]:
    """The lit stretches of a path that no lit road runs beside (#637), and
    the metres left to the road's lamps. ``lit_roads``: the lit stretches of
    the roads lit before it, as lines. A piece left shorter than ``min_m``
    is dropped."""
    import shapely

    if not lit_roads or not stretches:
        return stretches, 0.0
    tree = shapely.STRtree(lit_roads)
    out, shared = [], 0.0
    for s0, s1, side in stretches:
        n = max(2, int(math.ceil((s1 - s0) / LIT_STATION_STEP_M)) + 1)
        stations = [s0 + (s1 - s0) * k / (n - 1) for k in range(n)]
        own = [
            len(tree.query(road.line.interpolate(s), predicate="dwithin",
                           distance=LAMP_PATH_SHARE_ROAD_M)) == 0
            for s in stations
        ]
        if all(own):
            out.append((s0, s1, side))
            continue
        k = 0
        kept = 0.0
        while k < n:
            if not own[k]:
                k += 1
                continue
            j = k
            while j + 1 < n and own[j + 1]:
                j += 1
            if stations[j] - stations[k] >= min_m:
                out.append((stations[k], stations[j], side))
                kept += stations[j] - stations[k]
            k = j + 1
        shared += (s1 - s0) - kept
    return out, shared


def _side_of_houses(road: LightRoad, dwellings, dwelling_tree, s0: float, s1: float) -> int:
    """+1 (left of the way's direction) or -1: the side with more dwellings
    along ``s0..s1``; left when even."""
    line = road.line
    left = right = 0
    if dwelling_tree is not None:
        for i in dwelling_tree.query(line.buffer(LIT_DWELLING_REACH_M)):
            p = dwellings[i]
            if line.distance(p) > LIT_DWELLING_REACH_M:
                continue
            s = line.project(p)
            if s < s0 - LIT_WINDOW_M or s > s1 + LIT_WINDOW_M:
                continue
            (tx, tz), foot = _tangent(line, s)
            cross = tx * (p.y - foot.y) - tz * (p.x - foot.x)
            if cross > 0:
                left += 1
            else:
                right += 1
    return 1 if left >= right else -1


def _tangent(line, s: float):
    a = line.interpolate(max(0.0, s - 1.0))
    b = line.interpolate(min(line.length, s + 1.0))
    tx, tz = b.x - a.x, b.y - a.y
    norm = math.hypot(tx, tz) or 1.0
    return (tx / norm, tz / norm), line.interpolate(s)


def _road_rank(road: LightRoad) -> int:
    order = ["motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
             "residential", "living_street", "service"]
    return order.index(road.highway) if road.highway in order else len(order)


def plan_street_lights(roads: Sequence[LightRoad], buildings: Sequence[LightBuilding],
                       land_use: Sequence = (), keep_out: Sequence = (), bounds=(0.0, 0.0),
                       stats: Optional[dict] = None, spots: Optional[_Spots] = None) -> list[Lamp]:
    """The street lamps of every lit stretch. ``land_use``: ``(Polygon,
    type)`` in terrain metres. ``keep_out``: geometries no lamp stands on,
    grown by their margins (buildings' boxes, barrier lines, poles, bridge
    decks, water)."""
    import shapely
    from shapely.geometry import Point

    stats = stats if stats is not None else _empty_stats()
    spots = spots if spots is not None else _Spots()
    ground = _Ground(roads, keep_out, bounds)
    # The town's buildings along a road: its houses, shops, schools...
    dwellings = [b.poly.centroid for b in buildings
                 if b.building_type in LIT_BUILDING_TYPES and b.poly is not None]
    dwelling_tree = shapely.STRtree(dwellings) if dwellings else None
    res = [g for g, kind in land_use if kind in LIT_LAND_USE and g is not None and not g.is_empty]
    residential = None
    if res:
        residential = shapely.union_all(res)
        shapely.prepare(residential)
    lamps: list[Lamp] = []
    # The lit stretches of the roads, for the paths beside them (#637): the
    # roads are lit first, the paths after them.
    from shapely.ops import substring

    lit_roads: list = []
    for road in sorted(ground.roads, key=lambda r: (r.highway in LAMP_SHARING_CLASSES, _road_rank(r))):
        if road.tunnel or road.lit == "no" or road.highway.endswith("_link"):
            continue
        prefab = LAMP_BY_CLASS.get(road.highway)
        if prefab is None:
            continue
        try:
            stretches, reason, _ = _lit_stretches(road, dwellings, dwelling_tree, residential)
        except Exception:  # noqa: BLE001 - one road must not cost the rest
            logger.warning("Could not light road %s", road.osm_id, exc_info=True)
            continue
        if road.highway in LAMP_SHARING_CLASSES:
            stretches, shared = _not_shared(road, stretches, lit_roads, prefab.spacing_m)
            if shared > 0.0:
                stats["paths_sharing_road_lamps"] = stats.get("paths_sharing_road_lamps", 0) + 1
                stats["shared_m"] = round(stats.get("shared_m", 0.0) + shared, 1)
        else:
            lit_roads += [substring(road.line, s0, s1) for s0, s1, _ in stretches]
        if not stretches:
            continue
        stats["roads_lit"] += 1
        stats["lit_by_" + ({"tag": "tag", "land_use": "land_use"}.get(reason, "houses"))] += 1
        line = road.line
        for s0, s1, side in stretches:
            stats["lit_m"] += s1 - s0
            spacing = prefab.spacing_m
            count = max(1, int(round((s1 - s0) / spacing)))
            step = (s1 - s0) / count if count else spacing
            for k in range(count):
                s = s0 + step * (k + 0.5)
                spot = _place_on_road(road, s, side, step, ground, spots)
                if spot is None:
                    stats["street_skipped"] += 1
                    continue
                x, z, yaw = spot
                spots.add(x, z)
                lamps.append(Lamp(prefab, x, z, yaw, "street", road.osm_id))
                stats["street_lamps"] += 1
                stats["by_prefab"][prefab.key] = stats["by_prefab"].get(prefab.key, 0) + 1
    stats["lit_m"] = round(stats["lit_m"], 1)
    return lamps


def _place_on_road(road: LightRoad, s: float, side: int, step: float, ground: _Ground,
                   spots: _Spots) -> Optional[tuple[float, float, float]]:
    """Where the lamp at station ``s`` stands, sliding along and then
    trying the other side; ``None`` when neither has room."""
    from shapely.geometry import Point

    line = road.line
    slide = LAMP_SLIDE_SHARE * step
    shifts = [0.0]
    d = LAMP_SLIDE_STEP_M
    while d <= slide + 1e-6:
        shifts += [d, -d]
        d += LAMP_SLIDE_STEP_M
    reach = road.half + LAMP_EDGE_OFFSET_M
    for sd in (side, -side):
        for shift in shifts:
            t = s + shift
            if t < 0.0 or t > line.length:
                continue
            (tx, tz), foot = _tangent(line, t)
            nx, nz = -tz * sd, tx * sd          # left of travel for sd = +1
            x, z = foot.x + nx * reach, foot.y + nz * reach
            p = Point(x, z)
            if ground.blocked(p):
                continue
            if not ground.road_clear(p, road, LAMP_JUNCTION_CLEAR_M, LAMP_EDGE_OFFSET_M - 0.25):
                continue
            if spots.near(x, z, LAMP_MIN_GAP_M):
                continue
            return x, z, _yaw_towards(-nx, -nz)
    return None


# ---------------------------------------------------------------------------
# Farm yard lights
# ---------------------------------------------------------------------------

def _reach_box(geom, reach_m: float):
    """The box an index is asked for what lies within ``reach_m`` of ``geom``.

    An index answers a query by the boxes alone, so the group's rounded
    outline grown by the reach (a buffer per farm, 50 s of a 16 km export)
    asked nothing more than its box does. A hair wider than the buffer's own
    box, so nothing at the reach is lost; the caller measures the distance.
    """
    import shapely

    w, s, e, n = geom.bounds
    r = reach_m + 1e-6
    return shapely.box(w - r, s - r, e + r, n + r)


def _farms(buildings: Sequence[LightBuilding], land_use: Sequence) -> list[list[int]]:
    """Index lists of the buildings of each farm's yard."""
    import shapely

    polys = [b.poly for b in buildings]
    if not polys:
        return []
    tree = shapely.STRtree(polys)
    parent = list(range(len(polys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, p in enumerate(polys):
        for j in tree.query(_reach_box(p, FARM_CLUSTER_GAP_M)):
            if j > i and polys[j].distance(p) <= FARM_CLUSTER_GAP_M:
                parent[find(i)] = find(int(j))
    groups: dict[int, list[int]] = {}
    for i in range(len(polys)):
        groups.setdefault(find(i), []).append(i)

    fields = [g for g, kind in land_use if kind in FARM_FIELD_LAND_USE and g is not None and not g.is_empty]
    field_tree = shapely.STRtree(fields) if fields else None
    yards = [g for g, kind in land_use if kind == "farmyard" and g is not None and not g.is_empty]
    yard_tree = shapely.STRtree(yards) if yards else None
    dwellings = [b.poly.centroid for b in buildings if b.dwelling]
    dwelling_tree = shapely.STRtree(dwellings) if dwellings else None

    farms = []
    for members in groups.values():
        hull = shapely.union_all([polys[i] for i in members])
        on_yard = yard_tree is not None and any(
            yards[k].intersects(hull) for k in yard_tree.query(hull))
        has_home = any(buildings[i].dwelling for i in members)
        has_farm = any(buildings[i].farm_building for i in members)
        if not on_yard:
            if not (has_home and has_farm):
                continue
            if field_tree is None or not any(
                    fields[k].distance(hull) <= FARM_FIELD_REACH_M
                    for k in field_tree.query(_reach_box(hull, FARM_FIELD_REACH_M))):
                continue
            if dwelling_tree is not None:
                own = sum(1 for i in members if buildings[i].dwelling)
                around = sum(
                    1 for k in dwelling_tree.query(_reach_box(hull, FARM_NEIGHBOUR_REACH_M))
                    if dwellings[k].distance(hull) <= FARM_NEIGHBOUR_REACH_M) - own
                if around >= FARM_MAX_NEIGHBOUR_DWELLINGS:
                    continue
        farms.append(sorted(members))
    return farms


def plan_yard_lights(roads: Sequence[LightRoad], buildings: Sequence[LightBuilding],
                     land_use: Sequence = (), keep_out: Sequence = (), bounds=(0.0, 0.0),
                     stats: Optional[dict] = None, spots: Optional[_Spots] = None) -> list[Lamp]:
    """One light per farm beside the yard end of its driveway, and a second
    one on a big yard."""
    import shapely
    from shapely.geometry import Point

    stats = stats if stats is not None else _empty_stats()
    spots = spots if spots is not None else _Spots()
    ground = _Ground(roads, keep_out, bounds)
    all_polys = [b.poly for b in buildings]
    if not all_polys:
        return []
    btree = shapely.STRtree(all_polys)
    lamps: list[Lamp] = []
    for members in _farms(buildings, land_use):
        stats["farms"] += 1
        hull = shapely.union_all([all_polys[i] for i in members])
        centre = hull.centroid
        anchor = _driveway_end(hull, ground)
        if anchor is None:
            stats["farms_no_driveway"] += 1
            # No driveway reaches it: the light by the yard's buildings,
            # on the side nearest a road.
            near = _nearest_road_point(centre, ground)
            anchor = hull.exterior.interpolate(hull.exterior.project(near)) if (
                near is not None and hull.geom_type == "Polygon") else centre
        first = _yard_spot(anchor, centre, ground, btree, all_polys, spots)
        if first is None:
            stats["farms_no_room"] += 1
            continue
        osm_id = None
        lamps.append(Lamp(LAMP_YARD, first[0], first[1], first[2], "yard", osm_id))
        spots.add(first[0], first[1])
        stats["farms_lit"] += 1
        stats["yard_lamps"] += 1
        farm_n = sum(1 for i in members if buildings[i].farm_building)
        if farm_n >= FARM_SECOND_LIGHT_BUILDINGS:
            far = max((all_polys[i].centroid for i in members),
                      key=lambda c: math.hypot(c.x - first[0], c.y - first[1]))
            if math.hypot(far.x - first[0], far.y - first[1]) >= FARM_SECOND_LIGHT_GAP_M:
                second = _yard_spot(far, centre, ground, btree, all_polys, spots,
                                    away=(first[0], first[1]))
                if second is not None:
                    lamps.append(Lamp(LAMP_YARD, second[0], second[1], second[2], "yard", osm_id))
                    spots.add(second[0], second[1])
                    stats["yard_lamps"] += 1
    return lamps


def _driveway_end(hull, ground: _Ground):
    """The end of a driveway (service, track, unclassified) nearest the
    yard, within FARM_DRIVEWAY_END_REACH_M of its buildings, or None."""
    from shapely.geometry import Point

    if ground.road_tree is None:
        return None
    best = None
    for i in ground.road_tree.query(hull.buffer(FARM_DRIVEWAY_END_REACH_M)):
        road = ground.roads[i]
        if road.highway not in FARM_DRIVEWAY_CLASSES:
            continue
        coords = list(road.line.coords)
        for end in (coords[0], coords[-1]):
            p = Point(end)
            d = hull.distance(p)
            if d <= FARM_DRIVEWAY_END_REACH_M and (best is None or d < best[0]):
                best = (d, p)
    return best[1] if best else None


def _nearest_road_point(p, ground: _Ground):
    if ground.road_tree is None:
        return None
    i = ground.road_tree.nearest(p)
    line = ground.roads[i].line
    return line.interpolate(line.project(p))


def _yard_spot(anchor, centre, ground: _Ground, btree, polys, spots: _Spots,
               away: Optional[tuple] = None) -> Optional[tuple[float, float, float]]:
    """The free spot nearest ``anchor`` on rings FARM_LIGHT_SEARCH_M, clear
    of every building and road; its yaw turns the arm to the yard."""
    from shapely.geometry import Point

    for r in FARM_LIGHT_SEARCH_M:
        best = None
        for k in range(16):
            a = 2.0 * math.pi * k / 16
            x, z = anchor.x + r * math.cos(a), anchor.y + r * math.sin(a)
            p = Point(x, z)
            if ground.blocked(p):
                continue
            if any(polys[i].distance(p) < FARM_LIGHT_BUILDING_CLEAR_M
                   for i in btree.query(p.buffer(FARM_LIGHT_BUILDING_CLEAR_M))):
                continue
            if not ground.road_clear(p, None, FARM_LIGHT_ROAD_CLEAR_M, FARM_LIGHT_ROAD_CLEAR_M):
                continue
            if spots.near(x, z, LAMP_MIN_GAP_M):
                continue
            if away is not None and math.hypot(x - away[0], z - away[1]) < FARM_SECOND_LIGHT_GAP_M:
                continue
            # Nearest the yard's middle among this ring's free spots.
            d = math.hypot(x - centre.x, z - centre.y)
            if best is None or d < best[0]:
                best = (d, x, z)
        if best is not None:
            _, x, z = best
            dx, dz = centre.x - x, centre.y - z
            if math.hypot(dx, dz) < 1e-6:
                dx, dz = 0.0, 1.0
            return x, z, _yaw_towards(dx, dz)
    return None


def plan_lights(roads, buildings, land_use=(), keep_out=(), bounds=(0.0, 0.0)) -> dict:
    """Street lamps first, then the yard lights clear of them.
    ``{"lamps": [Lamp], "stats": {...}}``."""
    stats = _empty_stats()
    spots = _Spots()
    lamps = plan_street_lights(roads, buildings, land_use, keep_out, bounds, stats, spots)
    lamps += plan_yard_lights(roads, buildings, land_use, keep_out, bounds, stats, spots)
    return {"lamps": lamps, "stats": stats}
