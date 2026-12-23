"""Gardens round houses (#466): the plot of each house, the fence or hedge
round it, and what grows in it. Measured and decided in ``config.gardens``.

Everything here is in terrain-local metres (x east, z north), the frame the
layers are written in; the generator turns the plan into layer text.

The plot is the house's lawn (#428): its placed box grown by its own lawn
reach. Neighbouring plots overlap; they are taken one at a time in the order
of their keys, each without the ground the ones before it took, so a
neighbour's garden ends at the plot edge already drawn and a shared edge is
drawn once.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from config.gardens import (
    GARDEN_BED_ROW_GAP_M,
    GARDEN_BED_SIZE_M,
    GARDEN_BED_WALL_M,
    GARDEN_BEDS,
    GARDEN_BUSH_MEDIAN,
    GARDEN_BUSH_RANGE,
    GARDEN_BUSH_SIGMA,
    GARDEN_BUSH_SPACING_M,
    GARDEN_BUSH_SPECIES,
    GARDEN_CATEGORIES,
    GARDEN_EDGE_CLEARANCE_M,
    GARDEN_EDGE_INSET_M,
    GARDEN_EDGE_OSM_BARRIER_M,
    GARDEN_FENCE_FAMILIES,
    GARDEN_FRUIT_COUNTS,
    GARDEN_FRUIT_SPECIES,
    GARDEN_FRUIT_WALL_M,
    GARDEN_GATE_WIDTH_M,
    GARDEN_HEDGE_MIN_M,
    GARDEN_HEDGE_SHARE,
    GARDEN_KITCHEN_SHARE,
    GARDEN_NETTLE_MAX,
    GARDEN_NETTLE_MEAN,
    GARDEN_NETTLE_SPACING_M,
    GARDEN_NETTLE_SPECIES,
    GARDEN_NETTLE_WALL_M,
    GARDEN_REFERENCE_REACH_M,
    GARDEN_ROAD_REACH_M,
    GARDEN_SEED,
    GARDEN_TREE_SPACING_M,
    GARDEN_VEGETABLES,
    GARDEN_WALL_CLEARANCE_M,
    GARDEN_WOODY_DENSITY,
    GARDEN_WAY_IN_MARGIN_M,
    GARDEN_YARD_TREE_SHARE,
    GARDEN_YARD_TREE_SPECIES,
    GARDEN_YARD_TREE_WALL_M,
)


def _unit(key: str, what: str) -> float:
    """A number in [0, 1) fixed by the plot and what it is for."""
    digest = hashlib.sha256(f"{GARDEN_SEED}:{what}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def plot_key(building: dict) -> str:
    """The plot's key: the building's id, or its centre when it has none."""
    key = building.get("osm_id")
    if key is not None:
        return f"id:{key}"
    centre = building.get("center") or (0.0, 0.0)
    return f"at:{float(centre[0]):.6f},{float(centre[1]):.6f}"


def has_garden(building: dict) -> bool:
    """Whether ``building`` gets a garden: a house of the #428 lawn, not an
    apartment block, and placed (it has a prefab). #479: also any building
    with a lawn that the layer draws as a house (a public building or a
    museum cottage on a Lantmäteriet map), whatever its tag."""
    from services.building_yards import drawn_as_house, placed_as_house, use_category, yard_of

    if not building.get("enfusion_prefab"):
        return False
    yard = yard_of(building)
    if yard is None or yard[0] != "lawn":
        return False
    category = use_category(building)
    return category in GARDEN_CATEGORIES or (
        category == "Building_Generic" and placed_as_house(building)
    ) or (category != "Building_Apartments" and drawn_as_house(building))


@dataclass
class Plot:
    """One house's plot, in terrain-local metres."""

    key: str
    box: object                  # the house as placed (shapely Polygon)
    reach: float                 # its lawn reach from the walls
    lawn: object = None          # its share of the lawn (earlier plots removed)
    edge: object = None          # the fenced plot (mitred), its share
    whole_edge: object = None    # the fenced plot before earlier plots were removed
    road_point: Optional[tuple[float, float]] = None
    front: Optional[int] = None  # index of the wall facing the road
    way_in: object = None        # open strip from that wall to the plot edge
    gate: object = None          # the gap in the edge towards the road
    openings: object = None      # further gaps, before a garage or a row's doors (#766, #773)

    @property
    def walls(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        pts = list(self.box.exterior.coords)[:4]
        return [(pts[i], pts[(i + 1) % 4]) for i in range(4)]


@dataclass
class Edge:
    """A stretch of plot edge: a fence of ``family`` or a hedge."""

    key: str
    kind: str                    # "fence" or "hedge"
    family: Optional[str]
    line: object                 # shapely LineString


@dataclass
class GardenPlan:
    plots: list[Plot] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    @property
    def fences(self) -> list[Edge]:
        return [e for e in self.edges if e.kind == "fence"]

    @property
    def hedges(self) -> list[Edge]:
        return [e for e in self.edges if e.kind == "hedge"]


def _outward_normals(box) -> list[np.ndarray]:
    """The outward unit normal of each wall of ``box``."""
    pts = np.array(list(box.exterior.coords)[:4])
    centre = pts.mean(axis=0)
    out = []
    for i in range(4):
        a, b = pts[i], pts[(i + 1) % 4]
        d = b - a
        n = np.array([d[1], -d[0]]) / (np.hypot(*d) or 1.0)
        if np.dot(n, (a + b) / 2.0 - centre) < 0:
            n = -n
        out.append(n)
    return out


def _way_in(plot: Plot):
    """The open strip from the road-facing wall out past the plot edge, and
    the gate gap where it crosses the edge."""
    from shapely.geometry import Point, Polygon

    if plot.front is None:
        return None, None
    a, b = (np.array(p) for p in plot.walls[plot.front])
    n = _outward_normals(plot.box)[plot.front]
    t = (b - a) / (np.hypot(*(b - a)) or 1.0)
    m = GARDEN_WAY_IN_MARGIN_M
    far = plot.reach + 2.0
    strip = Polygon([a - t * m, b + t * m, b + t * m + n * far, a - t * m + n * far])
    mid = (a + b) / 2.0
    # Where the strip's centre line meets the plot edge.
    edge_line = plot.whole_edge.exterior
    from shapely.geometry import LineString

    ray = LineString([tuple(mid), tuple(mid + n * far)])
    hit = ray.intersection(edge_line)
    if hit.is_empty:
        return strip, None
    point = hit if hit.geom_type == "Point" else min(
        getattr(hit, "geoms", [hit]), key=lambda g: g.distance(Point(mid)))
    return strip, point.buffer(GARDEN_GATE_WIDTH_M / 2.0)


def _front_sign(prefab: str) -> float:
    """The side a pack house's front is on, a long side: local +Z or -Z."""
    from config.scandi_objects import FRONTS

    return -1.0 if FRONTS[prefab][0] == 180.0 else 1.0


def _openings(placed, reach: float):
    """The strips out from a pack house's front that no fence crosses
    (``config.scandi_objects.FRONT_OPENINGS_M``), or None. ``reach``: how far
    from the wall the fences before it may stand."""
    import shapely
    from shapely.geometry import Polygon

    from config.buildings import local_to_world
    from config.scandi_objects import FRONT_OPENINGS_M

    spans = FRONT_OPENINGS_M.get(placed.prefab or "")
    if not spans or placed.half_size is None:
        return None
    far = _front_sign(placed.prefab) * (placed.half_size[1] + reach + 4.0)
    x0, z0 = placed.origin
    return shapely.union_all([
        Polygon([(x0 + e, z0 + n) for e, n in (
            local_to_world(x, z, placed.yaw_deg) for x, z in ((a, 0.0), (b, 0.0), (b, far), (a, far)))])
        for a, b in spans])


def _ahead(placed, box) -> Optional[float]:
    """How far ``box`` stands out before the front of ``placed``, when the
    two stand side by side (some of ``box`` is level with the house's own
    depth); else None: it is before the house, or behind it."""
    from config.buildings import world_to_local

    half = placed.half_size[1]
    sign = _front_sign(placed.prefab)
    out = [sign * world_to_local(x - placed.centre_x, z - placed.centre_z, placed.yaw_deg)[1]
           for x, z in list(box.exterior.coords)[:4]]
    if min(out) >= half or max(out) <= -half:
        return None
    return max(max(out) - half, 0.0)


def _open_fronts(plots: Sequence[Plot], placed: Sequence, edge_tree) -> None:
    """Set each plot's ``openings``: those before its own house, and those of
    the houses beside it whose plots meet its own (#773). A plot reaches past
    its gables, so its fence also runs before the house next door, where only
    that house's openings know of the doors. Before two rows of homes side by
    side the gap between them is open too. A house across the back fence is
    not beside this one: that fence stays closed. Does nothing on a map with no house that has openings."""
    import shapely

    from config.scandi_objects import FRONT_OPENINGS_M, OPEN_ROW_MAX_TURN_DEG, OPEN_ROW_PREFABS

    found: dict[int, list] = {}
    for m, house in enumerate(placed):
        if house.prefab not in FRONT_OPENINGS_M or house.half_size is None:
            continue
        found.setdefault(m, []).append(_openings(house, plots[m].reach))
        for n in edge_tree.query(plots[m].whole_edge, predicate="intersects").tolist():
            other = placed[n]
            ahead = _ahead(house, plots[n].box) if n != m else None
            if ahead is None:
                continue
            turn = abs((house.yaw_deg - other.yaw_deg + 180.0) % 360.0 - 180.0)
            alike = turn <= OPEN_ROW_MAX_TURN_DEG
            reach = max(plots[m].reach, plots[n].reach)
            strip = _openings(house, reach + (ahead if alike else 0.0))
            if alike and house.prefab in OPEN_ROW_PREFABS and other.prefab in OPEN_ROW_PREFABS:
                strip = shapely.union_all([strip, _openings(other, reach)]).convex_hull
            found.setdefault(n, []).append(strip)
    for n, strips in found.items():
        plots[n].openings = shapely.union_all(strips)


def garden_plots(buildings: Sequence[dict], transformer, roads: Sequence = ()) -> list[Plot]:
    """The plot of every house with a garden, in the order plots are taken.

    ``roads``: ``(LineString, half width)`` per road as built, in terrain
    metres; the nearest within ``GARDEN_ROAD_REACH_M`` sets the way in.
    """
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import nearest_points

    from services.building_pads import place_building
    from services.building_yards import building_box_ring, lawn_reach_m

    houses: list = []                    # (plot, the house as placed)
    for building in buildings or []:
        if not has_garden(building):
            continue
        placed = place_building(building, transformer)
        if placed is None:
            continue
        box = Polygon(building_box_ring(placed, building["enfusion_prefab"]))
        if not box.is_valid or box.area <= 0:
            continue
        houses.append((Plot(plot_key(building), box, float(lawn_reach_m(building))), placed))
    houses.sort(key=lambda h: h[0].key)
    plots = [plot for plot, _ in houses]

    lines = [line for line, _ in roads if line is not None and not line.is_empty]
    tree = shapely.STRtree(lines) if lines else None
    # #739: each plot gives up what the plots before it took. Only those
    # that reach it can take any of it, so it is cut by their union alone:
    # the union of every plot so far, grown one plot at a time and cut from
    # each, made this quadratic (an hour for 8000 plots on a 16 km map).
    lawns = [p.box.buffer(p.reach, quad_segs=4) for p in plots]
    edges = [
        p.box.buffer(max(p.reach - GARDEN_EDGE_INSET_M, 1.0), join_style="mitre")
        for p in plots
    ]
    lawn_tree = shapely.STRtree(lawns) if lawns else None
    edge_tree = shapely.STRtree(edges) if edges else None
    for n, plot in enumerate(plots):
        centre = plot.box.centroid
        if tree is not None:
            i = tree.query_nearest(centre, max_distance=GARDEN_ROAD_REACH_M)
            if len(i):
                nearest = nearest_points(centre, lines[int(i[0])])[1]
                plot.road_point = (nearest.x, nearest.y)
                towards = np.array(plot.road_point) - np.array([centre.x, centre.y])
                if np.hypot(*towards) > 0:
                    normals = _outward_normals(plot.box)
                    plot.front = int(np.argmax([np.dot(n, towards) for n in normals]))
        lawn, edge = lawns[n], edges[n]
        plot.whole_edge = edge
        plot.lawn = _less_earlier(lawn, n, lawns, lawn_tree)
        plot.edge = _less_earlier(edge, n, edges, edge_tree)
        plot.way_in, plot.gate = _way_in(plot)
    _open_fronts(plots, [house for _, house in houses], edge_tree)
    return plots


def _less_earlier(shape, n: int, shapes, tree):
    """``shape`` less the union of ``shapes[:n]`` that meet it (#739)."""
    import shapely

    if n == 0:
        return shape
    # Cut by an empty union too: the overlay still turns a ring into the
    # line the whole-map cut gave, as it always did.
    earlier = [i for i in tree.query(shape, predicate="intersects") if i < n]
    return shape.difference(shapely.union_all([shapes[i] for i in sorted(earlier)]))


def _parts_near(geometry):
    """``(parts, STRtree)`` of a geometry's parts, or ``None`` (#739).

    ``geometry`` may be a list of the pieces: a union of every road and
    building on a map is one polygon as large as the map, and cutting each
    outline by it was as slow as cutting by the whole map."""
    import shapely

    if geometry is None:
        return None
    if isinstance(geometry, (list, tuple)):
        parts = [g for g in geometry if g is not None and not g.is_empty]
    else:
        parts = [] if geometry.is_empty else list(getattr(geometry, "geoms", [geometry]))
    if not parts:
        return None
    return parts, shapely.STRtree(parts)


def _less_near(line, near):
    """``line`` less the parts of ``near`` (from ``_parts_near``) it meets."""
    import shapely

    if near is None:
        return line
    parts, tree = near
    hits = tree.query(line, predicate="intersects")
    return line.difference(shapely.union_all([parts[i] for i in sorted(hits)]))


def edge_kind(key: str) -> tuple[str, Optional[str]]:
    """``("hedge", None)`` or ``("fence", family)`` for the plot ``key``."""
    if _unit(key, "hedge") < GARDEN_HEDGE_SHARE:
        return "hedge", None
    names = sorted(GARDEN_FENCE_FAMILIES)
    weights = np.array([GARDEN_FENCE_FAMILIES[n] for n in names], dtype=float)
    cum = np.cumsum(weights / weights.sum())
    return "fence", names[int(np.searchsorted(cum, _unit(key, "family"), side="right"))]


def plot_edges(plots: Sequence[Plot], cut=None, existing=None) -> list[Edge]:
    """The fence or hedge round each plot.

    ``cut``: ground no edge stands on (roads, buildings, yards, water), a
    shapely geometry or None. ``existing``: mapped barriers and hedges (a
    geometry or None); an edge this close to one is left out, it already
    stands there. Each plot draws the part of its edge outside the plots
    before it, less its gate.
    """
    import shapely

    if isinstance(existing, (list, tuple)):
        away = [g.buffer(GARDEN_EDGE_OSM_BARRIER_M) for g in existing if g is not None and not g.is_empty]
    else:
        away = existing.buffer(GARDEN_EDGE_OSM_BARRIER_M) if existing is not None and not existing.is_empty else None
    edges: list[Edge] = []
    # #739: each outline is cut by what it meets, not by the whole map's
    # union, and by the plots before it that reach it (see garden_plots).
    wholes = [plot.whole_edge for plot in plots]
    whole_tree = shapely.STRtree(wholes) if wholes else None
    cut_near, away_near = _parts_near(cut), _parts_near(away)
    for n, plot in enumerate(plots):
        outline = plot.whole_edge.exterior
        outline = _less_earlier(outline, n, wholes, whole_tree)
        if plot.gate is not None:
            outline = outline.difference(plot.gate)
        if plot.openings is not None:
            outline = outline.difference(plot.openings)
        outline = _less_near(outline, cut_near)
        outline = _less_near(outline, away_near)
        if outline.is_empty:
            continue
        if outline.geom_type == "MultiLineString":
            outline = shapely.line_merge(outline)
        kind, family = edge_kind(plot.key)
        for part in getattr(outline, "geoms", [outline]):
            if part.geom_type != "LineString" or part.is_empty:
                continue
            if kind == "hedge" and part.length < GARDEN_HEDGE_MIN_M:
                continue
            edges.append(Edge(plot.key, kind, family, part))
    return edges


def plan_gardens(buildings, transformer, roads=(), cut=None, existing=None) -> GardenPlan:
    plots = garden_plots(buildings, transformer, roads)
    return GardenPlan(plots, plot_edges(plots, cut, existing))


# --- Planting ---------------------------------------------------------------

@dataclass
class Planting:
    """Objects of one group of species: ``kind`` indexes ``species``; a
    ``yaw`` of NaN is drawn at random."""

    species: tuple
    group: str = ""
    x: list = field(default_factory=list)
    z: list = field(default_factory=list)
    kind: list = field(default_factory=list)
    yaw: list = field(default_factory=list)

    def add(self, x: float, z: float, kind: int, yaw: float = float("nan")) -> None:
        self.x.append(float(x))
        self.z.append(float(z))
        self.kind.append(int(kind))
        self.yaw.append(float(yaw))

    def __len__(self) -> int:
        return len(self.x)


def _pick(rng, species) -> int:
    w = np.array([k.weight for k in species], dtype=float)
    return int(rng.choice(len(species), p=w / w.sum()))


def _count(rng, table: dict[int, float]) -> int:
    keys = sorted(table)
    p = np.array([table[k] for k in keys], dtype=float)
    return int(rng.choice(keys, p=p / p.sum()))


def _scaled(rng, n: float, share: float) -> int:
    """``n`` scaled by ``share``, rounded at random so the mean is kept."""
    v = n * share
    return int(math.floor(v) + (rng.random() < v - math.floor(v)))


class _Spots:
    """Points already planted in a plot, with the room each needs."""

    def __init__(self):
        self.xz: list[tuple[float, float, float]] = []

    def free(self, x: float, z: float, r: float) -> bool:
        return all((x - a) ** 2 + (z - b) ** 2 >= (r + c) ** 2 for a, b, c in self.xz)

    def take(self, x: float, z: float, r: float) -> None:
        self.xz.append((x, z, r))


def _scatter(rng, zone, n: int, room: float, spots: _Spots, tries: int = 40):
    """Up to ``n`` points in ``zone``, each ``room`` clear of the others."""
    import shapely

    out = []
    if n <= 0 or zone is None or zone.is_empty or zone.area <= 0:
        return out
    x0, z0, x1, z1 = zone.bounds
    for _ in range(n):
        for _ in range(tries):
            x, z = rng.uniform(x0, x1), rng.uniform(z0, z1)
            if shapely.contains_xy(zone, x, z) and spots.free(x, z, room):
                spots.take(x, z, room)
                out.append((x, z))
                break
    return out


def _bed(rng, plot: Plot, zone, wall: int, spots: _Spots, offset: float, out: list[Planting]) -> bool:
    """A kitchen-garden bed along ``wall``, ``offset`` metres further out
    than the first; planted into ``out`` when it fits in ``zone``."""
    import shapely
    from shapely.geometry import Polygon

    across, along = GARDEN_BED_SIZE_M
    a, b = (np.array(p) for p in plot.walls[wall])
    n = _outward_normals(plot.box)[wall]
    length = float(np.hypot(*(b - a)))
    t = (b - a) / (length or 1.0)
    for _ in range(6):
        slide = rng.uniform(-max(length - along, 0.0) / 2.0, max(length - along, 0.0) / 2.0)
        mid = (a + b) / 2.0 + t * slide + n * (GARDEN_BED_WALL_M + offset + across / 2.0)
        corners = [mid + t * sa * along / 2.0 + n * sb * across / 2.0
                   for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        bed = Polygon([tuple(c) for c in corners])
        if not zone.contains(bed) or not spots.free(mid[0], mid[1], along / 2.0):
            continue
        spots.take(mid[0], mid[1], along / 2.0)
        veg = GARDEN_VEGETABLES[_pick(rng, [v.kind for v in GARDEN_VEGETABLES])]
        planting = Planting((veg.kind,), "vegetables")
        bearing = math.degrees(math.atan2(t[0], t[1]))   # local +Z along the row
        rows = max(int(across / GARDEN_BED_ROW_GAP_M), 1)
        for r in range(rows):
            side = (r - (rows - 1) / 2.0) * GARDEN_BED_ROW_GAP_M
            k = int(along / veg.gap_m)
            for j in range(k):
                s = (j - (k - 1) / 2.0) * veg.gap_m
                p = mid + t * s + n * side
                if shapely.contains_xy(zone, p[0], p[1]):
                    yaw = bearing + rng.uniform(-5.0, 5.0) if veg.along_z else float("nan")
                    planting.add(p[0], p[1], 0, yaw)
        if len(planting):
            out.append(planting)
            return True
    return False


def plant_garden(plot: Plot, blocked=None, seed: int = 0) -> list[Planting]:
    """What grows in ``plot``: fruit trees, bushes, a yard tree, nettles by
    the walls and sometimes a kitchen garden. ``blocked``: ground nothing
    grows on (roads, other buildings and their yards, water, fences and
    hedges), a shapely geometry or None."""
    rng = np.random.default_rng(seed)
    if plot.lawn is None or plot.lawn.is_empty:
        return []
    free = plot.lawn
    if plot.edge is not None and not plot.edge.is_empty:
        free = free.intersection(plot.edge.buffer(-GARDEN_EDGE_CLEARANCE_M))
    if blocked is not None and not blocked.is_empty:
        free = free.difference(blocked)
    open_way = plot.way_in
    woody = free.difference(plot.box.buffer(GARDEN_WALL_CLEARANCE_M, join_style="mitre"))
    if open_way is not None:
        woody = woody.difference(open_way)
    if woody.is_empty:
        return []

    reference = (plot.box.buffer(GARDEN_REFERENCE_REACH_M, quad_segs=4).area
                 - plot.box.buffer(GARDEN_WALL_CLEARANCE_M, join_style="mitre").area)
    share = min(1.0, woody.area / reference) if reference > 0 else 0.0
    dense = share * GARDEN_WOODY_DENSITY
    spots = _Spots()
    out: list[Planting] = []

    # A kitchen garden behind the house: off the wall away from the road.
    if _unit(plot.key, "kitchen") < GARDEN_KITCHEN_SHARE:
        walls = list(range(4))
        if plot.front is not None:
            back = (plot.front + 2) % 4
            walls = [back] + [w for w in walls if w not in (back, plot.front)]
        beds = GARDEN_BEDS[int(rng.integers(len(GARDEN_BEDS)))]
        for wall in walls:
            if _bed(rng, plot, woody, wall, spots, 0.0, out):
                if beds > 1:
                    _bed(rng, plot, woody, wall, spots, GARDEN_BED_SIZE_M[0] + 0.6, out)
                break

    trees = Planting(GARDEN_YARD_TREE_SPECIES, "yard_trees")
    n = _scaled(rng, 1, GARDEN_YARD_TREE_SHARE * dense)
    if n:
        zone = woody.difference(plot.box.buffer(GARDEN_YARD_TREE_WALL_M, join_style="mitre"))
        for x, z in _scatter(rng, zone, n, GARDEN_TREE_SPACING_M / 2.0, spots):
            trees.add(x, z, _pick(rng, GARDEN_YARD_TREE_SPECIES))
    if len(trees):
        out.append(trees)

    fruit = Planting(GARDEN_FRUIT_SPECIES, "fruit_trees")
    zone = woody.difference(plot.box.buffer(GARDEN_FRUIT_WALL_M, join_style="mitre"))
    for x, z in _scatter(rng, zone, _scaled(rng, _count(rng, GARDEN_FRUIT_COUNTS), dense),
                         GARDEN_TREE_SPACING_M / 2.0, spots):
        fruit.add(x, z, _pick(rng, GARDEN_FRUIT_SPECIES))
    if len(fruit):
        out.append(fruit)

    lo, hi = GARDEN_BUSH_RANGE
    bushes_at_12 = int(np.clip(round(GARDEN_BUSH_MEDIAN * math.exp(rng.normal(0.0, GARDEN_BUSH_SIGMA))), lo, hi))
    bushes = Planting(GARDEN_BUSH_SPECIES, "bushes")
    for x, z in _scatter(rng, woody, _scaled(rng, bushes_at_12, dense), GARDEN_BUSH_SPACING_M / 2.0, spots):
        bushes.add(x, z, _pick(rng, GARDEN_BUSH_SPECIES))
    if len(bushes):
        out.append(bushes)

    # Nettles in the strip along the walls, not on the side facing the road.
    near, far = GARDEN_NETTLE_WALL_M
    strip = plot.box.buffer(far, join_style="mitre").difference(plot.box.buffer(near, join_style="mitre"))
    strip = strip.intersection(free)
    if open_way is not None:
        strip = strip.difference(open_way)
    n = min(int(rng.poisson(GARDEN_NETTLE_MEAN)), GARDEN_NETTLE_MAX)
    nettles = Planting(GARDEN_NETTLE_SPECIES, "nettles")
    for x, z in _scatter(rng, strip, n, GARDEN_NETTLE_SPACING_M / 2.0, spots):
        nettles.add(x, z, 0)
    if len(nettles):
        out.append(nettles)
    return out


def stand_planting(planting: Planting, heights, rng):
    """``planting`` as a ``PlantedForest``: on the ground, with its own
    prefab per object, a little tilt, its yaw (or a random one) and a scale
    in its prefab's range. A point with no ground is dropped."""
    from config.forest_trees import TREE_MAX_TILT_DEG
    from services.forest_planter import _EMPTY, PlantedForest

    x = np.asarray(planting.x, dtype=np.float64)
    z = np.asarray(planting.z, dtype=np.float64)
    kind = np.asarray(planting.kind, dtype=np.int64)
    yaw = np.asarray(planting.yaw, dtype=np.float64)
    if heights is not None and x.size:
        y = heights.at(x, z)
        ok = np.isfinite(y)
        x, z, y, kind, yaw = x[ok], z[ok], y[ok], kind[ok], yaw[ok]
    else:
        y = np.zeros_like(x)
    n = x.size
    if n == 0:
        return _EMPTY
    lo = np.array([k.scale_min for k in planting.species])[kind]
    hi = np.array([k.scale_max for k in planting.species])[kind]
    random_yaw = rng.uniform(-180.0, 180.0, n)
    yaw = np.where(np.isfinite(yaw), ((yaw + 180.0) % 360.0) - 180.0, random_yaw)
    return PlantedForest(
        kind=kind, x=x, y=y, z=z,
        pitch=rng.uniform(-TREE_MAX_TILT_DEG, TREE_MAX_TILT_DEG, n),
        yaw=yaw,
        roll=rng.uniform(-TREE_MAX_TILT_DEG, TREE_MAX_TILT_DEG, n),
        scale=rng.uniform(lo, hi),
    )
