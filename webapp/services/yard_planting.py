"""Planting round farm buildings and works (#479). Measured and decided in
``config.yard_planting``.

Everything here is in terrain-local metres (x east, z north), the frame the
layers are written in; the generator turns the plan into layer text.

Each site is the ring round one building: from its yard's edge (or the wall
clearance) out to 15 m from the walls. Rings that overlap (a farm's barns,
a works' halls) are taken one at a time in the order of their keys, each
without the ground the ones before it took, so ground between two buildings
is planted once at the vanilla density, not twice.

What vanilla does, copied here: few objects, standing alone or in small
clumps, so about half the ring has nothing on it; trees off the walls,
bushes closer, nettles along the walls; the side facing the road open.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from config.yard_planting import (
    YARD_BUSH_SPACING_M,
    YARD_BUSH_SPECIES,
    YARD_BUSH_WALL_M,
    YARD_CLUMP_RADIUS_M,
    YARD_CLUMP_SIZES,
    YARD_DENSITY_PER_HA,
    YARD_FARM_CATEGORIES,
    YARD_FARM_PREFAB_MARK,
    YARD_FRUIT_SPECIES,
    YARD_FRUIT_WALL_M,
    YARD_INDUSTRIAL_CATEGORIES,
    YARD_INDUSTRIAL_PREFAB_MARK,
    YARD_MIN_DEPTH_M,
    YARD_PAVED_CLEARANCE_M,
    YARD_PLANTED_ARC_DEG,
    YARD_PLANT_SPACING_M,
    YARD_PLANT_SPECIES,
    YARD_PLANT_WALL_M,
    YARD_PLANT_WALL_SHARE,
    YARD_REFERENCE_REACH_M,
    YARD_ROAD_REACH_M,
    YARD_TREE_SPACING_M,
    YARD_TREE_SPECIES,
    YARD_TREE_WALL_M,
    YARD_WALL_CLEARANCE_M,
    YARD_WAY_IN_MARGIN_M,
)
from services.gardens import Planting, _outward_normals, _pick, _scaled, _scatter, _Spots, plot_key


def yard_class(building: dict) -> Optional[str]:
    """``"farm"``, ``"industrial"`` or None: which planting ``building``
    gets. Only placed buildings; a house with a garden (#466) gets none."""
    from services.building_yards import use_category
    from services.gardens import has_garden

    prefab = building.get("enfusion_prefab") or ""
    if not prefab or has_garden(building):
        return None
    category = use_category(building)
    if YARD_FARM_PREFAB_MARK in prefab or category in YARD_FARM_CATEGORIES:
        return "farm"
    if YARD_INDUSTRIAL_PREFAB_MARK in prefab or category in YARD_INDUSTRIAL_CATEGORIES:
        return "industrial"
    return None


@dataclass
class YardSite:
    """The ring round one building, in terrain-local metres."""

    key: str
    cls: str                     # "farm" or "industrial"
    box: object                  # the building as placed (shapely Polygon)
    inner: float                 # planted from this far off the walls
    outer: float                 # out to this far
    zone: object = None          # its share of the ring (earlier sites removed)
    gross: object = None         # the ring before earlier sites were removed
    front: Optional[int] = None  # the wall facing the nearest road
    way_in: object = None        # open strip from that wall out past the ring

    @property
    def reference_area(self) -> float:
        """The vanilla ring round this box: 15 m from the walls, m²."""
        return self.box.buffer(YARD_REFERENCE_REACH_M, quad_segs=4).area - self.box.area


def _way_in(site: YardSite):
    from shapely.geometry import Polygon

    if site.front is None:
        return None
    pts = list(site.box.exterior.coords)[:4]
    a, b = np.array(pts[site.front]), np.array(pts[(site.front + 1) % 4])
    n = _outward_normals(site.box)[site.front]
    t = (b - a) / (np.hypot(*(b - a)) or 1.0)
    m, far = YARD_WAY_IN_MARGIN_M, site.outer + 2.0
    return Polygon([a - t * m, b + t * m, b + t * m + n * far, a - t * m + n * far])


def yard_sites(buildings: Sequence[dict], transformer, roads: Sequence = ()) -> list[YardSite]:
    """The planting ring of every farm building and works, in the order
    rings are taken. ``roads``: ``(LineString, half width)`` per road."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.ops import nearest_points

    from services.building_pads import place_building
    from services.building_yards import building_box_ring, yard_of

    sites: list[YardSite] = []
    for building in buildings or []:
        cls = yard_class(building)
        if cls is None:
            continue
        placed = place_building(building, transformer)
        if placed is None:
            continue
        box = Polygon(building_box_ring(placed, building["enfusion_prefab"]))
        if not box.is_valid or box.area <= 0:
            continue
        yard = yard_of(building)
        inner = YARD_WALL_CLEARANCE_M
        if yard is not None and yard[0] != "lawn":
            inner = max(inner, float(yard[1]) + YARD_PAVED_CLEARANCE_M)
        outer = max(YARD_REFERENCE_REACH_M, inner + YARD_MIN_DEPTH_M)
        sites.append(YardSite(plot_key(building), cls, box, inner, outer))
    sites.sort(key=lambda s: s.key)

    lines = [line for line, _ in roads if line is not None and not line.is_empty]
    tree = shapely.STRtree(lines) if lines else None
    # #739: a ring is cut by the boxes and the earlier rings it meets, not
    # by the union of every one on the map: that was quadratic.
    box_list = [s.box for s in sites]
    box_tree = shapely.STRtree(box_list) if box_list else None
    rings = []
    for site in sites:
        centre = site.box.centroid
        if tree is not None:
            i = tree.query_nearest(centre, max_distance=YARD_ROAD_REACH_M)
            if len(i):
                p = nearest_points(centre, lines[int(i[0])])[1]
                towards = np.array([p.x - centre.x, p.y - centre.y])
                if np.hypot(*towards) > 0:
                    normals = _outward_normals(site.box)
                    site.front = int(np.argmax([np.dot(n, towards) for n in normals]))
        site.way_in = _way_in(site)
        ring = site.box.buffer(site.outer, quad_segs=4).difference(
            site.box.buffer(site.inner, join_style="mitre"))
        # No planting on another farm building or works (their own
        # clearance comes from the generator's clear ground).
        hits = box_tree.query(ring, predicate="intersects")
        ring = ring.difference(shapely.union_all([box_list[i] for i in sorted(hits)]))
        site.gross = ring
        rings.append(ring)
    from services.gardens import _less_earlier

    ring_tree = shapely.STRtree(rings) if rings else None
    for n, site in enumerate(sites):
        site.zone = _less_earlier(rings[n], n, rings, ring_tree)
    return sites


def _clump_size(rng, cls: str) -> int:
    counts = np.array(YARD_CLUMP_SIZES[cls], dtype=float)
    return int(rng.choice(len(counts), p=counts / counts.sum())) + 1


def _arc(site: YardSite, rng):
    """The wedge the woody clumps stand in: ``YARD_PLANTED_ARC_DEG`` wide,
    centred away from the road, or on a side drawn for the site."""
    from shapely.geometry import Polygon

    c = site.box.centroid
    if site.front is not None:
        n = _outward_normals(site.box)[site.front]
        mid = math.atan2(-n[1], -n[0])
    else:
        mid = rng.uniform(-math.pi, math.pi)
    half = math.radians(YARD_PLANTED_ARC_DEG) / 2.0
    r = site.outer * 4.0 + 100.0
    steps = 16
    pts = [(c.x, c.y)] + [
        (c.x + r * math.cos(mid - half + 2 * half * i / steps), c.y + r * math.sin(mid - half + 2 * half * i / steps))
        for i in range(steps + 1)
    ]
    return Polygon(pts)


def planted_ground(site: YardSite):
    """All the ground ``plant_yard`` cuts ``blocked`` out of for ``site``:
    its zone and the strip along its walls. What does not reach it cannot
    change what is planted."""
    import shapely

    return shapely.union_all([
        site.zone, site.box.buffer(YARD_PLANT_WALL_M[1], join_style="mitre"),
    ])


def plant_yard(site: YardSite, blocked=None, seed: int = 0) -> list[Planting]:
    """What grows round ``site``: trees, bushes and fruit trees alone or in
    clumps, nettles along the walls and among the bushes. ``blocked``:
    ground nothing grows on (roads, other buildings and their yards, lawns,
    fields, water), a shapely geometry or None."""
    import shapely

    rng = np.random.default_rng(seed)
    zone = site.zone
    if zone is None or zone.is_empty:
        return []
    if blocked is not None and not blocked.is_empty:
        zone = zone.difference(blocked)
    if site.way_in is not None:
        zone = zone.difference(site.way_in)
    if zone.is_empty or zone.area <= 0:
        return []

    cls = site.cls
    # The share of the ring left to plant: a ring cut by a road or shared
    # with a neighbour grows less, at the same density.
    gross = site.box.buffer(site.outer, quad_segs=4).area - site.box.buffer(site.inner, join_style="mitre").area
    share = min(1.0, zone.area / gross) if gross > 0 else 0.0
    ha = site.reference_area / 1e4 * share
    d_tree, d_bush, d_fruit, d_plant = YARD_DENSITY_PER_HA[cls]
    want = {"trees": _scaled(rng, d_tree, ha), "bushes": _scaled(rng, d_bush, ha),
            "fruit_trees": _scaled(rng, d_fruit, ha)}
    n_plants = _scaled(rng, d_plant, ha)

    species = {"trees": YARD_TREE_SPECIES[cls], "bushes": YARD_BUSH_SPECIES[cls],
               "fruit_trees": YARD_FRUIT_SPECIES}
    wall = {"trees": YARD_TREE_WALL_M, "bushes": YARD_BUSH_WALL_M, "fruit_trees": YARD_FRUIT_WALL_M}
    room = {"trees": YARD_TREE_SPACING_M / 2.0, "bushes": YARD_BUSH_SPACING_M / 2.0,
            "fruit_trees": YARD_TREE_SPACING_M / 2.0}
    arc = _arc(site, rng)
    zones = {k: zone.difference(site.box.buffer(w, join_style="mitre")).intersection(arc)
             for k, w in wall.items()}
    out = {k: Planting(species[k], k) for k in want}
    spots = _Spots()

    # The woody objects, drawn one kind at a time in the order of the
    # clump: a clump is a centre and its members round it.
    queue = [k for k in ("trees", "fruit_trees", "bushes") for _ in range(want[k])]
    rng.shuffle(queue)
    x0, z0, x1, z1 = zone.bounds
    while queue:
        size = min(_clump_size(rng, cls), len(queue))
        members, queue = queue[:size], queue[size:]
        centre = None
        for _ in range(40):
            cx, cz = rng.uniform(x0, x1), rng.uniform(z0, z1)
            if shapely.contains_xy(zones[members[0]], cx, cz):
                centre = (cx, cz)
                break
        if centre is None:
            for kind in members:
                for x, z in _scatter(rng, zones[kind], 1, room[kind], spots):
                    out[kind].add(x, z, _pick(rng, species[kind]))
            continue
        reach = YARD_CLUMP_RADIUS_M * math.sqrt(size)
        for i, kind in enumerate(members):
            placed = False
            for _ in range(30):
                if i == 0:
                    x, z = centre
                else:
                    r = reach * math.sqrt(rng.random())
                    a = rng.uniform(0.0, 2.0 * math.pi)
                    x, z = centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)
                if shapely.contains_xy(zones[kind], x, z) and spots.free(x, z, room[kind]):
                    spots.take(x, z, room[kind])
                    out[kind].add(x, z, _pick(rng, species[kind]))
                    placed = True
                    break
                if i == 0:
                    break
            if not placed:
                # No room in the clump (a tree needs more than a bush):
                # it stands alone elsewhere in the ring.
                for x, z in _scatter(rng, zones[kind], 1, room[kind], spots):
                    out[kind].add(x, z, _pick(rng, species[kind]))

    # Plants: some along the walls (not the way in), the rest among the
    # bushes, both as clumps of one.
    plants = Planting(YARD_PLANT_SPECIES[cls], "plants")
    near, far = YARD_PLANT_WALL_M
    strip = site.box.buffer(far, join_style="mitre").difference(site.box.buffer(near, join_style="mitre"))
    if blocked is not None and not blocked.is_empty:
        strip = strip.difference(blocked)
    if site.way_in is not None:
        strip = strip.difference(site.way_in)
    if site.inner > far:
        # A paved yard runs to the walls: the nettles stand at its edge.
        strip = zone.intersection(site.box.buffer(site.inner + far, join_style="mitre"))
    at_wall = sum(rng.random() < YARD_PLANT_WALL_SHARE for _ in range(n_plants))
    for where, n in ((strip, at_wall), (zone, n_plants - at_wall)):
        if n <= 0 or where.is_empty:
            continue
        bx0, bz0, bx1, bz1 = where.bounds
        for _ in range(n):
            for _ in range(40):
                x, z = rng.uniform(bx0, bx1), rng.uniform(bz0, bz1)
                if shapely.contains_xy(where, x, z) and spots.free(x, z, YARD_PLANT_SPACING_M / 2.0):
                    spots.take(x, z, YARD_PLANT_SPACING_M / 2.0)
                    plants.add(x, z, _pick(rng, YARD_PLANT_SPECIES[cls]))
                    break
    result = [p for p in out.values() if len(p)]
    if len(plants):
        result.append(plants)
    return result


def site_seed(site: YardSite) -> str:
    """The text the generator seeds a site's planting with."""
    return f"yard {site.key}"
