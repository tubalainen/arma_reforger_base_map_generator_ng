"""A fence or a wall round industrial sites (#562). Decided in
``config.industrial_fences``.

Everything here is in terrain-local metres (x east, z north), the frame the
layers are written in; the generator hands the lines to
``services.barriers.plan_barriers``, which cuts and lays them as it lays the
OSM barriers and the garden fences (#466).

A site is the ground of one or more works: each hall's placed box grown by
its asphalt yard (#428) and a little more, halls close together taken as
one. Some sites are enclosed, the same ones every run. The line is the
site's outline; a road passing along or through the ground moves the line
to the road's edge on the halls' side. It is open where a road ends in the
site or, when none does, has a gate towards the nearest road.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from config.industrial_fences import (
    INDUSTRIAL_FENCE_DEFAULT_REACH_M,
    INDUSTRIAL_FENCE_FAMILIES,
    INDUSTRIAL_FENCE_GATE_WIDTH_M,
    INDUSTRIAL_FENCE_JOIN_M,
    INDUSTRIAL_FENCE_MAPPED_MIN_M,
    INDUSTRIAL_FENCE_MAPPED_REACH_M,
    INDUSTRIAL_FENCE_MIN_RUN_M,
    INDUSTRIAL_FENCE_OSM_BARRIER_M,
    INDUSTRIAL_FENCE_OUTSIDE_YARD_M,
    INDUSTRIAL_FENCE_PLOT_CLEARANCE_M,
    INDUSTRIAL_FENCE_ROAD_CLEARANCE_M,
    INDUSTRIAL_FENCE_ROAD_REACH_M,
    INDUSTRIAL_FENCE_SEED,
    INDUSTRIAL_FENCE_SHARE,
    INDUSTRIAL_FENCE_SMALL_FAMILY,
    INDUSTRIAL_WALL_MIN_HALL_M2,
)


def _unit(key: str, what: str) -> float:
    """A number in [0, 1) fixed by the site and what it is for."""
    digest = hashlib.sha256(f"{INDUSTRIAL_FENCE_SEED}:{what}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def is_works(building: dict) -> bool:
    """Whether ``building`` is a works: placed, industrial **by its use**
    (the buildings with an asphalt yard, #428), and not drawn as a house.

    Not by the prefab alone: a big Lantmäteriet outbuilding, a sports hall
    or a shop too large for its own ladder is drawn as a factory hall
    (12 of Lanna's 18 such halls are farm outbuildings), and barbed wire
    round a farm's barn is the complaint this answers. Nor a small works
    the generic ladder draws as a cottage."""
    from config.yard_planting import YARD_INDUSTRIAL_CATEGORIES
    from services.building_yards import drawn_as_house, use_category
    from services.yard_planting import yard_class

    # ``yard_class``: placed, no garden, and not drawn as a farm building
    # (a works the ladder draws as a cowshed is a farm on the map).
    return (yard_class(building) == "industrial"
            and use_category(building) in YARD_INDUSTRIAL_CATEGORIES
            and not drawn_as_house(building))


@dataclass
class Site:
    """One industrial site, in terrain-local metres."""

    key: str                     # its first hall's key
    members: tuple               # the keys of its halls
    ground: object               # the fenced ground (shapely Polygon, no holes)
    boxes: object                # its halls as placed (shapely geometry)
    family: Optional[str] = None  # what it is enclosed with, or None: left open
    mapped: bool = False         # a mapped fence or wall encloses it already
    gate: object = None          # the gap cut for its gate, when one was


@dataclass
class SiteFence:
    """A stretch of a site's fence or wall."""

    key: str
    family: str
    line: object                 # shapely LineString


@dataclass
class SitePlan:
    sites: list[Site] = field(default_factory=list)
    fences: list[SiteFence] = field(default_factory=list)

    def counts(self) -> dict:
        """What the metadata says: the sites, how many were chosen, how
        many of those a mapped fence encloses already, and how many got
        a line, by family."""
        fenced = {f.key: f.family for f in self.fences}
        families: dict[str, int] = {}
        for family in fenced.values():
            families[family] = families.get(family, 0) + 1
        return {
            "sites": len(self.sites),
            "chosen": sum(1 for s in self.sites if s.family is not None),
            "already_fenced": sum(1 for s in self.sites if s.mapped),
            "fenced": len(fenced),
            "families": families,
        }


def site_enclosure(key: str) -> Optional[str]:
    """The family the site ``key`` is enclosed with, or None when it is one
    of those left open."""
    if _unit(key, "enclosed") >= INDUSTRIAL_FENCE_SHARE:
        return None
    names = sorted(INDUSTRIAL_FENCE_FAMILIES)
    weights = np.array([INDUSTRIAL_FENCE_FAMILIES[n] for n in names], dtype=float)
    cum = np.cumsum(weights / weights.sum())
    return names[min(int(np.searchsorted(cum, _unit(key, "family"), side="right")), len(names) - 1)]


def industrial_sites(buildings: Sequence[dict], transformer) -> list[Site]:
    """Every industrial site of the map, in the order of their keys."""
    import shapely
    from shapely.geometry import Polygon

    from services.building_pads import place_building
    from services.building_yards import building_box_ring, yard_of
    from services.gardens import plot_key

    halls = []
    for building in buildings or []:
        if not is_works(building):
            continue
        placed = place_building(building, transformer)
        if placed is None:
            continue
        box = Polygon(building_box_ring(placed, building["enfusion_prefab"]))
        if not box.is_valid or box.area <= 0:
            continue
        yard = yard_of(building)
        reach = float(yard[1]) if yard is not None and yard[0] != "lawn" else INDUSTRIAL_FENCE_DEFAULT_REACH_M
        ground = box.buffer(reach + INDUSTRIAL_FENCE_OUTSIDE_YARD_M, join_style="mitre")
        halls.append((plot_key(building), box, ground))
    if not halls:
        return []
    halls.sort(key=lambda h: h[0])
    # Closed over the gaps between neighbouring halls: one line round both.
    joined = shapely.union_all([g for _, _, g in halls])
    joined = joined.buffer(INDUSTRIAL_FENCE_JOIN_M, join_style="mitre").buffer(
        -INDUSTRIAL_FENCE_JOIN_M, join_style="mitre")
    sites = []
    for part in getattr(joined, "geoms", [joined]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        inside = [(k, box) for k, box, _ in halls if part.contains(box.centroid)]
        if not inside:
            continue
        ground = Polygon(part.exterior).simplify(0.01)
        boxes = shapely.union_all([box for _, box in inside])
        family = site_enclosure(inside[0][0])
        if family is not None and boxes.area < INDUSTRIAL_WALL_MIN_HALL_M2:
            family = INDUSTRIAL_FENCE_SMALL_FAMILY          # no wall round a hut
        sites.append(Site(
            key=inside[0][0], members=tuple(k for k, _ in inside), ground=ground,
            boxes=boxes, family=family,
        ))
    sites.sort(key=lambda s: s.key)
    return sites


def _polygons(geometry) -> list:
    return [g for g in getattr(geometry, "geoms", [geometry])
            if g.geom_type == "Polygon" and not g.is_empty]


def _own_ground(site: Site, near: Sequence) -> list:
    """The site's ground on its halls' side of the roads, one polygon per
    part a road leaves it in.

    A road that passes along or through the ground is not a way in: the
    ground ends at its edge and the fence runs along it (the frontage).
    A road that ends in the ground is: its slot is closed again, so the
    line crosses it and is opened there.
    """
    import shapely
    from shapely.geometry import Polygon

    if not near:
        return [site.ground]
    reach = max(half for _, half in near) + INDUSTRIAL_FENCE_ROAD_CLEARANCE_M
    # A hair wider than the gap cut in the line, so the frontage is not
    # taken for a crossing.
    corridor = shapely.union_all(
        [line.buffer(half + INDUSTRIAL_FENCE_ROAD_CLEARANCE_M + 0.05) for line, half in near])
    out = []
    for part in _polygons(site.ground.difference(corridor)):
        closed = part.buffer(reach + 0.5, join_style="mitre").buffer(-(reach + 0.5), join_style="mitre")
        # Ground beyond the road is not the works': only what holds a hall.
        closed = [g for g in _polygons(closed.intersection(site.ground)) if g.intersects(site.boxes)]
        out.extend(Polygon(g.exterior) for g in closed)
    return out


def _gate_point(outline, road):
    """Where the gate stands: the point of ``outline`` nearest ``road``.
    Along a frontage the whole side is as near, and the gate stands at its
    middle, not at the corner the nearest-point search happens to give."""
    import shapely
    from shapely.ops import nearest_points

    band = outline.intersection(road.buffer(outline.distance(road) + 0.5))
    if band.geom_type == "MultiLineString":
        band = shapely.line_merge(band)
    parts = [g for g in getattr(band, "geoms", [band]) if g.geom_type == "LineString" and not g.is_empty]
    if not parts:
        return nearest_points(outline, road)[0]
    return max(parts, key=lambda g: g.length).interpolate(0.5, normalized=True)


def site_fences(sites: Sequence[Site], roads: Sequence = (), cut=None, mapped=None,
                existing=None, plots=None) -> list[SiteFence]:
    """The fence or wall round each enclosed site.

    ``roads``: ``(LineString, half width)`` per road as built. ``cut``:
    ground no fence stands on (other buildings, water, railway beds), a
    shapely geometry or None. ``mapped``: the mapped fences and walls (a
    geometry or None); a site with one about it is left alone, it is
    enclosed already. ``existing``: every mapped barrier and hedge; a
    stretch of the line this close to one is left out. ``plots``: the
    house plots (#466), a geometry or None; their own edges stand.
    """
    import shapely
    from shapely.geometry import LineString

    lines = [(line, float(half)) for line, half in roads if line is not None and not line.is_empty]
    tree = shapely.STRtree([line for line, _ in lines]) if lines else None
    away = (existing.buffer(INDUSTRIAL_FENCE_OSM_BARRIER_M)
            if existing is not None and not existing.is_empty else None)
    off_plots = (plots.buffer(INDUSTRIAL_FENCE_PLOT_CLEARANCE_M)
                 if plots is not None and not plots.is_empty else None)
    fences: list[SiteFence] = []
    for site in sites:
        if site.family is None:
            continue
        if mapped is not None and not mapped.is_empty:
            about = mapped.intersection(site.ground.buffer(INDUSTRIAL_FENCE_MAPPED_REACH_M))
            if about.length >= INDUSTRIAL_FENCE_MAPPED_MIN_M:
                site.mapped = True
                continue
        near = [lines[int(i)] for i in tree.query(site.ground.buffer(1.0))] if tree is not None else []
        near = [(line, half) for line, half in near
                if line.distance(site.ground) <= half + INDUSTRIAL_FENCE_ROAD_CLEARANCE_M + 0.05]
        road_area = shapely.union_all(
            [line.buffer(half + INDUSTRIAL_FENCE_ROAD_CLEARANCE_M) for line, half in near]
        ) if near else None
        gates = []
        for ground in _own_ground(site, near):
            outline = LineString(ground.exterior.coords)
            if road_area is not None and outline.intersects(road_area):
                # A road ends in the ground: where it crosses the line is
                # the way in.
                outline = outline.difference(road_area)
            else:
                at = None
                if tree is not None:
                    i = tree.query_nearest(outline, max_distance=INDUSTRIAL_FENCE_ROAD_REACH_M)
                    if len(i):
                        at = _gate_point(outline, lines[int(i[0])][0])
                if at is None:
                    # No road in reach: a gate all the same, never a closed cage.
                    at = outline.interpolate(_unit(site.key, "gate") * outline.length)
                gates.append(at.buffer(INDUSTRIAL_FENCE_GATE_WIDTH_M / 2.0))
                outline = outline.difference(gates[-1])
            for area in (cut, off_plots, away):
                if area is not None and not area.is_empty and not outline.is_empty:
                    outline = outline.difference(area)
            if outline.is_empty:
                continue
            if outline.geom_type in ("MultiLineString", "GeometryCollection"):
                parts = [g for g in outline.geoms if g.geom_type == "LineString" and not g.is_empty]
                outline = shapely.line_merge(shapely.MultiLineString(parts)) if parts else None
            if outline is None or outline.is_empty:
                continue
            for part in getattr(outline, "geoms", [outline]):
                if part.geom_type == "LineString" and part.length >= INDUSTRIAL_FENCE_MIN_RUN_M:
                    fences.append(SiteFence(site.key, site.family, part))
        site.gate = shapely.union_all(gates) if gates else None
    return fences


def plan_industrial_fences(buildings, transformer, roads=(), cut=None, mapped=None,
                           existing=None, plots=None) -> SitePlan:
    sites = industrial_sites(buildings, transformer)
    return SitePlan(sites, site_fences(sites, roads, cut, mapped, existing, plots))
