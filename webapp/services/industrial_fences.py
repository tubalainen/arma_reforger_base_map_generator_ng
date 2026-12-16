"""A fence or a wall round industrial sites (#562). Decided in
``config.industrial_fences``.

Everything here is in terrain-local metres (x east, z north), the frame the
layers are written in; the generator hands the lines to
``services.barriers.plan_barriers``, which cuts and lays them as it lays the
OSM barriers and the garden fences (#466).

A site is the ground of one or more works: each hall's placed box grown by
its asphalt yard (#428) and a little more, halls close together taken as
one. Some sites are enclosed, the same ones every run; the line is the
site's outline, open where a road crosses it or, when none does, with a
gate towards the nearest road.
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
)


def _unit(key: str, what: str) -> float:
    """A number in [0, 1) fixed by the site and what it is for."""
    digest = hashlib.sha256(f"{INDUSTRIAL_FENCE_SEED}:{what}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def is_works(building: dict) -> bool:
    """Whether ``building`` is a works on the map: placed, industrial by
    use or by the prefab it is drawn as (``yard_planting.yard_class``), and
    not drawn as a house. A small Lantmäteriet works takes the generic
    ladder and stands as a cottage: no barbed wire round that."""
    from services.building_yards import drawn_as_house
    from services.yard_planting import yard_class

    return yard_class(building) == "industrial" and not drawn_as_house(building)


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
        sites.append(Site(
            key=inside[0][0], members=tuple(k for k, _ in inside), ground=ground,
            boxes=shapely.union_all([box for _, box in inside]),
            family=site_enclosure(inside[0][0]),
        ))
    sites.sort(key=lambda s: s.key)
    return sites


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
    from shapely.ops import nearest_points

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
        outline = LineString(site.ground.exterior.coords)
        near = [lines[int(i)] for i in tree.query(site.ground.buffer(1.0))] if tree is not None else []
        road_area = shapely.union_all(
            [line.buffer(half + INDUSTRIAL_FENCE_ROAD_CLEARANCE_M) for line, half in near]
        ) if near else None
        if road_area is not None and outline.intersects(road_area):
            # A road crosses the line: that is the way in. What lies beyond
            # the road is not the works' ground; no stub stands there.
            own = [g for g in getattr(site.ground.difference(road_area), "geoms",
                                      [site.ground.difference(road_area)])
                   if g.geom_type == "Polygon" and g.intersects(site.boxes)]
            outline = outline.difference(road_area)
            if own:
                outline = outline.intersection(shapely.union_all(own).buffer(0.05))
        else:
            at = None
            if tree is not None:
                i = tree.query_nearest(outline, max_distance=INDUSTRIAL_FENCE_ROAD_REACH_M)
                if len(i):
                    at = nearest_points(outline, lines[int(i[0])][0])[0]
            if at is None:
                # No road in reach: a gate all the same, never a closed cage.
                at = outline.interpolate(_unit(site.key, "gate") * outline.length)
            site.gate = at.buffer(INDUSTRIAL_FENCE_GATE_WIDTH_M / 2.0)
            outline = outline.difference(site.gate)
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
    return fences


def plan_industrial_fences(buildings, transformer, roads=(), cut=None, mapped=None,
                           existing=None, plots=None) -> SitePlan:
    sites = industrial_sites(buildings, transformer)
    return SitePlan(sites, site_fences(sites, roads, cut, mapped, existing, plots))
