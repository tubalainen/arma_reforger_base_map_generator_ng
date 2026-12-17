"""Allotments (#566): a wooden fence round the area with a gate towards the
road, plots in a grid along its long side, each with kitchen-garden beds
(#466's vegetables) and a shed in its back corner. Numbers and their
source: config.land_use_sites.
"""

from __future__ import annotations

import numpy as np

from config.gardens import GARDEN_BED_ROW_GAP_M, GARDEN_BED_SIZE_M, GARDEN_VEGETABLES
from config.land_use_sites import (
    ALLOTMENT_BED_BUILDING_M,
    ALLOTMENT_BED_FRONT_M,
    ALLOTMENT_BED_GAP_M,
    ALLOTMENT_BEDS,
    ALLOTMENT_FENCE_CLEARANCE_M,
    ALLOTMENT_FENCE_FAMILY,
    ALLOTMENT_FENCE_INSET_M,
    ALLOTMENT_GATE_WIDTH_M,
    ALLOTMENT_MAX_PLOTS,
    ALLOTMENT_MAX_VEGETABLES,
    ALLOTMENT_PATH_M,
    ALLOTMENT_PLOT_M,
    ALLOTMENT_PLOT_MIN_CLEAR,
    ALLOTMENT_ROAD_CLEARANCE_M,
    ALLOTMENT_ROAD_REACH_M,
    ALLOTMENT_SHED_EDGE_M,
    SHED,
)
from services.land_use_sites import (
    ALLOTMENTS,
    SiteObject,
    SitePlan,
    axes,
    enclosure,
    local_to_world,
    long_side_bearing,
    rng_for,
    road_cut,
    union,
    unit,
)


def _rect(along, across, u0, u1, v0, v1):
    from shapely.geometry import Polygon

    return Polygon([(u * along[0] + v * across[0], u * along[1] + v * across[1])
                    for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])


def allotment_plots(area, bearing: float, roads=(), boxes=(), blocked=None):
    """The plots of the grid that lie inside the fence with enough clear
    ground: ``(u0, v0, polygon)`` per plot (its corner in the grid's own
    axes), and the clear ground."""
    from shapely.prepared import prep

    zone = area.buffer(-(ALLOTMENT_FENCE_INSET_M + ALLOTMENT_FENCE_CLEARANCE_M), join_style="mitre")
    if zone.is_empty:
        return [], zone
    cut = union([b for b in boxes] + [road_cut(roads, ALLOTMENT_ROAD_CLEARANCE_M), blocked])
    clear = zone.difference(cut) if cut is not None else zone
    along, across = axes(bearing)
    hull = zone.convex_hull.exterior.coords.xy
    hx, hz = np.asarray(hull[0]), np.asarray(hull[1])
    u = hx * along[0] + hz * along[1]
    v = hx * across[0] + hz * across[1]
    pu, pv = ALLOTMENT_PLOT_M
    su, sv = pu + ALLOTMENT_PATH_M, pv + ALLOTMENT_PATH_M
    nu = int((u.max() - u.min() + ALLOTMENT_PATH_M) // su)
    nv = int((v.max() - v.min() + ALLOTMENT_PATH_M) // sv)
    if nu < 1 or nv < 1:
        return [], clear
    u_start = (u.min() + u.max()) / 2.0 - (nu * su - ALLOTMENT_PATH_M) / 2.0
    v_start = (v.min() + v.max()) / 2.0 - (nv * sv - ALLOTMENT_PATH_M) / 2.0
    inside = prep(zone)
    plots = []
    for i in range(nu):
        for j in range(nv):
            u0, v0 = u_start + i * su, v_start + j * sv
            rect = _rect(along, across, u0, u0 + pu, v0, v0 + pv)
            if not inside.contains(rect):
                continue
            if rect.intersection(clear).area < ALLOTMENT_PLOT_MIN_CLEAR * rect.area:
                continue
            plots.append((u0, v0, rect))
    return plots, clear


def _shed(key: str, bearing: float, along, across, u0, v0, right: bool) -> SiteObject:
    """The shed in the plot's back corner (far from the path in front),
    its long side along the row and its local +Z towards the front."""
    pu, pv = ALLOTMENT_PLOT_M
    w = SHED.maxs[0] - SHED.mins[0]
    d = SHED.maxs[2] - SHED.mins[2]
    cu = (u0 + pu - ALLOTMENT_SHED_EDGE_M - w / 2.0) if right else (u0 + ALLOTMENT_SHED_EDGE_M + w / 2.0)
    cv = v0 + pv - ALLOTMENT_SHED_EDGE_M - d / 2.0
    cx, cz = cu * along[0] + cv * across[0], cu * along[1] + cv * across[1]
    yaw = bearing - 90.0       # local +Z to -across (the front), local +X along +u
    bx, bz = local_to_world(0.0, 0.0, yaw, (SHED.mins[0] + SHED.maxs[0]) / 2.0,
                            (SHED.mins[2] + SHED.maxs[2]) / 2.0)
    return SiteObject(SHED, cx - bx, cz - bz, yaw, key, "shed")


def _beds(rng, along, across, bearing, u0, v0, right: bool, ground):
    """Two or three beds in front of the shed's other half: one vegetable
    a bed, in rows along the plot (``services.gardens.Planting``)."""
    import shapely

    from services.gardens import Planting

    pu, _ = ALLOTMENT_PLOT_M
    across_m, along_m = GARDEN_BED_SIZE_M
    cu = u0 + (pu * 0.3 if right else pu * 0.7)
    out = []
    v = v0 + ALLOTMENT_BED_FRONT_M
    for _ in range(int(ALLOTMENT_BEDS[int(rng.integers(len(ALLOTMENT_BEDS)))])):
        bed = _rect(along, across, cu - along_m / 2.0, cu + along_m / 2.0, v, v + across_m)
        if not ground.contains(bed):
            v += across_m + ALLOTMENT_BED_GAP_M
            continue
        w = np.array([g.kind.weight for g in GARDEN_VEGETABLES], dtype=float)
        veg = GARDEN_VEGETABLES[int(rng.choice(len(w), p=w / w.sum()))]
        planting = Planting((veg.kind,), "vegetables")
        rows = max(int(across_m / GARDEN_BED_ROW_GAP_M), 1)
        k = int(along_m / veg.gap_m)
        for r in range(rows):
            side = v + across_m / 2.0 + (r - (rows - 1) / 2.0) * GARDEN_BED_ROW_GAP_M
            for j in range(k):
                s = cu + (j - (k - 1) / 2.0) * veg.gap_m
                x, z = s * along[0] + side * across[0], s * along[1] + side * across[1]
                if shapely.intersects_xy(ground, x, z):
                    yaw = bearing + rng.uniform(-5.0, 5.0) if veg.along_z else float("nan")
                    planting.add(x, z, 0, yaw)
        if len(planting):
            out.append(planting)
        v += across_m + ALLOTMENT_BED_GAP_M
    return out


def plan_allotments(key: str, area, roads=(), boxes=(), blocked=None, existing=None,
                    max_plots: int = ALLOTMENT_MAX_PLOTS,
                    max_vegetables: int = ALLOTMENT_MAX_VEGETABLES) -> SitePlan:
    """The fence, the plots, their sheds and beds. ``max_plots`` and
    ``max_vegetables``: what the map's caps leave; the plots nearest the
    middle are kept and planted first. A plot whose beds would pass
    ``max_vegetables`` keeps its shed and gets no plants."""
    plan = SitePlan(ALLOTMENTS, key, area, family=ALLOTMENT_FENCE_FAMILY)
    plan.fence, plan.gate = enclosure(area, ALLOTMENT_FENCE_INSET_M, roads, ALLOTMENT_GATE_WIDTH_M,
                                      ALLOTMENT_ROAD_REACH_M, existing)
    bearing = long_side_bearing(area)
    along, across = axes(bearing)
    plots, clear = allotment_plots(area, bearing, roads, boxes, blocked)
    middle = area.centroid
    plots.sort(key=lambda p: (p[2].centroid.distance(middle), p[0], p[1]))
    cap = max(0, int(max_plots))
    kept, capped = plots[:cap], max(0, len(plots) - cap)
    houses = union(boxes)
    room = clear.difference(houses.buffer(ALLOTMENT_BED_BUILDING_M)) if houses is not None else clear
    sheds = skipped = 0
    vegetables_left = max(0, int(max_vegetables))
    unplanted = vegetables_capped = 0
    for n, (u0, v0, rect) in enumerate(kept):
        right = unit(key, f"shed {round(u0, 1)} {round(v0, 1)}") < 0.5
        rng = rng_for(key, f"plot {round(u0, 1)} {round(v0, 1)}")
        taken = None
        if houses is not None and houses.intersects(rect):
            skipped += 1
        else:
            shed = _shed(key, bearing, along, across, u0, v0, right)
            if clear.contains(shed.footprint()):
                plan.objects.append(shed)
                taken = shed.footprint(0.5)
                sheds += 1
        ground = rect.intersection(room)
        if taken is not None:
            ground = ground.difference(taken)
        if ground.is_empty:
            continue
        beds = _beds(rng, along, across, bearing, u0, v0, right, ground)
        n_veg = sum(len(p) for p in beds)
        if n_veg > vegetables_left:
            unplanted += 1
            vegetables_capped += n_veg
            continue
        vegetables_left -= n_veg
        plan.plantings.extend(beds)
    plan.stats = {"plots": len(kept), "sheds": sheds, "sheds_skipped": skipped,
                  "beds": len(plan.plantings),
                  "vegetables": sum(len(p) for p in plan.plantings),
                  "capped": capped, "unplanted_plots": unplanted,
                  "capped_vegetables": vegetables_capped,
                  "gate": plan.gate is not None,
                  "bearing": round(bearing, 1)}
    return plan
