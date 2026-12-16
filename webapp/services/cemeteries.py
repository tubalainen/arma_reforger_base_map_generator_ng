"""A cemetery (#566): a stone wall round it with a gate towards the road,
graves in rows along its long side with paths between, and trees along the
inside of the wall. Numbers and their source: config.land_use_sites.
"""

from __future__ import annotations

import numpy as np

from config.land_use_sites import (
    CEMETERY_GATE_WIDTH_M,
    CEMETERY_ROAD_REACH_M,
    CEMETERY_TREE_GAP_M,
    CEMETERY_TREE_GRAVE_CLEARANCE_M,
    CEMETERY_TREE_SHARE,
    CEMETERY_TREE_SPECIES,
    CEMETERY_TREE_WALL_M,
    CEMETERY_WALL_FAMILY,
    CEMETERY_WALL_INSET_M,
    GRAVE_BUILDING_CLEARANCE_M,
    GRAVE_CROSS_PATH_EVERY_M,
    GRAVE_CROSS_PATH_WIDTH_M,
    GRAVE_EMPTY_SHARE,
    GRAVE_FRAME_WEIGHTS,
    GRAVE_FRAMES,
    GRAVE_MAX_PER_SITE,
    GRAVE_PITCH_QUANTILES,
    GRAVE_ROAD_CLEARANCE_M,
    GRAVE_ROW_PITCH_JITTER_M,
    GRAVE_ROW_PITCH_M,
    GRAVE_SIDE_GAP_M,
    GRAVE_STONE_SHARE,
    GRAVE_STONE_WEIGHTS,
    GRAVE_STONE_YAW_DEG,
    GRAVE_STONE_Z_M,
    GRAVE_STONES,
    GRAVE_WALL_CLEARANCE_M,
    GRAVE_YAW_JITTER_DEG,
)
from services.land_use_sites import (
    CEMETERY,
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
    weighted,
)

_STEP_M = 0.5        # how far a row moves on where a grave does not fit


def _half_width(name: str) -> float:
    p = GRAVE_FRAMES[name]
    return max(-p.mins[0], p.maxs[0])


def _pitch(rng) -> float:
    """A centre-to-centre spacing along the row, drawn from the census's
    quantiles (linear between them)."""
    q = np.array([a for a, _ in GRAVE_PITCH_QUANTILES])
    v = np.array([b for _, b in GRAVE_PITCH_QUANTILES])
    return float(np.interp(rng.random(), q, v))


def _grave(rng, key: str, name: str, x: float, z: float, yaw: float) -> list[SiteObject]:
    """The grave ``name`` at ``(x, z)`` and, as often as the census has one,
    its headstone at the head end, turned to face the grave."""
    out = [SiteObject(GRAVE_FRAMES[name], x, z, yaw, key, "grave")]
    if rng.random() < GRAVE_STONE_SHARE[name]:
        stone = weighted(rng, GRAVE_STONE_WEIGHTS[name])
        sx, sz = local_to_world(x, z, yaw, 0.0, GRAVE_STONE_Z_M[name])
        out.append(SiteObject(GRAVE_STONES[stone], sx, sz, yaw + GRAVE_STONE_YAW_DEG, key, "headstone"))
    return out


def _uv(geom, along, across):
    xs, zs = np.asarray(geom.exterior.coords.xy) if geom.geom_type == "Polygon" else (
        np.concatenate([np.asarray(g.exterior.coords.xy[0]) for g in geom.geoms]),
        np.concatenate([np.asarray(g.exterior.coords.xy[1]) for g in geom.geoms]),
    )
    u = xs * along[0] + zs * along[1]
    v = xs * across[0] + zs * across[1]
    return float(u.min()), float(u.max()), float(v.min()), float(v.max())


def grave_ground(area, roads=(), boxes=(), blocked=None, gate=None):
    """Where a grave may stand: ``GRAVE_WALL_CLEARANCE_M`` inside the wall,
    off buildings, roads, ``blocked`` and the path in from the gate."""
    from shapely.geometry import LineString

    zone = area.buffer(-(CEMETERY_WALL_INSET_M + GRAVE_WALL_CLEARANCE_M), join_style="mitre")
    if zone.is_empty:
        return zone
    cuts = [b.buffer(GRAVE_BUILDING_CLEARANCE_M, join_style="mitre") for b in boxes]
    cuts.append(road_cut(roads, GRAVE_ROAD_CLEARANCE_M))
    cuts.append(blocked)
    if gate is not None:
        middle = area.representative_point()
        cuts.append(LineString([(gate.x, gate.y), (middle.x, middle.y)])
                    .buffer(GRAVE_CROSS_PATH_WIDTH_M / 2.0))
    cut = union(cuts)
    return zone.difference(cut) if cut is not None else zone


def grave_rows(key: str, zone, bearing: float) -> list[tuple[float, list[SiteObject]]]:
    """The rows of graves that fit in ``zone``: ``(v, objects)`` per row,
    ``v`` its offset across the cemetery from the zone's middle. Rows run
    along ``bearing``; the graves' heads face one way in a row and the
    other way in the next."""
    from shapely.prepared import prep

    if zone is None or zone.is_empty:
        return []
    rng = rng_for(key, "graves")
    along, across = axes(bearing)
    u0, u1, v0, v1 = _uv(zone, along, across)
    depth = max(max(-p.mins[2], p.maxs[2]) for p in GRAVE_FRAMES.values())
    span = v1 - v0 - 2.0 * depth
    if span < 0:
        return []
    n_rows = int(span // GRAVE_ROW_PITCH_M) + 1
    first = v0 + depth + (span - (n_rows - 1) * GRAVE_ROW_PITCH_M) / 2.0
    v_mid = (v0 + v1) / 2.0
    length = u1 - u0
    n_paths = int(length // GRAVE_CROSS_PATH_EVERY_M)
    paths = [u0 + length * (i + 1) / (n_paths + 1) for i in range(n_paths)]
    inside = prep(zone)

    def to_world(u, v):
        return u * along[0] + v * across[0], u * along[1] + v * across[1]

    rows = []
    for k in range(n_rows):
        v = first + k * GRAVE_ROW_PITCH_M + rng.uniform(-GRAVE_ROW_PITCH_JITTER_M, GRAVE_ROW_PITCH_JITTER_M)
        facing = bearing + (90.0 if k % 2 == 0 else -90.0)
        row: list[SiteObject] = []
        cursor = u0          # no grave reaches back past this
        prev = None          # (centre, half width) of the grave before, in one run
        name = weighted(rng, GRAVE_FRAME_WEIGHTS)
        # Every pass moves the cursor on; the cap only guards against a
        # rounding loop costing the whole job (one stalled here once).
        for _ in range(int((u1 - u0) / _STEP_M) * 4 + 100):
            hw = _half_width(name)
            at = cursor + hw
            if prev is not None:
                at = max(at, prev[0] + max(_pitch(rng), prev[1] + hw + GRAVE_SIDE_GAP_M))
            crossing = [p for p in paths if abs(at - p) < GRAVE_CROSS_PATH_WIDTH_M / 2.0 + hw]
            if crossing:
                cursor, prev = max(crossing) + GRAVE_CROSS_PATH_WIDTH_M / 2.0 + 1e-6, None
                continue
            if at + hw > u1:
                break
            x, z = to_world(at, v)
            yaw = facing + rng.uniform(-GRAVE_YAW_JITTER_DEG, GRAVE_YAW_JITTER_DEG)
            grave = _grave(rng, key, name, x, z, yaw)
            if all(inside.contains(o.footprint()) for o in grave):
                if rng.random() >= GRAVE_EMPTY_SHARE:
                    row.extend(grave)
                prev, cursor = (at, hw), at + hw + GRAVE_SIDE_GAP_M
                name = weighted(rng, GRAVE_FRAME_WEIGHTS)
            else:
                cursor, prev = at - hw + _STEP_M, None
        if row:
            rows.append((v - v_mid, row))
    return rows


def cemetery_trees(key: str, area, graves, roads=(), boxes=(), blocked=None, gate=None):
    """Trees along the inside of the wall, ``CEMETERY_TREE_GAP_M`` apart, a
    share of the spots left empty, none near a grave, a building, a road or
    the gate (``services.gardens.Planting``)."""
    import shapely

    from services.gardens import Planting

    trees = Planting(CEMETERY_TREE_SPECIES, "cemetery_trees")
    ring = area.buffer(-(CEMETERY_WALL_INSET_M + CEMETERY_TREE_WALL_M), join_style="mitre")
    if ring.is_empty:
        return trees
    cuts = [o.footprint() for o in graves]
    keep_off = union(cuts)
    keep_off = keep_off.buffer(CEMETERY_TREE_GRAVE_CLEARANCE_M) if keep_off is not None else None
    others = union([b.buffer(GRAVE_BUILDING_CLEARANCE_M) for b in boxes]
                   + [road_cut(roads, CEMETERY_TREE_WALL_M), blocked]
                   + ([gate.buffer(CEMETERY_GATE_WIDTH_M)] if gate is not None else []))
    keep_off = union([keep_off, others])
    rng = rng_for(key, "trees")
    n = 0
    for part in getattr(ring, "geoms", [ring]):
        line = part.exterior
        steps = int(line.length // CEMETERY_TREE_GAP_M)
        for i in range(steps):
            p = line.interpolate(i * CEMETERY_TREE_GAP_M + CEMETERY_TREE_GAP_M / 2.0)
            n += 1
            if unit(key, f"tree {n}") >= CEMETERY_TREE_SHARE:
                continue
            if keep_off is not None and shapely.intersects_xy(keep_off, p.x, p.y):
                continue
            w = np.array([k.weight for k in CEMETERY_TREE_SPECIES], dtype=float)
            trees.add(p.x, p.y, int(rng.choice(len(w), p=w / w.sum())))
    return trees


def plan_cemetery(key: str, area, roads=(), boxes=(), blocked=None, existing=None,
                  max_graves: int = GRAVE_MAX_PER_SITE) -> SitePlan:
    """The wall, the graves and the trees of one cemetery. ``max_graves``:
    what the map's cap leaves; the rows nearest the middle are kept, whole
    rows only."""
    plan = SitePlan(CEMETERY, key, area, family=CEMETERY_WALL_FAMILY)
    plan.fence, plan.gate = enclosure(area, CEMETERY_WALL_INSET_M, roads, CEMETERY_GATE_WIDTH_M,
                                      CEMETERY_ROAD_REACH_M, existing)
    bearing = long_side_bearing(area)
    zone = grave_ground(area, roads, boxes, blocked, plan.gate)
    rows = grave_rows(key, zone, bearing)
    cap = max(0, min(GRAVE_MAX_PER_SITE, int(max_graves)))
    kept, total, dropped = [], 0, 0
    for v, row in sorted(rows, key=lambda r: abs(r[0])):
        n = sum(1 for o in row if o.kind == "grave")
        if total + n <= cap:
            kept.append(row)
            total += n
        else:
            dropped += n
    for row in kept:
        plan.objects.extend(row)
    graves = plan.objects
    trees = cemetery_trees(key, area, graves, roads, boxes, blocked, plan.gate)
    if len(trees):
        plan.plantings.append(trees)
    plan.stats = {"graves": total, "headstones": len(plan.of_kind("headstone")),
                  "rows": len(kept), "trees": len(trees), "capped": dropped,
                  "gate": plan.gate is not None, "bearing": round(bearing, 1)}
    return plan
