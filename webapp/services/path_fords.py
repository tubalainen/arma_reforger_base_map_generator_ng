"""
Fords: where a path goes through a small stream (#668).

A path, a footway, a bridleway or steps crossing a ditch, a drain or a stream
gets no pipe (#628: pipes only under real roads) and no bridge deck (#601: the
road deck is far too big and there is no vanilla footbridge). The way goes
down to the stream's bed and the water runs over it. Until #668 nothing shaped
the ground for that: the road bed keeps off water and its banks, so the path
was draped over the V of the carve on a spline with a point every 8 m, up to
0.8 m over the bed and 0.5 m under the banks (SE_59N_15E: 13 crossings). A way
tagged as a bridge had no bed at all and kept its prefab's road flatter
(#632), which filled the stream cut under it (1.15 m of depth down to 0.58).

This module shapes the ford inside the road bed step:

* ``on_the_ground``: a bridge way of a class that gets no deck, and shares
  none, is a way on the ground. It gets a bed like any other path.
* ``find_path_fords``: where such ways and ordinary paths cross small
  flowing water (the same water and the same angle test as the piped
  crossings of ``stream_crossings``, which leaves these ways out).
* ``shape_fords``: the path's height through each crossing. In the stream's
  carve it is the carved ground on the centre line, so the path lies on the
  bed and the water ribbon runs through; from there it rises at
  ``PATH_FORD_SLOPE`` at most until it meets the ground the path would lie on
  anyway; near the water, where the ordinary bed fades out, it follows the
  ground on the centre line. The bed step lays that height across the path's
  bed (its width and the bed's margin, no shoulder), which cuts the banks to
  the path's width, and never raises a carved cell: the channel is not
  filled.
* ``densify_at_fords``: spline points every ``PATH_FORD_POINT_SPACING_M``
  through the ford, heights read from the finished heightmap like every
  other point, so the road's curve follows the ramps.

The water over the path is as deep as the stream is there (its carve is about
1 m, the water 0.6-0.8 m at the median). A crossing whose banks need a ramp
longer than ``PATH_FORD_MAX_RAMP_M`` is no ford and is left as the ground is.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from config.bridges import BRIDGE_NO_DECK_CLASSES
from config.roads import (
    PATH_FORD_CHANNEL_M,
    PATH_FORD_MAX_RAMP_M,
    PATH_FORD_POINT_SPACING_M,
    PATH_FORD_SLOPE,
    ROAD_BED_MARGIN_M,
)

logger = logging.getLogger(__name__)

# A cut or a raise smaller than this is the ground as it was.
_TOL_M = 0.05


def on_the_ground(props: dict, plans: Optional[list]) -> bool:
    """A way tagged as a bridge that is built on the ground: of a class that
    gets no deck of its own (``BRIDGE_NO_DECK_CLASSES``, #601) and not riding
    on a road bridge's deck either. ``props``: the way's properties, with
    ``highway`` (or ``highway_type``) and ``osm_ids`` / ``osm_id``."""
    from services.road_bridges import is_deck_bridge, plan_for_road

    if not is_deck_bridge(props or {}):
        return False
    highway = props.get("highway") or props.get("highway_type") or ""
    if highway not in BRIDGE_NO_DECK_CLASSES:
        return False
    ids = props.get("osm_ids") or [props.get("osm_id")]
    return plan_for_road(plans or [], ids) is None


def find_path_fords(
    road_features: Optional[dict],
    water_features: Optional[dict],
    transformer,
    plans: Optional[list] = None,
    blocked: Optional[np.ndarray] = None,
) -> list[dict]:
    """Where a path crosses small flowing water with nothing built: local
    terrain metres ``x``, ``z``, the way's ``highway`` and whether it is
    tagged as a ``bridge``.

    The ways: ``stream_crossings.FORD_HIGHWAYS``, on the ground (not in a
    tunnel, not on a deck; a bridge way only when ``on_the_ground``). The
    water: an open ditch, drain or stream line, not where ``blocked`` (a
    lake, a river, a wetland, the sea), crossed at
    ``CROSSING_MIN_ANGLE_DEG`` or more."""
    from shapely.geometry import LineString
    from shapely.strtree import STRtree

    from services.road_bed import _built_width_m, _is_structure
    from services.stream_crossings import (
        CROSSING_MIN_ANGLE_DEG,
        CROSSING_WATER_TYPES,
        FORD_HIGHWAYS,
        _MERGE_M,
        _direction_at,
        _line_parts,
        _local,
        is_covered,
    )

    size = getattr(transformer, "terrain_size_m", None)
    if not size or not road_features or not water_features:
        return []
    width_m, depth_m = size

    waters = []
    for feature in water_features.get("features", []) or []:
        props = feature.get("properties", {}) or {}
        if props.get("water_type") not in CROSSING_WATER_TYPES or is_covered(props):
            continue
        for part in _line_parts(feature.get("geometry")):
            pts = _local(transformer, part)
            if len(pts) >= 2:
                waters.append(LineString(pts))
    if not waters:
        return []

    ways = []
    for feature in road_features.get("features", []) or []:
        props = feature.get("properties", {}) or {}
        highway = props.get("highway") or props.get("highway_type")
        if highway not in FORD_HIGHWAYS or not _built_width_m(feature):
            continue
        bridge = on_the_ground(props, plans)
        if _is_structure(props) and not bridge:
            continue
        for part in _line_parts(feature.get("geometry")):
            pts = _local(transformer, part)
            if len(pts) >= 2:
                ways.append((highway, bridge, LineString(pts)))
    if not ways:
        return []

    tree = STRtree([line for _, _, line in ways])
    rows, cols = (blocked.shape if blocked is not None else (0, 0))
    out: list[dict] = []
    for water in waters:
        for index in tree.query(water):
            highway, bridge, way = ways[int(index)]
            hit = way.intersection(water)
            for point in getattr(hit, "geoms", [hit]):
                if point.is_empty or point.geom_type != "Point":
                    continue
                x, z = float(point.x), float(point.y)
                if not (0.0 <= x <= width_m and 0.0 <= z <= depth_m):
                    continue
                if blocked is not None:
                    col = int(round(x / width_m * (cols - 1)))
                    row = int(round((rows - 1) - z / depth_m * (rows - 1)))
                    if blocked[row, col]:
                        continue
                rdir = _direction_at(way, way.project(point))
                wdir = _direction_at(water, water.project(point))
                cos = abs(rdir[0] * wdir[0] + rdir[1] * wdir[1])
                if math.degrees(math.acos(min(1.0, cos))) < CROSSING_MIN_ANGLE_DEG:
                    continue
                near = [c for c in out if math.hypot(c["x"] - x, c["z"] - z) < _MERGE_M]
                if near:
                    # A way split at the stream: one ford.
                    near[0]["bridge"] = near[0]["bridge"] or bridge
                    continue
                out.append({"x": x, "z": z, "highway": highway, "bridge": bridge})
    return out


def _is_ford_piece(piece) -> bool:
    from services.stream_crossings import FORD_HIGHWAYS

    if piece.rail:
        return False
    return ((piece.feature.get("properties") or {}).get("highway")) in FORD_HIGHWAYS


def shape_fords(
    pieces: list,
    fords: list[dict],
    elevation: np.ndarray,
    protect_mask: Optional[np.ndarray],
    size: tuple[float, float],
    cell_size_m: float,
) -> tuple[Optional[np.ndarray], np.ndarray, dict]:
    """Give the path pieces their height through each ford of ``fords``
    (``find_path_fords``), in place (``profile``, ``valid``).

    Returns ``(strip, ford_piece, stats)``. ``strip``: the cells of the
    paths' own beds through the fords, where ``road_bed`` lays a ford piece's
    bed whole, water or not (``None`` when no ford was shaped).
    ``ford_piece``: per piece, whether ``strip`` is its to lay.
    ``stats["records"]``: one dict per shaped ford (``x``, ``z``,
    ``reach_m``: how far along the path its height was set here), which the
    caller pops; the roads layer puts spline points there.

    Height along a path within reach of a ford, ``min(U, F)``:

    * ``U``: the ordinary bed's height where the ordinary bed has full
      strength, the ground on the centre line where it has none (near the
      water), in proportion between. Laid whole, it is the ground the fading
      bed would have left on the centre line, level across the path.
    * ``F``: from every point of the centre line in the stream's carve
      (within ``PATH_FORD_CHANNEL_M`` of the crossing), the ground there plus
      ``PATH_FORD_SLOPE`` times the distance: the ramp down each bank, as
      far out as the ground lies above it.

    So the centre line keeps the carved bed's height in the channel. The bed
    step never raises a carved cell of ``strip`` (it only cuts there), so
    the channel stays open beside the centre line too, at a slant crossing.
    """
    ford_piece = np.array([_is_ford_piece(p) for p in pieces], dtype=bool)
    stats = {
        "crossings": len(fords), "shaped": 0, "bridge_ways": 0, "over_limit": 0,
        "no_channel": 0, "off_path": 0, "max_cut_m": 0.0, "max_ramp_m": 0.0, "records": [],
    }
    if not fords or protect_mask is None or not ford_piece.any():
        return None, ford_piece, stats
    rows, cols = elevation.shape
    width_m, depth_m = size
    cell_x = width_m / (cols - 1)
    cell_z = depth_m / (rows - 1)
    wet_all = np.asarray(protect_mask, dtype=bool)

    members = np.flatnonzero(ford_piece)
    sx = np.concatenate([pieces[i].x for i in members])
    sz = np.concatenate([pieces[i].z for i in members])
    owner = np.concatenate([np.full(len(pieces[i].x), i, dtype=np.intp) for i in members])
    local = np.concatenate([np.arange(len(pieces[i].x), dtype=np.intp) for i in members])
    ground = np.concatenate([pieces[i].natural for i in members])
    weight = np.concatenate([pieces[i].weight for i in members])
    usual = np.concatenate([
        np.where(pieces[i].valid, pieces[i].profile, pieces[i].natural) for i in members
    ])
    inside = (sx >= 0.0) & (sx <= width_m) & (sz >= 0.0) & (sz <= depth_m)
    upper = weight * usual + (1.0 - weight) * ground
    ramp = np.full(len(sx), np.inf)
    tree = cKDTree(np.column_stack([sx, sz]))

    reach = PATH_FORD_CHANNEL_M + PATH_FORD_MAX_RAMP_M
    strip = np.zeros(elevation.shape, dtype=bool)
    shaped: list[tuple[dict, np.ndarray]] = []
    for ford in fords:
        x0, z0 = ford["x"], ford["z"]
        at = np.asarray(tree.query_ball_point((x0, z0), reach), dtype=np.intp)
        at = at[inside[at]] if at.size else at
        if not at.size or np.hypot(sx[at] - x0, sz[at] - z0).min() > 2.0 * max(cell_x, cell_z):
            stats["off_path"] += 1
            continue
        nearest = at[np.argmin(np.hypot(sx[at] - x0, sz[at] - z0))]
        piece = pieces[owner[nearest]]
        half = piece.width / 2.0 + ROAD_BED_MARGIN_M
        col = np.clip(np.rint(sx[at] / cell_x).astype(np.intp), 0, cols - 1)
        row = np.clip(np.rint((rows - 1) - sz[at] / cell_z).astype(np.intp), 0, rows - 1)
        channel = wet_all[row, col] & (np.hypot(sx[at] - x0, sz[at] - z0) <= PATH_FORD_CHANNEL_M)
        if not channel.any():
            # Nothing was carved here (a stretch left dry, a gap): no ford.
            stats["no_channel"] += 1
            continue
        ax, az, bed = sx[at][channel], sz[at][channel], ground[at][channel]
        away = np.hypot(sx[at][:, None] - ax[None, :], sz[at][:, None] - az[None, :])
        ford_height = (bed[None, :] + PATH_FORD_SLOPE * away).min(axis=1)
        # The ramp ends where the ground first lies at or under it, going
        # out from the carve; a steep hillside further on is not its work.
        out = away.min(axis=1)
        digs = ground[at] > ford_height + _TOL_M
        needed = 0.0
        for edge in np.arange(1.0, reach + 1.0, 1.0):
            ring = (out > edge - 1.0) & (out <= edge)
            if ring.any() and not digs[ring].any():
                break
            needed = float(edge)
        if needed > PATH_FORD_MAX_RAMP_M:
            stats["over_limit"] += 1
            continue
        ford_height = np.where(out <= needed, ford_height, np.inf)
        # Its length as a walker meets it: from the lowest of the bed to
        # the furthest ground it cuts.
        cut = digs & (out <= needed)
        low = bed <= bed.min() + _TOL_M
        length = float(away[cut][:, low].min(axis=1).max()) if cut.any() else 0.0

        c0 = max(0, int(math.floor((x0 - reach - half) / cell_x)))
        c1 = min(cols, int(math.ceil((x0 + reach + half) / cell_x)) + 1)
        r0 = max(0, int(math.floor((rows - 1) - (z0 + reach + half) / cell_z)))
        r1 = min(rows, int(math.ceil((rows - 1) - (z0 - reach - half) / cell_z)) + 1)
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        dist, _ = cKDTree(np.column_stack([sx[at], sz[at]])).query(
            np.column_stack([(cc * cell_x).ravel(), (((rows - 1) - rr) * cell_z).ravel()]),
            distance_upper_bound=half,
        )
        strip[r0:r1, c0:c1] |= np.isfinite(dist).reshape(cc.shape)
        ramp[at] = np.minimum(ramp[at], ford_height)
        stats["shaped"] += 1
        stats["bridge_ways"] += int(bool(ford.get("bridge")))
        stats["max_ramp_m"] = max(stats["max_ramp_m"], length)
        shaped.append((ford, at))

    if not shaped:
        return None, ford_piece, stats
    touched = np.zeros(len(sx), dtype=bool)
    for _, at in shaped:
        touched[at] = True
    final = np.minimum(upper, ramp)
    for index in np.flatnonzero(touched):
        piece = pieces[owner[index]]
        piece.profile[local[index]] = final[index]
        piece.valid[local[index]] = True
    stats["max_cut_m"] = float(max(0.0, (ground - final)[touched].max()))
    step = max(cell_x, cell_z)
    for ford, at in shaped:
        # As far as the path's height is not the ordinary bed's at full
        # strength: the ramps, and the ground the fading bed leaves.
        own = (np.abs(final[at] - usual[at]) > 0.01) | (weight[at] < 1.0)
        far = np.hypot(sx[at] - ford["x"], sz[at] - ford["z"])[own]
        stats["records"].append({
            "x": float(ford["x"]),
            "z": float(ford["z"]),
            "reach_m": float(min(reach, (far.max() if far.size else 0.0) + step)),
            "bridge": bool(ford.get("bridge")),
        })
    return strip, ford_piece, stats


def near_a_ford(points: list[dict], fords: Optional[list]) -> list[bool]:
    """Per point (local ``x``, ``z``): within a ford's reach."""
    if not fords:
        return [False] * len(points)
    return [
        any(math.hypot(p["x"] - f["x"], p["z"] - f["z"]) <= f["reach_m"] for f in fords)
        for p in points
    ]


def densify_at_fords(
    points: list[dict],
    fords: Optional[list],
    elevation: Optional[np.ndarray],
    size: Optional[tuple[float, float]],
    cell_size_m: float = PATH_FORD_POINT_SPACING_M,
) -> tuple[list[dict], int]:
    """``points`` (a path's spline points, local ``x``/``y``/``z``, ``y`` up)
    with a point every ``PATH_FORD_POINT_SPACING_M`` (the terrain's cell,
    where that is larger) through each ford of ``fords``
    (``shape_fords``' records), each at the height of the finished terrain
    ``elevation`` as the others are. Returns the points and how many were
    added. A segment 8 m long cannot follow a ramp down a bank 4 m long."""
    if not fords or elevation is None or not size or len(points) < 2:
        return points, 0
    from services.utils.terrain_surface import sample_surface_local

    spacing = max(PATH_FORD_POINT_SPACING_M, float(cell_size_m))
    out = [points[0]]
    added = 0
    for a, b in zip(points, points[1:]):
        length = math.hypot(b["x"] - a["x"], b["z"] - a["z"])
        pieces = int(math.ceil(length / spacing - 1e-6))
        if pieces > 1:
            ts = [k / pieces for k in range(1, pieces)]
            new = [
                {"x": a["x"] + (b["x"] - a["x"]) * t, "z": a["z"] + (b["z"] - a["z"]) * t}
                for t in ts
            ]
            keep = [p for p, close in zip(new, near_a_ford(new, fords)) if close]
            if keep:
                heights = sample_surface_local(
                    elevation, [p["x"] for p in keep], [p["z"] for p in keep], size,
                )
                for p, y in zip(keep, heights):
                    out.append({
                        **{k: v for k, v in a.items() if k not in ("x", "y", "z")},
                        "x": round(float(p["x"]), 3),
                        "y": round(float(y), 3),
                        "z": round(float(p["z"]), 3),
                    })
                added += len(keep)
        out.append(b)
    return out, added
