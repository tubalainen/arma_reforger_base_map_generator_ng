"""
Terrace units that share a wall become one row (issue #574).

Lantmäteriet draws a Swedish terrace (radhus, kedjehus) one unit at a time,
and OSM sometimes does too. One unit is about 7 m along the row and 12 m
deep, narrower than any house prefab, so each became a detached house of its
own and the overlap pass (#310) dropped about every second one. The owner
decided on 2026-12-16 to merge the units that share a wall into rows before
the prefab is chosen. ``extract_building_features`` then lays each row as a
row of houses, the same way it lays a terrace drawn as one outline (#564).

What counts as a shared wall, and when a run is straight, is set in
``config.buildings`` (``TERRACE_*``):

- two ``TERRACE_MERGE_TYPES`` units of the same type share a wall when their
  outlines come within ``TERRACE_WALL_SNAP_M`` of each other along at least
  ``TERRACE_WALL_MIN_M`` (a corner touch does not count);
- an outline already longer than two row houses is a row of its own
  (#564) and is not merged;
- a unit with more than two such neighbours keeps the two walls that line
  up best (a branch is cut off and becomes its own row), and a closed ring
  is opened at its sharpest corner;
- along a chain, a new row starts where the direction across the party
  walls turns more than ``TERRACE_ROW_BEND_DEG`` from where the row began (a
  row bent at an angle, an L);
- a row runs across its party walls. Its length is the units' extent along
  that direction, its depth the units' median depth, and it holds as many
  row houses as fit in that length (``terrace_merged_row_units``). A unit
  left on its own, or a run too short for one row house, stays as it was.

The raw ``osm_data["buildings"]`` collection is not changed: this works on
the extractor's own list of outlines.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

logger = logging.getLogger(__name__)

# Metres per degree, as feature_extractor uses them.
_M_PER_DEG_LAT = 110540.0
_M_PER_DEG_LON_EQ = 111320.0

# The key the merged row's properties carry for extract_building_features.
ROW_KEY = "_terrace_row"


def _fold(bearing: float) -> float:
    """A direction (no sense) as a compass bearing in [0, 180)."""
    return float(bearing) % 180.0


def _angle_between(a: float, b: float) -> float:
    """The angle between two directions (no sense), 0..90 degrees."""
    d = abs(_fold(a) - _fold(b))
    return min(d, 180.0 - d)


def _mean_direction(bearings: list[float]) -> float:
    """The mean of directions with no sense, on doubled angles."""
    sx = sum(math.sin(math.radians(2.0 * b)) for b in bearings)
    cy = sum(math.cos(math.radians(2.0 * b)) for b in bearings)
    return _fold(math.degrees(math.atan2(sx, cy)) / 2.0)


def _to_metres(poly, lon0: float, lat0: float):
    """``poly`` (lon/lat) in metres east and north of (lon0, lat0)."""
    import shapely

    m_lon = _M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))

    def move(xy):
        out = xy.copy()
        out[:, 0] = (xy[:, 0] - lon0) * m_lon
        out[:, 1] = (xy[:, 1] - lat0) * _M_PER_DEG_LAT
        return out

    return shapely.transform(poly, move)


def _shared_wall(a, b, snap: float) -> Optional[tuple[float, float]]:
    """``(length, bearing)`` of the wall two outlines (in metres) share, or
    None when they do not come within ``snap`` of each other. The length is
    how far they run within ``snap`` of each other, less the snap at each
    end; the bearing is that wall's direction."""
    from shapely import oriented_envelope

    strip = a.buffer(snap, join_style="mitre").intersection(
        b.buffer(snap, join_style="mitre"))
    if strip.is_empty or strip.area <= 0:
        return None
    env = oriented_envelope(strip)
    if env.geom_type != "Polygon":
        return None
    (x0, y0), (x1, y1), (x2, y2) = list(env.exterior.coords)[:3]
    s1, s2 = math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x1, y2 - y1)
    if s1 >= s2:
        length, bearing = s1, math.degrees(math.atan2(x1 - x0, y1 - y0))
    else:
        length, bearing = s2, math.degrees(math.atan2(x2 - x1, y2 - y1))
    return max(0.0, length - 2.0 * snap), _fold(bearing)


def _chains(n: int, edges: dict[tuple[int, int], float], key) -> tuple[list[list[int]], dict]:
    """Order the wall graph into chains: lists of units, each next to the
    one before. A unit keeps at most two walls (the two whose directions
    across agree best); a ring is opened at its first unit's wall. Returns
    the chains (every unit in exactly one) and the counts of walls cut."""
    adj: dict[int, dict[int, float]] = {i: {} for i in range(n)}
    for (a, b), d in edges.items():
        adj[a][b] = d
        adj[b][a] = d
    cut = {"branches": 0, "rings": 0}
    for i in sorted(range(n), key=key):
        if len(adj[i]) <= 2:
            continue
        nbrs = sorted(adj[i], key=key)
        best = None
        for x in range(len(nbrs)):
            for y in range(x + 1, len(nbrs)):
                turn = _angle_between(adj[i][nbrs[x]], adj[i][nbrs[y]])
                if best is None or turn < best[0]:
                    best = (turn, nbrs[x], nbrs[y])
        for j in nbrs:
            if j not in best[1:]:
                del adj[i][j]
                del adj[j][i]
                cut["branches"] += 1

    seen = [False] * n
    chains: list[list[int]] = []
    # Ends first, so every open chain is walked from one end.
    for start in sorted(range(n), key=lambda i: (len(adj[i]) != 1, key(i))):
        if seen[start]:
            continue
        if len(adj[start]) == 2:
            # Every unit of this component has two walls: a ring. Open it
            # at its sharpest corner, so no straight run is cut in two: at
            # the unit whose two walls turn most, the wall to its first
            # neighbour. The walk then starts from that unit.
            ring, prev, cur = [start], None, start
            while True:
                nxt = [j for j in sorted(adj[cur], key=key) if j != prev]
                if not nxt or nxt[0] == start:
                    break
                prev, cur = cur, nxt[0]
                ring.append(cur)

            def turn(i):
                a, b = (adj[i][j] for j in adj[i])
                return _angle_between(a, b)

            start = min(ring, key=lambda i: (-turn(i), key(i)))
            j = sorted(adj[start], key=key)[0]
            del adj[start][j]
            del adj[j][start]
            cut["rings"] += 1
        chain = [start]
        seen[start] = True
        prev, cur = None, start
        while True:
            nxt = [j for j in adj[cur] if j != prev and not seen[j]]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen[cur] = True
            chain.append(cur)
        chains.append(chain)
    return chains, cut


def _row_outline(units_ll: list, bearing: float) -> Optional[dict]:
    """The row a straight run of units (lon/lat Polygons) makes along
    compass ``bearing``: its centre, length along the row, depth across it
    and corner ring, in a frame about the run's own centre (so its metres
    are the extractor's metres)."""
    lon0 = sum(p.centroid.x for p in units_ll) / len(units_ll)
    lat0 = sum(p.centroid.y for p in units_ll) / len(units_ll)
    t = math.radians(bearing)
    ux, uy = math.sin(t), math.cos(t)          # along the row (east, north)
    vx, vy = uy, -ux                           # across it
    along: list[float] = []
    mids: list[float] = []
    depths: list[float] = []
    for p in units_ll:
        coords = list(_to_metres(p, lon0, lat0).exterior.coords)
        along.extend(x * ux + y * uy for x, y in coords)
        across = [x * vx + y * vy for x, y in coords]
        mids.append((min(across) + max(across)) / 2.0)
        depths.append(max(across) - min(across))
    a0, a1 = min(along), max(along)
    length = a1 - a0
    depths.sort()
    k = len(depths)
    depth = depths[k // 2] if k % 2 else (depths[k // 2 - 1] + depths[k // 2]) / 2.0
    if length <= 0 or depth <= 0:
        return None
    ac, vc = (a0 + a1) / 2.0, sum(mids) / len(mids)
    m_lon = _M_PER_DEG_LON_EQ * math.cos(math.radians(lat0))
    ring = []
    for sa, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        a = ac + sa * length / 2.0
        v = vc + sv * depth / 2.0
        ring.append([lon0 + (a * ux + v * vx) / m_lon,
                     lat0 + (a * uy + v * vy) / _M_PER_DEG_LAT])
    return {"along": length, "depth": depth, "ring": ring}


def merge_terrace_units(outlines: list) -> tuple[list, Optional[dict]]:
    """Merge the terrace units in ``outlines`` (``(properties, Polygon
    geometry)`` pairs, as ``feature_extractor._building_outlines`` yields
    them) that share a wall into rows.

    Returns the new list of outlines and the counts, or the list unchanged
    and None when no row was made. A row takes the place of its first unit
    in the list, with that unit's properties (the smallest id among the
    units, so a map is the same every run) and ``properties[ROW_KEY]``:
    ``along``, ``depth`` and ``bearing`` of the row, ``units`` (row houses)
    and ``merged`` (units). Its geometry is the row's rectangle.
    """
    from shapely import STRtree
    from shapely.geometry import shape

    from config.buildings import (
        TERRACE_MERGE_TYPES,
        TERRACE_ROW_BEND_DEG,
        TERRACE_WALL_MIN_M,
        TERRACE_WALL_SNAP_M,
        terrace_merged_row_units,
        terrace_row_units,
    )
    from shapely import oriented_envelope

    outlines = list(outlines)
    cand: list[int] = []
    polys_ll = []
    for i, (props, geom) in enumerate(outlines):
        if (props or {}).get("building_type") not in TERRACE_MERGE_TYPES:
            continue
        try:
            poly = shape(geom)
        except Exception:
            continue
        if poly.geom_type != "Polygon" or poly.is_empty or not poly.is_valid:
            continue
        cand.append(i)
        polys_ll.append(poly)
    if len(cand) < 2:
        return outlines, None

    lon0 = sum(p.centroid.x for p in polys_ll) / len(polys_ll)
    lat0 = sum(p.centroid.y for p in polys_ll) / len(polys_ll)
    polys_m = [_to_metres(p, lon0, lat0) for p in polys_ll]

    # An outline that is a whole row already (#564: longer than two row
    # houses) is laid as that row; merging it with a neighbour would turn
    # the row across its own length.
    whole = 0
    keep = []
    for k, poly in enumerate(polys_m):
        env = oriented_envelope(poly)
        sides = []
        if env.geom_type == "Polygon":
            c = list(env.exterior.coords)
            sides = [math.dist(c[0], c[1]), math.dist(c[1], c[2])]
        btype = outlines[cand[k]][0].get("building_type")
        if sides and terrace_row_units(btype, max(sides)):
            whole += 1
        else:
            keep.append(k)
    cand = [cand[k] for k in keep]
    polys_ll = [polys_ll[k] for k in keep]
    polys_m = [polys_m[k] for k in keep]
    if len(cand) < 2:
        return outlines, None

    def key(k: int) -> tuple:
        return (str(outlines[cand[k]][0].get("osm_id") or ""), k)

    # Walls: (a, b) -> the direction across the wall (the row's direction).
    edges: dict[tuple[int, int], float] = {}
    tree = STRtree(polys_m)
    for a, poly in enumerate(polys_m):
        btype = outlines[cand[a]][0].get("building_type")
        for b in tree.query(poly, predicate="dwithin", distance=TERRACE_WALL_SNAP_M):
            b = int(b)
            if b <= a or outlines[cand[b]][0].get("building_type") != btype:
                continue
            wall = _shared_wall(poly, polys_m[b], TERRACE_WALL_SNAP_M)
            if wall is None or wall[0] < TERRACE_WALL_MIN_M:
                continue
            edges[(a, b)] = _fold(wall[1] + 90.0)
    if not edges:
        return outlines, None

    def across(a: int, b: int) -> float:
        return edges[(a, b)] if (a, b) in edges else edges[(b, a)]

    chains, cut = _chains(len(cand), edges, key)

    # Split each chain where it bends; every run of two or more is a row.
    runs: list[tuple[list[int], list[float]]] = []
    bends = 0
    for chain in chains:
        run, dirs, ref = [chain[0]], [], None
        for prev, cur in zip(chain, chain[1:]):
            d = across(prev, cur)
            if ref is not None and _angle_between(d, ref) > TERRACE_ROW_BEND_DEG:
                runs.append((run, dirs))
                bends += 1
                run, dirs, ref = [cur], [], None
                continue
            if ref is None:
                ref = d
            run.append(cur)
            dirs.append(d)
        runs.append((run, dirs))

    stats = {
        "units": len(cand),
        "whole_rows_left": whole,
        "rows": 0,
        "units_merged": 0,
        "row_houses": 0,
        "rows_of_one_house": 0,
        "units_too_short": 0,
        "bends": bends,
        "branches_cut": cut["branches"],
        "rings_opened": cut["rings"],
    }
    replace: dict[int, tuple] = {}
    drop: set[int] = set()
    for run, dirs in runs:
        if len(run) < 2:
            continue
        bearing = _mean_direction(dirs)
        row = _row_outline([polys_ll[k] for k in run], bearing)
        n = terrace_merged_row_units(row["along"]) if row else 0
        if n < 1:
            stats["units_too_short"] += len(run)
            continue
        first = min(run, key=key)
        props = dict(outlines[cand[first]][0])
        heights = [outlines[cand[k]][0].get("height") for k in run]
        heights = [float(h) for h in heights if isinstance(h, (int, float)) and h]
        if heights:
            props["height"] = max(heights)
        props[ROW_KEY] = {
            "along": round(row["along"], 3),
            "depth": round(row["depth"], 3),
            "bearing": round(bearing, 2),
            "units": n,
            "merged": len(run),
        }
        geom = {"type": "Polygon", "coordinates": [row["ring"]]}
        slot = min(cand[k] for k in run)
        replace[slot] = (props, geom)
        drop.update(cand[k] for k in run if cand[k] != slot)
        stats["rows"] += 1
        stats["units_merged"] += len(run)
        stats["row_houses"] += n
        stats["rows_of_one_house"] += n == 1
    if not stats["rows"]:
        return outlines, None

    merged = [replace.get(i, item) for i, item in enumerate(outlines) if i not in drop]
    logger.info(
        f"Terrace rows (#574): {stats['units_merged']} of {stats['units']} terrace "
        f"units share a wall and became {stats['rows']} rows of "
        f"{stats['row_houses']} row houses ({stats['rows_of_one_house']} rows of "
        f"one house, {stats['bends']} bends, {stats['units_too_short']} units in "
        "runs too short for a row house kept as they were)"
    )
    return merged, stats
