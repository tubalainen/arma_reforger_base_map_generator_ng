"""Invented low-voltage feeders to villages (#369, owner decision D5 = A).

Off by default (``features.power_feeders``). OpenStreetMap maps the
distribution network far better than the low-voltage lines off it, so a
village often has no line at all. With the option on:

* a village is a cluster of at least ``FEEDERS.min_buildings`` buildings,
  each within ``link_m`` of another; one that a planned wire passes within
  ``served_m`` of is served already;
* the feeder starts at the distribution pole or transformer kiosk nearest to
  the village *by road*, within ``max_road_m``, and runs beside the roads to
  the road point nearest the village's middle, ``road_offset_m`` beyond the
  road's edge. A village whose road reaches a feeder planned before it
  branches off that feeder instead of running a second line beside it;
* it is handed to the planner as a low-voltage way (``power=minor_line``,
  ``voltage=400``, no mapped supports), so its poles are filled at the
  vanilla span, kept off roads and buildings, and its first pole steps down
  from the distribution line like a mapped one's (11.45).

Nothing at high voltage is invented, and no wire goes to a house.
"""

from __future__ import annotations

import heapq
import math
from typing import Optional

from config.power_lines import FEEDERS, KIOSK, FeederRules


def _clusters(points: list, rules: FeederRules) -> list[list[int]]:
    """Single-linkage clusters of at least ``min_buildings`` points."""
    if len(points) < rules.min_buildings:
        return []
    import numpy as np
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(points, dtype=float))
    parent = list(range(len(points)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in tree.query_pairs(rules.link_m):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    groups: dict = {}
    for i in range(len(points)):
        groups.setdefault(find(i), []).append(i)
    out = [g for g in groups.values() if len(g) >= rules.min_buildings]
    out.sort(key=lambda g: (-len(g), min(g)))
    return out


class _Roads:
    """The road network as a graph of points at most ``densify_m`` apart;
    ways join where they share a point (OSM shares the junction node)."""

    def __init__(self, roads: list, rules: FeederRules):
        self.pts: list = []
        self.half: list = []
        self.adj: list = []
        index: dict = {}

        def node(p, half):
            k = (round(p[0] * 2), round(p[1] * 2))
            i = index.get(k)
            if i is None:
                i = index[k] = len(self.pts)
                self.pts.append((float(p[0]), float(p[1])))
                self.half.append(half)
                self.adj.append([])
            else:
                self.half[i] = max(self.half[i], half)
            return i

        for pts, half in roads:
            prev = None
            for a, b in zip(pts, pts[1:]):
                d = math.dist(a, b)
                n = max(1, math.ceil(d / rules.densify_m))
                for k in range(n + 1):
                    if prev is not None and k == 0:
                        continue
                    t = k / n
                    cur = node((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t), half)
                    if prev is not None and prev != cur:
                        w = math.dist(self.pts[prev], self.pts[cur])
                        self.adj[prev].append((cur, w))
                        self.adj[cur].append((prev, w))
                    prev = cur
        self._tree = None

    def nearest(self, x: float, z: float) -> Optional[tuple[int, float]]:
        if not self.pts:
            return None
        if self._tree is None:
            import numpy as np
            from scipy.spatial import cKDTree

            self._tree = cKDTree(np.asarray(self.pts, dtype=float))
        d, i = self._tree.query((x, z))
        return int(i), float(d)

    def search(self, start: int, limit: float, stop):
        """Dijkstra from ``start`` up to ``limit`` metres: the path from the
        nearest node where ``stop(node)`` holds back to ``start`` (that node
        first), and its length; ``None`` when there is none."""
        dist = {start: 0.0}
        prev = {}
        heap = [(0.0, start)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, math.inf):
                continue
            if stop(u):
                path = [u]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return path, d
            for v, w in self.adj[u]:
                nd = d + w
                if nd <= limit and nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        return None


def _beside(path_pts: list, half: float, side: float, rules: FeederRules) -> list:
    """The road path moved ``half + road_offset_m`` to one side
    (``side`` > 0: left of the direction of travel)."""
    from shapely.geometry import LineString

    line = LineString(path_pts).simplify(1.0)
    if line.length < 1.0:
        return list(path_pts)
    off = line.offset_curve(math.copysign(half + rules.road_offset_m, side), join_style="mitre", mitre_limit=2.0)
    if off.is_empty or off.geom_type != "LineString" or off.length < 0.5 * line.length:
        return list(line.coords)
    return [(float(x), float(z)) for x, z in off.simplify(1.0).coords]


def plan_feeders(plan: dict, roads: list, buildings: list,
                 rules: FeederRules = FEEDERS) -> tuple[list, dict]:
    """``(ways, stats)``: the feeders as planner ways ``(props, coords,
    supports)`` in terrain metres. ``plan`` is a ``plan_power`` result
    without feeders; ``roads`` are ``(coords, highway_type, half_width_m)``
    in terrain metres; ``buildings`` are (x, z) points."""
    from shapely.geometry import LineString, MultiPoint, Point
    from shapely.strtree import STRtree

    stats = {"option": "on", "villages": 0, "served": 0, "fed": 0, "branched": 0,
             "too_far": 0, "no_road": 0, "km": 0.0}
    clusters = _clusters(buildings, rules)
    stats["villages"] = len(clusters)
    if not clusters:
        return [], stats

    wires = []
    for w in plan.get("wires") or []:
        ox, _, oz = w["coords"]
        (a, b) = w["cables"][0]
        wires.append(LineString([(ox + a[0], oz + a[2]), (ox + b[0], oz + b[2])]))
    wire_tree = STRtree(wires) if wires else None

    sources = [(p["coords"][0], p["coords"][2]) for p in plan.get("poles") or []
               if p["family"] == "distribution" and (not p.get("station") or p["prefab"] is KIOSK)]

    net = _Roads([(pts, half) for pts, hw, half in roads if hw not in rules.skip_highways], rules)
    src_tree = None
    if sources:
        import numpy as np
        from scipy.spatial import cKDTree

        src_tree = cKDTree(np.asarray(sources, dtype=float))

    def near_source(u):
        if src_tree is None:
            return None
        d, i = src_tree.query(net.pts[u])
        return int(i) if d <= rules.reach_m else None

    feeders: list = []          # [coords] in terrain metres
    fed_nodes: dict = {}        # road node -> feeder index
    for members in clusters:
        pts = [buildings[i] for i in members]
        village = MultiPoint(pts)
        if (wire_tree is not None and len(wire_tree.query(village, predicate="dwithin", distance=rules.served_m)))                 or any(LineString(f).distance(village) <= rules.served_m for f in feeders):
            # A mapped line, or a feeder planned for a bigger village, passes.
            stats["served"] += 1
            continue
        c = village.centroid
        start = net.nearest(c.x, c.y)
        if start is None or village.distance(Point(net.pts[start[0]])) > rules.link_m:
            stats["no_road"] += 1
            continue
        found = net.search(start[0], rules.max_road_m,
                           lambda u: u in fed_nodes or near_source(u) is not None)
        if found is None:
            stats["too_far"] += 1
            continue
        path, _ = found             # from the feed point to the village
        road = [net.pts[u] for u in path]
        half = max(net.half[u] for u in path)
        first = path[0]
        if first in fed_nodes:
            # Branch off the feeder already planned along this road.
            host = LineString(feeders[fed_nodes[first]])
            joint = host.interpolate(host.project(Point(net.pts[first])))
            begin = (joint.x, joint.y)
            k = fed_nodes[first]
            s = host.project(joint)
            hc = feeders[k]
            cut = [hc[0]]
            acc = 0.0
            for a, b in zip(hc, hc[1:]):
                seg = math.dist(a, b)
                if acc + seg >= s:
                    break
                cut.append(b)
                acc += seg
            head = cut + [begin]
            tail = [begin] + hc[len(cut):]
            if len(head) >= 2 and len(tail) >= 2 and LineString(head).length > 1.0 and LineString(tail).length > 1.0:
                feeders[k] = head
                feeders.append(tail)
                for u, j in list(fed_nodes.items()):
                    if j == k and LineString(tail).distance(Point(net.pts[u])) < LineString(head).distance(Point(net.pts[u])):
                        fed_nodes[u] = len(feeders) - 1
            stats["branched"] += 1
        else:
            begin = sources[near_source(first)]
        # The side the feed point lies on, so the line need not cross the road.
        side = 1.0
        if len(road) >= 2:
            ax, az = road[0]
            bx, bz = road[1]
            cross = (bx - ax) * (begin[1] - az) - (bz - az) * (begin[0] - ax)
            side = 1.0 if cross >= 0 else -1.0
        body = _beside(road, half, side, rules) if len(road) >= 2 else []
        coords = [begin] + [p for p in body if math.dist(p, begin) > 1.0]
        if len(coords) < 2:
            stats["too_far"] += 1
            continue
        idx = len(feeders)
        feeders.append(coords)
        for u in path:
            fed_nodes.setdefault(u, idx)
        stats["fed"] += 1

    ways = []
    props = {"power": "minor_line", "voltage": rules.voltage, "feeder": True}
    for coords in feeders:
        ways.append((dict(props), [tuple(p) for p in coords], [False] * len(coords)))
        stats["km"] += LineString(coords).length / 1000.0
    stats["km"] = round(stats["km"], 2)
    return ways, stats
