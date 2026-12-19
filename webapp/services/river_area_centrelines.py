"""A centre line for a river drawn only as an area (#602).

The river water (#569) runs along lines: a river area gets water only from
the line through it, and the heightmap carves the area along that line's
profile (``_carve_flowing_areas``). Lantmäteriet Hydrografi maps a wide
river as a ``WatercoursePolygon`` (``vattendragsyta``) and, at least in some
places, has no ``WatercourseLine`` through it (Svartån at Garphyttan: two
polygons, no line; the API has no centre-line collection). Such a river was
dry, and its area was carved flat to one level.

``add_area_centrelines`` draws the missing line: for each river area (water
type in ``FLOWING_AREA_TYPES``, the overlapping Hydrografi and Marktäcke
copies merged) that no wet line runs through, the longest path through the
area's medial axis (Voronoi edges of its densified outline), carried out to
the outline at both ends. Which way it flows does not matter: the heightmap
picks the downhill direction for every line. An area a line already runs
through is left alone, so an OSM river (whose ``waterway=river`` line lies
in its ``water=river`` area) gets nothing new.
"""

from __future__ import annotations

import heapq
import logging
import math
from typing import Optional

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box, mapping, shape
from shapely.ops import unary_union

from config.rivers import WET_WATER_TYPES

logger = logging.getLogger(__name__)

# Same tuple as services.heightmap_generator.FLOWING_AREA_TYPES (imported from
# there at call time would pull numpy/PIL into the fetch step; a test pins it).
FLOWING_AREA_TYPES = ("river", "canal", "stream", "rapids")

# An area that a wet line already runs through for at least this share of the
# centre line's length has its line.
COVERED_SHARE = 0.5
# Areas are cut to the map plus this margin before the medial axis is drawn
# (a Hydrografi polygon can run tens of km past the map).
CLIP_MARGIN_M = 100.0
# No line for a sliver: an area narrower than this, or shorter than
# MIN_LENGTH_M, is left as it is.
MIN_WIDTH_M = 2.0
MIN_LENGTH_M = 20.0
# Outline sample spacing, at least; widened on a long outline so the Voronoi
# diagram stays below MAX_OUTLINE_POINTS.
OUTLINE_STEP_M = 4.0
MAX_OUTLINE_POINTS = 20000
# The line is simplified to this tolerance (metres).
SIMPLIFY_M = 1.0
# A line end is carried this far at most to reach the outline.
END_REACH_M = 300.0
# A wet line within this distance of the area counts as running through it
# (a line drawn a little off the area's outline).
LINE_TOLERANCE_M = 5.0
# The half width at a line end is read over this far from it.
END_PROBE_M = 60.0
# #626: a wet line that ends on or inside a river area, at most this far from
# the line through the area, is carried on to that line.
JOIN_REACH_M = 60.0
# An end this close to the area's line is joined already.
JOIN_SNAP_M = 1.0
# A line with at least this much of its length inside an area is a line
# through it (the area's own line), not one that only ends there.
JOIN_MAIN_INSIDE_M = 80.0


def _local_projection(bbox: tuple[float, float, float, float]):
    """(to_metres, to_degrees) for an equirectangular plane at the map's
    centre: metres east / north of it. Plenty for a few km."""
    west, south, east, north = bbox
    lon0 = (west + east) / 2.0
    lat0 = (south + north) / 2.0
    kx = 111_320.0 * math.cos(math.radians(lat0))
    ky = 110_540.0

    def to_m(geom):
        return shapely.transform(geom, lambda c: (c - (lon0, lat0)) * (kx, ky))

    def to_deg(geom):
        return shapely.transform(geom, lambda c: c / (kx, ky) + (lon0, lat0))

    return to_m, to_deg


def _densified_outline(poly: Polygon) -> MultiPoint:
    rings = [poly.exterior, *poly.interiors]
    perimeter = sum(r.length for r in rings)
    step = max(OUTLINE_STEP_M, perimeter / MAX_OUTLINE_POINTS)
    pts = []
    for ring in rings:
        dense = shapely.segmentize(LineString(ring.coords), step)
        pts.extend(dense.coords[:-1])
    return MultiPoint(pts)


def _medial_graph(poly: Polygon) -> dict:
    """{node: {neighbour: length}} of the Voronoi edges inside ``poly``."""
    edges = shapely.voronoi_polygons(_densified_outline(poly), only_edges=True)
    segs = shapely.get_parts(edges)
    shapely.prepare(poly)
    segs = segs[shapely.contains(poly, segs)]
    graph: dict = {}
    for seg in segs:
        coords = list(seg.coords)
        for a, b in zip(coords, coords[1:]):
            a = (round(a[0], 3), round(a[1], 3))
            b = (round(b[0], 3), round(b[1], 3))
            if a == b:
                continue
            d = math.dist(a, b)
            graph.setdefault(a, {})[b] = d
            graph.setdefault(b, {})[a] = d
    return graph


def _farthest(graph: dict, start) -> tuple:
    """(farthest node, its distance, predecessor map) from ``start``."""
    dist = {start: 0.0}
    prev: dict = {}
    heap = [(0.0, start)]
    while heap:
        d, node = heapq.heappop(heap)
        if d > dist.get(node, math.inf):
            continue
        for nxt, w in graph[node].items():
            nd = d + w
            if nd < dist.get(nxt, math.inf):
                dist[nxt] = nd
                prev[nxt] = node
                heapq.heappush(heap, (nd, nxt))
    far = max(dist, key=dist.get)
    return far, dist[far], prev, dist


def _longest_path(graph: dict) -> list:
    """The longest of the shortest paths in the biggest piece of ``graph``
    (two sweeps: exact on a tree, close on a medial axis with islands)."""
    if not graph:
        return []
    seen: set = set()
    best: list = []
    best_len = -1.0
    for node in graph:
        if node in seen:
            continue
        a, _, _, reach = _farthest(graph, node)
        seen.update(reach)
        b, length, prev, _ = _farthest(graph, a)
        if length > best_len:
            path = [b]
            while path[-1] != a:
                path.append(prev[path[-1]])
            best, best_len = path, length
    return best


def _carry_to_outline(coords: list, poly: Polygon) -> list:
    """``coords`` with each end carried on along its last stretch to the
    outline (a medial axis stops half a width short of it)."""
    if len(coords) < 2:
        return coords
    out = list(coords)
    for end in (0, -1):
        tip = Point(out[end])
        # The direction over the last few metres, not the last tiny edge.
        back = LineString(out if end == -1 else out[::-1])
        ref = back.interpolate(max(0.0, back.length - 10.0))
        dx, dy = tip.x - ref.x, tip.y - ref.y
        norm = math.hypot(dx, dy)
        if norm == 0:
            continue
        ray = LineString([
            (tip.x, tip.y),
            (tip.x + dx / norm * END_REACH_M, tip.y + dy / norm * END_REACH_M),
        ])
        hit = ray.intersection(poly.exterior)
        if hit.is_empty:
            continue
        points = [hit] if hit.geom_type == "Point" else [
            g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"
        ]
        if not points:
            continue
        nearest = min(points, key=tip.distance)
        if end == 0:
            out.insert(0, (nearest.x, nearest.y))
        else:
            out.append((nearest.x, nearest.y))
    return out


def _trim_corner_spurs(line: LineString, poly: Polygon) -> LineString:
    """``line`` without the spur a medial axis grows into a corner of the
    outline at each end: cut back by one and a half times the area's half
    width there (the largest distance to the shore within END_PROBE_M of
    the end), at most a quarter of the line each."""
    from shapely.ops import substring

    shore = poly.boundary
    length = line.length
    cuts = []
    for from_end in (False, True):
        probe = [
            line.interpolate(length - d if from_end else d)
            for d in np.linspace(0.0, min(END_PROBE_M, length), 13)
        ]
        half = max(shore.distance(p) for p in probe)
        cuts.append(min(1.5 * half, length / 4.0))
    trimmed = substring(line, cuts[0], length - cuts[1])
    return trimmed if trimmed.geom_type == "LineString" and trimmed.length > 0 else line


def area_centreline(poly: Polygon) -> Optional[LineString]:
    """The centre line of one river area (metric coordinates), or None."""
    path = _longest_path(_medial_graph(poly))
    if len(path) < 2:
        return None
    line = _trim_corner_spurs(LineString(path), poly)
    line = LineString(_carry_to_outline(list(line.coords), poly)).simplify(SIMPLIFY_M)
    return line if line.length >= MIN_LENGTH_M else None


def _is_wet_line(feature: dict) -> bool:
    props = feature.get("properties") or {}
    return (
        (feature.get("geometry") or {}).get("type") in ("LineString", "MultiLineString")
        and props.get("water_type") in WET_WATER_TYPES
    )


def _merged_areas(area_feats: list, bbox, to_m) -> list:
    """The river areas as metric polygons, cut to the map plus
    ``CLIP_MARGIN_M``. Hydrografi and Marktäcke both map the same river:
    the copies (and pieces that touch) are merged, so one river is one
    polygon."""
    west, south, east, north = bbox
    clip = to_m(box(west, south, east, north)).buffer(CLIP_MARGIN_M, join_style="mitre")
    shapes = []
    for f in area_feats:
        try:
            g = to_m(shape(f["geometry"]))
        except Exception:  # noqa: BLE001 - a broken ring is skipped, not fatal
            continue
        if not g.is_valid:
            g = g.buffer(0)
        g = g.intersection(clip)
        if not g.is_empty:
            shapes.append(g)
    if not shapes:
        return []
    merged = unary_union(shapes).buffer(0.5).buffer(-0.5)
    return [g for g in getattr(merged, "geoms", [merged]) if g.geom_type == "Polygon"]


def add_area_centrelines(water: Optional[dict], bbox: tuple[float, float, float, float]) -> dict:
    """Append a centre line (#602) to ``water`` (a FeatureCollection, changed
    in place) for every river area no wet line runs through. ``bbox`` is the
    map's (west, south, east, north) in degrees. Returns the stats:
    ``areas`` (merged river areas on the map), ``with_line`` (one ran
    through already) and ``added`` (lines drawn here) with their ``km``."""
    stats = {"areas": 0, "with_line": 0, "added": 0, "km": 0.0}
    features = (water or {}).get("features") or []
    area_feats = [
        f for f in features
        if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")
        and (f.get("properties") or {}).get("water_type") in FLOWING_AREA_TYPES
    ]
    if not area_feats:
        return stats

    to_m, to_deg = _local_projection(bbox)
    polys = _merged_areas(area_feats, bbox, to_m)
    if not polys:
        return stats

    lines = []
    for f in features:
        if not _is_wet_line(f):
            continue
        try:
            lines.append(to_m(shape(f["geometry"])))
        except Exception:  # noqa: BLE001
            continue
    wet = unary_union(lines) if lines else None

    drawn = []  # (metric line, source props)
    for poly in polys:
        if poly.area < MIN_LENGTH_M * MIN_WIDTH_M:
            continue
        stats["areas"] += 1
        centre = area_centreline(poly)
        if centre is None:
            continue
        if wet is not None:
            through = wet.intersection(poly.buffer(LINE_TOLERANCE_M)).length
            if through >= COVERED_SHARE * centre.length:
                stats["with_line"] += 1
                continue
        drawn.append((centre, _source_props(area_feats, poly, to_m)))

    added = []
    for centre, source in drawn:
        added.append({
            "type": "Feature",
            "geometry": mapping(to_deg(centre)),
            "properties": {
                # Negative: never an id Overpass or Lantmäteriet hands out.
                "osm_id": -(602_000 + len(added) + 1),
                "water_type": source["water_type"],
                "name": source["name"],
                "natural": "",
                "waterway": source["water_type"],
                "intermittent": "no",
                "centreline_of_area": True,
            },
        })
        stats["added"] += 1
        stats["km"] += centre.length / 1000.0

    if added:
        water["features"] = features + added
        logger.info(
            f"River areas: {stats['added']} centre line(s) drawn through "
            f"area(s) with no line ({stats['km']:.2f} km, #602)"
        )
    stats["km"] = round(stats["km"], 3)
    return stats


def _source_props(area_feats: list, poly: Polygon, to_m) -> dict:
    """The water type (a line's: rapids is a river) and name of the area
    feature that covers most of ``poly``."""
    best, best_area = None, 0.0
    for f in area_feats:
        try:
            g = to_m(shape(f["geometry"]))
            overlap = g.intersection(poly).area if g.is_valid else g.buffer(0).intersection(poly).area
        except Exception:  # noqa: BLE001
            continue
        if overlap > best_area:
            best, best_area = f, overlap
    props = (best or {}).get("properties") or {}
    water_type = props.get("water_type")
    if water_type not in WET_WATER_TYPES:
        water_type = "river"
    name = props.get("name") or ""
    if not name:
        # The Marktäcke copy has no name where the Hydrografi one may.
        for f in area_feats:
            p = f.get("properties") or {}
            if p.get("name"):
                try:
                    if to_m(shape(f["geometry"])).intersects(poly):
                        name = p["name"]
                        break
                except Exception:  # noqa: BLE001
                    continue
    return {"water_type": water_type, "name": name}


def join_tributaries_to_area_lines(
    water: Optional[dict], bbox: tuple[float, float, float, float],
) -> dict:
    """#626: carry every wet line that ends on or inside a river area on to
    the line through that area (``water`` is changed in place).

    Lantmäteriet Hydrografi ends a tributary at the river polygon's outline,
    tens of metres from the line through the polygon (and the #602 centre
    line is drawn with no regard to tributaries), where OpenStreetMap ends
    it on the river's line at a shared node. Nothing joined the two waters
    then: the tributary's stopped at the outline and the river's did not
    reach into the mouth. Here the tributary gets one more point, on the
    area's line, and that line a node there: the topology OSM has, which
    the carve (level tie) and the water plan (``joins_river``) work from.

    An end is joined when it lies in the area (within ``LINE_TOLERANCE_M``),
    more than ``JOIN_SNAP_M`` and at most ``JOIN_REACH_M`` from the nearest
    line through it, and the straight way there stays inside the area.
    A line with both its ends in river areas is left as it is: on
    SE_59N_15E the only one is the 18 m spillway round a dam, from the pond
    above it to the river below, and carried on it would cut a channel
    through the dam's upstream face.
    Returns ``joined`` (ends carried on), ``m`` (metres added), ``blocked``
    (ends whose straight way leaves the area) and ``between_areas``."""
    stats = {"joined": 0, "m": 0.0, "blocked": 0, "between_areas": 0}
    features = (water or {}).get("features") or []
    area_feats = [
        f for f in features
        if (f.get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")
        and (f.get("properties") or {}).get("water_type") in FLOWING_AREA_TYPES
    ]
    if not area_feats:
        return stats
    to_m, to_deg = _local_projection(bbox)
    polys = _merged_areas(area_feats, bbox, to_m)
    if not polys:
        return stats

    wet = []  # [feature, metric line]
    for f in features:
        if not _is_wet_line(f) or f["geometry"]["type"] != "LineString":
            continue
        try:
            line = to_m(shape(f["geometry"]))
        except Exception:  # noqa: BLE001
            continue
        if line.length > 0:
            wet.append([f, line])
    if len(wet) < 2:
        return stats

    in_any = [p.buffer(LINE_TOLERANCE_M) for p in polys]
    between = set()
    for k, (_, line) in enumerate(wet):
        first, last = Point(line.coords[0]), Point(line.coords[-1])
        if any(a.contains(first) for a in in_any) and any(a.contains(last) for a in in_any):
            between.add(k)

    for poly, near in zip(polys, in_any):
        inside_m = [line.intersection(near).length for _, line in wet]
        mains = [
            k for k, (f, line) in enumerate(wet)
            if inside_m[k] >= JOIN_MAIN_INSIDE_M
            or (f["properties"].get("centreline_of_area") and inside_m[k] > 0)
        ]
        if not mains:
            continue
        for k, (feat, line) in enumerate(wet):
            if k in mains or inside_m[k] > JOIN_REACH_M:
                continue
            for at_end in (False, True):
                line = wet[k][1]
                end = Point(line.coords[-1 if at_end else 0])
                if not near.contains(end):
                    continue
                m = min(mains, key=lambda j: wet[j][1].distance(end))
                main = wet[m][1]
                dist = main.distance(end)
                if dist <= JOIN_SNAP_M or dist > JOIN_REACH_M:
                    continue
                if k in between:
                    stats["between_areas"] += 1
                    continue
                along = main.project(end)
                # An existing vertex of the area's line close by is the node.
                vertex = min(main.coords, key=lambda c: abs(main.project(Point(c)) - along))
                if abs(main.project(Point(vertex)) - along) <= JOIN_SNAP_M:
                    node = Point(vertex)
                    new_node = False
                else:
                    node = main.interpolate(along)
                    new_node = True
                if not near.contains(LineString([end, node])):
                    stats["blocked"] += 1
                    continue
                node_deg = list(to_deg(node).coords[0])
                if new_node:
                    coords = list(main.coords)
                    at = next(
                        i for i in range(1, len(coords))
                        if main.project(Point(coords[i])) >= along
                    )
                    main_deg = [list(c) for c in wet[m][0]["geometry"]["coordinates"]]
                    main_deg.insert(at, node_deg)
                    wet[m][0]["geometry"]["coordinates"] = main_deg
                    wet[m][1] = LineString(coords[:at] + [node.coords[0]] + coords[at:])
                own = [list(c) for c in feat["geometry"]["coordinates"]]
                if at_end:
                    feat["geometry"]["coordinates"] = own + [node_deg]
                    wet[k][1] = LineString(list(line.coords) + [node.coords[0]])
                else:
                    feat["geometry"]["coordinates"] = [node_deg] + own
                    wet[k][1] = LineString([node.coords[0]] + list(line.coords))
                feat["properties"]["joined_to_area_line"] = True
                stats["joined"] += 1
                stats["m"] += dist

    if stats["joined"]:
        logger.info(
            f"River areas: {stats['joined']} tributary end(s) carried on to the "
            f"line through the area ({stats['m']:.0f} m, #626)"
        )
    stats["m"] = round(stats["m"], 1)
    return stats
