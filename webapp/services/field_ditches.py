"""
Ditches between neighbouring crop fields (#488).

Two crop fields that meet are kept apart by a ditch (the owner's rule,
2026-12-14; vanilla has none, see ``config.field_ditches``). This module
finds where, in local terrain metres:

* the fields: Jordbruksverket's crop parcels on a Swedish map (#394), else
  its arable field blocks, else the land use's farmland;
* the ditch line: the stretch of one field's outline that lies within
  ``FIELD_DITCH_GAP_M`` of another field, merged into lines, each at least
  ``FIELD_DITCH_MIN_LENGTH_M`` long;
* roads and railway beds: a stretch inside a road's zone that runs along the
  road is dropped (the road's own ditch is there); one that crosses it is
  kept, so the road's bed fills it, and where the ditch goes on beyond the
  road a crossing record asks for a chain of pipes under it
  (``culverts.place_stream_culverts``, the #336 records).

The cut itself is ``road_bed.build_road_bed``'s (``field_ditches``), after the
road ditches and before any bed, so every bed fills what it crosses and the
two ditches meet by the lower of the two.

Never raises from :func:`plan_field_ditches`'s callers' point of view: the
heightmap step wraps it and flags ``field_ditches_unavailable``.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

from config.field_ditches import (
    FIELD_DITCH_ALONG_ROAD_DEG,
    FIELD_DITCH_BLOCK_LAND,
    FIELD_DITCH_GAP_M,
    FIELD_DITCH_LAND_USE,
    FIELD_DITCH_MIN_LENGTH_M,
    FIELD_DITCH_PARCEL_CLASSES,
    FIELD_DITCH_PARCEL_GROUPS,
)
from config.jordbruksverket import field_type
from config.roads import (
    ROAD_BED_MARGIN_M,
    ROAD_BED_SHOULDER_M,
    ROAD_CULVERT_MIN_DITCH_M,
    ROAD_DITCH_BOTTOM_M,
    ROAD_DITCH_INNER_M,
    ROAD_DITCH_OUTER_M,
    ROAD_DITCH_PROP,
)

logger = logging.getLogger(__name__)

# Keep crossings this far inside the terrain edge, as the stream crossings do.
_EDGE_M = 25.0
# The type a field ditch's crossing record carries (``water_type``).
CROSSING_TYPE = "field_ditch"


def _parcel_is_field(props: dict) -> bool:
    t = props.get("type") or ""
    if t in (field_type("parcel", c) for c in FIELD_DITCH_PARCEL_CLASSES):
        return True
    return t == field_type("parcel", "grass") and props.get("crop_group") in FIELD_DITCH_PARCEL_GROUPS


def field_polygons(fields: Optional[dict], land_use: Optional[dict]) -> tuple[list[dict], str]:
    """The crop fields' features (WGS84) and where they came from:
    ``parcel``, ``block``, ``land_use`` or ``""`` for none.

    Parcels where Jordbruksverket has any, since they are the fields as
    farmed; else its arable blocks; else the mapped farmland. One source,
    never a mix: a block's outline runs along its parcels' outlines and would
    draw each boundary twice.
    """
    feats = [f for f in (fields or {}).get("features") or [] if _polygonal(f)]
    parcels = [f for f in feats if _parcel_is_field(f.get("properties") or {})]
    if parcels:
        return parcels, "parcel"
    blocks = [
        f for f in feats
        if (f.get("properties") or {}).get("type") == field_type("block", "crop")
        and (f.get("properties") or {}).get("land_type") in FIELD_DITCH_BLOCK_LAND
    ]
    if blocks:
        return blocks, "block"
    farmland = [
        f for f in (land_use or {}).get("features") or []
        if _polygonal(f) and (f.get("properties") or {}).get("type") in FIELD_DITCH_LAND_USE
    ]
    return farmland, ("land_use" if farmland else "")


def _polygonal(feature: dict) -> bool:
    return ((feature or {}).get("geometry") or {}).get("type") in ("Polygon", "MultiPolygon")


def _local_polygon(transformer, geometry: dict):
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.validation import make_valid

    from services.stream_crossings import _local

    kind = geometry.get("type")
    rings = [geometry.get("coordinates") or []] if kind == "Polygon" else list(
        geometry.get("coordinates") or []
    )
    polys = []
    for poly in rings:
        if not poly:
            continue
        shell = _local(transformer, poly[0])
        if len(shell) < 3:
            continue
        holes = [h for h in (_local(transformer, r) for r in poly[1:]) if len(h) >= 3]
        polys.append(Polygon(shell, holes))
    if not polys:
        return None
    geom = make_valid(polys[0] if len(polys) == 1 else MultiPolygon(polys))
    return geom if not geom.is_empty and geom.area > 0 else None


def boundary_lines(polygons: list, gap_m: float = FIELD_DITCH_GAP_M,
                   min_length_m: float = FIELD_DITCH_MIN_LENGTH_M) -> list:
    """The shared boundaries of ``polygons`` (shapely, local metres): for
    each pair no further apart than ``gap_m``, the stretch of the first's
    outline within ``gap_m`` of the second and running along the second's
    outline there (not a side edge that only ends near it), merged into
    lines of at least ``min_length_m``."""
    from shapely import line_merge, unary_union
    from shapely.strtree import STRtree

    polys = [p for p in polygons if p is not None and not p.is_empty]
    if len(polys) < 2:
        return []
    tree = STRtree(polys)
    pieces = []
    for i, a in enumerate(polys):
        segments = None
        for j in tree.query(a.buffer(gap_m)):
            j = int(j)
            if j <= i:
                continue
            b = polys[j]
            if a.distance(b) > gap_m:
                continue
            if segments is None:
                segments = _segments(a.boundary)
            near = b.buffer(gap_m, join_style="mitre")
            outline = b.boundary
            for seg in segments:
                if not seg.intersects(near):
                    continue
                for piece in _lines_of(seg.intersection(near)):
                    if piece.length > 0.0 and _runs_along(piece, outline):
                        pieces.append(piece)
    if not pieces:
        return []
    merged = line_merge(unary_union(pieces))
    return [line for line in _lines_of(merged) if line.length >= min_length_m]


def _segments(boundary) -> list:
    """The straight two-point pieces of an outline."""
    from shapely.geometry import LineString

    out = []
    for line in _lines_of(boundary):
        coords = list(line.coords)
        out.extend(LineString([a, b]) for a, b in zip(coords, coords[1:]) if a != b)
    return out


def _runs_along(piece, outline) -> bool:
    """Whether the straight ``piece`` lies along ``outline`` (a shared
    edge), not across it (a side edge that only ends near it): from its
    middle the outline is either touched or straight across, never ahead."""
    mid = piece.interpolate(0.5, normalized=True)
    near = outline.interpolate(outline.project(mid))
    vx, vz = near.x - mid.x, near.y - mid.y
    gap = math.hypot(vx, vz)
    if gap < 0.25:
        return True
    (x0, z0), (x1, z1) = piece.coords[0], piece.coords[-1]
    pdir = _unit(x1 - x0, z1 - z0)
    cos = abs(pdir[0] * vx + pdir[1] * vz) / gap
    return cos < 0.5


def _lines_of(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    if geom.geom_type in ("MultiLineString", "GeometryCollection"):
        return [g for part in geom.geoms for g in _lines_of(part)]
    return []


def _unit(dx: float, dz: float) -> tuple[float, float]:
    n = math.hypot(dx, dz)
    return (dx / n, dz / n) if n > 0 else (1.0, 0.0)


def _direction(line, at: float) -> tuple[float, float]:
    a = line.interpolate(max(0.0, at - 2.0))
    b = line.interpolate(min(line.length, at + 2.0))
    return _unit(b.x - a.x, b.y - a.y)


def _roads(road_features: Optional[dict], rail_features: Optional[dict], transformer) -> list:
    """``(props, half_m, zone_half_m, LineString)`` per road or railway piece
    on the ground: ``half_m`` the level bed's half width, ``zone_half_m`` that
    and the road's ditch (or its shoulder without one)."""
    from shapely.geometry import LineString

    from services.road_bed import _built_width_m, _is_structure, _rail_width_m
    from services.stream_crossings import _line_parts, _local

    ditch = ROAD_DITCH_INNER_M + ROAD_DITCH_BOTTOM_M + ROAD_DITCH_OUTER_M
    out = []
    for collection in (road_features, rail_features):
        for feature in (collection or {}).get("features") or []:
            props = feature.get("properties") or {}
            if _is_structure(props):
                continue
            built = _rail_width_m(feature) or _built_width_m(feature)
            if not built:
                continue
            half = float(built) / 2.0 + ROAD_BED_MARGIN_M
            zone = half + (ditch if props.get(ROAD_DITCH_PROP) else ROAD_BED_SHOULDER_M)
            for part in _line_parts(feature.get("geometry")):
                pts = _local(transformer, part)
                if len(pts) >= 2:
                    out.append((props, half, zone, LineString(pts)))
    return out


def _along_a_road(part, roads, tree) -> bool:
    """Whether the stretch ``part`` (inside some road's zone) runs along the
    nearest road there rather than across it."""
    mid = part.interpolate(0.5, normalized=True)
    best = None
    for index in tree.query(mid.buffer(1.0)) if False else tree.query_nearest(mid):
        best = roads[int(index)]
        break
    if best is None:
        return False
    road = best[3]
    rdir = _direction(road, road.project(mid))
    pdir = _unit(part.coords[-1][0] - part.coords[0][0], part.coords[-1][1] - part.coords[0][1])
    cos = abs(rdir[0] * pdir[0] + rdir[1] * pdir[1])
    return math.degrees(math.acos(min(1.0, cos))) < FIELD_DITCH_ALONG_ROAD_DEG


def plan_field_ditches(
    fields: Optional[dict],
    land_use: Optional[dict],
    road_features: Optional[dict],
    rail_features: Optional[dict],
    transformer,
) -> Optional[dict]:
    """The field ditches of a map, in local terrain metres.

    Returns ``None`` without two fields to divide, else a dict with
    ``lines`` (shapely LineStrings), ``crossings`` (one record per road or
    railway a ditch passes under, as ``stream_crossings.find_stream_crossings``
    gives them, ``water_type`` ``"field_ditch"``) and ``stats``.
    """
    from shapely import line_merge, unary_union
    from shapely.strtree import STRtree

    size = getattr(transformer, "terrain_size_m", None)
    if not size:
        return None
    feats, source = field_polygons(fields, land_use)
    if len(feats) < 2:
        return None
    polygons = [_local_polygon(transformer, f.get("geometry") or {}) for f in feats]
    lines = boundary_lines(polygons)
    stats = {
        "source": source, "fields": sum(p is not None for p in polygons),
        "shared_km": round(sum(line.length for line in lines) / 1000.0, 3),
        "dropped_along_roads_m": 0.0, "crossings": 0, "lines": 0, "km": 0.0,
    }
    if not lines:
        return {"lines": [], "crossings": [], "stats": stats}

    roads = _roads(road_features, rail_features, transformer)
    crossings: list[dict] = []
    if roads:
        tree = STRtree([r[3] for r in roads])
        # #739: each line is cut by the road zones it meets, not by the union
        # of every zone on the map: that union is one huge geometry, and
        # cutting each of thousands of lines by it was hours on a 32 km map.
        # The zones a line does not meet change nothing of the cut.
        zone_polys = [r[3].buffer(r[2], cap_style="flat") for r in roads]
        zone_tree = STRtree(zone_polys)
        kept = []
        for line in lines:
            near = zone_tree.query(line, predicate="intersects")
            if len(near) == 0:
                kept.extend(_lines_of(line))
                continue
            zones = unary_union([zone_polys[i] for i in near])
            outside = _lines_of(line.difference(zones))
            inside = _lines_of(line.intersection(zones))
            for part in inside:
                if _along_a_road(part, roads, tree):
                    stats["dropped_along_roads_m"] += part.length
                    continue
                kept.append(part)
            kept.extend(outside)
        lines = [
            line for line in _lines_of(line_merge(unary_union(kept)))
            if line.length >= FIELD_DITCH_MIN_LENGTH_M
        ] if kept else []
        crossings = _crossings(lines, roads, tree, size)
    stats["dropped_along_roads_m"] = round(stats["dropped_along_roads_m"], 1)
    stats["crossings"] = len(crossings)
    stats["lines"] = len(lines)
    stats["km"] = round(sum(line.length for line in lines) / 1000.0, 3)
    return {"lines": lines, "crossings": crossings, "stats": stats}


def _crossings(lines, roads, tree, size) -> list[dict]:
    """Where a ditch line passes under a road and runs on beyond it at both
    sides of the road's zone, one record (``find_stream_crossings``'s)."""
    width_m, depth_m = size
    out: list[dict] = []
    for line in lines:
        for index in tree.query(line):
            props, half, zone, road = roads[int(index)]
            hit = line.intersection(road)
            for point in getattr(hit, "geoms", [hit]):
                if point.is_empty or point.geom_type != "Point":
                    continue
                x, z = point.x, point.y
                if not (_EDGE_M <= x <= width_m - _EDGE_M and _EDGE_M <= z <= depth_m - _EDGE_M):
                    continue
                along = line.project(point)
                # The ditch goes on past the road's zone at both sides.
                if along < zone or line.length - along < zone:
                    continue
                wdir = _direction(line, along)
                rdir = _direction(road, road.project(point))
                cos = abs(rdir[0] * wdir[0] + rdir[1] * wdir[1])
                angle = math.degrees(math.acos(min(1.0, cos)))
                if angle < FIELD_DITCH_ALONG_ROAD_DEG:
                    continue
                if any(math.hypot(c["x"] - x, c["z"] - z) < 4.0 for c in out):
                    continue
                out.append({
                    "x": float(x), "z": float(z),
                    "road_dir": rdir, "water_dir": wdir, "angle_deg": float(angle),
                    "water_type": CROSSING_TYPE, "covered": False, "covered_m": (0.0, 0.0),
                    "road_half_m": float(half),
                    # Open mouths lie in a ditch this far below the road
                    # (culverts.place_stream_culverts).
                    "mouth_below_road_m": ROAD_CULVERT_MIN_DITCH_M,
                    "highway": props.get("highway") or props.get("highway_type") or (
                        "railway" if props.get("rail_bed_width") is not None else ""),
                })
    return out
