"""
Where roads cross small streams, and what is built there (#336).

A road crossing a ditch, a drain or a stream does not dip into the stream's
carve: the road bed is laid on across it, and a pipe carries the water under
the embankment (``culverts.place_stream_culverts``). This module decides,
once, which crossings those are, in local terrain metres; the road bed opens
the water there (``crossing_open_mask``) and the pipes are laid at the same
list, so a crossing that got an embankment always gets its pipe.

A crossing qualifies when:

* the water is a ditch, a drain or a stream (``CROSSING_WATER_TYPES``).
  Rivers and canals are wider than any pipe: a bridge or a ford, as on
  Everon and Arland (the survey on #336), which is separate work;
* the road is one that gets a bed: classified, not on a bridge or in a
  tunnel, not a ford;
* it is on the terrain, and not inside a lake, a river area wider than
  ``PIPEABLE_AREA_WIDTH_M`` (``wide_parts``), a wetland or the sea
  (``blocked``), where there is no channel to pipe;
* the two cross at ``CROSSING_MIN_ANGLE_DEG`` or more. A road running along
  a stream is not crossing it.

The owner's answer on #336: a small crossing gets a pipe and a continuous
road whether OSM tags it ``tunnel=culvert`` or not.

A stretch of stream OSM puts under ground (any ``tunnel`` other than "no")
is not carved and not drawn as water at all (``is_covered``). Where such a
stretch crosses a road, the crossing is kept (the pipe is still the way the
water passes), and ``covered`` says so.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# The water a pipe can carry. A river or a canal is a bridge or a ford.
CROSSING_WATER_TYPES = ("ditch", "drain", "stream")
# Below this angle a road runs along the water rather than across it.
CROSSING_MIN_ANGLE_DEG = 20.0
# #628 (owner, 2026-12-18: pipes only under real roads): a path, a footway,
# a bridleway or steps over small water is a ford. No embankment and no
# pipe: the water runs through and the way dips through the stream.
# Cycleways, tracks and everything above them keep the pipe.
FORD_HIGHWAYS = ("path", "footway", "bridleway", "steps")
# Two crossings of one road and one stream closer than this are one (a way
# split at the crossing, or a road drawn twice).
_MERGE_M = 4.0
# A river area (#315) narrower than this is a stream drawn as an area too
# (``water=stream`` polygons along a brook): a pipe still takes it.
PIPEABLE_AREA_WIDTH_M = 8.0
# Keep crossings this far inside the terrain edge, so the pipes under them
# (culverts.place_stream_culverts, at most 10 x 4 m) stay on it.
_EDGE_M = 25.0


def is_covered(props: dict) -> bool:
    """A waterway OSM tags as running under ground (``tunnel=culvert`` under a
    road, a stream piped under a town)."""
    value = (props or {}).get("tunnel")
    return value not in (None, "", "no", False)


def _line_parts(geometry: dict) -> list:
    coords = (geometry or {}).get("coordinates") or []
    kind = (geometry or {}).get("type")
    if kind == "LineString":
        return [coords]
    if kind == "MultiLineString":
        return list(coords)
    return []


def _local(transformer, coords) -> list[tuple[float, float]]:
    points = [{"x": float(c[0]), "y": float(c[1])} for c in coords if len(c) >= 2]
    if not points:
        return []
    return [(p["x"], p["z"]) for p in transformer.transform_points(points)]


def _unit(dx: float, dz: float) -> tuple[float, float]:
    n = math.hypot(dx, dz)
    return (dx / n, dz / n) if n > 0 else (1.0, 0.0)


def _direction_at(line, distance: float) -> tuple[float, float]:
    a = line.interpolate(max(0.0, distance - 2.0))
    b = line.interpolate(min(line.length, distance + 2.0))
    return _unit(b.x - a.x, b.y - a.y)


# How much of the stream's line a crossing record keeps either side of it:
# more than a chain reaches (culverts.STREAM_CULVERT_MAX_REACH_M, twice that
# at a slant).
_WATER_LINE_M = 50.0


# #667: a stream's line runs on over a joint into the line that leaves it
# within this angle of straight on (the straightest, where several do).
_JOINT_MAX_TURN_DEG = 45.0
# Two lines' ends this near each other are one joint.
_JOINT_M = 0.05


def _joint_key(point) -> tuple[int, int]:
    return (int(round(point[0] / _JOINT_M)), int(round(point[1] / _JOINT_M)))


def _stream_line_at(index: int, along: float, lines: list, joints: dict):
    """``(coords, at)``: the stream's line within ``_WATER_LINE_M`` of the
    point ``along`` metres along ``lines[index]``, and that point's distance
    along it.

    #667: the source draws one stream as several lines, cut where another
    joins it. A crossing near such a joint had only its own line's part of
    the stream, and its chain of pipes ran straight on from the joint while
    the stream, as the next line, turned (two metres beside the water at a
    mouth 6 m past a joint on SE_59N_15E). So the line runs on over a joint,
    into the line leaving it nearest to straight on."""
    from shapely.geometry import LineString
    from shapely.ops import substring

    water = lines[index]
    start = max(0.0, along - _WATER_LINE_M)
    coords = [
        (float(x), float(z))
        for x, z in substring(water, start, min(water.length, along + _WATER_LINE_M)).coords
    ]
    at = along - start
    limit = math.cos(math.radians(_JOINT_MAX_TURN_DEG))
    for back in (True, False):
        missing = _WATER_LINE_M - (along if back else water.length - along)
        used = {index}
        while missing > 0.5 and len(coords) >= 2:
            tip, before = (coords[0], coords[1]) if back else (coords[-1], coords[-2])
            run = math.hypot(tip[0] - before[0], tip[1] - before[1])
            if run < 1e-9:
                break
            heading = ((tip[0] - before[0]) / run, (tip[1] - before[1]) / run)
            best = None
            for other, at_start in joints.get(_joint_key(tip), ()):
                if other in used:
                    continue
                pts = list(lines[other].coords)
                if not at_start:
                    pts = pts[::-1]
                step = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
                if step < 1e-9:
                    continue
                cos = (
                    (pts[1][0] - pts[0][0]) * heading[0] + (pts[1][1] - pts[0][1]) * heading[1]
                ) / step
                if cos >= limit and (best is None or cos > best[0]):
                    best = (cos, other, pts)
            if best is None:
                break
            _, other, pts = best
            used.add(other)
            more = LineString(pts)
            taken = min(more.length, missing)
            added = [(float(x), float(z)) for x, z in substring(more, 0.0, taken).coords][1:]
            if back:
                coords = added[::-1] + coords
                at += taken
            else:
                coords = coords + added
            missing -= taken
            if taken < more.length:
                break
    return coords, at


def find_stream_crossings(
    road_features: Optional[dict],
    water_features: Optional[dict],
    transformer,
    blocked: Optional[np.ndarray] = None,
    cell_size_m: float = 2.0,
) -> list[dict]:
    """The crossings of classified roads (WGS84) and small flowing water
    (WGS84), in local terrain metres.

    Each record: ``x``, ``z`` (the crossing), ``road_dir`` and ``water_dir``
    (unit vectors in x/z), ``angle_deg``, ``water_type``, ``covered`` (the
    stretch is tagged as under ground) and ``covered_m`` (how far it runs on
    either side), ``road_half_m`` (half the road as built, with the bed's
    margin), ``highway``, and ``water_line`` (the stream's own line within
    ``_WATER_LINE_M`` of the crossing, local x/z, run on over the joints
    with the lines it is drawn as, ``_stream_line_at``) with ``water_at_m``
    (the crossing along it): the chain of pipes follows it (#627).
    """
    from shapely.geometry import LineString
    from shapely.strtree import STRtree

    from config.roads import ROAD_BED_MARGIN_M
    from services.road_bed import _built_width_m, _is_structure, _rail_width_m

    size = getattr(transformer, "terrain_size_m", None)
    if not size or not road_features or not water_features:
        return []
    width_m, depth_m = size

    waters = []
    for feature in water_features.get("features", []) or []:
        props = feature.get("properties", {}) or {}
        if props.get("water_type") not in CROSSING_WATER_TYPES:
            continue
        for part in _line_parts(feature.get("geometry")):
            pts = _local(transformer, part)
            if len(pts) >= 2:
                waters.append((props, LineString(pts)))
    if not waters:
        return []

    roads = []
    for feature in road_features.get("features", []) or []:
        props = feature.get("properties", {}) or {}
        if _is_structure(props) or props.get("ford") not in (None, "", "no", False):
            continue
        if (props.get("highway") or props.get("highway_type")) in FORD_HIGHWAYS:
            continue
        # A railway's bed (#355, ``railways.bed_features``) runs on over a
        # small stream as a road's does, with the pipes under it.
        built = _rail_width_m(feature) or _built_width_m(feature)
        if not built:
            continue
        for part in _line_parts(feature.get("geometry")):
            pts = _local(transformer, part)
            if len(pts) >= 2:
                roads.append((props, built, LineString(pts)))
    if not roads:
        return []

    tree = STRtree([line for _, _, line in roads])
    rows, cols = (blocked.shape if blocked is not None else (0, 0))
    water_lines = [line for _, line in waters]
    joints: dict[tuple[int, int], list] = {}
    for number, line in enumerate(water_lines):
        ends = list(line.coords)
        joints.setdefault(_joint_key(ends[0]), []).append((number, True))
        joints.setdefault(_joint_key(ends[-1]), []).append((number, False))
    out: list[dict] = []
    for number, (wprops, water) in enumerate(waters):
        for index in tree.query(water):
            rprops, built, road = roads[int(index)]
            hit = road.intersection(water)
            for point in getattr(hit, "geoms", [hit]):
                if point.is_empty or point.geom_type != "Point":
                    continue
                x, z = point.x, point.y
                if not (_EDGE_M <= x <= width_m - _EDGE_M and _EDGE_M <= z <= depth_m - _EDGE_M):
                    continue
                if blocked is not None:
                    col = int(round(x / width_m * (cols - 1)))
                    row = int(round((rows - 1) - z / depth_m * (rows - 1)))
                    if blocked[row, col]:
                        continue
                rdir = _direction_at(road, road.project(point))
                along = water.project(point)
                wdir = _direction_at(water, along)
                cos = abs(rdir[0] * wdir[0] + rdir[1] * wdir[1])
                angle = math.degrees(math.acos(min(1.0, cos)))
                if angle < CROSSING_MIN_ANGLE_DEG:
                    continue
                near = [
                    i for i, c in enumerate(out)
                    if math.hypot(c["x"] - x, c["z"] - z) < _MERGE_M
                ]
                half = float(built) / 2.0 + ROAD_BED_MARGIN_M
                water_line, water_at = _stream_line_at(number, along, water_lines, joints)
                if near:
                    # One crossing: a road and the footway beside it, or a
                    # way split at the stream. The widest road's, whose
                    # embankment and pipes reach under the other.
                    if out[near[0]]["road_half_m"] >= half:
                        continue
                    del out[near[0]]
                out.append({
                    "x": float(x),
                    "z": float(z),
                    "road_dir": rdir,
                    "water_dir": wdir,
                    "angle_deg": float(angle),
                    "water_type": wprops.get("water_type", ""),
                    "covered": is_covered(wprops),
                    # How far the stretch under ground runs on from the
                    # crossing, against and along ``water_dir``: where the
                    # open stream starts again (0 for an open stream).
                    "covered_m": (
                        (float(along), float(water.length - along))
                        if is_covered(wprops) else (0.0, 0.0)
                    ),
                    "road_half_m": half,
                    "water_line": water_line,
                    "water_at_m": float(water_at),
                    "highway": rprops.get("highway") or rprops.get("highway_type") or (
                        "railway" if _rail_width_m({"properties": rprops}) else ""),
                })
    return out


def wide_parts(area_mask: Optional[np.ndarray], cell_size_m: float) -> Optional[np.ndarray]:
    """The parts of ``area_mask`` (river areas) wider than
    ``PIPEABLE_AREA_WIDTH_M``: the ones a crossing is not piped through."""
    from scipy import ndimage

    if area_mask is None or not area_mask.any():
        return None
    radius = max(1, int(round(PIPEABLE_AREA_WIDTH_M / 2.0 / cell_size_m)))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    disk = (xx * xx + yy * yy) <= radius * radius
    return ndimage.binary_opening(np.asarray(area_mask, dtype=bool), structure=disk)


def crossing_open_mask(
    crossings: list[dict],
    shape: tuple[int, int],
    transformer,
    water_mask: Optional[np.ndarray],
    blocked: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Cells of ``water_mask`` the road bed may be laid over: the stream
    under each crossing's embankment, its feather and the shoulder (1).
    Never ``blocked`` water (a lake, a river area, the sea).

    #627 (D4): under a narrow way (``STREAM_CULVERT_NARROW_HIGHWAYS``) only
    the strip of its own bed, over the water and the land beside it alike
    (2): ``road_bed`` lays that strip whole and no shoulder over the channel
    either side, so the channel stays open right up to the fill."""
    from config.roads import (
        ROAD_BED_SHOULDER_M,
        ROAD_BED_WATER_FEATHER_M,
        STREAM_CULVERT_NARROW_HIGHWAYS,
    )

    if not crossings or water_mask is None:
        return None
    rows, cols = shape
    width_m, depth_m = transformer.terrain_size_m
    cell_x = width_m / (cols - 1)
    cell_z = depth_m / (rows - 1)
    out = np.zeros(shape, dtype=bool)
    strip = np.zeros(shape, dtype=bool)
    for c in crossings:
        # Wide enough for the bed, its shoulder and the water's feather, and
        # the fade beyond it (road_bed: two more cells).
        radius = c["road_half_m"] + ROAD_BED_SHOULDER_M + ROAD_BED_WATER_FEATHER_M + 2 * max(cell_x, cell_z)
        c0 = max(0, int((c["x"] - radius) / cell_x))
        c1 = min(cols, int((c["x"] + radius) / cell_x) + 2)
        r0 = max(0, int((rows - 1) - (c["z"] + radius) / cell_z))
        r1 = min(rows, int((rows - 1) - (c["z"] - radius) / cell_z) + 2)
        if c0 >= c1 or r0 >= r1:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
        dx = cc * cell_x - c["x"]
        dz = ((rows - 1) - rr) * cell_z - c["z"]
        round_ = (dx * dx + dz * dz) <= radius * radius
        if c.get("highway") in STREAM_CULVERT_NARROW_HIGHWAYS and c.get("road_dir") is not None:
            rx, rz = c["road_dir"]
            across = np.abs(dx * rz - dz * rx)
            along = np.abs(dx * rx + dz * rz)
            strip[r0:r1, c0:c1] |= (across <= c["road_half_m"]) & (along <= radius)
        else:
            out[r0:r1, c0:c1] |= round_
    out &= np.asarray(water_mask, dtype=bool)
    if blocked is not None:
        out &= ~np.asarray(blocked, dtype=bool)
        strip &= ~np.asarray(blocked, dtype=bool)
    if not (out.any() or strip.any()):
        return None
    mask = out.astype(np.uint8)
    mask[strip] = 2
    return mask
