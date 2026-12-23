"""A path drawn along a stream gives way to it (#831).

A stream's channel is cut some 3 m to each side of its line. A footway or path
the map draws 1-3 m from that line lies in the channel, under water for as long
as the two run side by side. For a road the stream is moved
(``streams_beside_roads``); a natural brook has many paths beside it and keeps
its line, so here the path is moved: up on the bank, just far enough that its
bed lies on dry cells, and back to its own line at both ends.

This runs once, on the classified road network, after the streams have been
moved off the roads. The road bed, the masks and the splines all read the
moved line.

Left where they are: a path within ``PATH_BESIDE_STREAM_CROSSING_M`` of a place
where water crosses a way (its own ford, the pipes and bridges of others), a
path on a bridge or in a tunnel, wherever it meets another way, and a stretch
with no room: a house, a road, a railway, a fence or other water in the way, or
further to go than ``PATH_BESIDE_STREAM_MAX_M``. The last is counted.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import shapely

from config.rivers import (
    PATH_BESIDE_STREAM_CLEAR_M,
    PATH_BESIDE_STREAM_CROSSING_M,
    PATH_BESIDE_STREAM_KEEP_OFF_M,
    PATH_BESIDE_STREAM_MAX_M,
)
from services.streams_beside_roads import (
    _LEAST_M,
    _STEP_M,
    _chains,
    _crossed_at,
    _line_strings,
    _moves,
    _nearer,
    _polygons,
    _room,
    _tree,
    _write_chain,
    _written,
)

logger = logging.getLogger(__name__)

_FLOWING = ("stream", "river", "canal", "ditch", "drain")
# A path this near another way is on it: a junction, or a crossing.
_ON_WAY_M = 0.6


def move_paths_off_streams(
    roads: Optional[dict], water: Optional[dict], transformer, *,
    railways: Optional[dict] = None, buildings: Optional[dict] = None,
    barriers: Optional[dict] = None,
) -> tuple[Optional[dict], Optional[dict]]:
    """``(roads, stats)``: the classified network (WGS84) with every path that
    runs along a stream moved onto its bank (see the module doc). ``roads``
    itself is not changed; ``stats`` is None where nothing moved and nothing
    was left without room."""
    from services.heightmap_generator import is_intermittent
    from services.road_bed import _built_width_m, _is_structure
    from services.stream_crossings import FORD_HIGHWAYS, is_covered

    features = (roads or {}).get("features") or []
    size = getattr(transformer, "terrain_size_m", None)
    waters = (water or {}).get("features") or []
    if not features or not size or not waters:
        return roads, None

    streams, flowing = [], []
    for i, _, pts in _line_strings(waters, transformer):
        props = waters[i].get("properties") or {}
        if props.get("water_type") not in _FLOWING or is_covered(props):
            if props.get("water_type") in _FLOWING:
                flowing.append((shapely.LineString(pts), False))
            continue
        line = shapely.LineString(pts)
        flowing.append((line, True))
        if props["water_type"] == "stream" and not is_intermittent(props):
            streams.append(line)
    if not streams:
        return roads, None

    paths, ways = [], []
    for i, j, pts in _line_strings(features, transformer):
        props = features[i].get("properties") or {}
        width = _built_width_m(features[i])
        ways.append((shapely.LineString(pts), width or 0.0, props.get("highway") in FORD_HIGHWAYS))
        if width is not None and props.get("highway") in FORD_HIGHWAYS and not _is_structure(props):
            paths.append((i, j, pts, width, len(ways) - 1))
    if not paths:
        return roads, None
    way_lines = [line for line, *_ in ways]
    way_tree = shapely.STRtree(way_lines)
    stream_tree = shapely.STRtree(streams)

    rails = [
        shapely.LineString(pts)
        for _, _, pts in _line_strings((railways or {}).get("features"), transformer)
    ]
    crossed = way_lines + rails
    crossed_tree = shapely.STRtree(crossed)
    crossings = [
        line.interpolate(at) for line, _ in flowing
        for at in _crossed_at(line, crossed_tree, crossed)
    ]
    crossing_tree = shapely.STRtree(crossings) if crossings else None

    # What a path keeps off besides the stream, from its own edge.
    keep = PATH_BESIDE_STREAM_KEEP_OFF_M
    solid = _polygons(
        (buildings or {}).get("features") or (buildings or {}).get("buildings"), transformer)
    solid += _polygons(waters, transformer, lambda p: p.get("water_type") not in ("wetland", *_FLOWING))
    solid += [shapely.LineString(pts) for _, _, pts in _line_strings(
        (barriers or {}).get("features"), transformer)]
    solid += [shapely.LineString(p.exterior.coords) for p in _polygons(
        (barriers or {}).get("features"), transformer) if p.geom_type == "Polygon"]
    fixed = [(g, keep) for g in solid]
    # A rail bed is some 5 m wide.
    fixed += [(g, keep + 3.0) for g in rails]
    fixed += [(line, PATH_BESIDE_STREAM_CLEAR_M) for line, _ in flowing]
    fixed_tree = shapely.STRtree([g for g, _ in fixed])

    new: dict[tuple[int, int], np.ndarray] = {}
    stats = {"paths_moved": 0, "moved_m": 0, "max_move_m": 0.0, "no_room_m": 0}
    local = [p[:3] for p in paths]
    for chain in _chains(local):
        pieces = [local[k][2][::-1] if back else local[k][2] for k, back in chain]
        joined = np.vstack([pieces[0]] + [p[1:] for p in pieces[1:]])
        along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(joined, axis=0).T))))
        half = max(paths[k][3] for k, _ in chain) / 2.0
        need = half + PATH_BESIDE_STREAM_CLEAR_M
        line = shapely.LineString(joined)
        beside = stream_tree.query(line, predicate="dwithin", distance=need)
        if along[-1] < 4 * _STEP_M or not len(beside):
            continue
        s = np.linspace(0.0, along[-1], int(along[-1] / _STEP_M) + 1)
        pts = np.column_stack([np.interp(s, along, joined[:, i]) for i in (0, 1)])
        at_pts = shapely.points(pts)
        brook = _tree([streams[w] for w in beside], [need] * len(beside))
        need_move = _room(pts, *brook) < -_LEAST_M

        pinned = np.zeros(len(pts), dtype=bool)
        pinned[[0, -1]] = True
        own = {paths[k][4] for k, _ in chain}
        who, what = way_tree.query(at_pts, predicate="dwithin", distance=_ON_WAY_M)
        pinned[who[~np.isin(what, list(own))]] = True
        if crossing_tree is not None:
            pinned[crossing_tree.query(
                at_pts, predicate="dwithin", distance=PATH_BESIDE_STREAM_CROSSING_M)[0]] = True
        pinned |= (pts < 0).any(axis=1) | (pts[:, 0] > size[0]) | (pts[:, 1] > size[1])
        if not (need_move & ~pinned).any():
            continue

        near = line.buffer(PATH_BESIDE_STREAM_MAX_M + need + 10.0)
        around = [(fixed[g][0], half + fixed[g][1]) for g in fixed_tree.query(near)]
        around += [
            (way_lines[w], half + ways[w][1] / 2.0 + keep)
            for w in way_tree.query(near)
            # A path that joins this one shares its ground there already.
            if w not in own and not (ways[w][2] and way_lines[w].distance(line) < _ON_WAY_M)
        ]
        others = _tree([g for g, _ in around], [d for _, d in around])

        def worse(points, at):
            """Too near a thing, or on the other side of it: a fence is thin."""
            out = _nearer(points, pts[at], *others)
            if others[0] is not None:
                moved = np.hypot(*(points - pts[at]).T) > 1e-6
                ways_there = shapely.linestrings(np.stack([pts[at], points], axis=1)[moved])
                hit = others[0].query(ways_there, predicate="intersects")[0]
                out[np.flatnonzero(moved)[hit]] = True
            return out

        def fits(points, at):
            return (_room(points, *brook) >= -1e-6) & ~worse(points, at)

        move, no_room = _moves(
            pts, fits, worse, need_move, pinned, PATH_BESIDE_STREAM_MAX_M, whole_only=True)
        stats["no_room_m"] += int(round(no_room * _STEP_M))
        far = np.hypot(move[:, 0], move[:, 1])
        if far.max() < _LEAST_M:
            continue
        stats["paths_moved"] += 1
        stats["moved_m"] += int((far > _LEAST_M).sum() * _STEP_M)
        stats["max_move_m"] = round(max(stats["max_move_m"], float(far.max())), 2)
        _write_chain(chain, pieces, local, joined, along, s, move, new)

    if not new:
        return roads, (stats if stats["no_room_m"] else None)
    return _written(roads, new, transformer), stats


def paths_beside_streams_step(roads, water, transformer, job=None, **around):
    """``move_paths_off_streams`` for the pipeline: a failure leaves every
    path where the map has it."""
    try:
        moved, stats = move_paths_off_streams(roads, water, transformer, **around)
    except Exception:  # noqa: BLE001 - the paths stay where the map has them
        logger.warning("Paths beside streams could not be moved", exc_info=True)
        return roads, None
    if stats:
        logger.info(
            f"Paths beside streams: {stats['paths_moved']} moved onto the bank along "
            f"{stats['moved_m']} m (at most {stats['max_move_m']:.1f} m), "
            f"{stats['no_room_m']} m with no room"
        )
        if job and stats["paths_moved"]:
            job.add_log(f"Moved {stats['paths_moved']} path(s) onto the bank of the stream beside them")
        if job and stats["no_room_m"]:
            job.add_log(f"{stats['no_room_m']} m of path beside a stream had no room on the bank "
                        f"and kept its line")
    return moved, stats
