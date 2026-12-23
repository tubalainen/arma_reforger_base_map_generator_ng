"""A stream drawn along a road gives way to it (#826).

A stream's channel is cut some 3 m to each side of its line and its bank
reaches further. Where the map draws the line 2-3 m from a road's centre line,
the channel is cut through the carriageway: half a forest road lay under water
for 60 m, and the road bed keeps off the water, so it stayed there.

Narrowing the water is not enough. The water is as wide as the channel, and at
its narrowest (``STREAM_MIN_WIDTH_M``) it still needs more room than there is
between the two lines. So the stream's line is moved off the road, just far
enough that the road's level bed lies on dry cells; the bed then bounds the
water on that side. The road is never moved.

This runs once, on the water features, before the terrain is made. The carve,
the crossings, the water and the surfaces all read the moved line.

Left where they are: a stream within ``STREAM_BESIDE_ROAD_CROSSING_M`` of any
way or railway it crosses (the pipes, bridges and fords there come out as they
were), an end that meets other water, and a stretch with no room (another road, a
building or other water on the far side): the last is counted.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import shapely

from config.rivers import (
    STREAM_BESIDE_ROAD_BUILDING_M,
    STREAM_BESIDE_ROAD_CLEAR_M,
    STREAM_BESIDE_ROAD_CROSSING_M,
    STREAM_BESIDE_ROAD_EASE,
    STREAM_BESIDE_ROAD_MAX_M,
)

logger = logging.getLogger(__name__)

_STEP_M = 1.0
_TRY_M = 0.25
# Moves shorter than this are not worth a new line.
_LEAST_M = 0.25
_SMOOTH_M = 8.0
# Two lines' ends this near each other are one joint (stream_crossings._JOINT_M).
_JOINT_M = 0.05


def _line_strings(features, transformer):
    """``(feature index, part index, N x 2 local metres)`` of every line."""
    for i, feature in enumerate(features or []):
        geom = feature.get("geometry") or {}
        coords = geom.get("coordinates") or []
        kind = geom.get("type")
        parts = [coords] if kind == "LineString" else coords if kind == "MultiLineString" else []
        for j, part in enumerate(parts):
            if len(part) < 2:
                continue
            arr = np.asarray([c[:2] for c in part], dtype=np.float64)
            x, z = transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])
            yield i, j, np.column_stack([x, z])


def _polygons(features, transformer, wanted=lambda props: True) -> list:
    out = []
    for feature in features or []:
        geom = feature.get("geometry") or {}
        if not wanted(feature.get("properties") or {}):
            continue
        coords = geom.get("coordinates") or []
        kind = geom.get("type")
        for rings in [coords] if kind == "Polygon" else coords if kind == "MultiPolygon" else []:
            if not rings or len(rings[0]) < 4:
                continue
            arr = np.asarray([c[:2] for c in rings[0]], dtype=np.float64)
            out.append(shapely.make_valid(shapely.Polygon(
                np.column_stack(transformer.wgs84_to_local_arrays(arr[:, 0], arr[:, 1])))))
    return out


def _chains(parts) -> list[list[tuple[int, bool]]]:
    """The parts joined end to end where exactly two of them meet, as lists of
    ``(part, reversed)``: one stream cut into several ways is one line."""
    at: dict = {}
    for k, (_, _, pts) in enumerate(parts):
        for end in (0, -1):
            at.setdefault(_key(pts[end]), []).append((k, end))
    used: set[int] = set()

    def _on(k: int, end: int):
        """The part that goes on from ``end`` of part ``k``."""
        meet = at[_key(parts[k][2][end])]
        if len(meet) != 2:
            return None
        return next(((o, e) for o, e in meet if o != k and o not in used), None)

    chains = []
    for first in range(len(parts)):
        if first in used:
            continue
        used.add(first)
        chain = [(first, False)]
        for forward in (True, False):
            k, end = first, -1 if forward else 0
            while (nxt := _on(k, end)) is not None:
                o, e = nxt
                used.add(o)
                if forward:
                    chain.append((o, e == -1))
                else:
                    chain.insert(0, (o, e == 0))
                k, end = o, 0 if e == -1 else -1
        chains.append(chain)
    return chains


def _key(point) -> tuple[int, int]:
    return int(round(point[0] / _JOINT_M)), int(round(point[1] / _JOINT_M))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2], edges[1::2]))


def _room(points, tree, need, geoms) -> np.ndarray:
    """How much further than it needs each point is from its obstacles (the
    least over them; negative: too near)."""
    out = np.full(len(points), np.inf)
    if tree is None or not len(points):
        return out
    at = shapely.points(points)
    who, what = tree.query(at, predicate="dwithin", distance=float(need.max()))
    np.minimum.at(out, who, shapely.distance(at[who], geoms[what]) - need[what])
    return out


def _nearer(points, was, tree, need, geoms) -> np.ndarray:
    """Which points are too near an obstacle, and nearer to it than ``was``:
    asked of each obstacle by itself, or the one a line lies at already hides
    the next."""
    out = np.zeros(len(points), dtype=bool)
    if tree is None or not len(points):
        return out
    at = shapely.points(points)
    who, what = tree.query(at, predicate="dwithin", distance=float(need.max()))
    after = shapely.distance(at[who], geoms[what]) - need[what]
    before = shapely.distance(shapely.points(was)[who], geoms[what]) - need[what]
    out[who[after < np.minimum(before, 0.0) - 0.1]] = True
    return out


def _tree(geoms, need):
    if not len(geoms):
        return None, np.zeros(0), np.zeros(0, dtype=object)
    arr = np.asarray(geoms, dtype=object)
    return shapely.STRtree(arr), np.asarray(need, dtype=np.float64), arr


def _crossed_at(line, lines_tree, lines) -> list[float]:
    """How far along ``line`` it crosses any of ``lines``. Two crossings of one
    way at a slant are the stream touching the way and going back: no pipe
    lies there (``stream_crossings.CROSSING_MIN_ANGLE_DEG``)."""
    from services.stream_crossings import CROSSING_MIN_ANGLE_DEG, _direction_at

    out: list[float] = []
    if lines_tree is None:
        return out
    limit = np.cos(np.radians(CROSSING_MIN_ANGLE_DEG))
    for index in lines_tree.query(line, predicate="intersects"):
        other = lines[index]
        slant = []
        for point in shapely.get_parts(shapely.intersection(line, other)):
            point = shapely.get_point(point, 0) if point.geom_type == "LineString" else point
            at = float(line.project(point))
            a, b = _direction_at(line, at), _direction_at(other, float(other.project(point)))
            (slant if abs(a[0] * b[0] + a[1] * b[1]) > limit else out).append(at)
        if len(slant) % 2:
            out.extend(slant)
    return out


def _moves(pts, fits, worse, need_move, pinned, max_m=STREAM_BESIDE_ROAD_MAX_M,
           whole_only=False) -> tuple[np.ndarray, int]:
    """How far each station goes along its normal, and how many metres of the
    line had no room. One side per run, the one that costs least, at most
    ``max_m``.

    ``fits(points, at)`` and ``worse(points, at)`` say of stations ``at``, put
    at ``points``, whether they are clear there, and whether they are nearer to
    something than they may be. A station nothing fits goes as far as its
    neighbours, and a run that would make anything worse stays as it is. With
    ``whole_only`` such stations alone keep their place, the rest easing off
    to them, and every one that ends up not clear counts as no room.
    """
    n = len(pts)
    step = _STEP_M
    t = np.gradient(pts, axis=0)
    # The normal of the line as a whole, not of each bend in it.
    k = max(1, int(_SMOOTH_M / step)) | 1
    t = np.column_stack([
        np.convolve(np.pad(t[:, i], k // 2, mode="edge"), np.ones(k) / k, "valid") for i in (0, 1)])
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    normal = np.column_stack([-t[:, 1], t[:, 0]])
    from_pin = np.full(n, np.inf)
    if pinned.any():
        where = np.flatnonzero(pinned)
        near = np.searchsorted(where, np.arange(n))
        from_pin = np.minimum(
            np.abs(np.arange(n) - where[np.minimum(near, len(where) - 1)]),
            np.abs(np.arange(n) - where[np.maximum(near - 1, 0)]),
        ) * step
    cap = np.minimum(from_pin * STREAM_BESIDE_ROAD_EASE, max_m)
    total = np.zeros(n)
    no_room = 0
    tries = np.arange(0.0, max_m + 1e-9, _TRY_M)
    # Stretches closer than the ease between them are one, on one side.
    join = int(2 * max_m / STREAM_BESIDE_ROAD_EASE / step)
    runs: list[list[int]] = []
    for a, b in _runs(need_move & ~pinned):
        if runs and a - runs[-1][1] < join and not pinned[runs[-1][1]:a].any():
            runs[-1][1] = b
        else:
            runs.append([a, b])
    for a, b in runs:
        best = None
        for sign in (1.0, -1.0):
            want = np.full(b - a, np.nan)
            for d in tries:
                left = np.flatnonzero(np.isnan(want))
                if not len(left):
                    break
                ok = fits(pts[a:b][left] + sign * d * normal[a:b][left], a + left)
                want[left[ok]] = d
            lost = int(np.isnan(want).sum())
            # Where nothing is far enough, as far as its neighbours go.
            known = np.flatnonzero(~np.isnan(want))
            if not len(known):
                continue
            if whole_only:
                want = np.nan_to_num(want, nan=0.0)
            else:
                want = np.interp(np.arange(b - a), known, want[known])
            cost = (lost, float(want.sum()))
            if best is None or cost < best[0]:
                best = (cost, sign, want)
        if best is None:
            no_room += b - a
            continue
        _, sign, want = best
        full = np.zeros(n)
        full[a:b] = want
        # Eased out past the run, never less than asked for inside it.
        reach = int(max_m / STREAM_BESIDE_ROAD_EASE / step) + k
        lo, hi = max(0, a - reach), min(n, b + reach)
        eased = full[lo:hi].copy()
        for i in range(1, hi - lo):
            eased[i] = max(eased[i], eased[i - 1] - STREAM_BESIDE_ROAD_EASE * step)
        for i in range(hi - lo - 2, -1, -1):
            eased[i] = max(eased[i], eased[i + 1] - STREAM_BESIDE_ROAD_EASE * step)
        wide = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(eased, k // 2), k), axis=1)
        eased = np.convolve(np.pad(wide, k // 2), np.ones(k) / k, "valid")
        eased = np.minimum(eased, cap[lo:hi])
        # Not from one bad place to another: no nearer to anything than the
        # line is now, where that is too near.
        bad = worse(pts[lo:hi] + sign * eased[:, None] * normal[lo:hi], np.arange(lo, hi))
        if whole_only:
            here = np.arange(hi - lo)
            for _ in range(8):
                if not bad.any():
                    break
                stay = np.flatnonzero(bad)
                off = np.abs(here[:, None] - stay[None, :]).min(axis=1) * step
                eased = np.minimum(eased, off * STREAM_BESIDE_ROAD_EASE)
                bad = worse(pts[lo:hi] + sign * eased[:, None] * normal[lo:hi], here + lo)
            clear = fits(pts[lo:hi] + sign * eased[:, None] * normal[lo:hi], here + lo)
            no_room += int((need_move[lo:hi] & ~pinned[lo:hi] & ~clear)[a - lo:b - lo].sum())
        if bad.any():
            no_room += 0 if whole_only else b - a
            continue
        total[lo:hi] = np.where(np.abs(eased) > np.abs(total[lo:hi]), sign * eased, total[lo:hi])
    return total[:, None] * normal, no_room


def move_streams_off_roads(
    water: Optional[dict], roads: Optional[dict], transformer, *,
    railways: Optional[dict] = None, buildings: Optional[dict] = None,
) -> tuple[Optional[dict], Optional[dict]]:
    """``(water, stats)``: the water features (WGS84) with every stream that
    runs beside a built road moved off its level bed (see the module doc).
    ``water`` itself is not changed; ``stats`` is None where nothing moved
    and nothing was left without room."""
    from services.heightmap_generator import is_intermittent
    from services.road_bed import _built_width_m, _is_structure
    from services.stream_crossings import FORD_HIGHWAYS, is_covered

    features = (water or {}).get("features") or []
    size = getattr(transformer, "terrain_size_m", None)
    if not features or not size or not (roads or {}).get("features"):
        return water, None

    # What a stream keeps off, and by how much.
    lines, driven, driven_need, others, others_need = [], [], [], [], []
    road_features = roads["features"]
    for i, _, pts in _line_strings(road_features, transformer):
        props = road_features[i].get("properties") or {}
        line = shapely.LineString(pts)
        lines.append(line)
        width = _built_width_m(road_features[i])
        if width is None or _is_structure(props):
            continue
        need = width / 2.0 + STREAM_BESIDE_ROAD_CLEAR_M
        if props.get("highway") in FORD_HIGHWAYS:
            # A path is not worth moving a stream for; none is moved onto it.
            others.append(line)
            others_need.append(need)
        else:
            driven.append(line)
            driven_need.append(need)
    rails = [
        shapely.LineString(pts)
        for _, _, pts in _line_strings((railways or {}).get("features"), transformer)
    ]
    lines += rails
    others += rails
    others_need += [STREAM_BESIDE_ROAD_BUILDING_M + STREAM_BESIDE_ROAD_CLEAR_M] * len(rails)
    if not driven:
        return water, None
    built = _polygons(
        (buildings or {}).get("features") or (buildings or {}).get("buildings"), transformer)
    others += built
    others_need += [STREAM_BESIDE_ROAD_BUILDING_M] * len(built)

    flowing = ("stream", "river", "canal", "ditch", "drain")
    parts = [
        (i, j, pts) for i, j, pts in _line_strings(features, transformer)
        if (features[i].get("properties") or {}).get("water_type") in flowing
    ]

    def _is_stream(k: int) -> bool:
        props = features[parts[k][0]].get("properties") or {}
        return (props.get("water_type") == "stream" and not is_covered(props)
                and not is_intermittent(props))

    streams = [k for k in range(len(parts)) if _is_stream(k)]
    if not streams:
        return water, None
    still = _polygons(
        features, transformer, lambda props: props.get("water_type") not in ("wetland", *flowing))
    still_tree = shapely.STRtree(still) if still else None
    line_tree = shapely.STRtree(lines)
    flow_tree = shapely.STRtree([shapely.LineString(pts) for _, _, pts in parts])
    drive_tree, drive_need, drive_arr = _tree(driven, driven_need)
    other_tree, other_need, other_arr = _tree(others, others_need)

    # Every crossing, whatever water it is: a stream under a road is often a
    # way of its own (``tunnel=culvert``) between two open ones, and the pipes
    # reach past its ends. A stream is read whole, its ways joined.
    local = [parts[k] for k in streams]
    chains = [
        (chain, [local[k][2][::-1] if back else local[k][2] for k, back in chain])
        for chain in _chains(local)
    ]
    whole = [np.vstack([p[0]] + [q[1:] for q in p[1:]]) for _, p in chains]
    is_stream = set(streams)
    at_roads = []
    for pts in whole + [p for k, (_, _, p) in enumerate(parts) if k not in is_stream]:
        line = shapely.LineString(pts)
        at_roads += [line.interpolate(at) for at in _crossed_at(line, line_tree, lines)]
    crossings = shapely.STRtree(at_roads) if at_roads else None

    new: dict[tuple[int, int], np.ndarray] = {}
    moved_nodes: dict[tuple[int, int], np.ndarray] = {}
    stats = {"streams_moved": 0, "moved_m": 0, "max_move_m": 0.0, "no_room_m": 0}
    for (chain, pieces), joined in zip(chains, whole):
        seg = np.hypot(*np.diff(joined, axis=0).T)
        along = np.concatenate(([0.0], np.cumsum(seg)))
        if along[-1] < 4 * _STEP_M:
            continue
        line = shapely.LineString(joined)
        if not len(drive_tree.query(line, predicate="dwithin", distance=float(drive_need.max()))):
            continue
        s = np.linspace(0.0, along[-1], int(along[-1] / _STEP_M) + 1)
        pts = np.column_stack([np.interp(s, along, joined[:, i]) for i in (0, 1)])
        need_move = _room(pts, drive_tree, drive_need, drive_arr) < -_LEAST_M
        pinned = np.zeros(len(pts), dtype=bool)
        for end, near_end in ((0, 0), (-1, along[-1])):
            # An end that meets other water stays; a stream's loose end may go.
            point = shapely.Point(joined[end])
            own = {local[k][:2] for k, _ in chain}
            meets = any(
                parts[w][:2] not in own for w in flow_tree.query(point, predicate="dwithin", distance=5.0))
            if meets:
                pinned[np.abs(s - near_end) <= _STEP_M] = True
        if crossings is not None:
            pinned[np.unique(crossings.query(
                shapely.points(pts), predicate="dwithin", distance=STREAM_BESIDE_ROAD_CROSSING_M)[0])] = True
        # Off the terrain, or in a lake or a river area: nothing to move.
        pinned |= (pts < 0).any(axis=1) | (pts[:, 0] > size[0]) | (pts[:, 1] > size[1])
        if still_tree is not None:
            pinned[np.unique(still_tree.query(shapely.points(pts), predicate="intersects")[0])] = True
        if not (need_move & ~pinned).any():
            continue

        def room_of(points):
            return np.minimum(
                _room(points, drive_tree, drive_need, drive_arr),
                _room(points, other_tree, other_need, other_arr),
            )

        def worse(points, at):
            return (_nearer(points, pts[at], drive_tree, drive_need, drive_arr)
                    | _nearer(points, pts[at], other_tree, other_need, other_arr))

        move, no_room = _moves(
            pts, lambda points, at: room_of(points) >= -1e-6, worse, need_move, pinned)
        stats["no_room_m"] += int(round(no_room * _STEP_M))
        far = np.hypot(move[:, 0], move[:, 1])
        if far.max() < _LEAST_M:
            continue
        stats["streams_moved"] += 1
        stats["moved_m"] += int((far > _LEAST_M).sum() * _STEP_M)
        stats["max_move_m"] = round(max(stats["max_move_m"], float(far.max())), 2)
        moved_nodes.update(_write_chain(chain, pieces, local, joined, along, s, move, new))

    if not new:
        return water, (stats if stats["no_room_m"] else None)
    _follow(parts, new, moved_nodes)
    return _written(water, new, transformer), stats


def _write_chain(chain, pieces, local, joined, along, s, move, new) -> dict:
    """Puts the moved lines of ``chain`` in ``new``, way by way. Returns the
    ways' own vertices that moved, and by how much.

    A vertex that did not move keeps its own coordinates; one that did is
    replaced with the moved stations. The still station beside each moved one
    is written too, or the line between two moved stretches is drawn askew
    where it was to lie still."""
    far = np.hypot(move[:, 0], move[:, 1])
    gone = far > 1e-6
    gone[1:] |= far[:-1] > 1e-6
    gone[:-1] |= far[1:] > 1e-6
    nodes: dict[tuple[int, int], np.ndarray] = {}
    offset = 0.0
    for (k, back), piece in zip(chain, pieces):
        length = float(np.hypot(*np.diff(piece, axis=0).T).sum())
        own = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(piece, axis=0).T)))) + offset
        here = (s > offset) & (s < offset + length) & gone
        stations = np.unique(np.concatenate([own, s[here]]))
        line_pts = np.column_stack([
            np.interp(stations, along, joined[:, i]) + np.interp(stations, s, move[:, i])
            for i in (0, 1)
        ])
        shift = np.interp(own, s, far)
        keep = np.isin(stations, own[shift <= 1e-6]) | np.isin(stations, own[[0, -1]])
        keep |= np.isin(stations, s[here & (far <= 1e-6)]) | np.isin(stations, _simplified(line_pts, stations))
        for vertex, there, d in zip(piece, own, shift):
            if d > 1e-6:
                nodes[_key(vertex)] = np.array([np.interp(there, s, move[:, i]) for i in (0, 1)])
        out = line_pts[keep]
        new[local[k][:2]] = out[::-1] if back else out
        offset += length
    return nodes


def _simplified(pts: np.ndarray, stations: np.ndarray) -> np.ndarray:
    """The stations a line within 0.1 m of ``pts`` keeps."""
    kept = shapely.get_coordinates(shapely.LineString(pts).simplify(0.1))
    want = {(float(x), float(z)) for x, z in kept}
    return stations[[(float(x), float(z)) in want for x, z in pts]]


def _follow(parts, new, moved_nodes) -> None:
    """Every other flowing line that ends on a moved point goes with it, eased
    back to its own line: a tributary still ends in the stream it joins."""
    for i, j, own in parts:
        pts = new.get((i, j), own)
        for end in (0, -1):
            shift = moved_nodes.get(_key(own[end]))
            if shift is None or not np.allclose(pts[end], own[end], atol=1e-3):
                continue
            ordered = pts if end == 0 else pts[::-1]
            along = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(ordered, axis=0).T))))
            ease = min(float(np.hypot(*shift)) / STREAM_BESIDE_ROAD_EASE, float(along[-1]))
            stations = np.unique(np.concatenate([along, np.arange(0.0, ease, 2.0), [ease]]))
            line = np.column_stack([np.interp(stations, along, ordered[:, c]) for c in (0, 1)])
            line += np.clip(1.0 - stations / max(ease, 1e-6), 0.0, 1.0)[:, None] * shift
            pts = line if end == 0 else line[::-1]
            new[(i, j)] = pts


def _written(water: dict, new: dict, transformer) -> dict:
    """``water`` with the lines of ``new`` (local metres) in their places."""
    by_feature: dict[int, dict[int, list]] = {}
    for (i, j), pts in new.items():
        by_feature.setdefault(i, {})[j] = [
            list(transformer.local_to_wgs84(float(x), float(z))) for x, z in pts]
    features = list(water["features"])
    for i, lines in by_feature.items():
        geom = features[i]["geometry"]
        if geom["type"] == "LineString":
            coords = lines[0]
        else:
            coords = [lines.get(j, part) for j, part in enumerate(geom["coordinates"])]
        features[i] = {**features[i], "geometry": {**geom, "coordinates": coords}}
    return {**water, "features": features}


def streams_beside_roads_step(water, roads, transformer, job=None, *, railways=None, buildings=None):
    """``move_streams_off_roads`` for the pipeline: a failure leaves every
    stream where the map has it."""
    try:
        moved, stats = move_streams_off_roads(
            water, roads, transformer, railways=railways, buildings=buildings)
    except Exception:  # noqa: BLE001 - the streams stay where the map has them
        logger.warning("Streams beside roads could not be moved", exc_info=True)
        return water, None
    if stats:
        logger.info(
            f"Streams beside roads: {stats['streams_moved']} moved off the road along "
            f"{stats['moved_m']} m (at most {stats['max_move_m']:.1f} m), "
            f"{stats['no_room_m']} m with no room"
        )
        if job and stats["streams_moved"]:
            job.add_log(f"Moved {stats['streams_moved']} stream(s) off the road beside them")
    return moved, stats
